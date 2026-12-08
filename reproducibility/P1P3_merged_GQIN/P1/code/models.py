"""QIN (Quantum Instrument Neuron) layers, ablations and baselines.

Graph convention: `graph` dict with
  nb      LongTensor [n, m]  neighbour index per receiver and branch; branch 0 is the receiver itself
  btype   LongTensor [n, m]  branch type id (used to select collision-channel parameters)
  rgroup  LongTensor [n]     receiver group id (selects instrument parameters)
  mask    BoolTensor [n, m]  valid branches (degree may vary on device graphs)
  dist    LongTensor [n, n]  hop distance (Transformer relative bias)
All models map a field of Bloch vectors r [B, n, 3] at time t to r at time t+dt.
"""
import math
import torch
import torch.nn as nn
from qutils import bloch_to_rho, rho_to_bloch

CDT = torch.complex64


def _cparam(*shape, scale=0.5):
    return nn.Parameter(torch.randn(*shape, dtype=CDT) * scale)


def isometry(W):
    """W [..., a, b] (a>=b) -> matrix with orthonormal columns (Stiefel point) via QR."""
    Q, R = torch.linalg.qr(W)
    d = torch.diagonal(R, dim1=-2, dim2=-1)
    ph = d / d.abs().clamp_min(1e-12)
    return Q * ph.conj().unsqueeze(-2)


def kraus_apply(K, rho):
    """K [r, dout, din], rho [..., din, din] -> sum_r K rho K^dag  [..., dout, dout]."""
    return torch.einsum("rab,...bc,rdc->...ad", K, rho, K.conj())


def kron2(a, b):
    """batched kron of [...,2,2] x [...,2,2] -> [...,4,4]."""
    out = torch.einsum("...ab,...cd->...acbd", a, b)
    return out.reshape(*a.shape[:-2], 4, 4)


class QINLayer(nn.Module):
    """One instrument-routed collision layer.

    variant:
      'full'   Born-rule instrument routing + CPTP collision channel on (post-measurement receiver, sender)
      'fixed'  state-independent routing weights (open-quantum-walk / collision-model limit)
      'value'  Born routing, message = channel of the sender only (receiver discarded)
      'herald' content attention: a_ij ∝ Tr[M (rho_i ⊗ rho_j) M^dag], post-selected pair state fed to the channel
      'free'   Born routing, messages are unconstrained trace-preserving affine maps (no positivity)
      'local'  self branch only (single learned local channel)
    """

    def __init__(self, n_groups, m_max, n_btypes, variant="full", r_inst=2, r_coll=4):
        super().__init__()
        self.variant, self.m, self.r_inst, self.r_coll = variant, m_max, r_inst, r_coll
        d = 2
        if variant in ("full", "value", "free", "herald", "local"):
            self.inst = _cparam(n_groups, m_max * r_inst * d, d)
        if variant == "fixed":
            self.inst_logits = nn.Parameter(torch.zeros(n_groups, m_max))
        # self-branch local channel: Kraus r_coll x (2x2)
        self.local = _cparam(n_groups, r_coll * d, d)
        if variant in ("full", "fixed", "herald"):
            self.coll = _cparam(n_btypes, r_coll * d, d * d)
        if variant == "value":
            self.val = _cparam(n_btypes, r_coll * d, d)
        if variant == "herald":
            self.herald = _cparam(n_btypes, d * d, d * d, scale=0.3)
            self.herald_self = nn.Parameter(torch.zeros(n_groups))
        if variant == "free":
            self.free_pair = nn.Parameter(torch.randn(n_btypes, 3, 16) * 0.1)
            self.free_self = nn.Parameter(torch.randn(n_groups, 3, 4) * 0.1)
        # identity-friendly init for the self channel (dominant Kraus ~ identity)
        with torch.no_grad():
            eye = torch.eye(d, dtype=CDT)
            self.local[:, :d, :] += 2.0 * eye
            if hasattr(self, "inst"):  # each branch ~ (1/sqrt m) * identity => sum_j I_j ~ id
                for j in range(m_max):
                    s = j * r_inst * d
                    self.inst[:, s:s + d, :] += 2.0 / math.sqrt(m_max) * eye
            if hasattr(self, "coll"):  # Psi(sigma ⊗ rho) ~ Tr_sender: Kraus I ⊗ <b|
                for b in range(d):
                    for a in range(d):
                        self.coll[:, b * d + a, a * d + b] += 2.0
            if hasattr(self, "val"):
                self.val[:, :d, :] += 2.0 * eye

    # ---- parameter -> CPTP objects -------------------------------------------------
    # Kraus operators depend only on parameters; within one rollout they are computed once and reused (memo is
    # cleared by QIN.reset_cache at the start of every rollout, so gradients and results are unchanged).
    def _memo(self, key, fn):
        cache = self.__dict__.setdefault("_kcache", {})
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    def inst_kraus(self, g, m_eff=None):
        return self._memo(("inst", g, m_eff), lambda: self._inst_kraus(g, m_eff))

    def local_kraus(self, g):
        return self._memo(("local", g), lambda: self._local_kraus(g))

    def coll_kraus(self, b):
        return self._memo(("coll", b), lambda: self._coll_kraus(b))

    def val_kraus(self, b):
        return self._memo(("val", b), lambda: self._val_kraus(b))

    def _inst_kraus(self, g, m_eff=None):
        """Instrument Kraus blocks [m_eff, r, 2, 2] with sum_{j<m_eff, r} K^dag K = I (QR on valid branches only)."""
        m_eff = self.m if m_eff is None else m_eff
        V = isometry(self.inst[g, : m_eff * self.r_inst * 2])
        return V.reshape(m_eff, self.r_inst, 2, 2)

    def _local_kraus(self, g):
        return isometry(self.local[g]).reshape(self.r_coll, 2, 2)

    def _coll_kraus(self, b):
        # isometry C^4 -> C^{2 r}: W^dag W = I_4 requires 2r >= 4
        return isometry(self.coll[b]).reshape(self.r_coll, 2, 4)

    def _val_kraus(self, b):
        return isometry(self.val[b]).reshape(self.r_coll, 2, 2)

    # ---- forward ---------------------------------------------------------------------
    def forward(self, rho, graph):
        """rho [B, n, 2, 2] complex -> [B, n, 2, 2]."""
        nb, bt, rg, mask = graph["nb"], graph["btype"], graph["rgroup"], graph["mask"]
        out = torch.zeros_like(rho)
        for g in torch.unique(rg).tolist():
            R = (rg == g).nonzero(as_tuple=True)[0]
            out[:, R] = self._group_forward(rho, R, g, nb[R], bt[R], mask[R])
        return out

    def _group_forward(self, rho, R, g, nbR, btR, maskR):
        v = self.variant
        rho_i = rho[:, R]  # [B, |R|, 2, 2]
        m_eff = int(maskR[0].sum().item())  # receivers in one group share the branch count
        if v == "herald":
            return self._herald(rho, rho_i, g, nbR, btR, m_eff)
        if v == "fixed":
            w = torch.softmax(self.inst_logits[g, :m_eff], 0)
            post = [w[j].to(CDT) * rho_i for j in range(m_eff)]
        elif v == "local":
            K = self.inst_kraus(g)
            post = [sum(kraus_apply(K[j], rho_i) for j in range(self.m))]
            m_eff = 1
        else:
            Ks = self.inst_kraus(g, m_eff)
            post = [kraus_apply(Ks[j], rho_i) for j in range(m_eff)]
        # self branch
        out = kraus_apply(self.local_kraus(g), post[0]) if v != "free" else self._free_self(post[0], g)
        for j in range(1, m_eff):
            rho_j = rho[:, nbR[:, j]]  # [B, |R|, 2, 2]
            b = int(btR[0, j].item())
            if v in ("full", "fixed"):
                out = out + kraus_apply(self.coll_kraus(b), kron2(post[j], rho_j))
            elif v == "value":
                a = torch.real(torch.diagonal(post[j], dim1=-2, dim2=-1).sum(-1))
                out = out + a[..., None, None].to(CDT) * kraus_apply(self.val_kraus(b), rho_j)
            elif v == "free":
                out = out + self._free_pair(post[j], rho_j, b)
        return out

    def _free_self(self, post, g):
        a = torch.real(torch.diagonal(post, dim1=-2, dim2=-1).sum(-1)).clamp_min(1e-6)
        rhat = rho_to_bloch(post) / a[..., None]
        c = torch.cat([torch.ones_like(rhat[..., :1]), rhat], -1)
        r_out = torch.einsum("kc,...c->...k", self.free_self[g], c)
        return a[..., None, None].to(CDT) * bloch_to_rho(r_out)

    def _free_pair(self, post, rho_j, b):
        a = torch.real(torch.diagonal(post, dim1=-2, dim2=-1).sum(-1)).clamp_min(1e-6)
        ri = rho_to_bloch(post) / a[..., None]
        rj = rho_to_bloch(rho_j)
        ci = torch.cat([torch.ones_like(ri[..., :1]), ri], -1)
        cj = torch.cat([torch.ones_like(rj[..., :1]), rj], -1)
        c = torch.einsum("...a,...b->...ab", ci, cj).reshape(*ri.shape[:-1], 16)
        r_out = torch.einsum("kc,...c->...k", self.free_pair[b], c)
        return a[..., None, None].to(CDT) * bloch_to_rho(r_out)

    def herald_ops(self, b):
        W = self.herald[b]
        nrm = torch.linalg.matrix_norm(W, ord=2)
        return W / torch.clamp(nrm, min=1.0)  # ||M||<=1 so M^dag M <= I

    def _herald(self, rho, rho_i, g, nbR, btR, m_eff):
        # self branch: weight from a learned constant, local channel
        q0 = torch.sigmoid(self.herald_self[g]).expand(rho_i.shape[:2])
        outs = [q0[..., None, None].to(CDT) * kraus_apply(self.local_kraus(g), rho_i)]
        qs = [q0]
        for j in range(1, m_eff):
            rho_j = rho[:, nbR[:, j]]
            b = int(btR[0, j].item())
            M = self.herald_ops(b)
            tau = M @ kron2(rho_i, rho_j) @ M.conj().T  # unnormalised post-selected pair state
            q = torch.real(torch.diagonal(tau, dim1=-2, dim2=-1).sum(-1))
            outs.append(kraus_apply(self.coll_kraus(b), tau))
            qs.append(q)
        Z = torch.stack(qs, 0).sum(0).clamp_min(1e-6)
        return sum(outs) / Z[..., None, None].to(CDT)


class QIN(nn.Module):
    """Time-step model: `depth` QIN layers per dt, operating on density matrices."""

    def __init__(self, n_groups, m_max, n_btypes, variant="full", depth=2, **kw):
        super().__init__()
        self.layers = nn.ModuleList([QINLayer(n_groups, m_max, n_btypes, variant, **kw) for _ in range(depth)])

    def reset_cache(self):
        for L in self.layers:
            L.__dict__["_kcache"] = {}

    def forward(self, r, graph, state=None):
        rho = bloch_to_rho(r)
        for L in self.layers:
            rho = L(rho, graph)
        rho = 0.5 * (rho + rho.conj().transpose(-1, -2))
        return rho_to_bloch(rho), None


# ----------------------------------------------------------------------------------------
# Classical baselines on Bloch vectors
# ----------------------------------------------------------------------------------------

def proj_ball(r):
    n = r.norm(dim=-1, keepdim=True)
    return r / torch.clamp(n, min=1.0)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class MPNNCore(nn.Module):
    def __init__(self, n_btypes, n_nodes_embed, hid=64, layers=2):
        super().__init__()
        self.enc = nn.Linear(3, hid)
        self.bemb = nn.Embedding(n_btypes, 8)
        self.nemb = nn.Embedding(n_nodes_embed, 8)
        self.msg = nn.ModuleList([mlp(2 * hid + 8, hid, hid) for _ in range(layers)])
        self.upd = nn.ModuleList([mlp(2 * hid + 8, hid, hid) for _ in range(layers)])
        self.dec = nn.Linear(hid, 3)

    def embed(self, r, graph):
        return self.enc(r)

    def propagate(self, h, graph):
        nb, bt, mask, rg = graph["nb"], graph["btype"], graph["mask"], graph["rgroup"]
        ne = self.nemb(rg)  # [n, 8]
        for msg, upd in zip(self.msg, self.upd):
            hj = h[:, nb[:, 1:]]  # [B, n, m-1, hid]
            hi = h.unsqueeze(2).expand_as(hj)
            e = self.bemb(bt[:, 1:]).expand(h.shape[0], -1, -1, -1)
            m = msg(torch.cat([hi, hj, e], -1)) * mask[:, 1:, None].float()
            agg = m.sum(2)
            h = h + upd(torch.cat([h, agg, ne.expand(h.shape[0], -1, -1)], -1))
        return h


class MPNN(nn.Module):
    def __init__(self, n_btypes, n_groups, project=False, hid=64):
        super().__init__()
        self.core = MPNNCore(n_btypes, n_groups, hid)
        self.project = project

    def forward(self, r, graph, state=None):
        h = self.core.propagate(self.core.embed(r, graph), graph)
        out = r + self.core.dec(h)
        return (proj_ball(out) if self.project else out), None


class GRUMPNN(nn.Module):
    """Recurrent baseline: per-site GRU memory fed by MPNN messages (may exploit non-Markovian memory)."""

    def __init__(self, n_btypes, n_groups, hid=64):
        super().__init__()
        self.core = MPNNCore(n_btypes, n_groups, hid, layers=1)
        self.gru = nn.GRUCell(hid, hid)
        self.dec = nn.Linear(hid, 3)
        self.hid = hid

    def forward(self, r, graph, state=None):
        x = self.core.propagate(self.core.embed(r, graph), graph)
        B, n, H = x.shape
        if state is None:
            state = torch.zeros(B * n, H, device=r.device)
        state = self.gru(x.reshape(B * n, H), state)
        return r + self.dec(state.reshape(B, n, H)), state


class NODEMPNN(nn.Module):
    """Neural ODE baseline: dr/dt = f_theta(r) with an MPNN vector field, RK4 with 2 sub-steps per dt."""

    def __init__(self, n_btypes, n_groups, dt, hid=64, substeps=2):
        super().__init__()
        self.core = MPNNCore(n_btypes, n_groups, hid)
        self.dt, self.sub = dt, substeps

    def f(self, r, graph):
        return self.core.dec(self.core.propagate(self.core.embed(r, graph), graph))

    def forward(self, r, graph, state=None):
        h = self.dt / self.sub
        for _ in range(self.sub):
            k1 = self.f(r, graph)
            k2 = self.f(r + 0.5 * h * k1, graph)
            k3 = self.f(r + 0.5 * h * k2, graph)
            k4 = self.f(r + h * k3, graph)
            r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return r, None


class RelTransformer(nn.Module):
    """Full-attention Transformer over sites with learned relative (hop-distance) bias per head."""

    def __init__(self, n_groups, hid=64, heads=4, layers=2, max_dist=4):
        super().__init__()
        self.enc = nn.Linear(3, hid)
        self.nemb = nn.Embedding(n_groups, hid)
        self.heads, self.max_dist = heads, max_dist
        self.bias = nn.Parameter(torch.zeros(layers, heads, max_dist + 1))
        self.qkv = nn.ModuleList([nn.Linear(hid, 3 * hid) for _ in range(layers)])
        self.o = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])
        self.ff = nn.ModuleList([mlp(hid, 2 * hid, hid) for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.dec = nn.Linear(hid, 3)

    def forward(self, r, graph, state=None):
        B, n, _ = r.shape
        h = self.enc(r) + self.nemb(graph["rgroup"])
        dist = graph["dist"].clamp(max=self.max_dist)
        Hh = self.heads
        for l in range(len(self.qkv)):
            x = self.n1[l](h)
            q, k, v = self.qkv[l](x).chunk(3, -1)
            q = q.view(B, n, Hh, -1).transpose(1, 2)
            k = k.view(B, n, Hh, -1).transpose(1, 2)
            v = v.view(B, n, Hh, -1).transpose(1, 2)
            att = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + self.bias[l][:, dist]
            h = h + self.o[l]((att.softmax(-1) @ v).transpose(1, 2).reshape(B, n, -1))
            h = h + self.ff[l](self.n2[l](h))
        return r + self.dec(h), None


class Persistence(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, r, graph, state=None):
        return r + 0 * self.dummy, None


class MeanFieldXXZ(nn.Module):
    """Product-state mean-field Lindblad dynamics of the dissipative XXZ ring used to generate E1 (no learning):
    H = J sum (sx sx + sy sy + Delta sz sz) + hx sum sx (Pauli operators), collapse sqrt(g1) sigma_minus, sqrt(gphi/2) sz.
    Bloch equations per site: dr/dt = 2 b x r - (g1/2 + gphi) r_perp - g1 (1 + r_z) z_hat,
    b = (hx, 0, 0) + J (r_{i-1} + r_{i+1}) * (1, 1, Delta). RK4 with 20 substeps per dt."""

    def __init__(self, dt, params, substeps=20):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.dt, self.sub, self.p = dt, substeps, params

    def rhs(self, r):
        p = self.p
        nb = torch.roll(r, 1, 1) + torch.roll(r, -1, 1)
        w = torch.tensor([1.0, 1.0, p["Delta"]], dtype=r.dtype, device=r.device)
        b = p["J"] * nb * w + torch.tensor([p["hx"], 0.0, 0.0], dtype=r.dtype, device=r.device)
        d = 2 * torch.cross(b, r, dim=-1)
        perp = torch.stack([r[..., 0], r[..., 1], torch.zeros_like(r[..., 2])], -1)
        d = d - (p["g1"] / 2 + p["gphi"]) * perp
        return d - p["g1"] * torch.stack([torch.zeros_like(r[..., 0]), torch.zeros_like(r[..., 0]), 1 + r[..., 2]], -1)

    def forward(self, r, graph, state=None):
        h = self.dt / self.sub
        for _ in range(self.sub):
            k1 = self.rhs(r)
            k2 = self.rhs(r + 0.5 * h * k1)
            k3 = self.rhs(r + 0.5 * h * k2)
            k4 = self.rhs(r + h * k3)
            r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return r + 0 * self.dummy, None


def build_model(name, graph_info, dt, params=None):
    G, M, Bt = graph_info["n_groups"], graph_info["m_max"], graph_info["n_btypes"]
    qin_variants = {"QIN": "full", "QIN-fixed": "fixed", "QIN-value": "value", "QIN-herald": "herald",
                    "QIN-free": "free", "LocalKraus": "local"}
    if name in qin_variants:
        return QIN(G, M, Bt, qin_variants[name])
    if name == "MPNN":
        return MPNN(Bt, G)
    if name == "MPNN-proj":
        return MPNN(Bt, G, project=True)
    if name == "GRU-MPNN":
        return GRUMPNN(Bt, G)
    if name == "NODE-MPNN":
        return NODEMPNN(Bt, G, dt)
    if name == "Transformer":
        return RelTransformer(G)
    if name == "Persistence":
        return Persistence()
    if name == "MeanField":
        return MeanFieldXXZ(dt, params)
    raise ValueError(name)
