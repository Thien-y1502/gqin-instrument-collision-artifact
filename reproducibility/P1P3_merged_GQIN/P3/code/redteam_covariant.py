"""Red-team of the structure theorem for SU(2)-covariant CPTP collision channels Psi: L(C^2 (x) C^2) -> L(C^2).

Covariance: Psi((G (x) G) X (G (x) G)^dag) = G Psi(X) G^dag for all G in SU(2).
Choi J (input (x) output, 8x8) must commute with conj(G) (x) conj(G) (x) G. The commutant of the representation
(1/2)^* (x) (1/2)^* (x) (1/2) ~= 1/2 + 1/2 + 3/2 is M_2(C) (+) C, so the real dimension of Hermitian covariant Choi
matrices is 4 + 1 = 5; trace preservation removes further degrees of freedom.
Checks: (1) numerical commutant dimension; (2) twirled random channels lie in the parameterised family; (3) the
parameterised family is covariant and CPTP; (4) dimension of the CPTP covariant family (affine hull) after TP.
"""
import json
import numpy as np

rng = np.random.default_rng(0)
I2 = np.eye(2)


def rand_su2():
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b = q[0] + 1j * q[3], q[2] + 1j * q[1]
    return np.array([[a, -b.conjugate()], [b, a.conjugate()]])


def rep(G):
    return np.kron(np.kron(G.conj(), G.conj()), G)


# (1) commutant dimension: solve A R = R A for random group elements (vectorised)
Gs = [rep(rand_su2()) for _ in range(12)]
M = np.concatenate([np.kron(np.eye(8), R) - np.kron(R.T, np.eye(8)) for R in Gs], 0)
s = np.linalg.svd(M, compute_uv=False)
null_dim = int((s < 1e-9).sum())
_, _, Vh = np.linalg.svd(M)
basis = Vh[-null_dim:].conj()  # vec of commutant elements (column-stacked convention of kron above)
B = [b.reshape(8, 8, order="F") for b in basis]
# Hermitian basis of the commutant
H = []
for b in B:
    for X in (b + b.conj().T, 1j * (b - b.conj().T)):
        H.append(X)
Hm = np.array([h.reshape(-1) for h in H])
u, sv, vh = np.linalg.svd(Hm, full_matrices=False)
herm = [vh[i].reshape(8, 8) for i in range(int((sv > 1e-9).sum()))]


def choi_of(kraus):
    J = np.zeros((8, 8), complex)
    for i in range(4):
        for j in range(4):
            Eij = np.zeros((4, 4))
            Eij[i, j] = 1
            out = sum(K @ Eij @ K.conj().T for K in kraus)
            J += np.kron(Eij, out)
    return J


def apply_choi(J, X):
    """Psi(X) = Tr_in[(X^T (x) I) J]."""
    return np.einsum("ij,iajb->ab", X, J.reshape(4, 2, 4, 2))


def rand_channel():
    W = rng.normal(size=(16, 4)) + 1j * rng.normal(size=(16, 4))
    Q, _ = np.linalg.qr(W)
    return [Q[2 * r:2 * r + 2] for r in range(8)]


def twirl(J, n=4000):
    acc = np.zeros_like(J)
    for _ in range(n):
        R = rep(rand_su2())
        acc += R @ J @ R.conj().T
    return acc / n


# (2) twirled random channel lies in span(herm)
J = twirl(choi_of(rand_channel()))
coef, res, *_ = np.linalg.lstsq(np.array([h.reshape(-1) for h in herm]).T, J.reshape(-1), rcond=None)
resid_span = float(np.linalg.norm(np.array([h.reshape(-1) for h in herm]).T @ coef - J.reshape(-1)))
# (3) covariance of the twirled channel
X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
X = X @ X.conj().T
X /= np.trace(X)
G = rand_su2()
GG = np.kron(G, G)
cov_err = float(np.abs(apply_choi(J, GG @ X @ GG.conj().T) - G @ apply_choi(J, X) @ G.conj().T).max())
# (4) TP constraint: Tr_out J = I_4 -> affine dimension of covariant CPTP family
Aeq = np.array([np.einsum("iaja->ij", h.reshape(4, 2, 4, 2)).reshape(-1) for h in herm]).T  # linear map coef -> Tr_out J
rank_tp = np.linalg.matrix_rank(np.concatenate([Aeq.real, Aeq.imag]), tol=1e-9)
out = dict(commutant_complex_dim=null_dim, hermitian_real_dim=len(herm), twirl_residual_to_span=resid_span,
           covariance_error=cov_err, tp_constraints_rank=int(rank_tp), affine_dim_cptp_covariant=len(herm) - int(rank_tp),
           twirled_choi_min_eig=float(np.linalg.eigvalsh(J).min()))
out["PASS"] = bool(null_dim == 5 and len(herm) == 5 and resid_span < 1e-6 and cov_err < 2e-2)
json.dump(out, open("redteam_covariant.json", "w"), indent=1)
print(out)


# ---- exact analysis: orthogonal projection onto the commutant equals the Haar twirl
Hb = np.array([h.reshape(-1) for h in herm]).T  # 64 x 5, orthonormal columns (from SVD)
def proj(J):
    return (Hb @ (Hb.conj().T @ J.reshape(-1))).reshape(8, 8)
Jt = proj(choi_of(rand_channel()))
cov_err_exact = float(np.abs(apply_choi(Jt, GG @ X @ GG.conj().T) - G @ apply_choi(Jt, X) @ G.conj().T).max())
# Choi of keep-receiver (trace sender) and keep-sender (trace receiver); input order receiver (x) sender
def choi_map(f):
    J = np.zeros((8, 8), complex)
    for i in range(4):
        for j in range(4):
            Eij = np.zeros((4, 4)); Eij[i, j] = 1
            J += np.kron(Eij, f(Eij))
    return J
keep_R = choi_map(lambda X: np.einsum("abcb->ac", X.reshape(2, 2, 2, 2)))
keep_S = choi_map(lambda X: np.einsum("abad->bd", X.reshape(2, 2, 2, 2)))
inR = float(np.linalg.norm(proj(keep_R) - keep_R)); inS = float(np.linalg.norm(proj(keep_S) - keep_S))
# is the twirled random channel an affine combination of keep_R and keep_S?
A = np.stack([keep_R.reshape(-1), keep_S.reshape(-1)], 1)
c, *_ = np.linalg.lstsq(A, Jt.reshape(-1), rcond=None)
resid_RS = float(np.linalg.norm(A @ c - Jt.reshape(-1)))
# CP interval of p in J(p) = p keep_R + (1-p) keep_S
ps = np.linspace(-1.5, 2.5, 4001)
cp = [p for p in ps if np.linalg.eigvalsh(p * keep_R + (1 - p) * keep_S).min() > -1e-10]
out2 = dict(exact_covariance_error=cov_err_exact, keepR_in_commutant_resid=inR, keepS_in_commutant_resid=inS,
            twirled_random_as_affine_RS_resid=resid_RS, coeffs=[float(np.real(x)) for x in c], cp_interval=[min(cp), max(cp)])
out2["PASS_exact"] = bool(cov_err_exact < 1e-10 and inR < 1e-10 and inS < 1e-10 and resid_RS < 1e-10)
print(out2)
json.dump({**out, **out2}, open("redteam_covariant.json", "w"), indent=1)
