"""Exact structure of SU(2)-covariant CPTP collision channels Psi: L(C^2_R (x) C^2_S) -> L(C^2) (corrected red-team).

Covariance: Psi((G (x) G) X (G (x) G)^dag) = G Psi(X) G^dag for all G in SU(2).
Real-linear analysis over Hermitian Choi matrices (input (x) output, 8x8):
  * covariant Hermitian Choi matrices = Hermitian part of the commutant of conj(G) (x) conj(G) (x) G  (expected real dim 5)
  * TP: Tr_out J = I_4; Tr_out maps the commutant into span{I, SWAP} (expected 2 constraints) -> affine dim 3
  * CP: J >= 0 -> compact convex set; extreme points estimated by maximising random linear functionals (SDP-free search
    over the 3-parameter family on a dense grid).
"""
import json
import numpy as np

rng = np.random.default_rng(1)


def rand_su2():
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b = q[0] + 1j * q[3], q[2] + 1j * q[1]
    return np.array([[a, -b.conjugate()], [b, a.conjugate()]])


def rep(G):
    return np.kron(np.kron(G.conj(), G.conj()), G)


def herm_basis(n):
    B = []
    for i in range(n):
        for j in range(n):
            E = np.zeros((n, n), complex)
            if i == j:
                E[i, i] = 1
            elif i < j:
                E[i, j] = E[j, i] = 1 / np.sqrt(2)
            else:
                E[i, j], E[j, i] = 1j / np.sqrt(2), -1j / np.sqrt(2)
            B.append(E)
    return B  # real-orthonormal basis of Hermitian n x n matrices


HB = herm_basis(8)
# commutant condition R J R^dag = J for random G, as a real-linear system on coefficients of J in HB
rows = []
for _ in range(10):
    R = rep(rand_su2())
    for k, E in enumerate(HB):
        pass
    M = np.array([(R @ E @ R.conj().T - E).reshape(-1) for E in HB]).T  # 64 x 64 complex, columns = images of basis
    rows.append(np.concatenate([M.real, M.imag]))
A = np.concatenate(rows)
_, s, vh = np.linalg.svd(A)
k = int((s < 1e-9).sum())
C = [sum(c * E for c, E in zip(v, HB)) for v in vh[-k:]]  # real basis of covariant Hermitian Choi matrices


def tr_out(J):
    return np.einsum("iaja->ij", J.reshape(4, 2, 4, 2))


T = np.array([tr_out(J).reshape(-1) for J in C]).T
Treal = np.concatenate([T.real, T.imag])
rank_tp = np.linalg.matrix_rank(Treal, tol=1e-9)
# particular TP solution + null space
target = np.concatenate([np.eye(4).reshape(-1).real, np.zeros(16)])
x0, *_ = np.linalg.lstsq(Treal, target, rcond=None)
_, s2, vh2 = np.linalg.svd(Treal)
null = vh2[rank_tp:]
J0 = sum(c * J for c, J in zip(x0, C))
Ns = [sum(c * J for c, J in zip(v, C)) for v in null]


def choi_map(f):
    J = np.zeros((8, 8), complex)
    for i in range(4):
        for j in range(4):
            E = np.zeros((4, 4))
            E[i, j] = 1
            J += np.kron(E, f(E))
    return J


keep_R = choi_map(lambda X: np.einsum("abcb->ac", X.reshape(2, 2, 2, 2)))
keep_S = choi_map(lambda X: np.einsum("abad->bd", X.reshape(2, 2, 2, 2)))
P_sing = np.zeros((4, 4))
v = np.array([0, 1, -1, 0]) / np.sqrt(2)
P_sing = np.outer(v, v)
# "singlet-sensitive" map: output I/2 on the singlet, keep_R on the triplet part (covariant, CPTP)
sing_map = choi_map(lambda X: np.trace(P_sing @ X) * np.eye(2) / 2 + np.einsum("abcb->ac", ((np.eye(4) - P_sing) @ X @ (np.eye(4) - P_sing)).reshape(2, 2, 2, 2)))


def coords(J):
    """affine coordinates of a covariant TP Choi matrix relative to J0 and null directions."""
    D = (J - J0).reshape(-1)
    Nm = np.array([n.reshape(-1) for n in Ns]).T
    c, *_ = np.linalg.lstsq(np.concatenate([Nm.real, Nm.imag]), np.concatenate([D.real, D.imag]), rcond=None)
    return c, float(np.linalg.norm(Nm @ c - D))


# CP region on a grid of the affine family
grid = np.linspace(-3, 3, 61)
pts = []
for a in grid:
    for b in grid:
        for c in grid:
            J = J0 + a * Ns[0] + b * Ns[1] + c * Ns[2] if len(Ns) == 3 else None
            if J is not None and np.linalg.eigvalsh(J).min() > -1e-9:
                pts.append((a, b, c))
pts = np.array(pts)
out = dict(covariant_hermitian_real_dim=k, tp_constraint_rank=int(rank_tp), affine_dim=k - int(rank_tp), n_cp_grid_points=int(len(pts)),
           cp_region_bbox=[pts.min(0).tolist(), pts.max(0).tolist()] if len(pts) else None)
for name, J in (("keep_receiver", keep_R), ("keep_sender", keep_S), ("singlet_reset", sing_map)):
    c, r = coords(J)
    out[name] = dict(coords=c.round(4).tolist(), resid=r, min_eig=float(np.linalg.eigvalsh(J).min()))
# random twirl-free check: a random covariant TP point inside the CP region is a valid channel and is covariant
X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
X = X @ X.conj().T
X /= np.trace(X)
G = rand_su2()
GG = np.kron(G, G)
if len(pts):
    a, b, c = pts[len(pts) // 2]
    J = J0 + a * Ns[0] + b * Ns[1] + c * Ns[2]
    f = lambda Y: np.einsum("ij,iajb->ab", Y, J.reshape(4, 2, 4, 2))
    out["covariance_error_interior_point"] = float(np.abs(f(GG @ X @ GG.conj().T) - G @ f(X) @ G.conj().T).max())
out["PASS"] = bool(k == 5 and rank_tp == 2 and out["keep_receiver"]["resid"] < 1e-8 and out["keep_sender"]["resid"] < 1e-8
                   and out["singlet_reset"]["resid"] < 1e-8 and out.get("covariance_error_interior_point", 1) < 1e-10)
json.dump(out, open("redteam_covariant2.json", "w"), indent=1)
print(json.dumps(out, indent=1))
