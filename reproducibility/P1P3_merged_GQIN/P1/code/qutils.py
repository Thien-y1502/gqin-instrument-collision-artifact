"""Shared qubit utilities: Pauli basis, Bloch <-> density conversion, metrics."""
import numpy as np
import torch

PAULI_NP = np.array([
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=np.complex128)
I2_NP = np.eye(2, dtype=np.complex128)


def bloch_to_rho_np(r):
    """r [..., 3] -> rho [..., 2, 2]."""
    r = np.asarray(r)
    return 0.5 * (I2_NP + np.einsum("...k,kab->...ab", r, PAULI_NP))


def rho_to_bloch_np(rho):
    return np.real(np.einsum("...ab,kba->...k", rho, PAULI_NP))


_PAULI_T = torch.tensor(PAULI_NP, dtype=torch.complex128)
_I2_T = torch.eye(2, dtype=torch.complex128)


def pauli_t(dtype=torch.complex64):
    return _PAULI_T.to(dtype)


def bloch_to_rho(r):
    """torch: r [..., 3] real -> rho [..., 2, 2] complex64."""
    P = pauli_t(torch.complex64).to(r.device)
    rc = r.to(torch.complex64)
    return 0.5 * (torch.eye(2, dtype=torch.complex64, device=r.device) + torch.einsum("...k,kab->...ab", rc, P))


def rho_to_bloch(rho):
    P = pauli_t(rho.dtype).to(rho.device)
    return torch.real(torch.einsum("...ab,kba->...k", rho, P))


def trace_distance_bloch(r1, r2):
    """Trace distance 0.5*||rho1-rho2||_1 = 0.5*|r1-r2| (valid also for non-PSD Hermitian unit-trace)."""
    return 0.5 * np.linalg.norm(r1 - r2, axis=-1)


def random_pure_bloch(rng, shape):
    v = rng.normal(size=tuple(shape) + (3,))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)
