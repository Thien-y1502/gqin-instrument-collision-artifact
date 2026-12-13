#!/usr/bin/env python3
"""Exact-verified Matrix Product Density Operator (MPDO / vectorized Pauli-MPS) solver
for open gauge-coupled spin-1/2 rings using folded-ring brickwork TEBD with SVD truncation.

Physics (matching Equations (4)-(5) of the manuscript and p3gqin.py):
    H = sum_{i=0}^{N-1} J_i S_i^T R_{i,i+1} S_{i+1} + sum_{i=0}^{N-1} h_i . S_i,   S_i = sigma_i / 2
    L_i = sqrt(gamma_i) |down_{n_i}><up_{n_i}|,  gamma_i > 0,  periodic ring (N-1 <-> 0).

Representation:
    Orthonormal Hermitian single-site Pauli basis P = {I/sqrt(2), X/sqrt(2), Y/sqrt(2), Z/sqrt(2)}.
    In this basis, every Hermitian density operator and every GKSL superoperator is strictly real
    (float64), preserving Hermiticity identically under SVD truncation.

Topology & Brickwork Rung-Swap TEBD:
    Even-N periodic rings (N = 2M) are folded onto an open chain of M rungs:
        order = [0, N-1, 1, N-2, ..., M-1, M],   rung k = (2k, 2k+1) = (k, N-1-k).
    Every chain cut crosses at most 2 ring bonds (optimal area law for PBC).
    All N bonds partition into two strictly vertex-disjoint commuting layers:
      - Layer E: even rung bridges k = 0, 2, 4, ... (plus right end-cap if M is odd),
      - Layer O: left end-cap (0, N-1) + odd rung bridges k = 1, 3, 5, ... (plus right end-cap if M is even).
    Each bridge (2k, 2k+1, 2k+2, 2k+3) applies BOTH top and bottom bonds simultaneously via
    one center swap on (2k+1, 2k+2), parallel adjacent gates on (2k, 2k+1) and (2k+2, 2k+3),
    and one unswap on (2k+1, 2k+2), cutting SVDs by 3x and eliminating redundant swap truncations.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


_SQRT2 = math.sqrt(2.0)
_I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI_RAW = (_I2, _SX, _SY, _SZ)
PAULI_BASIS = tuple(p / _SQRT2 for p in PAULI_RAW)
_PAULI2 = np.array([np.kron(Pa, Pb) for Pa in PAULI_BASIS for Pb in PAULI_BASIS], dtype=np.complex128)  # (16,4,4)


def _site_superop_1(h_i: np.ndarray, n_i: np.ndarray, gamma_i: float) -> np.ndarray:
    """Real 4x4 Lindblad generator in the normalized Pauli basis for one site."""
    H1 = 0.5 * (h_i[0] * _SX + h_i[1] * _SY + h_i[2] * _SZ)
    n_norm = float(np.linalg.norm(n_i))
    if n_norm <= 1e-15:
        raise ValueError("Damping axis n_i must be nonzero.")
    n_hat = n_i / n_norm
    nm = n_hat[0] * _SX + n_hat[1] * _SY + n_hat[2] * _SZ
    evals, evecs = np.linalg.eigh(nm)
    if not (evals[0] < 0.0 < evals[1]):
        raise ValueError(f"Unexpected eigenvalues of n.sigma: {evals}")
    lower = np.outer(evecs[:, 0], evecs[:, 1].conj())
    L1 = math.sqrt(float(gamma_i)) * lower
    LdL = L1.conj().T @ L1

    M = np.empty((4, 4), dtype=np.float64)
    for b, Pb in enumerate(PAULI_BASIS):
        out = -1j * (H1 @ Pb - Pb @ H1) + L1 @ Pb @ L1.conj().T - 0.5 * (LdL @ Pb + Pb @ LdL)
        for a, Pa in enumerate(PAULI_BASIS):
            val = np.trace(Pa @ out)
            if abs(val.imag) > 1e-11:
                raise RuntimeError(f"Non-real 1-site Pauli superoperator entry: {val}")
            M[a, b] = float(val.real)
    return M


def _bond_superop_2(J_e: float, R_e: np.ndarray) -> np.ndarray:
    """Real 16x16 unitary commutator generator -i[J S_a . R S_b, .] in normalized Pauli basis."""
    H2 = np.zeros((4, 4), dtype=np.complex128)
    S = (0.5 * _SX, 0.5 * _SY, 0.5 * _SZ)
    for a in range(3):
        for b in range(3):
            coeff = float(J_e) * float(R_e[a, b])
            if abs(coeff) > 1e-15:
                H2 += coeff * np.kron(S[a], S[b])

    M = np.empty((16, 16), dtype=np.float64)
    for col in range(16):
        Pcol = _PAULI2[col]
        out = -1j * (H2 @ Pcol - Pcol @ H2)
        # Vectorized inner product with all 16 basis elements
        vals = np.einsum("rij,ji->r", _PAULI2, out)
        if np.max(np.abs(vals.imag)) > 1e-11:
            raise RuntimeError("Non-real 2-site Pauli superoperator entry.")
        M[:, col] = vals.real
    return M


def folded_ring_order(N: int) -> tuple[list[int], dict[int, int]]:
    """Map even-N periodic ring sites 0..N-1 to folded 1D chain positions 0..N-1."""
    if N < 4 or N % 2 != 0:
        raise ValueError(f"Folded ring requires even N >= 4, got N={N}")
    order: list[int] = []
    for k in range(N // 2):
        order.append(k)
        order.append(N - 1 - k)
    pos_of = {site: pos for pos, site in enumerate(order)}
    return order, pos_of


@dataclass
class MPDOResult:
    bloch: np.ndarray                # [T+1, N, 3] raw Pauli readout Tr(sigma_a rho)
    bloch_normalized: np.ndarray     # [T+1, N, 3] Tr(sigma_a rho) / Tr(rho)
    trace_vals: np.ndarray           # [T+1] global trace Tr(rho)
    trace_dev_max: float             # max_t |Tr(rho(t)) - 1|
    min_eig_local: float             # min_{t,i} lambda_min(rho_i(t)) using raw unnormalized rho_i
    neg_eig_local_max: float         # max(0, -min_eig_local)
    min_eig_2site: float             # min_{t, adj bond} lambda_min(rho_{ij}(t) / Tr(rho))
    neg_eig_2site_max: float         # max(0, -min_eig_2site)
    invalid_bloch_frac: float        # fraction of (t>=1, i) with ||r_i/Tr||_2 > 1 + 1e-6
    trace_viol_frac: float           # fraction of t>=1 with |Tr(rho) - 1| > 1e-6
    max_trunc_err_step: float        # max discarded weight ||s_trunc||_2 / ||s||_2
    max_bond_dim_used: int
    peak_state_floats: int           # peak float64 elements stored in MPS tensors
    elapsed_seconds: float


class FoldedRingMPDO:
    """Folded-ring brickwork TEBD Matrix Product Density Operator solver in real Pauli basis."""

    def __init__(
        self,
        sysd: dict,
        chi_max: int,
        dt: float = 0.25,
        substeps: int = 2,
        trotter_order: int = 2,
        svd_cutoff: float = 1e-14,
    ) -> None:
        self.N = int(len(sysd["J"]))
        self.M = self.N // 2
        self.chi_max = int(chi_max)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.trotter_order = int(trotter_order)
        self.svd_cutoff = float(svd_cutoff)
        if self.trotter_order not in (2, 4):
            raise ValueError(f"trotter_order must be 2 or 4, got {trotter_order}")

        self.order, self.pos_of = folded_ring_order(self.N)

        # Build exact 1-site generators indexed by chain position
        self.L1_pos: list[np.ndarray] = [
            _site_superop_1(sysd["h"][self.order[pos]], sysd["n"][self.order[pos]], float(sysd["g"][self.order[pos]]))
            for pos in range(self.N)
        ]

        # Build exact 2-site generators keyed by ordered chain positions (p_left, p_right)
        bond_L2: dict[tuple[int, int], np.ndarray] = {}
        for i in range(self.N):
            j = (i + 1) % self.N
            L2 = _bond_superop_2(float(sysd["J"][i]), sysd["R"][i])
            pi, pj = self.pos_of[i], self.pos_of[j]
            if pi < pj:
                bond_L2[(pi, pj)] = L2
            else:
                bond_L2[(pj, pi)] = L2.reshape(4, 4, 4, 4).transpose(1, 0, 3, 2).reshape(16, 16)

        # Partition all N bonds into strictly commuting Layer E and Layer O operations:
        #   ("endcap", p_left, L2_16x16) or ("bridge", k_rung, L2_top_16x16, L2_bot_16x16)
        self.layer_E_specs: list[tuple] = []
        self.layer_O_specs: list[tuple] = []

        # Left end-cap (0, N-1) at chain pos (0, 1) -> always in Layer O
        self.layer_O_specs.append(("endcap", 0, bond_L2[(0, 1)]))
        # Rung bridges k = 0 .. M-2
        for k in range(self.M - 1):
            p0 = 2 * k
            L_top = bond_L2[(p0, p0 + 2)]
            L_bot = bond_L2[(p0 + 1, p0 + 3)]
            op = ("bridge", p0, L_top, L_bot)
            if k % 2 == 0:
                self.layer_E_specs.append(op)
            else:
                self.layer_O_specs.append(op)
        # Right end-cap (M-1, M) at chain pos (N-2, N-1)
        right_cap = ("endcap", self.N - 2, bond_L2[(self.N - 2, self.N - 1)])
        if self.M % 2 == 1:
            self.layer_E_specs.append(right_cap)
        else:
            self.layer_O_specs.append(right_cap)

        # Verify every single one of the N bonds is accounted for exactly once
        n_e = sum(1 if op[0] == "endcap" else 2 for op in self.layer_E_specs)
        n_o = sum(1 if op[0] == "endcap" else 2 for op in self.layer_O_specs)
        if n_e + n_o != self.N:
            raise RuntimeError(f"Bond partition error: {n_e} + {n_o} != {self.N}")

        # Precompute Trotter stage weights and exponential gate matrices (stored as 16x16 contiguous float64)
        h_sub = self.dt / self.substeps
        if self.trotter_order == 2:
            self._stage_weights = (1.0,)
        else:
            p4 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
            w0 = 1.0 - 4.0 * p4
            self._stage_weights = (p4, p4, w0, p4, p4)

        self._g1_half: dict[float, list[np.ndarray]] = {}
        self._layer_E_half: dict[float, list[tuple]] = {}
        self._layer_E_full: dict[float, list[tuple]] = {}
        self._layer_O_full: dict[float, list[tuple]] = {}

        def _exp_layer(specs: list[tuple], tau: float) -> list[tuple]:
            compiled = []
            for op in specs:
                if op[0] == "endcap":
                    compiled.append(("endcap", op[1], np.ascontiguousarray(la.expm(tau * op[2]))))
                else:
                    compiled.append((
                        "bridge",
                        op[1],
                        np.ascontiguousarray(la.expm(tau * op[2])),
                        np.ascontiguousarray(la.expm(tau * op[3])),
                    ))
            return compiled

        for w in set(self._stage_weights):
            dt_w = w * h_sub
            self._g1_half[w] = [np.ascontiguousarray(la.expm(0.5 * dt_w * L1)) for L1 in self.L1_pos]
            self._layer_E_half[w] = _exp_layer(self.layer_E_specs, 0.5 * dt_w)
            self._layer_E_full[w] = _exp_layer(self.layer_E_specs, dt_w)
            self._layer_O_full[w] = _exp_layer(self.layer_O_specs, dt_w)

    def init_product_state(self, r0: np.ndarray) -> list[np.ndarray]:
        r0 = np.asarray(r0, dtype=np.float64)
        if r0.shape != (self.N, 3):
            raise ValueError(f"Expected r0 shape ({self.N}, 3), got {r0.shape}")
        inv_s2 = 1.0 / _SQRT2
        tensors: list[np.ndarray] = []
        for pos in range(self.N):
            site = self.order[pos]
            vec = np.array(
                [inv_s2, inv_s2 * r0[site, 0], inv_s2 * r0[site, 1], inv_s2 * r0[site, 2]],
                dtype=np.float64,
            )
            tensors.append(vec.reshape(1, 4, 1))
        return tensors

    @staticmethod
    def _apply_1site(tensors: list[np.ndarray], gates_1: Sequence[np.ndarray]) -> None:
        for p in range(len(tensors)):
            t = tensors[p]  # (chiL, 4, chiR)
            chiL, _, chiR = t.shape
            # (4, 4) @ (4, chiL*chiR) via transpose -> fast BLAS dgemm
            mat = t.transpose(1, 0, 2).reshape(4, chiL * chiR)
            out = gates_1[p] @ mat
            tensors[p] = out.reshape(4, chiL, chiR).transpose(1, 0, 2)

    def _svd_split(self, mat: np.ndarray, chiL: int, chiR: int, direction: str) -> tuple[np.ndarray, np.ndarray, float]:
        """Truncated SVD of (chiL*4, 4*chiR) matrix."""
        U, S, Vt = np.linalg.svd(mat, full_matrices=False)
        norm_sq = float(np.dot(S, S))
        if norm_sq <= 0.0:
            raise RuntimeError("MPDO state collapsed to zero norm during SVD.")
        keep = min(len(S), self.chi_max)
        if self.svd_cutoff > 0.0:
            rel_mask = S[:keep] > self.svd_cutoff * S[0]
            keep = max(1, int(np.sum(rel_mask)))
        trunc_err = 0.0
        if keep < len(S):
            disc_sq = float(np.dot(S[keep:], S[keep:]))
            trunc_err = math.sqrt(disc_sq / norm_sq)
        U = U[:, :keep]
        S = S[:keep]
        Vt = Vt[:keep, :]
        if direction == "R":
            A = U.reshape(chiL, 4, keep)
            B = (S[:, None] * Vt).reshape(keep, 4, chiR)
        else:
            A = (U * S[None, :]).reshape(chiL, 4, keep)
            B = Vt.reshape(keep, 4, chiR)
        return A, B, trunc_err

    def _apply_adjacent_gate(self, tensors: list[np.ndarray], p: int, gate16: np.ndarray, direction: str) -> float:
        """Apply 16x16 gate on adjacent positions (p, p+1) using pure BLAS matrix multiplications."""
        A, B = tensors[p], tensors[p + 1]
        chiL, _, chiM = A.shape
        _, _, chiR = B.shape
        # Contract A (chiL*4, chiM) @ B (chiM, 4*chiR) -> (chiL, 4, 4, chiR)
        theta = (A.reshape(chiL * 4, chiM) @ B.reshape(chiM, 4 * chiR)).reshape(chiL, 16, chiR)
        # Apply gate16 (16_out, 16_in) -> (16_out, chiL*chiR) -> (chiL, 4, 4, chiR)
        theta_t = theta.transpose(1, 0, 2).reshape(16, chiL * chiR)
        out_t = (gate16 @ theta_t).reshape(4, 4, chiL, chiR).transpose(2, 0, 1, 3)
        A_new, B_new, err = self._svd_split(out_t.reshape(chiL * 4, 4 * chiR), chiL, chiR, direction)
        tensors[p], tensors[p + 1] = A_new, B_new
        return err

    def _apply_swap(self, tensors: list[np.ndarray], p: int, direction: str) -> float:
        """Apply exact physical SWAP on adjacent positions (p, p+1) using pure BLAS."""
        A, B = tensors[p], tensors[p + 1]
        chiL, _, chiM = A.shape
        _, _, chiR = B.shape
        theta = (A.reshape(chiL * 4, chiM) @ B.reshape(chiM, 4 * chiR)).reshape(chiL, 4, 4, chiR)
        # Swap physical indices 1 and 2
        swapped = theta.transpose(0, 2, 1, 3).reshape(chiL * 4, 4 * chiR)
        A_new, B_new, err = self._svd_split(swapped, chiL, chiR, direction)
        tensors[p], tensors[p + 1] = A_new, B_new
        return err

    @staticmethod
    def _canonicalize_to(tensors: list[np.ndarray], center: int, target: int) -> int:
        """Move orthogonality center via QR (exact, zero truncation)."""
        while center < target:
            t = tensors[center]
            chiL, _, chiR = t.shape
            Q, R = np.linalg.qr(t.reshape(chiL * 4, chiR), mode="reduced")
            k = Q.shape[1]
            tensors[center] = Q.reshape(chiL, 4, k)
            nxt = tensors[center + 1]
            _, _, nR = nxt.shape
            tensors[center + 1] = (R @ nxt.reshape(chiR, 4 * nR)).reshape(k, 4, nR)
            center += 1
        while center > target:
            t = tensors[center]
            chiL, _, chiR = t.shape
            Q, R = np.linalg.qr(t.reshape(chiL, 4 * chiR).T, mode="reduced")
            k = Q.shape[1]
            tensors[center] = Q.T.reshape(k, 4, chiR)
            prv = tensors[center - 1]
            pL, _, _ = prv.shape
            tensors[center - 1] = (prv.reshape(pL * 4, chiL) @ R.T).reshape(pL, 4, k)
            center -= 1
        return center

    def _apply_layer(self, tensors: list[np.ndarray], compiled_layer: list[tuple], center: int, reverse: bool) -> tuple[float, int]:
        """Apply all disjoint operations in one brickwork layer, sweeping L->R or R->L."""
        max_err = 0.0
        ops = reversed(compiled_layer) if reverse else compiled_layer
        for op in ops:
            if op[0] == "endcap":
                p = op[1]
                if not reverse:
                    center = self._canonicalize_to(tensors, center, p)
                    err = self._apply_adjacent_gate(tensors, p, op[2], direction="R")
                    center = p + 1
                else:
                    center = self._canonicalize_to(tensors, center, p + 1)
                    err = self._apply_adjacent_gate(tensors, p, op[2], direction="L")
                    center = p
                if err > max_err:
                    max_err = err
            else:
                # Bridge on (p0, p0+1, p0+2, p0+3):
                # 1. swap(p0+1, p0+2) -> brings top_k,top_{k+1} to (p0,p0+1) and bot_k,bot_{k+1} to (p0+2,p0+3)
                # 2. gate_top(p0, p0+1) and gate_bot(p0+2, p0+3)
                # 3. swap(p0+1, p0+2) back
                p0, g_top, g_bot = op[1], op[2], op[3]
                if not reverse:
                    center = self._canonicalize_to(tensors, center, p0 + 1)
                    e1 = self._apply_swap(tensors, p0 + 1, direction="L")       # center at p0+1
                    e2 = self._apply_adjacent_gate(tensors, p0, g_top, direction="R")  # center at p0+1
                    center = self._canonicalize_to(tensors, p0 + 1, p0 + 2)
                    e3 = self._apply_adjacent_gate(tensors, p0 + 2, g_bot, direction="L")  # center at p0+2
                    e4 = self._apply_swap(tensors, p0 + 1, direction="R")       # center at p0+2
                    center = p0 + 2
                else:
                    center = self._canonicalize_to(tensors, center, p0 + 2)
                    e1 = self._apply_swap(tensors, p0 + 1, direction="R")       # center at p0+2
                    e2 = self._apply_adjacent_gate(tensors, p0 + 2, g_bot, direction="L")  # center at p0+2
                    center = self._canonicalize_to(tensors, p0 + 2, p0 + 1)
                    e3 = self._apply_adjacent_gate(tensors, p0, g_top, direction="R")  # center at p0+1
                    e4 = self._apply_swap(tensors, p0 + 1, direction="L")       # center at p0+1
                    center = p0 + 1
                max_err = max(max_err, e1, e2, e3, e4)
        return max_err, center

    def _strang_stage(self, tensors: list[np.ndarray], w: float, center: int) -> tuple[float, int, int, int]:
        """One symmetric 2nd-order Strang stage:
            E(tau/2) -> 1-site(tau/2) -> O(tau) -> 1-site(tau/2) -> E(tau/2).
        """
        e1, center = self._apply_layer(tensors, self._layer_E_half[w], center, reverse=False)
        self._apply_1site(tensors, self._g1_half[w])
        # After 1-site non-unitary dissipation, recanonicalize before Layer O SVD
        center = self._canonicalize_to(tensors, 0, self.N - 1)
        e2, center = self._apply_layer(tensors, self._layer_O_full[w], center, reverse=True)
        self._apply_1site(tensors, self._g1_half[w])
        center = self._canonicalize_to(tensors, self.N - 1, 0)
        e3, center = self._apply_layer(tensors, self._layer_E_half[w], center, reverse=False)
        max_bd = max(t.shape[2] for t in tensors[:-1])
        total_floats = sum(int(t.size) for t in tensors)
        return max(e1, e2, e3), center, max_bd, total_floats

    def _run_substeps_order2(self, tensors: list[np.ndarray], center: int) -> tuple[float, int, int, int]:
        """Execute self.substeps of 2nd-order Strang with merged interior Layer E full steps!"""
        w = 1.0
        max_err = 0.0
        max_bd = 1
        peak_fl = 0

        # Opening half-step E(h/2)
        e, center = self._apply_layer(tensors, self._layer_E_half[w], center, reverse=False)
        max_err = max(max_err, e)

        for s_idx in range(self.substeps):
            self._apply_1site(tensors, self._g1_half[w])
            center = self._canonicalize_to(tensors, 0, self.N - 1)
            e_o, center = self._apply_layer(tensors, self._layer_O_full[w], center, reverse=True)
            self._apply_1site(tensors, self._g1_half[w])
            center = self._canonicalize_to(tensors, self.N - 1, 0)
            if s_idx < self.substeps - 1:
                # Merged interior full step E(h/2) * E(h/2) = E(h)!
                e_e, center = self._apply_layer(tensors, self._layer_E_full[w], center, reverse=False)
            else:
                # Closing half-step E(h/2)
                e_e, center = self._apply_layer(tensors, self._layer_E_half[w], center, reverse=False)
            max_err = max(max_err, e_o, e_e)
            bd = max(t.shape[2] for t in tensors[:-1])
            fl = sum(int(t.size) for t in tensors)
            if bd > max_bd:
                max_bd = bd
            if fl > peak_fl:
                peak_fl = fl
        return max_err, center, max_bd, peak_fl

    def measure_marginals(self, tensors: list[np.ndarray]) -> tuple[float, np.ndarray, float]:
        """Compute global trace Tr(rho), single-site Bloch vectors, and adjacent 2-site min eigenvalue."""
        N = self.N
        L: list[np.ndarray] = [None] * N  # type: ignore[list-item]
        vec = np.array([1.0], dtype=np.float64)
        for p in range(N):
            L[p] = vec
            vec = vec @ (_SQRT2 * tensors[p][:, 0, :])
        tr_val = float(vec[0])

        R: list[np.ndarray] = [None] * N  # type: ignore[list-item]
        vec_r = np.array([1.0], dtype=np.float64)
        for p in range(N - 1, -1, -1):
            R[p] = vec_r
            vec_r = (_SQRT2 * tensors[p][:, 0, :]) @ vec_r

        bloch = np.empty((N, 3), dtype=np.float64)
        for p in range(N):
            site = self.order[p]
            # L[p] (chiL,) @ tensors[p] (chiL, 4, chiR) @ R[p] (chiR,)
            t = tensors[p]
            v = (L[p] @ t.reshape(t.shape[0], 4 * t.shape[2])).reshape(4, t.shape[2]) @ R[p]
            bloch[site, :] = _SQRT2 * v[1:4]

        # 2-site reduced density matrices on adjacent end-cap bonds (0, 1) and (N-2, N-1)
        min_eig_2s = 1.0
        for p_adj in (0, N - 2):
            A = tensors[p_adj]
            B = tensors[p_adj + 1]
            # Left-contracted A: (4, chiM)
            LA = (L[p_adj] @ A.reshape(A.shape[0], 4 * A.shape[2])).reshape(4, A.shape[2])
            # Right-contracted B: (chiM, 4)
            BR = (B.reshape(B.shape[0] * 4, B.shape[2]) @ R[p_adj + 1]).reshape(B.shape[0], 4)
            c2 = (LA @ BR).reshape(16)
            rho2 = np.tensordot(c2, _PAULI2, axes=([0], [0]))
            if abs(tr_val) > 1e-12:
                rho2 = rho2 / tr_val
            eigs = np.linalg.eigvalsh(0.5 * (rho2 + rho2.conj().T))
            min_eig_2s = min(min_eig_2s, float(eigs[0]))
        return tr_val, bloch, min_eig_2s

    def rollout(self, r0: np.ndarray, steps: int = 40) -> MPDOResult:
        t0 = time.perf_counter()
        tensors = self.init_product_state(r0)
        center = 0

        bloch_hist = np.empty((steps + 1, self.N, 3), dtype=np.float64)
        bloch_norm_hist = np.empty((steps + 1, self.N, 3), dtype=np.float64)
        trace_hist = np.empty(steps + 1, dtype=np.float64)

        tr0, b0, min_eig_2s = self.measure_marginals(tensors)
        trace_hist[0] = tr0
        bloch_hist[0] = b0
        bloch_norm_hist[0] = b0 / tr0

        max_trunc = 0.0
        max_bd = 1
        peak_floats = sum(int(t.size) for t in tensors)

        for step_idx in range(1, steps + 1):
            if self.trotter_order == 2:
                err, center, bd, fl = self._run_substeps_order2(tensors, center)
                max_trunc = max(max_trunc, err)
                max_bd = max(max_bd, bd)
                peak_floats = max(peak_floats, fl)
            else:
                for _ in range(self.substeps):
                    for w in self._stage_weights:
                        err, center, bd, fl = self._strang_stage(tensors, w, center)
                        max_trunc = max(max_trunc, err)
                        max_bd = max(max_bd, bd)
                        peak_floats = max(peak_floats, fl)

            tr_t, b_t, e2_t = self.measure_marginals(tensors)
            if not (np.isfinite(tr_t) and np.all(np.isfinite(b_t))):
                raise RuntimeError(f"Non-finite MPDO readout at step {step_idx}")
            trace_hist[step_idx] = tr_t
            bloch_hist[step_idx] = b_t
            bloch_norm_hist[step_idx] = b_t / tr_t if abs(tr_t) > 1e-12 else b_t
            if e2_t < min_eig_2s:
                min_eig_2s = e2_t

        elapsed = time.perf_counter() - t0
        b_post = bloch_hist[1:]
        tr_post = trace_hist[1:, None]
        norms_post = np.linalg.norm(b_post, axis=-1)
        min_eigs = 0.5 * (tr_post - norms_post)
        min_eig_local = float(np.min(min_eigs))
        neg_local = float(max(0.0, -min_eig_local))
        neg_2s = float(max(0.0, -min_eig_2s))
        trace_dev_max = float(np.max(np.abs(trace_hist - 1.0)))

        norms_norm_post = np.linalg.norm(bloch_norm_hist[1:], axis=-1)
        invalid_bloch_frac = float(np.mean(norms_norm_post > 1.0 + 1e-6))
        trace_viol_frac = float(np.mean(np.abs(trace_hist[1:] - 1.0) > 1e-6))

        return MPDOResult(
            bloch=bloch_hist,
            bloch_normalized=bloch_norm_hist,
            trace_vals=trace_hist,
            trace_dev_max=trace_dev_max,
            min_eig_local=min_eig_local,
            neg_eig_local_max=neg_local,
            min_eig_2site=min_eig_2s,
            neg_eig_2site_max=neg_2s,
            invalid_bloch_frac=invalid_bloch_frac,
            trace_viol_frac=trace_viol_frac,
            max_trunc_err_step=max_trunc,
            max_bond_dim_used=max_bd,
            peak_state_floats=peak_floats,
            elapsed_seconds=elapsed,
        )


def simulate_lindblad_exact_sparse_rk4(
    sysd: dict,
    r0: np.ndarray,
    dt: float = 0.25,
    steps: int = 40,
    substeps: int = 20,
) -> np.ndarray:
    """Exact full-density-matrix Lindblad RK4 reference for small rings (N = 4, 6, 8)."""
    N = int(len(sysd["J"]))
    if N > 8:
        raise ValueError(f"Exact full-density solver restricted to N <= 8, got N={N}")
    I2 = sp.eye(2, format="csr", dtype=np.complex128)
    P_csr = [sp.csr_matrix(_SX), sp.csr_matrix(_SY), sp.csr_matrix(_SZ)]
    P_arr = [_SX, _SY, _SZ]

    def site_op(op: sp.csr_matrix, i: int) -> sp.csr_matrix:
        res = op if i == 0 else I2
        for k in range(1, N):
            res = sp.kron(res, op if k == i else I2, format="csr")
        return res

    S = [[0.5 * site_op(p, i) for p in P_csr] for i in range(N)]
    dim = 1 << N
    H = sp.csr_matrix((dim, dim), dtype=np.complex128)
    for i in range(N):
        j = (i + 1) % N
        for a in range(3):
            H = H + float(sysd["h"][i][a]) * S[i][a]
            for b in range(3):
                val = float(sysd["R"][i][a, b])
                if abs(val) > 1e-14:
                    H = H + float(sysd["J"][i]) * val * (S[i][a] @ S[j][b])

    Ls = []
    for i in range(N):
        n_vec = np.asarray(sysd["n"][i], dtype=np.float64)
        n_vec = n_vec / np.linalg.norm(n_vec)
        nm = n_vec[0] * _SX + n_vec[1] * _SY + n_vec[2] * _SZ
        _, v = np.linalg.eigh(nm)
        lower = sp.csr_matrix(np.outer(v[:, 0], v[:, 1].conj()))
        Ls.append(math.sqrt(float(sysd["g"][i])) * site_op(lower, i))
    L_dags = [L.conj().T.tocsr() for L in Ls]
    LdagL = sum((Ld @ L for Ld, L in zip(L_dags, Ls)), sp.csr_matrix((dim, dim), dtype=np.complex128))
    K_eff = -1j * H - 0.5 * LdagL
    K_eff_dag = K_eff.conj().T.tocsr()

    rho = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for i in range(N):
        rho_i = 0.5 * (_I2 + r0[i, 0] * _SX + r0[i, 1] * _SY + r0[i, 2] * _SZ)
        rho = np.kron(rho, rho_i)

    def rhs(r: np.ndarray) -> np.ndarray:
        out = K_eff @ r + r @ K_eff_dag
        for L, Ld in zip(Ls, L_dags):
            out += L @ r @ Ld
        return out

    def extract_bloch(r: np.ndarray) -> np.ndarray:
        b = np.empty((N, 3), dtype=np.float64)
        for i in range(N):
            a_sz, c_sz = 1 << i, 1 << (N - 1 - i)
            r6 = r.reshape(a_sz, 2, c_sz, a_sz, 2, c_sz)
            rho_i = np.einsum("apcaqc->pq", r6)
            for k in range(3):
                b[i, k] = float(np.real(np.trace(P_arr[k] @ rho_i)))
        return b

    traj = np.empty((steps + 1, N, 3), dtype=np.float64)
    traj[0] = extract_bloch(rho)
    h_sub = dt / substeps
    for s_idx in range(1, steps + 1):
        for _ in range(substeps):
            k1 = rhs(rho)
            k2 = rhs(rho + 0.5 * h_sub * k1)
            k3 = rhs(rho + 0.5 * h_sub * k2)
            k4 = rhs(rho + h_sub * k3)
            rho = rho + (h_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[s_idx] = extract_bloch(rho)
    return traj


def run_exact_crosscheck() -> dict:
    """Verify FoldedRingMPDO against exact full density-matrix evolution at N=4 and N=6 to < 1e-10."""
    import sys
    from pathlib import Path

    code_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(code_dir))
    import p3gqin as p3  # noqa: E402

    rng = np.random.default_rng(20261213)
    report: dict[str, dict] = {}
    for N, chi_full, steps in [(4, 16, 12), (6, 64, 8)]:
        sysd = p3.sample_system(rng, N)
        r0 = p3.unit(rng, N)
        exact = simulate_lindblad_exact_sparse_rk4(sysd, r0, dt=0.25, steps=steps, substeps=200)

        solver_exact = FoldedRingMPDO(sysd, chi_max=chi_full, dt=0.25, substeps=22, trotter_order=4, svd_cutoff=0.0)
        res_exact = solver_exact.rollout(r0, steps=steps)
        max_bloch_err = float(np.max(np.abs(res_exact.bloch - exact)))
        max_td_err = float(np.max(0.5 * np.linalg.norm(res_exact.bloch - exact, axis=-1)))

        Q = np.array([p3.haar_so3(rng) for _ in range(N)])
        sysg, r0g = p3.gauge(sysd, r0, Q)
        s_orig = FoldedRingMPDO(sysd, chi_max=16, dt=0.25, substeps=2, trotter_order=2)
        s_rot = FoldedRingMPDO(sysg, chi_max=16, dt=0.25, substeps=2, trotter_order=2)
        res_o = s_orig.rollout(r0, steps=steps)
        res_g = s_rot.rollout(r0g, steps=steps)
        rot_back = np.einsum("nab,tnb->tna", Q, res_o.bloch)
        gauge_err = float(np.max(0.5 * np.linalg.norm(res_g.bloch - rot_back, axis=-1)))

        chi_errs = {}
        for chi in [8, 16, 32]:
            if chi > chi_full:
                continue
            sc = FoldedRingMPDO(sysd, chi_max=chi, dt=0.25, substeps=2, trotter_order=2)
            rc = sc.rollout(r0, steps=steps)
            chi_errs[f"chi_{chi}"] = {
                "mean_td": float(np.mean(0.5 * np.linalg.norm(rc.bloch_normalized[1:] - exact[1:], axis=-1))),
                "trace_dev_max": rc.trace_dev_max,
                "neg_eig_local_max": rc.neg_eig_local_max,
                "neg_eig_2site_max": rc.neg_eig_2site_max,
                "elapsed_s": rc.elapsed_seconds,
            }

        report[f"N{N}"] = {
            "N": N,
            "chi_full": chi_full,
            "steps_checked": steps,
            "max_bloch_abs_err_full_chi_order4": max_bloch_err,
            "max_trace_dist_err_full_chi_order4": max_td_err,
            "pass_lt_1e10": bool(max_td_err < 1e-10 and max_bloch_err < 1e-10),
            "trace_dev_full_chi": res_exact.trace_dev_max,
            "gauge_equiv_err_chi16": gauge_err,
            "fast_order2_sub2_vs_exact": chi_errs,
        }
        print(
            f"[CROSSCHECK N={N}] full-chi(={chi_full}) max_bloch_err={max_bloch_err:.3e}, "
            f"max_td_err={max_td_err:.3e}, PASS(<1e-10)={report[f'N{N}']['pass_lt_1e10']}, "
            f"gauge_equiv_chi16={gauge_err:.3e}",
            flush=True,
        )
        for ck, cv in chi_errs.items():
            print(
                f"    {ck}: mean_td={cv['mean_td']:.5e}, tr_dev={cv['trace_dev_max']:.2e}, "
                f"neg_1s={cv['neg_eig_local_max']:.2e}, neg_2s={cv['neg_eig_2site_max']:.2e}, t={cv['elapsed_s']:.3f}s",
                flush=True,
            )
    return report


if __name__ == "__main__":
    import json
    from pathlib import Path

    rep = run_exact_crosscheck()
    out_path = Path(__file__).resolve().parents[1] / "results" / "mpdo_exact_crosscheck.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for k, v in rep.items():
        if not v["pass_lt_1e10"]:
            raise SystemExit(f"FAIL: {k} exceeded 1e-10 tolerance: {v}")
    print("ALL MPDO EXACT CROSSCHECKS PASSED (< 1e-10)!")
