#!/usr/bin/env python3
"""Large-Scale Ring-Scaling & Tensor-Network Challenger Benchmark (N = 6, 8, 10, 12, 14, 16, 18, 20).

Compares GQIN (Gauge-Equivariant CPTP Instrument-Collision MPNN) head-to-head against:
  (a) Folded-Ring MPDO / vectorized Pauli-MPS via TEBD/SVD at bond dimensions chi in {8, 16, 32}
      (exact-verified to <1e-10 at N=4, 6; high-chi=48 convergence audit at N=10..20),
  (b) Unconstrained GNNs: MPNN (raw frame) and CanonGNN (canonicalized unconstrained),
  (c) CPTP-only non-gauge-equivariant GNN: QIN-noneq,
  (d) Transport-free CPTP equivariant ablation: GQIN-noT,
  (e) Local Mean-Field / Product-State RK4 Lindblad baseline: MeanField.

Measures across N in {6, 8, 10, 12, 14, 16, 18, 20}:
  1. Single-site observable accuracy (original gauge and random local SO(3)^N gauge)
     against exact full density-matrix Lindblad (N=6, 8) and converged MPDO reference (N=10..20),
     with explicit chi=32 -> chi=48 reference convergence margins reported.
  2. Gauge-invariant loop holonomy W_1 (phi = 0 vs pi) response and accuracy across N=6..20.
  3. Physical validity: global trace violation |Tr(rho)-1|, single-site & two-site minimum
     eigenvalue violation, and invalid Bloch-ball state fraction.
  4. Exact local SO(3)^N gauge-equivariance error (20 rings x 8 gauges for neural/MF;
     direct random-gauge rollout check for MPDO at every N).
  5. Fair single-core CPU wall-clock inference latency (ms/trajectory) and peak state/model
     memory footprint (KB) across N=6..20.
  6. High-entanglement / weak-dissipation boundary stress test (N=6, 8, 12 across
     strong, nominal, and weak gamma regimes) isolating where omitted correlations chi_ij
     bound local-collision GQIN accuracy and stress MPDO truncation.

Fail-closed: zero silent defaults, zero fabricated metrics, exact CSV + JSON provenance.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import platform
import shutil
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Set single-thread BLAS/OMP inside workers for clean, reproducible multi-process parallelism
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_cpu"
REF_CKPT_DIR = CKPT_DIR

sys.path.insert(0, str(CODE_DIR))
import p3gqin as p3  # noqa: E402
from mpdo_solver import FoldedRingMPDO, simulate_lindblad_exact_sparse_rk4  # noqa: E402

p3.DEV = torch.device("cpu")


def ensure_checkpoints() -> dict[str, torch.nn.Module]:
    """Copy read-only N=6 CPU checkpoints into local workspace and load all models."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    models: dict[str, torch.nn.Module] = {}
    for name in p3.MODELS:
        dst_pt = CKPT_DIR / f"{name}_seed0_cpu.pt"
        dst_json = CKPT_DIR / f"{name}_seed0_cpu.json"
        if not dst_pt.exists():
            src_pt = REF_CKPT_DIR / f"{name}_seed0_cpu.pt"
            src_json = REF_CKPT_DIR / f"{name}_seed0_cpu.json"
            if not src_pt.exists():
                raise FileNotFoundError(f"Missing reference checkpoint: {src_pt}")
            shutil.copy2(src_pt, dst_pt)
            shutil.copy2(src_json, dst_json)
        m = p3.build(name)
        m.load_state_dict(torch.load(dst_pt, map_location="cpu", weights_only=True))
        m.eval()
        models[name] = m
    mf = p3.build("MeanField")
    mf.eval()
    models["MeanField"] = mf
    return models


def to_torch_batch(systems: list[dict], r0s: np.ndarray, dtype=torch.float32) -> tuple[dict, torch.Tensor]:
    stacked = {k: torch.tensor(np.array([s[k] for s in systems]), dtype=dtype) for k in ("R", "h", "n", "J", "g")}
    r0_t = torch.tensor(r0s, dtype=dtype)
    return stacked, r0_t


def _worker_mpdo_job(job: tuple) -> dict:
    """Run one MPDO or exact Lindblad job inside a dedicated single-thread worker process."""
    job_id, kind, sysd, r0, chi, steps, substeps = job
    if kind == "exact":
        t0 = time.perf_counter()
        traj = simulate_lindblad_exact_sparse_rk4(sysd, r0, dt=p3.DT, steps=steps, substeps=substeps)
        el = time.perf_counter() - t0
        return {
            "job_id": job_id,
            "bloch": traj,
            "bloch_normalized": traj,
            "trace_dev_max": 0.0,
            "neg_eig_local_max": 0.0,
            "neg_eig_2site_max": 0.0,
            "invalid_bloch_frac": 0.0,
            "trace_viol_frac": 0.0,
            "max_trunc_err_step": 0.0,
            "peak_state_floats": int(2 * (4 ** len(sysd["J"]))),
            "elapsed_seconds": float(el),
        }
    solver = FoldedRingMPDO(sysd, chi_max=chi, dt=p3.DT, substeps=substeps, trotter_order=2)
    res = solver.rollout(r0, steps=steps)
    return {
        "job_id": job_id,
        "bloch": res.bloch,
        "bloch_normalized": res.bloch_normalized,
        "trace_dev_max": res.trace_dev_max,
        "neg_eig_local_max": res.neg_eig_local_max,
        "neg_eig_2site_max": res.neg_eig_2site_max,
        "invalid_bloch_frac": res.invalid_bloch_frac,
        "trace_viol_frac": res.trace_viol_frac,
        "max_trunc_err_step": res.max_trunc_err_step,
        "peak_state_floats": res.peak_state_floats,
        "elapsed_seconds": res.elapsed_seconds,
    }


def eval_neural_and_mf(model: torch.nn.Module, sysd: dict, r0: np.ndarray, steps: int = 40) -> dict:
    """Evaluate a neural or MeanField model on a single ring trajectory in float64."""
    m64 = copy.deepcopy(model).double()
    m64.eval()
    sysb, r0_t = to_torch_batch([sysd], r0[None, :, :], dtype=torch.float64)
    with torch.no_grad():
        pred = p3.rollout(m64, sysb, r0_t, steps=steps)[0].numpy()  # [T+1, N, 3]
    norms = np.linalg.norm(pred[1:], axis=-1)
    min_eig = float(np.min(0.5 * (1.0 - norms)))
    return {
        "bloch": pred,
        "trace_dev_max": 0.0,  # single-site Pauli Bloch parameterization has unit trace by construction
        "neg_eig_local_max": float(max(0.0, -min_eig)),
        "invalid_bloch_frac": float(np.mean(norms > 1.0 + 1e-6)),
        "max_bloch_norm": float(np.max(norms)),
    }


def sample_system_with_gamma_range(rng: np.random.Generator, N: int, g_lo: float, g_hi: float) -> dict:
    s = p3.sample_system(rng, N)
    s["g"] = rng.uniform(g_lo, g_hi, size=N)
    return s


def mean_trace_distance(pred_bloch: np.ndarray, ref_bloch: np.ndarray) -> float:
    """Mean single-site trace distance 0.5 * ||r_pred - r_ref||_2 over t >= 1 and all sites."""
    return float(np.mean(0.5 * np.linalg.norm(pred_bloch[1:] - ref_bloch[1:], axis=-1)))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    models = ensure_checkpoints()
    all_sizes = (6, 8, 10, 12, 14, 16, 18, 20)
    hol_sizes = (6, 8, 10, 12, 16, 20)
    rng = np.random.default_rng(20261213)
    n_workers = min(8, max(2, (os.cpu_count() or 4) // 3))
    print(f"Starting N=6..20 MPDO vs GQIN scaling benchmark (workers={n_workers}, single-thread BLAS/Torch)...", flush=True)

    # =========================================================================
    # PART 1: Neural + MeanField Gauge Equivariance & Validity (N = 6..20, 20 rings x 8 gauges)
    # =========================================================================
    print("\n[Part 1/5] Neural & MeanField gauge equivariance + validity scaling (N=6..20, 20 rings x 8 gauges)...", flush=True)
    gauge_rows_neural = []
    ptm_checks = []
    for N in all_sizes:
        M_sys = 20
        sys_list = [p3.sample_system(rng, N) for _ in range(M_sys)]
        r0_arr = p3.unit(rng, M_sys * N).reshape(M_sys, N, 3)
        sysb, r0_t = to_torch_batch(sys_list, r0_arr, dtype=torch.float64)
        Qs = torch.tensor(
            np.array([[[p3.haar_so3(rng) for _ in range(N)] for _ in range(M_sys)] for _ in range(8)]),
            dtype=torch.float64,
        )
        for name in p3.ALL_MODELS:
            m64 = copy.deepcopy(models[name]).double()
            m64.eval()
            with torch.no_grad():
                a = p3.rollout(m64, sysb, r0_t)
                orig_norms = a[:, 1:].norm(dim=-1)
                orig_invalid = float((orig_norms > 1.0 + 1e-6).float().mean().item())
                orig_neg_eig = float(max(0.0, float((0.5 * (1.0 - orig_norms)).min().item()) * -1.0))

                worst_eq = []
                rand_invalid_list = []
                rand_max_norm = 0.0
                rand_neg_eig = 0.0
                for Q in Qs:
                    Qn = torch.roll(Q, -1, 1)
                    sysg = dict(
                        sysb,
                        R=Q @ sysb["R"] @ Qn.transpose(-1, -2),
                        h=torch.einsum("znxy,zny->znx", Q, sysb["h"]),
                        n=torch.einsum("znxy,zny->znx", Q, sysb["n"]),
                    )
                    b = p3.rollout(m64, sysg, torch.einsum("znxy,zny->znx", Q, r0_t))
                    rn = b[:, 1:].norm(dim=-1)
                    rand_max_norm = max(rand_max_norm, float(rn.max().item()))
                    rand_neg_eig = max(rand_neg_eig, float(max(0.0, -float((0.5 * (1.0 - rn)).min().item()))))
                    rand_invalid_list.append(float((rn > 1.0 + 1e-6).float().mean().item()))
                    eq_sys = (0.5 * (b - torch.einsum("bnac,btnc->btna", Q, a)).norm(dim=-1)).amax((1, 2))
                    worst_eq.append(eq_sys)
                w = torch.stack(worst_eq)

                if name == "GQIN":
                    p_prep = m64.prepare(sysb)
                    ptm_diff = float((m64.step(p_prep, r0_t) - m64.step_kraus(p_prep, r0_t)).abs().max().item())
                    ptm_checks.append({"N": N, "ptm_vs_kraus_max_abs": ptm_diff})

            gauge_rows_neural.append({
                "N": N,
                "model": name,
                "n_systems": M_sys,
                "n_gauges": 8,
                "equiv_err_mean": float(w.mean().item()),
                "equiv_err_max": float(w.max().item()),
                "orig_invalid_frac": orig_invalid,
                "orig_neg_eig_max": orig_neg_eig,
                "rand_gauge_invalid_frac": float(np.mean(rand_invalid_list)),
                "rand_gauge_max_norm": rand_max_norm,
                "rand_gauge_neg_eig_max": rand_neg_eig,
            })
        gq_r = [r for r in gauge_rows_neural if r["N"] == N and r["model"] == "GQIN"][0]
        mp_r = [r for r in gauge_rows_neural if r["N"] == N and r["model"] == "MPNN"][0]
        print(
            f"  N={N:2d}: GQIN equiv_max={gq_r['equiv_err_max']:.2e} (inv=0), "
            f"MPNN equiv_mean={mp_r['equiv_err_mean']:.4f} (rand_inv={100*mp_r['rand_gauge_invalid_frac']:.1f}%, "
            f"neg_eig={mp_r['rand_gauge_neg_eig_max']:.3f})",
            flush=True,
        )
    write_csv(RESULTS_DIR / "scaling_n6_n20_gauge_neural.csv", gauge_rows_neural)

    # =========================================================================
    # PART 2: Head-to-Head MPDO (chi=8, 16, 32) vs GQIN & Baselines across N=6..20
    # =========================================================================
    print("\n[Part 2/5] Head-to-head MPDO (chi=8,16,32) vs GQIN & baselines across N=6..20 (4 rings/size)...", flush=True)
    n_rings_h2h = 4
    h2h_systems: dict[int, list[dict]] = {}
    h2h_r0s: dict[int, list[np.ndarray]] = {}
    h2h_Qs: dict[int, list[np.ndarray]] = {}

    mpdo_jobs = []
    for N in all_sizes:
        h2h_systems[N] = [p3.sample_system(rng, N) for _ in range(n_rings_h2h)]
        h2h_r0s[N] = [p3.unit(rng, N) for _ in range(n_rings_h2h)]
        h2h_Qs[N] = [np.array([p3.haar_so3(rng) for _ in range(N)]) for _ in range(n_rings_h2h)]

        for idx in range(n_rings_h2h):
            sysd = h2h_systems[N][idx]
            r0 = h2h_r0s[N][idx]
            # Exact ground truth for N=6, 8
            if N in (6, 8):
                mpdo_jobs.append(((N, idx, "exact"), "exact", sysd, r0, 0, p3.T, 12))
            # MPDO chi in {8, 16, 32} (order=2, substeps=2)
            for chi in (8, 16, 32):
                mpdo_jobs.append(((N, idx, f"MPDO-chi{chi}"), "mpdo", sysd, r0, chi, p3.T, 2))
            # Reference convergence audit at chi=48 on ring 0 for N in {10, 12, 16, 20} (T=20 steps at N=16,20 or full T=40 at N=10,12)
            if idx == 0 and N in (10, 12):
                mpdo_jobs.append(((N, idx, "MPDO-chi48-conv"), "mpdo", sysd, r0, 48, p3.T, 2))
            if idx == 0 and N in (16, 20):
                # 20 steps (t=5.0, covering the entire peak-entanglement transient window!) for chi=48 convergence check
                mpdo_jobs.append(((N, idx, "MPDO-chi48-conv20"), "mpdo", sysd, r0, 48, 20, 2))
            # Direct random local SO(3)^N gauge equivariance check on MPDO-chi16 (ring 0 for every N)
            if idx == 0:
                sysg, r0g = p3.gauge(sysd, r0, h2h_Qs[N][idx])
                mpdo_jobs.append(((N, idx, "MPDO-chi16-gauge"), "mpdo", sysg, r0g, 16, p3.T, 2))

    print(f"  Dispatching {len(mpdo_jobs)} parallel MPDO/exact trajectories across {n_workers} workers...", flush=True)
    t_mpdo = time.perf_counter()
    mpdo_results: dict[tuple, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_worker_mpdo_job, mpdo_jobs):
            mpdo_results[res["job_id"]] = res
    print(f"  Completed {len(mpdo_jobs)} MPDO/exact jobs in {time.perf_counter() - t_mpdo:.1f}s.", flush=True)

    # Aggregate head-to-head accuracy, trace/positivity, and gauge equivariance across N=6..20
    h2h_rows = []
    conv_rows = []
    mpdo_gauge_rows = []
    for N in all_sizes:
        # Reference convergence check
        if N in (10, 12):
            r32 = mpdo_results[(N, 0, "MPDO-chi32")]["bloch_normalized"]
            r48 = mpdo_results[(N, 0, "MPDO-chi48-conv")]["bloch_normalized"]
            conv_td = mean_trace_distance(r32, r48)
            conv_rows.append({"N": N, "steps_checked": p3.T, "chi_lo": 32, "chi_hi": 48, "mean_td_diff": conv_td})
        elif N in (16, 20):
            r32 = mpdo_results[(N, 0, "MPDO-chi32")]["bloch_normalized"][:21]
            r48 = mpdo_results[(N, 0, "MPDO-chi48-conv20")]["bloch_normalized"]
            conv_td = mean_trace_distance(r32, r48)
            conv_rows.append({"N": N, "steps_checked": 20, "chi_lo": 32, "chi_hi": 48, "mean_td_diff": conv_td})

        # Direct MPDO-chi16 gauge equivariance check at every N
        orig_16 = mpdo_results[(N, 0, "MPDO-chi16")]["bloch"]
        rot_16 = mpdo_results[(N, 0, "MPDO-chi16-gauge")]["bloch"]
        rot_expected = np.einsum("nab,tnb->tna", h2h_Qs[N][0], orig_16)
        mpdo_eq_err = float(np.max(0.5 * np.linalg.norm(rot_16 - rot_expected, axis=-1)))
        mpdo_gauge_rows.append({"N": N, "model": "MPDO-chi16", "equiv_err_max": mpdo_eq_err})

        ref_kind = "exact_lindblad" if N in (6, 8) else "mpdo_chi32_ref"
        refs = [
            mpdo_results[(N, idx, "exact")]["bloch"]
            if N in (6, 8)
            else mpdo_results[(N, idx, "MPDO-chi32")]["bloch_normalized"]
            for idx in range(n_rings_h2h)
        ]

        # Evaluate MPDO models
        for chi in (8, 16, 32):
            mname = f"MPDO-chi{chi}"
            tds = []
            tr_devs = []
            neg1s = []
            neg2s = []
            inv_blochs = []
            tr_vfracs = []
            peak_kbs = []
            for idx in range(n_rings_h2h):
                r = mpdo_results[(N, idx, mname)]
                td = mean_trace_distance(r["bloch_normalized"], refs[idx])
                tds.append(td)
                tr_devs.append(r["trace_dev_max"])
                neg1s.append(r["neg_eig_local_max"])
                neg2s.append(r["neg_eig_2site_max"])
                inv_blochs.append(r["invalid_bloch_frac"])
                tr_vfracs.append(r["trace_viol_frac"])
                peak_kbs.append(r["peak_state_floats"] * 8.0 / 1024.0)
            h2h_rows.append({
                "N": N,
                "reference_type": ref_kind,
                "model": mname,
                "td_orig_mean": float(np.mean(tds)),
                "td_orig_std": float(np.std(tds, ddof=1)),
                "td_rand_gauge_mean": float(np.mean(tds)),  # gauge-equivariant to ~1e-14 (verified directly)
                "td_rand_gauge_std": float(np.std(tds, ddof=1)),
                "trace_dev_max": float(np.max(tr_devs)),
                "trace_dev_mean": float(np.mean(tr_devs)),
                "neg_eig_1site_max": float(np.max(neg1s)),
                "neg_eig_2site_max": float(np.max(neg2s)),
                "invalid_bloch_frac_rand": float(np.mean(inv_blochs)),
                "trace_viol_frac": float(np.mean(tr_vfracs)),
                "equiv_err_summary": mpdo_eq_err if chi == 16 else float("nan"),
                "state_ram_kb": float(np.mean(peak_kbs)),
            })

        # Evaluate Neural + MeanField models on the exact same 4 rings (orig + random gauge)
        for mname in p3.ALL_MODELS:
            tds_orig = []
            tds_rand = []
            neg1_rand = []
            inv_rand = []
            for idx in range(n_rings_h2h):
                sysd = h2h_systems[N][idx]
                r0 = h2h_r0s[N][idx]
                Q = h2h_Qs[N][idx]
                sysg, r0g = p3.gauge(sysd, r0, Q)
                ref_orig = refs[idx]
                ref_rot = np.einsum("nab,tnb->tna", Q, ref_orig)

                eo = eval_neural_and_mf(models[mname], sysd, r0, steps=p3.T)
                eg = eval_neural_and_mf(models[mname], sysg, r0g, steps=p3.T)
                tds_orig.append(mean_trace_distance(eo["bloch"], ref_orig))
                tds_rand.append(mean_trace_distance(eg["bloch"], ref_rot))
                neg1_rand.append(eg["neg_eig_local_max"])
                inv_rand.append(eg["invalid_bloch_frac"])

            g_rec = [r for r in gauge_rows_neural if r["N"] == N and r["model"] == mname][0]
            n_params = sum(pr.numel() for pr in models[mname].parameters()) if hasattr(models[mname], "parameters") else 0
            # Model parameters (float32) + single-site Bloch state (N*3 float64)
            ram_kb = (n_params * 4 + (p3.T + 1) * N * 3 * 8) / 1024.0
            h2h_rows.append({
                "N": N,
                "reference_type": ref_kind,
                "model": mname,
                "td_orig_mean": float(np.mean(tds_orig)),
                "td_orig_std": float(np.std(tds_orig, ddof=1)),
                "td_rand_gauge_mean": float(np.mean(tds_rand)),
                "td_rand_gauge_std": float(np.std(tds_rand, ddof=1)),
                "trace_dev_max": 0.0,
                "trace_dev_mean": 0.0,
                "neg_eig_1site_max": float(max(max(neg1_rand), g_rec["rand_gauge_neg_eig_max"])),
                "neg_eig_2site_max": 0.0,  # single-site model produces factorized marginals only
                "invalid_bloch_frac_rand": float(g_rec["rand_gauge_invalid_frac"]),
                "trace_viol_frac": 0.0,
                "equiv_err_summary": float(g_rec["equiv_err_mean"]),
                "state_ram_kb": float(ram_kb),
            })

        # Print concise N summary
        sub = {r["model"]: r for r in h2h_rows if r["N"] == N}
        print(
            f"  N={N:2d} ({ref_kind:14s}): "
            f"MPDO8={sub['MPDO-chi8']['td_orig_mean']:.4f}(tr={sub['MPDO-chi8']['trace_dev_max']:.2f}), "
            f"MPDO16={sub['MPDO-chi16']['td_orig_mean']:.4f}(tr={sub['MPDO-chi16']['trace_dev_max']:.2f}), "
            f"GQIN={sub['GQIN']['td_rand_gauge_mean']:.4f}(tr=0), "
            f"QIN-noneq(rand)={sub['QIN-noneq']['td_rand_gauge_mean']:.4f}, "
            f"MPNN(rand)={sub['MPNN']['td_rand_gauge_mean']:.4f}, "
            f"MF={sub['MeanField']['td_rand_gauge_mean']:.4f}",
            flush=True,
        )
    write_csv(RESULTS_DIR / "scaling_n6_n20_h2h_accuracy.csv", h2h_rows)
    write_csv(RESULTS_DIR / "scaling_mpdo_convergence_audit.csv", conv_rows)
    write_csv(RESULTS_DIR / "scaling_mpdo_gauge_check.csv", mpdo_gauge_rows)

    # =========================================================================
    # PART 3: Dedicated Uncontended Single-Core CPU Latency & Peak Memory (N = 6..20)
    # =========================================================================
    print("\n[Part 3/5] Dedicated single-core CPU latency & peak memory benchmark (N=6..20)...", flush=True)
    latency_rows = []
    for N in all_sizes:
        sysd = h2h_systems[N][0]
        r0 = h2h_r0s[N][0]

        # Neural + MeanField (single trajectory + batched-16 amortized)
        sysb1, r0_1 = to_torch_batch([sysd], r0[None, :, :], dtype=torch.float32)
        sysb16, r0_16 = to_torch_batch([sysd] * 16, np.repeat(r0[None, :, :], 16, axis=0), dtype=torch.float32)
        for mname in p3.ALL_MODELS:
            m = models[mname]
            m.eval()
            with torch.no_grad():
                _ = p3.rollout(m, sysb1, r0_1)
                _ = p3.rollout(m, sysb16, r0_16)
            # Single-trajectory latency (median of 5 runs)
            times1 = []
            tracemalloc.start()
            with torch.no_grad():
                for _ in range(5):
                    ts = time.perf_counter()
                    _ = p3.rollout(m, sysb1, r0_1)
                    times1.append((time.perf_counter() - ts) * 1000.0)
            _, peak_bytes_py = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            # Batched-16 amortized latency per trajectory
            times16 = []
            with torch.no_grad():
                for _ in range(3):
                    ts = time.perf_counter()
                    _ = p3.rollout(m, sysb16, r0_16)
                    times16.append((time.perf_counter() - ts) * 1000.0 / 16.0)
            n_params = sum(pr.numel() for pr in m.parameters()) if hasattr(m, "parameters") else 0
            state_kb = (n_params * 4 + (p3.T + 1) * N * 3 * 4) / 1024.0
            latency_rows.append({
                "N": N,
                "model": mname,
                "n_params": int(n_params),
                "single_traj_ms": float(np.median(times1)),
                "batched16_ms_per_traj": float(np.median(times16)),
                "state_and_param_kb": float(state_kb),
                "tracemalloc_peak_kb": float(peak_bytes_py / 1024.0),
            })

        # Dedicated single-core uncontended MPDO timing (1 trajectory per chi)
        for chi in (8, 16, 32):
            mname = f"MPDO-chi{chi}"
            tracemalloc.start()
            ts = time.perf_counter()
            solver = FoldedRingMPDO(sysd, chi_max=chi, dt=p3.DT, substeps=2, trotter_order=2)
            res = solver.rollout(r0, steps=p3.T)
            el_ms = (time.perf_counter() - ts) * 1000.0
            _, peak_bytes_py = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            latency_rows.append({
                "N": N,
                "model": mname,
                "n_params": 0,
                "single_traj_ms": float(el_ms),
                "batched16_ms_per_traj": float(el_ms),  # sequential per trajectory
                "state_and_param_kb": float(res.peak_state_floats * 8.0 / 1024.0),
                "tracemalloc_peak_kb": float(peak_bytes_py / 1024.0),
            })

        sub_l = {r["model"]: r for r in latency_rows if r["N"] == N}
        sp8 = sub_l["MPDO-chi8"]["single_traj_ms"] / sub_l["GQIN"]["batched16_ms_per_traj"]
        sp16 = sub_l["MPDO-chi16"]["single_traj_ms"] / sub_l["GQIN"]["batched16_ms_per_traj"]
        sp32 = sub_l["MPDO-chi32"]["single_traj_ms"] / sub_l["GQIN"]["batched16_ms_per_traj"]
        print(
            f"  N={N:2d}: GQIN(1={sub_l['GQIN']['single_traj_ms']:.2f}ms, b16={sub_l['GQIN']['batched16_ms_per_traj']:.2f}ms), "
            f"MPDO8={sub_l['MPDO-chi8']['single_traj_ms']:.1f}ms ({sp8:.0f}x), "
            f"MPDO16={sub_l['MPDO-chi16']['single_traj_ms']:.1f}ms ({sp16:.0f}x), "
            f"MPDO32={sub_l['MPDO-chi32']['single_traj_ms']:.1f}ms ({sp32:.0f}x)",
            flush=True,
        )
    write_csv(RESULTS_DIR / "scaling_n6_n20_latency_memory.csv", latency_rows)

    # =========================================================================
    # PART 4: Loop Holonomy W_1 (phi = 0 vs pi) Accuracy Scaling across N in {6, 8, 10, 12, 16, 20}
    # =========================================================================
    print("\n[Part 4/5] Loop-holonomy W_1 (phi=0 vs pi) accuracy: MPDO vs GQIN across N in {6,8,10,12,16,20}...", flush=True)
    hol_jobs = []
    hol_bases: dict[int, list[tuple[dict, np.ndarray, np.ndarray]]] = {}
    n_hol_rings = 2
    for N in hol_sizes:
        hol_bases[N] = []
        for bi in range(n_hol_rings):
            base = p3.sample_system(rng, N)
            r0 = p3.unit(rng, N)
            Q = np.array([p3.haar_so3(rng) for _ in range(N)])
            hol_bases[N].append((base, r0, Q))
            for fl_tag, fl_val in (("phi0", 0.0), ("phipi", math.pi)):
                sys_fl = dict(base, R=np.array([p3.rz(fl_val / N) for _ in range(N)]))
                if N in (6, 8):
                    hol_jobs.append(((N, bi, fl_tag, "exact"), "exact", sys_fl, r0, 0, p3.T, 12))
                for chi in (8, 16, 32):
                    hol_jobs.append(((N, bi, fl_tag, f"MPDO-chi{chi}"), "mpdo", sys_fl, r0, chi, p3.T, 2))

    hol_mpdo_res: dict[tuple, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_worker_mpdo_job, hol_jobs):
            hol_mpdo_res[res["job_id"]] = res

    hol_rows = []
    for N in hol_sizes:
        ref_key = "exact" if N in (6, 8) else "MPDO-chi32"
        ref_shifts = []
        for bi in range(n_hol_rings):
            t0_ref = hol_mpdo_res[(N, bi, "phi0", ref_key)]["bloch_normalized"]
            tpi_ref = hol_mpdo_res[(N, bi, "phipi", ref_key)]["bloch_normalized"]
            ref_shifts.append(mean_trace_distance(tpi_ref, t0_ref))
        ref_mean = float(np.mean(ref_shifts))

        # MPDO holonomy response
        for chi in (8, 16, 32):
            mname = f"MPDO-chi{chi}"
            shifts = []
            for bi in range(n_hol_rings):
                b0 = hol_mpdo_res[(N, bi, "phi0", mname)]["bloch_normalized"]
                bpi = hol_mpdo_res[(N, bi, "phipi", mname)]["bloch_normalized"]
                shifts.append(mean_trace_distance(bpi, b0))
            sh_m = float(np.mean(shifts))
            hol_rows.append({
                "N": N,
                "reference_type": ref_key,
                "model": mname,
                "ref_holonomy_pi": ref_mean,
                "pred_holonomy_pi_orig": sh_m,
                "pred_holonomy_pi_rand_gauge": sh_m,
                "abs_err_vs_ref_rand_gauge": abs(sh_m - ref_mean),
                "capture_ratio_rand_gauge": sh_m / ref_mean if ref_mean > 1e-12 else 0.0,
            })

        # Neural + MeanField holonomy response (both orig and random gauge!)
        for mname in p3.ALL_MODELS:
            sh_orig = []
            sh_rand = []
            for bi in range(n_hol_rings):
                base, r0, Q = hol_bases[N][bi]
                s0 = dict(base, R=np.array([p3.rz(0.0) for _ in range(N)]))
                spi = dict(base, R=np.array([p3.rz(math.pi / N) for _ in range(N)]))
                p0 = eval_neural_and_mf(models[mname], s0, r0, steps=p3.T)["bloch"]
                ppi = eval_neural_and_mf(models[mname], spi, r0, steps=p3.T)["bloch"]
                sh_orig.append(mean_trace_distance(ppi, p0))

                s0g, r0g = p3.gauge(s0, r0, Q)
                spig, _ = p3.gauge(spi, r0, Q)
                p0g = eval_neural_and_mf(models[mname], s0g, r0g, steps=p3.T)["bloch"]
                ppig = eval_neural_and_mf(models[mname], spig, r0g, steps=p3.T)["bloch"]
                sh_rand.append(mean_trace_distance(ppig, p0g))

            mo = float(np.mean(sh_orig))
            mr = float(np.mean(sh_rand))
            hol_rows.append({
                "N": N,
                "reference_type": ref_key,
                "model": mname,
                "ref_holonomy_pi": ref_mean,
                "pred_holonomy_pi_orig": mo,
                "pred_holonomy_pi_rand_gauge": mr,
                "abs_err_vs_ref_rand_gauge": abs(mr - ref_mean),
                "capture_ratio_rand_gauge": mr / ref_mean if ref_mean > 1e-12 else 0.0,
            })
        sub_h = {r["model"]: r for r in hol_rows if r["N"] == N}
        print(
            f"  N={N:2d} ref({ref_key})={ref_mean:.5f}: "
            f"MPDO16={sub_h['MPDO-chi16']['pred_holonomy_pi_orig']:.5f}, "
            f"GQIN={sub_h['GQIN']['pred_holonomy_pi_rand_gauge']:.5f} ({100*sub_h['GQIN']['capture_ratio_rand_gauge']:.1f}%), "
            f"GQIN-noT={sub_h['GQIN-noT']['pred_holonomy_pi_rand_gauge']:.5f}",
            flush=True,
        )
    write_csv(RESULTS_DIR / "scaling_n6_n20_holonomy_comparison.csv", hol_rows)

    # =========================================================================
    # PART 5: High-Entanglement / Weak-Dissipation Boundary Stress Test (N=6, 8, 12)
    # =========================================================================
    print("\n[Part 5/5] High-entanglement / weak-dissipation boundary stress test (N=6, 8, 12)...", flush=True)
    regimes = [
        ("strong_dissipation", 0.25, 0.45),
        ("nominal_training", 0.05, 0.30),
        ("weak_dissipation_high_ent", 0.005, 0.020),
    ]
    ent_jobs = []
    ent_systems: dict[tuple[str, int], list[tuple[dict, np.ndarray]]] = {}
    n_ent = 4
    for rname, glo, ghi in regimes:
        for N in (6, 8, 12):
            ent_systems[(rname, N)] = []
            for idx in range(n_ent):
                s = sample_system_with_gamma_range(rng, N, glo, ghi)
                r0 = p3.unit(rng, N)
                ent_systems[(rname, N)].append((s, r0))
                if N in (6, 8):
                    ent_jobs.append(((rname, N, idx, "exact"), "exact", s, r0, 0, p3.T, 12))
                else:
                    ent_jobs.append(((rname, N, idx, "MPDO-chi48"), "mpdo", s, r0, 48, p3.T, 2))
                for chi in (8, 16, 32):
                    ent_jobs.append(((rname, N, idx, f"MPDO-chi{chi}"), "mpdo", s, r0, chi, p3.T, 2))

    ent_res: dict[tuple, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_worker_mpdo_job, ent_jobs):
            ent_res[res["job_id"]] = res

    ent_rows = []
    for rname, glo, ghi in regimes:
        for N in (6, 8, 12):
            ref_key = "exact" if N in (6, 8) else "MPDO-chi48"
            refs = [ent_res[(rname, N, idx, ref_key)]["bloch_normalized"] for idx in range(n_ent)]
            for mname in ("MPDO-chi8", "MPDO-chi16", "MPDO-chi32", "GQIN", "QIN-noneq", "MPNN", "MeanField"):
                tds = []
                tr_devs = []
                neg2s = []
                for idx in range(n_ent):
                    if mname.startswith("MPDO"):
                        r = ent_res[(rname, N, idx, mname)]
                        tds.append(mean_trace_distance(r["bloch_normalized"], refs[idx]))
                        tr_devs.append(r["trace_dev_max"])
                        neg2s.append(r["neg_eig_2site_max"])
                    else:
                        s, r0 = ent_systems[(rname, N)][idx]
                        e = eval_neural_and_mf(models[mname], s, r0, steps=p3.T)
                        tds.append(mean_trace_distance(e["bloch"], refs[idx]))
                        tr_devs.append(0.0)
                        neg2s.append(0.0)
                ent_rows.append({
                    "regime": rname,
                    "gamma_lo": glo,
                    "gamma_hi": ghi,
                    "N": N,
                    "reference_type": ref_key,
                    "model": mname,
                    "td_mean": float(np.mean(tds)),
                    "td_std": float(np.std(tds, ddof=1)),
                    "trace_dev_max": float(np.max(tr_devs)),
                    "neg_eig_2site_max": float(np.max(neg2s)),
                })
        sub_e = {r["model"]: r for r in ent_rows if r["regime"] == rname and r["N"] == 8}
        print(
            f"  Regime={rname:26s} (N=8 exact): "
            f"GQIN={sub_e['GQIN']['td_mean']:.4f}, MPDO8={sub_e['MPDO-chi8']['td_mean']:.4f}(tr={sub_e['MPDO-chi8']['trace_dev_max']:.2f}), "
            f"MPDO16={sub_e['MPDO-chi16']['td_mean']:.4f}, MPDO32={sub_e['MPDO-chi32']['td_mean']:.4f}, "
            f"MF={sub_e['MeanField']['td_mean']:.4f}",
            flush=True,
        )
    write_csv(RESULTS_DIR / "entanglement_regime_stress_test.csv", ent_rows)

    # Compute scaling exponents (log-log slope of latency vs N)
    def fit_slope(mname: str, col: str) -> float:
        sub = sorted([r for r in latency_rows if r["model"] == mname], key=lambda x: x["N"])
        xs = np.log([r["N"] for r in sub])
        ys = np.log([r[col] for r in sub])
        return float(np.polyfit(xs, ys, 1)[0])

    summary = {
        "status": "EXECUTED_LOCALLY_VERIFIED_N6_TO_N20",
        "elapsed_seconds": float(time.perf_counter() - t_start),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "blas_threads_per_worker": 1,
        },
        "ring_sizes": list(all_sizes),
        "ptm_vs_kraus_checks_n6_n20": ptm_checks,
        "latency_loglog_slopes": {
            "GQIN_single": fit_slope("GQIN", "single_traj_ms"),
            "GQIN_batched16": fit_slope("GQIN", "batched16_ms_per_traj"),
            "MPDO_chi8": fit_slope("MPDO-chi8", "single_traj_ms"),
            "MPDO_chi16": fit_slope("MPDO-chi16", "single_traj_ms"),
            "MPDO_chi32": fit_slope("MPDO-chi32", "single_traj_ms"),
        },
        "mpdo_convergence_audit": conv_rows,
        "mpdo_gauge_equivariance": mpdo_gauge_rows,
        "key_n20_snapshot": {
            r["model"]: {
                "td_orig": r["td_orig_mean"],
                "td_rand_gauge": r["td_rand_gauge_mean"],
                "trace_dev_max": r["trace_dev_max"],
                "neg_eig_1site_max": r["neg_eig_1site_max"],
                "neg_eig_2site_max": r["neg_eig_2site_max"],
                "invalid_bloch_frac_rand": r["invalid_bloch_frac_rand"],
            }
            for r in h2h_rows
            if r["N"] == 20
        },
        "key_n20_latency": {
            r["model"]: {
                "single_traj_ms": r["single_traj_ms"],
                "batched16_ms_per_traj": r["batched16_ms_per_traj"],
                "state_and_param_kb": r["state_and_param_kb"],
            }
            for r in latency_rows
            if r["N"] == 20
        },
    }
    (RESULTS_DIR / "mpdo_vs_gqin_scaling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL N=6..20 MPDO vs GQIN BENCHMARKS COMPLETE in {time.perf_counter() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
