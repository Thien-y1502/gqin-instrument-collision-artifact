"""Resumable driver: learning-rate selection (seed 100, validation only) then main runs (seeds 0-4).

Environment variables:
  STEPS     gradient steps per run (contract: 1500)
  WORKERS   parallel processes
  N_SHARDS, SHARD_ID   split the job list across several sessions sharing the same results folder
  DEVICE_MAP           json file {model: "cpu"|"cuda"} (from bench_device.py); default cpu
A run is complete iff its seed*.json exists (written last, atomically), so interrupted runs are simply redone.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

DATASETS = ["spin_R1", "device_lagos"]
MODELS = ["NODE-MPNN", "QIN", "QIN-herald", "QIN-fixed", "QIN-value", "QIN-free", "LocalKraus",
          "GRU-MPNN", "MPNN", "MPNN-proj", "Transformer", "Persistence", "MeanField"]
SPIN_ONLY = {"MeanField"}  # mean-field Lindblad of the generating model exists only for the spin ring (AM1)
LRS = [1e-3, 3e-3, 1e-2]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
STEPS = int(os.environ.get("STEPS", "1500"))
STEPS_LR = int(os.environ.get("STEPS_LR", "500"))  # LR-selection pilot length (AM1)
WORKERS = int(os.environ.get("WORKERS", "4"))
N_SHARDS = int(os.environ.get("N_SHARDS", "1"))
SHARD_ID = int(os.environ.get("SHARD_ID", "0"))
DEVICE_MAP = json.load(open(os.environ["DEVICE_MAP"])) if os.environ.get("DEVICE_MAP") else {}
RESULTS = os.environ.get("RESULTS", "../results")
RESULTS_LR = os.environ.get("RESULTS_LR", "../results_lr")


def job(dataset, model, seed, lr, out, steps=None):
    steps = STEPS if steps is None else steps
    path = os.path.join(out, dataset, model, f"seed{seed}.json")
    if os.path.exists(path):
        return path, "skip"
    cmd = [sys.executable, "train.py", "--dataset", dataset, "--model", model, "--seed", str(seed),
           "--lr", str(lr), "--steps", str(steps), "--out", out, "--device", DEVICE_MAP.get(f"{dataset}|{model}", DEVICE_MAP.get(model, "cpu"))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        with open(os.path.join(RESULTS, "failures.log"), "a") as f:
            f.write(f"{dataset} {model} {seed} {lr}\n{r.stderr[-3000:]}\n")
        return path, "FAIL"
    return path, "ok"


def run(jobs):
    jobs = [j for i, j in enumerate(jobs) if i % N_SHARDS == SHARD_ID]
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, (p, s) in enumerate(ex.map(lambda a: job(*a), jobs)):
            print(f"[{k+1}/{len(jobs)}] {s} {p}", flush=True)


def lr_grid(m):
    return LRS if m not in ("Persistence", "MeanField") else [1e-3]


# measured CPU seconds per training step (single thread), used only to balance independent cloud shards
COST = {"spin_R1": {"QIN": .20, "QIN-herald": .25, "QIN-fixed": .20, "QIN-value": .20, "QIN-free": .20, "LocalKraus": .11, "MPNN": .09,
                    "MPNN-proj": .09, "GRU-MPNN": .07, "NODE-MPNN": .67, "Transformer": .09, "Persistence": .001, "MeanField": .001},
        "device_lagos": {"QIN": .86, "QIN-herald": .87, "QIN-fixed": .62, "QIN-value": .83, "QIN-free": 1.13, "LocalKraus": .64, "MPNN": .11,
                         "MPNN-proj": .11, "GRU-MPNN": .09, "NODE-MPNN": .84, "Transformer": .09, "Persistence": .001}}
PAIR_SHARDS = int(os.environ.get("PAIR_SHARDS", "1"))
PAIR_SHARD_ID = int(os.environ.get("PAIR_SHARD_ID", "0"))


def all_pairs():
    return [(d, m) for m in MODELS for d in DATASETS if not (m in SPIN_ONLY and not d.startswith("spin"))]


def pairs():
    """pairs owned by this shard: deterministic longest-processing-time assignment by measured cost, so every shard
    can select its own learning rates and run its own seeds independently (no shared file system needed)."""
    ps = sorted(all_pairs(), key=lambda p: (-COST[p[0]][p[1]], p))
    load, own = [0.0] * PAIR_SHARDS, {}
    for p in ps:
        k = min(range(PAIR_SHARDS), key=lambda i: (load[i], i))
        load[k] += COST[p[0]][p[1]]
        own[p] = k
    return [p for p in all_pairs() if own[p] == PAIR_SHARD_ID]


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    # phase 1: learning-rate selection on validation only (selection seed 100, not reported)
    run([(d, m, 100, lr, f"{RESULTS_LR}/lr{lr:g}", STEPS_LR) for d, m in pairs() for lr in lr_grid(m)])
    chosen, missing = {}, []
    for d, m in pairs():
        if True:
            best = None
            for lr in lr_grid(m):
                p = f"{RESULTS_LR}/lr{lr:g}/{d}/{m}/seed100.json"
                if not os.path.exists(p):
                    missing.append(p)
                    continue
                v = json.load(open(p))["val_td"]
                if v == v and (best is None or v < best[1]):
                    best = (lr, v)
            chosen[f"{d}|{m}"] = best
    if missing:  # another shard is still selecting; do not start main runs with an incomplete grid
        print("LR selection incomplete (other shards running):", len(missing), "runs missing", flush=True)
        sys.exit(0)
    json.dump(chosen, open(f"{RESULTS}/chosen_lr.json", "w"), indent=1)
    # phase 2: main runs
    run([(d, m, s, chosen[f"{d}|{m}"][0], RESULTS) for d, m in pairs() for s in SEEDS if chosen.get(f"{d}|{m}")])
    print("DONE", flush=True)
