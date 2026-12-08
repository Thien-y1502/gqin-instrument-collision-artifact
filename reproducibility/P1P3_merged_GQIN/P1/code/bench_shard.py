"""Pick the faster device (cpu or cuda) for every (dataset, model) pair owned by this shard (PAIR_SHARDS /
PAIR_SHARD_ID as in run_all.py): 3 warm-up steps, then 30 timed steps per device, nothing saved. Writes a device map
keyed "dataset|model" for run_all.py (DEVICE_MAP)."""
import json
import os
import sys
import time

import torch

import run_all
from train import train_one

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "device_map.json"
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    choice, timing = {}, {}
    for d, m in run_all.pairs():
        if m in ("Persistence", "MeanField"):
            choice[f"{d}|{m}"] = "cpu"
            continue
        t = {}
        for dev in devs:
            train_one(d, m, 0, 3e-3, 3, "../data", "/tmp/bench", save=False, device=dev)
            t0 = time.time()
            train_one(d, m, 0, 3e-3, 30, "../data", "/tmp/bench", save=False, device=dev)
            t[dev] = time.time() - t0
        timing[f"{d}|{m}"] = t
        choice[f"{d}|{m}"] = "cuda" if "cuda" in t and t["cuda"] < 0.8 * t["cpu"] else "cpu"
        print(d, m, {k: round(v, 1) for k, v in t.items()}, "->", choice[f"{d}|{m}"], flush=True)
    json.dump(choice, open(out, "w"), indent=1)
    json.dump(timing, open(out.replace(".json", "_timing.json"), "w"), indent=1)
