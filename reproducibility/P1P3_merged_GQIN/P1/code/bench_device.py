"""Pick the faster device per model (short timing run on spin_R1, nothing saved). Writes device_map.json."""
import json
import sys
import time
import torch
from train import train_one

MODELS = ["NODE-MPNN", "QIN", "QIN-herald", "QIN-fixed", "QIN-value", "QIN-free", "LocalKraus",
          "GRU-MPNN", "MPNN", "MPNN-proj", "Transformer", "Persistence"]

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "device_map.json"
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    choice, timing = {}, {}
    for m in MODELS:
        t = {}
        for d in devs:
            train_one("spin_R1", m, 0, 3e-3, 5, "../data", "/tmp", save=False, device=d)  # warm-up
            t0 = time.time()
            train_one("spin_R1", m, 0, 3e-3, 40, "../data", "/tmp", save=False, device=d)
            t[d] = time.time() - t0
        timing[m] = t
        choice[m] = min(t, key=t.get) if "cuda" in t and t["cuda"] < 0.8 * t["cpu"] else "cpu"
        print(m, {k: round(v, 2) for k, v in t.items()}, "->", choice[m], flush=True)
    json.dump(choice, open(out, "w"), indent=1)
    json.dump(timing, open(out.replace(".json", "_timing.json"), "w"), indent=1)
