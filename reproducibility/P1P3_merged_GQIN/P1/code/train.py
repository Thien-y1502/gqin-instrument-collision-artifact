"""Train/evaluate one (dataset, model, seed). Test data are never used for training or selection.

Protocol (frozen in notes/03_experiment_contract.md):
  * training windows only from train trajectories and only up to K_train (short-time data);
  * model selection (checkpoint and learning rate) by validation rollout error over k <= K_train;
  * test: free rollout from t=0 to K (long horizon) on held-out trajectories (+ size transfer split if present).
"""
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from models import build_model

torch.set_num_threads(1)


def ring_graph(N):
    nb = torch.tensor([[i, (i - 1) % N, (i + 1) % N] for i in range(N)])
    bt = torch.tensor([[0, 0, 1]] * N)
    idx = torch.arange(N)
    d = (idx[:, None] - idx[None, :]).abs()
    dist = torch.minimum(d, N - d)
    return dict(nb=nb, btype=bt, rgroup=torch.zeros(N, dtype=torch.long), mask=torch.ones(N, 3, dtype=torch.bool), dist=dist)


def edge_graph(n, edges):
    """General undirected graph: every node is its own receiver group, every directed edge its own branch type."""
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    m = 1 + max(len(v) for v in adj.values())
    nb = torch.zeros(n, m, dtype=torch.long)
    bt = torch.zeros(n, m, dtype=torch.long)
    mask = torch.zeros(n, m, dtype=torch.bool)
    t = 0
    for i in range(n):
        nb[i, :] = i
        mask[i, 0] = True
        for k, j in enumerate(sorted(adj[i])):
            nb[i, k + 1] = j
            bt[i, k + 1] = t
            mask[i, k + 1] = True
            t += 1
    # hop distances (BFS)
    INF = 99
    dist = torch.full((n, n), INF, dtype=torch.long)
    for s in range(n):
        dist[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if dist[s, v] == INF:
                        dist[s, v] = dist[s, u] + 1
                        nxt.append(v)
            frontier = nxt
    return dict(nb=nb, btype=bt, rgroup=torch.arange(n), mask=mask, dist=dist), t


def load_dataset(name, data_dir):
    arr = np.load(os.path.join(data_dir, f"{name}.npz"))
    meta = json.load(open(os.path.join(data_dir, f"{name}.json")))
    D = {k: torch.tensor(arr[k], dtype=torch.float32) for k in arr.files}
    if name.startswith("spin"):
        graphs = {k: ring_graph(D[k].shape[2]) for k in D}
        info = dict(n_groups=1, m_max=3, n_btypes=2)
    else:
        g, nbt = edge_graph(meta["n_qubits"], meta["edges"])
        graphs = {k: g for k in D}
        info = dict(n_groups=meta["n_qubits"], m_max=int(g["nb"].shape[1]), n_btypes=nbt)
    return D, graphs, info, meta


def rollout(model, r0, graph, steps):
    if hasattr(model, "reset_cache"):
        model.reset_cache()  # Kraus operators recomputed once per rollout (current parameters)
    out = [r0]
    r, st = r0, None
    for _ in range(steps):
        r, st = model(r, graph, st)
        out.append(r)
    return torch.stack(out, 1)  # [B, steps+1, n, 3]


def td(a, b):
    return 0.5 * (a - b).norm(dim=-1)


def scientific_hash_of(**kw):
    """Hash of everything that changes the scientific result of one run (code hash supplied by the driver)."""
    kw = dict(kw, code_hash=os.environ.get("CODE_HASH", "local"))
    return hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:16]


def save_torch_checkpoint(path, scientific_hash, it, model, opt, sched, rng, best, best_state, hist, elapsed):
    """Mid-training checkpoint with optimizer_state and rng_state; written atomically."""
    ck = dict(scientific_hash=scientific_hash, it=it, model_state=model.state_dict(), optimizer_state=opt.state_dict(),
              sched_state=sched.state_dict(), rng_state=dict(numpy=rng.bit_generator.state, torch=torch.get_rng_state()),
              best=best, best_state=best_state, hist=hist, elapsed=elapsed)
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def load_torch_checkpoint(path, scientific_hash, dev):
    """Return checkpoint only if it belongs to the same scientific configuration; otherwise ignore it."""
    if not os.path.exists(path):
        return None
    try:
        ck = torch.load(path, map_location=dev, weights_only=False)
    except Exception:
        return None
    return ck if ck.get("scientific_hash") == scientific_hash else None


def train_one(dataset, model_name, seed, lr, steps, data_dir, out_dir, window=5, batch=32, save=True, device="cpu"):
    D, graphs, info, meta = load_dataset(dataset, data_dir)
    dev = torch.device(device)
    D = {k: v.to(dev) for k, v in D.items()}
    graphs = {k: {a: b.to(dev) for a, b in gr.items()} for k, gr in graphs.items()}
    dt, Ktr, K = meta["dt"], meta["K_train"], meta["K"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(model_name, info, dt, meta.get("params")).to(dev)
    n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    tr, g = D["train"], graphs["train"]
    val = D["val"]
    rng = np.random.default_rng(seed)
    trainable = model_name not in ("Persistence", "MeanField")
    opt = torch.optim.Adam(model.parameters(), lr=lr) if trainable else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if trainable else None
    best, best_state, hist = float("inf"), None, []
    t0 = time.time()
    eval_every = max(1, steps // 30)
    sh = scientific_hash_of(dataset=dataset, model=model_name, seed=seed, lr=lr, steps=steps, window=window, batch=batch)
    od = os.path.join(out_dir, dataset, model_name)
    ck_path = os.path.join(od, f"seed{seed}.ckpt.pt")
    start, prev_elapsed = 0, 0.0
    if save and trainable:
        os.makedirs(od, exist_ok=True)
        ck = load_torch_checkpoint(ck_path, sh, dev)
        if ck is not None:  # resume mid-training
            model.load_state_dict(ck["model_state"])
            opt.load_state_dict(ck["optimizer_state"])
            sched.load_state_dict(ck["sched_state"])
            rng.bit_generator.state = ck["rng_state"]["numpy"]
            torch.set_rng_state(ck["rng_state"]["torch"])
            best, best_state, hist, start, prev_elapsed = ck["best"], ck["best_state"], ck["hist"], ck["it"], ck["elapsed"]
    for it in range(start, steps if trainable else 0):
        idx = rng.integers(0, tr.shape[0], batch)
        s0 = rng.integers(0, Ktr - window + 1, batch)
        steps_idx = torch.as_tensor(s0[:, None] + np.arange(window + 1)[None, :], device=dev)
        tgt = tr[torch.as_tensor(idx, device=dev)[:, None], steps_idx]  # [batch, window+1, n, 3]
        pred = rollout(model, tgt[:, 0], g, window)
        loss = ((pred[:, 1:] - tgt[:, 1:]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            with torch.no_grad():
                pv = rollout(model, val[:, 0], graphs["val"], Ktr)
                v = td(pv, val[:, :Ktr + 1]).mean().item()
            hist.append((it + 1, float(loss.item()), v))
            if np.isfinite(v) and v < best:
                best, best_state = v, {k: x.detach().clone() for k, x in model.state_dict().items()}
            if save and (it + 1) % (5 * eval_every) == 0:
                save_torch_checkpoint(ck_path, sh, it + 1, model, opt, sched, rng, best, best_state, hist,
                                      prev_elapsed + time.time() - t0)
    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = prev_elapsed + time.time() - t0
    if not trainable:
        with torch.no_grad():
            best = td(rollout(model, val[:, 0], graphs["val"], Ktr), val[:, :Ktr + 1]).mean().item()
    res = dict(dataset=dataset, model=model_name, seed=seed, lr=lr, steps=steps, n_params=n_params, device=str(dev),
               scientific_hash=sh, resumed_from_step=start,
               val_td=best, train_time_s=train_time, hist=hist)
    preds = {}
    with torch.no_grad():
        for split in [k for k in D if k.startswith("test")]:
            t1 = time.time()
            p = rollout(model, D[split][:, 0], graphs[split], K)
            res[f"{split}_rollout_time_s"] = time.time() - t1
            preds[split] = p.cpu().numpy().astype(np.float32)
    if save:
        os.makedirs(od, exist_ok=True)
        np.savez_compressed(os.path.join(od, f"seed{seed}.npz"), **preds)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(od, f"seed{seed}.pt"))
        tmp = os.path.join(od, f"seed{seed}.json.tmp")
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(od, f"seed{seed}.json"))  # json written last and atomically = run complete
        if os.path.exists(ck_path):
            os.remove(ck_path)
    return res, preds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--nosave", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    r, _ = train_one(a.dataset, a.model, a.seed, a.lr, a.steps, a.data, a.out, save=not a.nosave, device=a.device)
    print(json.dumps({k: v for k, v in r.items() if k != "hist"}))
