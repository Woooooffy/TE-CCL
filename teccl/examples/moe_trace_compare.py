"""Real MoE routing against teccl.demand_gen moe-sample: the figures of teccl/docs/moe_workloads.md, section 4.

    PYTHONPATH=. python -m teccl.examples.moe_trace_compare <dir>/qwen3moe_v1.npz [--gpus 16]

Reads the format of https://huggingface.co/datasets/whitebadlabs/moe-routing-traces (CC-BY-4.0): an
.npz with one `ids_<request>_prefill` array [tokens, layers, k] of expert ids per request, and a .json
beside it. Whole requests are packed onto each GPU until it holds --tokens prompt tokens; the picks,
with the experts evenly on the GPUs, then give the dispatch matrix as moe_sample builds it.

    mixed       any request on any GPU
    by domain   each GPU serves one domain (math, chat, code, ...), the GPUs taking them in turn
"""
import argparse
import json
from statistics import NormalDist

import numpy as np

from teccl.demand_gen.moe_sample import expert_weights, sample_picks

GPUS_PER_HOST, LAYERS, PLACEMENTS, MAX_BATCHES = 8, 8, 20, 5


def gini(c):
    c, n = np.sort(c), len(c)
    return float(((2 * np.arange(1, n + 1) - n - 1) * c).sum() / (n * c.sum()))


def pack(requests, domains, P, T, rng):
    """Batches [P, T, layers, k]: requests in random order, cut where a GPU is full."""
    queues = {}
    for r in rng.permutation(len(requests)):
        queues.setdefault(domains[r], []).append(requests[r])
    names, batches = sorted(queues), []
    while len(batches) < MAX_BATCHES:
        batch = []
        for g in range(P):
            queue, held, n = queues[names[g % len(names)]], [], 0
            while n < T and queue:
                held.append(queue.pop()[:T - n])
                n += len(held[-1])
            if n < T:
                return batches
            batch.append(np.concatenate(held))
        batches.append(np.stack(batch))
    return batches


def matrix_stats(picks, placements):
    """`picks` [GPU, expert] -> means over placements of: busiest GPU / mean, Gini over GPUs, busiest
    host / mean, and how far pairs are from (sender's share) x (receiver's share): the rms of the
    relative difference, weighted by that product."""
    P, rows = len(picks), []
    for order in placements:
        M = picks[:, order].reshape(P, P, -1).sum(axis=2)
        load = M.sum(axis=0) / M.sum() * P
        even = M.sum(axis=1, keepdims=True) * M.sum(axis=0) / M.sum()
        off = np.sqrt(((M - even) ** 2 / np.maximum(even, 1e-9)).sum() / even.sum())
        rows.append((load.max(), gini(load), load.reshape(-1, GPUS_PER_HOST).mean(axis=1).max(), off))
    return np.mean(rows, axis=0)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("npz")
    a.add_argument("--gpus", type=int, default=16)
    a.add_argument("--tokens", type=int, default=4096, help="prompt tokens per GPU")
    a = a.parse_args()
    P, rng = a.gpus, np.random.default_rng(0)
    with open(a.npz[:-len("npz")] + "json") as f:
        meta = json.load(f)
    E, k = meta["num_experts"], meta["top_k"]
    if E % P:
        raise SystemExit(f"{E} experts do not divide evenly over {P} GPUs")
    data = np.load(a.npz)
    names = [(f"ids_{r['req']}_prefill", r.get("domain", "all")) for r in meta["requests"]]
    names = [(n, d) for n, d in names if n in data.files]
    depth = data[names[0][0]].shape[1]
    layers = np.unique(np.linspace(0, depth - 1, LAYERS).astype(int))
    requests, domains = [data[n][:, layers] for n, _ in names], [d for _, d in names]
    placements = [rng.permutation(E) for _ in range(PLACEMENTS)]
    print(f"{meta.get('model')}: {E} experts, top-{k}, {P} GPUs x {a.tokens} prompt tokens, "
          f"{len(layers)} layers")

    line = "  {:34s} busiest GPU {:.2f}  Gini {:.3f}  busiest host {:.2f}  pair spread {:.1%}"
    count = lambda ids: np.bincount(ids.ravel(), minlength=E)
    for label, groups in (("mixed", ["any"] * len(domains)), ("by domain", domains)):
        batches = pack(requests, groups, P, a.tokens, rng)
        if not batches:
            print(f"  {label}: not enough tokens for one batch")
            continue
        picks = np.array([[[count(b[g, :, l]) for g in range(P)] for l in range(len(layers))]
                          for b in batches])                            # [batch, layer, GPU, expert]
        rows = np.array([[matrix_stats(n, placements) for n in b] for b in picks])
        print(line.format(f"trace, {label}, {len(batches)} batch(es)", *rows.mean(axis=(0, 1)))
              + f"  (busiest GPU by layer {rows[..., 0].mean(0).min():.2f}-{rows[..., 0].mean(0).max():.2f})")
        if label == "by domain":
            continue
        loads = picks.sum(axis=2).astype(float)                         # [batch, layer, expert]
        if len(batches) > 1:
            share = loads / loads.sum(axis=-1, keepdims=True)
            moved = [np.abs(share[b] - np.delete(share, b, 0).mean(0)).sum(-1).mean() / 2
                     for b in range(len(batches))]
            print(f"  a batch against the mean of the others: {np.mean(moved):.1%} of the traffic "
                  "goes to a different expert")
        host = np.array([np.argsort(p) // (E // P * GPUS_PER_HOST) for p in placements[:5]])
        at = np.sort(host[:, batches[0][:, ::8]], axis=-1)
        print(f"  a token's {k} experts are on {1 + (np.diff(at, axis=-1) > 0).sum(-1).mean():.2f} "
              f"of {P // GPUS_PER_HOST} hosts")

        # The sampler, its popularity fitted per layer to the Gini of the experts' loads.
        load, normal = loads.mean(axis=0), [NormalDist().inv_cdf((e + .5) / E) for e in range(E)]
        shapes = {"Zipf": (np.arange(0, 1.61, .2), lambda x: expert_weights(x, E, k)),
                  "lognormal": (np.arange(0, 3.1, .3), lambda x: np.exp(x * np.array(normal)))}
        print(f"  hottest expert / mean, trace: {np.mean(load.max(-1) / load.mean(-1)):.1f}")
        for shape, (grid, weights) in list(shapes.items()) + [("measured shares", (None, None))]:
            if grid is None:
                fitted, use = None, [np.maximum(e, 1e-9) for e in load]
            else:
                curve = [gini(sample_picks(6000, weights(x), k, rng)) for x in grid]
                fitted = [np.interp(gini(e), curve, grid) for e in load]
                use = [weights(x) for x in fitted]
            out, hot = [], []
            for w in use:
                n = np.array([sample_picks(a.tokens, w, k, rng) for _ in range(P)])
                out.append(matrix_stats(n, placements))
                hot.append(n.sum(0).max() / n.sum(0).mean())
            what = shape if fitted is None else (f"{shape} {np.mean(fitted):.2f} "
                                                 f"({min(fitted):.2f}-{max(fitted):.2f})")
            print(line.format("sampler, " + what, *np.mean(out, axis=0))
                  + f"  hottest expert {np.mean(hot):.1f}")


if __name__ == "__main__":
    main()
