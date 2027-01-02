"""Per-GPU expert preferences from a recorded MoE routing trace, for moe_sample.

    trace --moe-fit--> preference file --moe-sample--> demand file

A trace says which experts each token picked. It has no GPUs: `fit` puts its requests on GPUs, and
counts how often the tokens of each GPU picked each expert. The preference file holds those counts, so
a demand file can be regenerated without the trace. teccl/docs/moe_workloads.md, section 2.1.
"""
import json
import os
from typing import List, NamedTuple, Sequence, Union

import numpy as np

ASSIGNMENTS = ("mixed", "domain", "long")


class Trace(NamedTuple):
    """One MoE layer of a trace, prompt tokens only."""
    model: str
    layer: int
    experts: int                    # the layer's experts, whether picked or not
    k: int
    requests: List[np.ndarray]      # per request, [tokens, k] expert ids in token order
    domains: List[str]              # per request; "" when the trace does not say


class Preferences(NamedTuple):
    """What the tokens of each GPU picked: counts[g][e] picks of expert e by the tokens[g] of row g."""
    experts: int
    k: int
    tokens: np.ndarray
    counts: np.ndarray
    about: dict                     # the trace, layer and assignment, for the reader of the file


def read_trace(path: str, layer: int) -> Trace:
    """Layer `layer` (the model's own numbering) of a trace in the layout of
    https://huggingface.co/datasets/whitebadlabs/moe-routing-traces: <name>.npz with an array
    `ids_<req>_prefill` [tokens, layers, k] per request, and <name>.json with `num_experts`, `top_k`,
    `moe_layers` (the layer numbers, in the arrays' order) and `requests` (`req`, `domain`)."""
    stem, ext = os.path.splitext(path)
    if ext != ".npz":
        raise ValueError(f"a trace is an .npz with a .json beside it, got {path!r}")
    with open(stem + ".json") as f:
        meta = json.load(f)
    experts, k, layers = meta["num_experts"], meta["top_k"], list(meta["moe_layers"])
    if layer not in layers:
        raise ValueError(f"{path} has no MoE layer {layer}; it has {layers}")
    at, requests, domains = layers.index(layer), [], []
    with np.load(path) as arrays:
        for r in meta["requests"]:
            key = f"ids_{r['req']}_prefill"
            if key not in arrays.files:
                continue
            ids = arrays[key]
            if ids.ndim != 3 or ids.shape[1:] != (len(layers), k):
                raise ValueError(f"{key} has shape {ids.shape}, expected [tokens, {len(layers)}, {k}]")
            requests.append(ids[:, at].astype(np.int64))
            domains.append(str(r.get("domain") or ""))
    if not requests:
        raise ValueError(f"{path} has no prompt tokens")
    picks = np.concatenate(requests)
    if picks.min() < 0 or picks.max() >= experts:
        raise ValueError(f"{path}, layer {layer}: expert ids {picks.min()} to {picks.max()}, but the "
                         f"model has {experts} experts")
    picks.sort(axis=1)
    repeats = int((picks[:, 1:] == picks[:, :-1]).any(axis=1).sum())
    if repeats:
        raise ValueError(f"{path}, layer {layer}: {repeats} of {len(picks)} tokens pick an expert twice")
    return Trace(str(meta.get("model", "")), layer, experts, k, requests, domains)


def assign(trace: Trace, how: str, tokens: Sequence[int], rng: np.random.Generator) -> List[np.ndarray]:
    """The picks [tokens[g], k] of each GPU g. No request is used twice.

        mixed    whole requests in random order until the GPU is full; the last one is cut to fit
        domain   the same, each GPU taking requests of one domain, the domains in turn
        long     consecutive tokens from the middle of one request that is long enough"""
    if how not in ASSIGNMENTS:
        raise ValueError(f"the assignment must be one of {ASSIGNMENTS}, got {how!r}")
    names = sorted(set(trace.domains)) if how == "domain" else [None]
    if how == "domain" and len(names) < 2:
        raise ValueError("assigning by domain needs a trace that names two domains or more")
    order, out = rng.permutation(len(trace.requests)), []
    queues = {n: [trace.requests[r] for r in order if n is None or trace.domains[r] == n] for n in names}

    def short(g, name, missing):
        lengths = [len(q) for q, d in zip(trace.requests, trace.domains) if name in (None, d)]
        what = "" if name is None else f" of domain {name!r}"
        return ValueError(f"the trace is too short: GPU {g} of {len(tokens)} wants {tokens[g]} tokens "
                          f"and {missing}. The {len(lengths)} requests{what} hold {sum(lengths)} "
                          f"tokens; none is used twice in a group, and what does not "
                          f"fit on its GPU is dropped")

    for g, want in enumerate(tokens):
        name = names[g % len(names)]
        queue = queues[name]
        if how == "long":
            fits = next((i for i, q in enumerate(queue) if len(q) >= want), None)
            if fits is None:
                raise short(g, name, "no unused request is that long")
            q = queue.pop(fits)
            start = (len(q) - want) // 2
            out.append(q[start:start + want])
            continue
        held, n = [], 0
        while n < want and queue:
            held.append(queue.pop()[:want - n])
            n += len(held[-1])
        if n < want:
            raise short(g, name, f"finds {n}")
        out.append(np.concatenate(held))
    return out


def fit(trace: Trace, gpus: int, tokens_per_gpu: Union[int, Sequence[int]], how: str, seed: int,
        copies: int = 1) -> Preferences:
    """Preferences of `copies` groups of `gpus` token GPUs, one row per GPU, group after group.
    `tokens_per_gpu` is one number, or one per GPU of a group. Every group deals the requests out anew,
    so one can recur in another group (between which there is no traffic), never within one."""
    tokens = [tokens_per_gpu] * gpus if np.ndim(tokens_per_gpu) == 0 else list(tokens_per_gpu)
    if gpus < 1 or copies < 1 or len(tokens) != gpus or min(tokens) < 1:
        raise ValueError(f"tokens_per_gpu must be a whole number >= 1, or {gpus} of them, one per GPU "
                         f"of a group; and there must be a GPU and a copy")
    rng = np.random.default_rng(seed)
    counts = [np.bincount(ids.ravel(), minlength=trace.experts)
              for _ in range(copies) for ids in assign(trace, how, tokens, rng)]
    about = {"model": trace.model, "layer": trace.layer, "assign": how, "gpus": gpus, "copies": copies}
    return Preferences(trace.experts, trace.k, np.array(tokens * copies), np.array(counts), about)


def weights(p: Preferences) -> np.ndarray:
    """[GPU, expert] weights with which moe_sample picks as the trace did.

    A token picks k DIFFERENT experts, so the most popular ones are picked less often than in
    proportion to their weight, and the counts are not the weights. In sample_picks an expert of weight
    w is among the k first with chance about 1 - exp(-w), when these chances add up to k. So for an
    expert picked by a share s of the tokens, w = -ln(1 - s). An expert picked by all of them is taken
    as picked by all but half a token."""
    T = p.tokens[:, None]
    return -np.log1p(-np.minimum(p.counts / T, 1 - 1 / (2 * T)))


def write_preferences(path: str, p: Preferences, source: str, generated_by: str) -> None:
    """One GPU per line."""
    head = {"generated_by": generated_by, "source": source, **p.about, "experts": p.experts, "k": p.k,
            "tokens": p.tokens.tolist()}
    fields = "".join(f"  {json.dumps(k)}: {json.dumps(v)},\n" for k, v in head.items())
    rows = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in p.counts.tolist())
    with open(path, "w") as f:
        f.write("{\n" + fields + '  "counts": [\n' + rows + "\n  ]\n}\n")


def read_preferences(path: str) -> Preferences:
    with open(path) as f:
        d = json.load(f)
    missing = {"experts", "k", "tokens", "counts"} - set(d)
    if missing:
        raise ValueError(f"{path} is not a preference file of moe-fit: no {sorted(missing)}")
    experts, k = d["experts"], d["k"]
    tokens, counts = np.asarray(d["tokens"]), np.asarray(d["counts"])
    if tokens.ndim != 1 or counts.shape != (len(tokens), experts):
        raise ValueError(f"{path}: counts must be [{len(tokens)} GPUs, {experts} experts], "
                         f"got {counts.shape}")
    if (counts < 0).any() or (counts > tokens[:, None]).any() or (counts.sum(axis=1) != k * tokens).any():
        raise ValueError(f"{path}: each GPU's counts must add up to k = {k} times its tokens, no expert "
                         f"above the tokens")
    about = {key: v for key, v in d.items() if key not in ("experts", "k", "tokens", "counts")}
    return Preferences(experts, k, tokens, counts, about)
