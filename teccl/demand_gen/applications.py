"""Application traffic: MoE dispatch / combine and FSDP shards."""
import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from teccl.demand_gen.basic import from_counts, from_matrix
from teccl.solvers.demand import DemandRequest
from teccl.solvers.demand_layout import COPY


# --- MoE -------------------------------------------------------------------------------------------

def distinct_topk_probability(weights, top_k: int) -> np.ndarray:
    """Per expert, the probability that a token picks it when the token draws `top_k` DIFFERENT
    experts one after another, each draw proportional to `weights` over the experts not drawn yet.
    Every entry is at most 1 and they sum to top_k; top_k * weights would be the draw WITH
    replacement, which sends a token to a hot expert several times.

    Computed, not sampled: give expert e an arrival time T_e ~ Exp(w_e). The order of arrival is
    that draw, so e is picked iff fewer than top_k others arrive before it:
        P(e) = integral over t of  w_e exp(-w_e t) * P(at most top_k - 1 others arrive by t) dt
    by the trapezoid rule in x = log t. The count of arrivals is a sum of independent 0/1 variables,
    built up one expert at a time."""
    w = np.asarray(weights, dtype=np.float64)
    out = np.zeros(len(w))
    live = np.flatnonzero(w > 0)
    if len(live) < top_k:
        raise ValueError(f"top_k {top_k} needs that many experts with non-zero popularity, got "
                         f"{len(live)}")
    w = w[live] / w[live].sum()
    n, step = len(w), 0.05
    t = np.exp(np.arange(np.log(1e-14 / w.max()), np.log(50.0 / w.min()) + step, step))
    count = np.zeros((n, len(t), top_k))     # count[e, i, c] = P(c experts other than e by t[i])
    count[:, :, 0] = 1.0
    for j in range(n):
        others = np.arange(n) != j
        arrived = -np.expm1(-w[j] * t)[None, :, None]
        before = count[others]
        after = before * (1.0 - arrived)
        after[:, :, 1:] += before[:, :, :-1] * arrived
        count[others] = after
    rate = w[:, None] * t * np.exp(-w[:, None] * t)              # density of T_e in log t
    out[live] = (rate * count.sum(axis=2)).sum(axis=1) * step
    if abs(out.sum() - top_k) > 1e-6 * top_k:
        raise ArithmeticError(f"distinct top-k probabilities sum to {out.sum()}, not {top_k}")
    return np.minimum(out, 1.0)


def picks_from_load(load, top_k: int) -> np.ndarray:
    """Expected picks of each expert by one token, from the measured load: expert e's share of all
    picks, in any scale. A share above 1 / top_k is impossible (a token picks an expert at most
    once) and refused."""
    w = np.asarray(load, dtype=np.float64)
    if w.ndim != 1 or (w < 0).any() or w.sum() <= 0:
        raise ValueError("the load must be one non-negative number per expert, not all 0")
    picks = top_k * w / w.sum()
    if (picks > 1 + 1e-9).any():
        e = int(picks.argmax())
        raise ValueError(f"the load gives expert {e} {picks[e]:.3f} picks per token, but a token "
                         f"picks an expert at most once: with top_k {top_k} no expert's share of "
                         f"the load can exceed 1/{top_k}")
    return picks


def moe(attention: Sequence[int], experts: Sequence[int], experts_per_gpu: int,
        tokens: Union[int, Sequence[int]], token_bytes: int, top_k: int,
        zipf: Optional[float] = None, load: Optional[Sequence[float]] = None,
        hot: Optional[str] = None, phase: str = "dispatch",
        name: str = "alltoallv") -> DemandRequest:
    """The EXPECTED traffic of top-k routing between the `attention` GPUs, which hold the tokens, and
    the `experts` GPUs, which hold `experts_per_gpu` experts each. The two sets may be the same.

        dispatch    attention GPU a sends expert GPU x
                        tokens[a] * (picks per token of the experts on x) * token_bytes
        combine     the transpose: every expert output returns to the token's GPU

    An expectation, not a sample: the typical predicted matrix a schedule would be built for. One
    copy per (token, expert); sending a token once per host instead would be a multicast.

    How popular the experts are:
        zipf a      the r-th most popular has weight r^-a, and a token's top_k experts are different
                    ones (distinct_topk_probability); 0, the default, is uniform. `hot` places them:
                    "spread" (default) deals them round the expert GPUs, so the hottest sit on
                    different GPUs; "packed" fills one GPU after another, the hottest first
        load        a measured share per expert (picks_from_load), expert e on GPU
                    experts[e // experts_per_gpu]
    `tokens` is per attention GPU: one number, or one each."""
    if phase not in ("dispatch", "combine"):
        raise ValueError(f"phase must be 'dispatch' or 'combine', got {phase!r}")
    X, E = len(experts), len(experts) * experts_per_gpu
    if not 1 <= top_k <= E:
        raise ValueError(f"top_k must be in [1, {E}], the number of experts, got {top_k}")
    held = (np.full(len(attention), tokens, dtype=np.float64) if np.isscalar(tokens)
            else np.asarray(tokens, dtype=np.float64))
    if held.shape != (len(attention),) or (held < 0).any():
        raise ValueError(f"tokens must be a non-negative number or {len(attention)} of them")
    if load is not None:
        if zipf is not None or hot is not None:
            raise ValueError("load gives every expert's popularity and place; it takes no zipf or hot")
        if len(load) != E:
            raise ValueError(f"load must hold {E} numbers, one per expert, got {len(load)}")
        picks = picks_from_load(load, top_k)
        place = [e // experts_per_gpu for e in range(E)]
    else:
        a = 0.0 if zipf is None else float(zipf)
        if a < 0:
            raise ValueError(f"zipf must be >= 0, got {a}")
        if hot not in (None, "spread", "packed"):
            raise ValueError(f"hot must be 'spread' or 'packed', got {hot!r}")
        picks = distinct_topk_probability([(r + 1.0) ** -a for r in range(E)], top_k)
        place = [r // experts_per_gpu if hot == "packed" else r % X for r in range(E)]
    picks_on = np.zeros(X)
    for x, p in zip(place, picks):
        picks_on[x] += p
    B = held[:, None] * picks_on[None, :] * token_bytes
    if phase == "dispatch":
        return from_matrix(B, attention, name, receivers=experts)
    return from_matrix(B.T, experts, name, receivers=attention)


# --- FSDP ------------------------------------------------------------------------------------------

def fsdp(layer_bytes: int, groups: Sequence[Tuple[Sequence[int], int]], align: int = 1,
         op: str = COPY, name: Optional[str] = None) -> DemandRequest:
    """One layer's parameters sharded in proportion to a weight per GPU (its HBM, say): the AllGatherV
    that collects them before the forward pass or, with `op` reduce, the ReduceScatterV that sums
    their gradients into the shards. `groups` is (GPUs, weight) pairs.

    A shard is its weight times one unit, layer_bytes / (sum of the weights) rounded down to a
    multiple of `align`, so that shards have a common divisor worth cutting chunks at; the layer
    comes out that much short of layer_bytes."""
    weights: Dict[int, int] = {}
    for gpus, w in groups:
        for g in gpus:
            if g in weights:
                raise ValueError(f"GPU {g} is in two groups")
            weights[g] = w
    if not weights or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0
                          for w in weights.values()):
        raise ValueError("every group needs GPUs and a positive integer weight")
    common = math.gcd(*weights.values())
    total = sum(weights.values()) // common
    unit = layer_bytes // total // align * align
    if unit <= 0:
        raise ValueError(f"{layer_bytes} bytes over a total weight of {total} is less than one "
                         f"{align}-byte unit")
    gpus = sorted(weights)
    return from_counts([weights[g] // common * unit for g in gpus], gpus, op, name)
