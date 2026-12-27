"""MoE dispatch / combine traffic, sampled the way a router makes it: every token picks its experts,
and a pick is one vector sent from the token's GPU to the expert's GPU.

A GROUP is the GPUs one copy of the layer's experts is spread over. Every group holds all the
experts, the same number on each GPU, so a token never leaves its group. Several groups run copies of
one model: they share the placement of the experts, and sample their own tokens. The popularity of the
experts is one for all GPUs, or one per token GPU (moe_fit.py takes that from a trace).
"""
from typing import Sequence, Tuple, Union

import numpy as np

from teccl.demand_gen.basic import from_matrix
from teccl.solvers.demand import DemandRequest

PHASES = ("dispatch", "combine")
Group = Tuple[Sequence[int], Sequence[int]]     # (GPUs holding tokens, GPUs holding experts)
_BATCH = 4096                                   # tokens drawn at once, to bound memory


def expert_weights(popularity: Union[float, Sequence[float]], experts: int, k: int) -> np.ndarray:
    """One weight per expert. A number is a Zipf exponent: the r-th most popular expert weighs
    r^-popularity, so 0 is even. A list is the weights themselves, in any scale."""
    if np.isscalar(popularity):
        if not 0 <= popularity < np.inf:
            raise ValueError(f"popularity must be >= 0, got {popularity}")
        return np.arange(1, experts + 1) ** -float(popularity)
    w = np.asarray(popularity, dtype=np.float64)
    if w.shape != (experts,):
        raise ValueError(f"popularity must hold {experts} weights, one per expert, got {len(w)}")
    if not np.isfinite(w).all() or (w < 0).any() or (w > 0).sum() < k:
        raise ValueError(f"popularity needs finite weights >= 0, at least k = {k} of them above 0")
    return w / w.sum()


def sample_picks(tokens: int, weights: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """How often each expert is picked by `tokens` tokens that pick k different experts each, one
    after another in proportion to `weights` over the experts not picked yet.

    That draw is the k smallest of Exp(1) / weight (equivalently, the k largest of log weight +
    Gumbel noise: the router's preference plus what differs from token to token)."""
    counts = np.zeros(len(weights), dtype=np.int64)
    rate = np.where(weights > 0, weights, np.nan)               # weight 0: nan, sorted last
    for start in range(0, tokens, _BATCH):
        n = min(_BATCH, tokens - start)
        order = rng.standard_exponential((n, len(weights))) / rate
        picked = np.argpartition(order, k - 1, axis=1)[:, :k]
        counts += np.bincount(picked.ravel(), minlength=len(weights))
    return counts


def moe_sample(groups: Sequence[Group], tokens_per_gpu: Union[int, Sequence[int]],
               experts_per_group: int, k: int,
               popularity: Union[float, Sequence[float], Sequence[Sequence[float]]],
               token_bytes: int, seed: int, phase: str = "dispatch",
               name: str = "alltoallv") -> DemandRequest:
    """One sampled batch of one MoE layer, all groups in one matrix with nothing between groups.

        n[s][t]     picks by the tokens on s of the experts on t
        dispatch    s sends t  n[s][t] * token_bytes
        combine     t returns s the same: the transpose, exact for the same seed

    `tokens_per_gpu` is one number, or one per token GPU in the order of `groups`. `popularity` is
    expert_weights', or one list of weights per token GPU in the same order. `seed` fixes which GPU
    each expert is on, and the picks."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    if not 1 <= k <= experts_per_group:
        raise ValueError(f"k must be in [1, {experts_per_group}], the number of experts, got {k}")
    senders = [g for token_gpus, _ in groups for g in token_gpus]
    holders = [g for _, expert_gpus in groups for g in expert_gpus]
    for gpus in (senders, holders):
        if len(set(gpus)) != len(gpus):
            raise ValueError("a GPU is in more than one group")
    widths = {len(expert_gpus) for _, expert_gpus in groups}
    if len(widths) != 1:
        raise ValueError(f"groups must have equally many expert GPUs, got {sorted(widths)}")
    width = widths.pop()
    if experts_per_group % width:
        raise ValueError(f"{experts_per_group} experts do not divide evenly over {width} GPUs")
    tokens = np.asarray(tokens_per_gpu)
    if tokens.ndim == 0:
        tokens = np.full(len(senders), tokens)
    if tokens.shape != (len(senders),) or tokens.dtype.kind not in "iu" or (tokens < 0).any():
        raise ValueError(f"tokens_per_gpu must be a whole number >= 0, or {len(senders)} of them")

    rng = np.random.default_rng(seed)
    if np.ndim(popularity) == 2:
        if len(popularity) != len(senders):
            raise ValueError(f"popularity has weights for {len(popularity)} GPUs, but the groups have "
                             f"{len(senders)} GPUs holding tokens")
        weights = np.stack([expert_weights(p, experts_per_group, k) for p in popularity])
    else:
        weights = np.tile(expert_weights(popularity, experts_per_group, k), (len(senders), 1))
    weights = weights[:, rng.permutation(experts_per_group)]        # the same placement for every GPU
    picks = np.zeros((len(senders), len(holders)), dtype=np.int64)
    row = 0
    for g, (token_gpus, _) in enumerate(groups):
        for _ in token_gpus:
            per_expert = sample_picks(int(tokens[row]), weights[row], k, rng)
            picks[row, g * width:(g + 1) * width] = per_expert.reshape(width, -1).sum(axis=1)
            row += 1
    if phase == "dispatch":
        return from_matrix(picks * token_bytes, senders, name, receivers=holders)
    return from_matrix(picks.T * token_bytes, holders, name, receivers=senders)


def busiest(req: DemandRequest) -> Tuple[float, float]:
    """(busiest sender, busiest receiver), each over the mean of the GPUs that send / receive."""
    sent, received = {}, {}
    for t in req.transfers:
        sent[t.src] = sent.get(t.src, 0) + t.bytes
        for d in t.dsts:
            received[d] = received.get(d, 0) + t.bytes
    return tuple(max(v.values()) * len(v) / sum(v.values()) for v in (sent, received))
