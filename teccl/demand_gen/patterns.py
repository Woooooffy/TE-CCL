"""Test patterns: nccl-tests' and rccl-tests' AllToAllV matrices, and random demands.

A random demand is a function of its arguments and `seed` alone, so the command recorded in a demand
file reproduces it.
"""
import math
from typing import List, Optional, Sequence

import numpy as np

from teccl.demand_gen.basic import from_counts, from_matrix
from teccl.solvers.demand import DemandRequest
from teccl.solvers.demand_layout import COPY, REDUCE

RANDOM_SHAPES = ("alltoallv", "allgatherv", "reduce_scatterv")


def nccl_spread(P: int, size_bytes: int, elt_size: int = 4, spread: float = 1.0) -> np.ndarray:
    """nccl-tests src/alltoallv.cu's generated pattern: a uniform share plus `spread` of the row
    total weighted by the ring distance d = (j - i) mod P, each entry rounded down to 16 bytes.
    Computed in double precision and truncated, as the C code does."""
    if P < 2:
        raise ValueError("nccl_spread needs at least 2 ranks")
    if elt_size not in (1, 2, 4, 8, 16):
        raise ValueError(f"nccl_spread elt_size must divide 16, got {elt_size}")
    if not 0.0 <= spread <= 1.0:
        raise ValueError(f"nccl_spread spread must be in [0, 1], got {spread}")
    count = size_bytes // elt_size
    paramcount = (count // P) & ~(16 // elt_size - 1)
    total = paramcount * P * elt_size
    out = np.zeros((P, P), dtype=np.int64)
    for i in range(P):
        for j in range(P):
            d = (j - i) % P
            out[i][j] = int((1.0 - spread) * total / P + spread * d * total / (P * (P - 1) / 2)) & ~15
    return out


def rccl_rotated(P: int, count: int, elt_size: int = 4) -> np.ndarray:
    """rccl-tests src/alltoallv.cu: rank r sends ((i + r) % P) * chunk elements to rank i, and the
    remainder of its count * P elements to the rank at rotation 0."""
    if P < 2:
        raise ValueError("rccl_rotated needs at least 2 ranks")
    chunk = count * 2 // P
    rest = count * P - chunk * (P - 1) * P // 2
    out = np.zeros((P, P), dtype=np.int64)
    for r in range(P):
        for i in range(P):
            rot = (i + r) % P
            out[r][i] = (rot * chunk + (rest if rot == 0 else 0)) * elt_size
    return out


def pick_participants(gpus: Sequence[int], k: int, rng: np.random.Generator) -> List[int]:
    """`k` of `gpus` at random, ascending."""
    if not 2 <= k <= len(gpus):
        raise ValueError(f"participants must be between 2 and the {len(gpus)} GPUs, got {k}")
    return sorted(int(g) for g in rng.choice(np.asarray(gpus), size=k, replace=False))


def random_sizes(shape, low: int, high: int, align: int, log: bool,
                 rng: np.random.Generator) -> np.ndarray:
    """Multiples of `align` in [low, high]: uniform, or (`log`) uniform in the logarithm, which gives
    every order of magnitude the same share, as a sweep over message sizes does."""
    lo, hi = -(-low // align), high // align
    if align < 1 or low < 1 or lo > hi:
        raise ValueError(f"no multiple of {align} in [{low}, {high}] bytes (low must be positive)")
    if not log:
        return rng.integers(lo, hi + 1, size=shape) * align
    x = np.exp(rng.uniform(math.log(lo), math.log(hi + 1), size=shape))
    return np.clip(x.astype(np.int64), lo, hi) * align


def random_demand(shape: str, gpus: Sequence[int], low: int, high: int, seed: int,
                  participants: Optional[int] = None, density: float = 1.0, align: int = 4,
                  log: bool = False, name: Optional[str] = None) -> DemandRequest:
    """A random demand of `shape` over `participants` of `gpus` (default all of them), each transfer
    between `low` and `high` bytes. `density` is the probability that a pair of an alltoallv (or a
    contributor of the other two) sends at all. No GPU sends to itself in an alltoallv."""
    if shape not in RANDOM_SHAPES:
        raise ValueError(f"shape must be one of {RANDOM_SHAPES}, got {shape!r}")
    if not 0.0 < density <= 1.0:
        raise ValueError(f"density must be in (0, 1], got {density}")
    rng = np.random.default_rng(seed)
    chosen = sorted(gpus) if participants is None else pick_participants(gpus, participants, rng)
    P = len(chosen)
    size = (P, P) if shape == "alltoallv" else (P,)
    sizes = random_sizes(size, low, high, align, log, rng) * (rng.random(size) < density)
    if shape == "alltoallv":
        np.fill_diagonal(sizes, 0)
    if not sizes.any():
        raise ValueError("density left no transfer at all; raise it or change the seed")
    if shape == "alltoallv":
        return from_matrix(sizes, chosen, name or shape)
    return from_counts(sizes, chosen, REDUCE if shape == "reduce_scatterv" else COPY, name)
