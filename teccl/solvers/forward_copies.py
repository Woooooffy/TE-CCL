"""
Same-epoch forwarding copies at a collapsed cell: the bin packing the coarse MILP must respect.

A coarse cell (a host) re-sends a chunk in the epoch it arrives only from the GPU the chunk landed
on (MILPFormulation.forward_dwell_constraints). Without switch copies a cell may send several
unicast copies at once, and on the GPUs those copies are a packing problem:

  * one coarse chunk (a column) is b fine identities (CoarseTopology.chunk_factor);
  * each identity lands on ONE GPU of the out-link's pool (abstract.forward_pools), and t copies
    of it in the arrival epoch need t units of that GPU's uplink, which carries C identities per
    epoch: an ITEM of size t;
  * every other use of the out-link in that epoch -- a later forward, a first send of the cell's
    own data -- can leave from any GPU of the pool, as can a 1-copy item, so those are size-1
    FILLERS.

Fillers fit whenever the link's total does, which the MILP's capacity row already enforces. So the
only extra condition is that the items of size >= 2 pack into the pool's GPUs. That is exactly a
covering by PATTERNS: a pattern is a multiset of sizes in 2..T whose sum is at most C and to which
no further size >= 2 fits (maximal). A packing of the items puts each GPU's items inside some
maximal pattern, and conversely a covering assigns each item to a slot of its own size; so

    items of size t <= sum_p count_p(t) * x_p  for every t >= 2,   sum_p x_p <= GPUs,

with x_p the number of GPUs using pattern p, holds iff the items pack. On pod_tapered_256gpu b4
(C = 4) the patterns are {4}, {3} and {2, 2}: two bundles sent 3 times plus one sent twice need
4 + 4 + 2 = 10 GPUs of 8 and do not fit, while 3, 3, 1, 1 fit (the 1s fill the 3s' gaps).
"""
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

# Beyond this many patterns per GPU capacity the pair keeps the one-copy rule instead (a capacity
# of ~25 identities per epoch with copies up to 25). Never reached on the current inputs (C <= 4).
MAX_PATTERNS = 500
INTEGRAL_TOL = 1e-6


def maximal_patterns(capacity: int, max_size: int) -> List[Tuple[int, ...]]:
    """The maximal multisets of sizes 2..min(max_size, capacity) with sum <= capacity, each as a
    non-increasing tuple. Empty when no size >= 2 fits."""
    top = min(max_size, capacity)
    if top < 2:
        return []
    out: List[Tuple[int, ...]] = []

    def grow(prefix: List[int], left: int, largest: int) -> None:
        extended = False
        for size in range(min(largest, left), 1, -1):
            extended = True
            grow(prefix + [size], left - size, size)
        if not extended and prefix:
            # Maximal: no size >= 2 fits in what is left. A pattern that still has room for a 2
            # (left >= 2) cannot reach here, since the loop above would have extended it.
            out.append(tuple(prefix))
        if len(out) > MAX_PATTERNS:
            raise _TooMany()

    grow([], capacity, top)
    return out


class _TooMany(Exception):
    pass


def pool_bins(pool: Dict[int, Tuple[float, float]], epoch_duration: float
              ) -> Optional[Dict[int, int]]:
    """Group a forwarding pool's GPUs by uplink capacity, in whole identities per epoch:
    {capacity C: number of GPUs}. None when the packing view does not hold: a capacity that is not
    a whole number of identities, or a GPU whose downlink from the bridged in-links cannot take as
    many identities as its uplink sends (the items land on the GPU that re-sends them)."""
    bins: Dict[int, int] = defaultdict(int)
    for _gpu, (up, down) in pool.items():
        c_up, c_down = up * epoch_duration, down * epoch_duration
        whole = round(c_up)
        if whole < 1 or abs(c_up - whole) > INTEGRAL_TOL or c_down < whole - INTEGRAL_TOL:
            return None
        bins[whole] += 1
    return dict(bins)


def bin_patterns(bins: Dict[int, int], max_size: int
                 ) -> Optional[List[Tuple[int, int, Tuple[int, ...]]]]:
    """Every (capacity, GPUs of that capacity, pattern) the covering rows use, or None when one
    capacity has more than MAX_PATTERNS of them."""
    out = []
    try:
        for capacity, count in sorted(bins.items()):
            out += [(capacity, count, p) for p in maximal_patterns(capacity, max_size)]
    except _TooMany:
        return None
    return out


def packs(items: Sequence[int], bins: Dict[int, int]) -> bool:
    """Whether items (sizes, any >= 1) pack into the bins with size-1 items as fillers: the
    reference the MILP rows are tested against (exhaustive, small inputs only)."""
    big = sorted((t for t in items if t >= 2), reverse=True)
    caps = sorted((c for c, n in bins.items() for _ in range(n)), reverse=True)
    if sum(items) > sum(caps):
        return False

    def place(i: int, room: List[int]) -> bool:
        if i == len(big):
            return True
        tried = set()
        for b in range(len(room)):
            if room[b] >= big[i] and room[b] not in tried:
                tried.add(room[b])
                room[b] -= big[i]
                if place(i + 1, room):
                    return True
                room[b] += big[i]
        return False

    return place(0, caps[:])
