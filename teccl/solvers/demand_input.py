"""Variable-size collective input: the `InstanceParams.demand` block, its generators, and what a
v-schedule reports about itself (teccl/demand_input_design.md §4, §8).

    "InstanceParams": {
      "collective": 7,
      "demand": {"source": "nccl_spread", "size_bytes": 268435456, "spread": 1.0,
                 "chunk": {"unit": {"bytes": 1048576}, "rounding": "ceil"}}
    }

`DemandInput.from_json` parses and validates the block (unknown keys are errors); `request_bytes`
realizes it over the topology's participants in ascending order (rank r = the r-th active GPU): a
P x P byte matrix, row = sending rank, for AllToAllV; a length-P byte vector, entry s = rank s's
contribution, for AllGatherV. `v_demand` quantizes it into chunks with the same `quantize` every
solve uses (teccl/solvers/quantize.py) and puts the topology into the chunk size it chose.

Sources (`demand.source`), by the layout kind they describe:

  AllToAllV (a P x P matrix):
    matrix_file   nccl-tests' NCCL_TESTS_ALLTOALLV_MATRIX_FILE format: whitespace-separated, row i
                  = sender i, entry [i][j] = bytes i -> j, exactly P x P
    matrix        the same, inline (a list of P lists)
    nccl_spread   nccl-tests' generated pattern (src/alltoallv.cu), bit for bit
    rccl_rotated  rccl-tests' alltoallv pattern (src/alltoallv.cu)
    moe_expected  the expected MoE dispatch (or combine) traffic for a known or predicted expert
                  popularity
  AllGatherV and ReduceScatterV (a length-P vector; one block per rank, wanted by -- or, for
  ReduceScatterV, reduced from -- every other rank):
    counts_file   whitespace-separated integers, entry s = rank s's bytes, exactly P of them (one
                  per line is what the replay file writes, as MPI_Allgatherv's recvcounts)
    counts        the same, inline (a list of P numbers)

Common fields: `unit` ("bytes", or "chunks" of the topology's chunk_size, data sources only),
`scale` (multiplies every entry, as NCCL_TESTS_ALLTOALLV_MATRIX_SCALE; rounded half up), `chunk`
(the root ChunkPolicy; default {"unit": {"bytes": chunk_size}, "rounding": "ceil"}) and
`max_identities` (a guard on the network chunk count, default 65536).

The AllToAllV diagonal is kept: it is the rank's local copy, counted in nccl-tests' bandwidth (and
ours), never a network demand. An AllGatherV rank's own block is likewise its local copy in its own
receive buffer, and also what it sends: every other rank wants it.
"""
import math
from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence

import numpy as np

from teccl.solvers.demand_layout import ALLGATHER, ALLTOALL, kind_of

SOURCE_FIELDS = {
    "matrix_file": ({"matrix_file"}, set()),
    "matrix": ({"matrix"}, set()),
    "nccl_spread": ({"size_bytes"}, {"elt_size", "spread"}),
    "rccl_rotated": ({"count"}, {"elt_size"}),
    "moe_expected": ({"tokens_per_rank", "bytes_per_token", "top_k", "num_experts"},
                     {"placement", "popularity", "hot_order", "phase"}),
    "counts_file": ({"counts_file"}, set()),
    "counts": ({"counts"}, set()),
}
COMMON_FIELDS = {"source", "unit", "scale", "chunk", "max_identities"}
# Sources that give the sizes themselves (rather than generating bytes), so they take unit "chunks".
DATA_SOURCES = ("matrix_file", "matrix", "counts_file", "counts")
# The layout kind each source describes: a matrix for AllToAllV, a vector for AllGatherV.
SOURCE_KIND = {"matrix_file": ALLTOALL, "matrix": ALLTOALL, "nccl_spread": ALLTOALL,
               "rccl_rotated": ALLTOALL, "moe_expected": ALLTOALL,
               "counts_file": ALLGATHER, "counts": ALLGATHER}


@dataclass
class DemandInput:
    source: str
    params: Dict
    unit: str = "bytes"
    scale: float = 1.0
    chunk: Optional[object] = None          # quantize.ChunkPolicy; None = the default
    max_identities: int = 65536

    @classmethod
    def from_json(cls, d: Dict) -> "DemandInput":
        from teccl.solvers.quantize import ChunkPolicy

        if not isinstance(d, dict) or "source" not in d:
            raise ValueError(f"InstanceParams.demand must be an object with a 'source', got {d!r}")
        source = d["source"]
        if source not in SOURCE_FIELDS:
            raise ValueError(f"unknown demand source {source!r}; expected one of "
                             f"{sorted(SOURCE_FIELDS)}")
        required, optional = SOURCE_FIELDS[source]
        missing = required - set(d)
        if missing:
            raise ValueError(f"demand source {source!r} needs {sorted(missing)}")
        unknown = set(d) - required - optional - COMMON_FIELDS
        if unknown:
            raise ValueError(f"unknown field(s) {sorted(unknown)} for demand source {source!r}; "
                             f"it takes {sorted(required | optional)} and the common "
                             f"{sorted(COMMON_FIELDS - {'source'})}")
        unit = d.get("unit", "bytes")
        if unit not in ("bytes", "chunks"):
            raise ValueError(f"demand unit must be 'bytes' or 'chunks', got {unit!r}")
        if unit == "chunks" and source not in DATA_SOURCES:
            raise ValueError(f"demand unit 'chunks' is for given sizes ({', '.join(DATA_SOURCES)}); "
                             f"{source!r} generates bytes")
        scale = d.get("scale", 1.0)
        if not (isinstance(scale, (int, float)) and scale > 0):
            raise ValueError(f"demand scale must be a positive number, got {scale!r}")
        max_identities = d.get("max_identities", 65536)
        if not (isinstance(max_identities, int) and max_identities > 0):
            raise ValueError(f"max_identities must be a positive int, got {max_identities!r}")
        chunk = ChunkPolicy.from_json(d["chunk"]) if "chunk" in d else None
        params = {k: d[k] for k in required | optional if k in d}
        return cls(source, params, unit, float(scale), chunk, max_identities)

    @property
    def kind(self) -> str:
        """The layout kind the source describes (SOURCE_KIND)."""
        return SOURCE_KIND[self.source]

    def request_bytes(self, P: int, chunk_bytes: int) -> np.ndarray:
        """The realized request in bytes (int64), `scale` applied: P x P for AllToAllV, length P for
        AllGatherV."""
        p = self.params
        if self.source == "counts_file":
            M = read_counts_file(p["counts_file"], P)
        elif self.source == "counts":
            M = _vector(p["counts"], P, "demand.counts")
        elif self.source == "matrix_file":
            M = read_matrix_file(p["matrix_file"], P)
        elif self.source == "matrix":
            M = _square(p["matrix"], P, "demand.matrix")
        elif self.source == "nccl_spread":
            M = nccl_spread(P, p["size_bytes"], p.get("elt_size", 4), p.get("spread", 1.0))
        elif self.source == "rccl_rotated":
            M = rccl_rotated(P, p["count"], p.get("elt_size", 4))
        else:
            M = moe_expected(P, **p)
        M = np.asarray(M, dtype=np.float64)
        if self.unit == "chunks":
            M = M * chunk_bytes
        if self.scale != 1.0:
            M = M * self.scale
        return np.floor(M + 0.5).astype(np.int64)


# --- generators ----------------------------------------------------------------------------------

def _square(rows, P: int, what: str) -> np.ndarray:
    M = np.asarray(rows, dtype=np.float64)
    if M.shape != (P, P):
        raise ValueError(f"{what} must be {P} x {P} (one row and column per participating GPU), "
                         f"got shape {M.shape}")
    if (M < 0).any() or not np.isfinite(M).all():
        raise ValueError(f"{what} entries must be finite and non-negative")
    return M


def _vector(values, P: int, what: str) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (P,):
        raise ValueError(f"{what} must hold {P} numbers (one per participating GPU), got shape "
                         f"{v.shape}")
    if (v < 0).any() or not np.isfinite(v).all():
        raise ValueError(f"{what} entries must be finite and non-negative")
    return v


def read_counts_file(path: str, P: int) -> np.ndarray:
    """Whitespace-separated integer byte counts, entry s = rank s's contribution (the format
    write_replay writes for a vector, one per line)."""
    with open(path) as f:
        tokens = f.read().split()
    try:
        values = [int(x) for x in tokens]
    except ValueError as e:
        raise ValueError(f"{path}: entries must be integer byte counts ({e})") from None
    return _vector(values, P, path)


def read_matrix_file(path: str, P: int) -> np.ndarray:
    """nccl-tests' NCCL_TESTS_ALLTOALLV_MATRIX_FILE: whitespace-separated, row i = sender i."""
    with open(path) as f:
        rows = [line.split() for line in f if line.strip()]
    try:
        values = [[int(x) for x in row] for row in rows]
    except ValueError as e:
        raise ValueError(f"{path}: entries must be integer byte counts ({e})") from None
    if any(len(r) != len(values) for r in values):
        raise ValueError(f"{path}: rows have different lengths; the matrix must be square")
    return _square(values, P, path)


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


def distinct_topk_probability(weights: np.ndarray, top_k: int) -> np.ndarray:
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


def moe_picks(num_experts: int, popularity, top_k: int) -> np.ndarray:
    """Expected picks of each expert by one token: at most 1 each (a token's top_k experts are
    different ones), top_k in all. {"zipf": a} gives the picks by POPULARITY RANK (index 0 =
    hottest), drawn without replacement with weights (r + 1)^-a. An explicit list is by expert id
    and is the measured LOAD: expert e's share of all picks, in any scale; a share above 1 / top_k
    is impossible and refused."""
    if isinstance(popularity, dict):
        if set(popularity) != {"zipf"}:
            raise ValueError(f"popularity must be a list or {{'zipf': alpha}}, got {popularity!r}")
        a = float(popularity["zipf"])
        if a < 0:
            raise ValueError(f"zipf alpha must be >= 0, got {a}")
        return distinct_topk_probability(
            np.array([(r + 1.0) ** -a for r in range(num_experts)]), top_k)
    w = np.asarray(popularity, dtype=np.float64)
    if w.shape != (num_experts,) or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"popularity must be {num_experts} non-negative weights, not all 0")
    picks = top_k * w / w.sum()
    if (picks > 1 + 1e-9).any():
        e = int(picks.argmax())
        raise ValueError(f"popularity gives expert {e} {picks[e]:.3f} picks per token, but a token "
                         f"picks an expert at most once: with top_k {top_k} no expert's share of "
                         f"the load can exceed 1/{top_k}")
    return picks


def moe_expected(P: int, tokens_per_rank, bytes_per_token: int, top_k: int, num_experts: int,
                 placement: Optional[Sequence[int]] = None, popularity=None,
                 hot_order: Optional[str] = None, phase: str = "dispatch") -> np.ndarray:
    """The EXPECTED bytes of top-k routing. Dispatch: B[s][t] = tokens_s * picks[t] *
    bytes_per_token, with picks[t] the expected picks per token of the experts placed on rank t
    (`moe_picks`). `phase` "combine" is its transpose: every expert output returns to the token's
    rank. An expectation, not a sample: the typical predicted matrix a schedule would be built for.
    One copy per (token, expert): per-node dedup (a token sent once per node) makes it a multicast
    and is not modelled here (phase P7).

    `placement[e]` is expert e's rank slot (default: E/P contiguous experts per rank). For a zipf
    popularity, `hot_order` places the popularity ranks: "spread" (default) deals them round-robin
    over the ranks, so the hottest experts sit on different ranks; "packed" fills each rank's
    experts in order, so rank 0 holds the hottest. An explicit popularity list is by expert id and
    takes no hot_order."""
    if phase not in ("dispatch", "combine"):
        raise ValueError(f"phase must be 'dispatch' or 'combine', got {phase!r}")
    if top_k < 1 or top_k > num_experts:
        raise ValueError(f"top_k must be in [1, num_experts={num_experts}], got {top_k}")
    tokens = (np.full(P, tokens_per_rank, dtype=np.float64) if np.isscalar(tokens_per_rank)
              else np.asarray(tokens_per_rank, dtype=np.float64))
    if tokens.shape != (P,) or (tokens < 0).any():
        raise ValueError(f"tokens_per_rank must be a non-negative int or {P} of them")
    if placement is None:
        if num_experts % P:
            raise ValueError(f"the default placement needs num_experts ({num_experts}) to be a "
                             f"multiple of the {P} ranks; give an explicit placement")
        placement = [e // (num_experts // P) for e in range(num_experts)]
    placement = list(placement)
    if len(placement) != num_experts or any(not 0 <= r < P for r in placement):
        raise ValueError(f"placement must give each of the {num_experts} experts a rank in "
                         f"0..{P - 1}")
    if popularity is None:
        popularity = {"zipf": 0.0}
    picks = moe_picks(num_experts, popularity, top_k)
    if isinstance(popularity, dict):
        hot_order = hot_order or "spread"
        if hot_order not in ("spread", "packed"):
            raise ValueError(f"hot_order must be 'spread' or 'packed', got {hot_order!r}")
        per_rank = [[e for e in range(num_experts) if placement[e] == r] for r in range(P)]
        if hot_order == "packed":
            order = [e for experts in per_rank for e in experts]
        else:
            order = [experts[i] for i in range(max(map(len, per_rank)))
                     for experts in per_rank if i < len(experts)]
        by_id = np.zeros(num_experts)
        by_id[order] = picks
        picks = by_id
    elif hot_order is not None:
        raise ValueError("hot_order applies to a zipf popularity, not an explicit list")
    picks_on = np.zeros(P)
    for e, r in enumerate(placement):
        picks_on[r] += picks[e]
    B = tokens[:, None] * picks_on[None, :] * bytes_per_token
    return B if phase == "dispatch" else B.T


# --- solve-side ----------------------------------------------------------------------------------

def v_demand(instance, topology):
    """The variable-size collective `instance` asks for, as a Demand over `topology`'s participants,
    with `topology` put into the chunk size the root policy chose (idempotent)."""
    from teccl.solvers.demand import participants
    from teccl.solvers.quantize import ByteRequest, ChunkPolicy, quantize

    if instance.demand is None:
        raise ValueError(f"{instance.collective.name} needs InstanceParams.demand: the bytes per "
                         f"(source, destination), see teccl/solvers/demand_input.py")
    if instance.num_chunks != 1:
        raise ValueError(f"{instance.collective.name} takes its size from InstanceParams.demand; "
                         f"leave num_chunks at 1 (got {instance.num_chunks})")
    inp = DemandInput.from_json(instance.demand)
    kind = kind_of(instance.collective.name.lower())
    if inp.kind != kind:
        wants = sorted(src for src, k in SOURCE_KIND.items() if k == kind)
        raise ValueError(f"demand source {inp.source!r} describes a {inp.kind} request, but "
                         f"{instance.collective.name} is a {kind}; use one of {wants}")
    ranks = participants(topology)
    # The matrix's "chunks" unit and the default chunk are the topology's chunk_size AS BUILT, not
    # after a previous call put it into the chosen unit.
    built = getattr(topology, "built_chunk_size", topology.chunk_size)
    chunk_bytes = int(round(built * 1e9))
    B = inp.request_bytes(len(ranks), chunk_bytes)
    policy = inp.chunk or ChunkPolicy({"bytes": chunk_bytes}, "ceil")
    q = quantize(ByteRequest(kind, tuple(ranks), B, len(topology.capacity),
                             inp.max_identities), policy)
    if not hasattr(topology, "built_chunk_size"):
        topology.built_chunk_size = topology.chunk_size
    topology.set_chunk_bytes(q.unit)
    if instance.collective.name.lower() in REDUCING:
        return replace(q.demand, combining=True)
    return q.demand


def max_rank_chunks(layout) -> int:
    """The most chunks any rank sends or receives over the network: the busiest port's load, which
    sizes the initial feasible-time estimate of a v-collective (scheduler)."""
    return max(max(layout.send_chunks(r, network_only=True), layout.recv_chunks(r, network_only=True))
               for r in layout.ranks)


EXHAUSTIVE_CUT_NODES = 20


def cut_bound(requested, ranks: Sequence[int], topology, kind: str = ALLTOALL) -> Dict:
    """Seconds no schedule can beat: for a set S of nodes, every byte that must get from a rank in
    S to a rank outside it crosses the links leaving S, so T >= bytes(S -> not S) / capacity(S ->
    not S).

    AllToAllV (`requested` P x P): bytes(S -> not S) sums the blocks from ranks in S to ranks
    outside. AllGatherV (`requested` of length P): a rank's block is wanted by every other rank, so
    it must cross once if its rank is in S and some rank is not -- ONCE, as a copy (at a switch, or
    by a relaying GPU) may fan it out beyond the cut; this is the bound with copying allowed.

    Every S when the graph has at most EXHAUSTIVE_CUT_NODES nodes; otherwise every single node
    and every declared cell (a host), each with its complement. The per-GPU family alone is weak
    on real hosts -- a GPU's NVSwitch port is far faster than the NIC its traffic must leave by,
    and several GPUs may share that NIC -- which is what the cells catch."""
    n = len(topology.capacity)
    cap = np.asarray(topology.capacity, dtype=np.float64) * (topology.chunk_size * 1e9)
    idx = np.asarray(ranks)
    if n <= EXHAUSTIVE_CUT_NODES:
        masks = ((np.arange(1, 2 ** n - 1)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
        searched = "every node subset"
    else:
        sets = [[v] for v in range(n)] + [list(c.members) for c in getattr(topology, "cells", [])]
        masks = np.zeros((2 * len(sets), n))
        for r, members in enumerate(sets):
            masks[2 * r, members] = 1.0
            masks[2 * r + 1] = 1.0
            masks[2 * r + 1, members] = 0.0
        searched = "single nodes and cells, with their complements"
    out = 1.0 - masks
    if kind == ALLTOALL:
        B = np.asarray(requested, dtype=np.float64).copy()
        np.fill_diagonal(B, 0.0)
        traffic = np.zeros((n, n))
        traffic[np.ix_(idx, idx)] = B
        volume = ((masks @ traffic) * out).sum(axis=1)
    elif kind == ALLGATHER:
        inside = masks[:, idx]
        volume = (inside @ np.asarray(requested, dtype=np.float64)) * (inside < 1).any(axis=1)
    else:
        raise ValueError(f"no cut bound for a {kind} request")
    capacity = ((masks @ cap) * out).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(volume > 0, volume / capacity, 0.0)
    best = int(np.argmax(t))
    inside = [int(v) for v in np.flatnonzero(masks[best])]
    return {"bound_s": float(t[best]), "cut": inside if len(inside) <= 32 else f"{len(inside)} nodes",
            "cuts_searched": searched}


def demand_report(units, topology, finish_time_s: float, orbit_size: Optional[int] = None) -> Dict:
    """What a v-schedule reports (design §8): nccl-tests' bandwidth, the busiest ranks, the padding
    the rounding cost, and how far the makespan is from a cut bound on the requested bytes.

    `network_bytes` is what must leave its rank at least once (AllToAllV: the off-diagonal blocks;
    AllGatherV: every block, once however many ranks want it), `network_chunks` the same in chunks,
    and `delivered_chunks` counts each chunk once per rank that receives it. algbw is nccl-tests':
    the per-rank buffer over the time -- for AllToAll its busiest rank's send or receive buffer,
    for AllGather the receive buffer every rank ends with (the sum of the contributions)."""
    layout = units.layout
    B = np.asarray(units.requested, dtype=np.int64)
    ranks = list(layout.ranks)
    P = len(ranks)
    if layout.kind == ALLTOALL:
        send, recv = B.sum(axis=1), B.sum(axis=0)
        network = int(B.sum() - np.diag(B).sum())
        buffer = int(np.maximum(send, recv).max())
        network_chunks = sum(layout.send_chunks(r, network_only=True) for r in ranks)
    else:
        send, recv = B, B.sum() - B          # a block leaves once; a rank receives every other one
        network = int(B.sum()) if P > 1 else 0
        buffer = int(B.sum())
        network_chunks = int(sum(layout.counts)) if P > 1 else 0
    padding = units.padding_bytes(network_only=True)
    lb = cut_bound(B, ranks, topology, layout.kind)
    bound = lb["bound_s"]
    algbw = buffer / finish_time_s / 1e9 if finish_time_s else 0.0

    def attained(v):
        return {"bytes": int(v.max()), "ranks": [ranks[i] for i in np.flatnonzero(v == v.max())]}

    return {
        "requested_bytes": int(B.sum()),
        "network_bytes": network,
        "unit_bytes": units.unit_bytes,
        "rounding": units.rounding,
        "network_chunks": network_chunks,
        "delivered_chunks": sum(layout.recv_chunks(r, network_only=True) for r in ranks),
        "padding_bytes": padding,
        "padding_fraction": padding / network if network else 0.0,
        "max_send_bytes": attained(send),
        "max_recv_bytes": attained(recv),
        "makespan_s": finish_time_s,
        "algbw_GBps": algbw,
        "busbw_GBps": algbw * (P - 1) / P,
        "lower_bound_s": bound,
        "lower_bound_cut": lb["cut"],
        "lower_bound_cuts_searched": lb["cuts_searched"],
        "makespan_over_bound": finish_time_s / bound if bound else None,
        "symmetry_group_order": orbit_size,
    }


def attach_demand_section(info: Dict, units, topology, collective: str,
                          orbit_size: Optional[int] = None, refinement: int = 1,
                          levels: Optional[Sequence[Dict]] = None) -> None:
    """Write a v-schedule's "12-Demand" section into `info` (and make "5-Algo_Bandwidth" its
    nccl-tests algbw), from its finish time. `refinement` is the sub-chunk refinement Q its labels
    carry (a hierarchical schedule's); `levels` a hierarchical solve's per-level chunk units."""
    report = demand_report(units, topology, info["4-Collective_Finish_Time"], orbit_size)
    info["5-Algo_Bandwidth"] = report["algbw_GBps"]
    section = demand_section(units, report, collective)
    section["refinement"] = refinement
    if levels is not None:
        section["levels"] = [dict(lv) for lv in levels]
    info["12-Demand"] = section


def demand_section(units, report: Dict, collective: str = "alltoallv") -> Dict:
    """The schedule's "12-Demand" section: what the chunk labels mean, and how good the schedule
    is in the v-collective's own terms."""
    return {
        "collective": collective,
        "layout": units.layout.to_json(),
        "unit_bytes": units.unit_bytes,
        "rounding": units.rounding,
        "refinement": 1,
        "requested_bytes": np.asarray(units.requested).tolist(),
        "report": report,
    }


# The replay file next to a v-schedule, by collective: what `write_replay` writes there.
REPLAY_SUFFIX = {"alltoallv": "_a2av_matrix.txt", "allgatherv": "_agv_counts.txt",
                 "reduce_scatterv": "_rsv_counts.txt"}

# The variable-size collectives that reduce: their demand is the multicast one with `combining`,
# solved as its dual (teccl/reduction.py), exactly as REDUCE_SCATTER is ALLGATHER's.
REDUCING = ("reduce_scatterv",)


def write_replay(path: str, requested) -> None:
    """The realized request, so the same traffic can be replayed: a matrix in nccl-tests'
    NCCL_TESTS_ALLTOALLV_MATRIX_FILE format (row i = sender i), or a vector one count per line (what
    the counts_file source reads; nccl-tests has no AllGatherV)."""
    R = np.asarray(requested, dtype=np.int64)
    with open(path, "w") as f:
        for row in (R if R.ndim == 2 else R[:, None]):
            f.write(" ".join(str(int(x)) for x in row) + "\n")
