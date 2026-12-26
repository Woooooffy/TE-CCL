"""What a schedule solved from a demand file says about itself: its "12-Demand" section, the report
in it (sizes, padding, distance from a lower bound), and the replay file next to it.

    "12-Demand": { "collective": <name>, "op": ..., "unit_bytes": ..., "rounding": ..., "refinement": Q,
                   "transfers": [ {"src": 0, "dst": ["0-31"], "bytes": 1000, "chunks": 2}, ... ],
                   "report": {...}, "levels": [...] }

`transfers` are the demand file's, each with its size in chunks: all ncclize needs to know what the
chunk labels mean (demand_layout.section_layout). A schedule of a uniform collective has no section.
"""
from typing import Dict, Optional, Sequence

import numpy as np

from teccl.solvers.demand_layout import ALLTOALL, REDUCE, DemandLayout, write_record

EXHAUSTIVE_CUT_NODES = 20


def max_rank_chunks(layout: DemandLayout) -> int:
    """The most chunks any rank sends or receives over the network: the busiest port's load, which
    sizes the initial feasible-time estimate (scheduler)."""
    load = {(r, way): 0 for r in layout.ranks for way in ("out", "in")}
    for b in layout.blocks:
        load[b.src, "out"] += b.chunks * len(b.receivers)
        for t in b.receivers:
            load[t, "in"] += b.chunks
    return max(load.values())


def cut_bound(transfers: Sequence, topology) -> Dict:
    """Seconds no schedule can beat: for a set S of nodes, every byte that must get from S to a node
    outside it crosses the links leaving S, so T >= bytes(S -> not S) / capacity(S -> not S).

    A transfer counts for S if its source is in S and some destination is not -- ONCE, however many
    destinations are outside: a copy (at a switch, or by a relaying GPU) may fan it out beyond the
    cut. This is the bound with copying allowed.

    Every S when the graph has at most EXHAUSTIVE_CUT_NODES nodes; otherwise every single node
    and every declared cell (a host), each with its complement. The per-GPU family alone is weak
    on real hosts -- a GPU's NVSwitch port is far faster than the NIC its traffic must leave by,
    and several GPUs may share that NIC -- which is what the cells catch."""
    n = len(topology.capacity)
    cap = np.asarray(topology.capacity, dtype=np.float64) * (topology.chunk_size * 1e9)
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
    by_dsts: Dict = {}
    for t in transfers:
        by_dsts.setdefault(t.dsts, np.zeros(n))[t.src] += t.bytes
    volume = np.zeros(len(masks))
    for dsts, held in by_dsts.items():
        volume += (masks @ held) * (masks[:, list(dsts)] < 1).any(axis=1)
    capacity = ((masks @ cap) * (1.0 - masks)).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(volume > 0, volume / capacity, 0.0)
    best = int(np.argmax(t))
    inside = [int(v) for v in np.flatnonzero(masks[best])]
    return {"bound_s": float(t[best]), "cut": inside if len(inside) <= 32 else f"{len(inside)} nodes",
            "cuts_searched": searched}


def demand_report(units, topology, finish_time_s: float, orbit_size: Optional[int] = None) -> Dict:
    """Sizes, padding, nccl-tests' bandwidth, and how far the makespan is from the cut bound on the
    requested bytes. `topology` is the one the multicast (or a reduction's dual) was solved on.

    `network_bytes` is what must leave its rank at least once, each transfer counted once however
    many ranks want it; `network_chunks` the same in chunks; `delivered_chunks` counts a chunk once
    per rank that receives it. `max_send_bytes` / `max_recv_bytes` are the largest input and output
    BUFFER of any rank, local blocks included. algbw is nccl-tests': the larger of the two over the
    time, and busbw = algbw * (P - 1) / P. A reduction's buffers are its dual's, swapped."""
    transfers, layout = units.request.transfers, units.layout
    held, gets = ({r: 0 for r in layout.ranks} for _ in range(2))
    for t in transfers:
        held[t.src] += t.bytes
        for r in t.dsts:
            gets[r] += t.bytes
    send, recv = (gets, held) if units.request.op == REDUCE else (held, gets)
    network = sum(t.bytes for t in transfers if t.network)
    padding = units.padding_bytes()
    lb = cut_bound(transfers, topology)
    bound = lb["bound_s"]
    buffer = max(*send.values(), *recv.values())
    algbw = buffer / finish_time_s / 1e9 if finish_time_s else 0.0
    P = len(layout.ranks)

    def largest(v):
        top = max(v.values())
        return {"bytes": top, "ranks": [r for r in layout.ranks if v[r] == top]}

    return {
        "requested_bytes": sum(t.bytes for t in transfers),
        "network_bytes": network,
        "unit_bytes": units.unit_bytes,
        "rounding": units.rounding,
        "network_chunks": sum(b.chunks for b in layout.blocks if b.receivers),
        "delivered_chunks": sum(b.chunks * len(b.receivers) for b in layout.blocks),
        "padding_bytes": padding,
        "padding_fraction": padding / network if network else 0.0,
        "max_send_bytes": largest(send),
        "max_recv_bytes": largest(recv),
        "makespan_s": finish_time_s,
        "algbw_GBps": algbw,
        "busbw_GBps": algbw * (P - 1) / P,
        "lower_bound_s": bound,
        "lower_bound_cut": lb["cut"],
        "lower_bound_cuts_searched": lb["cuts_searched"],
        "makespan_over_bound": finish_time_s / bound if bound else None,
        "symmetry_group_order": orbit_size,
    }


def attach_demand_section(info: Dict, units, topology, orbit_size: Optional[int] = None,
                          refinement: int = 1, levels: Optional[Sequence[Dict]] = None) -> None:
    """Write the "12-Demand" section into `info` (and make "5-Algo_Bandwidth" its nccl-tests algbw),
    from its finish time. `refinement` is the sub-chunk refinement Q its labels carry (a hierarchical
    schedule's); `levels` a hierarchical solve's per-level chunk units."""
    report = demand_report(units, topology, info["4-Collective_Finish_Time"], orbit_size)
    info["5-Algo_Bandwidth"] = report["algbw_GBps"]
    request = units.request
    info["12-Demand"] = {
        "collective": request.name,
        "op": request.op,
        "unit_bytes": units.unit_bytes,
        "rounding": units.rounding,
        "refinement": refinement,
        "transfers": [write_record(t.src, t.dsts, request.op, bytes=t.bytes, chunks=b.chunks)
                      for t, b in zip(request.transfers, units.layout.blocks)],
        "report": report,
        **({"levels": [dict(lv) for lv in levels]} if levels is not None else {}),
    }


def write_replay(path: str, units) -> Optional[str]:
    """An AllToAllV-shaped copy as nccl-tests' NCCL_TESTS_ALLTOALLV_MATRIX_FILE next to the schedule
    at `path`, to run the same traffic there: row i = the i-th GPU taking part, entry j = its bytes
    to the j-th. Returns the file written; None for any other demand, which nccl-tests cannot run and
    whose demand file is the record of it."""
    request = units.request
    if request.op == REDUCE or units.layout.shape() != ALLTOALL:
        return None
    slot = {r: i for i, r in enumerate(units.layout.ranks)}
    M = [[0] * len(slot) for _ in slot]
    for t in request.transfers:
        M[slot[t.src]][slot[t.dsts[0]]] = t.bytes
    out = path + "_a2av_matrix.txt"
    with open(out, "w") as f:
        for row in M:
            f.write(" ".join(map(str, row)) + "\n")
    return out
