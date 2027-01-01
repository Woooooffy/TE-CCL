"""
The FULL-MESH cell solver: a closed-form (Gurobi-free) schedule for a host whose GPUs are wired
pairwise, with no switch -- 4 H200 NVL cards on a 4-way NVLink bridge, or 2 on a 2-way one.

The third memoized row of the recursion's base-case table (teccl.hierarchy.solve), next to
crossbar_solve and ring_solve, and the same contract: a cell's IntraCellDemands in, its complete fine
schedule out, as IntraFlows in (band, local_round).

What contends is each directed LINK. A GPU can use all its n-1 links at once, but one peer never gets
more than one link's worth. So a band takes as long as its busiest link, and scheduling it is only a
matter of balancing the links. Two lowerings, both built for every band, the shorter kept (direct on
a tie, which has no forwarding):

    direct   the holder sends every receiver its copy. Link a->b carries all that a gives b. The best
             there is when the GPUs hold equal amounts (allgather, alltoall).
    spread   the holder sends each chunk to ONE receiver, which passes it on to the others. If V_s
             is what GPU s broadcasts to the whole cell, link a->b carries V_a/(n-1) from a itself
             and V_s/(n-1) for every other s: (all chunks - V_b) / (n-1), i.e. b's n-1 links in are
             equally busy, which no schedule can beat. It costs one extra hop. This is what saves a
             host whose network traffic lands on few of its GPUs: from one GPU of four, V chunks take
             about V/3 rounds instead of V.

Not done: relaying a chunk through a GPU that does not want it, which could speed up a large
transfer between ONE pair (staging to a gateway) by using the other GPUs' links.
"""
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from teccl.hierarchy.cell import Cell
from teccl.hierarchy.crossbar_solve import (_ENV_DEBUG, IntraFlow, _assign_bands, _Job, _p, _to_jobs,
                                            rounds_in)
from teccl.hierarchy.reconstruct import IntraCellDemand
from teccl.hierarchy.ring_solve import _assert_deliveries, _data_nodes, _schedule_band


def is_full_mesh(topology) -> bool:
    """No switch, and a link of one common rate from every data node to every other."""
    if getattr(topology, "switch_indices", None):
        return False
    nodes = _data_nodes(topology)
    rates = {topology.capacity[i][j] for i in nodes for j in nodes if i != j}
    return len(nodes) >= 2 and len(rates) == 1 and rates.pop() > 0


def _spread(jobs: Sequence[_Job], gpus: Sequence[int]) -> List[_Job]:
    """One band's direct jobs with every fan-out turned into: one receiver first, then from it to the
    others. The same data reaches the same GPUs. The first receiver is the one that keeps the links
    involved least busy."""
    fanouts: Dict[Tuple, List[_Job]] = defaultdict(list)
    for j in jobs:
        fanouts[(j.identities, j.src, j.hard, j.deadline_gap)].append(replace(j))
    load: Dict[Tuple[int, int], float] = defaultdict(float)
    out: List[_Job] = []
    for group in sorted(fanouts.values(), key=len):          # single sends first: nothing to choose
        if len(group) == 1:
            first = group[0]
        else:
            def busiest(j: _Job) -> Tuple[float, float, int]:
                onward = max(load[j.dst, k.dst] for k in group if k is not j)
                return max(load[j.src, j.dst], onward), load[j.src, j.dst] + onward, gpus.index(j.dst)
            first = min(group, key=busiest)
        sends = [first] + [replace(j, src=first.dst, predecessor=first)
                           for j in group if j is not first]
        for j in sends:
            load[j.src, j.dst] += j.volume
        out += sends
    return out


def _assert_links(flows: Sequence[IntraFlow], link_cap: float) -> None:
    """No directed link carries more than link_cap in any (band, round)."""
    used: Dict[Tuple[int, int, int, int], float] = defaultdict(float)
    for f in flows:
        for i in range(f.span):
            used[f.band, f.local_round + i, f.sender, f.receiver] += min(link_cap,
                                                                         f.volume - i * link_cap)
    for k, v in used.items():
        assert v <= link_cap + 1e-6, f"mesh link over-subscribed (band, round, from, to) {k}: {v}"


def schedule_cell(cell_id: int, cell: Cell, demands: Sequence[IntraCellDemand],
                  switch_copy: bool = False, port_cap: float = 1.0, debug: Optional[bool] = None,
                  subdivision: int = 1, topology=None,
                  free_rounds: Optional[Dict[int, int]] = None) -> List[IntraFlow]:
    """Schedule every intra-cell demand of one full-mesh cell. Signature-compatible with the other
    rows; here `port_cap` is what one LINK carries per round, and `switch_copy` means nothing (there
    is no switch). A band is direct if that fits its `free_rounds` or is as short as spreading."""
    debug = _ENV_DEBUG if debug is None else debug
    _p(debug, f"\n=== mesh schedule_cell {cell_id}: gpus={list(cell.gpus)}, "
              f"{len(demands)} intra demands ===")
    # The crossbar's own demand lowering: one deduplicated send per (chunk, GPU).
    jobs = _to_jobs(demands, cell, debug=debug, subdivision=subdivision)
    flows: List[IntraFlow] = []
    for band, direct in sorted(_assign_bands(jobs).items()):
        candidates = [_schedule_band(lowered, band, link_cap=port_cap, cell_id=cell_id,
                                     debug=debug)
                      for lowered in (_spread(direct, cell.gpus), direct)]
        spread, direct_flows = candidates
        free = (free_rounds or {}).get(band, 0)
        flows += min(direct_flows, spread, key=lambda f: max(free, rounds_in(f)))
        _p(debug, f"    [band {band}] direct {rounds_in(direct_flows)} vs spread "
                  f"{rounds_in(spread)} rounds")
    _assert_links(flows, port_cap)
    _assert_deliveries(flows, demands, f"full mesh of {list(cell.gpus)}")
    return flows
