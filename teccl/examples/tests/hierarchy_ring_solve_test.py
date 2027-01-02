"""
Gurobi-free structural tests for the RING base-case row (teccl.hierarchy.ring_solve), the peer of
teccl.hierarchy.crossbar_solve in the recursion's closed-form dispatch table.

  [1] is_ring / ring_topology_order: what counts as a ring (uni- and bidirectional), and what does
      not (a chord, two cycles, a switch, a path).
  [2] the dispatch table: a physical ring goes to the ring row whether it is a cell's interior or a
      level's graph, a switched cell to the crossbar row.
  [3] ring allgather on a one-way 8-GPU ring: recovers the textbook N-1 rounds with a perfect matching
      per round.
  [4] a bidirectional ring routes the shorter way.
  [5]-[7] sub-chunk coalescing: merged where it costs no round, and only within one band.

Run from the repo root (in the teccl env):
    python -m teccl.examples.tests.hierarchy_ring_solve_test
"""
from collections import defaultdict
from types import SimpleNamespace

from teccl.hierarchy import solve as solve_mod
from teccl.hierarchy.cell import Cell
from teccl.hierarchy.reconstruct import IntraCellDemand
from teccl.hierarchy.ring_solve import (CW, CCW, RingOrder, is_ring, ring_topology_order,
                                        schedule_cell)

# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _graph(n, edges, switches=(), passive=()):
    """A minimal Topology-shaped stand-in: is_ring/is_crossbar read only these three attributes."""
    cap = [[0.0] * n for _ in range(n)]
    for u, v in edges:
        cap[u][v] = 1.0
    return SimpleNamespace(capacity=cap, switch_indices=list(switches),
                           passive_indices=list(passive))


def _cycle(n, both=True):
    e = [(i, (i + 1) % n) for i in range(n)]
    if both:
        e += [((i + 1) % n, i) for i in range(n)]
    return _graph(n, e)


def _star(n_gpus):
    """n GPUs hanging off one switch: the NVSwitch / crossbar shape."""
    sw = n_gpus
    e = [(i, sw) for i in range(n_gpus)] + [(sw, i) for i in range(n_gpus)]
    return _graph(n_gpus + 1, e, switches=[sw])


def _ring_cell(n):
    return Cell(members=list(range(n)), gpus=list(range(n)), internal_switches=[])


def _one_way(n, demands, **kw):
    return schedule_cell(0, _ring_cell(n), demands, debug=False, topology=_cycle(n, both=False), **kw)


def _per_round(flows):
    """(band, round) -> (senders, receivers) counted per GPU."""
    tx, rx = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for f in flows:
        for i in range(f.span):
            tx[(f.band, f.local_round + i)][f.sender] += 1
            rx[(f.band, f.local_round + i)][f.receiver] += 1
    return tx, rx


def _peers(flows):
    """distinct inbound and outbound peers per GPU across the WHOLE schedule."""
    inc, out = defaultdict(set), defaultdict(set)
    for f in flows:
        inc[f.receiver].add(f.sender)
        out[f.sender].add(f.receiver)
    return inc, out


# ---------------------------------------------------------------------------------------------
# [1] detection
# ---------------------------------------------------------------------------------------------
def test_detection():
    bi = ring_topology_order(_cycle(8, both=True))
    assert bi is not None and bi.bidirectional and len(bi.gpus) == 8, bi
    assert set(bi.gpus) == set(range(8))
    # consecutive in the detected order means adjacent in the graph
    for i in range(8):
        u, v = bi.gpus[i], bi.gpus[(i + 1) % 8]
        assert bi.is_edge(u, v), (u, v)

    uni = ring_topology_order(_cycle(6, both=False))
    assert uni is not None and not uni.bidirectional, uni
    assert uni.directions() == (CW,)

    # a ring wired the other way round is still a ring, just re-oriented
    rev = ring_topology_order(_graph(5, [((i + 1) % 5, i) for i in range(5)]))
    assert rev is not None and not rev.bidirectional

    assert not is_ring(_star(8)), "an NVSwitch cell is a crossbar, not a physical ring"
    assert not is_ring(_graph(4, [(0, 1), (1, 2), (2, 3)])), "a path is not a ring"
    # a chord: every optimal-schedule claim the row makes would be wrong
    chorded = _cycle(6, both=True)
    chorded.capacity[0][3] = chorded.capacity[3][0] = 1.0
    assert not is_ring(chorded), "a cycle with a chord must be rejected"
    # two disjoint triangles
    two = _graph(6, [(0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2),
                     (3, 4), (4, 5), (5, 3), (4, 3), (5, 4), (3, 5)])
    assert not is_ring(two), "two disjoint cycles must be rejected"
    assert not is_ring(_cycle(2, both=True)), "a 2-node ring is a direct link, not a ring"

    # distances and directions
    o = RingOrder(gpus=(0, 1, 2, 3, 4, 5, 6, 7), bidirectional=True)
    assert o.distance(0, 3, CW) == 3 and o.distance(0, 3, CCW) == 5
    assert o.best_direction(0, 3) == CW and o.best_direction(0, 5) == CCW
    assert o.best_direction(0, 4) == CW, "an exact tie goes clockwise"
    assert o.node_at(0, 3, CCW) == 5
    print("  [1] detection: uni/bi rings, re-orientation, and the four rejections OK")


# ---------------------------------------------------------------------------------------------
# [2] the dispatch table
# ---------------------------------------------------------------------------------------------
def test_dispatch():
    star, ring = _star(8), _cycle(8)
    for cell_fabric in (True, False):
        assert solve_mod._memoized_row(star, cell_fabric=cell_fabric).name == "crossbar"
        assert solve_mod._memoized_row(ring, cell_fabric=cell_fabric).name == "ring"
    # a shape neither row claims still falls through to a real solver
    assert solve_mod._memoized_row(_graph(4, [(0, 1), (1, 2), (2, 3)])) is None
    print("  [2] dispatch: switched -> crossbar, physical ring -> ring, a path -> neither OK")


# ---------------------------------------------------------------------------------------------
# [3] the textbook ring allgather
# ---------------------------------------------------------------------------------------------
def test_ring_allgather():
    """8 GPUs, each broadcasting its own chunk to the other 7 -- the allgather shape.

    On a unidirectional ring the answer is the classic one: 7 rounds, and in EVERY round every GPU
    sends exactly one chunk and receives exactly one. That per-round perfect matching is the
    property the row exists to make structural, so it is checked directly rather than inferred from
    the round count.
    """
    n = 8
    demands = [IntraCellDemand(cell=0, kind="self_distribution", identity=(g, 0), src_gpu=g,
                               dst_gpus=tuple(x for x in range(n) if x != g), volume=1.0,
                               deadline_epoch=0)
               for g in range(n)]
    flows = _one_way(n, demands)

    assert len(flows) == n * (n - 1), f"expected {n * (n - 1)} hops, got {len(flows)}"
    rounds = max(f.local_round for f in flows) + 1
    assert rounds == n - 1, f"ring allgather should take {n - 1} rounds, took {rounds}"

    tx, rx = _per_round(flows)
    for key in sorted(tx):
        assert set(tx[key].values()) == {1} and len(tx[key]) == n, (key, dict(tx[key]))
        assert set(rx[key].values()) == {1} and len(rx[key]) == n, (key, dict(rx[key]))

    inc, out = _peers(flows)
    assert all(len(v) == 1 for v in inc.values()), "a ring gives each GPU ONE inbound peer"
    assert all(len(v) == 1 for v in out.values()), "a ring gives each GPU ONE outbound peer"
    print(f"  [3] ring allgather: {len(flows)} hops in {rounds} rounds, perfect matching every "
          f"round, 1 peer in / 1 peer out OK")


def test_ring_bidirectional_halves_depth():
    """A PHYSICAL bidirectional ring routes the shorter way, halving the chain depth."""
    n = 8
    gpus = list(range(n))
    cell = Cell(members=gpus, gpus=gpus, internal_switches=[])
    demands = [IntraCellDemand(cell=0, kind="self_distribution", identity=(0, 0), src_gpu=0,
                               dst_gpus=tuple(range(1, n)), volume=1.0, deadline_epoch=0)]
    flows = schedule_cell(0, cell, demands, debug=False, topology=_cycle(n, both=True))
    assert len(flows) == n - 1, f"one broadcast is still {n - 1} hops, got {len(flows)}"
    rounds = max(f.local_round for f in flows) + 1
    assert rounds == 4, f"splitting both ways should take ceil(7/2)=4 rounds, took {rounds}"
    assert {f.sender for f in flows} | {f.receiver for f in flows} == set(gpus)
    assert all(f.via_switch is None for f in flows), "a physical ring hop has no switch"
    print(f"  [4] bidirectional ring: {len(flows)} hops, depth {rounds} (vs 7 unidirectional) OK")


# ---------------------------------------------------------------------------------------------
# [5]-[7] sub-chunk coalescing
# ---------------------------------------------------------------------------------------------
def _refined_allgather(n, q):
    """The allgather shape after refinement: every GPU broadcasts its chunk as q sub-chunks."""
    return [IntraCellDemand(cell=0, kind="self_distribution", identity=(g, j), src_gpu=g,
                            dst_gpus=tuple(x for x in range(n) if x != g), volume=1.0,
                            deadline_epoch=0)
            for g in range(n) for j in range(q)]


def test_coalesce_link_bound_shape():
    """On the fan-out shape the whole refined chunk merges, and it costs nothing.

    Every directed edge carries every source's arc, so the link bound dwarfs the chain depth and
    `L * q` fits inside it. The q sub-chunks then travel as ONE transfer per hop -- which is the
    whole point, because the stitch puts one transfer in one fine epoch and ncclize can emit it as
    a single cnt=q operation instead of q of them.
    """
    n, q = 8, 4
    demands = _refined_allgather(n, q)

    split = _one_way(n, demands, subdivision=1)
    merged = _one_way(n, demands, subdivision=q)

    assert len(split) == n * (n - 1) * q, f"unmerged should be {n * (n - 1) * q}, got {len(split)}"
    assert len(merged) == n * (n - 1), f"merged should be {n * (n - 1)}, got {len(merged)}"
    assert all(len(f.identities) == q and f.volume == q and f.span == q for f in merged), \
        "every hop should carry the whole refined chunk"
    # The sub-chunk labels of one transfer must be CONSECUTIVE, or ncclize's contiguous-interval
    # merge cannot put them back together whatever the epochs say.
    for f in merged:
        labels = [c for _s, c in f.identities]
        assert labels == list(range(labels[0], labels[0] + q)), labels

    r_split = max(f.local_round + f.span for f in split)
    r_merged = max(f.local_round + f.span for f in merged)
    assert r_merged == r_split, f"coalescing must not cost rounds: {r_split} -> {r_merged}"
    print(f"  [5] coalescing (link-bound): {len(split)} hops -> {len(merged)} hops of {q} "
          f"sub-chunks, {r_split} rounds unchanged OK")


def test_coalesce_guard_on_depth_bound_shape():
    """On a chain-depth-bound cell the guard declines to merge, and the pipeline is preserved.

    One source broadcasting q sub-chunks round an 8-ring loads each edge with only q, so the link
    floor is q while an atomic merge would need L*q rounds. Merging here would be a q-fold makespan
    regression -- the reason this row needs a bound the crossbar row does not -- so `run` collapses
    to 1 and the sub-chunks pipeline exactly as before.
    """
    n, q = 8, 4
    demands = [IntraCellDemand(cell=0, kind="self_distribution", identity=(0, j), src_gpu=0,
                               dst_gpus=tuple(range(1, n)), volume=1.0, deadline_epoch=0)
               for j in range(q)]

    split = _one_way(n, demands, subdivision=1)
    merged = _one_way(n, demands, subdivision=q)

    assert len(merged) == len(split) == (n - 1) * q, (len(split), len(merged))
    assert all(len(f.identities) == 1 for f in merged), \
        "a chain-depth-bound cell must NOT be coalesced"
    r_split = max(f.local_round + f.span for f in split)
    r_merged = max(f.local_round + f.span for f in merged)
    assert r_merged == r_split == q + (n - 1) - 1, (r_split, r_merged)
    print(f"  [6] coalescing guard: depth-bound cell left alone, {r_merged} rounds "
          f"(pipelined, not {(n - 1) * q}) OK")


def test_coalesce_respects_constraints():
    """Sub-chunks that become ready in DIFFERENT bands are not one transfer, and are not merged.

    Source 3's second half is turned into a network arrival, so it is released two bands later than
    its first half. The two halves must land in different groups -- merging them would forward
    bytes the cell does not hold yet -- and each half is then judged on its own band's link load.
    The prologue half still merges (that band carries every other source's arc too); the late half
    is alone in its band, so the depth guard declines it. Both halves of the rule in one fixture.
    """
    n, q = 8, 4
    demands = _refined_allgather(n, q)
    demands = [d if d.identity[0] != 3 or d.identity[1] < q // 2
               else IntraCellDemand(cell=0, kind="ingress_distribution", identity=d.identity,
                                    src_gpu=d.src_gpu, dst_gpus=d.dst_gpus, volume=1.0,
                                    deadline_epoch=1)
               for d in demands]
    flows = _one_way(n, demands, subdivision=q)

    split3 = [(f.band, tuple(c for _s, c in f.identities))
              for f in flows if f.identity[0] == 3]
    # No transfer may straddle the split: a merged run is contiguous labels from ONE half.
    for band, labels in split3:
        assert max(labels) < q // 2 or min(labels) >= q // 2, (band, labels)
    early = {(band, len(labels)) for band, labels in split3 if max(labels) < q // 2}
    late = {(band, len(labels)) for band, labels in split3 if min(labels) >= q // 2}
    assert {w for _b, w in early} == {q // 2}, f"the ready half should merge to {q // 2}: {early}"
    assert {w for _b, w in late} == {1}, f"the late half is depth-bound, must not merge: {late}"
    assert {b for b, _w in early} != {b for b, _w in late}, \
        f"the two halves must be released in different bands: {early} vs {late}"

    others = {f.identity[0]: len(f.identities) for f in flows if f.identity[0] != 3}
    assert set(others.values()) == {q}, others
    print(f"  [7] coalescing key: the source split across bands merges its ready half ({q // 2}) "
          f"and leaves its late half alone; the other {n - 1} sources merge whole ({q}) OK")


def main():
    print("ring base-case row tests")
    test_detection()
    test_dispatch()
    test_ring_allgather()
    test_ring_bidirectional_halves_depth()
    test_coalesce_link_bound_shape()
    test_coalesce_guard_on_depth_bound_shape()
    test_coalesce_respects_constraints()
    print("ring solve tests OK")


if __name__ == "__main__":
    main()
