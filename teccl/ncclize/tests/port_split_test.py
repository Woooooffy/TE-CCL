"""Unit tests for post-solve port splitting (port_split.py).

The reference schedule cannot discriminate the two rule choices the design rests on: its 50
GB/s links run at 100% in every loaded epoch, so every fit rule and both bucket orderings give
identical output there. The synthetic cases below are the only place those choices are
actually tested, which is why they exist rather than leaning on the regression alone.

Run from the repo root:
    python teccl/ncclize/tests/port_split_test.py
"""
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from teccl.input_data import TopologyParams                                  # noqa: E402
from teccl.ncclize.port_split import (Flow, FlowLoad, Piece, RepairedLink, SubFlow,  # noqa: E402
                                      TreeFlow, assign_ports, assert_port_capacity, flow_loads,
                                      occupancy_grid, port_loads, unqualify_path_key,
                                      _extra_ports, _NotWhole, _pack_link, _rejoin_flows,
                                      _spread_link, _start_order, _sweep, _tree_links)
from teccl.topologies.dual_plane_hetero_cluster import (                    # noqa: E402
    DualPlaneHeteroCluster)
from teccl.topologies.two_pod_rail import (TwoPodRail, TwoPodRailHostBound,  # noqa: E402
                                           TwoPodRailSplitPorts,
                                           two_pod_rail_variant)

# The unsplit twin of TwoPodRailHostBound: same graph, same capacities, one port per link.
# Every "declaring ports changes nothing" check compares against this.
TwoPodRailHostBoundOnePort = two_pod_rail_variant(
    "TwoPodRailHostBoundOnePort", gpu_leaf_bw=25.0, leaf_spine_ports=(1, 1))

SCHEDULE = 'Schedules/two_pod_rail_hostbound_allgather_fast_epoch_flat.json'
SPINE_BOUND = 'Schedules/two_pod_rail_allgather_flat.json'
# Every paced two_pod_rail schedule, with the split topology it was solved on.
ALL_CASES = [
    ('two_pod_rail_allgather_flat', TwoPodRailSplitPorts),
    ('two_pod_rail_alltoall_flat', TwoPodRailSplitPorts),
    ('two_pod_rail_hostbound_allgather_flat', TwoPodRailHostBound),
    ('two_pod_rail_hostbound_alltoall_flat', TwoPodRailHostBound),
    ('two_pod_rail_hostbound_allgather_fast_epoch_flat', TwoPodRailHostBound),
    ('two_pod_rail_hostbound_alltoall_fast_epoch_flat', TwoPodRailHostBound),
]

_passed = []


def ok(name):
    _passed.append(name)
    print(f"  [OK] {name}")


def fixed(counts, caps):
    """port_count / port_capacity callables from plain dicts, defaulting to one port."""
    return (lambda i, j: counts.get((i, j), 1),
            lambda i, j: caps.get((i, j), 1e9) / counts.get((i, j), 1))


def load(flow, **per_epoch):
    """A FlowLoad with one piece per epoch, chunk index counting up."""
    return at(flow, {int(e[1:]): v for e, v in per_epoch.items()})


def at(flow, per_epoch):
    return FlowLoad(flow, tuple(
        Piece(flow.src, i, e, r, (e,)) for i, (e, r) in enumerate(sorted(per_epoch.items()))))


def ports_of(a, fl, link):
    """The distinct ports a flow's pieces take on one link."""
    i = fl.flow.hops().index(link)
    return {a.subflow_of(fl.flow, *p.address).ports[i] for p in fl.pieces}


def pack(flows, pc, cap):
    """The packing rule alone. assign_ports reaches it only when spreading would split a flow."""
    return _sweep(flows, pc, cap, 1e-6, _pack_link)


def spread(flows, pc, cap):
    """The spreading rule alone. Raises _NotWhole where assign_ports falls back to packing."""
    return _sweep(flows, pc, cap, 1e-6, _spread_link)


def spreads(flows, pc, cap):
    try:
        spread(flows, pc, cap)
    except _NotWhole:
        return False
    return True


# ----------------------------------------------------------------------------------------------
def test_single_port_is_identity():
    """A topology declaring no ports must behave exactly as it does today."""
    flows = [load(Flow(0, (2,), 1), e0=5.0), load(Flow(3, (2,), 1), e0=5.0)]
    pc, cap = fixed({}, {})
    a = assign_ports(flows, pc, cap)
    assert all(len(subs) == 1 and set(subs[0].ports) == {0}
               for subs in a.subflows.values()), a.subflows
    # an unsplit route keeps its bare switch tuple as the emitted key
    assert a.only(flows[0].flow).key == ((2,), (0, 0))
    ok("single-port link is an identity relabeling")


def test_fan_in_hits_combo_floor():
    """P_in > P_out: no identity mapping exists, so max(P_in, P_out) is the floor.

    Four single-port in-links feeding a two-port out-link -- the leaf's permanent shape once
    spine0 is split (4 GPU downlinks against 2 up-ports).
    """
    flows = [load(Flow(i, (10,), 11), e0=25.0) for i in range(4)]
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 100.0})
    a = assign_ports(flows, pc, cap)
    assert_port_capacity(flows, a, pc, cap)
    pl = port_loads(flows, a, (10, 11))
    assert sorted(v[0] for v in pl.values()) == [50.0, 50.0], pl
    assert a.combos[((10, 11), 1)] == 4, a.combos          # floor max(4, 2)
    assert not a.split_flows
    ok("fan-in 4->2 packs to the combo floor with no splits")


def test_heavy_first_is_load_bearing():
    """{4,4,6,6} into two ports of 10.

    Best-fit alone is not enough: arrival order 4,4,6,6 fills one port to 8 and then neither 6
    fits anywhere, forcing a split. Sorting heavy-first (6,6,4,4) packs both ports exactly.
    Deleting the sort in _pack_link makes this test fail, which is its whole purpose; the second
    half asks the same of whichever rule assign_ports settles on.
    """
    sizes = [4.0, 4.0, 6.0, 6.0]
    flows = [load(Flow(i, (10,), 11), e0=s) for i, s in enumerate(sizes)]
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 20.0})
    for rule in (pack, assign_ports):
        a = rule(flows, pc, cap)
        assert_port_capacity(flows, a, pc, cap)
        pl = port_loads(flows, a, (10, 11))
        assert sorted(v[0] for v in pl.values()) == [10.0, 10.0], (rule, pl)
        assert not a.split_flows, (rule, a.split_flows)
    ok("heavy-first packs {4,4,6,6} into 2x10 with no splits")


def test_best_fit_compacts_across_hops():
    """The packing rule and the fallback to it, through the consequence they exist for.

    Nine ports of 100. Seven are filled at hop 0, then two half-port buckets arrive, then a
    full-port flow arrives at hop 2 on the SAME link. Best-fit compacts the two halves onto one
    port and leaves the last port whole, so the hop-2 flow fits intact. Spreading
    scatters them onto the two free ports and the hop-2 flow would have to be split, so
    assign_ports must notice and redo the hop-0 choice too, not just the hop that failed.
    """
    pc, cap = fixed({(10, 11): 9}, {(10, 11): 900.0})
    early = [at(Flow(100 + i, (10,), 11), {0: 100.0}) for i in range(7)]
    halves = [at(Flow(200 + i, (10,), 11), {0: 50.0}) for i in range(2)]
    late = [at(Flow(300, (301, 10), 11), {0: 100.0})]   # link (10,11) at hop index 2
    flows = early + halves + late
    assert not spreads(flows, pc, cap), "spreading should have nowhere whole for the hop-2 flow"
    a = assign_ports(flows, pc, cap)
    assert_port_capacity(flows, a, pc, cap)
    assert not a.split_flows, f"best-fit should leave a whole port free; got {a.split_flows}"
    q0 = a.only(halves[0].flow).ports[1]
    q1 = a.only(halves[1].flow).ports[1]
    assert q0 == q1, f"the two half buckets should compact onto one port, got {q0} and {q1}"
    qlate = a.only(late[0].flow).ports[2]
    assert qlate not in (q0, q1), f"the hop-2 flow should take a whole port, got {qlate}"
    ok("best-fit compacts, leaving a whole port for a later hop")


def test_spread_uses_every_port_of_a_lightly_loaded_link():
    """The reason spreading is tried first. 32 small flows on 16 ports, all active at once.

    They would fit on two ports, and packing puts them there: valid on the planned timing, but
    every send that starts late then queues behind the others while 14 ports idle. Seen on
    OptCCL's rail256 AllToAll (1 to 8 of 16 cables used) and our own on the tapered 4-pod fabric
    (1 of 4).
    """
    pc, cap = fixed({(10, 11): 16}, {(10, 11): 800.0})      # 50 per port
    flows = [at(Flow(100 + i, (10,), 11), {0: 3.0}) for i in range(32)]
    packed = port_loads(flows, pack(flows, pc, cap), (10, 11))
    assert sorted(v[0] for v in packed.values()) == [48.0, 48.0], packed
    a = assign_ports(flows, pc, cap)
    assert_port_capacity(flows, a, pc, cap)
    pl = port_loads(flows, a, (10, 11))
    assert [pl[q][0] for q in range(16)] == [6.0] * 16, pl
    assert not a.split_flows
    ok("a lightly loaded link is spread over all 16 ports, where packing used 2")


def test_spread_separates_flows_never_active_together():
    """Four flows in four different epochs, on four ports: on the planned timing any port is
    equally free for each, so only the port's total tells them apart. They must still take a port
    each, since a late send overlaps the next epoch's."""
    pc, cap = fixed({(10, 11): 4}, {(10, 11): 200.0})
    flows = [at(Flow(i, (10,), 11), {i: 30.0}) for i in range(4)]
    a = assign_ports(flows, pc, cap)
    assert {a.only(f.flow).ports[1] for f in flows} == {0, 1, 2, 3}, a.subflows
    ok("flows active in different epochs are spread by the ports' totals")


def test_vector_not_scalar():
    """Two flows with IDENTICAL totals pack differently depending on when they are active.

    Both halves use two flows of total 10 against ports of 10, so a scalar size model sees the
    same instance twice and must get one of them wrong. Disjoint in time -> they share a port.
    Overlapping -> they cannot. And spreading needs the vector too: four such flows, two per
    epoch, fit two ports whole although each port then carries twice its scalar size.
    """
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 20.0})
    four = [at(Flow(i, (10,), 11), {i % 2: 10.0}) for i in range(4)]
    a4 = spread(four, pc, cap)
    assert_port_capacity(four, a4, pc, cap)
    assert port_loads(four, a4, (10, 11)) == {q: {0: 10.0, 1: 10.0} for q in (0, 1)}
    disjoint = [at(Flow(1, (10,), 11), {0: 10.0}), at(Flow(2, (10,), 11), {1: 10.0})]
    a = pack(disjoint, pc, cap)
    assert_port_capacity(disjoint, a, pc, cap)
    assert not a.split_flows
    assert len({a.only(f.flow).ports for f in disjoint}) == 1, \
        "time-disjoint flows should compact onto one port"
    overlap = [at(Flow(1, (10,), 11), {0: 10.0}), at(Flow(2, (10,), 11), {0: 10.0})]
    a2 = assign_ports(overlap, pc, cap)
    assert_port_capacity(overlap, a2, pc, cap)
    assert not a2.split_flows
    assert len({a2.only(f.flow).ports for f in overlap}) == 2, \
        "time-overlapping flows must land on different ports"
    ok("placement is by epoch vector, not scalar total")


def test_sub_flows_become_distinct_routes():
    """A flow that fits neither port whole becomes SEVERAL SUBFLOWS, each its own route.

    Two ports of 100. `a` loads port 0 in epoch 0 only; `b` is pushed to port 1 and loads it
    mostly in epoch 1. That leaves the two ports with complementary residuals -- port 0 tight in
    epoch 0, port 1 tight in epoch 1 -- so `x`, which spans both, fits neither port whole while
    fitting SOME port in each epoch. That is exactly the vector-packing failure epoch slicing
    exists for, and the two slices must produce different qualified path keys, or the emitted
    program would name one wire for bytes that cross two.
    """
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 200.0})       # 100 per port
    a_ = at(Flow(1, (10,), 11), {0: 90.0})
    b_ = at(Flow(2, (10,), 11), {0: 20.0, 1: 90.0})
    x_ = at(Flow(3, (10,), 11), {0: 30.0, 1: 30.0})
    flows = [a_, b_, x_]
    a = assign_ports(flows, pc, cap)
    assert_port_capacity(flows, a, pc, cap)

    assert [str(f) for f in a.split_flows] == [str(x_.flow)], a.split_flows
    subs = a.subflows[x_.flow]
    assert len(subs) == 2, [str(s) for s in subs]
    assert subs[0].flow == subs[1].flow, "same flow ..."
    assert subs[0].ports != subs[1].ports, "... different ports, so different routes"

    # the identity is the port-qualified path -- nothing temporal in it
    assert subs[0].key == (x_.flow.switches, subs[0].ports)
    assert subs[0].key != subs[1].key

    # only() must refuse a partitioned flow rather than pick a representative
    try:
        a.only(x_.flow)
    except KeyError:
        pass
    else:
        raise AssertionError("only() must refuse a partitioned flow")

    # every piece resolves to one of the two, and an unpartitioned flow to a single key
    rode = {a.subflow_of(x_.flow, *p.address) for p in x_.pieces}
    assert rode == set(subs), rode
    assert len({a.subflow_of(b_.flow, *p.address).key for p in b_.pieces}) == 1
    ok("a partitioned flow yields several subflows, each a distinct port-qualified route")


def test_indivisible_piece_is_refused():
    """A piece is the floor: bigger than every port and there is nothing left to partition.

    A piece is one addressable send, so once tier 3 is placing pieces individually there is no
    finer grain to fall back to. That is a statement about the TOPOLOGY, not the packing, and
    the error has to say so rather than blaming the split.
    """
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 100.0})       # 50 per port
    flows = [at(Flow(1, (10,), 11), {0: 60.0}), at(Flow(2, (10,), 11), {0: 40.0})]
    try:
        assign_ports(flows, pc, cap)
    except AssertionError as e:
        assert 'nothing left' in str(e) and 'cannot carry this schedule' in str(e), e
        ok("an indivisible over-capacity piece is refused, blaming the topology")
        return
    raise AssertionError("expected an over-capacity piece to be refused")


def test_overloaded_link_is_named_as_such():
    """The other refusal: every piece fits a port, but the link as a whole is over.

    The pieces fit no assignment because the schedule asks the link for more than its ports carry
    together, which is the solve's fault, not the split's. It must not be reported as an
    indivisible piece, which blames the topology.
    """
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 100.0})       # 50 per port
    flows = [at(Flow(1, (10,), 11), {0: 50.0}), at(Flow(2, (10,), 11), {0: 50.0}),
             at(Flow(3, (10,), 11), {0: 10.0})]
    try:
        assign_ports(flows, pc, cap)
    except AssertionError as e:
        assert 'overloads the link itself' in str(e), e
        assert 'nothing left' not in str(e), "must not be reported as an indivisible piece"
        ok("an overloaded link is reported as such, not as an over-capacity piece")
        return
    raise AssertionError("expected the link to be refused as overloaded")


def spans(flow, span, rate=1.0, chunk=0):
    """A FlowLoad with ONE piece holding `rate` over `span` (consecutive grid epochs)."""
    return FlowLoad(flow, (Piece(flow.src, chunk, span[0], rate, tuple(span)),))


def test_staggered_spans_are_repaired():
    """Spans that overlap without starting together: the greedy strands a piece, the repair fits
    every one.

    Two ports of one piece each. In name order the packing puts 1 (epochs 3-5) and 2 (0-1) on
    port 0, 3 (0-2) on port 1, and then 4 (2-3) finds port 0 busy in epoch 3 and port 1 in epoch
    2, though the link never holds more than two pieces: 2 and 4 on one port, 3 and 1 on the
    other. That is the pattern a left-shifted ReduceScatter produces on every multi-port link.
    """
    link = (10, 11)
    pc, cap = fixed({link: 2}, {link: 2.0})                 # 1 per port
    flows = [spans(Flow(1, (10,), 11), (3, 4, 5)), spans(Flow(2, (10,), 11), (0, 1)),
             spans(Flow(3, (10,), 11), (0, 1, 2)), spans(Flow(4, (10,), 11), (2, 3))]
    a = assign_ports(flows, pc, cap)
    assert a.repaired_links == {link: RepairedLink(0, 0, True)}, a.repaired_links
    assert_port_capacity(flows, a, pc, cap)
    port = {fl.flow.src: ports_of(a, fl, link) for fl in flows}
    assert port[2] == port[4] and port[1] == port[3] and port[1] != port[2], port
    assert (link, 1) in a.combos
    ok("staggered spans the greedy cannot place are repaired, every flow whole")


def test_repair_covers_every_depth():
    """A link reached at two depths is repaired over BOTH.

    Flows 1-3 cross 10->11 as their second hop and are placed first, whole and without any help
    (checked below); flow 4 crosses it as its third. Whatever ports 2 (epochs 0-1) and 3 (3-5)
    took, 4 (1-3) needs a port free in epochs 1 and 3, which only 2 and 3 sharing one port leaves.
    Repairing the deeper depth alone, against what the first left, cannot move 2 or 3.
    """
    link = (10, 11)
    pc, cap = fixed({link: 2}, {link: 2.0})                 # 1 per port
    shallow = [spans(Flow(1, (10,), 11), (0,)), spans(Flow(2, (10,), 11), (0, 1)),
               spans(Flow(3, (10,), 11), (3, 4, 5))]
    assert assign_ports(shallow, pc, cap).repaired_links == {}
    flows = shallow + [spans(Flow(4, (9, 10), 11), (1, 2, 3))]
    a = assign_ports(flows, pc, cap)
    assert set(a.repaired_links) == {link}, a.repaired_links
    port = {fl.flow.src: ports_of(a, fl, link) for fl in flows}
    assert port[2] == port[3] and port[1] == port[4] and port[1] != port[2], port
    assert_port_capacity(flows, a, pc, cap)
    assert all(len(a.subflows[fl.flow]) == 1 for fl in flows)
    assert {d for (l, d) in a.combos if l == link} == {1, 2}, a.combos
    ok("a link reached at two depths is repaired over both")


def staggered(*pieces):
    """FlowLoads of one hop into 10->11 from (flow, first epoch, last epoch, rate) pieces."""
    by = collections.defaultdict(list)
    for i, (f, a, b, r) in enumerate(pieces):
        by[f].append(Piece(f, i, a, float(r), tuple(range(a, b + 1))))
    return [FlowLoad(Flow(f, (10,), 11), tuple(ps)) for f, ps in sorted(by.items())]


def test_rejoin_undoes_a_split_start_order_made():
    """Start order cannot see that taking a port now pushes a later piece of another flow off it.

    Two ports of one piece each. Flow 1 sends in epochs 0-1 and 3-4, flow 2 in 0-1, flow 3 in 2-3.
    Flow 3 finds both ports free and takes port 0, so flow 1's second piece must go to port 1.
    Flow 3 on port 1 keeps flow 1 whole.
    """
    paced = [(0, Piece(1, 0, 0, 1.0, (0, 1))), (0, Piece(1, 1, 3, 1.0, (3, 4))),
             (1, Piece(2, 0, 0, 1.0, (0, 1))), (2, Piece(3, 0, 2, 1.0, (2, 3)))]
    first = _start_order(paced, 2, 1.0, 1e-6)
    assert first == [0, 1, 1, 0] and _extra_ports(paced, first) == 1, first
    port = _rejoin_flows(paced, first, 2, 1.0, 1e-6)
    assert _extra_ports(paced, port) == 0 and port[0] == port[1] != port[2] == port[3], port
    ok("rejoining two ports keeps whole a flow that start order split")


def test_repair_keeps_start_order_when_no_solve_answers():
    """Rejoining only ever improves a valid assignment: if no solve answers, start order's stands.

    A real repair through assign_ports: start order uses 2 extra ports and rejoining saves one. It
    is not known to be the fewest possible, and says so. Two runs give the same ports.
    """
    import teccl.small_mip as small_mip
    link = (10, 11)
    pc, cap = fixed({link: 2}, {link: 2.0})
    flows = staggered((1, 3, 5, 1), (2, 3, 4, 1), (2, 6, 7, 1), (3, 1, 1, 1), (3, 5, 6, 1))
    a = assign_ports(flows, pc, cap)
    assert a.repaired_links == {link: RepairedLink(1, 1, False)}, a.repaired_links
    assert_port_capacity(flows, a, pc, cap)
    assert assign_ports(flows, pc, cap).by_piece == a.by_piece, "same input, different ports"
    real = small_mip.solve_mip
    small_mip.solve_mip = lambda *args, **kw: (None, "no solution within the work limit")
    try:
        b = assign_ports(flows, pc, cap)
    finally:
        small_mip.solve_mip = real
    assert b.repaired_links == {link: RepairedLink(2, 2, False)}, b.repaired_links
    assert_port_capacity(flows, b, pc, cap)
    ok("with no answer from the solver the start-order assignment stands")


def test_unequal_rates_reach_the_whole_link_solve():
    """With unequal rates start order can strand a piece too; all ports are then solved at once."""
    link = (10, 11)
    pc, cap = fixed({link: 2}, {link: 8.0})                 # 4 per port
    flows = staggered((3, 5, 6, 3), (1, 5, 6, 2), (1, 5, 7, 1), (2, 6, 6, 2))
    paced = [(f, p) for f, fl in enumerate(flows) for p in fl.pieces]
    assert _start_order(paced, 2, 4.0, 1e-6) is None
    a = assign_ports(flows, pc, cap)
    assert a.repaired_links == {link: RepairedLink(1, 1, True)}, a.repaired_links
    assert_port_capacity(flows, a, pc, cap)
    ok("unequal rates start order cannot place are solved over all ports")


def test_no_whole_assignment_is_refused():
    """The link holds the load in aggregate, but no assignment of whole pieces to ports does:
    three pieces of 30 on two ports of 50 put two on one port. Refused, and said why."""
    pc, cap = fixed({(10, 11): 2}, {(10, 11): 100.0})
    flows = [at(Flow(k, (10,), 11), {0: 30.0}) for k in (1, 2, 3)]
    try:
        assign_ports(flows, pc, cap)
    except AssertionError as e:
        assert 'no assignment of whole pieces' in str(e), e
        ok("a load no whole-piece assignment can carry is refused as such")
        return
    raise AssertionError("expected three 30s on two ports of 50 to be refused")


def test_hairpin_is_rejected():
    """A path revisiting a node breaks the hop ordering argument; refuse rather than guess."""
    pc, cap = fixed({}, {})
    try:
        assign_ports([at(Flow(1, (2, 3, 2), 4), {0: 1.0})], pc, cap)
    except AssertionError as e:
        assert 'repeats a node' in str(e), e
        ok("a hairpin path is rejected, not silently mis-ordered")
        return
    raise AssertionError("expected a hairpin path to be rejected")


# ----------------------------------------------------------------------------------------------
def test_topology_ports_do_not_touch_the_solve():
    base = TwoPodRailHostBoundOnePort(TopologyParams())
    split = TwoPodRailHostBound(TopologyParams())
    assert base.capacity == split.capacity and base.alpha == split.alpha, \
        "declaring ports must not change what the solver sees"
    assert base.ports == [] and base.port_count(24, 28) == 1
    assert TwoPodRail(TopologyParams()).ports == [], "TwoPodRail stays the unsplit reference"
    assert split.port_count(24, 28) == 2 and split.port_capacity(24, 28) == 25.0
    assert split.port_count(24, 29) == 1 and split.port_capacity(24, 29) == 25.0
    assert split.port_count(0, 24) == 1 and split.port_capacity(0, 24) == 25.0
    ok("port declaration leaves capacity/alpha byte-identical")


def test_port_numbers_follow_the_hardware():
    """A leaf's port numbering must be the one the hardware has, not a per-link index.

    DualPlaneHeteroCluster is the case that pins this down: a 64-port leaf with 32 GPU
    downlinks and 32 uplinks split 16/16 over two spines. The default allocation orders by
    neighbor index, and in a two-tier fabric GPUs hold the low node indices and spines the high
    ones, so downlinks land on ports 0-31 and uplinks on 32-63 without anyone saying so.
    """
    t = DualPlaneHeteroCluster(TopologyParams())
    leaf, spine0, spine1 = t._leaf(0, 0), t._spine(0, 0), t._spine(0, 1)

    assert [t.physical_port(leaf, g) for g in range(32)] == list(range(32)), \
        "the 32 GPU downlinks should hold ports 0-31"
    assert [t.physical_port(leaf, spine0, c) for c in range(16)] == list(range(32, 48))
    assert [t.physical_port(leaf, spine1, c) for c in range(16)] == list(range(48, 64))
    assert len(t.port_map[leaf]) == t.radix(leaf) == 64, "the leaf should be fully cabled"
    # The spine sees the same cables from its own end, and numbers them in ITS numbering --
    # a port number is node-local, so the two ends of one cable need not agree.
    assert t.physical_port(spine0, leaf, 0) == 0 and t.physical_port(leaf, spine0, 0) == 32
    assert len(t.port_map[spine0]) == 48 and t.radix(spine0) == 64, "3 leaves x 16 of 64"

    # Only programmable switches are numbered. A GPU and a self-routing NVSwitch say None
    # rather than carrying a number nothing verified.
    assert t.physical_port(0, leaf) is None, "a GPU NIC is not numbered"
    assert t.physical_port(t._nvswitch(0), 0) is None, "a self-routing NVSwitch is not numbered"
    assert set(t.port_map) == set(t.programmable_switch_indices)
    ok("leaf ports 0-31 down / 32-63 up, spines 48/64, GPUs and NVSwitches unnumbered")


def test_two_pod_rail_port_budget():
    """The small case, written out: every switch an 8-port part, spine0 filled exactly.

    This is the topology the rest of the suite runs on, so its port table is worth asserting
    directly rather than inferring from the emitted schedules.
    """
    split = TwoPodRailHostBound(TopologyParams())          # spine0 as 2 cables
    plain = TwoPodRailHostBoundOnePort(TopologyParams())   # the unsplit A/B twin
    leaf, spine0, spine1 = split._leaf(0, 0), split._spine(0), split._spine(1)

    # 4 GPU downlinks, then spine0's cables, then spine1's -- and 8 ports to hold them.
    assert [split.physical_port(leaf, split._gpu(n, 0)) for n in range(4)] == [0, 1, 2, 3]
    assert [split.physical_port(leaf, spine0, c) for c in range(2)] == [4, 5]
    assert split.physical_port(leaf, spine1) == 6
    assert len(split.port_map[leaf]) == 7 and split.radix(leaf) == 8

    # spine0 takes 2 cables from each of the 4 leaves: its last port is its 8th.
    assert len(split.port_map[spine0]) == 8 == split.radix(spine0), "spine0 should be full"
    assert len(split.port_map[spine1]) == 4, "spine1 takes one cable per leaf"
    assert split.physical_port(spine0, split._leaf(1, 1), 1) == 7

    # The A/B twin cables the same graph differently, so spine1 sits on a different port. The
    # schedules are identical (test_ncclize_emission); the port numbers are not, and must not be.
    assert plain.physical_port(leaf, spine1) == 5 != split.physical_port(leaf, spine1)
    assert plain.capacity == split.capacity, "only the cabling differs, not the bandwidth"
    ok("two_pod_rail: leaf 7/8 ports, spine0 exactly full at 8/8, spine1 4/8")


def test_a_bad_port_map_is_refused():
    """The three ways an override goes wrong, each caught at construction.

    port_order is a hook, so it can be got wrong; the point of validating is that a wrong one
    fails loudly at construction instead of emitting a forwarding table full of ports that no
    switch has.
    """
    class DoubleBooked(DualPlaneHeteroCluster):
        def port_order(self, node):
            order = super().port_order(node)
            return [order[0]] * len(order) if node == self._leaf(0, 0) else order

    class Dropped(DualPlaneHeteroCluster):
        def port_order(self, node):
            order = super().port_order(node)
            return order[:-1] if node == self._leaf(0, 0) else order

    class TooNarrow(DualPlaneHeteroCluster):
        def radix(self, node):                        # a 32-port part cannot hold 64 cables
            return 32 if node >= self._leaf_base else None

    cases = [(DoubleBooked, 'more than one port'), (Dropped, 'unplugged'),
             (TooNarrow, 'radix'),
             # and the realistic one: a variant cabled wider than the switch it declares.
             (lambda _: two_pod_rail_variant('TooWide', leaf_spine_ports=(4, 4))(
                 TopologyParams()), 'needs 12 ports but its radix is 8')]
    for cls, expected in cases:
        try:
            cls(TopologyParams())
        except AssertionError as e:
            assert expected in str(e), (cls, e)
            continue
        raise AssertionError(f"{cls} should have been refused")
    ok("a port map that double-books, drops a cable, or overruns the radix is refused")


def _reference():
    topo = TwoPodRailHostBound(TopologyParams())
    sched = json.load(open(SCHEDULE))
    loads = flow_loads(sched, occupancy_grid(sched))
    return topo, loads


def test_occupancy_grid_is_derived():
    """The packing grid comes from the schedule, not from a hand-supplied divisor.

    Every paced send here starts on a multiple of 1728 fine epochs and lasts exactly 1728, so
    the gcd lands on 1728 and each send occupies exactly one grid epoch -- per-grid-epoch
    occupancy is then per-fine-epoch occupancy exactly, with nothing approximated away.
    """
    sched = json.load(open(SCHEDULE))
    occ = occupancy_grid(sched)
    assert list(occ(0, 1.0, 0.520833)) == [0], list(occ(0, 1.0, 0.520833))
    assert list(occ(1728, 1.0, 0.520833)) == [1], list(occ(1728, 1.0, 0.520833))
    assert list(occ(10368, 1.0, 0.520833)) == [6]
    ok("occupancy grid derived from the schedule (1728 fine epochs per grid epoch)")


def test_occupancy_grid_falls_back_to_send_intervals():
    """Sends whose starts and durations share no useful divisor (OptCCL's variable steps on its
    own clock: 1860-epoch steps, then 31- and 28-epoch ones) would put the gcd grid on single
    fine epochs. Past MAX_GRID_SPAN_ENTRIES the grid is the intervals between send start and
    finish times instead: a step-synchronous send spans exactly one interval, and the load per
    interval is the load per fine epoch, so the capacity check is unchanged."""
    import teccl.ncclize.port_split as ps
    lines, start = [], 0
    for dur in (1860, 1860, 31, 28):
        rate = 1.0 / dur                                 # chunk 1, delta 1: fills `dur` epochs
        for c in range(3):
            lines.append(f"Chunk {c} from 0 traveled over 0->1 with volume 1 in epoch {start} "
                         f"at rate {rate!r} via switches 2")
        start += dur
    sched = {"1-Epoch_Duration": 1.0, "9-Chunk_Size": 1.0, "7-Flows": lines}
    exact = occupancy_grid(sched)
    assert exact.step == 1 and exact.bounds is None            # under the threshold: unchanged
    saved = ps.MAX_GRID_SPAN_ENTRIES
    ps.MAX_GRID_SPAN_ENTRIES = 100
    try:
        occ = occupancy_grid(sched)
    finally:
        ps.MAX_GRID_SPAN_ENTRIES = saved
    assert occ.bounds == (0, 1860, 3720, 3751, 3779), occ.bounds
    assert [occ(s, 1.0, 1.0 / d) for s, d in ((0, 1860), (1860, 1860), (3720, 31), (3751, 28))] \
        == [(0,), (1,), (2,), (3,)]
    assert occ.epoch_of(3730) == 2 and occ.epoch_of(0) == 0
    # The same peak load per (link, port) either way: 3 sends of 1/dur each at every instant.
    peak = lambda g: max(sum(p.rate for p in fl.pieces if e in p.span)
                         for fl in flow_loads(sched, g) for e in {e for p in fl.pieces for e in p.span})
    assert abs(peak(exact) - peak(occ)) < 1e-12
    ok("occupancy grid falls back to the send intervals when the gcd grid is too fine")


def test_sub_flow_key_round_trip():
    """A SubFlow's key is (switches, ports), and unqualify_path_key splits it back."""
    sub = SubFlow(Flow(0, (24, 28, 26), 10), (0, 1, 0, 0))
    assert sub.key == ((24, 28, 26), (0, 1, 0, 0))
    assert unqualify_path_key(sub.key) == ((24, 28, 26), (0, 1, 0, 0))
    # an unqualified key (a topology with no ports declared) passes through untouched
    assert unqualify_path_key((24, 28, 26)) == ((24, 28, 26), None)
    assert unqualify_path_key(None) == (None, None)
    ok("SubFlow.key is (switches, ports) and round-trips")


def test_reference_schedule():
    topo, loads = _reference()
    # The schedule's rate token is 6 significant digits (0.520833, not 0.5208333...), so a port
    # the solver saturated exactly reads 24.999984. Compare with tolerance, not equality.
    expect = {0: 25.0, 1: 25.0, 2: 25.0, 3: 25.0, 4: 0.0, 5: 25.0, 6: 12.5}
    # Full links leave no slack, so both rules give every port the same load; packing also keeps
    # each in-port's traffic together (the floor of 4 combos), which spreading does not aim for.
    for rule in (assign_ports, pack):
        a = rule(loads, topo.port_count, topo.port_capacity)
        assert_port_capacity(loads, a, topo.port_count, topo.port_capacity)
        assert not a.split_flows, f"expected every flow to keep one subflow, got {a.split_flows}"
        for leaf in range(24, 28):
            for link in ((leaf, 28), (28, leaf)):
                pl = port_loads(loads, a, link)
                for q in (0, 1):
                    got = {e: pl.get(q, {}).get(e, 0.0) for e in expect}
                    assert all(abs(got[e] - v) < 1e-3 for e, v in expect.items()), \
                        f"{link} port {q}: {got}"
                hop = 1 if link[1] == 28 else 2
                assert rule is assign_ports or a.combos[(link, hop)] == 4, \
                    (link, a.combos[(link, hop)])
    ok("reference schedule: exact 25/25 GB/s per port, 0 splits, packing at 4 combos per link")


def test_path_keys_unchanged():
    """Channels are per (src,dst) edge; at flow granularity the split must cost none."""
    topo, loads = _reference()
    a = assign_ports(loads, topo.port_count, topo.port_capacity)
    before, after = collections.defaultdict(set), collections.defaultdict(set)
    for fl in loads:
        before[(fl.flow.src, fl.flow.dst)].add(fl.flow.switches)
        for sub in a.subflows[fl.flow]:
            after[(fl.flow.src, fl.flow.dst)].add(sub.key)
    hb = collections.Counter(len(v) for v in before.values())
    ha = collections.Counter(len(v) for v in after.values())
    assert hb == ha == collections.Counter({1: 104, 2: 64}), (hb, ha)
    ok("per-(src,dst) path-key count unchanged: {1: 104, 2: 64}")


def test_spine_bound_exercises_the_bucket_split():
    """The SLACK instance -- the one the host-bound schedule cannot provide.

    In the host-bound config every leaf uplink is pinned at line rate, so no in-port bucket can
    exceed a port and the packing has nothing to decide. Spine-bound (GPU_LEAF_BW = 50) leaves
    the GPU->leaf links with headroom, one ingress bucket outgrows a 25 GB/s port, and the
    bucket is broken up at FLOW granularity: 5 combos rather than the floor of 4, which is
    exactly the transportation bound r + c - 1 = 4 + 2 - 1. Still zero flow splits.
    """
    topo = TwoPodRailSplitPorts(TopologyParams())
    sched = json.load(open(SPINE_BOUND))
    loads = flow_loads(sched, occupancy_grid(sched))
    a = pack(loads, topo.port_count, topo.port_capacity)
    assert_port_capacity(loads, a, topo.port_count, topo.port_capacity)
    assert not a.split_flows, a.split_flows
    for leaf in range(24, 28):
        assert a.combos[((leaf, 28), 1)] == 5, (leaf, a.combos[((leaf, 28), 1)])   # bucket split
        assert a.combos[((28, leaf), 2)] == 2, (leaf, a.combos[((28, leaf), 2)])   # at the floor
        for link in ((leaf, 28), (28, leaf)):
            pl = port_loads(loads, a, link)
            for q in (0, 1):
                assert all(abs(v - 25.0) < 1e-3 for v in pl[q].values()), (link, q, pl[q])
    ok("spine-bound config: bucket split to 5 combos (bound r+c-1), still 0 flow splits")


def test_every_paced_two_pod_rail_schedule():
    """Breadth: both collectives, both configs, both epoch granularities."""
    for name, cls in ALL_CASES:
        topo = cls(TopologyParams())
        sched = json.load(open(f'Schedules/{name}.json'))
        loads = flow_loads(sched, occupancy_grid(sched))
        a = assign_ports(loads, topo.port_count, topo.port_capacity)
        assert_port_capacity(loads, a, topo.port_count, topo.port_capacity)
        assert not a.split_flows, f"{name}: {len(a.split_flows)} partitioned flows"
    ok(f"all {len(ALL_CASES)} paced two_pod_rail schedules split with 0 flow splits")


def test_ncclize_emission():
    """Step 4: the port reaches the emitted program, and costs no channels.

    Skipped without the ncclize deps (lxml); everything above runs with none.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from teccl_ncclize import build_algorithm, build_switch_routes
    except ImportError as e:
        print(f"  [SKIP] ncclize emission ({e})")
        return
    sched = json.load(open(SCHEDULE))

    def emit(topo):
        algo, fpk, srm, _view, _rate, gates, grm = build_algorithm(sched, topology=topo)
        ids, manifest = {}, []
        for si, step in enumerate(algo.steps):            # taccl's route bijection, mirrored
            for addr, src, dst in step.sends:
                key = fpk.get((si, addr, src, dst))
                fid = ids.setdefault((src, dst, key), len(ids))
                manifest.append({'flow_id': fid, 'step': si, 'src': src, 'dst': dst,
                                 'dsts': [dst], 'path_key': key})
        routes = build_switch_routes(manifest, srm, topo.programmable_switch_indices,
                                     physical_port=topo.physical_port, gpu_rank_map=grm)
        per_edge = collections.defaultdict(set)
        for (_si, _a, src, dst), key in fpk.items():
            per_edge[(src, dst)].add(key)
        return fpk, routes, manifest, len(ids), len(gates), \
            collections.Counter(len(v) for v in per_edge.values())

    f0, r0, _m0, n0, g0, c0 = emit(TwoPodRailHostBoundOnePort(TopologyParams()))
    f1, r1, m1, n1, g1, c1 = emit(TwoPodRailHostBound(TopologyParams()))

    assert c0 == c1 == collections.Counter({1: 104, 2: 64}), (c0, c1)
    assert n0 == n1, f"route count changed: {n0} -> {n1}"
    assert g0 == g1, f"pacing gate count changed: {g0} -> {g1} (path keys and gate keys disagree)"
    assert f0 != f1, "the split topology should have produced port-qualified keys"

    # The split moves PORT NUMBERS and nothing else. The debug fields describe the route,
    # which the split does not touch, so they must be identical between the two topologies.
    def debug_only(routes):
        return {s: {f: {k: v for k, v in e.items() if k != 'ports'}
                    for f, e in sw.items()} for s, sw in routes['switches'].items()}
    assert debug_only(r0) == debug_only(r1), "the split perturbed the route itself"
    assert r0['switch_id_map'] == r1['switch_id_map']

    # Both tables carry a port on EVERY entry: a port number is not conditional on the link
    # being split, it is what the switch is programmed with either way. The unsplit twin's
    # leaf->spine0 port differs from the split one's precisely because the split leaf plugs two
    # cables where the unsplit leaf plugs one, which shifts every port after them.
    for r in (r0, r1):
        assert all(len(e.get('ports', ())) == 1 for sw in r['switches'].values()
                   for e in sw.values()), \
            "an entry reached the table with no egress port"

    # Every programmed port is the port the ROUTE's own next raw hop is plugged into -- checked
    # against the topology directly, not against the tuple the emitter itself used.
    topo1 = TwoPodRailHostBound(TopologyParams())
    inv = {int(d): raw for d, raw in r1['switch_id_map'].items()}
    dense_gpu = {}
    _, _, _, _, _, _, grm1 = build_algorithm(sched, topology=topo1)
    dense_gpu = {v: k for k, v in grm1.items()}
    checked = split_checked = 0
    for rec in m1:
        switches, cables = unqualify_path_key(rec['path_key'])
        if not switches:
            continue
        raw_path = tuple(switches) + (dense_gpu[rec['dst']],)
        for i, raw in enumerate(switches):
            dense = [d for d, r in inv.items() if r == raw]
            if not dense:
                continue
            entry = r1['switches'][str(dense[0])][str(rec['flow_id'])]
            cable = cables[i + 1] if cables is not None else 0
            assert entry['ports'] == [topo1.physical_port(raw, raw_path[i + 1], cable)], (rec, entry)
            checked += 1
            split_checked += cables is not None
    assert checked and split_checked, "no port-qualified entry reached the forwarding table"
    ok(f"emission: channels/routes/gates unchanged, {checked} egress ports verified "
       f"({split_checked} on split links)")


def test_send_uplink_deconstructs_the_key():
    """The contention pool must DECONSTRUCT a path key, never index it.

    `_send_uplink` groups sends by the uplink they contend for, as (src, first_switch, port).
    Indexing `path_key[0]` gives the first switch for a bare key but the WHOLE switch tuple for
    a port-qualified one -- which silently hands every distinct route its own contention pool
    and stops sends that really do share an uplink from pacing against each other. It cost 396
    of 768 gate edges the first time, and nothing else would have caught it: the gate COUNT is
    unchanged, only the producers move.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from teccl_ncclize import _send_uplink
    except ImportError as e:
        print(f"  [SKIP] send uplink ({e})")
        return
    bare = _send_uplink((7, 0, 10, (24, 28, 26)))
    assert bare == (0, 24, 0), bare
    # same route, port-qualified: same uplink, same pool
    same = _send_uplink((7, 0, 10, ((24, 28, 26), (0, 1, 1, 0))))
    assert same == (0, 24, 0), same
    # a different route out of the SAME first switch shares the pool ...
    assert _send_uplink((7, 0, 11, ((24, 29, 27), (0, 0, 0, 0)))) == (0, 24, 0)
    # ... a different first switch does not ...
    assert _send_uplink((7, 0, 11, ((25, 29, 27), (0, 0, 0, 0)))) != (0, 24, 0)
    # ... and neither does the same first switch reached on a different PORT
    assert _send_uplink((7, 0, 10, ((24, 28, 26), (1, 0, 0, 0)))) == (0, 24, 1)
    assert _send_uplink((7, 0, 10, None)) == (0, None, 0)
    ok("_send_uplink deconstructs the key and takes the first hop's port")


def test_split_does_not_move_the_pacing_gates():
    """End to end: declaring ports must leave every gate edge exactly where it was.

    The gate manifest is keyed on (step, gpu, peer, path_key), so a key-shape change that any
    consumer mishandles shows up here as gates pointing at different producers -- with the same
    COUNT, which is why counting is not enough.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from teccl_ncclize import build_algorithm
    except ImportError as e:
        print(f"  [SKIP] gate stability ({e})")
        return
    sched = json.load(open(SCHEDULE))

    def gates_of(topo):
        _algo, _fpk, _srm, _v, _rate, gates, _grm = build_algorithm(sched, topology=topo)
        strip = lambda k: k[:3] + (unqualify_path_key(k[3])[0],)      # noqa: E731
        return {(strip(c), strip(p), kind) for c, p, kind in gates}

    g0 = gates_of(TwoPodRailHostBoundOnePort(TopologyParams()))
    g1 = gates_of(TwoPodRailHostBound(TopologyParams()))
    assert g0 == g1, f"{len(g0 - g1)} gate edges moved when ports were declared"
    ok(f"declaring ports moves none of the {len(g0)} pacing gate edges")


def test_sub_flow_reaches_the_emitted_key():
    """End to end through the qualifier: each subflow becomes a distinct path key.

    No shipped schedule splits, so this drives `_build_port_qualifier` on a hand-built one --
    the same complementary-residual shape as the unit test above, expressed as "7-Flows" lines.
    It is the only coverage of the wiring from a SubFlow to the key ncclize allocates channels,
    flow ids and forwarding entries on.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from teccl_ncclize import _build_port_qualifier
    except ImportError as e:
        print(f"  [SKIP] sub-flow emission ({e})")
        return

    def line(src, dst, chunk, epoch, rate):
        return (f"Chunk {chunk} from {src} traveled over {src}->{dst} with volume 1 "
                f"in epoch {epoch} at rate {rate} via switches 10")
    schedule = {
        '1-Epoch_Duration': 1.0, '9-Chunk_Size': 1.0,
        '7-Flows': [line(1, 11, 0, 0, 90),                          # fills port 0 in epoch 0
                    line(2, 11, 0, 0, 20), line(2, 11, 1, 1, 90),   # to port 1, fills epoch 1
                    line(3, 11, 0, 0, 30), line(3, 11, 1, 1, 30)],  # fits neither port whole
    }

    class Stub:                       # only these three attributes are read
        ports = True
        programmable_switch_indices = [10]
        def port_count(self, i, j):
            return 2 if 10 in (i, j) else 1
        def port_capacity(self, i, j):
            return 100.0 if 10 in (i, j) else 1e9

    qualify, assignment = _build_port_qualifier(schedule, Stub(), lp_format=False)
    assert len(assignment.split_flows) == 1, assignment.split_flows
    x = assignment.split_flows[0]

    # the two subflows of the partitioned flow reach the emitted key as two routes ...
    keys = {qualify(3, 11, (10,), 3, 0, 0),      # (origin, chunk, epoch) of each piece
            qualify(3, 11, (10,), 3, 1, 1)}
    assert keys == {s.key for s in assignment.subflows[x]}, keys
    assert len(keys) == 2, keys
    # ... and an unpartitioned flow emits ONE key for every one of its pieces, so its
    # (channel, peer) connection stays single
    assert qualify(2, 11, (10,), 2, 0, 0) == qualify(2, 11, (10,), 2, 1, 1)
    ok(f"a partitioned flow emits one key per subflow: {sorted(keys)}")


def _qualifier():
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from teccl_ncclize import _build_port_qualifier
        return _build_port_qualifier
    except ImportError as e:
        print(f"  [SKIP] tree port split ({e})")


def _multicast(sender, chunk, epoch, rate, receivers):
    """A "10-Sends" multicast record, with the "7-Flows" lines it is listed as, one per branch.
    `receivers` is {gpu: switch path}."""
    branches = [{"to": d, "via": via, "ready": epoch + 1} for d, via in receivers.items()]
    rec = {"chunk": chunk, "from": sender, "sender": sender, "epoch": epoch, "span": 1,
           "rate": rate, "volume": 1.0, "branches": branches}
    lines = [f"Chunk {chunk} from {sender} traveled over {sender}->{b['to']} with volume 1 in "
             f"epoch {epoch} at rate {rate} via switches {'->'.join(map(str, b['via']))}"
             for b in branches]
    return rec, lines


def _tree_schedule(*sends, unicast=()):
    return {'1-Epoch_Duration': 1.0, '9-Chunk_Size': 1.0,
            '7-Flows': [l for _r, lines in sends for l in lines] + list(unicast),
            '10-Sends': [r for r, _lines in sends]}


class _BundleStub:
    """GPUs 0-3 on switch 10, GPUs 4-7 on switch 11; 10 <-> 11 a bundle of `n` ports of `cap`,
    every other link one port of `other`."""
    ports = True

    def __init__(self, n=2, cap=50.0, other=50.0):
        self.n, self.cap, self.other = n, cap, other

    def port_count(self, i, j):
        return self.n if {i, j} == {10, 11} else 1

    def port_capacity(self, i, j):
        return self.cap if {i, j} == {10, 11} else self.other


def test_multicast_is_one_load_per_tree_link():
    """A multicast send loads each link of its tree ONCE, not once per receiver.

    "7-Flows" lists a multicast once per branch; counted per line, a rail-leaf copy to 31 hosts
    charged the GPU's uplink 31 times (rail256 AllGather: 8448 (port, epoch) pairs "over"). Here
    GPU 0 copies one chunk through switch 10 to GPUs 1, 2 and 3 at the uplink's full 50: one tree
    route with one piece, so it fits; as three unicasts (multicast=False) it is 150 on the uplink
    and must be refused. A tree touching no multi-port link keeps its key: no cables.
    """
    build = _qualifier()
    if build is None:
        return
    local = _multicast(0, 0, 0, 50.0, {d: [10] for d in (1, 2, 3)})
    s = _tree_schedule(local)
    [fl] = flow_loads(s)
    assert isinstance(fl.flow, TreeFlow) and fl.flow.links == ((0, 10), (10, 1), (10, 2), (10, 3))
    assert [(p.address, p.rate) for p in fl.pieces] == [((0, 0, 0), 50.0)], fl.pieces
    qualify, _ = build(s, _BundleStub(), lp_format=False)
    assert qualify.tree(local[0]) is None and qualify(0, 1, (10,), 0, 0, 0) == (10,)
    try:
        build(s, _BundleStub(), lp_format=False, multicast=False)
    except AssertionError as e:
        assert "('0->10', 0, 0, 150.0, 50.0)" in str(e), e
    else:
        raise AssertionError("three unicasts at 50 on a 50 uplink were accepted")
    ok("a multicast tree loads each link once; as unicasts, once per receiver")


def test_tree_takes_one_cable_per_link():
    """A tree across a bundle gets ONE cable for each of its links: the branches that share the
    bundle share its cable, since a switch copies after it. Two trees in one epoch spread over the
    two cables; a third overloads the bundle and is refused, as unicast pieces would be."""
    build = _qualifier()
    if build is None:
        return
    a = _multicast(0, 0, 0, 50.0, {4: [10, 11], 5: [10, 11], 1: [10]})
    b = _multicast(2, 0, 0, 50.0, {6: [10, 11], 7: [10, 11]})
    qualify, assignment = build(_tree_schedule(a, b), _BundleStub(), lp_format=False)
    ca, cb = qualify.tree(a[0]), qualify.tree(b[0])
    assert ca[4] == ca[5] == (0, ca[4][1], 0) and ca[1] == (0, 0), ca
    assert {ca[4][1], cb[6][1]} == {0, 1} and cb[6] == cb[7], (ca, cb)
    assert not assignment.split_flows
    c = _multicast(3, 0, 0, 50.0, {6: [10, 11], 7: [10, 11]})
    try:
        build(_tree_schedule(a, b, c), _BundleStub(), lp_format=False)
    except AssertionError as e:
        assert "overloads the link itself" in str(e) and "tree 3->10" in str(e), e
    else:
        raise AssertionError("three trees at 50 on two 50 cables were accepted")
    try:
        TreeFlow(_tree_links([(0, 10, 11, 4), (0, 10, 12, 11, 5)], entered=True))
    except ValueError as e:
        assert "not a tree" in str(e), e
    else:
        raise AssertionError("branches entering switch 11 over two links were accepted")
    ok(f"a tree takes one cable per link, shared by its branches: {ca}, {cb}; a third is refused")


def test_tree_pieces_partition_like_a_flow():
    """The packing's fallback partitions a tree's pieces across cables exactly as a path's: the
    complementary residual of test_sub_flow_reaches_the_emitted_key, with the tree in the place of
    the flow that fits neither port whole. Each part is a route of its own, so the two sends of
    the tree report different cables for the bundle."""
    build = _qualifier()
    if build is None:
        return

    def line(src, chunk, epoch, rate):
        return (f"Chunk {chunk} from {src} traveled over {src}->4 with volume 1 in epoch {epoch} "
                f"at rate {rate} via switches 10->11")
    t0 = _multicast(3, 0, 0, 30.0, {4: [10, 11], 5: [10, 11]})
    t1 = _multicast(3, 1, 1, 30.0, {4: [10, 11], 5: [10, 11]})
    s = _tree_schedule(t0, t1, unicast=[line(1, 0, 0, 90), line(2, 0, 0, 20), line(2, 1, 1, 90)])
    qualify, assignment = build(s, _BundleStub(cap=100.0, other=1e9), lp_format=False)
    [x] = assignment.split_flows     # (the qualifier's TreeFlow is its sibling module's class)
    assert type(x).__name__ == 'TreeFlow', x
    cables = {qualify.tree(t)[4][1] for t in (t0[0], t1[0])}
    assert cables == {0, 1}, cables
    ok("a tree that fits no cable whole is partitioned by piece, one route per part")


def test_reduction_port_split_from_legs():
    """A reduction has no "7-Flows"; the split reads its "11-Reduces" legs instead.

    GPUs 1 and 2 sum a shard of owner 0 at switch 10, and the merged stream goes 10 -> 0 at the
    link's full 50: one tree, so it fits. As two unicasts (merge off) the 10 -> 0 link carries both
    partials, 100 on 50, and is refused. GPU 3's unicast leg to 0 through the 2-port bundle
    10 <-> 11 (25 a port, so at 25) gets a port, and its key is port-qualified. Two merges whose
    legs from GPUs 3 and 4 cross that bundle in one epoch are in-trees like a multicast's
    out-tree: each gets one cable, the two spread over both, and the merged link after the
    bundle is one stream on one cable.
    """
    build = _qualifier()
    if build is None:
        return

    def merge(chunk, epoch, rate, legs, span=1):
        return {"chunk": chunk, "from": 0, "receiver": 0, "ready": epoch + span, "span": span,
                "rate": rate, "volume": 1.0,
                "legs": [{"from": g, "via": via, "epoch": epoch} for g, via in legs.items()]}

    def schedule(*extra):
        return {'0-Collective': 'reduce_scatter', '1-Epoch_Duration': 1.0, '9-Chunk_Size': 50.0,
                '11-Reduces': [merge(0, 0, 50.0, {1: [10], 2: [10]}), *extra]}

    stub = _BundleStub(cap=25.0)       # GPUs 0-2 on switch 10, GPUs 3, 4 on 11
    qualify, a = build(schedule(merge(0, 2, 25.0, {3: [11, 10]}, span=2)), stub, lp_format=True)
    key = qualify(3, 0, (11, 10), 0, 0, 2)
    # (the qualifier's Flow is its sibling module's class, so look the flow up by its name)
    [subs] = [x for f, x in a.subflows.items() if str(f) == "3->0 via 11->10"]
    assert key != (11, 10) and [key] == [x.key for x in subs], (key, subs)
    assert qualify(1, 0, (10,), 0, 0, 0) == (10,)
    try:
        build(schedule(), stub, lp_format=False, multicast=False)
    except AssertionError as e:
        assert "('10->0', 0, 0, 100.0, 50.0)" in str(e), e
    else:
        raise AssertionError("two partials at 50 on a 50 link were accepted")
    across = [merge(1, 2, 25.0, {3: [11, 10], 1: [10]}), merge(2, 2, 25.0, {4: [11, 10], 2: [10]})]
    qualify, _ = build(schedule(*across), stub, lp_format=False)
    c3, c4 = (qualify.tree(m) for m in across)
    assert c3[1] == c4[2] == (0, 0) and {c3[3], c4[4]} == {(0, 0, 0), (0, 1, 0)}, (c3, c4)
    ok(f"a reduction's legs drive the split: a merge is one tree, a unicast leg gets a port, "
       f"merges across a bundle take one cable each ({c3}, {c4})")


def test_negative_control_random_hash():
    """An ECMP-style per-(flow, link) hash must lose, and by a lot.

    Without this the regression above proves only that SOME assignment works, not that finding
    it needed anything more than a coin flip.
    """
    topo, loads = _reference()
    links = [(l, s) for l in range(24, 28) for s in (28,)] + [(28, l) for l in range(24, 28)]
    rng = random.Random(1)
    worst = []
    for _ in range(2000):
        used = collections.defaultdict(lambda: collections.defaultdict(float))
        for fl in loads:
            for hop in fl.flow.hops():
                if topo.port_count(*hop) == 1:
                    continue
                q = rng.getrandbits(1)          # ONE choice per flow: ECMP hashes the 5-tuple,
                for p in fl.pieces:             # so a connection's packets all take one port
                    for e in p.span:
                        used[(hop, q)][e] += p.rate
        worst.append(max((max(v.values()) for v in used.values()), default=0.0))
    worst.sort()
    median = worst[len(worst) // 2]
    assert not any(w <= 25.0 + 1e-9 for w in worst), "a random hash should never be feasible here"
    assert median / 25.0 > 1.4, median
    ok(f"random hash: 0/{len(worst)} feasible, median {median:.1f}/25.0 "
       f"= {median / 25.0:.2f}x inflation")


def main():
    print("post-solve port split tests")
    print(" synthetic -- the rule choices the reference schedule cannot discriminate")
    test_single_port_is_identity()
    test_fan_in_hits_combo_floor()
    test_heavy_first_is_load_bearing()
    test_spread_uses_every_port_of_a_lightly_loaded_link()
    test_spread_separates_flows_never_active_together()
    test_best_fit_compacts_across_hops()
    test_vector_not_scalar()
    test_sub_flows_become_distinct_routes()
    test_indivisible_piece_is_refused()
    test_overloaded_link_is_named_as_such()
    test_staggered_spans_are_repaired()
    test_repair_covers_every_depth()
    test_rejoin_undoes_a_split_start_order_made()
    test_repair_keeps_start_order_when_no_solve_answers()
    test_unequal_rates_reach_the_whole_link_solve()
    test_no_whole_assignment_is_refused()
    test_hairpin_is_rejected()
    print(" topology")
    test_topology_ports_do_not_touch_the_solve()
    test_port_numbers_follow_the_hardware()
    test_two_pod_rail_port_budget()
    test_a_bad_port_map_is_refused()
    test_sub_flow_key_round_trip()
    print(" regression -- two_pod_rail_hostbound_allgather_fast_epoch_flat")
    test_occupancy_grid_is_derived()
    test_occupancy_grid_falls_back_to_send_intervals()
    test_reference_schedule()
    test_path_keys_unchanged()
    test_spine_bound_exercises_the_bucket_split()
    test_every_paced_two_pod_rail_schedule()
    test_negative_control_random_hash()
    print(" emission")
    test_ncclize_emission()
    test_send_uplink_deconstructs_the_key()
    test_split_does_not_move_the_pacing_gates()
    test_sub_flow_reaches_the_emitted_key()
    test_multicast_is_one_load_per_tree_link()
    test_tree_takes_one_cable_per_link()
    test_tree_pieces_partition_like_a_flow()
    test_reduction_port_split_from_legs()
    print(f"\n{len(_passed)} passed")


if __name__ == '__main__':
    main()
