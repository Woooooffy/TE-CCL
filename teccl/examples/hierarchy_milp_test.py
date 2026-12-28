"""The hierarchical solver on the MILP (teccl/hierarchy/milp_design.md).

Gurobi-free:
  [1] the count demand: every milp_chunking policy's bundle size, column count and anchor
  [2] integral identity resolution UNCROSSES the MILP's arbitrary labels (the gpu0/gpu1 case)
  [3] a column's sends are each placed once (A -> B -> C: two sends, co-located forward); Q == 1
  [4b] a transit cell lands where it can also forward
  [4c] a switch copy is ONE fine send with two branches, one gateway, one uplink charge
  [4f] landings spread over the GPUs the links allow, below every relay the placement can avoid
  [4d] a child level's switch copy stays one transfer through rebase and the stitch
  [4e] with switch copy, a cell's NVSwitch fan-out is one multicast transfer
  [4] occupancy pacing, and the rate check counting a multi-epoch send in every epoch it covers
  [5] a hierarchical level defaults to LP; per-level formulation / chunking lists resolve by depth
  [5b] a single-switch level keeps its closed form unless it is a MILP level whose chunks go to
      several cells (hierarchy.solve._closed_form_level)

Gurobi (size-limited license is enough; SKIPPED if the model does not fit):
  [6] end to end on the bridged-islands pair, co-located and RELAYED transit, through ncclize's
      check_implements
  [7] mini_2gpu_2nic with every chunk relayed through a host (the dual of a ReduceScatter,
      host_relay tier off, no switch copy) lowers within every fine link

Run from the repo root:
    PYTHONPATH=. conda run -n teccl python teccl/examples/hierarchy_milp_test.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from teccl.hierarchy.abstract import abstract, coarsify_demand
from teccl.hierarchy.milp_routing import (MilpGroup, PreservingDemand, _place_column,
                                          _solve_cell_placement, _transits,
                                          coarsify_demand_preserving, lower_integral)
from teccl.hierarchy.reconstruct import (IdentityResolution, _assert_rate_within_capacity,
                                         snap_tolerance)
from teccl.hierarchy.scale import ChunkScale
from teccl.sends import Branch, Send, rate
from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              SolutionMethod, TopologyParams, UserInputParams,
                              resolve_milp_chunking)
from teccl.solvers.demand import build_demand
from teccl.topologies.bridged_islands_cluster import (BridgedIslandsCluster,
                                                       BridgedIslandsSplitCluster)
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster


def _hetero():
    topo = HeteroTaperedCluster(TopologyParams(name="HeteroTaperedCluster", chunk_size=1))
    coarse, mapping = abstract(topo)
    return topo, coarse, mapping


def _columns(demand):
    return {g.cell: 0 for g in demand.groups} | {
        cell: sum(len(g.columns) for g in demand.groups if g.cell == cell)
        for cell in {g.cell for g in demand.groups}}


def test_count_demand():
    topo, _coarse, mapping = _hetero()
    ag1 = build_demand(Collective.ALLGATHER, topo, 1)
    ag4 = build_demand(Collective.ALLGATHER, topo, 4)
    a2a = build_demand(Collective.ALLTOALL, topo, 14)

    fine = coarsify_demand_preserving(ag1, mapping, "fine")
    assert fine.b == 1 and _columns(fine) == {0: 4, 1: 4, 2: 6}, (fine.b, _columns(fine))
    holder1 = coarsify_demand_preserving(ag1, mapping, "holder")
    holder4 = coarsify_demand_preserving(ag4, mapping, "holder")
    # "holder" bundles one GPU's chunks for one destination set: num_chunks stops multiplying the
    # model, and the bundle (b) absorbs it instead -- which is what the level then rescales by.
    assert holder1.b == 1 and holder4.b == 4, (holder1.b, holder4.b)
    assert _columns(holder1) == _columns(holder4) == {0: 4, 1: 4, 2: 6}
    assert coarsify_demand_preserving(ag4, mapping, "fine").b == 1
    assert _columns(coarsify_demand_preserving(ag4, mapping, "fine")) == {0: 16, 1: 16, 2: 24}
    cell = coarsify_demand_preserving(ag1, mapping, "cell")
    assert cell.b == 2 and _columns(cell) == {0: 2, 1: 2, 2: 3}, (cell.b, _columns(cell))
    two = coarsify_demand_preserving(ag4, mapping, 2)
    assert two.b == 2 and _columns(two) == {0: 8, 1: 8, 2: 12}
    try:
        coarsify_demand_preserving(ag4, mapping, 3)
        raise AssertionError("b=3 does not divide a holder's 4 chunks and must be refused")
    except ValueError:
        pass
    # Between "holder" and "cell": at num_chunks=1 a holder's class is 1, but b=2 divides every
    # cell's (4, 4, 6), so the bundles span holders -- half as many columns as "holder".
    span = coarsify_demand_preserving(ag1, mapping, 2)
    assert span.b == 2 and _columns(span) == {0: 2, 1: 2, 2: 3}, (span.b, _columns(span))
    try:
        coarsify_demand_preserving(ag1, mapping, 4)
        raise AssertionError("b=4 divides neither a holder's 1 chunk nor host C's 6 and must be "
                             "refused")
    except ValueError:
        pass
    # alltoall: a holder's class toward cell V has |V| identities, and |V| differs (4, 4, 6), so
    # "holder" falls back to their gcd (2) rather than one chunk per class.
    h2 = coarsify_demand_preserving(a2a, mapping, "holder")
    assert h2.b == 2, h2.b
    # The tensor is binary and each column is wanted by exactly its group's destination cells.
    for d in (fine, holder4, cell, two, span, h2):
        for g in d.groups:
            for c in g.columns:
                wanted = {v for v in range(mapping.num_coarse) if d.tensor[g.cell][v][c]}
                assert wanted == set(g.dest_cells), (g, c, wanted)
    print("  [1] count demand: fine/holder/cell/int bundle sizes, column counts and anchor OK")


def _send(column, src, epoch, *branches):
    """A coarse send from cell `src` in `epoch`; each branch is (dest cell, coarse switch path),
    landing the epoch after (ready = epoch + 1)."""
    return Send(identity=column, sender=src, epoch=epoch,
                fanout=tuple(Branch(dst, via, epoch + 1) for dst, via in branches))


def _crossed_fixture():
    """Host A of HeteroTaperedCluster: g0 owns the uplink to T0, g1 the one to T1, g2/g3 own none.

    Four MILP columns, all of A's allgather data, each one send that a switch copies to B and C. The
    MILP's labels make column i carry identity (i, 0) -- and they are CROSSED: column 0 leaves on T1
    (g1's uplink) while identity (0, 0) lives on g0, and column 1 leaves on T0 (g0's) while (1, 0)
    lives on g1. Read off the labels, that is two egress relays the coarse level cannot see.
    Columns 2 and 3 do the same one epoch later.
    """
    topo, _coarse, mapping = _hetero()
    A, B, C, T0, T1 = 0, 1, 2, 3, 4
    columns = {}
    for col, (nb, epoch) in enumerate([(T1, 0), (T0, 0), (T1, 1), (T0, 1)]):
        if nb == T1:
            columns[(A, col)] = [_send((A, col), A, epoch, (B, (T1, T0)), (C, (T1,)))]
        else:
            columns[(A, col)] = [_send((A, col), A, epoch, (B, (T0,)), (C, (T0,)))]
    ids = [(g, 0) for g in range(4)]
    demand = PreservingDemand(
        tensor=[], b=1, policy="fine",
        groups=[MilpGroup(cell=A, dest_cells=(B, C), identities=ids,
                          holders={d: d[0] for d in ids}, columns=[0, 1, 2, 3])])
    return topo, mapping, columns, demand


def test_uncrossed():
    topo, mapping, columns, demand = _crossed_fixture()
    fine = build_demand(Collective.ALLGATHER, topo, 1)
    res = lower_integral(columns, demand, mapping, fine, topo, epoch_duration=0.04)
    egress = {}
    for p in res.pieces:
        if p.sender in range(4):                  # host A's sends
            egress.setdefault(p.identity, set()).add((p.sender, p.epoch))
    assert egress[(0, 0)] == {(0, 0)}, f"g0's data must leave on g0's own uplink: {egress}"
    assert egress[(1, 0)] == {(1, 0)}, f"g1's data must leave on g1's own uplink: {egress}"
    # g2/g3 own no uplink, so they relay whatever they ride -- and the epoch tier puts the relayed
    # identities on the LATER columns, leaving epoch 0 to the natively-held data.
    assert all(e == 1 for d in ((2, 0), (3, 0)) for (_g, e) in egress[d]), egress
    relays = sum(1 for d, s in egress.items() for g, _e in s if g != d[0])
    assert relays == 2, (relays, egress)
    print(f"  [2] crossed MILP labels uncrossed: g0 -> T0, g1 -> T1 natively, only the 2 "
          f"uplink-less GPUs relay, and they take epoch 1")


def test_shared_leg_once():
    # One column, A -> B then B -> C (B wants AND forwards), through the bridged co-located host.
    topo = BridgedIslandsCluster(TopologyParams(name="BridgedIslandsCluster", chunk_size=1))
    _coarse, mapping = abstract(topo)
    A, B, C, T0, T1 = 0, 1, 2, 3, 4
    columns = {(A, 0): [_send((A, 0), A, 0, (B, (T0,))), _send((A, 0), B, 1, (C, (T1,)))]}
    ids = [(0, 0)]
    demand = PreservingDemand(tensor=[], b=1, policy="fine", groups=[
        MilpGroup(cell=A, dest_cells=(B, C), identities=ids, holders={(0, 0): 0}, columns=[0])])
    fine = build_demand(Collective.ALLGATHER, topo, 1)
    # Restrict the fine demand to identity (0, 0) so step B's self-distribution is about it alone.
    for s in range(len(fine)):
        if s != 0:
            fine[s] = fine[s] * 0
    res = lower_integral(columns, demand, mapping, fine, topo, epoch_duration=0.02)
    assert len(res.pieces) == 2 and res.subdivision == 1, (res.pieces, res.subdivision)
    first, second = sorted(res.pieces, key=lambda p: p.epoch)
    # the same GPU of B lands A's data and forwards it (co-located), so B needs no relay
    assert first.fanout[0].receiver == second.sender, (first, second)
    assert not [d for d in res.intra_demands if d.kind == "egress_stage" and d.cell == B]
    print("  [3] a column's sends are placed once each (2 sends, not 3), Q=1, co-located forward")


def test_transit_lands_where_it_can_forward():
    """Regression for the mini_2gpu_2nic remote failure (2026-10-12).

    Both GPUs of a mini_2gpu_2nic host hang off the SAME leaf, so either can land a chunk from
    the leaf and re-send it to the leaf -- co-location is possible on both. The landing used to be
    chosen on ingress room alone: it picked gpu 6 although gpu 6's uplink was already full in the
    forwarding epoch, then found it could not forward and gpu 7 (which had room) would need a relay
    the one-epoch dwell does not allow. The landing must be chosen JOINTLY with the outgoing room,
    exactly as the LP's _place_downstream_legs does with `room_limit`.
    """
    from teccl.topologies.dsl_topology import DslTopology

    topo = DslTopology(TopologyParams(
        name="Mini2GPU2NIC", chunk_size=1,
        topo_file="teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_2nic.topo"))
    _coarse, mapping = abstract(topo)
    leaf0, leaf1, sp0 = 4, 5, 6
    assert mapping.boundary_gpu[(3, leaf1)] == [6, 7], mapping.boundary_gpu
    # identity (0, 0): cell 0 -> leaf0 -> spine -> leaf1 -> cell 3, then cell 3 -> leaf1 -> cell 2
    into3 = _send((0, 0), 0, 0, (3, (leaf0, sp0, leaf1)))
    out3 = _send((0, 0), 3, 1, (2, (leaf1,)))
    epoch = 0.16                                   # 12.5 GB/s fine uplink -> 2 chunks / epoch
    egress_ledger = {(6, leaf1, 1): 2.0}           # gpu 6's uplink is full in the forward epoch
    res = IdentityResolution()
    _place_column((0, 0), 0, [into3, out3], {into3: 0}, {((0, 0), 2): (4, 5)}, mapping, topo,
                  epoch, {}, egress_ledger, snap_tolerance(), res)
    landed = res.pieces[0].fanout[0].receiver
    assert landed == 7 and res.pieces[1].sender == 7, (
        f"must land on gpu 7, the bridging GPU with room to forward, and forward from it: "
        f"{res.pieces}")
    assert egress_ledger[(7, leaf1, 1)] == 1.0, egress_ledger
    print("  [4b] transit landing chosen jointly with the forward's uplink room (gpu 7, not 6)")


def test_switch_copy_send_charged_once():
    """Under switch copy one send reaches several cells: host B, whose single uplink g4 -> T0
    carries ONE chunk per epoch, sends each identity once and T0 copies it to A and to C. Charged
    per branch, every epoch would need two chunks on g4 -- infeasible. As one send it fits
    exactly: one gateway, one ledger entry, and one fine send with two branches.
    """
    topo, _coarse, mapping = _hetero()
    A, B, C, T0 = 0, 1, 2, 3
    columns = {(B, col): [_send((B, col), B, col, (A, (T0,)), (C, (T0,)))] for col in range(4)}
    ids = [(g, 0) for g in range(4, 8)]
    demand = PreservingDemand(tensor=[], b=1, policy="fine", groups=[
        MilpGroup(cell=B, dest_cells=(A, C), identities=ids, holders={d: d[0] for d in ids},
                  columns=[0, 1, 2, 3])])
    fine = build_demand(Collective.ALLGATHER, topo, 1)
    epoch = 0.02                                   # g4's 50 GB/s uplink -> 1 chunk per epoch
    res = lower_integral(columns, demand, mapping, fine, topo, epoch_duration=epoch)
    assert res.subdivision == 1
    for k in range(4):
        [send] = [p for p in res.pieces if p.sender == 4 and p.epoch == k]
        assert len(send.fanout) == 2, f"epoch {k}: one send from g4, branches to A and C: {send}"
    print("  [4c] switch copy: one fine send, two branches -- one gateway, charged once (g4 at 100%)")


def _landed(topo, mapping, cell, columns, fill, epoch, groups=()):
    """GPU -> {epoch held from: identities landed}, over every column arriving at `cell`."""
    transits = _transits(columns, mapping)[cell]
    placed = _solve_cell_placement(cell, groups, transits, columns, fill, {}, mapping, topo, epoch)
    out = {}
    for t in transits:
        for gpu, k in placed.landings[t.key].items():
            at = out.setdefault(gpu, {})
            at[t.ready] = at.get(t.ready, 0) + k
    return out, placed


def test_landings_spread():
    """Six bundles of 4 on an 8-GPU host. Nothing used to choose between splits that fit: on
    pod256, where any GPU can land any bundle, they took six GPUs, 4 each, and the fan-out after
    the last epoch lasted 28 rounds where 3 on each GPU takes 21."""
    from teccl.hierarchy.crossbar_solve import rounds_in, schedule_cell
    from teccl.hierarchy.reconstruct import IntraCellDemand
    from teccl.topologies.dsl_topology import DslTopology

    def topology(path):
        topo = DslTopology(TopologyParams(name="T", chunk_size=1, topo_file=path))
        return topo, abstract(topo)[1]

    # One switch over all 8 GPUs, 4 chunks per downlink and epoch. Two epochs, 6 and 7 bundles.
    pod, mapping = topology("teccl/topologies/pod_tapered_256gpu.topo")
    [rack] = [nb for (cell, nb) in mapping.boundary_gpu if cell == 0]
    columns = {(src, e): [_send((src, e), src, e, (0, (rack,)))]
               for e, n in ((0, 7), (1, 6)) for src in range(1, n + 1)}
    out, _ = _landed(pod, mapping, 0, columns, dict.fromkeys(columns, 4), 0.08)
    first, last = (sorted(out.get(g, {}).get(e, 0) for g in range(8)) for e in (1, 2))
    assert last == [3] * 8, f"24 identities on 8 GPUs: {last}"
    assert first == [3] * 4 + [4] * 4, f"28 identities on 8 GPUs: {first}"
    cell = mapping.coarse_cells[0]
    ids = iter(range(24))
    fan = [IntraCellDemand(cell=0, kind="ingress_distribution", identity=(100, next(ids)),
                           src_gpu=g, dst_gpus=tuple(cell.gpus), volume=1.0, deadline_epoch=1)
           for g in cell.gpus for _ in range(out[g][2])]
    rounds = rounds_in(schedule_cell(0, cell, fan))
    assert rounds == 21, rounds

    # Rail: a leaf reaches 2 of the GPUs, 2 chunks each, so a bundle fills its port and the split
    # is forced. Asking for spread must not make it infeasible or move it.
    rail, mapping = topology("teccl/topologies/topology-dsl-frontend/examples/"
                             "rail_optimized_256gpu_dual_plane.topo")
    leaves = sorted(nb for (cell, nb) in mapping.boundary_gpu if cell == 0)
    columns = {(i + 1, 0): [_send((i + 1, 0), i + 1, 0, (0, (leaf,)))]
               for i, leaf in enumerate(leaves[:6])}
    out, _ = _landed(rail, mapping, 0, columns, dict.fromkeys(columns, 4), 0.04)
    want = {g: sum(2 for leaf in leaves[:6] if g in mapping.boundary_gpu[(0, leaf)])
            for g in range(8)}
    assert {g: at[1] for g, at in out.items()} == {g: k for g, k in want.items() if k}, (out, want)

    # A relay saved outranks the spread: host 3 (gpus 6, 7) lands two chunks and forwards both an
    # epoch later, when its own two sends fill gpu 6's uplink. 1 + 1 would relay one of them.
    mini, mapping = topology("teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_2nic.topo")
    leaf0, leaf1, sp0 = 4, 5, 6
    columns = {(0, c): [_send((0, c), 0, 0, (3, (leaf0, sp0, leaf1))),
                        _send((0, c), 3, 2, (2, (leaf1,)))] for c in range(2)}
    columns |= {(3, c): [_send((3, c), 3, 2, (2, (leaf1,)))] for c in range(2)}
    own = [(6, 0), (6, 1)]
    group = MilpGroup(cell=3, dest_cells=(2,), identities=own, holders=dict.fromkeys(own, 6),
                      columns=[0, 1])
    out, placed = _landed(mini, mapping, 3, columns, dict.fromkeys(columns, 1), 0.16, [group])
    assert out == {7: {1: 2}}, f"both must land on gpu 7, which can forward them: {out}"
    assert all(gw == 6 for _c, gws in placed.picks.values() for gw in gws.values()), placed.picks
    print("  [4f] landings spread: 24 on 8 GPUs is 3 each (21 rounds, not 28); a forced split and "
          "a saved relay both stand")


def test_multicast_survives_the_fold():
    """A child level's switch copy is one transfer with several receivers ALL the way up: through
    pieces_as_flows (one IntraFlow, whole fan-out), re-indexing into the parent's ids, rebase, and
    the stitch -- where it becomes one record that back_trace delivers to both receivers, and that
    the link check charges once."""
    from teccl.hierarchy.flat_schedule import back_trace, build_records
    from teccl.hierarchy.flatten import rebase
    from teccl.hierarchy.problem import LevelSolution

    # child ids 0..3 are GPUs, 4 a switch; the parent sees them as 10..14
    child_send = Send((10, 0), 0, 1, (Branch(2, (4,), 2), Branch(3, (4,), 2)))
    sol = LevelSolution(pieces=[child_send], rounds_per_epoch=4)
    sub = SimpleNamespace(local_to_global={0: 10, 1: 11, 2: 12, 3: 13, 4: 14})
    [flow] = rebase(sol, cell_id=7, band=2, sub_topology=sub)
    assert flow.sender == 10 and [(b.receiver, b.via) for b in flow.fanout] == [
        (12, (14,)), (13, (14,))], flow
    assert flow.band == 2 and flow.local_round == (1 + 1) * 4, flow
    # The span is in child epochs too and stretches by the same stride: one child epoch on the
    # link is 4 parent rounds, not a 1-round burst at 4x the link rate.
    assert flow.span == child_send.span * 4, flow
    try:
        flow.receiver
        raise AssertionError("a multicast flow has no single receiver")
    except ValueError:
        pass

    res = IdentityResolution(scale=ChunkScale(bytes_per_chunk=1.0, num_chunks=1), subdivision=1)
    records, _w = build_records(res, [flow], m=16)
    [rec] = records
    assert len(rec.fanout) == 2 and {b.ready for b in rec.fanout} == {rec.epoch + rec.span}, rec
    demand = [[[0] for _ in range(15)] for _ in range(15)]
    demand[10][12][0] = demand[10][13][0] = 1
    paths = back_trace(records, demand, 1)
    assert {t for (t, _i) in paths} == {12, 13} and all(len(c) == 1 for c in paths.values())
    print("  [4d] a child's switch copy stays ONE transfer through rebase and the stitch, and "
          "back_trace delivers both receivers off it")


def test_crossbar_multicast():
    """With switch copy, a cell's NVSwitch replicates: an ingress fan-out to five GPUs is ONE
    transfer, one round, five branches -- where without it the source sends five times."""
    from teccl.hierarchy.crossbar_solve import schedule_cell
    from teccl.hierarchy.reconstruct import IntraCellDemand

    _topo, _coarse, mapping = _hetero()
    C = 2
    cell = mapping.coarse_cells[C]
    fan = IntraCellDemand(cell=C, kind="ingress_distribution", identity=(0, 0), src_gpu=8,
                          dst_gpus=(9, 10, 11, 12, 13), volume=1.0, deadline_epoch=0)
    [flow] = schedule_cell(C, cell, [fan], switch_copy=True)
    assert flow.sender == 8 and sorted(b.receiver for b in flow.fanout) == [9, 10, 11, 12, 13]
    unicast = schedule_cell(C, cell, [fan], switch_copy=False)
    assert len(unicast) == 5 and all(len(f.fanout) == 1 for f in unicast), unicast
    print("  [4e] NVSwitch copy: a 5-way fan-out is ONE transfer with five branches (5 without)")


def test_occupancy_pacing():
    assert rate(Send((0, 0), 0, 0, (Branch(1),)), 1.0, 0.01) == 100.0
    assert rate(Send((0, 0), 0, 0, (Branch(1),), span=2), 1.0, 0.01) == 50.0
    scale = ChunkScale(bytes_per_chunk=1.0, num_chunks=1)
    # gpu 0 -> switch 1 -> gpu 2, 60 GB/s each way
    topo = SimpleNamespace(capacity=[[0, 60.0, 0], [60.0, 0, 60.0], [0, 60.0, 0]])
    # Two sends on one 60 GB/s path, each a 2-epoch MILP send at 50: alone fine, but the second
    # starts while the first is still on the link, so epoch 1 carries 100 > 60.
    def send(epoch):
        return Send((0, 0), 0, epoch, (Branch(2, (1,), epoch + 2),), span=2)
    _assert_rate_within_capacity(IdentityResolution(pieces=[send(0)], scale=scale), topo, 0.01)
    try:
        _assert_rate_within_capacity(IdentityResolution(pieces=[send(0), send(1)], scale=scale),
                                     topo, 0.01)
        raise AssertionError("overlapping multi-epoch sends must exceed the link")
    except AssertionError as e:
        assert "exceed fine link bandwidth" in str(e), e
    print("  [4] occupancy pacing: rate spread over the send's epochs, and checked in each of them")


def test_level_policy():
    from teccl.hierarchy.solve import LevelContext, level_formulation, level_milp_chunking

    ui = UserInputParams()
    assert level_formulation(LevelContext(user_input=ui), 0) == Formulation.LP, (
        "a hierarchical level must not fall back to the flat ALLGATHER -> MILP default")
    ui.instance.formulation = [Formulation.MILP, Formulation.LP]
    ui.instance.milp_chunking = ["cell", 2]
    ctx = LevelContext(user_input=ui)
    assert level_formulation(ctx, 0) == Formulation.MILP
    assert level_formulation(ctx, 3) == Formulation.LP
    assert level_milp_chunking(ctx, 0) == "cell" and level_milp_chunking(ctx, 5) == 2
    for bad in ("bundle", 0, True):
        ui.instance.milp_chunking = bad
        try:
            resolve_milp_chunking(ui.instance)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError:
            pass
    print("  [5] hierarchical default LP; per-level formulation / chunking lists resolve by depth")


def test_closed_form_level():
    """A single-switch level keeps the closed form (every chunk sent directly) only when it takes no
    more epochs than any schedule must, and copying at the switch could not save traffic."""
    from teccl.hierarchy.problem import Subproblem
    from teccl.hierarchy.scale import ChunkScale
    from teccl.hierarchy.solve import (LevelContext, _closed_form_level, _memoized_row,
                                       gurobi_level_solver)
    from teccl.topologies.nested_cluster import NestedCluster

    topo = NestedCluster(TopologyParams(name="NestedCluster", chunk_size=1))
    coarse, mapping = abstract(topo)
    assert _memoized_row(coarse).name == "crossbar"
    n = len(topo.capacity) - len(topo.switch_indices)
    uniform = {"allgather": build_demand(Collective.ALLGATHER, topo, 1),
               "alltoall": build_demand(Collective.ALLTOALL, topo, n)}

    def keeps(formulation, tensor, hook=gurobi_level_solver, **instance):
        ui = UserInputParams()
        ui.instance = InstanceParams(formulation=formulation, **instance)
        problem = Subproblem(topology=topo, demands=[], root_tensor=tensor,
                             scale=ChunkScale(bytes_per_chunk=1, num_chunks=len(tensor[0][0])))
        got = _closed_form_level(problem, LevelContext(user_input=ui, solve_flat_hook=hook),
                                 coarse, mapping, tensor, unit=lambda: 1)
        return got is not None

    M, L = Formulation.MILP, Formulation.LP
    # Even loads: direct sends meet the bound, whatever the formulation...
    assert keeps(M, uniform["alltoall"]) and keeps(L, uniform["alltoall"])
    assert keeps(L, uniform["allgather"]) and keeps(None, uniform["allgather"])
    # ... but a copying switch would halve AllGather's uplink traffic at the same finish time.
    assert not keeps(M, uniform["allgather"], switch_copy=True)
    assert keeps([L, M], uniform["allgather"], switch_copy=True)        # by depth: an LP root
    print("  [5b] single-switch level: the closed form is kept where it meets the epoch bound")

    # One cell holds everything and every other cell wants it. Without copies in the model (LP),
    # direct is the best there is. The MILP can relay, so its bound counts each chunk once leaving.
    cells = mapping.fine_to_coarse
    one = np.zeros_like(np.asarray(uniform["allgather"]))
    root = [g for g in range(len(one)) if cells[g] == cells[0] and g not in topo.switch_indices]
    for s in root:
        for t in range(len(one)):
            if t not in topo.switch_indices and cells[t] != cells[0]:
                one[s][t][:] = 1
    assert keeps(L, one) and not keeps(M, one, switch_copy=False)
    # No solver to go to: the closed form stays, whatever it costs.
    assert keeps(M, one, hook=None, switch_copy=False)
    print("  [5c] ... and refused where relaying a chunk could save epochs, if there is a solver")


def _ui(coll, chunking, switch_copy=False, reduction_dual=False):
    ui = UserInputParams()
    ui.instance = InstanceParams(
        collective=coll, formulation=Formulation.MILP, num_chunks=1,
        epoch_type=EpochType.SLOWEST_LINK, objective_type=ObjectiveType.LEXICOGRAPHIC,
        solution_method=SolutionMethod.ONE_SHOT, switch_copy=switch_copy, milp_chunking=chunking,
        reduction_dual=reduction_dual,
        schedule_output_file=os.path.join(tempfile.mkdtemp(), "coarse.json"))
    ui.gurobi.output_flag = 0
    return ui


def test_end_to_end():
    from teccl.examples.hierarchy_stitch_test import _check_ncclize
    from teccl.hierarchy.solve import solve_hierarchical

    # (topology, collective, policy, chunks per source per destination). The num_chunks=2 holder
    # case is the one whose bundle is b = 2, so it is what exercises the level RESCALE.
    # The last two turn switch copy ON: HeteroTaperedCluster's T0/T1 can fan one send out to
    # several hosts, which the assignment, the rate check and the stitch must charge once; the very
    # last also copies inside every cell (NVSwitch multicast), so each fan-out is one transfer.
    for cls, coll, chunking, nc, copy in [
            (BridgedIslandsCluster, Collective.ALLGATHER, "holder", 1, False),
            (BridgedIslandsSplitCluster, Collective.ALLGATHER, "holder", 1, False),
            (BridgedIslandsSplitCluster, Collective.ALLGATHER, "holder", 2, False),
            (BridgedIslandsCluster, Collective.ALLTOALL, "cell", 1, False),
            (BridgedIslandsSplitCluster, Collective.ALLTOALL, "cell", 1, False),
            (HeteroTaperedCluster, Collective.ALLGATHER, "cell", 1, [True, False]),
            (HeteroTaperedCluster, Collective.ALLGATHER, "cell", 1, True)]:
        topo = cls(TopologyParams(name=cls.__name__, chunk_size=1))
        n = len(topo.capacity) - len(topo.switch_indices)
        tag = f"{cls.__name__}/{coll.name.lower()}/{chunking}/{nc}chunks" + (
            "" if copy is False else "/copy" if copy is True else "/copy-root")
        try:
            info, sol = solve_hierarchical(topo, _ui(coll, chunking, copy), coll,
                                           nc if coll == Collective.ALLGATHER else n * nc)
        except Exception as e:                     # gurobipy is imported lazily by the solve
            if "size-limited license" in str(e):
                print(f"  [6] SKIPPED {tag}: model too large for this Gurobi license")
                continue
            raise
        res = sol.resolution
        assert res.subdivision == 1, (tag, res.subdivision)
        relayed = [d for d in res.intra_demands
                   if d.kind == "egress_stage" and d.release_band is not None]
        if cls is BridgedIslandsSplitCluster:
            assert relayed, f"{tag}: the split bridge must forward through an NVSwitch relay"
            for d in relayed:
                fed = [p for p in res.pieces if p.identity == d.identity and p.sender in d.dst_gpus]
                assert all(p.epoch >= d.release_band + 1 for p in fed), (tag, d, fed)
        verdict = _check_ncclize(info, tag)
        assert "check_implements OK" in verdict or verdict.startswith("SKIPPED"), verdict
        print(f"  [6] {tag}: Q=1, {len(res.pieces)} pieces, {len(relayed)} transit relays, "
              f"finish {info['4-Collective_Finish_Time']:.4g}s; ncclize {verdict}")


def test_relays_everywhere():
    """Regression for the hierarchical MILP ReduceScatter on mini_2gpu_2nic (2026-11-27).

    With the host_relay tier off and no switch copying, the coarse MILP of the dual relays every
    chunk through some host, and a host's two NICs see ordinary and transit landings in the same
    epoch. Placed column by column, an ordinary landing took the one GPU a later transit could
    forward from, and the transit was committed on top of it (25 GB/s on a 12.5 GB/s downlink).
    The second setting's coarse solution (2026-11-28) has two transits land in one host in one
    epoch: one forwarded at once (it must land on the one GPU with uplink room), one an epoch later
    (it may relay inside the host). Placed in identity order, the later one took that GPU.
    """
    from teccl.hierarchy.solve import solve_hierarchical
    from teccl.topologies.dsl_topology import DslTopology

    topo = DslTopology(TopologyParams(
        name="Mini2GPU2NIC", chunk_size=1,
        topo_file="teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_2nic.topo"))
    for setting in ({}, {"switch_no_drop": True, "symmetry": False, "mip_focus": 1}):
        ui = _ui(Collective.ALLGATHER, "holder", reduction_dual=True)
        ui.instance.reduce_relay = False        # the tier would leave nothing to test here
        for k, v in setting.items():
            setattr(ui.gurobi if k == "mip_focus" else ui.instance, k, v)
        try:
            info, sol = solve_hierarchical(topo, ui, Collective.ALLGATHER, 1)
        except Exception as e:
            if "size-limited license" in str(e):
                print("  [7] SKIPPED: model too large for this Gurobi license")
                return
            raise
        res = sol.resolution
        hosts = {g: g // 2 for g in range(8)}
        forwarded = [p for p in res.pieces if hosts[p.sender] != hosts[p.identity[0]]]
        assert len(forwarded) >= 4, f"expected relays through hosts, got {len(forwarded)}"
        # finish_resolution ran _assert_rate_within_capacity; reaching here means every link fit.
        print(f"  [7] mini_2gpu_2nic {setting or 'defaults'}, every host relaying "
              f"({len(forwarded)} forwards): lowered within every fine link, "
              f"finish {info['4-Collective_Finish_Time']:.4g}s")


if __name__ == "__main__":
    print("hierarchical MILP tests")
    test_count_demand()
    test_uncrossed()
    test_shared_leg_once()
    test_transit_lands_where_it_can_forward()
    test_switch_copy_send_charged_once()
    test_landings_spread()
    test_multicast_survives_the_fold()
    test_crossbar_multicast()
    test_occupancy_pacing()
    test_level_policy()
    test_closed_form_level()
    if "--no-gurobi" not in sys.argv:
        test_end_to_end()
        test_relays_everywhere()
    print("hierarchical MILP tests OK")
