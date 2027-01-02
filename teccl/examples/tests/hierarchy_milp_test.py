"""The hierarchical solver on the MILP (teccl/hierarchy/docs/milp_design.md).

Gurobi-free:
  [1] the count demand: every milp_chunking policy's bundle size, column count and anchor
  [2] a child level's switch copy stays one transfer through rebase and the stitch
  [3] with switch copy, a cell's NVSwitch fan-out is one multicast transfer
  [4] occupancy pacing, and the rate check counting a multi-epoch send in every epoch it covers
  [5] a hierarchical level defaults to LP; per-level formulation / chunking lists resolve by depth
  [5b] a single-switch level keeps its closed form unless it is a MILP level whose chunks go to
      several cells (hierarchy.solve._closed_form_level)
(Lowering a MILP level's columns onto chunks and GPUs: teccl.hierarchy.tests.lowering_test.)

Gurobi (size-limited license is enough; SKIPPED if the model does not fit):
  [6] end to end on the bridged-islands pair, co-located and RELAYED transit, through ncclize's
      check_implements
  [7] mini_2gpu_2nic with every chunk relayed through a host (the dual of a ReduceScatter,
      host_relay tier off, no switch copy) lowers within every fine link

Run from the repo root:
    PYTHONPATH=. conda run -n teccl python teccl/examples/tests/hierarchy_milp_test.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from teccl.hierarchy.abstract import abstract
from teccl.hierarchy.milp_routing import coarsify_demand_preserving
from teccl.hierarchy.reconstruct import IdentityResolution, _assert_rate_within_capacity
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
    print("  [2] a child's switch copy stays ONE transfer through rebase and the stitch, and "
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
    print("  [3] NVSwitch copy: a 5-way fan-out is ONE transfer with five branches (5 without)")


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
    from teccl.examples.tests.hierarchy_stitch_test import _check_ncclize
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
    test_multicast_survives_the_fold()
    test_crossbar_multicast()
    test_occupancy_pacing()
    test_level_policy()
    test_closed_form_level()
    if "--no-gurobi" not in sys.argv:
        test_end_to_end()
        test_relays_everywhere()
    print("hierarchical MILP tests OK")
