"""Demand files (teccl/solvers/demand.py): the format, bytes -> chunks, and solves of them through
the real formulations.

  [1] the file format: ids and runs, both ops, local copies; round trip through write_demand; every
      malformed file is refused with what is wrong
  [2] names: a known name's shape is checked, a uniform collective's is taken, any other is free
  [3] root rounding: ceil pads exactly the hand count and never rounds a transfer to 0; exact names
      the ones a unit does not divide; holder = the gcd; gcd_multiple; a local copy never shapes the
      unit; max_chunks is honoured
  [4] the instance: collective or demand_file, not both; GPUs the topology does not offer refused
  [5] Topology.set_chunk_bytes rescales capacity and epochs, and is idempotent
  [6] the cut bound finds a shared NIC that no single GPU's ports reveal, and counts a transfer once
      however many GPUs outside want it
  [7] a uniform collective written as a demand file is that collective at the solver: the same
      schedule for ALLTOALL and ALLGATHER from the LP and the MILP, and REDUCE_SCATTER, plus the
      12-Demand section; the MILP builds no variable for a dead label
  [8] a skewed allgatherv (one heavy and one zero contributor) on the MILP: every chunk reaches every
      other rank, dead labels get no variable, the makespan is at or above the cut bound
  [9] a skewed reduce_scatterv: the mirrored schedule passes the reduction checker, and its
      12-Demand is the reduction's (name, op, finish time, buffers)
  [10] the same one from [8]'s saved schedule (dual_schedule_file), no solve; a saved schedule for
      other bytes, or of a uniform collective, is refused
  [11] a demand of neither shape (each GPU's data wanted by some GPUs) under its own name: solved by
      the MILP with every delivery met, and refused by ncclize with the reason

[7]-[11] solve tiny models with Gurobi (seconds to a minute). Run from the repo root:
    PYTHONPATH=. python -m teccl.solvers.tests.demand_test
"""
import copy
import json
import logging
import os
import tempfile

import numpy as np

from teccl.demand_gen.basic import from_counts, from_matrix
from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              TopologyParams, UserInputParams)
from teccl.reduction import TOPOLOGY_KEY
from teccl.solvers.demand import (DemandRequest, Transfer, load_demand, parse_demand,
                                  requested_demand, write_demand)
from teccl.solvers.demand_report import cut_bound
from teccl.solvers.quantize import ByteRequest, ChunkPolicy, quantize
from teccl.topologies.dsl_topology import DslTopology

logging.disable(logging.WARNING)

MINI = "teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_1nic.topo"
GPUS = [0, 2, 3, 5]                     # of the mini topology's eight; the others only relay
GB = 10 ** 9


def _refused(f, *needles):
    try:
        f()
    except (ValueError, KeyError) as e:
        for needle in needles:
            assert needle in str(e), (needle, str(e))
        return
    raise AssertionError("accepted")


def test_format():
    ag = {"name": "allgatherv", "op": "copy", "_comment": "x", "generated_by": "y",
          "transfers": [{"src": 0, "dst": ["0-2", 5], "bytes": 7},
                        {"src": 5, "dst": [5, 2, 1, 0], "bytes": 9}]}
    req = parse_demand(ag)
    assert req.transfers == (Transfer(0, (0, 1, 2, 5), 7), Transfer(5, (0, 1, 2, 5), 9))
    assert req.ranks == (0, 1, 2, 5) and all(t.network for t in req.transfers)
    rs = parse_demand({"name": "grads", "op": "reduce", "transfers": [
        {"src": ["0-2", 5], "dst": 0, "bytes": 7}, {"src": ["0-2", 5], "dst": [5], "bytes": 9}]})
    assert rs.transfers == req.transfers and rs.op == "reduce"      # stored as its dual
    local = parse_demand({"name": "a", "op": "copy", "transfers": [
        {"src": 1, "dst": 1, "bytes": 1}, {"src": "1", "dst": "0", "bytes": 2}]})
    assert [t.network for t in local.transfers] == [True, False]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "d.json")
        for x in (req, rs, local):
            write_demand(path, x, "a command")
            assert load_demand(path) == x
        with open(path, "w") as f:
            f.write("{")
        _refused(lambda: load_demand(path), path)

    one = {"src": 0, "dst": 1, "bytes": 1}
    bad = [
        ([], "JSON object"),
        ({"op": "copy", "transfers": [one]}, "missing ['name']"),
        (dict(ag, unit="GB"), "unknown ['unit']"),
        (dict(ag, op="scan"), "op must be one of"),
        (dict(ag, transfers=[]), "at least one transfer"),
        (dict(ag, transfers={}), "must be a list"),
        (dict(ag, transfers=[{"src": 0, "dst": 1}]), "exactly src, dst and bytes"),
        (dict(ag, transfers=[dict(one, bytes=0)]), "positive integer"),
        (dict(ag, transfers=[dict(one, bytes=1.5)]), "positive integer"),
        (dict(ag, transfers=[dict(one, src=[0, 1])]), "a copy's 'src' is one GPU"),
        (dict(ag, op="reduce", transfers=[dict(one, dst=[0, 1])]), "a reduce's 'dst' is one GPU"),
        (dict(ag, transfers=[dict(one, dst=[1, "0-2"])]), "distinct GPUs"),
        (dict(ag, transfers=[dict(one, dst=[])]), "at least one"),
        (dict(ag, transfers=[dict(one, dst="3-1")]), "empty"),
        (dict(ag, transfers=[one, one]), "add them up into one"),
    ]
    for d, needle in bad:
        _refused(lambda: parse_demand(d), needle)
    print(f"[1] demand file: both ops, runs, local copies, round trip; {len(bad)} malformed ones "
          f"refused")


def test_names():
    pairs = [{"src": 0, "dst": 1, "bytes": 1}, {"src": 1, "dst": 2, "bytes": 1}]
    all3 = [{"src": s, "dst": ["0-2"], "bytes": 1} for s in (0, 1)]
    others = [{"src": 0, "dst": [1, 2], "bytes": 1}]                 # its source not included
    owners = [{"src": ["0-2"], "dst": 0, "bytes": 1}]
    D = lambda name, op, t: parse_demand({"name": name, "op": op, "transfers": t})
    assert D("alltoallv", "copy", pairs).name == "alltoallv"
    assert D("allgatherv", "copy", all3) and D("reduce_scatterv", "reduce", owners)
    for free in ("moe-dispatch", "W4_union", "x1"):
        assert D(free, "copy", others + pairs).name == free
    _refused(lambda: D("alltoallv", "copy", all3), "do not have that shape", "one destination")
    _refused(lambda: D("allgatherv", "copy", others), "that GPU included")
    _refused(lambda: D("allgatherv", "copy", pairs), "do not have that shape")
    _refused(lambda: D("allgatherv", "reduce", owners), "is a copy")
    _refused(lambda: D("allgather", "copy", all3), "is the uniform collective", "'allgatherv'")
    _refused(lambda: D("gather", "copy", pairs), "is the uniform collective")
    for name in ("", "a b", "1x", "a/b", None):
        _refused(lambda: D(name, "copy", pairs), "name must be")
    print("[2] names: known ones promise their shape, uniform ones are taken, the rest are free")


def _q(req, unit, rounding="ceil", **kw):
    return quantize(ByteRequest(req, max(req.ranks) + 1, **kw), ChunkPolicy(unit, rounding))


def _chunks(q):
    return {(b.src, b.dsts): b.chunks for b in q.demand.layout.blocks}


def test_root_rounding():
    M = lambda rows: from_matrix(rows, list(range(len(rows))))
    m = M([[0, 10, 25], [7, 0, 0], [30, 5, 0]])
    q = _q(m, {"bytes": 10})
    assert q.unit == 10 and _chunks(q) == {(0, (1,)): 1, (0, (2,)): 3, (1, (0,)): 1, (2, (0,)): 3,
                                           (2, (1,)): 1}
    assert q.demand.units.padding_bytes() == 0 + 5 + 3 + 0 + 5
    assert q.demand.tensor.sum() == 1 + 3 + 1 + 3 + 1
    tiny = _q(M([[0, 1], [GB, 0]]), {"bytes": 10 ** 6})
    assert _chunks(tiny) == {(0, (1,)): 1, (1, (0,)): 1000}              # 1 byte is still a chunk
    _refused(lambda: _q(m, {"bytes": 10}, "exact"), "does not divide 3 transfer",
             "{'src': 0, 'dst': 2, 'bytes': 25}")
    assert _q(m, "holder", "exact").unit == 1
    even = M([[3, 10, 20], [30, 0, 10], [20, 40, 0]])                    # 0 -> 0: a local copy
    assert _q(even, "holder", "exact").unit == 10
    g2 = _q(even, {"gcd_multiple": 2})
    assert g2.unit == 20 and _chunks(g2) == {(0, (0,)): 1, (0, (1,)): 1, (0, (2,)): 1, (1, (0,)): 2,
                                             (1, (2,)): 1, (2, (0,)): 1, (2, (1,)): 2}
    assert g2.demand.units.padding_bytes() == 10 + 10 + 10
    _refused(lambda: _q(even, {"gcd_multiple": 2}, "exact"), "does not divide")
    _refused(lambda: _q(m, {"bytes": 1}, max_chunks=50), "max_chunks 50")
    _refused(lambda: _q(m, "fine"), "does not apply")
    _refused(lambda: _q(M([[5, 0], [0, 5]]), "holder"), "no traffic between different ranks")

    V = lambda v: from_counts(v, list(range(len(v))))
    q = _q(V([25, 10, 0, 7]), {"bytes": 10})
    assert list(_chunks(q).values()) == [3, 1, 1]
    assert q.demand.units.padding_bytes() == 5 + 3                  # once per chunk, not per receiver
    assert (q.demand.tensor.sum(axis=2) == np.array(
        [[0, 3, 3, 3], [1, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 0]])).all()
    _refused(lambda: _q(V([25, 10, 0, 7]), {"bytes": 10}, "exact"), "does not divide 2 transfer",
             "'dst': ['0-3'], 'bytes': 25")
    _refused(lambda: _q(V([5]), "holder"), "no traffic between different ranks")
    print("[3] root rounding: ceil pads the hand count, exact names offenders, holder / "
          "gcd_multiple units, local copies ignored, max_chunks honoured")


def test_instance():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "d.json")
        write_demand(path, from_counts([GB] * 4, GPUS))
        ask = lambda topo=None, **kw: requested_demand(InstanceParams(**kw), topo or _mini())
        got = ask(demand_file=path)
        assert got.name == "allgatherv" and got.units.unit_bytes == GB       # chunk_size, by default
        assert ask(demand_file=path, chunk={"unit": "holder", "max_chunks": 4}).units.unit_bytes == GB
        assert ask(collective=Collective.ALLGATHER).name == "allgather"
        for needle, kw in (
                ("asks for nothing", {}),
                ("not both", dict(collective=Collective.ALLGATHER, demand_file=path)),
                ("leave num_chunks at 1", dict(demand_file=path, num_chunks=2)),
                ("chunk sizes a demand file", dict(collective=Collective.ALLGATHER, chunk={})),
                ("max_chunks", dict(demand_file=path, chunk={"max_chunks": 0})),
                ("unknown chunk policy field", dict(demand_file=path, chunk={"unit": 1, "size": 1})),
                ("max_chunks 3", dict(demand_file=path, chunk={"unit": "holder", "max_chunks": 3}))):
            _refused(lambda: ask(**kw), needle)
        passive = DslTopology(TopologyParams(topo_file=MINI, name="Mini2GPU1NIC", chunk_size=1,
                                             passive_node_indices=[5]))
        _refused(lambda: ask(passive, demand_file=path), "node(s) [5]", "passive")
        switch = _mini().switch_indices[0]
        write_demand(path, from_counts([GB] * 2, [0, switch]))
        _refused(lambda: ask(demand_file=path), f"node(s) [{switch}]")
    print("[4] instance: collective or demand_file, chunk only with a file, participants must be "
          "GPUs that take part")


def _mini():
    return DslTopology(TopologyParams(topo_file=MINI, name="Mini2GPU1NIC", chunk_size=1))


def test_set_chunk_bytes():
    topo = _mini()
    before = copy.deepcopy(topo.capacity)
    slow, fast = topo.epoch_duration_slow_link, topo.epoch_duration_fast_link
    topo.set_chunk_bytes(10 ** 9)                      # the size it already has
    assert topo.capacity == before
    topo.set_chunk_bytes(250 * 10 ** 6)
    assert topo.chunk_size == 0.25
    assert all(abs(a - 4 * b) < 1e-9 for ra, rb in zip(topo.capacity, before)
               for a, b in zip(ra, rb))
    assert abs(topo.epoch_duration_slow_link - slow / 4) < 1e-12
    assert abs(topo.epoch_duration_fast_link - fast / 4) < 1e-12
    again = copy.deepcopy(topo.capacity)
    topo.set_chunk_bytes(250 * 10 ** 6)
    assert topo.capacity == again
    print("[5] set_chunk_bytes: capacities x old/new, epochs re-derived, idempotent")


def test_cut_bound():
    topo = _mini()
    # GPUS 2 and 3 are srv1's, behind one 12.5 GB/s NIC
    lb = cut_bound(from_matrix(np.full((4, 4), GB), GPUS).transfers, topo)
    assert abs(lb["bound_s"] - 0.32) < 1e-12, lb
    assert {2, 3} <= set(lb["cut"]), lb
    # 0, 2, 3 share one pod, whose uplinks carry 12.5 GB/s: three blocks leave it, once each
    copied = cut_bound(from_counts([GB] * 4, GPUS).transfers, topo)
    assert abs(copied["bound_s"] - 0.24) < 1e-12 and {0, 2, 3} <= set(copied["cut"]), copied
    print(f"[6] cut bound: {lb['bound_s']:.2f} s at {lb['cut']} (srv1's shared NIC), "
          f"{copied['bound_s']:.2f} s when a copy may fan out; searched {lb['cuts_searched']}")


def _input(ask, formulation, out, num_epochs=12):
    """Solver settings for `ask` on the mini topology: a Collective over GPUS, or a DemandRequest,
    written next to `out`."""
    ui = UserInputParams()
    ui.topology = TopologyParams(topo_file=MINI, name="Mini2GPU1NIC", chassis=1, chunk_size=1)
    ui.gurobi.time_limit = 30
    ui.gurobi.log_file = ""
    ui.gurobi.log_to_console = 0
    i = ui.instance
    if isinstance(ask, Collective):
        i.collective = ask
        ui.topology.active_node_indices = GPUS
    else:
        i.demand_file = os.path.splitext(out)[0] + ".demand.json"
        write_demand(i.demand_file, ask)
    i.formulation = formulation
    i.switch_copy, i.num_chunks = False, 1
    i.epoch_type, i.epoch_duration, i.epoch_multiplier, i.num_epochs = (
        EpochType.USER_INPUT, 0.08, 1, num_epochs)
    i.alpha_threshold, i.switch_pipeline, i.symmetry = 0.1, True, True
    i.objective_type, i.hierarchical = ObjectiveType.LEXICOGRAPHIC, False
    i.schedule_output_file = out
    return ui


def _solve(ui):
    from teccl.scheduler import TECCLSolver

    solver = TECCLSolver(ui)
    solver.solve()
    with open(ui.instance.schedule_output_file) as f:
        return solver, json.load(f)


def _no_dead_label(f):
    """The labels of a solved MILP that nobody wants, none of which may have a flow variable."""
    dead = [(s, c) for s in f.sources for c in f.chunks if not f.demand[s][:, c].any()]
    assert all(not f.flow[s][i][j][c] for s, c in dead for i in f.flow[s]
               for j in f.flow[s][i]), "a dead label got a flow variable"
    return dead


def test_uniform_as_file(d):
    LP, MILP = Formulation.LP, Formulation.MILP
    for uniform, request, formulations in (
            (Collective.ALLTOALL, from_matrix(np.full((4, 4), GB), GPUS), (LP, MILP)),
            (Collective.ALLGATHER, from_counts([GB] * 4, GPUS), (LP, MILP)),
            (Collective.REDUCE_SCATTER, from_counts([GB] * 4, GPUS, "reduce"), (MILP,))):
        name = uniform.name.lower()
        for formulation in formulations:
            path = os.path.join(d, f"{name}_{formulation.name}.json")
            _s, a = _solve(_input(uniform, formulation, path))
            vpath = os.path.join(d, f"{name}v_{formulation.name}.json")
            solver, b = _solve(_input(request, formulation, vpath))
            if uniform == Collective.ALLTOALL and formulation == MILP:
                assert _no_dead_label(solver.best_solver), "AllToAll has its diagonal labels"
            assert set(b) - set(a) == {"12-Demand"} and set(a) <= set(b), set(b) ^ set(a)
            for k in a:
                # The fingerprint covers the topology's passive list, which only the uniform run sets.
                if k not in ("Solver_Time", "0-Collective", "0-Dual", "5-Algo_Bandwidth",
                             TOPOLOGY_KEY):
                    assert a[k] == b[k], (name, formulation, k)
            sec = b["12-Demand"]
            rep = sec["report"]
            assert b["0-Collective"] == sec["collective"] == f"{name}v" and rep["padding_bytes"] == 0
            assert abs(b["5-Algo_Bandwidth"] - 4 / b["4-Collective_Finish_Time"]) < 1e-9
            assert rep["makespan_s"] == b["4-Collective_Finish_Time"]
            matrix = vpath.replace(".json", "_a2av_matrix.txt")
            assert os.path.exists(matrix) == (uniform == Collective.ALLTOALL)
            if uniform == Collective.ALLTOALL:
                from teccl.demand_gen.basic import read_matrix_file
                assert from_matrix(read_matrix_file(matrix), GPUS) == request
            else:
                assert rep["network_chunks"] == 4 and rep["delivered_chunks"] == 12
            if uniform == Collective.REDUCE_SCATTER:
                assert (a["0-Dual"], b["0-Dual"]) == ("allgather", "allgatherv")
            print(f"[7] {formulation.name}: a uniform {name}v file gives {uniform.name}'s schedule "
                  f"({a['4-Collective_Finish_Time']:.2f} s, bound {rep['lower_bound_s']:.2f} s)")


SKEWED = [3 * GB, GB, 0, GB]                            # GPUS 0, 2, 3, 5; GPU 3 has no block


def _deliveries(solver):
    f = solver.best_solver
    return {(s, c, t) for s in f.sources for c in f.chunks for t in f.nodes
            if f.demand[s][t][c] and f.total_demand_sat[s][t][c][f.num_epochs - 1].X > 0.5}


def _wanted(layout):
    return {(s, c, t) for s in layout.ranks for c in range(layout.num_labels(s))
            for t in layout.destinations(s, c)}


def test_skewed_agv_milp(d):
    """Returns the schedule's path, for [10]."""
    path = os.path.join(d, "agv.json")
    solver, info = _solve(_input(from_counts(SKEWED, GPUS), Formulation.MILP, path, num_epochs=16))
    f = solver.best_solver
    dead = _no_dead_label(f)
    assert 3 not in f.sources                     # it contributes nothing, so is no source
    assert sorted(dead) == [(2, 1), (2, 2), (5, 1), (5, 2)], dead   # 1 of GPU 0's 3 labels
    want = _wanted(solver.demand.layout)
    assert _deliveries(solver) == want and len(want) == 5 * 3
    rep = info["12-Demand"]["report"]
    assert info["0-Participants"] == GPUS         # GPU 3 still receives
    assert rep["network_bytes"] == 5 * GB and rep["max_recv_bytes"] == {"bytes": 5 * GB,
                                                                       "ranks": GPUS}
    assert rep["max_send_bytes"] == {"bytes": 3 * GB, "ranks": [0]}
    assert abs(rep["lower_bound_s"] - 0.32) < 1e-12        # blocks of 0 and 2 leave their pod
    assert info["4-Collective_Finish_Time"] >= rep["lower_bound_s"] - 1e-9
    print(f"[8] skewed allgatherv (MILP): all {len(want)} deliveries met, {len(dead)} dead "
          f"labels unbuilt, {info['4-Collective_Finish_Time']:.2f} s vs bound "
          f"{rep['lower_bound_s']:.2f} s")
    return path


def _check_rsv(info):
    sec = info["12-Demand"]
    rep = sec["report"]
    assert info["0-Collective"] == sec["collective"] == "reduce_scatterv" and sec["op"] == "reduce"
    assert sec["transfers"][0] == {"src": GPUS, "dst": 0, "bytes": 3 * GB, "chunks": 3}, sec
    assert rep["makespan_s"] == info["4-Collective_Finish_Time"]
    assert abs(info["5-Algo_Bandwidth"] - 5 / info["4-Collective_Finish_Time"]) < 1e-9
    assert rep["max_send_bytes"] == {"bytes": 5 * GB, "ranks": GPUS}, rep["max_send_bytes"]
    assert rep["max_recv_bytes"] == {"bytes": 3 * GB, "ranks": [0]}, rep["max_recv_bytes"]
    assert abs(rep["lower_bound_s"] - 0.32) < 1e-12
    assert info["4-Collective_Finish_Time"] >= rep["lower_bound_s"] - 1e-9


def test_skewed_rsv(d, agv_path):
    from teccl.reduction import ReductionError

    request = from_counts(SKEWED, GPUS, "reduce")
    _s, solved = _solve(_input(request, Formulation.MILP, os.path.join(d, "rsv.json"),
                               num_epochs=16))
    _check_rsv(solved)
    print(f"[9] skewed reduce_scatterv: {len(solved['11-Reduces'])} reduce records pass the "
          f"checker, {solved['4-Collective_Finish_Time']:.2f} s vs bound "
          f"{solved['12-Demand']['report']['lower_bound_s']:.2f} s")

    ui = _input(request, Formulation.MILP, os.path.join(d, "rsv_reused.json"))
    ui.instance.dual_schedule_file = agv_path
    solver, reused = _solve(ui)
    assert solver.solver is None
    _check_rsv(reused)
    assert reused["Dual_Schedule_File"] == agv_path and reused["0-Dual"] == "allgatherv"
    for dual, counts, needle in ((agv_path, [GB] * 4, "solved for other bytes: 2 transfer(s)"),
                                 (os.path.join(d, "allgather_MILP.json"), [GB] * 4,
                                  "not the copy of a demand file")):
        ui = _input(from_counts(counts, GPUS, "reduce"), Formulation.MILP, os.path.join(d, "x.json"))
        ui.instance.dual_schedule_file = dual
        try:
            _solve(ui)
        except ReductionError as e:
            assert needle in str(e), e
        else:
            raise AssertionError(f"{dual} was reused")
    print(f"[10] reduce_scatterv from the saved allgatherv, no solve: "
          f"{reused['4-Collective_Finish_Time']:.2f} s; other bytes and a uniform dual refused")


def test_custom(d):
    """What an MoE dispatch with one copy per host looks like: a block wanted by several GPUs, but
    not by all of them, next to plain pairs."""
    request = DemandRequest("host-dedup", "copy", (
        Transfer(0, (2, 3), 2 * GB), Transfer(0, (5,), GB), Transfer(5, (0, 2, 3), GB)))
    path = os.path.join(d, "custom.json")
    solver, info = _solve(_input(request, Formulation.MILP, path, num_epochs=16))
    want = _wanted(solver.demand.layout)
    assert _deliveries(solver) == want and len(want) == 2 * 2 + 1 + 3
    assert info["0-Collective"] == "host-dedup" and info["0-Participants"] == GPUS
    assert info["12-Demand"]["report"]["network_bytes"] == 4 * GB

    import sys
    here = os.path.join("teccl", "ncclize")
    if here not in sys.path:
        sys.path.insert(0, here)
    from teccl_ncclize import build_algorithm
    try:
        build_algorithm(info)
    except NotImplementedError as e:
        assert "no buffer layout" in str(e), e
    else:
        raise AssertionError("a demand of neither shape was lowered")
    print(f"[11] a custom demand (some GPUs want a block): all {len(want)} deliveries met in "
          f"{info['4-Collective_Finish_Time']:.2f} s; ncclize refuses it with the reason")


if __name__ == "__main__":
    test_format()
    test_names()
    test_root_rounding()
    test_instance()
    test_set_chunk_bytes()
    test_cut_bound()
    with tempfile.TemporaryDirectory() as tmp:
        test_uniform_as_file(tmp)
        agv = test_skewed_agv_milp(tmp)
        test_skewed_rsv(tmp, agv)
        test_custom(tmp)
    print("demand_test: all passed")
