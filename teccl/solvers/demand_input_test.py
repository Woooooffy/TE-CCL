"""Variable-size collective input (teccl/demand_input_design.md P3): generators, the root's
bytes -> chunks, and AllToAllV through the real formulations.

  [1] T3 generators against hand-computed matrices: nccl_spread at spread 0 / 0.5 / 1,
      rccl_rotated, moe_expected (uniform popularity = a uniform matrix; an explicit list on 4
      ranks x 8 experts; zipf with the hot experts spread and packed; a token's top-k experts are
      distinct, against every ordered draw enumerated; combine = the transpose)
  [2] the matrix-file format round-trips through the replay writer; bad files are refused
  [3] T7 root rounding: ceil pads exactly the hand count and never rounds a non-zero block to 0;
      exact names the blocks a unit does not divide; holder = the gcd; gcd_multiple; the diagonal
      never shapes the unit; max_identities is honoured
  [4] the demand block is validated where it is parsed
  [5] Topology.set_chunk_bytes rescales capacity and epochs, and is idempotent
  [6] the cut bound finds a shared NIC that no single GPU's ports reveal
  [7] T4: a uniform AllToAllV is ALLTOALL at the solver -- the same schedule from the LP and from
      the MILP, plus its 12-Demand section; the MILP builds no variable for a dead label
  [8] AllGatherV input (P6): counts / counts_file, the same root rounding as a matrix (one class
      per source), a zero contributor, the copy-aware cut bound, sources matched to collectives
  [9] a uniform AllGatherV is ALLGATHER at the solver, LP and MILP
  [10] a skewed AllGatherV (one heavy and one zero contributor) on the MILP: every chunk reaches
      every other rank, dead labels get no variable, the makespan is at or above the cut bound
  [11] a uniform ReduceScatterV is REDUCE_SCATTER (MILP, through the dual)
  [12] a skewed ReduceScatterV: the mirrored schedule passes the reduction checker, and its
      12-Demand is the reduction's (name, finish time, send and receive swapped)
  [13] the same ReduceScatterV from [10]'s saved AllGatherV (dual_schedule_file), no solve; a
      saved schedule for other bytes is refused

[7] and [9]-[12] solve tiny models with Gurobi (seconds to a minute). Run from the repo root:
    PYTHONPATH=. python -m teccl.solvers.demand_input_test
"""
import copy
import itertools
import json
import logging
import os
import tempfile

import numpy as np

from teccl.input_data import (Collective, EpochType, Formulation, ObjectiveType, TopologyParams,
                              UserInputParams)
from teccl.solvers.demand_input import (DemandInput, cut_bound, distinct_topk_probability,
                                        moe_expected, nccl_spread,
                                        read_counts_file, read_matrix_file, rccl_rotated, v_demand,
                                        write_replay)
from teccl.solvers.demand_layout import ALLGATHER, ALLTOALL
from teccl.solvers.quantize import ByteRequest, ChunkPolicy, quantize
from teccl.topologies.dsl_topology import DslTopology

logging.disable(logging.WARNING)

MINI = "teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_1nic.topo"


def _refused(f, *needles):
    try:
        f()
    except (ValueError, KeyError) as e:
        for needle in needles:
            assert needle in str(e), (needle, str(e))
        return
    raise AssertionError("accepted")


def test_generators():
    assert (nccl_spread(4, 4096, 4, 0.0) == 1024).all()
    half = nccl_spread(4, 4096, 4, 0.5)
    assert half[0].tolist() == [512, 848, 1184, 1536] and half[1].tolist() == [1536, 512, 848, 1184]
    full = nccl_spread(4, 4096, 4, 1.0)
    assert full[0].tolist() == [0, 672, 1360, 2048]
    assert (full % 16 == 0).all() and (full.sum(axis=1) <= 4096).all()

    rot = rccl_rotated(4, 64)                  # chunk 32, remainder 64 elements, 4-byte elements
    assert rot[0].tolist() == [256, 128, 256, 384] and rot[1].tolist() == [128, 256, 384, 256]
    assert (rot.sum(axis=1) == 64 * 4 * 4).all()

    uniform = moe_expected(4, 100, 10, 2, 8)
    assert np.allclose(uniform, 500.0)
    explicit = moe_expected(4, [100, 100, 100, 100], 10, 2, 8,
                            popularity=[4, 3, 2, 1, 0, 0, 0, 0])
    assert np.allclose(explicit[0], [1400, 600, 0, 0]) and np.allclose(explicit, explicit[0])
    spread = moe_expected(2, 25, 1, 1, 4, popularity={"zipf": 1.0})
    packed = moe_expected(2, 25, 1, 1, 4, popularity={"zipf": 1.0}, hot_order="packed")
    # p ∝ (12, 6, 4, 3)/25 by popularity rank; spread deals ranks 0, 2 to rank 0, packed 0, 1.
    assert np.allclose(spread[0], [16, 9]) and np.allclose(packed[0], [18, 7])
    tokens = moe_expected(2, [10, 30], 1, 1, 2)
    assert np.allclose(tokens, [[5, 5], [15, 15]])

    # Distinct picks: against the enumeration of every ordered draw of k different experts.
    for w, k in (([12, 6, 4, 3], 2), ([9, 1, 1, 1, 0.01], 3), ([1, 1, 1], 3), ([5, 0, 2, 1], 2)):
        exact = np.zeros(len(w))
        for draw in itertools.permutations([e for e in range(len(w)) if w[e]], k):
            prob, left = 1.0, float(sum(w))
            for e in draw:
                prob, left = prob * w[e] / left, left - w[e]
            exact[list(draw)] += prob
        assert np.allclose(distinct_topk_probability(w, k), exact, atol=1e-8)
    hot = moe_expected(1, 1, 1, 8, 64, placement=[0] * 64, popularity={"zipf": 1.2})
    picks = distinct_topk_probability(np.arange(1, 65) ** -1.2, 8)
    assert np.isclose(hot[0, 0], 8) and picks.max() < 1 and (np.diff(picks) < 0).all()
    pools = dict(tokens_per_rank=[0, 0, 10, 30], bytes_per_token=2, top_k=2, num_experts=4,
                 placement=[0, 0, 1, 1], popularity={"zipf": 1.0}, hot_order="packed")
    out = moe_expected(4, **pools)
    assert not out[:2].any() and not out[:, 2:].any() and np.allclose(out.sum(axis=1), [0, 0, 40, 120])
    assert (moe_expected(4, phase="combine", **pools) == out.T).all()

    for bad in (lambda: moe_expected(3, 1, 1, 1, 4),                      # 4 experts on 3 ranks
                lambda: moe_expected(2, 1, 1, 2, 4, popularity=[3, 1, 1, 0]),   # 1.2 picks of one
                lambda: moe_expected(2, 1, 1, 2, 4, popularity=[1, 0, 0, 0]),
                lambda: moe_expected(2, 1, 1, 1, 2, phase="gather"),
                lambda: moe_expected(2, 1, 1, 3, 2),                      # top_k > experts
                lambda: moe_expected(2, 1, 1, 1, 2, popularity=[1, 1], hot_order="spread"),
                lambda: nccl_spread(4, 4096, 3)):
        _refused(bad)
    print("[1] generators match the hand-computed matrices: nccl_spread x3, rccl_rotated, "
          "moe_expected x5, distinct top-k x4, combine")


def test_matrix_file():
    M = np.array([[0, 7, 9], [3, 0, 1], [2, 5, 0]])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.txt")
        write_replay(path, M)
        assert (read_matrix_file(path, 3) == M).all()
        assert (DemandInput.from_json({"source": "matrix_file", "matrix_file": path})
                .request_bytes(3, 1) == M).all()
        _refused(lambda: read_matrix_file(path, 4), "4 x 4")
        with open(path, "w") as f:
            f.write("1 2\n3\n")
        _refused(lambda: read_matrix_file(path, 2), "square")
        with open(path, "w") as f:
            f.write("1 2.5\n3 4\n")
        _refused(lambda: read_matrix_file(path, 2), "integer")
    print("[2] matrix file: round-trips through the replay writer; ragged, fractional and "
          "wrong-size files refused")


def _q(M, unit, rounding="ceil", max_identities=65536):
    M = np.asarray(M)
    req = ByteRequest(ALLTOALL, tuple(range(len(M))), M, len(M), max_identities)
    return quantize(req, ChunkPolicy(unit, rounding))


def test_root_rounding():
    M = [[0, 10, 25], [7, 0, 0], [30, 5, 0]]
    q = _q(M, {"bytes": 10})
    units = q.demand.request
    assert q.unit == 10 and units.layout.counts == ((0, 1, 3), (1, 0, 0), (3, 1, 0))
    assert units.padding_bytes() == 0 + 5 + 3 + 0 + 5
    assert q.demand.tensor.sum() == 1 + 3 + 1 + 3 + 1
    tiny = _q([[0, 1], [10 ** 9, 0]], {"bytes": 10 ** 6})
    assert tiny.demand.request.layout.counts == ((0, 1), (1000, 0))     # 1 byte is still a chunk
    _refused(lambda: _q(M, {"bytes": 10}, "exact"), "does not divide 3 block", "(0, 2, 25)")
    assert _q(M, "holder", "exact").unit == 1
    even = [[3, 10, 20], [30, 0, 10], [20, 40, 0]]                       # diagonal 3: a local copy
    assert _q(even, "holder", "exact").unit == 10
    g2 = _q(even, {"gcd_multiple": 2})
    assert g2.unit == 20 and g2.demand.request.layout.counts == ((1, 1, 1), (2, 0, 1), (1, 2, 0))
    assert g2.demand.request.padding_bytes() == 10 + 10 + 10
    _refused(lambda: _q(even, {"gcd_multiple": 2}, "exact"), "does not divide")
    _refused(lambda: _q(M, {"bytes": 1}, max_identities=50), "max_identities 50")
    _refused(lambda: _q(M, "fine"), "does not apply")
    _refused(lambda: _q([[5, 0], [0, 5]], "holder"), "no traffic between different ranks")
    print("[3] root rounding: ceil pads the hand count, exact names offenders, holder / "
          "gcd_multiple units, diagonal ignored, max_identities honoured")


def test_validation():
    ok = {"source": "matrix", "matrix": [[0, 1], [1, 0]]}
    assert DemandInput.from_json(ok).source == "matrix"
    bad = [
        ({"matrix": [[0]]}, "'source'"),
        ({"source": "spread"}, "unknown demand source"),
        ({"source": "nccl_spread"}, "needs ['size_bytes']"),
        (dict(ok, sizes=1), "unknown field(s) ['sizes']"),
        (dict(ok, unit="GB"), "'bytes' or 'chunks'"),
        ({"source": "nccl_spread", "size_bytes": 64, "unit": "chunks"}, "is for given sizes"),
        (dict(ok, scale=0), "positive number"),
        (dict(ok, chunk={"unit": {"bytes": 0}}), "chunk unit"),
        (dict(ok, chunk={"unit": "holder", "rounding": "floor"}), "rounding"),
        (dict(ok, chunk={"unit": "holder", "size": 1}), "unknown chunk policy field"),
    ]
    for d, needle in bad:
        _refused(lambda: DemandInput.from_json(d), needle)
    scaled = DemandInput.from_json(dict(ok, scale=2.5, unit="chunks")).request_bytes(2, 4)
    assert scaled.tolist() == [[0, 10], [10, 0]]
    print(f"[4] demand block: {len(bad)} invalid blocks refused; unit 'chunks' and scale applied")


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
    gpus = [0, 2, 3, 5]                     # srv1 holds 2 and 3, behind one 12.5 GB/s NIC
    B = np.full((4, 4), 10 ** 9)
    lb = cut_bound(B, gpus, topo)
    assert abs(lb["bound_s"] - 0.32) < 1e-12, lb
    assert {2, 3} <= set(lb["cut"]), lb
    print(f"[6] cut bound: {lb['bound_s']:.2f} s at {lb['cut']} (srv1's shared NIC); "
          f"searched {lb['cuts_searched']}")


def _input(collective, formulation, out, demand=None, num_epochs=12):
    ui = UserInputParams()
    ui.topology = TopologyParams(topo_file=MINI, name="Mini2GPU1NIC", chassis=1, chunk_size=1,
                                 passive_node_indices=[1, 4, 6, 7])
    ui.gurobi.time_limit = 30
    ui.gurobi.log_file = ""
    ui.gurobi.log_to_console = 0
    i = ui.instance
    i.collective, i.formulation = collective, formulation
    i.switch_copy, i.num_chunks = False, 1
    i.epoch_type, i.epoch_duration, i.epoch_multiplier, i.num_epochs = (
        EpochType.USER_INPUT, 0.08, 1, num_epochs)
    i.alpha_threshold, i.switch_pipeline, i.symmetry = 0.1, True, True
    i.objective_type, i.hierarchical = ObjectiveType.LEXICOGRAPHIC, False
    i.schedule_output_file = out
    if collective == Collective.ALLTOALLV:
        i.demand = demand or {"source": "matrix", "matrix": [[10 ** 9] * 4 for _ in range(4)]}
    elif collective in (Collective.ALLGATHERV, Collective.REDUCE_SCATTERV):
        i.demand = demand or {"source": "counts", "counts": [10 ** 9] * 4}
    return ui


def test_uniform_a2av_is_alltoall():
    from teccl.scheduler import TECCLSolver

    with tempfile.TemporaryDirectory() as d:
        for formulation in (Formulation.LP, Formulation.MILP):
            out = {}
            for collective in (Collective.ALLTOALL, Collective.ALLTOALLV):
                path = os.path.join(d, f"{collective.name}_{formulation.name}.json")
                solver = TECCLSolver(_input(collective, formulation, path))
                solver.solve()
                with open(path) as f:
                    out[collective] = json.load(f)
                if formulation == Formulation.MILP:
                    f = solver.best_solver
                    dead = [(s, c) for s in f.sources for c in f.chunks
                            if not f.demand[s][:, c].any()]
                    assert dead, "uniform AllToAll has its diagonal labels"
                    assert all(not f.flow[s][i][j][c] for s, c in dead for i in f.flow[s]
                               for j in f.flow[s][i]), "a dead label got a flow variable"
            a, b = out[Collective.ALLTOALL], out[Collective.ALLTOALLV]
            assert set(b) - set(a) == {"12-Demand"}, set(b) ^ set(a)
            for k in a:
                if k not in ("Solver_Time", "0-Collective", "5-Algo_Bandwidth"):
                    assert a[k] == b[k], (formulation, k)
            rep = b["12-Demand"]["report"]
            assert b["0-Collective"] == "alltoallv" and rep["padding_bytes"] == 0
            assert abs(rep["lower_bound_s"] - 0.32) < 1e-12
            assert abs(b["5-Algo_Bandwidth"] - 4e9 / b["4-Collective_Finish_Time"] / 1e9) < 1e-9
            assert os.path.exists(path.replace(".json", "_a2av_matrix.txt"))
            print(f"[7] {formulation.name}: uniform AllToAllV gives ALLTOALL's schedule "
                  f"({a['4-Collective_Finish_Time']:.2f} s, bound {rep['lower_bound_s']:.2f} s) "
                  f"plus 12-Demand and the replay matrix")


def _qv(v, unit, rounding="ceil"):
    req = ByteRequest(ALLGATHER, tuple(range(len(v))), np.asarray(v), len(v))
    return quantize(req, ChunkPolicy(unit, rounding))


def test_allgatherv_input():
    q = _qv([25, 10, 0, 7], {"bytes": 10})
    units = q.demand.request
    assert units.layout.counts == (3, 1, 0, 1)
    assert units.padding_bytes() == 5 + 0 + 0 + 3                   # once per chunk, not per receiver
    assert (q.demand.tensor.sum(axis=2) == np.array(
        [[0, 3, 3, 3], [1, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 0]])).all()
    _refused(lambda: _qv([25, 10, 0, 7], {"bytes": 10}, "exact"), "does not divide 2 block",
             "(source, bytes)", "(0, 25)")
    assert _qv([20, 30, 0, 10], "holder", "exact").unit == 10        # a zero block shapes nothing
    g2 = _qv([20, 30, 0, 10], {"gcd_multiple": 2})
    assert g2.unit == 20 and g2.demand.request.layout.counts == (1, 2, 0, 1)
    _refused(lambda: quantize(ByteRequest(ALLGATHER, (0, 1), np.array([10, 10]), 2, 15),
                              ChunkPolicy({"bytes": 1}, "ceil")), "max_identities 15")
    _refused(lambda: _qv([5], "holder"), "no traffic between different ranks")
    _refused(lambda: quantize(ByteRequest(ALLGATHER, (0, 1), np.ones((2, 2)), 2),
                              ChunkPolicy("holder")), "needs shape (2,)")

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "counts.txt")
        write_replay(path, [3, 0, 12])
        assert open(path).read() == "3\n0\n12\n"
        assert read_counts_file(path, 3).tolist() == [3, 0, 12]
        _refused(lambda: read_counts_file(path, 4), "must hold 4 numbers")
        inp = DemandInput.from_json({"source": "counts_file", "counts_file": path, "scale": 2})
        assert inp.kind == ALLGATHER and inp.request_bytes(3, 1).tolist() == [6, 0, 24]
    chunks = DemandInput.from_json({"source": "counts", "counts": [1, 2], "unit": "chunks"})
    assert chunks.request_bytes(2, 4).tolist() == [4, 8]
    _refused(lambda: DemandInput.from_json({"source": "counts", "counts": [1, -2]})
             .request_bytes(2, 1), "non-negative")

    for collective, demand, needle in [
            (Collective.ALLGATHERV, {"source": "matrix", "matrix": [[0, 1], [1, 0]]},
             "use one of ['counts', 'counts_file']"),
            (Collective.ALLTOALLV, {"source": "counts", "counts": [1, 1, 1, 1]},
             "describes a allgather request")]:
        ui = _input(collective, Formulation.MILP, "unused.json", demand)
        _refused(lambda: v_demand(ui.instance, _mini()), needle)

    topo = _mini()
    gpus = [0, 2, 3, 5]                      # 0, 2, 3 share one pod; its uplinks carry 12.5 GB/s
    lb = cut_bound(np.full(4, 10 ** 9), gpus, topo, ALLGATHER)
    assert abs(lb["bound_s"] - 0.24) < 1e-12 and {0, 2, 3} <= set(lb["cut"]), lb
    print(f"[8] AllGatherV input: counts / counts_file, ceil and exact on one class per source, "
          f"zero contributor; cut bound {lb['bound_s']:.2f} s (3 blocks leave the pod once)")


def test_uniform_agv_is_allgather():
    from teccl.scheduler import TECCLSolver

    with tempfile.TemporaryDirectory() as d:
        for formulation in (Formulation.LP, Formulation.MILP):
            out = {}
            for collective in (Collective.ALLGATHER, Collective.ALLGATHERV):
                path = os.path.join(d, f"{collective.name}_{formulation.name}.json")
                TECCLSolver(_input(collective, formulation, path)).solve()
                with open(path) as f:
                    out[collective] = json.load(f)
            a, b = out[Collective.ALLGATHER], out[Collective.ALLGATHERV]
            assert set(b) - set(a) == {"12-Demand"}, set(b) ^ set(a)
            for k in a:
                if k not in ("Solver_Time", "0-Collective", "5-Algo_Bandwidth"):
                    assert a[k] == b[k], (formulation, k)
            rep = b["12-Demand"]["report"]
            assert b["0-Collective"] == "allgatherv" and rep["padding_bytes"] == 0
            assert rep["network_chunks"] == 4 and rep["delivered_chunks"] == 12
            assert abs(b["5-Algo_Bandwidth"] - 4e9 / b["4-Collective_Finish_Time"] / 1e9) < 1e-9
            assert os.path.exists(path.replace(".json", "_agv_counts.txt"))
            print(f"[9] {formulation.name}: uniform AllGatherV gives ALLGATHER's schedule "
                  f"({a['4-Collective_Finish_Time']:.2f} s, bound {rep['lower_bound_s']:.2f} s)")


SKEWED = [3 * 10 ** 9, 10 ** 9, 0, 10 ** 9]             # ranks 0, 2, 3, 5; rank 3 has no block


def test_skewed_agv_milp(d):
    """Returns the AllGatherV schedule's path, for [13]."""
    from teccl.scheduler import TECCLSolver

    counts = SKEWED
    path = os.path.join(d, "agv.json")
    solver = TECCLSolver(_input(Collective.ALLGATHERV, Formulation.MILP, path,
                                {"source": "counts", "counts": counts}, num_epochs=16))
    solver.solve()
    with open(path) as f:
        info = json.load(f)
    f = solver.best_solver
    dead = [(s, c) for s in f.sources for c in f.chunks if not f.demand[s][:, c].any()]
    assert 3 not in f.sources                     # it contributes nothing, so is no source
    assert sorted(dead) == [(2, 1), (2, 2), (5, 1), (5, 2)], dead   # 1 of rank 0's 3 labels
    assert all(not f.flow[s][i][j][c] for s, c in dead for i in f.flow[s]
               for j in f.flow[s][i]), "a dead label got a flow variable"
    layout = solver.demand.layout
    got = {(s, c, t) for s in f.sources for c in f.chunks for t in f.nodes
           if f.demand[s][t][c] and f.total_demand_sat[s][t][c][f.num_epochs - 1].X > 0.5}
    want = {(s, c, t) for s in layout.ranks for c in range(layout.num_labels(s))
            for t in layout.destinations(s, c)}
    assert got == want and len(want) == 5 * 3, (got ^ want)
    rep = info["12-Demand"]["report"]
    assert rep["network_bytes"] == 5 * 10 ** 9 and rep["max_recv_bytes"]["ranks"] == [3]
    assert abs(rep["lower_bound_s"] - 0.32) < 1e-12        # blocks of 0 and 2 leave their pod
    assert info["4-Collective_Finish_Time"] >= rep["lower_bound_s"] - 1e-9
    assert open(path.replace(".json", "_agv_counts.txt")).read().split() == list(map(str, counts))
    print(f"[10] skewed AllGatherV (MILP): all {len(want)} deliveries met, {len(dead)} dead "
          f"labels unbuilt, {info['4-Collective_Finish_Time']:.2f} s vs bound "
          f"{rep['lower_bound_s']:.2f} s")
    return path


def test_uniform_rsv_is_reduce_scatter():
    from teccl.scheduler import TECCLSolver

    with tempfile.TemporaryDirectory() as d:
        out = {}
        for collective in (Collective.REDUCE_SCATTER, Collective.REDUCE_SCATTERV):
            path = os.path.join(d, f"{collective.name}.json")
            TECCLSolver(_input(collective, Formulation.MILP, path)).solve()
            with open(path) as f:
                out[collective] = json.load(f)
        a, b = out[Collective.REDUCE_SCATTER], out[Collective.REDUCE_SCATTERV]
        assert set(b) - set(a) == {"12-Demand"}, set(b) ^ set(a)
        for k in a:
            if k not in ("Solver_Time", "0-Collective", "0-Dual", "5-Algo_Bandwidth"):
                assert a[k] == b[k], k
        assert (b["0-Collective"], b["0-Dual"]) == ("reduce_scatterv", "allgatherv")
        rep = b["12-Demand"]["report"]
        assert b["12-Demand"]["collective"] == "reduce_scatterv"
        assert rep["makespan_s"] == b["4-Collective_Finish_Time"]
        print(f"[11] uniform ReduceScatterV gives REDUCE_SCATTER's schedule "
              f"({a['4-Collective_Finish_Time']:.2f} s, {len(a['11-Reduces'])} reduce records)")


def _check_rsv(info, what):
    sec = info["12-Demand"]
    rep = sec["report"]
    assert info["0-Collective"] == "reduce_scatterv" and sec["collective"] == "reduce_scatterv"
    assert rep["makespan_s"] == info["4-Collective_Finish_Time"], what
    assert abs(info["5-Algo_Bandwidth"] - 5e9 / info["4-Collective_Finish_Time"] / 1e9) < 1e-9
    assert rep["max_send_bytes"] == {"bytes": 5 * 10 ** 9, "ranks": [3]}, rep["max_send_bytes"]
    assert rep["max_recv_bytes"] == {"bytes": 3 * 10 ** 9, "ranks": [0]}, rep["max_recv_bytes"]
    assert abs(rep["lower_bound_s"] - 0.32) < 1e-12
    assert info["4-Collective_Finish_Time"] >= rep["lower_bound_s"] - 1e-9


def test_skewed_rsv(d, agv_path):
    from teccl.reduction import ReductionError
    from teccl.scheduler import TECCLSolver

    demand = {"source": "counts", "counts": SKEWED}
    path = os.path.join(d, "rsv.json")
    TECCLSolver(_input(Collective.REDUCE_SCATTERV, Formulation.MILP, path, demand,
                       num_epochs=16)).solve()
    with open(path) as f:
        solved = json.load(f)
    _check_rsv(solved, "solved")
    assert open(path.replace(".json", "_rsv_counts.txt")).read().split() == list(map(str, SKEWED))
    print(f"[12] skewed ReduceScatterV: {len(solved['11-Reduces'])} reduce records pass the "
          f"checker, {solved['4-Collective_Finish_Time']:.2f} s vs bound "
          f"{solved['12-Demand']['report']['lower_bound_s']:.2f} s")

    path = os.path.join(d, "rsv_reused.json")
    ui = _input(Collective.REDUCE_SCATTERV, Formulation.MILP, path, demand)
    ui.instance.dual_schedule_file = agv_path
    solver = TECCLSolver(ui)
    assert solver.solver is None
    solver.solve()
    with open(path) as f:
        reused = json.load(f)
    _check_rsv(reused, "reused")
    assert reused["Dual_Schedule_File"] == agv_path
    assert os.path.exists(path.replace(".json", "_rsv_counts.txt"))
    other = dict(demand, counts=[10 ** 9] * 4)
    ui = _input(Collective.REDUCE_SCATTERV, Formulation.MILP, os.path.join(d, "x.json"), other)
    ui.instance.dual_schedule_file = agv_path
    try:
        TECCLSolver(ui).solve()
    except ReductionError as e:
        assert "solved for requested bytes" in str(e), e
    else:
        raise AssertionError("a saved AllGatherV for other bytes was reused")
    print(f"[13] ReduceScatterV from the saved AllGatherV, no solve: "
          f"{reused['4-Collective_Finish_Time']:.2f} s; other bytes refused")


if __name__ == "__main__":
    test_generators()
    test_matrix_file()
    test_root_rounding()
    test_validation()
    test_set_chunk_bytes()
    test_cut_bound()
    test_uniform_a2av_is_alltoall()
    test_allgatherv_input()
    test_uniform_agv_is_allgather()
    with tempfile.TemporaryDirectory() as tmp:
        agv = test_skewed_agv_milp(tmp)
        test_uniform_rsv_is_reduce_scatter()
        test_skewed_rsv(tmp, agv)
    print("demand_input_test: all passed")
