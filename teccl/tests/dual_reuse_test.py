"""
A reduction mirrored from a saved schedule of its dual (InstanceParams.dual_schedule_file,
teccl/reduction.py load_dual), through the driver. No Gurobi: building a model is an error here.

  1. A copy-free AllGather gives the ReduceScatter with no reducing switch, and one solved with
     copy ON that never used it does too, ending when the separately solved ReduceScatter does.
  2. An AllGather that copies at switches is refused by name unless exactly those switches reduce;
     with them it matches the solved in-network ReduceScatter. reduce_throughput is refused.
  3. Reduce(r) from a Broadcast(r); another root is refused.
  4. A schedule refined into Q sub-chunks mirrors with its labels; a chunk size that is no
     refinement is refused.
  5. The topology: one that differs by direction is refused; the fingerprint ignores the chunk
     size, sees a changed delay, and is only a warning when an older file lacks it.
  6. Misuse: the wrong collective, no "10-Sends", a non-reducing request, too few chunks, and an
     output path that would overwrite the dual.

Run from the repo root (in the teccl env):
    python -m teccl.tests.dual_reuse_test
"""
import contextlib
import copy
import io
import json
import logging
import os
import tempfile

import gurobipy as gp

from teccl.input_data import Collective, TopologyParams, UserInputParams
from teccl.reduction import TOPOLOGY_KEY, ReductionError, topology_fingerprint
from teccl.scheduler import TECCLSolver
from teccl.topologies.dsl_topology import DslTopology

SAMPLES = "teccl/examples/sample_inputs"
MINI = "mini_1gpu_1nic_allgather_milp"                    # flat, copies at switches
MINI_LP = "mini_2gpu_2nic_hier_allgather_lp"              # hierarchical, copy-free
SYCCL = "syccl_a100_16gpu_hierarchical_allgather_milp_holder_tierstop"   # copy on, never used


def sample(name):
    with open(f"{SAMPLES}/{name}.json") as f:
        return json.load(f)


def schedule(name):
    with open(sample(name)["InstanceParams"]["schedule_output_file"]) as f:
        return json.load(f)


def mirror(name, /, dual=None, collective=Collective.REDUCE_SCATTER, instance=None, **topology):
    """The reduction the driver writes from `dual` (a schedule dict; default: the sample's own
    committed output) on the sample's topology."""
    u = UserInputParams()
    for k, v in {**sample(name)["TopologyParams"], **topology}.items():
        setattr(u.topology, k, v)
    with tempfile.TemporaryDirectory() as d:
        u.instance.collective = collective
        u.instance.dual_schedule_file = os.path.join(d, "dual.json")
        u.instance.schedule_output_file = os.path.join(d, "out", "reduction.json")
        for k, v in (instance or {}).items():
            setattr(u.instance, k, v)
        with open(os.path.join(d, "dual.json"), "w") as f:
            json.dump(dual if dual is not None else schedule(name), f)
        with contextlib.redirect_stdout(io.StringIO()):
            TECCLSolver(u).solve()
        with open(u.instance.schedule_output_file) as f:
            return json.load(f)


def refused(text, *args, error=ReductionError, **kwargs):
    try:
        mirror(*args, **kwargs)
    except error as e:
        assert text in str(e), (text, str(e))
        return str(e)
    raise AssertionError(f"not refused: {text}")


def finish(info):
    return info["4-Collective_Finish_Time"]


def test_copy_free():
    for name in (MINI_LP, SYCCL):
        dual, rs = schedule(name), mirror(name)
        assert rs["0-Collective"] == "reduce_scatter" and rs["0-Dual"] == "allgather"
        assert rs["11-Reduces"] and "10-Sends" not in rs
        assert all(len(r["legs"]) == 1 for r in rs["11-Reduces"]), "no switch merges"
        assert finish(rs) <= finish(dual) * (1 + 1e-9)
        assert rs["Dual_Solver_Time"] == dual["Solver_Time"]
        assert rs["Dual_Schedule_File"].endswith("dual.json") and rs[TOPOLOGY_KEY]
    solved = schedule("syccl_a100_16gpu_hierarchical_reduce_scatter_milp_holder_tierstop")
    assert abs(finish(rs) - finish(solved)) < 1e-9
    print("  [1] copy-free and copy-unused AllGathers mirror; SyCCL-16 ends with the solved RS")


def test_copies():
    why = refused("would have to reduce", MINI)
    used = json.loads(why[why.index("["):why.index("]") + 1])
    rs = mirror(MINI, reducing_switch_indices=used)
    assert {len(r["legs"]) for r in rs["11-Reduces"]} != {1}
    assert abs(finish(rs) - finish(schedule("mini_1gpu_1nic_reduce_scatter_innetwork_milp"))) < 1e-9
    for drop in used:
        rest = [sw for sw in used if sw != drop]
        assert f"copies at switches [{drop}]" in refused("would have to reduce", MINI,
                                                         reducing_switch_indices=rest)
    refused("reduce_throughput", MINI, reducing_switch_indices=used, reduce_throughput=100.0)
    refused("fan-in", MINI, reducing_switch_indices=used, reduce_max_fanin=1)
    print(f"  [2] copies at {used} need exactly those switches to reduce; throughput refused")
    return used


def test_reduce(used):
    # One source's part of an AllGather is a Broadcast from it.
    dual = schedule(MINI)
    dual["10-Sends"] = [r for r in dual["10-Sends"] if r["from"] == 1]
    dual["0-Collective"], dual["0-Root"] = "broadcast", 1
    kw = dict(collective=Collective.REDUCE, reducing_switch_indices=used)
    out = mirror(MINI, dual, instance={"root": 1}, **kw)
    assert out["0-Root"] == 1 and out["0-Dual"] == "broadcast"
    assert list(out["6-Shard_Done"]) == ["GPU 1"]
    refused("its root is 1, not 0", MINI, dual, instance={"root": 0}, **kw)
    del dual["0-Root"]          # unlabelled: the demand itself still tells
    refused("never reaches", MINI, dual, instance={"root": 0}, **kw)
    print("  [3] Reduce(1) from Broadcast(1); another root refused, labelled or not")


def refine_schedule(info, q):
    """`info` with every chunk cut into q sub-chunks riding the same sends, labelled as the stitch
    labels them (c * q + j)."""
    out = copy.deepcopy(info)
    out["9-Chunk_Size"] = info["9-Chunk_Size"] / q
    out["10-Sends"] = [{**r, "chunk": r["chunk"] * q + j,
                        "rate": r["rate"] / q if r["rate"] is not None else None}
                       for r in info["10-Sends"] for j in range(q)]
    return out


def test_subdivision():
    for name in (MINI_LP, SYCCL):
        dual, whole = schedule(name), mirror(name)
        fine = mirror(name, refine_schedule(dual, 3))
        assert fine["9-Chunk_Size"] * 3 == dual["9-Chunk_Size"]
        assert len(fine["11-Reduces"]) == 3 * len(whole["11-Reduces"])
        assert finish(fine) <= finish(dual) * (1 + 1e-9)
    partial = refine_schedule(dual, 3)
    partial["10-Sends"] = [r for r in partial["10-Sends"] if r["chunk"] % 3 != 2]
    refused("never reaches", SYCCL, partial)
    refused("does not divide", SYCCL, {**dual, "9-Chunk_Size": 0.4})
    print("  [4] a schedule refined by Q = 3 mirrors; a lost sub-chunk and Q = 2.5 are refused")


def test_topology():
    # NDv2 has one-way links.
    u = {"topo_file": "", "name": "NDv2", "chassis": 1}
    refused("differ by direction", MINI, **u)

    params = {k: v for k, v in sample(MINI_LP)["TopologyParams"].items() if not k.startswith("_")}
    topo = DslTopology(TopologyParams(**params))
    mark = topology_fingerprint(topo)
    assert mark == topology_fingerprint(DslTopology(TopologyParams(**{**params, "chunk_size": 3})))
    slower = copy.deepcopy(topo)
    i, j = next((i, j) for i, row in enumerate(topo.capacity) for j, c in enumerate(row) if c > 0)
    slower.alpha[i][j] *= 2
    assert topology_fingerprint(slower) != mark

    dual = schedule(MINI_LP)
    records = []
    handler = logging.Handler()
    handler.emit = lambda r: records.append(r.getMessage())
    log = logging.getLogger()
    log.addHandler(handler)
    try:
        dual.pop(TOPOLOGY_KEY, None)
        mirror(MINI_LP, dual)
        assert any(TOPOLOGY_KEY in m for m in records), "an unstamped file is announced"
        records.clear()
        assert mirror(MINI_LP, {**dual, TOPOLOGY_KEY: mark})[TOPOLOGY_KEY] == mark
        assert not records
    finally:
        log.removeHandler(handler)
    refused("another topology", MINI_LP, {**dual, TOPOLOGY_KEY: topology_fingerprint(slower)})
    print("  [5] one-way links and another topology's fingerprint refused; no fingerprint warns")


def test_misuse():
    dual = schedule(MINI_LP)
    refused("the dual is 'allgather'", MINI_LP, {**dual, "0-Collective": "alltoall"})
    refused("10-Sends", MINI_LP, {k: v for k, v in dual.items() if k != "10-Sends"})
    refused("not a reduction", MINI_LP, collective=Collective.ALLGATHER, error=ValueError)
    refused("never reaches", MINI_LP, instance={"num_chunks": 2})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ag.json")
        with open(path, "w") as f:
            json.dump(dual, f)
        refused("overwrite its dual", MINI_LP, error=ValueError,
                instance={"dual_schedule_file": path, "schedule_output_file": path})
        with open(path) as f:
            assert json.load(f) == dual
    print("  [6] misuse is refused, and the dual is never overwritten")


if __name__ == "__main__":
    def no_model(*_a, **_k):
        raise AssertionError("a model was built: reusing a dual must not solve")
    gp.Model = no_model
    # The committed fixtures predate the fingerprint; [5] checks the warning itself.
    logging.getLogger().addHandler(logging.NullHandler())
    print("reductions from a saved dual:")
    test_copy_free()
    test_reduce(test_copies())
    test_subdivision()
    test_topology()
    test_misuse()
    print("dual reuse tests OK")
