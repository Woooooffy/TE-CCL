"""
Gurobi-free tests of reducing collectives by time reversal (teccl/reduction.py, teccl/solvers/demand.py).

  1. The demand helpers on every shape a solve meets: the fine collectives, a 2-participant
     ReduceScatter (a reduction with nothing to merge), a coarse MILP column set with one
     destination cell per column, and an LP volume tensor.
  2. The flip is an involution and mirrors every link window (Lemma 1 on records).
  3. Theorem 2 on a hand-built forest: the mirror sums every contribution once; a merge needs a
     reducing switch; a double delivery and a dead branch are rejected by check_forest, and the
     checker independently catches the double count if one is mirrored anyway.
  4. The left shift in the reduction's frame waits for EVERY partial it combines (the join).
  5. Committed AllGather schedules (flat MILP and hierarchical) mirror into correct reductions,
     before and after the shift, within the dual's own ledger; nothing moves later; the
     heterogeneous straggler's idle head goes away.
  6. Transposition: a symmetric topology is returned as itself; on NDv2 (asymmetric) a dual solved
     on G instead of G^T is caught by the checker's capacity rows.

Run from the repo root (in the teccl env):
    python -m teccl.tests.reduction_test
Set TECCL_REDUCTION_BIG=1 to also mirror the 58K-record rail fixture (~1 min).
"""
import json
import os
import re
import statistics
from collections import defaultdict

import numpy as np

from teccl.input_data import Collective, InstanceParams, TopologyParams
from teccl.reduction import (check_forest, check_reduce_schedule, contributors_of, flip, horizon,
                             reduction_joins, sends_of, serialize, shift_reduction, transposed)
from teccl.sends import Branch, Send, link_windows
from teccl.solvers.demand import (Demand, build_demand, build_demand_spec, dual, fan,
                                  has_multicast, has_reduction, resolve_demand, solved_frame)
from teccl.topologies.dsl_topology import DslTopology
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster
from teccl.topologies.ndv2 import NDv2

MINI_2G1N = "teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_1nic.topo"
KEY = re.compile(r"Demand at (\d+) for chunk (\d+) from (\d+) met by epoch")


def send(identity, sender, epoch, receivers, span=1, via=()):
    return Send(identity, sender, epoch, tuple(Branch(r, via, epoch + span) for r in receivers),
                span=span)


def wanted_from_paths(info):
    """The demands a schedule serves, from its "8-Chunk paths" keys (labels as written)."""
    w = defaultdict(set)
    for k in info["8-Chunk paths"]:
        t, c, s = map(int, KEY.match(k).groups())
        w[(s, c)].add(t)
    return {x: frozenset(v) for x, v in w.items()}


def peak_budget(sends):
    """Per link, the most the dual itself puts on it in one epoch: a ledger the dual meets
    exactly, so a shift that respects it respects any real one the dual met."""
    load = defaultdict(float)
    for s in sends:
        for link, w in link_windows(s).items():
            for t in w:
                load[(link, t)] += s.volume / s.span
    peak = defaultdict(float)
    for (link, _t), v in load.items():
        peak[link] = max(peak[link], v)
    return lambda link: peak[link]


# ----------------------------------------------------------------------------------------------

def test_demand_helpers():
    topo = DslTopology(TopologyParams(name="Mini2GPU1NIC", chunk_size=1, topo_file=MINI_2G1N))
    ag = build_demand_spec(Collective.ALLGATHER, topo, 2)
    rs = build_demand_spec(Collective.REDUCE_SCATTER, topo, 2)
    assert has_multicast(ag) and not has_reduction(ag)
    assert rs.combining and has_reduction(rs) and not has_multicast(rs)
    assert np.array_equal(rs.tensor, ag.tensor), "RS's tensor is AG's"
    assert has_multicast(dual(rs)) and not has_reduction(dual(rs)) and dual(dual(rs)).combining
    red = build_demand_spec(Collective.REDUCE, topo, 1, root=2)
    bc = build_demand_spec(Collective.BROADCAST, topo, 1, root=2)
    assert red.root == bc.root == 2 and np.array_equal(red.tensor, bc.tensor)
    assert has_reduction(red) and has_multicast(dual(red)) and has_multicast(bc)
    a2a = build_demand_spec(Collective.ALLTOALL, topo, 8)
    gather = build_demand_spec(Collective.GATHER, topo, 1, root=0)
    assert not has_multicast(a2a) and not has_reduction(a2a)
    assert not has_multicast(gather) and gather.root == 0
    assert np.array_equal(build_demand(Collective.REDUCE_SCATTER, topo, 2), ag.tensor)

    # Two participants: every shard has ONE contributor -- a reduction with nothing to merge.
    gpus = [d for d in range(len(topo.capacity)) if d not in topo.switch_indices]
    two = DslTopology(TopologyParams(name="Mini2GPU1NIC", chunk_size=1, topo_file=MINI_2G1N,
                                     passive_node_indices=tuple(gpus[2:])))
    rs2 = build_demand_spec(Collective.REDUCE_SCATTER, two, 1)
    assert int(fan(rs2).max()) == 1
    assert has_reduction(rs2) and not has_multicast(dual(rs2))

    # A coarse MILP level whose every column goes to one other cell (two cells): unicast-only.
    t = np.zeros((4, 4, 2), dtype=np.int32)
    t[0][1][0] = t[1][0][0] = t[0][1][1] = 1
    assert not has_multicast(Demand(t)) and has_multicast(Demand(t + (np.arange(4) == 2)[None, :, None]))
    # An LP volume tensor answers no per-identity question.
    assert not has_multicast(Demand(ag.tensor, volumes=True))
    assert not has_reduction(Demand(ag.tensor, combining=True, volumes=True))

    # resolve_demand: the frame flips a combining demand, and an explicit demand (what a solve
    # hands its formulations) is put in the same frame by solved_frame.
    inst = InstanceParams(collective=Collective.REDUCE_SCATTER, num_chunks=2)
    assert resolve_demand(inst, topo).combining
    inst.reduction_dual = True
    d = resolve_demand(inst, topo)
    assert not d.combining and np.array_equal(d.tensor, ag.tensor)
    assert not solved_frame(inst, Demand(t, combining=True)).combining
    assert solved_frame(inst, Demand(t)).tensor is t
    print("  [1] helpers on fine, 2-participant, unicast-only coarse and volume demands")


def test_flip():
    rng = np.random.default_rng(0)
    sends = []
    for n in range(40):
        e, span = int(rng.integers(0, 20)), int(rng.integers(1, 4))
        sends.append(send((n % 3, n), sender=n % 5, epoch=e, span=span,
                          receivers=sorted({10 + int(r) for r in rng.integers(0, 4, 2)}),
                          via=(99,)))
    F = horizon(sends)
    flipped = flip(sends, F)
    assert flip(flipped, F) == sends
    for s, f in zip(sends, flipped):
        for link, w in link_windows(s).items():
            assert link_windows(f)[link] == range(F - w.stop, F - w.start), (s, f)
    print("  [2] flip is an involution and mirrors every link window")


def test_theorem2_hand_built():
    # Dual (AllGather of owner 0's shard): 0 -> 9 -> {1, 2} is a switch copy; 1 -> 3; 2 -> 4.
    x = (0, 0)
    sends = [send(x, 0, 0, (1, 2), via=(9,)), send(x, 1, 1, (3,)), send(x, 2, 2, (4,))]
    wanted = {x: frozenset({1, 2, 3, 4})}
    assert check_forest(sends, wanted) == []
    F = horizon(sends)
    recs = serialize(sends, F, bytes_per_chunk=1.0, epoch_duration=1.0)
    by_recv = {r["receiver"]: r for r in recs}
    assert by_recv[0]["ready"] == 3 and [g["epoch"] for g in by_recv[0]["legs"]] == [2, 2]
    assert by_recv[2]["legs"][0] == {"from": 4, "via": [], "epoch": 0}
    assert check_reduce_schedule(recs, wanted, switches={9}, reducing={9}) == []
    assert any("merges" in p for p in check_reduce_schedule(recs, wanted, switches={9}))

    # A double delivery: 3 also sends x on to 2, which already has it.
    dup = sends + [send(x, 3, 2, (2,))]
    assert any("twice" in p for p in check_forest(dup, wanted))
    probs = check_reduce_schedule(serialize(dup, horizon(dup), 1.0, 1.0), wanted, {9}, {9})
    assert any("twice" in p for p in probs), probs
    # A dead branch: 4 forwards x to 5, which wants nothing.
    dead = sends + [send(x, 4, 3, (5,))]
    assert any("serves no demand" in p for p in check_forest(dead, wanted))
    # A missing contributor.
    assert any("never reaches 6" in p
               for p in check_forest(sends, {x: frozenset({1, 2, 3, 4, 6})}))
    print("  [3] Theorem 2: exact sum, merges only at reducing switches, double/dead/missing caught")


def test_shift_waits_for_every_partial():
    # Dual: 0 -> 3, then 3 -> 1 and (later) 3 -> 2. Reduction: 2 -> 3 at 0, 1 -> 3 at 1, 3 -> 0 at 2.
    x = (0, 0)
    sends = [send(x, 0, 0, (3,)), send(x, 3, 1, (1,)), send(x, 3, 2, (2,))]
    F = horizon(sends)
    flipped = flip(sends, F)
    assert reduction_joins(flipped) == [[1, 2], [], []]
    shifted, report = shift_reduction(sends, F, lambda link: 1.0)
    recs = serialize(shifted, F, 1.0, 1.0)
    by_recv = {(r["receiver"], r["legs"][0]["from"]): r for r in recs}
    leaf_land = max(by_recv[(3, 1)]["ready"], by_recv[(3, 2)]["ready"])
    assert by_recv[(0, 3)]["legs"][0]["epoch"] == leaf_land == 1, recs
    assert max(r["ready"] for r in recs) == 2 and report.applied and report.moved == 2
    assert check_reduce_schedule(recs, {x: frozenset({1, 2, 3})}, switches=()) == []
    print("  [4] the shifted reduction forwards only after every partial it combines has landed")


def _mirror_fixture(path, wanted=None, budget=None):
    info = json.load(open(path))
    sends = sends_of(info)
    wanted = wanted or wanted_from_paths(info)
    budget = budget or peak_budget(sends)
    assert check_forest(sends, wanted) == [], path
    F = horizon(sends)
    switches = {v for s in sends for b in s.fanout for v in b.via}
    out = {}
    for tag, recs_of in (("as mirrored", sends), ("shifted", shift_reduction(sends, F, budget)[0])):
        recs = serialize(recs_of, F, info["9-Chunk_Size"], info["1-Epoch_Duration"])
        probs = check_reduce_schedule(recs, wanted, switches, reducing=switches,
                                      budget=lambda link: budget((link[1], link[0])))
        assert probs == [], (path, tag, probs[:3])
        first = defaultdict(lambda: F)
        for r in recs:
            for g in r["legs"]:
                first[g["from"]] = min(first[g["from"]], g["epoch"])
        out[tag] = (recs, statistics.median(first.values()) / F)
    before, after = out["as mirrored"][0], out["shifted"][0]
    key = lambda r: (r["from"], r["chunk"], r["receiver"])
    start = {key(r): min(g["epoch"] for g in r["legs"]) for r in before}
    assert all(min(g["epoch"] for g in r["legs"]) <= start[key(r)] for r in after), path
    assert max(r["ready"] for r in after) <= max(r["ready"] for r in before)
    return info, out["as mirrored"][1], out["shifted"][1]


def test_fixtures():
    rows = []
    for name in ("mini_1gpu_1nic", "mini_2gpu_1nic", "mini_2gpu_2nic"):
        path = f"Schedules/{name}_allgather_milp.json"
        inp = json.load(open(f"teccl/examples/sample_inputs/{name}_allgather_milp.json"))
        topo = DslTopology(TopologyParams(**{k: v for k, v in inp["TopologyParams"].items()
                                             if not k.startswith("_")}))
        sched = json.load(open(path))
        wanted = contributors_of(build_demand(Collective.ALLGATHER, topo,
                                              inp["InstanceParams"].get("num_chunks", 1)))
        assert wanted == wanted_from_paths(sched), name
        delta = sched["1-Epoch_Duration"]
        # The MILP's own row; the topology is symmetric, so it is also the transposed one's.
        assert transposed(topo) is topo
        real = lambda link: topo.capacity[link[0]][link[1]] * delta
        _, h0, h1 = _mirror_fixture(path, wanted=wanted, budget=real)
        rows.append(f"{name} (flat, real capacity)")
    for name in ("mini_2gpu_2nic_hier_allgather_milp_holder_flat",
                 "mini_2gpu_2nic_hier_allgather_lp_flat",
                 "hetero_hier_allgather_milp_holder_flat",
                 "hetero_hier_allgather_milp_holder_2chunks_flat"):
        _, h0, h1 = _mirror_fixture(f"Schedules/{name}.json")
        rows.append(f"{name} (idle head {h0:.1%} -> {h1:.1%})")
        if name.startswith("hetero"):
            assert h0 > 0.5 and h1 < 0.1, (name, h0, h1)
    if os.environ.get("TECCL_REDUCTION_BIG"):
        name = "rail_optimized_256gpu_dual_plane_hierarchical_allgather_milp_b4_nows_mergedlat_flat"
        _, h0, h1 = _mirror_fixture(f"Schedules/{name}.json")
        rows.append(f"rail b4 mergedlat (idle head {h0:.1%} -> {h1:.1%})")
    print("  [5] committed AllGather schedules mirror into correct reductions, shifted or not:")
    for r in rows:
        print("        " + r)


def test_transposition():
    het = HeteroTaperedCluster(TopologyParams(name="HeteroTaperedCluster", chunk_size=1))
    assert transposed(het) is het
    nd = NDv2(TopologyParams(name="NDv2", chunk_size=1))
    cap = np.asarray(nd.capacity, dtype=float)
    t = transposed(nd)
    assert t is not nd and np.array_equal(np.asarray(t.capacity), cap.T)
    assert np.array_equal(np.asarray(nd.capacity), cap), "the original is not modified"
    # NDv2's asymmetry is one-way links through its switch w: GPU a reaches w but w cannot reach
    # a, and w reaches GPU b but b cannot reach w. So a -> w -> b exists and b -> w -> a does not.
    w = nd.switch_indices[0]
    a = next(v for v in range(len(cap)) if cap[v][w] > 0 and cap[w][v] == 0)
    b = next(v for v in range(len(cap)) if cap[w][v] > 0 and cap[v][w] == 0)
    g_budget = lambda link: nd.capacity[link[0]][link[1]]

    def mirrored(owner, contributor):
        x = (owner, 0)
        dual_send = Send(x, owner, 0, (Branch(contributor, (w,), 1),))
        recs = serialize([dual_send], 1, 1.0, 1.0)
        return check_reduce_schedule(recs, {x: frozenset({contributor})},
                                     switches=nd.switch_indices, budget=g_budget)

    # Reducing a's value into b streams over a -> w -> b. Its dual b -> w -> a is a path of G^T,
    # which is where the dual is solved, and the mirror fits G.
    assert t.capacity[b][w] > 0 and t.capacity[w][a] > 0
    assert mirrored(owner=b, contributor=a) == []
    # Solved on G instead, the dual of reducing b's value into a would take a -> w -> b, a path
    # of G; mirrored, it streams over b -> w -> a, which G does not have.
    assert nd.capacity[a][w] > 0 and nd.capacity[w][b] > 0
    assert any("carries" in p for p in mirrored(owner=a, contributor=b))
    print(f"  [6] symmetric topologies pass through; NDv2's naive mirror uses links G lacks "
          f"({b} -> {w} -> {a})")


if __name__ == "__main__":
    print("reduction (time reversal):")
    test_demand_helpers()
    test_flip()
    test_theorem2_hand_built()
    test_shift_waits_for_every_partial()
    test_fixtures()
    test_transposition()
    print("reduction tests OK")
