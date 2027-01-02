"""
The MILP's loop rule (teccl/solvers/switch_levels.py): a cut-through switch sends up only what came
from below, so copying switches cannot feed each other in a circle.

  [1] the levels, and where the rule may be used: the repo's fabrics, peer switches in a row and in
      a ring keep every max-flow; a fabric that needs a same-epoch down-then-up path does not
  [2] the model: no ordering rows under the rule on a layered fabric, rows on the sideways links
      only between peer switches, on every switch link in the fallback
  [3] no phantom: with every node's sends fixed to 0, no chunk can arrive anywhere -- and without
      rule or ordering rows one can, so the check bites
  [4] the rule costs no optimum: same finish epoch and same least switch_chain as with ordering rows
      on every link, and the schedule traces under milp_trace_test's independent validator

Needs the full Gurobi license for the larger models of [4], which are SKIPPED without it
(`source ~/gurobi.sh` first). Run from the repo root (in the teccl env):
    python -m teccl.solvers.tests.switch_levels_test
"""
import contextlib
import io
import os
import re
import tempfile

import gurobipy as gp
from gurobipy import GRB

from teccl.gurobi_env import get_gurobi_env
from teccl.input_data import TopologyParams
from teccl.solvers import lexicographic
from teccl.solvers.tests.lexicographic_test import _dsl, _instances, _solve, _tiers, _ui
from teccl.solvers.milp_formulation import MILPFormulation
from teccl.solvers.switch_levels import keeps_max_flow, switch_levels
from teccl.topologies.dsl_topology import DslTopology


def _fabric(name, hosts, links):
    """A topology of one-GPU hosts on switches: hosts[i] = the switch GPU i hangs off, links = the
    switch pairs. Every link has the same bandwidth."""
    switches = sorted(set(hosts) | {v for link in links for v in link})
    cable = "bandwidth=400[Gbps] latency=0[ns];"
    text = ["module main() {", "    rdma L2AckInterval=0 L2ChunkSize=4000 Mtu=4096 CcMode=12;"]
    text += [f"    node sw{v} type=switch;" for v in switches]
    text += [f"    node gpu{i} type=gpu; link gpu{i} sw{v} {cable}" for i, v in enumerate(hosts)]
    text += [f"    link sw{a} sw{b} {cable}" for a, b in links]
    path = os.path.join(tempfile.mkdtemp(), f"{name}.topo")
    with open(path, "w") as out:
        out.write("\n".join(text + ["}"]))
    return DslTopology(TopologyParams(name=name, chunk_size=1, topo_file=path))


def _row():
    """Three peer switches in a row: the ends reach each other over two sideways links."""
    return _fabric("peer_row", [0, 1, 2], [(0, 1), (1, 2)])


def _ring():
    return _fabric("peer_ring", [0, 1, 2, 3], [(0, 1), (1, 2), (2, 3), (3, 0)])


def _leaf_spine():
    return _fabric("leaf_spine", [0, 0, 1, 1], [(0, 2), (0, 3), (1, 2), (1, 3)])


def _split_spine():
    """Leaf 0 sees only spine 3 and leaf 1 only spine 4: they meet through leaf 2, down then up."""
    return _fabric("split_spine", [0, 1, 2], [(0, 3), (1, 4), (2, 3), (2, 4)])


def _levels(topology):
    level = switch_levels(topology.capacity, topology.switch_indices)
    return level, keeps_max_flow(topology.capacity, topology.switch_indices, level)


def _ordered_everywhere(build, **ui):
    original = MILPFormulation._switch_level
    MILPFormulation._switch_level = lambda self: None
    try:
        return _solve(build, **ui)
    finally:
        MILPFormulation._switch_level = original


def _model(topology, num_epochs=3, rows=True, rule=True):
    """The model without an objective. rule False: ordering rows on every link; rows False: none."""
    f = MILPFormulation(_ui(num_epochs=num_epochs), topology)
    if not rule:
        f.switch_level = None
    f.model = gp.Model("loop_rule", env=get_gurobi_env())
    f.initialize_variables()
    f.destination_constraints()
    f.node_constraints()
    f.capacity_constraints()
    if rows:
        f.switch_acyclicity_constraints()
    f.model.update()
    return f


def test_levels():
    examples = ("rail_optimized_256gpu", "rail_optimized_256gpu_dual_plane", "mini_1gpu_1nic",
                "mini_2gpu_1nic", "mini_2gpu_2nic")
    depths = {}
    for name in examples:
        level, keeps = _levels(_dsl(name))
        assert keeps, f"{name}: the rule costs it max-flow"
        depths[name] = max(level.values())
    from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster
    assert _levels(HeteroTaperedCluster(TopologyParams(name="Hetero", chunk_size=1)))[1]

    for build, want, top in ((_leaf_spine, True, 2), (_row, True, 1), (_ring, True, 1),
                             (_split_spine, False, 2)):
        level, keeps = _levels(build())
        assert (keeps, max(level.values())) == (want, top), (build.__name__, level, keeps)
    print(f"  [1] switch levels {depths}; a row and a ring of peers keep every max-flow, a split "
          f"spine falls back")


def test_model_structure():
    def ordered(f):
        names = (re.match(r"switch_acyc_s_\d+_a_(\d+)_b_(\d+)_", c.ConstrName)
                 for c in f.model.getConstrs())
        return {(int(m[1]), int(m[2])) for m in names if m}

    for build, want in ((_leaf_spine, "none"), (_row, "all"), (_ring, "all"),
                        (_split_spine, "all")):
        f = _model(build())
        links = set(f._switch_links())
        assert ordered(f) == (links if want == "all" else set()), (build.__name__, ordered(f))
        assert (f.switch_level is None) == (build is _split_spine), build.__name__
    # two pairs of peer leaves under one spine: only the peer links are ordered
    f = _model(_fabric("peer_leaves", [0, 1], [(0, 1), (0, 2), (1, 2)]))
    level = f.switch_level
    assert level is not None and len(f._switch_links()) == 6
    assert ordered(f) == {(a, b) for a, b in f._switch_links() if level[a] == level[b]}
    assert len(ordered(f)) == 2, ordered(f)
    print("  [2] ordering rows: none on leaf-spine, the peer link only on peered leaves, every "
          "switch link on a split spine")


def test_no_phantom():
    """What can arrive when nothing is sent?"""
    def phantom(f):
        for (s, i, j, c, k) in ((s, i, j, c, k) for s in f.sources for i in f.nodes
                                for j in f.nodes for c in f.chunks for k in f.epochs):
            var = f.flow[s][i][j][c][k]
            if i not in f.topology.switch_indices and isinstance(var, gp.Var):
                var.UB = 0
        f.model.Params.OutputFlag = 0
        f.model.optimize()
        assert f.model.Status in (GRB.OPTIMAL, GRB.INFEASIBLE), f.model.Status
        return f.model.Status == GRB.OPTIMAL

    for build in (_leaf_spine, _row, _ring, _split_spine,
                  lambda: _fabric("peer_leaves", [0, 1], [(0, 1), (0, 2), (1, 2)])):
        topology = build()
        assert not phantom(_model(topology)), f"{topology.name}: a chunk arrived from nowhere"
        assert phantom(_model(topology, rows=False, rule=False)), \
            f"{topology.name}: no phantom without any rule, so the check shows nothing"
    print("  [3] nothing arrives when nothing is sent; with neither rule nor rows it does")


def test_same_optimum():
    from teccl.solvers.tests.milp_trace_test import validate_paths, validate_sends

    cases = list(_instances()) + [(b.__name__.strip("_"), b, {}) for b in
                                  (_leaf_spine, _row, _ring)]
    gap = lexicographic.LAST_TIER_MIP_GAP
    ran = 0
    lexicographic.LAST_TIER_MIP_GAP = 0.0
    try:
        for name, build, ui in cases:
            try:
                ruled = _solve(build, **ui)
                ordered = _ordered_everywhere(build, **ui)
            except Exception as e:
                if "size-limited license" in str(e):
                    print(f"  SKIPPED {name}: model too large for this Gurobi license")
                    continue
                raise
            ends = [f.find_demand_satisfied_k() for f in (ruled, ordered)]
            chains = [_tiers(f)["switch_chain"] for f in (ruled, ordered)]
            assert ends[0] == ends[1] and abs(chains[0] - chains[1]) < 0.5, (name, ends, chains)

            ruled.get_schedule()
            raw, met, _buf, _k = ruled.get_flows_buffer_demand()
            assert ruled.untraced_demands == [], (name, ruled.untraced_demands)
            problems = validate_paths(ruled, raw, met) + validate_sends(ruled, met)
            assert not problems, f"{name}: {problems[:5]}"
            print(f"  [4] {name}: finishes in epoch {ends[0]}, least switch_chain {chains[0]:g}, as "
                  f"with every link ordered; schedule traces ({ruled.loop_rule()})")
            ran += 1
    finally:
        lexicographic.LAST_TIER_MIP_GAP = gap
    assert ran, "every model was skipped"


if __name__ == "__main__":
    print("switch loop rule:")
    test_levels()
    test_model_structure()
    test_no_phantom()
    test_same_optimum()
    print("switch level tests OK")
