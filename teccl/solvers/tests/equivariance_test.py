"""
The equivariant makespan solve (teccl/solvers/equivariance.py, the ladder in
teccl/solvers/lexicographic.py), on shrunk copies of pod_tapered_256gpu.topo (pods x racks x hosts,
8 GPUs per host, the 8:1 aggregation taper kept), hierarchical MILP AllGather b4 at the ingress
bound:

  [1] the group search finds a group REGULAR on the hosts with no link fixed (4x2x2: order 16), and
      the first rung, solved on the quotient (quotient.py), reaches the floor; the lifted schedule
      is a schedule of the UNRESTRICTED model (integers fixed, still feasible), which never got a
      tie row. Same without switch copies.
  [2] the stabilizer rule: rotating the racks alone fixes every aggregation cable (1 bundle per
      epoch) with an element of order 2, so _admissible rejects it.
  [3] the ladder: a rung that is infeasible (the untwisted rack rotation forced on as the only
      group) gives way to the unrestricted model, which still finishes at the floor, and no
      equivariance row is left in the model.
  [4] an epoch probe (num_epochs -1, the scheduler's horizon search) with that infeasible group
      forced finds the same horizon as with no group at all: a restricted INFEASIBLE never reaches
      the scheduler.
  [5] the traffic tier goes on solving the certified rung's quotient (never the unrestricted
      model), and the lifted final schedule is a schedule of the unrestricted model.
  [6] a topology without node paths (a hand-written class) gets no group.
  [7] with no quotient (forced) the rung and the traffic tier restrict the original by tie rows,
      kept through the traffic tier, and reach the same values (within the last tier's MIP gap)
      as the quotient.
  [8] a rung out of time with no schedule (forced) keeps searching instead of giving way.
  [9] the copying-switch tie-break: rail_optimized_256gpu_dual_plane without its spine tier, b4.
      (srv+1) and (leafA+1, leafB+1, srv+1) are both regular and fix no link; with switch copies
      the group that also moves the leaves is kept (each leaf fixed by a subgroup of order 8, not
      32), without copies (srv+1) as before. Only the group search runs: no model is optimized.

Each model solves in seconds. Run from the repo root (in the teccl env, `source ~/gurobi.sh` first):
    python -m teccl.solvers.tests.equivariance_test
"""
import contextlib
import io
import json
import logging
import os
import re
import tempfile

import gurobipy as gp
from gurobipy import GRB

from teccl.input_data import (Collective, EpochType, Formulation, ObjectiveType, SolutionMethod,
                              UserInputParams)
from teccl.solvers import equivariance, lexicographic

logging.disable(logging.WARNING)
POD_TOPO = "teccl/topologies/pod_tapered_256gpu.topo"
POD_INPUT = "teccl/examples/sample_inputs/pod_tapered_256gpu_hierarchical_allgather_milp_b4.json"
TMP = tempfile.mkdtemp()


def _pod(pods: int, racks: int, hosts: int, copy: bool = True, num_epochs=None,
         reduce_traffic: bool = False) -> UserInputParams:
    """The pod b4 input on a pods x racks x hosts copy of the pod topology."""
    text = (open(POD_TOPO).read()
            .replace("for h in (0, 1)", f"for h in (0, {hosts - 1})")
            .replace("for r in (0, 3)", f"for r in (0, {racks - 1})")
            .replace("for p in (0, 3)", f"for p in (0, {pods - 1})"))
    tag = f"p{pods}x{racks}x{hosts}"
    topo = os.path.join(TMP, f"{tag}.topo")
    open(topo, "w").write(text)
    raw = json.load(open(POD_INPUT))
    n = pods * racks * hosts
    ui = UserInputParams()
    for k, v in raw["TopologyParams"].items():
        setattr(ui.topology, k, v)
    ui.topology.topo_file = topo
    for k, v in raw["GurobiParams"].items():
        setattr(ui.gurobi, k, v)
    ui.gurobi.output_flag = 0
    ui.gurobi.time_limit = 0.1
    conv = {"objective_type": ObjectiveType, "solution_method": SolutionMethod,
            "collective": Collective, "formulation": Formulation, "epoch_type": EpochType}
    for k, v in raw["InstanceParams"].items():
        setattr(ui.instance, k, conv[k](v) if k in conv else v)
    ui.instance.num_epochs = (-(-2 * (n - 1) // 8)) if num_epochs is None else num_epochs
    ui.instance.switch_copy = [copy, False]
    ui.instance.reduce_traffic = reduce_traffic
    ui.instance.hierarchy_side_outputs = False
    ui.instance.hierarchy_prefix = os.path.join(TMP, tag)
    ui.instance.schedule_output_file = os.path.join(TMP, f"{tag}_flat.json")
    return ui


def _run(ui, ladder=None):
    """Solve `ui`; return the root level's formulation (the first MILP solved) and the log lines.
    `ladder` replaces equivariance.ladder for this run."""
    from teccl.scheduler import TECCLSolver
    captured = []
    original_solve, original_ladder = lexicographic.solve_lexicographic, equivariance.ladder

    def solve(f):
        captured.append(f)
        return original_solve(f)

    lexicographic.solve_lexicographic = solve
    if ladder is not None:
        equivariance.ladder = ladder
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            TECCLSolver(ui).solve()
    finally:
        lexicographic.solve_lexicographic, equivariance.ladder = original_solve, original_ladder
    return captured, out.getvalue().splitlines()


def _valid_unrestricted(f) -> bool:
    """The schedule f holds, checked in f's model WITHOUT the equivariance rows."""
    m = f.model
    values = {v: v.X for v in m.getVars()}
    rows = [c for c in m.getConstrs() if c.ConstrName.startswith("eqv_")]
    m.remove(rows)
    m.update()
    for v, x in values.items():
        if v.VType != GRB.CONTINUOUS:
            v.LB = v.UB = round(x)
    m.Params.TimeLimit = 60
    m.Params.NoRelHeurTime = 0
    m.Params.BestObjStop = -GRB.INFINITY
    m.optimize()
    return m.SolCount > 0


def _untwisted_rack_group(f):
    """The rotation of the racks of every pod, nothing else: an automorphism, NOT admissible."""
    inst = equivariance._Instance(f)
    coords = equivariance._Coordinates(equivariance.node_paths(f.topology))
    vec = tuple(1 if d == ("pod", "rack") else 0 for d in coords.dims)
    g = coords.perm(vec)
    assert g is not None and inst.is_automorphism(g)
    elems = [coords.perm(v) for v in equivariance._span([vec], coords.sizes, 64)]
    return inst, g, elems


RAIL_TOPO = "teccl/topologies/topology-dsl-frontend/examples/rail_optimized_256gpu_dual_plane.topo"
RAIL_INPUT = ("teccl/examples/sample_inputs/"
              "rail_optimized_256gpu_dual_plane_hierarchical_allgather_milp_b4_relay{}.json")


def _rail_nospine(copy: bool) -> UserInputParams:
    """The rail256 b4 input (with or without copies) on the rail topology without its spines."""
    text = re.sub(r"//[^\n]*", "", open(RAIL_TOPO).read())
    text, a = re.subn(r"\n\s*for p in \(0, 1\) \{\s*node spineA\{p\} type=switch;"
                      r"\s*node spineB\{p\} type=switch;\s*\}", "", text)
    text, b = re.subn(r"\n\s*for l in \(0, 3\) \{\s*for p in \(0, 1\) \{\s*for c in "
                      r"\(0, 15\) \{(?:[^{}]|\{[a-z]\})*\}\s*\}\s*\}", "", text)
    assert (a, b) == (1, 1) and "spine" not in text, (a, b)
    topo = os.path.join(TMP, "rail_nospine.topo")
    open(topo, "w").write(text)
    raw = json.load(open(RAIL_INPUT.format("" if copy else "_nocopy")))
    ui = UserInputParams()
    for k, v in raw["TopologyParams"].items():
        setattr(ui.topology, k, v)
    ui.topology.topo_file = topo
    for k, v in raw["GurobiParams"].items():
        setattr(ui.gurobi, k, v)
    conv = {"objective_type": ObjectiveType, "solution_method": SolutionMethod,
            "collective": Collective, "formulation": Formulation, "epoch_type": EpochType}
    for k, v in raw["InstanceParams"].items():
        setattr(ui.instance, k, conv[k](v) if k in conv else v)
    ui.instance.hierarchy_side_outputs = False
    ui.instance.hierarchy_prefix = os.path.join(TMP, "rail_nospine")
    ui.instance.schedule_output_file = os.path.join(TMP, "rail_nospine_flat.json")
    return ui


def _root_ladder(ui):
    """The ladder of `ui`'s root MILP level, found before any model is built or optimized."""
    from teccl.scheduler import TECCLSolver
    from teccl.solvers.milp_formulation import MILPFormulation

    class Found(Exception):
        pass

    def encode(f, *args, **kwargs):
        f.sources = [s for s in f.nodes if f.demand[s].any()]   # as initialize_variables
        raise Found(equivariance.choose_ladder(f))

    original = MILPFormulation.encode_problem
    MILPFormulation.encode_problem = encode
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            TECCLSolver(ui).solve()
    except Found as found:
        return found.args[0]
    finally:
        MILPFormulation.encode_problem = original
    raise AssertionError("no MILP level was encoded")


def test_copy_tie_break_moves_the_leaves():
    for copy in (True, False):
        ladder, text = _root_ladder(_rail_nospine(copy))
        assert ladder and ladder[0].order == 32 and not ladder[0].fixed_links, text
        moved = re.search(r"\[([^]]*)\]", text).group(1)
        if copy:
            assert moved == "leafA+1,leafB+1,srv+1", text
            assert set(ladder[0].fixed_combining.values()) == {8}, ladder[0].fixed_combining
        else:
            assert moved == "srv+1", text
            assert not ladder[0].fixed_combining
        print(f"[9] rail without spines, {'copy' if copy else 'no copy'}: [{moved}]")


def test_group_and_first_rung():
    for copy in (True, False):
        roots, log = _run(_pod(4, 2, 2, copy=copy))
        f = roots[0]
        ladder, text = equivariance.ladder(f)
        assert ladder and ladder[0].order == len(f.sources) == 16, text
        assert not ladder[0].fixed_links, ladder[0].describe()
        assert any(re.search(r"equivariance: rung 1 schedule -1 .* = the floor -1", l) for l in log), log
        assert dict(f.objective_tier_values)["makespan"] == -1
        assert any(re.search(r"equivariant rung 1 of .*quotient model", l) for l in log), log
        assert any("rung 1 schedule lifted to the original model" in l for l in log), log
        assert f.equivariance_rows is None, "the rung solved the quotient, no rows on the original"
        assert not any(c.ConstrName.startswith("eqv_") for c in f.model.getConstrs())
        assert _valid_unrestricted(f)
        print(f"[1] 4x2x2 {'copy' if copy else 'no copy'}: {ladder[0].describe()}; rung 1 at the "
              f"floor on the quotient; lifted schedule valid on the unrestricted model")


def test_untwisted_rack_rotation_is_dead():
    roots, _ = _run(_pod(4, 2, 2))
    inst, g, elems = _untwisted_rack_group(roots[0])
    assert equivariance._admissible(
        inst, [equivariance._fixed_by(inst, e) for e in elems]) is None
    fixed = [(i, j) for (i, j) in inst.links if g[i] == i and g[j] == j
             and inst.epoch_capacity[(i, j)] < 2]
    assert fixed, "the rack rotation fixes the 1-bundle aggregation cables"
    print(f"[2] rack rotation alone: an automorphism, fixes {len(fixed)} links of capacity < 2 "
          f"per epoch, rejected")


def _forced_dead_ladder(f):
    inst, g, _ = _untwisted_rack_group(f)
    return [equivariance.Group(gens=[g], order=2, chunk_maps=[inst.chunk_map(g)])], "forced"


def test_ladder_falls_back():
    roots, log = _run(_pod(4, 2, 2), ladder=_forced_dead_ladder)
    f = roots[0]
    assert any("rung 1: infeasible" in l for l in log), log
    assert dict(f.objective_tier_values)["makespan"] == -1
    assert not any(c.ConstrName.startswith("eqv_") for c in f.model.getConstrs())
    print("[3] dead rung: infeasible, unrestricted model at the floor, no row left")


def test_probe_horizon_unchanged():
    roots_ref, _ = _run(_pod(2, 2, 2, num_epochs=-1), ladder=lambda f: ([], "off"))
    roots_dead, log = _run(_pod(2, 2, 2, num_epochs=-1), ladder=_forced_dead_ladder)
    ref, dead = roots_ref[-1].num_epochs, roots_dead[-1].num_epochs
    assert ref == dead, (ref, dead)
    print(f"[4] epoch search with a dead group forced: {dead} epochs, as without a group")


def test_traffic_tier_on_the_quotient():
    roots, log = _run(_pod(2, 2, 2, reduce_traffic=True))
    f = roots[0]
    assert any("traffic tiers on the certified rung's quotient model" in l for l in log), log
    assert any("quotient schedule lifted to the original model" in l for l in log), log
    assert not any("unrestricted" in l and "solved on" in l for l in log), log
    assert f.equivariance_rows is None
    assert not any(c.ConstrName.startswith("eqv_") for c in f.model.getConstrs())
    chain = dict(f.objective_tier_values)["switch_chain"]
    assert _valid_unrestricted(f)
    print(f"[5] traffic tier on the rung's quotient, switch_chain {chain:g}, lifted schedule valid "
          f"on the unrestricted model")


def test_no_paths_no_group():
    from teccl.solvers.tests.lexicographic_test import _solve
    from teccl.solvers.tests.milp_trace_test import _hetero_coarse
    seen = []
    original = equivariance.ladder

    def spy(f):
        out = original(f)
        seen.append(out)
        return out

    equivariance.ladder = spy
    try:
        _solve(_hetero_coarse)
    finally:
        equivariance.ladder = original
    assert seen and all(not lad for lad, _ in seen), seen
    print(f"[6] hand-written topology: no group ({seen[0][1]})")


def test_quotient_matches_rows():
    """The quotient is the rows-restricted model with the tied columns merged: the same values,
    within the last tier's MIP gap, as restricting the original by its tie rows."""
    from teccl.solvers import quotient
    roots, _ = _run(_pod(2, 2, 2, reduce_traffic=True))
    with_q = dict(roots[0].objective_tier_values)
    build = quotient.build
    quotient.build = lambda *args: (None, "disabled by the test")
    try:
        roots, log = _run(_pod(2, 2, 2, reduce_traffic=True))
    finally:
        quotient.build = build
    assert any("no quotient model (disabled by the test)" in l for l in log), log
    assert any("tie rows kept, switch_chain is solved among equivariant" in l for l in log), log
    with_rows = dict(roots[0].objective_tier_values)
    assert abs(with_q["makespan"] - with_rows["makespan"]) < 1e-3, (with_q, with_rows)
    a, b = with_q["switch_chain"], with_rows["switch_chain"]
    assert abs(a - b) <= lexicographic.LAST_TIER_MIP_GAP * max(a, b) + 1e-6, (a, b)
    # the quotient itself: one column per orbit, no tie rows
    f = roots[0]
    ladder, _ = equivariance.ladder(f)
    q, why = quotient.build(f.model, *equivariance.tie_classes(f, ladder[0]))
    assert q is not None, why
    assert q.model.NumVars < f.model.NumVars and q.model.NumConstrs < f.model.NumConstrs
    print(f"[7] quotient = rows: switch_chain {a:g} vs {b:g}; {q.summary}")
    q.model.dispose()


def test_timed_out_rung_keeps_searching():
    """Rung 1's first attempt forced out of time (TimeLimit 0, no schedule): it keeps searching on
    its quotient with the rest of the run instead of giving way, and certifies."""
    original = lexicographic._tier_params
    calls = []

    def first_out_of_time(model, *args, **kwargs):
        text = original(model, *args, **kwargs)
        calls.append(text)
        if len(calls) == 1:
            model.Params.TimeLimit = 0
        return text

    lexicographic._tier_params = first_out_of_time
    try:
        roots, log = _run(_pod(2, 2, 2))
    finally:
        lexicographic._tier_params = original
    assert any("not proven infeasible, so it keeps searching" in l for l in log), log
    assert not any("next rung" in l or "unrestricted model next" in l for l in log), log
    assert any(re.search(r"rung 1 schedule -1 .* = the floor -1", l) for l in log), log
    assert dict(roots[0].objective_tier_values)["makespan"] == -1
    print("[8] rung 1 out of time with no schedule: kept searching, certified at the floor")


if __name__ == "__main__":
    test_copy_tie_break_moves_the_leaves()
    test_group_and_first_rung()
    test_untwisted_rack_rotation_is_dead()
    test_ladder_falls_back()
    test_probe_horizon_unchanged()
    test_traffic_tier_on_the_quotient()
    test_no_paths_no_group()
    test_quotient_matches_rows()
    test_timed_out_rung_keeps_searching()
    print("equivariance_test: all passed")
