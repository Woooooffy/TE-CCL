"""
Reducing switches in the dual of a reduction (MILPFormulation._add_role_vars,
_reducing_switch_constr, switch_reduction_constraints; teccl/docs/reduction_design.md, section 5).

At a reducing switch every stream is either passed through unmerged or copied (a merge, mirrored),
and only copied streams count against the switch's reduction resources. Before the split, a link
into a reducing switch carried one stream per class, so a bounded switch could not pass two
partials of one shard through and the solve lost an epoch on mini_1gpu_1nic (4 against 3).

  1. Structure: role variables and rows exist only under reduction_dual, only at reducing switches
     with a resource bound (unbounded, a merge is free and the switch is an AllGather copier);
     an AllGather on the same topology builds none, and its in-links keep their old bound.
  2. mini_1gpu_1nic ReduceScatter, every leaf and spine reducing: with fan-in 1 (no merge at all)
     the makespan is the GPU-only one, 3 epochs, by passing partials through; with fan-in 2 and
     with half a chunk of merge state it is 3 as well, within the limits.

Solves four tiny models (a few seconds). Run from the repo root (in the teccl env):
    python -m teccl.solvers.tests.reducing_switch_test
"""
import io
import json
import contextlib
import os
import tempfile
from collections import defaultdict

from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              SolutionMethod, TopologyParams, UserInputParams)

MINI = "teccl/topologies/topology-dsl-frontend/examples/mini_1gpu_1nic.topo"
SWITCHES = (4, 5, 6, 7)


def _ui(collective, out, **topo):
    ui = UserInputParams()
    ui.topology = TopologyParams(name="Mini1GPU1NIC", chunk_size=1, topo_file=MINI, **topo)
    ui.instance = InstanceParams(
        collective=collective, formulation=Formulation.MILP, num_chunks=1,
        epoch_type=EpochType.SLOWEST_LINK, epoch_duration=0.08, num_epochs=4,
        objective_type=ObjectiveType.LEXICOGRAPHIC, solution_method=SolutionMethod.ONE_SHOT,
        switch_copy=True, schedule_output_file=out)
    ui.gurobi.output_flag = 0
    ui.gurobi.time_limit = 0.05
    return ui


def test_structure():
    import gurobipy as gp
    from teccl.gurobi_env import get_gurobi_env
    from teccl.scheduler import TECCLSolver

    def built(ui):
        with contextlib.redirect_stdout(io.StringIO()):
            s = TECCLSolver(ui).solver
        s.model = gp.Model("structure", env=get_gurobi_env())
        s.initialize_variables()
        s.node_constraints()
        s.model.update()
        return s

    ag = built(_ui(Collective.ALLGATHER, "", reducing_switch_indices=SWITCHES))
    assert ag.reducing_switches == frozenset() and ag.roles == {}
    assert not [v for v in ag.model.getVars() if v.VarName.startswith("role_")]
    assert ag.class_copies(0, 0, 4) == 1, "an AllGather keeps one stream per class into a copier"

    # Unbounded: a merge is free, so the switch is an AllGather copier -- no roles, one stream
    # per class on an in-link, the plain copy rule.
    free = built(_ui(Collective.REDUCE_SCATTER, "", reducing_switch_indices=SWITCHES))
    assert free.copy_switches == frozenset(SWITCHES)
    assert free.reducing_switches == frozenset() and free.roles == {}
    assert free.class_copies(0, 0, 4) == 1
    assert not [v for v in free.model.getVars() if v.VarName.startswith("role_")]

    rs = built(_ui(Collective.REDUCE_SCATTER, "", reducing_switch_indices=SWITCHES,
                   reduce_max_fanin=2))
    assert rs.reducing_switches == frozenset(SWITCHES)
    assert rs.class_copies(0, 0, 4) == rs.max_copies(0, 0), "pass-through needs several copies"
    assert {key[0] for key in rs.roles} == set(SWITCHES)
    names = [c.ConstrName for c in rs.model.getConstrs()]
    assert any(n.startswith("switch_pass_") for n in names)
    assert not any(n.startswith("switch_flow_") and "_i_4_" in n for n in names), \
        "a reducing switch takes the role rule, not the plain copy rule"

    plain = built(_ui(Collective.REDUCE_SCATTER, ""))          # no reducing switch
    assert plain.roles == {} and plain.reducing_switches == frozenset()
    print("  [1] role variables only at reducing switches in a reduction's dual")


def _solve(tag, **topo):
    from teccl.scheduler import TECCLSolver
    out = os.path.join(tempfile.mkdtemp(), f"{tag}.json")
    with contextlib.redirect_stdout(io.StringIO()):
        TECCLSolver(_ui(Collective.REDUCE_SCATTER, out, **topo)).solve()
    sched = json.load(open(out))
    merges = []
    for r in sched["11-Reduces"]:
        preds = defaultdict(set)
        for g in r["legs"]:
            path = [g["from"]] + g["via"] + [r["receiver"]]
            for a, b in zip(path, path[1:]):
                preds[b].add(a)
        merges += [len(p) for p in preds.values() if len(p) > 1]
    return sched["3-Epochs_Required"], merges


def test_bounded_switches_pass_through():
    epochs, merges = _solve("gpu_only")
    assert (epochs, merges) == (3, []), (epochs, merges)
    epochs, merges = _solve("fanin1", reducing_switch_indices=SWITCHES, reduce_max_fanin=1)
    assert (epochs, merges) == (3, []), ("fan-in 1 must match reducing at GPUs only", epochs, merges)
    epochs, merges = _solve("fanin2", reducing_switch_indices=SWITCHES, reduce_max_fanin=2)
    assert epochs == 3 and merges and max(merges) <= 2, (epochs, merges)
    epochs, merges = _solve("state", reducing_switch_indices=SWITCHES, reduce_state_gb=0.5)
    assert epochs == 3, ("half a chunk of state must not cost an epoch", epochs, merges)
    # (the mirrored schedules passed reduction.check_reduce_schedule's fan-in and state checks,
    # or reduction_info would have raised)
    print(f"  [2] bounded reducing switches reach the GPU-only 3 epochs (state 0.5: {len(merges)} "
          f"merges, the rest passed through)")


if __name__ == "__main__":
    print("reducing switches:")
    test_structure()
    test_bounded_switches_pass_through()
    print("reducing switch tests OK")
