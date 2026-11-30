"""
The MILP's one-tier-at-a-time lexicographic solve and its large-neighbourhood search
(teccl/solvers/lns.py), on AllGather with switch copy:

  [1] reduce_traffic off keeps the makespan solve's schedule; on, the makespan is the same and
      switch_chain is no larger (far smaller here: the makespan solve does not look at traffic).
  [2] LNS ALONE (no NoRel search) reaches the exact optimum of the traffic tier -- a full
      branch-and-bound with makespan pinned -- from the makespan solve's schedule (38 -> 7,
      22 -> 12, 1515 -> 49, and 20 -> 16 with switch-role variables: a bounded reducing switch in
      a ReduceScatter's dual). The model with two pace classes (mini_1gpu_1nic at FASTEST_LINK)
      starts AT the optimum, so it only shows that freeing and fixing per-class pace variables
      keeps every re-solve feasible. The test checks those variables are among the decisions.
  [3] the schedule the model ends holding is a real one: every demand traced, every path and
      send valid under milp_trace_test's independent validator.

Each model solves in seconds. Models over the size-limited Gurobi license are SKIPPED (run
`source ~/gurobi.sh` first for all of them). Run from the repo root (in the teccl env):
    python -m teccl.solvers.lns_test
"""
import contextlib
import io
import logging
import os
import tempfile

from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              SolutionMethod, TopologyParams, UserInputParams)
from teccl.solvers import lns

logging.disable(logging.WARNING)
EXAMPLES = "teccl/topologies/topology-dsl-frontend/examples"


def _ui(epoch_type=EpochType.SLOWEST_LINK, reduce_traffic=True, collective=Collective.ALLGATHER,
        num_epochs=-1, epoch_duration=-1):
    ui = UserInputParams()
    ui.instance = InstanceParams(
        collective=collective, formulation=Formulation.MILP, num_chunks=1,
        epoch_type=epoch_type, epoch_duration=epoch_duration, num_epochs=num_epochs,
        objective_type=ObjectiveType.LEXICOGRAPHIC, solution_method=SolutionMethod.ONE_SHOT,
        switch_copy=True, reduce_traffic=reduce_traffic,
        schedule_output_file=os.path.join(tempfile.mkdtemp(), "s.json"))
    ui.gurobi.output_flag = 0
    return ui


def _dsl(name, **topo):
    from teccl.topologies.dsl_topology import DslTopology
    return DslTopology(TopologyParams(name=name, chunk_size=1,
                                      topo_file=f"{EXAMPLES}/{name}.topo", **topo))


def _instances():
    from teccl.solvers.milp_trace_test import _hetero_coarse
    # (name, topology builder, _ui overrides, the decision var kind it must carry beyond flow_)
    yield "coarse hetero (cell)", _hetero_coarse, {}, None
    yield "mini_1gpu_1nic", lambda: _dsl("mini_1gpu_1nic"), {}, None
    yield "mini_1gpu_1nic, 2 pace classes", lambda: _dsl("mini_1gpu_1nic"), \
        {"epoch_type": EpochType.FASTEST_LINK}, "pace_"
    # A reduction enters its dual in TECCLSolver, so this one is built from its TopologyParams.
    yield "mini_1gpu_1nic RS, reducing switches", \
        TopologyParams(name="Mini1GPU1NIC", chunk_size=1, topo_file=f"{EXAMPLES}/mini_1gpu_1nic.topo",
                       reducing_switch_indices=(4, 5, 6, 7), reduce_max_fanin=2), \
        {"collective": Collective.REDUCE_SCATTER, "num_epochs": 4, "epoch_duration": 0.08}, "role_"
    yield "mini_2gpu_2nic", lambda: _dsl("mini_2gpu_2nic"), {}, None


def _solve(build, **ui):
    from teccl.scheduler import TECCLSolver, solve_on_topology
    with contextlib.redirect_stdout(io.StringIO()):
        if isinstance(build, TopologyParams):
            user_input = _ui(**ui)
            user_input.topology = build
            solver = TECCLSolver(user_input)
            solver.solve()
            return solver.best_solver
        return solve_on_topology(_ui(**ui), build()).best_solver


def _exact(f, expr, floor, budget, log, start):
    """The traffic tier solved to optimality: the reference LNS is checked against."""
    model = f.model
    model.setAttr("Start", model.getVars(), start)
    model.Params.TimeLimit = 600
    model.Params.MIPGap = 0
    model.optimize()
    return model.Status, (lambda: None)


def _tiers(f):
    return dict(f.objective_tier_values)


def test_all():
    from teccl.solvers.milp_trace_test import validate_paths, validate_sends

    improve, norel_share = lns.improve_cost_tier, lns.NOREL_SHARE
    ran = 0
    for name, build, ui, kind in _instances():
        try:
            plain = _solve(build, reduce_traffic=False, **ui)
        except Exception as e:
            if "size-limited license" in str(e):
                print(f"  SKIPPED {name}: model too large for this Gurobi license")
                continue
            raise
        try:
            lns.NOREL_SHARE = 0
            searched = _solve(build, **ui)
            lns.improve_cost_tier = _exact
            exact = _solve(build, **ui)
        finally:
            lns.improve_cost_tier, lns.NOREL_SHARE = improve, norel_share
        default = _solve(build, **ui)

        start, found, best = (_tiers(x)["switch_chain"] for x in (plain, searched, exact))
        if kind:
            assert any(d.var.VarName.startswith(kind) for d in searched.lns_decisions()), \
                f"{name}: no {kind}* variable among the LNS decisions"
        for x in (searched, exact, default):
            # The pin row's 1e-6 slack can leave the continuous all_met indicators a hair below 1
            # (-3.999999); the finish epoch itself cannot move.
            assert (x.find_demand_satisfied_k() == plain.find_demand_satisfied_k() and
                    abs(_tiers(x)["makespan"] - _tiers(plain)["makespan"]) < 0.5), \
                f"{name}: the traffic tier moved the makespan ({_tiers(x)} vs {_tiers(plain)})"
        assert _tiers(default)["switch_chain"] <= start, (name, _tiers(default), start)
        assert found == best, f"{name}: LNS alone ended at {found}, the tier's optimum is {best}"

        for f in (searched, default):
            f.get_schedule()
            raw, met, _buf, _k = f.get_flows_buffer_demand()
            demanded = {(s, d, c) for s in f.nodes for d in f.nodes for c in f.chunks
                        if f.demand[s][d][c]}
            assert f.untraced_demands == [] and set(f.per_demand_paths) == demanded, \
                f"{name}: traced {len(f.per_demand_paths)} of {len(demanded)} demands"
            problems = validate_paths(f, raw, met) + validate_sends(f, met)
            assert not problems, f"{name}: {problems[:5]}"
        print(f"  {name}: makespan {_tiers(plain)['makespan']:g}; switch_chain {start:g} after the "
              f"makespan solve, {found:g} by LNS alone = the optimum {best:g}, "
              f"{_tiers(default)['switch_chain']:g} by NoRel + LNS; schedules trace")
        ran += 1
    assert ran, "every model was skipped"


if __name__ == "__main__":
    print("one-tier-at-a-time lexicographic MILP + LNS:")
    test_all()
    print("lns tests OK")
