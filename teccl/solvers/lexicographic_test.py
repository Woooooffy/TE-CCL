"""
The MILP's one-tier-at-a-time lexicographic solve (teccl/solvers/lexicographic.py), on AllGather
with switch copy and on a ReduceScatter's dual with bounded reducing switches:

  [1] reduce_traffic off keeps the makespan solve's schedule; on, the finish epoch is the same
      and switch_chain is no larger (far smaller here: the makespan solve ignores traffic).
  [2] the traffic tier, stopped at LAST_TIER_MIP_GAP, is within that gap of its exact optimum
      (the same tier solved with gap 0).
  [3] the schedule the model ends holding is a real one: every demand traced, every path and
      send valid under milp_trace_test's independent validator.

Each model solves in seconds. Models over the size-limited Gurobi license are SKIPPED (run
`source ~/gurobi.sh` first for all of them). Run from the repo root (in the teccl env):
    python -m teccl.solvers.lexicographic_test
"""
import contextlib
import io
import logging
import os
import tempfile

from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              SolutionMethod, TopologyParams, UserInputParams)
from teccl.solvers import lexicographic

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


def _dsl(name):
    from teccl.topologies.dsl_topology import DslTopology
    return DslTopology(TopologyParams(name=name, chunk_size=1,
                                      topo_file=f"{EXAMPLES}/{name}.topo"))


def _instances():
    from teccl.solvers.milp_trace_test import _hetero_coarse
    yield "coarse hetero (cell)", _hetero_coarse, {}
    yield "mini_1gpu_1nic", lambda: _dsl("mini_1gpu_1nic"), {}
    yield "mini_1gpu_1nic, 2 pace classes", lambda: _dsl("mini_1gpu_1nic"), \
        {"epoch_type": EpochType.FASTEST_LINK}
    # A reduction enters its dual in TECCLSolver, so this one is built from its TopologyParams.
    yield "mini_1gpu_1nic RS, reducing switches", \
        TopologyParams(name="Mini1GPU1NIC", chunk_size=1, topo_file=f"{EXAMPLES}/mini_1gpu_1nic.topo",
                       reducing_switch_indices=(4, 5, 6, 7), reduce_max_fanin=2), \
        {"collective": Collective.REDUCE_SCATTER, "num_epochs": 4, "epoch_duration": 0.08}
    yield "mini_2gpu_2nic", lambda: _dsl("mini_2gpu_2nic"), {}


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


def _tiers(f):
    return dict(f.objective_tier_values)


def test_all():
    from teccl.solvers.milp_trace_test import validate_paths, validate_sends

    gap = lexicographic.LAST_TIER_MIP_GAP
    ran = 0
    for name, build, ui in _instances():
        try:
            plain = _solve(build, reduce_traffic=False, **ui)
        except Exception as e:
            if "size-limited license" in str(e):
                print(f"  SKIPPED {name}: model too large for this Gurobi license")
                continue
            raise
        solved = _solve(build, **ui)
        try:
            lexicographic.LAST_TIER_MIP_GAP = 0.0
            exact = _solve(build, **ui)
        finally:
            lexicographic.LAST_TIER_MIP_GAP = gap

        start, found, best = (_tiers(x)["switch_chain"] for x in (plain, solved, exact))
        for x in (solved, exact):
            # The pin row's 1e-6 slack can leave the continuous all_met indicators a hair below 1
            # (-3.999999); the finish epoch itself cannot move.
            assert (x.find_demand_satisfied_k() == plain.find_demand_satisfied_k() and
                    abs(_tiers(x)["makespan"] - _tiers(plain)["makespan"]) < 0.5), \
                f"{name}: the traffic tier moved the makespan ({_tiers(x)} vs {_tiers(plain)})"
        assert found <= start, (name, found, start)
        # Gurobi's gap is (incumbent - bound) / incumbent, and bound <= optimum.
        assert best <= found <= best / (1 - gap) + 1e-6, \
            f"{name}: switch_chain {found} is not within {gap:.0%} of the optimum {best}"

        solved.get_schedule()
        raw, met, _buf, _k = solved.get_flows_buffer_demand()
        demanded = {(s, d, c) for s in solved.nodes for d in solved.nodes for c in solved.chunks
                    if solved.demand[s][d][c]}
        assert solved.untraced_demands == [] and set(solved.per_demand_paths) == demanded, \
            f"{name}: traced {len(solved.per_demand_paths)} of {len(demanded)} demands"
        problems = validate_paths(solved, raw, met) + validate_sends(solved, met)
        assert not problems, f"{name}: {problems[:5]}"
        print(f"  {name}: makespan {_tiers(plain)['makespan']:g}; switch_chain {start:g} after the "
              f"makespan solve, {found:g} after the traffic tier (optimum {best:g}); schedule "
              f"traces")
        ran += 1
    assert ran, "every model was skipped"


if __name__ == "__main__":
    print("one-tier-at-a-time lexicographic MILP:")
    test_all()
    print("lexicographic tests OK")
