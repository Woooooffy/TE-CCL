"""
The MILP's one-tier-at-a-time lexicographic solve (teccl/solvers/lexicographic.py), on AllGather
with switch copy and on a ReduceScatter's dual with bounded reducing switches:

  [1] reduce_traffic off keeps the makespan solve's schedule; on, the finish epoch is the same and
      no more sends are forwarded by GPUs for others.
  [2] the relay tier stops at its optimum: the value it reaches when solved to its own proof,
      without the LP relaxation to stop at, and the number of relays in the schedule.
  [3] the schedule the model ends holding is a real one: every demand traced, every path and
      send valid under milp_trace_test's independent validator.
  [4] with reduce_relay off, makespan is the only tier (no switch_chain on this branch).
  [5] a tier that runs out of time before it has its start, or that the run has no time for, leaves
      the previous tier's schedule in place.

Each model solves in seconds. Models over the size-limited Gurobi license are SKIPPED (run
`source ~/gurobi.sh` first for all of them). Run from the repo root (in the teccl env):
    python -m teccl.solvers.lexicographic_test
"""
import contextlib
import io
import logging
import os
import tempfile
from types import SimpleNamespace

from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              SolutionMethod, TopologyParams, UserInputParams)
from teccl.solvers import lexicographic

logging.disable(logging.WARNING)
EXAMPLES = "teccl/topologies/topology-dsl-frontend/examples"


def _ui(epoch_type=EpochType.SLOWEST_LINK, reduce_traffic=True, reduce_relay=True,
        collective=Collective.ALLGATHER,
        num_epochs=-1, epoch_duration=-1):
    ui = UserInputParams()
    ui.instance = InstanceParams(
        collective=collective, formulation=Formulation.MILP, num_chunks=1,
        epoch_type=epoch_type, epoch_duration=epoch_duration, num_epochs=num_epochs,
        objective_type=ObjectiveType.LEXICOGRAPHIC, solution_method=SolutionMethod.ONE_SHOT,
        switch_copy=True, reduce_traffic=reduce_traffic, reduce_relay=reduce_relay,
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


def _relays(f):
    """Sends leaving a GPU for another source's chunk, read off the solved flow."""
    switches = set(f.topology.switch_indices)
    value = lambda v: v.X if hasattr(v, "X") else v
    return round(sum(value(f.flow[s][i][j][c][k])
                     for s in f.sources for i in f.nodes if i != s and i not in switches
                     for j in f.nodes if f.topology.capacity[i][j] > 0
                     for c in f.chunks for k in f.epochs))


def _check_schedule(f, name):
    from teccl.solvers.milp_trace_test import validate_paths, validate_sends

    f.get_schedule()
    raw, met, _buf, _k = f.get_flows_buffer_demand()
    demanded = {(s, d, c) for s in f.nodes for d in f.nodes for c in f.chunks
                if f.demand[s][d][c]}
    assert f.untraced_demands == [] and set(f.per_demand_paths) == demanded, \
        f"{name}: traced {len(f.per_demand_paths)} of {len(demanded)} demands"
    problems = validate_paths(f, raw, met) + validate_sends(f, met)
    assert not problems, f"{name}: {problems[:5]}"


def test_all():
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
        assert [n for n, _, _ in solved.objective_tiers] == ["makespan", "host_relay"]
        bound = lexicographic.relaxation_bound
        try:                              # no bound to stop at: the tier solved to its own proof
            lexicographic.relaxation_bound = lambda model, limit: None
            exact = _solve(build, **ui)
        finally:
            lexicographic.relaxation_bound = bound

        for x in (solved, exact):
            # The pin row's 1e-6 slack can leave the continuous all_met indicators a hair below 1
            # (-3.999999); the finish epoch itself cannot move.
            assert (x.find_demand_satisfied_k() == plain.find_demand_satisfied_k() and
                    abs(_tiers(x)["makespan"] - _tiers(plain)["makespan"]) < 0.5), \
                f"{name}: the relay tier moved the makespan ({_tiers(x)} vs {_tiers(plain)})"
        start, found, best = (round(_tiers(x)["host_relay"]) for x in (plain, solved, exact))
        assert found == best <= start, (name, start, found, best)
        assert _relays(solved) == found, (name, _relays(solved), _tiers(solved))
        _check_schedule(solved, name)

        if ran == 0:
            alone = _solve(build, reduce_relay=False, **ui)
            assert [n for n, _, _ in alone.objective_tiers] == ["makespan"]
            assert alone.find_demand_satisfied_k() == plain.find_demand_satisfied_k()
            _check_schedule(alone, name + ", reduce_relay off")
        print(f"  {name}: makespan {_tiers(plain)['makespan']:g}; relays {start} after the makespan "
              f"solve, {found} after the relay tier, the optimum; schedule traces")
        ran += 1
    assert ran, "every model was skipped"


def test_out_of_time():
    build = lambda: _dsl("mini_1gpu_1nic")
    plain = _solve(build, reduce_traffic=False)
    limit, after = lexicographic.LAST_TIER_TIME_LIMIT, lexicographic.time
    try:
        # A tier too short for Gurobi to read its start.
        lexicographic.LAST_TIER_TIME_LIMIT = 0.0
        short = _solve(build)
        # No time left at all after the makespan solve: a clock that jumps past the run's limit.
        ticks = iter([0.0, 0.0])
        lexicographic.time = SimpleNamespace(time=lambda: next(ticks, 1e9))
        none = _solve(build, num_epochs=plain.num_epochs)
    finally:
        lexicographic.LAST_TIER_TIME_LIMIT, lexicographic.time = limit, after
    for f, what in ((short, "a tier of 0 s"), (none, "no time left")):
        assert f.find_demand_satisfied_k() == plain.find_demand_satisfied_k(), what
        _check_schedule(f, what)
    print("  mini_1gpu_1nic: the makespan solve's schedule survives a traffic tier of 0 s and a run "
          "with no time left for it")


if __name__ == "__main__":
    print("one-tier-at-a-time lexicographic MILP:")
    test_all()
    test_out_of_time()
    print("lexicographic tests OK")
