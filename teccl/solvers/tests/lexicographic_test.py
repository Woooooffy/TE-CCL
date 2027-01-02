"""
The MILP's lexicographic solve, makespan and then the tiers after it (teccl/solvers/lexicographic.py), on AllGather
with switch copy and on a ReduceScatter's dual with bounded reducing switches:

  [1] reduce_traffic off keeps the makespan solve's schedule; on, the finish epoch is the same
      and switch_chain is no larger (far smaller here: the makespan solve ignores traffic).
  [2] the traffic tier, stopped at LAST_TIER_MIP_GAP, is within that gap of its exact optimum
      (the same tier solved with gap 0).
  [3] the schedule the model ends holding is a real one: every demand traced, every path and
      send valid under milp_trace_test's independent validator.
  [4] reduce_relay puts host_relay between the two: the finish epoch is the same, the tier's value
      is the number of sends GPUs forward for others, it is no larger than without the tier, the
      traffic tier after it does not raise it, and [3] holds. With reduce_traffic off neither runs.
  [5] a tier that runs out of time before it has its start, or that the run has no time for, leaves
      the previous tier's schedule in place.

Each model solves in seconds. Models over the size-limited Gurobi license are SKIPPED (run
`source ~/gurobi.sh` first for all of them). Run from the repo root (in the teccl env):
    python -m teccl.solvers.tests.lexicographic_test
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


def _ui(epoch_type=EpochType.SLOWEST_LINK, reduce_traffic=True, reduce_relay=False,
        reduce_last_epoch=False, collective=Collective.ALLGATHER,
        num_epochs=-1, epoch_duration=-1, **instance):
    ui = UserInputParams()
    ui.instance = InstanceParams(
        collective=collective, formulation=Formulation.MILP, num_chunks=1,
        epoch_type=epoch_type, epoch_duration=epoch_duration, num_epochs=num_epochs,
        objective_type=ObjectiveType.LEXICOGRAPHIC, solution_method=SolutionMethod.ONE_SHOT,
        switch_copy=True, reduce_traffic=reduce_traffic, reduce_relay=reduce_relay,
        reduce_last_epoch=reduce_last_epoch,
        schedule_output_file=os.path.join(tempfile.mkdtemp(), "s.json"), **instance)
    ui.gurobi.output_flag = 0
    return ui


def _dsl(name):
    from teccl.topologies.dsl_topology import DslTopology
    return DslTopology(TopologyParams(name=name, chunk_size=1,
                                      topo_file=f"{EXAMPLES}/{name}.topo"))


def _instances():
    from teccl.solvers.tests.milp_trace_test import _hetero_coarse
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
        # A builder returns a topology, or (topology, demand) for a level whose demand is its own
        # (a coarse level hands its formulation the demand quantize built, not the collective).
        built = build()
        topology, demand = built if isinstance(built, tuple) else (built, None)
        return solve_on_topology(_ui(**ui), topology, demand).best_solver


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
    from teccl.solvers.tests.milp_trace_test import validate_paths, validate_sends

    f.get_schedule()
    raw, met, _buf, _k = f.get_flows_buffer_demand()
    demanded = {(s, d, c) for s in f.nodes for d in f.nodes for c in f.chunks
                if f.demand[s][d][c]}
    assert f.untraced_demands == [] and set(f.per_demand_paths) == demanded, \
        f"{name}: traced {len(f.per_demand_paths)} of {len(demanded)} demands"
    problems = validate_paths(f, raw, met) + validate_sends(f, met)
    assert not problems, f"{name}: {problems[:5]}"


def test_all():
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

        relays = _relays(solved)
        _check_schedule(solved, name)

        short = _solve(build, reduce_relay=True, **ui)
        assert [n for n, _, _ in short.objective_tiers] == ["makespan", "host_relay",
                                                            "switch_chain"]
        assert short.find_demand_satisfied_k() == plain.find_demand_satisfied_k(), \
            f"{name}: the relay tier moved the makespan"
        kept = _relays(short)
        # The tier values are read after the last solve, so this also says switch_chain kept it.
        assert kept == round(_tiers(short)["host_relay"]) and kept <= relays, \
            f"{name}: {kept} relays with the tier ({_tiers(short)}), {relays} without"
        short_chain = _tiers(short)["switch_chain"]
        assert short_chain >= best - 1e-6, (name, short_chain, best)
        _check_schedule(short, name + ", reduce_relay")
        if ran == 0:
            off = _solve(build, reduce_relay=True, reduce_traffic=False, **ui)
            assert _tiers(off)["makespan"] == _tiers(plain)["makespan"] and \
                abs(_tiers(off)["switch_chain"] - start) < 1e-6, \
                f"{name}: reduce_traffic off still ran a tier after makespan"
        print(f"  {name}: makespan {_tiers(plain)['makespan']:g}; switch_chain {start:g} after the "
              f"makespan solve, {found:g} after the traffic tier (optimum {best:g}); schedule "
              f"traces; relays {relays} -> {kept} with reduce_relay, at switch_chain "
              f"{short_chain:g}")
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
    print("lexicographic MILP:")
    test_all()
    test_out_of_time()
    print("lexicographic tests OK")
