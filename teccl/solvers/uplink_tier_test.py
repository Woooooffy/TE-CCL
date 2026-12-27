"""
The uplink traffic tier (InstanceParams.traffic_tier = "uplink", traffic_before_relay), on a
two-pod tapered fabric without switch copies -- pod_tapered_256gpu's aggregation cut in miniature:

    2 pods x 2 one-GPU hosts, each pod on one pod switch, the two pod switches on one top switch;
    every link 100 Gbps, so a pod has 200 Gbps down and 100 Gbps up (2:1). AllGather: a host takes
    3 chunks, one an epoch, so the finish is 3 epochs; a pod needs the other pod's 2 chunks, which
    cross the top once each at the least (2 crossings into a pod), and the 3 epochs leave room for
    3. Crossing for both hosts (4) does not fit, so some delivery is a relay.

  [1] the uplink links: GPU -> pod switch and pod switch -> top, never down.
  [2] makespan > host_relay > switch_chain (the default): relays at their least, so a pod takes 3
      crossings, the cut's capacity.
  [3] makespan > uplink > host_relay: 2 crossings into each pod (once per chunk), the same finish,
      one more relay per pod. Both schedules trace under milp_trace_test's validator.
  [4] an unknown traffic_tier is refused.
  [5] compare_traffic_tiers (mini_2gpu_2nic, switch copy, default tiers): the last tier is solved
      with uplink and then with switch_chain from the same start; both log a summary, the kept
      schedule's tier values equal a run without the comparison, and each summary scores its
      schedule on the other objective.

Each model solves in a second. Run from the repo root (in the teccl env):
    python -m teccl.solvers.uplink_tier_test
"""
import contextlib
import io
import logging
import os
import tempfile

from teccl.input_data import (Collective, EpochType, Formulation, InstanceParams, ObjectiveType,
                              SolutionMethod, TopologyParams, UserInputParams)
from teccl.solvers.lexicographic_test import _check_schedule, _relays, _tiers

logging.disable(logging.WARNING)

TOPO = """
module main() {
    node pod0 type=switch;
    node pod1 type=switch;
    node top type=switch;
    node a0 type=gpu;
    node a1 type=gpu;
    node b0 type=gpu;
    node b1 type=gpu;
    link pod0 a0 bandwidth=100[Gbps] latency=0[ns];
    link pod0 a1 bandwidth=100[Gbps] latency=0[ns];
    link pod1 b0 bandwidth=100[Gbps] latency=0[ns];
    link pod1 b1 bandwidth=100[Gbps] latency=0[ns];
    link top pod0 bandwidth=100[Gbps] latency=0[ns];
    link top pod1 bandwidth=100[Gbps] latency=0[ns];
}
"""


def _topology():
    from teccl.topologies.dsl_topology import DslTopology
    path = os.path.join(tempfile.mkdtemp(), "two_pod_taper.topo")
    with open(path, "w") as f:
        f.write(TOPO)
    return DslTopology(TopologyParams(name="TwoPodTaper", chunk_size=1, topo_file=path))


def _solve(**instance):
    from teccl.scheduler import solve_on_topology
    ui = UserInputParams()
    ui.instance = InstanceParams(
        collective=Collective.ALLGATHER, formulation=Formulation.MILP, num_chunks=1,
        epoch_type=EpochType.SLOWEST_LINK, num_epochs=6,
        objective_type=ObjectiveType.LEXICOGRAPHIC, solution_method=SolutionMethod.ONE_SHOT,
        switch_copy=False, reduce_traffic=True, reduce_relay=True,
        schedule_output_file=os.path.join(tempfile.mkdtemp(), "s.json"), **instance)
    ui.gurobi.output_flag = 0
    with contextlib.redirect_stdout(io.StringIO()):
        return solve_on_topology(ui, _topology()).best_solver


def _crossings(f):
    """Chunks sent from the top switch down into each pod switch, read off the solved flow."""
    value = lambda v: v.X if hasattr(v, "X") else v
    switches = set(f.topology.switch_indices)
    top = next(j for j in switches
               if sum(f.topology.capacity[j][i] > 0 for i in f.nodes) == 2
               and all(i in switches for i in f.nodes if f.topology.capacity[j][i] > 0))
    pods = [i for i in f.nodes if f.topology.capacity[top][i] > 0]
    return [round(sum(value(f.flow[s][top][p][c][k]) for s in f.sources for c in f.chunks
                      for k in f.epochs)) for p in pods]


def test_all():
    plain = _solve()
    up = _solve(traffic_tier="uplink", traffic_before_relay=True)

    # [1]
    switches = set(up.topology.switch_indices)
    links = up.switch_uplink_links()
    gpu_up = [(i, j) for i, j in links if i not in switches]
    sw_up = [(i, j) for i, j in links if i in switches]
    assert len(gpu_up) == 4 and len(sw_up) == 2, links
    assert all(up.topology.capacity[i][j] > 0 for i, j in links)
    print(f"[1] uplink links: {len(gpu_up)} GPU -> pod switch, {len(sw_up)} pod switch -> top")

    # [2], [3]
    tp, tu = _tiers(plain), _tiers(up)
    assert list(tp) == ["makespan", "host_relay", "switch_chain"], list(tp)
    assert list(tu) == ["makespan", "uplink", "host_relay"], list(tu)
    assert tp["makespan"] == tu["makespan"], (tp, tu)
    cp, cu = _crossings(plain), _crossings(up)
    rp, ru = _relays(plain), _relays(up)
    print(f"[2] host_relay first: crossings into each pod {cp}, relays {rp}, tiers {tp}")
    print(f"[3] uplink first:     crossings into each pod {cu}, relays {ru}, tiers {tu}")
    assert cp == [3, 3], cp
    assert cu == [2, 2], cu
    assert ru == rp + 2, (rp, ru)
    for f, name in ((plain, "host_relay first"), (up, "uplink first")):
        _check_schedule(f, name)
    print("    both schedules trace")

    # [4]
    try:
        _solve(traffic_tier="uplinks")
    except ValueError as e:
        assert "traffic_tier" in str(e)
        print("[4] unknown traffic_tier refused")
    else:
        raise AssertionError("traffic_tier='uplinks' was accepted")

    # [5]
    from teccl.solvers.lexicographic_test import _solve as _lex_solve, _dsl
    import teccl.solvers.lexicographic_test as lt
    base = _lex_solve(lambda: _dsl("mini_2gpu_2nic"), reduce_relay=True)
    ui = lt._ui
    def _ui_compare(**kw):
        u = ui(**kw)
        u.instance.compare_traffic_tiers = True
        return u
    lt._ui = _ui_compare
    out = io.StringIO()
    try:
        from teccl.scheduler import solve_on_topology
        with contextlib.redirect_stdout(out):
            cmp = solve_on_topology(_ui_compare(reduce_relay=True), _dsl("mini_2gpu_2nic")).best_solver
    finally:
        lt._ui = ui
    lines = [l for l in out.getvalue().splitlines() if l.startswith("compare_traffic_tiers: ")]
    summaries = [l for l in lines if "gap reached" in l]
    assert len(summaries) == 2, lines
    assert "uplink (compared, dropped)" in summaries[0] and "scores switch_chain" in summaries[0]
    assert "switch_chain (configured, kept)" in summaries[1] and "scores uplink" in summaries[1]
    assert _tiers(cmp) == _tiers(base), (_tiers(cmp), _tiers(base))
    print("[5] compare_traffic_tiers: kept tiers", _tiers(cmp), "as without it")
    for l in summaries:
        print("   ", l)


if __name__ == "__main__":
    test_all()
    print("PASS")
