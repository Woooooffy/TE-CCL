"""
The last_epoch tier (InstanceParams.reduce_last_epoch; MILPFormulation.last_epoch_tier): among
schedules of the same makespan, the one with the fewest demands completing in the last epoch.

  [1] a star with one slow GPU, where the answer is known: GPU 0 takes in one chunk an epoch, so its
      three arrivals fill epochs 0-2, and everyone else can be done before epoch 2. The tier is 1.
  [2] on lexicographic_test's instances (switch copy, two pace classes, a reduction's dual): the
      finish epoch is unchanged, the tier's value is the number of completions in the last epoch
      counted off the schedule, it is no larger than without the tier, the tiers after it do not
      raise it, and the schedule passes milp_trace_test's validator.
  [3] a one-epoch schedule has no such tier, and the tiers after it still run with their own limits.
  [4] off (the default), the tier list is what it was; with reduce_traffic off it is not optimized.
  [5] tiers_in_one_call: one multi-objective call for the tiers after makespan and one call per tier
      reach the same values (solved to gap 0).

Run from the repo root (in the teccl env; `source ~/gurobi.sh` for the larger models):
    python -m teccl.solvers.last_epoch_tier_test
"""
from teccl.input_data import TopologyParams
from teccl.solvers import lexicographic
from teccl.solvers.lexicographic_test import _check_schedule, _dsl, _instances, _solve, _tiers
from teccl.topologies.objective_probes import _ProbeTopology


class SlowGpuStar(_ProbeTopology):
    """GPUs 0-3 on switch 4; GPU 0's link carries one chunk an epoch, the others' three."""
    NUM_NODES = 5
    SWITCHES = [4]
    EDGES = {(0, 4): 1.0, (1, 4): 3.0, (2, 4): 3.0, (3, 4): 3.0}


class Pair(_ProbeTopology):
    """Two GPUs on a switch: an AllGather takes one epoch."""
    NUM_NODES = 3
    SWITCHES = [2]
    EDGES = {(0, 2): 1.0, (1, 2): 1.0}


def _probe(cls):
    return lambda: cls(TopologyParams(name=cls.__name__, chunk_size=1))


def _late(f):
    """(finish epoch, demands completing in it), counted off the solved schedule."""
    _flows, met, _buffers, _k = f.get_flows_buffer_demand()
    last = max(met.values())
    return last, sum(1 for k in met.values() if k == last)


def test_known_answer():
    ui = dict(num_epochs=5, epoch_duration=1.0)
    plain, tier = _solve(_probe(SlowGpuStar), **ui), _solve(_probe(SlowGpuStar),
                                                            reduce_last_epoch=True, **ui)
    assert _late(plain)[0] == 2 and _late(tier) == (2, 1), (_late(plain), _late(tier))
    assert _tiers(tier)["last_epoch"] == 1, _tiers(tier)
    _check_schedule(tier, "SlowGpuStar")
    print(f"  [1] slow-GPU star: 3 epochs, completions in the last {_late(plain)[1]} -> 1")


def test_instances():
    ran = 0
    for name, build, ui in _instances():
        try:
            plain = _solve(build, reduce_relay=True, **ui)
            tier = _solve(build, reduce_relay=True, reduce_last_epoch=True, **ui)
        except Exception as e:
            if "size-limited license" in str(e):
                print(f"  SKIPPED {name}: model too large for this Gurobi license")
                continue
            raise
        (k0, n0), (k1, n1) = _late(plain), _late(tier)
        assert [n for n, _, _ in plain.objective_tiers] == ["makespan", "host_relay",
                                                            "switch_chain"], name
        assert [n for n, _, _ in tier.objective_tiers] == ["makespan", "last_epoch", "host_relay",
                                                           "switch_chain"], name
        assert k0 == k1, f"{name}: the tier moved the finish epoch {k0} -> {k1}"
        assert n1 == round(_tiers(tier)["last_epoch"]) and n1 <= n0, (name, n0, n1, _tiers(tier))
        _check_schedule(tier, name)
        print(f"  [2] {name}: finish epoch {k1}, completions in it {n0} -> {n1}; {_tiers(tier)}")
        ran += 1
    assert ran, "every model was skipped"


def test_one_epoch():
    f = _solve(_probe(Pair), num_epochs=3, epoch_duration=1.0, reduce_relay=True,
               reduce_last_epoch=True, objective_tier_time_limit=[None, 0.01, None, None])
    assert _late(f)[0] == 0 and [n for n, _, _ in f.objective_tiers] == ["makespan", "host_relay",
                                                                         "switch_chain"]
    print("  [3] one-epoch schedule: no last_epoch tier")


def test_off():
    f = _solve(lambda: _dsl("mini_1gpu_1nic"), reduce_last_epoch=True, reduce_traffic=False)
    plain = _solve(lambda: _dsl("mini_1gpu_1nic"), reduce_traffic=False)
    assert _tiers(f)["makespan"] == _tiers(plain)["makespan"]
    assert _tiers(f)["last_epoch"] == _late(f)[1], (_tiers(f), _late(f))
    print("  [4] reduce_traffic off: the tier is only read, not optimized")


def test_one_call():
    calls, real = [], lexicographic._tiers_in_one_call
    gap = lexicographic.LAST_TIER_MIP_GAP

    def counted(*args):
        calls.append(1)
        return real(*args)

    lexicographic._tiers_in_one_call = counted
    lexicographic.LAST_TIER_MIP_GAP = 0.0
    try:
        for name, build in (("SlowGpuStar", _probe(SlowGpuStar)),
                            ("mini_1gpu_1nic", lambda: _dsl("mini_1gpu_1nic"))):
            ui = dict(reduce_relay=True, reduce_last_epoch=True)
            if name == "SlowGpuStar":
                ui.update(num_epochs=5, epoch_duration=1.0)
            one = _solve(build, **ui)
            assert len(calls) == 1, (name, calls)
            each = _solve(build, tiers_in_one_call=False, **ui)
            assert len(calls) == 1, f"{name}: tiers_in_one_call off still made the one call"
            calls.clear()
            a, b = _tiers(one), _tiers(each)
            assert list(a) == list(b) and all(abs(a[n] - b[n]) < 1e-3 for n in a), (name, a, b)
            _check_schedule(one, name)
            print(f"  [5] {name}: one call and one call per tier agree: {a}")
    finally:
        lexicographic._tiers_in_one_call = real
        lexicographic.LAST_TIER_MIP_GAP = gap


if __name__ == "__main__":
    print("last_epoch tier:")
    test_known_answer()
    test_instances()
    test_one_epoch()
    test_off()
    test_one_call()
    print("last_epoch tier tests OK")
