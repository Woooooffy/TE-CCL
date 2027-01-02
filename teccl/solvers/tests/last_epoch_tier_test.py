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
  [4] with reduce_traffic off the tier is not optimized. (lexicographic_test's _solve, used here,
      leaves the tier off unless asked; InstanceParams has it on by default.)
  [5] the multi-objective call for the tiers after makespan, solved to gap 0: each tier's value is
      its least with the tiers above it pinned (checked by solving them one by one here), and the
      log reports that value as its lower bound. Also with a single tier after makespan.
  [6] the traffic tier's search in an equivariant solve ends once it stalls, only in its own pass.

Run from the repo root (in the teccl env; `source ~/gurobi.sh` for the larger models):
    python -m teccl.solvers.tests.last_epoch_tier_test
"""
import random
import re
import time

import gurobipy as gp
from gurobipy import GRB

from teccl.input_data import TopologyParams
from teccl.solvers import lexicographic
from teccl.solvers.tests.lexicographic_test import _check_schedule, _dsl, _instances, _solve, _tiers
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
    plain = _solve(_probe(SlowGpuStar), reduce_last_epoch=False, **ui)
    tier = _solve(_probe(SlowGpuStar), reduce_last_epoch=True, **ui)
    assert _late(plain)[0] == 2 and _late(tier) == (2, 1), (_late(plain), _late(tier))
    assert _tiers(tier)["last_epoch"] == 1, _tiers(tier)
    _check_schedule(tier, "SlowGpuStar")
    print(f"  [1] slow-GPU star: 3 epochs, completions in the last {_late(plain)[1]} -> 1")


def test_instances():
    ran = 0
    for name, build, ui in _instances():
        try:
            plain = _solve(build, reduce_relay=True, reduce_last_epoch=False, **ui)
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
    plain = _solve(lambda: _dsl("mini_1gpu_1nic"), reduce_last_epoch=False, reduce_traffic=False)
    assert _tiers(f)["makespan"] == _tiers(plain)["makespan"]
    assert _tiers(f)["last_epoch"] == _late(f)[1], (_tiers(f), _late(f))
    print("  [4] reduce_traffic off: the tier is only read, not optimized")


def _least_values(f):
    """Every tier's least value with the tiers above it pinned at theirs, one solve per tier."""
    model, least = f.model, {}
    model.NumObj = 1
    model.Params.TimeLimit, model.Params.MIPGap = 60, 0.0
    model.Params.BestObjStop, model.Params.NoRelHeurTime = -GRB.INFINITY, 0
    for name, expr, _ in f.objective_tiers:
        model.setObjective(expr, GRB.MINIMIZE)
        model.optimize()
        assert model.Status == GRB.OPTIMAL, (name, model.Status)
        least[name] = expr.getValue()
        model.addConstr(expr <= least[name] + 1e-6)
    return least


def test_one_call():
    gap, log = lexicographic.LAST_TIER_MIP_GAP, lexicographic._log
    ladder = lexicographic.equivariance.ladder
    # Among equivariant schedules the least traffic can be more: 14 against 13 on mini_1gpu_1nic.
    lexicographic.equivariance.ladder = lambda f: ([], "off")
    lines = []
    lexicographic.LAST_TIER_MIP_GAP = 0.0
    lexicographic._log = lambda _model, text: lines.append(text)
    star = dict(num_epochs=5, epoch_duration=1.0)
    mini = lambda: _dsl("mini_1gpu_1nic")
    try:
        for name, build, ui in (
                ("SlowGpuStar", _probe(SlowGpuStar), dict(star, reduce_last_epoch=True,
                                                          reduce_relay=True)),
                ("mini_1gpu_1nic", mini, dict(reduce_last_epoch=True, reduce_relay=True)),
                ("mini_1gpu_1nic, one later tier", mini, dict(reduce_last_epoch=False))):
            lines.clear()
            f = _solve(build, **ui)
            _check_schedule(f, name)
            got = _tiers(f)
            for tier in list(got)[1:]:
                ends = [re.search(r"-> (\S+), at least (\S+?):? ?(?:gap|,)", l) for l in lines
                        if l.startswith(f"lexicographic: {tier} ") and " -> " in l]
                assert len(ends) == 1 and ends[0], (name, tier, lines)
                value, bound = map(float, ends[0].groups())
                assert abs(value - got[tier]) < 1e-3 and abs(bound - value) < 1e-3, (name, tier,
                                                                                    value, bound)
            least = _least_values(f)
            assert list(least) == list(got) and all(abs(least[n] - got[n]) < 1e-3 for n in got), \
                (name, got, least)
            print(f"  [5] {name}: every tier at its least, and reported so: {got}")
    finally:
        lexicographic.LAST_TIER_MIP_GAP, lexicographic._log = gap, log
        lexicographic.equivariance.ladder = ladder


def test_stalled_search():
    """A covering model Gurobi does not close, two objectives, 12 s of NoRel search each."""
    rng = random.Random(1)
    model = gp.Model()
    model.Params.OutputFlag = 0
    model.Params.Threads = 4
    x = [model.addVar(vtype="B") for _ in range(300)]
    for _ in range(250):
        model.addConstr(gp.quicksum(rng.sample(x, 12)) >= 3)
    model.NumObj = 2
    for i in range(2):
        model.setObjectiveN(gp.quicksum(rng.randint(1, 9) * v for v in x), i, priority=2 - i)
        model.Params.NoRelHeurTime, model.Params.TimeLimit = 12, 14
        model.getMultiobjEnv(i)
    model.Params.TimeLimit = 60       # the whole call's: the first pass runs into its own limit
    left = {}                         # pass -> when it left its NoRel search

    class Watched(lexicographic._StalledSearch):
        def __call__(self, m, where):
            super().__call__(m, where)
            if where == GRB.Callback.MIP and self.passes_done not in left:
                if m.cbGet(GRB.Callback.MIP_PHASE) == GRB.PHASE_MIP_NOREL:
                    began.setdefault(self.passes_done, time.time())
                elif self.passes_done in began:
                    left[self.passes_done] = time.time() - began[self.passes_done]

    began = {}
    model.optimize(Watched(1, 2.0))
    assert model.NumObjPasses == 2 and len(left) == 2, (model.NumObjPasses, left)
    assert left[0] > 11 and left[1] < 11, left
    print(f"  [6] a stall of 2 s ended the last pass's search after {left[1]:.0f} s; the pass "
          f"before it searched its {left[0]:.0f} s")


if __name__ == "__main__":
    print("last_epoch tier:")
    test_known_answer()
    test_instances()
    test_one_epoch()
    test_off()
    test_one_call()
    test_stalled_search()
    print("last_epoch tier tests OK")
