"""
The makespan tier's ingress bound (MILPFormulation.ingress_earliest_epoch): the epochs before the
first one by whose end every destination's in-links could have landed all it demands are fixed as
not done. The bound must be EXACT -- remove no schedule -- so on every lexicographic_test model:

  [1] the earliest epoch is at most the epoch the solved schedule finishes in;
  [2] the makespan solve finishes in the same epoch with the bound as without it (bound forced 0);
  [3] the makespan tier stops at its floor -(num_epochs - earliest) whenever the schedule meets it.

Models over the size-limited Gurobi license are SKIPPED (`source ~/gurobi.sh` first for all).
Run from the repo root (in the teccl env):
    python -m teccl.solvers.ingress_bound_test
"""
from teccl.solvers.lexicographic_test import _instances, _solve, _tiers
from teccl.solvers.milp_formulation import MILPFormulation


def _without_bound(build, **ui):
    original = MILPFormulation.ingress_earliest_epoch
    MILPFormulation.ingress_earliest_epoch = lambda self: 0
    try:
        return _solve(build, **ui)
    finally:
        MILPFormulation.ingress_earliest_epoch = original


def test_all():
    ran = bound_used = 0
    for name, build, ui in _instances():
        try:
            fixed = _solve(build, reduce_traffic=False, **ui)
        except Exception as e:
            if "size-limited license" in str(e):
                print(f"  SKIPPED {name}: model too large for this Gurobi license")
                continue
            raise
        free = _without_bound(build, reduce_traffic=False, **ui)
        earliest = fixed.makespan_earliest
        finish = fixed.find_demand_satisfied_k()
        assert earliest <= finish, f"{name}: ingress bound {earliest} past the finish {finish}"
        assert finish == free.find_demand_satisfied_k(), \
            f"{name}: the bound moved the finish epoch ({finish} vs " \
            f"{free.find_demand_satisfied_k()})"
        # The horizon is searched per run (num_epochs -1) and may differ between the two, so the
        # tier VALUES differ by it; each must still read its own finish epoch.
        for x in (fixed, free):
            assert abs(_tiers(x)["makespan"] + (x.num_epochs - finish)) < 0.5, \
                (name, x.num_epochs, finish, _tiers(x))
        floor = -(fixed.num_epochs - earliest)
        if finish == earliest:
            assert abs(_tiers(fixed)["makespan"] - floor) < 0.5, (name, _tiers(fixed), floor)
        bound_used += earliest > 0
        print(f"  {name}: {fixed.num_epochs} epochs, ingress bound {earliest}, finishes in epoch "
              f"{finish} (same without the bound); makespan {_tiers(fixed)['makespan']:g}, "
              f"floor {floor}")
        ran += 1
    assert ran, "every model was skipped"
    assert bound_used, "no model exercised a nonzero ingress bound"


if __name__ == "__main__":
    print("makespan ingress bound:")
    test_all()
    print("ingress bound tests OK")
