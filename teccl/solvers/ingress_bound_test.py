"""
The makespan tier's ingress bound (MILPFormulation.ingress_earliest_epoch): the epochs before the
first one by whose end every destination's in-links could have landed all it demands are fixed as
not done. The bound must be EXACT -- remove no schedule -- so on every lexicographic_test model:

  [1] the earliest epoch is at most the epoch the solved schedule finishes in;
  [2] the makespan solve finishes in the same epoch with the bound as without it (bound forced 0);
  [3] the makespan tier stops at its floor -(num_epochs - earliest) whenever the schedule meets it.
  [4] with the horizon at the earliest finish (mini_1gpu_1nic, 2 epochs), the makespan solve is a
      pure feasibility search (lexicographic.feasibility_tier): it still finishes in that epoch,
      and its solve gets NOREL_SHARE_OF_LIMIT of its limit as NoRel search and no cuts, while a
      later tier's solve gets cuts back.
  [5] an in-link with several pace classes and beta 0 is bounded too (rows summed, see
      ingress_landing_bound): the FASTEST_LINK and reduce-scatter models get a nonzero bound.

Models over the size-limited Gurobi license are SKIPPED (`source ~/gurobi.sh` first for all).
Run from the repo root (in the teccl env):
    python -m teccl.solvers.ingress_bound_test
"""
import contextlib
import io

from teccl.solvers import lexicographic
from teccl.solvers.lexicographic_test import _dsl, _instances, _solve, _tiers, _ui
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
        if "pace classes" in name or "RS" in name:
            assert earliest > 0, f"{name}: its multi-class beta-0 in-links were not bounded"
        print(f"  {name}: {fixed.num_epochs} epochs, ingress bound {earliest}, finishes in epoch "
              f"{finish} (same without the bound); makespan {_tiers(fixed)['makespan']:g}, "
              f"floor {floor}")
        ran += 1
    assert ran, "every model was skipped"
    assert bound_used, "no model exercised a nonzero ingress bound"


def test_feasibility_tier():
    from teccl.scheduler import solve_on_topology
    ui = _ui(num_epochs=2, reduce_traffic=False)
    ui.gurobi.time_limit = 0.05                 # hours; the floor stop ends it in well under that
    with contextlib.redirect_stdout(io.StringIO()):
        f = solve_on_topology(ui, _dsl("mini_1gpu_1nic")).best_solver
    assert f.makespan_earliest == f.num_epochs - 1 == 1, (f.makespan_earliest, f.num_epochs)
    assert lexicographic.feasibility_tier(f)
    assert f.find_demand_satisfied_k() == 1 and abs(_tiers(f)["makespan"] + 1) < 0.5, _tiers(f)

    model, expr = f.model, f.objective_tiers[0][1]
    with contextlib.redirect_stdout(io.StringIO()):
        text = lexicographic._tier_params(model, expr, None, 100.0, after_makespan=False,
                                           last=False, feasibility=True)
    assert model.Params.Cuts == lexicographic.FEASIBILITY_CUTS == 0, model.Params.Cuts
    assert abs(model.Params.NoRelHeurTime - lexicographic.NOREL_SHARE_OF_LIMIT * 100.0) < 1e-6
    assert model.Params.BestObjStop == -1, model.Params.BestObjStop
    lexicographic._tier_params(model, f.objective_tiers[1][1], None, 100.0, after_makespan=True,
                                last=True)
    assert model.Params.Cuts == -1, "a later tier must get cuts back"

    # The same model as an epoch probe (the scheduler's horizon search): no NoRel search, which could
    # only delay the proof that a horizon is too short, and default cuts.
    ui = _ui(num_epochs=2)
    ui.gurobi.solution_limit = 1
    with contextlib.redirect_stdout(io.StringIO()):
        probe = solve_on_topology(ui, _dsl("mini_1gpu_1nic")).best_solver
    assert lexicographic.epoch_probe(probe.model) and not lexicographic.epoch_probe(model)
    assert probe.model.Params.NoRelHeurTime == 0 and probe.model.Params.Cuts == -1, \
        (probe.model.Params.NoRelHeurTime, probe.model.Params.Cuts)
    print(f"  mini_1gpu_1nic, 2 epochs: pure feasibility (earliest {f.makespan_earliest}), finishes "
          f"in epoch {f.find_demand_satisfied_k()}; tier-1 settings: {text}")


if __name__ == "__main__":
    print("makespan ingress bound:")
    test_all()
    test_feasibility_tier()
    print("ingress bound tests OK")
