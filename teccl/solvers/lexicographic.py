"""
ObjectiveType.LEXICOGRAPHIC for the MILP: makespan in one Gurobi call, every tier after it in a
second, multi-objective call.

The MILP's tiers are makespan > last_epoch > host_relay > switch_chain, with last_epoch only when
InstanceParams.reduce_last_epoch is on and without host_relay when InstanceParams.reduce_relay is
off (MILPFormulation.hierarchical_objective_tiers).
Makespan is a call of its own because it is searched differently: restricted to equivariant
schedules first, with its own stops, and what follows depends on its answer (solve_lexicographic).
A multi-objective call for all of them, makespan included, was dropped earlier: its last pass hung
in concurrent LP on the 256-GPU model. The call for the later tiers uses barrier alone
(LAST_TIER_METHOD), which is what ended that hang when the tiers were solved one call each:

  1. Tier 0 (makespan): one MIP solve to the run's gap, with the same pre-root search and floor
     stop as every tier (below; not the last-tier gap or method). The first tier has no previous
     solution to start the search from, but NoRel needs none: on pod_tapered_256gpu the 256-GPU
     AllGather found no incumbent in 6 h (0.31 s epochs, 450K nodes) or never left a root LP
     whose crossover ran 5.9 h (SLOWEST_LINK), and no heuristic ran before the root in either.
     Before that, the makespan tier is solved RESTRICTED TO EQUIVARIANT SCHEDULES, one rung per
     group of the instance's symmetry ladder (teccl/solvers/equivariance.py: every source does
     what the first source does, moved by a symmetry of the instance, in the same epochs;
     _equivariant_rungs). A rung that reaches the tier's floor ends the solve -- its schedule is
     optimal for the unrestricted model too -- and the later tiers keep its restriction: they
     solve the rung's quotient model (teccl/solvers/quotient.py: every orbit one column), so their
     values are optimal among equivariant schedules and their bounds bound that restriction. (On
     pod256 b = 1 and rail256 half-GB the unrestricted tiers explored 0 branch-and-bound nodes in
     900 s; restricted, host_relay reached its optimum on all four runs.) A rung that is
     infeasible, or finds nothing at the floor, gives way to the next smaller group and then to
     the unrestricted model, which starts from the best schedule found on the way; a rung that
     runs out of its time with nothing keeps searching with the rest of the run. An epoch probe
     takes any rung schedule, and never sees a rung's INFEASIBLE. On pod_tapered_256gpu b4 the
     order-32 rung reaches the floor in seconds with and without switch copies, where the
     unrestricted solve took 704 s and never reached it.
     last_epoch depends on the epoch this solve finishes in, so its expression is built here,
     between the two steps (MILPFormulation.last_epoch_tier).
  2. Every later tier, unless InstanceParams.reduce_traffic is off: the tier above is PINNED at
     its value (a row, expr <= value + max(rel_tol * |value|, 1e-6), as Gurobi's own reltol),
     the tier is installed as THE objective, and the previous tier's solution is the start.
     By default Gurobi does this inside one multi-objective call (_tiers_in_one_call): makespan is
     pinned by a row, and each pass keeps the values of the passes before it. With
     InstanceParams.tiers_in_one_call off, or compare_traffic_tiers on, it is one call per tier.
     The settings below are the same either way, except that one call has to fix every tier's
     LP-relaxation bound up front, with only makespan pinned: still a true bound, but a weaker
     one for the tiers after the first.
  Every tier's solve gets (_tier_params):
       - a pre-root NoRel search (Gurobi's only heuristic before the root LP), which on large
         coarse levels does all the useful work -- the root LP of rail 256-GPU b4 gives the
         trivial bound 64 and its cut loop has never improved an incumbent;
       - a stop the moment an incumbent reaches the tier's FLOOR (BestObjStop), its value with
         every variable at the bound its coefficient prefers (bound_floor): a true lower bound,
         so a schedule there is optimal. For a COST tier (no negative coefficient: switch_chain)
         it is 0; for makespan it is -(num_epochs - makespan_lower_bound), because the
         indicators the link counts rule out are fixed at 0 (makespan_tier);
       - a PURE-FEASIBILITY makespan solve (feasibility_tier: the earliest finish epoch is the
         horizon's last, so every schedule is at the floor and the first one found is optimal)
         gives the NoRel search NOREL_SHARE_OF_LIMIT of its limit and turns cuts off. Its bound
         is the floor from the start, so cuts cannot move it: on pod_tapered_256gpu b2 (earliest
         15 of 16) the root cut loop took 5.6 h (barrier root) and 4.4 h (dual simplex root) of a
         6 h run with no incumbent, while the 600 s NoRel search was still cutting its phase-1
         infeasibility (781 -> 230) when its budget ran out;
       - a makespan solve with ROOM ABOVE ITS FLOOR (the horizon runs past the link counts'
         earliest finish, so schedules of several lengths exist) searches in two steps
         (_first_schedule_then_branch): first the NoRel search, with NOREL_SHARE_OF_LIMIT of the
         limit, until its first schedule; then, from that schedule, the root LP, cuts and
         branch-and-bound for the rest of the limit, with no NoRel search. The first tier has no
         schedule to start from, and only NoRel finds one on the large coarse levels: on
         pod_tapered_256gpu b4 without switch copies (num_epochs 10, earliest finish 7) a 64 s
         search left phase-1 infeasibility at 51, and the root and 1,873 nodes after it found no
         schedule in 9,147 s, the bound at the floor throughout. Once a schedule is in hand, the
         root is what can prove the shorter horizons empty: on 4 pods x 2 racks x 2 hosts without
         copies (num_epochs 5, earliest 3) it proved 4 epochs impossible 13 s in, which a NoRel
         search left running to its budget cannot do;
       - an EPOCH PROBE (epoch_probe: the scheduler's search for a horizon, which asks for any
         schedule) gets neither: no NoRel search, default cuts. Many probes are of horizons too
         short for any schedule, and only the root can prove that. NoRel cannot, so it would spend
         its whole budget there: on dual_plane_spine_down the root proves them in 2-3 s;
       - every tier after makespan stops after LAST_TIER_TIME_LIMIT at the latest, with most of it
         for the pre-root search, and solves its root LP with barrier alone (LAST_TIER_METHOD):
         closing it only buys a certificate on a secondary cost. Gurobi has no bound until its
         root LP, after the pre-root search, so every such tier's LP relaxation is solved first
         (relaxation_bound; rounded up when the tier's objective is integral) and the search stops
         by itself (BestObjStop): the LAST one, which pins nothing for a later tier, within
         LAST_TIER_MIP_GAP of it; one before it (host_relay) AT it, where the incumbent is
         optimal. Without it the search ran its whole budget: on the 256-GPU pod and rail b4 with
         host_relay, switch_chain 810 s against incumbents within 5% of the optimum after 124 s
         and 669 s; on pod b4 without switch copies, host_relay 900 s against its optimum (1280,
         by the pod-entry count) after 52 s.
     objective_tier_time_limit (hours per tier) overrides a tier's limit, and the run's own time
     limit covers all tiers together. A tier the run has no time left for is skipped, and one that
     ends before Gurobi has even read its start gives that start back: the schedule in hand is
     never lost.

Large-neighbourhood search was tried as the traffic tier's improvement step (commits 98f9a4f,
8dd2f73) and dropped: on SyCCL 32-GPU it matched or nearly matched branch-and-bound (AllGather
234 vs 232, ReduceScatter 352 = 352), but on rail 256-GPU b4 it gained one unit in 600 s (255 ->
254). There every cell's in-links are ~97% used, so with the rest of the schedule fixed a freed
group of chunks can only reuse its own slots: small neighbourhoods were already optimal, and the
larger ones that had room (root bounds 236-239) could not finish their root LP in 30 s.
"""
import logging
import time
from typing import Optional

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from teccl.input_data import GurobiParams
from teccl.solvers import equivariance, quotient

# The last tier stops at this relative gap or after this many seconds, whichever comes first; a
# tier between makespan and it (host_relay) after as many seconds.
# Measured on the makespan > switch_chain tiers, 2026-11-28/29:
#   SyCCL 32-GPU AllGather / ReduceScatter: the gap fell below 10% about 170 s / 430 s into the
#     tier (AllGather at 238 against its final 232; ReduceScatter at its final 352), and the last
#     improvement of either came by about 320 s into the tier.
#   rail_optimized_256gpu_dual_plane b4: the bound is the trivial 64, so no gap below ~49% is
#     reachable and the time limit decides; the NoRel search is at ~240 after 810 s (~150 at
#     4000 s, 125 at 6430 s), and the flat finish moves by at most 2-3 fine epochs (~0.5%) across
#     those incumbents.
# Since 2026-12-15 the gap is 5%, not the 10% of those runs, and is measured from the tier's LP
# relaxation, solved first with at most RELAXATION_SHARE_OF_LIMIT of the tier's limit on top of it.
LAST_TIER_MIP_GAP = 0.05
LAST_TIER_TIME_LIMIT = 900.0
RELAXATION_SHARE_OF_LIMIT = 0.1
# A tier before the last (host_relay) also has its LP relaxation solved first, and stops AT it
# (rounded up when its objective is integral): an incumbent there is optimal. Its floor 0 is out of
# reach without switch copies: pod_tapered_256gpu b4 nocopy found 1280 relays, the optimum by the
# pod-entry count, after 52 s and searched on to the 900 s cap (2026-12-17).
INTEGRAL_BOUND_TOL = 1e-6
# Root-LP algorithm of the tiers after makespan while GurobiParams.method is automatic (-1): barrier
# alone. On rail_optimized_256gpu_dual_plane b4 concurrent LP (deterministic and not) proved the gap
# at ~1040 s ("Objective cutoff exceeded") and then sat in "Waiting for other threads to finish"
# until the 2 h cap, its threads blocked, not computing; barrier alone finished.
LAST_TIER_METHOD = 2
# Pre-root NoRel search: seconds per model nonzero. The makespan tier gets
# NOREL_SECONDS_PER_NZ per nonzero, at most NOREL_MAX_SECONDS, so the loss stays small next to the
# root LP it is racing when the search misses the floor. A later tier gets LAST_TIER_NOREL_
# SECONDS_PER_NZ per nonzero, at most NOREL_SHARE_OF_LIMIT of its own limit, and never less than
# the first rule: on rail 256-GPU b4 (6.5M nonzeros) that is 810 s of 900, where the search took
# 1317 -> 267 in its first 600 s and was still falling while the root LP never helped; on the
# SyCCL 32-GPU models (~0.1M nonzeros) it is ~100 s, leaving branch-and-bound its time (the SyCCL
# AllGather's last tier improved only there). A tier given an objective_tier_time_limit is one not
# expected to close, so its search gets NOREL_SHARE_OF_LIMIT of that limit.
NOREL_SECONDS_PER_NZ = 1e-4
NOREL_MAX_SECONDS = 600.0
LAST_TIER_NOREL_SECONDS_PER_NZ = 1e-3
NOREL_SHARE_OF_LIMIT = 0.9
# Cuts of a pure-feasibility makespan solve (feasibility_tier): off. Its bound is already the floor.
FEASIBILITY_CUTS = 0
# Time of each equivariant rung of the makespan solve (_equivariant_rungs): this share of what is
# left of the run, at least RUNG_MIN_SECONDS, at most half of it. On pod_tapered_256gpu b4 the
# order-32 rung needs 1.8 s (switch copy) and 13 s (without); a 6 h run gives a rung 18 min.
RUNG_SHARE = 0.05
RUNG_MIN_SECONDS = 60.0


def bound_floor(model: gp.Model, expr: gp.LinExpr) -> Optional[float]:
    """The least value expr can take within its variables' bounds: each term at the bound its
    coefficient prefers (lower bound for a positive coefficient, upper for a negative one), or None
    if one of those bounds is infinite. A true lower bound on the tier, so any schedule that reaches
    it is optimal. For a COST tier (no negative coefficient) it is the all-at-lower-bound value."""
    size = expr.size()
    if size == 0:
        return float(expr.getConstant())
    variables = [expr.getVar(t) for t in range(size)]
    coeffs = np.array([expr.getCoeff(t) for t in range(size)])
    bounds = np.where(coeffs >= 0, np.array(model.getAttr("LB", variables)),
                      np.array(model.getAttr("UB", variables)))
    if np.isinf(bounds).any() or (np.abs(bounds) >= GRB.INFINITY).any():
        return None
    return float(expr.getConstant() + coeffs @ bounds)


def solve_lexicographic(f) -> int:
    """Solve f.objective_tiers (apply_objective) one tier at a time; see the module docstring.
    Sets f.objective_tier_values to [(name, value)] of the final schedule. Returns the status of
    the last solve."""
    model = f.model
    instance = f.user_input.instance
    tiers = f.objective_tiers
    limits = list(instance.objective_tier_time_limit or [])
    limits += [None] * (len(tiers) - len(limits))
    run_limit = model.Params.TimeLimit
    start = time.time()

    def remaining() -> float:
        return max(0.0, run_limit - (time.time() - start))

    layered = getattr(f, "switch_level", None) is not None
    if hasattr(f, "loop_rule"):
        _log(model, f"switch loops: {f.loop_rule()}")
    name, expr, _ = tiers[0]
    model.update()                    # NumNZs and the bounds bound_floor reads
    earliest = getattr(f, "makespan_earliest", None)
    probe = epoch_probe(model)
    feasibility = feasibility_tier(f) and not probe
    floor = bound_floor(model, expr)
    two_step = earliest is not None and not feasibility and not probe
    head = (f"lexicographic: tier 1 ({name})"
            + (f", earliest finish epoch {earliest} by link counts "
               f"(ingress {f.makespan_bound_counts[0]}, egress {f.makespan_bound_counts[1]})"
               if earliest else "")
            + (" = the horizon's last, so a pure feasibility search" if feasibility else ""))

    def tier_params(budget: float, m: Optional[gp.Model] = None,
                    e: Optional[gp.LinExpr] = None) -> str:
        return _tier_params(model if m is None else m, expr if e is None else e, limits[0],
                            budget, after_makespan=False,
                            last=len(tiers) == 1, feasibility=feasibility, probe=probe,
                            two_step=two_step)

    certified, eqv_start = _equivariant_rungs(f, model, expr, floor, probe, two_step, head,
                                          tier_params, remaining)
    if not certified:
        if eqv_start is not None:
            model.setAttr("Start", eqv_start[0], eqv_start[1])
        _log(model, head + ", " + tier_params(remaining()))
        if two_step:
            _first_schedule_then_branch(model, expr)
        else:
            model.optimize()
        if model.SolCount == 0 and eqv_start is not None:   # out of time before reading the start
            _load_start(model, eqv_start[0], eqv_start[1])
    status = model.Status
    if model.SolCount == 0:
        if layered and status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            _log(model, "lexicographic: no schedule in this horizon without a same-epoch path that "
                        "goes down and then up or sideways again (switch_levels.py)")
        f.objective_tier_values = []
        return status
    if layered and floor is not None and expr.getValue() > floor + 0.5:
        _log(model, f"lexicographic: {name} {expr.getValue():g} is above its floor {floor:g}; a "
                    f"same-epoch path that goes down and then up or sideways again, which the loop "
                    f"rule leaves out (switch_levels.py), might do better")

    # last_epoch is written for the epoch this schedule finishes in. The original model holds the
    # schedule even when a rung's quotient found it, and the expression only names its variables, so
    # the quotient below maps it like any other tier's.
    for index, (name, tier, tol) in enumerate(tiers):
        if tier is None:
            built = f.last_epoch_tier()
            if built is None:
                _log(model, f"lexicographic: the schedule is one epoch long, no {name} tier")
                del limits[index]
            tiers = (tiers[:index] + ([] if built is None else [(name, built, tol)])
                     + tiers[index + 1:])
            f.objective_tiers = tiers
            f.objective_tier_names = [n for n, _, _ in tiers]
            break

    # The traffic tiers keep the certified rung's restriction: they go on solving its quotient
    # (quotient.py), which holds its schedule, so Gurobi never presolves the original plus its
    # ties; when the rung had no quotient, its tie rows stay in the original.
    original, original_tiers = model, tiers
    quot = getattr(f, "equivariance_quotient", None)
    f.equivariance_quotient = None
    traffic = len(tiers) > 1 and instance.reduce_traffic and not probe and remaining() > 0
    # InstanceParams.compare_traffic_tiers: the last tier is also solved with each other traffic
    # objective, from the same start and pins, before the configured one (compare_last_tier).
    alts = (list(getattr(f, "traffic_alternatives", None) or [])
            if instance.compare_traffic_tiers else [])
    if quot is not None and traffic:
        model = quot.model
        tiers = [(n, quot.expr(e), tol) for n, e, tol in tiers]
        alts = [(n, quot.expr(e)) for n, e in alts]
        _log(model, f"equivariance: traffic tiers on the certified rung's quotient model; they are "
                    f"solved among equivariant schedules and their bounds bound that restriction")
    elif quot is not None:
        quot.model.dispose()
        quot = None
    moved = False                         # whether a traffic tier solved on the quotient

    one_call = traffic and instance.tiers_in_one_call and not alts and len(tiers) > 2
    if one_call:
        rows = getattr(f, "equivariance_rows", None)
        if quot is None and rows:
            for name, _, _ in tiers[1:]:
                _log(model, f"equivariance: {len(rows)} tie rows kept, {name} is solved among "
                            f"equivariant schedules; its bounds bound that restriction")
        status = _tiers_in_one_call(model, tiers, limits, remaining)
        moved = quot is not None
    for index in range(1, 1 if one_call else len(tiers)):
        if not instance.reduce_traffic:
            _log(model, f"lexicographic: reduce_traffic off, tiers after {tiers[0][0]} not "
                        f"optimized")
            break
        if probe:                         # any schedule will do
            _log(model, f"lexicographic: SolutionLimit {model.Params.SolutionLimit}, tiers after "
                        f"{tiers[0][0]} not optimized")
            break
        if remaining() <= 0:
            _log(model, f"lexicographic: time limit reached, tiers after {tiers[index - 1][0]} not "
                        f"optimized")
            break
        # Read everything off the solution first: any change to the model discards it.
        all_vars = model.getVars()
        x = model.getAttr("X", all_vars)
        prev_name, prev_expr, prev_tol = tiers[index - 1]
        prev_value = prev_expr.getValue()
        name, expr, _ = tiers[index]
        start_value = expr.getValue()
        rows = getattr(f, "equivariance_rows", None)
        if quot is None and rows:
            _log(model, f"equivariance: {len(rows)} tie rows kept, {name} is solved among "
                        f"equivariant schedules; its bounds bound that restriction")
        model.addConstr(prev_expr <= prev_value + max(prev_tol * abs(prev_value), 1e-6),
                        name=f"lex_pin_{prev_name}")
        last = index == len(tiers) - 1
        compare = last and bool(alts)
        if compare:
            for alt_name, alt_expr in alts:
                compare_last_tier(model, alt_name, alt_expr, name, expr, all_vars, x,
                                  limits[index], remaining)
            model.reset(0)
        model.setObjective(expr)
        model.update()
        began = time.time()
        bound = relaxation_bound(model, RELAXATION_SHARE_OF_LIMIT * min(
            remaining(), _hours(limits[index], LAST_TIER_TIME_LIMIT)))
        integral = _integral(model, expr)
        if bound is not None and integral:
            bound = float(np.ceil(bound - INTEGRAL_BOUND_TOL))
        _log(model, f"lexicographic: {name} is at least "
                    + ("unknown" if bound is None else f"{bound:g}")
                    + f" (LP relaxation{', rounded up' if integral else ''}, "
                    + f"{time.time() - began:.0f} s)")
        model.setAttr("Start", all_vars, x)
        _log(model, f"lexicographic: tier {index + 1} ({name}), {prev_name} pinned at "
                    f"{prev_value:g}, start {start_value:g}, "
                    + _tier_params(model, expr, limits[index], remaining(),
                                   after_makespan=True, last=last, bound=bound,
                                   integral=integral))
        trajectory = _Trajectory(start_value) if compare else None
        model.optimize(trajectory) if compare else model.optimize()
        moved = quot is not None
        if compare and model.SolCount > 0:
            _log(model, trajectory.summary(name, expr.getValue(), bound, "configured, kept",
                                           [(n, e.getValue()) for n, e in alts],
                                           _obj_bound(model)))
        status = model.Status
        if model.SolCount == 0:
            _log(model, f"lexicographic: {name} ended before reading its start (status {status}); "
                        f"keeping the schedule of the tier before")
            _load_start(model, all_vars, x)
            if model.SolCount == 0:      # cannot happen: x is feasible
                raise RuntimeError(f"lexicographic tier {name} lost its start schedule "
                                   f"(status {model.Status})")
            break
        if bound is not None and expr.getValue() > 0:
            value = expr.getValue()
            best = max(bound, model.ObjBound)
            _log(model, f"lexicographic: {name} {value:g}, at least {best:g}: gap "
                        f"{max(0.0, 1 - best / value):.1%}")

    if quot is not None and moved:        # the schedule back on the original's variables
        lifted = quot.lift(model.getAttr("X", quot.vars))
        found = [e.getValue() for _, e, _ in tiers]
        model, tiers = original, original_tiers
        began = time.time()
        # No time limit, as for every reload here: P y meets every original row, so the start is
        # taken as it is; a repair search would mean a bug, and the check below says so.
        _load_start(model, model.getVars(), lifted.tolist())
        if model.SolCount == 0:
            raise RuntimeError(f"lexicographic: the quotient's schedule is not a schedule of the "
                               f"original model (status {model.Status})")
        kept = [e.getValue() for _, e, _ in tiers]
        _log(model, f"equivariance: quotient schedule lifted to the original model "
                    f"({time.time() - began:.0f} s)"
                    + ("" if np.allclose(kept, found, rtol=1e-6, atol=1e-3) else
                       f"; WARNING its tier values {kept} differ from the quotient's {found}"))
    if quot is not None:
        model, tiers = original, original_tiers
        quot.model.dispose()

    f.objective_tier_values = [(n, e.getValue()) for n, e, _ in tiers]
    _log(model, "lexicographic: " + ", ".join(f"{n} {v:g}" for n, v in f.objective_tier_values) +
                f" after {time.time() - start:.0f} s")
    return status


class _Trajectory:
    """Gurobi callback for compare_traffic_tiers: every improving schedule of one solve, as
    (seconds into the solve, objective), from MIPSOL (NoRel's schedules included)."""

    GAPS = (0.30, 0.20, 0.15, 0.10, 0.05)

    def __init__(self, start_value: float) -> None:
        self.points = [(0.0, start_value)]

    def __call__(self, model: gp.Model, where: int) -> None:
        if where == GRB.Callback.MIPSOL:
            obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)
            if obj < self.points[-1][1] - 1e-6:
                self.points.append((model.cbGet(GRB.Callback.RUNTIME), obj))

    def summary(self, name: str, value: float, bound: Optional[float], role: str,
                others, obj_bound: Optional[float] = None) -> str:
        """One log line: the end value and gap, when each gap in GAPS was first reached (against
        the tier's LP relaxation, the same fixed bound for the whole solve), the improvements, and
        the schedule scored on the other objectives."""
        def gap(v):
            return max(0.0, 1 - bound / v) if bound is not None and v > 0 else float("nan")
        reached = []
        for g in self.GAPS:
            t = next((t for t, v in self.points if gap(v) <= g + 1e-12), None)
            reached.append(f"{g:.0%} " + ("never" if t is None else f"{t:.0f}s"))
        steps = " ".join(f"{t:.0f}s:{v:g}" for t, v in self.points)
        scored = ", ".join(f"{n} {v:g}" for n, v in others)
        return (f"compare_traffic_tiers: {name} ({role}): {value:g}, LP bound "
                + ("unknown" if bound is None else f"{bound:g}") + f", gap {gap(value):.1%}"
                + ("" if obj_bound is None else f" (branch-and-bound's bound {obj_bound:g})")
                + f"; gap reached: {', '.join(reached)}; improvements {steps}"
                + (f"; this schedule scores {scored}" if scored else ""))


def compare_last_tier(model: gp.Model, name: str, expr: gp.LinExpr, kept_name: str,
                      kept_expr: gp.LinExpr, all_vars, x, hours: Optional[float],
                      remaining) -> None:
    """InstanceParams.compare_traffic_tiers: solve the last tier with the objective `expr` in place
    of the configured `kept_expr`, from the same start x and under the same pins, with the same
    rules (LP relaxation first, then _tier_params as for a last tier), and log how its search went.
    Its schedule is dropped: the configured tier is solved after it, from x again."""
    model.reset(0)
    model.setObjective(expr)
    model.update()
    began = time.time()
    bound = relaxation_bound(model, RELAXATION_SHARE_OF_LIMIT * min(
        remaining(), _hours(hours, LAST_TIER_TIME_LIMIT)))
    integral = _integral(model, expr)
    if bound is not None and integral:
        bound = float(np.ceil(bound - INTEGRAL_BOUND_TOL))
    _log(model, f"compare_traffic_tiers: {name} is at least "
                + ("unknown" if bound is None else f"{bound:g}")
                + f" (LP relaxation, {time.time() - began:.0f} s)")
    model.setAttr("Start", all_vars, x)
    start_value = expr.getConstant() + sum(expr.getCoeff(i) * x[expr.getVar(i).index]
                                           for i in range(expr.size()))
    _log(model, f"compare_traffic_tiers: {name} in place of {kept_name}, start {start_value:g}, "
                + _tier_params(model, expr, hours, remaining(), after_makespan=True, last=True,
                               bound=bound, integral=integral))
    trajectory = _Trajectory(start_value)
    model.optimize(trajectory)
    if model.SolCount == 0:
        _log(model, f"compare_traffic_tiers: {name} ended before reading its start "
                    f"(status {model.Status})")
        return
    _log(model, trajectory.summary(name, expr.getValue(), bound, "compared, dropped",
                                   [(kept_name, kept_expr.getValue())], _obj_bound(model)))


def _obj_bound(model: gp.Model) -> Optional[float]:
    """The solve's best bound, or None where it has none (stopped before its root LP)."""
    try:
        b = model.ObjBound
    except gp.GurobiError:
        return None
    return b if np.isfinite(b) else None


def _equivariant_rungs(f, model: gp.Model, expr: gp.LinExpr, floor: Optional[float], probe: bool,
                       two_step: bool, head: str, tier_params, remaining):
    """The makespan solve restricted to equivariant schedules (teccl/solvers/equivariance.py), one
    RUNG per group of the ladder, largest group first. Each rung solves the QUOTIENT (quotient.py:
    every orbit one column, a row's images merged), not the original plus tie rows; when the
    quotient cannot be built, the rung adds the tie rows to the original as before.

    A rung that reaches the tier's floor ends the ladder: its schedule is optimal for the
    unrestricted model too (and in an epoch probe any schedule answers the question). Its schedule
    is lifted onto the original, which stays unrestricted, and its quotient is kept in
    f.equivariance_quotient (with its rows path: the rows in f.equivariance_rows) for the traffic
    tiers, which keep the restriction. A rung that is INFEASIBLE, or finds a schedule above the
    floor, gives way to the next, smaller group, and after the last to the unrestricted model; the
    best schedule found on the way is the start of the solves after it (a schedule of a larger
    group is one of every smaller group). Each rung gets RUNG_SHARE of what is left of the run, at
    least RUNG_MIN_SECONDS and at most half of it; a rung that runs out of it with no schedule and
    no proof of infeasibility keeps searching with the rest of the run instead of giving way
    (except in an epoch probe). Returns (certified, start) with start = (variables,
    values) or None."""
    ladder, text = equivariance.ladder(f)
    _log(model, f"equivariance: {text}")
    all_vars = model.getVars() if ladder else []
    start = None                      # (values of the original's variables, makespan value)
    for r, group in enumerate(ladder):
        budget = min(0.5 * remaining(), max(RUNG_MIN_SECONDS, RUNG_SHARE * remaining()))
        if budget < 1:
            break
        began = time.time()
        classes, zero = equivariance.tie_classes(f, group)
        quot, why = quotient.build(model, classes, zero)
        rows = None
        if quot is not None:
            work, work_expr = quot.model, quot.expr(expr)
            if start is not None:
                work.setAttr("Start", quot.vars, quot.restrict(start[0]).tolist())
            what = f"quotient model {quot.summary}"
        else:
            rows = equivariance.add_rows(f, group)
            work, work_expr = model, expr
            if start is not None:
                work.setAttr("Start", all_vars, start[0])
            what = f"no quotient model ({why}), {len(rows)} tie rows on the original"
        _log(model, f"{head}, equivariant rung {r + 1} of {len(ladder)} (group {group.describe()}; "
                    f"{what}), " + tier_params(budget, work, work_expr))
        if two_step:
            _first_schedule_then_branch(work, work_expr)
        else:
            work.optimize()
        # Out of time with no schedule is a search that ran short, not a dead group: the smaller
        # rungs are larger models and the unrestricted one larger still, and at the sizes where
        # this happens none of them has ever found a schedule (pod256 b = 1 nocopy, 2026-12-19:
        # rung 1 none in 1118 s where it had found one in 606 s and 688 s; rungs 2 and 3 none in
        # ~1000 s each; the unrestricted model none in 18414 s). So the rung keeps searching with
        # the rest of the run; only INFEASIBLE gives way. An epoch probe still gives way: its
        # horizon search needs an answer within the probe's limit.
        if (work.SolCount == 0 and work.Status not in (GRB.INFEASIBLE, GRB.INF_OR_UNBD)
                and not probe and remaining() >= 1):
            _log(model, f"equivariance: rung {r + 1}: no schedule after {time.time() - began:.1f} s"
                        f", not proven infeasible, so it keeps searching with the rest of the run, "
                        + tier_params(remaining(), work, work_expr))
            if two_step:
                _first_schedule_then_branch(work, work_expr)
            else:
                work.optimize()
        seconds = time.time() - began
        values = None
        if work.SolCount > 0:
            value = work_expr.getValue()
            values = (quot.lift(work.getAttr("X", quot.vars)).tolist() if quot is not None
                      else work.getAttr("X", all_vars))
            if probe or (floor is not None and value <= floor + 1e-6):
                why = ("any schedule answers an epoch probe" if probe else
                       f"= the floor {floor:g}, so optimal without the restriction too")
                _log(model, f"equivariance: rung {r + 1} schedule {value:g} after {seconds:.1f} s, "
                            f"{why}")
                if quot is not None:
                    loaded = time.time()
                    _load_start(model, all_vars, values)
                    if model.SolCount == 0:      # cannot happen: P y meets every original row
                        raise RuntimeError(f"lexicographic: rung {r + 1}'s schedule is not a "
                                           f"schedule of the original model (status "
                                           f"{model.Status})")
                    _log(model, f"equivariance: rung {r + 1} schedule lifted to the original "
                                f"model ({time.time() - loaded:.0f} s)")
                f.equivariance_quotient = quot
                f.equivariance_rows = rows
                return True, None
            if start is None or value < start[1]:
                start = (values, value)
            outcome = f"schedule {value:g}, above the floor {floor}"
        elif work.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            outcome = "infeasible"
        else:
            outcome = f"no schedule (status {work.Status})"
        spent = values is None and outcome != "infeasible" and not probe
        _log(model, f"equivariance: rung {r + 1}: {outcome} after {seconds:.1f} s; "
                    + ("the run's time is spent" if spent else
                       "next rung" if r + 1 < len(ladder) else "unrestricted model next"))
        if quot is not None:
            quot.model.dispose()
        else:
            equivariance.remove_rows(model, rows)
        if spent:                         # the run's time went to this rung
            break
    return False, ((all_vars, start[0]) if start else None)


def _stop_at_first_schedule(model: gp.Model, where: int) -> None:
    """Gurobi callback: end the solve at its first schedule (NoRel's included)."""
    if where == GRB.Callback.MIPSOL:
        model.terminate()


def _first_schedule_then_branch(model: gp.Model, expr: gp.LinExpr) -> None:
    """The makespan solve with room above its floor (module docstring): the NoRel search _tier_
    params set up, ended at its first schedule, then the root and branch-and-bound from that
    schedule with what is left of the limit and no NoRel search."""
    limit = model.Params.TimeLimit
    began = time.time()
    model.optimize(_stop_at_first_schedule)
    left = limit - (time.time() - began)
    if model.Status != GRB.INTERRUPTED or model.SolCount == 0 or left <= 0:
        return                      # at the floor (BestObjStop), out of time, or no schedule
    all_vars = model.getVars()
    x = model.getAttr("X", all_vars)
    _log(model, f"lexicographic: first schedule {expr.getValue():g} after "
                f"{time.time() - began:.0f} s; root and branch-and-bound from it, {left:.0f} s, "
                f"no NoRel search")
    model.Params.TimeLimit = left
    model.Params.NoRelHeurTime = 0
    model.setAttr("Start", all_vars, x)
    model.optimize()
    if model.SolCount == 0:         # ended before reading the start: keep the schedule in hand
        _load_start(model, all_vars, x)


def relaxation_bound(model: gp.Model, limit: float) -> Optional[float]:
    """The value of the model's LP relaxation, a lower bound on its objective, or None if barrier
    does not finish in `limit` seconds."""
    relaxed = model.relax()
    try:
        relaxed.Params.Method = LAST_TIER_METHOD
        relaxed.Params.Crossover = 0            # the value is enough, no basis
        relaxed.Params.TimeLimit = limit
        relaxed.optimize()
        return relaxed.ObjVal if relaxed.Status == GRB.OPTIMAL else None
    finally:
        relaxed.dispose()


def _tiers_in_one_call(model: gp.Model, tiers, limits, remaining) -> int:
    """Solve tiers[1:] in one Gurobi multi-objective call, from the schedule the model holds, whose
    makespan (tiers[0]) is pinned by a row. Pass i is tiers[i + 1]. Returns the call's status.

    Each pass has its own settings: _tier_params writes them on the model and getMultiobjEnv copies
    the model's settings at that moment into the pass's environment. The bound a pass stops at is
    its tier's LP relaxation with makespan pinned. The tiers between are not pinned yet when it is
    computed, so it can only be too low, which costs time and never a better schedule."""
    all_vars = model.getVars()
    x = model.getAttr("X", all_vars)
    name0, expr0, tol0 = tiers[0]
    value0 = expr0.getValue()
    later = tiers[1:]
    starts = [expr.getValue() for _, expr, _ in later]
    model.addConstr(expr0 <= value0 + max(tol0 * abs(value0), 1e-6), name=f"lex_pin_{name0}")
    bounds = []
    for (name, expr, _), hours in zip(later, limits[1:]):
        model.setObjective(expr)
        model.update()
        began = time.time()
        bound = relaxation_bound(model, RELAXATION_SHARE_OF_LIMIT * min(
            remaining(), _hours(hours, LAST_TIER_TIME_LIMIT)))
        integral = _integral(model, expr)
        if bound is not None and integral:
            bound = float(np.ceil(bound - INTEGRAL_BOUND_TOL))
        bounds.append((bound, integral))
        _log(model, f"lexicographic: {name} is at least "
                    + ("unknown" if bound is None else f"{bound:g}")
                    + f" with {name0} pinned (LP relaxation{', rounded up' if integral else ''}, "
                    + f"{time.time() - began:.0f} s)")
    model.ModelSense = GRB.MINIMIZE
    model.NumObj = len(later)
    for i, (name, expr, tol) in enumerate(later):
        model.setObjectiveN(expr, index=i, priority=len(later) - i, abstol=1e-6, reltol=tol,
                            name=name)
    model.update()
    model.setAttr("Start", all_vars, x)
    for i, (name, expr, _) in enumerate(later):
        bound, integral = bounds[i]
        text = _tier_params(model, expr, limits[i + 1], remaining(), after_makespan=True,
                            last=i == len(later) - 1, bound=bound, integral=integral)
        model.getMultiobjEnv(i)                    # copies what _tier_params just set
        _log(model, f"lexicographic: pass {i + 1} of {len(later)} ({name}), start {starts[i]:g}, "
                    + text)
    model.Params.BestObjStop = -GRB.INFINITY
    model.Params.TimeLimit = remaining()           # the whole call's; each pass has its own
    began = time.time()
    ends = []

    def on_pass(_model, where):
        if where == GRB.Callback.MULTIOBJ:
            ends.append(time.time() - began)

    model.optimize(on_pass)
    status = model.Status
    model.discardMultiobjEnvs()
    if model.SolCount == 0:
        _log(model, f"lexicographic: the tiers after {name0} ended before reading their start "
                    f"(status {status}); keeping the schedule of the {name0} solve")
        model.NumObj = 1
        _load_start(model, all_vars, x)
        if model.SolCount == 0:                    # cannot happen: x is feasible
            raise RuntimeError(f"lexicographic: the tiers after {name0} lost their start schedule "
                               f"(status {model.Status})")
    for i, (name, expr, _) in enumerate(later):
        value, bound = expr.getValue(), bounds[i][0]
        _log(model, f"lexicographic: {name} {starts[i]:g} -> {value:g}"
                    + ("" if bound is None else f", at least {bound:g}")
                    + (f", pass ended at {ends[i]:.0f} s" if i < len(ends) else ", pass not run"))
    return status


def _load_start(model: gp.Model, variables, values, time_limit: float = GRB.INFINITY) -> None:
    """Make the feasible point `values` the model's solution again: a solve that stops at it."""
    limit = model.Params.SolutionLimit
    # An unchanged model would offer its last solution as a start too, and SolutionLimit 1 could
    # stop at that one instead (the quotient's schedule lifted back onto the solved original).
    model.reset(0)
    model.setAttr("Start", variables, values)
    model.Params.TimeLimit = time_limit
    model.Params.NoRelHeurTime = 0
    model.Params.SolutionLimit = 1
    model.optimize()
    model.Params.SolutionLimit = limit


def epoch_probe(model: gp.Model) -> bool:
    """Whether this solve only asks if the horizon holds a schedule at all: the scheduler's epoch
    searches (feasible_solution_search, the ITERATIVE method) set SolutionLimit 1."""
    return model.Params.SolutionLimit < GurobiParams.solution_limit


def feasibility_tier(f) -> bool:
    """Whether f's makespan tier is pure feasibility: the link counts put the earliest finish at
    the horizon's last epoch, so the tier's only indicator left is the last one, which dest_final
    lets every schedule set to 1. Every schedule is then at the floor, -1."""
    earliest = getattr(f, "makespan_earliest", None)
    return earliest is not None and earliest == f.num_epochs - 1


def _tier_params(model: gp.Model, expr: gp.LinExpr, hours: Optional[float], remaining: float,
                 after_makespan: bool, last: bool, feasibility: bool = False,
                 probe: bool = False, bound: Optional[float] = None,
                 two_step: bool = False, integral: bool = False) -> str:
    """Set the parameters of one tier's solve (module docstring); returns them as text.
    bound: a lower bound on the tier's objective (relaxation_bound, rounded up when `integral`:
    the objective takes integer values only). The last tier stops within its gap of it, a tier
    before the last at it."""
    size_budget = min(NOREL_MAX_SECONDS, NOREL_SECONDS_PER_NZ * model.NumNZs)
    limit = min(remaining, _hours(hours, LAST_TIER_TIME_LIMIT if after_makespan else remaining))
    if last:
        model.Params.MIPGap = max(LAST_TIER_MIP_GAP, model.Params.MIPGap)
    if after_makespan and model.Params.Method == -1:
        model.Params.Method = LAST_TIER_METHOD
    if probe:
        norel = 0.0
    elif hours is not None or feasibility or two_step:
        norel = NOREL_SHARE_OF_LIMIT * limit
    elif after_makespan:
        norel = max(min(LAST_TIER_NOREL_SECONDS_PER_NZ * model.NumNZs,
                        NOREL_SHARE_OF_LIMIT * limit), size_budget)
    else:
        norel = size_budget
    norel = min(norel, limit)
    model.Params.TimeLimit = limit
    model.Params.NoRelHeurTime = norel
    # Reset every solve: a parameter keeps its value across solves.
    model.Params.Cuts = FEASIBILITY_CUTS if feasibility else -1
    text = f"time limit {limit:.0f} s, {norel:.0f} s of pre-root NoRel search"
    if feasibility:
        text += f", Cuts {FEASIBILITY_CUTS}"
    if two_step:
        text += " (until the first schedule; then the root and branch-and-bound)"
    floor = bound_floor(model, expr)
    # Reset first: a parameter keeps its value across solves, and the previous tier's floor
    # (makespan's -(num_epochs - earliest)) is meaningless for this one.
    model.Params.BestObjStop = -GRB.INFINITY
    if floor is not None:
        model.Params.BestObjStop = floor
        text += f", stop at the floor {floor:g}"
    if bound is not None and bound > 0:
        if last:
            # Gurobi's gap is (incumbent - bound) / incumbent.
            within = bound / (1 - model.Params.MIPGap)
            why = "within the gap of the LP relaxation"
        else:
            # At the bound the incumbent is optimal. An integral objective's incumbents sit within
            # IntFeasTol per variable of an integer, so half a unit of slack loses nothing.
            within = bound + (0.5 if integral else INTEGRAL_BOUND_TOL * max(1.0, abs(bound)))
            why = "the LP relaxation, so optimal"
        if floor is None or within > floor:
            model.Params.BestObjStop = within
            text += f", or at {within:g}, {why}"
    if last:
        text += f", MIPGap {model.Params.MIPGap:g}"
    if after_makespan:
        text += f", root LP Method {model.Params.Method}"
    return text


def _integral(model: gp.Model, expr: gp.LinExpr) -> bool:
    """Whether expr takes integer values only: integer constant and coefficients, and every
    variable integer or binary."""
    size = expr.size()
    if not float(expr.getConstant()).is_integer():
        return False
    if any(not float(expr.getCoeff(t)).is_integer() for t in range(size)):
        return False
    types = model.getAttr("VType", [expr.getVar(t) for t in range(size)]) if size else []
    return all(t != GRB.CONTINUOUS for t in types)


def _hours(hours: Optional[float], default: float) -> float:
    return default if hours is None else hours * 60 * 60


def _log(model: gp.Model, text: str) -> None:
    """A line in the Gurobi log (model.message) and on stdout."""
    print(text, flush=True)
    logging.info(text)
    if model.Params.OutputFlag:
        model.message(text)
