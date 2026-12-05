"""
ObjectiveType.LEXICOGRAPHIC for the MILP, solved one tier at a time.

The MILP's tiers are makespan > switch_chain (MILPFormulation.hierarchical_objective_tiers).
Gurobi's multi-objective optimize() would run both inside one call, with every per-tier setting
in a pass environment the log does not show, and its last pass hung in concurrent LP on the
256-GPU model. So the MILP solves its tiers itself (solve_lexicographic):

  1. Tier 0 (makespan): one MIP solve to the run's gap, as the first multi-objective pass was.
  2. Every later tier, unless InstanceParams.reduce_traffic is off: the tier above is PINNED at
     its value (a row, expr <= value + max(rel_tol * |value|, 1e-6), as Gurobi's own reltol),
     the tier is installed as THE objective, and the previous tier's solution is the start.
     The solve gets (_tier_params):
       - a pre-root NoRel search (Gurobi's only heuristic before the root LP), which on large
         coarse levels does all the useful work -- the root LP of rail 256-GPU b4 gives the
         trivial bound 64 and its cut loop has never improved an incumbent;
       - a COST tier (no negative coefficient, so its value with every variable at its lower
         bound is a true lower bound) stops the moment an incumbent reaches that floor
         (BestObjStop);
       - the LAST tier stops at LAST_TIER_MIP_GAP or after LAST_TIER_TIME_LIMIT, whichever comes
         first, and solves its root LP with barrier alone (LAST_TIER_METHOD). It pins nothing for
         a later tier, so closing it only buys a certificate on a secondary cost.
     objective_tier_time_limit (hours per tier) overrides a tier's limit, and the run's own time
     limit covers all tiers together.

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

# The last tier stops at this relative gap or after this many seconds, whichever comes first.
# Measured on the makespan > switch_chain tiers, 2026-11-28/29:
#   SyCCL 32-GPU AllGather / ReduceScatter: the gap fell below 10% about 170 s / 430 s into the
#     tier (AllGather at 238 against its final 232; ReduceScatter at its final 352), and the last
#     improvement of either came by about 320 s into the tier.
#   rail_optimized_256gpu_dual_plane b4: the bound is the trivial 64, so no gap below ~49% is
#     reachable and the time limit decides; the NoRel search is at ~240 after 810 s (~150 at
#     4000 s, 125 at 6430 s), and the flat finish moves by at most 2-3 fine epochs (~0.5%) across
#     those incumbents.
LAST_TIER_MIP_GAP = 0.10
LAST_TIER_TIME_LIMIT = 900.0
# Root-LP algorithm of the last tier while GurobiParams.method is automatic (-1): barrier alone. On
# rail_optimized_256gpu_dual_plane b4 concurrent LP (deterministic and not) proved the gap at ~1040 s
# ("Objective cutoff exceeded") and then sat in "Waiting for other threads to finish" until the 2 h
# cap, its threads blocked, not computing; barrier alone finished.
LAST_TIER_METHOD = 2
# Pre-root NoRel search: seconds per model nonzero. A tier with tiers after it gets
# NOREL_SECONDS_PER_NZ per nonzero, at most NOREL_MAX_SECONDS, so the loss stays small next to the
# root LP it is racing when the search misses the floor. The last tier gets LAST_TIER_NOREL_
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


def cost_floor(model: gp.Model, expr: gp.LinExpr) -> Optional[float]:
    """expr's value with every variable at its lower bound, if no term can go below that (every
    coefficient >= 0 on a variable with a finite lower bound); else None. A tier with a floor is a
    COST tier: any schedule at the floor is optimal."""
    size = expr.size()
    if size == 0:
        return float(expr.getConstant())
    coeffs = np.array([expr.getCoeff(t) for t in range(size)])
    if (coeffs < 0).any():
        return None
    lbs = np.array(model.getAttr("LB", [expr.getVar(t) for t in range(size)]))
    if (lbs <= -GRB.INFINITY).any():
        return None
    return float(expr.getConstant() + coeffs @ lbs)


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

    name, expr, _ = tiers[0]
    model.Params.TimeLimit = min(remaining(), _hours(limits[0], run_limit))
    _log(model, f"lexicographic: tier 1 ({name}), time limit {model.Params.TimeLimit:g} s")
    model.optimize()
    status = model.Status
    if model.SolCount == 0:
        f.objective_tier_values = []
        return status

    for index in range(1, len(tiers)):
        if not instance.reduce_traffic:
            _log(model, f"lexicographic: reduce_traffic off, tiers after {tiers[0][0]} not "
                        f"optimized")
            break
        if model.Params.SolutionLimit < GurobiParams.solution_limit:
            # A feasibility search (the scheduler's epoch searches set SolutionLimit 1): any
            # schedule will do.
            _log(model, f"lexicographic: SolutionLimit {model.Params.SolutionLimit}, tiers after "
                        f"{tiers[0][0]} not optimized")
            break
        # Read everything off the solution first: any change to the model discards it.
        all_vars = model.getVars()
        x = model.getAttr("X", all_vars)
        prev_name, prev_expr, prev_tol = tiers[index - 1]
        prev_value = prev_expr.getValue()
        name, expr, _ = tiers[index]
        start_value = expr.getValue()
        model.addConstr(prev_expr <= prev_value + max(prev_tol * abs(prev_value), 1e-6),
                        name=f"lex_pin_{prev_name}")
        model.setObjective(expr)
        model.update()
        model.setAttr("Start", all_vars, x)
        last = index == len(tiers) - 1
        _log(model, f"lexicographic: tier {index + 1} ({name}), {prev_name} pinned at "
                    f"{prev_value:g}, start {start_value:g}, "
                    + _tier_params(model, expr, limits[index], last, remaining()))
        model.optimize()
        status = model.Status
        if model.SolCount == 0:      # cannot happen with a feasible start
            raise RuntimeError(f"lexicographic tier {name} lost its start schedule "
                               f"(status {status})")

    f.objective_tier_values = [(n, e.getValue()) for n, e, _ in tiers]
    _log(model, "lexicographic: " + ", ".join(f"{n} {v:g}" for n, v in f.objective_tier_values) +
                f" after {time.time() - start:.0f} s")
    return status


def _tier_params(model: gp.Model, expr: gp.LinExpr, hours: Optional[float], last: bool,
                 remaining: float) -> str:
    """Set the parameters of one tier after the first (module docstring); returns them as text."""
    size_budget = min(NOREL_MAX_SECONDS, NOREL_SECONDS_PER_NZ * model.NumNZs)
    if last:
        limit = min(remaining, _hours(hours, LAST_TIER_TIME_LIMIT))
        model.Params.MIPGap = max(LAST_TIER_MIP_GAP, model.Params.MIPGap)
        if model.Params.Method == -1:
            model.Params.Method = LAST_TIER_METHOD
    else:
        limit = min(remaining, _hours(hours, remaining))
    if hours is not None:
        norel = NOREL_SHARE_OF_LIMIT * limit
    elif last:
        norel = max(min(LAST_TIER_NOREL_SECONDS_PER_NZ * model.NumNZs,
                        NOREL_SHARE_OF_LIMIT * limit), size_budget)
    else:
        norel = size_budget
    norel = min(norel, limit)
    model.Params.TimeLimit = limit
    model.Params.NoRelHeurTime = norel
    text = f"time limit {limit:.0f} s, {norel:.0f} s of pre-root NoRel search"
    floor = cost_floor(model, expr)
    if floor is not None:
        model.Params.BestObjStop = floor
        text += f", stop at the floor {floor:g}"
    if last:
        text += f", MIPGap {model.Params.MIPGap:g}, root LP Method {model.Params.Method}"
    return text


def _hours(hours: Optional[float], default: float) -> float:
    return default if hours is None else hours * 60 * 60


def _log(model: gp.Model, text: str) -> None:
    """A line in the Gurobi log (model.message) and on stdout."""
    print(text, flush=True)
    logging.info(text)
    if model.Params.OutputFlag:
        model.message(text)
