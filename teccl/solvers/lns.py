"""
ObjectiveType.LEXICOGRAPHIC for the MILP, solved one tier at a time, with large-neighbourhood
search (LNS) for the cost tiers.

The MILP's tiers are makespan > switch_chain (MILPFormulation.hierarchical_objective_tiers).
Gurobi's multi-objective optimize() runs every tier inside one call, which leaves no place for a
search of our own between passes and puts every per-tier setting in a pass environment the log
does not show. So the MILP solves its tiers itself (solve_lexicographic):

  1. Tier 0 (makespan): one MIP solve to the run's gap, as the first multi-objective pass was.
  2. Every later tier, unless InstanceParams.reduce_traffic is off: the tier above is PINNED at
     its value (a row, expr <= value + rel_tol * |value|, as Gurobi's own reltol), the tier is
     installed as THE objective, and the previous tier's solution is the start. A COST tier --
     one whose objective has no negative coefficient, so its floor is a true lower bound -- is
     then improved (improve_cost_tier):
       a. Gurobi's pre-root NoRel search from the start, stopped by a time limit before the root
          LP. The root LP of a large coarse level gives the trivial bound (rail 256-GPU b4: 64,
          which is the optimum, against incumbents of 125-267) and its cut loop has produced
          nothing in any run, so the time goes to the search.
       b. LNS: fix every decision variable outside a neighbourhood at the incumbent, re-solve
          from the incumbent, keep the result, move on. Each re-solve is a small MIP whose
          symmetry is mostly broken, where the full model barely moves.
     It stops at the tier's floor, after STALL_SOLVES re-solves in a row without an improvement,
     or at the tier's time limit (TIER_TIME_LIMIT, or objective_tier_time_limit), within the
     run's.

A re-solve starts from the incumbent and can only keep or improve it, so the model always ends
holding the best schedule found; get_schedule reads it as before. There is no bound: the search
does not stop at a gap. The LP keeps Gurobi's multi-objective solve.

Neighbourhoods (only structure every MILP model has: the (s, i, j, c, k) of a flow):
  chunks    a group of (source, chunk) commodities: all their flows, every link and epoch;
  epochs    a window of consecutive epochs: every flow sent in it;
  switches  a group of switches: every flow on a link at one of them.
The families take turns, and each draws a fresh random neighbourhood of its CURRENT size, so a
size change applies to the very next re-solve. A size starts small (START_FRACTION of the range,
at least one) and adapts: a re-solve that proves its neighbourhood optimal without improving
grows it by GROW, up to MAX_FRACTION of the range; one that runs out of time without improving
shrinks it. Starting small costs little where pieces are easy (SyCCL 32-GPU: 0.1-0.7 s each) and
is the only thing that finishes where they are not (rail 256-GPU b4: a fifth of the decisions free
did not finish in 30 s, and a first round drawn at that size took the tier's whole budget).
"""
import logging
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from teccl.input_data import GurobiParams

# Seconds a cost tier may run when objective_tier_time_limit names no limit for it, within the
# run's own limit: the 15 min of the 10% / 15 min last-tier rule this replaces (on SyCCL 32-GPU
# AllGather / ReduceScatter every improvement of that tier came within ~320 s of its start).
TIER_TIME_LIMIT = 900.0
# The NoRel search's share of the tier's time, and its budget per model nonzero; the smaller
# wins, so a small model leaves most of its time to the LNS. On rail 256-GPU b4 the search falls
# fast for the first few minutes and then by a few units per 100 s (1317 -> 267 in 600 s, 199 at
# 1376 s, 125 at 6430 s).
NOREL_SHARE = 1 / 3
NOREL_SECONDS_PER_NZ = 1e-3
# LNS: seconds per re-solve; a family's starting and largest size as shares of its range (chunks,
# epochs or switches), and the factor a size grows or shrinks by. The cap keeps a neighbourhood
# from becoming the whole model, which is only the full problem under a 30 s limit.
SUB_TIME_LIMIT = 30.0
START_FRACTION = 1 / 16
MAX_FRACTION = 1 / 2
GROW = 1.5
# Root-LP algorithm of a re-solve while GurobiParams.method is automatic (-1): barrier alone. A
# re-solve whose start is already optimal for its neighbourhood ends at "Objective cutoff
# exceeded", and on the 256-GPU model concurrent LP (both deterministic and not) hung there with
# its threads blocked until the 2 h cap; barrier alone finished.
SUB_METHOD = 2
SEED = 0
# Re-solves in a row without an improvement after which the search stops (sizes adapt in
# between): eight per family.
STALL_SOLVES = 24
# Half a unit: the MILP's cost tiers count whole copies (switch_chain), so their values are
# integers up to the solver's tolerances, and only a whole unit is an improvement.
EPS = 0.5


@dataclass(frozen=True)
class Decision:
    """One decision variable of a flow (its flow, pace-class or switch-role var) and where it is."""
    var: gp.Var
    s: int
    i: int
    j: int
    c: int
    k: int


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


class _Log:
    """A line in the Gurobi log (model.message, which OutputFlag 0 would swallow) and on stdout."""

    def __init__(self, model: gp.Model, output_flag: int):
        self.model = model
        self.output_flag = output_flag

    def __call__(self, text: str) -> None:
        print(text, flush=True)
        logging.info(text)
        if self.output_flag:
            current = self.model.Params.OutputFlag
            self.model.Params.OutputFlag = 1
            self.model.message(text)
            self.model.Params.OutputFlag = current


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
    output_flag = model.Params.OutputFlag
    log = _Log(model, output_flag)
    start = time.time()

    def remaining() -> float:
        return max(0.0, run_limit - (time.time() - start))

    name, expr, _ = tiers[0]
    model.Params.TimeLimit = min(remaining(), _hours(limits[0], run_limit))
    log(f"lexicographic: tier 1 ({name}), time limit {model.Params.TimeLimit:g} s")
    model.optimize()
    if model.SolCount == 0:
        f.objective_tier_values = []
        return model.Status
    status = model.Status

    restore = None
    for index in range(1, len(tiers)):
        if not instance.reduce_traffic:
            log(f"lexicographic: reduce_traffic off, tiers after {tiers[0][0]} not optimized")
            break
        if model.Params.SolutionLimit < GurobiParams.solution_limit:
            # A feasibility search (the scheduler's epoch searches set SolutionLimit 1): any
            # schedule will do, and every re-solve would stop at its start anyway.
            log(f"lexicographic: SolutionLimit {model.Params.SolutionLimit}, tiers after "
                f"{tiers[0][0]} not optimized")
            break
        # Read everything off the solution first: any change to the model discards it.
        all_vars = model.getVars()
        x = model.getAttr("X", all_vars)
        prev_name, prev_expr, prev_tol = tiers[index - 1]
        prev_value = prev_expr.getValue()
        slack = max(prev_tol * abs(prev_value), 1e-6)
        name, expr, _ = tiers[index]
        start_value = expr.getValue()
        if restore is not None:
            restore()
            restore = None
        model.addConstr(prev_expr <= prev_value + slack, name=f"lex_pin_{prev_name}")
        model.setObjective(expr)
        model.update()
        model.setAttr("Start", all_vars, x)
        budget = min(remaining(), _hours(limits[index], TIER_TIME_LIMIT))
        floor = cost_floor(model, expr)
        log(f"lexicographic: tier {index + 1} ({name}), {prev_name} pinned at {prev_value:g}, "
            f"start {start_value:g}, floor {floor}, time limit {budget:.0f} s")
        if floor is None:
            model.Params.TimeLimit = budget
            model.optimize()
            status = model.Status
            continue
        status, restore = improve_cost_tier(f, expr, floor, budget, log, x)

    f.objective_tier_values = [(n, e.getValue()) for n, e, _ in tiers]
    model.Params.OutputFlag = output_flag
    model.Params.TimeLimit = run_limit
    log("lexicographic: " + ", ".join(f"{n} {v:g}" for n, v in f.objective_tier_values) +
        f" after {time.time() - start:.0f} s")
    return status


def _hours(hours: Optional[float], default: float) -> float:
    return default if hours is None else hours * 60 * 60


def improve_cost_tier(f, expr: gp.LinExpr, floor: float, budget: float, log: _Log,
                      start: List[float]) -> Tuple[int, Callable[[], None]]:
    """NoRel search then LNS on the installed objective `expr` (a cost tier with floor `floor`),
    from `start` (a value for every model variable, feasible), for at most `budget` seconds.

    The model ends holding the best solution found: Gurobi discards a solution as soon as the
    model is modified, so the decision bounds are left as the last solve had them. Returns the
    status of the last solve and a function that restores those bounds, for a later tier to call
    once it has read the solution."""
    model = f.model
    output_flag = model.Params.OutputFlag
    method = model.Params.Method
    tier_start = time.time()
    deadline = tier_start + budget
    all_vars = model.getVars()
    best_all = list(start)
    best = _value(expr, best_all)
    holds_best = False       # whether the model's current solution is worth `best`
    status = model.Status

    model.Params.BestObjStop = floor
    norel = min(NOREL_SECONDS_PER_NZ * model.NumNZs, NOREL_SHARE * budget)
    if norel >= 1:
        model.setAttr("Start", all_vars, best_all)
        model.Params.NoRelHeurTime = norel
        model.Params.TimeLimit = norel
        model.optimize()
        model.Params.NoRelHeurTime = 0
        status = model.Status
        if model.SolCount and model.ObjVal <= best + EPS:
            best = model.ObjVal
            best_all = model.getAttr("X", all_vars)
            holds_best = True
        log(f"lns: NoRel search {norel:.0f} s -> {best:g} at {time.time() - tier_start:.0f} s")

    decisions = f.lns_decisions()
    dec_vars = [d.var for d in decisions]
    orig_lb = model.getAttr("LB", dec_vars)
    orig_ub = model.getAttr("UB", dec_vars)

    def restore() -> None:
        model.setAttr("LB", dec_vars, orig_lb)
        model.setAttr("UB", dec_vars, orig_ub)

    var_index = {v.index: n for n, v in enumerate(all_vars)}
    dec_pos = np.array([var_index[v.index] for v in dec_vars])
    best_dec = np.round(np.asarray(best_all)[dec_pos])
    orig_lb, orig_ub = np.array(orig_lb), np.array(orig_ub)
    index = {name: np.array([getattr(d, name) for d in decisions]) for name in "sijck"}
    families = _families(f, index)
    rng = random.Random(SEED)
    if method == -1:
        model.Params.Method = SUB_METHOD
    model.Params.OutputFlag = 0
    solves = stalled = 0
    while (best > floor + EPS and stalled < STALL_SOLVES and families
           and deadline - time.time() >= 1):
        family = families[solves % len(families)]
        label, free = family.draw(rng)
        model.setAttr("LB", dec_vars, np.where(free, orig_lb, best_dec).tolist())
        model.setAttr("UB", dec_vars, np.where(free, orig_ub, best_dec).tolist())
        model.setAttr("Start", all_vars, best_all)
        model.Params.TimeLimit = min(SUB_TIME_LIMIT, deadline - time.time())
        t0 = time.time()
        model.optimize()
        solves += 1
        status = model.Status
        obj = model.ObjVal if model.SolCount else float("inf")
        log(f"lns: {solves} {label} ({int(free.sum())} of {len(free)} decisions free): "
            f"{best:g} -> {obj:g} [{_status(status)}, {time.time() - t0:.1f} s, "
            f"{_search_state(model)}, at {time.time() - tier_start:.0f} s]")
        if obj < best - EPS:
            best = obj
            best_all = model.getAttr("X", all_vars)
            best_dec = np.round(np.asarray(best_all)[dec_pos])
            stalled = 0
        else:
            stalled += 1
            if status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT):
                family.grow()
            else:
                family.shrink()
        holds_best = obj <= best + EPS

    if not holds_best:
        # The model holds no solution worth `best` (the last re-solve's start was refused, or no
        # search ran): hold the best again, every decision fixed at it.
        model.setAttr("LB", dec_vars, best_dec.tolist())
        model.setAttr("UB", dec_vars, best_dec.tolist())
        model.setAttr("Start", all_vars, best_all)
        model.Params.TimeLimit = GRB.INFINITY
        model.optimize()
        status = model.Status
    model.Params.OutputFlag = output_flag
    model.Params.Method = method
    model.Params.BestObjStop = -GRB.INFINITY
    why = ("floor" if best <= floor + EPS else
           f"{STALL_SOLVES} re-solves without improvement" if stalled >= STALL_SOLVES else
           "time limit")
    log(f"lns: {best:g} after {solves} re-solves, {time.time() - tier_start:.0f} s "
        f"(stopped at {why})")
    return status, restore


def _value(expr: gp.LinExpr, values: Sequence[float]) -> float:
    """expr at `values` (one per model variable, in model.getVars() order)."""
    return expr.getConstant() + sum(expr.getCoeff(t) * values[expr.getVar(t).index]
                                    for t in range(expr.size()))


def _search_state(model: gp.Model) -> str:
    """How far a re-solve got: its branch-and-bound nodes, simplex iterations and bound. Zero
    nodes and no bound means it never finished the root LP."""
    try:
        bound = f"{model.ObjBound:g}"
    except gp.GurobiError:
        bound = "none"
    return f"{int(model.NodeCount)} nodes, {int(model.IterCount)} its, bound {bound}"


class _Family:
    """One kind of neighbourhood over `span` units (chunks, epochs or switches): `draw(rng)` gives
    a random neighbourhood of the current size, as (label, boolean mask over the decisions)."""

    def __init__(self, name: str, span: int,
                 draw: Callable[[int, random.Random], Tuple[str, np.ndarray]]):
        self.name = name
        self.span = span
        self.cap = max(1, math.floor(MAX_FRACTION * span))
        self.size = float(min(self.cap, max(1, round(START_FRACTION * span))))
        self._draw = draw

    def grow(self) -> None:
        self.size = min(float(self.cap), self.size * GROW)

    def shrink(self) -> None:
        self.size = max(1.0, self.size / GROW)

    def draw(self, rng: random.Random) -> Tuple[str, np.ndarray]:
        return self._draw(max(1, min(self.cap, round(self.size))), rng)


def _families(f, index) -> List[_Family]:
    s, i, j, c, k = (index[n] for n in "sijck")
    commodities = sorted(set(zip(s.tolist(), c.tolist())))
    commodity_id = {sc: n for n, sc in enumerate(commodities)}
    of_decision = np.array([commodity_id[sc] for sc in zip(s.tolist(), c.tolist())])
    epochs = sorted(set(k.tolist()))
    switches = sorted(set(f.topology.switch_indices) & (set(i.tolist()) | set(j.tolist())))

    def chunks(size, rng):
        group = rng.sample(range(len(commodities)), size)
        return f"{size} chunks", np.isin(of_decision, group)

    def window(size, rng):
        a = rng.randint(epochs[0], epochs[-1] - size + 1)
        return f"epochs {a}-{a + size - 1}", (k >= a) & (k < a + size)

    def switch_group(size, rng):
        group = rng.sample(switches, size)
        return f"switches {','.join(map(str, sorted(group)))}", np.isin(i, group) | np.isin(j, group)

    families = [_Family("chunks", len(commodities), chunks),
                _Family("epochs", len(epochs), window)]
    if switches:
        families.append(_Family("switches", len(switches), switch_group))
    return [x for x in families if x.span > 1]


def _status(status: int) -> str:
    return {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time limit",
            GRB.USER_OBJ_LIMIT: "floor", GRB.INFEASIBLE: "infeasible"}.get(status, str(status))
