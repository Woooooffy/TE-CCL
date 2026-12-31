"""One small mixed-integer program, solved by Gurobi when it can and by HiGHS (scipy) otherwise.

For the post-solve helpers that need an exact answer to a problem of a few thousand variables: the
per-cell placement in teccl/hierarchy/milp_routing.py and the per-link cable assignment in
teccl/ncclize/port_split.py. Neither needs the solver's other features, and neither may require a
Gurobi licence to run: a size-limited licence caps a model at 2000 variables, and a machine with no
gurobipy still has scipy.
"""
import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# What solve_mip reports when it stopped at `limit` with a solution it has not proven optimal.
NOT_PROVEN = "stopped at the work limit, not proven optimal"
# With `unit`: the work after which a tie-break may stop short of its optimum, and by what share.
SETTLE_WORK = 1.0
SETTLE_GAP = 0.05


def solve_mip(cost: np.ndarray, A, lb: np.ndarray, ub: np.ndarray, integer: np.ndarray,
              upper: np.ndarray, name: str = "mip",
              limit: Optional[float] = None,
              exact: bool = False,
              start: Optional[np.ndarray] = None,
              unit: Optional[float] = None) -> Tuple[Optional[np.ndarray], str]:
    """min cost.x  s.t.  lb <= A x <= ub,  0 <= x <= upper,  x[integer] integral.

    Returns (x, "") at an optimum, (None, why) when there is none. With `limit`, the search stops
    after that much work and returns its best solution as (x, NOT_PROVEN), or (None, why) if it
    found none. Gurobi counts the limit in work units, which are deterministic (about a second
    each), so a limited run gives the same answer on every machine; HiGHS counts seconds.

    An optimum is within the solvers' default relative gap, 1e-4. `exact` closes it to zero, for a
    cost whose small terms only break ties between equal large ones.

    `start` is a feasible x to search from, nan where a value is not known. Gurobi uses it, so a
    limited run returns something at least as good; HiGHS ignores it (scipy takes no starting point).

    `unit` says that only the cost's whole multiples of it matter and the rest, always below one unit,
    breaks ties. After SETTLE_WORK the search then ends once the rest is within SETTLE_GAP of its bound:
    the whole units are proven by then (the gap left is a share of the rest, so below one unit), and
    proving the last few percent of a tie-break can take many times longer than finding it. Such an
    answer counts as an optimum. HiGHS ignores it.

    Gurobi first, HiGHS when gurobipy cannot solve it -- not installed, or a size-limited licence.
    The choice is about speed, not answers: both prove the same optimum, but HiGHS can branch for
    far longer on the same model (the placement MIP: 32 hosts of pod256 in series took 10 s with
    Gurobi on one thread and 200 s with HiGHS). Tied optima may differ between the two.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
        from teccl.gurobi_env import get_gurobi_env
        model = gp.Model(name, env=get_gurobi_env())
    except Exception as err:                         # no gurobipy, or no licence at all
        logger.debug("%s: Gurobi unavailable (%s), using HiGHS", name, err)
        return _solve_highs(cost, A, lb, ub, integer, upper, limit, exact)
    try:
        model.Params.OutputFlag = 0                  # the model only: the shared env keeps its log
        model.Params.Threads = 1
        if limit is not None:
            model.Params.WorkLimit = limit
        if exact:
            model.Params.MIPGap = 0.0
            model.Params.IntFeasTol = 1e-9           # a 1e-5 fraction of a relay outweighs a tie-break
        x = model.addMVar(A.shape[1], lb=0.0, ub=upper,
                          vtype=np.where(integer, GRB.INTEGER, GRB.CONTINUOUS), obj=cost)
        if start is not None:
            x.Start = np.where(np.isnan(start), GRB.UNDEFINED, start)
        eq = lb == ub
        lo = np.isfinite(lb) & ~eq
        hi = np.isfinite(ub) & ~eq
        if eq.any():
            model.addConstr(A[eq] @ x == lb[eq])
        if lo.any():
            model.addConstr(A[lo] @ x >= lb[lo])
        if hi.any():
            model.addConstr(A[hi] @ x <= ub[hi])
        settled = False

        def settle(m, where):
            nonlocal settled
            if where != GRB.Callback.MIP or m.cbGet(GRB.Callback.WORK) < SETTLE_WORK:
                return
            best, bound = m.cbGet(GRB.Callback.MIP_OBJBST), m.cbGet(GRB.Callback.MIP_OBJBND)
            if best < GRB.INFINITY and best - bound <= SETTLE_GAP * (best % unit):
                settled = True
                m.terminate()

        if unit is None:
            model.optimize()
        else:
            model.optimize(settle)
        limited = model.Status == GRB.WORK_LIMIT
        settled = settled and model.Status == GRB.INTERRUPTED
        if model.Status == GRB.OPTIMAL or ((limited or settled) and model.SolCount > 0):
            # Gurobi calls a value integral within IntFeasTol (1e-5), HiGHS within 1e-6, and the
            # callers check 1e-6: snap what Gurobi accepted, so only a real fraction trips them.
            xv = np.array(x.X)
            snap = integer & (np.abs(xv - np.round(xv)) <= model.Params.IntFeasTol)
            xv[snap] = np.round(xv[snap])
            return xv, (NOT_PROVEN if limited else "")
        if limited:
            return None, f"Gurobi found no solution within the work limit {limit:g}"
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
            return None, f"Gurobi status {model.Status}"
        logger.debug("%s: Gurobi ended with status %d, retrying with HiGHS", name, model.Status)
    except gp.GurobiError as err:                    # e.g. 10010, size-limited licence
        logger.debug("%s: Gurobi refused (%s), using HiGHS", name, err)
    finally:
        model.dispose()
    return _solve_highs(cost, A, lb, ub, integer, upper, limit, exact)


def _solve_highs(cost, A, lb, ub, integer, upper,
                 limit: Optional[float] = None,
                 exact: bool = False) -> Tuple[Optional[np.ndarray], str]:
    from scipy.optimize import Bounds, LinearConstraint, milp
    res = milp(cost, constraints=LinearConstraint(A, lb, ub),
               integrality=integer.astype(int), bounds=Bounds(0, upper),
               options=({} if limit is None else {"time_limit": limit})
               | ({"mip_rel_gap": 0.0} if exact else {}))
    if res.success:
        return res.x, ""
    if limit is not None and res.status == 1:            # the time limit
        return ((res.x, NOT_PROVEN) if res.x is not None else
                (None, f"HiGHS found no solution within {limit:g} s"))
    return None, res.message
