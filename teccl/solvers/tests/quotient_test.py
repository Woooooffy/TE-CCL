"""
Tests for quotient.py on small hand-written models, where every case is checked against solving
the original model with its tie rows:

  [1] ties, a tie to 0, a max_ over tied operands (one tied to 0), duplicate rows: the quotient's
      optimum equals the original's with tie rows, its lift is equivariant and feasible in the
      original, the images of a row are merged, and it logs to the original's log file.
  [2] an expression over the original's variables, written over the quotient, has the same value
      at the lifted point.
  [3] unsupported content (an SOS) gives no quotient and says why.

Run from the repo root (in the teccl env, `source ~/gurobi.sh` first):
    python teccl/solvers/tests/quotient_test.py
"""
import os
import tempfile

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from teccl.gurobi_env import get_gurobi_env
from teccl.solvers import quotient


def _model():
    """Integer x0..x5 in [0, 4], continuous m = max(x0, x2, x5), x5 tied to 0; ties x0 = x1,
    x2 = x3 = x4. The rows come in images (x0 + x2 <= 5 and x1 + x3 <= 5). Maximize."""
    m = gp.Model("q", env=get_gurobi_env())
    m.Params.OutputFlag = 0
    x = [m.addVar(0, 4, vtype=GRB.INTEGER, name=f"x{i}") for i in range(6)]
    mx = m.addVar(0, GRB.INFINITY, name="m")
    m.addConstr(x[0] + x[2] <= 5)
    m.addConstr(x[1] + x[3] <= 5)
    m.addConstr(x[0] - x[4] >= 1)
    m.addConstr(x[1] - x[4] >= 1)
    m.addGenConstrMax(mx, [x[0], x[2], x[5]])
    m.setObjective(gp.quicksum(x) + 3 * mx - mx, GRB.MAXIMIZE)
    rows = [m.addConstr(x[0] == x[1]), m.addConstr(x[2] == x[3]), m.addConstr(x[4] == x[3]),
            m.addConstr(x[5] == 0)]
    m.update()
    return m, x, mx, rows


def _partition(x):
    """The orbits the rows of _model state, as equivariance.tie_classes gives them."""
    return [[x[0], x[1]], [x[2], x[3], x[4]]], [x[5]]


def _feasible(m, values) -> bool:
    """Whether `values` (every variable) is a point of m: fix them and solve."""
    fixed = m.copy()
    fixed.Params.OutputFlag = 0
    for v, val in zip(fixed.getVars(), values):
        v.LB = v.UB = val
    fixed.optimize()
    ok = fixed.Status == GRB.OPTIMAL
    fixed.dispose()
    return ok


def test_quotient_equals_rows():
    m, x, mx, rows = _model()
    m.optimize()
    best = m.ObjVal
    m.remove(rows)                   # the quotient restricts by the partition, not by rows
    m.update()
    m.Params.LogFile = os.path.join(tempfile.mkdtemp(), "q.log")
    q, why = quotient.build(m, *_partition(x))
    assert q is not None, why
    assert q.model.Params.LogFile == m.Params.LogFile, "a .prm file leaves LogFile out"
    q.model.Params.OutputFlag = 0
    q.model.optimize()
    assert abs(q.model.ObjVal - best) < 1e-6, (q.model.ObjVal, best)
    lifted = q.lift(q.model.getAttr("X", q.vars))
    assert lifted[0] == lifted[1] and lifted[2] == lifted[3] == lifted[4] and lifted[5] == 0
    assert _feasible(m, lifted)
    assert q.model.NumVars == 3 and q.model.NumGenConstrs == 1, q.summary
    # x0 + x2 <= 5 and x1 + x3 <= 5 are one row; so are x0 - x4 >= 1 and x1 - x4 >= 1
    assert q.model.NumConstrs == 2, q.summary
    print(f"[1] quotient optimum {q.model.ObjVal:g} = original with rows {best:g}; lift feasible; "
          f"{q.summary}")
    e = 2 * x[1] + x[3] - x[5] + 7
    value = sum(c * v for c, v in zip([0, 2, 0, 1, 0, -1], lifted)) + 7
    qe = q.expr(e)
    assert abs(qe.getValue() - value) < 1e-9, (qe.getValue(), value)
    print(f"[2] expression over the quotient: {qe.getValue():g} = {value:g} at the lift")
    q.model.dispose()
    m.dispose()


def test_unsupported():
    m, x, mx, rows = _model()
    m.addSOS(GRB.SOS_TYPE1, [x[0], x[2]])
    m.update()
    q, why = quotient.build(m, *_partition(x))
    assert q is None and "SOS" in why, why
    print(f"[3] no quotient: {why}")
    m.dispose()


if __name__ == "__main__":
    test_quotient_equals_rows()
    test_unsupported()
    print("quotient_test: all passed")
