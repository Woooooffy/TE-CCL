"""
The MILP with every orbit of tied variables collapsed to one column: the model each equivariant
makespan rung solves (lexicographic._equivariant_rungs), and the traffic tiers after a certified
rung.

WHY. equivariance.add_rows restricts the model by ROWS, one `x_a == x_rep` (or `x_a == 0`) per tied
variable, and every solve hands Gurobi the whole model plus those rows. Gurobi presolves from
scratch each time (a changed objective or a new pin row discards the last presolve), so each solve
pays for substituting the ties again. On rail256 dual-plane half-GB (11.1M rows, 4.85M columns,
4.12M tie rows, 108M nonzeros) the makespan rung spent 680 s of its 955 s in presolve, a second
pass of 465 s removing ~4M rows (a constraint's images under the group); the LP-relaxation probes
of the traffic tiers ran out of their 90 s inside presolve. So build the restricted model itself:
substitute every member of an orbit by one column (x = P y) and merge the rows that became
identical. There: 728K columns, 4.62M rows, 17.8M nonzeros, built in 27 s, LP bound in 14 s.

EXACT. Every point y of the quotient lifts to x = P y, which is equivariant and satisfies the
original rows (each is a quotient row) with the same violation, and every equivariant point x of
the original is P y for y = x at one member per orbit. So the quotient's optimum is the
original's optimum among equivariant schedules, the restriction the tie rows state.

WHAT IS CARRIED: linear rows, bounds (an orbit's column gets the tightest bounds of its members),
integrality (integer if any member is), the objective, and GenConstrMax (switch copy, max_ rows);
a member fixed at 0 is a constant 0 inside a max. Anything else (SOS, quadratic, other general
constraints, semi-continuous columns) returns None with the reason, and the caller restricts the
original with tie rows (equivariance.add_rows) as before.
"""
import logging
import os
import tempfile
import time
from typing import List, Optional, Tuple

import gurobipy as gp
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB

from teccl.gurobi_env import get_gurobi_env

ROW_TOL = 1e-9          # an emptied row must hold with no slack beyond rounding


class Quotient:
    """model: the quotient. col[v]: the quotient column of original variable v, -1 if v is fixed
    at 0. rep[q]: one original variable (the lowest index) of column q's orbit."""

    def __init__(self, model: gp.Model, col: np.ndarray, rep: np.ndarray, summary: str) -> None:
        self.model = model
        self.vars: List[gp.Var] = model.getVars()
        self.col = col
        self.rep = rep
        self.summary = summary

    def expr(self, e: gp.LinExpr) -> gp.LinExpr:
        """e, a LinExpr over the original variables, written over the quotient's columns."""
        size = e.size()
        coefs = np.fromiter((e.getCoeff(t) for t in range(size)), float, size)
        index = np.fromiter((e.getVar(t).index for t in range(size)), np.int64, size)
        q = self.col[index]
        keep = q >= 0
        acc = np.bincount(q[keep], weights=coefs[keep], minlength=len(self.vars))
        nz = np.flatnonzero(acc)
        out = gp.LinExpr(acc[nz].tolist(), [self.vars[i] for i in nz])
        out.addConstant(e.getConstant())
        return out

    def restrict(self, x: np.ndarray) -> np.ndarray:
        """An equivariant point of the original (values of every variable) on the quotient."""
        return np.asarray(x, float)[self.rep]

    def lift(self, y: np.ndarray) -> np.ndarray:
        """A point of the quotient on the original: P y."""
        x = np.zeros(len(self.col))
        m = self.col >= 0
        x[m] = np.asarray(y, float)[self.col[m]]
        return x


def build(model: gp.Model, classes: List[List[gp.Var]], zero: List[gp.Var]
          ) -> Tuple[Optional[Quotient], str]:
    """The quotient of `model` by the orbit partition `classes` (each list one orbit, tied to its
    first member) and `zero` (variables tied to 0), from equivariance.tie_classes; or (None, why
    not). Variables in neither keep a column of their own."""
    began = time.time()
    model.update()
    if model.NumSOS or model.NumQConstrs or model.IsQP:
        return None, "SOS or quadratic constraints"
    gcs = model.getGenConstrs()
    if any(gc.GenConstrType != GRB.GENCONSTR_MAX for gc in gcs):
        return None, "general constraints other than max_"
    V = model.getVars()
    C = model.getConstrs()
    n, m_rows = len(V), len(C)
    vtype = np.array(model.getAttr("VType", V))
    if np.isin(vtype, ["S", "N"]).any():
        return None, "semi-continuous columns"
    lb = np.array(model.getAttr("LB", V), float)
    ub = np.array(model.getAttr("UB", V), float)
    obj = np.array(model.getAttr("Obj", V), float)
    sense = np.array(model.getAttr("Sense", C))
    rhs = np.array(model.getAttr("RHS", C), float)
    A = model.getA().tocsr()

    # Columns: every orbit one column (labelled by its first member), every variable tied to 0
    # none, every other variable its own.
    label = np.arange(n)
    tied = 0
    for members in classes:
        index = [v.index for v in members]
        label[index] = index[0]
        tied += len(index) - 1
    zeros = np.fromiter((v.index for v in zero), np.int64, len(zero))
    if ((lb[zeros] > 0) | (ub[zeros] < 0)).any():
        return None, "a variable tied to 0 that cannot be 0"
    col = np.full(n, -1, np.int64)
    live = np.ones(n, bool)
    live[zeros] = False
    live = np.flatnonzero(live)
    roots, col[live] = np.unique(label[live], return_inverse=True)
    r = len(roots)
    lc = col[live]
    rep = np.full(r, n, np.int64)
    np.minimum.at(rep, lc, live)

    qlb = np.full(r, -np.inf)
    np.maximum.at(qlb, lc, lb[live])
    qub = np.full(r, np.inf)
    np.minimum.at(qub, lc, ub[live])
    if (qlb > qub).any():
        return None, "an orbit with no value inside every member's bounds"
    integer = np.zeros(r, bool)
    np.logical_or.at(integer, lc, np.isin(vtype[live], ["B", "I"]))
    qtype = np.where(integer, np.where((qlb >= 0) & (qub <= 1), "B", "I"), "C")
    qobj = np.bincount(lc, weights=obj[live], minlength=r)

    # Rows: substitute (A P), drop the rows left empty, merge identical rows.
    P = sp.csr_matrix((np.ones(len(live)), (live, lc)), shape=(n, r))
    Q = (A @ P).tocsr()
    Q.eliminate_zeros()
    Q.sort_indices()
    qsense, qrhs = sense, rhs
    empty = np.diff(Q.indptr) == 0
    broken = empty & (((qsense == "<") & (qrhs < -ROW_TOL)) | ((qsense == ">") & (qrhs > ROW_TOL))
                      | ((qsense == "=") & (np.abs(qrhs) > ROW_TOL)))
    if broken.any():
        return None, f"{int(broken.sum())} rows that the ties make infeasible"
    Q, qsense, qrhs = Q[~empty], qsense[~empty], qrhs[~empty]
    substituted = Q.shape[0]
    rng = np.random.default_rng(0)
    code = np.searchsorted(np.array(["<", "=", ">"]), qsense).astype(float)
    key = np.column_stack([Q @ rng.random(r), Q @ rng.random(r), qrhs, code])
    _, unique, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    same = Q - Q[unique[inverse]]
    same.eliminate_zeros()
    if same.nnz == 0:               # no hash collision: the merged rows are equal, entry by entry
        unique.sort()
        Q, qsense, qrhs = Q[unique], qsense[unique], qrhs[unique]
    else:
        logging.warning("quotient: row hashes collided, rows not merged")

    # max_ rows: the resultant and operands on their columns; an operand fixed at 0 is a constant 0.
    maxes = set()
    for gc in gcs:
        res, ops, constant = model.getGenConstrMax(gc)
        q_res = col[res.index]
        if q_res < 0:
            return None, "a max_ whose resultant is tied to 0"
        q_ops = col[[v.index for v in ops]] if ops else np.zeros(0, np.int64)
        if (q_ops < 0).any():
            constant = max(constant, 0.0)
        maxes.add((int(q_res), tuple(sorted(set(int(q) for q in q_ops if q >= 0))), constant))

    quotient = gp.Model(model.ModelName + "_quotient", env=get_gurobi_env())
    with tempfile.TemporaryDirectory() as tmp:          # the original's parameters
        path = os.path.join(tmp, "params.prm")
        model.write(path)
        quotient.read(path)
    # A .prm file leaves LogFile out (2026-12-19: the rungs' and tiers' Gurobi output and their
    # lexicographic lines went to the console only), so the quotient logs to the same file here.
    quotient.Params.LogFile = model.Params.LogFile
    quotient.ModelSense = model.ModelSense
    quotient.ObjCon = model.ObjCon
    y = quotient.addMVar(r, lb=qlb, ub=qub, obj=qobj, vtype=qtype)
    quotient.addMConstr(Q, y, qsense, qrhs)
    quotient.update()
    qvars = y.tolist()
    names = model.getAttr("VarName", [V[i] for i in rep])
    quotient.setAttr("VarName", qvars, names)
    for q_res, q_ops, constant in maxes:
        if not q_ops and constant == -GRB.INFINITY:
            return None, "a max_ with nothing left in it"
        quotient.addGenConstrMax(qvars[q_res], [qvars[q] for q in q_ops],
                                 constant=None if constant == -GRB.INFINITY else constant)
    quotient.update()
    summary = (f"{r} columns, {Q.shape[0]} rows, {len(maxes)} max_ (the original: {n} columns, "
               f"{m_rows} rows, {len(gcs)} max_; {tied} columns merged into orbits, {len(zero)} "
               f"tied to 0, {substituted - Q.shape[0]} rows merged as images of others), built in "
               f"{time.time() - began:.1f} s")
    return Quotient(quotient, col, rep, summary), ""
