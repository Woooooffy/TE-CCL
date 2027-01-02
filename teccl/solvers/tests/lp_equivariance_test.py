"""
The LP built for one source per symmetry orbit (LPFormulation._choose_orbits,
equivariance.fluid_group), against the LP built for every source (fluid_group disabled), on flat
16-GPU AllToAll:

  [1] every objective tier has the same value, and the schedule read off the reduced model
      (every source) is a schedule of the FULL model: it satisfies every bound and row there, with
      the same tier values. On a group regular on the sources
      (ForestColl A100: 1 source of 16) and on one that is not (SyCCL A100: 2 of 16).
  [2] the same for the PAPER objective; a TOTAL_DEMAND objective, which is not symmetric in the
      sources, keeps every source.
  [3] the paths given to the sources that were not traced deliver every chunk in full, over real
      links, within every link's capacity in every epoch. Also with two chunks per pair.
  [4] a demand that breaks the symmetry gets no group, or one that keeps the demand.
  [5] pairs whose chunk volumes do not line up along the group (equal totals, other order) are all
      traced, and still deliver every chunk in full. The same with symmetry_average.
  [6] update_epoch_duration on the reduced model gives what a fresh build gives.

Run from the repo root (in the teccl env, `source ~/gurobi.sh` first):
    python -m teccl.solvers.tests.lp_equivariance_test
"""
import contextlib
import logging
from collections import defaultdict

import numpy as np
from gurobipy import GRB

from teccl.input_data import (Collective, EpochType, Formulation, ObjectiveType, SolutionMethod,
                              TopologyParams, UserInputParams)
from teccl.solvers import equivariance
from teccl.solvers.demand import Demand
from teccl.solvers.lp_formulation import LPFormulation
from teccl.topologies.dsl_topology import DslTopology

logging.disable(logging.WARNING)
FORESTCOLL = "teccl/topologies/forestcoll_a100_16gpu.topo"
SYCCL = "teccl/topologies/syccl_a100_16gpu.topo"
TOL = 1e-4


@contextlib.contextmanager
def _no_group():
    original = equivariance.fluid_group
    equivariance.fluid_group = lambda f: (None, "disabled by the test")
    try:
        yield
    finally:
        equivariance.fluid_group = original


def _solver(topo_file, num_epochs, objective=ObjectiveType.LEXICOGRAPHIC, demand=None, scale=1.0,
            symmetry_average=False) -> LPFormulation:
    """A built, unsolved LP. The epoch is `scale` times the shortest one in which a GPU's fastest
    link moves 16 chunks, so a handful of epochs is enough for AllToAll on 16 GPUs."""
    topo = DslTopology(TopologyParams(name="test", topo_file=topo_file, chunk_size=1))
    explicit = Demand(demand(topo), volumes=True) if demand is not None else None
    ui = UserInputParams()
    ui.topology.chunk_size = 1
    ui.instance.collective = Collective.ALLTOALL
    ui.instance.formulation = Formulation.LP
    ui.instance.switch_copy = False
    ui.instance.num_chunks = 1 if demand is not None else 16
    ui.instance.epoch_type = EpochType.USER_INPUT
    ui.instance.epoch_duration = 16 * topo.get_epoch_duration_fast_link() * scale
    ui.instance.num_epochs = num_epochs
    ui.instance.objective_type = objective
    ui.instance.solution_method = SolutionMethod.ONE_SHOT
    ui.instance.symmetry_average = symmetry_average
    ui.gurobi.output_flag = 0
    ui.gurobi.feasibility_tol = ui.gurobi.optimality_tol = 1e-6
    f = LPFormulation(ui, topo, explicit)
    f.build_model()
    return f


def _solved(*args, **kwargs) -> LPFormulation:
    f = _solver(*args, **kwargs)
    assert f.solve_model() == GRB.OPTIMAL, f"status {f.model.Status}"
    return f


def _tiers(f):
    if f.model.NumObj <= 1:
        return [f.model.ObjVal]
    values = []
    for i in range(f.model.NumObj):
        f.model.Params.ObjNumber = i
        values.append(f.model.ObjNVal)
    return values


def _same(a, b) -> bool:
    return np.allclose(a, b, rtol=1e-5, atol=1e-3)


def _check_in_full_model(reduced, *args, **kwargs):
    """Every variable of the full model, set to the variable of the reduced model that the group
    carries to it, satisfies every bound and row of the full model, with the same tier values."""
    with _no_group():
        full = _solver(*args, **kwargs)
    assert len(full.solve_sources) == len(full.sources)
    full.model.update()
    value = {}
    for var in reduced.model.getVars():
        kind, s, *nodes, k = var.VarName.split("_")
        for g in reduced.carriers[int(s)]:
            value[(kind, g[int(s)], *(g[int(n)] for n in nodes), int(k))] = var.X
    variables, rows = full.model.getVars(), full.model.getConstrs()
    names = [var.VarName.split("_") for var in variables]
    x = np.array([value[(name[0], *map(int, name[1:]))] for name in names])
    assert (x >= np.array(full.model.getAttr("LB", variables)) - TOL).all()
    assert (x <= np.array(full.model.getAttr("UB", variables)) + TOL).all()
    over = full.model.getA() @ x - np.array(full.model.getAttr("RHS", rows))
    sense = np.array(full.model.getAttr("Sense", rows))
    violation = np.where(sense == "<", over, np.where(sense == ">", -over, np.abs(over)))
    worst = int(violation.argmax())
    assert violation[worst] < TOL, (rows[worst].ConstrName, violation[worst])
    if full.model.NumObj > 1:
        tiers = [expr for _name, expr, _tol in full.hierarchical_objective_tiers()]
    else:
        tiers = [full.model.getObjective()]
    measured = [sum(expr.getCoeff(t) * x[expr.getVar(t).index] for t in range(expr.size()))
                for expr in tiers]
    assert _same(measured, _tiers(reduced)), (measured, _tiers(reduced))


def _check_paths(f):
    """Every chunk delivered in full over real links, no link over its capacity in any epoch."""
    load, got = defaultdict(float), defaultdict(float)
    for (s, d, c), paths in f.per_chunk_flow_paths.items():
        for path in paths:
            hops = [hop for hop in path if hop]
            if not hops:
                continue                # a chunk this traced flow did not touch (dig_to_source)
            assert all(hop[0] == s and hop[3] == c for hop in hops)
            assert {hop[1] for hop in hops} - {hop[2] for hop in hops} == {s}, hops
            assert {hop[2] for hop in hops} - {hop[1] for hop in hops} == {d}, hops
            got[(s, d, c)] += hops[0][4]
            for _s, i, j, _c, volume, k in hops:
                assert f.topology.capacity[i][j] > 0, (i, j)
                load[(i, j, k)] += volume
    wanted = {tuple(index): float(f.demand[tuple(index)])
              for index in np.argwhere(f.demand).tolist()}
    assert set(got) == set(wanted), "chunks missing or not asked for"
    assert all(abs(got[key] - v) < TOL for key, v in wanted.items())
    for (i, j, k), volume in load.items():
        assert volume <= f.topology.capacity[i][j] * f.epoch_duration + TOL, (i, j, k, volume)


def test_same_optimum():
    for name, topo, traced, epochs in (("forestcoll", FORESTCOLL, 1, 40), ("syccl", SYCCL, 2, 40)):
        reduced = _solved(topo, epochs)
        assert len(reduced.solve_sources) == traced, reduced.symmetry_text
        with _no_group():
            full = _solved(topo, epochs)
        assert _same(_tiers(full), _tiers(reduced)), (name, _tiers(full), _tiers(reduced))
        assert full.find_demand_satisfied_k() >= 1, "one epoch is no test of the timing"
        _check_in_full_model(reduced, topo, epochs)
        print(f"    [1] {name}: {traced} of 16 sources, {full.model.NumVars} -> "
              f"{reduced.model.NumVars} columns, tiers {_tiers(reduced)} OK")


def test_objectives():
    reduced = _solved(FORESTCOLL, 40, ObjectiveType.PAPER)
    with _no_group():
        full = _solved(FORESTCOLL, 40, ObjectiveType.PAPER)
    assert len(reduced.solve_sources) == 1 and _same(_tiers(full), _tiers(reduced))
    _check_in_full_model(reduced, FORESTCOLL, 40, ObjectiveType.PAPER)
    total = _solver(FORESTCOLL, 10, ObjectiveType.TOTAL_DEMAND)
    assert len(total.solve_sources) == 16, total.symmetry_text
    print(f"    [2] PAPER {_tiers(reduced)[0]:.4f} on both; TOTAL_DEMAND keeps all sources OK")


def test_paths():
    for topo in (FORESTCOLL, SYCCL):
        f = _solved(topo, 40)
        assert f._traced_sources() is f.solve_sources
        _schedule, info = f.get_schedule()
        _check_paths(f)
        assert len(info["8-Chunk paths"]) == int(np.count_nonzero(f.demand))

    def two_to_one(topo):
        demand = np.zeros((len(topo.capacity),) * 2 + (2,), np.int64)
        for a in _gpus(topo):
            for b in _gpus(topo):
                if a != b:
                    demand[a, b] = (2, 1)
        return demand

    f = _solved(FORESTCOLL, 40, demand=two_to_one, scale=3.0)
    assert f._traced_sources() is f.solve_sources
    f.get_schedule()
    _check_paths(f)
    print("    [3] every chunk delivered in full, links within capacity OK")


def _gpus(topo):
    return [n for n in range(len(topo.capacity)) if n not in set(topo.switch_indices)]


def test_demand_breaks_symmetry():
    def one_heavier(topo):
        demand = np.ones((len(topo.capacity),) * 2 + (1,), np.int64)
        gpus = _gpus(topo)
        for n in range(len(topo.capacity)):
            demand[n, n] = 0
            if n not in gpus:
                demand[n, :] = demand[:, n] = 0
        demand[gpus[0], gpus[1]] = 3
        return demand

    f = _solver(FORESTCOLL, 10, demand=one_heavier)
    assert f.orbit_size == 1 and len(f.solve_sources) == 16, f.symmetry_text

    def across_hosts(topo):
        demand = one_heavier(topo)
        demand[demand > 0] = 1
        gpus = _gpus(topo)
        for a in gpus[:8]:              # only between the two hosts: moving one host onto the
            for b in gpus[:8]:          # other is still a symmetry
                demand[a, b] = 0
        for a in gpus[8:]:
            for b in gpus[8:]:
                demand[a, b] = 0
        return demand

    f = _solved(FORESTCOLL, 40, demand=across_hosts)
    for g in f.carriers[f.solve_sources[0]]:
        g = np.array(g)
        assert (f.demand[np.ix_(g, g)] == f.demand).all()
    assert f.orbit_size > 1, f.symmetry_text
    with _no_group():
        assert _same(_tiers(_solved(FORESTCOLL, 40, demand=across_hosts)), _tiers(f))
    print(f"    [4] one heavier pair: no group; traffic across hosts only: order {f.orbit_size} OK")


def test_chunks_out_of_line():
    def two_chunks(topo):
        """3 units per pair in two chunks, split 2+1 for even sources and 1+2 for odd ones."""
        gpus = _gpus(topo)
        demand = np.zeros((len(topo.capacity),) * 2 + (2,), np.int64)
        for at, a in enumerate(gpus):
            for b in gpus:
                if a != b:
                    demand[a, b] = (2, 1) if at % 2 == 0 else (1, 2)
        return demand

    f = _solved(FORESTCOLL, 40, demand=two_chunks, scale=3.0)
    assert f.orbit_size == 16 and f._traced_sources() is f.sources
    f.get_schedule()
    _check_paths(f)
    f = _solved(FORESTCOLL, 40, symmetry_average=True)
    assert f.orbit_size == 16 and f._traced_sources() is f.sources
    f.get_schedule()
    _check_paths(f)
    print("    [5] chunks out of line and symmetry_average: every source traced OK")


def test_epoch_update():
    f = _solved(FORESTCOLL, 40)
    f.update_epoch_duration(f.epoch_duration * 2)
    assert f.solve_model() == GRB.OPTIMAL
    fresh = _solved(FORESTCOLL, 40, scale=2.0)
    assert _same(_tiers(f), _tiers(fresh)), (_tiers(f), _tiers(fresh))
    print("    [6] a new epoch length on the built model matches a fresh build OK")


if __name__ == "__main__":
    test_same_optimum()
    test_objectives()
    test_paths()
    test_demand_breaks_symmetry()
    test_chunks_out_of_line()
    test_epoch_update()
    print("ALL PASSED")
