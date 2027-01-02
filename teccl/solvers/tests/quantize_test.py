"""quantize(): the one chunk-unit chooser, against the per-level code it replaced.

A hierarchy level used to pick its chunk unit in one of two places -- the LP's gcd of coarse volumes
(abstract.set_level_chunk) or the MILP's bundle size (milp_routing.coarsify_demand_preserving +
abstract.rescale_level) -- and the user's solve took its chunk as given. quantize() is now the one
place, called by the user's solve and every level alike. These checks pin it to what those paths
produced, so a later change cannot silently move a level's unit:

  [1] LP levels: the same g, the same rescaled demand tensor, the same rescaled capacities and the
      same ChunkScale as set_level_chunk, on several topologies, for AllGather and AllToAll
  [2] MILP levels: the same b, tensor and column groups as coarsify_demand_preserving for every
      named policy and an int bundle, and the same rescaled capacities as rescale_level
  [3] a forced root unit (InstanceParams.level_chunk) behaves as set_level_chunk(g=...) did:
      accepted when it divides every volume, refused (naming the volume) when it does not
  [4] the user's own demand: unit 1, the demand unchanged; any other unit is refused for now
  [5] the policy is validated where it is built; a level refuses a byte unit, an LP level a holder
      key
  [6] level ceil (P5) on a skewed AllToAllV: an LP level's volumes become ceil(V / g) units, a MILP
      level's groups ceil(m / b) columns whose fills sum to the group; padding is the shortfall,
      exact refuses the same unit, and exact defaults pad nothing

Gurobi-free. Run from the repo root:
    PYTHONPATH=. python -m teccl.solvers.tests.quantize_test
"""
import logging

import numpy as np

from teccl.hierarchy.abstract import abstract, coarsify_demand, rescale_level, set_level_chunk
from teccl.hierarchy.milp_routing import coarsify_demand_preserving
from teccl.input_data import Collective, Formulation, TopologyParams
from teccl.solvers.demand import Demand, build_demand, chunk_axis
from teccl.solvers.quantize import ChunkPolicy, CollapsedDemand, apply_unit, quantize
from teccl.topologies.bridged_islands_cluster import BridgedIslandsSplitCluster
from teccl.topologies.dual_plane_hetero_cluster import DualPlaneHeteroClusterScattered
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster
from teccl.topologies.two_pod_rail import TwoPodRail

logging.disable(logging.WARNING)

TOPOLOGIES = (HeteroTaperedCluster, BridgedIslandsSplitCluster, DualPlaneHeteroClusterScattered,
              TwoPodRail)
COLLECTIVES = (Collective.ALLGATHER, Collective.ALLTOALL)


def _fine(cls, collective, per_pair=1):
    topo = cls(TopologyParams(name=cls.__name__, chunk_size=1))
    return topo, build_demand(collective, topo, chunk_axis(collective, topo, per_pair))


def _capacity(topology):
    return [list(row) for row in topology.capacity]


def test_lp_levels():
    n = 0
    for cls in TOPOLOGIES:
        for collective in COLLECTIVES:
            fine, tensor = _fine(cls, collective)
            old, mapping = abstract(fine)
            new, _ = abstract(fine)
            scaled, g, old_scale = set_level_chunk(old, coarsify_demand(tensor, mapping))
            q = quantize(CollapsedDemand(tensor, mapping), ChunkPolicy("cell"), Formulation.LP)
            new_scale = apply_unit(new, q.unit)
            assert q.unit == g, (cls.__name__, collective, q.unit, g)
            assert q.demand.volumes and q.milp_demand is None
            assert np.array_equal(q.demand.tensor, np.asarray(scaled))
            assert _capacity(new) == _capacity(old) and new.chunk_size == old.chunk_size
            assert new_scale == old_scale
            n += 1
    print(f"  [1] LP levels: quantize == set_level_chunk on {n} (topology, collective) cases")


def test_milp_levels():
    n = 0
    for cls in TOPOLOGIES:
        for collective in COLLECTIVES:
            fine, tensor = _fine(cls, collective)
            for policy in ("fine", "holder", "cell", 1, 2):
                old, mapping = abstract(fine)
                new, _ = abstract(fine)
                try:
                    pd = coarsify_demand_preserving(tensor, mapping, policy)
                except ValueError as err:
                    try:
                        quantize(CollapsedDemand(tensor, mapping), ChunkPolicy(policy),
                                 Formulation.MILP)
                    except ValueError as err2:
                        assert str(err2) == str(err)
                        continue
                    raise AssertionError(f"quantize accepted policy {policy} that was refused")
                q = quantize(CollapsedDemand(tensor, mapping), ChunkPolicy(policy),
                             Formulation.MILP)
                rescale_level(old, pd.b)
                apply_unit(new, q.unit)
                assert q.unit == pd.b and not q.demand.volumes
                assert np.array_equal(q.demand.tensor, np.asarray(pd.tensor))
                assert [(g.cell, g.dest_cells, g.identities, g.columns) for g in q.milp_demand.groups] \
                    == [(g.cell, g.dest_cells, g.identities, g.columns) for g in pd.groups]
                assert _capacity(new) == _capacity(old)
                n += 1
    print(f"  [2] MILP levels: quantize == coarsify_demand_preserving + rescale_level on {n} cases")


def test_forced_root_unit():
    fine, tensor = _fine(HeteroTaperedCluster, Collective.ALLGATHER)
    coarse, mapping = abstract(fine)
    _, g, _ = set_level_chunk(coarse, coarsify_demand(tensor, mapping))
    q = quantize(CollapsedDemand(tensor, mapping), ChunkPolicy(g), Formulation.LP)
    assert q.unit == g
    q1 = quantize(CollapsedDemand(tensor, mapping), ChunkPolicy(1), Formulation.LP)
    assert q1.unit == 1 and np.array_equal(q1.demand.tensor, np.asarray(coarsify_demand(tensor,
                                                                                      mapping)))
    bad = g * 7 + 1
    try:
        quantize(CollapsedDemand(tensor, mapping), ChunkPolicy(bad), Formulation.LP)
    except ValueError as err:
        assert "not divisible" in str(err), err
    else:
        raise AssertionError(f"a forced unit {bad} that divides nothing was accepted")
    print(f"  [3] a forced LP unit is honoured when it divides every volume (g={g}) and refused "
          f"otherwise")


def test_fine_demand():
    fine, tensor = _fine(HeteroTaperedCluster, Collective.ALLTOALL)
    d = Demand(tensor)
    q = quantize(d, ChunkPolicy("fine"))
    assert q.unit == 1 and q.demand is d and q.milp_demand is None
    try:
        quantize(d, ChunkPolicy("holder"))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a coarser unit on a fine demand is not implemented yet")
    print("  [4] the user's own demand: unit 1, unchanged")


def test_policy_validation():
    for bad in ("bundle", 0, -2, True, 1.5, {"bytes": 0}, {"gcd_multiple": 1.5}, {"size": 4},
                {"bytes": 4, "gcd_multiple": 2}):
        try:
            ChunkPolicy(bad)
        except ValueError:
            continue
        raise AssertionError(f"ChunkPolicy({bad!r}) was accepted")
    try:
        ChunkPolicy("fine", rounding="floor")
    except ValueError:
        pass
    else:
        raise AssertionError("rounding='floor' was accepted")
    for bad in ({"gcd_multiple": 2, "key": "gpu"}, {"gcd_multiple": 2, "size": 1}):
        try:
            ChunkPolicy(bad)
        except ValueError:
            continue
        raise AssertionError(f"ChunkPolicy({bad!r}) was accepted")
    fine, tensor = _fine(HeteroTaperedCluster, Collective.ALLGATHER)
    _coarse, mapping = abstract(fine)
    for policy, formulation, needle in [
            (ChunkPolicy({"bytes": 4}), Formulation.LP, "byte size"),
            (ChunkPolicy({"bytes": 4}), Formulation.MILP, "byte size"),
            (ChunkPolicy({"gcd_multiple": 2, "key": "holder"}), Formulation.LP, "no holder"),
            (ChunkPolicy("holder"), Formulation.LP, "no holder")]:
        try:
            quantize(CollapsedDemand(tensor, mapping), policy, formulation)
        except ValueError as e:
            assert needle in str(e), (policy, e)
            continue
        raise AssertionError(f"a {formulation.name} level accepted {policy}")
    print("  [5] a ChunkPolicy is validated where it is built; a level refuses a byte unit, an LP "
          "level a holder key")


def _skewed_a2av():
    """HeteroTaperedCluster with a seeded AllToAllV layout: every (s, t) block 1..6 chunks."""
    from teccl.solvers.demand import participants
    from teccl.solvers.demand_layout import Block, DemandLayout

    topo = HeteroTaperedCluster(TopologyParams(name="HeteroTaperedCluster", chunk_size=1))
    ranks = participants(topo)
    rng = np.random.default_rng(7)
    counts = rng.integers(1, 7, size=(len(ranks), len(ranks)))
    layout = DemandLayout(Block(s, (t,), int(counts[i][j]))
                          for i, s in enumerate(ranks) for j, t in enumerate(ranks))
    return topo, layout.tensor(len(topo.capacity))


def test_level_ceil():
    from teccl.hierarchy.abstract import level_chunk_units

    fine, tensor = _skewed_a2av()
    _coarse, mapping = abstract(fine)
    collapsed = CollapsedDemand(tensor, mapping)
    volumes = coarsify_demand(tensor, mapping)
    V = [int(round(c[0])) for row in volumes for c in row if c[0]]
    g0 = level_chunk_units(volumes)
    exact = quantize(collapsed, ChunkPolicy("cell"), Formulation.LP)
    assert exact.unit == g0 and exact.padding == 0 and exact.rounding == "exact"
    for k in (2, 4):
        g = k * g0
        q = quantize(collapsed, ChunkPolicy({"gcd_multiple": k}, "ceil"), Formulation.LP)
        units = [int(c[0]) for row in q.demand.tensor for c in row if c[0]]
        assert q.unit == g and units == [-(-v // g) for v in V], (units, V)
        assert q.padding == sum(-(-v // g) * g - v for v in V) > 0
        try:
            quantize(collapsed, ChunkPolicy({"gcd_multiple": k}), Formulation.LP)
        except ValueError as e:
            assert "not divisible" in str(e), e
        else:
            raise AssertionError(f"exact accepted a level unit {g} that divides no volume")

    held = quantize(collapsed, ChunkPolicy("holder"), Formulation.MILP)
    assert held.padding == 0 and all(f == held.unit for gr in held.milp_demand.groups
                                     for f in gr.fills)
    for policy in ({"gcd_multiple": 3}, {"gcd_multiple": 2, "key": "cell"}, 5):
        q = quantize(collapsed, ChunkPolicy(policy, "ceil"), Formulation.MILP)
        pd, b = q.milp_demand, q.unit
        for gr in pd.groups:
            m = len(gr.identities)
            assert len(gr.columns) == len(gr.fills) == -(-m // b), (gr, b)
            assert sum(gr.fills) == m and all(0 < f <= b for f in gr.fills)
            assert sorted(gr.fills)[1:] == [b] * (len(gr.fills) - 1)    # one remainder at most
        assert q.padding == pd.padding == sum(b - f for gr in pd.groups for f in gr.fills) > 0
        assert np.asarray(q.demand.tensor).max() == 1
        try:
            quantize(collapsed, ChunkPolicy(policy), Formulation.MILP)
        except ValueError as e:
            assert "rounding 'ceil'" in str(e), e
        else:
            raise AssertionError(f"exact accepted MILP bundle {b} on uneven classes")
    print(f"  [6] level ceil on a skewed AllToAllV: LP units ceil(V / g) (g0 = {g0}, x2 / x4), "
          f"MILP fills sum to each group with one remainder; exact refuses, defaults pad nothing")


if __name__ == "__main__":
    print("quantize: one chunk-unit chooser for every solve")
    test_lp_levels()
    test_milp_levels()
    test_forced_root_unit()
    test_fine_demand()
    test_policy_validation()
    test_level_ceil()
    print("quantize tests OK")
