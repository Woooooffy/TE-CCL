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
  [5] the policy is validated where it is built

Gurobi-free. Run from the repo root:
    PYTHONPATH=. python -m teccl.solvers.quantize_test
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
    # ceil and the dict units are the root's (demand_input_test); a level refuses them until P5.
    fine, tensor = _fine(HeteroTaperedCluster, Collective.ALLGATHER)
    _coarse, mapping = abstract(fine)
    for policy in (ChunkPolicy("cell", "ceil"), ChunkPolicy({"gcd_multiple": 2})):
        for formulation in (Formulation.LP, Formulation.MILP):
            try:
                quantize(CollapsedDemand(tensor, mapping), policy, formulation)
            except NotImplementedError:
                continue
            raise AssertionError(f"a level accepted {policy}")
    print("  [5] a ChunkPolicy is validated where it is built; a level refuses ceil / dict units")


if __name__ == "__main__":
    print("quantize: one chunk-unit chooser for every solve")
    test_lp_levels()
    test_milp_levels()
    test_forced_root_unit()
    test_fine_demand()
    test_policy_validation()
    print("quantize tests OK")
