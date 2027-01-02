"""Participation input: TopologyParams.active_node_indices OR passive_node_indices.

The two are complements, so a user gives whichever list is shorter. Topology.__init__ resolves
both to passive_indices (the only form anything downstream reads) and active_indices.

  [1] an active list and its passive complement resolve identically -- same passive_indices,
      same active_indices, the same demand tensor -- on rail256 and on a DSL topology
  [2] "lo-hi" ranges expand inclusively, in both lists
  [3] invalid input is refused, naming the offender: both lists, a switch id, an out-of-range
      id, a repeat (including overlapping ranges), fewer than two active GPUs, an empty range,
      and an active GPU that the .topo file declares passive
  [4] a root outside the active set is refused by the existing root check
  [5] DSL-declared passives still union with a passive list, and with an active list they are
      subtracted from it when they do not clash

Gurobi-free. Run from the repo root:
    PYTHONPATH=. python -m teccl.topologies.tests.participation_test
"""
import logging
import os

import numpy as np

from teccl.input_data import Collective, InstanceParams, TopologyParams
from teccl.solvers.demand import build_demand
from teccl.topologies.dsl_topology import DslTopology
from teccl.topologies.rail_optimized_spine_leaf import RailOptimizedSpineLeaf
from teccl.topologies.topology import expand_index_list

logging.disable(logging.WARNING)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # teccl/topologies
SYCCL32 = os.path.join(HERE, "syccl_a100_32gpu.topo")
ATTRS = os.path.join(HERE, "dsl_test_files", "attrs.topo")


def _rail(**kw):
    return RailOptimizedSpineLeaf(TopologyParams(name="RailOptimizedSpineLeaf", **kw))


def _dsl(path, **kw):
    return DslTopology(TopologyParams(name=os.path.basename(path), topo_file=path, **kw))


def _raises(fn, *fragments):
    try:
        fn()
    except ValueError as err:
        msg = str(err)
        for f in fragments:
            assert f in msg, f"error message {msg!r} does not mention {f!r}"
        return
    raise AssertionError(f"expected ValueError mentioning {fragments}")


def _same(a, b, collective=Collective.ALLTOALL):
    assert a.passive_indices == b.passive_indices, (a.passive_indices, b.passive_indices)
    assert a.active_indices == b.active_indices
    da = build_demand(collective, a, len(a.active_indices))
    db = build_demand(collective, b, len(b.active_indices))
    assert np.array_equal(da, db)


def test_complement_equivalence():
    active = [0, 8, 9, 16, 100, 255]
    full = _rail()
    passive = [g for g in full.gpu_node_indices() if g not in active]
    a, p = _rail(active_node_indices=tuple(active)), _rail(passive_node_indices=tuple(passive))
    _same(a, p)
    _same(a, p, Collective.ALLGATHER)
    assert a.active_indices == active
    assert full.active_indices == full.gpu_node_indices() and full.passive_indices == []

    dfull = _dsl(SYCCL32)
    gpus = dfull.gpu_node_indices()
    active = gpus[:4] + gpus[-3:]
    _same(_dsl(SYCCL32, active_node_indices=tuple(active)),
          _dsl(SYCCL32, passive_node_indices=tuple(g for g in gpus if g not in active)))
    print("  [1] an active list and its passive complement resolve identically (rail256, syccl32)")


def test_ranges():
    assert expand_index_list(["0-3", 8, "10-10"]) == [0, 1, 2, 3, 8, 10]
    assert expand_index_list(("5",)) == [5]
    a = _rail(active_node_indices=("0-7", "64-71"))
    assert a.active_indices == list(range(8)) + list(range(64, 72))
    p = _rail(passive_node_indices=("8-255",))
    assert p.active_indices == list(range(8))
    print("  [2] 'lo-hi' ranges expand inclusively in both lists")


def test_refusals():
    switch = _rail().switch_indices[0]
    _raises(lambda: _rail(active_node_indices=(0, 1), passive_node_indices=(2,)), "not both")
    _raises(lambda: _rail(active_node_indices=(0, switch)), str(switch), "not GPUs")
    _raises(lambda: _rail(passive_node_indices=(10_000,)), "10000", "not GPUs")
    _raises(lambda: _rail(active_node_indices=("0-3", "2-5")), "[2, 3]", "more than once")
    _raises(lambda: _rail(active_node_indices=(7,)), "at least two")
    _raises(lambda: _rail(active_node_indices=()), "at least two")
    _raises(lambda: _rail(active_node_indices=("5-2",)), "5-2")
    _raises(lambda: _rail(active_node_indices=("x",)), "'x'")
    _raises(lambda: _dsl(ATTRS, active_node_indices=(0, 2)), "[2]", "passive=1")
    print("  [3] invalid participation input is refused, naming the offender")


def test_root_must_be_active():
    from teccl.solvers.base_formulation import BaseFormulation
    topo = _rail(active_node_indices=(0, 1, 2))

    class _Probe:
        pass

    probe = _Probe()
    probe.topology = topo
    _raises(lambda: BaseFormulation._validate_root(probe, 5), "passive")
    BaseFormulation._validate_root(probe, 1)
    print("  [4] a root outside the active set is refused")


def test_dsl_union():
    p = _dsl(ATTRS, passive_node_indices=(1,))
    assert p.passive_indices == [1, 2] and p.active_indices == [0]
    a = _dsl(ATTRS, active_node_indices=(0, 1))
    assert a.passive_indices == [2] and a.active_indices == [0, 1]
    print("  [5] DSL-declared passives union with a passive list and agree with an active one")


if __name__ == "__main__":
    print("participation input (active_node_indices / passive_node_indices)")
    test_complement_equivalence()
    test_ranges()
    test_refusals()
    test_root_must_be_active()
    test_dsl_union()
    print("participation tests OK")
