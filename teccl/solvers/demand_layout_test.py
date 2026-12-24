"""DemandLayout against the conventions it replaced, and its own invariants.

The fixed-size collectives used to hard-code their chunk labels in the demand builders and decode
them arithmetically in the stitch and in ncclize. The layout now does all three. These checks pin it
to the code it replaced -- copied verbatim below as LEGACY_* -- so that every existing solve, stitch
and XML is unchanged:

  [1] the demand tensors: bit-for-bit the legacy builders', every collective, several chunk-axis
      widths, with and without passive GPUs, on three topologies
  [2] addresses: the legacy ncclize decode (dst-major for AllToAll, src-major otherwise), which is
      taccl's alltoall(P).chunk_up(S) / allgather(P).chunk_up(S) numbering
  [3] refinement labels: the legacy flat_schedule._chunk_label, and refined addresses = address * Q + j
  [4] a non-uniform AllToAllV: every label decodes to a distinct block chunk, the addresses tile
      0 .. N-1, each sender's sorted addresses follow its send buffer and each receiver's its
      receive buffer, and labels interleave as specified
  [5] destinations of the rooted kinds, and validation

Gurobi-free. Run from the repo root:
    PYTHONPATH=. python -m teccl.solvers.demand_layout_test
"""
import itertools
import logging
from collections import defaultdict

import numpy as np

from teccl.input_data import Collective, TopologyParams
from teccl.solvers.demand import build_demand, participants, uniform_layout
from teccl.solvers.demand_layout import (ALLGATHER, ALLTOALL, BROADCAST, GATHER, KINDS,
                                         DemandLayout)
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster
from teccl.topologies.two_pod_rail import TwoPodRail

logging.disable(logging.WARNING)


# --- the code the layout replaced, verbatim ---------------------------------------------------

def LEGACY_all_gather_demand(parts, n, num_chunks):
    demand = np.zeros((n, n, num_chunks), dtype=np.int32)
    for s in parts:
        for t in parts:
            if s == t:
                continue
            demand[s][t][:] = 1
    return demand


def LEGACY_all_to_all_demand(parts, n, num_chunks):
    gpus = len(parts)
    device_chunk_map = defaultdict(int)
    for i, d in enumerate(parts):
        device_chunk_map[d] = i
    demand = np.zeros((n, n, num_chunks), dtype=np.int32)
    for s in parts:
        for t in parts:
            if s == t:
                continue
            for c in range(num_chunks // gpus):
                demand[s][t][device_chunk_map[t] + c * gpus] = 1
    return demand


def LEGACY_gather_demand(parts, n, num_chunks, root):
    demand = np.zeros((n, n, num_chunks), dtype=np.int32)
    for s in parts:
        if s == root:
            continue
        demand[s][root][:] = 1
    return demand


def LEGACY_broadcast_demand(parts, n, num_chunks, root):
    demand = np.zeros((n, n, num_chunks), dtype=np.int32)
    for t in parts:
        if t == root:
            continue
        demand[root][t][:] = 1
    return demand


def LEGACY_ncclize_address(dst_major, P, num_subchunks, src_slot, label):
    """teccl_ncclize.parse_flows' chunk_id_of (parse_flows_lp / parse_sends agree with it)."""
    if not dst_major:
        return src_slot * num_subchunks + label
    dst_slot, rep = label % P, label // P
    return (dst_slot * P + src_slot) * num_subchunks + rep


def LEGACY_chunk_label(ci, subdivision, dst_major, num_gpus, dst_dense):
    """flat_schedule._chunk_label: ci is the REFINED index original * Q + j."""
    if not dst_major:
        return ci
    original, j = divmod(ci, subdivision)
    dst, c = original % num_gpus, original // num_gpus
    assert dst == dst_dense
    return dst + (c * subdivision + j) * num_gpus


# --- helpers -----------------------------------------------------------------------------------

def _topologies():
    out = []
    for cls in (HeteroTaperedCluster, TwoPodRail):
        out.append(cls(TopologyParams(name=cls.__name__, chunk_size=1)))
        topo = cls(TopologyParams(name=cls.__name__, chunk_size=1))
        gpus = participants(topo)
        out.append(cls(TopologyParams(name=cls.__name__, chunk_size=1,
                                      passive_node_indices=gpus[1::3])))
    return out


# --- tests ---------------------------------------------------------------------------------------

def test_tensors_match_legacy():
    n_cases = 0
    for topo in _topologies():
        parts, n = participants(topo), len(topo.capacity)
        P = len(parts)
        root = parts[len(parts) // 2]
        for axis in (1, 2, 3, P, 2 * P, 2 * P + 1):
            cases = [
                (Collective.ALLGATHER, LEGACY_all_gather_demand(parts, n, axis)),
                (Collective.REDUCE_SCATTER, LEGACY_all_gather_demand(parts, n, axis)),
                (Collective.ALLTOALL, LEGACY_all_to_all_demand(parts, n, axis)),
                (Collective.GATHER, LEGACY_gather_demand(parts, n, axis, root)),
                (Collective.BROADCAST, LEGACY_broadcast_demand(parts, n, axis, root)),
                (Collective.REDUCE, LEGACY_broadcast_demand(parts, n, axis, root)),
            ]
            for collective, legacy in cases:
                new = build_demand(collective, topo, axis, root)
                assert new.dtype == legacy.dtype and new.shape == legacy.shape, (collective, axis)
                assert np.array_equal(new, legacy), (type(topo).__name__, collective, axis)
                n_cases += 1
    print(f"[1] demand tensors identical to the legacy builders: {n_cases} cases")


def test_addresses_match_legacy_ncclize():
    n_cases = 0
    for P, S in itertools.product((1, 2, 5, 8), (1, 2, 3)):
        ranks = tuple(range(3, 3 + 2 * P, 2))          # non-dense node ids: slots != ids
        for kind in KINDS:
            root = ranks[-1] if kind in (GATHER, BROADCAST) else None
            lay = DemandLayout.uniform(kind, ranks, S, root)
            # ncclize recovers the layout from the largest label it sees.
            assert DemandLayout.uniform_from_axis(kind, ranks, lay.width(), root).counts == lay.counts
            seen = set()
            for si, s in enumerate(ranks):
                for label in range(lay.num_labels(s)):
                    a = lay.address(s, label)
                    assert a == LEGACY_ncclize_address(kind == ALLTOALL, P, S, si, label), \
                        (kind, P, S, s, label)
                    seen.add(a)
            assert seen == set(range(lay.num_addresses())), (kind, P, S)
            if kind == ALLTOALL:
                for s, t in itertools.product(ranks, ranks):
                    for k in range(S):
                        assert lay.label(s, t, k) == k * P + ranks.index(t)
            n_cases += 1
    print(f"[2] addresses identical to the legacy ncclize decode (taccl chunk_up numbering): "
          f"{n_cases} layouts")


def test_refinement():
    n_cases = 0
    for P, S, Q in itertools.product((2, 5), (1, 3), (1, 2, 4)):
        ranks = tuple(range(P))
        for kind in KINDS:
            root = 0 if kind in (GATHER, BROADCAST) else None
            lay = DemandLayout.uniform(kind, ranks, S, root)
            fine = lay.refined(Q)
            for s in ranks:
                for label in range(lay.num_labels(s)):
                    dests = lay.destinations(s, label)
                    for j in range(Q):
                        new = lay.refine_label(s, label, j, Q)
                        if dests:
                            dst = dests[0]
                            assert new == LEGACY_chunk_label(label * Q + j, Q, kind == ALLTOALL, P,
                                                             ranks.index(dst)), (kind, s, label, j)
                        assert fine.address(s, new) == lay.address(s, label) * Q + j
                        assert fine.destinations(s, new) == dests
            n_cases += 1
    print(f"[3] refined labels identical to the legacy stitch labels; refined address = "
          f"address * Q + j: {n_cases} layouts")


def test_nonuniform_alltoallv():
    rng = np.random.default_rng(7)
    for trial in range(20):
        P = int(rng.integers(1, 7))
        ranks = tuple(sorted(rng.choice(40, size=P, replace=False).tolist()))
        counts = rng.integers(0, 4, size=(P, P))
        if trial % 4 == 0:
            counts[rng.integers(P)] = 0                 # a rank that sends nothing
        lay = DemandLayout(ALLTOALL, ranks, counts.tolist())
        assert lay.num_addresses() == counts.sum()
        addresses = {}
        for si, s in enumerate(ranks):
            assert lay.num_labels(s) == counts[si].sum()
            blocks = [lay.block(s, label) for label in range(lay.num_labels(s))]
            # Interleaved: offsets never decrease, destinations ascend within one offset.
            keys = [(k, ranks.index(t)) for t, k in blocks]
            assert keys == sorted(keys) and len(set(keys)) == len(keys)
            for label, (t, k) in enumerate(blocks):
                assert lay.label(s, t, k) == label
                assert 0 <= k < counts[si][ranks.index(t)]
                addresses[(s, t, k)] = lay.address(s, label)
                assert lay.destinations(s, label) == (() if t == s else (t,))
        assert sorted(addresses.values()) == list(range(int(counts.sum())))
        for s in ranks:          # send buffer: ascending destination, then offset
            mine = sorted((a, (ranks.index(t), k)) for (x, t, k), a in addresses.items() if x == s)
            assert [b for _a, b in mine] == sorted(b for _a, b in mine)
        for t in ranks:          # receive buffer: ascending source, then offset, contiguous
            mine = sorted((a, (ranks.index(s), k)) for (s, x, k), a in addresses.items() if x == t)
            assert [b for _a, b in mine] == sorted(b for _a, b in mine)
            if mine:
                assert mine[-1][0] - mine[0][0] == len(mine) - 1
        tensor = lay.tensor(max(ranks) + 1)
        assert tensor.sum() == counts.sum() - np.trace(counts)
    print("[4] AllToAllV: labels interleave and invert, addresses tile 0..N-1 in send- and "
          "receive-buffer order: 20 random layouts")


def test_rooted_and_validation():
    ranks = (2, 4, 6)
    g = DemandLayout.uniform(GATHER, ranks, 2, root=4)
    assert g.destinations(2, 1) == (4,) and g.destinations(4, 0) == ()
    b = DemandLayout.uniform(BROADCAST, ranks, 2, root=4)
    assert b.destinations(4, 1) == (2, 6) and b.destinations(6, 0) == ()
    a = DemandLayout.uniform(ALLGATHER, ranks, 2)
    assert a.destinations(6, 0) == (2, 4)
    assert uniform_layout(Collective.REDUCE_SCATTER,
                          TwoPodRail(TopologyParams(name="TwoPodRail", chunk_size=1)), 2).kind \
        == ALLGATHER
    bad = [
        lambda: DemandLayout("alltoallw", ranks, [1, 1, 1]),
        lambda: DemandLayout(ALLTOALL, (4, 2), [[1, 1], [1, 1]]),
        lambda: DemandLayout(ALLTOALL, ranks, [1, 1, 1]),
        lambda: DemandLayout(ALLGATHER, ranks, [1, -1, 1]),
        lambda: DemandLayout(GATHER, ranks, [1, 1, 1], root=5),
        lambda: DemandLayout(ALLGATHER, ranks, [1, 1, 1], root=2),
        lambda: a.block(2, 2),
        lambda: a.refined(0),
        lambda: a.tensor(7, width=1),
    ]
    for i, f in enumerate(bad):
        try:
            f()
        except (ValueError, KeyError):
            continue
        raise AssertionError(f"invalid case {i} was accepted")
    try:
        a.address(3, 0)
    except KeyError as e:
        assert "not a participant" in str(e)
    else:
        raise AssertionError("a non-participant source was accepted")
    print(f"[5] rooted destinations; {len(bad) + 1} invalid layouts and queries refused")


if __name__ == "__main__":
    test_tensors_match_legacy()
    test_addresses_match_legacy_ncclize()
    test_refinement()
    test_nonuniform_alltoallv()
    test_rooted_and_validation()
    print("demand_layout_test: all passed")
