"""DemandLayout against the conventions it replaced, and its own invariants.

The fixed-size collectives used to hard-code their chunk labels in the demand builders and decode
them arithmetically in the stitch and in ncclize. The layout now does all three. These checks pin it
to the code it replaced -- copied verbatim below as LEGACY_* -- so that every existing solve, stitch
and XML is unchanged:

  [1] the demand tensors: bit-for-bit the legacy builders', every collective, several chunk-axis
      widths, with and without passive GPUs, on three topologies
  [2] addresses: the legacy ncclize decode (dst-major for AllToAll, src-major otherwise), which is
      taccl's alltoall(P).chunk_up(S) / allgather(P).chunk_up(S) numbering; Broadcast, whose one
      block now starts at 0, the same up to that offset
  [3] refinement labels: the legacy flat_schedule._chunk_label, and refined addresses = address * Q + j
  [4] uneven blocks, single destinations and arbitrary sets of them: every label decodes to a distinct block chunk, the addresses tile
      0 .. N-1, each sender's sorted addresses follow its send buffer and each receiver's its
      receive buffer, and labels interleave as specified
  [5] destinations of the rooted kinds, shapes, and validation
  [6] transfers as JSON: both ops, and the layout read back from a "12-Demand" section

Gurobi-free. Run from the repo root:
    PYTHONPATH=. python -m teccl.solvers.tests.demand_layout_test
"""
import itertools
import logging
from collections import defaultdict

import numpy as np

from teccl.input_data import Collective, TopologyParams
from teccl.solvers.demand import build_demand, participants, uniform_layout
from teccl.solvers.demand_layout import (ALLGATHER, ALLTOALL, BROADCAST, COPY, GATHER, KINDS, REDUCE,
                                         Block, DemandLayout, read_record, section_layout,
                                         write_record)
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
            assert DemandLayout.uniform_from_axis(kind, ranks, lay.width(), root) == lay
            seen = set()
            offset = ranks.index(root) * S if kind == BROADCAST else 0
            for si, s in enumerate(ranks):
                for label in range(lay.num_labels(s)):
                    a = lay.address(s, label)
                    assert a + offset == LEGACY_ncclize_address(kind == ALLTOALL, P, S, si, label), \
                        (kind, P, S, s, label)
                    seen.add(a)
            assert seen == set(range(lay.num_addresses())), (kind, P, S)
            if kind == ALLTOALL:
                for s, t, k in itertools.product(ranks, ranks, range(S)):
                    assert lay.block(s, k * P + ranks.index(t)) == (Block(s, (t,), S), k)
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


def test_uneven_blocks():
    rng = np.random.default_rng(7)
    for trial in range(40):
        P = int(rng.integers(1, 7))
        ranks = tuple(sorted(rng.choice(40, size=P, replace=False).tolist()))
        if trial % 2:
            pairs = [(s, (t,)) for s in ranks for t in ranks]
        else:
            pairs = sorted({(int(rng.choice(ranks)),
                             tuple(r for r in ranks if rng.random() < 0.5) or (ranks[0],))
                            for _ in range(6)})
        blocks = [Block(s, dsts, int(rng.integers(1, 5))) for s, dsts in pairs if rng.random() < 0.8]
        if not blocks:
            continue
        lay = DemandLayout(reversed(blocks))                        # the order given is no matter
        total = sum(b.chunks for b in blocks)
        assert lay.num_addresses() == total
        addresses = {}
        for s in lay.ranks:
            mine = [b for b in blocks if b.src == s]
            assert lay.num_labels(s) == sum(b.chunks for b in mine)
            got = [lay.block(s, label) for label in range(lay.num_labels(s))]
            # Interleaved: offsets never decrease, destination sets ascend within one offset.
            keys = [(k, b.dsts) for b, k in got]
            assert keys == sorted(keys) and len(set(keys)) == len(keys)
            for label, (b, k) in enumerate(got):
                assert b in mine and 0 <= k < b.chunks
                addresses[(b, k)] = lay.address(s, label)
                assert lay.destinations(s, label) == tuple(t for t in b.dsts if t != s)
        assert sorted(addresses.values()) == list(range(total))
        order = sorted(addresses, key=addresses.get)                # by destination set, then source
        assert order == sorted(order, key=lambda x: (x[0].dsts, x[0].src, x[1]))
        assert lay.tensor(max(lay.ranks) + 1).sum() == sum(b.chunks * len(b.receivers)
                                                            for b in blocks)
    print("[4] uneven blocks: labels interleave, addresses tile 0..N-1 in (destinations, source) "
          "order: 40 random layouts")


def test_rooted_and_validation():
    ranks = (2, 4, 6)
    g = DemandLayout.uniform(GATHER, ranks, 2, root=4)
    assert g.destinations(2, 1) == (4,) and g.destinations(4, 0) == ()
    b = DemandLayout.uniform(BROADCAST, ranks, 2, root=4)
    assert b.destinations(4, 1) == (2, 6) and b.num_labels(6) == 0 and b.ranks == ranks
    a = DemandLayout.uniform(ALLGATHER, ranks, 2)
    assert a.destinations(6, 0) == (2, 4)
    assert uniform_layout(Collective.REDUCE_SCATTER,
                          TwoPodRail(TopologyParams(name="TwoPodRail", chunk_size=1)), 2).shape() \
        == ALLGATHER
    assert (DemandLayout.uniform(ALLTOALL, ranks, 1).shape(), g.shape(), b.shape()) == (
        ALLTOALL, ALLTOALL, ALLGATHER)
    assert DemandLayout([Block(2, (4, 6), 1), Block(4, (6,), 1)]).shape() is None
    assert DemandLayout([Block(2, (4, 6), 1)]).shape() is None              # its source left out
    bad = [
        lambda: DemandLayout.uniform("alltoallw", ranks, 1),
        lambda: DemandLayout([Block(2, (6, 4), 1)]),
        lambda: DemandLayout([Block(2, (4, 4), 1)]),
        lambda: DemandLayout([Block(2, (), 1)]),
        lambda: DemandLayout([Block(2, (4,), -1)]),
        lambda: DemandLayout([Block(2, (4,), 1), Block(2, (4,), 2)]),
        lambda: DemandLayout.uniform(GATHER, ranks, 1, root=5),
        lambda: DemandLayout.uniform(ALLGATHER, ranks, 1, root=2),
        lambda: a.block(2, 2),
        lambda: a.refined(0),
        lambda: a.refine_label(2, 0, 2, 2),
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
    print(f"[5] rooted destinations, shapes; {len(bad) + 1} invalid layouts and queries refused")


def test_records():
    everyone = tuple(range(32))
    assert write_record(3, everyone, COPY, bytes=5) == {"src": 3, "dst": ["0-31"], "bytes": 5}
    assert write_record(3, everyone, REDUCE, bytes=5) == {"src": ["0-31"], "dst": 3, "bytes": 5}
    assert write_record(3, (4,), COPY) == {"src": 3, "dst": 4}
    assert write_record(3, (0, 1, 4, 5, 6, 9), COPY)["dst"] == [0, 1, "4-6", 9]
    for op, (s, dsts) in itertools.product((COPY, REDUCE), [(3, everyone), (3, (4,)), (1, (0, 1, 5))]):
        assert read_record(write_record(s, dsts, op), op) == (s, dsts)
    blocks = [Block(0, (0, 1, 2), 3), Block(2, (0, 1, 2), 1)]
    for op in (COPY, REDUCE):
        section = {"op": op, "transfers": [write_record(b.src, b.dsts, op, bytes=1, chunks=b.chunks)
                                           for b in blocks]}
        assert section_layout(section) == DemandLayout(blocks)
    print("[6] transfers as JSON: runs abbreviated, both ops read back, a section gives its layout")


if __name__ == "__main__":
    test_tensors_match_legacy()
    test_addresses_match_legacy_ncclize()
    test_refinement()
    test_uneven_blocks()
    test_rooted_and_validation()
    test_records()
    print("demand_layout_test: all passed")
