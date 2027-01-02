"""Schedules from demand files through ncclize (teccl/docs/demand_input_design.md §7): the layout read from
"12-Demand", collectives built from it, `coll`, `chunkbytes`, the layout sidecar, and
verify_ncclize's layout postcondition.

Gurobi-free:
  [1] T6: the layout builders on a UNIFORM layout give exactly the per-rank collectives chunked up
      by the block size -- alltoall / allgather / reduce_scatter, and the _subset variants under
      partial participation -- the same addresses held by the same ranks before and after
  [2] an uneven layout: every address held by its source and wanted by its destination(s), and
      each rank's sorted input / output addresses come out in send / receive displacement order
Gurobi (seconds each; tiny models on mini_2gpu_1nic, four ranks, four relay-only GPUs):
  [3] T8: a skewed AllToAllV under a name of its own, LP and MILP; GPU 3 is in no transfer, so it may
      only relay. Lowered and
      checked: depid integrity, connection FIFO order, the layout postcondition, coll = that name,
      chunkbytes, the sidecar
  [4] T8/T11: a skewed AllGatherV (a zero contributor), MILP and LP
  [5] T11: a skewed ReduceScatterV, solved through its dual and from the saved AllGatherV schedule;
      the reduction checks (every contribution exactly once, no write race) and the layout's
      shard placement
  [6] a hierarchical AllToAllV (HeteroTaperedCluster, an LP level rounded up) passes every check
Gurobi-free, on committed schedules:
  [7] a uniform schedule restated as its v-collective -- one chunk per block, with the
      schedule's S chunks per block as the 12-Demand refinement Q -- lowers to the SAME ops: the
      refined layout reproduces the uniform one (legacy flows, LP paths, 10-Sends, 11-Reduces,
      partial participation); only coll and chunkbytes differ, and the layout check passes
Gurobi again:
  [8] a fixed-size Broadcast from a root other than the first participant lowers (it could not
      since P2: the parsers and broadcast(N, root) addressed the root's block differently)

Run from the repo root:
    PYTHONPATH=. conda run -n teccl python -m teccl.ncclize.tests.vcollective_test
"""
import contextlib
import io
import json
import logging
import os
import sys
import tempfile

import numpy as np
from lxml import etree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # teccl/ncclize
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from taccl_collectives import (allgather, allgather_subset, alltoall, alltoall_subset,  # noqa: E402
                               broadcast, from_layout, gather, reduce_scatter,
                               reduce_scatter_from_layout)
from teccl.demand_gen.basic import from_counts, from_matrix  # noqa: E402
from teccl.solvers.demand_layout import (ALLGATHER, ALLTOALL, BROADCAST, COPY, GATHER,  # noqa: E402
                                         REDUCE, Block, DemandLayout, pairs_of, write_record)

logging.disable(logging.WARNING)


def _signature(coll):
    """What a collective means to ncclize: per address, the (holders, wanters) of each chunk at
    it, and per rank the input and output ADDRESS sets (Algorithm.make_implementation)."""
    by_addr = {}
    for c in coll.chunks():
        by_addr.setdefault(coll.address(c), []).append(
            (frozenset(coll.pre_rank(c)), frozenset(coll.post_rank(c))))
    per_rank = []
    for r in coll.ranks():
        ins = frozenset(coll.address(c) for c in coll.chunks() if coll.precondition(r, c))
        outs = frozenset(coll.address(c) for c in coll.chunks() if coll.postcondition(r, c))
        per_rank.append((ins, outs))
    return {a: sorted(v, key=repr) for a, v in by_addr.items()}, per_rank, coll.is_combining


def test_uniform_builders():
    n = 0
    for N in (2, 3, 5):
        for parts in ([*range(N)], [0, N - 1] if N > 2 else None):
            if parts is None:
                continue
            rank_of = {r: r for r in range(N)}
            partial = len(parts) < N
            for S in (1, 2, 3):
                a2a = (alltoall_subset(N, parts) if partial else alltoall(N)).chunk_up(S)
                got = from_layout(N, DemandLayout.uniform(ALLTOALL, parts, S), rank_of,
                                  'Alltoall')
                assert _signature(got) == _signature(a2a), (N, parts, S, 'alltoall')
                ag = (allgather_subset(N, parts) if partial else allgather(N)).chunk_up(S)
                got = from_layout(N, DemandLayout.uniform(ALLGATHER, parts, S), rank_of,
                                  'Allgather')
                assert _signature(got) == _signature(ag), (N, parts, S, 'allgather')
                if not partial:
                    rs = reduce_scatter(N).chunk_up(S)
                    got = reduce_scatter_from_layout(N, DemandLayout.uniform(ALLGATHER, parts, S),
                                                     rank_of, 'ReduceScatter')
                    assert _signature(got) == _signature(rs), (N, S, 'reduce_scatter')
                    # chunk_up on top (the LP's M pieces) keeps them equal
                    assert (_signature(got.chunk_up(2))
                            == _signature(reduce_scatter(N).chunk_up(S * 2)))
                n += 1
            if partial:
                continue
            for root in (0, N - 1):
                for S in (1, 2):
                    got = from_layout(N, DemandLayout.uniform(GATHER, parts, S, root), rank_of,
                                      'Gather', root)
                    assert _signature(got) == _signature(gather(N, root).chunk_up(S)), (N, root)
                    got = from_layout(N, DemandLayout.uniform(BROADCAST, parts, S, root), rank_of,
                                      'Broadcast', root)
                    assert _signature(got) == _signature(broadcast(N, root).chunk_up(S)), (N, root)
                    n += 2
    print(f"  [1] T6: uniform layouts give the per-rank collectives' chunks ({n} cases, full and "
          f"partial participation; Gather and Broadcast at every root)")


def test_uneven_layout():
    # ranks are node ids 1, 4, 6 (a relay-only GPU at 0, 2, 3, 5 in a rank space of 7)
    ranks = (1, 4, 6)
    rank_of = {r: r for r in range(7)}
    C = [[1, 2, 0], [0, 1, 3], [2, 0, 1]]
    lay = DemandLayout(Block(s, (t,), C[i][j]) for i, s in enumerate(ranks)
                       for j, t in enumerate(ranks) if C[i][j])
    coll = from_layout(7, lay, rank_of, 'AlltoallV')
    assert coll.name.startswith('AlltoallV(') and coll.num_chunks == sum(map(sum, C))
    ends = {}                                                   # address -> (source, destination)
    for s in ranks:
        for label in range(lay.num_labels(s)):
            block, _k = lay.block(s, label)
            a = lay.address(s, label)
            ends[a] = (s, block.dsts[0])
            assert coll.pre_rank(a) == {s} and coll.post_rank(a) == set(block.dsts)
    for i, s in enumerate(ranks):
        ins = sorted(a for a in range(coll.num_chunks) if coll.precondition(s, a))
        assert [ends[a][1] for a in ins] == [t for j, t in enumerate(ranks) for _ in range(C[i][j])]
        outs = sorted(a for a in range(coll.num_chunks) if coll.postcondition(s, a))
        assert [ends[a][0] for a in outs] == [x for j, x in enumerate(ranks) for _ in range(C[j][i])]
    for r in (0, 2, 3, 5):
        assert not any(coll.precondition(r, a) or coll.postcondition(r, a)
                       for a in range(coll.num_chunks))
    agl = DemandLayout([Block(1, ranks, 3), Block(6, ranks, 2)])            # GPU 4 only receives
    ag = from_layout(7, agl, rank_of, 'AllgatherV')
    assert ag.name.startswith('AllgatherV(') and ag.num_chunks == 5
    assert all(ag.post_rank(a) == set(ranks) for a in range(5))
    rs = reduce_scatter_from_layout(7, agl, rank_of, 'ReduceScatterV')
    assert rs.is_combining and rs.num_chunks == 5 * 3 and rs.name.startswith('ReduceScatterV(')
    assert {rs.address(c) for c in rs.chunks() if rs.post_rank(c) == {1}} == {0, 1, 2}
    print("  [2] an uneven layout: holders and wanters per address; sorted addresses are "
          "send / receive displacement order; relay-only GPUs own nothing")


# --- end to end ------------------------------------------------------------------------------

GPUS = [0, 2, 3, 5]
SKEWED_A2AV = [[1, 3, 0, 1],          # GPU 3 sends and receives nothing
               [2, 1, 0, 2],
               [0, 0, 0, 0],
               [1, 2, 0, 1]]
SKEWED_AGV = [3, 1, 0, 1]


def _lower_and_check(path, *, hierarchical=False, topology=None):
    from teccl_ncclize import write_layout_sidecar
    from verify_ncclize import (check_connection_fifo, check_depid_deps, check_layout,
                                check_reduction, check_write_races, generate)

    with contextlib.redirect_stdout(io.StringIO()):
        xml, algo, schedule = generate(path, hierarchical=hierarchical, topology=topology)
    root = ET.fromstring(xml.encode('utf-8'))
    errors = check_depid_deps(root) + check_connection_fifo(root)
    assert not errors, errors[:5]
    reducing = '11-Reduces' in schedule
    errors = check_layout(root, algo.demand_layout, algo.xml_rank_of, algo.xml_subdivision, reducing)
    assert not errors, errors[:5]
    wrong = DemandLayout(Block(b.src, b.dsts, b.chunks + (b is algo.demand_layout.blocks[0]))
                         for b in algo.demand_layout.blocks)        # the check can fail
    assert check_layout(root, wrong, algo.xml_rank_of, algo.xml_subdivision, reducing)
    coll = schedule['0-Collective']
    assert root.get('coll') == coll, (root.get('coll'), coll)
    if reducing:
        errors = check_write_races(root) + check_reduction(root)
        assert not errors, errors[:5]
    sec = schedule['12-Demand']
    F = algo.xml_subdivision
    want = sec['unit_bytes'] / (sec.get('refinement', 1) * F)
    assert abs(float(root.get('chunkbytes')) - want) <= 1e-9 * want, (root.get('chunkbytes'), want)
    xml_path = path.replace('.json', '.xml')
    with open(xml_path, 'w') as f:
        f.write(xml)
    side = write_layout_sidecar(xml_path, schedule, algo)
    with open(side) as f:
        sidecar = json.load(f)
    gpus = {int(g.get('id')): g for g in root.findall('gpu')}
    for entry in sidecar['per_rank']:
        g = gpus[entry['rank']]
        if sidecar['kind'] == 'alltoall':
            assert sum(entry['send_chunks']) == int(g.get('i_chunks'))
            assert sum(entry['recv_chunks']) == int(g.get('o_chunks'))
        elif not reducing:
            assert entry['chunks'] == int(g.get('i_chunks'))
    return root, schedule, algo, sidecar


def _gb(sizes):
    return np.asarray(sizes) * 10 ** 9


def test_flat_a2av(d):
    from teccl.input_data import Formulation
    from teccl.scheduler import TECCLSolver
    from teccl.solvers.tests.demand_test import _input

    for formulation in (Formulation.LP, Formulation.MILP):
        path = os.path.join(d, f'a2av_{formulation.name}.json')
        ui = _input(from_matrix(_gb(SKEWED_A2AV), GPUS, name='my-a2a'), formulation, path,
                    num_epochs=16)
        with contextlib.redirect_stdout(io.StringIO()):
            TECCLSolver(ui).solve()
        root, sched, algo, side = _lower_and_check(path)
        assert root.get('coll') == side['collective'] == 'my-a2a' and root.get('inplace') == '0'
        assert side['ranks'] == [0, 2, 5]
        print(f"  [3] {formulation.name} AllToAllV: {len(root.findall('.//step'))} XML steps, "
              f"M={algo.xml_subdivision}, chunkbytes {root.get('chunkbytes')}; every check passes "
              f"(coll 'my-a2a'; GPU 3 holds nothing)")


def test_flat_agv(d):
    from teccl.input_data import Formulation
    from teccl.scheduler import TECCLSolver
    from teccl.solvers.tests.demand_test import _input

    paths = {}
    for formulation in (Formulation.MILP, Formulation.LP):
        path = os.path.join(d, f'agv_{formulation.name}.json')
        ui = _input(from_counts(_gb(SKEWED_AGV), GPUS), formulation, path, num_epochs=16)
        with contextlib.redirect_stdout(io.StringIO()):
            TECCLSolver(ui).solve()
        root, sched, algo, side = _lower_and_check(path)
        F = algo.xml_subdivision
        assert root.get('inplace') == '1' and side['displs'] == [x * F for x in (0, 3, 4, 4)]
        paths[formulation] = path
        print(f"  [4] {formulation.name} AllGatherV: {len(root.findall('.//step'))} XML steps; "
              f"every rank ends with every block at its displacement")
    return paths[Formulation.MILP]


def test_rsv(d, agv_path):
    from teccl.input_data import Formulation
    from teccl.scheduler import TECCLSolver
    from teccl.solvers.tests.demand_test import _input

    demand = from_counts(_gb(SKEWED_AGV), GPUS, REDUCE)
    for tag, reuse in (('solved', None), ('reused', agv_path)):
        path = os.path.join(d, f'rsv_{tag}.json')
        ui = _input(demand, Formulation.MILP, path, num_epochs=16)
        if reuse:
            ui.instance.dual_schedule_file = reuse
        with contextlib.redirect_stdout(io.StringIO()):
            TECCLSolver(ui).solve()
        root, sched, algo, side = _lower_and_check(path)
        print(f"  [5] ReduceScatterV ({tag}): {len(sched['11-Reduces'])} reduce records; every "
              f"owner ends with every contribution once, its shard at its displacement")


def test_hierarchical_a2av(d):
    from teccl.examples.tests.hierarchy_level_ceil_test import _input
    from teccl.input_data import Formulation
    from teccl.scheduler import TECCLSolver

    cwd = os.getcwd()
    os.makedirs(os.path.join(d, 'Schedules'), exist_ok=True)
    path = os.path.join(d, 'hier_a2av.json')
    ui = _input(Formulation.LP, {'gcd_multiple': 4}, path)
    os.chdir(d)
    try:
        if not os.path.exists('teccl'):
            os.symlink(os.path.join(cwd, 'teccl'), 'teccl')
        with contextlib.redirect_stdout(io.StringIO()):
            TECCLSolver(ui).solve()
    finally:
        os.chdir(cwd)
    root, sched, algo, side = _lower_and_check(path, hierarchical=True)
    Q = sched['12-Demand']['refinement']
    print(f"  [6] hierarchical AllToAllV (LP level, unit 4, ceil): refinement Q={Q}, "
          f"{len(root.findall('.//step'))} XML steps; every check passes")


RESTATED = [
    'teccl/examples/schedules/fat_tree_pod_alltoall_schedule_2chunks.json',
    'teccl/examples/schedules/fat_tree_pod_single_spine_partial_alltoall_schedule_2chunks.json',
    'Schedules/coarse_hetero_alltoall_flat.json',
    'Schedules/hetero_hier_allgather_milp_holder_2chunks_flat.json',
    'Schedules/mini_2gpu_2nic_hier_allgather_milp_holder_coarse.json',
    'Schedules/mini_1gpu_1nic_reduce_scatter_milp.json',
]
V_NAME = {'alltoall': 'alltoallv', 'allgather': 'allgatherv', 'reduce_scatter': 'reduce_scatterv'}


def _restate(schedule):
    """`schedule` as its v-collective: blocks of one chunk refined by the schedule's S."""
    import re

    from teccl_ncclize import detect_collective

    coll = detect_collective(schedule)
    if '11-Reduces' in schedule:
        recs = schedule['11-Reduces']
        ranks = sorted({r['from'] for r in recs} | {leg['from'] for r in recs for leg in r['legs']})
        S = max(r['chunk'] for r in recs) + 1
    else:
        ends = [tuple(map(int, re.match(r'Demand at (\d+) for chunk (\d+) from (\d+)', k).groups()))
                for k in schedule['8-Chunk paths']]
        ranks = sorted({e[0] for e in ends} | {e[2] for e in ends})
        top = max(e[1] for e in ends)
        S = top // len(ranks) + 1 if coll == 'alltoall' else top + 1
    kind = ALLTOALL if coll == 'alltoall' else ALLGATHER
    unit = round(schedule.get('9-Chunk_Size', 1.0) * 1e9 * S)
    v = dict(schedule)
    v['0-Collective'] = V_NAME[coll]
    op = REDUCE if '11-Reduces' in schedule else COPY
    v['12-Demand'] = {'collective': V_NAME[coll], 'op': op, 'unit_bytes': unit, 'rounding': 'exact',
                      'refinement': S,
                      'transfers': [write_record(s, dsts, op, bytes=unit, chunks=1)
                                    for s, dsts in pairs_of(kind, ranks)]}
    return v, S


def test_restated_fixed(d):
    from verify_ncclize import check_layout, generate

    def strip(xml):
        root = ET.fromstring(xml.encode('utf-8'))
        for a in ('coll', 'chunkbytes'):
            root.attrib.pop(a, None)
        return ET.tostring(root)

    for path in RESTATED:
        with open(path) as f:
            fixed = json.load(f)
        v, S = _restate(fixed)
        vpath = os.path.join(d, 'restated_' + os.path.basename(path))
        with open(vpath, 'w') as f:
            json.dump(v, f)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            xml_f, _a, _s = generate(path, hierarchical=True)
            xml_v, algo, _s = generate(vpath, hierarchical=True)
        assert strip(xml_f) == strip(xml_v), path
        root = ET.fromstring(xml_v.encode('utf-8'))
        assert root.get('coll') == v['0-Collective'], root.get('coll')
        errors = check_layout(root, algo.demand_layout, algo.xml_rank_of, algo.xml_subdivision,
                              '11-Reduces' in v)
        assert not errors, (path, errors[:3])
        print(f"  [7] {os.path.basename(path)}: as {v['0-Collective']} with Q={S}, "
              f"the same {len(root.findall('.//step'))} XML steps; the layout check passes")


def test_broadcast_root(d):
    """A uniform Broadcast from a root that is not the first participant: the parsers and the
    collective must give the root's block the same addresses, so both take them from the layout."""
    from teccl.input_data import Collective, Formulation
    from teccl.scheduler import TECCLSolver
    from teccl.solvers.tests.demand_test import _input
    from verify_ncclize import check_connection_fifo, check_depid_deps, generate

    path = os.path.join(d, 'bcast_root3.json')
    ui = _input(Collective.BROADCAST, Formulation.MILP, path, num_epochs=12)
    ui.instance.root = 3
    with contextlib.redirect_stdout(io.StringIO()):
        TECCLSolver(ui).solve()
        xml, algo, _s = generate(path)
    root = ET.fromstring(xml.encode('utf-8'))
    assert not check_depid_deps(root) + check_connection_fifo(root)
    assert root.get('chunkbytes') is None and algo.chunk_bytes is None    # fixed-size: unchanged
    print(f"  [8] Broadcast from root 3 (participant slot 2) lowers: "
          f"{len(root.findall('.//step'))} XML steps, check_implements passes")


if __name__ == '__main__':
    print('variable-size collectives through ncclize')
    test_uniform_builders()
    test_uneven_layout()
    with tempfile.TemporaryDirectory() as tmp:
        test_flat_a2av(tmp)
        agv = test_flat_agv(tmp)
        test_rsv(tmp, agv)
        test_hierarchical_a2av(tmp)
        test_restated_fixed(tmp)
        test_broadcast_root(tmp)
    print('vcollective tests OK')
