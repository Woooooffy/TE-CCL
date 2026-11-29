"""
ncclize for reducing collectives (teccl_ncclize.parse_reduces, taccl_ncclize's rrc / re lowering,
verify_ncclize.check_reduction / check_write_races). Gurobi-free: it lowers committed schedules.

  1. ReduceScatter on mini_1gpu_1nic (reducing at GPUs only): the first partial of a shard in a
     step is received with rrc, every further one in that step into a fresh scratch slot and
     added by a local `re` in the same threadblock, right after its receive; flow ids start at 1;
     the XML passes every structural check plus the symbolic exactly-once evaluation.
  2. Reduce(0) on the same topology: coll="reduce", same checks.
  3. The checks catch what they are for, on mutated XML: an `re` no longer ordered after the
     previous reduction of its slot is a write race, an rrc turned into a plain recv loses a
     contribution, and a partial delivered twice is counted twice.
  4. A record that merges at a reducing switch (in-switch reduction) is refused, not mis-lowered.
  5. The chained fan-in (section 8.2.2): every further partial is an rrc into the accumulator,
     ordered after the previous reduction of the slot, with no scratch and no `re`; it passes
     the same checks, and an rrc no longer ordered after its predecessor is a write race. The
     `auto` policy chains from 256 KiB and keeps scratch + re below.

Run from the repo root (in the teccl env):
    python -m teccl.ncclize.reduction_ncclize_test
"""
import copy
import json
import os
import sys

from lxml import etree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from teccl_ncclize import (FANIN_CHAIN_MIN_BYTES, build_algorithm,  # noqa: E402
                           fanin_chain_min_cnt, load_topology)
from taccl_ncclize import ChannelPolicy, ncclize                    # noqa: E402
from verify_ncclize import (check_connection_fifo, check_depid_deps,  # noqa: E402
                            check_reduction, check_write_races)

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
MINI = os.path.join(REPO, 'teccl/topologies/topology-dsl-frontend/examples/mini_1gpu_1nic.topo')


def lower(name, chain_min_cnt=None):
    with open(os.path.join(REPO, 'Schedules', name)) as f:
        schedule = json.load(f)
    (algo, keys, _sw, _view, rate, gates, _ranks) = build_algorithm(
        schedule, topology=load_topology(MINI))
    xml = ncclize(algo, channel_policy=ChannelPolicy.MatchTopology, old_format=True,
                  use_scratch=True, flow_path_keys=keys, flow_manifest=[], piece_rate=rate,
                  pacing_gates=gates, fanin_chain_min_cnt=chain_min_cnt)
    return ET.fromstring(xml.encode())


def all_checks(root):
    return (check_depid_deps(root) + check_connection_fifo(root) + check_write_races(root)
            + check_reduction(root))


def steps_of(root, kind):
    return [(g, tb, st) for g in root.findall('gpu') for tb in g.findall('tb')
            for st in tb.findall('step') if st.get('type') == kind]


def fanin(root):
    """The local reductions: every `re`, with the recv it adds (the step before it, into the
    scratch slot it reads)."""
    out = []
    for g, tb, st in steps_of(root, 're'):
        sts = tb.findall('step')
        recv = sts[sts.index(st) - 1]
        assert recv.get('type') == 'r' and st.get('srcbuf') == 's'
        assert (recv.get('dstbuf'), recv.get('dstoff')) == (st.get('srcbuf'), st.get('srcoff'))
        out.append((g, tb, st))
    return out


def test_reduce_scatter():
    root = lower('mini_1gpu_1nic_reduce_scatter_milp.json')
    assert root.get('coll') == 'reduce_scatter'
    receives = steps_of(root, 'rrc') + steps_of(root, 'r')
    assert len(receives) == len(steps_of(root, 's')) == 12
    assert fanin(root), 'a second same-step partial must arrive in scratch and be added by re'
    assert len(steps_of(root, 'r')) == len(fanin(root))
    ids = sorted({int(st.get('mscclflowid')) for _g, _tb, st in steps_of(root, 's')})
    assert ids[0] == 1 and ids == list(range(1, len(ids) + 1)), ids
    assert all_checks(root) == []
    print(f'  [1] ReduceScatter: {len(steps_of(root, "rrc"))} rrc + {len(fanin(root))} '
          f'scratch receives with re, flow ids 1..{ids[-1]}, every contribution exactly once')


def test_reduce():
    root = lower('mini_1gpu_1nic_reduce_milp.json')
    assert root.get('coll') == 'reduce'
    assert all_checks(root) == []
    print('  [2] Reduce(0): every contribution reaches the root exactly once')


def test_checks_catch_mutations():
    base = lower('mini_1gpu_1nic_reduce_scatter_milp.json')

    racy = copy.deepcopy(base)
    g, tb, st = fanin(racy)[0]
    assert st.get('depid') not in (None, '-1'), 'an re waits for the previous reduction'
    st.set('depid', '-1')
    st.set('deps', '-1')
    assert any('unordered' in e for e in check_write_races(racy))

    lossy = copy.deepcopy(base)
    _g, _tb, st = steps_of(lossy, 'rrc')[0]
    st.set('type', 'r')
    assert any('missing' in e for e in check_reduction(lossy))

    # A partial delivered twice: duplicate one send and its matching rrc.
    twice = copy.deepcopy(base)
    for g, tb, st in steps_of(twice, 's'):
        peer = twice.find(f"gpu[@id='{tb.get('send')}']/tb[@recv='{g.get('id')}']"
                          f"[@chan='{tb.get('chan')}']")
        if peer is None:
            continue
        net = [s for s in peer.findall('step') if s.get('type') in ('r', 'rrc')]
        recv = net[[s for s in tb.findall('step') if s.get('type') == 's'].index(st)]
        if recv.get('type') != 'rrc':
            continue
        for parent, step in ((tb, st), (peer, recv)):
            extra = copy.deepcopy(step)
            extra.set('s', str(len(parent.findall('step'))))
            extra.set('depid', '-1')
            extra.set('deps', '-1')
            parent.append(extra)
        break
    assert any('twice from [' in e and 'twice from []' not in e
               for e in check_reduction(twice)), check_reduction(twice)
    print('  [3] the checks catch an unordered re, a lost contribution and a double count')


def test_in_switch_refused():
    try:
        lower('mini_1gpu_1nic_reduce_scatter_innetwork_milp.json')
    except NotImplementedError as e:
        assert 'in-switch reduction lowering' in str(e)
    else:
        raise AssertionError('a merge at a reducing switch must not be lowered as GPU reductions')
    print('  [4] in-switch merges are refused')


def test_chained_fanin():
    scratch = lower('mini_1gpu_1nic_reduce_scatter_milp.json')
    chained = lower('mini_1gpu_1nic_reduce_scatter_milp.json', chain_min_cnt=0)
    assert not steps_of(chained, 're') and not steps_of(chained, 'r')
    assert all(g.get('s_chunks') == '0' for g in chained.findall('gpu'))
    rrc = steps_of(chained, 'rrc')
    assert len(rrc) == len(steps_of(chained, 's')) == len(steps_of(scratch, 's')) == 12
    # Every rrc names its own accumulator as src (dst = dst + arrival).
    assert all((st.get('srcbuf'), st.get('srcoff')) == (st.get('dstbuf'), st.get('dstoff'))
               for _g, _tb, st in rrc)
    # Same sends, same flow ids and rates: only the receiving side changed.
    def sends(root):
        return sorted((g.get('id'), tb.get('send'), st.get('srcbuf'), st.get('srcoff'),
                       st.get('mscclflowid'), st.get('rate'))
                      for g, tb, st in steps_of(root, 's'))
    assert sends(chained) == sends(scratch)
    chained_deps = [st for _g, _tb, st in rrc if st.get('depid') not in (None, '-1')]
    assert len(chained_deps) == len(fanin(scratch)), 'one ordered rrc per former scratch partial'
    assert all_checks(chained) == []

    racy = copy.deepcopy(chained)
    st = [s for _g, _tb, s in steps_of(racy, 'rrc') if s.get('depid') not in (None, '-1')][0]
    st.set('depid', '-1')
    st.set('deps', '-1')
    assert any('unordered' in e for e in check_write_races(racy))

    # auto: chain from FANIN_CHAIN_MIN_BYTES, scratch below; never for non-reductions.
    red = {'11-Reduces': []}
    assert fanin_chain_min_cnt(dict(red, **{'9-Chunk_Size': 262144e-9})) == 1
    assert fanin_chain_min_cnt(dict(red, **{'9-Chunk_Size': 16384e-9})) == 16
    assert fanin_chain_min_cnt(dict(red, **{'9-Chunk_Size': 1.0})) == 1
    assert fanin_chain_min_cnt(dict(red, **{'9-Chunk_Size': 1.0}), 'scratch') is None
    assert fanin_chain_min_cnt({'9-Chunk_Size': 1e-6}, 'chain') == 0
    assert fanin_chain_min_cnt({'9-Chunk_Size': 1.0}) is None
    assert FANIN_CHAIN_MIN_BYTES == 256 * 1024
    print(f'  [5] chained fan-in: {len(rrc)} rrc ({len(chained_deps)} ordered after the previous '
          f'reduction), no scratch or re; an unordered chain is caught; auto chains from 256 KiB')


if __name__ == '__main__':
    print('ncclize reductions:')
    test_reduce_scatter()
    test_reduce()
    test_checks_catch_mutations()
    test_in_switch_refused()
    test_chained_fanin()
    print('ncclize reduction tests OK')
