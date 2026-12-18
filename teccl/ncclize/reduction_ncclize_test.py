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
  4. In-switch reduction (teccl/reduction_design.md 8.3), on mini_1gpu_1nic with every leaf and
     spine reducing: a record whose legs merge at a switch lowers to one send per contributor and
     ONE rrc at the receiver in a threadblock recv="c1,c2", all on the tree's one flow id; the
     switch JSON reduces exactly where the legs meet (expected = in_ports = 2) and passes
     check_switch_routes; the symbolic evaluation sums the merged stream. Dropping a contributor
     from a recv list is caught, and multicast=False lowers the same schedule with the partials
     summed at the GPU instead.
  5. The chained fan-in (section 8.2.2): every further partial is an rrc into the accumulator,
     ordered after the previous reduction of the slot, with no scratch and no `re`; it passes
     the same checks, and an rrc no longer ordered after its predecessor is a write race. The
     `auto` policy chains from 256 KiB and keeps scratch + re below.
  6. A merge across a 2-cable link (port_split gives each link of the in-tree one cable): the
     switch table's in_ports and ports name the cables the legs took, and the merged stream
     leaves on one.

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
                           build_switch_routes, check_switch_routes, fanin_chain_min_cnt,
                           load_topology)
from taccl_ncclize import ChannelPolicy, ncclize                    # noqa: E402
from verify_ncclize import (check_connection_fifo, check_depid_deps,  # noqa: E402
                            check_reduction, check_write_races)

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
MINI = os.path.join(REPO, 'teccl/topologies/topology-dsl-frontend/examples/mini_1gpu_1nic.topo')


def lower(name, chain_min_cnt=None, multicast=True, routes_out=None):
    with open(os.path.join(REPO, 'Schedules', name)) as f:
        schedule = json.load(f)
    topology = load_topology(MINI)
    (algo, keys, sw, _view, rate, gates, ranks) = build_algorithm(
        schedule, topology=topology, multicast=multicast)
    manifest = []
    xml = ncclize(algo, channel_policy=ChannelPolicy.MatchTopology, old_format=True,
                  use_scratch=True, flow_path_keys=keys, flow_manifest=manifest, piece_rate=rate,
                  pacing_gates=gates, fanin_chain_min_cnt=chain_min_cnt)
    if routes_out is not None:
        routes_out.update(build_switch_routes(
            manifest, sw, set(topology.programmable_switch_indices),
            physical_port=topology.physical_port, gpu_rank_map=ranks, topology=topology))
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


def test_in_switch_merge():
    name = 'mini_1gpu_1nic_reduce_scatter_innetwork_milp.json'
    with open(os.path.join(REPO, 'Schedules', name)) as f:
        merges = [r for r in json.load(f)['11-Reduces'] if len(r['legs']) > 1]
    assert merges, 'the in-network sample must merge at a switch'
    routes = {}
    root = lower(name, routes_out=routes)
    assert all_checks(root) == []

    merged = [(g, tb) for g in root.findall('gpu') for tb in g.findall('tb')
              if ',' in tb.get('recv')]
    assert len(merged) == len(merges), (len(merged), len(merges))
    for g, tb in merged:
        contributors = tb.get('recv').split(',')
        assert len(contributors) == 2 and tb.get('send') == '-1'
        (st,) = tb.findall('step')
        assert st.get('type') == 'rrc'
        assert (st.get('srcbuf'), st.get('srcoff')) == (st.get('dstbuf'), st.get('dstoff'))
        # Every contributor streams its partial to the receiver on the tree's channel and id.
        for c in contributors:
            stb = root.find(f"gpu[@id='{c}']/tb[@send='{g.get('id')}'][@chan='{tb.get('chan')}']")
            assert stb is not None, (c, g.get('id'))
            assert [s.get('mscclflowid') for s in stb.findall('step')] == [st.get('mscclflowid')]

    # Switch JSON: one flow per merge, a reduce block exactly where its legs meet.
    check_switch_routes(routes)
    legs = {fid: f for fid, f in routes['flows'].items() if 'legs' in f}
    assert len(legs) == len(merges)
    blocks = [e['reduce'] for by in routes['switches'].values() for fid, e in by.items()
              if fid in legs and 'reduce' in e]
    assert len(blocks) == len(merges)       # these trees merge at their first switch, once
    assert all(b['expected'] == 2 and len(b['in_ports']) == 2 for b in blocks)

    # A contributor dropped from a merged recv: its partial is never taken.
    lossy = copy.deepcopy(root)
    _g, tb = [(g, t) for g in lossy.findall('gpu') for t in g.findall('tb')
              if ',' in t.get('recv')][0]
    tb.set('recv', tb.get('recv').split(',')[0])
    assert check_connection_fifo(lossy) and check_reduction(lossy)

    # multicast=False: the same schedule with every partial summed at the receiving GPU.
    unmerged = lower(name, multicast=False)
    assert not [tb for g in unmerged.findall('gpu') for tb in g.findall('tb')
                if ',' in tb.get('recv')]
    assert len(steps_of(unmerged, 're')) == len(merges)
    assert all_checks(unmerged) == []
    print(f'  [4] in-switch merges: {len(merged)} merged rrc (recv="c1,c2"), {len(blocks)} '
          f'switch reduce entries; a dropped contributor is caught; --no-multicast sums at GPUs')


def test_merge_across_a_bundle():
    from multicast_test import bundle_topology
    from routes import ReduceTree
    topo = bundle_topology()          # GPUs 0, 1 on s0 (4); 2, 3 on s1 (5); s0 <-> s1 two cables
    # GPUs 2 and 3 merge at s1, and the merged stream crosses the bundle on cable 1 to GPU 0.
    tree = ReduceTree.of([(2, [5, 4], [0, 1, 0]), (3, [5, 4], [0, 1, 0])])
    manifest = [{'flow_id': 1, 'step': 0, 'src': c, 'dst': 0, 'dsts': [0], 'path_key': tree}
                for c in (2, 3)]
    routes = build_switch_routes(manifest, {4: 0, 5: 1}, physical_port=topo.physical_port,
                                 gpu_rank_map={g: g for g in range(4)}, topology=topo)
    check_switch_routes(routes)
    s0, s1 = routes['switches']['0']['1'], routes['switches']['1']['1']
    # s1 sums the streams from GPUs 2 and 3 (its ports 0, 1) and sends one onto cable 1 (port 3)
    assert s1['reduce']['in_ports'] == [0, 1] and s1['ports'] == [3], s1
    # s0 only forwards it to GPU 0 (its port 0): nothing meets there
    assert 'reduce' not in s0 and s0['ports'] == [0], s0
    assert [leg['cables'] for leg in routes['flows']['1']['legs']] == [[0, 1, 0]] * 2
    print('  [6] a merge across a 2-cable link: in_ports and ports follow the cables its legs took')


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
    test_in_switch_merge()
    test_chained_fanin()
    test_merge_across_a_bundle()
    print('ncclize reduction tests OK')
