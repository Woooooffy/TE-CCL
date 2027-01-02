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
  4. In-switch reduction (teccl/docs/reduction_design.md 8.3), on mini_1gpu_1nic with every leaf and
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
  7. The order of a slot's reductions (section 8.2.3): by planned landing, not by when the send
     started; paced receives sharing a window rank one after another; a relay's plain first recv
     follows the new order, unless a multi-slot receive makes that impossible. On a committed
     schedule only the waits change, never a transfer.
  8. --nvlink-order-window: which sends wait for which, that only NVLink sends do, and that the
     deadlock check follows a full connection.

Run from the repo root (in the teccl env):
    python -m teccl.ncclize.tests.reduction_ncclize_test
"""
import copy
import json
import os
import sys

from lxml import etree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # teccl/ncclize
sys.path.insert(0, HERE)

from teccl_ncclize import (FANIN_CHAIN_MIN_BYTES, build_algorithm,  # noqa: E402
                           build_switch_routes, check_switch_routes, fanin_chain_min_cnt,
                           load_topology)
import taccl_ncclize as T                                          # noqa: E402
from taccl_ncclize import ChannelPolicy, ncclize                    # noqa: E402
from verify_ncclize import (check_connection_fifo, check_depid_deps,  # noqa: E402
                            check_reduction, check_write_races)

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
MINI = os.path.join(REPO, 'teccl/topologies/topology-dsl-frontend/examples/mini_1gpu_1nic.topo')


def lower(name, chain_min_cnt=None, multicast=True, routes_out=None, topology=MINI,
          landings=True, nvlink_order_window=0, all_scratch=False):
    with open(os.path.join(REPO, 'Schedules', name)) as f:
        schedule = json.load(f)
    topology = topology and load_topology(topology)
    (algo, keys, sw, _view, rate, gates, ranks) = build_algorithm(
        schedule, topology=topology, multicast=multicast)
    if not landings:
        algo.flow_landings = None      # keep the order the lowering loop meets reductions in
    manifest = []
    xml = ncclize(algo, channel_policy=ChannelPolicy.MatchTopology, old_format=True,
                  use_scratch=True, flow_path_keys=keys, flow_manifest=manifest, piece_rate=rate,
                  pacing_gates=gates, fanin_chain_min_cnt=chain_min_cnt,
                  nvlink_order_window=nvlink_order_window, fanin_all_scratch=all_scratch)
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
    from teccl.ncclize.tests.multicast_test import bundle_topology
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


def _hand_built(connections, sends=()):
    """One GPU (0) receiving partials, for the ordering passes alone. `connections` is a list of
    threadblocks, each a list of (step, landing, rate, slots, op_type); `sends` a list of (step,
    slots) it later streams on, one threadblock each. Returns (gpus, reductions, history, empty,
    recv ops per threadblock, send ops), as ncclize's lowering loop would have built them."""
    gpu = T._Gpu([], {}, {}, 0, 0)
    gpu.threadblocks, reductions, history, empty = [], {}, {}, set()
    def threadblock(ops, **peer):
        tb = T._Threadblock(channel=0, rbid=len(gpu.threadblocks), **peer)
        tb.steps = ops
        for op in ops:
            op.block_rbid = tb.rbid
        gpu.threadblocks.append(tb)
        return ops
    recvs = []
    for peer, ops in enumerate(connections, start=1):
        built = []
        for step, landing, rate, slots, kind in ops:
            op = T._Op(0, peer, step, False, kind, 's', slots[0], 's', slots[0], len(slots), [])
            op.landing, op.piece_rate = landing, rate
            cells = [(0, 's', slot) for slot in slots]
            reductions[op] = T._Reduction(op, cells, ('i', 7), [])
            built.append(op)
        recvs.append(threadblock(built, recv=peer))
    for op in sorted(reductions, key=lambda op: op.step):
        for cell in reductions[op].cells:
            history.setdefault(cell, [([], [])])[0][0].append(op)
            if op.op_type == 'r':
                empty.add(cell)
    out = []
    for step, slots in sends:
        op = T._Op(0, 9, step, True, 's', 's', slots[0], 's', slots[0], len(slots), [])
        for slot in slots:
            history[(0, 's', slot)][0][1].append(op)
        out += threadblock([op], send=9)
    return {0: gpu}, reductions, history, empty, recvs, out


def test_landing_order():
    epochs = list(range(20))       # step k starts in epoch k
    def order(*spec):
        gpus, reductions, history, empty, recvs, sends = _hand_built(*spec)
        T._order_reductions_by_landing(gpus, reductions, history, empty, epochs)
        return history, recvs, sends

    # A network partial that starts first and lands last goes last; the send waits for it alone.
    history, ((net,), (nv1,), (nv2,)), (send,) = order(
        [[(0, 8, 1.0, [0], 'rrc')], [(2, 3, None, [0], 'rrc')], [(3, 4, None, [0], 'rrc')]],
        [(8, [0])])
    assert history[(0, 's', 0)][0][0] == [nv1, nv2, net]
    assert (nv1.depends, nv2.depends, net.depends, send.depends) == ([], [nv1], [nv2], [net])

    # Two paced partials of one connection share the window [0, 8) and land at 4 and 8, so a
    # partial landing at 6 comes after the first and before the second.
    history, ((first, second), (nv,)), _ = order(
        [[(0, 8, 1.0, [0], 'rrc'), (0, 8, 1.0, [1], 'rrc')], [(5, 6, None, [0, 1], 'rrc')]])
    assert history[(0, 's', 0)][0][0] == [first, nv] and history[(0, 's', 1)][0][0] == [nv, second]
    assert (nv.depends, second.depends) == ([first], [nv])

    # A relay's slot is empty: whichever partial is now first is the plain recv.
    _history, ((net,), (nv,)), _ = order(
        [[(0, 8, 1.0, [0], 'r')], [(2, 3, None, [0], 'rrc')]])
    assert (nv.op_type, nv.src_buffer, nv.src_offset) == ('r', 'i', 7)
    assert (net.op_type, net.src_buffer, net.src_offset) == ('rrc', 's', 0)

    # A receive over two empty slots cannot be first in one and second in the other: the slot
    # keeps the first partial it was built with.
    history, ((a,), (wide,), (b,)), _ = order(
        [[(0, 2, None, [0], 'r')], [(1, 5, None, [0, 1], 'rrc')], [(0, 9, None, [1], 'r')]])
    assert (a.op_type, b.op_type, wide.op_type) == ('r', 'r', 'rrc')
    assert history[(0, 's', 1)][0][0] == [b, wide] and wide.depends == [a, b]

    # End to end: the same transfers in the same threadblocks, changed waits, all checks pass.
    path = 'syccl_a100_16gpu_hierarchical_reduce_scatter_milp_holder_flat.json'
    for fanin in (0, None):
        ordered = lower(path, fanin, topology=None)
        assert all_checks(ordered) == []
        as_built = lower(path, fanin, topology=None, landings=False)
        assert all_checks(as_built) == []
        assert transfers(ordered) == transfers(as_built)
        assert ET.tostring(ordered) != ET.tostring(as_built), 'the schedule exercises nothing'
    print('  [7] reductions of a slot run in planned landing order; shared windows, relay slots '
          'and multi-slot receives; the transfers themselves are unchanged')


def transfers(root):
    return [(g.get('id'), tb.get('id'), tb.get('send'), tb.get('recv'), tb.get('chan'),
             [(st.get('dstbuf'), st.get('dstoff'), st.get('cnt'), st.get('mscclflowid'),
               st.get('rate')) for st in tb.findall('step') if st.get('type') != 'nop'])
            for g in root.findall('gpu') for tb in g.findall('tb')]


def test_nvlink_order_window():
    def sends(*specs):
        """One threadblock per spec, each a list of (step, landing, rate)."""
        gpu = T._Gpu([], {}, {}, 0, 0)
        gpu.threadblocks, out = [], []
        for rbid, spec in enumerate(specs):
            tb = T._Threadblock(channel=0, rbid=rbid, send=rbid + 1)
            for step, landing, rate in spec:
                op = T._Op(0, rbid + 1, step, True, 's', 'i', 0, 'o', 0, 1, [])
                op.landing, op.piece_rate, op.block_rbid = landing, rate, rbid
                tb.steps.append(op)
            tb.ops = tb.steps
            gpu.threadblocks.append(tb)
            out += tb.steps
        return {0: gpu}, out

    # Planned order a, b, c, d; the paced send is not part of it.
    gpus, (a, d, b, c, paced) = sends([(0, 1, None), (3, 4, None)], [(1, 2, None)], [(2, 3, None)],
                                      [(0, 9, 5.0)])
    assert T._order_unpaced_sends(gpus, 2) == 2
    assert [op.nv_dep for op in (a, b, c, d, paced)] == [None, None, a, b, None]
    assert not any(op.depends for op in (a, b, c, d, paced)), 'a gate is not a data dependency'
    # Within one step a threadblock's own order wins over the landings, or x and y would deadlock.
    gpus, (x, y, z) = sends([(0, 9, None), (0, 5, None)], [(0, 7, None)])
    T._order_unpaced_sends(gpus, 1)
    T._assert_gates_acyclic(gpus)
    assert (z.nv_dep, x.nv_dep) == (None, z), 'z (7) goes before x (9), y follows x'

    # Emitted: NVLink sends gain nvdepid/nvdeps, and without those the XML is the ungated one.
    path = 'syccl_a100_16gpu_hierarchical_reduce_scatter_milp_holder_flat.json'
    plain, gated = (lower(path, 0, topology=None, nvlink_order_window=w) for w in (0, 2))
    assert all_checks(gated) == []
    held = [st for st in gated.iter('step') if st.get('nvdepid')]
    assert held and all(st.get('rate') is None and st.get('nvdeps') for st in held)
    for st in held:
        del st.attrib['nvdepid'], st.attrib['nvdeps']
    assert ET.tostring(plain) == ET.tostring(gated)

    # The deadlock check follows a connection's two slots: gpu0's third send needs gpu1 to take
    # its first, which gpu1 only does after a partial gpu0 sends once that third send is done.
    def op(gpu, peer, step, is_send, depends=()):
        return T._Op(gpu, peer, step, is_send, 's' if is_send else 'rrc', 'i', 0, 'o', 0, 1,
                     list(depends))
    s = [op(0, 1, i, True) for i in range(3)]
    late = op(0, 1, 3, True, [s[2]])
    got = op(1, 0, 3, False)
    r = [op(1, 0, 0, False, [got])] + [op(1, 0, i, False) for i in (1, 2)]
    gpus = {}
    for rank, tbs in ((0, ((0, s), (1, [late]))), (1, ((0, r), (1, [got])))):
        gpus[rank] = T._Gpu([], {}, {}, 0, 0)
        gpus[rank].threadblocks = []
        for chan, ops in tbs:
            tb = T._Threadblock(channel=chan, rbid=chan)
            tb.steps = tb.ops = ops
            gpus[rank].threadblocks.append(tb)
    try:
        T._assert_gates_acyclic(gpus)
    except ValueError as e:
        assert 'deadlock' in str(e), e
    else:
        raise AssertionError('a deadlock through a full connection was accepted')
    print('  [8] --nvlink-order-window: loose planned order on nvdepid, NVLink sends only, '
          'and nothing else in the XML changes; the deadlock check follows connections and their two slots')


def test_all_scratch():
    def waiting(root):
        """Receives that wait for anything, a nop right before one being a wait of its own."""
        n = 0
        for tb in root.iter('tb'):
            held = False
            for st in tb.findall('step'):
                if st.get('type') in ('r', 'rrc'):
                    n += held or st.get('depid') != '-1'
                held = st.get('type') == 'nop'
        return n

    def network(root):
        return [(g, send, recv, chan, [(cnt, flow, rate) for _b, _o, cnt, flow, rate in steps])
                for g, _id, send, recv, chan, steps in transfers(root) if send != recv]

    hierarchical = 'syccl_a100_16gpu_hierarchical_reduce_scatter_milp_holder_flat.json'
    for name, topology in ((hierarchical, None), ('mini_1gpu_1nic_reduce_scatter_milp.json', MINI),
                           ('mini_1gpu_1nic_reduce_milp.json', MINI)):
        for landings in (True, False):
            chain = lower(name, 0, topology=topology, landings=landings)
            root = lower(name, 0, topology=topology, landings=landings, all_scratch=True)
            assert all_checks(root) == [], name
            assert waiting(chain) > 0 and waiting(root) == 0
            assert network(chain) == network(root), 'only what the GPUs do locally may change'

            # Sums run in local threadblocks and nowhere else, each partial in scratch of its own.
            res = steps_of(root, 're')
            assert res and all((tb.get('send'), tb.get('recv')) == ('-1', '-1') for _, tb, _ in res)
            landed = [(g.get('id'), int(st.get('dstoff')) + i) for g, _, st in steps_of(root, 'r')
                      if st.get('dstbuf') == 's' for i in range(int(st.get('cnt')))]
            assert len(landed) == len(set(landed))

    # A sum that does not wait for its partials is caught.
    broken = lower(hierarchical, 0, topology=None, all_scratch=True)
    _g, _tb, st = next(x for x in steps_of(broken, 're') if x[2].get('depid') != '-1')
    st.set('depid', '-1')
    st.set('deps', '-1')
    assert any('write and read' in e for e in check_write_races(broken))

    # Built by hand: three partials of slots 0-1 (one covers slot 0 only), then a send of the sum,
    # then one more partial. The first lands in place; the rest never wait, the sums do.
    def op(kind, tb, step, off, cnt):
        o = T._Op(0, tb + 1, step, kind == 's', kind, 'o', off, 'o', off, cnt, [])
        o.landing, o.block_rbid = step + 1, tb
        return o
    a, b, c, late = op('rrc', 0, 0, 0, 2), op('rrc', 1, 1, 0, 2), op('rrc', 2, 0, 0, 1), \
        op('rrc', 1, 4, 0, 2)
    read = op('s', 3, 3, 0, 2)
    gpu = T._Gpu([], {}, {}, 0, 0)
    gpu.threadblocks = [T._Threadblock(channel=0, rbid=i, steps=ops)
                        for i, ops in enumerate(([a], [b, late], [c], [read]))]
    cells = [(0, 'o', 0), (0, 'o', 1)]
    reductions = {o: T._Reduction(o, cells[:o.cnt], ('i', 7), []) for o in (a, b, c, late)}
    history = {cells[0]: [([a, b, c], [read]), ([late], [])],
               cells[1]: [([a, b], [read]), ([late], [])]}
    T._reduce_through_scratch({0: gpu}, reductions, history, list(range(9)))
    assert [o.op_type for o in (a, b, c, late)] == ['rrc', 'r', 'r', 'r']
    assert not any(o.depends for o in (a, b, c, late))
    sums = [tb.steps for tb in gpu.threadblocks[4:]]
    # c, b and late landed at scratch 0, 1-2 and 3-4; slot 0 takes b and c, slot 1 only b.
    assert [[(o.src_offset, o.dst_offset, o.cnt) for o in s] for s in sums] == \
        [[(0, 0, 1), (1, 0, 1)], [(2, 1, 1)], [(3, 0, 2)]]
    fused, alone, last = sums
    assert set(fused[0].depends) == {a, b, c} and fused[1].depends == []
    assert set(alone[0].depends) == {a, b}
    assert set(read.depends) == {fused[-1], alone[-1]}
    assert set(last[0].depends) == {late, read}, 'a sum waits for the send that reads the slot'

    # More partials than the executor fuses: each batch carries a wait, so it starts a new step.
    gpu = T._Gpu([], {}, {}, 0, 0)
    many = [op('rrc', i, 0, 0, 1) for i in range(20)]
    gpu.threadblocks = [T._Threadblock(channel=0, rbid=i, steps=[o]) for i, o in enumerate(many)]
    T._reduce_through_scratch({0: gpu}, {o: T._Reduction(o, cells[:1], ('i', 0), []) for o in many},
                              {cells[0]: [(many, [])]}, list(range(9)))
    (tb,) = gpu.threadblocks[20:]
    assert [i for i, o in enumerate(tb.steps) if o.depends] == [0, 16] and len(tb.steps) == 19
    print('  [9] --fanin all-scratch: no receive waits, the network ops are unchanged, sums run in '
          'local threadblocks and fuse')


if __name__ == '__main__':
    print('ncclize reductions:')
    test_reduce_scatter()
    test_reduce()
    test_checks_catch_mutations()
    test_in_switch_merge()
    test_chained_fanin()
    test_merge_across_a_bundle()
    test_landing_order()
    test_nvlink_order_window()
    test_all_scratch()
    print('ncclize reduction tests OK')
