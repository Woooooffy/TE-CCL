"""Spreading a GPU's connections over channels (max_tbs_per_channel and max_steps_per_tb in ncclize).

A threadblock is one (gpu, direction, peer, channel). Channel numbers are chosen per edge, so
without a bound every edge's first route lands on channel 0 and a GPU with many peers piles them
all there: a 256-GPU all-to-all puts 255 recv threadblocks on channel 0, against the ns-3
simulator's 128 (MSCCL_MAX_NUM_THREAD_BLOCKS_PER_CHANNEL; 32 in the hardware executor).

Gurobi-free:
  [1] allocator: a bound that never binds gives exactly the unbounded numbering
  [2] allocator: with a bound, a GPU's sends and its receives each spread so that no channel
      holds more than the bound, filling channel 0 first
  [3] allocator: two routes on one edge still get different channels under the bound
  [4] allocator: a multicast send (a receiver tuple) counts as ONE threadblock at its sender
  [5] allocator: a route that cannot fit below max_channels is an error naming the bound
  [6] end to end, committed schedules: the all-to-all and the in-switch ReduceScatter lower
      byte-identically without a bound and with one that does not bind; at a bound of 1 every
      (gpu, direction, channel) has at most one threadblock and the reduction still passes
      every check
  [7] allocator, max_steps_per_tb: a route of N operations takes ceil(N / cap) channels and
      round-robins over them, so no threadblock holds more than the cap; a cap the route is within,
      and None, number exactly as before; extra channels stop at max_channels without an error
  [8] end to end: at max_steps_per_tb 1 every threadblock of the committed all-to-all and
      ReduceScatter has one step (channels allowing), and the connection FIFO, depid and write-race
      checks and the reduction check pass

Run from the repo root (in the teccl env):
    python -m teccl.ncclize.tests.channel_spread_test
"""
import collections
import json
import os
import re
import sys

from lxml import etree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # teccl/ncclize
sys.path.insert(0, HERE)

import taccl_ncclize as T                                                  # noqa: E402
from routes import Tree                                                    # noqa: E402
from teccl_ncclize import build_algorithm, load_topology                   # noqa: E402
from verify_ncclize import (check_connection_fifo, check_depid_deps,       # noqa: E402
                            check_reduction, check_write_races)

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
MINI = os.path.join(REPO, 'teccl/topologies/topology-dsl-frontend/examples/mini_1gpu_1nic.topo')


class _Topo:
    """What the allocator reads of a topology: one replica per edge, no relay links."""
    name = 'fake'
    switches = []

    def __init__(self, n):
        self.links = [[1] * n for _ in range(n)]

    def link(self, src, dst):
        return 1


def _op(gpu, peer, is_send, path_key=None):
    return T._Op(gpu=gpu, peer=peer, step=0, is_send=is_send, op_type='s' if is_send else 'r',
                 src_buffer='i', src_offset=0, dst_buffer='o', dst_offset=0, cnt=1, depends=[],
                 path_key=path_key)


def unicast(src, dst, path_key=None):
    return [_op(src, dst, True, path_key), _op(dst, src, False, path_key)]


def multicast(src, tree):
    return [_op(src, tree.receivers, True, tree)] + [_op(r, src, False, tree) for r in tree.receivers]


def allocate(op_sets, n, **kw):
    """op_set index -> channel, and (gpu, is_send, channel) -> threadblock peers."""
    by_chan = T._allocate_channels_match_topology(op_sets, _Topo(n), 1, 1, False, **kw)
    chan_of, tbs = {}, collections.defaultdict(set)
    for c, ops in by_chan.items():
        for op in ops:
            tbs[(op.gpu, op.is_send, c)].add(op.peer)
    for i, s in enumerate(op_sets):
        [chan_of[i]] = {c for c, ops in by_chan.items() if any(o is s[0] for o in ops)}
    return chan_of, tbs


def fan(n):
    """GPU 0 sends to every other GPU and receives from every other GPU, plus a second switch
    path on edge 0->1 (so that edge carries two routes)."""
    sets = [unicast(0, d) for d in range(1, n)] + [unicast(s, 0) for s in range(1, n)]
    sets.append(unicast(0, 1, path_key=(99,)))
    return sets


def test_nonbinding_bound_is_identity():
    unbounded, _ = allocate(fan(6), 6)
    bounded, _ = allocate(fan(6), 6, max_tbs_per_channel=100)
    assert unbounded == bounded, (unbounded, bounded)
    print(f"  [1] a bound that never binds: same numbering as none ({sorted(set(unbounded.values()))})")


def test_spreads_both_directions():
    chans, tbs = allocate(fan(6), 6, max_tbs_per_channel=2)
    worst = max(len(p) for p in tbs.values())
    assert worst <= 2, dict(tbs)
    sends = sorted(chans[i] for i in range(5))          # 0 -> 1..5, one route each
    recvs = sorted(chans[i] for i in range(5, 10))      # 1..5 -> 0
    assert sends == [0, 0, 1, 1, 2] and recvs == [0, 0, 1, 1, 2], (sends, recvs)
    print(f"  [2] bound 2: GPU 0's 5 send and 5 recv routes on channels {sends} / {recvs}, "
          f"at most {worst} threadblocks per (gpu, direction, channel)")


def test_routes_on_one_edge_stay_apart():
    chans, _ = allocate(fan(6), 6, max_tbs_per_channel=2)
    first, second = chans[0], chans[len(chans) - 1]     # the two routes on edge 0->1
    assert first != second, chans
    print(f"  [3] edge 0->1's two routes: channels {first} and {second}")


def test_multicast_is_one_threadblock():
    tree = Tree(branches=((1, (9,)), (2, (9,)), (3, (9,))))
    sets = [multicast(0, tree), unicast(0, 4)]
    chans, tbs = allocate(sets, 5, max_tbs_per_channel=1)
    assert chans == {0: 0, 1: 1}, chans
    assert tbs[(0, True, 0)] == {(1, 2, 3)}, dict(tbs)
    print("  [4] a 3-receiver multicast is one send threadblock: the next route from its sender "
          "moves to channel 1 at bound 1")


def test_cannot_fit_is_an_error():
    try:
        allocate(fan(6), 6, max_tbs_per_channel=1, max_channels=3)
    except ValueError as e:
        assert 'max_tbs_per_channel=1' in str(e), e
        print("  [5] 5 peers at bound 1 within 3 channels: refused, naming the bound")
        return
    raise AssertionError("a route that cannot fit was placed")


def test_steps_per_tb():
    sets = [unicast(0, 1) for _ in range(10)] + [unicast(2, 1) for _ in range(3)]
    plain, _ = allocate(sets, 3)
    assert allocate(sets, 3, max_steps_per_tb=10)[0] == plain
    chan_of, _ = allocate(sets, 3, max_steps_per_tb=4)
    per = collections.Counter((sets[i][0].gpu, c) for i, c in chan_of.items())
    assert {c for (g, c) in per if g == 0} == {0, 1, 2}, per        # ceil(10 / 4) = 3 channels
    assert max(per.values()) <= 4, per
    assert [chan_of[i] for i in range(6)] == [0, 1, 2, 0, 1, 2], chan_of   # round robin, both ends
    assert {chan_of[i] for i in range(10, 13)} == {0}, chan_of      # within the cap: one channel
    capped, _ = allocate(sets, 3, max_steps_per_tb=1, max_channels=4)
    assert {capped[i] for i in range(10)} == {0, 1, 2, 3}, capped   # what is free, no error
    print("  [7] 10 ops at cap 4: channels 0-2 round-robin, <= 4 each; within the cap and with "
          "none, as before; at cap 1 below 4 channels, the 4 there are")


def test_steps_per_tb_end_to_end():
    import contextlib
    import io
    for name in ('mini_1gpu_1nic_alltoall_milp.json', 'mini_1gpu_1nic_reduce_scatter_innetwork_milp.json'):
        with contextlib.redirect_stdout(io.StringIO()):
            plain = lower(name)
            split = lower(name, max_steps_per_tb=1, max_channels=512)
        before = max(len(tb.findall('step')) for tb in ET.fromstring(plain.encode()).iter('tb'))
        root = ET.fromstring(split.encode())
        after = max(len(tb.findall('step')) for tb in root.iter('tb'))
        problems = (check_depid_deps(root) + check_connection_fifo(root) + check_write_races(root)
                    + (check_reduction(root) if 'reduce' in name else []))
        assert not problems, problems[:5]
        assert after == 1, after
        print(f"  [8] {name}: longest threadblock {before} -> {after} step(s), checks pass")


def lower(name, **kw):
    with open(os.path.join(REPO, 'Schedules', name)) as f:
        schedule = json.load(f)
    algo, keys, _sw, _view, rate, gates, _ranks = build_algorithm(schedule, topology=load_topology(MINI))
    xml = T.ncclize(algo, channel_policy=T.ChannelPolicy.MatchTopology, old_format=True,
                    use_scratch=True, flow_path_keys=keys, flow_manifest=[], piece_rate=rate,
                    pacing_gates=gates, **kw)
    return xml


def per_channel(root):
    load = collections.Counter()
    for g in root.findall('gpu'):
        for tb in g.findall('tb'):
            for role in ('send', 'recv'):
                if tb.get(role) != '-1':
                    load[(g.get('id'), role, tb.get('chan'))] += 1
    return load


def test_committed_schedules():
    import contextlib
    import io
    for name in ('mini_1gpu_1nic_alltoall_milp.json', 'mini_1gpu_1nic_reduce_scatter_innetwork_milp.json'):
        with contextlib.redirect_stdout(io.StringIO()):
            plain = lower(name)
            loose = lower(name, max_tbs_per_channel=1000)
            tight = lower(name, max_tbs_per_channel=1)
        assert plain == loose, f"{name}: a non-binding bound changed the XML"
        before = max(per_channel(ET.fromstring(plain.encode())).values())
        root = ET.fromstring(tight.encode())
        after = max(per_channel(root).values())
        assert after == 1, per_channel(root)
        problems = (check_depid_deps(root) + check_connection_fifo(root) + check_write_races(root)
                    + (check_reduction(root) if 'reduce' in name else []))
        assert not problems, problems[:5]
        nch = int(re.search(r'nchannels="(\d+)"', tight).group(1))
        print(f"  [6] {name}: identical with a non-binding bound; at bound 1, at most "
              f"{before} -> {after} threadblock per (gpu, direction, channel), {nch} channels, "
              f"checks pass")


if __name__ == "__main__":
    print("channel spreading tests")
    test_nonbinding_bound_is_identity()
    test_spreads_both_directions()
    test_routes_on_one_edge_stay_apart()
    test_multicast_is_one_threadblock()
    test_cannot_fit_is_an_error()
    test_committed_schedules()
    test_steps_per_tb()
    test_steps_per_tb_end_to_end()
    print("channel spreading tests OK")
