#!/usr/bin/env python3
"""
Regenerate every schedule under teccl/examples/schedules/ through
teccl_ncclize.py and sanity-check the resulting XML.

There is no automated test suite for this pipeline, so this script is the
closest thing to a regression check: it doesn't validate the *algorithm* is
correct, only that ncclize() ran to completion and produced structurally
sound XML -- well-formed, with every depid/deps reference resolving to a real
threadblock/step on the same GPU, and with both ends of every (peer, channel)
connection agreeing on operation order (see check_connection_fifo, a failure
class that is invisible in the XML and shows up only as corrupt data at
runtime).

Usage:
    python verify_ncclize.py [SCHEDULE.json ...]

With no arguments, every *.json file in teccl/examples/schedules/ is checked.
"""
import argparse
import collections
import glob
import os
import sys

from lxml import etree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teccl_ncclize import build_algorithm, fanin_chain_min_cnt, load_topology
import json


def generate_xml(schedule_path, hierarchical=False, topology=None):
    return generate(schedule_path, hierarchical, topology)[0]


def generate(schedule_path, hierarchical=False, topology=None):
    """(xml, algo, schedule): generate_xml's XML plus the taccl Algorithm it was lowered from and
    the schedule dict -- what check_layout needs to know a variable-size collective's layout."""
    with open(schedule_path) as f:
        schedule = json.load(f)

    from taccl_ncclize import ncclize, ChannelPolicy
    from helpers import (check_epoch_ordering_feasibility,
                         warn_epoch_ordering_violations)

    real_topology = load_topology(topology) if topology else None
    (algo, flow_path_keys, switch_rank_map,
     gpu_epoch_view, piece_rate, pacing_gates, _gpu_rank_map) = build_algorithm(
        schedule, topology=real_topology)
    # The flat-axis feasibility check only applies to a SINGLE-LEVEL (flat) solve; a hierarchical
    # multi-level schedule interleaves per-level epoch grids, so its network-layer pacing is checked
    # per-layer in the stitch instead. This is about how it was SOLVED (flat vs hierarchical), not
    # the schedule FORMAT (a flat LP solve still wants the check), so the caller states it.
    if not hierarchical:
        warn_epoch_ordering_violations(check_epoch_ordering_feasibility(gpu_epoch_view))
    flow_manifest = []
    # Send pacing is realized inside ncclize from the pacing_gates manifest; no XML post-pass.
    xml = ncclize(
        algo,
        channel_policy=ChannelPolicy.MatchTopology,
        old_format=True,
        use_scratch=True,
        instances=1,
        scale_remote=1,
        flow_path_keys=flow_path_keys,
        flow_manifest=flow_manifest,
        piece_rate=piece_rate,
        pacing_gates=pacing_gates,
        logging=False,
        fanin_chain_min_cnt=fanin_chain_min_cnt(schedule),   # what the CLI emits by default
    )
    return xml, algo, schedule


def check_depid_deps(root):
    """Every depid!=-1 must reference an existing <tb id=...> on the same
    <gpu>, and deps must reference a step s= value that actually exists in
    that target tb. Returns a list of error strings (empty if all good)."""
    errors = []
    for gpu_elem in root.findall('gpu'):
        tbs_by_id = {}
        for tb_elem in gpu_elem.findall('tb'):
            tb_id = int(tb_elem.get('id'))
            steps = {int(s.get('s')) for s in tb_elem.findall('step')}
            tbs_by_id[tb_id] = steps

        for tb_elem in gpu_elem.findall('tb'):
            for step_elem in tb_elem.findall('step'):
                depid = int(step_elem.get('depid'))
                deps = int(step_elem.get('deps'))
                if depid == -1:
                    continue
                if depid not in tbs_by_id:
                    errors.append(
                        f'gpu={gpu_elem.get("id")} tb={tb_elem.get("id")} '
                        f's={step_elem.get("s")}: depid={depid} does not exist')
                    continue
                if deps not in tbs_by_id[depid]:
                    errors.append(
                        f'gpu={gpu_elem.get("id")} tb={tb_elem.get("id")} '
                        f's={step_elem.get("s")}: deps={deps} not found in tb={depid}')
    return errors


def check_connection_fifo(root):
    """The two ends of every (peer, channel) must agree on operation order.

    An MSCCL connection is scoped to (channelId, peer) and is a FIFO: the receiver matches
    its n-th recv against the sender's n-th send on that connection, with no key beyond
    position. So for every ordered pair, the sequence of transfers the sender emits must be
    identical to the sequence the receiver expects. If they diverge, the runtime pairs a
    send with the wrong recv and writes the wrong bytes into the wrong buffer -- silent
    corruption, with nothing in the XML itself that looks wrong.

    This once happened for real: threadblocks used to be packed across peers, which forced
    recvs to be ordered by their true arrival epoch while sends stayed ordered by departure,
    and 3 of the example schedules emitted mismatched pairings. Threadblocks are now one per
    (gpu, direction, peer, channel) with send and recv sharing a .step, which makes the
    orders identical by construction -- this check is what keeps it that way.

    A transfer is identified by where its bytes land on the receiver and how many there are,
    which sender and receiver both record on their respective ops. (The source fields are not
    shared: a send names its own buffer, and a receive-reduce-copy names the receiver's local
    operand, the executor's dst = src + arrival.) Returns a list of error strings (empty if all
    good).

    A switch-copy (multicast) send is ONE threadblock listing every receiver (send="2,3"); each
    receiver holds its own recv for it, so the threadblock's sends count on the (peer, channel)
    connection to EVERY listed peer. An in-switch reduction is the mirror: ONE recv threadblock
    listing every contributor (recv="2,3"), whose receives count on the connection from each.
    """
    sends = collections.defaultdict(list)
    recvs = collections.defaultdict(list)
    for gpu_elem in root.findall('gpu'):
        gpu = int(gpu_elem.get('id'))
        for tb_elem in gpu_elem.findall('tb'):
            chan = int(tb_elem.get('chan'))
            send_peers = [int(p) for p in tb_elem.get('send').split(',')]
            recv_peers = [int(p) for p in tb_elem.get('recv').split(',')]
            for step_elem in tb_elem.findall('step'):
                kind = step_elem.get('type')
                key = tuple(step_elem.get(a) for a in ('dstbuf', 'dstoff', 'cnt'))
                if kind == 's':
                    for send_peer in send_peers:
                        sends[(gpu, send_peer, chan)].append(key)
                elif kind in ('r', 'rrc'):
                    for recv_peer in recv_peers:
                        recvs[(gpu, recv_peer, chan)].append(key)

    errors = []
    for (gpu, peer, chan), sent in sorted(sends.items()):
        received = recvs.get((peer, gpu, chan))
        if received is None:
            errors.append(f'gpu={gpu} sends to peer={peer} on chan={chan}, but peer has no '
                          f'matching recv threadblock on that channel')
        elif received != sent:
            first = next((i for i, (a, b) in enumerate(zip(sent, received)) if a != b),
                         min(len(sent), len(received)))
            errors.append(
                f'gpu={gpu} -> peer={peer} chan={chan}: send/recv order diverges at '
                f'position {first} (sender has {len(sent)} op(s), receiver {len(received)}); '
                f'sender {sent[first] if first < len(sent) else "<end>"} vs receiver '
                f'{received[first] if first < len(received) else "<end>"}')
    return errors


def _slots(buf, off, cnt):
    return [(buf, off + i) for i in range(cnt)]


def _execute(root):
    """Run the XML symbolically (see check_reduction): returns (state, expect, ranks, errors), with
    state[(gpu, buffer, offset)] the Counter of input tokens a slot ends with, and expect the
    output slots a <copy> seeded, mapped to the input offset they were seeded from."""
    gpus = root.findall('gpu')
    state, steps, done, ptr = {}, {}, set(), {}
    expect = {}
    for g in gpus:
        gid = int(g.get('id'))
        for k in range(int(g.get('i_chunks'))):
            state[(gid, 'i', k)] = collections.Counter({(gid, 'i', k): 1})
        for c in g.findall('copy'):
            i_off, o_off = int(c.get('i_off')), int(c.get('o_off'))
            state[(gid, 'o', o_off)] = collections.Counter(state[(gid, 'i', i_off)])
            expect[(gid, 'o', o_off)] = i_off
        for tb in g.findall('tb'):
            tid = int(tb.get('id'))
            steps[(gid, tid)] = (tb, tb.findall('step'))
            ptr[(gid, tid)] = 0
    ranks = [int(g.get('id')) for g in gpus]
    fifo = collections.defaultdict(collections.deque)
    errors = []

    def unset(gid, tid, st, slots):
        # A slot no input, copy or reception has written holds garbage on the device; reading it
        # (a send of it, an rrc or re adding into or from it) is a bug, not a zero.
        empty = [(b, o) for b, o in slots if (gid, b, o) not in state]
        if empty:
            errors.append(f"gpu {gid} tb {tid} step {st.get('s')} ({st.get('type')}): reads "
                          f"slot(s) {empty[:4]} that nothing has written")

    progress = True
    while progress:
        progress = False
        for (gid, tid), (tb, sts) in steps.items():
            while ptr[(gid, tid)] < len(sts):
                st = sts[ptr[(gid, tid)]]
                dep = int(st.get('depid', '-1'))
                if dep >= 0 and (gid, dep, int(st.get('deps'))) not in done:
                    break
                kind, cnt = st.get('type'), int(st.get('cnt', '1'))
                chan = tb.get('chan')
                if kind == 's':
                    srcs = _slots(st.get('srcbuf'), int(st.get('srcoff')), cnt)
                    unset(gid, tid, st, srcs)
                    payload = [collections.Counter(state.get((gid, b, o), {})) for b, o in srcs]
                    for peer in tb.get('send').split(','):
                        fifo[(gid, int(peer), chan)].append(payload)
                elif kind in ('r', 'rrc'):
                    qs = [fifo[(int(p), gid, chan)] for p in tb.get('recv').split(',')]
                    if not all(qs):
                        break
                    payload = None
                    for q in qs:
                        part = q.popleft()
                        payload = part if payload is None else [a + b for a, b in zip(payload, part)]
                    srcs = _slots(st.get('srcbuf'), int(st.get('srcoff')), cnt)
                    if kind == 'rrc':
                        unset(gid, tid, st, srcs)
                    for (b, o), (sb, so), val in zip(
                            _slots(st.get('dstbuf'), int(st.get('dstoff')), cnt), srcs, payload):
                        if kind == 'r':
                            state[(gid, b, o)] = collections.Counter(val)
                        else:
                            state[(gid, b, o)] = state.get((gid, sb, so), collections.Counter()) + val
                elif kind == 're':
                    dsts = _slots(st.get('dstbuf'), int(st.get('dstoff')), cnt)
                    srcs = _slots(st.get('srcbuf'), int(st.get('srcoff')), cnt)
                    unset(gid, tid, st, dsts + srcs)
                    for (b, o), (sb, so) in zip(dsts, srcs):
                        state[(gid, b, o)] = (state.get((gid, b, o), collections.Counter())
                                              + state.get((gid, sb, so), collections.Counter()))
                elif kind != 'nop':
                    errors.append(f'gpu {gid} tb {tid}: step type {kind!r} is not checked')
                done.add((gid, tid, int(st.get('s'))))
                ptr[(gid, tid)] += 1
                progress = True
    stuck = [(gid, tid, ptr[(gid, tid)]) for (gid, tid), (_tb, sts) in steps.items()
             if ptr[(gid, tid)] < len(sts)]
    if stuck:
        errors.append(f'{len(stuck)} threadblock(s) never finish (deadlock or a recv with no '
                      f'matching send), e.g. (gpu, tb, step) {stuck[:4]}')
    return state, expect, ranks, errors


def check_reduction(root):
    """For a reducing collective (coll reduce_scatter / reduce): run the XML symbolically and check
    every owner ends with every contributing GPU's contribution EXACTLY ONCE, and that no step
    reads a slot nothing has written (a relay's first partial must be a plain recv, not an rrc).

    Each input slot (gpu, 'i', off) starts as one token, a <copy> seeds an output slot from it, a
    send carries a snapshot of its source slots down its (sender, receiver, channel) FIFO, `r`
    overwrites the destination, `rrc` writes its LOCAL source slots plus the arrival into it (the
    executor's dst = src + arrival) and a local `re` adds its source slots into it. A recv whose
    threadblock lists several contributors (recv="2,3", an in-switch reduction) takes the next
    payload from EACH of their FIFOs and its arrival is their sum -- what the switches computed.
    Steps run in threadblock order, after their
    depid step, and a recv after the matching send. At the end, an output slot a copy seeded from
    input offset k must hold (g, 'i', k) once for every GPU g: in TACCL's reduction layouts every
    GPU keeps shard address a at the same input offset. Union-based check_implements proves
    coverage; this proves no contribution is counted twice. Also reports a deadlock (no order runs
    every step)."""
    state, expect, ranks, errors = _execute(root)
    # The contributors are the GPUs with input: a data-less rank (a passive GPU, partial
    # participation) only relays partials, so the sum holds nothing of its own.
    contributors = [int(g.get('id')) for g in root.findall('gpu') if int(g.get('i_chunks')) > 0]
    for (gid, b, o), i_off in sorted(expect.items()):
        got = state[(gid, b, o)]
        want = collections.Counter({(r, 'i', i_off): 1 for r in contributors})
        if got != want:
            twice = sorted(t[0] for t, n in got.items() if n > 1)
            missing = sorted(r for r in contributors if got.get((r, 'i', i_off), 0) == 0)
            errors.append(f'gpu {gid} output {o} (input offset {i_off}): contributions counted '
                          f'twice from {twice}, missing from {missing}')
    return errors


def check_layout(root, layout, rank_of, F):
    """A variable-size collective's data postcondition, from its layout -- not from the collective
    ncclize built, which check_implements already trusts. `layout` is the schedule's "12-Demand"
    layout at its labels' resolution (refined by Q), `rank_of` maps its nodes to XML gpu ids, and
    every layout chunk is F XML chunks. The expected buffers are recomputed here from the counts
    alone, as MPI's alltoallv / allgatherv / reduce_scatter displacements:

      AllToAllV       rank t's output slot rdispl(t, s) + k holds exactly rank s's input slot
                      sdispl(s, t) + k, for every s (its own block included) and k < C[s][t]
      AllGatherV      every rank's output slot displ(s) + k holds exactly rank s's input slot k
      ReduceScatterV  rank s's output slot k is seeded from input offset displ(s) + k (that the
                      slot ends with every contribution exactly once is check_reduction's job)

    Every buffer must be exactly as large as its counts, and a GPU outside the layout must hold no
    collective data."""
    errors = []
    kind = layout.kind
    ranks = list(layout.ranks)
    counts = [list(row) for row in layout.counts] if kind == 'alltoall' else list(layout.counts)
    gpu_of = {int(g.get('id')): g for g in root.findall('gpu')}
    xr = [rank_of[r] for r in ranks]
    reducing = root.get('coll') in ('reduce_scatter', 'reduce_scatterv')

    def prefix(seq):
        out, acc = [], 0
        for c in seq:
            out.append(acc)
            acc += c
        return out

    if kind == 'alltoall':
        sizes = {xr[i]: (sum(counts[i]) * F, sum(row[i] for row in counts) * F)
                 for i in range(len(ranks))}
    else:
        total = sum(counts) * F
        sizes = {xr[i]: ((total, counts[i] * F) if reducing else (counts[i] * F, total))
                 for i in range(len(ranks))}
    for gid, g in gpu_of.items():
        want = sizes.get(gid, (0, 0))
        got = (int(g.get('i_chunks')), int(g.get('o_chunks')))
        if got != want:
            errors.append(f'gpu {gid}: buffers (i_chunks, o_chunks) {got}, layout wants {want}')
    missing = sorted(set(sizes) - set(gpu_of))
    if missing:
        errors.append(f'layout rank(s) {missing} have no <gpu> in the XML')
    if errors:
        return errors

    state, expect, _ranks, run_errors = _execute(root)
    errors.extend(run_errors)

    def holds(gid, o_off, src, i_off):
        got = state.get((gid, 'o', o_off), collections.Counter())
        want = collections.Counter({(src, 'i', i_off): 1})
        if got != want:
            errors.append(f'gpu {gid} output {o_off}: holds {dict(got)}, the layout wants input '
                          f'{i_off} of gpu {src}')

    if kind == 'alltoall':
        for i, s in enumerate(xr):
            sdispl = prefix(c * F for c in counts[i])
            for j, t in enumerate(xr):
                rdispl = prefix(row[j] * F for row in counts)
                for k in range(counts[i][j] * F):
                    holds(t, rdispl[i] + k, s, sdispl[j] + k)
    elif reducing:
        displ = prefix(c * F for c in counts)
        for i, s in enumerate(xr):
            for k in range(counts[i] * F):
                if expect.get((s, 'o', k)) != displ[i] + k:
                    errors.append(f'gpu {s} output {k} is seeded from input offset '
                                  f'{expect.get((s, "o", k))}; its shard starts at '
                                  f'{displ[i]} (+{k})')
    else:
        displ = prefix(c * F for c in counts)
        for i, s in enumerate(xr):
            for t in xr:
                for k in range(counts[i] * F):
                    holds(t, displ[i] + k, s, k)
    return errors[:50] + ([f'... {len(errors) - 50} more'] if len(errors) > 50 else [])


def check_write_races(root):
    """Two steps of one GPU that write the same buffer slot (an `r`/`rrc`/`re` destination) must be
    ordered: by their threadblock's order or by a chain of depid edges (through nops). Otherwise a
    runtime may run them concurrently, which for `rrc`'s read-modify-write loses a contribution."""
    errors = []
    for g in root.findall('gpu'):
        gid = int(g.get('id'))
        succ = collections.defaultdict(set)
        writers = collections.defaultdict(list)
        for tb in g.findall('tb'):
            tid = int(tb.get('id'))
            sts = tb.findall('step')
            for n, st in enumerate(sts):
                node = (tid, int(st.get('s')))
                if n:
                    succ[(tid, int(sts[n - 1].get('s')))].add(node)
                dep = int(st.get('depid', '-1'))
                if dep >= 0:
                    succ[(dep, int(st.get('deps')))].add(node)
                if st.get('type') in ('r', 'rrc', 're'):
                    for slot in _slots(st.get('dstbuf'), int(st.get('dstoff')),
                                       int(st.get('cnt', '1'))):
                        writers[slot].append(node)

        def reaches(a, b):
            stack, seen = [a], set()
            while stack:
                x = stack.pop()
                if x == b:
                    return True
                if x not in seen:
                    seen.add(x)
                    stack.extend(succ[x])
            return False

        for slot, ws in writers.items():
            for i in range(len(ws)):
                for j in range(i + 1, len(ws)):
                    a, b = ws[i], ws[j]
                    if a[0] != b[0] and not (reaches(a, b) or reaches(b, a)):
                        errors.append(f'gpu {gid} {slot}: tb {a[0]} step {a[1]} and tb {b[0]} '
                                      f'step {b[1]} both write it, unordered')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('schedules', nargs='*',
                    help='schedule JSON files to check; defaults to all of '
                         'teccl/examples/schedules/*.json')
    p.add_argument('--hierarchical', action='store_true',
                    help='treat the given schedule(s) as hierarchical multi-level solves and skip '
                         'the flat-axis feasibility warnings (see generate_xml). The default '
                         'example suite is all flat, so omit it there.')
    p.add_argument('--topology', default=None,
                    help='real fine Topology name, or a path to a `.topo` DSL file, for physical '
                         '(one-per-link) channel allocation, passed through to build_algorithm. '
                         'Omit for the flat example suite.')
    args = p.parse_args()

    schedules = args.schedules
    if not schedules:
        here = os.path.dirname(os.path.abspath(__file__))
        schedules = sorted(glob.glob(os.path.join(here, '..', 'examples', 'schedules', '*.json')))

    failures = 0
    for schedule_path in schedules:
        name = os.path.basename(schedule_path)
        try:
            xml_str, algo, schedule = generate(schedule_path, hierarchical=args.hierarchical,
                                               topology=args.topology)
        except Exception as e:
            print(f'[FAIL] {name}: exception during generation: {e}')
            failures += 1
            continue

        try:
            root = ET.fromstring(xml_str.encode('utf-8'))
        except ET.XMLSyntaxError as e:
            print(f'[FAIL] {name}: XML did not parse: {e}')
            failures += 1
            continue

        errors = check_depid_deps(root)
        if errors:
            print(f'[FAIL] {name}: {len(errors)} depid/deps integrity error(s)')
            for err in errors[:5]:
                print(f'    {err}')
            failures += 1
            continue

        errors = check_connection_fifo(root)
        if errors:
            print(f'[FAIL] {name}: {len(errors)} connection FIFO ordering error(s)')
            for err in errors[:5]:
                print(f'    {err}')
            failures += 1
            continue

        if '12-Demand' in schedule:
            errors = check_layout(root, algo.demand_layout, algo.xml_rank_of,
                                  algo.xml_subdivision)
            if errors:
                print(f'[FAIL] {name}: {len(errors)} layout postcondition error(s)')
                for err in errors[:5]:
                    print(f'    {err}')
                failures += 1
                continue

        if root.get('coll') in ('reduce_scatter', 'reduce', 'reduce_scatterv'):
            errors = check_write_races(root) + check_reduction(root)
            if errors:
                print(f'[FAIL] {name}: {len(errors)} reduction error(s)')
                for err in errors[:5]:
                    print(f'    {err}')
                failures += 1
                continue

        print(f'[OK]   {name}')

    if failures:
        print(f'\n{failures} of {len(schedules)} schedule(s) failed.')
        sys.exit(1)
    print(f'\nAll {len(schedules)} schedule(s) passed.')


if __name__ == '__main__':
    main()
