# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import heapq
from lxml import etree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import math
import sys
import threading, queue
from enum import Enum
from z3 import *

try:                                  # sibling module; this file runs both as a script
    from routes import ReduceTree, Tree                                  # noqa: E402
except ImportError:                   # ... and as part of the teccl package
    from teccl.ncclize.routes import ReduceTree, Tree

@dataclass
class _Gpu:
    copies: list
    inputs: dict
    outputs: dict
    input_chunks: int
    output_chunks: int
    scratch: dict = field(default_factory=dict)
    threadbloks: list = field(default_factory=list)

    def scratch_size(self):
        return max((idx for addr, idx in self.scratch.items()), default=-1) + 1

@dataclass
class _Threadblock:
    channel: int
    rbid: int = None
    send: int = -1
    recv: int = -1
    steps: list = field(default_factory=list)
    # The steps may expand into multiple operations here
    ops: list = field(default_factory=list)

@dataclass
class _Copy:
    input_offset: int
    output_offset: int

@dataclass
class _Op:
    gpu: int
    peer: int
    step: int
    is_send: bool
    op_type: str
    src_buffer: str
    src_offset: int
    dst_buffer: str
    dst_offset: int
    cnt: int
    depends: list
    block_rbid: int = None
    # idx is the NCCL XML step index, which may not be the same as the algorithm step index
    idx: int = None
    has_dependence: bool = False
    mscclflowid: int = None
    # Hashable key identifying which physical path (e.g. switch route) this op's
    # transfer takes; None means "no path information" (every caller except
    # teccl_ncclize.py's flow_path_keys, and any direct/non-switch hop there).
    # Carried through to channel assignment so that _allocate_channels_match_topology
    # can keep different physical paths on the same (src,dst) edge off of the same
    # channel -- see that function's docstring for why this matters.
    path_key: object = None
    # Physical transmission rate (GB/s) for ONE piece of this op, so the emitted
    # rate is cnt * piece_rate. None means "unpaced": either no rate information was
    # supplied at all, or the level of the solve that produced this flow chose not
    # to pace it (e.g. an intra-node NVLink hop that carries ordering but is not
    # pinned to the epoch grid).
    piece_rate: float = None
    # Emitted rate (GB/s) for the WHOLE op, overriding cnt * piece_rate. Set by
    # _widen_rates_for_tb_serialization for ops that share a threadblock with other
    # same-epoch ops of the same flow: the runtime runs a threadblock's ops strictly
    # in sequence, so the concurrency piece_rate assumes does not exist there and the
    # rate is widened to the group's total. None means "emit cnt * piece_rate".
    emit_rate: float = None
    # Send-pacing gate: the send op that must FINISH ON THE WIRE before this send may
    # be posted. Emitted as netdepid/netdeps, a separate axis from depends/depid/deps
    # -- see _realize_pacing_gates. None means this send is ungated.
    net_dep: object = None
    # NVLink ordering gate: the send op, on this GPU, that must be done before this NVLink send
    # may start. Emitted as nvdepid/nvdeps (_order_unpaced_sends). None means ungated.
    nv_dep: object = None
    # EXPERIMENTAL remote pacing gate (P4): (producer_recv_op, ordinal). This send waits
    # for the `ordinal`-th notification from producer_recv_op.gpu, emitted as
    # remotedep (the remote GPU) / remotedeps (the ordinal). The op is kept, not just the
    # rank, so the deadlock check can follow the edge. None means no remote gate.
    remote_dep: object = None
    # Ranks this (recv) op must notify when it completes, emitted as a comma-separated
    # remotenotify list. Each entry is one waiter GPU; the ordinal it sees is this op's
    # position among all notifications this GPU sends to that waiter.
    remote_notify: list = field(default_factory=list)
    # Planned landing of this op's transfer, in the schedule's epochs (the last of its chunks'),
    # when the caller supplied it (algorithm.flow_landings). Not emitted: it orders the reductions
    # of a slot and the --nvlink-order-window gates. None means "not known".
    landing: float = None

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)

@dataclass(eq=False)
class _Reduction:
    """One reception folded into an accumulator, for _order_reductions_by_landing."""
    recv: _Op            # the op that receives the partial
    cells: list          # the (gpu, buffer, offset) slots it is folded into
    plain_src: tuple     # the (src_buffer, src_offset) fields it carries as a plain `r`
    sends: list          # the send op(s) whose bytes it receives

# Poor hack
is_reduce = False

def _analyze_liveness(gpus, algorithm):
    # Initialize liveness intervals for buffers on each GPU
    input_livenesses = {rank: [[(-1,-1)] for _ in range(gpu.input_chunks)] for rank, gpu in gpus.items()}
    output_livenesses = {rank: [[(math.inf,math.inf)] for _ in range(gpu.output_chunks)] for rank, gpu in gpus.items()}
    scratch_livenesses = {rank: [[(math.inf,-1)] for addr, idx in gpu.scratch.items()] for rank, gpu in gpus.items()}

    # For copies reserve the index in the output buffer from the very beginning
    for rank, gpu in gpus.items():
        for copy in gpu.copies:
            output_livenesses[rank][copy.output_offset] = [(-1,math.inf)]

    def update_liveness(rank, addr, step_idx):
        gpu = gpus[rank]
        # Find the relevant buffer and livenesses for the address
        if addr in gpu.inputs:
            buffer = gpu.inputs
            liveness = input_livenesses[rank]
        elif addr in gpu.outputs:
            buffer = gpu.outputs
            liveness = output_livenesses[rank]
        elif addr in gpu.scratch:
            buffer = gpu.scratch
            liveness = scratch_livenesses[rank]
        else:
            raise RuntimeError(f'Address {addr} not found in any buffer of rank {rank}.')

        # Expand the interval to include the step
        idx = buffer[addr]
        start, end = liveness[idx][0]
        liveness[idx][0] = (min(start, step_idx), max(end, step_idx))

    # For each step of the algorithm, update liveness intervals for all buffers
    for step_idx, step in enumerate(algorithm.steps):
        if len(step.sends[0]) == 5:
            for addr, src, dst, _, _ in step.sends:
                update_liveness(src, addr, step_idx)
                update_liveness(dst, addr, step_idx)
        elif len(step.sends[0]) == 6:
            for addr, src, dst, _, _, _ in step.sends:
                update_liveness(src, addr, step_idx)
                update_liveness(dst, addr, step_idx)
        else:
            for addr, src, dst in step.sends:
                update_liveness(src, addr, step_idx)
                update_liveness(dst, addr, step_idx)

    return (input_livenesses, output_livenesses, scratch_livenesses)

def _remap_scratch_into_input_output(liveness, gpus, logging):
    '''
    This function solves and applies a static mapping for scratch buffer indices to input/output buffers that minimizes
    scratch buffer usage for each GPU. The solving is done per GPU using the Z3 SMT solver.
    '''
    input_livenesses, output_livenesses, scratch_livenesses = liveness

    if logging:
        print('Remapping scratch into input/output...')

    def conflict(b1, b2):
        # Check if any of the intervals in lists b1 and b2 overlap
        return any(s1 <= e2 and s2 <= e1 for s1, e1 in b1 for s2, e2 in b2)

    print('Optimizing scratch mapping on all GPUs: ', end='', flush=True)
    # Handle each GPU separately
    for rank, gpu in gpus.items():
        ctx = Context()
        s = Solver(ctx=ctx)

        def remap(idx):
            # Choose for each scratch index a new index in one of the buffers
            # The index space has the input buffer from 0 to input_chunks-1,
            # the output buffer from input_chunks to output_chunks-1,
            # and the scratch buffer for any indices past that.
            return Int(f'{idx}_remap', ctx=ctx)

        # This variable limits the maximum index, in effect the size of the scratch buffer
        idx_end = Int(f'idx_end', ctx=ctx)

        for scratch_idx, scratch_liveness in enumerate(scratch_livenesses[rank]):
            # Block any input indices that conflict with the scratch index
            for input_idx, liveness in enumerate(input_livenesses[rank]):
                if conflict(scratch_liveness, liveness):
                    s.add(remap(scratch_idx) != input_idx)
            # Block any output indices that conflict with the scratch index
            for output_idx, liveness in enumerate(output_livenesses[rank]):
                if conflict(scratch_liveness, liveness):
                    s.add(remap(scratch_idx) != output_idx + gpu.input_chunks)
            # Block remapping conflicting scratch indices to the same input/output indices
            for other_idx, liveness in enumerate(scratch_livenesses[rank]):
                if other_idx != scratch_idx and conflict(liveness, scratch_liveness):
                    s.add(remap(scratch_idx) != remap(other_idx))
            # Require all indices to fit in the allowed buffer space
            s.add(remap(scratch_idx) >= 0)
            s.add(remap(scratch_idx) < idx_end)

        no_memory = gpu.input_chunks + gpu.output_chunks

        q = queue.Queue()
        def optimize(q):
            # Iterate the memory limit down to find a mapping that minimizes scratch usage
            for memory in range(no_memory + gpu.scratch_size(), no_memory - 1, -1):
                if s.check(idx_end == memory) == sat:
                    # Remember the model for the best solution
                    try:
                        m = s.model()
                        new_idxs = {addr: m[remap(old_idx)].as_long() for addr, old_idx in gpu.scratch.items()}
                        q.put(new_idxs)
                    except Z3Exception:
                        # This can happen when the solver is interrupted
                        return
                else:
                    return
        t = threading.Thread(target=optimize, args=(q,))
        t.start()
        t.join(1)
        ctx.interrupt()

        new_idxs = None
        while not q.empty():
            new_idxs = q.get()

        if new_idxs != None:
            print('.', end='', flush=True)
            # Apply the model to remap the scratch indices
            new_scratch = {}
            new_scratch_livenesses = [[] for addr, idx in gpu.scratch.items()]
            for addr, old_idx in gpu.scratch.items():
                new_idx = new_idxs[addr]
                # Figure out which buffer the index is in
                if new_idx < gpu.input_chunks:
                    tgt_buffer = gpu.inputs
                    tgt_idx = new_idx
                    tgt_liveness = input_livenesses[rank][tgt_idx]
                elif new_idx < gpu.input_chunks + gpu.output_chunks:
                    tgt_buffer = gpu.outputs
                    tgt_idx = new_idx - gpu.input_chunks
                    tgt_liveness = output_livenesses[rank][tgt_idx]
                else:
                    tgt_buffer = new_scratch
                    tgt_idx = new_idx - gpu.input_chunks - gpu.output_chunks
                    tgt_liveness = new_scratch_livenesses[tgt_idx]

                # Check that the remapping doesn't conflict with any existing mappings
                liveness = scratch_livenesses[rank][old_idx]
                assert not conflict(tgt_liveness, liveness)
                tgt_liveness.extend(liveness)

                # Remap the scratch index to the new index in the target buffer
                tgt_buffer[addr] = tgt_idx
            gpu.scratch = new_scratch
        else:
            print('x', end='', flush=True)
    else:
        print()

    if logging:
        max_scratch_overhead = max(gpu.scratch_size() / (gpu.input_chunks + gpu.output_chunks) for gpu in gpus.values())
        print(f'Maximum scratch overhead is {max_scratch_overhead * 100:.0f}%')

def _allocate_channels_max_concurrency(op_sets, logging):
    # This function solves a coloring problem to ops to a minimal set of channels
    ctx = Context()

    def chan(idx):
        return Int(f'chan_{idx}', ctx=ctx)
    max_channels = Int('max_channels', ctx=ctx)

    constraints = []

    # Add basic constraints and find conflicting sets of operations
    conflict_groups = defaultdict(set)
    for idx, op_set in enumerate(op_sets):
        for op in op_set:
            # Two operations conflict if they use the same src-dst edge on the same step
            conflict_groups[(op.gpu, op.is_send, op.peer, op.step)].add(idx)
        constraints.append(chan(idx) >= 0)
        constraints.append(chan(idx) < max_channels)

    # Require channels within the conflict groups to be disjoint
    for grp in conflict_groups.values():
        constraints.append(Distinct([chan(idx) for idx in grp]))

    opt = Optimize(ctx=ctx)
    opt.add(constraints)
    opt.minimize(max_channels)

    t = threading.Thread(target=opt.check)
    t.start()
    t.join(1)
    main_ctx().interrupt()
    t.join()

    try:
        model = opt.model()
    except Z3Exception:
        # TODO: This altenate process does not guarantee that channels are contiguous
        s = Solver(ctx=ctx)
        s.add(constraints)
        s.check()
        model = s.model()

    if logging:
        print(f'Using up to {model[max_channels].as_long()} channels')

    # Group the operations by which channels they use
    ops_by_channel = defaultdict(list)
    for idx, op_set in enumerate(op_sets):
        ops = ops_by_channel[model[chan(idx)].as_long()]
        ops.extend(op_set)

    return ops_by_channel

def _split_at_initialized(send, initialized):
    """A unicast send (src, dst, src_buf, src_off, dst_buf, dst_off, cnt, ...) cut into maximal
    runs whose destination slots are all in `initialized` or all not; [send] when it is one run."""
    src, dst, src_buf, src_off, dst_buf, dst_off, cnt = send[:7]
    rest = send[7:]
    mask = [(dst, dst_buf, dst_off + i) in initialized for i in range(cnt)]
    pieces, start = [], 0
    for i in range(1, cnt + 1):
        if i == cnt or mask[i] != mask[start]:
            pieces.append((src, dst, src_buf, src_off + start, dst_buf, dst_off + start,
                           i - start) + rest)
            start = i
    return pieces


def _is_relay_link(topology, src, dst):
    if "copies" in topology.name:
        num_copies = topology.name.split(",")[1].strip(")")
        copies = int(num_copies[7:])
    else:
        copies = 1
    num_local = len(topology.links) // copies
    if src // num_local != dst // num_local:
        return True
    return False

def _allocate_channels_match_topology(op_sets, topology, instances, scale_remote, logging, max_channels=32,
                                      max_tbs_per_channel=None, max_steps_per_tb=None):
    '''
    Assign each op_set ([send_op, recv_op], or [send_op, recv_1..recv_N] for a multicast) a
    channel, round-robining within each
    (src, dst) edge's replica count (topology.link(src,dst), scaled by instances/scale_remote)
    exactly as before -- *except* now partitioned first by op.path_key, so that two flows
    sharing an edge but taking different physical paths (e.g. different switch routes in a
    fat tree, distinguished via mscclflowid upstream) can never land on the same channel.

    Why this matters (see ncclize_switch_path_ordering_gap project memory and
    msccl_step_ordering_correctness sibling-project memory, both dated 2026-07-06): an
    MSCCL connection is scoped exactly to (channelId, peer) -- each channel+peer pair is
    its own independent step-counter/FIFO (mscclSetupConnections in msccl_setup.cc), so
    different channels between the same GPU pair have *zero* ordering dependency on each
    other. Multipath schedules can have a later-issued chunk physically arrive before an
    earlier one (different switch paths, different congestion/hop-count), and this
    topology/ncclize layer has no reliable way to know the true relative completion order
    of two flows sharing one channel (TeCCLTopology never models switches at all -- see
    its own docstring). Rather than try to reorder ops on a shared channel, this function
    avoids the problem structurally: two flows that took different paths are *never* placed
    on the same channel, so there is no intra-channel relative order to get right in the
    first place. This is sufficient (not just a heuristic) because flows sharing one
    path_key inherently can't be reordered relative to each other -- same physical route
    means departure order == completion order -- so keeping same-path flows on shared
    channels (round-robinned across replicas exactly as before) remains correct.

    This handles WHICH CHANNEL a flow lands on. The complementary question -- that the two
    ends of one (peer, channel) agree on the ORDER of the operations they exchange, since
    the connection is a FIFO -- is handled by giving each (gpu, direction, peer, channel)
    its own threadblock and keeping send and recv at the same .step; see the threadblock
    construction in ncclize() below.

    max_channels bounds every channel ID assigned (a multicast route needs an id free on all of
    its edges, which can exceed what any one edge needs); this is a real hardware/runtime limit
    (MAXCHANNELS in NCCL/MSCCL, 32 as of the vendored msccl-executor-nccl fork) on the channel ids a
    single GPU's threadblocks may reference, so it's enforced here rather than left to fail
    confusingly downstream.

    max_tbs_per_channel bounds the threadblocks one GPU puts on one channel in one direction
    (MSCCL_MAX_NUM_THREAD_BLOCKS_PER_CHANNEL: 32 in the hardware executor, 128 in the ns-3
    simulator). A threadblock is one (gpu, direction, peer, channel), so a GPU that talks to many
    peers would otherwise put all of them on channel 0: channel numbers are chosen per edge, and
    every edge's first route finds channel 0 free. With the bound, a route skips a channel on
    which any GPU it touches is already full in that direction, and takes the next one. Which
    channel a route lands on carries no ordering (each (channel, peer) is its own FIFO, and
    different routes on one edge stay on different channels as above), so this only moves
    connections between channels. A schedule whose unbounded numbering already stays within the
    bound gets exactly that numbering (each route's first free channel is then never full); None
    (the default) is no bound.

    max_steps_per_tb asks for enough channels on a route that none of its threadblocks holds more
    than that many operations. A route's operations are round-robinned over its channels, and one
    (gpu, direction, peer, channel) is one threadblock whose steps the runtime runs strictly in order,
    so a route with N operations on one channel is a chain of N steps however early its data is
    ready. That chain is what bounds a small collective: a GPU forwarding a host's network arrivals to
    each of its NVLink peers in one threadblock puts 32 (b4) or 64 (half-GB chunks) steps in line,
    about 1.4 us each in the simulator, against 1 to 7 on any network connection. The extra channels
    are optional: a route first takes the channels it needs as before, then up to
    ceil(N / max_steps_per_tb) in all while ids below max_channels are free (and fit
    max_tbs_per_channel); when they run out it keeps what it has. Both ends see the same round-robin
    order, so each (peer, channel) FIFO still pairs send k with recv k. None (the default) asks for
    none, and the numbering is exactly as without it.
    '''
    if len(topology.switches) > 0 and logging:
        print('Warning: Switches in the topology are ignored for the channel policy MatchTopology.')
    global is_reduce
    ops_by_channel = defaultdict(list)

    def replicas(src, dst):
        link = topology.link(src,dst) * instances
        if is_reduce: # and ("DGX1" in topology.name or "DGX2RFix" in topology.name):
            if link == 0:
                print(f"link {src}->{dst} was 0. Making it {topology.link(dst,src)}")
                topology.links[dst][src] = topology.links[src][dst]
                link = topology.link(src,dst)
                assert link > 0
        else:
            assert link > 0, 'Encountered send on non-existent link'
        if _is_relay_link(topology, src, dst):
            link = link * scale_remote
        return link

    # ONE ROUTE PER CONNECTION (multicast_output_design.md 4.4). A route -- (src, dst, path_key)
    # for a unicast, (src, Tree) for a multicast -- owns its channels on every edge it uses, and a
    # new route takes the first channel ids no OTHER route owns on ANY of its edges. Different
    # routes on one edge therefore never share a channel, hence never a (channel, peer) connection
    # or a threadblock; that covers a tree and a unicast running along one of its branches too.
    # A unicast route has one edge, and the k-th one seen on an edge finds exactly
    # [k*link, (k+1)*link) free -- so a schedule without multicast keeps today's numbering.
    owned = defaultdict(set)      # (src, dst) edge -> channel ids some route holds on it
    route_chans = {}              # route -> its channel ids
    next_channel = defaultdict(lambda: 0)
    # (gpu, is_send, channel) -> the peers it has a threadblock for there. Threadblocks are grouped
    # by (op.gpu, op.is_send, op.peer, channel) in ncclize(), and a multicast send or an in-switch
    # reduction's recv (a tuple peer) is one threadblock, so this counts what the runtime counts.
    tb_peers = defaultdict(set)

    def fits(c, tb_keys):
        if max_tbs_per_channel is None:
            return True
        return all(peer in tb_peers[(g, s, c)] or len(tb_peers[(g, s, c)]) < max_tbs_per_channel
                   for g, s, peer in tb_keys)

    def route_of(op_set):
        """(route, its edges) of one op_set; the route is what owns channels (see above)."""
        send = op_set[0]
        assert send.op_type == 's'
        src = send.gpu
        if isinstance(send.path_key, ReduceTree):
            # An in-switch reduction: one send per contributor, ONE recv at the receiver, so the
            # route is (receiver, tree) and its edges are every contributor's to the receiver.
            receiver = send.peer
            return (receiver, send.path_key), [(op.gpu, receiver) for op in op_set if op.is_send]
        receivers = send.peer if isinstance(send.peer, tuple) else (send.peer,)
        route = (src, send.path_key) if isinstance(send.peer, tuple) else (src, send.peer, send.path_key)
        return route, [(src, r) for r in receivers]

    # Operations per route, for max_steps_per_tb: each op_set is one step on each end of its route.
    route_ops = Counter(route_of(op_set)[0] for op_set in op_sets) if max_steps_per_tb else None
    for op_set in op_sets:
        route, edges = route_of(op_set)
        chans = route_chans.get(route)
        if chans is None:
            link = min(replicas(*e) for e in edges)
            taken = set().union(*(owned[e] for e in edges))
            tb_keys = {(op.gpu, op.is_send, op.peer) for op in op_set}
            chans, c = [], 0
            while len(chans) < link and c < max_channels:
                if c not in taken and fits(c, tb_keys):
                    chans.append(c)
                c += 1
            # Optional channels beyond the route's own replicas, so that no threadblock of it holds
            # more than max_steps_per_tb operations; as many as are free, and none is required.
            want = link if not max_steps_per_tb else max(link, -(-route_ops[route] // max_steps_per_tb))
            while len(chans) >= link and len(chans) < want and c < max_channels:
                if c not in taken and fits(c, tb_keys):
                    chans.append(c)
                c += 1
            if len(chans) < link:
                full = '' if max_tbs_per_channel is None else (
                    f', and channels where a GPU it touches already has max_tbs_per_channel='
                    f'{max_tbs_per_channel} threadblocks in that direction are skipped')
                raise ValueError(
                    f'route {route} on edge(s) {edges} needs {link} channel id(s) below '
                    f'max_channels={max_channels} but finds {len(chans)} ({len(taken)} channel(s) '
                    f'already held by other routes on those edges{full}). Reduce the number of '
                    f'distinct switch paths routed over these edges, or raise max_channels (or '
                    f'max_tbs_per_channel) if the target NCCL/MSCCL build supports more.')
            for e in edges:
                owned[e].update(chans)
            for ch in chans:
                for g, s, peer in tb_keys:
                    tb_peers[(g, s, ch)].add(peer)
            route_chans[route] = chans
        chan = chans[next_channel[route]]
        ops_by_channel[chan].extend(op_set)
        next_channel[route] = (next_channel[route] + 1) % len(chans)

    return ops_by_channel

class ChannelPolicy(Enum):
    One = 'One'
    MaxConcurrency = 'MaxConcurrency'
    MatchTopology = 'MatchTopology'

    def __str__(self):
        return self.value


def _peer_order(peer):
    """Sort key for a threadblock's send peer, which is a rank, -1, or a multicast rank tuple."""
    return tuple(peer) if isinstance(peer, tuple) else (peer,)


def _assert_one_route_per_threadblock(gpus):
    """Every threadblock carries the ops of exactly ONE route (multicast_output_design.md 4.4).

    A threadblock is one (gpu, direction, peer, channel) connection, and the channel allocator gives
    every route its own channels on each edge it uses, so two routes -- two flow ids, or two unpaced
    paths -- never share a connection. Checked on the emitted structure rather than trusted from the
    allocator's bookkeeping, so a change to either cannot quietly break it.
    """
    for gpu in gpus.values():
        for tb in gpu.threadblocks:
            routes = {op.path_key for op in tb.steps}
            if len(routes) > 1:
                raise AssertionError(
                    f'gpu {tb.steps[0].gpu} threadblock (send={tb.send}, recv={tb.recv}, '
                    f'chan={tb.channel}) mixes {len(routes)} routes {sorted(routes, key=str)}; '
                    f'different routes must land on different channels')


def _assert_merge_pairing(gpus):
    """Every merged recv threadblock (recv = the contributor tuple of an in-switch reduction) is
    matched, op for op and in the same order, by one send threadblock on EACH contributor (send =
    the receiver, same channel) -- _assert_multicast_pairing with the direction reversed."""
    send_tbs = {}
    for rank, gpu in gpus.items():
        for tb in gpu.threadblocks:
            if not isinstance(tb.send, tuple) and tb.send != -1:
                send_tbs[(rank, tb.send, tb.channel)] = tb
    for rank, gpu in gpus.items():
        for tb in gpu.threadblocks:
            if not isinstance(tb.recv, tuple):
                continue
            got = [(op.step, op.cnt, op.mscclflowid) for op in tb.steps if op.op_type != 're']
            for contributor in tb.recv:
                stb = send_tbs.get((contributor, rank, tb.channel))
                sent = None if stb is None else [(op.step, op.cnt, op.mscclflowid)
                                                 for op in stb.steps]
                if sent != got:
                    raise AssertionError(
                        f'merged recv threadblock on gpu {rank} (recv={tb.recv}, chan={tb.channel}) '
                        f'is not matched by gpu {contributor}\'s send threadblock: receives {got}, '
                        f'sends {sent}')


def _assert_multicast_pairing(gpus):
    """Every multicast send threadblock is matched, op for op and in the same order, by one recv
    threadblock on EACH receiver (recv = the sender, same channel) -- the (peer, channel) FIFO
    pairing invariant, extended to N receivers."""
    recv_tbs = {}
    for rank, gpu in gpus.items():
        for tb in gpu.threadblocks:
            if tb.recv != -1:
                recv_tbs[(rank, tb.recv, tb.channel)] = tb
    for rank, gpu in gpus.items():
        for tb in gpu.threadblocks:
            if not isinstance(tb.send, tuple):
                continue
            sent = [(op.step, op.cnt, op.mscclflowid) for op in tb.steps]
            for receiver in tb.send:
                rtb = recv_tbs.get((receiver, rank, tb.channel))
                got = None if rtb is None else [(op.step, op.cnt, op.mscclflowid)
                                                for op in rtb.steps]
                if got != sent:
                    raise AssertionError(
                        f'multicast threadblock on gpu {rank} (send={tb.send}, chan={tb.channel}) '
                        f'is not matched by gpu {receiver}\'s recv threadblock: sends {sent}, '
                        f'receives {got}')


def _widen_rates_for_tb_serialization(gpus):
    """Compensate the emitted rate for the fact that a threadblock has no intra-block concurrency.

    A threadblock is one (gpu, direction, peer, channel) connection and the runtime walks its ops
    STRICTLY IN ORDER. But `piece_rate` is a per-piece rate the solver sized for CONCURRENT
    transmission: when one flow at one epoch is split into several non-mergeable ops (permuted
    src/dst offsets, so `merge_contiguous` correctly refuses), those ops land in the same
    threadblock at the same step and the solver's intended parallelism between them is silently
    serialized -- the group then takes as many epochs as it has ops.

    Serialization is not itself a problem, because the fix costs nothing: within one group every
    op carries the SAME per-piece rate (`ncclize` asserts this when it builds `group_rate`) and
    every piece is the same size, so under the solver's intended concurrency all of them finish at
    the same instant. Run them back to back at the group's TOTAL rate instead and the group still
    finishes at exactly that instant, and the connection still draws exactly the group total for
    exactly the same span -- an unchanged instantaneous load on every link involved. So no ordering
    rule is needed (any order gives the same makespan) and no extra threadblocks or concurrent
    sub-steps are needed either; only the rate has to be widened.

    Grouped by (threadblock, step, path_key), i.e. per flow. Ops of DIFFERENT flows sharing a
    threadblock at one step also serialize, but they may leave the gpu on different physical ports
    (a dual-plane host routes them through different switches), so summing across them could
    over-drive one plane. That case is separately warned about at channel allocation; here each
    flow is widened only against itself, which is safe unconditionally.

    Unpaced ops (`piece_rate is None`) are skipped: they carry ordering only and were never sized
    against an epoch, so there is nothing to compensate.
    """
    for gpu in gpus.values():
        for tb in gpu.threadblocks:
            groups = defaultdict(list)
            for op in tb.steps:
                if op.piece_rate is not None:
                    groups[(op.step, op.path_key)].append(op)
            for ops in groups.values():
                if len(ops) < 2:
                    continue
                total = sum(op.cnt * op.piece_rate for op in ops)
                for op in ops:
                    op.emit_rate = total


def _realize_pacing_gates(gpus, pacing_gates):
    """Attach the caller's pacing gate manifest to each gated send, on the carrier the
    edge's kind names.

    ``pacing_gates`` is a list of ``(consumer_key, producer_key, kind)`` edges. Each key is
    an op identity ``(step, gpu, peer, path_key)`` -- for a send that reads (step, src, dst,
    path_key); for a recv it is the mirror, (step, dst, src, path_key). The edges are computed
    by teccl_ncclize from per-send link-occupancy windows (finish/arrival-before-start; see
    ``_finish_before_start_gates`` there). The pacing POLICY -- which send waits on what, from
    rate and topology -- lives with the level that produced the schedule; this function only
    REALIZES it, because only here do ops have the threadblock ids and post-nop-expansion step
    indices an XML edge needs. Consumers are always sends; producers are sends or recvs.

    The two kinds ride different runtime carriers because they are discharged by different
    agents, and picking the wrong one buys the wrong guarantee:

    ``kind='send'`` -> ``net_dep`` (emitted as ``netdepid``/``netdeps``). "This send must not
    go out on the wire until that one has landed." Only the proxy thread can honour it, by
    withholding the ``isend`` until the NIC reports the producer's bytes away; the GPU kernel
    has no network-side information to decide it. Encoding it as a ``depends`` entry would
    instead discharge it the moment the producer's FIFO tail bumps -- the producer's data
    being *readable*, not *sent* -- which is not the constraint.

    ``kind='remote'`` -> ``remote_dep`` (emitted as ``remotedep``/``remotedeps`` on the gated
    send, and ``remotenotify`` on the producing recv, which lives on ANOTHER GPU). EXPERIMENTAL.
    "This send must not start until GPU k has taken delivery of the bytes it is waiting behind."
    Neither existing carrier can express it: ``depid``/``deps`` and ``netdepid``/``netdeps`` both
    name a (threadblock, step) on the LOCAL GPU, and a remote GPU's threadblock and post-expansion
    step index are not reliably knowable to the waiter at runtime. So the edge is addressed by
    COUNT instead of by location: the waiter waits for the i-th notification from GPU k, and k's
    recv fires one notification to each rank named in its ``remotenotify`` list. Ordinals are
    assigned per ORDERED PAIR (notifier -> waiter) in the notifier's own step order, so the i-th
    notification k sends to g is the i-th one g waits for. That numbering is only sound if
    notifications from one GPU to another cannot be REORDERED in flight, which is the standing
    assumption of this feature: remote gates are meant to be spaced further apart than one local
    send's serialization time. Two notifications for the same pair in the same step are the case
    that assumption does not cover, and are reported as a warning rather than silently numbered.
    The derivation already rules out the way that normally arises -- several sends due at one
    instant collapse onto ONE notification there (see _finish_before_start_gates) -- so what
    survives to be warned about is a genuine oddity: two deliveries into the notifier that begin
    in the same step but, having different durations, land at different times.

    ``kind='recv'`` -> ``depends`` (emitted as ``depid``/``deps``). "This send must not start
    until those bytes have arrived." That event is precisely the one the proxy already signals
    to the kernel when it marks a recv slot filled, and ``depid``/``deps`` is precisely the
    kernel's existing wait on it. So a recv-sourced gate needs no new runtime construct and is
    strictly more accurate on this path than a netdep would be: netdeps are enforced against a
    transmission count, which says nothing about a *reception*. It rides ``depends`` even
    though its PURPOSE is pacing rather than data readiness -- the runtime edge is identical,
    and the producing recv gets its ``hasdep`` flag from the ordinary marking pass below.

    A key can map to several ops when ``make_intervals`` splits one epoch's transfer into
    non-contiguous offset runs; those share a threadblock and run in step order, so gating on
    the producer key's LAST op (all its bytes done) suffices, and every consumer op of the key
    inherits the gate. Gates whose endpoints land in the same threadblock are dropped: one
    threadblock is one connection, whose FIFO already orders its own ops, so the edge is
    redundant. (For ``depends`` that drop is also done downstream by nop expansion; doing it
    here keeps both kinds symmetric and keeps a redundant edge from reaching the cycle check.)

    ``_finish_before_start_gates`` emits at most one LOCAL edge ('send' or 'recv') and at most
    one 'remote' edge per consumer key, so a send carries at most one gate per carrier -- which
    is what the single ``netdepid``/``netdeps`` pair, and equally the single
    ``remotedep``/``remotedeps`` pair, can express. The two coexist on one send when the local
    edge is a best-effort fallback for a runtime that ignores the remote one.
    Several sends in ONE threadblock may each carry their own gate; that is an ordinary
    schedule and is not reduced here. Requires ``op.block_rbid`` to be assigned already;
    ``op.idx`` is read later, at XML emission. A ``send`` edge must therefore run before nop
    expansion assigns ``idx``, and a ``recv`` edge must run before it too, so that its extra
    ``depends`` entry is expanded like any other.
    """
    send_ops = defaultdict(list)
    recv_ops = defaultdict(list)
    for gpu in gpus.values():
        for tb in gpu.threadblocks:
            for op in tb.steps:
                if op.op_type == 're':
                    continue      # a local reduction neither sends nor receives
                index = send_ops if op.is_send else recv_ops
                # A merged recv (in-switch reduction) takes every contributor's leg at once, so it
                # answers to each leg's mirror key (step, receiver, contributor, tree).
                peers = op.peer if (not op.is_send and isinstance(op.peer, tuple)) else (op.peer,)
                for peer in peers:
                    index[(op.step, op.gpu, peer, op.path_key)].append(op)
    # (notifier gpu, waiter gpu) -> {producer recv op: [consumer send ops]}, filled by the
    # 'remote' edges and numbered below, once every pair is known.
    remote_pairs = defaultdict(lambda: defaultdict(list))
    for consumer_key, producer_key, kind in pacing_gates:
        if kind not in ('send', 'recv', 'remote'):
            raise ValueError(f'unknown pacing gate kind {kind!r} for consumer {consumer_key}')
        producers = (send_ops if kind == 'send' else recv_ops).get(producer_key)
        consumers = send_ops.get(consumer_key)
        if not producers or not consumers:
            continue
        producer = producers[-1]  # last in threadblock order: its completion covers the key
        if kind == 'remote':
            # A remote gate is addressed by rank + count, so it is NOT dropped for sharing a
            # threadblock (it cannot: the endpoints are on different GPUs by construction).
            for op in consumers:
                assert op.gpu != producer.gpu, (
                    f'remote pacing gate for a send on gpu {op.gpu} names a recv on the same '
                    f'gpu; that is a local dependency and belongs on depid/deps')
                remote_pairs[(producer.gpu, op.gpu)][producer].append(op)
            continue
        for op in consumers:
            if op.block_rbid == producer.block_rbid:
                continue  # same connection: the FIFO already orders these
            if kind == 'send':
                assert op.net_dep is None or op.net_dep is producer, (
                    f'send {consumer_key} was given two different pacing gates; the XML carries '
                    f'one netdepid/netdeps per step')
                op.net_dep = producer
            elif producer not in op.depends:
                # Already a data dependency? Then the wait exists and the gate is satisfied
                # by it; adding a duplicate would only cost an expansion nop.
                op.depends.append(producer)
    _number_remote_notifications(remote_pairs)


def _number_remote_notifications(remote_pairs):
    """Turn the collected remote gate pairs into notification ordinals on both endpoints.

    ``remote_pairs`` maps (notifier gpu, waiter gpu) -> {producer recv op: [consumer send ops]}.
    For each ordered pair the notifier's recvs are numbered 1..n in the notifier's own step
    order, which is the order it will issue them; the waiter's sends record the same ordinal.
    One recv serving several sends on one waiter is ONE notification they all wait for, and a
    recv notifying several waiters carries several list entries, each numbered in its own pair's
    stream.

    Sorting is by (step, block_rbid) -- a step is an epoch, and the intra-step tiebreak by
    threadblock only makes the numbering DETERMINISTIC, not correct: two notifications to the
    same waiter within one step are exactly the case the no-reordering assumption does not
    cover, so they are warned about here. Sends due at the same instant do NOT reach that case;
    they share one notification, collapsed in the derivation.
    """
    ambiguous = []
    for (notifier, waiter), by_producer in sorted(remote_pairs.items()):
        ordered = sorted(by_producer, key=lambda op: (op.step, op.block_rbid))
        for i, producer in enumerate(ordered, start=1):
            producer.remote_notify.append(waiter)
            for op in by_producer[producer]:
                assert op.remote_dep is None or op.remote_dep[0] is producer, (
                    f'send on gpu {op.gpu} step {op.step} was given two different remote pacing '
                    f'gates; the XML carries one remotedep/remotedeps per step')
                op.remote_dep = (producer, i)
        steps = [op.step for op in ordered]
        if len(set(steps)) != len(steps):
            ambiguous.append((notifier, waiter))
    if ambiguous:
        print(f'WARNING: {len(ambiguous)} remote pacing gate stream(s) issue more than one '
              f'notification in a single step, e.g. {ambiguous[:4]}. Ordinals assume '
              f'notifications from one GPU to another cannot be reordered; within one step '
              f'that spacing assumption does not hold and the gate may be discharged by the '
              f'wrong notification.', file=sys.stderr)


# Transfers a connection holds before its sender waits for the receiver to take one (MSCCL's FIFO).
_FIFO_SLOTS = 2


def _local_ancestors(gpu):
    """(ancestors, bit) over one GPU's ops: ancestors[op] is a bitmask of the ops that have
    finished before op may start, by threadblock order and `depends`; bit[op] is op's own bit."""
    preds = {}
    for tb in gpu.threadblocks:
        prev = None
        for op in tb.steps:
            preds[op] = list(op.depends) + ([prev] if prev is not None else [])
            prev = op
    succ = defaultdict(list)
    missing = {}
    for op, before in preds.items():
        missing[op] = len(before)
        for b in before:
            succ[b].append(op)
    ready = [op for op, n in missing.items() if n == 0]
    ancestors, bit = {}, {}
    while ready:
        op = ready.pop()
        bit[op] = 1 << len(bit)
        mask = 0
        for b in preds[op]:
            mask |= ancestors[b] | bit[b]
        ancestors[op] = mask
        for nxt in succ[op]:
            missing[nxt] -= 1
            if missing[nxt] == 0:
                ready.append(nxt)
    if len(ancestors) != len(preds):
        stuck = next(op for op in preds if op not in ancestors)
        raise ValueError(f'the dependencies of gpu {stuck.gpu} form a cycle')
    return ancestors, bit


def _drop_implied_depends(gpu):
    """Drop every dependency that the threadblock's order or another dependency already implies:
    each one beyond the first costs a nop step."""
    ancestors, bit = _local_ancestors(gpu)
    for tb in gpu.threadblocks:
        prev = None
        for op in tb.steps:
            others = op.depends + ([prev] if prev is not None else [])
            op.depends = [d for d in op.depends if d is not prev and
                          not any(ancestors[o] & bit[d] for o in others)]
            prev = op


def _reduction_landings(tb, starts):
    """{recv op: planned landing} for one receiving threadblock.

    Paced receives of one route in one step share a window but not a landing: the connection
    carries them one after another at the group's total rate (_widen_rates_for_tb_serialization),
    so each lands when the bytes up to and including its own have. Ranking them all at the
    window's end instead puts every NVLink partial of that window in front of all of them."""
    landing, groups = {}, defaultdict(list)
    for op in tb.steps:
        if op.is_send or op.landing is None:
            continue
        landing[op] = op.landing
        if op.piece_rate is not None:
            groups[(op.step, op.path_key, op.landing)].append(op)
    for (step, _path, end), ops in groups.items():
        total, done = sum(op.cnt for op in ops), 0
        for op in ops:
            done += op.cnt
            landing[op] = starts[step] + (end - starts[step]) * done / total
    return landing


def _order_reductions_by_landing(gpus, reductions, history, empty_cells, starts):
    """Re-chain the reductions of every accumulator slot in the order their partials are PLANNED
    to land.

    The reductions of a slot must run one at a time, in some order; any order gives the same sum.
    The lowering loop meets them by the step their SEND starts in, which is the wrong order to run
    them in: a slow network partial that starts first and lands last would come first, and every
    NVLink partial of the slot that landed long before would wait for it -- holding its connection
    slot and its whole threadblock, and with them the partials of other shards queued behind
    (teccl/reduction_design.md, section 8.2.3). In landing order a reduction only ever waits for
    one that was due earlier.

    `reductions` maps each op that writes an accumulator (`r`, `rrc`, or the `re` of a scratch
    fan-in) to its _Reduction; `history` maps each slot to its [writes, reads] segments, a new
    segment starting with the first write after a read; `empty_cells` are the slots that hold
    nothing until a partial arrives (a relay's). Rewrites the `depends` of every op in `history`,
    so it runs before pacing gates add theirs.

    One order is chosen per GPU, not per slot, because one receive can cover several slots and two
    slots ordered oppositely would deadlock. It is a merge of the receiving threadblocks (whose
    own order is fixed: it is the sender's), always taking the earliest landing at their heads.
    """
    cells_of = defaultdict(list)
    for cell in history:
        cells_of[cell[0]].append(cell)
    for rank, cells in cells_of.items():
        gpu = gpus[rank]
        landing, key, preds = {}, {}, defaultdict(list)
        for tb in gpu.threadblocks:
            landing.update(_reduction_landings(tb, starts))
            prev = None
            for i, op in enumerate(tb.steps):
                if op not in reductions:
                    continue
                recv = reductions[op].recv
                key[op] = (landing[recv], starts[recv.step], tb.rbid, i)
                if prev is not None:
                    preds[op].append(prev)
                prev = op
        first_built = {}
        for cell in cells:
            segments = history[cell]
            for (before, _), (after, _) in zip(segments, segments[1:]):
                for op in after:
                    preds[op].extend(before)
            if cell in empty_cells:
                first_built[cell] = segments[0][0][0]

        # An empty slot's first partial is a plain `r`, the rest `rrc`. A receive is one or the
        # other for ALL its slots, and an `re` cannot be first; where the new order would ask for
        # that, keep the slot's first partial as the lowering loop had it, and merge again.
        pinned = set()
        while True:
            waits = {op: list(preds[op]) for op in key}
            for cell in pinned:
                for op in history[cell][0][0]:
                    if op is not first_built[cell]:
                        waits[op].append(first_built[cell])
            position = _merge_by_key(key, waits)
            for cell in cells:
                for writes, _reads in history[cell]:
                    writes.sort(key=position.__getitem__)
            leads = {op: [cell in empty_cells and history[cell][0][0][0] is op
                          for cell in reductions[op].cells] for op in key}
            clash = {cell for op, lead in leads.items()
                     if any(lead) and (op.op_type == 're' or not all(lead))
                     for cell in reductions[op].cells if cell in empty_cells}
            if clash <= pinned:
                assert not clash, 'the order the lowering loop built has a valid first partial'
                break
            pinned |= clash
        for op, lead in leads.items():
            if op.op_type == 're':
                continue
            if any(lead):
                op.op_type = 'r'
                op.src_buffer, op.src_offset = reductions[op].plain_src
            else:
                op.op_type = 'rrc'
                op.src_buffer, op.src_offset = op.dst_buffer, op.dst_offset

        depends = defaultdict(dict)     # insertion-ordered sets: see the lowering loop
        for cell in cells:
            before = []
            for writes, reads in history[cell]:
                for op in writes:
                    depends[op].update(dict.fromkeys(before))
                    before = [op]
                for op in reads:
                    depends[op].update(dict.fromkeys(before))
                before = reads or before
        for op, deps in depends.items():
            own = [reductions[op].recv] if op.op_type == 're' else []
            op.depends = own + list(deps)
        _drop_implied_depends(gpu)


# Reductions the executor fuses into one step (MSCCL_MAX_REDUCE_FUSION).
_MAX_FUSED_REDUCTIONS = 16
# Local threadblocks per GPU for _reduce_through_scratch, and the steps one may hold before more are
# opened (the executor takes 256 per threadblock).
_LOCAL_THREADBLOCKS = 8
_LOCAL_THREADBLOCK_STEPS = 192


def _reduce_through_scratch(gpus, reductions, history, starts):
    """Rewrite every reduction so that NO receive ever waits, neither for another reduction nor for
    a send that still reads the slot.

    A chained `rrc` waits for its slot's previous reduction while holding its connection and its
    threadblock (_order_reductions_by_landing makes the wait rarer, not impossible). Here the first
    partial of a slot still lands in it, since it has nothing to wait for; every other one is a plain
    `r` into scratch of its own. Local threadblocks (send = recv = -1) then add the scratch copies up:
    one group of `re` per run of slots that takes the same partials between two reads, waiting for
    all of them. The executor fuses such a group into one step, which reads and writes the
    accumulator once.

    Groups run in the order their last partial is planned to land. They are spread over several
    threadblocks so that a late partial delays few sums besides its own.

    Takes the lowering loop's chained form (every reduction its own receive), with the arguments of
    _order_reductions_by_landing; `starts` None means the plan's times are unknown and orders by
    step. Rewrites the `depends` of every op in `history`.
    """
    cells_of = defaultdict(list)
    for cell in history:
        cells_of[cell[0]].append(cell)
    for rank, cells in sorted(cells_of.items()):
        gpu = gpus[rank]
        rank_of = {}                   # op -> (planned landing, step, threadblock, position)
        for tb in gpu.threadblocks:
            landing = _reduction_landings(tb, starts) if starts is not None else {}
            for i, op in enumerate(tb.steps):
                if op in reductions:
                    assert op.op_type in ('r', 'rrc'), 'expects the chained form'
                    rank_of[op] = (landing.get(op, op.step + 1), op.step, tb.rbid, i)

        # The partials that land in place: first in every slot they cover, nothing read before.
        first = {}
        for cell in cells:
            writes = history[cell][0][0]
            if writes:
                first[cell] = writes[0]
        in_place = {op for op in rank_of if all(first.get(c) is op for c in reductions[op].cells)}
        assert all(op in in_place for op in rank_of if op.op_type == 'r'), \
            "a relay's empty slot takes its first partial in place"

        scratch = {}                   # op -> offset of its scratch copy
        size = gpu.scratch_size()
        for op in sorted(rank_of, key=rank_of.get):
            op.depends = []
            if op in in_place:
                continue
            scratch[op] = size
            for i in range(op.cnt):
                gpu.scratch[('partial', size + i)] = size + i
            size += op.cnt
            op.op_type = 'r'
            op.src_buffer, op.src_offset = reductions[op].plain_src
            op.dst_buffer, op.dst_offset = 's', scratch[op]
            for send in reductions[op].sends:
                send.dst_buffer, send.dst_offset = op.dst_buffer, op.dst_offset

        # One group per run of adjacent slots with the same partials and the same reads before them.
        groups, run_of = [], {}        # [partials, waits, first cell, cnt]; its key -> index
        cell_groups = {}               # (cell, segment) -> index into groups
        for cell in sorted(cells):
            _rank, buf, off = cell
            before = []
            for n, (writes, reads) in enumerate(history[cell]):
                partials = sorted((op for op in writes if op not in in_place), key=rank_of.get)
                if partials:
                    waits = before + [op for op in writes if op in in_place]
                    key = (buf, off, n, tuple(map(id, partials)), tuple(map(id, waits)))
                    if key in run_of:
                        at = run_of.pop(key)
                        groups[at][3] += 1
                    else:
                        at = len(groups)
                        groups.append([partials, waits, cell, 1])
                    run_of[key[0], off + 1, *key[2:]] = at
                    cell_groups[cell, n] = at
                before = reads

        # A group reads each scratch copy at its own slots' share of it.
        def share(op, cell):
            return scratch[op] + cell[2] - reductions[op].cells[0][2]
        ready = [(max(rank_of[op] for op in partials), n)
                 for n, (partials, _w, _c, _n) in enumerate(groups)]
        steps = sum(2 * len(partials) + len(waits) for partials, waits, _c, _n in groups)
        local = [_Threadblock(channel=0, rbid=len(gpu.threadblocks) + i) for i in range(
            min(len(groups), max(_LOCAL_THREADBLOCKS, -(-steps // _LOCAL_THREADBLOCK_STEPS))))]
        load = [0] * len(local)
        last = {}                      # group -> its last `re`
        for _ready, at in sorted(ready):
            partials, waits, cell, cnt = groups[at]
            t = load.index(min(load))
            tb = local[t]
            load[t] += 2 * len(partials) + len(waits)
            step = max([op.step for op in partials] + [op.step for op in tb.steps[-1:]])
            for i in range(0, len(partials), _MAX_FUSED_REDUCTIONS):
                batch = partials[i:i + _MAX_FUSED_REDUCTIONS]
                for j, op in enumerate(batch):
                    # The whole wait sits on the first `re`: a later one that waited would start a
                    # step of its own in the executor.
                    add = _Op(rank, None, step, False, 're', 's', share(op, cell), cell[1], cell[2],
                              cnt, [] if j else batch + (waits if i == 0 else []))
                    add.block_rbid = tb.rbid
                    tb.steps.append(add)
            last[at] = tb.steps[-1]
        gpu.threadblocks.extend(local)

        # A read waits for the sum it reads.
        depends = defaultdict(dict)    # insertion-ordered sets: see the lowering loop
        for cell in cells:
            done = []
            for n, (writes, reads) in enumerate(history[cell]):
                if (cell, n) in cell_groups:
                    done = [last[cell_groups[cell, n]]]
                elif writes:
                    done = list(writes)
                for op in reads:
                    depends[op].update(dict.fromkeys(done))
        for op, deps in depends.items():
            op.depends = list(deps)
        _drop_implied_depends(gpu)
        for tb in local:
            for before, op in zip([None] + tb.steps, tb.steps):
                same = before is not None and (before.dst_buffer, before.dst_offset) == \
                    (op.dst_buffer, op.dst_offset)
                assert op.depends or same, 'a sum lost the wait for its partials'


def _merge_by_key(key, waits):
    """{op: position} of the order that respects `waits` (op -> ops before it) and otherwise takes
    the smallest key first."""
    succ, missing = defaultdict(list), {}
    for op, before in waits.items():
        missing[op] = len(before)
        for b in before:
            succ[b].append(op)
    by_key = {k: op for op, k in key.items()}
    heap = [key[op] for op, n in missing.items() if n == 0]
    heapq.heapify(heap)
    position = {}
    while heap:
        op = by_key[heapq.heappop(heap)]
        position[op] = len(position)
        for nxt in succ[op]:
            missing[nxt] -= 1
            if missing[nxt] == 0:
                heapq.heappush(heap, key[nxt])
    assert len(position) == len(key), 'contradictory order constraints between reductions'
    return position


def _order_unpaced_sends(gpus, window):
    """Hold each GPU's NVLink sends to their planned order, loosely: the n-th waits until the
    (n - window)-th is done. Returns the number of gates added.

    An unpaced send (piece_rate None: an intra-node hop, which the solve ordered but did not pace)
    has nothing but its data to hold it back, so the threadblocks of one GPU push onto its NVLink
    port at once and a late-planned send can take bandwidth from one the plan needs now. The gate
    is `nv_dep`, emitted as nvdepid/nvdeps. It is not a netdep, which the network proxy enforces and
    which never sees an NVLink send. It is not a depid either: that is a data dependency, which every
    runtime obeys, and this one orders bandwidth only, so a runtime must be able to run the same XML
    without it. So it adds no nop and marks no `hasdep`: without its two attributes the XML is the
    ungated one.

    The planned order is by start, then landing; within a threadblock its own order rules. A gate
    is left out when both sends share a threadblock or the wait is already implied. The window
    trades keeping the order against waiting: with 1, a send that is late holds back every later
    one, even where the plan has one send at a time (reduction_design.md 8.2.4).
    """
    added = 0
    for gpu in gpus.values():
        sends = []
        for tb in gpu.threadblocks:
            step, latest = None, None
            for i, op in enumerate(tb.steps):
                if not op.is_send or op.piece_rate is not None:
                    continue
                landing = op.step + 1 if op.landing is None else op.landing
                latest = landing if op.step != step else max(latest, landing)
                step = op.step
                sends.append(((op.step, latest, tb.rbid, i), op))
        if len(sends) <= window:
            continue
        sends = [op for _key, op in sorted(sends, key=lambda x: x[0])]
        ancestors, bit = _local_ancestors(gpu)
        for producer, op in zip(sends, sends[window:]):
            if producer.block_rbid != op.block_rbid and not ancestors[op] & bit[producer]:
                op.nv_dep = producer
                added += 1
    return added


def _assert_gates_acyclic(gpus):
    """Reject a gate set that would deadlock, at generation time rather than on the cluster.

    Three constructs here can deadlock -- pacing gates, the order chosen for a slot's reductions,
    and the NVLink send order -- and one check covers them. Build the graph over ops with edges
    meaning "must happen first" -- threadblock program order, data dependencies, gates, and the
    connections between GPUs -- and look for a cycle. Program-order edges supply the reach, so no
    quantifiers over step ranges are needed: the classic failure is a gate A.1 -> B.0 crossed with
    a data dependency B.1 -> A.0, which closes through the two threadblocks' program order.

    All the gate carriers are covered: a send-sourced gate is read off ``net_dep``, an NVLink
    ordering gate off ``nv_dep``, a
    recv-sourced one is already indistinguishable from a data dependency here because it IS one
    on the wire (see _realize_pacing_gates) and arrives through ``depends``, and a remote one is
    followed through ``remote_dep``. The remote gate is the only edge here that crosses GPUs on
    its own (the others do so only through the send/recv pairing implied by the schedule), which
    is exactly why it is the one that most needs this check.

    A connection adds two edges: its n-th receive follows its n-th send, and its n-th send follows
    receive n - _FIFO_SLOTS, which frees the slot the send writes into.

    A within-pass check is sufficient because every runtime edge points forward across passes:
    data dependencies compare the same loop iteration, gates carry a per-pass target, and program
    order and FIFO credit both point forward. Cycles can therefore only form inside one pass.

    Iterative, not recursive: a real schedule has hundreds of thousands of ops.
    """
    succ = defaultdict(list)
    nodes = []
    sent, received = defaultdict(list), defaultdict(list)   # (src, dst, channel) -> its ops
    for gpu in gpus.values():
        for tb in gpu.threadblocks:
            prev = None
            for op in tb.ops:
                nodes.append(op)
                if op.op_type not in ('nop', 're'):
                    for peer in op.peer if isinstance(op.peer, tuple) else (op.peer,):
                        if op.is_send:
                            sent[(op.gpu, peer, tb.channel)].append(op)
                        else:
                            received[(peer, op.gpu, tb.channel)].append(op)
                if prev is not None:
                    succ[prev].append(op)          # program order
                for dep in op.depends:
                    succ[dep].append(op)           # data dependency
                if op.net_dep is not None:
                    succ[op.net_dep].append(op)    # pacing gate
                if op.nv_dep is not None:
                    succ[op.nv_dep].append(op)     # NVLink ordering gate
                if op.remote_dep is not None:
                    succ[op.remote_dep[0]].append(op)   # remote pacing gate (cross-GPU)
                prev = op
    for connection, sends in sent.items():
        recvs = received[connection]
        for n, (send, recv) in enumerate(zip(sends, recvs)):
            succ[send].append(recv)
            if n >= _FIFO_SLOTS:
                succ[recvs[n - _FIFO_SLOTS]].append(send)

    WHITE, GREY, BLACK = 0, 1, 2
    colour = {op: WHITE for op in nodes}
    for root in nodes:
        if colour[root] != WHITE:
            continue
        stack = [(root, iter(succ[root]))]
        colour[root] = GREY
        path = [root]
        while stack:
            node, it = stack[-1]
            for nxt in it:
                if colour[nxt] == GREY:
                    cycle = path[path.index(nxt):] + [nxt]
                    raise ValueError(
                        'the schedule would deadlock: cycle over threadblock program order, data '
                        'dependencies, connections, gates and remote gates: ' +
                        ' -> '.join(f'gpu{o.gpu}/tb{o.block_rbid}/step{o.step}({o.op_type})'
                                    for o in cycle))
                if colour[nxt] == WHITE:
                    colour[nxt] = GREY
                    path.append(nxt)
                    stack.append((nxt, iter(succ[nxt])))
                    break
            else:
                colour[node] = BLACK
                stack.pop()
                path.pop()


def ncclize(algorithm, remap_scratch = None, channel_policy=ChannelPolicy.MatchTopology, pretty_print = True, old_format=False, use_scratch=False, merge_contiguous=True, instances=1, scale_remote=1, combine_contig=False, aid_IB_contig=False, prefix="", logging=False, flow_path_keys=None, flow_manifest=None, piece_rate=None, send_epoch_manifest=None, pacing_gates=None, max_channels=32, fanin_chain_min_cnt=None, max_tbs_per_channel=None, max_steps_per_tb=None, nvlink_order_window=0, fanin_all_scratch=False):
    '''
    Generate the XML format used by the NCCL SCCL backend.

    Sends are split into send/recv operations and grouped by the rank executing them. Within each rank operations are
    grouped under <threadblock/> tags, which handle 1) a single peer, 2) a single type of operation, and 3) at most one
    operation per each step of the algorithm. Additional threadblocks are created as necessary to meet these
    constraints.

    Each send operation is mapped from the abstract addresses used by the synthesized algorithm to offsets into three
    named buffers, "input", "output" and "scratch", based on whether the address appears in a particular rank's
    precondition, postcondition or neither. For addresses that would be in both the input and output buffers <copy/>
    tags are created to mark an initial transfer to the output buffer and only the output buffer mapping is kept.

    flow_path_keys, if given, maps (step_idx, addr, src, dst) -> a hashable path key. Addresses sharing an edge within
    a step are only merged into one send op if they share the same path key, so e.g. chunks that traveled via
    different switch paths are kept as separate ops (and thus get distinct mscclflowids). Under channel_policy=
    MatchTopology, these path keys also keep same-edge, different-path flows off of the same channel entirely --
    see _allocate_channels_match_topology()'s docstring for why that's the correct fix for multipath ordering
    (as opposed to reordering ops on a shared channel). None preserves prior behavior (no disambiguation).


    max_channels caps how many channel ids a single edge's path_key partitioning may use under channel_policy=
    MatchTopology (default 32, matching NCCL/MSCCL's MAXCHANNELS hardware limit); see
    _allocate_channels_match_topology().

    max_tbs_per_channel caps the threadblocks one GPU puts on one channel in one direction under
    channel_policy=MatchTopology (MSCCL_MAX_NUM_THREAD_BLOCKS_PER_CHANNEL of the target runtime);
    routes that would overfill a channel move to the next one. None is no cap; a schedule under the
    cap is numbered exactly as without one. See _allocate_channels_match_topology().

    max_steps_per_tb spreads a route over enough channels, while free ids last, that none of its
    threadblocks holds more than that many operations (the chain a threadblock runs in order bounds a
    small collective's time). None keeps one channel per link, as before.

    nvlink_order_window, when positive, holds each GPU's unpaced (NVLink) sends to their planned order: a send
    waits through nvdepid/nvdeps for the one that many places before it; see _order_unpaced_sends(). It needs a
    per-flow piece_rate, which is what tells an NVLink send from a network one. 0 adds nothing.

    algorithm.flow_landings, (step_idx, addr, src, dst) -> the epoch the flow has landed by, and
    algorithm.step_starts, the epoch each step starts in, are the plan's times (teccl_ncclize.build_algorithm sets
    them). With them the reductions of a slot run in planned landing order (_order_reductions_by_landing);
    without them, in the order of their sends' steps.

    piece_rate is the physical transmission rate (GB/s) of ONE piece; an op of cnt pieces emits cnt * piece_rate.
    It may be a scalar (pace every op identically -- the flat, single-level case) or a dict keyed like
    flow_path_keys, (step_idx, addr, src, dst) -> rate, supplying a per-flow rate. The per-flow form exists because
    a hierarchical schedule interleaves flows solved at different levels, each with its own epoch duration and
    capacity model: the level that produced a flow computes its rate, and a flow it chose not to pace is simply
    absent from the map and emits no rate attribute. None disables the attribute entirely.

    piece_rate also GATES the mscclflowid attribute and the flow_manifest, since both describe a network send
    and a rate is the marker for one (see the flow-id assignment below). A caller that supplies no piece_rate at
    all therefore gets no flow ids either -- which is the right answer for the callers that pass neither
    flow_path_keys nor flow_manifest, as nothing downstream of them reads the id.
    '''

    if algorithm.is_pipelined():
        raise ValueError('Pipelining is not supported.')

    if remap_scratch is None:
        if algorithm.instance.extra_memory != None:
            remap_scratch = True
            if logging:
                print('Turning scratch remapping on to honor the memory limit set in the instance.')
        else:
            remap_scratch = False

    # Create GPUs, their address to buffer mappings and possible copies
    gpus = {}
    for rank in algorithm.ranks():
        outputs = {}
        if rank in algorithm.output_map:
            outputs.update({ addr: idx for idx, addr in enumerate(sorted(algorithm.output_map[rank])) })
        inputs = {}
        copies = []
        if rank in algorithm.input_map:
            for idx, addr in enumerate(sorted(algorithm.input_map[rank])):
                if addr in outputs:
                    copies.append(_Copy(idx, outputs[addr]))
                else:
                    inputs[addr] = idx
        gpus[rank] = _Gpu(copies, inputs, outputs, len(inputs) + len(copies), len(outputs))

    # Create scratch buffer mappings if necessary
    def allocate_scratch(gpu, addr):
        if not (addr in gpu.inputs or addr in gpu.outputs or addr in gpu.scratch):
            offset = len(gpu.scratch)
            gpu.scratch[addr] = offset

    if aid_IB_contig:
        # first add scratch for relay sends only
        for step in algorithm.steps:
        # for s, cnt1 in sorted(list(enumerate(longest_relay)), key=lambda x:x[1], reverse=True):
            # step = algorithm.steps[s]
            if len(step.sends[0]) == 5:
                for addr, src, dst, _, _ in step.sends:
                    if _is_relay_link(algorithm.topology,src,dst):
                        allocate_scratch(gpus[src], addr)
                        allocate_scratch(gpus[dst], addr)
            elif len(step.sends[0]) == 6:
                for addr, src, dst, _, _, _ in step.sends:
                    if _is_relay_link(algorithm.topology,src,dst):
                        allocate_scratch(gpus[src], addr)
                        allocate_scratch(gpus[dst], addr)
            else:
                for addr, src, dst in step.sends:
                    if _is_relay_link(algorithm.topology,src,dst):
                        allocate_scratch(gpus[src], addr)
                        allocate_scratch(gpus[dst], addr)

    # next add for remaining steps
    for step in algorithm.steps:
        if len(step.sends[0]) == 5:
            for addr, src, dst, _, _ in step.sends:
                allocate_scratch(gpus[src], addr)
                allocate_scratch(gpus[dst], addr)
        elif len(step.sends[0]) == 6:
            for addr, src, dst, _, _, _ in step.sends:
                allocate_scratch(gpus[src], addr)
                allocate_scratch(gpus[dst], addr)
        else:
            for addr, src, dst in step.sends:
                allocate_scratch(gpus[src], addr)
                allocate_scratch(gpus[dst], addr)

    # Analyze liveness of indices in buffers and remap scratch into input/output as possible
    if remap_scratch:
        liveness = _analyze_liveness(gpus, algorithm)
        _remap_scratch_into_input_output(liveness, gpus, logging)


    def get_buffer_and_offset(gpu, addr):
        # Map an address to one of the named buffers
        if addr in gpu.inputs:
            return 'i', gpu.inputs[addr]
        elif addr in gpu.outputs:
            return 'o', gpu.outputs[addr]
        elif addr in gpu.scratch:
            return 's', gpu.scratch[addr]
        else:
            raise RuntimeError('Address is not mapped to a buffer')

    def make_intervals(src, dst, addrs_set):
        if len(addrs_set) == 0:
            return

        buffs_and_offs = []
        for addr in addrs_set:
            srcbuff, srcoff = get_buffer_and_offset(gpus[src], addr)
            dstbuff, dstoff = get_buffer_and_offset(gpus[dst], addr)
            buffs_and_offs.append((srcbuff, srcoff, dstbuff, dstoff))

        if merge_contiguous:
            # Sort sends by both buffers and offsets and merge sends into larger intervals when both the source and
            # destination are contiguous.
            buffs_and_offs.sort()
            start = prev = buffs_and_offs[0]

            def make_interval(a,b):
                cnt = b[1] - a[1] + 1
                assert cnt == b[3] - a[3] + 1, 'Source and destination count mismatch'
                return (a[0], a[1], a[2], a[3], cnt)

            for x in buffs_and_offs[1:]:
                if x[0] == prev[0] and x[1] == prev[1] + 1 and x[2] == prev[2] and x[3] == prev[3] + 1:
                    # Merge into previous interval if buffers match and the new offsets are at the end of the interval
                    prev = x
                else:
                    # Yield the previous interval and start a new one
                    yield make_interval(start, prev)
                    start = prev = x
            # Yield the last interval
            yield make_interval(start, prev)
        else:
            # Just yield size 1 intervals if merging is disabled
            for srcbuff, srcoff, dstbuff, dstoff in buffs_and_offs:
                yield (srcbuff, srcoff, dstbuff, dstoff, 1)

    def make_multicast_intervals(src, dsts, addrs_set):
        """make_intervals for one send to several receivers: a run is merged only while it is
        contiguous at the source AND at every receiver. Yields (srcbuf, srcoff, ((dstbuf, dstoff)
        per receiver, in `dsts` order), cnt)."""
        rows = sorted((get_buffer_and_offset(gpus[src], addr),
                       tuple(get_buffer_and_offset(gpus[d], addr) for d in dsts))
                      for addr in addrs_set)
        if not merge_contiguous:
            for (sb, so), dl in rows:
                yield sb, so, dl, 1
            return
        start = prev = rows[0]
        def follows(x, p):
            return (x[0][0] == p[0][0] and x[0][1] == p[0][1] + 1 and
                    all(xb == pb and xo == po + 1 for (xb, xo), (pb, po) in zip(x[1], p[1])))
        for x in rows[1:]:
            if follows(x, prev):
                prev = x
            else:
                yield start[0][0], start[0][1], start[1], prev[0][1] - start[0][1] + 1
                start = prev = x
        yield start[0][0], start[0][1], start[1], prev[0][1] - start[0][1] + 1

    def make_merge_intervals(srcs, dst, addrs_set):
        """make_multicast_intervals reversed, for an in-switch reduction: a run is merged only while
        it is contiguous at the receiver AND at every contributor. Yields (((src_buf, src_off) per
        contributor, in `srcs` order), dst_buf, dst_off, cnt)."""
        rows = sorted((get_buffer_and_offset(gpus[dst], addr),
                       tuple(get_buffer_and_offset(gpus[s], addr) for s in srcs))
                      for addr in addrs_set)
        if not merge_contiguous:
            for (db, do), sl in rows:
                yield sl, db, do, 1
            return
        start = prev = rows[0]
        def follows(x, p):
            return (x[0][0] == p[0][0] and x[0][1] == p[0][1] + 1 and
                    all(xb == pb and xo == po + 1 for (xb, xo), (pb, po) in zip(x[1], p[1])))
        for x in rows[1:]:
            if follows(x, prev):
                prev = x
            else:
                yield start[1], start[0][0], start[0][1], prev[0][1] - start[0][1] + 1
                start = prev = x
        yield start[1], start[0][0], start[0][1], prev[0][1] - start[0][1] + 1

    # Turn all steps of the algorithm into operations
    op_sets = []
    # (src, dst, path_key) route -> its flow id. A flow id is a bijection with a
    # physical route, so every send/recv on that route (across all epochs and
    # chunks) shares one id (see the flow_id assignment below). Only PACED routes
    # are entered here; see the assignment for why.
    route_flow_ids = {}
    # (src, dst, path_key) route -> whether its ops carry a rate. A route must be
    # uniformly paced or uniformly unpaced for the flow-id restriction below to be
    # well defined; this records the first answer so the rest can be checked.
    route_paced = {}
    # Track the latest op that wrote to each buffer index
    writers = defaultdict(list)
    # Track all the reads since the last write to each buffer index
    readers = defaultdict(list)
    # A COMBINING collective (a reduction: several chunks share one address) receives with
    # receive-reduce-copy: the arriving partial is added into the buffer holding the receiver's
    # own partial. The schedules TE-CCL emits (teccl/reduction.py) are reductions at GPUs, so a
    # node often receives several partials of one shard in the same step, one per peer, hence in
    # different threadblocks: two rrc ops on one buffer index with no order between them would
    # race on a read-modify-write, and ordering the rrc ops themselves would hold the second
    # SENDER until the first reduction finished, once its connection FIFO fills. So only the
    # first partial of a step is received with rrc, and every further one is lowered one of two
    # ways (teccl/reduction_design.md, section 8.2.2):
    #   scratch  a plain recv into a fresh scratch slot, followed (in the same threadblock) by a
    #            local `re` that adds the slot into the accumulator. The receives all run
    #            concurrently; only the local reductions are ordered, each `re` after the
    #            previous reduction of that step.
    #   chain    an rrc straight into the accumulator, ordered after the previous reduction of
    #            that step. No scratch and no `re`. The sender is not held for long: its bytes
    #            fill the connection buffer while the previous rrc runs.
    # On the testbed (V100, msccl executor a84c69f6, 2026-11-28) the separate `re` costs 10-17%
    # of a ReduceScatter at every size, and the chain is faster from 256 KB up (within 0.9% of
    # AllGather at 64 MB) but ~4 us slower at 16 KB, where waiting for the first reduction
    # dominates. `fanin_chain_min_cnt` picks: a further partial of cnt >= it chains, else (and
    # always when it is None) it goes through scratch. teccl_ncclize.fanin_chain_min_cnt turns
    # a byte threshold into this count.
    #
    # A slot a reduction lands in normally already holds the receiver's own partial (its input,
    # or the output slot a <copy> seeded from it). A RELAY does not: a GPU that contributes
    # nothing to the shard -- a passive GPU under partial participation -- receives into an
    # empty scratch slot. Its FIRST reception there is a plain recv (the partial is copied in);
    # an rrc would add the arrival to uninitialised memory. Later receptions reduce into it as
    # usual. `initialized` holds the slots that have a value: inputs, copy-seeded outputs, and
    # every slot a reception has written so far.
    #
    # Both lowerings run the reductions of a slot in the order this loop meets them, by the step
    # their send starts in. When the planned landings are known, _order_reductions_by_landing
    # re-orders them below; `reductions`, `history` and `empty_cells` are what it needs.
    reducing = getattr(algorithm.collective, 'is_combining', False)
    landings = getattr(algorithm, 'flow_landings', None)
    reductions, history, empty_cells = {}, defaultdict(list), set()
    initialized = set()
    if reducing:
        for rank, gpu in gpus.items():
            initialized.update((rank, 'i', off) for off in gpu.inputs.values())
            initialized.update((rank, 'o', c.output_offset) for c in gpu.copies)
    for step_idx, step in enumerate(algorithm.steps):
        new_writers = defaultdict(list)
        new_readers = defaultdict(list)
        # (gpu, buf, off) -> the reductions (rrc / re) of THIS step writing it, for the fan-in above
        step_reductions = defaultdict(list)

        # Group sent addresses by edge
        grouped_sends = defaultdict(set)
        # (src, dst, path_key) -> per-piece rate, when piece_rate is a per-flow map.
        group_rate = {}
        if len(step.sends[0]) == 5:
            for addr, src, dst, t, l in step.sends:
                if combine_contig:
                    grouped_sends[(src,dst)].add(addr)
                else:
                    grouped_sends[(src,dst,t,l)].add(addr)
        elif len(step.sends[0]) == 6:
            for addr, src, dst, t, l, redop in step.sends:
                if combine_contig:
                    grouped_sends[(src,dst)].add(addr)
                else:
                    grouped_sends[(src,dst,t,l,redop)].add(addr)
        else:
            for addr, src, dst in step.sends:
                path_key = flow_path_keys.get((step_idx, addr, src, dst)) if flow_path_keys else None
                # A multicast route (a routes.Tree) is ONE transmission: its branches, which taccl
                # sees as one send per receiver, group under the tree's whole receiver tuple.
                if isinstance(path_key, Tree):
                    grouped_sends[(src, path_key.receivers, path_key)].add(addr)
                elif isinstance(path_key, ReduceTree):
                    # An in-switch reduction is ONE reception: its legs, which taccl sees as one
                    # send per contributor, group under the tree's whole contributor tuple.
                    grouped_sends[(path_key.contributors, dst, path_key)].add(addr)
                else:
                    grouped_sends[(src, dst, path_key)].add(addr)
            if isinstance(piece_rate, dict):
                # A merged op emits ONE rate for all cnt of its pieces, so every piece
                # merged into it must have been paced identically. Assert that rather
                # than picking one: a level that paces its flows non-uniformly would
                # otherwise have its schedule silently misrepresented here.
                for (src, dst, path_key), addrs in grouped_sends.items():
                    vals = {piece_rate.get((step_idx, addr, s_, r)) for addr in addrs
                            for s_ in (src if isinstance(src, tuple) else (src,))
                            for r in (dst if isinstance(dst, tuple) else (dst,))}
                    assert len(vals) == 1, (
                        f"pieces merged into one op ({src}->{dst} at step {step_idx}, "
                        f"path {path_key}) carry different rates {sorted(vals, key=str)}; "
                        f"a merged op can only emit a single rate")
                    group_rate[(src, dst, path_key)] = vals.pop()
        # ((src, dst, path_key), receiving slot) -> planned landing of the chunk it receives
        slot_landing = {}
        if landings is not None and len(step.sends[0]) == 3:
            for route, addrs in grouped_sends.items():
                for addr in addrs:
                    for s_ in route[0] if isinstance(route[0], tuple) else (route[0],):
                        for r in route[1] if isinstance(route[1], tuple) else (route[1],):
                            slot_landing[route, (r, *get_buffer_and_offset(gpus[r], addr))] = \
                                landings[(step_idx, addr, s_, r)]

        # Combine sends into intervals and create multiple instances if necessary
        sends = []
        if combine_contig or len(step.sends[0])<5:
            for key, addrs in grouped_sends.items():
                src, dst = key[0], key[1]
                path_key = key[2] if len(key) > 2 else None
                if isinstance(src, tuple):
                    # in-switch reduction: ('merge', contributors, ((src_buf, src_off) per
                    # contributor), receiver, dst_buf, dst_off, cnt, path_key)
                    if instances > 1:
                        raise NotImplementedError('in-switch reductions with instances > 1')
                    for srcs, dst_buf, dst_off, cnt in make_merge_intervals(src, dst, addrs):
                        sends.append(('merge', src, srcs, dst, dst_buf, dst_off, cnt, path_key))
                    continue
                if isinstance(dst, tuple):
                    # multicast: (src, receivers, src_buf, src_off, ((dst_buf, dst_off) per
                    # receiver), cnt, path_key) -- the 7-tuple shape marks it below
                    for src_buf, src_off, dsts, cnt in make_multicast_intervals(src, dst, addrs):
                        for i in range(instances):
                            sends.append((src, dst, src_buf, src_off * instances + i * cnt,
                                          tuple((b, o * instances + i * cnt) for b, o in dsts),
                                          cnt, path_key))
                    continue
                for src_buf, src_off, dst_buf, dst_off, cnt in make_intervals(src, dst, addrs):
                    for i in range(instances):
                        new_src_off = src_off * instances + i * cnt
                        new_dst_off = dst_off * instances + i * cnt
                        send = (src, dst, src_buf, new_src_off, dst_buf, new_dst_off, cnt, path_key)
                        sends.append(send)
        elif len(step.sends[0])==6:
            for (src,dst,t,l,redop) in sorted(grouped_sends, key=lambda x: x[2]):
                addrs = grouped_sends[(src,dst,t,l,redop)]
                for src_buf, src_off, dst_buf, dst_off, cnt in make_intervals(src, dst, addrs):
                    for i in range(instances):
                        new_src_off = src_off * instances + i * cnt
                        new_dst_off = dst_off * instances + i * cnt
                        send = (src, dst, src_buf, new_src_off, dst_buf, new_dst_off, cnt, redop, None)
                        sends.append(send)
        else:
            for (src, dst,t,l) in sorted(grouped_sends, key=lambda x: x[2]):
                addrs = grouped_sends[(src,dst,t,l)]
                for src_buf, src_off, dst_buf, dst_off, cnt in make_intervals(src, dst, addrs):
                    for i in range(instances):
                        new_src_off = src_off * instances + i * cnt
                        new_dst_off = dst_off * instances + i * cnt
                        send = (src, dst, src_buf, new_src_off, dst_buf, new_dst_off, cnt, None)
                        sends.append(send)
        # Perform dependency tracking and create _Op instances
        global is_reduce
        queue = list(reversed(sends))
        while queue:
            send = queue.pop()
            if reducing and send[0] != 'merge' and len(send) in (8, 9):
                # A relay's interval can mix slots a partial already reached (earlier in this step
                # or before) with empty ones; the first need an rrc, the second a plain recv, so
                # split it into runs of one kind. Only a relay has empty slots, so a schedule
                # without relays keeps its intervals as they were.
                pieces = _split_at_initialized(send, initialized)
                if len(pieces) > 1:
                    queue.extend(reversed(pieces))
                    continue
            redop = None
            if send[0] == 'merge':
                # IN-SWITCH REDUCTION: one send op per contributor (each streams its own partial),
                # ONE recv op at the receiver for the merged stream, whose peer is the contributor
                # tuple. The recv goes through the same-step fan-in below as one reception.
                _tag, src, srcs, dst, dst_buf, dst_off, cnt, path_key = send
                assert reducing, 'an in-switch reduction in a non-combining collective'
                send_ops, read_keys = [], []
                for contributor, (s_buf, s_off) in zip(src, srcs):
                    keys = [(contributor, s_buf, s_off + i) for i in range(cnt)]
                    deps = list(dict.fromkeys(d for k in keys for d in writers[k]))
                    send_ops.append(_Op(contributor, dst, step_idx, True, 's', s_buf, s_off,
                                        dst_buf, dst_off, cnt, deps))
                    read_keys.extend(keys)
                targets = [(dst, (dst_buf, dst_off))]
                recv_peer = src
                src_buf, src_off = None, None
            elif len(send) == 7:
                # MULTICAST: one send op to every receiver of the tree, one recv op on each. The
                # send's dst fields are informational (each recv carries its own), so they are
                # kept only when every receiver agrees.
                src, dst, src_buf, src_off, dsts, cnt, path_key = send
                dst_buf, dst_off = dsts[0] if len(set(dsts)) == 1 else (None, None)
                targets = list(zip(dst, dsts))
            else:
                if len(send) == 8:
                    src, dst, src_buf, src_off, dst_buf, dst_off, cnt, path_key = send
                else:
                    src, dst, src_buf, src_off, dst_buf, dst_off, cnt, redop, path_key = send
                targets = [(dst, (dst_buf, dst_off))]
            if send[0] != 'merge':
                read_keys = [(src,src_buf,src_off+i) for i in range(cnt)]
                # A send must wait for the previous recv (if any) to finish. Deduplicated IN ORDER
                # (dict.fromkeys, not set): ops hash by identity, so a set's order -- and with it
                # which dependency becomes depid and which a nop -- would follow memory addresses
                # and make the XML differ from run to run.
                send_depends = list(dict.fromkeys(d for k in read_keys for d in writers[k]))
                send_ops = [_Op(src, dst, step_idx, True, 's', src_buf, src_off, dst_buf, dst_off,
                                cnt, send_depends)]
                recv_peer = src
            recv_ops = []
            local_ops = []
            writes = []
            for receiver, (r_buf, r_off) in targets:
                write_keys = [(receiver, r_buf, r_off+i) for i in range(cnt)]
                # A receive must wait for both the previous recv and any previous sends to finish
                recv_depends = list(dict.fromkeys(d for deps in (readers, writers) for k in write_keys for d in deps[k]))
                if redop is None and reducing:
                    prior = list(dict.fromkeys(d for k in write_keys for d in step_reductions[k]))
                    empty = [k not in initialized for k in write_keys]
                    if any(empty) and not all(empty):
                        raise NotImplementedError(
                            f'a reception at gpu {receiver} (step {step_idx}) spans slots that '
                            f'hold a partial and slots that do not; it would have to be split')
                    initialized.update(write_keys)
                    if not prior and all(empty):
                        # A relay's first partial of this slot: copy it in (see `initialized`).
                        recv_op = _Op(receiver, recv_peer, step_idx, False, 'r', src_buf, src_off,
                                      r_buf, r_off, cnt, recv_depends)
                        writer = recv_op
                    elif not prior:
                        # The executor's rrc is dst = src + arrival with src a LOCAL buffer, so it
                        # names its own accumulator: dst += arrival. (A plain recv's src fields are
                        # the sender's and mean nothing; here they would overwrite the running sum.)
                        recv_op = _Op(receiver, recv_peer, step_idx, False, 'rrc', r_buf, r_off, r_buf, r_off, cnt, recv_depends)
                        writer = recv_op
                    elif fanin_all_scratch or (
                            fanin_chain_min_cnt is not None and cnt >= fanin_chain_min_cnt):
                        # Chained: dst = dst + arrival, after the previous reduction of the slot.
                        recv_op = _Op(receiver, recv_peer, step_idx, False, 'rrc', r_buf, r_off, r_buf, r_off, cnt,
                                      list(dict.fromkeys(recv_depends + prior)))
                        writer = recv_op
                    else:
                        if instances > 1:
                            raise NotImplementedError('fan-in reductions with instances > 1')
                        gpu = gpus[receiver]
                        s_off = gpu.scratch_size()
                        for i in range(cnt):
                            gpu.scratch[('fanin', step_idx, recv_peer, r_buf, r_off + i)] = s_off + i
                        # The slot is fresh, so the recv waits for nothing; the send names where
                        # its bytes land, as every send does (every contributor's, for a merge).
                        recv_op = _Op(receiver, recv_peer, step_idx, False, 'r', src_buf, src_off, 's', s_off, cnt, [])
                        for send_op in send_ops:
                            send_op.dst_buffer, send_op.dst_offset = 's', s_off
                        writer = _Op(receiver, recv_peer, step_idx, False, 're', 's', s_off, r_buf, r_off, cnt,
                                     list(dict.fromkeys([recv_op] + recv_depends + prior)))
                        local_ops.append(writer)
                    for k in write_keys:
                        step_reductions[k].append(writer)
                        if not history[k] or history[k][-1][1]:
                            history[k].append(([], []))
                        history[k][-1][0].append(writer)
                    if writer.op_type == 'r':
                        empty_cells.update(write_keys)
                    reductions[writer] = _Reduction(recv_op, write_keys, (src_buf, src_off), send_ops)
                    recv_ops.append(recv_op)
                    writes.append((write_keys, writer))
                    continue
                elif redop is None:
                    recv_op = _Op(receiver, src, step_idx, False, 'r', src_buf, src_off, r_buf, r_off, cnt, recv_depends)
                else:
                    assert redop == 'rrc'
                    is_reduce = True
                    recv_op = _Op(receiver, src, step_idx, False, redop, src_buf, src_off, r_buf, r_off, cnt, recv_depends)
                recv_ops.append(recv_op)
                writes.append((write_keys, recv_op))

            # Per-piece transmission rate. A scalar piece_rate paces every op the same
            # (the flat single-level case); a dict is a per-flow rate supplied by the
            # level of the solve that produced each flow, and a flow absent from it is
            # deliberately unpaced.
            rate = (group_rate.get((src, dst, path_key)) if isinstance(piece_rate, dict)
                    else piece_rate)
            # Carry the path key through to channel assignment (see
            # _allocate_channels_match_topology()'s docstring): None for every caller
            # except teccl_ncclize.py's flow_path_keys on a switch-relayed hop.
            for op in (*send_ops, *recv_ops):
                op.path_key = path_key
                op.piece_rate = rate
            if slot_landing:
                for (receiver, (r_buf, r_off)), recv_op in zip(targets, recv_ops):
                    recv_op.landing = max(
                        slot_landing[(src, dst, path_key), (receiver, r_buf, (r_off + i) // instances)]
                        for i in range(cnt))
                for op in send_ops:
                    op.landing = max(recv_op.landing for recv_op in recv_ops)
            # A local reduction rides its receive's threadblock (same peer, same route, hence the
            # same channel), unpaced: it moves no bytes on a link.
            for op in local_ops:
                op.path_key = path_key

            # send_op.step and recv_op.step are DELIBERATELY EQUAL (both step_idx). Threadblocks
            # are one per (gpu, direction, peer, channel) and their ops are sorted by .step, so
            # equal steps make the two ends of a connection order their operations identically:
            # ops_by_channel receives [send_op, recv_op(s)] together per op_set, so the sender's and
            # the receivers' threadblocks see the same op_sets in the same sequence, and a stable
            # sort on equal keys preserves it -- ties included. That is the invariant the runtime
            # requires of a (peer, channel) FIFO.
            #
            # The recv's .step used to be advanced to its true completion epoch, to stop a
            # switch-relayed recv from stalling an unrelated send packed into the same
            # threadblock. Threadblocks are no longer packed (see below), so there is no unrelated
            # send to stall, and advancing it would only reintroduce the ordering mismatch.

            # The flow id is a bijection with the physical ROUTE: (src, dst, path_key) for a
            # unicast (src -> switches -> dst), (src, Tree) for a multicast (the switch path to
            # every receiver). Every send/recv on that route, in any epoch and for any chunk,
            # shares one id, and a multicast's send and all of its recvs share the tree's. This
            # gives the switch forwarding table exactly one entry per route. A tree and a unicast
            # along one of its branches are different routes, with different ids: a switch
            # forwards on the id alone, and the tree's branching switch replicates where the
            # unicast's does not. Per-op epoch ordering is recovered from send_epoch_manifest
            # (populated at XML emission), not from the flow id, because one id spans epochs.
            #
            # Flow ids are emitted ONLY for PACED (rate-bearing) ops, for the same
            # reason the rate is: both are properties of a NETWORK send. A flow id
            # exists to let a programmable inter-node switch forward by route, and
            # a rate exists to hold that send to the epoch grid the level solved
            # on. An intra-cell hop has neither -- it crosses an NVSwitch that
            # forwards on its own and it was scheduled for ORDER, not for pacing
            # (see teccl.sends.rate and flat_schedule._segment) -- so
            # tagging it would put a phantom entry in the forwarding table for a
            # switch that is never programmed from it.
            #
            # Both invariants survive the restriction:
            #  * flow id <-> route stays a bijection, now over the paced routes
            #    only: route_flow_ids is still keyed by route and still hands out
            #    one dense id per distinct route.
            #  * distinct routes still land on distinct channels: channel allocation
            #    partitions by the same route key (see _allocate_channels_match_topology),
            #    and path_key is set on every op regardless of pacing.
            # What the restriction does require is that a route not be paced in
            # one epoch and unpaced in another -- that would tag only part of the
            # route's traffic and leave the switch with packets it has an entry
            # for but cannot match. Nothing structurally forbids it, so assert it.
            # An in-switch reduction's route is (receiver, ReduceTree), its legs' sends and the
            # merged recv all carry its one id (teccl/reduction_design.md 8.3).
            if isinstance(path_key, ReduceTree):
                route = (dst, path_key)
            else:
                route = (src, path_key) if isinstance(dst, tuple) else (src, dst, path_key)
            paced = rate is not None
            prev_paced = route_paced.setdefault(route, paced)
            assert prev_paced == paced, (
                f"route {src}->{dst} (path {path_key}) is paced in some epochs and "
                f"unpaced in others; a route must be uniformly paced, since its "
                f"flow id is emitted for the whole route or not at all")

            if paced:
                # Ids start at 1, in first-use order of the routes.
                flow_id = route_flow_ids.setdefault(route, len(route_flow_ids) + 1)
                for op in (*send_ops, *recv_ops):
                    op.mscclflowid = flow_id

                if flow_manifest is not None:
                    flow_manifest.append({
                        'flow_id': flow_id,
                        'step': step_idx,
                        'src': None if isinstance(src, tuple) else src,
                        'srcs': list(src) if isinstance(src, tuple) else [src],
                        'dst': None if isinstance(dst, tuple) else dst,
                        'dsts': list(dst) if isinstance(dst, tuple) else [dst],
                        'path_key': path_key,
                    })

            # Record the send and its receive(s) as a set of operations that must happen on the
            # same channel; a local reduction follows its receive there.
            op_sets.append([*send_ops, *recv_ops, *local_ops])

            # Mark writers and readers to be added for the next step
            for write_keys, recv_op in writes:
                for k in write_keys:
                    new_writers[k].append(recv_op)
            for send_op in send_ops:
                for k in read_keys:
                    if k[0] == send_op.gpu:
                        new_readers[k].append(send_op)
                        if reducing:
                            if not history[k]:
                                history[k].append(([], []))
                            history[k][-1][1].append(send_op)
        # Writes cut the dependency to both previous writes and reads
        for key, deps in new_writers.items():
            if key in new_readers:
                gpu, buf, off = key
                if "phasewise" in prefix:
                    print("key", key)
                    print("readers", new_readers[key])
                    print("writers", new_writers[key])
                    dep_send_op = new_readers[key][0]
                    old_recv_op = new_writers[key][0]
                    assert old_recv_op.op_type == 'rrc'
                    deplist = old_recv_op.depends
                    deplist.append(dep_send_op)
                    new_recv_op = _Op(old_recv_op.gpu, old_recv_op.peer, old_recv_op.step, False, old_recv_op.op_type, old_recv_op.src_buffer, old_recv_op.src_offset, old_recv_op.dst_buffer, old_recv_op.dst_offset, old_recv_op.cnt, deplist)
                    new_recv_op.mscclflowid = old_recv_op.mscclflowid
                    for i, op_set in enumerate(op_sets):
                        if op_set[1] == old_recv_op:
                            op_sets[i][1] = new_recv_op
                    new_writers[key][0] = new_recv_op
                    print(f'Encountered receive and send on the same buffer index on step {step_idx + 1} (gpu={gpu}, buf={buf}, off={off})')
                    # print('but added deps')
                else:
                    raise RuntimeError(f'Encountered receive and send on the same buffer index on step {step_idx + 1} (gpu={gpu}, buf={buf}, off={off})\nAre you running a phasewise algo? Add prefix="_phasewise"')
            writers[key] = deps
            readers[key] = []
        # Reads get added to any previous reads
        for key, deps in new_readers.items():
            readers[key].extend(deps)

    # Fixup everything to match the instanced sends when multiple instances are generated
    if instances > 1:
        for gpu in gpus.values():
            # Create instances copies of the copies.
            new_copies = []
            for copy in gpu.copies:
                for i in range(instances):
                    new_copy = _Copy(copy.input_offset * instances + i, copy.output_offset * instances + i)
                    new_copies.append(new_copy)
            gpu.copies = new_copies

            # Multiply the other metadata with instances
            def expand_mappings(mappings):
                return { addr * instances + i: idx * instances + i for addr, idx in mappings.items() for i in range(instances) }
            gpu.inputs = expand_mappings(gpu.inputs)
            gpu.outputs = expand_mappings(gpu.outputs)
            gpu.input_chunks *= instances
            gpu.output_chunks *= instances
            gpu.scratch = expand_mappings(gpu.scratch)

    # Allocate channels and group operations by channel
    if channel_policy == ChannelPolicy.One:
        ops_by_channel = {0: [op for op_set in op_sets for op in op_set]}
    elif channel_policy == ChannelPolicy.MaxConcurrency:
        ops_by_channel = _allocate_channels_max_concurrency(op_sets, logging)
    elif channel_policy == ChannelPolicy.MatchTopology:
        ops_by_channel = _allocate_channels_match_topology(op_sets, algorithm.topology, instances, scale_remote, logging, max_channels,
                                                            max_tbs_per_channel, max_steps_per_tb)
    else:
        assert False, 'Unhandled channel policy'

    if flow_path_keys:
        # Sanity check: ops that were kept separate because they take distinct
        # physical paths (distinct path_keys, e.g. different switch routes) are
        # only guaranteed to land in separate threadblocks if they also land on
        # distinct channels here -- threadblocks are grouped by (gpu, is_send,
        # peer, channel) below, so two same-step ops sharing a channel get merged
        # into one threadblock regardless of taking different paths. This can
        # happen if channel_policy doesn't separate same-step/same-edge ops (e.g.
        # ChannelPolicy.One).
        #
        # Grouped by path_key rather than by mscclflowid: the flow id is now
        # emitted only for paced ops (see its assignment above), but an UNPACED op
        # is separated by its path_key just the same and needs the same guarantee,
        # so keying on the flow id would silently stop checking intra-cell hops.
        # path_key is what the allocator actually partitions on, so this also
        # states the guard in the terms of the thing it is guarding.
        #
        # Under channel_policy=MatchTopology this should now be structurally
        # unreachable: _allocate_channels_match_topology() partitions every edge by
        # op.path_key first, so ops with different path_keys always land in disjoint
        # channel sub-ranges. If this warning ever fires under MatchTopology, that's a
        # bug in that partitioning (e.g. a path_key not making it onto the op), not an
        # inherent limitation -- kept here as a cheap regression guard, and because
        # it's still a real limitation for other channel policies (e.g. One).
        path_chans = defaultdict(set)
        for chan, chan_ops in ops_by_channel.items():
            for op in chan_ops:
                path_chans[(op.gpu, op.is_send, op.peer, op.step)].add((op.path_key, chan))
        for (gpu, is_send, peer, step), path_chan_pairs in path_chans.items():
            path_keys = {p for p, _ in path_chan_pairs}
            chans = {c for _, c in path_chan_pairs}
            if len(chans) < len(path_keys):
                print(f'Warning: switch paths {sorted(path_keys, key=str)} on gpu={gpu} '
                      f'is_send={is_send} peer={peer} step={step} only got {len(chans)} distinct '
                      f'channel(s) under channel_policy={channel_policy} -- they will be forced '
                      f'into the same threadblock, losing the intended parallelism between '
                      f'switch paths.')

    # Group by which operations need to be in the same threadblock, then give each group its OWN
    # threadblock: one per (gpu, direction, peer, channel).
    #
    # That quadruple is exactly an MSCCL connection -- a connection is scoped to (channelId, peer)
    # and each one is an independent FIFO with its own step counter (mscclSetupConnections in
    # msccl_setup.cc) -- so a threadblock now serializes precisely the set of operations that the
    # runtime already serializes, and nothing else.
    #
    # Threadblocks used to be PACKED: several groups shared one threadblock whenever their peers
    # and steps did not collide, minimizing threadblock count. That packing is what made
    # flow_completion_steps necessary, because it put unrelated operations -- a send to one peer
    # and a switch-relayed recv from another -- into one step-ordered list, where the recv could
    # stall the send behind it. Correcting the recv's .step to its true completion epoch fixed that
    # stall, but at the cost of ordering recvs by ARRIVAL while sends stayed ordered by DEPARTURE,
    # which breaks the invariant the runtime actually requires: for one (peer, channel) the two
    # ends must agree on order, or the FIFO pairs a send with the wrong recv. That is silent data
    # corruption, not a stall. Measured before this change: 3 of the 32 example schedules emitted
    # a mismatched pairing, one of them on every single (peer, channel) group it had.
    #
    # Splitting removes the cause instead of compensating for it: with no mixed threadblock there
    # is no unrelated operation to stall, so no completion correction is needed, and send and recv
    # keep the same .step and therefore the same order (see the sort below). The cost is more
    # threadblocks -- measured +64% on the hetero allgather, 107 -> 176, max 20 per GPU -- with an
    # unchanged step count, since the operations themselves are the same ones.
    tb_groups = defaultdict(list)
    for chan, chan_ops in ops_by_channel.items():
        for op in chan_ops:
            tb_groups[(op.gpu, op.is_send, op.peer, chan)].append(op)

    tbs_by_gpu_chan = defaultdict(lambda: defaultdict(list))
    for (rank, is_send, peer, chan), grp in tb_groups.items():
        tb = _Threadblock(chan)
        if is_send:
            tb.send = peer
        else:
            tb.recv = peer
        tb.steps.extend(grp)
        tbs_by_gpu_chan[rank][chan].append(tb)

    # Sort threadblocks in each GPU by peers and then the channel
    # This is important as in NCCL threadblocks using the same NVLink concurrently should be close together
    for rank, gpu in gpus.items():
        gpu.threadblocks = sorted([tb for tbs in tbs_by_gpu_chan[rank].values() for tb in tbs],
            key=lambda tb: (_peer_order(tb.send), _peer_order(tb.recv), tb.channel))
        for i, tb in enumerate(gpu.threadblocks):
            tb.rbid = i

    # Do some additional postprocessing of operations:
    # - Expand operations with extra dependencies with no-ops
    # - Mark the index of each operation taking any extra no-ops into account
    # - Record the threadblock rbids for each operation
    all_ops = []
    # assign rbid
    for rank, gpu in gpus.items():
        for tb in gpu.threadblocks:
            tb.steps.sort(key=lambda op: op.step)
            for op in tb.steps:
                op.block_rbid = tb.rbid

    if flow_path_keys and channel_policy == ChannelPolicy.MatchTopology:
        _assert_one_route_per_threadblock(gpus)
        _assert_multicast_pairing(gpus)
        _assert_merge_pairing(gpus)

    _widen_rates_for_tb_serialization(gpus)

    # Before the pacing gates: it rewrites the data dependencies, and they add to them.
    reordered = bool(reductions) and (fanin_all_scratch or landings is not None)
    if reordered and fanin_all_scratch:
        if instances > 1:
            raise NotImplementedError('fanin_all_scratch with instances > 1')
        _reduce_through_scratch(gpus, reductions, history,
                                algorithm.step_starts if landings is not None else None)
    elif reordered:
        _order_reductions_by_landing(gpus, reductions, history, empty_cells, algorithm.step_starts)

    # Realize the caller's pacing gates (finish/arrival-before-start edges): a send-sourced gate
    # onto op.net_dep (emitted as netdepid/netdeps, enforced by the proxy against the NIC), a
    # recv-sourced one onto op.depends (emitted as depid/deps, discharged by the kernel when the
    # proxy marks the recv slot filled). Must run HERE, between rbid assignment and the loop
    # below: it needs block_rbid, which is assigned above; a net_dep must skip nop expansion
    # (it is not a data dependency and costs no XML step); and a recv gate's extra depends entry
    # must go THROUGH that expansion, and through the has_dependence marking after it, exactly
    # like any other data dependency.
    if pacing_gates:
        _realize_pacing_gates(gpus, pacing_gates)

    if nvlink_order_window:
        if nvlink_order_window < 0:
            raise ValueError(f'nvlink_order_window {nvlink_order_window} is negative')
        if not isinstance(piece_rate, dict):
            raise ValueError('nvlink_order_window needs a schedule with per-flow rates: a send '
                             'without a rate is what marks an NVLink hop, and this schedule paces '
                             'every send alike')
        gates = _order_unpaced_sends(gpus, nvlink_order_window)
        print(f'[ncclize] NVLink order: {gates} sends wait for the send {nvlink_order_window} '
              f'places before them in the GPU\'s planned order')

    for rank, gpu in gpus.items():
        for tb in gpu.threadblocks:
            tb.steps.sort(key=lambda op: op.step)
            for op in tb.steps:
                # Expand extra dependencies into nop operations
                # Filter out dependencies within the same threadblock first, because that way nop doesn't get used when not needed
                op.depends = list(filter(lambda d: d.block_rbid != op.block_rbid, op.depends))
                if len(op.depends) > 1:
                    extra_deps = op.depends[1:]
                    op.depends = op.depends[:1]
                    first_step = op.step
                    for i, dep in enumerate(extra_deps):
                        tb.ops.append(_Op(op.gpu, None, op.step, False, 'nop', None, None, None, None, 0, [dep]))
                        tb.ops[-1].idx = len(tb.ops) - 1
                tb.ops.append(op)
                tb.ops[-1].idx = len(tb.ops) - 1
            for op in tb.ops:
                op.block_rbid = tb.rbid
            all_ops.extend(tb.ops)

    # A gate or a chosen order can deadlock the runtime, and it would do so as a hang on the
    # cluster. Fail at generation instead.
    if pacing_gates or reordered or nvlink_order_window:
        _assert_gates_acyclic(gpus)

    for op in all_ops:
        if len(op.depends):
            if op.depends[0].block_rbid is None:
                print("this op", len(op.depends), op)
                print("None depends:",op.depends[0])


    # Mark all ops that have a dependence on them
    for op in all_ops:
        for dep in op.depends:
            dep.has_dependence = True

    # Generate the XML structure
    algo_elem = ET.Element('algo')
    algo_elem.set('name', "taccl")
    # `default=-1` on the inner max: a rank can legitimately have NO threadblocks. Under partial
    # participation the collective spans only the contributing GPUs while the rank space spans the
    # whole machine (so GPU ids keep their topology indices), and a GPU that neither contributes
    # data nor relays for anyone has no ops at all. It contributes no channel, so -1 drops it out
    # of the maximum; the <gpu> element below still emits, with no <tb> children, which is the
    # correct description of an idle rank. With every rank busy this is unchanged.
    algo_elem.set('nchannels', str(1 + max(max((tb.channel for tb in gpu.threadblocks), default=-1)
                                           for gpu in gpus.values())))
    if old_format:
        algo_elem.set('nchunksperloop', str(max(max(gpu.input_chunks, gpu.output_chunks) for gpu in gpus.values())))
        algo_elem.set('proto', "Simple")
        algo_elem.set('maxBytes', str(2**63 - 1))
        algo_elem.set('minBytes', "0")
        # A demand file's collective (AlltoallV, AllgatherV, ReduceScatterV) keeps its base's
        # in-place convention -- in AllGatherV and ReduceScatterV a rank's own block sits in its
        # output at its displacement, which the layout sidecar gives.
        if "Allgather" in algorithm.name:
            algo_elem.set('coll', "allgather")
            algo_elem.set('inplace', "1")
        elif "Alltoall" in algorithm.name:
            algo_elem.set('coll', "alltoall")
            algo_elem.set('inplace', "0")
        elif "Allreduce" in algorithm.name:
            algo_elem.set('coll', "allreduce")
            algo_elem.set('inplace', "1")
        elif "ReduceScatter" in algorithm.name:
            algo_elem.set('coll', "reduce_scatter")
            algo_elem.set('inplace', "1")
        elif algorithm.name.startswith("Reduce("):
            algo_elem.set('coll', "reduce")
            algo_elem.set('inplace', "1")
        # A demand file's own name for its collective; its shape alone set the rest.
        if getattr(algorithm, 'coll', None) is not None:
            algo_elem.set('coll', algorithm.coll)
        algo_elem.set('outofplace', "0" if algo_elem.get('inplace') == "1" else "1")
        algo_elem.set('redop', "nop")
        algo_elem.set('ngpus', str(len(gpus)))
        # Bytes of one chunk, for a collective whose ranks' buffers may differ in size (a
        # demand file's): buffer size / nchunksperloop no longer gives it. Absent otherwise.
        chunk_bytes = getattr(algorithm, 'chunk_bytes', None)
        if chunk_bytes is not None:
            algo_elem.set('chunkbytes', format(chunk_bytes, '.17g'))
    for rank, gpu in gpus.items():
        gpu_elem = ET.SubElement(algo_elem, 'gpu')
        gpu_elem.set('id', str(rank))
        gpu_elem.set('i_chunks', str(gpu.input_chunks))
        gpu_elem.set('o_chunks', str(gpu.output_chunks))
        gpu_elem.set('s_chunks', str(gpu.scratch_size()))
        for copy in gpu.copies:
            copy_elem = ET.SubElement(gpu_elem, 'copy')
            copy_elem.set('i_off', str(copy.input_offset))
            copy_elem.set('o_off', str(copy.output_offset))
        for tb in gpu.threadblocks:
            tb_elem = ET.SubElement(gpu_elem, 'tb')
            tb_elem.set('id', str(tb.rbid))
            # A multicast threadblock sends to every listed rank at once (one transmission,
            # replicated by the switch): `send` is then a comma-separated, sorted rank list. A stock
            # runtime cannot parse it -- deliberately, since reading it as one peer would drop
            # receivers, and expanding it into N unicasts is the uplink oversubscription multicast
            # exists to avoid (teccl_ncclize --no-multicast does that explicitly).
            tb_elem.set('send', ','.join(map(str, tb.send)) if isinstance(tb.send, tuple)
                        else str(tb.send))
            # The mirror for an in-switch reduction: a merged recv threadblock takes ONE stream
            # that the switches summed from every listed contributor, so `recv` is their sorted
            # rank list (teccl/reduction_design.md 8.3); a stock runtime cannot parse it, by design.
            tb_elem.set('recv', ','.join(map(str, tb.recv)) if isinstance(tb.recv, tuple)
                        else str(tb.recv))
            tb_elem.set('chan', str(tb.channel))
            for op in tb.ops:
                op_elem = ET.SubElement(tb_elem, 'op' if not old_format else 'step')
                op_elem.set('step' if not old_format else 's', str(op.idx))
                op_elem.set('type', op.op_type)

                # The NCCL backend currently wants scratch at the end of output
                if not use_scratch:
                    if op.src_buffer == 's':
                        op.src_buffer = 'o'
                        op.src_offset += gpu.output_chunks
                    if op.dst_buffer == 's':
                        op.dst_buffer = 'o'
                        op.dst_offset += gpu.output_chunks

                if old_format:
                    if op.src_buffer is not None:
                        op_elem.set('srcbuf', op.src_buffer)
                        op_elem.set('srcoff', str(op.src_offset))
                    else:
                        op_elem.set('srcbuf', 'i')
                        op_elem.set('srcoff', '-1')
                    if op.dst_buffer is not None:
                        op_elem.set('dstbuf', op.dst_buffer)
                        op_elem.set('dstoff', str(op.dst_offset))
                    else:
                        op_elem.set('dstbuf', 'o')
                        op_elem.set('dstoff', '-1')
                else:
                    if op.is_send:
                        if op.src_buffer is not None:
                            op_elem.set('buf', op.src_buffer)
                            op_elem.set('off', str(op.src_offset))
                    else:
                        if op.dst_buffer is not None:
                            op_elem.set('buf', op.dst_buffer)
                            op_elem.set('off', str(op.dst_offset))
                if op.cnt > 1 or old_format:
                    op_elem.set('cnt', str(op.cnt))
                assert len(op.depends) <= 1
                if len(op.depends) == 1:
                    # These were previously guarded by a `make_none` flag that was only ever
                    # assigned False, so the guards were unreachable and the values below were
                    # always emitted. Assert instead of silently writing depid="None", which the
                    # runtime would parse as garbage.
                    dep = op.depends[0]
                    assert dep.block_rbid is not None and dep.idx is not None, (
                        f'dependency of {op.op_type} on gpu {op.gpu} was never assigned a '
                        f'threadblock/index: rbid={dep.block_rbid} idx={dep.idx}')
                    op_elem.set('depid', str(dep.block_rbid))
                    op_elem.set('deps', str(dep.idx))
                elif old_format:
                    op_elem.set('depid', '-1')
                    op_elem.set('deps', '-1')
                # Send-sourced pacing gate: this send is withheld until op.net_dep has landed
                # on the wire. Deliberately NOT depid/deps -- a data dependency is discharged in
                # the kernel the moment the producer's FIFO tail bumps, which is the wrong
                # guarantee for "that send is off the NIC". Omitted entirely when ungated, which
                # is the runtime's default, so an unpaced schedule's XML is unchanged. The
                # producer needs no `hasdep`: the gate is enforced against its transmission
                # count, never against a kernel flag. A RECV-sourced pacing gate is the opposite
                # case and is not emitted here at all -- it waits on a reception, which the
                # kernel already observes, so _realize_pacing_gates put it on op.depends and it
                # left through depid/deps above.
                if op.net_dep is not None:
                    nd = op.net_dep
                    assert nd.block_rbid is not None and nd.idx is not None, (
                        f'pacing gate of {op.op_type} on gpu {op.gpu} names a send that was '
                        f'never assigned a threadblock/index: rbid={nd.block_rbid} '
                        f'idx={nd.idx}')
                    assert op.is_send and nd.is_send, (
                        'netdepid/netdeps may only order one send against another (a recv-sourced '
                        f'gate belongs on depid/deps); got {op.op_type} <- {nd.op_type} on gpu '
                        f'{op.gpu}')
                    op_elem.set('netdepid', str(nd.block_rbid))
                    op_elem.set('netdeps', str(nd.idx))
                # NVLink ordering gate (_order_unpaced_sends): this send waits until step nvdeps of
                # threadblock nvdepid, a send of this same GPU, is done. The step number counts nops,
                # as deps does. It orders bandwidth, not data: a runtime that skips it still delivers
                # the right bytes. The producer carries no `hasdep` on its account, so a runtime that
                # only publishes the progress of marked steps must also mark the steps named here.
                if op.nv_dep is not None:
                    nd = op.nv_dep
                    assert op.is_send and nd.is_send and nd.gpu == op.gpu, (
                        f'nvdepid/nvdeps order the sends of one GPU; got {op.op_type} on gpu '
                        f'{op.gpu} <- {nd.op_type} on gpu {nd.gpu}')
                    assert nd.block_rbid is not None and nd.idx is not None, (
                        f'the NVLink gate of {op.op_type} on gpu {op.gpu} names a send that was '
                        f'never assigned a threadblock/index')
                    op_elem.set('nvdepid', str(nd.block_rbid))
                    op_elem.set('nvdeps', str(nd.idx))
                # EXPERIMENTAL remote pacing gate (P4). Addressed by RANK AND COUNT, not by
                # (threadblock, step): the producer lives on another GPU, whose threadblock
                # layout and post-expansion step indices this GPU cannot track at runtime.
                # remotedep names the notifying rank, remotedeps the ordinal ("the i-th
                # notification from that rank"), and the far end's recv carries the matching
                # remotenotify. Both attributes are omitted when unused, so a schedule derived
                # without remote gates emits byte-identical XML.
                # NOTE FOR RUNTIME READERS: a send carrying remotedep may ALSO carry a local
                # fallback gate for runtimes that ignore remotedep (see
                # _finish_before_start_gates). A reader should honor just ONE of the two: a
                # P4-aware runtime takes remotedep and may skip netdepid on that send -- when
                # both are present, netdepid is always the fallback, and it lands earlier, so it
                # adds nothing. A stock runtime reads netdepid and ignores remotedep. A 'recv'
                # fallback rides depid instead, alongside real data dependencies, so depid must
                # always be honored; it too lands no later than remotedep, so waiting on it is
                # harmless.
                if op.remote_dep is not None:
                    producer, ordinal = op.remote_dep
                    assert op.is_send and not producer.is_send, (
                        'remotedep/remotedeps gate a SEND on a remote RECV; got '
                        f'{op.op_type} <- {producer.op_type} on gpu {op.gpu}')
                    op_elem.set('remotedep', str(producer.gpu))
                    op_elem.set('remotedeps', str(ordinal))
                if op.remote_notify:
                    # One entry per waiting rank, in the order the ordinals were assigned.
                    op_elem.set('remotenotify',
                                ','.join(str(rank) for rank in op.remote_notify))
                if op.has_dependence:
                    op_elem.set('hasdep', '1')
                elif old_format:
                    op_elem.set('hasdep', '0')
                if op.mscclflowid is not None:
                    op_elem.set('mscclflowid', str(op.mscclflowid))
                # Physical send rate (GB/s): op.cnt pieces at op.piece_rate each.
                # Merges only combine chunks within a single step, so an op never
                # spans epochs and its rate is well-defined. op.piece_rate is None
                # for a deliberately unpaced flow, which emits no attribute at all.
                if op.piece_rate is not None:
                    op_elem.set('rate', str(op.emit_rate if op.emit_rate is not None
                                            else op.cnt * op.piece_rate))
                # Optional per-send epoch record, keyed by final XML location (gpu, tb, s).
                # Epoch ordering is enforced in-band by _realize_pacing_gates (netdepid/netdeps
                # on the gated send), so this manifest no longer drives it; it is retained only
                # as an informational hook for callers that want a per-op epoch map.
                if send_epoch_manifest is not None and op.is_send:
                    send_epoch_manifest.append(
                        {'gpu': rank, 'tb': tb.rbid, 's': op.idx, 'epoch': op.step})

    if pretty_print:
        ET.indent(algo_elem, space='  ')
    return ET.tostring(algo_elem, encoding='unicode')
