#!/usr/bin/env python3
"""
Convert a TE-CCL schedule JSON (as produced by teccl/scheduler.py, e.g.
teccl/examples/schedules/ndv2_schedule.json) into the NCCL/MSCCL XML format,
by injecting it into TACCL's Algorithm representation and running TACCL's
own ncclize().

Usage:
    python teccl_ncclize.py SCHEDULE.json -o OUTPUT.xml

Requires taccl package (https://github.com/microsoft/taccl)'s ncclize dependencies
(lxml, z3-solver).
"""
import argparse
import bisect
import json
import math
import os
import re
import sys
from collections import defaultdict
from fractions import Fraction

# Rationalize each solver volume to a fraction with denominator <= MAX_DENOM
# before taking the lcm. This is the "error factor" that keeps float noise in
# the LP output (e.g. 0.3333333) from producing an absurd denominator; LP path
# splits are simple fractions (halves/thirds/quarters).
MAX_DENOM = 64
# Hard cap on the global subdivision factor M. alltoall(N).chunk_up(M) makes
# N*N*M chunks and check_implements allocates an O(N^3 * M) state array, so an
# unbounded M would blow up. Raise clearly instead.
MAX_M = 128

# P4 remote pacing gates. A send that neither of the LOCAL clocks (P2/P3) can pin to its epoch is
# instead gated on a paced delivery into its DESTINATION GPU -- the remote op holding the network
# capacity this send is waiting for -- realized as remotedep/remotedeps on the send and
# remotenotify on the remote recv.
#
# ON by default. The local pools are both sender-side, so neither can observe a RECEIVER-side
# bottleneck, and that is not a corner case: on the 96-GPU dual-plane clustered allgather it left
# 16 sends (GPUs 0-15 at coarse epoch 4) pinned an epoch early, which put 16 receivers (GPUs
# 80-95) at 150% of their 100 GB/s ingress for a full epoch -- the schedule's own timeline says
# 125.83 us, the run measured 155.8 us, and the fabric paid for the difference in PFC. Every one
# of those 16 is exactly the case P4 covers: a local candidate exists but lands early, and an
# arrival at the destination lands exactly on time.
#
# The cost is that remotedep/remotedeps/remotenotify are attributes a stock MSCCL runtime does not
# read. A runtime that ignores them behaves exactly as it did before (they add no steps and no
# ordering the other carriers already express), so this is safe to emit by default; set
# TECCL_REMOTE_PACING_GATES=0 to go back to local-only gates.
REMOTE_PACING_GATES = os.environ.get('TECCL_REMOTE_PACING_GATES', '1').lower() not in (
    '0', '', 'false', 'no', 'off')

# Which local pool wins a tie between producers that land at the same instant (EXPERIMENTAL).
# Default: the SEND pool, since a netdep costs no XML step. A send-sourced gate is discharged only
# when its message completes, i.e. when the ACK of its last byte is back, so a GPU whose sends
# chain one behind the other waits out an ack per link and keeps one message in flight.
# TECCL_PACING_PREFER_RECV=1 prefers a recv landing at the same instant: it is discharged when its
# data lands, with no ack to wait for, at the price of a depid that may cost an expansion nop.
# Only ties change: the latest-landing producer still wins, since only that one pins the send.
PACING_PREFER_RECV = os.environ.get('TECCL_PACING_PREFER_RECV', '0').lower() not in (
    '0', '', 'false', 'no', 'off')

try:                                  # sibling modules; this file runs both as a script
    from port_split import unqualify_path_key                            # noqa: E402
    from routes import (ReduceTree, Tree, first_hop, is_reduce_tree, is_tree,  # noqa: E402
                        last_hop, receivers_of, route_links)
except ImportError:                   # ... and as part of the teccl package
    from teccl.ncclize.port_split import unqualify_path_key
    from teccl.ncclize.routes import (ReduceTree, Tree, first_hop, is_reduce_tree, is_tree,
                                      last_hop, receivers_of, route_links)

# The chunk-label convention lives in teccl/solvers/demand_layout.py, shared with the solver. This
# file usually runs as a script with only teccl/ncclize on sys.path, so add the repo root first.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from teccl.solvers.demand_layout import (ALLGATHER, ALLTOALL, GATHER, REDUCE, ROOTED,  # noqa: E402
                                         DemandLayout, kind_of, read_record, section_layout)
import numpy as np  # noqa: E402  (a dependency of demand_layout already)

FLOW_RE = re.compile(
    r'Chunk (\d+) from (\d+) traveled over (\d+)->(\d+)'
    r'(?:\s+with volume\s+(?P<volume>[\d.]+))?'
    r'\s+in epoch (?P<epoch>\d+)'
    r'(?:\s+at rate\s+(?P<rate>[\d.eE+-]+))?'
    r'(?:\s+via switches\s+(?P<switches>[\d\s\->]+))?$'
)

# Matches an "8-Chunk paths" demand key, e.g.
# "Demand at 3 for chunk 0 from 0 met by epoch 3".
DEMAND_RE = re.compile(
    r'Demand at (\d+) for chunk (\d+) from (\d+) met by epoch (\d+)$'
)

# Matches one entry of an "8-Chunk paths" demand's path list, e.g.
# "0->3 in epoch 0 via switches 4 -> 7 -> 5", or the LP form
# "0->3 with volume 0.5 in epoch 0 via switches 4->6->5". Same grammar as
# FLOW_RE's suffix, minus the "Chunk C from O traveled over " prefix. The
# "with volume V" token is optional so both the older allgather MILP format
# (no volume) and the LP/alltoall format parse with one regex.
#
# "at rate R" (GB/s) is likewise optional. A rate is emitted by the solver level
# that produced the flow -- it knows its own epoch duration and capacity model --
# rather than being re-derived here from a single global epoch duration. A flow
# without one is deliberately unpaced (e.g. the hierarchical solver's intra-cell
# NVLink hops, which carry ordering but are not pinned to the epoch grid).
PATH_SEGMENT_RE = re.compile(
    r'(\d+)->(\d+)'
    r'(?:\s+with volume\s+(?P<volume>[\d.]+))?'
    r'\s+in epoch (?P<epoch>\d+)'
    r'(?:\s+at rate\s+(?P<rate>[\d.eE+-]+))?'
    r'(?:\s+via switches\s+(?P<switches>[\d\s\->]+))?$'
)


def _parse_switch_path(switches):
    """Turn a FLOW_RE 'switches' group into a hashable path key.

    None (no 'via switches' suffix, i.e. a direct hop) and a populated tuple
    are intentionally distinct keys, so two chunks on the same (src, dst)
    edge that took different switch paths -- or one direct and one relayed --
    are never treated as interchangeable.
    """
    if switches is None:
        return None
    return tuple(int(s.strip()) for s in switches.split('->'))


def _schedule_layout(collective_name, participants, max_label, root_raw=None, demands=()):
    """The DemandLayout a uniform collective's schedule follows, recovered from its participants
    and its largest chunk label (DemandLayout.uniform_from_max_label). The layout -- not this file
    -- knows how a label encodes its block: AllToAll interleaves destinations (`k * P + dst_slot`),
    the other collectives number a source's chunks in order.

    `demands` is (dst_raw, src_raw) pairs; a rooted collective whose schedule names no root takes
    the one destination (Gather) or the one source (Broadcast) they share.
    """
    kind = kind_of(collective_name)
    root = None
    if kind in ROOTED:
        root = root_raw
        if root is None:
            ends = {dst if kind == GATHER else src for dst, src in demands}
            if len(ends) != 1:
                raise ValueError(f"{collective_name} schedule names no root, and its demands do "
                                 f"not share one ({sorted(ends)})")
            root = ends.pop()
    return DemandLayout.uniform_from_max_label(kind, participants, max_label, root)


def decode_demand(schedule, collective_name):
    """(layout, base collective): what a schedule's chunk labels mean, and which uniform collective
    its format and semantics are those of.

    A schedule solved from a demand file says both itself, in its "12-Demand" section
    (teccl/solvers/demand_report.py): the layout is its transfers in chunks, refined by the section's
    sub-chunk refinement Q (a hierarchical schedule's labels name sub-chunks: the stitch writes them
    as labels of `layout.refined(Q)`), and the base follows from the transfers' shape and op, never
    from the collective's name, which is the user's to choose. For a uniform collective the layout is
    None -- each parser recovers it from the largest label (_schedule_layout) -- and the base is the
    collective itself.

    The layout -- not the demands the schedule happens to contain -- decides the participants and
    every address: a rank that contributes nothing to an AllGatherV still has its output buffer."""
    section = schedule.get('12-Demand')
    if section is None:
        try:
            kind_of(collective_name)
        except ValueError as e:
            raise ValueError(f'the schedule has no "12-Demand" section, and {e}; its chunk layout '
                             f'cannot be recovered from the labels') from None
        return None, collective_name
    layout = section_layout(section)
    shape, reducing = layout.shape(), section['op'] == REDUCE
    if shape is None or (reducing and shape != ALLGATHER):
        raise NotImplementedError(
            f'{collective_name!r} is a {section["op"]} whose transfers are not '
            + ('each from every GPU taking part to one owner' if reducing else
               'all to one destination each, nor all to every GPU taking part')
            + '. It can be solved, but ncclize has no buffer layout for it yet')
    base = 'reduce_scatter' if reducing else shape
    return layout.refined(int(section.get('refinement', 1))), base


def parse_flows(schedule, collective_name='allgather', port_qualify=None, gpu_ranks=None):
    """Group TE-CCL's '7-Flows' entries by epoch, remapping GPU ids to a dense
    0-indexed range.

    `collective_name` selects the chunk ADDRESSING, exactly as it does in
    parse_flows_lp() -- the collective identity and the schedule format are
    independent axes (see is_lp_format):

      the chunk_id of a label is its DemandLayout address (_schedule_layout):
      src_slot * S + c for allgather / gather / broadcast, and for alltoall,
      whose label interleaves destinations (`rep * P + dst_slot`),
      (dst_slot * P + src_slot) * S + rep -- the layout taccl's
      alltoall(P).chunk_up(S) expects and the same one parse_flows_lp()
      builds. S is then the per-PAIR sub-chunk count, not the per-source one.

    TE-CCL's node ids are raw 0-indexed topology indices that may include
    switch nodes at arbitrary positions (e.g. index 0 for NDv2, the last index
    for Star). Switch hops never appear as the 'A->B' endpoints in 7-Flows --
    TE-CCL's own flow-merging collapses them into a trailing "via switches"
    annotation -- so the set of ids that *do* appear as an origin/src/dst is
    exactly the set of real GPUs, and we remap that set to 0..N-1 instead of
    assuming any fixed offset.

    Returns (num_nodes, num_subchunks, steps_in_order, flow_path_keys,
    switch_rank_map, sorted_epochs, flow_completion_epochs, gpu_rank_map, participants,
    layout):
    - num_subchunks is the chunk_up factor on top of `layout` (the DemandLayout the labels were
      decoded with, one taccl chunk per address): 1 -- every chunk of every block is already an
      address. build_algorithm builds the collective from the layout.
    - steps_in_order is a list of lists of (global_chunk_id, src, dst)
      0-indexed tuples, one list per non-empty epoch, in increasing epoch
      order.
    - sorted_epochs is the parallel list of raw epoch numbers (steps_in_order[i]
      is raw epoch sorted_epochs[i]). Exposed so downstream code can recover the
      true epoch axis -- including gaps where a whole epoch is globally empty
      and thus dropped from steps_in_order.
    - flow_completion_epochs maps (step_idx, global_chunk_id, src, dst) -> the
      raw epoch by which dst actually holds the chunk. For a flow relayed through
      switches, "in epoch N" in a 7-Flows line is only the *start* epoch (see
      _segment() in teccl/solvers/milp_formulation.py), so a relayed
      flow's true completion can be several epochs later; it is read from the
      "8-Chunk paths" section's "met by epoch E" rather than assumed to be one
      epoch per hop, which only holds at zero link latency. Used to place a recv
      at its arrival epoch in the per-GPU debug view -- diagnostics only, it does
      not influence the emitted operation order.
    - flow_path_keys maps (step_idx, global_chunk_id, src, dst) -> path key,
      where step_idx is the index into steps_in_order (not the raw epoch
      number) and the path key is whatever _parse_switch_path() returned for
      that flow (a tuple of raw switch ids, or None for a direct hop). Used
      downstream to avoid merging chunks that took different switch paths
      into a single send op.
    - switch_rank_map maps each raw switch id appearing in any path key to a
      dense 0-indexed id, the same way gpu_rank_map does for GPU ids.
    - gpu_rank_map maps each raw GPU id to its dense id. Returned rather than
      discarded because the switch forwarding table has to name the PORT a route
      leaves a switch on, and the last hop's port is the one facing the
      destination GPU -- which is a port lookup on a RAW node id, so the dense
      id in the manifest is not enough to find it.
    """
    v_layout, collective_name = decode_demand(schedule, collective_name)
    parsed = []
    raw_ids = set(v_layout.ranks) if v_layout is not None else set()
    switch_raw_ids = set()
    max_subchunk = 0

    for line in schedule['7-Flows']:
        m = FLOW_RE.match(line)
        if not m:
            raise ValueError(f'Could not parse flow line: {line!r}')
        subchunk, origin, src, dst = (int(x) for x in m.group(1, 2, 3, 4))
        epoch = int(m.group('epoch'))
        path_key = _parse_switch_path(m.group('switches'))
        raw_ids.update((origin, src, dst))
        if path_key:
            switch_raw_ids.update(path_key)
        # Port qualification happens HERE, not on the way out, so that every downstream key
        # built from a path key -- flow_path_keys, paced_sends and therefore the pacing gates --
        # agrees. Rewriting flow_path_keys after the fact would leave the gate manifest keyed on
        # the unqualified form and silently drop every gate.
        if port_qualify is not None:
            path_key = port_qualify(src, dst, path_key, origin, subchunk, epoch)
        max_subchunk = max(max_subchunk, subchunk)
        parsed.append((epoch, subchunk, origin, src, dst, path_key))

    if collective_name not in ('alltoall', 'gather', 'allgather', 'broadcast'):
        raise ValueError(f"Unknown MILP collective {collective_name!r}")

    rank_map, num_nodes = _rank_space(raw_ids, gpu_ranks, 'parse_flows')
    switch_rank_map = {raw: idx for idx, raw in enumerate(sorted(switch_raw_ids))}

    # PARTICIPANTS -- the GPUs that contribute or receive collective data -- are the endpoints of
    # a demand, so they come from "8-Chunk paths" rather than from the hops in "7-Flows": a GPU
    # that only ever appears mid-path is a RELAY and owns no data (a passive_node_indices GPU, or
    # a participant relaying for another pair). The solver labels chunks over the participant
    # count (teccl.solvers.demand.participants enumerates exactly the
    # non-switch, non-passive GPUs), so the layout is over the participants, never num_nodes. They
    # coincide when every GPU participates, leaving the full-participation path unchanged.
    participants, demand_ends = set(), set()
    for demand_key in schedule['8-Chunk paths']:
        dm = DEMAND_RE.match(demand_key)
        if not dm:
            raise ValueError(f'Could not parse demand key: {demand_key!r}')
        dst_raw, origin_raw = int(dm.group(1)), int(dm.group(3))
        participants.update((dst_raw, origin_raw))
        demand_ends.add((dst_raw, origin_raw))
    participants = sorted(participants)
    if v_layout is not None:
        participants = list(v_layout.ranks)
    if not participants:
        raise ValueError('schedule has no demands, so no participating GPUs')

    # Every chunk of every block is an address of the layout, so the collective built from it
    # (build_algorithm) needs no further chunk_up: the factor is 1.
    layout = v_layout or _schedule_layout(collective_name, participants, max_subchunk,
                                          schedule.get('0-Root'), demand_ends)
    num_subchunks = 1

    def chunk_id_of(origin_raw, solver_chunk):
        """The taccl chunk index for the solver's (source, chunk-slot) pair: its layout address.

        Indexed by PARTICIPANT slot, not by rank: the solver's chunk axis counts only the GPUs
        that contribute data (see the note on `participants` above).
        """
        return layout.address(origin_raw, solver_chunk)

    by_epoch = defaultdict(list)
    for epoch, subchunk, origin, src, dst, _ in parsed:
        chunk_id = chunk_id_of(origin, subchunk)
        by_epoch[epoch].append((chunk_id, rank_map[src], rank_map[dst]))

    sorted_epochs = sorted(by_epoch)
    steps_in_order = [by_epoch[epoch] for epoch in sorted_epochs]

    epoch_to_step_idx = {epoch: idx for idx, epoch in enumerate(sorted_epochs)}
    flow_path_keys = {}
    for epoch, subchunk, origin, src, dst, path_key in parsed:
        chunk_id = chunk_id_of(origin, subchunk)
        step_idx = epoch_to_step_idx[epoch]
        flow_path_keys[(step_idx, chunk_id, rank_map[src], rank_map[dst])] = path_key

    # Derive each flow's true completion epoch from "8-Chunk paths", keyed
    # the same way as flow_path_keys so both can be looked up together
    # downstream. Every demand's path list's *last* segment is the hop that
    # actually lands the chunk at the demand's destination -- and, since
    # this is an allgather, every relay GPU also has its own separate
    # demand entry for the same chunk (it needs the chunk for itself too),
    # so "last segment of every demand" covers every hop appearing in
    # 7-Flows, regardless of relay-chain length.
    # flow_completion_epochs keeps the raw completion epoch. It lets the per-GPU
    # debug view place each recv at the epoch the chunk actually *arrives*,
    # rather than the epoch its flow started -- a switch-relayed recv can land
    # several epochs after it was sent, and can even exceed the last flow-start
    # epoch.
    flow_completion_epochs = {}
    for demand_key, path_segments in schedule['8-Chunk paths'].items():
        dm = DEMAND_RE.match(demand_key)
        if not dm:
            raise ValueError(f'Could not parse demand key: {demand_key!r}')
        dst_raw, subchunk, origin_raw, completion_epoch = (
            int(x) for x in dm.group(1, 2, 3, 4))

        last_segment = path_segments[-1]
        sm = PATH_SEGMENT_RE.match(last_segment)
        if not sm:
            raise ValueError(f'Could not parse path segment: {last_segment!r}')
        hop_src_raw, hop_dst_raw = (int(x) for x in sm.group(1, 2))
        hop_epoch = int(sm.group('epoch'))

        if hop_dst_raw != dst_raw:
            raise ValueError(
                f'"8-Chunk paths" entry {demand_key!r} has a last path segment '
                f'{last_segment!r} landing at {hop_dst_raw}, expected {dst_raw}')
        for raw_id in (origin_raw, hop_src_raw, hop_dst_raw):
            if raw_id not in rank_map:
                raise ValueError(
                    f'Unknown GPU id {raw_id} in "8-Chunk paths" entry {demand_key!r}')
        if hop_epoch not in epoch_to_step_idx:
            raise ValueError(
                f'Epoch {hop_epoch} in "8-Chunk paths" entry {demand_key!r} '
                f'does not appear in "7-Flows"')

        if dst_raw not in layout.destinations(origin_raw, subchunk):
            raise ValueError(
                f'{collective_name} chunk label {subchunk} is wanted by '
                f'{layout.destinations(origin_raw, subchunk)} but demand {demand_key!r} is at '
                f'raw {dst_raw} (rank {rank_map[dst_raw]}).')
        chunk_id = chunk_id_of(origin_raw, subchunk)
        step_idx = epoch_to_step_idx[hop_epoch]
        flow_completion_epochs[
            (step_idx, chunk_id, rank_map[hop_src_raw], rank_map[hop_dst_raw])
        ] = completion_epoch

    return (num_nodes, num_subchunks, steps_in_order, flow_path_keys,
            switch_rank_map, sorted_epochs, flow_completion_epochs, rank_map,
            participants, layout)


def _segment_volume(match):
    """Volume fraction from a FLOW_RE / PATH_SEGMENT_RE match, defaulting to 1.0
    when the 'with volume' token is absent (older allgather MILP format). A
    default of 1.0 makes the subdivision factor collapse to 1 for those
    schedules, so their handling is unchanged."""
    v = match.group('volume')
    return 1.0 if v is None else float(v)


def detect_collective(schedule):
    """Return the collective a schedule solves: 'alltoall', 'allgather',
    'gather', 'broadcast', 'reduce_scatter' or 'reduce'.

    This is the collective *identity* (which pre/postconditions and chunk
    addressing apply), independent of the *format* the schedule is written in
    (see is_lp_format). Prefers the explicit "0-Collective" field the solvers
    now emit. For schedules predating that field, falls back to the structural
    divergence of "8-Chunk paths": the LP generator emits a *nested* value per
    demand (a list of paths, each a list of [epoch, segment] pairs) and only
    ever solved alltoall back then, while the allgather MILP emits a *flat* list
    of segment strings.
    """
    explicit = schedule.get('0-Collective')
    if explicit:
        return explicit
    for paths in schedule['8-Chunk paths'].values():
        if not paths:
            continue
        return 'alltoall' if isinstance(paths[0], list) else 'allgather'
    return 'allgather'


def is_lp_format(schedule):
    """Whether "8-Chunk paths" is in the LP (continuous-flow) format rather than
    the MILP format.

    The parser axis is the FORMULATION, not the collective: the LP emits a
    *nested* per-demand path structure (a list of paths, each a list of
    [epoch, segment] pairs) with fractional volumes, while the MILP emits a
    *flat* list of segment strings. Those two formats happened to correlate with
    the collective only because scheduler._resolve_formulation defaults
    ALLGATHER -> MILP and everything else -> LP; the hierarchical path breaks
    that correlation by emitting an LP-format allgather.

    So this reads the explicit "0-Formulation" field (Formulation.LP/MILP, see
    teccl/input_data.py) and falls back to the structural nested-vs-flat sniff
    only for schedules that predate the field. The taccl collective that gets
    built is a separate axis and keys on detect_collective().
    """
    explicit = schedule.get('0-Formulation')
    if explicit:
        name = str(explicit).rsplit('.', 1)[-1].upper()   # 'LP' | 'Formulation.LP'
        if name not in ('LP', 'MILP'):
            raise ValueError(
                f"Unknown '0-Formulation' value {explicit!r}; expected 'LP' or 'MILP'.")
        return name == 'LP'
    for paths in schedule['8-Chunk paths'].values():
        if not paths:
            continue
        return isinstance(paths[0], list)
    return False


def _compute_subdivision(schedule):
    """Global subdivision factor M so every flow's fractional volume becomes an
    integer number of sub-chunks.

    Each distinct volume is rationalized to a bounded-denominator fraction (see
    MAX_DENOM) and M is the lcm of those denominators, so v * M is an integer
    for every v. Capped at MAX_M to avoid an intractable chunk_up() expansion.
    Old allgather schedules (all volumes default to 1.0) yield M = 1.
    """
    M = 1
    denoms = set()
    for paths in schedule['8-Chunk paths'].values():
        for path in paths:
            for _epoch, segment in path:
                m = PATH_SEGMENT_RE.match(segment)
                if not m:
                    raise ValueError(f'Could not parse path segment: {segment!r}')
                frac = Fraction(_segment_volume(m)).limit_denominator(MAX_DENOM)
                d = frac.denominator
                if d not in denoms:
                    denoms.add(d)
                    M = M * d // math.gcd(M, d)
                    if M > MAX_M:
                        raise ValueError(
                            f'Volume denominators {sorted(denoms)} require a '
                            f'subdivision factor M > MAX_M={MAX_M}; refusing to '
                            f'expand chunks that finely.')
    return M


def _send_uplink(key):
    """The physical outgoing PORT a send op contends for, from its key
    (step, src, dst, path_key).

    A send leaves its source GPU over that GPU's uplink to the first switch on its
    route, so the contended link is (src, first_switch); two sends from one GPU that
    enter the fabric at DIFFERENT first switches use different uplinks and do not
    compete. A send with no switch route (path_key is None -- a direct hop) is keyed
    by (src, None, 0); those all share one bucket, which is the safe conservative
    grouping.

    The key must be DECONSTRUCTED, not indexed. A port-qualified key (port_split) is
    ((switches...), (ports...)), so path_key[0] on one of those is the whole switch
    tuple rather than the first switch -- which would give every distinct ROUTE its
    own contention pool and stop sends that really do share an uplink from pacing
    against each other. unqualify_path_key is the one place that knows the shape.

    When cables ARE present the first hop's cable joins the identity, because that
    is the physically contended thing: two sends leaving one GPU on different cables
    of a split uplink do not compete. On an unsplit link the cable is 0 for every
    send, so the grouping is exactly what it was.

    Note this is the CABLE index and not a port number (Topology.port_map). It has
    to be: hop 0 leaves a GPU, and a GPU carries no port map, so every cable of a
    split uplink would collapse to one None and the pool would over-serialize.
    """
    _step, src, _dst, path_key = key
    first_switch, first_cable = first_hop(path_key, sender=src)
    return (src, first_switch, first_cable)


def _recv_downlink(key, mirrored=False, receiver=None):
    """The physical INGRESS link a transfer lands on, from its key.

    The mirror of _send_uplink at the far end: a transfer arrives at its destination GPU over
    that GPU's downlink from the LAST switch on its route, so the contended link is
    (last_switch, last_cable, receiver). Used only to break ties in the P4 remote pool toward
    the arrival that shares the gated send's own ingress link -- the link that is actually
    saturated when a receiver-side bottleneck is what holds the send back.

    `mirrored` says the key is a RECV mirror (step, dst, src, path_key), whose GPU field is
    already the receiver; a plain send key (step, src, dst, path_key) names it third. Like
    _send_uplink the key must be deconstructed, never indexed: a port-qualified path_key is
    ((switches...), (cables...)).

    A multicast send key names several receivers; `receiver` picks the one whose branch is meant.
    """
    _step, gpu, peer, path_key = key
    if receiver is None:
        receiver = gpu if mirrored else peer
    last_switch, last_cable = last_hop(path_key, receiver)
    return (last_switch, last_cable, receiver)


def _route_links(key, mirrored=False):
    """Every directed link a transfer occupies, from its key, as (from, to, cable) triples.

    The whole-route generalization of _send_uplink (hop 0) and _recv_downlink (the last hop),
    used to rank P4 arrivals at a GPU OTHER than the gated send's destination: the one whose
    transfer shared the most links with the send is the one most plausibly holding the capacity
    the send is queued behind. `mirrored` has the same meaning as in _recv_downlink. A hop with
    no cable information is cable 0, so on an unsplit fabric this is just the node sequence. A
    multicast route's links are its whole tree's, once each.
    """
    _step, gpu, peer, path_key = key
    src, dst = (peer, gpu) if mirrored else (gpu, peer)
    return route_links(src, dst, path_key)


def _finish_before_start_gates(paced_sends, remote_gates=False):
    """Derive pacing gate edges from per-send link-occupancy windows.

    `paced_sends` maps a send op key (step_idx, src, dst, path_key) to its
    (start_epoch, finish_epoch) window in FINE epochs, where finish = start +
    volume/rate (how long the send occupies its outgoing link). Only flows the
    producing level chose to PACE appear here, so every candidate below is pinned to
    that level's epoch grid; unpaced intra-level hops carry ordering, not time, and
    must never become a clock.

    Each send S is gated on the latest paced event that lands at or before S starts,
    drawn from two pools:

      SEND pool (P2)  -- OTHER PACED SENDS FROM THE SAME GPU, timed by their
        link-occupancy FINISH. A send completing is a rate-paced tick the GPU's proxy
        observes, and that is all a clock has to be: the pool is per SOURCE GPU, not
        per uplink. Grouping it per uplink -- "only the send that frees THIS link may
        release S" -- describes link contention correctly but is the wrong rule for
        pacing, and on a multi-uplink GPU (dual-plane, multi-rail) it throws away every
        cross-uplink tick and leaves sends unpinned that the GPU could perfectly well
        clock itself. The netdep carrier does not care which NIC the producer used: it
        is an op-completion edge between two threadblocks on one GPU, which cross-peer
        gates on a single uplink already are. A tie at equal finish still prefers a
        producer on S's OWN uplink, which is the physically stronger claim (it frees the
        link S needs, not just the clock).
      RECV pool (P3)  -- paced deliveries INTO S's source GPU, timed by their ARRIVAL.
        A send at epoch k whose GPU sent nothing that finishes at k has no send to wait on;
        a recv landing exactly at k is then the only rate-paced clock tick available,
        and gating on it pins S to k. This is what closes the residual the stitch
        reports (flat_schedule.check_network_pacing) for a GPU that goes quiet on an
        uplink for an epoch but is still receiving.

    A recv is a paced send observed from the far end, so the RECV pool needs no new
    data: a send (step, src, dst, path_key) finishing at t IS a delivery at `dst`
    arriving at t, and the receiving op's mirror key is (step, dst, src, path_key).

    Deriving the edge from finish/arrival-vs-start rather than step ORDER is what makes
    it correct for two cases a plain sort gets wrong: two sends in the SAME epoch never
    gate each other (a same-epoch P has finish > start_S, so it is not a candidate),
    and a multi-epoch send does not serialize a later send that runs alongside its
    tail on freed capacity (that P is excluded; the send that truly frees the link is
    picked).

    Ties prefer the SEND pool. A send-sourced gate is free -- it rides netdepid/netdeps
    and costs no XML step -- while a recv-sourced one is a depid/deps edge that may cost
    an expansion nop, so the recv pool is only reached for a send the uplink cannot pin.
    TECCL_PACING_PREFER_RECV=1 (PACING_PREFER_RECV) reverses the tie: a recv landing at the
    same instant wins, so the gate opens when data lands rather than when an ACK returns.

    A third pool is derived only when `remote_gates` is set (EXPERIMENTAL, P4):

      REMOTE pool (P4) -- paced deliveries into S's DESTINATION GPU, timed by their
        ARRIVAL. When neither local clock ticks at S's start, the thing S is really
        waiting on is usually not on S's GPU at all: it is the remote op holding the
        capacity S needs -- typically the ingress downlink of S's own receiver, which
        is saturated in the preceding epoch (a receiver-side bottleneck no sender-side
        clock can observe). Gating S on that arrival pins it, at the price of a
        cross-GPU notification: the remote GPU's recv carries `remotenotify` back to
        S's GPU and S carries `remotedep`/`remotedeps` ("wait for the i-th notification
        from GPU k"). A remote edge is only emitted when it lands EXACTLY at S's start
        AND no local candidate does -- a remote gate costs a notification, so it is
        never spent to reproduce a pin a free local netdep already gives, nor on a
        stale producer that would not pin S anyway. Among eligible arrivals a tie
        prefers one sharing S's INGRESS link (same last switch), which is the link
        actually contended.

        A remote edge is emitted IN ADDITION to S's best-effort local edge, not instead
        of it. The local edge lands early so it does not pin S, but it is the only thing
        holding S back on a runtime that ignores remotedep; on one that honors both, the
        remote edge is the later of the two and decides. So S may carry two edges: at most
        one local ('send' or 'recv') and at most one 'remote'. Downstream readers should
        honor just ONE of them: a P4-aware runtime takes remotedep and may skip the
        netdepid fallback, and a stock runtime takes netdepid and ignores remotedep. A
        'recv' fallback rides depid alongside real data dependencies, so it is always
        honored; it lands no later than the remote gate, so that costs nothing.

        When nothing lands at S's destination at cstart, an arrival landing exactly at
        cstart on ANY other GPU (S's own excepted -- that is P3's pool) is used instead:
        a delivery due in the prior epoch is as good a clock as any, wherever it lands.
        Those are ranked by the number of links their transfer shared with S's route, so
        the preferred one is the transfer S was sharing capacity with (e.g. the send out
        of S's host NIC in the epoch before S). The destination still comes first, so a
        schedule that P4 already pinned emits exactly the edges it did before.

        Every send from one GPU due at one instant shares a SINGLE notification. An
        arrival is a clock, and one tick per instant is all a clock owes: two sends
        from g to k due at the same epoch are pinned equally well by either arrival
        at k, so the per-consumer preference above is applied once per
        (notifier, waiter, instant) group and every consumer in it takes that same
        producer. Letting each consumer keep its own pick would emit two notifications
        for one instant -- redundant traffic, and worse, the ONLY way one stream can
        issue two notifications in a single step, which is precisely the case the
        no-reordering assumption behind the ordinals does not cover. Collapsing here
        means the numbering downstream never has to break such a tie.

    Returns a list of (consumer_key, producer_key, kind) edges, kind being 'send',
    'recv' or 'remote'. The kind picks the RUNTIME CARRIER and cannot be inferred from
    the keys:
    a recv key (step, dst, src, path_key) is indistinguishable from the key of a real
    send on the reverse edge at the same step, which bidirectional traffic produces.
    A 'send' edge orders one send behind another ON THE WIRE and is carried by
    netdepid/netdeps, which the proxy thread enforces against the NIC. A 'recv' edge
    is discharged the moment the proxy marks the recv slot filled -- exactly the event
    depid/deps already encodes and the GPU kernel already waits on -- so it rides that
    path instead. A 'remote' edge names a recv on ANOTHER GPU and rides
    remotedep/remotedeps + remotenotify. See taccl_ncclize._realize_pacing_gates.
    """
    from collections import defaultdict as _dd
    by_src = _dd(list)     # sending gpu -> [(finish, uplink, send key)]
    arrivals = _dd(list)   # receiving gpu -> [(arrival_epoch, recv mirror key)]
    for key, (start, finish) in paced_sends.items():
        step, src, dst, path_key = key
        by_src[src].append((finish, _send_uplink(key), key))
        # A multicast send is ONE transmission (one entry above) landing at every receiver.
        for receiver in receivers_of(dst):
            arrivals[receiver].append((finish, (step, receiver, src, path_key)))

    edges = []
    remote = []            # (consumer key, producer recv mirror key), canonicalized below
    for key, (cstart, _cfin) in paced_sends.items():
        csrc = key[1]
        cuplink = _send_uplink(key)
        # (time, kind_rank, uplink_rank, key), maximised: the latest-landing eligible
        # producer. kind_rank breaks a tie at equal time toward the SEND pool (a netdep
        # costs no XML step); uplink_rank then breaks a tie among sends toward S's own
        # uplink, whose producer frees the very link S needs.
        best = None
        for pfin, puplink, pkey in by_src.get(csrc, ()):
            if pkey == key or pfin > cstart:
                continue
            cand = (pfin, 0 if PACING_PREFER_RECV else 1, 1 if puplink == cuplink else 0, pkey)
            if best is None or cand[:3] > best[:3]:
                best = cand
        for arrival, rkey in arrivals.get(csrc, ()):
            rrank = 1 if PACING_PREFER_RECV else 0
            if arrival <= cstart and (best is None or (arrival, rrank, 0) > best[:3]):
                best = (arrival, rrank, 0, rkey)
        if remote_gates and (best is None or best[0] < cstart):
            # No local clock pins S. Fall back to a remote arrival landing exactly at cstart
            # (anything else is not worth a notification): first a delivery into S's own
            # destination, the op holding the ingress capacity S needs; failing that, one
            # into ANY other GPU, ranked by how many links its transfer shared with S's route.
            cdsts = receivers_of(key[2])
            clinks = _route_links(key)
            rbest = None
            for gpu in [*cdsts, *sorted(g for g in arrivals if g not in cdsts and g != csrc)]:
                for arrival, rkey in arrivals[gpu]:
                    if arrival != cstart:
                        continue
                    if gpu in cdsts:
                        cingress = _recv_downlink(key, receiver=gpu)
                        rank = (1, 1 if _recv_downlink(rkey, mirrored=True) == cingress else 0)
                    else:
                        rank = (0, len(clinks & _route_links(rkey, mirrored=True)))
                    if rbest is None or rank > rbest[0]:
                        rbest = (rank, rkey)
            if rbest is not None:
                remote.append((key, rbest[1]))
                # No continue: the stale local edge is emitted too (below). It does not pin S,
                # but it is what still holds S back on a runtime that ignores remotedep.
        if best is not None:
            edges.append((key, best[3], 'recv' if (best[1] == 1) == PACING_PREFER_RECV else 'send'))

    # One notification per (notifier, waiter, instant). The notifier is the producer
    # recv's GPU (rkey[1]) -- S's destination for the first-choice pool, any GPU for the
    # fallback. The group key needs no arrival time of its own: a remote edge exists only
    # when the arrival lands exactly at the consumer's start, so the consumer's start IS
    # the instant. Iterating in sorted order makes the representative deterministic.
    canonical = {}
    for key, rkey in sorted(remote, key=repr):
        canonical.setdefault((rkey[1], key[1], paced_sends[key][0]), rkey)
    for key, rkey in remote:
        edges.append((key, canonical[(rkey[1], key[1], paced_sends[key][0])], 'remote'))
    return edges


def unpinned_sends(paced_sends, gates):
    """The paced sends the gate manifest could not pin to their own epoch.

    This is the AUTHORITATIVE pacing report, and it is derived from the manifest itself rather
    than re-deriving the rule: a send is pinned iff some emitted edge's producer LANDS EXACTLY at
    that send's start. `_finish_before_start_gates` picks the latest producer landing at or before
    the start, so it happily emits a best-effort edge from a producer that lands EARLY -- which
    orders the send but does not hold it, and the send then fires as soon as its data dependency
    allows. Those are the sends that break the schedule's epoch grid downstream.

    Re-implementing the rule elsewhere is what went wrong before: the stitch's
    flat_schedule.check_network_pacing ran the same predicate over `res.pieces`, a superset of
    what ncclize actually emits, and reported everything pinned while 16 sends were firing an
    epoch early. Reading the manifest cannot drift from the manifest, and it works for every
    schedule source (flat LP and hierarchical alike), so prefer this.

    A producer's landing time depends on its kind. A 'send' edge names a real send, which lands
    when it finishes occupying its uplink. A 'recv' or 'remote' edge names a RECV MIRROR
    (step, gpu, peer, path_key) whose arrival is the finish of the underlying send
    (step, peer, gpu, path_key) -- the same transfer seen from the far end.

    Returns a sorted list of (gpu, start_epoch) for the sends nothing pins.
    """
    return sorted({(key[1], paced_sends[key][0]) for key in unpinned_keys(paced_sends, gates)})


def unpinned_keys(paced_sends, gates):
    """The send keys behind `unpinned_sends`: every paced send with start > 0 that no emitted
    gate's producer lands exactly at."""
    landing = {}
    for key, (_start, finish) in paced_sends.items():
        step, src, dst, path_key = key
        landing[('send', key)] = finish
        for receiver in receivers_of(dst):
            landing[('recv', (step, receiver, src, path_key))] = finish

    pinned = set()
    for consumer, producer, kind in gates:
        at = landing.get(('send' if kind == 'send' else 'recv', producer))
        if at is not None and at == paced_sends[consumer][0]:
            pinned.add(consumer)

    return {key for key, (start, _f) in paced_sends.items() if start > 0 and key not in pinned}


def split_data_held(paced_sends, gates, data_ready):
    """`unpinned_sends`, split by whether the send is still held by its DATA.

    A paced send no gate pins has no paced clock at its start. If its data reaches its sender
    exactly at that start, though, it is not free to fire early: its data dependency (the recv of
    that data) holds it, and it fires when the data lands -- on schedule, as long as the hop that
    delivers the data runs on schedule. That hop is UNPACED (a paced delivery landing at the start
    would have pinned the send already, P3), typically an intra-cell staging transfer, so the send
    is held by ordering rather than by a clock: the right thing to report separately, not as a
    send that fires early.

    `data_ready` maps a send key to the set of epochs its data reaches its sender (one per record
    behind the key; a key is held only if every record behind it is). Returns
    (early, held): sorted (gpu, start) pairs for the sends nothing holds, and for the ones only
    their data holds.
    """
    unpinned = unpinned_keys(paced_sends, gates)
    held = {k for k in unpinned if data_ready.get(k) == {paced_sends[k][0]}}
    view = lambda keys: sorted({(k[1], paced_sends[k][0]) for k in keys})
    return view(unpinned - held), view(held)


def parse_flows_lp(schedule, collective_name, port_qualify=None, gpu_ranks=None):
    """Parse an LP schedule (any collective) the way parse_flows() does for the
    allgather MILP, but generate sends from the nested "8-Chunk paths" so each
    chunk's multipath decomposition can be split into disjoint integer sub-chunk
    pieces.

    The schedule carries S sub-chunks per demand; each is further subdivided into
    M volume pieces (M from _compute_subdivision) so fractional volumes become
    integer piece counts. The chunk_up factor is S * M, and piece p of a demand's
    sub-chunk sc gets

        chunk_id = base * (S * M) + sc * M + p

    where `base` is the base chunk index the taccl collective (before chunk_up)
    assigns to that demand's data. chunk_up fans each base address a out to
    a * (S*M) + local, all inheriting a's pre/postcondition ranks, so `base` must
    match the collective's own indexing or check_implements() will raise. The
    per-collective base index (and how the chunk label c decodes into a
    sub-chunk) is:

      - alltoall(N): base = dst_slot * N + src_slot, with the label interleaving
        destinations, c = sc * N + dst_slot (precondition rank == index % N is
        the source, postcondition rank == index // N is the destination).
      - allgather(N) / broadcast(N, root) / gather(N, root): base = src_slot,
        c = sc. The destination is NOT packed into the label, either because
        there is only one (gather's root) or because every GPU is one (the
        replicating collectives).

    Both are the base's DemandLayout address (_schedule_layout): the chunk
    ADDRESSING is the collective's layout, not the schedule format (which keys
    on the formulation, see is_lp_format).

    Replicating collectives work because src-major labelling makes them work:
    two demands whose paths share a physical hop compute the *same* chunk_id
    there, so the hop is one send that both demands read, and ncclize's
    grouped_sends (a set) dedupes the duplicate. That holds as long as each
    demand's paths carry the whole chunk, which the hierarchical solver's
    sub-chunk refinement guarantees (every volume is exactly 1.0). LABEL_RE-style
    consistency is asserted below rather than assumed, so a fractional
    replicating schedule fails loudly instead of emitting a wrong XML.

    Returns (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map, sorted_epochs,
    flow_completion_epochs, flow_rates, root_dense, pacing_gates, gpu_rank_map, participants,
    layout): root_dense is the dense rank of the root for rooted collectives, else None; factor is
    the chunk_up factor on top of `layout` -- M, the volume pieces per layout chunk.
    """
    v_layout, collective_name = decode_demand(schedule, collective_name)
    if collective_name not in ('alltoall', 'gather', 'allgather', 'broadcast'):
        raise ValueError(f"Unknown LP collective {collective_name!r}")
    rooted = collective_name in ('gather', 'broadcast')

    root_raw = schedule.get('0-Root')
    if rooted and root_raw is None:
        raise ValueError(
            f"{collective_name} schedule is missing the '0-Root' field needed to "
            f"identify the root GPU; re-run the solver to emit it.")

    M = _compute_subdivision(schedule)

    # First pass: collect the id universe and a structured per-demand view.
    raw_ids = set(v_layout.ranks) if v_layout is not None else set()
    switch_raw_ids = set()
    demands = []  # (dst_raw, chunk, src_raw, met_epoch, [(volume_fraction, hops), ...])
    for demand_key, paths in schedule['8-Chunk paths'].items():
        dm = DEMAND_RE.match(demand_key)
        if not dm:
            raise ValueError(f'Could not parse demand key: {demand_key!r}')
        dst_raw, chunk, src_raw, met_epoch = (int(x) for x in dm.group(1, 2, 3, 4))
        raw_ids.update((dst_raw, src_raw))

        path_records = []
        for path in paths:
            hops = []      # (hop_epoch, hop_src_raw, hop_dst_raw, path_key, rate)
            volumes = []
            for _epoch, segment in path:
                sm = PATH_SEGMENT_RE.match(segment)
                if not sm:
                    raise ValueError(f'Could not parse path segment: {segment!r}')
                hop_src_raw, hop_dst_raw = int(sm.group(1)), int(sm.group(2))
                hop_epoch = int(sm.group('epoch'))
                path_key = _parse_switch_path(sm.group('switches'))
                rate = sm.group('rate')
                raw_ids.update((hop_src_raw, hop_dst_raw))
                if path_key:
                    switch_raw_ids.update(path_key)
                if port_qualify is not None:      # see the note in parse_flows()
                    path_key = port_qualify(hop_src_raw, hop_dst_raw, path_key,
                                            src_raw, chunk, hop_epoch)
                volumes.append(_segment_volume(sm))
                hops.append((hop_epoch, hop_src_raw, hop_dst_raw, path_key,
                             None if rate is None else float(rate)))

            # Flow is conserved along a route, so every hop of one path carries
            # the same volume; that shared value is the fraction of the chunk
            # this path delivers.
            v0 = volumes[0]
            for v in volumes[1:]:
                if abs(v - v0) > 1e-6:
                    raise ValueError(
                        f'Path in {demand_key!r} has inconsistent per-hop '
                        f'volumes {volumes}.')
            hops.sort(key=lambda h: h[0])  # order hops by (start) epoch
            path_records.append(
                (Fraction(v0).limit_denominator(MAX_DENOM), hops))
        demands.append((dst_raw, chunk, src_raw, met_epoch, path_records))

    rank_map, num_nodes = _rank_space(raw_ids, gpu_ranks, 'parse_flows_lp')
    switch_rank_map = {raw: idx for idx, raw in enumerate(sorted(switch_raw_ids))}

    # PARTICIPANTS = the GPUs that contribute or receive collective data, i.e. the endpoints of a
    # demand. A GPU that only appears inside a path is a RELAY: it forwards for someone else and
    # owns no data of its own (a TE-CCL passive_node_indices GPU, or a participant acting as a
    # relay for a different pair). The solver labels chunks over the PARTICIPANT count -- see
    # teccl.solvers.demand.participants, which enumerates exactly the non-switch, non-passive
    # GPUs -- so the layout below is over them, never over num_nodes.
    # The two coincide whenever every GPU participates, which is why the full-participation path
    # is bit-for-bit unchanged.
    participants = sorted({d[0] for d in demands} | {d[2] for d in demands})
    if v_layout is not None:
        participants = list(v_layout.ranks)
    if not participants:
        raise ValueError('schedule has no demands, so no participating GPUs')

    root_dense = None
    if rooted:
        if root_raw not in rank_map:
            raise ValueError(
                f"{collective_name} root {root_raw} never appears as a flow endpoint "
                f"in the schedule; cannot map it to a dense rank.")
        root_dense = rank_map[root_raw]

    # The layout's addresses are its chunks (for a uniform collective, S sub-chunks per block,
    # read off the largest label); each is split into M volume pieces, so the chunk_up factor of the
    # collective built from the layout (build_algorithm) is M.
    layout = v_layout or _schedule_layout(collective_name, participants,
                                          max(chunk for _, chunk, _, _, _ in demands), root_raw,
                                          {(d[0], d[2]) for d in demands})
    factor = M

    # Second pass: assign disjoint piece ranges per demand and emit sends.
    # epoch -> {(chunk_id, src_dense, dst_dense): None}, a dict used as an
    # insertion-ordered set. Dedupe is needed because src-major addressing makes N
    # replicating demands label one shared hop identically (that is the point); it
    # must preserve first-seen order so flow-id assignment, which walks these in
    # order, is unchanged for schedules that have no duplicates to remove.
    by_epoch = defaultdict(dict)
    raw_flows = []                 # (epoch, chunk_id, src, dst, path_key, completion, rate)
    # (epoch, src, dst, path_key, base) -> {demand_key: the piece ranges that demand
    # puts on the hop}. The invariant is NOT "one label per hop": one hop legitimately
    # carries many chunks (different `base`s) in an epoch, and one demand's several
    # multipath routes may each cross the same hop with a different slice. What must
    # hold is that two DIFFERENT demands for the SAME data (same base) crossing the
    # same hop slice it identically -- otherwise the same bytes are labelled two ways.
    # Under AllToAll no two demands ever share a base, so this is vacuous; under the
    # replicating collectives that sharing is the norm (see the docstring) and the dedupe below
    # collapses it to a single send. With whole-chunk volumes every range is [0, 1),
    # so this is the guard for a future fractional replicating schedule.
    hop_pieces = defaultdict(lambda: defaultdict(set))
    for dst_raw, chunk, src_raw, met_epoch, path_records in demands:
        dst_dense = rank_map[dst_raw]
        src_dense = rank_map[src_raw]
        # The layout indexes ranks by PARTICIPANT slot (0..P-1), which is neither the raw node id
        # (switches can occupy interior indices, e.g. incast, where GPU ids skip the switch) nor
        # the rank id when some GPUs are passive relays.
        if dst_raw not in layout.destinations(src_raw, chunk):
            raise ValueError(
                f'{collective_name} chunk label {chunk} from raw {src_raw} is wanted by '
                f'{layout.destinations(src_raw, chunk)}, but a demand for it is at raw '
                f'{dst_raw} (rank {dst_dense}).')
        base = layout.address(src_raw, chunk) * M
        cumulative = Fraction(0)
        for v_frac, hops in path_records:
            lo = cumulative * M
            cumulative += v_frac
            hi = cumulative * M
            if lo.denominator != 1 or hi.denominator != 1:
                raise ValueError(
                    f'Non-integral piece range {lo}..{hi} (M={M}) for demand '
                    f'dest {dst_raw} src {src_raw}; volume {v_frac} does not '
                    f'divide the subdivision.')
            lo, hi = int(lo), int(hi)
            for h_idx, (hop_epoch, hsrc_raw, hdst_raw, path_key, rate) in enumerate(hops):
                hsrc, hdst = rank_map[hsrc_raw], rank_map[hdst_raw]
                # A relay forwards only after it has received, so the next hop's
                # start epoch is this hop's completion; the last hop completes
                # when the demand is met.
                if h_idx + 1 < len(hops):
                    completion_epoch = hops[h_idx + 1][0]
                else:
                    completion_epoch = met_epoch
                hop_pieces[(hop_epoch, hsrc, hdst, path_key, base)][
                    (dst_raw, chunk, src_raw)].add((lo, hi))
                for p in range(lo, hi):
                    chunk_id = base + p
                    by_epoch[hop_epoch][(chunk_id, hsrc, hdst)] = None
                    raw_flows.append(
                        (hop_epoch, chunk_id, hsrc, hdst, path_key, completion_epoch, rate))
        if cumulative != 1:
            raise ValueError(
                f'Paths for demand dest {dst_raw} src {src_raw} carry total '
                f'volume {cumulative}, expected exactly 1.')

    for (hop_epoch, hsrc, hdst, _pk, base), by_demand in sorted(hop_pieces.items()):
        if len(by_demand) < 2:
            continue
        slices = {frozenset(v) for v in by_demand.values()}
        if len(slices) > 1:
            offenders = sorted(by_demand)[:2]
            raise ValueError(
                f'Hop {hsrc}->{hdst} (dense) in epoch {hop_epoch} carries different '
                f'pieces of chunk base {base} for demands {offenders[0]} and '
                f'{offenders[1]}: {sorted(by_demand[offenders[0]])} vs '
                f'{sorted(by_demand[offenders[1]])}. The same bytes would be labelled '
                f'two ways. (Only reachable for a replicating collective whose demands '
                f'do not carry whole chunks -- refine the schedule so every volume '
                f'is 1.0.)')

    sorted_epochs = sorted(by_epoch)
    steps_in_order = [list(by_epoch[epoch]) for epoch in sorted_epochs]
    epoch_to_step_idx = {epoch: idx for idx, epoch in enumerate(sorted_epochs)}

    flow_path_keys = {}
    flow_completion_epochs = {}
    flow_rates = {}
    # Per-send link-occupancy window, keyed at OP granularity (one send op per
    # (step, src, dst, path_key); its many chunk pieces share it). start is the
    # send's fine start epoch; finish = start + volume/rate is when the SENDER is
    # done pushing and the uplink frees -- deliberately NOT completion_epoch, which
    # is the data's ARRIVAL (later, includes relay latency) and is the wrong clock
    # for uplink pacing. Under the level's fill-one-epoch rate rule the duration is
    # exactly m; a sub-rate (multi-epoch) send yields a proportionally larger finish,
    # which is what makes the gate robust to that case.
    chunk_size = schedule.get('9-Chunk_Size', 1.0)
    delta = schedule['1-Epoch_Duration']
    paced_sends = {}   # (step_idx, src, dst, path_key) -> (start_fine, finish_fine)
    # A FLAT single-level LP schedule carries no per-flow rate at all: only the hierarchical
    # stitch writes "at rate R". Such a schedule is still paced -- build_algorithm stamps the
    # legacy global rate chunk_size / (M * delta) on every op, under which each piece fills
    # exactly one epoch -- so every send gets a one-epoch window here, the same (start,
    # start + 1) rule the MILP flat path applies. Without it the manifest is empty, nothing
    # gates a later epoch's sends, and they all fire at t=0 alongside the first epoch's.
    # The test is schedule-WIDE, never per flow: in a hierarchical schedule a flow without a
    # rate is deliberately unpaced (an intra-cell hop) and must not become a clock.
    flat_schedule = all(rate is None for *_, rate in raw_flows)
    for hop_epoch, chunk_id, src, dst, path_key, completion_epoch, rate in raw_flows:
        step_idx = epoch_to_step_idx[hop_epoch]
        key = (step_idx, chunk_id, src, dst)
        flow_path_keys[key] = path_key
        flow_completion_epochs[key] = completion_epoch
        if rate is not None:
            prev = flow_rates.setdefault(key, rate)
            if abs(prev - rate) > 1e-9:
                raise ValueError(
                    f'Flow {src}->{dst} chunk {chunk_id} at step {step_idx} carries '
                    f'two different rates ({prev} and {rate}).')
            duration = max(1, round(chunk_size / (M * rate * delta)))
            paced_sends[(step_idx, src, dst, path_key)] = (hop_epoch, hop_epoch + duration)
        elif flat_schedule:
            paced_sends[(step_idx, src, dst, path_key)] = (hop_epoch, hop_epoch + 1)

    pacing_gates = _finish_before_start_gates(paced_sends,
                                              remote_gates=REMOTE_PACING_GATES)

    # Report straight off the manifest (see unpinned_sends): these sends carry at most a
    # best-effort edge from a producer that lands early, so nothing holds them to their epoch and
    # they fire as soon as their data dependency allows. Reported, not fatal -- the schedule is
    # still correct, it just runs off its own epoch grid, which shows up downstream as link
    # oversubscription the solver never planned for.
    early = unpinned_sends(paced_sends, pacing_gates)
    if early:
        print(f'[ncclize] pacing: {len(early)} of {len(paced_sends)} paced sends are not pinned to '
              f'their epoch by any gate -- they will fire early [(gpu, epoch)]: {early[:8]}'
              + ('' if REMOTE_PACING_GATES else
                 ' (P4 remote gates are OFF; TECCL_REMOTE_PACING_GATES=1 covers the '
                 'receiver-side-bottleneck cases)'))
    elif not paced_sends:
        print('[ncclize] pacing: no paced sends, so no gates -- every send fires as soon as its '
              'data dependency allows')
    else:
        print(f'[ncclize] pacing: all {len(paced_sends)} paced sends are pinned to their epoch by '
              f'a gate landing exactly at their start')

    return (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
            sorted_epochs, flow_completion_epochs, flow_rates, root_dense,
            pacing_gates, rank_map, participants, layout)


def parse_sends(schedule, collective_name, port_qualify=None, gpu_ranks=None, multicast=True):
    """Parse a schedule's "10-Sends" section: one record per TRANSMISSION, with every receiver it
    reaches (see multicast_output_design.md). Returns the parse_flows_lp() tuple, so build_algorithm
    only changes which parser it calls.

    A record is {chunk, from, sender, epoch, span, rate, volume, branches: [{to, via, ready}]}, in
    the schedule's own epoch units. `chunk` / `from` are the label the "8-Chunk paths" keys use,
    decoded the same way (through the layout, _schedule_layout); `rate` is GB/s for a paced (network)
    send and null for an unpaced one; `volume` is always 1 -- the section is only written for
    schedules whose sends carry whole (sub-)chunks, so there is no M-way piece subdivision here.

    taccl sees one (chunk, sender, receiver) send PER BRANCH, so check_implements verifies a
    multicast exactly as it verifies one unicast per receiver. What makes it ONE transmission is
    the route key: a record with several branches gets a `routes.Tree` as the path key of every
    branch, which ncclize turns into one send op and one recv per receiver. A one-branch record
    keeps the ordinary unicast key, so a schedule without copy parses to exactly what
    parse_flows_lp() gives. `multicast=False` gives each branch its own unicast key instead -- one
    send per receiver, the pre-multicast output, for a runtime that cannot replicate.

    The pacing window of a paced send is read off the record, (epoch, epoch + span), and keyed
    (step, sender, peer, route) with `peer` the receiver -- or, for a multicast, the sorted receiver
    tuple: one transmission, one entry in the send pool, one arrival per receiver.
    """
    v_layout, collective_name = decode_demand(schedule, collective_name)
    if collective_name not in ('alltoall', 'gather', 'allgather', 'broadcast'):
        raise ValueError(f"Unknown collective {collective_name!r}")
    rooted = collective_name in ('gather', 'broadcast')
    records = schedule['10-Sends']

    # The demand set (participants, root) comes from the "8-Chunk paths" KEYS, exactly as in
    # parse_flows_lp(); the transmissions come from the records.
    raw_ids = set(v_layout.ranks) if v_layout is not None else set()
    switch_raw_ids, demands = set(), []
    for demand_key in schedule['8-Chunk paths']:
        dm = DEMAND_RE.match(demand_key)
        if not dm:
            raise ValueError(f'Could not parse demand key: {demand_key!r}')
        dst_raw, chunk, src_raw, _met = (int(x) for x in dm.group(1, 2, 3, 4))
        raw_ids.update((dst_raw, src_raw))
        demands.append((dst_raw, chunk, src_raw))
    for rec in records:
        if abs(rec['volume'] - 1.0) > 1e-9:
            raise ValueError(f'"10-Sends" record {rec} carries volume {rec["volume"]}; the section '
                             f'is only defined for whole (sub-)chunk sends')
        raw_ids.add(rec['sender'])
        for b in rec['branches']:
            raw_ids.add(b['to'])
            switch_raw_ids.update(b['via'])

    rank_map, num_nodes = _rank_space(raw_ids, gpu_ranks, 'parse_sends')
    switch_rank_map = {raw: idx for idx, raw in enumerate(sorted(switch_raw_ids))}
    participants = sorted({d[0] for d in demands} | {d[2] for d in demands})
    if v_layout is not None:
        participants = list(v_layout.ranks)
    if not participants:
        raise ValueError('schedule has no demands, so no participating GPUs')
    root_dense = root_raw = None
    if rooted:
        root_raw = schedule.get('0-Root')
        if root_raw is None or root_raw not in rank_map:
            raise ValueError(f"{collective_name} schedule has no usable '0-Root' ({root_raw})")
        root_dense = rank_map[root_raw]
    # Whole (sub-)chunk sends: the layout's addresses are the collective's chunks, factor 1.
    layout = v_layout or _schedule_layout(collective_name, participants,
                                          max(c for _, c, _ in demands), root_raw,
                                          {(d[0], d[2]) for d in demands})
    factor = 1

    def chunk_id_of(label, origin_raw):
        """The taccl chunk index of a label: its layout address. An AllToAll label encodes the
        DEMAND's destination -- not a relay hop's receiver, which is why it is read off the label."""
        return layout.address(origin_raw, label)

    def unicast_key(sender, receiver, via, origin, label, epoch):
        key = tuple(via) if via else None
        if port_qualify is not None:      # see the note in parse_flows()
            key = port_qualify(sender, receiver, key, origin, label, epoch)
        return key

    # epoch -> {(chunk_id, src, dst): None}, insertion-ordered: records are written in first-use
    # order, so a schedule without copy reproduces parse_flows_lp()'s order and hence its XML.
    by_epoch = defaultdict(dict)
    entries = []   # (epoch, chunk_id, src, dst, route, completion, rate, peer, span, data_ready)
    # (origin, label, gpu) -> the first epoch that gpu holds the data, over every record (paced
    # or not): when a send's data reaches its sender, for the pacing report's data-held split.
    lands = {}
    for rec in records:
        for b in rec['branches']:
            k = (rec['from'], rec['chunk'], b['to'])
            lands[k] = min(lands.get(k, b['ready']), b['ready'])
    for rec in records:
        sender, epoch, label, origin = rec['sender'], rec['epoch'], rec['chunk'], rec['from']
        data_ready = 0 if sender == origin else lands.get((origin, label, sender))
        src = rank_map[sender]
        branches = rec['branches']
        if multicast and len(branches) > 1:
            cables = port_qualify.tree(rec) if port_qualify is not None else None
            tree = Tree.of((rank_map[b['to']], b['via'], cables and cables[b['to']])
                           for b in branches)
            routes = [tree] * len(branches)
            peer = tree.receivers
        else:
            routes = [unicast_key(sender, b['to'], b['via'], origin, label, epoch)
                      for b in branches]
            peer = None
        for b, route in zip(branches, routes):
            dst = rank_map[b['to']]
            chunk_id = chunk_id_of(label, origin)
            by_epoch[epoch][(chunk_id, src, dst)] = None
            entries.append((epoch, chunk_id, src, dst, route, b['ready'], rec['rate'],
                            dst if peer is None else peer, rec['span'], data_ready))

    sorted_epochs = sorted(by_epoch)
    steps_in_order = [list(by_epoch[epoch]) for epoch in sorted_epochs]
    epoch_to_step_idx = {epoch: idx for idx, epoch in enumerate(sorted_epochs)}

    flow_path_keys, flow_completion_epochs, flow_rates, paced_sends = {}, {}, {}, {}
    # As in parse_flows_lp(): a schedule with no rate anywhere is a flat one, still paced, at one
    # epoch per send; in a schedule that HAS rates, a send without one is deliberately unpaced.
    flat = all(rate is None for *_, rate, _peer, _span, _data in entries)
    send_data = defaultdict(set)   # paced send key -> when its data reaches its sender
    for epoch, chunk_id, src, dst, route, ready, rate, peer, span, data_ready in entries:
        step_idx = epoch_to_step_idx[epoch]
        key = (step_idx, chunk_id, src, dst)
        flow_path_keys[key] = route
        flow_completion_epochs[key] = ready
        if rate is not None:
            prev = flow_rates.setdefault(key, rate)
            if abs(prev - rate) > 1e-9:
                raise ValueError(f'Flow {src}->{dst} chunk {chunk_id} at step {step_idx} carries '
                                 f'two different rates ({prev} and {rate}).')
            paced_sends[(step_idx, src, peer, route)] = (epoch, epoch + span)
            send_data[(step_idx, src, peer, route)].add(data_ready)
        elif flat:
            paced_sends[(step_idx, src, peer, route)] = (epoch, epoch + 1)
            send_data[(step_idx, src, peer, route)].add(data_ready)

    # Remote (P4) gates follow the legacy parser of the same format: parse_flows_lp() derives them,
    # the flat MILP path (parse_flows) never did. Kept so each format's XML is unchanged.
    remote = REMOTE_PACING_GATES and schedule.get('0-Formulation') != 'MILP'
    pacing_gates = _finish_before_start_gates(paced_sends, remote_gates=remote)
    early, held = split_data_held(paced_sends, pacing_gates, send_data)
    if early:
        print(f'[ncclize] pacing: {len(early)} of {len(paced_sends)} paced sends are not pinned to '
              f'their epoch by any gate -- they will fire early [(gpu, epoch)]: {early[:8]}')
    if held:
        print(f'[ncclize] pacing: {len(held)} of {len(paced_sends)} paced sends have no gate but '
              f'start exactly when their data lands over an unpaced hop -- held by that data '
              f'dependency, on time as long as the hop is [(gpu, epoch)]: {held[:8]}')
    if not paced_sends:
        print('[ncclize] pacing: no paced sends, so no gates -- every send fires as soon as its '
              'data dependency allows')
    elif not early and not held:
        print(f'[ncclize] pacing: all {len(paced_sends)} paced sends are pinned to their epoch by '
              f'a gate landing exactly at their start')

    return (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
            sorted_epochs, flow_completion_epochs, flow_rates, root_dense,
            pacing_gates, rank_map, participants, layout)


REDUCING_COLLECTIVES = ('reduce_scatter', 'reduce')


def parse_reduces(schedule, collective_name, port_qualify=None, gpu_ranks=None, merge=True):
    """Parse a reduction's "11-Reduces" section (teccl/reduction.py) into parse_sends()'s tuple.

    A record is {chunk, from, receiver, ready, span, rate, volume, legs: [{from, via, epoch}]}:
    the shard is (`from` = its owner, `chunk` = its label), each leg is one contributor streaming
    its current partial sum toward `receiver`, which holds the merged partial from `ready`. The
    schedule's times are already forward (the mirror happened in the solver's output step).

    Every leg becomes one taccl send of the shard's ADDRESS from the contributor to the receiver
    (taccl_collectives.reduce_scatter / reduce: a shard is one address, each GPU's contribution
    one chunk at it, and check_implements' union proves every contribution reaches its owner).

    A record with several legs is an IN-SWITCH reduction: the legs meet at reducing switches,
    which sum them, and the receiver takes ONE merged stream (teccl/reduction_design.md 8.3).
    Every leg of it gets the record's `routes.ReduceTree` as its path key, which ncclize turns
    into one send per contributor and ONE receive at the receiver whose peer is the contributor
    tuple (`recv="c1,c2"` in the XML). `merge=False` gives each leg its own unicast key instead:
    the receiver then takes every partial itself (same-step fan-in at the GPU), which any runtime
    can execute but which carries the legs' partials separately over the links after the merge
    point -- the reduction counterpart of --no-multicast.

    Addresses: ReduceScatter's shard chunk (owner, label) is its address in an AllGather-kind
    layout over the participants -- uniform, owner_slot * S + label, for a uniform collective,
    and the schedule's own per-owner shard sizes ("12-Demand") for one from a demand file; Reduce has one
    owner (the root), so the label alone. Pacing windows are (leg epoch, leg epoch + span), the
    occupancy of the leg's first link, exactly as parse_sends reads a send's.
    """
    v_layout, collective_name = decode_demand(schedule, collective_name)
    if collective_name not in REDUCING_COLLECTIVES:
        raise ValueError(f'"11-Reduces" in a {collective_name!r} schedule')
    records = schedule['11-Reduces']
    raw_ids = set(v_layout.ranks) if v_layout is not None else set()
    switch_raw_ids, owners, contributors = set(), set(), set()
    for rec in records:
        if len({leg['epoch'] for leg in rec['legs']}) > 1:
            raise ValueError(f'reduce record {rec} has legs in different epochs; the legs of a '
                             f'merge stream together (the mirror of one multicast send)')
        if abs(rec['volume'] - 1.0) > 1e-9:
            raise ValueError(f'"11-Reduces" record {rec} carries volume {rec["volume"]}; the '
                             f'section is only defined for whole (sub-)chunk reductions')
        owners.add(rec['from'])
        raw_ids.update((rec['from'], rec['receiver']))
        for leg in rec['legs']:
            raw_ids.add(leg['from'])
            contributors.add(leg['from'])
            switch_raw_ids.update(leg['via'])

    rank_map, num_nodes = _rank_space(raw_ids, gpu_ranks, 'parse_reduces')
    switch_rank_map = {raw: idx for idx, raw in enumerate(sorted(switch_raw_ids))}
    # PARTICIPANTS: not every leg's sender. A passive GPU RELAYS partials (and merges the ones
    # that meet there) but owns no shard and contributes nothing, so counting it would make the
    # collective expect a shard and an input from it. The layout says who takes part for a
    # demand file, "0-Participants" for any schedule that records it; without either, every
    # ReduceScatter participant owns a shard, so the owners are the participants. Reduce (one
    # owner) falls back to owners | contributors, which is exact under full participation.
    if v_layout is not None:
        participants = list(v_layout.ranks)
    elif schedule.get('0-Participants') is not None:
        participants = sorted(schedule['0-Participants'])
    elif collective_name == 'reduce_scatter':
        participants = sorted(owners)
    else:
        participants = sorted(owners | contributors)
    root_dense = None
    if collective_name == 'reduce':
        root_raw = schedule.get('0-Root')
        if root_raw is None or root_raw not in rank_map:
            raise ValueError(f"reduce schedule has no usable '0-Root' ({root_raw})")
        root_dense = rank_map[root_raw]
    # ReduceScatter: a shard is a block of an AllGather-kind layout over the participants (S
    # chunks per owner for the uniform collective, the schedule's own per-owner counts for a
    # demand file's), and the collective built from it (build_algorithm) has one address per
    # shard chunk, so the factor is 1. Reduce has a single shard, addressed by its label alone:
    # reduce(N, root).chunk_up(S), as before.
    S = max(rec['chunk'] for rec in records) + 1 if records else 1
    if collective_name == 'reduce':
        layout, factor = None, S
    else:
        layout = v_layout or DemandLayout.uniform('allgather', participants, S)
        factor = 1

    def address(owner_raw, label):
        if layout is None:
            return label
        return layout.address(owner_raw, label)

    def route_key(sender, receiver, via, origin, label, epoch):
        key = tuple(via) if via else None
        if port_qualify is not None:
            key = port_qualify(sender, receiver, key, origin, label, epoch)
        return key

    # When a contributor's partial is complete: the last landing of a partial addressed to it.
    complete = defaultdict(int)
    for rec in records:
        k = (rec['from'], rec['chunk'], rec['receiver'])
        complete[k] = max(complete[k], rec['ready'])

    by_epoch = defaultdict(dict)
    entries = []   # (epoch, addr, src, dst, route, completion, rate, span, data_ready)
    for rec in records:
        owner, label, legs = rec['from'], rec['chunk'], rec['legs']
        dst = rank_map[rec['receiver']]
        addr = address(owner, label)
        if merge and len(legs) > 1:
            cables = port_qualify.tree(rec) if port_qualify is not None else None
            tree = ReduceTree.of((rank_map[leg['from']], leg['via'], cables and cables[leg['from']])
                                 for leg in legs)
            routes = [tree] * len(legs)
        else:
            routes = [route_key(leg['from'], rec['receiver'], leg['via'], owner, label,
                                leg['epoch']) for leg in legs]
        for leg, route in zip(legs, routes):
            sender, epoch = leg['from'], leg['epoch']
            src = rank_map[sender]
            by_epoch[epoch][(addr, src, dst)] = None
            entries.append((epoch, addr, src, dst, route, rec['ready'], rec['rate'], rec['span'],
                            complete.get((owner, label, sender), 0)))

    sorted_epochs = sorted(by_epoch)
    steps_in_order = [list(by_epoch[epoch]) for epoch in sorted_epochs]
    epoch_to_step_idx = {epoch: idx for idx, epoch in enumerate(sorted_epochs)}

    flow_path_keys, flow_completion_epochs, flow_rates, paced_sends = {}, {}, {}, {}
    flat = all(rate is None for *_, rate, _span, _data in entries)
    send_data = defaultdict(set)
    for epoch, addr, src, dst, route, ready, rate, span, data_ready in entries:
        step_idx = epoch_to_step_idx[epoch]
        key = (step_idx, addr, src, dst)
        if key in flow_path_keys:
            raise ValueError(f'two reductions of address {addr} from {src} to {dst} in one '
                             f'epoch {epoch}; a node streams its partial of a shard once')
        flow_path_keys[key] = route
        flow_completion_epochs[key] = ready
        if rate is not None:
            flow_rates[key] = rate
            paced_sends[(step_idx, src, dst, route)] = (epoch, epoch + span)
            send_data[(step_idx, src, dst, route)].add(data_ready)
        elif flat:
            paced_sends[(step_idx, src, dst, route)] = (epoch, epoch + 1)
            send_data[(step_idx, src, dst, route)].add(data_ready)

    # Each leg of a merge is a send of its own (one entry in the SEND pool, finishing at
    # epoch + span) and one arrival at the receiver, whose single merged recv is indexed under
    # every leg's mirror key (taccl_ncclize._realize_pacing_gates).
    remote = REMOTE_PACING_GATES and schedule.get('0-Formulation') != 'MILP'
    pacing_gates = _finish_before_start_gates(paced_sends, remote_gates=remote)
    early, held = split_data_held(paced_sends, pacing_gates, send_data)
    if early:
        print(f'[ncclize] pacing: {len(early)} of {len(paced_sends)} paced reductions are not '
              f'pinned to their epoch by any gate -- they will fire early [(gpu, epoch)]: '
              f'{early[:8]}')
    if held:
        print(f'[ncclize] pacing: {len(held)} of {len(paced_sends)} paced reductions are held '
              f'only by their data [(gpu, epoch)]: {held[:8]}')
    if paced_sends and not early and not held:
        print(f'[ncclize] pacing: all {len(paced_sends)} paced reductions are pinned to their '
              f'epoch by a gate landing exactly at their start')

    return (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
            sorted_epochs, flow_completion_epochs, flow_rates, root_dense,
            pacing_gates, rank_map, participants, layout)


def _path_record(end, gpu, switches, cables):
    """One path of a `flows` record: {end: gpu, 'switches'[, 'cables']}, with 'cables' (one per
    hop) only where the path crosses a port-split link."""
    return dict({end: gpu, 'switches': list(switches)},
                **({'cables': list(cables)} if cables else {}))


def _reduce_tree_entries(flow_id, dst, tree, rank_map, entries, physical_port, raw_gpu,
                         topology):
    """build_switch_routes for one in-switch reduction: fill `entries` (switch -> flow -> entry)
    and return the flow's `flows` record. Every programmed switch on the tree forwards to its one
    next programmed switch (or the receiver); one where streams meet also gets a 'reduce' block.
    A predecessor is the previous PROGRAMMED switch or the contributor GPU, chained past
    self-routing switches as for a send; its in-port is the raw wire it arrives on, which faces
    the node just before this switch on the raw path, on the cable that hop took."""
    raw_dst = None if raw_gpu is None else raw_gpu.get(dst)
    for sw in tree.merges():
        if sw not in rank_map:
            raise ValueError(f'flow {flow_id} (in-switch reduction into gpu {dst}) merges at '
                             f'switch {sw}, which takes no forwarding program; it cannot be told '
                             f'to reduce')
    for contributor, raw_key in tree.legs:
        kept = [(i, rank_map[s]) for i, s in enumerate(raw_key) if s in rank_map]
        raw_src = None if raw_gpu is None else raw_gpu.get(contributor)
        cables = tree.cables_from(contributor) or (0,) * (len(raw_key) + 1)
        prev = ('gpu', contributor)
        for n, (orig_idx, switch) in enumerate(kept):
            entry = entries[switch][flow_id]
            is_last = n == len(kept) - 1
            entry['next_hops'].add(('gpu', dst) if is_last else ('switch', kept[n + 1][1]))
            red = entry.setdefault('reduce', {'from': set(), 'in_ports': set()})
            red['from'].add(prev)
            if physical_port is not None and raw_dst is not None and raw_src is not None:
                raw_path = (raw_src, *raw_key, raw_dst)
                here = orig_idx + 1     # this switch's index in raw_path; hop `here` leaves it
                out_port = physical_port(raw_key[orig_idx], raw_path[here + 1], cables[here])
                in_port = physical_port(raw_key[orig_idx], raw_path[here - 1], cables[here - 1])
                if out_port is not None:
                    entry['ports'].add(out_port)
                if in_port is not None:
                    red['in_ports'].add(in_port)
            prev = ('switch', switch)
    # Only a switch where streams MEET reduces; elsewhere the stream just passes.
    for switch in {rank_map[s] for _c, legs in tree.legs for s in legs if s in rank_map}:
        entry = entries[switch][flow_id]
        if len(entry['reduce']['from']) < 2:
            del entry['reduce']
        elif len(entry['next_hops']) != 1:
            raise AssertionError(f'flow {flow_id}: merged stream at switch {switch} leaves toward '
                                 f'{sorted(entry["next_hops"])}')
    return {'dst_gpu': dst, 'legs': [_path_record('src_gpu', c, sw, tree.cables_from(c))
                                     for c, sw in tree.legs]}


def build_switch_routes(flow_manifest, switch_rank_map, programmable_switches=None,
                        physical_port=None, gpu_rank_map=None, topology=None):
    """Build the switch forwarding program, format 2 (multicast_output_design.md section 5).

    flow_manifest is the list of {'flow_id', 'step', 'src', 'dst', 'dsts', 'path_key'} records
    ncclize() writes for its PACED (network) ops. A flow id is a bijection with a physical ROUTE --
    the switch path for a unicast, the routes.Tree (the switch path to every receiver) for a
    multicast -- so the same id appears in several records (one per epoch/chunk that used the
    route), all describing identical forwarding. That bijection is checked here in both
    directions, and written down as the `flows` section, so a reader can look up what an id is.

    The table covers the paced routes only: an unpaced hop is an intra-cell one crossing an
    NVSwitch, which routes on its own and is never programmed from this table.

    programmable_switches, when given, is the set of RAW switch ids that accept a forwarding
    program (Topology.programmable_switch_indices). Only those get entries; every other switch on a
    route is a transparent self-routing hop, chained past (gpu -> nvswitch -> leaf -> spine -> leaf
    -> gpu yields entries on the three network switches, next hops chained leaf -> spine -> leaf ->
    dst gpu). A self-routing switch cannot be told to replicate, so a tree that BRANCHES at one is
    refused. None => every switch is programmable.

    Each entry is the flow's fan-out at that switch: 'ports' is the list of THIS switch's egress
    ports (Topology.port_map numbering) the flow leaves on -- one for a unicast or an unbranched
    tree hop, several where a multicast branches, and a switch REPLICATES a packet to every listed
    port. 'ports' is the only load-bearing key and is omitted without physical_port (no
    --topology), since a port that was not read off a topology is a fiction. 'next_hops' names
    where each copy goes, in the dense numbering used elsewhere ({'type': 'gpu'|'switch', 'id'});
    it is debug, a reader can check any port against it.

    An IN-SWITCH REDUCTION (a routes.ReduceTree, teccl/reduction_design.md 8.3) is a flow too:
    its `flows` entry is {'dst_gpu', 'legs': [{'src_gpu', 'switches'}]}, the switch path from every
    contributor, and every switch on it forwards the (merged) stream to its one next hop. A switch
    where two or more of the tree's streams meet also carries
    'reduce': {'expected': n, 'from': [the n predecessors], 'in_ports': [their ports]}: it sums
    the n streams arriving on those ports and forwards ONE on 'ports'. 'in_ports' is load-bearing
    like 'ports' (and omitted with it); 'from' is debug. A merge at a switch that takes no
    program is refused, as a multicast branching at one is.

    Returns {'format': 2,
             'switch_id_map': {switch_id_str: raw_node_id},
             'flows': {flow_id_str: {'src_gpu', 'branches': [{'dst_gpu', 'switches'[, 'cables']}]}
                                  | {'dst_gpu', 'legs': [{'src_gpu', 'switches'[, 'cables']}]}},
             'switches': {switch_id_str: {flow_id_str: {'ports', 'next_hops'[, 'reduce']}}}}.
    """
    # Rank over the switches this table actually covers, so its ids stay dense 0..k-1 rather than
    # inheriting holes where a filtered-out switch sat.
    if programmable_switches is None:
        rank_map = dict(switch_rank_map)
    else:
        programmable_switches = set(programmable_switches)
        rank_map = {raw: idx for idx, raw in
                    enumerate(sorted(s for s in switch_rank_map if s in programmable_switches))}
    raw_gpu = ({dense: raw for raw, dense in gpu_rank_map.items()}
               if gpu_rank_map is not None else None)

    flows, route_of_id, id_of_route = {}, {}, {}
    entries = defaultdict(lambda: defaultdict(lambda: {'ports': set(), 'next_hops': set()}))
    for record in flow_manifest:
        flow_id, src, path_key = record['flow_id'], record['src'], record['path_key']
        if is_reduce_tree(path_key):
            route = (record['dst'], path_key)
        else:
            route = (src, path_key) if is_tree(path_key) else (src, record['dst'], path_key)
        # The bijection, both directions: one route per id, one id per route.
        if route_of_id.setdefault(flow_id, route) != route:
            raise AssertionError(f'flow id {flow_id} names two routes: {route_of_id[flow_id]} '
                                 f'and {route}')
        if id_of_route.setdefault(route, flow_id) != flow_id:
            raise AssertionError(f'route {route} has two flow ids: {id_of_route[route]} and '
                                 f'{flow_id}')
        if flow_id in flows:
            continue            # the same route in another epoch/chunk: identical forwarding

        if is_reduce_tree(path_key):
            flows[flow_id] = _reduce_tree_entries(
                flow_id, record['dst'], path_key, rank_map, entries, physical_port, raw_gpu,
                topology)
            continue

        if is_tree(path_key):
            branches = [(r, switches, path_key.cables_to(r)) for r, switches in path_key.branches]
        else:
            switches, cables = unqualify_path_key(path_key)
            branches = [(record['dst'], tuple(switches or ()), cables)]
        flows[flow_id] = {'src_gpu': src, 'branches': [_path_record('dst_gpu', d, sw, c)
                                                       for d, sw, c in branches]}

        # A switch where the tree branches must be programmable: nothing else tells it to copy.
        if is_tree(path_key):
            fanout = defaultdict(set)
            for receiver, switches, _c in branches:
                nodes = list(switches) + [('gpu', receiver)]
                for u, v in zip(nodes, nodes[1:]):
                    fanout[u].add(v)
            for sw, nxt in fanout.items():
                if len(nxt) > 1 and sw not in rank_map:
                    raise ValueError(
                        f'flow {flow_id} (multicast from gpu {src}) branches at switch {sw}, '
                        f'which takes no forwarding program; it cannot be told to replicate')

        for dst, raw_key, cables in branches:
            if not raw_key:
                continue  # direct GPU-GPU link, no switch hop involved
            # Keep each surviving switch's ORIGINAL index. Its egress port is a property of the
            # RAW wire leaving it, which is unaffected by whether the switches after it were
            # filtered out as self-routing: chaining past a skipped switch changes where the packet
            # ends up, not which socket it left this one by.
            kept = [(i, rank_map[s]) for i, s in enumerate(raw_key) if s in rank_map]
            if not kept:
                continue  # entirely self-routing (e.g. an intra-node NVSwitch hop)
            raw_dst = None if raw_gpu is None else raw_gpu.get(dst)
            raw_path = (tuple(raw_key) + (raw_dst,)) if raw_dst is not None else None
            for i, (orig_idx, switch) in enumerate(kept):
                is_last = i == len(kept) - 1
                next_hop = ('gpu', dst) if is_last else ('switch', kept[i + 1][1])
                # `port` and the next hop deliberately need not name the same node: the port is
                # the RAW wire leaving this switch, while the next hop chains PAST any self-routing
                # switch filtered out of the table. What MUST hold for that to be safe is that every
                # node skipped between the two is genuinely self-routing and that the last of them
                # is wired to the declared next hop -- otherwise following the port leads somewhere
                # the table never mentions, a silent black hole. Assert it here: on a topology
                # where the port did NOT happen to reach the right host this is the only place the
                # mismatch is still visible.
                if topology is not None and raw_path is not None:
                    declared_raw = raw_dst if is_last else raw_key[kept[i + 1][0]]
                    j = orig_idx + 1
                    skipped = []
                    while j < len(raw_path) and raw_path[j] != declared_raw:
                        skipped.append(raw_path[j])
                        j += 1
                    if j >= len(raw_path):
                        raise ValueError(
                            f"flow {flow_id} route {raw_key} -> gpu {raw_dst}: declared next hop "
                            f"{declared_raw} does not appear downstream of switch "
                            f"{raw_key[orig_idx]}")
                    for skip in skipped:
                        if skip not in set(topology.switch_indices) or skip in rank_map:
                            raise ValueError(
                                f"flow {flow_id}: the table chains switch {raw_key[orig_idx]} "
                                f"straight to {declared_raw}, skipping node {skip}, which is not a "
                                f"self-routing switch -- a reader following 'ports' would land on "
                                f"{skip} with no forwarding entry for it.")
                    if skipped and topology.capacity[skipped[-1]][declared_raw] <= 0:
                        raise ValueError(
                            f"flow {flow_id}: switch {raw_key[orig_idx]}'s port faces "
                            f"{skipped[0]}, but the last skipped node {skipped[-1]} has no link to "
                            f"the declared next hop {declared_raw}; following it would black-hole.")
                entry = entries[switch][flow_id]
                entry['next_hops'].add(next_hop)
                if physical_port is not None and raw_path is not None:
                    # `cables` has one entry per HOP, so hop orig_idx+1 is the one LEAVING this
                    # switch; an unqualified key touches no multi-port link, so every cable is 0.
                    cable = cables[orig_idx + 1] if cables is not None else 0
                    port = physical_port(raw_key[orig_idx], raw_path[orig_idx + 1], cable)
                    if port is not None:
                        entry['ports'].add(port)

    def emit(entry):
        out = {}
        if entry['ports']:
            out['ports'] = sorted(entry['ports'])
        out['next_hops'] = [{'type': t, 'id': i} for t, i in sorted(entry['next_hops'])]
        if 'reduce' in entry:
            red = entry['reduce']
            out['reduce'] = dict({'expected': len(red['from']),
                                  'from': [{'type': t, 'id': i} for t, i in sorted(red['from'])]},
                                 **({'in_ports': sorted(red['in_ports'])}
                                    if red['in_ports'] else {}))
        return out

    return {
        'format': 2,
        'switch_id_map': {str(dense): raw for raw, dense in sorted(
            rank_map.items(), key=lambda kv: kv[1])},
        'flows': {str(fid): flows[fid] for fid in sorted(flows)},
        'switches': {
            str(switch): {str(fid): emit(entry) for fid, entry in sorted(by_flow.items())}
            for switch, by_flow in sorted(entries.items())
        }
    }


def check_switch_routes(routes):
    """The table reproduces every flow's route: following next_hops from the flow's first
    programmed switch reaches exactly its receivers (those whose path crosses a programmed switch),
    each once, through exactly the programmed switches the `flows` entry lists -- and every entry
    has as many ports as next hops when ports are present. Raises on the first mismatch."""
    raw_of = {int(d): raw for d, raw in routes['switch_id_map'].items()}
    dense_of = {raw: d for d, raw in raw_of.items()}
    table = routes['switches']
    for fid, flow in routes['flows'].items():
        if 'legs' in flow:
            _check_reduce_flow(fid, flow, dense_of, table)
            continue
        want_gpus, want_switches = set(), set()
        firsts = set()
        for b in flow['branches']:
            kept = [dense_of[s] for s in b['switches'] if s in dense_of]
            if kept:
                want_gpus.add(b['dst_gpu'])
                want_switches.update(kept)
                firsts.add(kept[0])
        if not want_gpus:
            continue
        if len(firsts) != 1:
            raise AssertionError(f'flow {fid} enters the programmed fabric at {sorted(firsts)}')
        got_gpus, got_switches = [], set()
        frontier = [firsts.pop()]
        while frontier:
            sw = frontier.pop()
            if sw in got_switches:
                raise AssertionError(f'flow {fid} revisits switch {sw}')
            got_switches.add(sw)
            entry = table.get(str(sw), {}).get(fid)
            if entry is None:
                raise AssertionError(f'flow {fid} reaches switch {sw}, which has no entry for it')
            if 'ports' in entry and len(entry['ports']) != len(entry['next_hops']):
                raise AssertionError(f'flow {fid} at switch {sw}: {entry["ports"]} ports for '
                                     f'{len(entry["next_hops"])} next hops')
            for hop in entry['next_hops']:
                (got_gpus.append if hop['type'] == 'gpu' else frontier.append)(hop['id'])
        if sorted(got_gpus) != sorted(want_gpus) or got_switches != want_switches:
            raise AssertionError(
                f'flow {fid}: the table reaches gpus {sorted(got_gpus)} via switches '
                f'{sorted(got_switches)}, but the route is gpus {sorted(want_gpus)} via switches '
                f'{sorted(want_switches)}')


def _check_reduce_flow(fid, flow, dense_of, table):
    """check_switch_routes for an in-switch reduction: from every contributor, following the one
    next hop per switch reaches the receiver through exactly the leg's programmed switches; a
    switch reduces exactly where the legs meet, expecting one stream per distinct predecessor,
    and with as many in_ports as streams when ports are present."""
    preds = defaultdict(set)
    for leg in flow['legs']:
        kept = [dense_of[s] for s in leg['switches'] if s in dense_of]
        prev = ('gpu', leg['src_gpu'])
        for sw in kept:
            preds[sw].add(prev)
            prev = ('switch', sw)
        walked, sw = [], kept[0] if kept else None
        while sw is not None:
            walked.append(sw)
            entry = table.get(str(sw), {}).get(fid)
            if entry is None:
                raise AssertionError(f'flow {fid} reaches switch {sw}, which has no entry for it')
            if len(entry['next_hops']) != 1:
                raise AssertionError(f'flow {fid} (a reduction) leaves switch {sw} toward '
                                     f'{entry["next_hops"]}; a merged stream has one next hop')
            hop = entry['next_hops'][0]
            if hop['type'] == 'gpu':
                if hop['id'] != flow['dst_gpu']:
                    raise AssertionError(f'flow {fid} lands on gpu {hop["id"]}, not its receiver '
                                         f'{flow["dst_gpu"]}')
                sw = None
            else:
                sw = hop['id']
            if len(walked) > len(table) + 1:
                raise AssertionError(f'flow {fid} loops through switches {walked}')
        if walked != kept:
            raise AssertionError(f'flow {fid}: contributor {leg["src_gpu"]} follows switches '
                                 f'{walked} through the table, but its leg is {kept}')
    for sw, p in preds.items():
        entry = table[str(sw)][fid]
        red = entry.get('reduce')
        if len(p) < 2:
            if red is not None:
                raise AssertionError(f'flow {fid} reduces at switch {sw}, where one stream passes')
            continue
        if red is None or red['expected'] != len(p):
            raise AssertionError(f'flow {fid} at switch {sw}: {len(p)} streams meet, but the entry '
                                 f'expects {None if red is None else red["expected"]}')
        if 'in_ports' in red and len(red['in_ports']) != len(p):
            raise AssertionError(f'flow {fid} at switch {sw}: {len(red["in_ports"])} in_ports for '
                                 f'{len(p)} streams')


class TeCCLTopology:
    """Minimal topology shim satisfying the interface ncclize()/Algorithm need.

    `links[dst][src]` is built from the schedule -- the max number of times a given src->dst edge
    is used within any single epoch (counted on the raw per-chunk list, BEFORE make_intervals
    merges contiguous chunks into one op). Historically that integer did DOUBLE DUTY: the channel
    allocator round-robins each edge's flows across `link(src,dst)` channels
    (_allocate_channels_match_topology), AND Algorithm.make_implementation checks it as a bandwidth
    capacity (bandwidth_constraints -> `util <= bw * rounds`).

    That coupling both OVER-ALLOCATES channels (the pre-merge concurrency count, not the physical
    link parallelism) and pins the channel count to the bandwidth demand. But the bandwidth check
    is TAUTOLOGICAL here: `bw` is set to the max-over-epochs concurrency and `util` is that same
    concurrency with rounds=1, so `util <= bw*1` holds by construction and catches nothing. The
    REAL capacity guarantees live in TE-CCL's own rate-based asserts against the real fine topology
    (reconstruct._assert_rate_within_capacity, stitch.assert_link_capacity), which model the
    rate-paced runtime the round-based taccl check cannot.

    So in PHYSICAL mode (a real fine Topology is fed in, `physical_replicas=True`) we:
      * report `link(src,dst) = 1` for each used edge -- the physical point-to-point parallelism
        (TE-CCL topologies model bandwidth, not multi-rail counts), so channels = one per distinct
        switch path, no per-chunk multiplier; same-path flows sharing a channel stay correctly
        ordered (same route => departure order == arrival order), so this is correct, not just
        smaller; and
      * emit NO bandwidth_constraints, skipping the tautological self-check (TE-CCL already
        verified real capacity upstream). This is what lets `link=1` stand without tripping
        `util <= bw*rounds`.
    Default (no real topology, e.g. a flat single-level schedule) keeps the schedule-inferred
    counts and the (harmless, tautological) check, so those paths are byte-for-byte unchanged.
    """

    def __init__(self, name, num_nodes, steps, physical_replicas=False):
        self.name = name
        self._num_nodes = num_nodes
        self.physical_replicas = physical_replicas
        self.switches = []  # TE-CCL's switch hops are not modeled as separate
                             # topology elements; see note in parse_flows().

        # links[dst][src] = per-epoch concurrency on that edge (used edges are those with > 0).
        self.links = [[0] * num_nodes for _ in range(num_nodes)]
        for sends in steps:
            per_epoch_count = defaultdict(int)
            for _, src, dst in sends:
                per_epoch_count[(src, dst)] += 1
            for (src, dst), count in per_epoch_count.items():
                self.links[dst][src] = max(self.links[dst][src], count)

    def num_nodes(self):
        return self._num_nodes

    def link(self, src, dst):
        used = self.links[dst][src]
        if self.physical_replicas:
            # One physical link per used edge; bandwidth is handled by rate-pacing + TE-CCL's own
            # capacity asserts, not by this count.
            return 1 if used > 0 else 0
        return used

    def bandwidth_constraints(self):
        if self.physical_replicas:
            # Tautological here and redundant with TE-CCL's rate-based capacity asserts; skipping it
            # is what lets the physical link count (1) stand instead of the concurrency count.
            return
        for dst, dst_links in enumerate(self.links):
            for src, lk in enumerate(dst_links):
                if lk > 0:
                    yield ([src], [dst], lk, f'{src}->{dst}')


def _rank_space(raw_ids, gpu_ranks, where):
    """(rank_map, num_nodes) for the GPU ids a schedule mentions.

    Default (gpu_ranks None): rank ids are DENSE over the ids that appear, which is what every
    full-participation schedule wants -- TE-CCL topologies can put switches at interior indices
    (NDv2's switch is node 0), so the GPU ids need not start at 0 or be contiguous.

    gpu_ranks = G: the rank space is 0..G-1 and the map is the IDENTITY, so a GPU keeps its
    original topology index in the emitted XML. build_algorithm passes this only when the real
    topology's own GPUs are exactly 0..G-1, i.e. when identity is the honest mapping; it is what
    lets a partial-participation schedule address the machine it was solved on instead of
    silently re-seating its participants onto ranks 0..K-1.
    """
    if gpu_ranks is None:
        return {raw: idx for idx, raw in enumerate(sorted(raw_ids))}, len(raw_ids)
    stray = sorted(r for r in raw_ids if not 0 <= r < gpu_ranks)
    if stray:
        raise ValueError(
            f"{where}: GPU id(s) {stray} fall outside the 0..{gpu_ranks - 1} rank space of the "
            f"supplied topology; wrong --topology for this schedule.")
    return {raw: raw for raw in range(gpu_ranks)}, gpu_ranks


def _build_collective(collective_name, num_nodes, root_dense, participants=None, layout=None,
                      rank_map=None, explicit=False):
    """The taccl collective for a schedule's collective identity: `collective_name` is the uniform
    one it has the shape of (decode_demand), `explicit` whether its sizes came from a demand file.

    Kept separate from the parser so both format branches dispatch the same way:
    the format (LP vs MILP) and the collective identity are independent axes, and
    the MILP branch's old hardcoded allgather() was an artifact of
    scheduler._resolve_formulation defaulting ALLGATHER -> MILP.

    PARTIAL PARTICIPATION. `participants` is the ranks that contribute and receive collective
    data; the other ranks of `num_nodes` exist and may RELAY but own no data (TE-CCL's
    TopologyParams.passive_node_indices). When it is a strict subset, the collective is built
    over the participants while the rank space stays the full machine, so GPU ids in the emitted
    XML remain the topology's own indices. participants == every rank reduces exactly to the
    plain collective, so the ordinary full-participation path is unchanged. AllToAll, AllGather
    and ReduceScatter have it; Gather, Broadcast and Reduce refuse it.

    LAYOUT. Every collective but Reduce is built from the chunk `layout` the parser decoded the
    labels with (taccl_collectives.from_layout / reduce_scatter_from_layout): one chunk per layout
    address, held and wanted by the ranks `rank_map` gives the layout's nodes. Uniform blocks give
    exactly the chunks the per-rank collective chunked up by its block size did; a demand file's keep
    their own sizes. The parsers' chunk_up factor is relative to the layout (M volume pieces, or 1).
    Reduce has no layout (its single shard is addressed by its label) and keeps reduce(N, root),
    chunked up by the parser's factor.
    """
    from taccl_collectives import from_layout, reduce, reduce_scatter_from_layout

    v = 'V' if explicit else ''
    partial = participants is not None and len(participants) < num_nodes
    if collective_name in (ALLTOALL, ALLGATHER):
        return from_layout(num_nodes, layout, rank_map, f'{collective_name.capitalize()}{v}')
    if collective_name == 'reduce_scatter':
        # Over the layout's participants only; a passive GPU is a data-less rank that relays
        # (ncclize copies a relay's first partial into scratch, see taccl_ncclize `initialized`).
        return reduce_scatter_from_layout(num_nodes, layout, rank_map, f'ReduceScatter{v}')
    if partial:
        raise NotImplementedError(
            f"{collective_name} with partial participation ({len(participants)} of {num_nodes} "
            f"GPUs contributing) is not implemented; only alltoall, allgather and "
            f"reduce_scatter have a participant-subset collective. Re-solve with every GPU "
            f"participating, or add the subset builder to taccl_collectives.")
    if collective_name in ('gather', 'broadcast', 'reduce'):
        if root_dense is None:
            raise ValueError(
                f"{collective_name} needs a root; the schedule has no '0-Root' field.")
        if collective_name == 'reduce':
            return reduce(num_nodes, root_dense)
        return from_layout(num_nodes, layout, rank_map, collective_name.capitalize(), root_dense)
    raise NotImplementedError(
        f"No taccl collective mapping for {collective_name!r}")


def _build_port_qualifier(schedule, topology, lp_format, multicast=True):
    """Run the post-solve port split and return (qualify, assignment), or (None, None).

    Returns None unless the topology actually declares a multi-port link, so every topology
    today -- none of which do -- takes exactly the path it takes now, with no port machinery in
    the emitted output at all.

    The split is computed once, here, from the schedule and the real fine topology, and the
    resulting per-(flow, link) port is folded into the path key at parse time. That makes the
    port part of a route's IDENTITY, which is what the two consumers need: the channel allocator
    partitions each edge's flows by path key, and the flow id is a bijection with (src, dst,
    path key), so two flows down the same switch sequence on different ports get different flow
    ids and therefore different forwarding entries.

    The capacity assert runs before anything is emitted: if the split cannot fit the schedule
    onto real ports, that is a fact about the topology and the solve, and it should stop the
    emission rather than silently produce a program that overruns a port.

    With `multicast` (the default, as build_algorithm emits), a multicast send is ONE
    transmission: its tree is packed as one route, each of its links charged once and given one
    port (port_split.TreeFlow), and parse_sends reads those ports with `qualify.tree`. With
    multicast=False every branch is its own unicast send, so every "7-Flows" line is a load of its
    own, as before.

    A reduction ("11-Reduces") has no "7-Flows": its legs stand in for them
    (port_split.reduce_flow_lines), with an in-switch reduction's legs one tree like a multicast
    send's branches (`multicast` is parse_reduces' `merge`). Its legs carry whole chunks, so the
    grid has no subdivision.
    """
    if topology is None or not getattr(topology, 'ports', None):
        return None, None
    try:                                  # sibling module; this file runs both as a script
        from port_split import (PortQualifier, assign_ports, assert_port_capacity,  # noqa: E402
                                flow_loads, occupancy_grid, reduce_flow_lines)
    except ImportError:                   # ... and as part of the teccl package
        from teccl.ncclize.port_split import (PortQualifier, assign_ports, assert_port_capacity,
                                              flow_loads, occupancy_grid, reduce_flow_lines)

    if '11-Reduces' in schedule:
        schedule = dict(schedule, **{'7-Flows': reduce_flow_lines(schedule)})
        lp_format = False
    subdivision = _compute_subdivision(schedule) if lp_format else 1
    loads = flow_loads(schedule, occupancy_grid(schedule, subdivision), trees=multicast)
    assignment = assign_ports(loads, topology.port_count, topology.port_capacity)
    assert_port_capacity(loads, assignment, topology.port_count, topology.port_capacity)
    if assignment.repaired_links:
        repaired = assignment.repaired_links.values()
        open_ = sum(not r.proven for r in repaired)
        print(f"[ncclize] port split: {len(repaired)} link(s) the greedy packing could not place "
              f"were assigned in start order and rejoined; {sum(r.split_flows for r in repaired)} "
              f"flow(s) split there, {sum(r.extra_ports for r in repaired)} extra port(s)"
              f"{f' ({open_} link(s) may not have the fewest possible)' if open_ else ''}")
    return PortQualifier(assignment, topology.port_count), assignment


def build_algorithm(schedule, name='teccl', topology=None, multicast=True):
    """Build the taccl Algorithm from a TE-CCL schedule.

    `topology` is the real fine Topology, when the caller has it (the hierarchical driver passes
    the object; the CLI constructs it from --topology). Supplying it switches TeCCLTopology into
    PHYSICAL mode: one channel replica per used link and no (tautological) taccl bandwidth check --
    the fix for the channel over-allocation. Omitted (None) keeps the schedule-inferred behaviour
    every flat single-level schedule relies on.

    A schedule carrying "10-Sends" (the hierarchical stitch, the flat MILP) is parsed from those
    transmission records by parse_sends(); one without it by the legacy string parsers.
    `multicast=False` emits each receiver of a multicast send as its own unicast send -- the
    pre-multicast output, for a runtime that cannot replicate (it oversubscribes the sender's
    uplink by the fan-out, which is why it is opt-in). In a reduction it likewise emits every leg
    of an in-switch merge as its own unicast partial, summed at the receiving GPU instead of the
    switch (parse_reduces' `merge`).
    """
    from taccl_algorithm import Algorithm, Step
    from taccl_instance import Instance
    from helpers import build_gpu_epoch_view

    # The collective *identity* (which taccl collective to build) and the
    # schedule *format* (which parser to run) are independent: the LP now solves
    # several collectives in one nested format, while the allgather MILP has its
    # own flat format.
    collective_name = detect_collective(schedule)
    base = decode_demand(schedule, collective_name)[1]
    explicit = '12-Demand' in schedule
    lp_format = is_lp_format(schedule)
    port_qualify, _port_assignment = _build_port_qualifier(schedule, topology, lp_format,
                                                              multicast=multicast)

    # With a real topology in hand, keep the GPUs' ORIGINAL indices as rank ids instead of
    # densifying over the ids the schedule happens to mention. That matters as soon as some GPUs
    # do not participate: densifying would re-seat the participants onto ranks 0..K-1 and quietly
    # change their PLACEMENT (on mini_1gpu_1nic, participants gpu0/gpu2 sit on different leaves,
    # while ranks 0/1 share leaf0), so an XML read back against the same topology would describe a
    # different machine. Only honest when the topology's own GPUs are exactly 0..G-1; TE-CCL
    # allows switches at interior indices (NDv2's switch is node 0), and there densifying is the
    # only correct choice, so fall back to it.
    gpu_ranks = None
    if topology is not None:
        gpus = [i for i in range(len(topology.capacity))
                if i not in set(topology.switch_indices)]
        if gpus == list(range(len(gpus))):
            gpu_ranks = len(gpus)

    if '11-Reduces' in schedule:
        (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
         sorted_epochs, flow_completion_epochs, flow_rates, root_dense,
         pacing_gates, gpu_rank_map, participants, layout) = parse_reduces(
            schedule, collective_name, port_qualify, gpu_ranks, merge=multicast)
        collective = _build_collective(base, num_nodes, root_dense, participants, layout,
                                       gpu_rank_map, explicit)
    elif '10-Sends' in schedule:
        (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
         sorted_epochs, flow_completion_epochs, flow_rates, root_dense,
         pacing_gates, gpu_rank_map, participants, layout) = parse_sends(
            schedule, collective_name, port_qualify, gpu_ranks, multicast=multicast)
        collective = _build_collective(base, num_nodes, root_dense, participants, layout,
                                       gpu_rank_map, explicit)
    elif lp_format:
        (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
         sorted_epochs, flow_completion_epochs, flow_rates, root_dense,
         pacing_gates, gpu_rank_map, participants, layout) = parse_flows_lp(
            schedule, collective_name, port_qualify, gpu_ranks)
        collective = _build_collective(base, num_nodes, root_dense, participants, layout,
                                       gpu_rank_map, explicit)
    else:
        # parse_flows takes the collective for the same reason parse_flows_lp does:
        # it decides the chunk ADDRESSING (src-major vs alltoall's dst-major), which
        # is independent of the format branch we are in.
        (num_nodes, factor, steps_in_order, flow_path_keys, switch_rank_map,
         sorted_epochs, flow_completion_epochs, gpu_rank_map, participants,
         layout) = parse_flows(schedule, collective_name, port_qualify, gpu_ranks)
        flow_rates = {}
        collective = _build_collective(base, num_nodes, schedule.get('0-Root'), participants,
                                       layout, gpu_rank_map, explicit)
        # Flat single-level schedule: every send occupies its epoch for exactly one
        # epoch, so the link-occupancy finish is start+1 for all of them. Same
        # finish-before-start rule as the LP path -> gate the first send of each epoch
        # on the previous epoch's send, never same-epoch sends.
        #
        # The key MUST carry the flow's real path key, not None. A gate is matched against
        # op identities in taccl_ncclize._realize_pacing_gates, which key on (step, gpu,
        # peer, op.path_key); a manifest keyed on None matches nothing the moment a flow
        # crosses a switch -- i.e. on every switched topology -- and every gate is dropped
        # silently, leaving the XML unpaced (all sends at step 0, each at the full per-op
        # rate, so a GPU's uplink is emitted at N x its capacity).
        flat_sends = {}
        for step_idx, sends in enumerate(steps_in_order):
            start = sorted_epochs[step_idx]
            for chunk_id, src, dst in sends:
                path_key = flow_path_keys.get((step_idx, chunk_id, src, dst))
                flat_sends[(step_idx, src, dst, path_key)] = (start, start + 1)
        pacing_gates = _finish_before_start_gates(flat_sends)

    gpu_epoch_view = build_gpu_epoch_view(
        steps_in_order, sorted_epochs, num_nodes, flow_completion_epochs)

    # `factor` is the chunk_up() multiplier on top of the layout's chunks: M for the LP (the
    # M-way volume subdivision this converter introduces to make fractional volumes integral),
    # 1 for whole-chunk schedules, and Reduce's S (its single shard is not a layout).
    if factor > 1:
        collective = collective.chunk_up(factor)

    if topology is not None:
        # A real fine topology was supplied: sanity-check it against the schedule, then run
        # TeCCLTopology in physical mode (one channel per link, no tautological bandwidth check).
        # The schedule's GPUs are exactly the non-switch nodes of the fine topology; a mismatch
        # means the wrong --topology was passed, which would silently mis-scale channels.
        real_gpus = len(topology.capacity) - len(topology.switch_indices)
        if num_nodes != real_gpus:
            raise ValueError(
                f"topology {type(topology).__name__} has {real_gpus} non-switch GPU(s) but the "
                f"schedule has {num_nodes}; wrong topology for this schedule.")
        topology = TeCCLTopology(name, num_nodes, steps_in_order, physical_replicas=True)
    else:
        topology = TeCCLTopology(name, num_nodes, steps_in_order)

    steps = [Step(1, sends) for sends in steps_in_order]

    instance = Instance(steps=len(steps), extra_rounds=0, chunks=factor)

    algo = Algorithm.make_implementation(
        collective, topology, instance, steps, cont=False, suffix='-teccl')
    _attach_demand(algo, schedule, collective_name, layout, factor, gpu_rank_map)
    # The plan's times, for ncclize's op ordering (reductions of a slot, NVLink sends): the epoch
    # each step starts in, and the epoch each flow (step, address, src, dst) has landed by.
    algo.step_starts = sorted_epochs
    algo.flow_landings = flow_completion_epochs

    # Physical send rate (GB/s) per unit piece sent, so a merged op of `cnt` pieces
    # gets rate = cnt * piece_rate.
    #
    # PREFERRED: a per-flow rate carried in the schedule ("at rate R" on a segment).
    # The level of the solve that produced a flow is the only place that knows its
    # own epoch duration and capacity model, so it computes the rate and emits it;
    # this function must not re-derive one. A hierarchical schedule mixes flows from
    # several levels -- its epoch axis is the FINEST level's, so a single global
    # rate derived from "1-Epoch_Duration" would be wrong for every other level --
    # and flows a level chose not to pace carry no rate at all.
    #
    # LEGACY fallback, for flat single-level schedules with no per-flow rate: every
    # "chunk"/"sub-chunk" is one chunk_size, and the LP converter split each into M
    # volume pieces of chunk_size/M, so volume v -> round(v*M) pieces gives
    # v*chunk_size/epoch back. In the allgather MILP format each "Chunk C from S"
    # piece is already a full chunk_size (no extra 1/M division).
    if flow_rates:
        piece_rate = flow_rates
    else:
        epoch_duration = schedule['1-Epoch_Duration']
        chunk_size = schedule.get('9-Chunk_Size', 1.0)
        if lp_format:
            piece_rate = chunk_size / (_compute_subdivision(schedule) * epoch_duration)
        else:
            piece_rate = chunk_size / epoch_duration

    return (algo, flow_path_keys, switch_rank_map, gpu_epoch_view, piece_rate,
            pacing_gates, gpu_rank_map)


def _attach_demand(algo, schedule, collective_name, layout, factor, rank_map):
    """Record on `algo` what the XML of a schedule from a demand file needs beyond its ops: the
    layout its chunks follow, the XML chunks per layout chunk (`factor`), the raw node -> XML rank
    map, the demand's own name (`coll`, the <algo coll> attribute) and the bytes of one XML chunk
    (`chunk_bytes`, <algo chunkbytes>). A uniform collective's schedule gets None for both, so its
    <algo> is named by its collective.

    One XML chunk is the root chunk (12-Demand unit_bytes) split by the sub-chunk refinement Q and
    by the M volume pieces, so it may be a fraction of a byte's multiple; the simulator takes it as
    given. A rounded-up (ceil) block's last chunk is partly padding and is simulated as sent."""
    algo.collective_name = collective_name
    algo.demand_layout = layout
    algo.xml_subdivision = factor
    algo.xml_rank_of = dict(rank_map)
    algo.chunk_bytes = algo.coll = None
    section = schedule.get('12-Demand')
    if section is not None:
        algo.coll = collective_name
        refinement = int(section.get('refinement', 1))
        algo.chunk_bytes = section['unit_bytes'] / (refinement * factor)
        chunk_gb = schedule.get('9-Chunk_Size')
        if chunk_gb is not None and not math.isclose(chunk_gb * 1e9,
                                                     section['unit_bytes'] / refinement,
                                                     rel_tol=1e-6):
            raise ValueError(f'"9-Chunk_Size" {chunk_gb} GB is not the 12-Demand chunk '
                             f'{section["unit_bytes"]} B / refinement {refinement}')


def layout_sidecar(schedule, algo):
    """The `<xml>.layout.json` written beside the XML of a schedule from a demand file: per rank, how
    many XML chunks it sends to and receives from every other rank and where they sit in its
    buffers, in chunks and in requested bytes, plus the padding the rounding cost. The XML's own
    buffers follow it -- ncclize gives buffer slots in sorted-address order, and the layout's
    addresses are chosen so that order is send-buffer order and receive-buffer order -- and
    verify_ncclize's layout check recomputes it independently from the schedule. None for a
    uniform collective."""
    section = schedule.get('12-Demand')
    if section is None:
        return None
    layout, F, rank_of = algo.demand_layout, algo.xml_subdivision, algo.xml_rank_of
    ranks = list(layout.ranks)
    kind = layout.shape()
    size_of = {read_record(t, section['op']): (int(t['bytes']), int(t['chunks']))
               for t in section['transfers']}
    # Per block: one entry per (source, destination) for AllToAll, one per source for the rest.
    slot = {r: i for i, r in enumerate(ranks)}
    shape = (len(ranks),) * (2 if kind == ALLTOALL else 1)
    counts, requested = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)
    padding = 0
    for b in layout.blocks:
        at = (slot[b.src], slot[b.dsts[0]]) if kind == ALLTOALL else slot[b.src]
        nbytes, chunks = size_of[(b.src, b.dsts)]
        counts[at], requested[at] = b.chunks * F, nbytes
        padding += (chunks * section['unit_bytes'] - nbytes) if b.receivers else 0

    def displs(c):
        return (np.cumsum(c) - c).tolist()

    per_rank = []
    for i, r in enumerate(ranks):
        if kind == ALLTOALL:
            send, recv = counts[i], counts[:, i]
            entry = {'send_chunks': send.tolist(), 'send_displs': displs(send),
                     'recv_chunks': recv.tolist(), 'recv_displs': displs(recv),
                     'send_bytes': requested[i].tolist(), 'recv_bytes': requested[:, i].tolist()}
        else:
            # AllGatherV: rank r's block, and every block in its output; ReduceScatterV: every
            # shard in its input, its own shard in its output -- the same counts either way.
            entry = {'chunks': int(counts[i]), 'bytes': int(requested[i])}
        per_rank.append({'node': r, 'rank': rank_of[r], **entry})
    out = {
        'collective': algo.collective_name,
        'kind': kind,
        'ranks': ranks,
        'xml_ranks': [rank_of[r] for r in ranks],
        'unit_bytes': section['unit_bytes'],
        'refinement': int(section.get('refinement', 1)),
        'subdivision': F,
        'chunk_bytes': algo.chunk_bytes,
        'rounding': section.get('rounding'),
        'padding_bytes': padding,
        'per_rank': per_rank,
    }
    if kind != ALLTOALL:
        out['displs'] = displs(counts)       # each block's offset in the concatenated buffer
    return out


def write_layout_sidecar(xml_path, schedule, algo):
    """Write layout_sidecar() to `<xml_path>.layout.json` (nothing for a uniform collective).
    Returns the path written, or None."""
    sidecar = layout_sidecar(schedule, algo)
    if sidecar is None:
        return None
    path = f'{xml_path}.layout.json'
    with open(path, 'w') as f:
        json.dump(sidecar, f, indent=1)
    return path


# A same-step fan-in partial at least this large (bytes) is reduced by a chained rrc instead of
# scratch + `re` (taccl_ncclize.ncclize, teccl/reduction_design.md section 8.2.2). Measured on
# the 3-node V100 testbed, 2026-11-28: the chain wins from 256 KB up and loses ~4 us at 16 KB;
# 64 KB was not measured, so the crossover is somewhere in (16 KB, 256 KB].
FANIN_CHAIN_MIN_BYTES = 256 * 1024
FANIN_POLICIES = ('auto', 'chain', 'scratch', 'all-scratch')


def fanin_chain_min_cnt(schedule, policy='auto', min_bytes=FANIN_CHAIN_MIN_BYTES):
    """taccl_ncclize.ncclize's `fanin_chain_min_cnt` for this schedule: the smallest receive, in
    XML chunks, whose same-step fan-in partials are chained rrc ops (None: never, 0: always).

    `auto` chains a partial of at least `min_bytes`. One XML chunk of a reduction is one
    "11-Reduces" record's (sub-)chunk, "9-Chunk_Size" GB (the solvers' decimal GB; the
    hierarchical stitch writes its refined chunk), so a receive of cnt chunks is
    cnt * 9-Chunk_Size * 1e9 bytes. Only reductions have fan-in partials; for anything else
    the value is unused."""
    if policy not in FANIN_POLICIES:
        raise ValueError(f'fan-in policy {policy!r}; one of {FANIN_POLICIES}')
    if policy in ('chain', 'all-scratch'):     # all-scratch rewrites the chained form
        return 0
    if policy == 'scratch' or '11-Reduces' not in schedule:
        return None
    chunk_bytes = schedule.get('9-Chunk_Size', 1.0) * 1e9
    # A float hair under the threshold (e.g. 256 KiB written as 0.000262144 GB) still chains.
    return max(1, math.ceil(min_bytes / chunk_bytes - 1e-9))


def load_topology(name, chunk_size=1.0):
    """Construct a real fine Topology by class name or `.topo` DSL file path, for --topology.

    The fine topologies are all constructible from just their name + chunk_size (the structure is
    fixed in the class); chunk_size does not affect the link structure the channel allocator reads,
    so the default is fine. The hierarchical driver, which already holds the Topology object, should
    pass it to build_algorithm directly instead of going through here.
    """
    # This module is usually run as a script with teccl/ncclize on sys.path (for the taccl_* imports),
    # so the `teccl` package root is not importable yet -- add the repo root.
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from teccl.input_data import TopologyParams
    from teccl.topologies.topology import Topology

    # A `.topo` file (topology DSL, teccl/topologies/topology-dsl-frontend) selects DslTopology
    # directly, mirroring TECCLSolver.get_topology -- same rule as TopologyParams.topo_file.
    if name.endswith('.topo'):
        from teccl.topologies.dsl_topology import DslTopology
        topo = DslTopology(TopologyParams(name=os.path.basename(name), chunk_size=chunk_size,
                                           topo_file=name))
        assert isinstance(topo, Topology)
        return topo

    # name -> "module:ClassName" for the topologies that can appear at the ncclize boundary.
    registry = {
        'HeteroTaperedCluster': 'hetero_tapered_cluster:HeteroTaperedCluster',
        'BridgedIslandsCluster': 'bridged_islands_cluster:BridgedIslandsCluster',
        'BridgedIslandsSplitCluster': 'bridged_islands_cluster:BridgedIslandsSplitCluster',
        'DualPlaneHeteroCluster': 'dual_plane_hetero_cluster:DualPlaneHeteroCluster',
        'DualPlaneHeteroClusterScattered': 'dual_plane_hetero_cluster:DualPlaneHeteroClusterScattered',
        'RailOptimizedSpineLeaf': 'rail_optimized_spine_leaf:RailOptimizedSpineLeaf',
        'TwoPodRail': 'two_pod_rail:TwoPodRail',
        'TwoPodRailHostBound': 'two_pod_rail:TwoPodRailHostBound',
        'TwoPodRailSplitPorts': 'two_pod_rail:TwoPodRailSplitPorts',
        'NestedCluster': 'nested_cluster:NestedCluster',
        'FatTreePod': 'fat_tree_pod:FatTreePod',
        'FatTreePodSingleSpine': 'fat_tree_pod_single_spine:FatTreePodSingleSpine',
        'DGX1': 'dgx1:DGX1',
        'DGX2': 'dgx2:DGX2',
        'NDv2': 'ndv2:NDv2',
        'Mesh': 'mesh:Mesh',
        'Star': 'star:Star',
        'IncastSwitch': 'incast_switch:IncastSwitch',
    }
    if name not in registry:
        raise ValueError(
            f"unknown --topology {name!r}; known: {', '.join(sorted(registry))}, "
            f"or a path to a `.topo` DSL file. "
            f"(Or call build_algorithm(schedule, topology=<Topology instance>) directly.)")
    module_name, class_name = registry[name].split(':')
    import importlib
    module = importlib.import_module(f'teccl.topologies.{module_name}')
    cls = getattr(module, class_name)
    topo = cls(TopologyParams(name=name, chunk_size=chunk_size))
    assert isinstance(topo, Topology)
    return topo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schedule', help='TE-CCL schedule JSON file')
    p.add_argument('-o', '--output', required=True, help='output XML file')
    p.add_argument('--topology', default=None,
                    help='name of the real fine Topology this schedule runs on (e.g. '
                         'HeteroTaperedCluster), or a path to a `.topo` DSL file (detected by its '
                         '.topo extension). When given, the channel allocator uses physical '
                         '(one-per-link) channel counts and the tautological taccl bandwidth check '
                         'is skipped (TE-CCL verifies real capacity upstream). Omit for a flat '
                         'single-level teccl solve.')
    p.add_argument('--instances', type=int, default=1)
    p.add_argument('--scale-remote', type=int, default=1)
    p.add_argument('--switch-routing-output', default=None,
                    help='optional path to write per-switch flow_id -> next-hop routing table as JSON')
    p.add_argument('--programmable-switches', default=None,
                    help='comma-separated RAW switch node ids to emit forwarding entries for; '
                         'switches outside the set are treated as transparent self-routing hops. '
                         'Defaults to the --topology class\'s programmable_switch_indices (e.g. '
                         'RailOptimizedSpineLeaf: leaf+spine only, no NVSwitches), or to every '
                         'switch when no --topology is given.')
    p.add_argument('--epoch-debug-output', default=None,
                    help='optional path to write a human-readable per-GPU, '
                         'per-epoch schedule dump. The realizability feasibility '
                         'check (and its warnings) runs regardless of this flag.')
    p.add_argument('--no-rate', action='store_true',
                    help='omit the per-op rate attribute from the emitted XML. '
                         'The schedule is computed identically; only the final '
                         'written output differs, to enable regression testing '
                         'against outputs that predate the rate field.')
    p.add_argument('--no-multicast', action='store_true',
                    help='emit every receiver of a multicast (switch-copy) send as its own unicast '
                         'send, and every leg of an in-switch reduction as its own partial summed '
                         'at the receiving GPU, each with its own flow id -- for a runtime that '
                         'cannot replicate. It oversubscribes the sender\'s uplink by the fan-out.')
    p.add_argument('--fanin', choices=FANIN_POLICIES, default='auto',
                    help='how a reduction lowers a further partial of one shard arriving in the '
                         'same step: chain = an rrc after the previous one; scratch = a recv into '
                         'scratch plus a local re; auto (default) = chain when the receive is at '
                         'least --fanin-chain-min-bytes, else scratch. all-scratch = no receive '
                         'ever waits: every partial after a shard\'s first lands in scratch of '
                         'its own, whatever its step, and separate local threadblocks sum them '
                         '(more GPU memory and local work; reduction_design.md 8.2.4)')
    p.add_argument('--fanin-chain-min-bytes', type=float, default=FANIN_CHAIN_MIN_BYTES,
                    help=f'auto\'s threshold in bytes (default {FANIN_CHAIN_MIN_BYTES}, 256 KiB)')
    p.add_argument('--max-channels', type=int, default=32,
                    help='channel ids every threadblock must stay below (the target runtime\'s '
                         'MAXCHANNELS: 32 in the hardware executor; see the ns-3 simulator\'s '
                         'msccl.h for its own). A route that cannot fit is an error.')
    p.add_argument('--max-tbs-per-channel', type=int, default=128,
                    help='threadblocks one GPU may put on one channel in one direction '
                         '(MSCCL_MAX_NUM_THREAD_BLOCKS_PER_CHANNEL: 128 in the ns-3 simulator, the '
                         'default; 32 in the hardware executor). A GPU with more peers spreads them '
                         'over further channels; a schedule within the cap is numbered as without '
                         'one. 0 = no cap.')
    p.add_argument('--max-steps-per-tb', type=int, default=0,
                    help='spread a route over enough channels, while ids below --max-channels are '
                         'free, that no threadblock of it holds more than this many operations: a '
                         'threadblock runs its steps in order, so a long one (a GPU forwarding a '
                         'host\'s arrivals to one NVLink peer) is a chain that bounds small sizes. '
                         '0 (the default) = one channel per link, as before.')
    p.add_argument('--nvlink-order-window', type=int, default=0, metavar='N',
                    help='hold each GPU\'s NVLink (unpaced) sends to their planned order across '
                         'threadblocks: a send waits until the send N places before it in that '
                         'order is done. Emitted as nvdepid/nvdeps, which a runtime must support: '
                         'one that does not know them ignores them. 4 to 8 did best on average in '
                         'simulation, but the best value differs by schedule (1 to 8), some are '
                         'faster without, and small messages are much slower with it: measure '
                         '(reduction_design.md 8.2.4). 0 (the default) = no such gates.')
    p.add_argument('--hierarchical', action='store_true',
                    help='this schedule came from the hierarchical (multi-level) solver, so the '
                         'flat-axis realizability feasibility check does not apply -- its epoch '
                         'axis interleaves per-level grids and the network layer is checked '
                         'per-layer in the stitch instead. Omit for an old-style flat single-level '
                         'teccl solve (MILP or LP), where the flat-axis check is run.')
    args = p.parse_args()

    from taccl_ncclize import ncclize, ChannelPolicy
    from helpers import (check_epoch_ordering_feasibility,
                         warn_epoch_ordering_violations, write_gpu_epoch_debug)

    with open(args.schedule) as f:
        schedule = json.load(f)

    real_topology = load_topology(args.topology) if args.topology else None
    (algo, flow_path_keys, switch_rank_map,
     gpu_epoch_view, piece_rate, pacing_gates, gpu_rank_map) = build_algorithm(
        schedule, topology=real_topology, multicast=not args.no_multicast)

    # Send pacing is enforced INSIDE ncclize by realizing the pacing_gates manifest (per-flow
    # finish-before-start edges derived here in teccl_ncclize), so there is no XML post-pass.
    #
    # The flat-axis feasibility check only makes sense for a SINGLE-LEVEL (flat) schedule, where the
    # whole schedule shares one epoch grid, so "the preceding epoch has a send" genuinely means "the
    # send is paced to its epoch". A HIERARCHICAL (multi-level) schedule interleaves levels with
    # different epoch lengths on one fine axis -- a coarse network send legitimately sits m fine
    # epochs after the previous one -- so this check would false-positive on that intended sparsity;
    # the network layer's realizability is reported per-layer by the stitch
    # (teccl.hierarchy.flat_schedule.check_network_pacing) at solve time instead.
    #
    # This is a property of HOW the schedule was solved (flat vs hierarchical), NOT of the schedule
    # FORMAT (MILP-flat vs LP-nested): a flat single-level solve using the LP formulation is still
    # flat and still wants the check. So the caller states it explicitly with --hierarchical rather
    # than us inferring it from is_lp_format.
    if args.hierarchical:
        violations = None
    else:
        violations = check_epoch_ordering_feasibility(gpu_epoch_view)
        warn_epoch_ordering_violations(violations)

    # flow_manifest drives switch routing (one entry per route).
    flow_manifest = []

    xml = ncclize(
        algo,
        channel_policy=ChannelPolicy.MatchTopology,
        old_format=True,
        use_scratch=True,
        instances=args.instances,
        scale_remote=args.scale_remote,
        flow_path_keys=flow_path_keys,
        flow_manifest=flow_manifest,
        piece_rate=piece_rate,
        pacing_gates=pacing_gates,
        logging=True,
        fanin_chain_min_cnt=fanin_chain_min_cnt(schedule, args.fanin, args.fanin_chain_min_bytes),
        max_channels=args.max_channels,
        max_tbs_per_channel=args.max_tbs_per_channel or None,
        max_steps_per_tb=args.max_steps_per_tb or None,
        nvlink_order_window=args.nvlink_order_window,
        fanin_all_scratch=args.fanin == 'all-scratch',
    )

    if args.no_rate:
        # Strip the per-op rate attribute from the already-serialized XML so the
        # schedule computation stays untouched; only the written output changes.
        xml = re.sub(r'\s+rate="[^"]*"', '', xml)

    with open(args.output, 'w') as f:
        f.write(xml)
    print(f'Wrote {args.output}')
    sidecar = write_layout_sidecar(args.output, schedule, algo)
    if sidecar:
        print(f'Wrote {sidecar}')

    if args.epoch_debug_output:
        write_gpu_epoch_debug(args.epoch_debug_output, gpu_epoch_view,
                              violations, source=args.schedule)
        print(f'Wrote {args.epoch_debug_output}')

    if args.switch_routing_output:
        # Explicit --programmable-switches wins; otherwise the topology declares it. With no
        # topology at all there is nothing to filter by, so every switch stays programmable.
        if args.programmable_switches is not None:
            programmable = {int(s) for s in args.programmable_switches.split(',') if s.strip()}
        elif real_topology is not None:
            programmable = set(real_topology.programmable_switch_indices)
        else:
            programmable = None
        # The topology is what knows a port number; without --topology the table is emitted
        # with its debug fields and no 'port', which is the honest output for "nobody said".
        routes = build_switch_routes(
            flow_manifest, switch_rank_map, programmable,
            physical_port=(real_topology.physical_port if real_topology is not None else None),
            gpu_rank_map=gpu_rank_map, topology=real_topology)
        check_switch_routes(routes)
        with open(args.switch_routing_output, 'w') as f:
            json.dump(routes, f, indent=2)
        print(f'Wrote {args.switch_routing_output}')


if __name__ == '__main__':
    main()
