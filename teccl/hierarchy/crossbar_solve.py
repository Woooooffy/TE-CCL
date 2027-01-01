"""
The CROSSBAR level solver: a closed-form (Gurobi-free) solve for a cell whose internal fabric is a
single non-blocking switch.

This is one row in the recursion's base-case dispatch table (teccl.hierarchy.solve.solve_flat), not
a distinct layer of the design. A level is "solve a demand set on a topology"; when that topology
happens to be a crossbar the answer is known in closed form, so the level is MEMOIZED rather than
handed to a real formulation. Every current topology's innermost level (an 8-GPU + NVSwitch host) is
that case, which is why this module carried the whole intra-cell phase before the recursion existed.

The lowering of the level above (teccl/hierarchy/lowering.py) hands each cell a list
of IntraCellDemand descriptors that must be satisfied INSIDE it before/after the inter-cell sends.
This module schedules those onto the cell's internal switch and emits fine flows.

The core observation (see the design note hierarchical_phase3_forward_plan): a single NVSwitch is a
non-blocking crossbar, so scheduling a set of point-to-point transfers on it is exactly a
BIRKHOFF-VON NEUMANN / bipartite edge-coloring / preemptive open-shop problem. The only contention
is each GPU's one egress link and one ingress link (both uniform on an NVSwitch); a "round" is a
bipartite b-matching whose row/column sums are bounded by port capacity. The optimal makespan is the
max port load, and for a symmetric all-to-all (allgather/alltoall) demand the edge-coloring IS the
ring -- it falls out with no special-casing.

Two demand classes, with a hard/soft split driven by network impact:
  * egress_stage        HARD  -- a native GPU must relay an identity to a gateway GPU before that
                                 gateway egresses it onto the (slow) network. Missing this deadline
                                 slips the internode schedule, so it is a hard constraint.
  * ingress_distribution / self_distribution   SOFT -- fan-out delivery whose finishing time does
                                 not gate the network (unless an ingress feeds a downstream transit
                                 egress, in which case it is promoted to hard).

The scheduler is EDF list-scheduling: at each round it runs a priority-weighted greedy b-matching
(hard first, then earliest deadline, then the busiest ports, then a ring-distance tiebreak), which
meets every hard deadline given the large NVLink:network slack and recovers the ring for the
symmetric case. Every delivery is sent by the GPU that holds the chunk, unless that would make the
collective finish later: then a GPU that already received the chunk sends it on (`_schedule_band`).

THIS MODULE OWNS ITS OWN FINE SCHEDULE, COMPLETELY. That is the recursion contract: a solver step
is responsible for scheduling the flows it produces, and the stitch above it only flattens. Here the
schedule is (band, local_round), where `band` is the coarse epoch a transfer runs concurrently with
and `local_round` is its fine-epoch offset inside that band -- and no rescaling is needed between
the two, because a round IS a fine epoch: one chunk at the topology's round rate
(`flatten.round_rate`), and that is precisely how delta is defined. On hosts of one generation the
round rate is the NVLink rate, so a round is "one chunk across one NVSwitch port". When hosts
differ it is the common multiple of their NVLink rates, and a host k times slower runs at
`port_cap = 1/k` (`flatten.cell_port_cap`), so each chunk holds its ports for k rounds.

Two pieces do all the placement work:
  * `_assign_bands` picks the band from READINESS (as early as the data exists), with the prologue
    band -1 as the escape for work that must precede coarse epoch 0's sends.
  * `_schedule_band` orders the rounds inside a band, already respecting precedence and port
    capacity -- so the round index carries the dependency order and nothing downstream has to
    re-derive it.

What the memoized NVSwitch case deliberately does NOT do is pin its transfers to a timeline: the
inner fabric is far faster than the outer, so intra-cell work hides under network time and only DATA
DEPENDENCIES matter. That is why this simple readiness+greedy-rounds scheme suffices. A future level
with real ordering requirements would enforce them in its own solve, not by asking the stitch to
reconstruct them.
"""
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from math import inf
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from teccl.hierarchy.bands import PROLOGUE_BAND, band_of, is_hard, release_of
from teccl.hierarchy.cell import Cell
from teccl.hierarchy.reconstruct import Identity, IntraCellDemand
from teccl.sends import Branch

EPS = 1e-9

# Debug prints are gated on the TECCL_INTRA_DEBUG env var (or the `debug=` param on schedule_cell).
# They narrate each phase-3 step -- job building + dedup, then the
# per-round matching, then a per-cell optimality summary -- so the schedule can be eyeballed for
# correctness against the busiest-receiver lower bound.
_ENV_DEBUG = os.environ.get("TECCL_INTRA_DEBUG", "").lower() in ("1", "true", "yes", "on")

def _p(debug: bool, msg: str = "") -> None:
    if debug:
        print(msg)


@dataclass(frozen=True)
class IntraFlow:
    """One lowered intra-cell hop, logical GPU->GPU (annotated with the switch at stitch time).

    (band, local_round) IS this level's fine schedule, and it is complete: `band` is the coarse
    epoch this transfer runs concurrently with, and `local_round` is its offset within that band.
    One round is exactly one fine epoch -- one chunk at the topology's round rate, which is the
    NVLink rate on hosts of one generation (see the module docstring for mixed hosts, where a
    slower host's chunk spans several rounds) -- and that is the definition of delta. So the
    stitch needs no rescaling: absolute fine epoch = (where band starts) + local_round.

    band == PROLOGUE_BAND (-1) is the work that must precede coarse epoch 0's network sends. It is
    empty on a topology whose gateways own their own data (rail-optimized), and non-empty only
    where the boundary forces a relay before the first send (the hetero cluster).
    band == (number of coarse epochs) is the epilogue: redistributing the final arrivals.

    kind is provenance for debugging and the serialized schedule; hard records that a network send
    waited on this transfer. Neither is load-bearing downstream -- placement is fully decided here.

    `fanout` is where the transfer lands, in the shared Send representation (teccl/sends.py): one
    branch for a point-to-point hop, several for a multicast -- an NVSwitch copy, or a child level's
    switch-copy send folded into this one. Every branch lands as the transfer finishes
    (local_round + span), so a branch's `ready` is not used here. `receiver` / `via_switch` read a
    point-to-point flow and refuse a multicast one.
    """
    cell: int
    identity: Identity
    sender: int                 # fine GPU id
    fanout: Tuple[Branch, ...]  # the receivers (fine GPU ids) and the switches on the way to each
    volume: float
    band: int                   # coarse epoch this runs concurrently with (-1 == prologue)
    local_round: int            # fine-epoch offset within the band (its START)
    span: int = 1               # fine epochs it occupies: ceil(volume / port_cap)
    kind: str = ""              # egress_stage | ingress_distribution | self_distribution
    hard: bool = False          # a network send waited on this transfer
    # The sub-chunks this transfer carries, in label order. More than one when co-travelling
    # sub-chunks of a refined chunk were coalesced: they are contiguous bytes over one edge, so
    # they are one transfer and are emitted into one fine epoch, where ncclize can merge them into
    # a single cnt=Q operation. Defaults to (identity,).
    identities: Tuple[Identity, ...] = ()

    def __post_init__(self):
        if not self.identities:
            object.__setattr__(self, "identities", (self.identity,))

    @property
    def receiver(self) -> int:
        """The receiver of a point-to-point flow."""
        (branch,) = self.fanout
        return branch.receiver

    @property
    def via_switch(self) -> Optional[int]:
        """The switch a point-to-point flow crosses (None over a direct link)."""
        (branch,) = self.fanout
        return branch.via[0] if branch.via else None


def unicast(receiver: int, via_switch: Optional[int]) -> Tuple[Branch, ...]:
    """The fanout of a point-to-point hop, optionally through one switch."""
    return (Branch(receiver, () if via_switch is None else (via_switch,)),)


def rounds_in(flows: Sequence[IntraFlow]) -> int:
    """How many rounds a set of flows occupies: the exclusive end of the last one.

    `local_round + span` is where a flow finishes, so the max over a set is exactly its round count.
    This one line was written out at seven call sites for four different meanings -- a band's
    makespan, a schedule's peak, the prologue's width, the fold stride in `solve.rebase` -- which is
    how two of them drifted apart. It lives next to IntraFlow because that is the type it reads, and
    because `bands.py` cannot host it without an import cycle.
    """
    return max((f.local_round + f.span for f in flows), default=0)


def band_rounds(flows: Sequence[IntraFlow]) -> Dict[Tuple[int, int], int]:
    """Rounds occupied per (cell, band). Cells schedule independently on their own switch, so the
    cost of a band is the busiest cell's, never the sum -- which is why the key is the pair."""
    used: Dict[Tuple[int, int], int] = defaultdict(int)
    for f in flows:
        used[(f.cell, f.band)] = max(used[(f.cell, f.band)], f.local_round + f.span)
    return dict(used)


@dataclass
class _Job:
    """A transfer the scheduler must place into rounds: point-to-point, or -- with `copies_to` --
    one NVSwitch multicast that lands on `dst` and every GPU in `copies_to` at once.

    `src` is the GPU that holds the data when the band starts; `_schedule_band` may let another GPU
    that received it meanwhile do the sending. remaining / completion_round mutate during
    scheduling. `predecessor` references another _Job that must complete in a strictly earlier round
    before this job becomes ready (used only by the ring and mesh rows, which relay along
    fixed chains). Referencing the parent job by object (not list index) keeps precedence intact
    when jobs are regrouped by band."""
    identity: Identity           # representative; `identities` is the full set this job carries
    src: int
    dst: int
    volume: float
    # The FIRST band this job could possibly run in. PROLOGUE_BAND (-1) means "the data exists
    # before the collective starts" (anything sourced from a GPU's native chunks); a fan-out of a
    # network arrival is arrival_epoch + 1, since a piece lands at the END of its arrival epoch.
    # Note this is the earliest POSSIBLE band, not the preferred one -- _assign_bands will not use
    # the prologue unless a deadline forces it.
    release_gap: int
    deadline_gap: float          # inf for soft
    hard: bool
    kind: str                    # provenance, for debugging
    predecessor: "Optional[_Job]" = None
    remaining: float = field(default=None)   # type: ignore[assignment]
    completion_round: Optional[int] = None
    # Every sub-chunk this job moves, in label order. Normally just (identity,); after
    # _coalesce_subchunks it is the Q co-travelling sub-chunks of one refined chunk, which are one
    # physical transfer and have to be emitted as one.
    identities: Tuple[Identity, ...] = ()
    # The other receivers of a multicast job (switch copy). Empty for a point-to-point transfer.
    copies_to: Tuple[int, ...] = ()

    def __post_init__(self):
        if self.remaining is None:
            self.remaining = self.volume
        if not self.identities:
            self.identities = (self.identity,)

    @property
    def receivers(self) -> Tuple[int, ...]:
        return (self.dst,) + self.copies_to


# --------------------------------------------------------------------------------------------
# Step 1: IntraCellDemand -> jobs (with fan-out lowering)
# --------------------------------------------------------------------------------------------
def _ring_distance(src: int, dst: int, gpus: Sequence[int]) -> int:
    """Position distance from src to dst along the cell's GPU ordering, used as the default ring
    tiebreak so a symmetric all-to-all edge-colors into the canonical ring."""
    order = {g: i for i, g in enumerate(gpus)}
    n = len(gpus)
    return (order[dst] - order[src]) % n


def _coalesce_subchunks(jobs: List[_Job], subdivision: int, debug: bool = False) -> List[_Job]:
    """Merge the sub-chunks of one refined chunk that travel the same edge under the same
    constraints into ONE job.

    Sub-chunk refinement (lowering._lp_volumes) splits chunk (s, ci) into Q commodities
    (s, ci*Q+j) so that two shares taking DIFFERENT routes stay distinguishable. Where they take
    the SAME route they are not two transfers -- they are contiguous bytes of one chunk moving
    between one pair of GPUs -- and keeping them apart costs real work downstream: port_cap is one
    sub-chunk per port per round, so the scheduler is forced to put them in consecutive rounds,
    hence consecutive fine epochs, hence different ncclize steps, where `make_intervals` can no
    longer merge them into a single cnt=Q operation. Measured on the hetero allgather that was
    154/154 pairs split and roughly double the XML op count.

    Merging is only sound when the two are indistinguishable to the scheduler, so the key includes
    release, deadline and hardness: sub-chunks that stage for different network epochs, or arrive
    in different epochs, stay separate and simply do not benefit.
    """
    if subdivision <= 1:
        return jobs
    groups: Dict[Tuple, List[_Job]] = defaultdict(list)
    for j in jobs:
        s, ci = j.identity
        groups[(s, ci // subdivision, j.src, j.receivers, j.release_gap, j.deadline_gap,
                j.hard)].append(j)

    out: List[_Job] = []
    merged = 0
    for key, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(group) == 1:
            out.append(group[0])
            continue
        group.sort(key=lambda j: j.identity[1])
        first = group[0]
        out.append(_Job(
            identity=first.identity, src=first.src, dst=first.dst,
            volume=sum(j.volume for j in group),
            release_gap=first.release_gap, deadline_gap=first.deadline_gap, hard=first.hard,
            kind=first.kind, copies_to=first.copies_to,
            identities=tuple(j.identity for j in group)))
        merged += 1
        _p(debug, f"      coalesce {first.src}->{first.dst} chunk {key[0]},{key[1]}: "
                  f"{len(group)} sub-chunks {[j.identity[1] for j in group]} -> one transfer "
                  f"of volume {out[-1].volume:g}")
    if debug and merged:
        _p(debug, f"  [_coalesce_subchunks] {merged} co-travelling sub-chunk group(s) merged; "
                  f"{len(jobs)} -> {len(out)} jobs")
    return out


def _to_jobs(demands: Sequence[IntraCellDemand], cell: Cell,
             switch_copy: bool = False, debug: bool = False,
             subdivision: int = 1) -> List[_Job]:
    """Convert a cell's IntraCellDemand list into scheduler jobs.

    egress_stage        -> a HARD point-to-point delivery (native -> gateway), deadline = its epoch.
    ingress_distribution / self_distribution -> a fan-out: one delivery per wanter, all from the GPU
    that holds the data. Under switch_copy it is ONE multicast job instead: the NVSwitch replicates,
    so the source sends once and every wanter receives in the same round (NVLS-class hardware;
    InstanceParams.switch_copy). Who else may pass a chunk on is not decided here: that depends on
    who has received it by then, so `_schedule_band` decides it round by round.

    Deliveries of the same (identity, src, dst) are DEDUPED: one physical transfer of an
    identity to a GPU satisfies every demand wanting it there (an egress_stage relay 5->4 and the
    internal-allgather self_distribution 5->4 are the same send). The merged delivery takes the max
    volume, the earliest release, and -- if any contributor is hard -- the tightest hard deadline.
    """
    if debug:
        by_kind = defaultdict(int)
        for d in demands:
            by_kind[d.kind] += 1
        _p(debug, f"  [_to_jobs] {len(demands)} demands "
                  f"({dict(by_kind)})")
    # merged direct deliveries keyed by (identity, src, dst)
    direct: Dict[Tuple[Identity, int, int], Dict] = {}
    multicast: List[_Job] = []      # one job per fan-out under switch_copy

    def _add_direct(identity, src, dst, volume, release, deadline, hard, kind):
        key = (identity, src, dst)
        e = direct.get(key)
        if e is None:
            direct[key] = dict(volume=volume, release=release,
                               deadline=(deadline if hard else inf), hard=hard, kind=kind)
        else:
            _p(debug, f"      dedup delivery {src}->{dst} id={identity}: "
                      f"{e['kind']} + {kind} (one send satisfies both)")
            e["volume"] = max(e["volume"], volume)
            e["release"] = min(e["release"], release)
            e["hard"] = e["hard"] or hard
            if hard:
                e["deadline"] = min(e["deadline"], deadline)

    for d in demands:
        if d.kind == "egress_stage":
            (gw,) = d.dst_gpus
            # `bands.release_of`, not PROLOGUE_BAND: a staging relay of NATIVE data is indeed
            # available from the prologue, but a TRANSIT forward is the same kind carrying data
            # that has not arrived yet, and it says so with an explicit release_band. Hardcoding
            # the prologue here would schedule the forward before its inbound leg lands.
            _add_direct(d.identity, d.src_gpu, gw, d.volume, release_of(d), d.deadline_epoch,
                        is_hard(d), d.kind)
            continue

        # fan-out demand (ingress_distribution or self_distribution)
        wanters = [t for t in d.dst_gpus if t != d.src_gpu]
        if not wanters:
            continue
        # A network piece lands at the END of its arrival epoch, so the first band that can fan it
        # out is the next one. Anything sourced from native data exists before the collective even
        # starts, which is what makes the prologue available to it. Same policy function as the
        # egress branch above, so the two can never drift.
        release = release_of(d)
        # ingress demand may be promoted to hard by a caller (transit cell); default soft.
        hard = is_hard(d)

        if switch_copy:
            multicast.append(_Job(identity=d.identity, src=d.src_gpu, dst=wanters[0],
                                  volume=d.volume, release_gap=release,
                                  deadline_gap=d.deadline_epoch if hard else inf, hard=hard,
                                  kind=d.kind, copies_to=tuple(wanters[1:])))
            _p(debug, f"    fan-out id={d.identity} {d.kind} src={d.src_gpu} -> "
                      f"{len(wanters)} wanters: ONE multicast (switch_copy)")
            continue
        for w in wanters:
            _add_direct(d.identity, d.src_gpu, w, d.volume, release, d.deadline_epoch, hard, d.kind)

    jobs = [_Job(identity=k[0], src=k[1], dst=k[2], volume=e["volume"],
                 release_gap=e["release"], deadline_gap=e["deadline"], hard=e["hard"],
                 kind=e["kind"])
            for k, e in direct.items()]
    jobs += multicast
    jobs = _coalesce_subchunks(jobs, subdivision, debug=debug)
    if debug:
        nh = sum(1 for j in jobs if j.hard)
        _p(debug, f"  [_to_jobs] -> {len(jobs)} jobs ({nh} hard, {len(jobs) - nh} soft)")
    return jobs


# --------------------------------------------------------------------------------------------
# Step 2: the EDF-weighted greedy b-matching scheduler (one band's worth of jobs)
# --------------------------------------------------------------------------------------------
def _schedule_band(jobs: List[_Job], gpus: Sequence[int], switch: int, band: int,
                   port_cap: float = 1.0, ring_hint: Optional[Callable] = None,
                   max_rounds: int = 10_000, cell_id: Optional[int] = None,
                   debug: bool = False, free: int = 0) -> List[IntraFlow]:
    """Schedule one band's jobs into rounds on a non-blocking crossbar. Each round runs a
    priority-weighted greedy b-matching bounded by per-GPU egress/ingress capacity (`port_cap`,
    uniform on an NVSwitch).

    WHO SENDS. What a GPU must receive is fixed by the demand, so no schedule is shorter than the
    busiest receiver. What a GPU must send is not fixed. A job belongs to the GPU that holds its data
    when the band starts (`j.src`), and that GPU sends it while it can still send everything it has
    left within `target` rounds. Once it cannot, it is BEHIND, and any GPU that received the same data
    in an earlier round may send the job in its place. `target` is the busiest receiver, or `free` if
    that is more: the rounds the band may take without the collective finishing later. So a hop more
    is only ever taken for an earlier finish. Under a network epoch every send is direct; where rounds
    do count, a GPU with a few sends too many hands over about that many, and one GPU broadcasting to
    all becomes a doubling broadcast, with no case distinction.

    ORDER within a round: hard first, then the earliest deadline, then the holders' own sends before
    passed-on ones. Own sends go by what the two ports still have to do, busiest first, since an
    idle round on the busiest port is what makes a band longer than its bound; then ring distance,
    so a symmetric all-to-all (equal loads everywhere) edge-colors into the canonical ring. A GPU
    that is behind first sends the chunk the fewest GPUs hold, which is what lets others help it.
    Passed-on sends go to the GPU with the least of its own left, and prefer the fewest hops.

    A job is scheduled ATOMICALLY: it starts at the first round where both its ports have room and
    holds them for `span = ceil(volume / port_cap)` consecutive rounds. That matters for a
    coalesced multi-sub-chunk transfer -- splitting it back across non-adjacent rounds would defeat
    the coalescing, since the sub-chunks then land in different fine epochs again. Jobs smaller
    than a port still share a round (two 0.5s pack together), so the packing behaviour is
    unchanged for everything that is not a multi-round transfer.

    Mutates each job's `completion_round`. Returns the emitted IntraFlows (logical GPU->GPU with
    the cell's switch recorded), one per job."""
    if ring_hint is None:
        ring_hint = lambda s, d: _ring_distance(s, d, gpus)

    owed: Dict[int, float] = defaultdict(float)     # volume a GPU holds and has not sent yet
    due: Dict[int, float] = defaultdict(float)      # volume a GPU has still to receive
    for j in jobs:
        owed[j.src] += j.volume
        for t in j.receivers:
            due[t] += j.volume
        j.completion_round = None
    target = max(free, math.ceil(max(due.values(), default=0.0) / port_cap - EPS))
    if debug:
        nh = sum(1 for j in jobs if j.hard)
        _p(debug, f"    [band {band}] {len(jobs)} jobs ({nh} hard), "
                  f"{target} round(s) to use (the busiest receiver, or the free ones)")

    def _span(volume: float) -> int:
        return max(1, math.ceil(volume / port_cap - EPS))

    def _needs(volume: float, span: int) -> List[float]:
        """Port capacity this job consumes in each round of its span (full rounds, then the tail)."""
        return [min(port_cap, volume - i * port_cap) for i in range(span)]

    # (gpu, round) -> capacity already committed. Sparse: only touched rounds appear.
    egress_used: Dict[Tuple[int, int], float] = defaultdict(float)
    ingress_used: Dict[Tuple[int, int], float] = defaultdict(float)

    # Who can pass a job's data on: (holder at the start, sub-chunks) -> {GPU: (round it has it,
    # volume, hops)}. Keyed by the holder too: two GPUs holding parts of one chunk hold different
    # bytes.
    received: Dict[Tuple, Dict[int, Tuple[int, float, int]]] = defaultdict(dict)

    flows: List[IntraFlow] = []
    pending = list(jobs)
    for r in range(max_rounds):
        if not pending:
            break
        room = (target - r) * port_cap + EPS
        ready = []                                  # (priority, job index, job, sender, hops)
        for n, j in enumerate(pending):
            # A port an earlier transfer still holds cannot take this job now: do not rank it.
            free = port_cap + EPS - min(port_cap, j.volume)
            if ingress_used.get((j.dst, r), 0.0) > free:
                continue
            urgency = (not j.hard, j.deadline_gap)
            behind = owed[j.src] > room
            have = received.get((j.src, j.identities), {}) if behind else {}
            if egress_used.get((j.src, r), 0.0) <= free:
                load = (owed[j.src], due[j.dst])
                ready.append(((*urgency, 0, -max(load), -sum(load), ring_hint(j.src, j.dst),
                               len(have), j.src, j.dst), n, j, j.src, 0))
            for h, (at, volume, hops) in have.items():
                if (at <= r and h not in j.receivers and volume >= j.volume - EPS
                        and egress_used.get((h, r), 0.0) <= free):
                    ready.append(((*urgency, 1, owed[h], -due[j.dst], ring_hint(h, j.dst), hops,
                                   -owed[j.src], len(have), h, j.dst), n, j, h, hops))
        ready.sort()                                # no two share a (priority, index)
        matched: List[str] = []
        for _prio, _n, j, sender, hops in ready:
            if j.completion_round is not None:
                continue      # another sender took it this round
            span = _span(j.volume)
            needs = _needs(j.volume, span)
            if not all(egress_used[(sender, r + i)] + needs[i] <= port_cap + EPS
                       and all(ingress_used[(t, r + i)] + needs[i] <= port_cap + EPS
                               for t in j.receivers)
                       for i in range(span)):
                continue      # a port is busy in one of the rounds this job would span
            for i in range(span):
                egress_used[(sender, r + i)] += needs[i]
                for t in j.receivers:
                    ingress_used[(t, r + i)] += needs[i]
            flows.append(IntraFlow(cell=cell_id, identity=j.identity, sender=sender,
                                   fanout=tuple(Branch(t, (switch,)) for t in j.receivers),
                                   volume=j.volume, band=band, local_round=r,
                                   span=span, kind=j.kind, hard=j.hard, identities=j.identities))
            j.remaining = 0.0
            j.completion_round = r + span - 1
            owed[j.src] -= j.volume
            for t in j.receivers:
                due[t] -= j.volume
                received[(j.src, j.identities)][t] = (r + span, j.volume, hops + 1)
            if debug:
                tag = "H" if j.hard else " "
                label = (f"id{j.identity[0]}x{len(j.identities)}" if len(j.identities) > 1
                         else f"id{j.identity[0]}")
                matched.append(f"{sender}->{'+'.join(map(str, j.receivers))}{tag}({label},{j.volume:g}"
                               f"{f',{span}rnds' if span > 1 else ''})")
        if debug and matched:
            _p(debug, f"      round {r}: " + "  ".join(matched))
        pending = [j for j in pending if j.completion_round is None]
    else:
        raise RuntimeError(f"intra-cell schedule exceeded {max_rounds} rounds in band {band}")
    if debug:
        used = rounds_in(flows)
        _p(debug, f"    [band {band}] used {used} of {target} round(s)")
    return flows


def _assert_ports(flows: Sequence[IntraFlow], port_cap: float = 1.0) -> None:
    """No GPU egress or ingress link carries more than port_cap in any (band, round).

    A flow occupies its ports for its whole span, so a multi-round transfer is charged to each
    round it covers -- port_cap per full round and the remainder in the tail."""
    eg: Dict[Tuple[int, int, int], float] = defaultdict(float)
    ing: Dict[Tuple[int, int, int], float] = defaultdict(float)
    for f in flows:
        for i in range(f.span):
            share = min(port_cap, f.volume - i * port_cap)
            eg[(f.band, f.local_round + i, f.sender)] += share
            for b in f.fanout:
                ing[(f.band, f.local_round + i, b.receiver)] += share
    for k, v in eg.items():
        assert v <= port_cap + 1e-6, f"egress over-subscribed {k}: {v}"
    for k, v in ing.items():
        assert v <= port_cap + 1e-6, f"ingress over-subscribed {k}: {v}"


def _assert_deadlines(jobs: Sequence[_Job]) -> None:
    """Every hard job finished (and, once absolute epochs exist, before its deadline). At the
    round level we can only check completion here; the band-level deadline is enforced by
    _assign_bands, which never places a job in a band at or after its deadline."""
    for j in jobs:
        if j.hard:
            assert j.completion_round is not None, f"hard job never completed: {j.src}->{j.dst}"


# --------------------------------------------------------------------------------------------
# Step 3: per-cell orchestration
# --------------------------------------------------------------------------------------------
def _assign_bands(jobs: Sequence[_Job]) -> Dict[int, List[_Job]]:
    """Group this cell's jobs by band, applying the shared policy (teccl.hierarchy.bands.band_of).

    Applied at the JOB level rather than the demand level because `_to_jobs` has to run first: its
    dedup merges deliveries that several demands share (taking the earliest release and tightest
    deadline, so the merged job's band is the right one for all of them). The level boundary applies the
    same rule one step earlier, to demands -- see the bands module docstring for why both call sites
    exist.
    """
    by_band: Dict[int, List[_Job]] = defaultdict(list)
    for j in jobs:
        what = f"job {j.src}->{j.dst} ({j.kind}, identity {j.identity})"
        by_band[band_of(j.release_gap, j.deadline_gap, j.hard, what)].append(j)
    return dict(by_band)


def schedule_cell(cell_id: int, cell: Cell, demands: Sequence[IntraCellDemand],
                  switch_copy: bool = False, ring_hint: Optional[Callable] = None,
                  port_cap: float = 1.0, debug: Optional[bool] = None,
                  subdivision: int = 1, topology=None,
                  free_rounds: Optional[Dict[int, int]] = None) -> List[IntraFlow]:
    """Schedule every intra-cell demand of one cell onto its internal NVSwitch and return the fine
    IntraFlows. The switch is the cell's single internal switch (the memoized full-mesh case).

    ring_hint(src, dst) -> comparable, optional override of the default ring-distance tiebreak (the
    home for a phase-2-supplied ordering knob). Flows carry (band, local_round) -- this level's
    complete fine schedule, in units the stitch can place without rescaling.

    `topology` is accepted and unused: this row reads everything it needs off the `Cell` (its gpu
    order and its one internal switch). It is in the signature so the closed-form rows are
    interchangeable at the dispatch point -- the ring row does need the capacity view, to tell a
    physical ring from a logical one.

    free_rounds: band -> the rounds it may take without the collective finishing later. A band not
    listed is scheduled as short as it can be.

    debug: None -> honor the TECCL_INTRA_DEBUG env var; True/False -> force. Debug narrates every
    step (job build, dedup, per-round matching, rounds vs the busiest receiver)."""
    debug = _ENV_DEBUG if debug is None else debug
    assert len(cell.internal_switches) == 1, (
        f"cell {cell_id} has {len(cell.internal_switches)} internal switches; the memoized "
        f"generator handles the single-NVSwitch case only")
    switch = cell.internal_switches[0]
    _p(debug, f"\n=== schedule_cell {cell_id}: gpus={list(cell.gpus)} nvswitch={switch}, "
              f"{len(demands)} intra demands ===")
    jobs = _to_jobs(demands, cell, switch_copy, debug=debug, subdivision=subdivision)
    by_band = _assign_bands(jobs)
    flows: List[IntraFlow] = []
    for band in sorted(by_band):
        free = (free_rounds or {}).get(band, 0)
        # The rounds are greedy, so one that aims at the last free round may miss it: then as short as
        # it can be.
        tries = []
        for aim in (free, 0) if free else (0,):
            tries.append(_schedule_band(by_band[band], cell.gpus, switch, band, port_cap=port_cap,
                                        ring_hint=ring_hint, cell_id=cell_id, debug=debug, free=aim))
            if rounds_in(tries[-1]) <= free:
                break
        flows += min(tries, key=rounds_in)
    _assert_deadlines(jobs)
    _assert_ports(flows, port_cap=port_cap)
    if debug:
        bands = sorted({f.band for f in flows})
        peak = max(band_rounds(flows).values(), default=0)
        _p(debug, f"=== cell {cell_id}: {len(flows)} flows across bands {bands}, "
                  f"peak {peak} rounds/band; all hard deadlines met, ports within cap ===")
    return flows


# --------------------------------------------------------------------------------------------
# Dispatch: is this level a crossbar, and if so, what does its solved routing look like?
# --------------------------------------------------------------------------------------------
def is_crossbar(topology: "Topology") -> bool:
    """Does this level's graph consist of data nodes hanging off exactly one shared switch?

    That is the shape whose optimal schedule is known in closed form, so it is the shape the
    base-case dispatcher may route here instead of to a real formulation. Three conditions, all
    necessary: exactly one switch (two switches means a routing choice), every data node bidirection-
    ally attached to it (otherwise some pair has no path and the closed form is simply wrong), and no
    direct data-to-data link (a link the crossbar schedule would leave unused, so the closed form
    would no longer be optimal -- it would still be CORRECT, but silently pessimistic, and a level
    that quietly gives up bandwidth is worse than one that admits it needs a solver).
    """
    n = len(topology.capacity)
    switches = list(topology.switch_indices)
    if len(switches) != 1:
        return False
    sw = switches[0]
    passive = set(getattr(topology, "passive_indices", []))
    data = [i for i in range(n) if i != sw and i not in passive]
    if not data:
        return False
    for i in data:
        if topology.capacity[i][sw] <= 0 or topology.capacity[sw][i] <= 0:
            return False
        for j in data:
            if i != j and topology.capacity[i][j] > 0:
                return False
    return True


class CrossbarMisfit(ValueError):
    """The level's epoch is too short for the closed form: some port cannot carry one whole identity
    in it. A level that can be solved goes to its formulation instead (hierarchy.solve)."""


@dataclass(frozen=True)
class LevelTiming:
    """What a closed-form LEVEL needs to know to size its epochs, which its graph alone does not say.

    The level's coarse capacities are in LEVEL chunks/s (quantize.apply_unit divides them by the
    unit), while every piece the row emits carries ONE identity (volume 1.0, in the units
    `reconstruct._ingress_epoch_capacity` and the fine link ledger read). So "how many pieces fit a
    port in one epoch" is capacity x epoch x unit, and the row cannot know it without these.

      epoch_duration  this level's epoch (`solve_flat` chose it, `level_epoch_duration`)
      unit            identities per level chunk, i.e. quantize's `g` for this level
      fine_topology   the level's fine graph, for the per-GPU egress and ingress budgets
      holder          identity -> the GPU holding it at this level (None = identity[0], the root)
      targets         (identity, destination cell) -> the fine GPUs there that want it, as
                      `reconstruct.identity_sets` returns it
      strict          raise CrossbarMisfit where a single GPU's link cannot carry one identity per
                      epoch, instead of routing without that link's budget: the epochs the row
                      reports are then epochs every link can really keep
    """
    epoch_duration: float
    unit: int = 1
    fine_topology: Optional[object] = None
    holder: Optional[Dict[Identity, int]] = None
    targets: Optional[Dict[Tuple[Identity, int], Tuple[int, ...]]] = None
    strict: bool = False


def _per_epoch(capacity: float, epoch: float, unit: int = 1) -> int:
    """Whole identities a link of `capacity` carries in one epoch (floored, with float slack)."""
    return int(math.floor(capacity * epoch * unit + 1e-6))


def crossbar_routing(coarse, mapping,
                     id_sets: Dict[Tuple[int, int], List[Identity]],
                     timing: Optional[LevelTiming] = None,
                     ) -> List[Tuple[object, Identity]]:
    """This level's ROUTING decision, as (coarse piece, identity) pairs for the lowering.

    On a crossbar there is nothing to route: every delivery is `U -> switch -> V`. So unlike a
    formulation level there is no model to solve and no solved model to walk paths back out of --
    this just restates the level's own demand as pieces, keeping each identity attached so the level
    spends nothing from the refinement budget (lowering._routed_volumes).

    Driven off `id_sets` rather than off IntraCellDemands so that it reads the same at every depth:
    the ROOT has no IntraCellDemands at all (nothing above it has resolved anything yet, so its
    demand is still a tensor), and `identity_sets` is the one description both the root and a child
    level always have. Same-cell deliveries never appear in `id_sets` by construction, which is
    correct -- they do not cross this level's fabric, and the lowering re-emits them one
    level down as self_distribution.

    Epochs ARE decided here, by the same edge-colouring the round scheduler uses one granularity
    down (`_colour_epochs`). A level owns its own timing -- that is the recursion contract -- and
    leaving every piece in epoch 0 is not "deferring the decision", it is asserting that a coarse
    node can transmit its entire payload in one epoch, which immediately trips the level's own
    capacity check (`_assert_rate_within_capacity`) because each flow is paced to fill exactly one
    epoch.

    HOW MANY identities fit a port in one epoch comes from `timing`. The level's epoch is one LEVEL
    chunk on its fastest link, and a level chunk holds `timing.unit` identities, so a port of
    capacity c carries floor(c x epoch x unit) of them. Packing only one per port per epoch (what
    this did before `timing` existed) is right only when the unit is one identity and every port
    has the same speed. Elsewhere it is slow by the unit: 64x on a 4-host single-switch root with
    64 identities per host pair (8 x 8 GPUs, AllToAll), 3x and 9x on NestedCluster's rack and top
    levels. A slower port gets a smaller budget, so ports of different speeds are scheduled at
    their own rates.

    Two per-GPU LANES are budgeted as well, because a coarse port is several fine links and the
    landing step downstream works one fine link at a time. An identity sent by a GPU that owns an
    uplink to the switch is held to that GPU's link (the egress the lowering picks for it), and an
    identity with exactly ONE target GPU in the destination cell, reachable from the switch, is held
    to that GPU's downlink, so it can land where it is wanted. Without the ingress lane a fast
    host sending to a slow one fills the slow cell's port budget but overloads some of its GPUs, and
    the overflow lands on other GPUs and costs an NVLink hop after the last network epoch (1c, an
    A100 + H100 single-switch root: 105 of 768 AllToAll landings). An identity with several targets in one cell (a replicating collective) has no single lane to
    hold and lands on whichever target has room.

    Without `timing` the budget is one per port, the old behaviour.
    """
    from teccl.hierarchy.reconstruct import make_piece
    switches = list(coarse.switch_indices)
    assert len(switches) == 1, (
        f"crossbar_routing needs exactly one switch on the level's graph, got {switches}")
    coarse_sw = switches[0]
    fine_sw = mapping.coarse_passthrough[coarse_sw]

    # Visit pairs by RING OFFSET, (v - u) mod n over the level's nodes, then sender: each offset
    # class is a permutation, so on a regular demand first-fit fills one epoch per offset with no
    # collisions -- the Birkhoff-von Neumann decomposition `_colour_epochs` promises. Plain sorted
    # order collides already on 3 nodes (0->1, 0->2, then 1->2 finds node 2 busy) and spends 3
    # epochs where 2 suffice.
    nodes = sorted({n for pair in id_sets for n in pair})
    pos = {n: i for i, n in enumerate(nodes)}

    def _offset(pair):
        u, v = pair
        return ((pos[v] - pos[u]) % len(nodes), pos[u], pos[v])

    pairs: List[Tuple[int, int]] = []
    carried: List[Identity] = []
    for (u, v) in sorted(id_sets, key=_offset):
        for ident in id_sets[(u, v)]:
            pairs.append((u, v))
            carried.append(ident)

    send_budget = recv_budget = lanes = lane_budget = None
    if timing is not None:
        epoch, unit = timing.epoch_duration, timing.unit
        send_budget = {u: _per_epoch(coarse.capacity[u][coarse_sw], epoch, unit) for u in nodes}
        recv_budget = {v: _per_epoch(coarse.capacity[coarse_sw][v], epoch, unit) for v in nodes}
        starved = sorted({n for n in nodes if send_budget[n] < 1 or recv_budget[n] < 1})
        if starved:
            raise CrossbarMisfit(
                f"crossbar level: coarse node(s) {starved} cannot carry one whole identity per "
                f"epoch ({epoch:g} s, {unit} identities per level chunk; send budgets "
                f"{send_budget}, receive budgets {recv_budget}). The ports differ in speed by "
                f"more than the level's unit, and this row has no multi-epoch piece. Lengthen "
                f"the epoch at this depth (a pinned epoch_duration, or SLOWEST_LINK).")
        fine = timing.fine_topology
        if fine is not None:
            holder = timing.holder or {}
            targets = timing.targets or {}
            lanes, lane_budget = [], {}
            for (u, v), ident in zip(pairs, carried):
                mine = []
                native = holder.get(ident, ident[0])
                if fine.capacity[native][fine_sw] > 0:
                    mine.append(("out", native))
                    lane_budget.setdefault(("out", native),
                                           _per_epoch(fine.capacity[native][fine_sw], epoch))
                wanted = targets.get((ident, v), ())
                if len(wanted) == 1 and fine.capacity[fine_sw][wanted[0]] > 0:
                    t = wanted[0]
                    mine.append(("in", t))
                    lane_budget.setdefault(("in", t), _per_epoch(fine.capacity[fine_sw][t], epoch))
                lanes.append(tuple(mine))
            short = sorted(lane for lane, b in lane_budget.items() if b < 1)
            if short and timing.strict:
                raise CrossbarMisfit(
                    f"crossbar level: the link(s) of GPU(s) {sorted({g for _way, g in short})} "
                    f"cannot carry one whole identity per epoch ({epoch:g} s)")
            if short:
                # A lane that cannot carry one identity per epoch would stall first-fit forever.
                # Drop its budget: the identity still lands (the landing step splits or moves it),
                # it just is not steered by that one link.
                for lane in short:
                    del lane_budget[lane]
                lanes = [tuple(l for l in mine if l in lane_budget) for mine in lanes]

    epochs = _colour_epochs(pairs, send_budget, recv_budget, lanes, lane_budget)
    return [(make_piece(src_cell=u, dst_cell=v,
                        via_switches=(fine_sw,), volume=1.0,
                        send_epoch=k, arrival_epoch=k), ident)
            for (u, v), ident, k in zip(pairs, carried, epochs)]


def network_epoch_bound(coarse, id_sets: Dict[Tuple[int, int], List[Identity]],
                        timing: LevelTiming, copies: bool) -> int:
    """The fewest epochs in which ANY schedule can carry this level's demand on this epoch grid.

    Everything a cell sends to other cells leaves through its own ports, and everything it wants
    from them arrives through its own ports, however it is routed. So no schedule beats the busiest
    cell's bytes over its bandwidth, rounded up to whole epochs. The capacity is the coarse port's,
    i.e. ALL of the cell's NICs together: inside a cell, data may move to any of them first.

    `copies`: the level's formulation can copy a chunk (the MILP), so an identity wanted by several
    cells must leave its own cell only ONCE; a switch or another cell can make the rest. Without
    (the LP), it leaves once per destination cell.

    It is a true lower bound on the network time of any solve of the level, so a closed form that
    needs exactly this many epochs cannot be beaten, whichever assumptions made it so."""
    (sw,) = coarse.switch_indices
    out: Dict[int, object] = defaultdict(set if copies else list)
    into: Dict[int, int] = defaultdict(int)
    for (u, v), idents in id_sets.items():
        out[u].update(idents) if copies else out[u].extend(idents)
        into[v] += len(idents)
    per_epoch = timing.epoch_duration * timing.unit
    loads = [len(ids) / (coarse.capacity[u][sw] * per_epoch) for u, ids in out.items()]
    loads += [n / (coarse.capacity[sw][v] * per_epoch) for v, n in into.items()]
    return math.ceil(max(loads, default=0.0) - 1e-6)


def _colour_epochs(pairs: Sequence[Tuple[int, int]],
                   send_budget: Optional[Dict[int, int]] = None,
                   recv_budget: Optional[Dict[int, int]] = None,
                   lanes: Optional[Sequence[Tuple[object, ...]]] = None,
                   lane_budget: Optional[Dict[object, int]] = None) -> List[int]:
    """Assign each (sender, receiver) transfer an epoch, at most a port's budget per epoch.

    This is the SAME Birkhoff-von Neumann edge-colouring the round scheduler does, applied one
    granularity up: on a crossbar the only contention is each node's egress port and ingress port,
    so a set of transfers is schedulable in epoch k exactly when no port is over its budget (a
    b-matching; with every budget 1, a matching). First-fit on the smallest epoch with room at BOTH
    endpoints is the standard greedy; on the symmetric all-to-all demand this level actually sees,
    it recovers the optimal max-port-load makespan, the same way the round scheduler recovers the
    ring.

    `send_budget` / `recv_budget` give each node's transfers per epoch (default 1). `lanes[i]`,
    when given, names further links transfer i occupies (a GPU's own uplink or downlink), each held
    to `lane_budget[lane]` transfers per epoch.

    A crossbar level has no reason to reach for anything cleverer: the optimum here is the busiest
    port, and the greedy meets it whenever the demand is regular.
    """
    send_used: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    recv_used: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    lane_used: Dict[object, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    out: List[int] = []
    for i, (u, v) in enumerate(pairs):
        bu = send_budget.get(u, 1) if send_budget else 1
        bv = recv_budget.get(v, 1) if recv_budget else 1
        mine = lanes[i] if lanes is not None else ()
        k = 0
        while (send_used[u][k] >= bu or recv_used[v][k] >= bv
               or any(lane_used[lane][k] >= lane_budget[lane] for lane in mine)):
            k += 1
        send_used[u][k] += 1
        recv_used[v][k] += 1
        for lane in mine:
            lane_used[lane][k] += 1
        out.append(k)
    return out
