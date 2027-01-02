"""
Reducing collectives (ReduceScatter, Reduce) by time reversal. See teccl/docs/reduction_design.md.

A reducing collective is solved as its multicast DUAL -- ReduceScatter as AllGather, Reduce(r) as
Broadcast(r) -- on the TRANSPOSED topology, and the dual's schedule is mirrored in time. The mirror
is exact for the MILP's timing model (section 4): a dual send that starts in epoch k and lands at
ready_i on receiver r_i becomes a reduction in which every r_i starts streaming its partial sum at
F - ready_i and the dual's sender holds the merged result from F - k. On `Send` records that is
t -> F - t on time points, with start and landing trading places; no propagation delay appears.

The solver, the forest extraction, the hierarchy and the stitch never see a reduction. Everything
specific to it happens here, once, on the dual's finished schedule dict (`reduction_info`):

    check_forest            the dual is a forest: each (identity, node) is received at most once,
                            every branch serves some demand, every demand is served (Theorem 2:
                            exactly what makes the mirror count every contribution exactly once)
    shift_reduction         the left shift in the REDUCTION's frame (an eager runtime fires a
                            contribution as soon as its data is ready, so the mirror's idle head
                            has to go), with a reduction's join dependencies
    serialize               the forward-frame "11-Reduces" records
    check_reduce_schedule   (R1)-(R5) on those records, in forward time, on the ORIGINAL topology,
                            by an argument that does not use the dual at all

The dual's schedule need not come from a solve of this run: `load_dual` takes a saved one
(InstanceParams.dual_schedule_file), so one AllGather solve also gives the ReduceScatter wherever
the AllGather asks nothing of a switch that a reduction could not do there (section 12.4).

THE FLIPPED FRAME. Inside this module a reduction in progress is a list of ordinary `Send`s: the
dual's records with time flipped (`flip`), so `epoch` is when the contributors start and every
branch's `ready` is when the dual's sender holds the merged partial. Their links are still the
dual's (on the transposed topology), which is what the dual's ledger budgets. So the left shift and
its ledger run on them unchanged; only the dependency rule differs (`reduction_joins`).

Gurobi-free: imports only sends, retime and the Demand type.
"""
import copy
import hashlib
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, \
    Tuple

import numpy as np

from teccl.retime import RetimeReport, inexact_window, left_shift
from teccl.solvers.demand_layout import read_record
from teccl.sends import Branch, Identity, Link, Send, hops, links, switch_out

# The dual collective's name, for "0-Dual". The dual is the same tensor (Demand.dual), so this is
# a label for readers, not a dispatch table; dual_name() covers a demand file's own names.
DUAL_NAME = {"reduce_scatter": "allgather", "reduce": "broadcast",
             "reduce_scatterv": "allgatherv"}


def dual_name(collective: str) -> str:
    return DUAL_NAME.get(collective, f"{collective}_dual")


# Sections of the dual's schedule that describe deliveries, which a reduction does not have.
DUAL_ONLY_SECTIONS = ("6-Demand_Met", "7-Flows", "8-Chunk paths", "10-Sends")

# The schedule file's topology_fingerprint. Unnumbered, like Solver_Time: it is not part of the
# schedule.
TOPOLOGY_KEY = "Topology_Fingerprint"

# Relative slack on a capacity row, as in teccl/retime.py.
REL_TOL = 1e-6

Contributors = Mapping[Identity, FrozenSet[int]]


class ReductionError(ValueError):
    """A dual schedule that cannot be mirrored, or a mirrored one that breaks (R1)-(R5)."""


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------

def transposed(topology):
    """The topology with every link reversed: capacity and alpha transposed.

    The dual is solved on it, so the mirror puts on (j, i) exactly the traffic the solve budgeted
    for (i, j). Returns `topology` itself when both matrices are symmetric (every hierarchical and
    most named topologies), so a symmetric run is the same object, the same model, the same
    output. Otherwise a shallow copy; `ports` is symmetric by construction (Topology._check_ports).
    """
    cap = np.asarray(topology.capacity, dtype=float)
    alpha = np.asarray(topology.alpha, dtype=float)
    if np.array_equal(cap, cap.T) and np.array_equal(alpha, alpha.T):
        return topology
    out = copy.copy(topology)
    out.capacity = cap.T.tolist()
    out.alpha = alpha.T.tolist()
    return out


def topology_fingerprint(topology) -> str:
    """A short hash of what a schedule's validity reads off the network: every link's bandwidth (in
    bytes, so the solve's chunk size does not matter) and propagation delay, and which nodes are
    switches or passive. Every schedule file carries its topology's (TOPOLOGY_KEY)."""
    def links_of(matrix, scale):
        return [(i, j, "%.9g" % (v * scale)) for i, row in enumerate(matrix)
                for j, v in enumerate(row) if topology.capacity[i][j] > 0]
    facts = [len(topology.capacity), links_of(topology.capacity, topology.chunk_size),
             links_of(topology.alpha, 1.0), sorted(topology.switch_indices),
             sorted(getattr(topology, "passive_indices", ()) or ())]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()[:16]


def contributors_of(tensor: np.ndarray) -> Dict[Identity, FrozenSet[int]]:
    """(owner s, chunk c) -> the GPUs contributing to that shard: tensor[s][d][c] > 0."""
    t = np.asarray(tensor)
    out: Dict[Identity, Set[int]] = defaultdict(set)
    for s, d, c in zip(*np.nonzero(t > 0)):
        out[(int(s), int(c))].add(int(d))
    return {x: frozenset(v) for x, v in out.items()}


def refine(contributors: Contributors, subdivision: int) -> Dict[Identity, FrozenSet[int]]:
    """The contributors of every sub-chunk label: a hierarchical schedule refines chunk c of a
    source into labels c * Q + j, j < Q (DemandLayout.refine_label of a vector kind), each with the
    contributors of its chunk."""
    if subdivision == 1:
        return dict(contributors)
    return {(s, c * subdivision + j): v for (s, c), v in contributors.items()
            for j in range(subdivision)}


def dual_budget(topology, info: Mapping) -> Callable[[Link], float]:
    """Per DUAL link, the volume the dual's records may put on it in one epoch, in the records'
    own units: capacity (chunks/s at the topology's chunk_size) back to bytes/s, times the
    schedule's epoch, over its chunk size. For a flat MILP schedule that is capacity * epoch, the
    MILP's own row; for a hierarchical one, flat_schedule.link_budget at the fine epoch."""
    per_epoch = topology.chunk_size * info["1-Epoch_Duration"] / info["9-Chunk_Size"]
    return lambda link: topology.capacity[link[0]][link[1]] * per_epoch


def sends_of(info: Mapping) -> List[Send]:
    """The "10-Sends" records of a schedule dict as `Send`s. A record without a rate (the
    hierarchical stitch's unpaced intra-cell sends) keeps kind "intra"; every other is "network"."""
    out = []
    for r in info["10-Sends"]:
        out.append(Send(
            identity=(int(r["from"]), int(r["chunk"])), sender=int(r["sender"]),
            epoch=int(r["epoch"]), span=int(r["span"]), volume=float(r["volume"]),
            kind="network" if r.get("rate") is not None else "intra",
            fanout=tuple(Branch(int(b["to"]), tuple(int(v) for v in b["via"]), int(b["ready"]))
                         for b in r["branches"])))
    return out


def _landing(s: Send) -> int:
    return max(b.ready for b in s.fanout)


def horizon(sends: Iterable[Send]) -> int:
    """F: the dual's last landing. Every time point of the dual lies in [0, F], so the mirror does
    too, and a contributor that streams in the dual's last epoch starts the reduction at 0."""
    return max((_landing(s) for s in sends), default=0)


# ----------------------------------------------------------------------------------------------
# Theorem 2's gate
# ----------------------------------------------------------------------------------------------

def check_forest(sends: Sequence[Send], wanted: Contributors) -> List[str]:
    """Why mirroring `sends` would NOT give every owner each contribution exactly once (empty if
    it would). `wanted[x]` is the set of GPUs that receive identity x in the dual, i.e. contribute
    to shard x in the reduction.

    (F1) each (identity, node) is received at most once, and never by the identity's own source;
    (F2) every branch lies on the chain to some demand (no dead branch);
    (F3) every demand is delivered;
    and the dual is causal: a node sends an identity only after it holds it.
    Copy is idempotent and the sum is not, so these are exactly what a dual may get away with
    and a reduction may not.
    """
    problems: List[str] = []
    received: Dict[Tuple[Identity, int], int] = {}
    for s in sends:
        for b in s.fanout:
            key = (s.identity, b.receiver)
            if b.receiver == s.identity[0]:
                problems.append(f"{s.identity} is delivered back to its own source {b.receiver}")
            if key in received:
                problems.append(f"{s.identity} reaches {b.receiver} twice (ready "
                                f"{received[key]} and {b.ready}): its subtree would be counted "
                                f"twice")
            received.setdefault(key, b.ready)
    for s in sends:
        if s.sender != s.identity[0]:
            ready = received.get((s.identity, s.sender))
            if ready is None or ready > s.epoch:
                problems.append(f"{s.sender} sends {s.identity} at epoch {s.epoch} but holds it "
                                f"{'never' if ready is None else f'only from {ready}'}")
    # (F2): a node is useful for x if it wants x or forwards x to a useful node.
    by_sender: Dict[Tuple[Identity, int], List[Send]] = defaultdict(list)
    for s in sends:
        by_sender[(s.identity, s.sender)].append(s)
    useful: Dict[Tuple[Identity, int], bool] = {}

    def is_useful(x: Identity, v: int, seen: Set[int]) -> bool:
        key = (x, v)
        if key not in useful:
            if v in seen:          # a cycle can only be dead weight; causality reports it
                return False
            seen.add(v)
            useful[key] = v in wanted.get(x, ()) or any(
                is_useful(x, b.receiver, seen) for s in by_sender.get(key, ()) for b in s.fanout)
        return useful[key]

    for s in sends:
        for b in s.fanout:
            if not is_useful(s.identity, b.receiver, set()):
                problems.append(f"branch of {s.identity} from {s.sender} at {s.epoch} to "
                                f"{b.receiver} serves no demand")
    for x, dests in sorted(wanted.items()):
        for d in sorted(dests):
            if d != x[0] and (x, d) not in received:
                problems.append(f"{x} never reaches {d}, which wants it")
    return problems


# ----------------------------------------------------------------------------------------------
# The flipped frame and the reduction's own left shift
# ----------------------------------------------------------------------------------------------

def flip(sends: Sequence[Send], F: int) -> List[Send]:
    """t -> F - t on every record, start and landing trading places: the dual in the reduction's
    time, still on the dual's links. An involution (flip(flip(S, F), F) == S).

    Needs every branch to land exactly `span` after its send starts (retime.inexact_window), so
    one start stands for every leg; the caller checks."""
    out = []
    for s in sends:
        start = F - _landing(s)
        out.append(Send(identity=s.identity, sender=s.sender, epoch=start,
                        fanout=tuple(Branch(b.receiver, b.via, F - s.epoch) for b in s.fanout),
                        span=s.span, volume=s.volume, kind=s.kind))
    return out


def reduction_joins(flipped: Sequence[Send]) -> List[List[int]]:
    """Per flipped record, the records it waits for: a node sends its partial of x only once every
    partial of x addressed to it has landed. In the flipped frame a record's `sender` is the node
    that receives the merged partial and its branches' receivers are the contributors, so record i
    waits for every record of its identity whose sender is one of i's contributors."""
    by_node: Dict[Tuple[Identity, int], List[int]] = defaultdict(list)
    for j, s in enumerate(flipped):
        by_node[(s.identity, s.sender)].append(j)
    return [sorted(j for b in s.fanout for j in by_node.get((s.identity, b.receiver), ()))
            for s in flipped]


def shift_reduction(sends: Sequence[Send], F: int, budget: Callable[[Link], float]
                    ) -> Tuple[List[Send], RetimeReport]:
    """The left shift of the REDUCTION (a right shift of the dual), returned as dual records.

    `budget(link)` is the per-epoch volume of a DUAL link, the row the solve itself used. The
    reduction's makespan and every contributor's release can only move earlier (Theorem 3), so the
    horizon F still bounds the result. Declines, unchanged, where retime.left_shift does.
    """
    sends = list(sends)
    reason = inexact_window(sends)
    if reason:
        return left_shift(sends, budget)    # reports the reason, returns the input unchanged
    flipped = flip(sends, F)
    shifted, report = left_shift(flipped, budget, joins=reduction_joins(flipped))
    return flip(shifted, F), report


# ----------------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------------

def serialize(sends: Sequence[Send], F: int, bytes_per_chunk: float,
              epoch_duration: float) -> List[Dict]:
    """The dual records mirrored into forward-frame "11-Reduces" records.

    A dual send (sender u, start k, branches (r_i, via_i, ready_i)) is the reduction record:
    receiver u holds the merged partial from F - k; each contributor r_i streams its partial along
    via_i reversed from F - ready_i. `from` is the shard's owner, as in "10-Sends"."""
    out = []
    for s in sends:
        legs = sorted(({"from": b.receiver, "via": list(reversed(b.via)), "epoch": F - b.ready}
                       for b in s.fanout), key=lambda g: (g["epoch"], g["from"]))
        out.append({
            "chunk": s.identity[1], "from": s.identity[0], "receiver": s.sender,
            "ready": F - s.epoch, "span": s.span,
            "rate": (s.volume * bytes_per_chunk / (s.span * epoch_duration)
                     if s.kind == "network" else None),
            "volume": s.volume, "legs": legs})
    out.sort(key=lambda r: (min(g["epoch"] for g in r["legs"]), r["receiver"], r["from"],
                            r["chunk"]))
    return out


def shard_done(records: Sequence[Mapping]) -> Dict[str, Dict[str, int]]:
    """"6-Shard_Done": owner -> chunk -> the epoch from which the owner holds the full result."""
    done: Dict[Tuple[int, int], int] = {}
    for r in records:
        if r["receiver"] == r["from"]:
            key = (r["from"], r["chunk"])
            done[key] = max(done.get(key, 0), r["ready"])
    out: Dict[str, Dict[str, int]] = defaultdict(dict)
    for (s, c), t in sorted(done.items()):
        out[f"GPU {s}"][f"Chunk {c}"] = t
    return dict(out)


# ----------------------------------------------------------------------------------------------
# The independent checker
# ----------------------------------------------------------------------------------------------

def _leg_path(record: Mapping, leg: Mapping) -> List[int]:
    return [leg["from"]] + list(leg["via"]) + [record["receiver"]]


def record_windows(record: Mapping) -> Dict[Link, range]:
    """The epochs each link of a reduce record is held: a leg's first link from the leg's start,
    every other link until the record's ready -- the mirror of sends.link_windows (exact when
    propagation rounds to zero, when every leg starts at ready - span)."""
    span = record["span"]
    windows: Dict[Link, range] = {}
    for leg in record["legs"]:
        path = _leg_path(record, leg)
        for n, link in enumerate(zip(path, path[1:])):
            start = leg["epoch"] if n == 0 else record["ready"] - span
            windows.setdefault(link, range(start, start + span))
    return windows


def check_reduce_schedule(records: Sequence[Mapping], contributors: Contributors,
                          switches: Iterable[int], reducing: Iterable[int] = (),
                          budget: Optional[Callable[[Link], float]] = None,
                          limit: int = 50, fanin: Optional[int] = None,
                          state_budget: Optional[float] = None) -> List[str]:
    """Why `records` ("11-Reduces") is NOT a correct reduction on the forward topology (empty if
    it is). Uses nothing from the dual.

    (R1) capacity: per link per epoch, sum of volume/span over the records holding it <= budget
         (skipped when `budget` is None);
    (R2) join causality: a node starts streaming its partial of x only after every partial of x
         addressed to it has landed;
    (R3) exactly once: each (x, node) streams its partial at most once, and the owner never;
    (R4) merges (two legs of one record meeting) only at reducing switches, each combining at most
         `fanin` partials, and per (switch, epoch) the merges streaming through it holding at most
         `state_budget` (sum of volume / span over them, the records' units; section 5.2);
    (R5) completeness, by evaluating the reduction symbolically: each owner ends with its own
         value and every contribution, each exactly once, and nothing is left stranded.
    """
    problems: List[str] = []
    switches = set(switches)
    reducing = set(reducing)

    def bad(msg: str) -> bool:
        problems.append(msg)
        return len(problems) >= limit

    sent: Dict[Tuple[Identity, int], Tuple[int, Mapping]] = {}   # (x, v) -> (start, record)
    incoming: Dict[Tuple[Identity, int], List[Mapping]] = defaultdict(list)
    load: Dict[Tuple[Link, int], float] = defaultdict(float)
    state: Dict[Tuple[int, int], float] = defaultdict(float)
    for r in records:
        x = (r["from"], r["chunk"])
        u = r["receiver"]
        if not r["legs"]:
            if bad(f"record of {x} into {u} has no leg"):
                return problems
            continue
        if u in switches and bad(f"record of {x} ends at switch {u}"):
            return problems
        incoming[(x, u)].append(r)
        succ: Dict[int, int] = {}
        indeg: Dict[int, Set[int]] = defaultdict(set)
        for leg in r["legs"]:
            v = leg["from"]
            if leg["epoch"] < 0 and bad(f"{v} streams {x} at epoch {leg['epoch']} < 0"):
                return problems
            if leg["epoch"] + r["span"] > r["ready"] and bad(
                    f"{v}'s leg of {x} into {u} starts at {leg['epoch']} with span {r['span']} "
                    f"but the record is ready at {r['ready']}"):
                return problems
            if v in switches and bad(f"switch {v} contributes a partial of {x}"):
                return problems
            if v == x[0] and bad(f"owner {v} streams its partial of shard {x} away"):
                return problems
            if (x, v) in sent and bad(f"{v} streams its partial of {x} twice"):
                return problems
            sent[(x, v)] = (leg["epoch"], r)
            path = _leg_path(r, leg)
            for a, b in zip(path, path[1:]):
                if succ.setdefault(a, b) != b and bad(
                        f"record of {x} into {u}: {a} forwards to both {succ[a]} and {b}"):
                    return problems
                indeg[b].add(a)
        for node, preds in indeg.items():
            if len(preds) < 2:
                continue
            if node not in reducing and bad(
                    f"record of {x} into {u} merges {sorted(preds)} at {node}, which "
                    f"{'is not a reducing switch' if node in switches else 'is not a switch'}"):
                return problems
            if fanin is not None and len(preds) > fanin and bad(
                    f"record of {x} into {u} merges {len(preds)} partials at {node}, more than "
                    f"its fan-in {fanin}"):
                return problems
            if state_budget is not None and node in succ:
                window = record_windows(r)[(node, succ[node])]
                for t in window:
                    state[(node, t)] += r["volume"] / r["span"]
        if budget is not None:
            per = r["volume"] / r["span"]
            for link, window in record_windows(r).items():
                for t in window:
                    load[(link, t)] += per
    if state_budget is not None:
        for (node, t), v in sorted(state.items()):
            if v > state_budget * (1 + REL_TOL) + 1e-12 and bad(
                    f"switch {node} holds {v:g} of merge state in epoch {t}, budget "
                    f"{state_budget:g}"):
                return problems
    if budget is not None:
        for (link, t), v in sorted(load.items()):
            cap = budget(link)
            if v > cap * (1 + REL_TOL) + 1e-12 and bad(
                    f"link {link} carries {v:g} in epoch {t}, budget {cap:g}"):
                return problems
    # (R2)
    for (x, v), (start, _r) in sorted(sent.items(), key=lambda kv: (kv[0], kv[1][0])):
        for r in incoming.get((x, v), ()):
            if r["ready"] > start and bad(
                    f"{v} streams its partial of {x} at {start}, before the partial landing at "
                    f"{r['ready']} has arrived"):
                return problems
    # (R5): the owner's value is its own term plus, recursively, every partial addressed to it.
    receivers_of: Dict[Identity, Set[int]] = defaultdict(set)
    for (x, v) in incoming:
        receivers_of[x].add(v)
    identities = set(contributors) | {x for x, _v in sent} | set(receivers_of)
    for x in sorted(identities):
        owner = x[0]
        wanted = set(contributors.get(x, ()))
        got: Counter = Counter()
        stack, seen, cyclic = [owner], set(), None
        while stack:
            v = stack.pop()
            if v in seen:
                cyclic = v
                break
            seen.add(v)
            if v == owner or v in wanted:
                got[v] += 1
            for r in incoming.get((x, v), ()):
                stack.extend(leg["from"] for leg in r["legs"])
        if cyclic is not None:
            if bad(f"the reduction tree of {x} reaches {cyclic} twice (a cycle, or one node "
                   f"feeding two parents)"):
                return problems
            continue
        expect = Counter({d: 1 for d in wanted | {owner}})
        if got != expect:
            extra = sorted(d for d in got if got[d] > expect.get(d, 0))
            missing = sorted(d for d in expect if got.get(d, 0) < expect[d])
            if bad(f"owner {owner} of {x} ends with the wrong sum: missing {missing}, counted "
                   f"too often or not a contributor {extra}"):
                return problems
        stranded = sorted(v for v in receivers_of.get(x, ()) if v != owner and (x, v) not in sent)
        if stranded and bad(f"partials of {x} reach {stranded} and are never forwarded"):
            return problems
    return problems


# ----------------------------------------------------------------------------------------------
# The entry point
# ----------------------------------------------------------------------------------------------

@dataclass
class ReductionContext:
    """What the driver knows about the requested reduction, for `reduction_info`."""
    collective: str                           # requested, e.g. "reduce_scatter"
    contributors: Dict[Identity, FrozenSet[int]]
    topology: object                          # the ORIGINAL (forward) topology
    root: Optional[int] = None
    left_shift: bool = True
    reduce_skew: float = 1.0                  # InstanceParams.reduce_skew, for the state check
    # A demand file's transfers in chunks (quantize.RootUnits), whose "12-Demand" section
    # reduction_info writes in the reduction's own terms; None for a uniform collective.
    units: Optional[object] = None

    @property
    def reducing(self) -> FrozenSet[int]:
        return frozenset(getattr(self.topology, "reducing_switch_indices", ()) or ())


def _attach_reduction_demand(info: Dict, ctx: ReductionContext, dual_info: Mapping, dual_topology,
                             subdivision: int) -> None:
    """A demand file reduction's "12-Demand" section, in its own terms. The dual's (if it has one)
    was written for the dual's finish time, which the mirror and the left shift change. The cut
    bound is the dual's, on the topology the dual was solved on: reversing every link maps each cut
    of the dual onto a cut of the reduction with the same capacity."""
    from teccl.solvers.demand_report import attach_demand_section

    dual = dual_info.get("12-Demand") or {}
    attach_demand_section(info, ctx.units, dual_topology,
                          (dual.get("report") or {}).get("symmetry_group_order"),
                          refinement=subdivision, levels=dual.get("levels"))


def merge_switches(sends: Iterable[Send]) -> List[int]:
    """The switches at which some send is copied, i.e. where its mirror merges."""
    return sorted({sw for s in sends for sw, outs in switch_out(s).items() if len(outs) > 1})


def load_dual(path: str, ctx: ReductionContext, dual_topology) -> Tuple[Dict, int]:
    """A saved schedule of the dual collective, ready for `reduction_info`: (its dict, its
    sub-chunk refinement Q).

    The gate is on the SCHEDULE, not on how it was solved: an AllGather solved with switch copy on
    may never have used it. If the dual's makespan is optimal, so is the mirrored one: letting
    switches copy only relaxes the model a separate reduction solve would use.

    Raises ReductionError for what `reduction_info` cannot see or would report obscurely. It still
    checks everything else itself, from the records: demand, exactly-once, capacity, fan-in, state.
    """
    def refuse(why: str) -> None:
        raise ReductionError(f"dual_schedule_file {path} cannot be reused for {ctx.collective}: "
                             f"{why}")

    with open(path) as f:
        info = json.load(f)
    section = info.get("12-Demand")
    if ctx.units is None:
        expected, found = dual_name(ctx.collective), info.get("0-Collective")
        if found != expected:
            refuse(f"it holds {found!r}, and the dual is {expected!r}")
    else:
        # The transfers decide, not the names: the dual has this demand's, sent the other way.
        if section is None or section.get("op") != "copy":
            refuse(f"it holds {info.get('0-Collective')!r}, not the copy of a demand file")
        saved = {read_record(t, "copy"): t["bytes"] for t in section["transfers"]}
        asked = {(t.src, t.dsts): t.bytes for t in ctx.units.request.transfers}
        differ = sorted(k for k in saved.keys() | asked.keys() if saved.get(k) != asked.get(k))
        if differ:
            src, dsts = differ[0]
            refuse(f"it was solved for other bytes: {len(differ)} transfer(s) differ, e.g. between "
                   f"{src} and {list(dsts)} it has {saved.get((src, dsts), 0)} and this input asks "
                   f"for {asked.get((src, dsts), 0)}")
    if ctx.root is not None and info.get("0-Root", ctx.root) != ctx.root:
        refuse(f"its root is {info['0-Root']}, not {ctx.root}")
    if not info.get("10-Sends"):
        refuse('it has no "10-Sends" records (a flat LP schedule, or one written before them)')
    if dual_topology is not ctx.topology:
        refuse("the topology's links differ by direction, so a schedule solved on it loads the "
               "wrong direction once mirrored; unset dual_schedule_file to solve the dual on the "
               "transposed topology")
    stamped = info.get(TOPOLOGY_KEY)
    if stamped is None:
        logging.warning("%s carries no %s: that it was solved on this topology is checked only "
                        "through link capacities, not propagation delays", path, TOPOLOGY_KEY)
    elif stamped != topology_fingerprint(ctx.topology):
        refuse("it was solved on another topology (link bandwidths, delays or switches differ)")
    ratio = ctx.topology.chunk_size / info["9-Chunk_Size"]
    subdivision = round(ratio)
    if subdivision < 1 or abs(ratio - subdivision) > REL_TOL * ratio:
        refuse(f"its chunk size {info['9-Chunk_Size']:g} does not divide this input's "
               f"{ctx.topology.chunk_size:g}")
    merges = merge_switches(sends_of(info))
    missing = [sw for sw in merges if sw not in ctx.reducing]
    if missing:
        refuse(f"it copies at switches {missing}, which would have to reduce. Declare them in "
               f"reducing_switch_indices if they can, reuse a schedule solved with switch_copy "
               f"false, or unset dual_schedule_file to solve the reduction")
    if merges and getattr(ctx.topology, "reduce_throughput", None) is not None:
        refuse("it merges at switches and reduce_throughput is set, which only a solve enforces")
    # Not the reduction's: the dual's own left shift, if it had one.
    info.pop("Left_Shift", None)
    return info, subdivision


def reduction_info(dual_info: Mapping, ctx: ReductionContext, dual_topology,
                   subdivision: int = 1) -> Dict:
    """The dual's finished schedule dict -> the reduction's.

    `dual_topology` is the topology the dual was solved on (the transposed one); its capacity, at
    the schedule's own epoch and chunk size, is the ledger of the shift and of the checker
    (dual_budget). `subdivision` is a hierarchical schedule's sub-chunk refinement Q. Raises
    ReductionError if the dual is not a forest (it would double-count) or the mirrored schedule
    fails its own checker.
    """
    budget = dual_budget(dual_topology, dual_info)
    contributors = refine(ctx.contributors, subdivision)
    sends = sends_of(dual_info)
    problems = check_forest(sends, contributors)
    if problems:
        raise ReductionError(f"the dual schedule cannot be mirrored ({len(problems)} problems): "
                             + "; ".join(problems[:5]))
    F = horizon(sends)
    report = None
    if ctx.left_shift:
        sends, report = shift_reduction(sends, F, budget)
        print(f"[reduction] {report.summary()}")
    delta = dual_info["1-Epoch_Duration"]
    records = serialize(sends, F, dual_info["9-Chunk_Size"], delta)
    state_gb = getattr(ctx.topology, "reduce_state_gb", None)
    problems = check_reduce_schedule(
        records, contributors, getattr(ctx.topology, "switch_indices", ()), ctx.reducing,
        lambda link: budget((link[1], link[0])),
        fanin=getattr(ctx.topology, "reduce_max_fanin", None),
        state_budget=(state_gb / (dual_info["9-Chunk_Size"] * ctx.reduce_skew)
                      if state_gb is not None else None))
    if problems:
        raise ReductionError(f"the mirrored schedule is not a correct reduction "
                             f"({len(problems)} problems): " + "; ".join(problems[:5]))

    epochs = max((r["ready"] for r in records), default=0)
    info = {k: v for k, v in dual_info.items() if k not in DUAL_ONLY_SECTIONS}
    info["0-Collective"] = ctx.collective
    # A dual solved in this run carries the reduction's own name; a reused one has its own.
    found = dual_info.get("0-Collective")
    info["0-Dual"] = found if found not in (None, ctx.collective) else dual_name(ctx.collective)
    if ctx.root is not None:
        info["0-Root"] = ctx.root
    else:
        info.pop("0-Root", None)
    info["3-Epochs_Required"] = epochs
    info["4-Collective_Finish_Time"] = delta * epochs
    dual_finish = dual_info.get("4-Collective_Finish_Time") or 0.0
    info["5-Algo_Bandwidth"] = (dual_info.get("5-Algo_Bandwidth", 0.0) * dual_finish
                                / (delta * epochs)) if epochs else 0.0
    info["6-Shard_Done"] = shard_done(records)
    info["11-Reduces"] = records
    if ctx.units is not None:
        _attach_reduction_demand(info, ctx, dual_info, dual_topology, subdivision)
    if report is not None:
        info["Left_Shift"] = report.summary()
    return info
