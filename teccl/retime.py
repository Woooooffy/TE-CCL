"""
The left shift: re-time a finished schedule so every send starts as early as its data and the links
allow, without changing any route, span, fan-out or volume.

It runs on `Send` records (teccl/sends.py), after the schedule is complete and before any output is
built from it, so it is the same pass for every producer of records -- the flat MILP's extraction and
the hierarchical stitch -- and nothing about which solver ran is visible here.

THE LEDGER. One row per (link, epoch): a send charges `volume / span` to every link of its tree for
each epoch it holds that link (`sends.link_windows`), against the caller's per-epoch `budget(link)` in
the same volume units. That is the MILP's own capacity row (a class-b send streams 1/(b+1) chunk per
epoch) and, at the stitch, the fine-link row at delta -- which on a single-NVSwitch cell is also the
crossbar's one-chunk-per-port-per-round rule, so intra-cell and network records share one ledger.

THE GROUP. What moves is a group: the network records on one connection (same sender, same receivers,
same routes) that start in the same epoch. They were sized to run side by side, each at its share of
the link, but the runtime sends one connection's records strictly in order; the lowering makes up for
that by running a group back to back at its total rate, which it can only do while the group still
starts together (ncclize, _widen_rates_for_tb_serialization). Shifted one by one, records whose data
lands a few epochs apart would start a few epochs apart, and queue at their small shares. Any other
record (kind != "network": intra-cell, unpaced) is a group of its own.

THE ORDER. Groups are placed one at a time in nondecreasing ORIGINAL start; ties go to the longest
remaining tail (the time from a record's own landing to the last landing it feeds; a group's is its
longest), then to (sender, identity, receivers, kind) so the output is deterministic.

THE STEP. A record may start once some already-placed delivery of its identity has landed at its
sender (a source holds its own identities from epoch 0); a group once all of its records may, and
once the groups placed before it on its connection are over -- or at its original start, if the input
overlaps them there. It takes the first start in [that, original start] at which every row it touches
stays within budget. So two records overlap on a connection without starting together only if they
already did in the input.

JOINS. A reduction combines before it forwards: a node sends its partial only once EVERY partial
addressed to it has landed. The caller says so with `joins` -- per record, the records it must wait
for -- in place of the one-delivery rule above. The order, the ledger and the step are unchanged,
and so is the theorem: a joined record still starts after each of its predecessors lands, so it is
still placed after them.

WHY THIS IS SAFE (Theorem 3 of teccl/docs/reduction_design.md, section 6.2). The ledger only ever holds
placed records and satisfies every row, so capacity holds for any order. If every link window of every
record starts at the record's own start, then in this order a record's original start always still
fits at its turn: everything placed before it started no later than it did and only moved earlier,
and a window that slides left frees load only at epochs at or after its old start, which is where
this record's windows lie. A group's records share one original start, so the argument covers them
together, and the wait for the connection is capped at that start. So the search never fails and no
record starts later than before; the makespan and every landing time can only improve.

THE PRECONDITION is checked here, from the records alone: every branch must land exactly `span`
epochs after its send starts (`ready == epoch + span`). That is what zero propagation delay and
cut-through switches produce; with alpha > 0, or a store-and-forward switch on a path, a later link's
window starts after the record's start and the theorem no longer applies, so the pass returns the
schedule unchanged and says why. It also declines a schedule that already breaks its own ledger.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from teccl.sends import Identity, Link, Send, delivery_index, link_windows

# Relative slack on a ledger row, for solver-produced loads that sit at the budget up to the
# solver's feasibility tolerance.
REL_TOL = 1e-6


@dataclass(frozen=True)
class RetimeReport:
    applied: bool
    reason: str = ""                # why the pass declined; empty when it ran
    records: int = 0
    moved: int = 0                  # records whose start moved earlier
    epochs_gained: int = 0          # sum over records of (old start - new start)
    makespan_before: int = 0        # max branch ready
    makespan_after: int = 0
    landing_sum_before: int = 0     # sum of branch ready over every branch
    landing_sum_after: int = 0

    def summary(self) -> str:
        if not self.applied:
            return f"left shift skipped: {self.reason}"
        return (f"left shift: {self.moved} of {self.records} sends start earlier "
                f"({self.epochs_gained} epochs in total); makespan {self.makespan_before} -> "
                f"{self.makespan_after}, summed landing {self.landing_sum_before} -> "
                f"{self.landing_sum_after}")


def inexact_window(sends: Sequence[Send]) -> Optional[str]:
    """Why the left shift's guarantee does not hold for this schedule, or None if it does."""
    for s in sends:
        for b in s.fanout:
            if b.ready != s.epoch + s.span:
                return (f"send of {s.identity} from {s.sender} at epoch {s.epoch} (span {s.span}) "
                        f"lands on {b.receiver} at {b.ready}, not {s.epoch + s.span}: propagation "
                        f"delay or a store-and-forward switch puts a later link's window after the "
                        f"send's start, where the shift is not guaranteed")
    return None


def _charge(ledger: Dict[Tuple[Link, int], float], s: Send, start: int) -> None:
    per = s.volume / s.span
    for link in link_windows(s):
        for t in range(start, start + s.span):
            ledger[(link, t)] += per


def _overloaded(ledger: Dict[Tuple[Link, int], float],
                budget: Callable[[Link], float]) -> Optional[Tuple[Link, int, float, float]]:
    for (link, t), load in sorted(ledger.items()):
        cap = budget(link)
        if load > cap * (1 + REL_TOL) + 1e-12:
            return link, t, load, cap
    return None


def _landing(s: Send) -> int:
    return max(b.ready for b in s.fanout)


def _tails(sends: Sequence[Send], preds: Sequence[Sequence[int]]) -> List[int]:
    """Per record: epochs from its own last landing to the last landing anywhere below it."""
    end = [_landing(s) for s in sends]
    below = list(end)
    # A record starts strictly after each of its predecessors lands, so decreasing start is a
    # valid successors-first order.
    for i in sorted(range(len(sends)), key=lambda i: -sends[i].epoch):
        for p in preds[i]:
            below[p] = max(below[p], below[i])
    return [below[i] - end[i] for i in range(len(sends))]


def _connection(s: Send) -> Tuple:
    """What the runtime serializes: the sends from one node to the same receivers by the same routes."""
    return s.sender, tuple((b.receiver, b.via) for b in s.fanout)


def _groups(sends: Sequence[Send]) -> List[List[int]]:
    """The records that move together (module docstring, THE GROUP), as lists of indices."""
    groups: Dict[Tuple, List[int]] = defaultdict(list)
    for i, s in enumerate(sends):
        groups[(_connection(s), s.epoch) if s.kind == "network" else (i,)].append(i)
    return list(groups.values())


def left_shift(sends: Sequence[Send], budget: Callable[[Link], float],
               joins: Optional[Sequence[Sequence[int]]] = None
               ) -> Tuple[List[Send], RetimeReport]:
    """Re-time `sends` (any order, any units) against `budget(link)` per epoch.

    `joins[i]`, when given, lists the indices (into `sends`) of the records record i must wait for:
    it may start once every one of them has landed, and a record with none may start at 0. Without
    it, a record waits for the delivery of its identity to its sender (none at the source).

    Returns the re-timed records in the input order, and what happened. When the precondition fails
    or the input already breaks the ledger, returns the input unchanged with the reason.
    """
    sends = list(sends)
    makespan = max((b.ready for s in sends for b in s.fanout), default=0)
    landings = sum(b.ready for s in sends for b in s.fanout)
    unchanged = dict(records=len(sends), makespan_before=makespan, makespan_after=makespan,
                     landing_sum_before=landings, landing_sum_after=landings)

    reason = inexact_window(sends)
    if reason:
        return sends, RetimeReport(applied=False, reason=reason, **unchanged)

    original: Dict[Tuple[Link, int], float] = defaultdict(float)
    for s in sends:
        _charge(original, s, s.epoch)
    over = _overloaded(original, budget)
    if over:
        (a, b), t, load, cap = over
        return sends, RetimeReport(
            applied=False, reason=f"the input schedule already exceeds link ({a}, {b}) in epoch "
                                  f"{t} ({load:g} against {cap:g}); nothing to preserve", **unchanged)

    # Each record's predecessors in the ORIGINAL schedule: the delivery of its identity to its
    # sender, or the caller's joins.
    if joins is None:
        index = delivery_index(sends)
        position = {id(s): i for i, s in enumerate(sends)}
        preds: List[List[int]] = []
        for i, s in enumerate(sends):
            if s.sender == s.identity[0]:
                preds.append([])
                continue
            hop = index.get((s.identity, s.sender))
            if hop is None:
                raise ValueError(f"send of {s.identity} from {s.sender} at epoch {s.epoch} has no "
                                 f"delivery of its data to its sender; the schedule is not causal")
            preds.append([position[id(hop[0])]])
    else:
        if len(joins) != len(sends):
            raise ValueError(f"joins has {len(joins)} entries for {len(sends)} records")
        preds = [list(j) for j in joins]
        for i, s in enumerate(sends):
            for j in preds[i]:
                if _landing(sends[j]) > s.epoch:
                    raise ValueError(
                        f"send of {s.identity} from {s.sender} at epoch {s.epoch} waits for a "
                        f"record that lands only at {_landing(sends[j])}; the schedule is not "
                        f"causal")
    tails = _tails(sends, preds)

    def rank(i: int) -> Tuple:
        s = sends[i]
        return s.sender, s.identity, tuple(b.receiver for b in s.fanout), s.kind

    order = sorted(_groups(sends), key=lambda group: (
        sends[group[0]].epoch, -max(tails[i] for i in group), min(rank(i) for i in group)))

    ledger: Dict[Tuple[Link, int], float] = defaultdict(float)
    # (identity, node) -> earliest landing among PLACED deliveries
    held: Dict[Tuple[Identity, int], int] = {}
    # connection -> end of the last network record PLACED on it
    busy: Dict[Tuple, int] = defaultdict(int)
    out: List[Optional[Send]] = [None] * len(sends)

    def data_ready(i: int) -> int:
        s = sends[i]
        if joins is not None:
            if any(out[j] is None for j in preds[i]):
                raise AssertionError(f"send of {s.identity} from {s.sender} at epoch {s.epoch} "
                                     f"is placed before a record it joins")
            ready = max((_landing(out[j]) for j in preds[i]), default=0)
        elif s.sender == s.identity[0]:
            ready = 0
        else:
            ready = held.get((s.identity, s.sender))
            if ready is None:
                raise AssertionError(f"send of {s.identity} from {s.sender} at epoch {s.epoch} "
                                     f"is placed before any delivery of its data")
        if ready > s.epoch:
            raise AssertionError(f"send of {s.identity} from {s.sender} at epoch {s.epoch} has its "
                                 f"data only from {ready}")
        return ready

    moved = gained = 0
    for group in order:
        first = sends[group[0]]
        network = first.kind == "network"
        connection = _connection(first)
        # One connection, so every record holds the same links; the load at each offset from the
        # group's start differs only if the spans do.
        links = list(link_windows(first))
        caps = [budget(link) * (1 + REL_TOL) + 1e-12 for link in links]
        load = [0.0] * max(sends[i].span for i in group)
        for i in group:
            for t in range(sends[i].span):
                load[t] += sends[i].volume / sends[i].span
        e = max(data_ready(i) for i in group)
        if network:
            e = max(e, min(busy[connection], first.epoch))
        while True:
            # Scan the window right to left. A conflict at offset t rules out this start; when the
            # load is flat it rules out every start up to e + t, so the next candidate is past it.
            conflict = next((t for t in range(len(load) - 1, -1, -1)
                             if any(ledger[(link, e + t)] + load[t] > cap
                                    for link, cap in zip(links, caps))), None)
            if conflict is None:
                break
            e += conflict + 1 if load[0] == load[-1] else 1
            if e > first.epoch:
                raise AssertionError(
                    f"send of {first.identity} from {first.sender} no longer fits at its own start "
                    f"{first.epoch}; Theorem 3's precondition was checked, so this is a bug")
        d = e - first.epoch
        for i in group:
            s = sends[i]
            shifted = s if d == 0 else replace(
                s, epoch=e, fanout=tuple(replace(b, ready=b.ready + d) for b in s.fanout))
            _charge(ledger, shifted, e)
            for b in shifted.fanout:
                key = (shifted.identity, b.receiver)
                if key not in held or b.ready < held[key]:
                    held[key] = b.ready
            if d:
                moved += 1
                gained -= d
            out[i] = shifted
        if network:
            busy[connection] = max(busy[connection], e + len(load))

    result = [x for x in out if x is not None]
    return result, RetimeReport(
        applied=True, records=len(result), moved=moved, epochs_gained=gained,
        makespan_before=makespan,
        makespan_after=max((b.ready for s in result for b in s.fanout), default=0),
        landing_sum_before=landings,
        landing_sum_after=sum(b.ready for s in result for b in s.fanout))
