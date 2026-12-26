"""Post-solve port splitting: realize one modeled link as P parallel ports.

The solver models a link as a single pipe of bandwidth B. Real fabrics often build that B out
of P parallel ports of B/P (two up ports into the same spine, say). Those are not the same
constraint: `sum(rate) <= B` on a link is strictly weaker than `sum(rate) <= B/P` on each port,
and a schedule that satisfies the first can be infeasible under the second.

This pass closes that gap AFTER the solve, without touching it. Volumes, epochs, rates and
routes are unchanged; only the port label is new. If the per-port packing succeeds, the
makespan is preserved exactly.

THE MODEL. Three objects, each a bijection with a physical thing:

    Flow     <-> a path                       (src, switches, dst)
    TreeFlow <-> a tree of links              (a multicast send, or an in-switch reduction)
    SubFlow  <-> a route plus its ports       (one port per link of a Flow or a TreeFlow)

A tree is ONE transmission: its branches share links, and a shared link carries it once, on one
port. So a tree gets a port per LINK, not per branch, and otherwise packs like a path: a link's
in-port is the port of the tree link(s) into its tail, and a tree rides one SubFlow unless the
packing has to partition its pieces.

A SubFlow is what actually crosses wires, so it is what everything downstream keys on: the
channel allocator, the flow-id/route bijection, and the switch forwarding table. Its identity is
purely spatial. Nothing about WHEN it runs belongs in it -- `(channel, peer)` has to stay one
logical connection with its own FIFO and in-order delivery, and an epoch-dependent key would
split one connection's traffic across two of them.

The packing's whole job is to give each Flow exactly ONE SubFlow. When a flow will not fit a
single port it falls back to several, and its pieces are partitioned among them. That fallback
is one mechanism, not two: partitioning across epochs yields subflows alive at different times,
partitioning within an epoch yields concurrent subflows at finer rates. Same object, same key,
same downstream treatment.

Two rules pick the port, tried in order for the whole schedule:

    spread   each flow whole, on the EMPTIEST port that fits it
    pack     each flow on the FULLEST port that still fits, split only if it fits nowhere

Both respect every port's bandwidth, so on the planned timing they finish together. Spreading is
tried first because a program's sends drift off that timing: on a lightly loaded bundle, packing
puts them all on a few ports, where they queue while the others idle. Packing is what keeps flows
whole on nearly full links, so it takes over when spreading would not.

Both rules are greedy, and packing can strand a piece that a different placement would fit:
sends whose spans overlap without starting together (a left-shifted schedule) leave room on every
port at some epoch of a piece's span but on no single port for all of it. A link where that
happens is REPAIRED (`_repair_link`): every piece on it, at every depth, is placed again one by
one in order of start (`_start_order`), which cannot get stuck when all pieces hold one rate, and
then the flows that split are rejoined by re-solving two ports at a time (`_rejoin_flows`). Ports
bind only on their own link, so repairing one link leaves every other link's assignment valid.

Design notes in port_split_design.md. The two decisions worth knowing here:

  * The port a flow occupies at hop k is decided by its own hop k-1 (leaving u on port p of
    (u,v) IS arriving at v on port p). That dependency runs forward in k within a flow, so
    sweeping by hop index is always well-founded. Sweeping by LINK is not: aggregating the
    same dependency to link level can produce cycles. A tree link's depth is one more than
    the deepest tree link into its tail (a path's hop k has depth k), so the sweep is by depth.
  * Capacity is per epoch and epochs are independent pools, but one port decision covers a
    piece's whole life -- so this is VECTOR bin packing, and a "size" is a vector, never a
    scalar. Order by peak relative load; score a placement by max over epochs.
"""

from __future__ import annotations

import bisect
import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

Link = Tuple[int, int]
Edge = Tuple[Link, Tuple[Link, ...]]   # a route's link, and the route's links into its tail
InPort = Tuple[object, int]     # (in-link, or ('origin', gpu) at depth 0; port index on it)
InPortOf = Callable[['FlowLoad', 'Piece'], InPort]   # the in-port of a piece at the link solved
Address = Tuple[int, int, int]  # (origin, chunk, epoch) -- see Piece


# ----------------------------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Flow:
    """A path: the route the solve chose, exactly as the schedule names it."""
    src: int
    switches: Tuple[int, ...]
    dst: int

    def path(self) -> Tuple[int, ...]:
        return (self.src,) + self.switches + (self.dst,)

    def hops(self) -> List[Link]:
        p = self.path()
        return list(zip(p, p[1:]))

    def edges(self) -> List[Edge]:
        """Each hop with the hop it arrives on (none for the first). Positional, so a path that
        repeats a node still has one in-hop per hop; assign_ports refuses such a path."""
        h = self.hops()
        return [(link, (h[k - 1],) if k else ()) for k, link in enumerate(h)]

    def __str__(self) -> str:
        via = "->".join(str(s) for s in self.switches)
        return f"{self.src}->{self.dst}" + (f" via {via}" if via else "")


@dataclass(frozen=True)
class TreeFlow:
    """A tree of links one transmission crosses: a multicast send (an out-tree from its sender:
    each node entered by one link) or an in-switch reduction (an in-tree to its receiver: each
    node left by one link). The links alone are the identity; they are sorted, so `hops()` (the
    order a SubFlow lists its ports in) is fixed. Built from a record by record_tree."""
    links: Tuple[Link, ...]

    def hops(self) -> List[Link]:
        return list(self.links)

    def edges(self) -> List[Edge]:
        """Each link with the tree's links into its tail: none at a sender or a contributor,
        one in an out-tree, one per merging stream in an in-tree."""
        into = defaultdict(list)
        for u, v in self.links:
            into[v].append((u, v))
        return [(link, tuple(into[link[0]])) for link in self.links]

    def __str__(self) -> str:
        return "tree " + " ".join(f"{u}->{v}" for u, v in self.links)


AnyFlow = Union[Flow, TreeFlow]


def _tree_links(paths: Sequence[Tuple[int, ...]], entered: bool) -> Tuple[Link, ...]:
    """The union of `paths`' links, checked to be a tree: each node entered by one link
    (`entered`, an out-tree) or left by one (an in-tree). A path that loops fails the same way."""
    links = sorted({h for p in paths for h in zip(p, p[1:])})
    seen: Dict[int, Link] = {}
    for link in links:
        node = link[1] if entered else link[0]
        if seen.setdefault(node, link) != link:
            raise ValueError(f"paths {paths} {'enter' if entered else 'leave'} node {node} over "
                             f"both {seen[node]} and {link}: not a tree")
    return tuple(links)


def record_tree(r: dict) -> Tuple[TreeFlow, Address, Dict[int, Tuple[int, ...]]]:
    """A multicast send ("10-Sends", several branches) or an in-switch reduction ("11-Reduces",
    several legs) as (its tree, its piece address, {each branch's receiver or leg's contributor:
    its node path}). The address is what the parsers ask the qualifier with: (origin, chunk,
    epoch) of the send, or (owner, chunk, leg epoch) of the reduction, as reduce_flow_lines
    labels its legs."""
    if 'branches' in r:
        paths = {b['to']: (r['sender'], *b['via'], b['to']) for b in r['branches']}
        return (TreeFlow(_tree_links(list(paths.values()), entered=True)),
                (r['from'], r['chunk'], r['epoch']), paths)
    paths = {leg['from']: (leg['from'], *leg['via'], r['receiver']) for leg in r['legs']}
    return (TreeFlow(_tree_links(list(paths.values()), entered=False)),
            (r['from'], r['chunk'], r['legs'][0]['epoch']), paths)


@dataclass(frozen=True)
class Piece:
    """One "7-Flows" line: the finest thing the emission can address separately.

    `(origin, chunk, epoch)` is the identity, because that is what a downstream path-key lookup
    is keyed on -- `flow_path_keys[(step_idx, chunk_id, src, dst)]`, where chunk_id derives from
    (origin, chunk) and step_idx from epoch. Two pieces of one flow can therefore carry
    different keys, which is what lets a flow be partitioned among several subflows.

    `span` is the grid epochs the piece occupies; `rate` is the bandwidth it holds in each.
    """
    origin: int
    chunk: int
    epoch: int
    rate: float
    span: Tuple[int, ...]

    @property
    def address(self) -> Address:
        return (self.origin, self.chunk, self.epoch)


@dataclass(frozen=True)
class SubFlow:
    """A route plus one port per link. The unit that crosses wires, and the unit keyed on.

    `key` is the path key the emission uses in place of a path's bare switch tuple; a tree's
    emission reads `cables` instead. Both are pure functions of the route and its ports -- no
    epoch, no chunk -- so every piece riding this subflow lands on one connection with one FIFO.
    """
    flow: AnyFlow
    ports: Tuple[int, ...]                     # one per link of flow.hops()

    @property
    def key(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        return (self.flow.switches, self.ports)

    @property
    def cables(self) -> Dict[Link, int]:
        return dict(zip(self.flow.hops(), self.ports))

    def __str__(self) -> str:
        return f"{self.flow} ports {self.ports}"


@dataclass
class FlowLoad:
    """A flow (a path or a tree) and its pieces.

    A piece with no rate (a deliberately unpaced intra-cell hop) is kept but consumes no modeled
    capacity, exactly as it consumes none in `reconstruct._assert_rate_within_capacity`.
    """
    flow: AnyFlow
    pieces: Tuple[Piece, ...] = ()

    def load(self) -> Dict[int, float]:
        return _load(self.pieces)


def _load(pieces: Iterable[Piece]) -> Dict[int, float]:
    """Grid epoch -> total rate held by these pieces. The vector a placement is scored against."""
    out: Dict[int, float] = defaultdict(float)
    for p in pieces:
        for e in p.span:
            out[e] += p.rate
    return dict(out)


def _peak(pieces: Iterable[Piece], cap: float) -> float:
    return max((v / cap for v in _load(pieces).values()), default=0.0)


@dataclass(frozen=True)
class RepairedLink:
    """A link the greedy packing could not place, assigned by _repair_link instead."""
    split_flows: int          # flows on it whose pieces take more than one port
    extra_ports: int          # ports used beyond one per flow, summed over its flows
    proven: bool              # extra_ports is the fewest possible (False: not known to be)


@dataclass
class PortAssignment:
    """Which subflow each piece rides, plus the per-link diagnostics.

    `subflows[flow]` is normally one entry. More than one means the packing had to partition
    that flow -- the fallback, reported rather than silent, since each extra subflow is one more
    channel on that `(src, dst)` edge.
    """
    subflows: Dict[AnyFlow, Tuple[SubFlow, ...]] = field(default_factory=dict)
    # (link, depth) -> distinct (in-port, out-port) pairs realized there
    combos: Dict[Tuple[Link, int], int] = field(default_factory=dict)
    by_piece: Dict[Tuple[AnyFlow, Address], SubFlow] = field(default_factory=dict)
    # Links the greedy packing could not place, assigned by _repair_link instead.
    repaired_links: Dict[Link, RepairedLink] = field(default_factory=dict)

    @property
    def split_flows(self) -> List[AnyFlow]:
        return [f for f, subs in self.subflows.items() if len(subs) > 1]

    def only(self, flow: AnyFlow) -> SubFlow:
        """The flow's single subflow. Raises if it was partitioned -- use subflow_of."""
        subs = self.subflows[flow]
        if len(subs) > 1:
            raise KeyError(f"flow {flow} is partitioned into {len(subs)} subflows "
                           f"({[str(s) for s in subs]}); ask subflow_of(flow, piece address)")
        return subs[0]

    def subflow_of(self, flow: AnyFlow, origin: int, chunk: int, epoch: int) -> SubFlow:
        """The subflow a given piece rides. THE accessor the emission should use."""
        subs = self.subflows[flow]
        if len(subs) == 1:
            return subs[0]
        return self.by_piece[(flow, (origin, chunk, epoch))]


# ----------------------------------------------------------------------------------------------
# Reading a schedule
# ----------------------------------------------------------------------------------------------
_FLOW_RE = re.compile(
    r'Chunk (\d+) from (\d+) traveled over (\d+)->(\d+)'
    r'(?:\s+with volume\s+(?P<volume>[\d.]+))?'
    r'\s+in epoch (?P<epoch>\d+)'
    r'(?:\s+at rate\s+(?P<rate>[\d.eE+-]+))?'
    r'(?:\s+via switches\s+(?P<switches>[\d\s\->]+))?$'
)


@dataclass(frozen=True)
class Grid:
    """A schedule's packing grid: `step` fine epochs per grid epoch, plus the occupancy map.

    Or, with `bounds`, grid epoch i is the interval [bounds[i], bounds[i + 1]) between two
    consecutive send start / finish times (occupancy_grid's fallback for sends with no useful
    common divisor).

    Callable, so it can be handed straight to `flow_loads`. `epoch_of` is exposed separately for
    a consumer that has only a raw epoch and no rate to feed an occupancy call.
    """
    step: int
    spans: Dict[Tuple[int, float], int]
    chunk: float
    delta: float
    subdivision: int
    bounds: Optional[Tuple[int, ...]] = None

    def epoch_of(self, epoch: int) -> int:
        if self.bounds is not None:
            return bisect.bisect_right(self.bounds, epoch) - 1
        return epoch // self.step

    def duration(self, rate: float, epoch: int) -> int:
        return (self.spans.get((epoch, rate))
                or max(1, round(self.chunk / (self.subdivision * rate * self.delta))))

    def __call__(self, epoch: int, volume: float, rate: float) -> Tuple[int, ...]:
        if self.bounds is not None:
            return tuple(range(bisect.bisect_left(self.bounds, epoch),
                               bisect.bisect_left(self.bounds, epoch + self.duration(rate, epoch))))
        return tuple(range(epoch // self.step,
                           (epoch + self.duration(rate, epoch)) // self.step))


# occupancy_grid's fallback threshold: (send line, grid epoch) pairs the gcd grid would need.
MAX_GRID_SPAN_ENTRIES = 20_000_000


def occupancy_grid(schedule: dict, subdivision: int = 1) -> Grid:
    """Derive a schedule's packing grid, without being told it.

    A paced send occupies its link for `volume / rate` seconds, i.e. for
    `chunk_size / (M * rate * delta)` FINE epochs -- the same duration `parse_flows_lp` computes
    for its pacing gates. So the honest occupancy axis is the fine one, and on it a hierarchical
    schedule's network sends each span many epochs (1728 of them on the reference schedule).

    Packing per fine epoch would be correct and unaffordable. Instead take `g`, the gcd of every
    send's start AND duration: the coarsest grid on which every paced send both starts and ends
    on a boundary, so per-grid-epoch occupancy is EXACTLY per-fine-epoch occupancy, with nothing
    approximated. On the reference schedule g is 1728 and every send spans one grid epoch; on a
    flat schedule g is 1 and nothing changes.

    A schedule mixing levels with incommensurate pacing lands on g = 1 and pays the fine axis.
    When that would take more than MAX_GRID_SPAN_ENTRIES (send line, grid epoch) pairs -- OptCCL's
    steps on its own clock at rail256 K = 32: durations of 1860 and 28 fine epochs, g = 1, 6.5
    billion -- the grid is instead the intervals between the distinct send start and finish
    times. Occupancy changes only at those times, so it is just as exact, and a send spans as
    many intervals as start or finish inside it (one, for a step-synchronous schedule).
    """
    from math import gcd
    delta = schedule['1-Epoch_Duration']
    chunk = schedule.get('9-Chunk_Size', 1.0)
    g = 0
    spans: Dict[Tuple[int, float], int] = {}
    lines: List[Tuple[int, int]] = []
    for line in schedule['7-Flows']:
        m = _FLOW_RE.match(line)
        if m is None or m.group('rate') is None:
            continue
        rate = float(m.group('rate'))
        start = int(m.group('epoch'))
        dur = max(1, round(chunk / (subdivision * rate * delta)))
        spans[(start, rate)] = dur
        lines.append((start, dur))
        g = gcd(g, start, dur)
    g = max(1, g)
    if sum(dur // g for _, dur in lines) <= MAX_GRID_SPAN_ENTRIES:
        return Grid(g, spans, chunk, delta, subdivision)
    bounds = tuple(sorted({t for start, dur in lines for t in (start, start + dur)}))
    return Grid(g, spans, chunk, delta, subdivision, bounds)


def _multicast_records(schedule: dict) -> List[dict]:
    """The "10-Sends" records with more than one branch: each is ONE transmission that switches
    copy to every receiver (multicast_output_design.md). "7-Flows" lists it once per branch."""
    return [r for r in schedule.get('10-Sends', ()) if len(r['branches']) > 1]


def _merge_records(schedule: dict) -> List[dict]:
    """The "11-Reduces" records with more than one leg: an in-switch reduction, whose legs meet
    at reducing switches and leave them as ONE stream (reduction_design.md 8.3)."""
    return [r for r in schedule.get('11-Reduces', ()) if len(r['legs']) > 1]


def _line(chunk, origin, src, dst, epoch, rate, via) -> str:
    return (f"Chunk {chunk} from {origin} traveled over {src}->{dst} with volume 1 in epoch {epoch}"
            + (f" at rate {rate}" if rate else "")
            + (f" via switches {'->'.join(map(str, via))}" if via else ""))


def reduce_flow_lines(schedule: dict) -> List[str]:
    """"7-Flows" lines for a reduction schedule, which has none: one per leg of "11-Reduces",
    from the contributor to the receiver, labelled by the shard (owner, chunk) and the leg's
    epoch -- the (origin, chunk, epoch) address parse_reduces asks the qualifier with."""
    return [_line(r['chunk'], r['from'], leg['from'], r['receiver'], leg['epoch'], r['rate'],
                  leg['via'])
            for r in schedule.get('11-Reduces', ()) for leg in r['legs']]


def _tree_sends(schedule: dict) -> List[Tuple[TreeFlow, Address, Optional[float]]]:
    """(tree, piece address, rate) of every multicast send and in-switch reduction (record_tree).

    A multicast is one transmission: the sender's uplink, and every link its branches share,
    carries it once, not once per receiver -- the count the solve's own capacity check
    (flat_schedule.assert_link_capacity) and the emission (parse_sends) both use. Counted per
    "7-Flows" line instead, a rail-leaf copy to 31 hosts charges the GPU's uplink 31 times. An
    in-switch reduction is the mirror: its legs are separate streams up to the switch where they
    merge, and one stream after it, so again every link of the tree carries it once.
    """
    return [(*record_tree(r)[:2], r['rate'])
            for r in _multicast_records(schedule) + _merge_records(schedule)]


def _branch_keys(schedule: dict) -> frozenset:
    """The flow lines that are a branch of a multicast send or a leg of an in-switch reduction,
    as flow_loads reads them: neither is a load of its own, its tree is."""
    keys = {(r['chunk'], r['from'], r['sender'], b['to'], r['epoch'], tuple(b['via']))
            for r in _multicast_records(schedule) for b in r['branches']}
    keys |= {(r['chunk'], r['from'], leg['from'], r['receiver'], leg['epoch'], tuple(leg['via']))
             for r in _merge_records(schedule) for leg in r['legs']}
    return frozenset(keys)


def flow_loads(schedule: dict, grid: Optional[Grid] = None, trees: bool = True) -> List[FlowLoad]:
    """Every route the schedule sends over, with its pieces: a Flow per "7-Flows" path and, with
    `trees`, a TreeFlow per multicast send or in-switch reduction (_tree_sends), whose per-branch
    lines are then not flows of their own. Without `trees` every branch is a unicast flow.

    Piece identity is retained rather than summed away: it is what lets the fallback partition a
    flow among subflows at the granularity the emission can actually address.
    """
    occ = grid or (lambda e, v, r: (e,))
    acc: Dict[AnyFlow, Dict[Address, Piece]] = defaultdict(dict)

    def add(flow, addr, rate, volume=1.0):
        rate = float(rate or 0.0)
        span = tuple(occ(addr[2], volume, rate)) if rate else ()
        prev = acc[flow].get(addr)
        # Same bytes on the same route in the same epoch, listed twice: sum rather than pick, so
        # the capacity check still sees the whole of it.
        acc[flow][addr] = (Piece(*addr, rate, span) if prev is None
                           else Piece(*addr, prev.rate + rate, span or prev.span))

    skip = _branch_keys(schedule) if trees else frozenset()
    for line in schedule['7-Flows']:
        m = _FLOW_RE.match(line)
        if m is None:
            raise ValueError(f"unparsable flow line: {line!r}")
        chunk, origin = int(m.group(1)), int(m.group(2))
        src, dst = int(m.group(3)), int(m.group(4))
        sw = m.group('switches')
        flow = Flow(src, tuple(int(x) for x in sw.split('->')) if sw else (), dst)
        epoch = int(m.group('epoch'))
        if (chunk, origin, src, dst, epoch, flow.switches) not in skip:
            add(flow, (origin, chunk, epoch), m.group('rate'), float(m.group('volume') or 1.0))
    for tree, addr, rate in _tree_sends(schedule) if trees else ():
        add(tree, addr, rate)
    return [FlowLoad(f, tuple(sorted(acc[f].values(), key=lambda p: p.address)))
            for f in sorted(acc, key=str)]


# ----------------------------------------------------------------------------------------------
# The sweep
# ----------------------------------------------------------------------------------------------
def assign_ports(loads: Sequence[FlowLoad],
                 port_count: Callable[[int, int], int],
                 port_capacity: Callable[[int, int], float],
                 tol: float = 1e-6) -> PortAssignment:
    """Assign every piece a port on every link of its flow (path or tree): spread the flows over
    the ports if that keeps every one of them whole, else pack them (the module docstring's two
    rules).

    The choice is per schedule, not per link: a port a later hop needs whole may have been broken
    up by spreading at an earlier one, so falling back has to redo the earlier hops too.
    """
    for fl in loads:
        p = fl.flow.path() if isinstance(fl.flow, Flow) else ()
        if len(set(p)) != len(p):
            raise AssertionError(
                f"flow {fl.flow} repeats a node in its path; hop index is then not strictly "
                f"increasing along the flow and the hop sweep is not well-founded")
    try:
        return _sweep(loads, port_count, port_capacity, tol, _spread_link)
    except _NotWhole:
        return _sweep(loads, port_count, port_capacity, tol, _pack_link)


def _depths(edges: Sequence[Edge]) -> Dict[Link, int]:
    """Each link's depth in its route: 0 with nothing into it, else one more than the deepest
    link into its tail. A path's hop k has depth k."""
    into, depth = dict(edges), {}

    def of(link):
        if link not in depth:
            depth[link] = 1 + max((of(p) for p in into[link]), default=-1)
        return depth[link]
    return {link: of(link) for link, _ in edges}


def _sweep(loads: Sequence[FlowLoad], port_count: Callable[[int, int], int],
           port_capacity: Callable[[int, int], float], tol: float,
           solve_link: Callable) -> PortAssignment:
    """One pass over the schedule under one rule, sweeping by DEPTH (a path's hop index).

    Depth d is decided for every flow before depth d+1 is touched for any flow, so a piece's
    in-port is always already known when its out-port is chosen. That ordering is well-founded by
    construction -- see the module docstring.

    Within a depth each out-link is solved independently against the residual left by earlier
    depths, which is what makes a link used at several depths pack incrementally rather than
    jointly. When packing cannot place a link, the link is assigned again over EVERY depth at
    once (_repair_link) and skipped at its later depths. Its in-ports then come from the final
    choices, so its combo counts are recomputed at the end.
    """
    # (flow, link) -> piece address -> port. Working state; subflows are built from it below.
    chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]] = defaultdict(dict)
    used: Dict[Link, Dict[int, Dict[int, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(float)))
    combos: Dict[Tuple[Link, int], int] = {}
    # depth -> link -> [(flow, its links into the tail)]
    layers = defaultdict(lambda: defaultdict(list))
    on_link: Dict[Link, List[FlowLoad]] = defaultdict(list)      # every depth
    for fl in loads:
        edges = fl.flow.edges()
        depth = _depths(edges)
        for link, into in edges:
            layers[depth[link]][link].append((fl, into))
            on_link[link].append(fl)
    repaired: Dict[Link, RepairedLink] = {}

    for d in sorted(layers):
        for link in sorted(layers[d]):
            if link in repaired:
                continue
            at = layers[d][link]
            into = {fl.flow: links for fl, links in at}
            nports = port_count(*link)
            try:
                (_single_port if nports == 1 else solve_link)(
                    link, d, [fl for fl, _ in at],
                    lambda fl, piece: _in_port(link, into[fl.flow], fl, piece, chosen),
                    chosen, used[link], combos, nports, port_capacity(*link), tol)
            except _Unplaced:
                repaired[link] = _repair_link(link, on_link[link], chosen, used[link], nports,
                                              port_capacity(*link), tol)

    for d in sorted(layers):
        for link in sorted(layers[d]):
            if link in repaired:
                combos[(link, d)] = len({
                    (_in_port(link, into, fl, p, chosen), chosen[(fl.flow, link)][p.address])
                    for fl, into in layers[d][link] for p in fl.pieces})
    result = _build(loads, chosen, combos)
    result.repaired_links = repaired
    return result


def _in_port(link: Link, into: Tuple[Link, ...], fl: FlowLoad, piece: Piece,
             chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]]) -> InPort:
    """The port this piece arrived on at the tail of `link`: its own flow's decision on the link
    into it (the lowest, where an in-switch reduction merges several).

    With no link into it the data comes out of the sender's memory, so the label is the origin
    itself. That is also why a relay creates no cross-flow dependency: the relayed copy is a new
    flow whose first hop starts here.
    """
    if not into:
        return (('origin', link[0]), 0)
    return min((p, chosen[(fl.flow, p)][piece.address]) for p in into)


def _fit(load: Dict[int, float], on_port: Dict[int, float], cap: float,
         tol: float) -> Optional[float]:
    """Resulting max relative load on a port if `load` joins it, or None if it does not fit.

    Max over epochs, not sum: epochs are independent capacity pools and a port is bound by its
    worst one. Evaluated per candidate port because the binding epoch differs per port as packing
    proceeds.
    """
    worst = 0.0
    for e, r in load.items():
        v = on_port[e] + r
        if v > cap + tol:
            return None
        worst = max(worst, v / cap)
    return worst


def _single_port(link: Link, depth: int, flows: Sequence[FlowLoad], inport: InPortOf,
                 chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]],
                 used: Dict[int, Dict[int, float]], combos: Dict[Tuple[Link, int], int],
                 nports: int, cap: float, tol: float) -> None:
    """Nothing to choose: every piece gets port 0, recorded like any other choice, and the link
    gets a combo count, which keeps the sweep uniform."""
    inports = set()
    for fl in flows:
        for p in fl.pieces:
            inports.add(inport(fl, p))
            chosen[(fl.flow, link)][p.address] = 0
            for e in p.span:
                used[0][e] += p.rate
    combos[(link, depth)] = len(inports)


class _NotWhole(Exception):
    """Spreading found a flow that fits no port whole."""


def _spread_link(link: Link, depth: int, flows: Sequence[FlowLoad], inport: InPortOf,
                 chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]],
                 used: Dict[int, Dict[int, float]], combos: Dict[Tuple[Link, int], int],
                 nports: int, cap: float, tol: float) -> None:
    """Heavy-first, each flow whole on the port it leaves least loaded.

    "Least loaded" is the port's worst epoch among those the flow is active in, then the port's
    total over the schedule (which separates flows that are never active together: they would not
    collide on time, but do once sends drift), then the in-port's own index, then the lowest.
    Flow by flow rather than in-port bucket by bucket: a bucket is everything that arrived on one
    port, and moving it as a unit leaves the load as lumpy as it came in.
    """
    total = [sum(used[q].values()) for q in range(nports)]
    loads = [(fl, fl.load()) for fl in flows]
    loads.sort(key=lambda x: (-max(x[1].values(), default=0.0), -sum(x[1].values()),
                              str(x[0].flow)))
    realized = set()
    for fl, load in loads:
        # One in-port per flow: under this rule every earlier hop kept it whole.
        came = inport(fl, fl.pieces[0])
        prefer = came[1] % nports
        # Rounded, so summation order cannot decide between ports that are equally loaded.
        cand = [(round(f, 9), round(total[q] / cap, 6), q != prefer, q) for q in range(nports)
                for f in (_fit(load, used[q], cap, tol),) if f is not None]
        if not cand:
            raise _NotWhole(f"flow {fl.flow} fits no port of {link[0]}->{link[1]} whole")
        q = min(cand)[-1]
        for p in fl.pieces:
            chosen[(fl.flow, link)][p.address] = q
        for e, r in load.items():
            used[q][e] += r
        total[q] += sum(load.values())
        realized.add((came, q))
    combos[(link, depth)] = len(realized)


def _pack_link(link: Link, depth: int, flows: Sequence[FlowLoad], inport: InPortOf,
               chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]],
               used: Dict[int, Dict[int, float]], combos: Dict[Tuple[Link, int], int],
               nports: int, cap: float, tol: float) -> None:
    """One local problem, solved in three tiers of the SAME rule: heavy-first, best-fit.

        tier 1  the whole in-port bucket on one port      -- one combo, no flow partitioned
        tier 2  each flow in the bucket, whole            -- still one subflow per flow
        tier 3  individual pieces                         -- the flow gains subflows

    Descending only on failure is what keeps subflow counts at one wherever that is possible.
    The tiers are the same placement rule at different grain, which is why a partition across
    epochs and a partition within one are the same mechanism rather than two.
    """
    items = [(fl, p) for fl in flows for p in fl.pieces]
    came = {(fl.flow, p.address): inport(fl, p) for fl, p in items}

    def best(pieces: Sequence[Piece], prefer: int) -> Optional[int]:
        """Best-fit: the FULLEST port that still fits.

        Compaction, not balance. It preserves whole ports for later hops and reduces the number
        of active in-ports downstream; spreading would fragment both. Ties go to `prefer` (the
        in-port's own index, the only place affinity survives) and then to the lowest index, so
        the result is deterministic across runs.
        """
        load = _load(pieces)
        cand = [(q, f) for q in range(nports)
                for f in (_fit(load, used[q], cap, tol),) if f is not None]
        if not cand:
            return None
        return min(cand, key=lambda qf: (-qf[1], 0 if qf[0] == prefer else 1, qf[0]))[0]

    def commit(flow: Flow, pieces: Sequence[Piece], q: int) -> None:
        for p in pieces:
            chosen[(flow, link)][p.address] = q
            for e in p.span:
                used[q][e] += p.rate

    buckets: Dict[InPort, List[Tuple[FlowLoad, Piece]]] = defaultdict(list)
    for fl, p in items:
        buckets[came[(fl.flow, p.address)]].append((fl, p))

    # Heavy-first by PEAK relative load, not total: a port is bound by its worst epoch, and the
    # two orders genuinely differ (see the design note's measured inversion). Sorting is free --
    # every bucket is in hand at once, so there is no arrival order to be online against.
    order = sorted(buckets, key=lambda b: (-_peak([p for _, p in buckets[b]], cap), str(b)))
    realized = 0
    for b in order:
        members = buckets[b]
        prefer = b[1] % nports
        q = best([p for _, p in members], prefer)
        if q is not None:                                             # tier 1
            for fl, p in members:
                commit(fl.flow, [p], q)
            realized += 1
            continue

        by_flow: Dict[AnyFlow, List[Piece]] = defaultdict(list)
        for fl, p in members:
            by_flow[fl.flow].append(p)
        touched = set()
        for flow in sorted(by_flow, key=lambda f: (-_peak(by_flow[f], cap), str(f))):
            pieces = by_flow[flow]
            q = best(pieces, prefer)
            if q is not None:                                         # tier 2
                commit(flow, pieces, q)
                touched.add(q)
                continue
            for p in sorted(pieces, key=lambda p: (-p.rate, p.address)):
                q = best([p], prefer)                                 # tier 3
                if q is None:
                    raise _Unplaced(f"chunk {p.chunk} from {p.origin} on {flow}")
                commit(flow, [p], q)
                touched.add(q)
        realized += len(touched)
    combos[(link, depth)] = realized


# Limits on the two uses of _solve_ports, in Gurobi work units (about a second each, and
# deterministic, so a run gives the same answer on every machine); seconds under HiGHS. Two ports at
# a time takes well under 1. All ports at once can fail to find any assignment in 30 when hundreds
# of pieces share 8 ports, so it runs only where start order cannot place every piece.
PORT_PAIR_WORK_LIMIT = 1.0
WHOLE_LINK_WORK_LIMIT = 30.0


class _Unplaced(Exception):
    """Packing found a piece that fits no port in the residual it left: the link goes to
    _repair_link."""


def _repair_link(link: Link, flows: Sequence[FlowLoad],
                 chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]],
                 used: Dict[int, Dict[int, float]], nports: int, cap: float,
                 tol: float) -> RepairedLink:
    """Every piece on `link`, at every depth, on a port, splitting few flows across ports.

    The greedy packing can strand a piece that a different placement would fit. This replaces its
    choices on this link, and only here: a port's bandwidth binds on its own link, so the other
    links stay valid (they read a choice made here only as an in-port, for tie-breaks).

        1. place the pieces in order of start (_start_order);
        2. only if that strands one: solve all ports at once. With unequal rates this can still
           find a place for every piece; with equal ones there is none to find;
        3. rejoin split flows, two ports at a time (_rejoin_flows), unless the assignment is
           already known to use the fewest ports.

    Pieces without a rate take no bandwidth and follow their flow's port.

    Raises AssertionError, naming the cause, when nothing fits: a piece larger than a port, a link
    the schedule overloads, or no way to keep every piece on one port for its whole span.
    """
    flows = sorted({fl.flow: fl for fl in flows}.values(), key=lambda fl: str(fl.flow))
    paced = [(f, p) for f, fl in enumerate(flows) for p in fl.pieces if p.rate and p.span]
    where = f"link {link[0]}->{link[1]} ({nports} ports of {cap:g})"
    for f, p in paced:
        if p.rate > cap + tol:
            raise AssertionError(
                f"chunk {p.chunk} from {p.origin} on {flows[f].flow}, {where}: the piece alone "
                f"carries {p.rate:g} > one port's {cap:g}. A piece is the smallest thing the "
                f"emission can address separately, so there is nothing left to divide -- this "
                f"topology cannot carry this schedule.")
    total = _load([p for _f, p in paced])
    over = [e for e, v in sorted(total.items()) if v > nports * cap + tol]
    if over:
        busy = sorted({str(flows[f].flow) for f, p in paced if over[0] in p.span})
        raise AssertionError(
            f"{where} carries {total[over[0]]:g} in epoch {over[0]}, more than its ports' "
            f"{nports * cap:g} together: the schedule overloads the link itself ({len(over)} "
            f"epochs), which no port assignment can fix. Active then: {'; '.join(busy[:6])}"
            f"{' ...' if len(busy) > 6 else ''}.")

    port, proven = _start_order(paced, nports, cap, tol), False
    if port is None:
        port, why = _solve_ports(paced, nports, cap, tol, WHOLE_LINK_WORK_LIMIT)
        if port is None:
            raise AssertionError(
                f"{where}: the pieces fit the link in every epoch, but no assignment of whole "
                f"pieces to ports was found -- a piece holds one port for its whole span ({why}; "
                f"placing them in start order fails too).")
        proven = not why
    if not proven:
        port = _rejoin_flows(paced, port, nports, cap, tol)

    for q in range(nports):
        used[q].clear()
    for fl in flows:
        chosen[(fl.flow, link)] = {}
    on: Dict[int, List[int]] = defaultdict(list)
    for (f, p), q in zip(paced, port):
        chosen[(flows[f].flow, link)][p.address] = q
        on[f].append(q)
        for e in p.span:
            used[q][e] += p.rate
    for f, fl in enumerate(flows):
        # The port most of the flow's paced pieces took (lowest on a tie), port 0 if none.
        home = max(sorted(set(on[f])), key=on[f].count) if on[f] else 0
        for p in fl.pieces:
            chosen[(fl.flow, link)].setdefault(p.address, home)
    extra = _extra_ports(paced, port)
    return RepairedLink(sum(len(set(v)) > 1 for v in on.values()), extra, proven or not extra)


def _extra_ports(paced: Sequence[Tuple[int, Piece]], port: Sequence[int]) -> int:
    """Ports used beyond one per flow, summed over the flows: 0 when every flow is whole."""
    return len({(f, q) for (f, _p), q in zip(paced, port)}) - len({f for f, _p in paced})


def _start_order(paced: Sequence[Tuple[int, Piece]], nports: int, cap: float,
                 tol: float) -> Optional[List[int]]:
    """Each piece's port, placing pieces in order of their first epoch on a port with room for it,
    the port its flow's first piece took when that one has; None if some piece fits no port.

    Everything placed before a piece started no later, so a port's load over the piece's span
    never rises above its load at the piece's start: room there is room for the whole span. When
    every piece holds the same rate, cap / k, the ports are k * nports interchangeable lanes and
    this is interval partitioning, which never fails while the link carries the total.

    Otherwise the EMPTIEST port with room: a flow stays whole only if its first port has room again
    when its next piece starts, and filling ports one after another leaves them full more often (on
    the hetero Case 1 N2t leaf-spine links, for 47-71% of later pieces against 18-51%)."""
    used = [defaultdict(float) for _ in range(nports)]
    home: Dict[int, int] = {}
    port: List[int] = [0] * len(paced)
    order = sorted(range(len(paced)), key=lambda i: (paced[i][1].span[0], -paced[i][1].rate, i))
    for i in order:
        f, p = paced[i]
        room = [q for q in range(nports) if all(used[q][e] + p.rate <= cap + tol for e in p.span)]
        if not room:
            return None
        q = home[f] if home.get(f) in room else min(room, key=lambda q: (used[q][p.span[0]], q))
        home.setdefault(f, q)
        port[i] = q
        for e in p.span:
            used[q][e] += p.rate
    return port


def _rejoin_flows(paced: Sequence[Tuple[int, Piece]], port: Sequence[int], nports: int, cap: float,
                  tol: float) -> List[int]:
    """`port` with fewer flows split, re-solving the pieces of two ports at a time.

    Start order places each piece once, without seeing the later ones, so it splits flows it need
    not. Two ports are a small problem (one choice of two per piece) that is solved exactly, and the
    other ports are not touched, so every step leaves a valid assignment. Pairs with the most flows
    on both ports go first; a pair is tried again only after one of its ports changes, and a change
    is kept only if it saves a port, so this ends.

    The result is the best two ports at a time can reach, not always the fewest splits possible:
    some need three ports to change together.
    """
    port = list(port)
    settled = set()                 # pairs tried since either of their ports last changed
    while True:
        on: Dict[int, set] = defaultdict(set)
        for (f, _p), q in zip(paced, port):
            on[f].add(q)
        shared: Dict[Tuple[int, int], int] = defaultdict(int)       # flows with pieces on both
        for ports in on.values():
            for pair in combinations(sorted(ports), 2):
                shared[pair] += 1
        todo = [pair for pair in shared if pair not in settled]
        if not todo:
            return port
        pair = min(todo, key=lambda pr: (-shared[pr], pr))
        mine = [i for i, q in enumerate(port) if q in pair]
        there = [paced[i] for i in mine]
        two, _why = _solve_ports(there, 2, cap, tol, PORT_PAIR_WORK_LIMIT)
        before = _extra_ports(there, [port[i] for i in mine])
        if two is not None and _extra_ports(there, two) < before:
            for i, side in zip(mine, two):
                port[i] = pair[side]
            settled = {pr for pr in settled if not set(pr) & set(pair)}
        settled.add(pair)


def _solve_ports(paced: Sequence[Tuple[int, Piece]], nports: int, cap: float, tol: float,
                 limit: float) -> Tuple[Optional[List[int]], str]:
    """The assignment of pieces to ports that uses the fewest, by a small MIP: (each piece's port,
    ""), or (ports, why) if the search stopped at `limit` before proving it, or (None, why) if it
    has none. With x[i, q] = piece i on port q and y[f, q] = flow f uses port q:

        min sum y   s.t.  sum_q x[i, q] = 1,   x[i, q] <= y[f(i), q],
                          sum_{i live in e} rate_i x[i, q] <= cap   for every port q and epoch e

    A row is needed only in an epoch whose total load exceeds one port: below that every
    assignment fits it. A span is an interval, so load rises only where a piece starts, and only
    those epochs are checked; a span with gaps is checked in each of its epochs.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from teccl.small_mip import solve_mip

    total = _load([p for _f, p in paced])
    checks = set()
    for _f, p in paced:
        contiguous = p.span[-1] - p.span[0] + 1 == len(p.span)
        checks.update(e for e in ((p.span[0],) if contiguous else p.span) if total[e] > cap + tol)
    live: Dict[int, List[int]] = defaultdict(list)
    for i, (_f, p) in enumerate(paced):
        for e in checks.intersection(p.span):
            live[e].append(i)

    index = {f: k for k, f in enumerate(sorted({f for f, _p in paced}))}
    nx = len(paced) * nports                                    # x first, then y
    nvar = nx + len(index) * nports
    rows: List[Tuple[Dict[int, float], float, float]] = []
    for i in range(len(paced)):
        rows.append(({i * nports + q: 1.0 for q in range(nports)}, 1.0, 1.0))
    for i, (f, _p) in enumerate(paced):
        for q in range(nports):
            rows.append(({i * nports + q: 1.0, nx + index[f] * nports + q: -1.0}, -np.inf, 0.0))
    for e in sorted(live):
        for q in range(nports):
            rows.append(({i * nports + q: paced[i][1].rate for i in live[e]}, -np.inf, cap + tol))
    entries = [(r, j, a) for r, (coeffs, _lo, _hi) in enumerate(rows) for j, a in coeffs.items()]
    at_row, at_col, value = zip(*entries)
    A = coo_matrix((value, (at_row, at_col)), shape=(len(rows), nvar)).tocsr()
    cost = np.zeros(nvar)
    cost[nx:] = 1.0
    x, why = solve_mip(cost, A, np.array([lo for _c, lo, _hi in rows]),
                       np.array([hi for _c, _lo, hi in rows]), np.ones(nvar, dtype=bool),
                       np.ones(nvar), name="port_split", limit=limit)
    if x is None:
        return None, why
    return [int(np.argmax(x[i * nports:(i + 1) * nports])) for i in range(len(paced))], why


def _build(loads: Sequence[FlowLoad],
           chosen: Dict[Tuple[AnyFlow, Link], Dict[Address, int]],
           combos: Dict[Tuple[Link, int], int]) -> PortAssignment:
    """Turn the per-hop port choices into subflows.

    A subflow is one distinct port tuple over the flow's hops. Pieces agreeing on every hop ride
    the same one; the usual outcome is a single tuple and therefore a single subflow.
    """
    result = PortAssignment(combos=dict(combos))
    for fl in loads:
        hops = fl.flow.hops()
        groups: Dict[Tuple[int, ...], List[Piece]] = defaultdict(list)
        for p in fl.pieces:
            groups[tuple(chosen[(fl.flow, h)][p.address] for h in hops)].append(p)
        if not groups:                       # a flow with no pieces at all cannot arise
            continue
        subs = tuple(SubFlow(fl.flow, ports) for ports in sorted(groups))
        result.subflows[fl.flow] = subs
        if len(subs) > 1:
            for sub in subs:
                for p in groups[sub.ports]:
                    result.by_piece[(fl.flow, p.address)] = sub
    return result


# ----------------------------------------------------------------------------------------------
# The emitted key
# ----------------------------------------------------------------------------------------------
def unqualify_path_key(path_key) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]:
    """Split an emitted path key into (switches, ports), with ports None if it carries none.

    The one place that knows the qualified key's shape, so consumers needing the raw switch
    sequence (`build_switch_routes`) do not each re-implement the discrimination. An unqualified
    key is a tuple of ints; a `SubFlow.key` is a 2-tuple of tuples.
    """
    if (isinstance(path_key, tuple) and len(path_key) == 2
            and isinstance(path_key[0], tuple) and isinstance(path_key[1], tuple)):
        return path_key
    return path_key, None


class PortQualifier:
    """What the parsers ask the split: the ports of one send's route.

    Called, it gives a unicast send's path key: its subflow's key. `tree` gives the cables of a
    multicast's or an in-switch reduction's paths. The piece address only selects WHICH subflow,
    and is never part of the key: a flow the packing kept whole keeps one key for every piece, so
    its `(channel, peer)` connection stays single. A route that touches no multi-port link is
    left as it was (key unchanged, tree None), so a topology declaring no ports emits
    byte-identical output.
    """

    def __init__(self, assignment: PortAssignment, port_count: Callable[[int, int], int]):
        self.assignment, self.port_count = assignment, port_count

    def __call__(self, src: int, dst: int, path_key, origin: int, chunk: int, epoch: int):
        flow = Flow(src, tuple(path_key or ()), dst)
        return self._subflow(flow, origin, chunk, epoch).key if self._split(flow) else path_key

    def tree(self, record: dict) -> Optional[Dict[int, Tuple[int, ...]]]:
        """{each branch's receiver or leg's contributor: the cable of each hop of its path} for
        a multicast or in-switch reduction record (record_tree), whose branches sharing a link
        share its cable; None if the tree touches no multi-port link."""
        flow, address, paths = record_tree(record)
        if not self._split(flow):
            return None
        cables = self._subflow(flow, *address).cables
        return {gpu: tuple(cables[h] for h in zip(nodes, nodes[1:]))
                for gpu, nodes in paths.items()}

    def _split(self, flow: AnyFlow) -> bool:
        return any(self.port_count(*h) > 1 for h in flow.hops())

    def _subflow(self, flow: AnyFlow, origin: int, chunk: int, epoch: int) -> SubFlow:
        try:
            return self.assignment.subflow_of(flow, origin, chunk, epoch)
        except KeyError:
            raise AssertionError(
                f"chunk {chunk} from {origin} in epoch {epoch} on route {flow} appears in the "
                f"schedule section this parser reads but not in the routes the port split was "
                f"computed from; the two disagree about what exists") from None


# ----------------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------------
# Relative slack when checking a summed rate against a port's bandwidth. Looser than
# `reconstruct.RATE_REL_TOL` (1e-6) on purpose: that one checks in-memory floats, this one checks
# rates that have been through `flat_schedule._segment`'s "{rate:g}" serialization and are
# therefore only 6 significant digits. A link the solver saturated exactly reads as 24.999984
# rather than 25.0 on the reference schedule, and could as easily have rounded the other way.
RATE_REL_TOL = 1e-5


def assert_port_capacity(loads: Sequence[FlowLoad], assignment: PortAssignment,
                         port_count: Callable[[int, int], int],
                         port_capacity: Callable[[int, int], float],
                         rel_tol: float = RATE_REL_TOL) -> None:
    """Per PORT per epoch, the assigned rates must fit one port's bandwidth.

    The port-granular sibling of `flat_schedule.assert_link_capacity`, and the whole point of
    the pass: passing this is what certifies the split preserved the makespan, because every
    send still starts and finishes exactly where the solve put it. A tree's piece is charged once
    per link of the tree, on the port that link was given.
    """
    load: Dict[Tuple[Link, int, int], float] = defaultdict(float)
    for fl in loads:
        hops = fl.flow.hops()
        for p in fl.pieces:
            ports = assignment.subflow_of(fl.flow, *p.address).ports
            for hop, q in zip(hops, ports):
                for e in p.span:
                    load[(hop, q, e)] += p.rate
    over = []
    for (link, q, e), r in sorted(load.items()):
        cap = port_capacity(*link)
        if r > cap * (1.0 + rel_tol):
            over.append((f"{link[0]}->{link[1]}", q, e, round(r, 6), round(cap, 6)))
    if over:
        raise AssertionError(
            f"{len(over)} (port, epoch) pairs exceed one port's bandwidth "
            f"[(link, port, epoch, rate, cap)]: {over[:6]}")


def port_loads(loads: Sequence[FlowLoad], assignment: PortAssignment,
               link: Link) -> Dict[int, Dict[int, float]]:
    """port -> epoch -> assigned rate on one link. For reporting and tests."""
    out: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for fl in loads:
        hops = fl.flow.hops()
        if link not in hops:
            continue
        i = hops.index(link)
        for p in fl.pieces:
            q = assignment.subflow_of(fl.flow, *p.address).ports[i]
            for e in p.span:
                out[q][e] += p.rate
    return {q: dict(v) for q, v in out.items()}
