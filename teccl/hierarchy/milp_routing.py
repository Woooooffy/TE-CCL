"""
A hierarchy level solved by the chunk-level MILP (MILPFormulation): its coarse demand, how its
solution is read back, and the integral identity resolution that lowers it.

The MILP is the LP's peer at a level, not a separate pipeline: its output is the same
IdentityResolution, built with the same helpers. What differs, and lives here:

  * DEMAND. The MILP's chunks are binary (`total_demand_sat` is a {0,1} var pinned to the demand),
    so it cannot take the LP's weighted single slot -- a demand of 4 is structurally infeasible.
    `coarsify_demand_preserving` builds a COUNT tensor instead: one column per BUNDLE of `b` fine
    identities, b chosen by the level's `milp_chunking` policy.

  * READ-BACK. The MILP copies at a cell (a node may send what it holds to several neighbours)
    and, with switch copy, at a switch. Each column's solution is therefore a forest of SENDS
    (teccl/sends.py), which the extraction outputs directly (`MILPFormulation.sends`,
    `level_sends`): one Send per transmission out of a cell, a switch copy being one send with
    several branches. Co-located forwarding is `send >= ready` and a relayed one
    `send >= ready + 1`, exactly as for the LP.

  * IDENTITY. The MILP keeps chunk identity only up to interchangeable columns. Two columns of one
    cell with the same destination-cell set look identical to the coarse level, which collapsed the
    cell's GPUs into one node: it cannot see that putting gpu1's data on gpu0's uplink and gpu0's on
    gpu1's costs two staging relays the uncrossed labelling does not. So step A is still an
    assignment (`_solve_integral_assignment`) -- but of WHOLE identities to WHOLE columns, which is
    a transportation problem and integral, so this level never refines (Q == 1) and never snaps.
    The placement is then one causal walk over each column's sends (`_place_column`); it shares the
    LP's placement helpers (`_leg_gateways`, `_pick_ingress`, `_commit_egress`, ...) and the step-B
    tail (`finish_resolution`), but not its route machinery, because a send is placed exactly once.

See teccl/hierarchy/milp_design.md.
"""
import logging
from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import gcd
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from teccl.hierarchy.abstract import HierarchyMapping, classify_identities
from teccl.hierarchy.reconstruct import (
    Identity, IdentityResolution, IntraCellDemand, _CoarsePiece, _TierWeights, _commit_egress,
    _egress_epoch_capacity, _ingress_epoch_capacity, _leg_gateways, _leg_ingress_candidates,
    _num_fine_chunks, _pick_ingress, finish_resolution, identity_sets, snap_tolerance)
from teccl.hierarchy.scale import ChunkScale
from teccl.sends import Branch, Send, delivery_index
from teccl.topologies.topology import Topology

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------
# M1: the count tensor
# ------------------------------------------------------------------------------------------------
@dataclass
class MilpGroup:
    """The identities of one cell that share a destination-cell set, and the MILP columns that
    carry them. Columns of one group are interchangeable to the MILP; which identity rides which
    column's sends is decided after the solve, by `lower_integral`."""
    cell: int
    dest_cells: Tuple[int, ...]
    identities: List[Identity]
    holders: Dict[Identity, int]          # identity -> node holding it, in this level's indices
    columns: List[int] = field(default_factory=list)
    # The identity count of each column, as a multiset: b for every column but, under ceil
    # rounding, one remainder. WHICH column holds the remainder is decided after the solve
    # (`column_fills`), as the MILP treats a group's columns alike.
    fills: List[int] = field(default_factory=list)


@dataclass
class PreservingDemand:
    """A MILP level's demand: the {0,1} count tensor the formulation solves, plus what each
    column stands for. `b` is the bundle size -- identities per column -- and the factor the level
    is rescaled by (abstract.rescale_level). Under ceil a group's last column holds fewer than b
    (MilpGroup.fills); the formulation still reserves b for it, and `padding` sums the shortfall."""
    tensor: List[List[List[int]]]
    groups: List[MilpGroup]
    b: int
    policy: Union[str, int, Dict]
    rounding: str = "exact"

    def total_identity_crossings(self) -> int:
        return sum(len(g.identities) * len(g.dest_cells) for g in self.groups)

    @property
    def padding(self) -> int:
        """Empty identity slots over every column: sum of b - fill."""
        return sum(self.b - f for g in self.groups for f in g.fills)


def coarsify_demand_preserving(fine_demand, mapping: HierarchyMapping,
                               policy: Union[str, int, Dict] = "holder",
                               relabel=None, rounding: str = "exact") -> PreservingDemand:
    """The MILP's coarse demand: identities bundled `b` to a column, `b` set by `policy`.

    Every policy is one mechanism, `(class key, b)`:

        "fine"    b = 1
        "holder"  key (holder node, dest-cell set); b = the class size, their gcd if they differ
        "cell"    key (holder cell, dest-cell set); b likewise
        int       key (holder node, dest-cell set); b as given, which must divide every class --
                  or, between "holder" and "cell", every (cell, dest-cell set) class instead
        {"gcd_multiple": k, "key": K}   b = k x the gcd of the K classes (K "holder" by default),
                  which must divide them as an int b must

    `rounding` "ceil" lifts the must-divide rule: a group of m identities gets ceil(m / b) columns,
    b identities each but one holding the remainder (MilpGroup.fills).

    The key only decides `b`. Columns are counted per (cell, dest-cell set) GROUP, because that is
    all the coarse level can tell apart; bundle composition is left to the resolution, whose egress
    tier already prefers single-holder sets. Anchored to the LP's coarse demand, which is the same
    fold over `classify_identities`:  sum over groups |identities| * |dests| == sum coarsify_demand.
    """
    from teccl.hierarchy.abstract import coarsify_demand

    multiple = policy.get("gcd_multiple") if isinstance(policy, dict) else None
    if multiple is not None:
        if not (isinstance(multiple, int) and multiple > 0) or \
                policy.get("key", "holder") not in ("holder", "cell"):
            raise ValueError(f"unknown milp_chunking policy {policy!r}")
    elif policy not in ("fine", "holder", "cell") and not (isinstance(policy, int)
                                                          and policy > 0):
        raise ValueError(f"unknown milp_chunking policy {policy!r}")
    if rounding not in ("exact", "ceil"):
        raise ValueError(f"rounding must be 'exact' or 'ceil', got {rounding!r}")
    cell_key = policy == "cell" or (multiple is not None and policy.get("key") == "cell")

    groups: Dict[Tuple[int, Tuple[int, ...]], MilpGroup] = {}
    class_sizes: Dict[Tuple, int] = defaultdict(int)
    for identity, holder, cs, wanters in classify_identities(fine_demand, mapping, relabel=relabel):
        dests = tuple(sorted(cv for cv in wanters if cv != cs))
        if not dests:
            continue                                  # intra-cell only: never crosses this level
        g = groups.setdefault((cs, dests), MilpGroup(cell=cs, dest_cells=dests, identities=[],
                                                     holders={}))
        g.identities.append(identity)
        g.holders[identity] = holder
        class_sizes[(cs, dests) if cell_key else (holder, dests)] += 1

    sizes = sorted(set(class_sizes.values()))
    if policy == "fine":
        b = 1
    elif multiple is not None or isinstance(policy, int):
        if multiple is not None:
            b = 0
            for n in sizes:
                b = gcd(b, n)
            b = multiple * (b or 1)
        else:
            b = policy
        bad = {k: n for k, n in class_sizes.items() if n % b}
        if bad and rounding == "exact":
            # Past a holder's class, b can still divide every CELL class -- the range between
            # "holder" and "cell". Bundles then span holders, exactly as under "cell", which the
            # resolution already handles: columns are per group either way, only b changes.
            cell_bad = {k: len(g.identities) for k, g in groups.items() if len(g.identities) % b}
            if cell_bad:
                raise ValueError(
                    f"milp_chunking={b} divides neither every holder's class size nor every "
                    f"cell's; classes (holder, dest cells) -> size: {dict(list(bad.items())[:6])}, "
                    f"(cell, dest cells) -> size: {dict(list(cell_bad.items())[:6])}. Pick a "
                    f"common divisor of either, a named policy, or rounding 'ceil'.")
            logger.warning(
                "milp_chunking=%d exceeds a holder's class (sizes %s), so bundles span holders "
                "within a cell, as under 'cell'", b, sizes)
    else:
        b = 0
        for n in sizes:
            b = gcd(b, n)
        b = b or 1
        if len(sizes) > 1:
            logger.warning(
                "milp_chunking=%r: class sizes differ (%s), so one class cannot be one chunk; "
                "using their gcd b=%d (a class of n identities gets n/%d chunks)",
                policy, sizes, b, b)

    width = 1
    per_cell: Dict[int, int] = defaultdict(int)
    for (cs, _d), g in sorted(groups.items()):
        g.identities.sort()
        m = len(g.identities)
        n = -(-m // b)
        g.columns = list(range(per_cell[cs], per_cell[cs] + n))
        g.fills = [b] * (n - 1) + [m - (n - 1) * b]
        per_cell[cs] += n
        width = max(width, per_cell[cs])

    num = mapping.num_coarse
    tensor = [[[0] * width for _ in range(num)] for _ in range(num)]
    for g in groups.values():
        for c in g.columns:
            for v in g.dest_cells:
                tensor[g.cell][v][c] = 1

    demand = PreservingDemand(tensor=tensor, groups=[groups[k] for k in sorted(groups)], b=b,
                              policy=policy, rounding=rounding)
    lp_total = sum(v[0] for row in coarsify_demand(fine_demand, mapping) for v in row)
    assert demand.total_identity_crossings() == lp_total, (
        f"preserving demand covers {demand.total_identity_crossings()} identity crossings but the "
        f"weighted coarse demand counts {lp_total}; the two folds of classify_identities disagree")
    return demand


# ------------------------------------------------------------------------------------------------
# M2: the solution as sends
# ------------------------------------------------------------------------------------------------
Columns = Dict[Tuple[int, int], List[Send]]      # (cell, column) -> its sends, epoch (= causal) order


def level_sends(milp, demand: PreservingDemand) -> Columns:
    """Read a solved MILP level back as its sends (MILPFormulation.sends), grouped by column.

    A column's sends form a forest rooted at its cell: each is one transmission out of a cell,
    fanning out through coarse switches, and every cell receives the column at most once (the
    forest invariant the extraction builds). Epoch order is causal order -- a cell forwards only
    after it holds the chunk. Checked here, failing loud: every demanded (column, destination cell)
    is delivered. An untraced demand is a delivery the hierarchy would otherwise silently drop.
    """
    if getattr(milp, "untraced_demands", None):
        raise RuntimeError(
            f"the MILP level delivered {len(milp.untraced_demands)} demand(s) the extraction could "
            f"not trace back to a source (e.g. {milp.untraced_demands[:3]}). A flat solve logs and "
            f"skips these; a hierarchy level cannot, because each is a delivery with no route.")
    columns: Columns = defaultdict(list)
    for send in milp.sends:
        columns[send.identity].append(send)
    index = delivery_index(milp.sends)
    for g in demand.groups:
        for c in g.columns:
            for v in g.dest_cells:
                if ((g.cell, c), v) not in index:
                    raise RuntimeError(f"MILP solution delivers cell {g.cell} column {c} to no "
                                       f"send reaching cell {v}")
    return {key: sorted(sends, key=lambda x: (x.epoch, x.sender)) for key, sends in columns.items()}


def _leg(send: Send, branch: Branch, mapping: HierarchyMapping) -> _CoarsePiece:
    """One branch of a coarse send, as the cell -> switch(es) -> cell leg the placement helpers
    (`_leg_gateways`, `_pick_ingress`, `_commit_egress`, ...) take. Every branch of a send shares
    its first switch, so any branch speaks for the send's egress side."""
    if not branch.via:
        raise AssertionError(f"coarse send {send} reaches cell {branch.receiver} without a switch; "
                             f"cells are joined only through passthrough switches")
    return _CoarsePiece(src_cell=send.sender, dst_cell=branch.receiver,
                        egress_neighbor=branch.via[0], ingress_neighbor=branch.via[-1],
                        via_switches=tuple(mapping.coarse_passthrough[sw] for sw in branch.via),
                        volume=1.0, send_epoch=send.epoch, arrival_epoch=branch.ready - 1,
                        occupancy=send.span)


def _window(send: Send) -> range:
    """The epochs a send holds its links."""
    return range(send.epoch, send.epoch + send.span)


def column_fills(demand: PreservingDemand, columns: Columns) -> Dict[Tuple[int, int], int]:
    """Each column's identity count, (cell, column) -> fill: b for every column of an exactly
    divided group; under ceil, a group's one remainder goes to its column whose deliveries finish
    LAST (latest last-branch arrival, then the highest index).

    The MILP sees a group's columns as interchangeable, so before the solve nothing tells them
    apart; after it, they have routes. Which column is partly full does not change whether the
    placement fits (a partly full column never does, see _solve_cell_placement), only which
    identities pay for relays: the fill is fixed here, before any cell is placed, because a column's
    fill must be the same in every cell it reaches and the cells are placed independently."""
    def finish(key):
        return max((br.ready for S in columns.get(key, ()) for br in S.fanout), default=-1)

    out: Dict[Tuple[int, int], int] = {}
    for g in demand.groups:
        order = sorted(g.columns, key=lambda c: (finish((g.cell, c)), c))
        fills = g.fills or [demand.b] * len(g.columns)            # a group built by hand: full
        if len(order) != len(fills):
            raise AssertionError(f"group {(g.cell, g.dest_cells)}: {len(order)} columns but "
                                 f"{len(fills)} fills")
        for c, f in zip(order, sorted(fills, reverse=True)):      # the remainder goes last
            out[(g.cell, c)] = f
    return out


# ------------------------------------------------------------------------------------------------
# M4: integral identity resolution
# ------------------------------------------------------------------------------------------------
@dataclass
class _Transit:
    """A column another cell sent, as one cell sees it: the branch it ARRIVES on and the sends the
    cell FORWARDS it on (each a fresh transmission out of the cell, as the MILP has no switch copy
    to make there). `tight` holds the forwards that leave in the arrival epoch, which must leave
    from the GPU each identity landed on (MILPFormulation.forward_dwell_constraints)."""
    key: Tuple[int, int]                 # the column, (first cell, column index)
    send: Send                           # the send whose branch lands here
    branch: int
    leg: _CoarsePiece
    forwards: List[Send] = field(default_factory=list)

    @property
    def ready(self) -> int:
        return self.send.fanout[self.branch].ready

    def tight(self, T: Send) -> bool:
        if T.epoch < self.ready:
            raise AssertionError(f"column {self.key}: cell {T.sender} forwards in epoch {T.epoch} "
                                 f"but holds the chunk only from {self.ready}")
        return T.epoch < self.ready + 1


def _transits(columns: Columns, mapping: HierarchyMapping) -> Dict[int, List[_Transit]]:
    """Every cell's transits: per cell, each column that reaches it from another cell, with the
    sends it forwards the column on. A column reaches a cell at most once (the forest invariant of
    MILPFormulation.sends), which the placement relies on and this checks."""
    out: Dict[int, List[_Transit]] = defaultdict(list)
    seen: Dict[Tuple[Tuple[int, int], int], _Transit] = {}
    for key, sends in sorted(columns.items()):
        for S in sends:
            if S.sender != key[0]:
                if (key, S.sender) not in seen:
                    raise AssertionError(f"column {key}: cell {S.sender} sends in epoch {S.epoch} "
                                         f"before any send delivers to it")
                seen[(key, S.sender)].forwards.append(S)
            for i, br in enumerate(S.fanout):
                V = br.receiver
                if V == key[0] or (key, V) in seen:
                    raise AssertionError(f"column {key} reaches cell {V} twice (or its own cell): "
                                         f"the sends are not a forest")
                t = _Transit(key=key, send=S, branch=i, leg=_leg(S, br, mapping))
                seen[(key, V)] = t
                out[V].append(t)
    return out


@dataclass
class _CellPlacement:
    """What `_solve_cell_placement` decides for one cell. `picks`: its own identity -> (column,
    {first send: gateway}). `landings`: column -> {GPU: identities of it landing there}.
    `forwards`: (column, forwarded send) -> {GPU: identities of it leaving from there}."""
    picks: Dict[Identity, Tuple[int, Dict]]
    landings: Dict[Tuple[int, int], Dict[int, int]]
    forwards: Dict[Tuple[Tuple[int, int], Send], Dict[int, int]]


def _solve_cell_placement(cell: int, groups: Sequence[MilpGroup], transits: Sequence[_Transit],
                          columns: Columns, fill: Dict[Tuple[int, int], int], targets,
                          mapping: HierarchyMapping,
                          fine_topology: Topology, epoch_duration: float,
                          group_of: Optional[Dict[Tuple[int, int], MilpGroup]] = None
                          ) -> _CellPlacement:
    """Place everything one cell does on its GPUs, in one MIP: which of its identities rides which
    column, which GPU each of its own first sends leaves from, which GPUs each arriving column lands
    on, and which GPUs each forward leaves from.

        y[d, c]       in {0,1}  own identity d rides column c                  (c in d's group)
        z[d, c, S, g] in {0,1}  ...and its first send S leaves through gateway GPU g
        n[K, g]       in 0..φK  identities of arriving column K that land on GPU g
        f[K, T, g]    in 0..φK  identities of K that forward send T sends from GPU g
        r[K, T, g]    >= 0      ...of those, how many did not land on g (an intra-cell relay)

        sum_c y[d, c] = 1, sum_d y[d, c] = φc, sum_g z[d, c, S, g] = y[d, c]   (as before)
        sum_g n[K, g] = φK, sum_g f[K, T, g] = φK, r >= f - n
        f[K, T, g] = n[K, g]   for a forward T that leaves in K's arrival epoch: the chunk is still
                               on the GPU it landed on, so each identity re-sends from there
        per (GPU, out-link, epoch):  sum z / span + sum f / span <= the fine uplink's capacity
        per (GPU, in-link, epoch):   sum n / occupancy           <= the fine downlink's capacity

    φ is a column's FILL, `fill[(first cell, column)]`: the identities it carries, b under exact
    rounding and, under ceil, b except one remainder per group (column_fills). Only the
    per-column totals and bounds read it; the capacity rows count identities, so a partly full
    column loads its GPUs less with no other change. A partly full column is never harder to place
    than a full one: the MILP reserved b for it, and deleting identities from a placement that fits
    b keeps every row.

    Every one of the cell's uplinks and downlinks is in this MIP and in no other, so cells are
    placed independently and none of them sees another's leftovers. The landing and forward
    variables count identities rather than naming them: the cell's capacity does not depend on
    which identity of a column is where, and naming them would multiply symmetric solutions. Names
    are attached afterwards (`_label_identities`).

    This replaced a greedy walk (first sends committed first, then each column's landing chosen in
    turn against what was left), which refused schedules that fit: on pod_tapered_256gpu without
    switch copies a host forwarding bundles 3, 3, 1 and 1 times in their arrival epoch packs on its
    8 GPUs, but the walk had already put the cell's own sends on the GPUs those bundles needed.
    With the MILP's same-epoch copy rule (teccl/solvers/forward_copies.py) every schedule it
    returns places here; an infeasible MIP is a contract breach and is reported as one.

    Cost: `_TierWeights` -- an egress relay (own identity not leaving from its holder, or a
    forwarded identity not leaving from where it landed) >> an ingress miss (a landing that no GPU
    wanting the identity can take, own columns as before, arriving ones by the share of their
    group's identities that do not want the GPU) >> the epoch tie-break on relayed first sends.

    `group_of` maps every column (first cell, index) to its group, so an arriving column's
    identities are known for the ingress preference; without it arriving landings cost nothing.

    Returns a _CellPlacement.
    """
    from scipy.sparse import lil_matrix

    ids: List[Tuple[MilpGroup, Identity]] = [(g, d) for g in groups for d in g.identities]
    first = {c: [S for S in columns[(cell, c)] if S.sender == cell]
             for g in groups for c in g.columns}
    delivered = {c: delivery_index(columns[(cell, c)]) for g in groups for c in g.columns}
    index: Dict[tuple, int] = {}
    integer: List[bool] = []
    upper: List[float] = []

    def var(key, ub=1.0, is_int=True) -> int:
        index[key] = len(index)
        integer.append(is_int)
        upper.append(ub)
        return index[key]

    gateways: Dict[Send, List[Tuple[int, float]]] = {}

    def send_gateways(S: Send) -> List[Tuple[int, float]]:
        if S not in gateways:
            gateways[S] = _leg_gateways(_leg(S, S.fanout[0], mapping), mapping, fine_topology)
            if not gateways[S]:
                raise RuntimeError(f"cell {cell}: no fine gateway owns the coarse link toward "
                                   f"{S.fanout[0].via[0]}")
        return gateways[S]

    for g, d in ids:
        for c in g.columns:
            var(("y", d, c))
    for g, d in ids:
        for c in g.columns:
            for S in first[c]:
                for gw, _cap in send_gateways(S):
                    var(("z", d, c, S, gw))
    landing_gpus: Dict[Tuple[int, int], Tuple[int, ...]] = {}
    for t in transits:
        landing_gpus[t.key] = _leg_ingress_candidates(t.leg, mapping)
        phi = float(fill[t.key])
        for h in landing_gpus[t.key]:
            var(("n", t.key, h), ub=phi)
        for T in t.forwards:
            for gw, _cap in send_gateways(T):
                var(("f", t.key, T, gw), ub=phi)
                if not t.tight(T):
                    var(("r", t.key, T, gw), ub=phi, is_int=False)
    n = len(index)

    horizon = 1 + max([S.epoch for sends in first.values() for S in sends]
                      + [T.epoch for t in transits for T in t.forwards], default=0)
    n_ids = max(1, len(ids))
    max_dests = max([len(g.dest_cells) for g in groups], default=0)
    max_first = max([len(v) for v in first.values()], default=1)
    ingress_terms = n_ids * max_dests + sum(fill[t.key] for t in transits)
    w = _TierWeights(egress=float(ingress_terms + 1), ingress=1.0,
                     epoch=1.0 / (2.0 * n_ids * max(1, max_first) * horizon + 1.0),
                     horizon=horizon)

    cost = np.zeros(n)
    holder = {d: g.holders[d] for g, d in ids}
    for g, d in ids:
        for c in g.columns:
            misses = 0
            for v in g.dest_cells:
                send, branch = delivered[c][((cell, c), v)]
                landing = _leg_ingress_candidates(_leg(send, branch, mapping), mapping)
                misses += not (set(targets.get((d, v), ())) & set(landing))
            cost[index[("y", d, c)]] = misses * w.ingress
    for key, j in index.items():
        if key[0] == "z":
            _z, d, c, S, gw = key
            cost[j] = w.cost(relayed=gw != holder[d], ingress_miss=False, send_epoch=S.epoch)
        elif key[0] == "r":
            cost[j] = w.egress
    group_of = group_of or {}
    for t in transits:
        members = group_of[t.key].identities if t.key in group_of else []
        for h in landing_gpus[t.key]:
            if members:
                share = sum(h not in targets.get((d, cell), ()) for d in members) / len(members)
                wants_any = any(targets.get((d, cell)) for d in members)
                cost[index[("n", t.key, h)]] = w.ingress * share * wants_any

    rows: List[Tuple[Dict[int, float], float, float]] = []
    for g, d in ids:
        rows.append(({index[("y", d, c)]: 1.0 for c in g.columns}, 1.0, 1.0))
    for g in groups:
        for c in g.columns:
            phi = float(fill[(cell, c)])
            rows.append(({index[("y", d, c)]: 1.0 for d in g.identities}, phi, phi))
    for g, d in ids:
        for c in g.columns:
            for S in first[c]:
                row = {index[("z", d, c, S, gw)]: 1.0 for gw, _ in send_gateways(S)}
                row[index[("y", d, c)]] = -1.0
                rows.append((row, 0.0, 0.0))
    for t in transits:
        phi = float(fill[t.key])
        rows.append(({index[("n", t.key, h)]: 1.0 for h in landing_gpus[t.key]}, phi, phi))
        for T in t.forwards:
            gws = [gw for gw, _cap in send_gateways(T)]
            rows.append(({index[("f", t.key, T, gw)]: 1.0 for gw in gws}, phi, phi))
            if t.tight(T):
                for h in sorted(set(gws) | set(landing_gpus[t.key])):
                    row = {}
                    if ("f", t.key, T, h) in index:
                        row[index[("f", t.key, T, h)]] = 1.0
                    if ("n", t.key, h) in index:
                        row[index[("n", t.key, h)]] = -1.0
                    rows.append((row, 0.0, 0.0))
            else:
                for gw in gws:
                    row = {index[("r", t.key, T, gw)]: 1.0, index[("f", t.key, T, gw)]: -1.0}
                    if ("n", t.key, gw) in index:
                        row[index[("n", t.key, gw)]] = 1.0
                    rows.append((row, 0.0, np.inf))

    # Capacity: per (GPU, link, epoch), every use of the link by this cell.
    tol = snap_tolerance()
    load: Dict[Tuple[str, int, int, int], Dict[int, float]] = defaultdict(dict)
    caps: Dict[Tuple[str, int, int, int], float] = {}

    def charge(kind, gpu, nb, e, j, amount, leg, egress):
        key = (kind, gpu, nb, e)
        load[key][j] = load[key].get(j, 0.0) + amount
        if key not in caps:
            measure = _egress_epoch_capacity if egress else _ingress_epoch_capacity
            caps[key] = measure(leg, [gpu], mapping, fine_topology, epoch_duration)[gpu]

    for key, j in index.items():
        if key[0] == "z":
            S, gw = key[3], key[4]
        elif key[0] == "f":
            S, gw = key[2], key[3]
        else:
            continue
        leg = _leg(S, S.fanout[0], mapping)
        for e in _window(S):
            charge("out", gw, leg.egress_neighbor, e, j, 1.0 / S.span, leg, egress=True)
    for t in transits:
        for h in landing_gpus[t.key]:
            charge("in", h, t.leg.ingress_neighbor, t.leg.arrival_epoch, index[("n", t.key, h)],
                   1.0 / t.leg.occupancy, t.leg, egress=False)
    for key, row in load.items():
        rows.append((row, -np.inf, caps[key] + tol))

    A = lil_matrix((len(rows), n))
    lb, ub = np.empty(len(rows)), np.empty(len(rows))
    for r, (coeffs, lo, hi) in enumerate(rows):
        for j, a in coeffs.items():
            A[r, j] = a
        lb[r], ub[r] = lo, hi
    x, message = _solve_mip(np.asarray(cost, dtype=float), A.tocsr(), lb, ub,
                            np.array(integer, dtype=bool), np.array(upper, dtype=float))
    if x is None:
        raise RuntimeError(
            f"cell {cell}: no placement of its sends on its GPUs ({message}). The MILP's "
            f"sends need more of some GPU's per-epoch uplink or downlink than it has: the coarse "
            f"links aggregate the fine ones, and no whole-identity split fits them. For copies "
            f"sent in a chunk's arrival epoch that is the packing the MILP's same-epoch copy rule "
            f"(teccl/solvers/forward_copies.py) should have enforced.")
    int_idx = np.array(integer, dtype=bool)
    if np.any(np.abs(x[int_idx] - np.round(x[int_idx])) > 1e-6):
        raise AssertionError(f"cell {cell}: placement MIP returned fractional values")

    picks: Dict[Identity, Tuple[int, Dict]] = {}
    landings: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(dict)
    forwards: Dict[Tuple[Tuple[int, int], Send], Dict[int, int]] = defaultdict(dict)
    for key, j in index.items():
        if key[0] == "y" and x[j] > 0.5:
            picks[key[1]] = (key[2], {})
    for key, j in index.items():
        count = int(round(x[j])) if integer[j] else 0
        if key[0] == "z" and count:
            _z, d, c, S, gw = key
            assert picks[d][0] == c
            picks[d][1][S] = gw
        elif key[0] == "n" and count:
            landings[key[1]][key[2]] = count
        elif key[0] == "f" and count:
            forwards[(key[1], key[2])][key[3]] = count
    return _CellPlacement(picks=picks, landings=dict(landings), forwards=dict(forwards))


def _solve_mip(cost: np.ndarray, A, lb: np.ndarray, ub: np.ndarray, integer: np.ndarray,
               upper: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """min cost.x  s.t.  lb <= A x <= ub,  0 <= x <= upper,  x[integer] integral.

    Returns (x, "") at an optimum, (None, why) when there is none.

    Gurobi first, HiGHS (scipy) when gurobipy cannot solve it -- not installed, or a size-limited
    licence, which caps models at 2000 variables (a 256-GPU host's MIP has ~2.2k). The choice is
    about speed, not answers: both prove the same optimum, but a host whose coarse schedule forces
    intra-cell relays makes HiGHS branch for up to 30 s, and 32 hosts in series took pod256's
    placement from 10 s (Gurobi, one thread) to 200 s. Tied placements may differ between the two.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
        from teccl.gurobi_env import get_gurobi_env
        model = gp.Model("cell_placement", env=get_gurobi_env())
    except Exception as err:                         # no gurobipy, or no licence at all
        logger.debug("placement MIP: Gurobi unavailable (%s), using HiGHS", err)
        return _solve_mip_highs(cost, A, lb, ub, integer, upper)
    try:
        model.Params.OutputFlag = 0                  # the model only: the shared env keeps its log
        model.Params.Threads = 1
        x = model.addMVar(A.shape[1], lb=0.0, ub=upper,
                          vtype=np.where(integer, GRB.INTEGER, GRB.CONTINUOUS), obj=cost)
        eq = lb == ub
        lo = np.isfinite(lb) & ~eq
        hi = np.isfinite(ub) & ~eq
        if eq.any():
            model.addConstr(A[eq] @ x == lb[eq])
        if lo.any():
            model.addConstr(A[lo] @ x >= lb[lo])
        if hi.any():
            model.addConstr(A[hi] @ x <= ub[hi])
        model.optimize()
        if model.Status == GRB.OPTIMAL:
            # Gurobi calls a value integral within IntFeasTol (1e-5), HiGHS within 1e-6, and the
            # caller checks 1e-6: snap what Gurobi accepted, so only a real fraction trips it.
            xv = np.array(x.X)
            snap = integer & (np.abs(xv - np.round(xv)) <= model.Params.IntFeasTol)
            xv[snap] = np.round(xv[snap])
            return xv, ""
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
            return None, f"Gurobi status {model.Status}"
        logger.debug("placement MIP: Gurobi ended with status %d, retrying with HiGHS",
                     model.Status)
    except gp.GurobiError as err:                    # e.g. 10010, size-limited licence
        logger.debug("placement MIP: Gurobi refused (%s), using HiGHS", err)
    finally:
        model.dispose()
    return _solve_mip_highs(cost, A, lb, ub, integer, upper)


def _solve_mip_highs(cost, A, lb, ub, integer, upper) -> Tuple[Optional[np.ndarray], str]:
    from scipy.optimize import Bounds, LinearConstraint, milp
    res = milp(cost, constraints=LinearConstraint(A, lb, ub),
               integrality=integer.astype(int), bounds=Bounds(0, upper))
    return (res.x, "") if res.success else (None, res.message)


def _label_identities(chosen, transits: Dict[int, List[_Transit]],
                      placements: Dict[int, _CellPlacement], columns: Columns, targets
                      ) -> Dict[tuple, int]:
    """Name the identities the placements counted: for every column, in causal order, which of
    its identities lands on which GPU of each cell it reaches, and which GPU each forward sends
    each identity from. Returns `decided` for _place_column: (d, S) -> sender GPU of a forward,
    (d, S, branch) -> landing GPU.

    A forward in the arrival epoch sends each identity from where it landed (the counts are equal
    per GPU, which the MIP enforced). A later forward fills its per-GPU counts with the identities
    already on each GPU first, so the relays are the ones the MIP paid for. A landing gives the GPUs
    that want an identity to it where the counts allow (a cheapest assignment over the slots)."""
    from scipy.optimize import linear_sum_assignment

    members: Dict[Tuple[int, int], List[Identity]] = defaultdict(list)
    for d, (g, c, _gws) in chosen.items():
        members[(g.cell, c)].append(d)
    by_key = {(V, t.key): t for V, ts in transits.items() for t in ts}
    decided: Dict[tuple, int] = {}
    for key, sends in sorted(columns.items()):
        ids = sorted(members.get(key, []))
        at: Dict[int, Dict[Identity, int]] = {}
        for S in sends:
            U = S.sender
            if U != key[0]:
                t = by_key[(U, key)]
                counts = dict(placements[U].forwards.get((key, S), {}))
                here = at[U]
                if t.tight(S):
                    for d in ids:
                        if counts.get(here[d], 0) <= 0:
                            raise AssertionError(
                                f"column {key}: cell {U} forwards in the arrival epoch from GPUs "
                                f"{counts} but identity {d} landed on {here[d]}")
                        counts[here[d]] -= 1
                        decided[(d, S)] = here[d]
                else:
                    rest = []
                    for d in ids:                              # co-located first
                        if counts.get(here[d], 0) > 0:
                            counts[here[d]] -= 1
                            decided[(d, S)] = here[d]
                        else:
                            rest.append(d)
                    slots = [gw for gw, k in sorted(counts.items()) for _ in range(k)]
                    if len(slots) != len(rest):
                        raise AssertionError(f"column {key}: forward {S} has {len(slots)} free "
                                             f"slots for {len(rest)} identities")
                    for d, gw in zip(rest, slots):
                        decided[(d, S)] = gw
            for i, br in enumerate(S.fanout):
                V = br.receiver
                counts = placements[V].landings.get(key, {})
                slots = [h for h, k in sorted(counts.items()) for _ in range(k)]
                if len(slots) != len(ids):
                    raise AssertionError(f"column {key}: {len(ids)} identities but {len(slots)} "
                                         f"landing slots at cell {V}")
                miss = np.array([[0.0 if h in targets.get((d, V), ()) else 1.0 for h in slots]
                                 for d in ids])
                rows, cols = linear_sum_assignment(miss)
                at[V] = {}
                for r, s_ in zip(rows, cols):
                    at[V][ids[r]] = slots[s_]
                    decided[(ids[r], S, i)] = slots[s_]
    return decided


def _forward_room(send: Send, mapping, fine_topology, epoch_duration, egress_ledger) -> Dict[int, float]:
    """Per-epoch uplink room left on each gateway of `send` (its first link), over its window."""
    leg = _leg(send, send.fanout[0], mapping)
    gateways = [g for g, _cap in _leg_gateways(leg, mapping, fine_topology)]
    cap = _egress_epoch_capacity(leg, gateways, mapping, fine_topology, epoch_duration)
    return {g: cap[g] - max(egress_ledger.get((g, leg.egress_neighbor, e), 0.0) for e in _window(send))
            for g in gateways}


def _commit_send(send: Send, gpu: int, identity: Identity, mapping, fine_topology, epoch_duration,
                 egress_ledger, tol) -> None:
    """Charge one transmission to its gateway's uplink: 1/span chunk in every epoch it holds it."""
    leg = _leg(send, send.fanout[0], mapping)
    for e in _window(send):
        _commit_egress(replace(leg, send_epoch=e), gpu, 1.0 / send.span, identity, mapping,
                       fine_topology, epoch_duration, egress_ledger, tol)


# The kinds of landing, in the order lower_integral places them (see _place_column).
TIGHT, SLACK, ORDINARY = 0, 1, 2


def _place_column(d: Identity, holder: int, sends: Sequence[Send], gateways: Dict[Send, int],
                  targets, mapping: HierarchyMapping, fine_topology: Topology,
                  epoch_duration: float, ingress_ledger, egress_ledger, tol: float,
                  result: IdentityResolution, decided: Optional[Dict[tuple, int]] = None,
                  phase: int = ORDINARY) -> None:
    """Lay one identity's column onto real GPUs, send by send in causal order, appending the fine
    sends and the intra-cell demands they create to `result`.

    Called once per `phase` per column, every column's phase before any column's next one
    (`lower_integral`). A landing's kind orders it, tightest first:

      TIGHT     the cell forwards `d` in the epoch it lands: it must land on a GPU with uplink
                room then (co-located), as there is no time for a relay inside the cell;
      SLACK     the cell forwards `d` later: co-location is preferred, a relay is allowed;
      ORDINARY  the cell only keeps `d`: any GPU with downlink room.

    Phase p places the landings of kind p, and each forward once its cell's landing is placed,
    recording both in `decided`, keyed (d, send, branch) and (d, send); the ORDINARY phase also
    appends the output. Placed column by column instead, a looser landing took the one GPU a later,
    tighter one needed whenever most columns relay, as they do on the MILP without its host_relay tier. One call
    with the defaults (an empty `decided`, the ORDINARY phase) places a lone column in one pass.

    `at[cell]` is the GPU holding `d` in that cell and `ready[cell]` the epoch it holds it from. For
    each coarse send out of a cell:

      * its sender GPU is the assignment's gateway (a first send), or -- forwarding -- the GPU that
        landed `d` when that GPU owns the outgoing link and has room (co-located), else a gateway
        with room when the send leaves at least an epoch after `d` lands (the dwell
        `forward_dwell_constraints` charged for the relay), else this is a contract breach;
      * a sender other than `at[cell]` needs an `egress_stage` relay inside the cell first;
      * each branch lands on a GPU of its cell: one that can also forward `d` on every send the cell
        makes next in this column, when the cell forwards; otherwise one that wants `d`;
      * a cell that wants `d` gets an `ingress_distribution` from its landing GPU.

    Each send is placed exactly once, so a switch copy is one fine send with one branch per cell.
    """
    decided = {} if decided is None else decided
    emit = phase == ORDINARY
    first_cell = sends[0].sender if sends else None
    at: Dict[int, int] = {first_cell: holder}
    ready: Dict[int, Optional[int]] = {first_cell: None}
    out_of: Dict[int, List[Send]] = defaultdict(list)
    for S in sends:
        out_of[S.sender].append(S)

    def land(leg, candidates, preferred, what, only=None):
        # `only` restricts the choice through room_limit rather than by narrowing `candidates`:
        # _pick_ingress commits a lone candidate without checking its room, which is right only
        # when the coarse path really leaves one GPU.
        in_cap = _ingress_epoch_capacity(leg, candidates, mapping, fine_topology, epoch_duration)
        limit = None if only is None else dict.fromkeys(only, float("inf"))
        [(landed, _v)] = _pick_ingress(leg, candidates, d, 1.0 / leg.occupancy, preferred, in_cap,
                                       ingress_ledger, tol=tol, room_limit=limit, what=what,
                                       allow_split=False)
        return landed

    def kind(V, ready_epoch):
        if not out_of[V]:
            return ORDINARY
        return TIGHT if min(T.epoch for T in out_of[V]) < ready_epoch + 1 else SLACK

    for S in sends:
        U = S.sender
        if U not in at:
            if emit:
                raise AssertionError(f"identity {d}: cell {U} sends in epoch {S.epoch} before any "
                                     f"send delivers to it")
            g = None                        # U's landing belongs to a later phase
        elif U == first_cell:
            g = gateways[S]                 # chosen, and already charged, by the assignment
        elif (d, S) in decided:
            g = decided[(d, S)]             # placed by an earlier phase
        else:
            if S.epoch < ready[U]:
                raise AssertionError(f"identity {d}: cell {U} forwards in epoch {S.epoch} but holds "
                                     f"the chunk only from {ready[U]}")
            room = _forward_room(S, mapping, fine_topology, epoch_duration, egress_ledger)
            need = 1.0 / S.span
            if room.get(at[U], -1.0) >= need - tol:
                g = at[U]                   # co-located: no intra-cell work
            elif S.epoch >= ready[U] + 1:
                fits = [gw for gw in sorted(room) if room[gw] >= need - tol]
                if not fits:
                    raise RuntimeError(
                        f"forwarding egress capacity exhausted at cell {U} epoch {S.epoch}: identity "
                        f"{d} needs {need:g} toward coarse neighbor {S.fanout[0].via[0]}, gateway "
                        f"room { {gw: round(r, 6) for gw, r in room.items()} }")
                g = min(fits, key=lambda gw: room[gw])          # best fit, as _pick_ingress
            else:
                raise RuntimeError(
                    f"cell {U} forwards identity {d} in epoch {S.epoch}, the epoch it is ready "
                    f"({ready[U]}), but its landing gpu {at[U]} cannot send toward coarse neighbor "
                    f"{S.fanout[0].via[0]} (room {room}). A relay to another gateway needs a "
                    f"second epoch, which the MILP's forward-dwell constraint should have charged "
                    f"-- was the level solved without CoarseTopology.forward_bridges?")
            _commit_send(S, g, d, mapping, fine_topology, epoch_duration, egress_ledger, tol)
            decided[(d, S)] = g
        if emit and g != at[U]:   # emit implies every landing, so `at[U]`, is placed
            result.intra_demands.append(IntraCellDemand(
                cell=U, kind="egress_stage", identity=d, src_gpu=at[U], dst_gpus=(g,), volume=1.0,
                deadline_epoch=S.epoch, release_band=ready[U],
                hard=True if ready[U] is not None else None))

        branches = []
        for i, br in enumerate(S.fanout):
            V, leg = br.receiver, _leg(S, br, mapping)
            candidates = list(_leg_ingress_candidates(leg, mapping))
            wanted = set(targets.get((d, V), ()))
            landed = decided.get((d, S, i))
            k = kind(V, br.ready)
            if landed is None and k > phase:
                continue                    # a later phase places it
            if landed is None and k != ORDINARY:
                # V forwards d next: land where it can also send, on every one of V's sends, with
                # uplink room for each -- chosen jointly, or the only way out is a relay the dwell
                # may not allow.
                joint = [h for h in candidates
                         if all(_forward_room(T, mapping, fine_topology, epoch_duration,
                                              egress_ledger).get(h, -1.0) >= 1.0 / T.span - tol
                                for T in out_of[V])]
                if joint:
                    try:
                        landed = land(leg, candidates, wanted, "transit", only=joint)
                    except RuntimeError:
                        landed = None       # no joint bridge has ingress room either
                if landed is None:
                    landed = land(leg, candidates, wanted, "ingress")
                decided[(d, S, i)] = landed
            elif landed is None:
                landed = decided[(d, S, i)] = land(leg, candidates, wanted, "ingress")
            at[V], ready[V] = landed, br.ready
            if not emit:
                continue
            branches.append(Branch(landed, leg.via_switches, br.ready))
            if targets.get((d, V)):
                result.intra_demands.append(IntraCellDemand(
                    cell=V, kind="ingress_distribution", identity=d, src_gpu=landed,
                    dst_gpus=targets[(d, V)], volume=1.0, deadline_epoch=br.ready - 1))
        if emit:
            result.pieces.append(Send(identity=d, sender=g, epoch=S.epoch, span=S.span,
                                      fanout=tuple(branches)))


def lower_integral(columns: Columns, demand: PreservingDemand, mapping: HierarchyMapping,
                   fine_demand, fine_topology: Topology, epoch_duration: float,
                   scale: Optional[ChunkScale] = None, relabel=None, holder_of=None
                   ) -> IdentityResolution:
    """Lower a MILP level: decide which identity rides which column (and leaves through which
    gateway), lay every column's sends onto real GPUs, and build the child problems.

    Volumes are whole identities throughout, so the level never refines (Q == 1) and never snaps:
    the result is in the level's own scale. Three steps: one placement MIP per cell for everything
    the cell does on its own links (`_solve_cell_placement`: its columns' identities and first-send
    gateways, the GPUs every arriving column lands on and every forward leaves from); naming the
    identities those counts stand for (`_label_identities`); and emitting each column's Sends and
    intra-cell demands (`_place_column`, with every choice already decided).
    """
    _id_sets, targets = identity_sets(fine_demand, mapping, relabel=relabel)
    egress_ledger: Dict[Tuple[int, int, int], float] = {}
    ingress_ledger: Dict[Tuple[int, int, int], float] = {}
    tol = snap_tolerance()
    result = IdentityResolution(
        scale=scale or ChunkScale(bytes_per_chunk=fine_topology.chunk_size,
                                  num_chunks=_num_fine_chunks(fine_demand)),
        subdivision=1)

    by_cell: Dict[int, List[MilpGroup]] = defaultdict(list)
    for g in demand.groups:
        by_cell[g.cell].append(g)
    transits = _transits(columns, mapping)
    group_of = {(g.cell, c): g for g in demand.groups for c in g.columns}
    fill = column_fills(demand, columns)
    placements = {cell: _solve_cell_placement(cell, by_cell.get(cell, []), transits.get(cell, []),
                                              columns, fill, targets, mapping, fine_topology,
                                              epoch_duration, group_of)
                  for cell in sorted(set(by_cell) | set(transits))}
    chosen: Dict[Identity, Tuple[MilpGroup, int, Dict]] = {}
    for cell, groups in by_cell.items():
        for g in groups:
            for d in g.identities:
                c, gws = placements[cell].picks[d]
                chosen[d] = (g, c, gws)
    decided = _label_identities(chosen, transits, placements, columns, targets)
    for d, (g, c, gws) in chosen.items():
        holder = g.holders[d] if holder_of is not None else d[0]
        _place_column(d, holder, columns[(g.cell, c)], gws, targets, mapping, fine_topology,
                      epoch_duration, ingress_ledger, egress_ledger, tol, result, decided,
                      ORDINARY)
    return finish_resolution(result, mapping, fine_demand, fine_topology, epoch_duration,
                             relabel=relabel)
