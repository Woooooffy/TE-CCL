"""
A hierarchy level solved by the chunk-level MILP (MILPFormulation): its coarse demand, and how its
solution is read back.

The MILP is the LP's peer at a level, not a separate pipeline: both are lowered by
teccl/hierarchy/lowering.py. What differs, and lives here:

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
    gpu1's costs two staging relays the uncrossed labelling does not. So which chunks ride which
    column is decided by the lowering, whole chunks to whole columns: this level never refines
    (Q == 1) and never snaps.

See teccl/hierarchy/docs/milp_design.md.
"""
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from math import gcd
from typing import Dict, List, Tuple, Union

from teccl.hierarchy.abstract import HierarchyMapping, classify_identities
from teccl.hierarchy.reconstruct import Identity
from teccl.sends import Send, delivery_index

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------
# M1: the count tensor
# ------------------------------------------------------------------------------------------------
@dataclass
class MilpGroup:
    """The identities of one cell that share a destination-cell set, and the MILP columns that
    carry them. Columns of one group are interchangeable to the MILP; which identity rides which
    column's sends is decided after the solve (lowering.name_host)."""
    cell: int
    dest_cells: Tuple[int, ...]
    identities: List[Identity]
    holders: Dict[Identity, int]          # identity -> node holding it, in this level's indices
    columns: List[int] = field(default_factory=list)
    # The identity count of each column, as a multiset: b for every column but, under ceil
    # rounding, one remainder. WHICH column holds the remainder is decided after the solve
    # (lowering._remove_slack), as the MILP treats a group's columns alike.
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
