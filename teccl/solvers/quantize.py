"""
Choosing a solve's chunk unit: ONE implementation for the user's solve and every hierarchy level.

A solve is handed a demand of IDENTITIES and has to decide what one chunk -- the unit its
formulation moves -- stands for. Three places used to answer that, each in its own way:

    the user's solve        the chunk is the fine identity, as given (num_chunks, chunk_size)
    an LP level             g = gcd of the coarse (cell, destination cell) volumes
                            (abstract.level_chunk_units, set_level_chunk)
    a MILP level            b identities per column, by the level's milp_chunking policy
                            (milp_routing.coarsify_demand_preserving, abstract.rescale_level)

They are one operation: group the identities into the CLASSES the formulation can tell apart, pick a
unit that keeps every class whole, and re-express the demand (and, through `apply_unit`, the
topology and the ChunkScale) in that unit. `quantize` is that operation, and every solve calls it --
the user's through `TECCLSolver`, a level's through `hierarchy.solve._solve_recursive` -- before
handing the result to the same formulation entry (`scheduler.solve_on_topology`).

A variable-size collective adds a fourth case, the ROOT's bytes -> chunks (`ByteRequest`): its
classes are its blocks of bytes -- (source GPU, destination) for AllToAllV, one per source GPU for
AllGatherV -- and the unit is a chunk size in bytes.

Policies (`ChunkPolicy.unit`):

    "fine"     unit 1: one identity per chunk (levels only: at the root a byte is no chunk)
    "holder"   MILP: gcd of the (holder node, destination-cell set) class sizes;
               root: gcd of the (source, destination) block bytes
    "cell"     MILP: gcd of the (cell, destination-cell set) class sizes;
               LP:   gcd of the (cell, destination cell) volumes -- the LP cannot copy, so each
                     destination cell is its own commodity (this is abstract.level_chunk_units);
               root: the same as "holder" (a root holder is a GPU)
    int b      b identities per chunk; must divide every class (MILP: every holder class, else
               every cell class, exactly as milp_chunking=int always has) unless rounding is
               "ceil". Levels only.
    {"gcd_multiple": k}   k x the gcd: root: of the block bytes; LP level: of the (cell,
               destination cell) volumes; MILP level: of the classes named by "key" ("holder",
               the default, or "cell")
    {"bytes": x}          root: x bytes per chunk

Rounding: "exact" -- a unit that does not divide a class is an error naming it -- or "ceil": a
class of n gets ceil(n / unit) chunks, the last partly filled, and the padding is recorded. At the
root (RootUnits) n is bytes. At a level n is identities: an LP level's (cell, destination cell)
volume becomes ceil(V / g) units, which step A fills with the V identities and leaves the rest of
as slack; a MILP level's group becomes columns of b identities except its last, whose FILL is the
remainder, and the placement MIP sizes that column by its fill (milp_routing; design §5.5).
"""
import math
from dataclasses import dataclass
from functools import reduce
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from teccl.input_data import Formulation
from teccl.solvers.demand import Demand
from teccl.solvers.demand_layout import ALLGATHER, ALLTOALL, DemandLayout

POLICY_NAMES = ("fine", "holder", "cell")
ROUNDINGS = ("exact", "ceil")


def _positive_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


@dataclass(frozen=True)
class ChunkPolicy:
    """How a solve picks its chunk unit; see the module docstring."""
    unit: Union[str, int, Dict] = "fine"
    rounding: str = "exact"

    def __post_init__(self) -> None:
        u = self.unit
        ok = u in POLICY_NAMES or _positive_int(u) or (
            isinstance(u, dict) and
            ((set(u) == {"bytes"} and _positive_int(u["bytes"])) or
             ("gcd_multiple" in u and set(u) <= {"gcd_multiple", "key"} and
              _positive_int(u["gcd_multiple"]) and u.get("key", "holder") in ("holder", "cell"))))
        if not ok:
            raise ValueError(f"chunk unit must be one of {POLICY_NAMES}, a positive int, "
                             f"{{'bytes': x}} or {{'gcd_multiple': k[, 'key': 'holder'|'cell']}} "
                             f"with positive ints, got {u!r}")
        if self.rounding not in ROUNDINGS:
            raise ValueError(f"chunk rounding must be one of {ROUNDINGS}, got {self.rounding!r}")

    @classmethod
    def from_json(cls, d) -> "ChunkPolicy":
        """{"unit": ..., "rounding": ...}, or a bare unit."""
        if not isinstance(d, dict) or not ({"unit", "rounding"} & set(d)):
            return cls(d)
        unknown = set(d) - {"unit", "rounding"}
        if unknown:
            raise ValueError(f"unknown chunk policy field(s) {sorted(unknown)}")
        return cls(d.get("unit", "fine"), d.get("rounding", "exact"))

    @property
    def gcd_multiple(self) -> Optional[int]:
        """k of a {"gcd_multiple": k} unit, else None."""
        return self.unit.get("gcd_multiple") if isinstance(self.unit, dict) else None


@dataclass(frozen=True)
class ByteRequest:
    """A variable-size collective's demand before it has a chunk size, over node ids `ranks` of a
    topology with `num_nodes` nodes, in the shape of its layout kind's counts: AllToAll
    `requested[s][t]` bytes from rank slot s to rank slot t (the diagonal is s's local copy);
    AllGather `requested[s]` bytes of rank slot s, wanted by every other rank."""
    kind: str
    ranks: Tuple[int, ...]
    requested: np.ndarray
    num_nodes: int
    max_identities: int = 65536


@dataclass(frozen=True, eq=False)
class RootUnits:
    """A ByteRequest in chunks: the chunk size, the layout (chunks per block), and what the
    rounding cost. `padded` = layout counts x unit_bytes; padding = padded - requested."""
    unit_bytes: int
    rounding: str
    requested: np.ndarray
    layout: DemandLayout

    @property
    def padded(self) -> np.ndarray:
        return np.asarray(self.layout.counts, dtype=np.int64) * self.unit_bytes

    def padding_bytes(self, network_only: bool = True) -> int:
        """Bytes of padding, each padded chunk counted once (an AllGather chunk is delivered to
        every other rank, but padded once). `network_only` leaves out AllToAll's diagonal, the
        local copies."""
        pad = self.padded - self.requested
        if network_only and pad.ndim == 2:
            np.fill_diagonal(pad, 0)
        return int(pad.sum())


@dataclass
class CollapsedDemand:
    """A level's demand: the fine identities of `fine_tensor`, seen through `mapping` from the
    coarse graph abstract() built. `relabel` is LevelDemand.relabel below the root (None at it)."""
    fine_tensor: Any
    mapping: Any
    relabel: Optional[Any] = None


@dataclass
class Quantized:
    """A demand re-expressed in its solve's chunk unit.

    unit         identities per chunk (the level chunk g / bundle size b; 1 = unchanged)
    demand       what the formulation solves, in that unit
    milp_demand  a MILP level's column bookkeeping (milp_routing.PreservingDemand), which the
                 integral lowering reads back; None everywhere else
    rounding     the policy's rounding; "ceil" may leave chunks partly full
    padding      a level's empty identity slots: units x unit - identities, summed over classes
                 (LP: per (cell, destination cell) volume; MILP: per column group). 0 when exact.
    """
    unit: int
    demand: Demand
    milp_demand: Optional[Any] = None
    rounding: str = "exact"
    padding: int = 0


def quantize(demand: Union[Demand, CollapsedDemand, ByteRequest], policy: ChunkPolicy,
             formulation: Optional[Formulation] = None) -> Quantized:
    """Express `demand` in the unit `policy` picks for `formulation`. See the module docstring.
    `formulation` decides a level's classes; a solve's own (fine) demand does not need it. For a
    ByteRequest, `unit` is the chunk size in BYTES and `demand.request` the RootUnits."""
    if isinstance(demand, ByteRequest):
        return _quantize_bytes(demand, policy)
    if isinstance(demand, Demand):
        return _quantize_fine(demand, policy)
    if isinstance(policy.unit, dict) and "bytes" in policy.unit:
        raise ValueError(f"chunk unit {policy.unit!r} is a byte size, which only the root's byte "
                         f"request takes; a level's unit is in identities")
    if isinstance(demand, CollapsedDemand):
        if formulation == Formulation.MILP:
            return _quantize_collapsed_milp(demand, policy)
        return _quantize_collapsed_lp(demand, policy)
    raise TypeError(f"cannot quantize a {type(demand).__name__}")


def _quantize_fine(demand: Demand, policy: ChunkPolicy) -> Quantized:
    """The user's own demand. Its identities ARE its chunks today; a coarser unit arrives with
    byte-sized demand input (teccl/demand_input_design.md, phase P3)."""
    if policy.unit not in ("fine", 1):
        raise NotImplementedError(
            f"chunk unit {policy.unit!r} on a solve's own (fine) demand is not implemented yet; "
            f"only 'fine' is")
    return Quantized(unit=1, demand=demand)


def _quantize_bytes(req: ByteRequest, policy: ChunkPolicy) -> Quantized:
    """The root of a variable-size collective: blocks of bytes -> chunks, for either layout kind.

    The CLASSES are the network blocks. AllToAll: the off-diagonal (source, destination) blocks --
    the diagonal is s's local copy, never a network demand, so it neither shapes the unit nor has
    to divide by it; it is always rounded up (its padding is a local copy's, and its labels are
    dead slots the MILP never builds). AllGather: every source's block, which every other rank
    wants. The rest -- the unit, the rounding, the guard -- is the same for both."""
    B = np.asarray(req.requested, dtype=np.int64)
    P = len(req.ranks)
    if req.kind == ALLTOALL:
        shape, network = (P, P), ~np.eye(P, dtype=bool)
    elif req.kind == ALLGATHER:
        shape, network = (P,), np.full(P, P > 1)
    else:
        raise NotImplementedError(f"byte requests of kind {req.kind!r} are not supported")
    if B.shape != shape:
        raise ValueError(f"a {req.kind} byte request over {P} ranks needs shape {shape}, got "
                         f"{B.shape}")
    if (B < 0).any():
        raise ValueError("requested bytes must be non-negative")
    classes = sorted({int(b) for b in B[network] if b > 0})
    if not classes:
        raise ValueError("the request has no traffic between different ranks; nothing to schedule")

    u = policy.unit
    if u in ("holder", "cell"):
        unit = reduce(math.gcd, classes)
    elif isinstance(u, dict) and "gcd_multiple" in u:
        unit = u["gcd_multiple"] * reduce(math.gcd, classes)
    elif isinstance(u, dict) and "bytes" in u:
        unit = u["bytes"]
    else:
        raise ValueError(f"chunk unit {u!r} does not apply to a byte request: use 'holder', "
                         f"{{'gcd_multiple': k}} or {{'bytes': x}}")

    if policy.rounding == "exact":
        bad = [tuple(req.ranks[i] for i in at) + (int(B[at]),)
               for at in zip(*np.nonzero(network & (B % unit != 0)))]
        if bad:
            what = ("(source, destination, bytes)" if req.kind == ALLTOALL
                    else "(source, bytes)")
            raise ValueError(
                f"a chunk of {unit} bytes does not divide {len(bad)} block(s) under exact "
                f"rounding, e.g. {what} {bad[:5]}; use rounding 'ceil', or unit 'holder' (the "
                f"gcd, {reduce(math.gcd, classes)} bytes)")
    counts = -(-B // unit)                                           # ceil
    chunks = int(counts[network].sum())
    if chunks > req.max_identities:
        raise ValueError(
            f"a chunk of {unit} bytes makes {chunks} network chunks, above max_identities "
            f"{req.max_identities}; pick a larger chunk (e.g. {{'gcd_multiple': k}}) or raise "
            f"the guard")
    layout = DemandLayout(req.kind, tuple(req.ranks), counts.tolist())
    units = RootUnits(unit_bytes=int(unit), rounding=policy.rounding, requested=B, layout=layout)
    return Quantized(unit=int(unit),
                     demand=Demand(layout.tensor(req.num_nodes), layout=layout, request=units))


def _quantize_collapsed_lp(demand: CollapsedDemand, policy: ChunkPolicy) -> Quantized:
    """An LP level: one weighted slot per (cell, destination cell), in units of g identities. Under
    ceil a volume V becomes ceil(V / g) units; step A places its V identities into slots of that
    capacity and leaves the rest unused (reconstruct.assign_identities_free, `padded`)."""
    from teccl.hierarchy.abstract import coarsify_demand, level_chunk_units, rescale_demand

    volumes = coarsify_demand(demand.fine_tensor, demand.mapping)
    u, k = policy.unit, policy.gcd_multiple
    if u == "fine":
        g = 1
    elif u == "cell":
        g = level_chunk_units(volumes)
    elif isinstance(u, int):
        g = u                    # rescale_demand refuses it under exact, naming the volume
    elif k is not None and u.get("key", "cell") == "cell":
        g = k * level_chunk_units(volumes)
    else:
        raise ValueError(f"chunk unit {u!r} does not apply to an LP level: the LP keeps no holder, "
                         f"so its classes are (cell, destination cell) -- use 'cell' or "
                         f"{{'gcd_multiple': k}}")
    tensor = rescale_demand(volumes, g, rounding=policy.rounding)
    padding = sum(int(c[0]) * g - int(round(v[0]))
                  for row_v, row_c in zip(volumes, tensor) for v, c in zip(row_v, row_c) if v[0])
    return Quantized(unit=g, demand=Demand(np.asarray(tensor), volumes=True),
                     rounding=policy.rounding, padding=padding)


def _quantize_collapsed_milp(demand: CollapsedDemand, policy: ChunkPolicy) -> Quantized:
    """A MILP level: {0,1} columns, each a bundle of b identities (milp_routing); under ceil the
    last column of a group holds the remainder (its fill)."""
    from teccl.hierarchy.milp_routing import coarsify_demand_preserving

    pd = coarsify_demand_preserving(demand.fine_tensor, demand.mapping, policy.unit,
                                    relabel=demand.relabel, rounding=policy.rounding)
    return Quantized(unit=pd.b, demand=Demand(np.asarray(pd.tensor)), milp_demand=pd,
                     rounding=policy.rounding, padding=pd.padding)


def apply_unit(topology, unit: int, scale=None):
    """Put `topology` (a CoarseTopology) and its ChunkScale into a `unit`-times larger chunk, and
    return the level's ChunkScale. The topology half of `quantize`: capacities are in chunks/s,
    so they must move with the demand's unit or `capacity * epoch_duration` and the demand end up
    in different units."""
    from teccl.hierarchy.scale import ChunkScale

    root = scale or ChunkScale(bytes_per_chunk=topology.chunk_size, num_chunks=1)
    level = root.coarsen(unit)
    root.assert_conserves(level)
    topology.rescale_to_chunk(unit)
    return level
