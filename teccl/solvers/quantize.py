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

A demand file adds a fourth case, the ROOT's bytes -> chunks (`ByteRequest`): its classes are its
transfers, and the unit is a chunk size in bytes.

Policies (`ChunkPolicy.unit`):

    "fine"     unit 1: one identity per chunk (levels only: at the root a byte is no chunk)
    "holder"   MILP: gcd of the (holder node, destination-cell set) class sizes;
               root: gcd of the transfers' bytes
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
from teccl.solvers.demand import Demand, DemandRequest
from teccl.solvers.demand_layout import REDUCE, Block, DemandLayout, write_record

POLICY_NAMES = ("fine", "holder", "cell")
ROUNDINGS = ("exact", "ceil")
# A demand file's network chunks above this are refused: a chunk far too small for the sizes.
MAX_CHUNKS = 65536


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
    """A demand file's request before it has a chunk size, on a topology of `num_nodes` nodes."""
    request: DemandRequest
    num_nodes: int
    max_chunks: int = MAX_CHUNKS


@dataclass(frozen=True, eq=False)
class RootUnits:
    """A demand file's request in chunks: the chunk size, the layout (its blocks are the request's
    transfers, in the same order), and what the rounding cost."""
    unit_bytes: int
    rounding: str
    request: DemandRequest
    layout: DemandLayout

    def padding_bytes(self) -> int:
        """Bytes of padding in what crosses the network, each padded chunk counted once however
        many GPUs receive it."""
        return sum(b.chunks * self.unit_bytes - t.bytes
                   for t, b in zip(self.request.transfers, self.layout.blocks) if t.network)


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
    ByteRequest, `unit` is the chunk size in BYTES and `demand.units` the RootUnits."""
    if isinstance(demand, ByteRequest):
        return _quantize_bytes(demand, policy)
    if isinstance(demand, Demand):
        return _quantize_fine(demand, policy)
    if isinstance(policy.unit, dict) and "bytes" in policy.unit:
        raise ValueError(f"chunk unit {policy.unit!r} is a byte size, which only the root's demand "
                         f"file takes; a level's unit is in identities")
    if isinstance(demand, CollapsedDemand):
        if formulation == Formulation.MILP:
            return _quantize_collapsed_milp(demand, policy)
        return _quantize_collapsed_lp(demand, policy)
    raise TypeError(f"cannot quantize a {type(demand).__name__}")


def _quantize_fine(demand: Demand, policy: ChunkPolicy) -> Quantized:
    """The user's own demand in chunks already: a uniform collective's, or a demand file's after
    _quantize_bytes. Its identities ARE its chunks."""
    if policy.unit not in ("fine", 1):
        raise NotImplementedError(
            f"chunk unit {policy.unit!r} on a solve's own (fine) demand is not implemented yet; "
            f"only 'fine' is")
    return Quantized(unit=1, demand=demand)


def _quantize_bytes(req: ByteRequest, policy: ChunkPolicy) -> Quantized:
    """The root of a solve that reads a demand file: transfers in bytes -> blocks in chunks.

    The CLASSES are the transfers that cross the network. One a GPU only keeps for itself neither
    shapes the unit nor has to divide by it; it is always rounded up (its padding is a local copy's,
    and its labels are dead slots the MILP never builds)."""
    request = req.request
    network = [t for t in request.transfers if t.network]
    if not network:
        raise ValueError("the request has no traffic between different ranks; nothing to schedule")
    gcd = reduce(math.gcd, (t.bytes for t in network))

    u = policy.unit
    if u in ("holder", "cell"):
        unit = gcd
    elif isinstance(u, dict) and "gcd_multiple" in u:
        unit = u["gcd_multiple"] * gcd
    elif isinstance(u, dict) and "bytes" in u:
        unit = u["bytes"]
    else:
        raise ValueError(f"chunk unit {u!r} does not apply to a byte request: use 'holder', "
                         f"{{'gcd_multiple': k}} or {{'bytes': x}}")

    if policy.rounding == "exact":
        bad = [write_record(t.src, t.dsts, request.op, bytes=t.bytes)
               for t in network if t.bytes % unit]
        if bad:
            raise ValueError(
                f"a chunk of {unit} bytes does not divide {len(bad)} transfer(s) under exact "
                f"rounding, e.g. {bad[:5]}; use rounding 'ceil', or unit 'holder' (the gcd, {gcd} "
                f"bytes)")
    chunks = sum(-(-t.bytes // unit) for t in network)
    if chunks > req.max_chunks:
        raise ValueError(
            f"a chunk of {unit} bytes makes {chunks} network chunks, above max_chunks "
            f"{req.max_chunks}; pick a larger chunk (e.g. {{'gcd_multiple': k}}) or raise the guard")
    layout = DemandLayout(Block(t.src, t.dsts, -(-t.bytes // unit)) for t in request.transfers)
    units = RootUnits(unit_bytes=int(unit), rounding=policy.rounding, request=request, layout=layout)
    return Quantized(unit=int(unit),
                     demand=Demand(layout.tensor(req.num_nodes), combining=request.op == REDUCE,
                                   layout=layout, units=units, name=request.name))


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
