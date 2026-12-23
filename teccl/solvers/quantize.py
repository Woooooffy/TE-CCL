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

Policies (`ChunkPolicy.unit`):

    "fine"     unit 1: one identity per chunk
    "holder"   MILP: gcd of the (holder node, destination-cell set) class sizes
    "cell"     MILP: gcd of the (cell, destination-cell set) class sizes;
               LP:   gcd of the (cell, destination cell) volumes -- the LP cannot copy, so each
                     destination cell is its own commodity (this is abstract.level_chunk_units)
    int b      b identities per chunk; must divide every class (MILP: every holder class, else
               every cell class, exactly as milp_chunking=int always has)

Rounding is "exact" only for now: a unit that does not divide a class is an error, never a silent
padding. "ceil" (a partially filled last unit) is a later phase (teccl/demand_input_design.md §5.3).
"""
from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np

from teccl.input_data import Formulation
from teccl.solvers.demand import Demand

POLICY_NAMES = ("fine", "holder", "cell")
ROUNDINGS = ("exact",)


@dataclass(frozen=True)
class ChunkPolicy:
    """How a solve picks its chunk unit; see the module docstring."""
    unit: Union[str, int] = "fine"
    rounding: str = "exact"

    def __post_init__(self) -> None:
        u = self.unit
        if not (u in POLICY_NAMES or (isinstance(u, int) and not isinstance(u, bool) and u > 0)):
            raise ValueError(f"chunk unit must be one of {POLICY_NAMES} or a positive int, "
                             f"got {u!r}")
        if self.rounding not in ROUNDINGS:
            raise ValueError(f"chunk rounding must be one of {ROUNDINGS}, got {self.rounding!r}")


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
    """
    unit: int
    demand: Demand
    milp_demand: Optional[Any] = None


def quantize(demand: Union[Demand, CollapsedDemand], policy: ChunkPolicy,
             formulation: Optional[Formulation] = None) -> Quantized:
    """Express `demand` in the unit `policy` picks for `formulation`. See the module docstring.
    `formulation` decides a level's classes; a solve's own (fine) demand does not need it."""
    if isinstance(demand, Demand):
        return _quantize_fine(demand, policy)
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


def _quantize_collapsed_lp(demand: CollapsedDemand, policy: ChunkPolicy) -> Quantized:
    """An LP level: one weighted slot per (cell, destination cell), in units of g identities."""
    from teccl.hierarchy.abstract import coarsify_demand, level_chunk_units, rescale_demand

    volumes = coarsify_demand(demand.fine_tensor, demand.mapping)
    if policy.unit == "fine":
        g = 1
    elif policy.unit == "cell":
        g = level_chunk_units(volumes)
    elif isinstance(policy.unit, int):
        g = policy.unit          # rescale_demand refuses it, naming the volume, unless it divides
    else:
        raise ValueError(f"chunk unit {policy.unit!r} does not apply to an LP level: the LP keeps "
                         f"no holder, so its classes are (cell, destination cell) -- use 'cell'")
    tensor = rescale_demand(volumes, g)
    return Quantized(unit=g, demand=Demand(np.asarray(tensor), volumes=True))


def _quantize_collapsed_milp(demand: CollapsedDemand, policy: ChunkPolicy) -> Quantized:
    """A MILP level: {0,1} columns, each a bundle of b identities (milp_routing)."""
    from teccl.hierarchy.milp_routing import coarsify_demand_preserving

    pd = coarsify_demand_preserving(demand.fine_tensor, demand.mapping, policy.unit,
                                    relabel=demand.relabel)
    return Quantized(unit=pd.b, demand=Demand(np.asarray(pd.tensor)), milp_demand=pd)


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
