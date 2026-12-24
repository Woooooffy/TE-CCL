"""
Pure demand-tensor builders, shared by BaseFormulation's demand generators and by the
hierarchical demand coarsification (teccl.hierarchy.abstract.coarsify_demand).

A demand tensor is ``demand[s][t][c]`` = volume of data identity ``(source s, chunk c)`` that
destination ``t`` requires. This is the general "what volume goes from where to where"
representation of a collective; the solvers never branch on collective type, they just satisfy
the tensor. Keeping the builders here -- Gurobi-free -- lets the coarsification and its tests
build demand without constructing a solver model. BaseFormulation just assigns the result.
"""
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np

from teccl.input_data import V_COLLECTIVES, Collective
from teccl.solvers.demand_layout import BROADCAST, GATHER, DemandLayout, kind_of
from teccl.topologies.topology import Topology


@dataclass(frozen=True, eq=False)
class Demand:
    """What a solve must satisfy, with what its entries MEAN (teccl/reduction_design.md, 3.1).

    `tensor[s][t][c] > 0` relates GPU t to the identity (s, c). Without `combining`, t WANTS a copy
    of (s, c) from s (fan-out: AllGather, Broadcast, AllToAll, Gather). With `combining`, t
    CONTRIBUTES its value of (s, c) to shard (s, c), and the owner s ends with its own value
    combined with every contribution (fan-in: ReduceScatter, Reduce). `volumes` marks a tensor of
    aggregate volumes of distinct data -- the LP's weighted coarse slot -- where a per-identity
    question (does this identity fan out?) has no answer.

    `layout` says what the chunk labels mean when they are not a fixed collective's uniform labels
    (a variable-size collective, teccl/solvers/demand_layout.py), and `request` is the byte demand
    it was quantized from (quantize.RootUnits): the requested bytes, the chunk size, the padding.
    Both are None for a fixed-size collective and for a hierarchy level's coarse demand.
    """
    tensor: np.ndarray
    combining: bool = False
    root: Optional[int] = None
    volumes: bool = False
    layout: Optional[DemandLayout] = None
    request: Optional[Any] = None


def fan(d: Demand) -> np.ndarray:
    """[s][c]: how many GPUs receive (or contribute to) identity (s, c)."""
    return (np.asarray(d.tensor) > 0).sum(axis=1)


def has_multicast(d: Demand) -> bool:
    """Whether copying can help: some identity is wanted by at least two GPUs."""
    f = fan(d)
    return not d.volumes and not d.combining and f.size > 0 and int(f.max()) >= 2


def has_reduction(d: Demand) -> bool:
    """Whether an owner must combine values: any contribution at all. A single contributor is
    already a reduction (the owner folds it into its own value), so the threshold is 1, not 2;
    whether contributions can also merge on the way is has_multicast(dual(d))."""
    return not d.volumes and d.combining and bool(np.asarray(d.tensor).any())


def dual(d: Demand) -> Demand:
    """The same tensor read the other way: a reducing demand's multicast dual, solved on the
    transposed topology (and back). The root is kept."""
    return replace(d, combining=not d.combining)


def participants(topology: Topology):
    """GPUs that can source/sink demand: not switch, not passive. Ascending, so a participant's
    position is its layout SLOT (teccl/solvers/demand_layout.py)."""
    n = len(topology.capacity)
    switch = set(topology.switch_indices)
    passive = set(topology.passive_indices)
    return [d for d in range(n) if d not in switch and d not in passive]


_demand_sources = participants


def uniform_layout(collective: Collective, topology: Topology, num_chunks: int,
                   root: Optional[int] = None) -> DemandLayout:
    """The layout of a fixed-size collective whose chunk axis is `num_chunks` wide (chunk_axis),
    over `topology`'s participants. A reducing collective has its dual's layout (build_demand_spec).
    """
    if collective in V_COLLECTIVES:
        raise ValueError(f"{collective.name} has no uniform layout; its demand comes from "
                         f"InstanceParams.demand (demand_input.v_demand)")
    try:
        kind = kind_of(collective.name.lower())
    except ValueError:
        raise ValueError(f"Demand type {collective} is not expected") from None
    return DemandLayout.uniform_from_axis(kind, participants(topology), num_chunks,
                                          root if kind in (GATHER, BROADCAST) else None)


def all_gather_demand(topology: Topology, num_chunks: int) -> np.ndarray:
    """AllGather: every participating GPU's chunks are wanted by every other participating GPU.
    Each source's chunk c is a distinct global identity (the source index distinguishes them)."""
    return uniform_layout(Collective.ALLGATHER, topology, num_chunks).tensor(
        len(topology.capacity), num_chunks)


def all_to_all_demand(topology: Topology, num_chunks: int) -> np.ndarray:
    """AllToAll: each ordered GPU pair (s, t) exchanges distinct data, num_chunks // P chunks of it
    (P participants). The layout interleaves a source's blocks, so chunk c of the block to t is
    label `c * P + slot(t)`: (s, chunk) identifies both endpoints -- unlike AllGather these
    identities are per-destination distinct (no fan-out sharing)."""
    return uniform_layout(Collective.ALLTOALL, topology, num_chunks).tensor(
        len(topology.capacity), num_chunks)


def gather_demand(topology: Topology, num_chunks: int, root: int) -> np.ndarray:
    """Gather: every participating GPU (except root) sends its own distinct data to root."""
    return uniform_layout(Collective.GATHER, topology, num_chunks, root).tensor(
        len(topology.capacity), num_chunks)


def broadcast_demand(topology: Topology, num_chunks: int, root: int) -> np.ndarray:
    """Broadcast: root sends its data to every other participating GPU (all want the same)."""
    return uniform_layout(Collective.BROADCAST, topology, num_chunks, root).tensor(
        len(topology.capacity), num_chunks)


def build_demand_spec(collective: Collective, topology: Topology, num_chunks: int,
                      root: int = 0) -> Demand:
    """The requested collective as a Demand. A reducing collective has exactly its dual's tensor:
    ReduceScatter's is AllGather's (d contributes to shard (s, c) iff d would want (s, c)), and
    Reduce(r)'s is Broadcast(r)'s."""
    if collective == Collective.ALLGATHER:
        return Demand(all_gather_demand(topology, num_chunks))
    if collective == Collective.ALLTOALL:
        return Demand(all_to_all_demand(topology, num_chunks))
    if collective == Collective.GATHER:
        return Demand(gather_demand(topology, num_chunks, root), root=root)
    if collective == Collective.BROADCAST:
        return Demand(broadcast_demand(topology, num_chunks, root), root=root)
    if collective == Collective.REDUCE_SCATTER:
        return Demand(all_gather_demand(topology, num_chunks), combining=True)
    if collective == Collective.REDUCE:
        return Demand(broadcast_demand(topology, num_chunks, root), combining=True, root=root)
    raise ValueError(f"Demand type {collective} is not expected")


def build_demand(collective: Collective, topology: Topology, num_chunks: int,
                 root: int = 0) -> np.ndarray:
    """The tensor of build_demand_spec. Single source of truth for the fine demand, used by
    BaseFormulation and by the hierarchical coarsification/driver/tests."""
    return build_demand_spec(collective, topology, num_chunks, root).tensor


def resolve_demand(instance, topology: Topology) -> Demand:
    """The instance's collective built on `topology`, in the frame the formulation solves.

    `instance.num_chunks` is taken as the CHUNK AXIS width, as build_demand_spec reads it (for
    AllToAll that is per-pair chunks x participants, see requested_demand). Under
    `instance.reduction_dual` a combining demand is returned as its dual, so a formulation never
    sees a combining demand -- and since the dual is the same tensor, it builds exactly the model it
    would build anyway.

    This is the fallback for a formulation constructed without an explicit demand. A solve passes
    its demand explicitly (scheduler.TECCLSolver / solve_on_topology): the user's from
    requested_demand, a hierarchy level's from quantize (teccl/solvers/quantize.py).
    """
    d = build_demand_spec(instance.collective, topology, instance.num_chunks, instance.root)
    return solved_frame(instance, d)


def solved_frame(instance, d: Demand) -> Demand:
    """`d` as the formulation solves it: its multicast dual under `instance.reduction_dual`."""
    if getattr(instance, "reduction_dual", False) and d.combining:
        d = dual(d)
    return d


def chunk_axis(collective: Collective, topology: Topology, num_chunks: int) -> int:
    """The chunk-axis width build_demand_spec needs for `num_chunks` chunks per source per
    destination. AllToAll's axis is per DESTINATION (its layout has num_chunks labels per ordered
    pair, interleaved as `c * P + dst_slot`), so it is num_chunks x the P participating GPUs; every
    other collective uses num_chunks as is."""
    if collective == Collective.ALLTOALL:
        return num_chunks * len(_demand_sources(topology))
    return num_chunks


def requested_demand(instance, topology: Topology) -> Demand:
    """The demand the user asked for: `instance.num_chunks` chunks per (source, destination),
    in the frame the formulation solves (solved_frame). The ONE place a user's num_chunks becomes a
    chunk axis, for flat and hierarchical solves alike.

    A variable-size collective is built from `instance.demand` instead (demand_input.v_demand),
    which also puts `topology` into the chunk size it quantized the bytes to. That is idempotent,
    so calling this again on the same topology returns the same demand."""
    if instance.collective in V_COLLECTIVES:
        from teccl.solvers.demand_input import v_demand
        return solved_frame(instance, v_demand(instance, topology))
    if getattr(instance, "demand", None) is not None:
        raise ValueError(f"InstanceParams.demand is only for a variable-size collective "
                         f"({', '.join(c.name for c in V_COLLECTIVES)}); {instance.collective.name} "
                         f"takes its size from num_chunks")
    num = chunk_axis(instance.collective, topology, instance.num_chunks)
    d = build_demand_spec(instance.collective, topology, num, instance.root)
    return solved_frame(instance, d)
