"""
What a solve must deliver: "how much data needs to go from where to where".

Everything a user can ask for is a set of TRANSFERS (`Transfer`): "`src` holds these bytes, and every
GPU in `dsts` needs all of them". `dsts` is a set because that is the difference between a collective
that can be copied on the way (AllGather: one transfer, many destinations) and one that cannot
(AllToAll: a transfer per destination). A solve instance gives them in one of two ways:

    InstanceParams.collective    a uniform collective, sized by num_chunks: the shortcut
    InstanceParams.demand_file   a demand file, which writes the transfers down

A demand file (`load_demand`) names node ids of the topology:

    { "name": "allgatherv", "op": "copy",
      "transfers": [ {"src": 0, "dst": ["0-3"], "bytes": 1000},
                     {"src": 2, "dst": ["0-3"], "bytes": 500} ] }

  name       what the collective is called: the schedule's "0-Collective", the XML's `coll`. Free,
             except that a uniform collective's name is taken, and a name in KNOWN_NAMES promises
             that collective's shape, which is checked.
  op         "copy" or "reduce". A reduction's transfer has many `src`, the contributors, and one
             `dst`, the owner that ends with their sum. One op per file: a reduction is solved on
             the reversed topology (teccl/reduction.py), so the two cannot share a solve.
  transfers  `src` and `dst` take an id, or a list of ids and "lo-hi" runs. A set that includes the
             transfer's own GPU also keeps the block there: a buffer slot, no network. One transfer
             per (src, dst). A GPU in no transfer only relays.
  generated_by, _comment   free text, ignored

teccl/demand_gen writes such files for test patterns and applications; nothing here knows of either.

Both ways end in a `Demand`: the tensor ``demand[s][t][c]`` = volume of data identity ``(source s,
chunk c)`` that destination ``t`` requires. The solvers never branch on a collective's name, they
satisfy the tensor. This module is Gurobi-free, so the hierarchy's coarsification and the tests build
demands without a solver.
"""
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

from teccl.input_data import Collective
from teccl.solvers.demand_layout import (ALLGATHER, ALLTOALL, BROADCAST, COLLECTIVE_KIND, COPY,
                                         GATHER, OPS, REDUCE, DemandLayout, has_shape, kind_of,
                                         read_record, write_record)
from teccl.topologies.topology import Topology

# Names a demand file may use only for this (op, shape).
KNOWN_NAMES = {"alltoallv": (COPY, ALLTOALL), "allgatherv": (COPY, ALLGATHER),
               "reduce_scatterv": (REDUCE, ALLGATHER)}
_SHAPE_RULE = {ALLTOALL: "every transfer has one destination",
               ALLGATHER: "every transfer is between one GPU and the same set, all the GPUs taking "
                          "part, that GPU included"}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")


@dataclass(frozen=True)
class Transfer:
    """`src` holds `bytes` bytes that every GPU in `dsts` (ascending) needs. Of a reduction, stored
    as its multicast dual: `src` owns the result and `dsts` contribute to it."""
    src: int
    dsts: Tuple[int, ...]
    bytes: int

    @property
    def network(self) -> bool:
        """Whether any of it leaves `src`."""
        return any(t != self.src for t in self.dsts)


@dataclass(frozen=True)
class DemandRequest:
    """A demand file's content. `transfers` are in (dsts, src) order, which is the order of the
    blocks of the DemandLayout quantized from them (teccl/solvers/quantize.py)."""
    name: str
    op: str
    transfers: Tuple[Transfer, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not _NAME.match(self.name):
            raise ValueError(f"a demand's name must be letters, digits, '_' and '-', starting with a "
                             f"letter, got {self.name!r}")
        if self.name in COLLECTIVE_KIND:
            raise ValueError(f"{self.name!r} is the uniform collective, which InstanceParams.collective "
                             f"asks for; a demand file needs another name"
                             + (f" (e.g. {self.name + 'v'!r})" if self.name + "v" in KNOWN_NAMES
                                else ""))
        if self.op not in OPS:
            raise ValueError(f"a demand's op must be one of {OPS}, got {self.op!r}")
        if not self.transfers:
            raise ValueError("a demand needs at least one transfer")
        ordered = tuple(sorted(self.transfers, key=lambda t: (t.dsts, t.src)))
        for t in ordered:
            if isinstance(t.bytes, bool) or not isinstance(t.bytes, int) or t.bytes <= 0:
                raise ValueError(f"a transfer's bytes must be a positive integer, got {t.bytes!r} for "
                                 f"{write_record(t.src, t.dsts, self.op)}; leave out what is not sent")
        for a, b in zip(ordered, ordered[1:]):
            if (a.src, a.dsts) == (b.src, b.dsts):
                raise ValueError(f"two transfers for {write_record(a.src, a.dsts, self.op)}; add them "
                                 f"up into one")
        object.__setattr__(self, "transfers", ordered)
        if self.name in KNOWN_NAMES:
            op, shape = KNOWN_NAMES[self.name]
            if self.op != op:
                raise ValueError(f"{self.name!r} is a {op}, but the demand's op is {self.op!r}")
            if not has_shape([(t.src, t.dsts) for t in ordered], shape):
                raise ValueError(f"the demand is named {self.name!r}, but its transfers do not have "
                                 f"that shape: {_SHAPE_RULE[shape]}. Fix them or give it another name")

    @property
    def ranks(self) -> Tuple[int, ...]:
        """The GPUs taking part, ascending."""
        return tuple(sorted({n for t in self.transfers for n in (t.src, *t.dsts)}))


def parse_demand(d: Dict[str, Any]) -> DemandRequest:
    """A demand file's JSON object, validated (module docstring)."""
    if not isinstance(d, dict):
        raise ValueError(f"a demand must be a JSON object, got {type(d).__name__}")
    unknown = set(d) - {"name", "op", "transfers", "generated_by", "_comment"}
    missing = {"name", "op", "transfers"} - set(d)
    if unknown or missing:
        raise ValueError(f"a demand has the fields name, op and transfers"
                         + (f"; missing {sorted(missing)}" if missing else "")
                         + (f"; unknown {sorted(unknown)}" if unknown else ""))
    if d["op"] not in OPS:
        raise ValueError(f"a demand's op must be one of {OPS}, got {d['op']!r}")
    if not isinstance(d["transfers"], list):
        raise ValueError("a demand's transfers must be a list")
    transfers = []
    for i, rec in enumerate(d["transfers"]):
        if not isinstance(rec, dict) or set(rec) != {"src", "dst", "bytes"}:
            raise ValueError(f"transfer {i} must have exactly src, dst and bytes, got {rec!r}")
        src, dsts = read_record(rec, d["op"], f"transfer {i}")
        transfers.append(Transfer(src, dsts, rec["bytes"]))
    return DemandRequest(d["name"], d["op"], tuple(transfers))


def load_demand(path: str) -> DemandRequest:
    """The demand file at `path` (relative to the working directory, as topo_file is)."""
    with open(path) as f:
        try:
            return parse_demand(json.load(f))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None


def write_demand(path: str, request: DemandRequest, generated_by: str = "") -> None:
    """`request` as a demand file, one transfer per line."""
    head = {"name": request.name, "op": request.op}
    if generated_by:
        head["generated_by"] = generated_by
    rows = ",\n".join("    " + json.dumps(write_record(t.src, t.dsts, request.op, bytes=t.bytes))
                      for t in request.transfers)
    fields = "".join(f"  {json.dumps(k)}: {json.dumps(v)},\n" for k, v in head.items())
    with open(path, "w") as f:
        f.write("{\n" + fields + '  "transfers": [\n' + rows + "\n  ]\n}\n")


@dataclass(frozen=True, eq=False)
class Demand:
    """What a solve must satisfy, with what its entries MEAN (teccl/docs/reduction_design.md, 3.1).

    `tensor[s][t][c] > 0` relates GPU t to the identity (s, c). Without `combining`, t WANTS a copy
    of (s, c) from s (fan-out: AllGather, Broadcast, AllToAll, Gather). With `combining`, t
    CONTRIBUTES its value of (s, c) to shard (s, c), and the owner s ends with its own value
    combined with every contribution (fan-in: ReduceScatter, Reduce). `volumes` marks a tensor of
    aggregate volumes of distinct data -- the LP's weighted coarse slot -- where a per-identity
    question (does this identity fan out?) has no answer.

    `name` is what the user asked for: a uniform collective's name or the demand file's. `layout`
    says what the chunk labels mean (teccl/solvers/demand_layout.py), and `units` how a demand
    file's bytes became chunks (quantize.RootUnits): the request, the chunk size, the padding; None
    for a uniform collective. A hierarchy level's coarse demand has neither.
    """
    tensor: np.ndarray
    combining: bool = False
    root: Optional[int] = None
    volumes: bool = False
    layout: Optional[DemandLayout] = None
    units: Optional[Any] = None
    name: Optional[str] = None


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
    position is its slot in a uniform collective."""
    n = len(topology.capacity)
    switch = set(topology.switch_indices)
    passive = set(topology.passive_indices)
    return [d for d in range(n) if d not in switch and d not in passive]


def uniform_layout(collective: Collective, topology: Topology, num_chunks: int,
                   root: Optional[int] = None) -> DemandLayout:
    """The layout of a uniform collective whose chunk axis is `num_chunks` wide (chunk_axis), over
    `topology`'s participants. A reducing collective has its dual's layout (build_demand_spec)."""
    kind = kind_of(collective.name.lower())
    return DemandLayout.uniform_from_axis(kind, participants(topology), num_chunks,
                                          root if kind in (GATHER, BROADCAST) else None)


def build_demand_spec(collective: Collective, topology: Topology, num_chunks: int,
                      root: int = 0) -> Demand:
    """A uniform collective as a Demand, `num_chunks` wide on the chunk axis. A reducing collective
    has exactly its dual's tensor: ReduceScatter's is AllGather's (d contributes to shard (s, c) iff
    d would want (s, c)), and Reduce(r)'s is Broadcast(r)'s."""
    layout = uniform_layout(collective, topology, num_chunks, root)
    name = collective.name.lower()
    return Demand(layout.tensor(len(topology.capacity), num_chunks),
                  combining=collective in (Collective.REDUCE_SCATTER, Collective.REDUCE),
                  root=root if kind_of(name) in (GATHER, BROADCAST) else None,
                  layout=layout, name=name)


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
        return num_chunks * len(participants(topology))
    return num_chunks


def explicit_demand(instance, topology: Topology) -> Demand:
    """`instance.demand_file` over `topology`, in chunks of the size `instance.chunk` picks, with
    `topology` put into that chunk size (idempotent)."""
    from teccl.solvers.quantize import MAX_CHUNKS, ByteRequest, ChunkPolicy, quantize

    if instance.collective is not None:
        raise ValueError(f"give collective or demand_file, not both (collective is "
                         f"{instance.collective.name}, demand_file {instance.demand_file})")
    if instance.num_chunks != 1:
        raise ValueError(f"a demand file gives the sizes; leave num_chunks at 1 (got "
                         f"{instance.num_chunks}) and size a chunk with chunk")
    request = load_demand(instance.demand_file)
    gpus = participants(topology)
    absent = sorted(set(request.ranks) - set(gpus))
    if absent:
        raise ValueError(f"{instance.demand_file}: node(s) {absent} are not GPUs of this topology "
                         f"that may take part (a switch, passive, or out of range)")
    chunk = dict(instance.chunk or {})
    max_chunks = chunk.pop("max_chunks", MAX_CHUNKS)
    if isinstance(max_chunks, bool) or not isinstance(max_chunks, int) or max_chunks <= 0:
        raise ValueError(f"chunk.max_chunks must be a positive int, got {max_chunks!r}")
    if chunk:
        policy = ChunkPolicy.from_json(chunk)
    else:
        # The topology's chunk_size AS BUILT, not after a previous call put it into another unit.
        built = getattr(topology, "built_chunk_size", topology.chunk_size)
        policy = ChunkPolicy({"bytes": int(round(built * 1e9))}, "ceil")
    q = quantize(ByteRequest(request, len(topology.capacity), max_chunks), policy)
    if not hasattr(topology, "built_chunk_size"):
        topology.built_chunk_size = topology.chunk_size
    topology.set_chunk_bytes(q.unit)
    return q.demand


def requested_demand(instance, topology: Topology) -> Demand:
    """The demand the user asked for, in the frame the formulation solves (solved_frame): a uniform
    collective's `instance.num_chunks` chunks per (source, destination), or a demand file's bytes.
    The ONE place either becomes a tensor, for flat and hierarchical solves alike.

    A demand file also puts `topology` into the chunk size it was quantized to (explicit_demand).
    That is idempotent, so calling this again on the same topology returns the same demand."""
    if instance.demand_file:
        return solved_frame(instance, explicit_demand(instance, topology))
    if instance.collective is None:
        raise ValueError("the instance asks for nothing: set collective, or demand_file")
    if instance.chunk is not None:
        raise ValueError(f"chunk sizes a demand file's chunks; {instance.collective.name} takes its "
                         f"size from num_chunks and chunk_size")
    num = chunk_axis(instance.collective, topology, instance.num_chunks)
    d = build_demand_spec(instance.collective, topology, num, instance.root)
    return solved_frame(instance, d)
