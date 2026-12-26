"""DemandLayout: what a solver chunk label MEANS, shared by the solver and ncclize.

A demand tensor `demand[s][t][c]` names its data identities `(s, c)` by a per-source LABEL c. The
solver never interprets c; the output side must, twice:

  * the hierarchical stitch refines a chunk into Q sub-chunks and must name sub-chunk j of c;
  * ncclize must give every identity a global ADDRESS (the taccl chunk index it builds the
    collective and the XML buffers from) and check that the demand it reads lands where the
    collective says it should.

**Blocks.** A layout is a set of BLOCKS (`Block`): "`src` holds these `chunks` chunks, and every GPU
in `dsts` ends with all of them". `src` itself may be in `dsts`: the block is then also kept locally,
which takes a buffer slot and no network. That one form covers every collective:

    AllToAll(V)    (s, {t}) for every pair; (s, {s}) is s's own copy
    AllGather(V)   (s, everyone)
    Gather         (s, {root}),   Broadcast   (root, everyone)

and any other demand a user writes down (teccl/solvers/demand.py). A reduction is stored as its
multicast dual, like everything else about it (teccl/reduction.py): `src` owns the shard and `dsts`
are the GPUs that contribute to it.

**Labels interleave a source's blocks**: chunk 0 of every block, blocks in `dsts` order, then chunk 1
of every block that still has one, and so on. For uniform AllToAll this is `k * P + t`. The order is
the layout's to choose because nothing downstream reads a label arithmetically: they all go through
`block` / `address` / `refine_label`.

**Addresses number the blocks' chunks consecutively, blocks in (dsts, src) order.** For AllToAll(V)
that is the concatenated receive buffers, and for AllGather(V) the gathered buffer; uniform blocks of
S chunks give exactly the indices of taccl's alltoall(P).chunk_up(S) and allgather(P).chunk_up(S).
ncclize gives buffer slots in sorted-address order, so a rank's input buffer is its blocks in `dsts`
order (AllToAll: by destination) and its output buffer is what it receives, by (dsts, src)
(AllToAll and AllGather: by source).

**Refinement.** `refined(Q)` multiplies every count by Q; chunk k of a block becomes chunks
k * Q .. k * Q + Q - 1. Its addresses are the unrefined ones times Q plus j, so a refined schedule is
self-describing: ncclize can lower it without knowing Q.

Depends on numpy and teccl/node_ids.py only: ncclize imports it.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from teccl.node_ids import compact_index_list, expand_index_list

ALLTOALL = "alltoall"
ALLGATHER = "allgather"
GATHER = "gather"
BROADCAST = "broadcast"
KINDS = (ALLTOALL, ALLGATHER, GATHER, BROADCAST)
ROOTED = (GATHER, BROADCAST)

COPY, REDUCE = "copy", "reduce"
OPS = (COPY, REDUCE)

# The uniform collectives by name, and the kind whose blocks each one has. A reducing collective has
# its multicast dual's (teccl.solvers.demand.build_demand_spec).
COLLECTIVE_KIND = {"alltoall": ALLTOALL, "allgather": ALLGATHER, "reduce_scatter": ALLGATHER,
                   "gather": GATHER, "broadcast": BROADCAST, "reduce": BROADCAST}


def kind_of(collective_name: str) -> str:
    try:
        return COLLECTIVE_KIND[collective_name]
    except KeyError:
        raise ValueError(f"{collective_name!r} is not a uniform collective; expected one of "
                         f"{sorted(COLLECTIVE_KIND)}") from None


@dataclass(frozen=True)
class Block:
    """`src` holds `chunks` chunks that every GPU in `dsts` (ascending node ids) ends with."""
    src: int
    dsts: Tuple[int, ...]
    chunks: int

    @property
    def receivers(self) -> Tuple[int, ...]:
        """Who must be sent it: `dsts` without `src`, whose copy is local."""
        return tuple(t for t in self.dsts if t != self.src)


def has_shape(pairs: Sequence[Tuple[int, Tuple[int, ...]]], shape: str) -> bool:
    """Whether these (src, dsts) pairs are ALLTOALL's shape, one destination each, or ALLGATHER's,
    every pair's `dsts` being every GPU that appears, its source included. (One lone GPU is both.)"""
    if shape == ALLTOALL:
        return all(len(dsts) == 1 for _src, dsts in pairs)
    everyone = tuple(sorted({n for src, dsts in pairs for n in (src, *dsts)}))
    return all(dsts == everyone for _src, dsts in pairs)


def pairs_of(kind: str, ranks: Sequence[int], root: Optional[int] = None
             ) -> List[Tuple[int, Tuple[int, ...]]]:
    """The (src, dsts) of every block of a uniform collective of `kind` over `ranks`."""
    everyone = tuple(sorted(int(r) for r in ranks))
    if kind not in KINDS:
        raise ValueError(f"unknown collective kind {kind!r}; expected one of {KINDS}")
    if kind in ROOTED:
        if root not in everyone:
            raise ValueError(f"{kind} root {root} is not a participant")
        if kind == BROADCAST:
            return [(root, everyone)]
        return [(s, (root,)) for s in everyone]
    if root is not None:
        raise ValueError(f"{kind} takes no root")
    if kind == ALLTOALL:
        return [(s, (t,)) for t in everyone for s in everyone]
    return [(s, everyone) for s in everyone]


class DemandLayout:
    """See the module docstring. `blocks` are in address order; `ranks` are the node ids that hold
    or want something, ascending."""

    def __init__(self, blocks: Iterable[Block]):
        self.blocks: Tuple[Block, ...] = tuple(sorted(blocks, key=lambda b: (b.dsts, b.src)))
        for b in self.blocks:
            if not b.dsts or list(b.dsts) != sorted(set(b.dsts)):
                raise ValueError(f"a block's destinations must be distinct and ascending, at least "
                                 f"one, got {b.dsts}")
            if b.chunks < 0:
                raise ValueError(f"a block's chunk count must be non-negative, got {b.chunks}")
        for a, b in zip(self.blocks, self.blocks[1:]):
            if (a.src, a.dsts) == (b.src, b.dsts):
                raise ValueError(f"two blocks from {a.src} to {a.dsts}")
        self.ranks: Tuple[int, ...] = tuple(sorted({n for b in self.blocks
                                                    for n in (b.src, *b.dsts)}))
        counts = [b.chunks for b in self.blocks]
        self._base = (np.cumsum([0] + counts)[:-1]).tolist()
        self._receivers = [b.receivers for b in self.blocks]
        # Per source, its labels in order: (block index, chunk offset); and the inverse.
        mine: Dict[int, List[int]] = {r: [] for r in self.ranks}
        for i, b in enumerate(self.blocks):
            mine[b.src].append(i)
        self._labels: Dict[int, List[Tuple[int, int]]] = {
            s: [(i, k) for k in range(max((counts[i] for i in own), default=0))
                for i in own if k < counts[i]]
            for s, own in mine.items()}
        self._label_of = {s: {b: label for label, b in enumerate(labels)}
                          for s, labels in self._labels.items()}
        self._refined: Dict[int, "DemandLayout"] = {}

    def __eq__(self, other) -> bool:
        return isinstance(other, DemandLayout) and self.blocks == other.blocks

    def __hash__(self) -> int:
        return hash(self.blocks)

    def __repr__(self) -> str:
        return (f"DemandLayout({len(self.blocks)} blocks, {self.num_addresses()} chunks, "
                f"{len(self.ranks)} ranks)")

    # -- construction ------------------------------------------------------------------------
    @classmethod
    def uniform(cls, kind: str, ranks: Sequence[int], chunks: int,
                root: Optional[int] = None) -> "DemandLayout":
        """`chunks` per block of a uniform collective: per ordered pair (a rank's own block
        included) for AllToAll, per source for the rest."""
        return cls(Block(s, dsts, chunks) for s, dsts in pairs_of(kind, ranks, root))

    @classmethod
    def uniform_from_axis(cls, kind: str, ranks: Sequence[int], axis: int,
                          root: Optional[int] = None) -> "DemandLayout":
        """The uniform layout whose label axis is `axis` wide: `axis // P` chunks per pair for
        AllToAll, whose labels run to chunks * P; the axis as is for the rest."""
        chunks = (axis // len(ranks) if ranks else 0) if kind == ALLTOALL else axis
        return cls.uniform(kind, ranks, chunks, root)

    @classmethod
    def uniform_from_max_label(cls, kind: str, ranks: Sequence[int], max_label: int,
                               root: Optional[int] = None) -> "DemandLayout":
        """The smallest uniform layout with a label `max_label`: how ncclize recovers a uniform
        collective's layout from a schedule, which names only the labels it uses."""
        chunks = max_label // len(ranks) + 1 if kind == ALLTOALL else max_label + 1
        return cls.uniform(kind, ranks, chunks, root)

    def refined(self, Q: int) -> "DemandLayout":
        """Every chunk split into Q sub-chunks (module docstring, Refinement)."""
        if Q < 1:
            raise ValueError(f"refinement must be a positive integer, got {Q}")
        if Q == 1:
            return self
        if Q not in self._refined:
            self._refined[Q] = DemandLayout(Block(b.src, b.dsts, b.chunks * Q)
                                            for b in self.blocks)
        return self._refined[Q]

    # -- queries -----------------------------------------------------------------------------
    def shape(self) -> Optional[str]:
        """ALLTOALL or ALLGATHER if the blocks have that shape (has_shape), else None: the two
        shapes ncclize has a buffer convention for."""
        pairs = [(b.src, b.dsts) for b in self.blocks]
        return next((s for s in (ALLTOALL, ALLGATHER) if has_shape(pairs, s)), None)

    def _of(self, s: int) -> List[Tuple[int, int]]:
        try:
            return self._labels[s]
        except KeyError:
            raise KeyError(f"node {s} is not a participant of this layout "
                           f"(participants {self.ranks})") from None

    def _at(self, s: int, label: int) -> Tuple[int, int]:
        labels = self._of(s)
        if not 0 <= label < len(labels):
            raise ValueError(f"label {label} is outside source {s}'s {len(labels)} labels")
        return labels[label]

    def width(self) -> int:
        """The label axis: the most labels any source has."""
        return max(map(len, self._labels.values()), default=0)

    def num_labels(self, s: int) -> int:
        return len(self._of(s))

    def num_addresses(self) -> int:
        """Every chunk of every block, the local ones included."""
        return sum(b.chunks for b in self.blocks)

    def block(self, s: int, label: int) -> Tuple[Block, int]:
        """The label's block and the chunk's offset in it."""
        i, k = self._at(s, label)
        return self.blocks[i], k

    def address(self, s: int, label: int) -> int:
        """The global chunk index (module docstring, Addresses)."""
        i, k = self._at(s, label)
        return self._base[i] + k

    def destinations(self, s: int, label: int) -> Tuple[int, ...]:
        """The node ids (s, label) must be sent to; empty for a block s only keeps."""
        return self._receivers[self._at(s, label)[0]]

    def refine_label(self, s: int, label: int, j: int, Q: int) -> int:
        """Sub-chunk j of `label`, as a label of `refined(Q)`."""
        if not 0 <= j < Q:
            raise ValueError(f"sub-chunk {j} is outside a refinement of {Q}")
        i, k = self._at(s, label)
        return self.refined(Q)._label_of[s][(i, k * Q + j)]

    def tensor(self, num_nodes: int, width: Optional[int] = None) -> np.ndarray:
        """demand[s][t][label] = 1 for every destination of every label, int32, `width` labels
        wide (default: the layout's own width)."""
        W = self.width() if width is None else width
        if W < self.width():
            raise ValueError(f"a tensor {W} labels wide cannot hold this layout's {self.width()}")
        demand = np.zeros((num_nodes, num_nodes, W), dtype=np.int32)
        for s, labels in self._labels.items():
            for label, (i, _k) in enumerate(labels):
                for t in self._receivers[i]:
                    demand[s][t][label] = 1
        return demand


# --- records as JSON -------------------------------------------------------------------------------
#
# A demand file (teccl/solvers/demand.py) and a schedule's "12-Demand" section write a block the same
# way, {"src": ..., "dst": ..., <sizes>}, in the direction the data moves: a copy goes from one `src`
# to a set `dst`, a reduction from a set `src` (the contributors) to one `dst` (the owner).

def write_record(src: int, dsts: Sequence[int], op: str, **sizes) -> Dict[str, Any]:
    """One transfer as JSON. A single id is a bare int, a set a list with its runs abbreviated."""
    ids = dsts[0] if len(dsts) == 1 else compact_index_list(dsts)
    ends = {"src": src, "dst": ids} if op == COPY else {"src": ids, "dst": src}
    return {**ends, **sizes}


def read_record(d: Dict[str, Any], op: str, where: str = "transfer") -> Tuple[int, Tuple[int, ...]]:
    """(src, dsts) of a JSON transfer, in the layout's orientation (a reduction's owner is `src`)."""
    one, many = ("src", "dst") if op == COPY else ("dst", "src")
    single = expand_index_list([d[one]] if not isinstance(d[one], list) else d[one],
                               f"{where} {one!r}")
    if len(single) != 1:
        raise ValueError(f"{where}: a {op}'s {one!r} is one GPU, got {d[one]!r}")
    ids = expand_index_list(d[many] if isinstance(d[many], list) else [d[many]],
                            f"{where} {many!r}")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{where}: {many!r} must name distinct GPUs, at least one, got {d[many]!r}")
    return single[0], tuple(sorted(ids))


def section_layout(section: Dict[str, Any]) -> DemandLayout:
    """The layout of a schedule's "12-Demand" section, before its sub-chunk refinement."""
    if "transfers" not in section:
        raise ValueError('this schedule\'s "12-Demand" section predates demand files; convert it with '
                         '"python -m teccl.demand_gen upgrade-schedule <schedule.json>"')
    return DemandLayout(Block(*read_record(t, section["op"]), int(t["chunks"]))
                        for t in section["transfers"])


def uniform_layout_of(kind: str, ranks: Sequence[int], tensor) -> DemandLayout:
    """The uniform layout that built `tensor` (a uniform collective's demand over `ranks`), with a
    rooted kind's root read off the tensor. Raises if no uniform layout of `kind` reproduces the
    tensor exactly: a label would then be decoded under a convention its demand does not follow."""
    tensor = np.asarray(tensor)
    root = None
    if kind in ROOTED:
        axis = 1 if kind == GATHER else 0       # Gather's root receives, Broadcast's sends
        other = (0, 2) if axis == 1 else (1, 2)
        ends = np.flatnonzero(tensor.any(axis=other)).tolist()
        if len(ends) > 1:
            raise ValueError(f"a {kind} demand has one root, but nodes {ends} all "
                             f"{'receive' if kind == GATHER else 'send'}")
        root = ends[0] if ends else sorted(ranks)[0]
    layout = DemandLayout.uniform_from_axis(kind, ranks, tensor.shape[2], root)
    if not np.array_equal(layout.tensor(tensor.shape[0], tensor.shape[2]), tensor != 0):
        raise ValueError(
            f"the demand is not a uniform {kind} over participants {tuple(sorted(ranks))} with a "
            f"{tensor.shape[2]}-wide chunk axis, so its labels cannot be decoded as one")
    return layout
