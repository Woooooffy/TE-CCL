"""DemandLayout: what a solver chunk label MEANS, shared by the solver and ncclize.

A demand tensor `demand[s][t][c]` names its data identities `(s, c)` by a per-source LABEL c. The
solver never interprets c; the output side must, twice:

  * the hierarchical stitch refines a chunk into Q sub-chunks and must name sub-chunk j of c;
  * ncclize must give every identity a global ADDRESS (the taccl chunk index it builds the
    collective and the XML buffers from) and check that the demand it reads lands where the
    collective says it should.

Both used to hard-code the two label conventions -- AllToAll's dst-major `dst_slot + rep * P`, and
src-major `rep` for the rest -- in five places (flat_schedule._chunk_label and three ncclize
decoders). A layout states the convention once, for any per-pair counts, so variable-size
collectives (teccl/demand_input_design.md) plug into the same decoders.

**Blocks.** A layout is a set of BLOCKS of chunks. AllToAll(V) has one block per ordered pair
(s, t), holding counts[s][t] chunks, the diagonal included (it is s's own copy: labelled, never
sent). The vector kinds (AllGather, Gather, Broadcast) have one block per source, holding
counts[s] chunks. Chunk k of a block is addressed `(s, t, k)`, with t = None for the vector kinds.

**Labels interleave a source's blocks**: chunk 0 of every block, in destination order, then chunk
1 of every block that still has one, and so on. For uniform AllToAll this is exactly today's
`k * P + t`, so the solver's demand tensor -- and therefore every solve -- is bit-for-bit unchanged.
(A send-buffer-offset order, `t * S + k`, would permute the chunk axis, and the MILP's answer with
it.) The order is the layout's to choose because nothing downstream reads a label arithmetically
any more: they all go through `block` / `label` / `address`.

**Addresses are offsets in the concatenated receive buffers.** For AllToAll(V), with A_t the total
received by ranks before t and rdispl(t, s) the chunks t receives from sources before s:

    address(s, t, k) = A_t + rdispl(t, s) + k

and for the vector kinds `address(s, k) = sum of counts before s + k`. Uniform counts S give
`(t * P + s) * S + k` and `s * S + k`, exactly the indices of taccl's alltoall(P).chunk_up(S) and
allgather(P).chunk_up(S). ncclize gives buffer slots in sorted-address order, so each sender's
addresses come out in its send-buffer order and each receiver's in its receive-buffer order.

**Refinement.** `refined(Q)` multiplies every count by Q; chunk k of a block becomes chunks
k * Q .. k * Q + Q - 1. Its addresses are the unrefined ones times Q plus j, and its labels are a
layout of the same kind, so a refined schedule is self-describing: ncclize can lower it without
knowing Q.

Depends on numpy only: ncclize imports it.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ALLTOALL = "alltoall"
ALLGATHER = "allgather"
GATHER = "gather"
BROADCAST = "broadcast"
KINDS = (ALLTOALL, ALLGATHER, GATHER, BROADCAST)
ROOTED = (GATHER, BROADCAST)

# A collective's layout kind, by its schedule name ("0-Collective"). A reducing collective has its
# multicast dual's demand tensor (teccl.solvers.demand.build_demand_spec), hence its layout.
COLLECTIVE_KIND = {"alltoall": ALLTOALL, "alltoallv": ALLTOALL, "allgather": ALLGATHER,
                   "allgatherv": ALLGATHER, "reduce_scatter": ALLGATHER,
                   "reduce_scatterv": ALLGATHER, "gather": GATHER, "broadcast": BROADCAST,
                   "reduce": BROADCAST}


def kind_of(collective_name: str) -> str:
    try:
        return COLLECTIVE_KIND[collective_name]
    except KeyError:
        raise ValueError(f"collective {collective_name!r} has no demand layout; expected one of "
                         f"{sorted(COLLECTIVE_KIND)}") from None


@dataclass(frozen=True, eq=False)
class DemandLayout:
    """See the module docstring. `ranks` are the participating node ids, ascending; a rank's SLOT
    is its position. `counts` is a P x P matrix (AllToAll) or a length-P vector (the vector kinds),
    in chunks, indexed by slot. `root` is a node id, for Gather and Broadcast."""
    kind: str
    ranks: Tuple[int, ...]
    counts: Tuple
    root: Optional[int] = None
    # Derived in __post_init__.
    _slot: Dict[int, int] = field(init=False, repr=False)
    _blocks: Tuple[Tuple[Tuple[Optional[int], int], ...], ...] = field(init=False, repr=False)
    _labels: Tuple[Dict[Tuple[Optional[int], int], int], ...] = field(init=False, repr=False)
    _base: Tuple = field(init=False, repr=False)
    _refined: Dict[int, "DemandLayout"] = field(init=False, repr=False)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown layout kind {self.kind!r}; expected one of {KINDS}")
        ranks = tuple(int(r) for r in self.ranks)
        if list(ranks) != sorted(set(ranks)):
            raise ValueError(f"layout ranks must be distinct and ascending, got {ranks}")
        P = len(ranks)
        counts = np.asarray(self.counts, dtype=np.int64)
        shape = (P, P) if self.kind == ALLTOALL else (P,)
        if counts.shape != shape:
            raise ValueError(f"{self.kind} layout over {P} ranks needs counts of shape {shape}, "
                             f"got {counts.shape}")
        if (counts < 0).any():
            raise ValueError("layout counts must be non-negative")
        if self.kind in ROOTED:
            if self.root not in ranks:
                raise ValueError(f"{self.kind} layout root {self.root} is not a participant")
        elif self.root is not None:
            raise ValueError(f"{self.kind} layout takes no root")
        set_ = object.__setattr__
        set_(self, "ranks", ranks)
        set_(self, "counts", tuple(map(tuple, counts.tolist())) if self.kind == ALLTOALL
             else tuple(counts.tolist()))
        set_(self, "_slot", {r: i for i, r in enumerate(ranks)})
        set_(self, "_refined", {})

        blocks, labels = [], []
        for s in range(P):
            if self.kind == ALLTOALL:
                row = counts[s]
                order = [(t, k) for k in range(int(row.max(initial=0))) for t in range(P)
                         if k < row[t]]
            else:
                order = [(None, k) for k in range(int(counts[s]))]
            blocks.append(tuple(order))
            labels.append({b: i for i, b in enumerate(order)})
        set_(self, "_blocks", tuple(blocks))
        set_(self, "_labels", tuple(labels))

        if self.kind == ALLTOALL:
            # base[s][t] = A_t + rdispl(t, s): the address of chunk 0 of block (s, t).
            received = counts.sum(axis=0)                       # per destination slot
            A = np.concatenate(([0], np.cumsum(received)[:-1]))
            rdispl = np.cumsum(counts, axis=0) - counts         # rdispl[s][t]
            set_(self, "_base", tuple(map(tuple, (A[None, :] + rdispl).tolist())))
        else:
            set_(self, "_base", tuple(np.concatenate(([0], np.cumsum(counts)[:-1])).tolist()))

    # -- construction ------------------------------------------------------------------------
    @classmethod
    def uniform(cls, kind: str, ranks: Sequence[int], chunks: int,
                root: Optional[int] = None) -> "DemandLayout":
        """`chunks` per block: per ordered pair (diagonal included) for AllToAll, per source for the
        vector kinds -- the layout today's fixed-size collectives have."""
        P = len(ranks)
        counts = [[chunks] * P for _ in range(P)] if kind == ALLTOALL else [chunks] * P
        return cls(kind, tuple(sorted(ranks)), counts, root)

    @classmethod
    def uniform_from_axis(cls, kind: str, ranks: Sequence[int], axis: int,
                          root: Optional[int] = None) -> "DemandLayout":
        """The uniform layout whose label axis is `axis` wide. Labels of uniform AllToAll run to
        chunks * P, so `axis // P` chunks per pair; the vector kinds use the axis as is. This is how
        a fixed-size collective's demand (built with a chunk-axis width) and a schedule (read back
        with only its largest label) recover their layout."""
        if kind == ALLTOALL:
            return cls.uniform(kind, ranks, axis // len(ranks) if ranks else 0, root)
        return cls.uniform(kind, ranks, axis, root)

    @classmethod
    def uniform_from_max_label(cls, kind: str, ranks: Sequence[int], max_label: int,
                               root: Optional[int] = None) -> "DemandLayout":
        """The smallest uniform layout with a label `max_label`: how ncclize recovers a fixed-size
        collective's layout from a schedule, which names only the labels it uses."""
        if kind == ALLTOALL:
            return cls.uniform(kind, ranks, max_label // len(ranks) + 1, root)
        return cls.uniform(kind, ranks, max_label + 1, root)

    def refined(self, Q: int) -> "DemandLayout":
        """Every chunk split into Q sub-chunks (module docstring, Refinement)."""
        if Q < 1:
            raise ValueError(f"refinement must be a positive integer, got {Q}")
        if Q == 1:
            return self
        if Q not in self._refined:
            self._refined[Q] = DemandLayout(self.kind, self.ranks, np.asarray(self.counts) * Q,
                                            self.root)
        return self._refined[Q]

    # -- queries -----------------------------------------------------------------------------
    @property
    def num_ranks(self) -> int:
        return len(self.ranks)

    @property
    def uniform_chunks(self) -> int:
        """The one count every block has -- the chunk_up factor of a fixed-size collective's
        schedule. Raises for a layout whose blocks differ in size."""
        flat = set(np.asarray(self.counts).ravel().tolist())
        if len(flat) != 1:
            raise ValueError(f"this {self.kind} layout's blocks are not of one size ({sorted(flat)})")
        return flat.pop()

    def slot(self, rank: int) -> int:
        try:
            return self._slot[rank]
        except KeyError:
            raise KeyError(f"node {rank} is not a participant of this layout "
                           f"(participants {self.ranks})") from None

    def width(self) -> int:
        """The label axis: the most labels any source has."""
        return max((len(b) for b in self._blocks), default=0)

    def num_labels(self, s: int) -> int:
        return len(self._blocks[self.slot(s)])

    def num_addresses(self) -> int:
        """Every chunk of every block, the diagonal included: the size of the global index space."""
        return int(np.asarray(self.counts).sum())

    def block(self, s: int, label: int) -> Tuple[Optional[int], int]:
        """(t, k): the label's block (t a node id; None for the vector kinds) and its offset in it."""
        blocks = self._blocks[self.slot(s)]
        if not 0 <= label < len(blocks):
            raise ValueError(f"label {label} is outside source {s}'s {len(blocks)} labels")
        t, k = blocks[label]
        return (None if t is None else self.ranks[t]), k

    def label(self, s: int, t: Optional[int], k: int) -> int:
        """The inverse of `block`."""
        key = (None if t is None else self.slot(t), k)
        try:
            return self._labels[self.slot(s)][key]
        except KeyError:
            raise ValueError(f"source {s} has no chunk {k} in block {t}") from None

    def address(self, s: int, label: int) -> int:
        """The global chunk index (module docstring, Addresses)."""
        t, k = self.block(s, label)
        si = self.slot(s)
        if self.kind == ALLTOALL:
            return self._base[si][self.slot(t)] + k
        return self._base[si] + k

    def destinations(self, s: int, label: int) -> Tuple[int, ...]:
        """The node ids that want (s, label). Empty for s's own diagonal block and, in a rooted
        collective, for the sources that are not sending (Broadcast's non-roots, Gather's root)."""
        t, _k = self.block(s, label)
        if self.kind == ALLTOALL:
            return () if t == s else (t,)
        if self.kind == ALLGATHER:
            return tuple(r for r in self.ranks if r != s)
        if self.kind == GATHER:
            return () if s == self.root else (self.root,)
        return tuple(r for r in self.ranks if r != s) if s == self.root else ()     # BROADCAST

    def refine_label(self, s: int, label: int, j: int, Q: int) -> int:
        """Sub-chunk j of `label`, as a label of `refined(Q)`."""
        if not 0 <= j < Q:
            raise ValueError(f"sub-chunk {j} is outside a refinement of {Q}")
        t, k = self.block(s, label)
        return self.refined(Q).label(s, t, k * Q + j)

    def send_chunks(self, s: int, network_only: bool = False) -> int:
        """Chunks s sends: its send buffer (diagonal included), or only what crosses the network."""
        si = self.slot(s)
        if self.kind == ALLTOALL:
            row = self.counts[si]
            return sum(row) - (row[si] if network_only else 0)
        dests = len(self.destinations(s, 0)) if self.counts[si] else 0
        return self.counts[si] * (dests if network_only else 1)

    def recv_chunks(self, t: int, network_only: bool = False) -> int:
        """Chunks t receives: its receive buffer (its own block included), or only from others."""
        ti = self.slot(t)
        if self.kind == ALLTOALL:
            col = [row[ti] for row in self.counts]
            return sum(col) - (col[ti] if network_only else 0)
        return sum(self.counts[si] for si, s in enumerate(self.ranks)
                   if self.counts[si] and (t in self.destinations(s, 0)
                                           or (not network_only and s == t)))

    def to_json(self) -> Dict:
        out = {"kind": self.kind, "ranks": list(self.ranks),
               "counts": [list(r) for r in self.counts] if self.kind == ALLTOALL
               else list(self.counts)}
        if self.root is not None:
            out["root"] = self.root
        return out

    @classmethod
    def from_json(cls, d: Dict) -> "DemandLayout":
        unknown = set(d) - {"kind", "ranks", "counts", "root"}
        if unknown:
            raise ValueError(f"unknown layout field(s) {sorted(unknown)}")
        return cls(d["kind"], tuple(d["ranks"]), d["counts"], d.get("root"))

    def tensor(self, num_nodes: int, width: Optional[int] = None) -> np.ndarray:
        """demand[s][t][label] = 1 for every destination of every label, int32, `width` labels
        wide (default: the layout's own width)."""
        W = self.width() if width is None else width
        if W < self.width():
            raise ValueError(f"a tensor {W} labels wide cannot hold this layout's {self.width()}")
        demand = np.zeros((num_nodes, num_nodes, W), dtype=np.int32)
        for s in self.ranks:
            for label in range(self.num_labels(s)):
                for t in self.destinations(s, label):
                    demand[s][t][label] = 1
        return demand


def uniform_layout_of(kind: str, ranks: Sequence[int], tensor) -> DemandLayout:
    """The uniform layout that built `tensor` (a fixed-size collective's demand over `ranks`), with
    a rooted kind's root read off the tensor. Raises if no uniform layout of `kind` reproduces the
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
