# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass
class Chunk:
    precondition: set
    postcondition: set
    address: int

@dataclass
class Rank:
    precondition: set
    postcondition: set
    id: int

class Collective:
    def __init__(self, name, num_nodes, chunks, ranks=None, triggers = {}):
        self.name = name
        self.num_nodes = num_nodes
        assert ranks is not None
        assert len(ranks) == num_nodes
        self.num_chunks = len(chunks)
        self._chunks = chunks
        self._ranks = ranks
        self._triggers = triggers

        self.is_combining = False
        addresses_seen = set()
        for chunk in self._chunks:
            if chunk.address in addresses_seen:
                self.is_combining = True
            addresses_seen.add(chunk.address)
        self.num_addresses = len(addresses_seen)

    def ranks(self):
        return range(self.num_nodes)

    def chunks(self):
        return range(len(self._chunks))

    def precondition(self, rank, chunk):
        return rank in self._chunks[chunk].precondition

    def postcondition(self, rank, chunk):
        return rank in self._chunks[chunk].postcondition

    def address(self, chunk):
        return self._chunks[chunk].address

    def trigger(self, rank, chunk):
        if (rank, chunk) in self._triggers:
            return self._triggers[(rank, chunk)]
        else:
            return None

    def pre_rank(self, chunk):
        return self._chunks[chunk].precondition

    def post_rank(self, chunk):
        return self._chunks[chunk].postcondition

    def pre_chunk(self, rank):
        return self._ranks[rank].precondition

    def post_chunk(self, rank):
        return self._ranks[rank].postcondition

    def has_triggers(self):
        return len(self._triggers) > 0

    def chunk_up(self, div):
        if div < 1:
            raise ValueError('Divisor must be greater or equal to one (and one is a no-op).')
        if div == 1:
            return self

        def remap(addr, i):
            return addr * div + i

        new_chunks = []
        new_ranks = []
        for chunk in self._chunks:
            for i in range(div):
                new_chunks.append(Chunk(chunk.precondition, chunk.postcondition, remap(chunk.address, i)))
        for rank in self._ranks:
            new_rank_precondition = set(remap(chunk, i) for i in range(div) for chunk in rank.precondition)
            new_rank_postcondition = set(remap(chunk, i) for i in range(div) for chunk in rank.postcondition)
            new_ranks.append(Rank(new_rank_precondition, new_rank_postcondition, rank))

        name = f'{self.name},chunks={div}'
        return Collective(name, self.num_nodes, new_chunks, new_ranks)

    def __str__(self):
        collstr = "{}\n \t num_nodes: {}\n \t num_chunks: {}".format(self.name, self.num_nodes, self.num_chunks)
        return collstr

def build_collective(name, num_nodes, num_chunks, precondition, postcondition, address = lambda c: c, trigger = lambda r, c: None):
    chunks = []
    ranks = []
    for chunk in range(num_chunks):
        chunk_precondition = set(rank for rank in range(num_nodes) if precondition(rank, chunk))
        chunk_postcondition = set(rank for rank in range(num_nodes) if postcondition(rank, chunk))
        chunk_address = address(chunk)
        chunks.append(Chunk(chunk_precondition, chunk_postcondition, chunk_address))
    for rank in range(num_nodes):
        rank_precondition = set(chunk for chunk in range(num_chunks) if precondition(rank, chunk))
        rank_postcondition = set(chunk for chunk in range(num_chunks) if postcondition(rank, chunk))
        ranks.append(Rank(rank_precondition, rank_postcondition, rank))
    triggers = {(rank, chunk): trigger(rank, chunk) for rank in range(num_nodes) for chunk in range(num_chunks) if trigger(rank, chunk) != None}
    return Collective(name, num_nodes, chunks, ranks, triggers)

# Common pre- and postconditions
def _scattered(num_nodes, chunks = 1):
    def cond(rank, chunk):
        return rank == (chunk // chunks) % num_nodes
    return cond

def _transpose(num_nodes):
    def cond(rank, chunk):
        return rank == chunk // num_nodes
    return cond

def _all(rank, chunk):
    return True

def _root(root):
    def cond(rank, chunk):
        return rank == root
    return cond

# Non-combining collectives

def broadcast(num_nodes, root):
    return build_collective(f'Broadcast(n={num_nodes},root={root})', num_nodes, 1, _root(root), _all)

def scatter(num_nodes, root):
    return build_collective(f'Scatter(n={num_nodes},root={root})', num_nodes, num_nodes, _root(root), _scattered(num_nodes))

def gather(num_nodes, root):
    return build_collective(f'Gather(n={num_nodes},root={root})', num_nodes, num_nodes, _scattered(num_nodes), _root(root))

def allgather(num_nodes):
    return build_collective(f'Allgather(n={num_nodes})', num_nodes, num_nodes, _scattered(num_nodes), _all)

def alltoall(num_nodes):
    return build_collective(f'Alltoall(n={num_nodes})', num_nodes, num_nodes * num_nodes, _scattered(num_nodes), _transpose(num_nodes))

# Partial-participation variants: `num_nodes` ranks EXIST (so any of them may relay, and rank
# ids keep their original topology GPU indices), but only `participants` contribute and receive
# collective data. A rank outside `participants` satisfies neither condition, so build_collective
# gives it empty pre/postcondition sets -- it owns nothing, which is exactly what a relay-only
# GPU is. With participants == range(num_nodes) these reduce EXACTLY to alltoall/allgather above
# (_scattered(N) is `rank == chunk % N` and _transpose(N) is `rank == chunk // N`).
def _slots(participants):
    return {rank: index for index, rank in enumerate(participants)}

def alltoall_subset(num_nodes, participants):
    slot = _slots(participants)
    P = len(participants)
    def precondition(rank, chunk):
        return rank in slot and slot[rank] == chunk % P
    def postcondition(rank, chunk):
        return rank in slot and slot[rank] == chunk // P
    return build_collective(f'Alltoall(n={num_nodes},p={P})', num_nodes, P * P,
                            precondition, postcondition)

def allgather_subset(num_nodes, participants):
    slot = _slots(participants)
    P = len(participants)
    def precondition(rank, chunk):
        return rank in slot and slot[rank] == chunk
    def postcondition(rank, chunk):
        return rank in slot
    return build_collective(f'Allgather(n={num_nodes},p={P})', num_nodes, P,
                            precondition, postcondition)

# Collectives built from a chunk LAYOUT (teccl/solvers/demand_layout.py): one base chunk per
# layout ADDRESS, so blocks may differ in size -- what a demand file asks for, where chunk_up() of a
# per-rank collective cannot express it. The layout's addresses are chosen so that UNIFORM blocks of
# S chunks give exactly the chunks of alltoall(P).chunk_up(S) / allgather(P).chunk_up(S) /
# reduce_scatter(P).chunk_up(S) (and of the _subset variants under partial participation): the same
# addresses, held by the same ranks before and after. The uniform collectives are lowered through
# these builders too.
#
# `rank_of` maps a layout rank (a topology node id) to its rank in the collective's rank space of
# `num_nodes`; a rank no layout rank maps to owns nothing (a relay-only GPU), as in the _subset
# builders. `title` names the collective. The layout object only needs blocks / ranks / shape(), so
# this file keeps no import of the solver package.

def _layout_name(title, num_nodes, layout):
    P = len(layout.ranks)
    return f'{title}(n={num_nodes}' + (f',p={P})' if P < num_nodes else ')')

def _ranks_of(num_nodes, chunks):
    pre = [set() for _ in range(num_nodes)]
    post = [set() for _ in range(num_nodes)]
    for idx, chunk in enumerate(chunks):
        for r in chunk.precondition:
            pre[r].add(idx)
        for r in chunk.postcondition:
            post[r].add(idx)
    return [Rank(pre[r], post[r], r) for r in range(num_nodes)]

def from_layout(num_nodes, layout, rank_of, title, root=None):
    """A non-combining collective with one chunk per address of `layout`: a block's chunks are held
    by its source and wanted by every rank in its `dsts`. One the source itself is in keeps a local
    copy there (AllToAll's own block, AllGather's own contribution)."""
    chunks = []
    for b in layout.blocks:                         # in address order
        for _k in range(b.chunks):
            chunks.append(Chunk({rank_of[b.src]}, {rank_of[t] for t in b.dsts}, len(chunks)))
    name = (_layout_name(title, num_nodes, layout) if root is None
            else f'{title}(n={num_nodes},root={root})')
    return Collective(name, num_nodes, chunks, _ranks_of(num_nodes, chunks))

def reduce_scatter_from_layout(num_nodes, layout, rank_of, title):
    """ReduceScatter over a `layout` whose blocks are the SHARDS: chunk k of owner s's shard is one
    address, at which every rank of the layout contributes one chunk (held by that contributor,
    wanted by s) -- reduce_scatter(N)'s structure with per-owner shard sizes. Chunks are numbered
    (address, contributor), so chunk_up() keeps index and address consistent."""
    if layout.shape() != 'allgather':
        raise ValueError('a reduce-scatter layout has every rank contribute to every shard')
    contributors = [rank_of[r] for r in layout.ranks]
    owner_of = [rank_of[b.src] for b in layout.blocks for _k in range(b.chunks)]
    chunks = [Chunk({c}, {owner}, a) for a, owner in enumerate(owner_of) for c in contributors]
    return Collective(_layout_name(title, num_nodes, layout), num_nodes, chunks,
                      _ranks_of(num_nodes, chunks))

# Combining collectives

# Represents a single buffer to reduce
def _single_scattered(num_nodes):
    def address(chunk):
        return chunk // num_nodes
    return address

def reduce(num_nodes, root):
    return build_collective(f'Reduce(n={num_nodes},root={root})', num_nodes, num_nodes, _scattered(num_nodes), _root(root), _single_scattered(num_nodes))

def allreduce(num_nodes):
    return build_collective(f'Allreduce(n={num_nodes})', num_nodes, num_nodes, _scattered(num_nodes), _all, _single_scattered(num_nodes))

def reduce_scatter(num_nodes):
    return build_collective(f'ReduceScatter(n={num_nodes})', num_nodes, num_nodes * num_nodes, _scattered(num_nodes), _transpose(num_nodes), _single_scattered(num_nodes))

def scan(num_nodes):
    def postcondition(rank, chunk):
        origin = chunk % num_nodes
        return rank >= origin
    return build_collective(f'Scan(n={num_nodes})', num_nodes, num_nodes, _scattered(num_nodes), postcondition, _single_scattered(num_nodes))

# Multi-root generalizations of MPI rooted collectives
# TODO: Add one for reduce. That needs a new addressing function.

def _roots(roots):
    def cond(rank, chunk):
        return rank == roots[chunk % len(roots)]
    return cond

def multiroot_broadcast(num_nodes, roots):
    return build_collective(f'MultirootBroadcast(n={num_nodes},roots=({",".join(str(i) for i in roots)}))', num_nodes, len(roots), _roots(roots), _all)

def multiroot_scatter(num_nodes, roots):
    return build_collective(f'MultirootScatter(n={num_nodes},roots=({",".join(str(i) for i in roots)}))', num_nodes, num_nodes * len(roots), _roots(roots), _scattered(num_nodes, len(roots)))

def multiroot_gather(num_nodes, roots):
    return build_collective(f'MultirootGather(n={num_nodes},roots=({",".join(str(i) for i in roots)}))', num_nodes, num_nodes * len(roots), _scattered(num_nodes, len(roots)), _roots(roots))
