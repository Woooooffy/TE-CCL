from collections import defaultdict
from dataclasses import dataclass, field
from math import gcd
from typing import Dict, List, Optional, Tuple

import numpy as np

from teccl.input_data import TopologyParams
from teccl.hierarchy.cell import Cell
from teccl.hierarchy.scale import ChunkScale
from teccl.topologies.topology import Topology


@dataclass
class HierarchyMapping:
    """
    Records how a coarse topology (produced by abstract()) relates to the fine one, so the
    coarse solution can be lowered back to fine GPUs.

    fine_to_coarse:     every fine node index -> its coarse node index.
    coarse_cells:       coarse id -> Cell, for the data-bearing coarse nodes: the collapsed cells
                        ("hosts"), and each GPU outside them as a cell of one.
    coarse_passthrough: coarse id -> fine id, for the coarse nodes that are un-collapsed
                        fine nodes carried through verbatim (leaves, spines).
    boundary_gpu:       (coarse_cell_id, coarse_neighbor_id) -> the fine gpu(s) inside the
                        cell that physically own the coarse link to that neighbor. This is
                        the port map used to place a coarse inter-cell flow onto a real GPU
                        egress/ingress during reconstruction (phase 3 / stitching).
    num_coarse:         number of coarse nodes.
    chunk_origin:       (coarse_cell_id, sub_chunk) -> fine gpu the sub-chunk originates on.
                        Empty until lift_demand() fills it for a specific num_sub_chunks.
    """
    fine_to_coarse: Dict[int, int]
    coarse_cells: Dict[int, Cell]
    coarse_passthrough: Dict[int, int]
    boundary_gpu: Dict[Tuple[int, int], List[int]]
    num_coarse: int
    chunk_origin: Dict[Tuple[int, int], int] = field(default_factory=dict)


class CoarseTopology(Topology):
    """
    A Topology whose capacity/alpha/switch data are supplied precomputed by abstract(),
    rather than constructed from scratch. It is a normal Topology in every other respect, so
    the existing LP/MILP formulations run on it unmodified.

    The coarse topology is itself flat (no nested hierarchy) for now; build_hierarchy stays a
    no-op. Nested hierarchies (a coarse topology that itself declares cells) are a later step.
    """

    def __init__(self, topo_input: TopologyParams, capacity: List[List[float]],
                 alpha: List[List[float]], switch_indices: List[int],
                 equivalent_node_indices: List[List[int]], node_per_chassis: int) -> None:
        # Stash the precomputed data; construct_topology / set_switch_indicies (called by the
        # base __init__) install it. These must exist before super().__init__ runs.
        self._c_capacity = capacity
        self._c_alpha = alpha
        self._c_switch_indices = switch_indices
        self._c_equivalent_node_indices = equivalent_node_indices
        self._c_node_per_chassis = node_per_chassis
        super().__init__(topo_input)
        # Fine identities per coarse chunk: 1 until a level fuses chunks (rescale_to_chunk). The
        # MILP's same-epoch forward rule (MILPFormulation.forward_dwell_constraints) reads it as b,
        # the identities one column carries.
        self.chunk_factor = 1

    def construct_topology(self, topo_input: TopologyParams) -> None:
        self.capacity = self._c_capacity
        self.alpha = self._c_alpha
        self.equivalent_node_indices = self._c_equivalent_node_indices
        self.node_per_chassis = self._c_node_per_chassis

    def set_switch_indicies(self) -> None:
        self.switch_indices = self._c_switch_indices

    def rescale_to_chunk(self, g: int) -> None:
        """Re-express this level in a chunk `g` times larger than the one it inherited.

        `capacity` is in CHUNKS/sec (bytes/sec divided by chunk_size), so fusing g chunks into one
        divides it by g and multiplies chunk_size by g. That is the whole unit change: because
        `get_epoch_duration_{slow,fast}_link` read nothing but `capacity`, the level's epoch then
        becomes "one chunk AT THIS LEVEL'S SIZE on the selected link" automatically, with no
        epoch-type or multiplier concept added anywhere.

        Both cached epoch durations must be REDERIVED, because Topology.__init__ computed them
        eagerly -- before this level's chunk could possibly be known (it depends on the coarse
        demand, which depends on this topology existing). `alpha` is a propagation delay, a time,
        and does not scale with the volume unit.

        Rederived EAGERLY, not merely invalidated. `get_epoch_duration_{fast,slow}_link` recompute
        lazily when the cached value is 0, but `BaseFormulation.set_epoch_duration` reads the
        ATTRIBUTE directly rather than calling the getter, so a level left holding 0 fails its
        `assert self.epoch_duration > 0` with a message about the epoch multiplier -- which is not
        the problem at all. Zeroing alone used to work only because a driver's log line happened to
        call the getter before solving; the moment that print moved, the level broke. Recomputing
        here removes the ordering dependency entirely.

        The demand MUST be divided by the same g at the same time or `capacity * epoch_duration`
        and the demand end up in different units; use `set_level_chunk`, which does both.
        """
        if g < 1 or int(g) != g:
            raise ValueError(f"level chunk factor must be a positive integer, got {g!r}")
        g = int(g)
        if g == 1:
            return
        self.chunk_factor *= g
        n = len(self.capacity)
        for i in range(n):
            for j in range(n):
                if self.capacity[i][j]:
                    self.capacity[i][j] /= g
        self.chunk_size *= g
        self.epoch_duration_fast_link = 0.0
        self.epoch_duration_slow_link = 0.0
        self.get_epoch_duration_fast_link()
        self.get_epoch_duration_slow_link()
        assert self.epoch_duration_fast_link > 0 and self.epoch_duration_slow_link > 0, (
            f"rescaling to chunk {g} left this level with a non-positive epoch "
            f"({self.epoch_duration_fast_link}, {self.epoch_duration_slow_link}); its capacity "
            f"matrix has no usable link")


def abstract(topology: Topology) -> Tuple[CoarseTopology, HierarchyMapping]:
    """
    Collapse each declared cell of `topology` into a single coarse node and return the coarse
    topology plus a HierarchyMapping.

    Coarse node numbering: the cells get ids 0..C-1 (in declaration order), then every data-bearing
    GPU outside them (each a cell of one), then every un-collapsed switch or passive node, both in
    ascending fine order. Cells become data-bearing GPU nodes; un-collapsed switches stay switches.
    Intra-cell edges are dropped (they live in the cell's internal topology, used later by phase 3);
    inter-cell edges are aggregated into coarse links, with the owning fine gpu recorded in
    boundary_gpu.
    """
    assert topology.cells, "topology declares no cells; nothing to abstract"
    n_fine = len(topology.capacity)

    # --- assign coarse ids -------------------------------------------------
    fine_to_coarse: Dict[int, int] = {}
    coarse_cells: Dict[int, Cell] = {}
    coarse_passthrough: Dict[int, int] = {}

    covered: set = set()
    next_id = 0
    for cell in topology.cells:
        # check that the cell's members are disjoint
        overlap = covered & set(cell.members)
        assert not overlap, f"cells overlap on fine nodes {sorted(overlap)}"
        covered.update(cell.members)
        # assign coarse ids
        coarse_cells[next_id] = cell
        for m in cell.members:
            fine_to_coarse[m] = next_id
        next_id += 1
    # A GPU no cell covers is a cell of one. It holds data like any other cell, so it needs the
    # same port map, identity lifting and forwarding rules; it has no interior, so nothing is ever
    # solved inside it.
    relays = set(topology.switch_indices) | set(topology.passive_indices)
    for f in range(n_fine):
        if f in covered or f in relays:
            continue
        covered.add(f)
        coarse_cells[next_id] = Cell(members=[f], gpus=[f])
        fine_to_coarse[f] = next_id
        next_id += 1
    for f in range(n_fine):
        if f in covered:
            continue
        coarse_passthrough[next_id] = f
        fine_to_coarse[f] = next_id
        next_id += 1
    num_coarse = next_id

    # --- aggregate inter-cell edges into coarse links ----------------------
    capacity = [[0.0] * num_coarse for _ in range(num_coarse)]
    alpha = [[-1.0] * num_coarse for _ in range(num_coarse)]
    boundary_gpu: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    # Who owns each END of an inter-cell link, kept apart: boundary_gpu records the sender side
    # only (and reads it as ingress too, assuming symmetric cabling). Forwarding dwell must not
    # assume that -- see forward_bridges below.
    ingress_owner: Dict[Tuple[int, int], set] = defaultdict(set)   # (cell, from) -> landing gpus
    egress_owner: Dict[Tuple[int, int], set] = defaultdict(set)    # (cell, to)   -> sending gpus
    # The same, with each GPU's fine capacity on that link (chunks/s): forward_pools below.
    ingress_cap: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    egress_cap: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(lambda: defaultdict(float))

    cell_gpus = {cid: set(cell.gpus) for cid, cell in coarse_cells.items()}

    for u in range(n_fine):
        for v in range(n_fine):
            cap = topology.capacity[u][v]
            if cap <= 0:
                continue
            cu, cv = fine_to_coarse[u], fine_to_coarse[v]
            if cu == cv:
                # intra-cell edge: dropped from the coarse graph (handled in phase 3).
                continue
            capacity[cu][cv] += cap
            # Contributing fine links are assumed to share an alpha (true for the
            # rail-optimized topology); record it. If they differ, this keeps the last
            # one -- fine for the current topologies, revisit if a mixed-alpha coarse
            # link ever appears.
            alpha[cu][cv] = topology.alpha[u][v]
            # If the source endpoint u lives inside a cell, it is that cell's physical
            # boundary gpu toward coarse node cv (egress for cu->cv, ingress for cv->cu).
            if cu in cell_gpus and u in cell_gpus[cu]:
                if u not in boundary_gpu[(cu, cv)]:
                    boundary_gpu[(cu, cv)].append(u)
                egress_owner[(cu, cv)].add(u)
                egress_cap[(cu, cv)][u] += cap
            if cv in cell_gpus and v in cell_gpus[cv]:
                ingress_owner[(cv, cu)].add(v)
                ingress_cap[(cv, cu)][v] += cap

    # --- switches, symmetry, passives on the coarse graph ------------------
    coarse_switch_indices = [
        cid for cid, f in coarse_passthrough.items() if f in topology.switch_indices
    ]

    # Coarse symmetry groups = the fine equivalences forwarded through the collapse
    # PLUS emergent twins that only exist after coarsening. The fine graph declares
    # only the 4 spines: the 8 leaves are NOT twins in the fine graph (leaf r touches
    # only rail-r GPUs, so each leaf's fine neighborhood differs), so no forwarding step
    # could ever produce a leaf group. Collapsing each host's rail GPUs into one node
    # erases the rail identity from the capacity matrix (it moves into boundary_gpu),
    # after which every leaf connects to all hosts @50 and all spines @400 -- identical
    # neighborhoods, hence interchangeable. We discover these by neighbor-profile hashing
    # on the COARSE matrix: nodes whose (sorted out-edges, sorted in-edges) fingerprints
    # match are twins (swapping them is a graph automorphism), and grouping by fingerprint
    # finds every twin class in one pass.
    #
    # RESTRICTED TO SWITCHES on purpose. The data-bearing hosts ALSO share an identical
    # fingerprint (each connects to exactly the 8 leaves @50), so an unrestricted detector
    # would report them as a twin group too. But a host swap permutes the source index
    # (host a carries source-a's data, host b does not), so it is a source-permuting
    # symmetry, valid only when the demand is host-symmetric -- that belongs to a separate,
    # demand-gated mechanism, not to the relay-twin groups consumed here. Only relay
    # switches (whose swap fixes every source) are safe to emit as equivalent_node_indices.
    #
    # Generalization note: this catches only "identical-neighborhood" twins, and it works
    # unmasked because every twin class here is an independent set (no leaf<->leaf or
    # spine<->spine edges). For twins that ARE adjacent to each other, the mutual edge makes
    # their raw fingerprints differ, so mask group-mates out of the key before comparing.
    # Symmetries that are not identical-neighborhood (e.g. rotational, or twins-of-twins)
    # are not detected here and would need real graph-automorphism refinement (nauty-style).
    def _twin_key(i: int) -> Tuple:
        outs = tuple(sorted((j, capacity[i][j]) for j in range(num_coarse) if capacity[i][j] > 0))
        ins = tuple(sorted((j, capacity[j][i]) for j in range(num_coarse) if capacity[j][i] > 0))
        return (outs, ins)

    coarse_equivalent_set = {
        tuple(sorted({fine_to_coarse[x] for x in group}))
        for group in topology.equivalent_node_indices
        if len({fine_to_coarse[x] for x in group}) > 1
    }
    emergent: Dict[Tuple, List[int]] = defaultdict(list)
    for cid in coarse_switch_indices:
        emergent[_twin_key(cid)].append(cid)
    for cids in emergent.values():
        if len(cids) > 1:
            coarse_equivalent_set.add(tuple(sorted(cids)))
    coarse_equivalent: List[List[int]] = sorted(
        (list(g) for g in coarse_equivalent_set), key=lambda g: g[0])

    # Coarse "GPUs per chassis" is a diagnostic only (drives Algo_Bandwidth in the coarse
    # solve); the final fine-grained bandwidth is recomputed during stitching. Use the number
    # of data-bearing coarse nodes.
    coarse_node_per_chassis = len(coarse_cells)

    coarse_passive = sorted(
        cid for cid, f in coarse_passthrough.items() if f in topology.passive_indices
    )

    # A coarse switch is programmable iff the fine switch it stands for is: collapsing the
    # graph must not silently re-permit a self-routing fabric.
    _declared = getattr(topology, "programmable_switch_indices", None)
    fine_programmable = set(topology.switch_indices if _declared is None else _declared)
    coarse_programmable = sorted(
        cid for cid in coarse_switch_indices
        if coarse_passthrough[cid] in fine_programmable
    )

    # Likewise reducing (teccl/docs/reduction_design.md, 5.1), with the same per-switch resources.
    fine_reducing = set(getattr(topology, "reducing_switch_indices", ()) or ())
    coarse_reducing = sorted(
        cid for cid in coarse_switch_indices if coarse_passthrough[cid] in fine_reducing)

    topo_input = TopologyParams(
        name=f"{topology.__class__.__name__}_coarse",
        chassis=1,
        chunk_size=topology.chunk_size,
        passive_node_indices=tuple(coarse_passive),
        programmable_switch_indices=tuple(coarse_programmable),
        reducing_switch_indices=tuple(coarse_reducing),
        reduce_state_gb=getattr(topology, "reduce_state_gb", None),
        reduce_max_fanin=getattr(topology, "reduce_max_fanin", None),
        reduce_throughput=getattr(topology, "reduce_throughput", None),
    )
    coarse = CoarseTopology(
        topo_input,
        capacity=capacity,
        alpha=alpha,
        switch_indices=sorted(coarse_switch_indices),
        equivalent_node_indices=coarse_equivalent,
        node_per_chassis=coarse_node_per_chassis,
    )

    # Forwarding bridges, per (cell, out-neighbour): the in-neighbours whose landing GPU also owns
    # the out-link. A cell forwarding over a bridged pair re-sends from the GPU the bytes landed
    # on; any other pair needs an intra-cell relay first, which the MILP charges an extra epoch
    # for (MILPFormulation.forward_dwell_constraints). Only cells get entries -- a
    # passthrough switch forwards by construction and has no internal fabric.
    forward_bridges: Dict[Tuple[int, int], frozenset] = {}
    for (cell, out_nb), senders in egress_owner.items():
        forward_bridges[(cell, out_nb)] = frozenset(
            in_nb for (c2, in_nb), landers in ingress_owner.items()
            if c2 == cell and landers & senders)
    coarse.forward_bridges = forward_bridges

    # Node paths, when the fine topology has them (DslTopology): a cell is the common prefix of
    # its members' paths (('pod0', 'rack1', 'host0')), a passthrough node keeps its fine path. The
    # MILP reads the loop indices in them to find its symmetry group (teccl/solvers/equivariance.py).
    from teccl.solvers.equivariance import node_paths
    fine_paths = node_paths(topology)
    if fine_paths:
        paths = [None] * num_coarse
        for cid, cell in coarse_cells.items():
            prefix = []
            for parts in zip(*(fine_paths[m] for m in cell.members)):
                if len(set(parts)) > 1:
                    break
                prefix.append(parts[0])
            paths[cid] = tuple(prefix) or (f"cell{cid}",)
        for cid, f in coarse_passthrough.items():
            paths[cid] = fine_paths[f]
        if len(set(paths)) == num_coarse:
            coarse.node_paths = paths

    # Forwarding POOLS, per (cell, out-neighbour): the GPUs that own the out-link, when every
    # bridged in-neighbour lands on all of them and bridges to no other out-link. Then a chunk that
    # arrives over a bridged in-link can land on any GPU of the pool, and its re-sends in the epoch
    # it arrives all leave from that one GPU: a bin packing over the pool's uplinks, which
    # MILPFormulation.forward_dwell_constraints models exactly (same-epoch copies). Each entry maps
    # gpu -> (uplink capacity, the least of its downlink capacities from the bridged in-links), in
    # fine chunks/s. Pairs without an entry keep the one-copy rule.
    out_links: Dict[int, List[int]] = defaultdict(list)
    for (cell, out_nb) in egress_owner:
        out_links[cell].append(out_nb)
    forward_pools: Dict[Tuple[int, int], Dict[int, Tuple[float, float]]] = {}
    for (cell, out_nb), owners in egress_owner.items():
        bridged = forward_bridges[(cell, out_nb)]
        if not bridged:
            continue
        exclusive = all(
            not (ingress_owner[(cell, h)] & egress_owner[(cell, other)])
            for h in bridged for other in out_links[cell] if other != out_nb)
        covering = all(owners <= ingress_owner[(cell, h)] for h in bridged)
        if exclusive and covering:
            forward_pools[(cell, out_nb)] = {
                gpu: (egress_cap[(cell, out_nb)][gpu],
                      min(ingress_cap[(cell, h)][gpu] for h in bridged))
                for gpu in sorted(owners)}
    coarse.forward_pools = forward_pools

    mapping = HierarchyMapping(
        fine_to_coarse=fine_to_coarse,
        coarse_cells=coarse_cells,
        coarse_passthrough=coarse_passthrough,
        boundary_gpu={k: v for k, v in boundary_gpu.items()},
        num_coarse=num_coarse,
    )
    return coarse, mapping


def coarsify_demand(fine_demand, mapping: HierarchyMapping) -> List[List[List[int]]]:
    """
    Aggregate a FINE demand tensor into a COARSE demand matrix by cell membership,
    COLLECTIVE-AGNOSTICALLY. A demand is "what volume goes from where to where"; coarsifying
    replaces each fine GPU endpoint with its coarse node (cell or passthrough) and counts how
    much distinct data must cross each inter-cell boundary.

    General rule (no branch on collective type). Each fine entry is a distinct data identity
    (source s, chunk index ci) that some set of destinations wants. Its inter-cell contribution
    is ONE unit crossing from cell(s) into each DISTINCT destination cell that wants it:

        for each identity (s, ci):
            dest_cells = { coarse(t) : fine_demand[s][t][ci] > 0 }
            for cv in dest_cells, cv != coarse(s):
                coarse[coarse(s)][cv] += 1

    Counting an identity once per destination CELL (not once per destination GPU) is exactly
    what produces AllGather's fan-out saving: all GPUs of cell V wanting identity (s, ci)
    collapse to a SINGLE coarse crossing, and the intra-cell replication to V's other GPUs is
    deferred to phase-3 ingress distribution. AllToAll identities are per-destination-GPU
    distinct (the chunk index encodes the target GPU), so no collapse happens and the coarse
    volume is the full |U|*|V| -- the same code yields both. Intra-cell demand (coarse(s) ==
    coarse(t)) is dropped; it is reconstructed by phase 3, never carried on the coarse graph.

    `fine_demand` may be a numpy array or a nested list -- it is only indexed and compared,
    never reshaped. Returns a coarse demand tensor as a nested list of shape
    (num_coarse, num_coarse, 1): coarse[U][V][0] is the aggregate volume U -> V. A single
    weighted chunk-slot is exact for the copy-free LP, which sums demand over the chunk axis
    into a per-(source, dest) volume.
    """
    num_coarse = mapping.num_coarse
    coarse = [[[0] for _ in range(num_coarse)] for _ in range(num_coarse)]
    for _identity, _holder, cs, wanters in classify_identities(fine_demand, mapping):
        for cv in wanters:
            if cv != cs:
                coarse[cs][cv][0] += 1
    return coarse


def classify_identities(fine_demand, mapping: HierarchyMapping, relabel=None
                        ) -> List[Tuple[Tuple[int, int], int, int, Dict[int, List[int]]]]:
    """Every data identity of a fine demand tensor, with where it lives and who wants it.

    Returns `(identity, holder node, holder cell, {wanting cell: [wanting fine GPUs, ascending]})`
    for every tensor coordinate `(s, ci)`, in `(s, ci)` order, wanting cells in order of their
    first wanting GPU. The holder node is the tensor's axis-0 index `s`: the node that physically
    has the data in THIS level's index space (the identity's source only at the root). The holder's
    own cell is included when it has wanters (intra-cell demand): each consumer
    decides for itself whether that counts.

    This is THE per-identity walk of the lowering half, and every consumer is a fold over it:
    `coarsify_demand` (the LP's weighted coarse demand), `reconstruct.identity_sets` (the per-pair
    identity sets the assignment works on) and `coarsify_demand_preserving` (the MILP's count
    tensor). They used to be separate copies of the same loop, which is the one place a coarse
    demand and the identities it stands for could quietly disagree; sharing it is what keeps their
    shared anchor (`sum |ID(U,V)| == sum coarse[U][V]`) true by construction.

    `relabel` maps a tensor coordinate to the identity it stands for; below the root axis 0 is a
    HOLDER, not a source (see reconstruct.identity_sets). None means the coordinate is the identity.
    """
    demand = np.asarray(fine_demand)
    if not demand.size:
        return []
    f2c = mapping.fine_to_coarse
    n_fine, _n, chunks = demand.shape
    # (s, ci, t) of every positive entry, in that order.
    ss, cs, ts = np.nonzero(demand.transpose(0, 2, 1) > 0)
    wanters_of: List[Dict[int, List[int]]] = [{} for _ in range(n_fine * chunks)]
    for i, t in zip((ss * chunks + cs).tolist(), ts.tolist()):
        wanters_of[i].setdefault(f2c[t], []).append(t)
    return [((relabel((s, ci)) if relabel else (s, ci)), s, f2c[s], wanters_of[s * chunks + ci])
            for s in range(n_fine) for ci in range(chunks)]


def level_chunk_units(coarse_demand) -> int:
    """The chunk this level should use, in units of the chunk it inherited: the GCD of its demand
    volumes.

    This is the coarsest unit in which EVERY demand of this level is still a whole number -- which
    is precisely the recursion's governing invariant (see teccl/hierarchy/scale.py: "every level
    receives integer demands, expressed in that level's own chunk unit"). Coarsening past the GCD
    would make some demand fractional; coarsening less leaves the level measuring itself in a unit
    finer than anything it can actually address, which is what lets a solver split a commodity in
    ways nothing downstream wants.

    Rail AllGather gives gcd(8, ..., 8) = 8 -- one coarse chunk is a host's whole payload. Hetero
    AllGather gives gcd(4, 4, 6) = 2, which is NOT any single host's payload: neither the largest
    nor the smallest cell is the right unit when cells differ, only their common divisor is.

    Returns 1 when the volumes are coprime (or there is no demand), which makes every caller an
    exact no-op -- the honest graceful degradation, since no coarser unit keeps the demands whole.
    """
    g = 0
    for row in coarse_demand:
        for cell in row:
            for v in cell:
                if v:
                    iv = int(round(v))
                    if abs(v - iv) > 1e-9:
                        raise ValueError(
                            f"coarse demand volume {v} is not an integer; the level chunk is only "
                            f"defined for integer demands (see scale.py's recursion invariant)")
                    g = gcd(g, abs(iv))
    return g or 1


def rescale_demand(coarse_demand, g: int, rounding: str = "exact"):
    """Divide every demand volume by `g`, the counterpart of CoarseTopology.rescale_to_chunk.

    Under "exact", exactness is asserted rather than rounded: `g` comes from level_chunk_units (or
    a unit the user named), so a remainder here means the unit does not keep the volume whole, and
    silently rounding it would move bytes. Under "ceil" a volume V becomes ceil(V / g) units: the
    last is partly empty, which the lowering's identity assignment leaves unused (padding).
    """
    if g < 1 or int(g) != g:
        raise ValueError(f"level chunk factor must be a positive integer, got {g!r}")
    if rounding not in ("exact", "ceil"):
        raise ValueError(f"rounding must be 'exact' or 'ceil', got {rounding!r}")
    g = int(g)
    if g == 1:
        return coarse_demand
    out = []
    for row in coarse_demand:
        new_row = []
        for cell in row:
            new_cell = []
            for v in cell:
                iv = int(round(v))
                if iv % g and rounding == "exact":
                    raise ValueError(
                        f"demand volume {iv} is not divisible by the level chunk {g}")
                new_cell.append(-(-iv // g))
            new_row.append(new_cell)
        out.append(new_row)
    return out


def set_level_chunk(coarse: CoarseTopology, coarse_demand, scale: Optional[ChunkScale] = None,
                    g: Optional[int] = None) -> Tuple[List[List[List[int]]], int, ChunkScale]:
    """Put a coarse level into ITS OWN chunk unit: topology, demand and ChunkScale together.

    These three must move as one. `capacity * epoch_duration` is compared against demand volumes,
    so rescaling the topology without the demand (or vice versa) silently changes what every
    capacity constraint means. Doing it here, atomically, is what keeps that impossible.

    Pass `scale` when this level is itself the product of an earlier solve (a true multi-level
    recursion, where the level above already refined by some Q), or whenever the fine demand has
    more than one chunk per GPU: the default root assumes ONE chunk of `coarse.chunk_size` per fine
    GPU, and `num_chunks` is what carries `payload_per_gpu` down to the stitch's Algo_Bandwidth.
    Returns the rescaled demand, the factor used, and the level's scale.

    Note the ORDER this imposes on a driver: abstract() -> coarsify_demand() -> set_level_chunk()
    -> solve. The chunk cannot be known before the demand exists, and the demand cannot be
    coarsified before the topology exists.
    """
    if g is None:
        g = level_chunk_units(coarse_demand)
    level = rescale_level(coarse, g, scale)
    return rescale_demand(coarse_demand, g), g, level


def rescale_level(coarse: CoarseTopology, g: int, scale: Optional[ChunkScale] = None
                  ) -> ChunkScale:
    """The topology + scale half of `set_level_chunk`: re-express this level in a `g`-times larger
    chunk and return the level's ChunkScale. No demand is touched.

    Split out for a level whose demand is BUILT in the coarse unit rather than divided into it --
    the MILP's count tensor (`coarsify_demand_preserving`), where one column already is one bundle
    of `g` identities, so `rescale_demand`'s divide would be a unit error. `set_level_chunk` is this
    plus that divide, and stays the only entry point for a weighted demand. g == 1 is an exact
    no-op on the topology.
    """
    from teccl.solvers.quantize import apply_unit
    return apply_unit(coarse, g, scale)


def lift_demand(mapping: HierarchyMapping, num_sub_chunks: int = None) -> None:
    """
    Fill mapping.chunk_origin: coarse sub-chunk c of a cell originates on the cell's c-th gpu.
    This is the identity map identity-resolution uses to split a cell's aggregate coarse
    commodity back into its fine chunk identities.

    Two modes:
      * num_sub_chunks=None (default, HETEROGENEOUS): each cell contributes exactly its own
        GPU count of sub-chunks -- cell H gets sub-chunks 0..len(H.gpus)-1, one per fine GPU.
        This is the host-level AllGather lift for topologies whose cells have DIFFERENT GPU
        counts (e.g. HeteroTaperedCluster's 4/4/6), matching the weighted
        1-commodity-per-cell demand produced by the AllGather demand generator from
        topology.node_volumes.
      * num_sub_chunks=int (UNIFORM, backward compatible): every cell contributes exactly
        num_sub_chunks sub-chunks. Requires every cell to have at least that many GPUs. Used
        by the symmetric rail-optimized topology where all cells have the same GPU count.
    """
    for cid, cell in mapping.coarse_cells.items():
        if num_sub_chunks is None:
            count = len(cell.gpus)
        else:
            assert num_sub_chunks <= len(cell.gpus), (
                f"cell {cid} has {len(cell.gpus)} gpus but {num_sub_chunks} sub-chunks requested"
            )
            count = num_sub_chunks
        for c in range(count):
            mapping.chunk_origin[(cid, c)] = cell.gpus[c]
