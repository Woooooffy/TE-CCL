"""
What every level's lowering shares (teccl/hierarchy/lowering.py is the lowering itself):

    IntraCellDemand, IdentityResolution   its output: this level's network sends, and the work each cell
                                          is left with, which is the next level's problem
    identity_sets                         which chunks each pair of cells exchanges, and who wants them
    _extract_routes                       the LP's solution as whole source-to-destination routes
    snap_tolerance, _snap_group           the LP's float volumes as exact fractions. The only tolerant
                                          step: above it everything is float and noisy, below it exact.
                                          The tolerance is sized against the solver that produced the
                                          volumes (MAX_DENOM and feasibility_tol are coupled)
    finish_resolution                     the tail: merge relays that are one send, add the demand that
                                          never left a cell, drop deliveries asked for twice, and check
                                          the paced sends against the fine links

Everything is driven by the demand's shape and works for any collective.
"""
import logging
from collections import defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, lcm
from typing import AbstractSet, Dict, List, Optional, Sequence, Tuple

import numpy as np

from teccl.hierarchy.abstract import HierarchyMapping, classify_identities
from teccl.hierarchy.scale import ChunkScale
from teccl.sends import Send, link_windows, rate
from teccl.topologies.topology import Topology

# A fine data identity: (fine source GPU s, fine chunk index ci). This is already the global
# identity used across collectives -- the source index and chunk index together name the data.
Identity = Tuple[int, int]

EPS = 1e-6

# Largest denominator the identity-resolution grid represents; mirrors ncclize's MAX_DENOM
# (teccl/ncclize/teccl_ncclize.py).
#
# NOT safe to change here as a blanket global bump: MAX_DENOM and GurobiParams.feasibility_tol are
# coupled through grid_resolution = 1/(2*MAX_DENOM^2) (see snap_tolerance), and this codebase's
# feasibility_tol DEFAULT is 1e-4 (teccl/input_data.py), which is only legal up to MAX_DENOM~70 --
# several existing hierarchical examples rely on that default. A single instance that needs a
# larger grid should set InstanceParams.max_denom instead of raising this constant -- see
# resolve_max_denom, which is what every grid-sized comparison in this module actually reads.
MAX_DENOM = 64


@dataclass(frozen=True)
class IntraCellDemand:
    """A demand phase-3 must resolve inside a single cell.

    kind:
      "egress_stage"        native GPU -> gateway GPU, so an identity can leave on a non-native
                            uplink (dst_gpus is the single gateway).
      "ingress_distribution" gateway GPU -> the fine GPUs inside the cell that actually want the
                            identity (all of the cell for AllGather, one GPU for AllToAll).
      "self_distribution"   source GPU -> wanting GPUs, for demand whose source and destination
                            are BOTH inside this cell (dropped from the coarse graph). Structural,
                            independent of identity resolution.

    An `egress_stage` at a TRANSIT cell (a coarse route's middle leg: the cell neither produces
    nor wants the identity, it forwards it) is the one case that needs a release AND a deadline to
    be independent numbers. Everywhere else one of the two is implied by the kind -- native data is
    available from the prologue, an ingress fan-out is released the epoch after it lands -- so
    `deadline_epoch` alone has been enough. A forwarding relay is bounded on both sides: it cannot
    start before the inbound leg ARRIVES, and it must finish before the outbound leg SENDS. Hence
    the two optional overrides below; both default to None, meaning "use the kind's rule", which is
    what every non-transit demand does and why nothing else had to change.
    """
    cell: int
    kind: str
    identity: Identity
    src_gpu: int
    dst_gpus: Tuple[int, ...]
    volume: float
    deadline_epoch: int                   # egress: <= send_epoch of fed piece; ingress: > arrival_epoch
    # First band this demand's data could move in. None => bands.release_of's kind-based rule.
    # Set only for a transit forward, where the data is not present until its inbound leg lands.
    release_band: Optional[int] = None
    # Whether missing the deadline slips the level above. None => the kind's default
    # (egress_stage is hard, fan-out is soft). Read via `demand_is_hard`, never bare `getattr`:
    # the field EXISTS now, so a `getattr(d, "hard", default)` would read None and silently make
    # every egress_stage soft.
    hard: Optional[bool] = None


def demand_is_hard(demand: IntraCellDemand) -> bool:
    """Whether missing this demand's deadline slips the level above.

    `egress_stage` is the hard kind: a network send is waiting on it. Everything else is soft,
    absorbed by the intra fabric's slack. A demand may override either way (`hard=`), which is why
    this reads the field first rather than deciding from the kind alone.

    Read hardness through here rather than `getattr(d, "hard", <default>)`. The attribute now
    always EXISTS (defaulting to None), so a getattr default is dead code and None -- falsy --
    would silently demote every egress_stage to soft, dropping the deadline that keeps a staging
    relay ahead of the send it feeds.

    It lives HERE, beside the field, rather than in `bands.py` with the rest of the band policy:
    `bands` imports this module, so anything `bands` owns is unavailable to the emitters that
    build these records. `bands.is_hard` re-exports it, so the band policy still reads as one
    module from its own call sites.
    """
    if demand.hard is not None:
        return demand.hard
    return demand.kind == "egress_stage"


@dataclass
class IdentityResolution:
    # This level's network transmissions, resolved onto real GPUs: fine GPU and switch ids, this
    # level's (coarse) epochs, one Send per physical transmission. A switch copy is ONE send with
    # several branches, so nothing downstream has to recognise shared hops.
    pieces: List[Send] = field(default_factory=list)
    intra_demands: List[IntraCellDemand] = field(default_factory=list)
    # Granularity every volume above is expressed in, after sub-chunk refinement. Downstream
    # quantities derived from chunk size (fine epoch duration, epochs per coarse epoch,
    # "9-Chunk_Size", algorithmic bandwidth) must come from here, NOT from Topology.chunk_size,
    # which stays the un-refined root value. See teccl/hierarchy/scale.py.
    scale: Optional[ChunkScale] = None
    subdivision: int = 1              # the Q that was applied (1 == no refinement)


# --------------------------------------------------------------------------------------------
# Demand-shape derivation (collective-agnostic)
# --------------------------------------------------------------------------------------------
def _cell_of(mapping: HierarchyMapping) -> Dict[int, int]:
    return mapping.fine_to_coarse


def identity_sets(fine_demand, mapping: HierarchyMapping, relabel=None
                  ) -> Tuple[Dict[Tuple[int, int], List[Identity]],
                             Dict[Tuple[Identity, int], Tuple[int, ...]]]:
    """Derive, straight off the fine demand array, the per-(U,V) identity set and per-identity
    destination-GPU set. Mirrors abstract.coarsify_demand's counting exactly so that
    len(ID[(U,V)]) == coarse[U][V].

    `relabel` maps a tensor coordinate (axis-0 index, chunk-axis index) to the identity it stands
    for, and must be supplied BELOW THE ROOT. At the root the two coincide -- axis 0 is the source
    GPU and the chunk axis is its chunk index, so `(s, ci)` IS the identity -- but at a child level
    axis 0 is the local index of whichever GPU currently HOLDS the data and the chunk axis is a
    fresh per-holder enumeration, so the raw coordinate merely has the shape of an identity while
    naming the wrong chunk of the wrong GPU. Node indices need no such treatment: they are correct
    in the index space of the topology the tensor was built against, which is the one `mapping`
    describes. See teccl/hierarchy/problem.py (LevelDemand.relabel).

    Returns:
      id_sets[(U, V)]      = sorted list of identities with coarse(holder)=U that some GPU in
                             V wants (U != V).
      targets[(identity, V)] = tuple of fine GPUs t in cell V with fine_demand[s][t][ci] > 0.
    """
    id_sets: Dict[Tuple[int, int], List[Identity]] = defaultdict(list)
    targets: Dict[Tuple[Identity, int], Tuple[int, ...]] = {}
    for ident, _holder, cs, wanters_by_cell in classify_identities(fine_demand, mapping,
                                                                   relabel=relabel):
        for cv, ts in wanters_by_cell.items():
            if cv == cs:
                continue
            id_sets[(cs, cv)].append(ident)
            targets[(ident, cv)] = tuple(sorted(ts))
    for key in id_sets:
        id_sets[key].sort()
    return id_sets, targets


# --------------------------------------------------------------------------------------------
# Coarse-piece extraction from the solved LP formulation
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _CoarsePiece:
    src_cell: int                         # PHYSICAL sender cell of this store-and-forward leg
    dst_cell: int                         # PHYSICAL receiver cell of this leg
    via_switches: Tuple[int, ...]         # FINE switch ids
    volume: float
    send_epoch: int
    arrival_epoch: int
    # How many of this level's epochs the leg holds its bottleneck link for. 1 for every LP leg
    # (the LP's capacity is continuous, so a hop always fits one epoch); a MILP hop over a link
    # carrying less than one chunk per epoch spends beta + 1 (get_beta_num_back). It is what the
    # pacing rate divides by (teccl.sends.rate) -- a piece paced to fill ONE epoch would overstate it.
    occupancy: int = 1


@dataclass(frozen=True)
class _CoarseRoute:
    """One WHOLE coarse delivery: every leg of one source-to-destination path, in order.

    This -- not the leg -- is the unit chunks are assigned to, and the reason is the transit
    case. A coarse path that store-and-forwards through an intermediate CELL,
    `A -> sw -> B -> sw -> C`, splits into legs filed under the PHYSICAL pairs (A, B) and (B, C)
    while both belong to the LOGICAL flow (A, C). Keyed by leg, the two halves of one delivery are
    unrelated, `id_sets[(A,B)]` carries volume no GPU in B wants, and the demand anchor
    `len(ID(U,V)) == coarse[U][V]` fails at both ends. Keyed by `origin`, it holds again:

        sum(route.volume for route in routes_by_pair[(U,V)]) == coarse[U][V] == |ID(U,V)|

    and `identity_sets` needs no change at all -- which is the point. The alternative fix,
    "track transit identities in identity_sets", would put identities into `id_sets[(A,B)]` that
    nobody in B wants, breaking the very mirror of `coarsify_demand` that anchors this module.
    """
    origin: Tuple[int, int]                # (logical source cell, logical dest cell)
    legs: Tuple[_CoarsePiece, ...]         # >= 1, chained: legs[i].dst_cell == legs[i+1].src_cell
    volume: float


def _validate_route(route: _CoarseRoute) -> None:
    """§7's per-route checks. Cheap, and one of them guards a real failure mode.

    `dig_to_source` carries a path-local cycle-avoidance band-aid rather than a proper
    time-expanded flow decomposition, so a path that revisits a cell is a live possibility rather
    than a theoretical one. A route that revisits a cell would emit a forwarding demand whose data
    depends on a later leg of itself -- a deadlock at the child level, or an unsatisfiable band
    window. Fail loud here, where the path is still intact enough to name.
    """
    legs = route.legs
    if not legs:
        raise AssertionError(f"coarse route {route.origin} has no legs")
    if legs[0].src_cell != route.origin[0] or legs[-1].dst_cell != route.origin[1]:
        raise AssertionError(
            f"coarse route {route.origin} runs {legs[0].src_cell} -> {legs[-1].dst_cell}, which is "
            f"not its logical origin")
    cells = [legs[0].src_cell]
    for a, b in zip(legs, legs[1:]):
        if a.dst_cell != b.src_cell:
            raise AssertionError(
                f"coarse route {route.origin} does not chain: a leg ends at cell {a.dst_cell} but "
                f"the next starts at {b.src_cell}")
        if b.send_epoch <= a.arrival_epoch:
            # A forwarded leg may leave no earlier than the epoch AFTER its data arrived. The
            # transit node is a CELL -- a host, not a switch -- so the coarse solve's own
            # store-and-forward rule (lp_formulation's midFC) already gives the one-epoch dwell;
            # a violation means the walk mis-ordered the hops, or that the formulation let a host
            # cut through, and either way the fine level would be asked to forward bytes it does
            # not have yet.
            raise AssertionError(
                f"coarse route {route.origin} forwards without a dwell: a leg arrives at cell "
                f"{a.dst_cell} in epoch {a.arrival_epoch} but the next sends in epoch "
                f"{b.send_epoch}. A transit cell must hold the data at least one epoch.")
        cells.append(b.src_cell)
    cells.append(legs[-1].dst_cell)
    if len(set(cells)) != len(cells):
        raise AssertionError(
            f"coarse route {route.origin} revisits a cell (path {cells}). The coarse flow "
            f"decomposition produced a cyclic path; it cannot be lowered onto a fine schedule "
            f"(see dig_to_source's path-local cycle avoidance).")


@dataclass(frozen=True)
class _Hop:
    """One coarse link traversal, normalized across solvers so `_legs_of_hops` has one walk.

    `arrival_epoch` is the epoch during which the data LANDS at `receiver` -- for the LP, the hop's
    own epoch; for the MILP's cut-through switch -> GPU hop, one less than the epoch it is first in
    the receiver's buffer (see milp_routing._hop). Same convention everywhere downstream: a cell can
    re-send co-located data from `arrival_epoch + 1`, and a relayed one from `arrival_epoch + 2`.
    `occupancy` is the epochs the hop holds its link for (beta + 1); 1 for the LP.
    """
    sender: int
    receiver: int
    volume: float
    send_epoch: int
    arrival_epoch: int
    occupancy: int = 1


def _legs_of_hops(hops: Sequence[_Hop], switch_indices: AbstractSet[int],
                  passthrough: Dict[int, int]) -> List[_CoarsePiece]:
    """Split one source-to-destination coarse path, already in forward order, into LEGS: maximal
    runs of hops whose receiver is a switch, i.e. cell -> switch(es) -> cell. Coarse switch ids
    are translated to fine ids via `passthrough`.

    Shared by the LP route extraction and the MILP tree extraction -- the only solver-specific part
    is how each builds its `_Hop`s. A leg's send epoch is its first hop's, its arrival epoch its last
    hop's, its volume its first hop's (callers check agreement), and its occupancy the WORST hop's.
    """
    legs: List[_CoarsePiece] = []
    start = nxt = 0
    while start < len(hops):
        run = [hops[start]]
        # extend while the current hop's RECEIVER is a switch
        while hops[nxt].receiver in switch_indices:
            nxt += 1
            run.append(hops[nxt])
        switches = [hop.receiver for hop in run[:-1]]   # intermediate switches (coarse ids)
        if switches:
            legs.append(_CoarsePiece(
                src_cell=run[0].sender, dst_cell=run[-1].receiver,
                via_switches=tuple(passthrough[sw] for sw in switches), volume=run[0].volume,
                send_epoch=run[0].send_epoch, arrival_epoch=run[-1].arrival_epoch,
                occupancy=max(hop.occupancy for hop in run)))
        start = nxt = nxt + 1
    return legs


def _extract_routes(coarse_solver, mapping: HierarchyMapping
                    ) -> Dict[Tuple[int, int], List[_CoarseRoute]]:
    """Group solved coarse flow into per-ORIGIN routes, reusing the switch-run grouping that
    lp_formulation.chunk_flow_paths_to_string uses (a leg is a maximal run of hops whose receiver
    is a switch: gpu-cell -> switch -> ... -> gpu-cell). Coarse switch ids on the path are
    translated to fine ids via coarse_passthrough. The LP aggregates one commodity per source
    cell, so the chunk axis c is always 0 here.

    The chaining between legs is EXACT, not reconstructed. `per_chunk_flow_paths[(s,d,c)]` entries
    are WHOLE source-to-destination paths -- `dig_to_source` back-traces from the destination all
    the way to the source and files one complete path -- and the switch-run walk below iterates
    successive runs of ONE such path. So "which arriving leg at B feeds which departing leg at B"
    is not missing information to be recovered; it is information this walk used to discard three
    lines after having it. Collecting the runs into a route instead of emitting them independently
    is the whole change: no reassembly heuristic, no matching pass, no temporal proof obligation.
    """
    switch_indices = set(coarse_solver.topology.switch_indices)
    passthrough = mapping.coarse_passthrough
    routes: Dict[Tuple[int, int], List[_CoarseRoute]] = defaultdict(list)

    for (s, d, _c), paths in coarse_solver.per_chunk_flow_paths.items():
        for each_path in paths:
            each_path = [x for x in each_path if len(x) != 0]
            if not each_path:
                continue
            # Reproduce chunk_flow_paths_to_string's exact normalization. dig_to_source appends
            # hops DEST-first (it back-traces from the destination), so a single epoch sort would
            # leave same-epoch hops in reverse-path order and the switch-run walk below would run
            # off the end. sort -> reverse -> sort flips same-epoch hops into SOURCE-first
            # (forward path) order so the walk goes source -> switch(es) -> dest.
            chunk_path = sorted(each_path, key=lambda x: x[-1])[::-1]
            chunk_path = sorted(chunk_path, key=lambda x: x[-1])
            chunk_path = [x for x in chunk_path if round(x[4], 6) > 0]
            if not chunk_path:
                continue
            legs = _legs_of_hops([_Hop(sender=x[1], receiver=x[2], volume=x[4], send_epoch=x[5],
                                       arrival_epoch=x[5]) for x in chunk_path],
                                 switch_indices, passthrough)
            if not legs:
                continue
            # `dig_to_source` decomposes at the path bottleneck, so every leg of one path carries
            # the same volume. Take the min and check the agreement rather than assuming it: a
            # disagreement would mean the decomposition split mid-path, which this route form
            # cannot represent (an identity cannot ride two thirds of a leg).
            volume = min(leg.volume for leg in legs)
            spread = max(leg.volume for leg in legs) - volume
            if spread > EPS:
                raise AssertionError(
                    f"coarse path {(s, d)} has legs of differing volume (spread {spread:g}); a "
                    f"store-and-forward path must carry one volume end to end. Its flow "
                    f"decomposition split mid-path, which a route cannot represent.")
            legs = [replace(leg, volume=volume) for leg in legs]
            route = _CoarseRoute(origin=(s, d), legs=tuple(legs), volume=volume)
            _validate_route(route)
            routes[(s, d)].append(route)
    return routes


# --------------------------------------------------------------------------------------------
# Float volumes -> exact fractions
# --------------------------------------------------------------------------------------------
# The most pieces a chunk may be cut into. Mirrors ncclize's MAX_M (teccl/ncclize/teccl_ncclize.py).
MAX_SUBDIVISION = 128
# Relative slack when re-checking a paced rate against a link bandwidth. Relative, not absolute:
# a rate is in GB/s and spans orders of magnitude across a heterogeneous fabric, so one absolute
# epsilon is either meaningless on a 900 GB/s NVLink or punitive on a 25 GB/s uplink.
RATE_REL_TOL = 1e-6
# How far a path's volume may be off relative to the solver's declared tolerance. feasibility_tol bounds
# the violation of ONE constraint, and the flow decomposition combines several. On the
# TwoPodRailHostBound runs at 1e-5 the worst was 2.3e-5; 4x leaves margin and stays well inside
# grid_resolution (1.22e-4 at MAX_DENOM=64).
SNAP_NOISE_FACTOR = 4.0


def grid_resolution(max_denom: int = MAX_DENOM) -> float:
    """Smallest possible gap between two DISTINCT rationals with denominator <= max_denom.

    |p/d - p'/d'| = |p d' - p' d| / (d d') >= 1 / (d d') >= 1 / max_denom^2 whenever the two are
    distinct, so half that is the radius within which a snap to the 1/max_denom grid is
    UNAMBIGUOUS -- i.e. within which the nearest grid point is the true value rather than a
    neighbour. This is the quantity that couples MAX_DENOM to the solver's tolerance; see
    snap_tolerance.
    """
    return 1.0 / (2.0 * max_denom * max_denom)


def resolve_max_denom(coarse_solver=None) -> int:
    """This solve's identity-resolution grid size, from InstanceParams.max_denom if it overrides
    the module default.

    Mirrors snap_tolerance's own feasibility_tol lookup, because the two travel together (see
    InstanceParams.max_denom): a `CoarseSolution` carries `max_denom` directly -- flattened out of
    `ui.instance` at construction (teccl/hierarchy/solve.py), the same way it carries
    `feasibility_tol` -- a raw solver object carries it nested under `.user_input.instance`, and
    anything else (a closed-form row, a test shim) has neither, so it gets the module default.
    """
    md = getattr(coarse_solver, "max_denom", None)
    if md is None:
        instance = getattr(getattr(coarse_solver, "user_input", None), "instance", None)
        md = getattr(instance, "max_denom", None)
    return int(md) if md is not None else MAX_DENOM


def snap_tolerance(coarse_solver=None, max_denom: Optional[int] = None) -> float:
    """How far a solved volume may sit from the 1/max_denom grid and still be snapped to it.

    THE ONE PLACE A NUMERIC TOLERANCE IS NAMED in the lowering half. Everything downstream of
    `_snap_group` is exact, so no other step here has -- or needs -- an epsilon.

    The tolerance comes from the COARSE solver, because that is the only place a numeric error is
    actually declared: Gurobi's `feasibility_tol` bounds its constraint violation. Treat it as a
    FLOOR rather than the true bound: a path's volume is read off several constraints (see
    SNAP_NOISE_FACTOR). Near-zero residue is handled by `dust_threshold`, which is sized
    independently for that reason; what remains under this tolerance is the genuine "is a
    SUBSTANTIAL volume on the grid" question.

    Raises if the requested tolerance is COARSER than the grid can resolve -- with error that large
    the nearest grid point is not necessarily the right one, and snapping would silently invent a
    volume. Warns when the margin is under 4x, which is where MAX_DENOM = 64 against the default
    feasibility_tol = 1e-4 lands (grid resolution 1.22e-4): compatible, but only by 20%.

    max_denom: None (the default) resolves via `resolve_max_denom(coarse_solver)`, i.e. this
    solve's InstanceParams.max_denom override if it set one, else the module default. Passed
    explicitly only by a caller intentionally checking a DIFFERENT grid than the one this solve
    will actually use (see the coupling test in hierarchy_volume_snap_test.py).
    """
    max_denom = resolve_max_denom(coarse_solver) if max_denom is None else max_denom
    resolution = grid_resolution(max_denom)
    raw = tol = getattr(coarse_solver, "feasibility_tol", None)
    if tol is None:
        gurobi = getattr(getattr(coarse_solver, "user_input", None), "gurobi", None)
        tol = getattr(gurobi, "feasibility_tol", None)
    if tol is None:
        # No solver to ask (a closed-form row, or a test shim). Its volumes are constructed
        # exactly, so demand the comfortable margin rather than inventing a solver tolerance.
        return resolution / 4.0
    tol = float(tol)
    if tol < resolution:
        # Amplify (see SNAP_NOISE_FACTOR), but never past
        # what the grid can resolve -- and never below the raw tolerance, so this can only ever be
        # more permissive than the solver's own declared bound, not less.
        amplified = min(tol * SNAP_NOISE_FACTOR, resolution * 0.9)
        tol = max(tol, amplified)
    if tol >= resolution:
        raise ValueError(
            f"solver feasibility_tol={tol:g} is coarser than the identity grid can resolve "
            f"(MAX_DENOM={max_denom} -> two distinct grid points can be only {2 * resolution:g} "
            f"apart, so the snap radius is {resolution:g}). Snapping would pick a grid point that "
            f"is not necessarily the true volume. Tighten GurobiParams.feasibility_tol to below "
            f"{resolution:g} (ideally {resolution / 4.0:g}) or lower MAX_DENOM to "
            f"{int((1.0 / (2.0 * tol)) ** 0.5)}.")
    if tol > resolution / 4.0:
        logging.warning(
            "identity-grid margin is thin: snap tolerance %g (feasibility_tol %g amplified %gx) "
            "against a snap radius of %g (MAX_DENOM=%d). Volumes will "
            "snap, but a slightly noisier solve would not. Consider feasibility_tol <= %g.",
            tol, raw, SNAP_NOISE_FACTOR, resolution, max_denom,
            resolution / 4.0 / SNAP_NOISE_FACTOR)
    return tol


# A volume below this fraction of the FINEST representable one (1/MAX_DENOM) is not a small share
# of an identity -- no point on the grid is that close to zero -- it is solver residue. 1% leaves
# two orders of magnitude between "residue" and the smallest real slot, so the two can never be
# confused whichever way the arithmetic drifts.
DUST_FRACTION_OF_GRID = 0.01


def dust_threshold(snap_tol: float, max_denom: int = MAX_DENOM) -> float:
    """Below this, a volume is solver residue rather than a share of the identity.

    Distinct from `snap_tol`, and deliberately larger, because it answers a different question.
    `snap_tol` asks "is this value ON the grid?" and its consequence is a hard error. This asks
    "is this value ZERO?" and its consequence is that the value's share is handed to a sibling
    slot -- the identity still reaches the same cell, just on a different piece -- so being
    slightly generous here is cheap while being strict is not.

    This threshold may exceed `grid_resolution`, and that is not a contradiction: it measures
    distance from ZERO, whose nearest nonzero neighbour is 1/max_denom, not the interior spacing
    between two adjacent grid points. `_snap_group` separately caps the TOTAL residue it will
    absorb at `grid_resolution`, so residue large enough to make the grid ambiguous still raises.
    """
    return max(snap_tol, DUST_FRACTION_OF_GRID / max_denom)


def _snap_group(vols: Sequence[float], snap_tol: float, key,
                max_denom: int = MAX_DENOM, total: int = 1) -> List[Fraction]:
    """Snap ONE (identity, dst_cell) group's volumes onto a shared rational grid summing to `total`:
    1 for the shares of one identity, a host pair's chunk count for its volumes (lowering.py).

    Group-aware on purpose. Snapping each volume independently would be simpler, but the group's
    volumes PARTITION the demand, and independent rounding can move their sum off it. Here
    the sum is exact by construction: floor onto the shared grid, then hand the remaining units to
    the largest fractional remainders.

    The grid G is the LCM of the per-volume `limit_denominator(MAX_DENOM)` denominators, so every
    volume that really is on the 1/MAX_DENOM grid is exactly representable on G, and the
    post-repair check below is a genuine test of that -- not a rounding allowance.

    Two failure modes are kept apart, because they call for opposite responses and conflating them
    turned solver residue into a crash (see dust_threshold):
      * DUST -- a volume whose nearest grid point is zero. Dropped; the largest-remainder repair
        hands its share to a sibling slot of the same identity.
      * OFF-GRID -- a substantial volume far from every grid point. Raised; this is the real
        "the coarse solution is split more finely than MAX_DENOM admits" signal.
    """
    n = len(vols)
    summed = sum(vols)
    # The group must already partition the identity to within solver noise. If it does not, no
    # rounding scheme can fix it and the largest-remainder repair below would quietly paper over a
    # real assignment bug, so say so here instead.
    if abs(summed - total) > snap_tol * max(1, n):
        raise AssertionError(
            f"identity {key[0]} -> cell {key[1]}: assignment volumes sum to {summed!r}, not {total} "
            f"(tolerance {snap_tol * max(1, n):g} over {n} assignments). They must partition the "
            f"identity; this is an assignment defect, not rounding.")

    dust_tol = dust_threshold(snap_tol, max_denom)
    live = [i for i, v in enumerate(vols) if abs(v) >= dust_tol]
    dust_total = sum(vols[i] for i in range(n) if i not in set(live))
    if not live:
        raise AssertionError(
            f"identity {key[0]} -> cell {key[1]}: every one of its {n} assignment volumes is below "
            f"the {dust_tol:g} dust threshold, so nothing carries it. This is an assignment defect.")

    # The budget for "is this value on the grid". Solver noise PLUS the dropped residue: the group
    # sums to 1, so whatever the dust holds was taken from its siblings, and each of them sits off
    # its own grid point by up to that much. Using snap_tol alone here rejects the very siblings
    # that make dust droppable -- the residue has to come from somewhere.
    budget = snap_tol + abs(dust_total)
    resolution = grid_resolution(max_denom)
    if budget >= resolution:
        raise AssertionError(
            f"identity {key[0]} -> cell {key[1]}: {abs(dust_total):g} of residue across "
            f"{n - len(live)} dust entries pushes the snap budget to {budget:g}, at or beyond the "
            f"{resolution:g} radius within which a grid point is unambiguous. There is too much "
            f"residue to snap safely -- tighten the solver or regularize the coarse LP.")

    dens = []
    for i in live:
        v = vols[i]
        frac = Fraction(v).limit_denominator(max_denom)
        if abs(float(frac) - v) > budget:
            raise AssertionError(
                f"identity {key[0]} -> cell {key[1]}: volume {v!r} is not within {budget:g} of "
                f"any rational with denominator <= {max_denom} (nearest is {frac} = "
                f"{float(frac)!r}), and it is too large ({dust_tol:g}) to be solver residue. The "
                f"coarse solution is off the declared grid: either it is split more finely than "
                f"MAX_DENOM admits (regularize the coarse LP) or the solver tolerance is looser "
                f"than the grid can resolve (see snap_tolerance).")
        dens.append(frac.denominator)

    G = 1
    for d in dens:
        G = lcm(G, d)

    # Only the live entries take sub-chunks; dust gets exactly zero. Their volumes sum to
    # total - dust_total, so the residual below absorbs the dropped dust as well as the floor loss and
    # largest-remainder hands it back to whichever entry the dust was taken from.
    scaled = [vols[i] * G for i in live]
    counts = [floor(x) for x in scaled]
    residual = total * G - sum(counts)
    if abs(residual) > len(live):
        # Each entry can absorb at most one unit, so a residual this large is not floor loss.
        raise AssertionError(
            f"identity {key[0]} -> cell {key[1]}: cannot place {residual} residual sub-chunks on a "
            f"grid of {G} across {len(live)} assignments; the volumes are not a partition of the "
            f"identity.")
    # Largest fractional remainder first, so the repair lands where the floor lost the most.
    order = sorted(range(len(live)), key=lambda i: scaled[i] - counts[i], reverse=True)
    for i in order[:residual] if residual > 0 else order[::-1][:-residual]:
        counts[i] += 1 if residual > 0 else -1

    # Same budget as the grid check above: an entry that gave up residue may take it back.
    fracs = [Fraction(0)] * n
    for i, c in zip(live, counts):
        if c < 0:
            raise AssertionError(
                f"identity {key[0]} -> cell {key[1]}: assignment {i} snapped to a negative volume "
                f"{c}/{G} from {vols[i]!r}")
        if abs(c / G - vols[i]) > budget:
            raise AssertionError(
                f"identity {key[0]} -> cell {key[1]}: snapping volume {vols[i]!r} to {c}/{G} moved "
                f"it by {abs(c / G - vols[i]):g}, beyond the {budget:g} budget. The group does "
                f"not lie on a common 1/{max_denom} grid.")
        fracs[i] = Fraction(c, G)
    return fracs


def _assert_rate_within_capacity(result: IdentityResolution, fine_topology: Topology,
                                 coarse_epoch: float) -> None:
    """Per fine link per coarse epoch, the paced rates must fit the link bandwidth.

    Every network send is paced by the self-clocking rule (teccl.sends.rate): its volume spread
    over the `span` coarse epochs it holds its links, so it finishes exactly at an epoch boundary.
    The rule never reads a link bandwidth, yet the coarse solve's own feasibility,
    sum(volume) <= bw * Delta / chunk, gives sum(rate) <= bw -- with equality exactly where the
    solver saturated the link. Checking it here, on fine links, is what makes "the fine schedule
    implements the coarse solution" a verified property rather than an assumed one: it holds by
    construction only if every GPU's share of each coarse link stayed within its own port
    (lowering._HostModel.charge).

    A send charges every link of its tree ONCE (teccl.sends.link_windows), so a switch copy's
    shared links count one transmission, not one per branch.
    """
    load: Dict[Tuple[int, int, int], float] = defaultdict(float)
    for p in result.pieces:
        r = rate(p, result.scale.bytes_per_chunk, coarse_epoch)
        for (a, b), window in link_windows(p).items():
            for e in window:
                load[(a, b, e)] += r
    over = []
    for (a, b, k), r in sorted(load.items()):
        bw = fine_topology.capacity[a][b]
        # Relative, not absolute: rates here span a 900 GB/s NVLink and a 25 GB/s spine uplink in
        # the same schedule, and one absolute epsilon cannot be meaningful on both.
        if r > bw * (1.0 + RATE_REL_TOL):
            over.append((a, b, k, round(r, 4), round(bw, 4)))
    if over:
        raise AssertionError(
            f"paced sends exceed fine link bandwidth on {len(over)} (link, coarse epoch) "
            f"pairs [(src, dst, epoch, rate, bw)]: {over[:6]}. The coarse solve's capacity "
            f"guarantee did not survive the split onto fine links.")


def make_piece(src_cell: int, dst_cell: int, via_switches: Tuple[int, ...], volume: float,
               send_epoch: int, arrival_epoch: int) -> "_CoarsePiece":
    """Public constructor for a coarse piece, for level solvers that know their own routing
    instead of having it walked out of a solved formulation by `_extract_routes` (the crossbar
    solver: its answer is always `U -> switch -> V`, so there is nothing to walk)."""
    return _CoarsePiece(src_cell=src_cell, dst_cell=dst_cell, via_switches=via_switches,
                        volume=volume, send_epoch=send_epoch, arrival_epoch=arrival_epoch)


def finish_resolution(result: IdentityResolution, mapping: HierarchyMapping, fine_demand,
                      fine_topology: Topology, epoch_duration: float,
                      relabel=None) -> IdentityResolution:
    """The tail every level's lowering shares, whatever emitted its sends: merge duplicate staging
    relays, add the demand that never left a cell, make the demand kinds disjoint, and check the
    paced sends against the fine links. `result` must already carry its scale and subdivision."""
    _coalesce_egress(result)
    _emit_self_distribution(result, fine_demand, mapping, result.subdivision, relabel=relabel)
    _dedup_deliveries(result)
    _assert_rate_within_capacity(result, fine_topology, epoch_duration)
    return result


def _num_fine_chunks(fine_demand) -> int:
    """Chunks per GPU in the fine demand array (its innermost dimension)."""
    if len(fine_demand) == 0:
        return 0
    return len(fine_demand[0][0])


def _coalesce_egress(result: IdentityResolution) -> None:
    """A GPU node buffers (store-and-forward), so ONE relay native->gateway serves every later
    epoch that gateway egresses the identity. Merge duplicate egress_stage demands by
    (cell, identity, src_gpu, dst_gpu), keeping the earliest deadline.

    Volume is the MAX of the merged demands, not their sum: the gateway holds the identity's data
    once and re-sends the same buffered bytes to each network destination, so summing would
    re-count one physical relay per egress. Every demand reaching here carries volume 1.0 of a whole
    SUB-CHUNK, which is what makes max exact -- two demands with the same key are necessarily the
    same bytes.

    A TRANSIT forward carries a release as well as a deadline, and the merge must respect both
    ends: one relay serves every merged demand only if it runs late enough for the LATEST arrival
    (max release) and early enough for the EARLIEST send (min deadline). Merging on the deadline
    alone -- which is all this did while every egress_stage was native-sourced and released in the
    prologue -- would keep the earliest send while quietly dropping the constraint that the data
    for the later arrival is not there yet, and emit one relay standing in for two that cannot in
    fact be the same send. If the merged window is empty the two are genuinely distinct sends and
    the key is lying, so fail loud rather than pick one."""
    merged: Dict[Tuple, IntraCellDemand] = {}
    others: List[IntraCellDemand] = []
    for dem in result.intra_demands:
        if dem.kind != "egress_stage":
            others.append(dem)
            continue
        key = (dem.cell, dem.identity, dem.src_gpu, dem.dst_gpus)
        prev = merged.get(key)
        if prev is None:
            merged[key] = dem
        else:
            release = _merge_release(prev.release_band, dem.release_band)
            deadline = min(prev.deadline_epoch, dem.deadline_epoch)
            if release is not None and release > deadline:
                raise AssertionError(
                    f"cell {dem.cell}: egress_stage {dem.src_gpu}->{dem.dst_gpus} for identity "
                    f"{dem.identity} merges two relays whose windows are disjoint -- the merged "
                    f"one could not run before band {release} but must complete before epoch "
                    f"{deadline}. One buffered relay cannot serve both sends; they are not the "
                    f"same bytes at the same time (see _coalesce_egress).")
            merged[key] = IntraCellDemand(
                cell=dem.cell, kind="egress_stage", identity=dem.identity,
                src_gpu=dem.src_gpu, dst_gpus=dem.dst_gpus,
                volume=max(prev.volume, dem.volume),
                deadline_epoch=deadline,
                release_band=release,
                # Hardness is a property of the kind here, and both sides are egress_stage. Take
                # the stricter of the two anyway, so an explicitly-soft relay merged with a hard
                # one keeps the deadline the hard one needs.
                hard=(demand_is_hard(prev) or demand_is_hard(dem)))
    result.intra_demands = list(merged.values()) + others


def _merge_release(a: Optional[int], b: Optional[int]) -> Optional[int]:
    """The release of one relay standing in for two: the LATER of the two, with None meaning
    "the kind's default" rather than "unconstrained".

    None is the prologue for an egress_stage -- the earliest band there is -- so a None merged
    with a real band must yield that band, not None. Returning None there would hand the merged
    relay the prologue and let it run before the transit data arrived, which is exactly the bug
    the explicit release exists to prevent."""
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def _dedup_deliveries(result: IdentityResolution) -> int:
    """Make the demand kinds DISJOINT: no (identity, src, dst) delivery is asked for twice.

    An egress_stage relay native->gateway and a self_distribution native->wanters both name the
    gateway when the gateway also wants the data -- which for AllGather is every gateway, since
    every GPU wants every chunk. They are one physical send, so the requirement belongs to exactly
    one demand, and it belongs to the egress_stage: that one is HARD (a network send waits on it)
    and it must exist regardless, while the self_distribution's copy is redundant.

    Doing this HERE makes the outcome independent of which cell solver runs: crossbar_solve merges
    overlapping deliveries itself (_add_direct), but not under switch_copy, where a fan-out is one
    multicast. So the scheduler's own dedup is a safety net, not a load-bearing mechanism.

    Returns the number of redundant targets removed. Note the delivery requirement itself is NOT
    lost: the gateway still appears in the egress_stage's dst_gpus, so delivery-coverage checks
    still demand it.
    """
    staged: Dict[Tuple[Identity, int], set] = defaultdict(set)
    for d in result.intra_demands:
        if d.kind == "egress_stage":
            staged[(d.identity, d.src_gpu)].update(d.dst_gpus)
    if not staged:
        return 0

    kept: List[IntraCellDemand] = []
    removed = 0
    for d in result.intra_demands:
        covered = staged.get((d.identity, d.src_gpu)) if d.kind != "egress_stage" else None
        if not covered:
            kept.append(d)
            continue
        targets = tuple(t for t in d.dst_gpus if t not in covered)
        removed += len(d.dst_gpus) - len(targets)
        if targets:
            kept.append(replace(d, dst_gpus=targets))
        # else: every target was already staged, so the demand is entirely redundant -- drop it.
    result.intra_demands = kept
    return removed


def _emit_self_distribution(result: IdentityResolution, fine_demand,
                            mapping: HierarchyMapping, q: int = 1, relabel=None) -> None:
    """Emit the intra-cell demand coarsify_demand dropped: fine entries whose source and
    destination are both inside one cell. Structural (read straight off the fine array),
    independent of identity resolution; deadline_epoch=0 (available from the start).

    `q` is the sub-chunk refinement in force, so these demands are expressed in the same unit as
    the resolved pieces: one fine identity becomes q whole sub-chunk demands. Self-distribution
    never introduces fractions of its own -- the data is already local -- so it only follows.

    `relabel` is the tensor-coordinate-to-identity map, required below the root for the same reason
    identity_sets needs it."""
    demand = np.asarray(fine_demand)
    if not demand.size:
        return
    f2c = _cell_of(mapping)
    cell = np.array([f2c[i] for i in range(len(demand))])
    src, dst = np.nonzero(cell[:, None] == cell[None, :])                 # pairs inside one cell
    pair, chunk = np.nonzero(demand[src, dst] > 0)
    per_cell_targets: Dict[Tuple[int, Identity, int], List[int]] = defaultdict(list)
    for s, t, ci in zip(src[pair].tolist(), dst[pair].tolist(), chunk.tolist()):
        ident: Identity = relabel((s, ci)) if relabel else (s, ci)
        per_cell_targets[(f2c[s], ident, s)].append(t)
    for (cell, identity, src), tgts in sorted(per_cell_targets.items()):
        s, ci = identity
        for j in range(q):
            result.intra_demands.append(IntraCellDemand(
                cell=cell, kind="self_distribution", identity=(s, ci * q + j), src_gpu=src,
                dst_gpus=tuple(sorted(tgts)), volume=1.0, deadline_epoch=0))
