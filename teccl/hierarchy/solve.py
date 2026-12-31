"""
The hierarchical solver's entry point, and the recursion underneath it.

`solve_hierarchical(topology, ...)` is the whole pipeline: build the demand, solve the levels, stitch
the result into one flat schedule on the fine topology. Before this existed, every driver open-coded
`abstract -> coarsify_demand -> set_level_chunk -> solve -> resolve_identities -> schedule_cell ->
stitch`, and the "second level" was a direct call to the crossbar scheduler rather than a call to
anything recursive -- so a third level was not a configuration, it was a rewrite.

THE BASE CASE IS "A LEVEL THAT DECLARES NO SUB-CELLS", not "a single node". A level whose nodes are
real endpoints has nothing left to collapse, so it is solved rather than decomposed. Everything else
in the dispatch table is a degenerate or optimized instance of that:

    degenerate     no demand, or <= 1 data-bearing node        -> nothing
    crossbar memo  one switch, every data node hanging off it  -> closed form, no Gurobi (a LEVEL
                   keeps it only if it is as fast as any solve could be, see _closed_form_level)
    ring memo      one physical cycle, no switch               -> closed form (ring_solve)
    mesh memo      a CELL whose GPUs are linked pairwise       -> closed form (mesh_solve)
    flat           no sub-cells, none of the above             -> a real formulation (Gurobi); built
                   for a level's graph only, a cell's interior raises (_solve_base)
    recursive      topology.cells non-empty                    -> abstract, solve, lower, recurse

That makes the crossbar a MEMOIZED ROW in the base-case table rather than a layer of the design,
which is what the forward-plan note always claimed it was.

ONE PASS THROUGH A LEVEL, in order, and each step's output is the next one's input:

    quantize          this level's chunk unit and its demand in it -- the same quantize() the
                      user's solve runs (teccl/solvers/quantize.py)
    solve_flat        this level's routing, by whichever solver the table picked; a real
                      formulation is reached through the same entry as the user's solve
                      (scheduler.solve_on_topology), so a level is a recursive call to the solver
    step A            which identity rode which piece (reconstruct.assign_identities_*)
    step B            integerize + emit -> THE NEXT LEVEL'S PROBLEM (build_child_problems)
    derive_grid       this level's m: how many of the child's rounds fit in one of my epochs
    assign_bands      split the child's demands by band (teccl.hierarchy.bands)
    recurse           one solve_level per (cell, band)
    rebase            flatten the children's schedules onto MY round axis

The last step is why nothing downstream needs to know how deep the recursion went: a level hands its
parent finished, flat `(band, local_round)` flows, so `stitch.py` remains a two-level flattener.

WHAT THE GENERAL PATH DOES NOT DO. The crossbar solver encodes hard egress deadlines and schedules
them first. A general level solver has no way to express "this commodity must land before epoch 3" --
neither the LP nor the MILP formulation models release times or per-commodity deadlines -- so the
general path does not enforce them; it WARNS, and relies on `stitch.assert_bands_fit` to fail loud if
the resulting schedule really does overrun its band. That is a deliberate, user-approved limitation,
not an oversight: the premise of the whole band construction is that an inner fabric is much faster
than the outer one, and where that premise holds the deadline is met with 6-25x headroom.
"""
import copy
import logging
import os
from collections import defaultdict
from dataclasses import replace
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from teccl.hierarchy import crossbar_solve, mesh_solve, ring_solve
from teccl.hierarchy.abstract import abstract, classify_identities, lift_demand
from teccl.hierarchy.bands import PROLOGUE_BAND, assign_bands, release_of, spread_over_bands
from teccl.hierarchy.crossbar_solve import IntraFlow, band_rounds
from teccl.hierarchy.problem import CoarseSolution, LevelDemand, LevelSolution, Subproblem
from teccl.hierarchy.lowering import lower_volumes, read_volumes
from teccl.hierarchy.reconstruct import (IdentityResolution, IntraCellDemand,
                                         assign_identities_free, assign_identities_preserving,
                                         build_child_problems, identity_sets, resolve_max_denom,
                                         snap_tolerance)
from teccl.hierarchy.scale import ChunkScale
from teccl.hierarchy.flat_schedule import build_flat_schedule
from teccl.hierarchy.flatten import (assert_bands_fit, bands_over, cell_port_cap, derive_grid, rebase,
                                     round_rate)
from teccl.hierarchy.subtopology import induce
from teccl.input_data import Formulation
from teccl.solvers.demand import build_demand
from teccl.solvers.quantize import ChunkPolicy, CollapsedDemand, Quantized, apply_unit, quantize
from teccl.topologies.topology import Topology

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------
# Solver context: the things every level needs but none of them owns
# ------------------------------------------------------------------------------------------------
class LevelContext:
    """Cross-level state: how to reach a real solver, and the memo table.

    `memo` is what makes "memoized" mean memoization rather than a hard-coded case. A cluster of 32
    identical hosts poses the same sub-problem 32 times, and the key is the shape of that problem --
    the topology's capacity fingerprint plus the demand's shape -- not the cell id, so twins hit even
    though their GPU numbering differs.
    """

    def __init__(self, user_input=None, solve_flat_hook=None, debug: bool = False,
                 max_depth: int = 8, root_level_chunk: Optional[int] = None,
                 name: Optional[str] = None) -> None:
        self.user_input = user_input
        # What the user asked for (Demand.name): every level's schedule and log carry it.
        self.name = name
        self.solve_flat_hook = solve_flat_hook
        self.debug = debug
        self.max_depth = max_depth
        # Force the root level's chunk unit `g` instead of taking the GCD of its coarse demands.
        # Only a driver reproducing pre-coarsening behaviour should set it (the `nocoarsen` flag).
        self.root_level_chunk = root_level_chunk
        self.root_g = 1
        # Every level's chunk unit, in solve order: depth, cell, formulation, policy, the unit
        # (identities per chunk), its rounding, and the padding (empty identity slots) it costs.
        self.level_units: List[Dict] = []
        self.memo: Dict[Tuple, List[IntraFlow]] = {}
        self.memo_hits = 0
        self.warned_deadlines = False
        # One fine round = one chunk at this rate (bytes/s), for the WHOLE topology: every level's
        # derive_grid and every bottom cell's port_cap read it (flatten.round_rate). Set from the
        # root topology by the first solve_level call.
        self.round_rate: Optional[float] = None

    def warn_unmodelled_deadlines(self, problem: Subproblem, hard: int) -> None:
        """Say once, loudly, that a general level is being handed deadlines it will not honour."""
        if self.warned_deadlines:
            return
        self.warned_deadlines = True
        logger.warning(
            "level depth=%d cell=%d band=%d carries %d hard (egress_stage) demand(s), but the "
            "general recursion does not model deadlines -- no formulation here supports release "
            "times or per-commodity deadlines. The schedule is checked after the fact by "
            "stitch.assert_bands_fit (rounds <= m); if that passes, every deadline was met with "
            "room to spare. Only the crossbar solver prioritizes them explicitly.",
            problem.depth, problem.cell_id, problem.band, hard)


def _memo_key(problem: Subproblem) -> Tuple:
    """A fingerprint of a sub-problem, so the same one is not solved twice.

    IDENTITIES ARE PART OF THE KEY, and that is not an oversight. It is tempting to drop them -- two
    hosts distributing different chunks over the same fabric in the same pattern really do have the
    same schedule up to relabelling, which would let 32 twin hosts share one solve. But the cached
    value is a list of IntraFlows with identities baked into them, so serving it to a twin hands
    that twin the other cell's DATA. Sharing across twins needs the flows relabelled through the
    isomorphism, and a key can only fingerprint an isomorphism, not produce one. Until that
    relabelling exists, the memo is restricted to exact repeats -- which still fire, because a level
    routinely poses the identical single-demand problem in band after band.
    """
    topo = problem.topology
    cap = tuple(tuple(row) for row in topo.capacity)
    shape = tuple(sorted((d.src_gpu, tuple(sorted(d.dst_gpus)), d.identity, d.kind,
                          round(d.volume, 9), d.deadline_epoch - problem.band,
                          release_of(d) - problem.band)
                         for d in problem.demands))
    # The base-case ALGORITHM is part of the fingerprint. The same cell with the same demands has a
    # different schedule under the crossbar row than under the ring row, so a key without it would
    # serve one row's flows to the other -- which is exactly what an in-process A/B does (solve
    # once, flip `ring_solve.INTRA_ALGO`, solve again).
    return (cap, tuple(sorted(topo.switch_indices)), shape, problem.band, problem.cell_id,
            ring_solve.intra_algo())


# ------------------------------------------------------------------------------------------------
# The memoized rows of the base-case dispatch table
# ------------------------------------------------------------------------------------------------
class _MemoRow(NamedTuple):
    """One shape whose optimal schedule is known in closed form.

    A row owns BOTH halves of what a memoized level owes, because they are the same solver seen from
    the two dispatch points and must never disagree about which shape they claim:

        routing        this level's own piece + epoch decision, for step A (`solve_flat` / `_lower`)
        schedule_cell  the fine schedule for a BOTTOM cell's interior      (`_solve_base`)

    Rows are peers. Neither is "the general one" and neither is restricted to a particular depth: a
    row is picked purely by the shape of the graph in front of it, at whichever dispatch point asks.
    Where the lowering half cannot yet express what a row routed -- a hop over a direct cell-to-cell
    coarse link, or a delivery that has to be relayed onward by an intermediate cell -- that is a
    general limitation of the piece/slot machinery (deliberately deferred, see
    `reconstruct._build_slots` and `bands.band_of`), and it raises the same way whichever row
    produced the routing.
    """
    name: str
    matches: Callable[..., bool]          # (topology, cell_fabric: bool) -> bool
    routing: Optional[Callable[..., object]]   # None: the row never matches a level's graph
    schedule_cell: Callable[..., List[IntraFlow]]
    # The row only sends a chunk straight from its cell to each cell that wants it: no copy at the
    # switch, no relay. See _closed_form_level for the check that this is as good as a solve.
    direct_only: bool = False
    # A cell's budget holds for each GPU pair's own link, not for each GPU's port.
    per_link: bool = False


# ORDER IS SIGNIFICANT, and only for one case: with the algorithm flag set, `should_use_ring` claims
# a single-switch CELL that `is_crossbar` would claim too, so ring is tested first and the flag can
# take effect. Otherwise only the ring and mesh predicates overlap, on three GPUs linked pairwise both
# ways: those stay with the ring row.
_MEMOIZED_ROWS: Tuple[_MemoRow, ...] = (
    _MemoRow("ring", ring_solve.should_use_ring, ring_solve.ring_routing,
             ring_solve.schedule_cell),
    _MemoRow("crossbar", lambda topo, cell_fabric=False: crossbar_solve.is_crossbar(topo),
             crossbar_solve.crossbar_routing, crossbar_solve.schedule_cell, direct_only=True),
    # Cells only: a LEVEL whose cells are linked pairwise has routing choices and goes to a solve.
    _MemoRow("mesh", lambda topo, cell_fabric=False: cell_fabric and mesh_solve.is_full_mesh(topo),
             None, mesh_solve.schedule_cell, per_link=True),
)


def _memoized_row(topology, cell_fabric: bool = False) -> Optional[_MemoRow]:
    """Which closed-form row serves this graph, or None if it needs a real solver.

    `cell_fabric` distinguishes the two dispatch points -- a bottom cell's INTERIOR versus a LEVEL's
    graph -- and is passed to every row rather than interpreted here, so a row that does not care
    (the crossbar) simply ignores it. The ring and crossbar rows serve both kinds of graph, at any
    depth; the mesh row only cells.
    """
    for row in _MEMOIZED_ROWS:
        if row.matches(topology, cell_fabric):
            return row
    return None


def _replicates(fine_tensor, mapping) -> bool:
    """Whether some chunk of this level's demand is wanted by more than one cell besides its own."""
    return any(len(wanters.keys() - {cell}) > 1
               for _identity, _holder, cell, wanters in classify_identities(fine_tensor, mapping))


def _switches_copy(ctx: LevelContext, depth: int, coarse) -> bool:
    """Whether some switch of this level may copy a chunk: the rule of MILPFormulation.copy_switches."""
    if not level_switch_copy(ctx, depth):
        return False
    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    declared = getattr(coarse, "programmable_switch_indices", None)
    switches = set(coarse.switch_indices if declared is None else declared)
    if getattr(instance, "reduction_dual", False):
        switches &= set(getattr(coarse, "reducing_switch_indices", ()) or ())
    return bool(switches)


def _can_solve(ctx: LevelContext) -> bool:
    """Whether a level can go to a real formulation at all (a Gurobi-free run cannot)."""
    return ctx.solve_flat_hook is not None and not (
        ctx.solve_flat_hook is gurobi_level_solver and ctx.user_input is None)


def _closed_form_level(problem: Subproblem, ctx: LevelContext, coarse, mapping, fine_tensor,
                       unit: Callable[[], int], level_demand=None) -> Optional[CoarseSolution]:
    """This LEVEL (a graph of cells) routed by a closed-form row, or None when it needs a real
    formulation. `unit()` is the level's chunk unit under a closed-form row.

    The crossbar row sends every chunk straight from the GPU that holds it, through the level's one
    switch, to each cell that wants it (`direct_only`). Whether that is as good as a solve depends
    on the demand, and rather than list the demands it suits, this CHECKS THE RESULT: the row is
    kept only if it needs no more epochs than the busiest cell's bytes over that cell's whole
    bandwidth (crossbar_solve.network_epoch_bound), which no schedule on this epoch grid can beat.
    That catches every way direct sends can lose time, among them:

      * a cell that sends more than it receives, whose chunks a switch or another cell could copy
        (AllGatherV; only the MILP copies, and the bound knows which formulation it stands for);
      * a GPU whose own NIC is busier than its host's NICs are on average, so that handing data to
        the other GPUs of the host first would be faster (AllToAllV under skew);
      * chunks that do not pack into the epoch.

    What the check cannot see is stated separately:

      * the graph must be one switch with every cell on it (`is_crossbar`), and every link must
        carry at least one identity per epoch (CrossbarMisfit), or the row does not apply;
      * the row never copies at the switch, which costs traffic even where it costs no time. So a
        MILP level whose switch copies goes to the solver if any chunk has several destination
        cells.

    With no solver to go to (_can_solve) the row is kept whatever it costs. The bound covers this
    level's NETWORK time only. A bottom cell's INTERIOR does not come here: it has no formulation to
    go to (see _solve_base).
    """
    row = _memoized_row(coarse)
    if row is None:
        return None
    checked = row.direct_only and _can_solve(ctx)
    milp = level_formulation(ctx, problem.depth) == Formulation.MILP
    if (checked and milp and _switches_copy(ctx, problem.depth, coarse)
            and _replicates(fine_tensor, mapping)):
        return None

    g = unit()
    coarse = copy.deepcopy(coarse)       # the caller's keeps its own unit: a solve may need another
    apply_unit(coarse, g, scale=problem.scale)
    epoch = level_epoch_duration(coarse, ctx, problem.depth)
    id_sets, targets = identity_sets(
        fine_tensor, mapping, relabel=level_demand.relabel if level_demand is not None else None)
    # The row packs as many identities into a port's epoch as the port carries, which it can only
    # work out from the epoch and the level's unit (a level chunk is g identities).
    timing = crossbar_solve.LevelTiming(
        epoch_duration=epoch, unit=g, fine_topology=problem.topology,
        holder=level_demand.holders if level_demand is not None else None,
        targets=targets, strict=checked)
    where = f"[hierarchy] level depth={problem.depth} cell={problem.cell_id}"
    try:
        carried = row.routing(coarse, mapping, id_sets, timing=timing)
    except crossbar_solve.CrossbarMisfit as e:
        if not checked:
            raise
        print(f"{where}: solving it, the closed form does not apply ({e})")
        return None
    if checked and carried:
        used = 1 + max(piece.arrival_epoch for piece, _identity in carried)
        bound = crossbar_solve.network_epoch_bound(coarse, id_sets, timing, copies=milp)
        if used > bound:
            print(f"{where}: solving it, direct sends need {used} epochs and the bound is {bound}")
            return None
    return CoarseSolution(per_chunk_flow_paths=None, topology=coarse, epoch_duration=epoch,
                          step_a="closed_form", routed=(carried, targets))


def level_epoch_duration(topo, ctx: LevelContext, depth: int) -> float:
    """This level's epoch, honouring the per-level epoch policy (input_data.resolve_epoch_policy).

    A level that reaches a real formulation gets this for free -- BaseFormulation.set_epoch_duration
    resolves the same policy at the same depth. A CLOSED-FORM level does not go through a
    formulation at all, so without this it would silently take the fastest-link epoch no matter what
    the user asked for, and on a topology whose every level is a crossbar (NestedCluster) the policy
    would reach nothing. That is a per-LEVEL setting quietly not applying to some levels, which is
    the one failure mode the list form exists to prevent.

    Falls back to the fastest-link epoch when there is no user input to consult (the structural
    tests build a LevelContext without one), which is exactly what this returned before.
    """
    from teccl.input_data import EpochType, resolve_epoch_policy

    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    floor = topo.get_epoch_duration_fast_link()
    if instance is None:
        return floor
    epoch_type, duration = resolve_epoch_policy(instance, depth)
    multiplier = getattr(instance, "epoch_multiplier", 1) or 1
    if duration == -1:
        if epoch_type == EpochType.SLOWEST_LINK:
            return topo.get_epoch_duration_slow_link() * multiplier
        return floor * multiplier
    # A pinned epoch is only safe here if it is at least the level's own fastest-link epoch.
    # Unlike an LP -- which reacts to a shorter epoch by using more of them -- a closed-form ROUND
    # moves one whole chunk across a link, so the epoch is not a free parameter: the implied rate is
    # chunk / epoch, and pinning below chunk / link_bw makes the row emit a send the link cannot
    # carry. That surfaces far downstream as reconstruct._assert_rate_within_capacity ("the coarse
    # solve's capacity guarantee did not survive the split onto fine links"), which describes the
    # symptom and not the cause, so refuse it here where the cause is still visible. A LONGER pinned
    # epoch is fine (it only lowers the implied rate) and is the direction a cut-aware epoch wants.
    if duration < floor * (1 - 1e-9):
        raise ValueError(
            f"epoch_duration {duration:g} pinned at hierarchy depth {depth} is shorter than that "
            f"level's fastest-link epoch {floor:g}, and this level is solved by a CLOSED-FORM row "
            f"whose rounds move one chunk per link. At {duration:g} a chunk implies "
            f"{1.0 / duration:g} GB/s where the level's fastest link carries {1.0 / floor:g} GB/s, "
            f"so the schedule would exceed link capacity. Pin it to >= {floor:g}, or leave this "
            f"depth on FASTEST_LINK/SLOWEST_LINK (per-level lists let you pin only the depths that "
            f"reach a real formulation, where a shorter epoch is answered with more epochs).")
    return duration

# ------------------------------------------------------------------------------------------------
# The base case: solve one level's routing, by whichever solver its shape calls for
# ------------------------------------------------------------------------------------------------
def solve_flat(problem: Subproblem, ctx: LevelContext,
               mapping=None, quantized: Optional[Quantized] = None) -> CoarseSolution:
    """Route this level's demand on this level's graph with a real formulation. (A level whose
    closed form is as good never gets here: _closed_form_level.)

    `quantized` is the level's demand already in the level's own chunk unit (quantize).

    Returns a `CoarseSolution` whatever ran, so the lowering half never learns which solver it was
    -- only whether the solver kept chunk identity, which decides the step-A variant.
    """
    topo = problem.topology
    if ctx.solve_flat_hook is not None:
        return ctx.solve_flat_hook(problem, ctx, mapping, quantized)
    raise NotImplementedError(
        f"level depth={problem.depth} on a {len(topo.capacity)}-node topology has no closed form "
        f"for its graph and demand, so it needs a real formulation, but no solver hook was supplied. "
        f"Pass LevelContext(solve_flat_hook=gurobi_level_solver) -- see solve_hierarchical -- or "
        f"declare the level's structure with Cell.subcells so it decomposes instead.")


def level_formulation(ctx: LevelContext, depth: int):
    """The formulation a level at `depth` is solved with: the user's (scalar or per-level list),
    else LP. LP, not the flat per-collective default, because a hierarchical level is a different
    problem from a flat solve -- the MILP needs its own demand (milp_routing) and is opt-in."""
    from teccl.input_data import Formulation, resolve_formulation

    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    f = resolve_formulation(instance, depth) if instance is not None else None
    return f or Formulation.LP


def level_switch_copy(ctx: LevelContext, depth: int) -> bool:
    """Whether the switches of the level at `depth` copy (InstanceParams.switch_copy), the default
    -- copy at the root only -- without user input."""
    from teccl.input_data import InstanceParams, resolve_switch_copy

    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    return resolve_switch_copy(instance or InstanceParams(), depth)


def cell_switch_copy(ctx: LevelContext, problem: "Subproblem") -> bool:
    """Whether a bottom cell's internal switch may multicast: the level copies
    (level_switch_copy) AND the switch is programmable. A copy is a forwarding decision -- the
    switch must be told to replicate -- so a self-routing NVSwitch cannot make one, which is the
    same rule the MILP applies to network switches (MILPFormulation.copy_switches). Dropping
    a requested copy is said once, so a per-level `switch_copy` list asking for NVSwitch multicast
    on a topology that declares its NVSwitches self-routing does not silently do something else."""
    topo = problem.topology
    if not topo.switch_indices or not level_switch_copy(ctx, problem.depth):
        return False
    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    if getattr(instance, "reduction_dual", False):
        # The dual of a reduction: a cell switch's copy is, mirrored, an in-switch merge (NVLS
        # reduce), so it may copy only if it can reduce (teccl/reduction_design.md, 5.1).
        # Otherwise partials go unicast to a GPU and merge there.
        return bool(getattr(topo, "reducing_switch_indices", ()))
    if set(getattr(topo, "programmable_switch_indices", topo.switch_indices)):
        return True
    if not getattr(ctx, "warned_switch_copy", False):
        ctx.warned_switch_copy = True
        logger.warning(
            "level depth=%d: switch_copy is on but cell %s's switch(es) %s are not programmable "
            "(Topology.programmable_switch_indices), so they cannot replicate; the cell schedules "
            "without multicast", problem.depth, problem.cell_id, list(topo.switch_indices))
    return False


def level_milp_chunking(ctx: LevelContext, depth: int):
    """The MILP chunking policy at `depth` (InstanceParams.milp_chunking), "holder" without input."""
    from teccl.input_data import resolve_milp_chunking

    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    return resolve_milp_chunking(instance, depth) if instance is not None else "holder"


def level_chunk_policy(ctx: LevelContext, depth: int, milp: bool) -> ChunkPolicy:
    """How the level at `depth` picks its chunk unit (teccl/solvers/quantize.py).

    The user's InstanceParams.level_chunking at this depth when set. Otherwise, as always: MILP:
    the user's milp_chunking at this depth. LP (and a closed-form row): the gcd of the level's
    (cell, destination cell) volumes -- the coarsest unit keeping every demand whole -- unless a
    driver reproducing pre-coarsening behaviour forced the root's unit (`level_chunk`).
    """
    from teccl.input_data import resolve_level_chunking

    instance = getattr(getattr(ctx, "user_input", None), "instance", None)
    raw = resolve_level_chunking(instance, depth) if instance is not None else None
    if raw is not None:
        return ChunkPolicy.from_json(raw)
    if milp:
        return ChunkPolicy(level_milp_chunking(ctx, depth))
    if depth == 0 and ctx.root_level_chunk is not None:
        return ChunkPolicy(int(ctx.root_level_chunk))
    return ChunkPolicy("cell")


def gurobi_level_solver(problem: Subproblem, ctx: LevelContext, mapping,
                        quantized: Quantized) -> CoarseSolution:
    """The true base case: solve this level with a real formulation -- the SAME entry the user's
    solve goes through (scheduler.solve_on_topology), handed this level's coarse topology and its
    quantized demand. Nothing about the demand is passed sideways: what makes this a level is only
    which topology and demand go in.

    What this adds is the level's own settings, all read off the user's input at this depth: the
    formulation (always a scalar here -- a level must not fall through to the flat per-collective
    default), level_depth (how every per-level list selects its entry), and the output path (only
    the root level writes one).

    Imported lazily and used only when the shape needs it, so every Gurobi-free path -- which is all
    of them below the root on today's topologies -- stays Gurobi-free and locally testable.
    """
    from teccl.input_data import Formulation
    from teccl.scheduler import solve_on_topology

    if ctx.user_input is None:
        raise RuntimeError(
            "gurobi_level_solver needs a UserInputParams template (LevelContext(user_input=...)) to "
            "know the formulation, collective and objective this level should be solved under")
    topo = problem.topology
    formulation = level_formulation(ctx, problem.depth)
    if (formulation == Formulation.MILP) != (quantized.milp_demand is not None):
        raise AssertionError(
            f"level depth={problem.depth} is solved by the {formulation.name} but its demand was "
            f"quantized for the {'MILP' if quantized.milp_demand is not None else 'LP'}")
    ui = copy.deepcopy(ctx.user_input)
    ui.instance.formulation = formulation
    ui.instance.level_depth = problem.depth
    if problem.depth > 0:
        ui.instance.schedule_output_file = ""
    # A level's demand is a handful of coarse commodities, so its initial feasible-time search is
    # sized for one chunk per (source, destination) -- what it has always been sized for.
    solver = solve_on_topology(ui, topo, replace(quantized.demand, name=ctx.name),
                               epoch_search_chunks=1)
    best = getattr(solver, "best_solver", None)
    if best is None:
        raise RuntimeError(f"level depth={problem.depth} produced no solved formulation")
    if quantized.milp_demand is not None:
        from teccl.hierarchy.milp_routing import level_sends
        best.get_schedule()
        return CoarseSolution(per_chunk_flow_paths=None, topology=best.topology,
                              epoch_duration=best.epoch_duration, step_a="integral",
                              sends=level_sends(best, quantized.milp_demand),
                              milp_demand=quantized.milp_demand)
    # Carry the solver's own numeric tolerance forward: it is what the lowering half sizes its
    # rational snap against (reconstruct.snap_tolerance). Read it off `ui` rather than a default so
    # a level solved under a tightened feasibility_tol gets a correspondingly tighter grid check.
    # max_denom rides the same path, for the same reason -- see InstanceParams.max_denom.
    return CoarseSolution(per_chunk_flow_paths=best.per_chunk_flow_paths, topology=best.topology,
                          epoch_duration=best.epoch_duration, step_a="free",
                          feasibility_tol=ui.gurobi.feasibility_tol,
                          max_denom=ui.instance.max_denom)


# ------------------------------------------------------------------------------------------------
# The recursion
# ------------------------------------------------------------------------------------------------
def solve_level(problem: Subproblem, ctx: LevelContext) -> LevelSolution:
    """Solve one level and, recursively, everything beneath it.

    Returns flows already flat in THIS level's `(band, local_round)`; the caller only has to rebase
    them onto its own axis. `pieces` is this level's own inter-cell traffic, which the caller
    interprets according to its depth (see LevelSolution).
    """
    if problem.depth > ctx.max_depth:
        raise RecursionError(
            f"hierarchical recursion exceeded max_depth={ctx.max_depth}; a cell's subcells almost "
            f"certainly do not shrink (check that Cell.subcells is a strict partition of a subset "
            f"of the parent's members)")
    if problem.is_degenerate():
        return LevelSolution(scale=problem.scale)
    if ctx.round_rate is None:
        # The first call is the root, whose topology holds every bottom cell.
        ctx.round_rate = round_rate(problem.topology)

    if not problem.topology.cells:
        return _solve_base(problem, ctx)
    return _solve_recursive(problem, ctx)


def _solve_base(problem: Subproblem, ctx: LevelContext) -> LevelSolution:
    """A level with nothing left to collapse: schedule its demands on its own fabric directly.

    The crossbar row of the table is served by `schedule_cell`, which already owns a complete
    schedule for a whole cell -- including its own band split, which it must keep doing itself
    because its dedup and fan-out density test need to see the cell's demands all at once (see
    teccl/hierarchy/bands.py). So this hands it everything it was given and lets it place the work;
    the band the parent asked for is honoured because the demands carry the deadlines that produced
    it.
    """
    key = _memo_key(problem)
    cached = ctx.memo.get(key)
    if cached is not None:
        ctx.memo_hits += 1
        return LevelSolution(flows=_replay_memo(cached, problem), scale=problem.scale)

    cell = getattr(problem.topology, "cell", None)
    if cell is None:
        raise RuntimeError(
            f"level depth={problem.depth} reached the base case without a Cell view; the crossbar "
            f"solver needs the cell's gpu order and internal switch, so bottom cells must be "
            f"presented through _CellView")
    row = _memoized_row(problem.topology, cell_fabric=True)
    if row is None:
        # Not a shape with a closed form: this is where a real formulation would run on the cell's
        # own interior. It needs the tensor adapter and a second lowering pass, which is the one
        # branch the current topologies never reach.
        raise NotImplementedError(
            f"cell {problem.cell_id} at depth {problem.depth} has an internal fabric matching no "
            f"closed-form row ({[r.name for r in _MEMOIZED_ROWS]}): "
            f"{len(problem.topology.capacity)} nodes, {len(problem.topology.switch_indices)} "
            f"switches, and it declares no subcells, so it would need a formulation solve of its "
            f"own interior. Declare its structure with Cell.subcells so the recursion can "
            f"decompose it.")

    hard = sum(1 for d in problem.demands if d.kind == "egress_stage")
    if hard and problem.depth > 1:
        ctx.warn_unmodelled_deadlines(problem, hard)

    # A round is one chunk at the topology's round rate; a host whose NVLink is k times slower
    # carries 1/k of a chunk per port per round, so its transfers hold a port for k rounds.
    port_cap = (cell_port_cap(problem.topology, cell, ctx.round_rate)
                if ctx.round_rate is not None else 1.0)
    flows = row.schedule_cell(problem.cell_id, cell, problem.demands,
                              switch_copy=cell_switch_copy(ctx, problem), debug=ctx.debug,
                              subdivision=_subdivision_of(problem.scale),
                              topology=problem.topology, port_cap=port_cap)
    ctx.memo[key] = flows
    return LevelSolution(flows=flows, scale=problem.scale)


# How full _solve_cell_in_budget packs a band, tried in order. The round scheduler is greedy, so work
# that exactly fills a port may take a little longer than the port's own load.
_BAND_FILLS = (1.0, 0.95, 0.9, 0.8, 0.7)


def _solve_cell_in_budget(child: Subproblem, ctx: LevelContext, num_epochs: int) -> LevelSolution:
    """Solve a bottom cell, and if some band under a network epoch needs more rounds than the epoch
    holds (`budget_rounds`), again with the overflow moved to bands that have room
    (bands.spread_over_bands). Work runs as early as it is ready (bands.band_of) whenever that fits,
    so nothing changes for a cell that never overruns. If no attempt fits, the first is returned and
    the caller's assert_bands_fit reports it."""
    def fits(sol: LevelSolution) -> bool:
        return not bands_over(sol.flows, child.budget_rounds, num_epochs)

    first = solve_level(child, ctx)
    if fits(first):
        return first
    cell = child.topology.cell
    port_cap = (cell_port_cap(child.topology, cell, ctx.round_rate)
                if ctx.round_rate is not None else 1.0)
    per_link = _memoized_row(child.topology, cell_fabric=True).per_link
    for fill in _BAND_FILLS:
        moved = spread_over_bands(child.demands, fill * child.budget_rounds * port_cap, num_epochs,
                                  subdivision=_subdivision_of(child.scale),
                                  switch_copy=cell_switch_copy(ctx, child), per_link=per_link)
        sol = solve_level(replace(child, demands=moved), ctx)
        if fits(sol):
            before = max(r for _c, _b, r in bands_over(first.flows, child.budget_rounds, num_epochs))
            early = band_rounds(sol.flows).get((child.cell_id, PROLOGUE_BAND), 0)
            print(f"[hierarchy] cell {child.cell_id}: work ready in one band needed {before} rounds "
                  f"and an epoch holds {child.budget_rounds}; spread over the bands with room (fill "
                  f"{fill:g}, {early} rounds before the first network send)")
            return sol
    return first


def _solve_recursive(problem: Subproblem, ctx: LevelContext) -> LevelSolution:
    """A level that declares cells: collapse, solve, lower, then recurse into each cell."""
    topo = problem.topology
    coarse, mapping = abstract(topo)
    lift_demand(mapping)

    # The root's demand arrives as a tensor (nothing has resolved anything yet); every level below
    # builds one from the IntraCellDemands its parent emitted, and keeps the relabelling table.
    level_demand = problem.level_demand
    if problem.depth and level_demand is None:
        level_demand = LevelDemand.from_demands(problem.demands, topo)
    fine_tensor = level_demand.demand if level_demand is not None else problem.root_tensor
    assert fine_tensor is not None, (
        f"level depth={problem.depth} has neither a root tensor nor demands to build one from")

    # The level's demand is the fine identities seen through the mapping, put into the level's own
    # chunk unit by the same quantize() the user's solve runs (teccl/solvers/quantize.py); the
    # coarse topology moves into that unit with it (apply_unit). Which classes the unit must keep
    # whole depends on the formulation that will see them: the MILP's (holder, destination set)
    # columns, or the LP's (cell, destination cell) volumes -- the LP also serves a closed-form
    # row, which reads identities off the mapping and needs no tensor at all.
    cache: Dict[bool, Quantized] = {}

    def quantized_for(milp: bool) -> Quantized:
        if milp not in cache:
            cache[milp] = quantize(
                CollapsedDemand(fine_tensor, mapping,
                                relabel=level_demand.relabel if level_demand is not None else None),
                level_chunk_policy(ctx, problem.depth, milp),
                Formulation.MILP if milp else Formulation.LP)
        return cache[milp]

    closed = _closed_form_level(problem, ctx, coarse, mapping, fine_tensor,
                                unit=lambda: quantized_for(False).unit, level_demand=level_demand)
    milp = closed is None and level_formulation(ctx, problem.depth) == Formulation.MILP
    policy = level_chunk_policy(ctx, problem.depth, milp)
    quantized = quantized_for(milp)
    g = quantized.unit
    ctx.level_units.append({"depth": problem.depth, "cell": problem.cell_id,
                            "formulation": "MILP" if milp else "LP", "policy": policy.unit,
                            "unit": g, "rounding": quantized.rounding,
                            "padding": quantized.padding})
    if quantized.padding:
        print(f"[hierarchy] level depth={problem.depth} cell={problem.cell_id}: unit {g} "
              f"identities ({policy.unit!r}, {quantized.rounding}), {quantized.padding} empty "
              f"identity slot(s) of padding")
    apply_unit(coarse, g, scale=problem.scale)
    if problem.depth == 0:
        ctx.root_g = g

    solution = closed if closed is not None else solve_flat(
        Subproblem(topology=coarse, demands=problem.demands, scale=problem.scale.coarsen(g),
                   depth=problem.depth, band=problem.band, cell_id=problem.cell_id),
        ctx, mapping=mapping, quantized=quantized)

    res = _lower(solution, problem, coarse, mapping, fine_tensor, g, level_demand,
                 padded=quantized.padding > 0)
    if solution.integral and res.subdivision != 1:
        raise AssertionError(
            f"an integral level ({solution.step_a}) refined by Q={res.subdivision}; it should "
            f"spend nothing from the refinement budget. Its assignments carried fractional "
            f"volumes, which means the routing step split a chunk.")

    # THIS LEVEL's grid. `m` does two jobs, for two different audiences: here it is the BOUND every
    # band folded into this level must respect, and on the returned LevelSolution it is the STRIDE
    # this level's own caller folds us with. Deriving it once, from this level's topology and epoch,
    # is what keeps those two readings the same number -- see teccl/hierarchy/flatten.py.
    delta, m = derive_grid(res.scale, topo, solution.epoch_duration, rate=ctx.round_rate)
    flows: List[IntraFlow] = []
    net_scale = res.scale

    by_cell: Dict[int, List[IntraCellDemand]] = defaultdict(list)
    for d in res.intra_demands:
        by_cell[d.cell].append(d)

    num_epochs = max((p.epoch for p in res.pieces), default=-1) + 1
    for cid in sorted(mapping.coarse_cells):
        cell = mapping.coarse_cells[cid]
        demands = by_cell.get(cid, [])
        if not demands:
            continue
        if not cell.subcells:
            # No further structure declared: the cell IS the bottom, so hand it the whole band set
            # at once. Splitting here would change the crossbar solver's dedup and density test,
            # which need the cell's demands all at once (see teccl/hierarchy/bands.py).
            child = Subproblem(topology=_CellView(topo, cell), demands=demands,
                               scale=res.scale, depth=problem.depth + 1, band=problem.band,
                               budget_rounds=m, cell_id=cid)
            sol = _solve_cell_in_budget(child, ctx, num_epochs)
            flows += sol.flows
            net_scale = _max_refined(net_scale, sol.scale)
            continue

        # A genuinely nested cell: one independent sub-problem per band, because a child level's
        # round budget is meaningless without knowing which band it is spending.
        sub_topo = induce(topo, cell)
        for band, band_demands in sorted(assign_bands(demands).items()):
            child = Subproblem(topology=sub_topo, demands=band_demands, scale=res.scale,
                               depth=problem.depth + 1, band=band, budget_rounds=m, cell_id=cid)
            sol = solve_level(child, ctx)
            flows += rebase(sol, cid, band, sub_topology=sub_topo)
            net_scale = _max_refined(net_scale, sol.scale)

    # The feasibility certificate, applied AT EVERY LEVEL rather than only at the root. It is what
    # makes this level's `m` a legitimate stride for its caller: a band that overruns its epoch
    # would, once folded, overlap the next one. Failing here names the level and the cell, instead
    # of surfacing as an unattributable overrun in the final schedule.
    assert_bands_fit(flows, m, num_coarse_epochs=num_epochs)

    return LevelSolution(flows=flows, pieces=res.pieces, scale=net_scale,
                         resolution=res, epoch_duration=solution.epoch_duration,
                         delta=delta, rounds_per_epoch=m)


def unified_lowering() -> bool:
    """Whether levels are lowered by teccl/hierarchy/lowering.py (TECCL_LOWERING=new) or by the three
    paths it is to replace (the default until the comparison is done)."""
    return os.environ.get("TECCL_LOWERING", "old") == "new"


def _lower(solution: CoarseSolution, problem: Subproblem, coarse, mapping, fine_tensor,
           g: int, level_demand, padded: bool = False) -> IdentityResolution:
    """Steps A and B for this level: recover identity, then build the child problems.

    Which step-A variant runs is the ONLY thing that depends on which solver produced the routing,
    and it is decided by `solution.step_a` rather than by the solver's type -- so a new level
    solver plugs in by answering that one question and nothing else here changes.

    `level_demand` is None at the ROOT and carries the two translations every level below needs:
    `relabel` (tensor coordinate -> global identity) and `holders` (identity -> the node holding it
    here). At the root both are the identity map -- axis 0 IS the source GPU and the chunk axis IS
    its chunk index -- so passing None keeps the original `identity[0]` behaviour exactly, which is
    what makes the two-level path byte-identical.
    """
    relabel = level_demand.relabel if level_demand is not None else None
    holder = level_demand.holders if level_demand is not None else None
    if unified_lowering():
        volumes, cut = read_volumes(solution, mapping, g)
        return lower_volumes(volumes, cut, mapping, fine_tensor, problem.topology,
                             solution.epoch_duration, scale=problem.scale, relabel=relabel,
                             slack=(g - 1) * cut)
    if solution.step_a == "integral":
        from teccl.hierarchy.milp_routing import lower_integral
        return lower_integral(solution.sends, solution.milp_demand, mapping, fine_tensor,
                              problem.topology, solution.epoch_duration, scale=problem.scale,
                              relabel=relabel, holder_of=holder)
    if solution.step_a == "free":
        assignments, targets, epoch = assign_identities_free(
            solution, mapping, fine_tensor, problem.topology, level_chunk=g,
            relabel=relabel, holder_of=holder, padded=padded)
    else:
        # A closed-form row routed each identity itself (_closed_form_level): nothing to recover.
        carried, targets = solution.routed
        assignments = assign_identities_preserving(
            carried, holder or {}, targets, mapping, problem.topology, solution.epoch_duration)
        epoch = solution.epoch_duration

    return build_child_problems(assignments, targets, mapping, fine_tensor, problem.topology,
                                epoch, scale=problem.scale, relabel=relabel,
                                snap_tol=snap_tolerance(solution),
                                max_denom=resolve_max_denom(solution))


# ------------------------------------------------------------------------------------------------
# Small scaffold helpers (the per-layer flatten itself lives in teccl.hierarchy.flatten)
# ------------------------------------------------------------------------------------------------
def _replay_memo(flows: Sequence[IntraFlow], problem: Subproblem) -> List[IntraFlow]:
    """Return a cached schedule. A hit is an EXACT repeat (see `_memo_key`), so there is nothing to
    translate -- the guard is here to fail loudly rather than silently mis-attribute data if the key
    is ever loosened to share across twins without also relabelling the flows."""
    if not flows:
        return []
    assert flows[0].cell == problem.cell_id, (
        f"memo hit returned a schedule for cell {flows[0].cell} while solving cell "
        f"{problem.cell_id}; the key was loosened without adding the identity relabelling that "
        f"cross-cell sharing requires")
    return list(flows)


def _max_refined(a: Optional[ChunkScale], b: Optional[ChunkScale]) -> Optional[ChunkScale]:
    """The net scale of a subtree is the finest any of its branches needed.

    Refinement is resolved BOTTOM-UP: a Q discovered three levels down still has to be paid at the
    root, because `refinement_from_root` is what reaches ncclize's `chunk_up()` and MAX_M bounds the
    product over every level (see teccl/hierarchy/scale.py).
    """
    if a is None:
        return b
    if b is None:
        return a
    return a if a.refinement_from_root >= b.refinement_from_root else b


def _subdivision_of(scale: Optional[ChunkScale]) -> int:
    """The Q in force at this level, as the crossbar solver's `_coalesce_subchunks` wants it."""
    if scale is None:
        return 1
    r = scale.refinement_from_root
    return int(r) if r.denominator == 1 and r >= 1 else 1


class _CellView:
    """A read-only Topology-shaped view of one BOTTOM cell, in the PARENT's index space.

    Deliberately not `induce`. The crossbar solver works in global indices -- its `Cell` carries
    global gpu ids, and the flows it emits go straight to the stitch, which is global too -- so
    renumbering a level that has no sub-levels to renumber for would only mean translating every
    flow back on the way out. This presents the cell's own capacity view so `is_crossbar` can judge
    it, and leaves the indices alone.

    Only the handful of attributes the dispatch and the crossbar solver touch are provided. It is a
    view rather than a Topology subclass precisely so it cannot be handed to a formulation by
    accident: a formulation would index the capacity matrix densely and read the parent's other
    nodes as real participants.
    """

    def __init__(self, parent: Topology, cell) -> None:
        self.cell = cell
        members = set(cell.members)
        n = len(parent.capacity)
        self.capacity = [[parent.capacity[i][j] if (i in members and j in members) else 0.0
                          for j in range(n)] for i in range(n)]
        self.switch_indices = list(cell.internal_switches)
        # Which of the cell's switches take a forwarding program -- and so may copy (see
        # cell_switch_copy). None on the parent means every switch, the Topology default.
        declared = getattr(parent, "programmable_switch_indices", None)
        self.programmable_switch_indices = [
            sw for sw in self.switch_indices if declared is None or sw in set(declared)]
        reducing = set(getattr(parent, "reducing_switch_indices", ()) or ())
        self.reducing_switch_indices = [sw for sw in self.switch_indices if sw in reducing]
        self.passive_indices = [i for i in range(n) if i not in members]
        self.chunk_size = parent.chunk_size
        self.cells = []

    def get_epoch_duration_fast_link(self) -> float:
        best = max((c for row in self.capacity for c in row), default=0.0)
        return self.chunk_size / best if best > 0 else 0.0


# ------------------------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------------------------
def write_side_outputs(res: IdentityResolution, flows: Sequence[IntraFlow], prefix: str) -> None:
    """Serialize the intermediate artifacts the drivers have always written next to the schedule.

    `Schedules/{prefix}_identities.json` is the resolved inter-cell traffic plus the child problems
    it produced; `_intra.json` is the assembled sub-level schedule. Neither feeds anything -- the
    flat schedule is self-contained -- but they are how a bad run is diagnosed without re-solving,
    which on the coarse LP is the expensive part.
    """
    import json
    import os
    from dataclasses import asdict

    os.makedirs("Schedules", exist_ok=True)
    with open(f"Schedules/{prefix}_identities.json", "w") as f:
        json.dump({
            "pieces": [asdict(p) for p in res.pieces],
            "intra_demands": [asdict(d) for d in res.intra_demands],
            # to_json(), not asdict(): the scale holds exact Fractions, which asdict passes through
            # raw and no JSON encoder can write.
            "scale": res.scale.to_json() if res.scale else None,
            "subdivision": res.subdivision,
        }, f, indent=2, default=list)

    with open(f"Schedules/{prefix}_intra.json", "w") as f:
        json.dump([dict(cell=x.cell, identity=list(x.identity), sender=x.sender,
                        fanout=[[b.receiver, list(b.via)] for b in x.fanout], volume=x.volume,
                        band=x.band, local_round=x.local_round, span=x.span,
                        identities=[list(i) for i in x.identities], kind=x.kind, hard=x.hard)
                   for x in flows], f, indent=2)


def solve_hierarchical(topology: Topology, user_input, collective, num_chunks: int,
                       prefix: str = "hierarchical", fine_demand=None,
                       solve_flat_hook=None, debug: bool = False,
                       report=None, level_chunk: Optional[int] = None,
                       write_outputs: bool = False,
                       left_shift: bool = False, layout=None) -> Tuple[Dict, LevelSolution]:
    """Solve `topology` hierarchically and return `(flat schedule dict, LevelSolution)`.

    The returned schedule is an ORDINARY flat schedule on the fine topology -- ncclize consumes it
    with no hierarchy awareness, and `check_implements()` independently verifies that it really
    implements the collective. That is the point of the stitch: however many levels ran, the output
    is indistinguishable from a flat solve's.

    fine_demand:     pre-built demand tensor; defaults to `build_demand(collective, topology,
                     num_chunks)`. Drivers that must match a flat run's resolution exactly (alltoall
                     pre-scales by the participating-GPU count) pass their own.
    solve_flat_hook: how to reach a real formulation. Defaults to `gurobi_level_solver`; pass a stub
                     to keep a run Gurobi-free.
    report:          optional callback(res, flows, fine, coarse_epoch) for the drivers' narration.
    left_shift:      re-time the stitched schedule before it is serialized (teccl/retime.py; see
                     flat_schedule.build_flat_schedule). Applies to the final schedule only -- the
                     levels' own timing is what the stitch lays out.
    collective:      a Collective, or the name of the demand in `fine_demand`.
    layout:          the fine demand's DemandLayout, which names its chunk labels; required for a
                     demand file's, derived from the collective for a uniform one.

    The returned LevelSolution carries `level_units` (LevelContext.level_units): every level's
    chunk unit and padding.
    """
    assert topology.cells, (
        "topology declares no cells, so there is no hierarchy to solve. Override "
        "Topology.build_hierarchy() (see teccl.hierarchy.Cell) or run the flat solver.")

    if fine_demand is None:
        fine_demand = build_demand(collective, topology, num_chunks)

    name = getattr(collective, "name", str(collective)).lower()
    ctx = LevelContext(user_input=user_input, name=name,
                       solve_flat_hook=solve_flat_hook or gurobi_level_solver,
                       debug=debug, root_level_chunk=level_chunk)

    root = Subproblem(
        topology=topology, demands=[],
        # The root scale is the un-refined one: one chunk of the topology's own chunk_size per fine
        # chunk index. Every refinement below is recorded against it, and the net is what reaches
        # ncclize's chunk_up().
        scale=ChunkScale(bytes_per_chunk=topology.chunk_size,
                         num_chunks=len(fine_demand[0][0]) if len(fine_demand) else 1),
        depth=0, root_tensor=fine_demand)

    solution = solve_level(root, ctx)
    res, coarse_epoch = solution.resolution, solution.epoch_duration
    if res is None:
        raise RuntimeError("the root level produced no resolution; nothing to flatten")

    if report is not None:
        report(res, solution.flows, topology, coarse_epoch)
    if write_outputs:
        write_side_outputs(res, solution.flows, prefix)

    # Hand the final pass the ROOT's own grid rather than letting it re-derive one, so the absolute
    # axis it lays out is provably the axis the recursion folded onto.
    info, _records = build_flat_schedule(
        res, solution.flows, topology, fine_demand, coarse_epoch,
        name,
        grid=(solution.delta, solution.rounds_per_epoch), left_shift=left_shift, layout=layout)
    if write_outputs:
        from teccl.sends import schedule_json
        with open(f"Schedules/{prefix}_flat.json", "w") as f:
            f.write(schedule_json(info))
        print(f"[hierarchy] flat schedule written to Schedules/{prefix}_flat.json")
    if ctx.memo_hits:
        print(f"[hierarchy] {ctx.memo_hits} sub-problem(s) served from the memo table "
              f"({len(ctx.memo)} distinct shapes solved)")
    solution.level_units = ctx.level_units
    return info, solution
