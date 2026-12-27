import copy
import json
import logging
import math
import os
import pathlib
from time import time
from typing import Dict, Optional, Tuple, Union

from gurobipy import GRB
from teccl.input_data import *
from teccl.sends import schedule_json
from teccl.solvers.milp_formulation import MILPFormulation
from teccl.solvers.lp_formulation import LPFormulation
from teccl.solvers.base_formulation import BaseFormulation
from teccl.solvers.demand import (Demand, has_multicast, has_reduction, requested_demand,
                                  solved_frame)
from teccl.solvers.quantize import ChunkPolicy, quantize
from teccl.reduction import (TOPOLOGY_KEY, ReductionContext, contributors_of,
                             load_dual, reduction_info, topology_fingerprint, transposed)
from teccl.topologies.dgx1 import DGX1
from teccl.topologies.dgx2 import DGX2
from teccl.topologies.ndv2 import NDv2
from teccl.topologies.amd import AMD
from teccl.topologies.mesh import Mesh
from teccl.topologies.fat_tree_pod import FatTreePod
from teccl.topologies.fat_tree_pod_single_spine import FatTreePodSingleSpine
from teccl.topologies.fat_tree_pod_single_spine_fat_uplink import FatTreePodSingleSpineFatUplink
from teccl.topologies.odd_pod import OddPod
from teccl.topologies.star import Star
from teccl.topologies.incast_switch import IncastSwitch
from teccl.topologies.rail_optimized_spine_leaf import RailOptimizedSpineLeaf
from teccl.topologies.bridged_islands_cluster import (BridgedIslandsCluster,
                                                      BridgedIslandsSplitCluster)
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster
from teccl.topologies.dual_plane_hetero_cluster import (
    DualPlaneHeteroCluster, DualPlaneHeteroClusterScattered)
from teccl.topologies.two_pod_rail import TwoPodRail, TwoPodRailHostBound
from teccl.topologies.nested_cluster import NestedCluster
from teccl.topologies.dsl_topology import DslTopology
from teccl.topologies.topology import Topology


def solve_on_topology(user_input: UserInputParams, topology: Topology,
                      demand: Optional[Demand] = None,
                      epoch_search_chunks: Optional[int] = None) -> "TECCLSolver":
    """Solve `demand` on an already-built `topology` with the formulation `user_input` selects,
    and return the TECCLSolver so the caller can reach the solved formulation (`.best_solver`).

    The one formulation entry every solve goes through: the user's own (TECCLSolver, after it has
    built the topology and its requested demand) and each hierarchy level's (hierarchy.solve,
    with the level's coarse topology and the demand quantize() expressed in the level's unit). A
    level is a recursive call to the solver, not a special path: what differs is only the topology
    and the demand handed in, never how they are solved.

    `demand` omitted builds the instance's collective on `topology` (requested_demand) -- what a
    driver solving a topology of its own wants. No reduction dual is entered and no hierarchy is
    started here: a caller handing in a topology and a demand has already decided both.

    `epoch_search_chunks` sizes the initial feasible-time search (feasible_solution_search);
    None = the instance's num_chunks.

    Lives in the core rather than beside the drivers because `hierarchy.solve` calls it on every
    level that needs a real formulation, and teccl/examples is not an installed package.
    """
    solver = TECCLSolver.__new__(TECCLSolver)
    solver.user_input = user_input
    solver.topology_obj = topology
    solver.reduction = None
    solver._set_demand(demand if demand is not None
                       else requested_demand(user_input.instance, topology),
                       epoch_search_chunks)
    solver.solver = solver.get_solver(copy.deepcopy(user_input), topology)
    solver.solve()
    return solver


class TECCLSolver(object):
    def __init__(self, user_input: UserInputParams):
        self.user_input = user_input
        self.topology_obj = self.get_topology(user_input.topology)
        # A reducing collective is solved as its multicast dual on the transposed topology and
        # mirrored when written (teccl/reduction.py). Decided here, once, from the requested
        # demand; every level of a hierarchy inherits the frame through reduction_dual.
        self.reduction = None
        requested = requested_demand(user_input.instance, self.topology_obj)
        if has_reduction(requested) and not user_input.instance.reduction_dual:
            self.topology_obj = self._enter_reduction_dual(requested)
        # The user's demand, in the frame and the chunk unit this solve works in. The SAME
        # quantize() a hierarchy level runs on its coarse demand (teccl/solvers/quantize.py); on
        # the user's own identities the unit is the identity, so this is exact.
        demand = quantize(solved_frame(user_input.instance, requested), ChunkPolicy("fine")).demand
        self._set_demand(demand)
        if user_input.instance.dual_schedule_file:
            if self.reduction is None:
                raise ValueError(
                    f"dual_schedule_file is set, but {demand.name} is not a reduction; only a "
                    f"reduction is mirrored from its dual")
            self.solver = None      # nothing to solve: see reuse_dual
        elif user_input.instance.hierarchical:
            # No flat solver: each level builds its own (see solve_hierarchy). Building one here
            # would not just waste a model on the full fine topology -- get_solver's LP AllGather
            # check would reject a switch_copy=True run outright, even though it is the COARSE
            # level, not this one, that the formulation ever sees.
            self._require_hierarchy()
            self.solver = None
        else:
            self.solver = self.get_solver(copy.deepcopy(user_input), self.topology_obj)

    def _set_demand(self, demand: Demand, epoch_search_chunks: Optional[int] = None) -> None:
        """What every formulation this solve builds satisfies (get_solver hands it to each one, so
        the feasible search and the iterative epoch search solve the same demand), and how many
        chunks the initial feasible-time estimate assumes per (source, destination).

        A demand file has no per-pair count: the estimate (num_chunks * n / 2 chunk times) is sized
        from its busiest port instead, so that the product is the most chunks any rank sends or
        receives -- an upper bound however skewed the demand is."""
        self.demand = demand
        if epoch_search_chunks is None and demand.units is not None:
            from teccl.solvers.demand_report import max_rank_chunks
            epoch_search_chunks = (2 * max_rank_chunks(demand.layout)
                                   / len(self.topology_obj.capacity))
        self.epoch_search_chunks = (epoch_search_chunks if epoch_search_chunks is not None
                                    else self.user_input.instance.num_chunks)

    def _enter_reduction_dual(self, requested) -> Topology:
        """Remember the requested reduction, switch the instance to its dual frame, and return
        the topology the dual is solved on."""
        instance = self.user_input.instance
        self.reduction = ReductionContext(
            collective=requested.name,
            contributors=contributors_of(requested.tensor), topology=self.topology_obj,
            root=requested.root, reduce_skew=instance.reduce_skew,
            units=requested.units,
            # On unless explicitly off. It shifts the REDUCTION; the dual itself must not be
            # left-shifted (that would push the reduction late), so the instance's own flag,
            # which the MILP and the stitch read, is turned off.
            left_shift=instance.left_shift is not False)
        instance.reduction_dual = True
        instance.left_shift = False
        return transposed(self.topology_obj)

    def _reduction_output(self, info: Dict, subdivision: int = 1) -> Dict:
        """The dual's schedule dict as the requested reduction's, or unchanged for any other
        collective. The ledger is the capacity of the topology the dual was solved on."""
        if getattr(self, "reduction", None) is None:
            return info
        return reduction_info(info, self.reduction, self.topology_obj, subdivision)

    def _write_schedule(self, info: Dict, output_file: str) -> None:
        """Write a finished schedule dict, stamped with the topology the user asked about (not the
        transposed one a reduction's dual was solved on)."""
        reduction = getattr(self, "reduction", None)
        info[TOPOLOGY_KEY] = topology_fingerprint(
            self.topology_obj if reduction is None else reduction.topology)
        pathlib.Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w+') as f:
            f.write(schedule_json(info))
        print(f'Schedule written to {output_file}')

    def reuse_dual(self, start: float) -> Dict:
        """The requested reduction from a saved schedule of its dual
        (InstanceParams.dual_schedule_file), without solving."""
        instance = self.user_input.instance
        source = pathlib.Path(instance.dual_schedule_file)
        output_file = instance.schedule_output_file or \
            f"Schedules/{source.stem}_{self.reduction.collective}.json"
        if pathlib.Path(output_file).resolve() == source.resolve():
            raise ValueError(f"schedule_output_file is dual_schedule_file itself ({source}); "
                             f"writing the reduction would overwrite its dual")
        dual, subdivision = load_dual(str(source), self.reduction, self.topology_obj)
        info = self._reduction_output(dual, subdivision)
        # Two times, so a reader can report either: what this run took, and the solve it reused.
        info["Dual_Schedule_File"] = str(source)
        info["Dual_Solver_Time"] = dual.get("Solver_Time")
        info["Solver_Time"] = time() - start
        self._write_schedule(info, output_file)
        self._write_replay(output_file)
        return info

    def _write_replay(self, output_file: str) -> None:
        """An AllToAllV-shaped demand file as nccl-tests' matrix next to its schedule, to run the
        same traffic there (demand_report.write_replay)."""
        if self.demand.units is None:
            return
        from teccl.solvers.demand_report import write_replay
        replay = write_replay(os.path.splitext(output_file)[0], self.demand.units)
        if replay:
            print(f'Requested bytes written to {replay}')

    def _require_hierarchy(self) -> None:
        if not self.topology_obj.cells:
            raise ValueError(
                f"instance.hierarchical is set, but topology {self.user_input.topology.name} "
                f"declares no cells, so there is no hierarchy to solve. Override "
                f"Topology.build_hierarchy() (see teccl.hierarchy.Cell) or unset hierarchical.")


    def get_topology(self, topology_params: TopologyParams) -> Topology:
        # A .topo file SELECTS the topology, ahead of the name chain: the DSL builds the graph
        # from the file, so `name` is left free as the label the output filenames use.
        if topology_params.topo_file:
            return DslTopology(topology_params)
        if topology_params.name == "DGX1":
            return DGX1(topology_params)
        elif topology_params.name == "DGX2":
            return DGX2(topology_params)
        elif topology_params.name == "NDv2":
            return NDv2(topology_params)
        elif topology_params.name == "AMD":
            return AMD(topology_params)
        elif topology_params.name == "Mesh":
            return Mesh(topology_params)
        elif topology_params.name == "FatTreePod":
            return FatTreePod(topology_params)
        elif topology_params.name == "FatTreePodSingleSpine":
            return FatTreePodSingleSpine(topology_params)
        elif topology_params.name == "FatTreePodSingleSpineFatUplink":
            return FatTreePodSingleSpineFatUplink(topology_params)
        elif topology_params.name == "OddPod":
            return OddPod(topology_params)
        elif topology_params.name == "Star":
            return Star(topology_params)
        elif topology_params.name == "IncastSwitch":
            return IncastSwitch(topology_params)
        elif topology_params.name == "RailOptimizedSpineLeaf":
            return RailOptimizedSpineLeaf(topology_params)
        elif topology_params.name == "HeteroTaperedCluster":
            return HeteroTaperedCluster(topology_params)
        elif topology_params.name == "BridgedIslandsCluster":
            return BridgedIslandsCluster(topology_params)
        elif topology_params.name == "BridgedIslandsSplitCluster":
            return BridgedIslandsSplitCluster(topology_params)
        elif topology_params.name == "DualPlaneHeteroCluster":
            return DualPlaneHeteroCluster(topology_params)
        elif topology_params.name == "DualPlaneHeteroClusterScattered":
            return DualPlaneHeteroClusterScattered(topology_params)
        elif topology_params.name == "TwoPodRail":
            return TwoPodRail(topology_params)
        elif topology_params.name == "TwoPodRailHostBound":
            return TwoPodRailHostBound(topology_params)
        elif topology_params.name == "NestedCluster":
            return NestedCluster(topology_params)
        else:
            raise NotImplementedError(
                f"Input topology {topology_params.name} not implemented")


    def _resolve_formulation(self, user_input: UserInputParams,
                             topology: Topology = None) -> Formulation:
        """
            Resolves the effective solver formulation. If the user set one explicitly it is
            honored; otherwise the per-collective default is used: ALLGATHER -> MILP, every other
            collective -> LP. These are the historical defaults, NOT the limits of either solver:
            the MILP also implements ALLTOALL, and picking it there is how you ask for a
            single-path (integral, no per-pair multipath) schedule.
        """
        # A per-level list resolves at this instance's level (0 for a flat solve); a hierarchical
        # level is handed a scalar anyway (hierarchy.solve.gurobi_level_solver).
        f = resolve_formulation(user_input.instance, user_input.instance.level_depth)
        if f is not None:
            return f
        # The MILP wherever copying can help or a reduction is asked for: the LP can copy
        # neither, and a reduction's dual is a multicast. Read off the demand, not the
        # collective's name; under reduction_dual the demand is already the dual's.
        d = self.demand
        if has_multicast(d) or has_reduction(d) or user_input.instance.reduction_dual:
            return Formulation.MILP
        return Formulation.LP

    def get_solver(self, user_input: UserInputParams, topology: Topology) -> BaseFormulation:
        """A formulation of THIS solve's demand (self.demand) under `user_input`."""
        formulation = self._resolve_formulation(user_input, topology)
        demand = self.demand

        if formulation == Formulation.MILP:
            # The MILP is demand-driven: any demand whose entries are identities (not the LP's
            # aggregate volumes) is one it can satisfy.
            if demand.volumes:
                raise NotImplementedError(
                    "the MILP solves demands of chunk identities; this level's demand is "
                    "aggregate volumes (an LP coarse level)")
            # Demand-tensor driven like the LP: it never branches on the collective. What it buys
            # over the LP is INTEGRALITY -- a chunk is an indivisible unit that takes ONE path, so
            # num_chunks=1 alltoall is the single-path baseline the LP optimum is measured against.
            return MILPFormulation(user_input, topology, demand)

        # LP formulation: collective-agnostic, demand-matrix driven.
        assert formulation == Formulation.LP
        depth = user_input.instance.level_depth
        if resolve_switch_copy(user_input.instance, depth, Formulation.LP):
            raise ValueError(
                f"switch_copy is on at level {depth}, which the LP formulation solves: the LP "
                f"aggregates flow per source and cannot represent switch copy (replication). Set "
                f"switch_copy false for this level, or solve it with the MILP.")
        if user_input.instance.reduction_dual:
            if getattr(topology, "reducing_switch_indices", None):
                raise ValueError(
                    f"switches {list(topology.reducing_switch_indices)} reduce, but level {depth} "
                    f"is solved by the LP, which cannot merge (a merge is a copy of the dual). "
                    f"Solve it with the MILP, or declare no reducing switch.")
            if not demand.volumes:
                raise NotImplementedError(
                    f"{demand.name} is solved through its multicast dual, which the LP cannot "
                    f"represent on a flat (per-identity) level; use the MILP.")
        return LPFormulation(user_input, topology, demand)

    def feasible_solution_search(self, user_input: UserInputParams, topology_obj: Topology, final_epoch_duration: float) -> Union[Tuple[float, int], ValueError]:
        """
            Finds a feasible time in which the collective can finish using large epochs with fewer of them.
        """
        is_lp = self._resolve_formulation(user_input, topology_obj) == Formulation.LP
        if is_lp:
            num_epochs = math.ceil(topology_obj.get_max_hop_distance() * 20)
            factor = 100
        else:
            num_epochs = math.ceil(topology_obj.get_max_hop_distance() * 3)
            factor = 1
        # 3 is a good factor to not have too many epochs, but also to take into account the alpha
        max_time_chunk = topology_obj.get_largest_time_chunk()

        collective_time_estimate = num_epochs * max_time_chunk * \
            self.epoch_search_chunks * len(topology_obj.capacity) / 2


        # Across this search only epoch_duration changes; num_epochs is fixed, so the
        # LP model (variables, objective, most constraints) is invariant. Build it
        # once and refresh only the epoch_duration-dependent parts each iteration
        # (LPFormulation.update_epoch_duration) so Gurobi warm-starts instead of
        # rebuilding + cold-solving ~10 large models. (The MILP path is left on the
        # per-iteration rebuild; its structure depends on epoch_duration in more
        # ways -- beta_num_back, switch pipelining -- so it is not reused here.)
        reusable_lp_solver = None
        if is_lp:
            base_input = copy.deepcopy(user_input)
            base_input.gurobi = copy.deepcopy(user_input.gurobi)
            base_input.instance = copy.deepcopy(user_input.instance)
            base_input.gurobi.solution_limit = 1
            base_input.instance.num_epochs = num_epochs
            reusable_lp_solver = self.get_solver(base_input, topology_obj)

        # The estimate is a heuristic: num_chunks (or a level's 1) chunks per pair. A demand far
        # above it -- a hierarchy level whose MILP columns run to dozens per cell pair -- is
        # infeasible at the whole range searched, so the range grows 4x and the search reruns, at
        # most MAX_GROWTH times. A search that finds a schedule in its first range runs exactly as
        # it always has.
        MAX_GROWTH = 6
        for growth in range(MAX_GROWTH + 1):
            estimate = collective_time_estimate * factor * 4 ** growth
            # binary search on the time estimate
            lower_bound = 0

            upper_bound = estimate
            attempts = 0
            feasible_time = upper_bound
            while lower_bound <= upper_bound:
                mid = (upper_bound + lower_bound) / 2
                epoch_duration = mid / num_epochs
                if epoch_duration <= final_epoch_duration and feasible_time != estimate:
                    break
                # user_input.instance.debug = True
                if is_lp:
                    # Reuse the built model; only rescale the epoch_duration-dependent
                    # capacity RHS (and rebuild only if the alpha structure changes).
                    reusable_lp_solver.update_epoch_duration(epoch_duration)
                    solver_inst = reusable_lp_solver
                    result = solver_inst.solve_model()
                else:
                    new_user_input = copy.deepcopy(user_input)
                    new_user_input.gurobi = copy.deepcopy(user_input.gurobi)
                    new_user_input.instance = copy.deepcopy(user_input.instance)
                    # find some feasible solution
                    new_user_input.gurobi.solution_limit = 1
                    new_user_input.instance.num_epochs = num_epochs
                    new_user_input.instance.epoch_duration = epoch_duration
                    solver_inst = self.get_solver(new_user_input, topology_obj)
                    result = solver_inst.encode_problem()
                if result != GRB.INFEASIBLE:
                    epochs_taken = solver_inst.find_demand_satisfied_k() + 1
                    time_taken = epochs_taken * solver_inst.epoch_duration
                    upper_bound = time_taken
                    feasible_time = min(feasible_time, time_taken)
                else:
                    lower_bound = mid
                attempts += 1
                if attempts > 10:
                    # Avoids trying too many times and spending time in the initial search.
                    break
            if feasible_time != estimate:
                return feasible_time, num_epochs
            if growth < MAX_GROWTH:
                logging.info("feasible search: nothing within %.6g s; growing the range 4x",
                             estimate)
        raise ValueError(
            "Unable to find a solution in the initial feasible search algorithm (try with factor > 1)")


    def _extend_horizon(self, solver: BaseFormulation, user_input: UserInputParams) -> Dict:
        """Solve again with more epochs when the ESTIMATED horizon proved infeasible: 1 more, then
        3, 7, ..., up to twice the estimate plus one.

        The estimate is a time that is feasible on the search's own epoch grid
        (feasible_solution_search), divided by the epoch. On this solve's grid the same time can be
        a little short, because data waits for a whole epoch at every relay. A horizon the user
        gave, or a solve that stopped for any other reason (a time limit), is left as it is."""
        estimate, extra, found = user_input.instance.num_epochs, 1, {}
        while (not found and extra <= estimate + 1
               and user_input.instance.solution_method == SolutionMethod.ONE_SHOT
               and solver.model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD)):
            user_input.instance.num_epochs = estimate + extra
            logging.info("no schedule in %d epochs (an estimate); trying %d",
                         solver.num_epochs, estimate + extra)
            solver = self.get_solver(copy.deepcopy(user_input), self.topology_obj)
            solver.set_num_epochs(user_input.instance.num_epochs)
            found = self.get_schedules(solver, user_input, self.topology_obj)
            extra = 2 * extra + 1
        return found

    def get_schedules(self, initial_solver: BaseFormulation, user_input: UserInputParams, topology_obj: Topology) -> Dict:
        """
            Finds the optimal schedule for the collective either directly or iteratively.
            In the direct method, the solver is instantiated to find the optimal solution in the given number of epochs.
            In the iterative method, the solution is found using binary search and in each iteration the solver is instantiated
                to find some feasible solution.
        """
        epoch_result_schedule_solver = {}
        if user_input.instance.solution_method == SolutionMethod.ONE_SHOT:
            # One shot
            result = initial_solver.encode_problem()
            schedule, schedule_json = initial_solver.get_schedule()
            if schedule:
                epochs_taken = initial_solver.find_demand_satisfied_k() + 1
                epoch_result_schedule_solver[epochs_taken] = {"result": result,
                                                            "schedule": (schedule, schedule_json),
                                                            "solver": initial_solver}
        else:
            # Iterative
            user_input.gurobi.solution_limit = 1
            lower_bound = 0
            upper_bound = user_input.instance.num_epochs
            tried_epochs = set()
            while lower_bound <= upper_bound:
                mid = math.ceil((upper_bound + lower_bound) / 2)
                if mid in tried_epochs:
                    break
                tried_epochs.add(mid)
                new_user_input = copy.deepcopy(user_input)
                new_user_input.instance.num_epochs = mid
                solver_inst = self.get_solver(new_user_input, topology_obj)
                solver = solver_inst
                result = solver_inst.encode_problem(use_one_less_epoch=True)
                schedule, schedule_json = solver_inst.get_schedule()
                if schedule:
                    epochs_taken = solver_inst.find_demand_satisfied_k() + 1
                    logging.debug(
                        f"Found a feasible schedule in {epochs_taken} epochs")
                    upper_bound = epochs_taken
                    epoch_result_schedule_solver[epochs_taken] = {"result": result,
                                                                "schedule": (schedule, schedule_json),
                                                                "solver": solver_inst}
                else:
                    lower_bound = mid
        return epoch_result_schedule_solver
    
    def solve_hierarchy(self, start: float) -> Dict:
        """
            Solves the collective LEVEL BY LEVEL instead of as one flat problem, and writes the
            result to the same place the flat path does.

            Everything hierarchy-specific stays inside this method: what comes back from
            solve_hierarchical is an ordinary flat schedule on the fine topology, so the output
            file means exactly what it means in the flat mode and ncclize needs no hierarchy
            awareness. The side artifacts (coarse schedule, identities, intra) land next to it
            under Schedules/ so a bad run can be diagnosed without re-solving.
        """
        from teccl.hierarchy import ring_solve
        from teccl.hierarchy.solve import solve_hierarchical, write_side_outputs

        user_input = self.user_input
        instance = user_input.instance
        topology = self.topology_obj
        self._require_hierarchy()

        if instance.intra_algo:
            # Read through ring_solve.intra_algo() everywhere, so assigning the module global is
            # how a caller selects the base-case algorithm. Validate it here rather than letting
            # it raise from inside the recursion, several levels deep.
            ring_solve.INTRA_ALGO = instance.intra_algo
        algo = ring_solve.intra_algo()

        prefix = instance.hierarchy_prefix or \
            f"{user_input.topology.name}_{self.demand.name}"
        if algo != ring_solve.ALGO_CROSSBAR:
            # Tag the non-default algorithm into the artifact names so an A/B cannot silently
            # overwrite its own baseline.
            prefix = f"{prefix}_{algo}"

        level_input = copy.deepcopy(user_input)
        # Levels are flat solves; without this the root level would recurse into this method again.
        level_input.instance.hierarchical = False
        # Every level solves through TECCLSolver, and the root level would otherwise write its
        # COARSE schedule over the user's output file -- which has to hold the flat one.
        level_input.instance.schedule_output_file = f"Schedules/{prefix}_coarse.json"
        # The left shift applies to the FINAL schedule, which the stitch builds; a level's own
        # timing is re-laid by the stitch, so a level never shifts its records.
        level_input.instance.left_shift = False

        # The fine demand is this solve's own (requested_demand, quantized like any other), so
        # num_chunks means the same thing in both modes: chunks per source per destination.
        info, solution = solve_hierarchical(
            topology, level_input, self.demand.name, instance.num_chunks,
            fine_demand=self.demand.tensor,
            prefix=prefix, debug=instance.debug, level_chunk=instance.level_chunk,
            left_shift=instance.left_shift, layout=self.demand.layout)
        subdivision = solution.resolution.subdivision if solution.resolution is not None else 1
        if self.demand.units is not None:
            # The demand's report, as a flat solve's formulation writes it (its labels are the root
            # layout refined by Q), plus every level's chunk unit and padding.
            from teccl.solvers.demand_report import attach_demand_section
            attach_demand_section(info, self.demand.units, topology, refinement=subdivision,
                                  levels=getattr(solution, "level_units", None))

        if instance.hierarchy_side_outputs and solution.resolution is not None:
            write_side_outputs(solution.resolution, solution.flows, prefix)
        # A reduction is written as the mirror of its dual; the stitch labels sub-chunks by the
        # root resolution's refinement Q.
        info = self._reduction_output(info, subdivision)

        output_file = instance.schedule_output_file or f"Schedules/{prefix}_flat.json"
        info["Solver_Time"] = time() - start
        self._write_schedule(info, output_file)
        self._write_replay(output_file)
        return info

    def solve(self):
        """
            Main function that first finds a feasible collective finish time to estimate the number of epochs required
             if user did not provide it. It then finds the optimal solution and outputs the schedule to the file.
        """
        start = time()
        logs_dir = pathlib.Path("Logs")
        logs_dir.mkdir(exist_ok=True)
        user_input = self.user_input
        solver = self.solver
        if user_input.instance.debug:
            logging.basicConfig(format='%(asctime)s %(message)s',
                                datefmt='%m/%d/%Y %I:%M:%S %p', level=logging.DEBUG, filename=user_input.instance.debug_output_file)

        if user_input.instance.dual_schedule_file:
            self.reuse_dual(start)
            return

        if user_input.instance.hierarchical:
            # The level-by-level path owns its own epoch sizing (each level derives its own from
            # its own chunk), so neither the feasible search nor get_schedules applies.
            self.solve_hierarchy(start)
            return

        if user_input.instance.left_shift and (
                not isinstance(solver, MILPFormulation)):
            # The left shift re-times Send records, and only the MILP's extraction produces them
            # on a flat solve: the LP's flows are fractional with no per-transmission records.
            logging.warning(
                f"left_shift is set but {type(solver).__name__} produces no Send records on a flat "
                f"solve; the schedule is written as solved")
            user_input.instance.left_shift = False

        estimated = user_input.instance.num_epochs == -1
        if estimated:
            # Search for a feasible time to estimate the number of epochs
            feasible_time, _ = self.feasible_solution_search(
                user_input, self.topology_obj, solver.epoch_duration)
            user_input.instance.num_epochs = math.ceil(
                feasible_time / solver.epoch_duration)
            solver.set_num_epochs(user_input.instance.num_epochs)

        epoch_result_schedule_solver = self.get_schedules(
            solver, user_input, self.topology_obj)
        if estimated and not epoch_result_schedule_solver:
            epoch_result_schedule_solver = self._extend_horizon(solver, user_input)
        timestamp = int(time())

        if epoch_result_schedule_solver:
            output_file = user_input.instance.schedule_output_file
            best_epochs = min(epoch_result_schedule_solver.keys())
            solver = epoch_result_schedule_solver[best_epochs]["solver"]
            # Expose the solved formulation (per_chunk_flow_paths populated) for hierarchical
            # post-processing, e.g. teccl.hierarchy.reconstruct.resolve_identities.
            self.best_solver = solver
            if user_input.instance.schedule_output_file == "":
                output_file = f'{user_input.topology.name}_{solver.num_nodes}-nodes_{solver.num_chunks}-chunks_{user_input.topology.chunk_size}-chunksize_{solver.solver_name}_{timestamp}.json'
            entry = epoch_result_schedule_solver[best_epochs]
            # A reduction is written as the mirror of its dual (teccl/reduction.py).
            entry["schedule"] = (entry["schedule"][0], self._reduction_output(entry["schedule"][1]))
            epoch_result_schedule_solver[best_epochs]["schedule"][1]["Solver_Time"] = time(
            ) - start
            self._write_schedule(
                epoch_result_schedule_solver[best_epochs]["schedule"][1], output_file)
            self._write_replay(output_file)


        else:
            logging.error("No schedule found with the given parameters")


