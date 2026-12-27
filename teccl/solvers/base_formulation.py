import logging
import math
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from teccl.gurobi_env import get_gurobi_env
from teccl.input_data import *
from teccl.solvers.demand import Demand, resolve_demand, solved_frame
from teccl.topologies.topology import Topology


class BaseFormulation(ABC):
    @abstractmethod
    def __init__(self, user_input: UserInputParams, topology: Topology,
                 demand: Optional[Demand] = None) -> None:
        """
            Base class for all the solvers which creates the model and the variables common across solvers.
            Sets the epoch duration and the number of epochs using the user input and the topology.

            `demand` is what this solve satisfies, in the unit its chunks stand for: a solve passes
            it explicitly (the user's requested demand, or a hierarchy level's quantized one -- see
            teccl/solvers/quantize.py). Omitted, the instance's collective is built on `topology`
            (resolve_demand), which is what a formulation constructed on its own gets.
        """
        self.user_input = user_input
        self.solver_name = ""
        self.topology = topology
        self.model = gp.Model('Base', env=get_gurobi_env())

        # What this solve satisfies, and what its entries mean (teccl.solvers.demand.Demand).
        # Under reduction_dual a reducing collective arrives as its multicast dual, the same
        # tensor, so nothing below ever sees a reduction.
        self.demand_spec = (solved_frame(user_input.instance, demand) if demand is not None
                            else resolve_demand(user_input.instance, self.topology))
        if self.demand_spec.root is not None:
            self._validate_root(self.demand_spec.root)
        self.demand = np.asarray(self.demand_spec.tensor, dtype=np.int32)
        # The name the schedule, the model and the log carry: what the user asked for, which every
        # level of a hierarchy is part of (Demand.name). A label only: nothing branches on it.
        self.collective_name = self.demand_spec.name or (
            user_input.instance.collective.name.lower() if user_input.instance.collective else
            "demand")

        self.num_nodes = len(self.topology.capacity)
        # num_chunks tracks the demand tensor's chunk axis exactly. For the ordinary path this
        # equals the requested num_chunks; an injected coarse demand uses a single weighted
        # slot, so num_chunks == 1 there.
        self.num_chunks = self.demand.shape[2]

        self.nodes = list(range(self.num_nodes))
        self.chunks = list(range(self.num_chunks))
        self.aux_var: List[dict] = []

        self.set_epoch_duration()
        self.set_num_epochs()

    def set_epoch_duration(self) -> None:
        """
            Sets the epoch duration based on the user input and the topology.
            If the user input is not -1, then the epoch duration is set to the user input.
            If the user input is -1, then the epoch duration is set to the fastest or slowest link in the topology,
                which means the time it takes for one chunk to go on the fastest or slowest link.
        """
        def alpha_check():
            """
                Checks if the alpha_epoch_duration_ratio_max is too large in which case the epoch duration is increased
                    to avoid large models. (Solution quality is not affected much as alpha dominates the collective finish time).           
            """
            min_alpha = self.topology.get_min_alpha()
            alpha_epoch_ratio = min_alpha / self.epoch_duration
            if alpha_epoch_ratio > self.user_input.instance.alpha_epoch_duration_ratio_max:
                logging.warning(f"alpha_epoch_ratio is too large. "
                                f"alpha_epoch_ratio = {alpha_epoch_ratio}. "
                                f"changing epoch_duration to alpha_epoch_ratio in the user input = {self.user_input.instance.alpha_epoch_duration_ratio_max}")
                self.epoch_duration = min_alpha / \
                    self.user_input.instance.alpha_epoch_duration_ratio_max
        # Both fields may be per-level lists; resolve_epoch_policy picks this level's entry (see
        # InstanceParams.level_depth). For a scalar -- every flat solve and every pre-existing
        # input file -- this returns the value unchanged, so nothing below this line changed.
        epoch_type, user_epoch_duration = resolve_epoch_policy(
            self.user_input.instance, self.user_input.instance.level_depth)
        if user_epoch_duration != -1:
            self.epoch_duration = user_epoch_duration
        # Read through the GETTERS, not the cached attributes. Topology.__init__ populates both
        # eagerly, so for a topology that is never re-expressed the two are the same value -- but a
        # level of the hierarchical solve rescales its capacity matrix after construction
        # (CoarseTopology.rescale_to_chunk), and only the getter recomputes. Reading the attribute
        # there yielded 0 and tripped the assert below with a message about the epoch multiplier,
        # which was not the problem.
        elif epoch_type == EpochType.FASTEST_LINK:
            self.epoch_duration = self.topology.get_epoch_duration_fast_link() * \
                self.user_input.instance.epoch_multiplier
            assert self.epoch_duration > 0, (
                f"non-positive epoch duration {self.epoch_duration}: fastest-link epoch is "
                f"{self.topology.get_epoch_duration_fast_link()} and epoch_multiplier is "
                f"{self.user_input.instance.epoch_multiplier}; both must be positive")
        elif epoch_type == EpochType.SLOWEST_LINK:
            self.epoch_duration = self.topology.get_epoch_duration_slow_link() * \
                self.user_input.instance.epoch_multiplier
            assert self.epoch_duration > 0, (
                f"non-positive epoch duration {self.epoch_duration}: slowest-link epoch is "
                f"{self.topology.get_epoch_duration_slow_link()} and epoch_multiplier is "
                f"{self.user_input.instance.epoch_multiplier}; both must be positive")
        else:
            raise ValueError(
                f"level_depth={self.user_input.instance.level_depth} resolved to epoch_type "
                f"{epoch_type} but its epoch_duration is -1 (unset). With the per-level list form, "
                f"the two must line up entry by entry: a level asking for USER_INPUT needs a real "
                f"duration at the SAME index of epoch_duration.")
        
        self.expected_epoch_duration = self.epoch_duration
        alpha_check()

    def set_num_epochs(self, epochs=100) -> None:
        if self.user_input.instance.num_epochs != -1:
            assert self.user_input.instance.num_epochs > 0, "Number of epochs in the user input is not positive"
            self.num_epochs = self.user_input.instance.num_epochs
        else:
            self.num_epochs = epochs
        self.epochs = list(range(self.num_epochs))

    def get_alpha_num_back(self, i: int, j: int) -> int:
        """
            The number of epochs required for a chunk to travel on the link (i,j) taking
            into account the link propagation delay.
            If the link has a propogation delay of 1 us, and the epoch is 0.5 us, then the chunk
            takes 2 additional epochs to reach j.
        """
        link_alpha = self.topology.alpha[i][j]
        if (link_alpha / self.epoch_duration) > self.user_input.instance.alpha_threshold:
            return math.ceil(
                link_alpha / self.epoch_duration)
        else:
            return 0

    def get_beta_num_back(self, i: int, j: int) -> int:
        """
            The number of extra epochs required for a chunk to travel on the link (i,j).
            If the link capacity is >= 1 chunk/sec, then there is no beta_num_back as the chunk can travel in one epoch.
            If the link capacity is < 1 chunk/sec, then the chunk needs to travel in multiple epochs.
            For example, if the link capacity is 0.5 chunk/sec, then the chunk needs to travel in 2 epochs.
            Since we account for one epoch implicity, this function returns 2-1 = 1 as the extra epoch.
        """
        epoch_capacity = self.topology.capacity[i][j] * self.epoch_duration
        return max(0, math.ceil(1 / epoch_capacity) - 1)

    class LinkType(Enum):
        GPU_GPU = 1
        SWITCH_GPU = 2
        GPU_SWITCH = 3
        SWITCH_SWITCH = 4

    def get_link_type(self, i, j) -> LinkType:
        if i not in self.topology.switch_indices and j not in self.topology.switch_indices:
            return self.LinkType.GPU_GPU
        elif i not in self.topology.switch_indices and j in self.topology.switch_indices:
            return self.LinkType.GPU_SWITCH
        elif i in self.topology.switch_indices and j in self.topology.switch_indices:
            return self.LinkType.SWITCH_SWITCH
        elif i in self.topology.switch_indices and j not in self.topology.switch_indices:
            return self.LinkType.SWITCH_GPU
        else:
            raise ValueError("Invalid link type")

    def _validate_root(self, root: int) -> None:
        """
            Validates that the configured root of a rooted collective (GATHER/BROADCAST) is a
            real GPU that participates in the collective (not out of range, not a switch, not a
            passive forwarding-only node).
        """
        gpus = len(self.topology.capacity)
        if root < 0 or root >= gpus:
            raise ValueError(f"root {root} is out of range for a topology with {gpus} nodes")
        if root in self.topology.switch_indices:
            raise ValueError(f"root {root} is a switch index and cannot source/sink demand")
        if root in self.topology.passive_indices:
            raise ValueError(f"root {root} is a passive index and cannot source/sink demand")

    # ---------------------------------------------------------------------------------
    # Objective wiring
    # ---------------------------------------------------------------------------------

    def write_demand_section(self, info: dict) -> None:
        """The "12-Demand" section of a solve that read a demand file (demand_report): its transfers
        in bytes and chunks, and a report against nccl-tests' bandwidth, which "5-Algo_Bandwidth"
        becomes, and the cut bound. Nothing is written for a uniform collective."""
        if self.demand_spec.units is None:
            return
        from teccl.solvers.demand_report import attach_demand_section
        attach_demand_section(info, self.demand_spec.units, self.topology,
                              getattr(self, "orbit_size", None))

    def write_participants(self, info: dict) -> None:
        """Record the GPUs taking part ("0-Participants"), so a schedule describes its own
        participation: a demand file's, or the ones active_node_indices / passive_node_indices
        leave."""
        active = (self.demand_spec.layout.ranks if self.demand_spec.units is not None
                  else getattr(self.topology, "active_indices", None))
        if active is not None:
            info["0-Participants"] = list(active)

    def host_indices(self) -> List[int]:
        """
            The nodes that are hosts (GPUs): everything that is not a switch. Traffic a host
            carries for a source other than itself is *relay* traffic -- see
            hierarchical_objective_tiers.

            Passive nodes are deliberately INCLUDED. "Passive" only means the node originates
            and consumes no demand of its own; on real hardware it is still a GPU, so relaying
            through it costs the same local copy, kernel launches and link occupancy as
            relaying through any other GPU. Only a switch relays for free (in the sense the
            relay tier cares about), which is why switches are the sole exclusion.
        """
        switches = set(self.topology.switch_indices)
        return [n for n in self.nodes if n not in switches]

    def switch_ingress_links(self) -> List[Tuple[int, int]]:
        """
            Every link that ENTERS a switch -- gpu->switch and switch->switch alike. One unit of
            flow here is one hop of a switch chain, so summing flow over these links measures
            chain LENGTH: a direct gpu->gpu route scores 0, gpu->switch->gpu scores 1, and
            gpu->leaf->spine->leaf->gpu scores 3. (Counting only switch->switch links would
            score the first two identically, and a chain of one switch is still a chain.)
        """
        switches = set(self.topology.switch_indices)
        return [
            (i, j)
            for i in self.nodes
            for j in switches
            if self.topology.capacity[i][j] > 0
        ]

    def switch_uplink_links(self) -> List[Tuple[int, int]]:
        """
            The switch_ingress_links that do not go DOWN: a GPU into its first switch, and a switch
            into a switch whose level (teccl/solvers/switch_levels.switch_levels: hops from the
            nearest non-switch node) is no lower -- up, or sideways between peers. Flow on these is
            flow sent up the network; the downward half of every route is free. On a leaf/spine
            fabric gpu->leaf->gpu scores 1 and gpu->leaf->spine->leaf->gpu 2; on pod_tapered_256gpu
            a delivery across pods scores 3 (host->RTSW->CTSW->ATSW) and one inside a rack 1.
        """
        from teccl.solvers.switch_levels import switch_levels
        level = switch_levels(self.topology.capacity, self.topology.switch_indices)
        return [(i, j) for (i, j) in self.switch_ingress_links() if level[j] >= level[i]]

    TRAFFIC_TIERS = ("switch_chain", "uplink")

    def traffic_tier(self, kind: str = None) -> Tuple[str, List[Tuple[int, int]]]:
        """(name, links) of the LEXICOGRAPHIC traffic tier, by InstanceParams.traffic_tier (or
        `kind`): every unit of flow on these links costs one."""
        kind = kind or self.user_input.instance.traffic_tier
        if kind == "switch_chain":
            return kind, self.switch_ingress_links()
        if kind == "uplink":
            return kind, self.switch_uplink_links()
        raise ValueError(f"InstanceParams.traffic_tier is {kind!r}; give 'switch_chain' or 'uplink'")

    def makespan_tier(self, met_fractions, earliest: int = 0) -> gp.LinExpr:
        """
            Tier 0 of ObjectiveType.LEXICOGRAPHIC: the collective's finish time, as an expression
            to MINIMIZE. One indicator per epoch, all_met[k] <= every demand's met indicator at
            the end of k; the tier is -sum_k all_met[k], i.e. minus the number of epochs in which
            everything is already done, which is the horizon minus the finish epoch.

            met_fractions(k) yields, for epoch k, expressions that are BINARY and equal 1 exactly
            when a demand is fully met by the end of k (the MILP's total_demand_sat), so the
            indicator can be continuous -- at an integer point it equals their minimum, 0 or 1.
            With continuous met fractions it would reward a fraction of every demand early over
            finishing them all sooner; see LPFormulation.hierarchical_objective_tiers for why
            the LP has no tier 0.

            earliest: the first epoch by whose end every demand can possibly be met (the MILP's
            makespan_lower_bound). The indicators of the epochs before it are fixed at 0 (upper
            bound 0, no rows), which only states what every schedule already satisfies; the tier's
            lower bound from variable bounds is then -(num_epochs - earliest)
            (lexicographic.bound_floor).
        """
        tier = gp.LinExpr(0.0)
        for k in self.epochs:
            if k < earliest:
                tier.add(self.model.addVar(0, 0, vtype=GRB.CONTINUOUS, name=f'makespan_met_{k}'),
                         -1.0)
                continue
            all_met = self.model.addVar(0, 1, vtype=GRB.CONTINUOUS, name=f'makespan_met_{k}')
            for n, met in enumerate(met_fractions(k)):
                self.model.addConstr(all_met <= met, name=f'makespan_met_{k}_{n}')
            tier.add(all_met, -1.0)
        return tier

    def hierarchical_objective_tiers(self) -> List[Tuple[str, gp.LinExpr, float]]:
        """
            The tiers of ObjectiveType.LEXICOGRAPHIC, HIGHEST priority first, as
            (name, expression-to-MINIMIZE, relative tolerance the next tiers may degrade it by).
            Implemented per formulation because the flow/demand variables differ in shape
            (the MILP carries a chunk index the LP does not).
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement ObjectiveType.LEXICOGRAPHIC")

    # Whether ObjectiveType.LEXICOGRAPHIC is solved one tier at a time by the formulation itself
    # (MILPFormulation, teccl/solvers/lexicographic.py) instead of by one Gurobi multi-objective
    # optimize().
    SEQUENTIAL_LEXICOGRAPHIC = False

    def apply_objective(self) -> None:
        """
            Install the objective selected by InstanceParams.objective_type on self.model.

            Every objective except LEXICOGRAPHIC is a single weighted LinExpr built by the
            formulation's objective_formulation(). LEXICOGRAPHIC instead installs one Gurobi
            objective per tier with strictly decreasing priority, so Gurobi optimizes them in
            order and only ever breaks ties of the higher tiers -- no cross-tier weight
            calibration, which is what a single blended objective (e.g.
            TOTAL_DEMAND_MIN_SWITCH_HOPS's GAMMA) has to get right by hand. A formulation that
            solves the tiers itself (SEQUENTIAL_LEXICOGRAPHIC) gets them in self.objective_tiers
            and only the first installed.
        """
        objective_type = self.user_input.instance.objective_type
        if objective_type != ObjectiveType.LEXICOGRAPHIC:
            self.model.setObjective(self.objective_formulation(objective_type))
            return

        tiers = self.hierarchical_objective_tiers()
        # Tier names in pass order, for code that needs a tier's index after the fact: calling
        # hierarchical_objective_tiers() again would rebuild its auxiliaries (makespan_met_*).
        self.objective_tier_names = [name for name, _, _ in tiers]
        self.model.ModelSense = GRB.MINIMIZE
        if self.SEQUENTIAL_LEXICOGRAPHIC:
            self.objective_tiers = tiers
            self.model.setObjective(tiers[0][1])
            return
        self.model.NumObj = len(tiers)
        for index, (name, expr, rel_tol) in enumerate(tiers):
            # priority is highest-first; the last tier keeps no slack of its own.
            self.model.setObjectiveN(
                expr, index=index, priority=len(tiers) - index,
                reltol=rel_tol, name=name)
        logging.debug(
            "Lexicographic objective installed: " +
            " > ".join(f"{name} (reltol {rel_tol})" for name, _, rel_tol in tiers))

    def set_gurobi_params(self) -> None:
        self.model.Params.OutputFlag = self.user_input.gurobi.output_flag
        self.model.Params.TimeLimit = self.user_input.gurobi.time_limit * 60 * 60
        self.model.Params.FeasibilityTol = self.user_input.gurobi.feasibility_tol
        self.model.Params.IntFeasTol = self.user_input.gurobi.intfeas_tol
        self.model.Params.OptimalityTol = self.user_input.gurobi.optimality_tol
        self.model.Params.MIPGap = self.user_input.gurobi.mip_gap
        self.model.Params.Crossover = self.user_input.gurobi.crossover
        self.model.Params.MIPFocus = self.user_input.gurobi.mip_focus
        self.model.Params.Method = self.user_input.gurobi.method
        self.model.Params.NodeMethod = self.user_input.gurobi.node_method
        self.model.Params.Heuristics = self.user_input.gurobi.heuristics
        self.model.Params.Presolve = self.user_input.gurobi.presolve
        self.model.Params.SolutionLimit = self.user_input.gurobi.solution_limit
        self.model.Params.PreSOS1BigM = 1e6
        self._set_tier_params()

    def _set_tier_params(self) -> None:
        """InstanceParams.objective_tier_time_limit (hours per tier) on the multi-objective passes.

        Pass i is tier i: apply_objective gives tier i priority len(tiers) - i, and Gurobi runs the
        passes in decreasing priority. Called last in set_gurobi_params because a pass environment
        is a copy of the model's settings at the time it is created -- created any earlier, it would
        miss the tolerances and limits set above. A sequential formulation reads the limits itself,
        one solve per tier (teccl/solvers/lexicographic.py).
        """
        instance = self.user_input.instance
        if instance.objective_type != ObjectiveType.LEXICOGRAPHIC:
            return
        limits = instance.objective_tier_time_limit or []
        num_tiers = len(self.objective_tier_names)
        if len(limits) > num_tiers:
            raise ValueError(f"objective_tier_time_limit has {len(limits)} entries but the "
                             f"lexicographic objective has {num_tiers} tiers")
        if self.SEQUENTIAL_LEXICOGRAPHIC:
            return
        self.model.update()       # NumObj, set in apply_objective, reads 1 until the update
        for index, hours in enumerate(limits):
            if hours is not None:
                self.model.getMultiobjEnv(index).setParam("TimeLimit", hours * 60 * 60)

    @abstractmethod
    def get_schedule(self) -> None:
        pass
