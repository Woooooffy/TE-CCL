import logging
import math
from abc import ABC, abstractmethod
from typing import List, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from teccl.gurobi_env import get_gurobi_env
from teccl.input_data import *
from teccl.solvers.demand import resolve_demand
from teccl.topologies.topology import Topology


class BaseFormulation(ABC):
    @abstractmethod
    def __init__(self, user_input: UserInputParams, topology: Topology) -> None:
        """
            Base class for all the solvers which creates the model and the variables common across solvers.
            Sets the epoch duration and the number of epochs using the user input and the topology.
        """
        self.user_input = user_input
        self.solver_name = ""
        self.topology = topology
        self.model = gp.Model('Base', env=get_gurobi_env())

        # What this solve satisfies, and what its entries mean (teccl.solvers.demand.Demand). A
        # hierarchy level's coarse topology carries its own demand (`demand_override`, the
        # coarsification of the fine demand), so a coarse solve routes the aggregated inter-cell
        # volumes instead of regenerating a per-chunk demand for the collapsed graph; otherwise
        # the requested collective is built here. Under reduction_dual a reducing collective
        # arrives as its multicast dual, the same tensor, so nothing below ever sees a reduction.
        self.demand_spec = resolve_demand(user_input.instance, self.topology)
        if self.demand_spec.root is not None:
            self._validate_root(self.demand_spec.root)
        self.demand = np.asarray(self.demand_spec.tensor, dtype=np.int32)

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

    def makespan_tier(self, met_fractions) -> gp.LinExpr:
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
        """
        tier = gp.LinExpr(0.0)
        for k in self.epochs:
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

    def apply_objective(self) -> None:
        """
            Install the objective selected by InstanceParams.objective_type on self.model.

            Every objective except LEXICOGRAPHIC is a single weighted LinExpr built by the
            formulation's objective_formulation(). LEXICOGRAPHIC instead installs one Gurobi
            objective per tier with strictly decreasing priority, so Gurobi optimizes them in
            order and only ever breaks ties of the higher tiers -- no cross-tier weight
            calibration, which is what a single blended objective (e.g.
            TOTAL_DEMAND_MIN_SWITCH_HOPS's GAMMA) has to get right by hand.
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
        self.model.Params.Heuristics = self.user_input.gurobi.heuristics
        self.model.Params.Presolve = self.user_input.gurobi.presolve
        self.model.Params.SolutionLimit = self.user_input.gurobi.solution_limit
        # self.model.Params.NoRelHeurTime = 1200
        self.model.Params.PreSOS1BigM = 1e6
        # self.model.Params.Cuts = 1
        # self.model_.Params.RINS = 5000
        # self.model_.Params.Threads = 80
        self._set_tier_params()

    def _set_tier_params(self) -> None:
        """Per-tier Gurobi settings, one multi-objective pass per tier: the automatic cost-tier
        stops (_set_cost_tier_stops) and InstanceParams.objective_tier_time_limit.

        Pass i is tier i: apply_objective gives tier i priority len(tiers) - i, and Gurobi runs the
        passes in decreasing priority. Called last in set_gurobi_params because a pass environment
        is a copy of the model's settings at the time it is created -- created any earlier, it would
        miss the tolerances and limits set above.
        """
        instance = self.user_input.instance
        if instance.objective_type != ObjectiveType.LEXICOGRAPHIC:
            return
        self.model.update()       # NumObj, set in apply_objective, reads 1 until the update
        limits = instance.objective_tier_time_limit or []
        if len(limits) > self.model.NumObj:
            raise ValueError(f"objective_tier_time_limit has {len(limits)} entries but the "
                             f"lexicographic objective has {self.model.NumObj} tiers")
        self._set_cost_tier_stops(limits)
        self._set_last_tier_gap()
        for index, hours in enumerate(limits):
            if hours is not None:
                self.model.getMultiobjEnv(index).setParam("TimeLimit", hours * 60 * 60)

    # Relative MIPGap and time limit of the LAST lexicographic tier of a MIP; the pass stops at
    # whichever comes first. Every tier above it is solved to the global gap, because its value is
    # pinned for the tiers below (makespan, the first tier, is solved exactly); the last tier pins
    # nothing, so closing it only buys a certificate on a secondary cost. Measured on the
    # makespan > switch_chain (hops into switches) tiers, 2026-11-28/29:
    #   SyCCL 32-GPU AllGather / ReduceScatter: the gap fell below 10% about 170 s / 430 s into the
    #     tier (AllGather at 238 against its final 232; ReduceScatter at its final 352), and the
    #     last improvement of either came by about 320 s into the tier.
    #   rail_optimized_256gpu_dual_plane b4: the bound is the trivial 64, so no gap below ~49% is
    #     reachable and the time limit decides; the pre-root search is at ~240 after 810 s (~150
    #     at 4000 s, 125 at 6430 s), and the flat finish moves by at most 2-3 fine epochs (~0.5%)
    #     across those incumbents.
    # The run's own time limit still applies on top (_last_tier_limit), and objective_tier_time_limit
    # overrides the last tier's limit when it names one.
    LAST_TIER_MIP_GAP = 0.10
    LAST_TIER_TIME_LIMIT = 900.0

    # Root-LP algorithm of the LAST tier, used only while GurobiParams.method is automatic (-1):
    # barrier alone. On rail_optimized_256gpu_dual_plane b4 the automatic choice, concurrent LP,
    # hung: its barrier proved the 1% gap at ~1040 s ("Objective cutoff exceeded"), and the pass
    # then sat in "Waiting for other threads to finish" until the 2 h cap -- 6.3 work units in
    # 6160 s, so the simplex threads were blocked, not computing. It hung the same way in both
    # deterministic (Method 4, the automatic pick) and non-deterministic (Method 3) concurrent, so
    # the cure is not to run concurrent at all, and barrier is the algorithm that finished. If the
    # bound misses the gap, barrier is followed by crossover before the search goes on.
    LAST_TIER_METHOD = 2

    def _last_tier_limit(self) -> float:
        """Seconds the last tier's pass may run: LAST_TIER_TIME_LIMIT, within the run's limit."""
        return min(self.LAST_TIER_TIME_LIMIT, self.model.Params.TimeLimit)

    def _set_last_tier_gap(self) -> None:
        """Let the last tier of a MIP stop at LAST_TIER_MIP_GAP instead of the global MIPGap (kept
        if it is already looser) or after LAST_TIER_TIME_LIMIT, whichever comes first, and solve its
        root LP with LAST_TIER_METHOD unless the user chose an LP method. _set_tier_params applies
        objective_tier_time_limit afterwards, so a limit named there wins."""
        if not self.model.IsMIP or self.model.NumObj < 2:
            return
        gap = max(self.LAST_TIER_MIP_GAP, self.model.Params.MIPGap)
        last = self.model.NumObj - 1
        env = self.model.getMultiobjEnv(last)
        env.setParam("MIPGap", gap)
        limit = self._last_tier_limit()
        env.setParam("TimeLimit", limit)
        method = self.model.Params.Method
        if method == -1:
            method = self.LAST_TIER_METHOD
            env.setParam("Method", method)
        names = getattr(self, "objective_tier_names", None) or [""] * self.model.NumObj
        self.model.message(f"objective {last + 1} ({names[last]}) is the last tier: "
                           f"MIPGap {gap:g}, time limit {limit:g} s, root LP Method {method}")

    # Pre-root heuristic budget of a cost tier (_set_cost_tier_stops): seconds per model nonzero,
    # capped. Scaled to the model because the search runs its whole budget whenever it does not
    # reach the floor, and that loss has to stay small next to the root LP it is racing -- ~0.5 s
    # on a few-thousand-nonzero test model, the cap on rail_optimized_256gpu_dual_plane b4
    # (6.5M nonzeros), whose host_relay root LP took 7000 s.
    COST_TIER_NOREL_SECONDS_PER_NZ = 1e-4
    COST_TIER_NOREL_MAX_SECONDS = 600.0
    # Share of a cost tier's own time limit (objective_tier_time_limit) its search gets instead.
    # A tier given a limit is one not expected to close, so its time is worth more to the search
    # than to the root LP and cut loop: on rail_optimized_256gpu_dual_plane b4 the switch_chain
    # search took 1074 -> 169 in 300 s and was still improving, while the 55 min after the root
    # (bound 64, against an optimum of at least 119) changed nothing. The rest stays with the root
    # LP, which still proves optimality where its bound meets the incumbent.
    COST_TIER_NOREL_SHARE_OF_LIMIT = 0.9
    # The LAST tier's search, when objective_tier_time_limit names no limit for it: it hands nothing
    # to a later tier, so it may take most of the tier's own limit (COST_TIER_NOREL_SHARE_OF_LIMIT of
    # LAST_TIER_TIME_LIMIT) instead of the 600 s cap, still scaled to the model so a small model
    # whose search misses the floor leaves its branch-and-bound the time (the SyCCL 32-GPU
    # AllGather's last tier improved only in branch-and-bound). On rail_optimized_256gpu_dual_plane b4 (6.5M nonzeros, the cap) the into-switch
    # switch_chain search took 1317 -> 267 in its 600 s and was still falling, then the root LP
    # (bound 64, against a known feasible 153) and 6100 s of root cut loop changed nothing; on the
    # SyCCL 32-GPU models (~0.1M nonzeros) this is ~100 s.
    LAST_TIER_NOREL_SECONDS_PER_NZ = 1e-3

    def _set_cost_tier_stops(self, limits) -> None:
        """Pre-root NoRel search for every MIP tier after the first, and let a COST tier stop the
        moment it reaches its floor, without a root LP.

        A COST tier is one whose objective has no negative coefficient on a variable with a
        finite lower bound: every term only charges activity, so its floor -- the value with every
        variable at its lower bound -- is a true lower bound, and any schedule that reaches it is
        optimal. The LP's host_relay and switch_chain and the MILP's switch_chain are cost tiers (floor
        0: no relay, no switch hop); makespan and latency are not -- they reward progress, and
        their floor (everything met at epoch 0) is never feasible.

        A cost tier often reaches its floor: on rail_optimized_256gpu_dual_plane b4 host_relay
        (then a MILP tier too) is 0. Gurobi still spent 2 h on that tier's root LP (7000 s of crossover) only to bound it
        at 0, and its heuristics found the 0-relay schedule 5 s after the root. So every tier after
        the first gets
          NoRelHeurTime = budget     Gurobi's no-relaxation heuristic, the one heuristic that runs
                                     BEFORE the root LP, searches from the previous tier's solution;
        and a cost tier also gets
          BestObjStop = floor        stop as soon as an incumbent reaches it -- exact, since
                                     nothing can be below it, and the next tier is then held to
                                     the same value a fully solved pass would hand it.
        If the search misses the floor the pass falls back to the root LP as before, and the budget
        is the only cost. A tier that is not a cost tier (the LP's latency) simply starts
        its root from the searched schedule. The first tier is left alone: it has no previous
        solution to start from.
        The budget is COST_TIER_NOREL_SHARE_OF_LIMIT of the tier's time limit (`limits`, hours per
        tier, objective_tier_time_limit) when it has one, else scaled to the model size: capped at
        COST_TIER_NOREL_MAX_SECONDS for a tier with tiers after it, and at
        COST_TIER_NOREL_SHARE_OF_LIMIT of the last tier's own limit (_last_tier_limit) for the last.
        """
        if not self.model.IsMIP:
            return
        size_budget = min(self.COST_TIER_NOREL_MAX_SECONDS,
                          self.COST_TIER_NOREL_SECONDS_PER_NZ * self.model.NumNZs)
        last_budget = min(self.LAST_TIER_NOREL_SECONDS_PER_NZ * self.model.NumNZs,
                          self.COST_TIER_NOREL_SHARE_OF_LIMIT * self._last_tier_limit())
        last_budget = max(last_budget, size_budget)
        names = getattr(self, "objective_tier_names", None) or [""] * self.model.NumObj
        for index in range(1, self.model.NumObj):
            floor = self._cost_floor(self.model.getObjective(index))
            hours = limits[index] if index < len(limits) else None
            if hours is not None:
                budget = self.COST_TIER_NOREL_SHARE_OF_LIMIT * hours * 60 * 60
            elif index == self.model.NumObj - 1:
                budget = last_budget
            else:
                budget = size_budget
            env = self.model.getMultiobjEnv(index)
            # Every tier after the first gets the pre-root search, not only cost tiers: a tier that
            # is not a cost tier would otherwise start from the previous tier's arbitrary
            # schedule. Only a cost tier has a floor to stop at.
            env.setParam("NoRelHeurTime", budget)
            if floor is None:
                self.model.message(f"objective {index + 1} ({names[index]}) is not a cost tier: "
                                   f"no floor stop, {budget:.1f} s of pre-root NoRel search")
                continue
            env.setParam("BestObjStop", floor)
            # In the Gurobi log, which a pass environment's settings do not show up in.
            self.model.message(f"objective {index + 1} ({names[index]}) is a cost tier: stop at "
                               f"its floor {floor:g}, {budget:.1f} s of pre-root NoRel search")

    def _cost_floor(self, expr: gp.LinExpr):
        """expr's value with every variable at its lower bound, if no term can go below that
        (every coefficient >= 0 on a variable with a finite lower bound); else None."""
        size = expr.size()
        if size == 0:
            return float(expr.getConstant())
        coeffs = np.array([expr.getCoeff(t) for t in range(size)])
        if (coeffs < 0).any():
            return None
        lbs = np.array(self.model.getAttr("LB", [expr.getVar(t) for t in range(size)]))
        if (lbs <= -GRB.INFINITY).any():
            return None
        return float(expr.getConstant() + coeffs @ lbs)

    @abstractmethod
    def get_schedule(self) -> None:
        pass
