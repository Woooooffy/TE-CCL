from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple, Union


@dataclass
class TopologyParams:
    name: str = "DGX1"
    chassis: int = 1
    chunk_size: float = 1 # in GB
    alpha: tuple = (0 ,0) # (link alpha, switch alpha)
    side_length: int = 4 # Only for Mesh and Torus topology
    passive_node_indices: tuple = ()  # GPU indices present (can forward) but excluded from this collective's demand
    # The complement form: the GPUs that TAKE PART, every other GPU being passive. Give whichever
    # list is shorter, never both (Topology.__init__ resolves this to passive_indices, the only
    # form anything downstream reads). Both lists take node ids, the topology's own numbering, and
    # either may abbreviate a run of ids as an inclusive "lo-hi" string, e.g. ["0-7", 64, "70-71"].
    # None = not given; an empty list is an error (a collective needs two participants).
    active_node_indices: tuple = None
    # Path to a `.topo` file in the topology DSL (teccl/topologies/topology-dsl-frontend). When
    # set it SELECTS the topology -- TECCLSolver.get_topology builds a DslTopology from the file
    # instead of looking `name` up among the hand-written classes, and `name` stays a free-form
    # label (it is what output filenames are built from). Empty => the named built-in.
    topo_file: str = ""
    # Switch indices whose forwarding is externally programmable, i.e. the switches ncclize is
    # allowed to emit a routing table for. None => use the topology class's default (see
    # Topology.default_programmable_switch_indices, which permits every switch). Set it to
    # restrict emission to e.g. the network switches only, leaving self-routing fabrics such as
    # intra-node NVSwitches out of the table. Does NOT affect the solve -- routing/capacity still
    # use every switch; it only scopes the emitted switch program.
    programmable_switch_indices: tuple = None
    # Switches that can REDUCE in the network (SHARP, NVLS, a Tofino aggregator): a subset of the
    # programmable switches. None => none, so a reducing collective reduces at GPUs only. Read
    # only by a reducing collective, whose dual solve may copy exactly at these switches
    # (teccl/reduction_design.md, section 5).
    reducing_switch_indices: tuple = None
    # Per reducing switch, the resources an in-switch reduction uses (section 5.2-5.4). None =>
    # unbounded. reduce_state_gb: memory for partial sums, in GB. reduce_max_fanin: streams one
    # reduction may merge. reduce_throughput: aggregation rate in GB/s, summed over the streams
    # it merges.
    reduce_state_gb: float = None
    reduce_max_fanin: int = None
    reduce_throughput: float = None

@dataclass
class GurobiParams:
    time_limit: float = 2           # in hrs https://www.gurobi.com/documentation/10.0/refman/timelimit.html 
    feasibility_tol: float = 1e-4   # https://www.gurobi.com/documentation/10.0/refman/feasibilitytol.html
    intfeas_tol: float = 1e-4       # https://www.gurobi.com/documentation/10.0/refman/intfeastol.html
    optimality_tol: float = 1e-4    # https://www.gurobi.com/documentation/10.0/refman/optimalitytol.html
    output_flag: int = 1            # https://www.gurobi.com/documentation/10.0/refman/outputflag.html
    log_file: str = ""              # https://www.gurobi.com/documentation/10.0/refman/logfile.html#parameter:LogFile
    log_to_console: int = 0         # https://www.gurobi.com/documentation/10.0/refman/logtoconsole.html
    mip_gap: float = 1e-4           # https://www.gurobi.com/documentation/10.0/refman/mipgap2.html
    mip_focus: int = 0              # https://www.gurobi.com/documentation/10.0/refman/mipfocus.html    
    crossover: int = -1             # https://www.gurobi.com/documentation/10.0/refman/crossover.html
    method: int = -1                # https://www.gurobi.com/documentation/10.0/refman/method.html
    node_method: int = -1           # https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html#nodemethod (with method 2 + crossover 0, the only way to skip crossover at a MIP root)
    heuristics: float = 0.05        # https://www.gurobi.com/documentation/9.5/refman/heuristics.html
    presolve: int = -1              # https://www.gurobi.com/documentation/9.5/refman/presolve.html
    solution_limit: int = 2000000 # https://www.gurobi.com/documentation/9.5/refman/solutionlimit.html

class ObjectiveType(Enum):
    """
        Different objective functions for AllGather.
        1 - BINARY_USED_EPOCHS - Uses a binary variable for each epoch and minimizes the number of used epochs.
        2 - TOTAL_DEMAND - Gives a reward starting from the epoch all the demands are met.
        3 - PAPER - For each demand met, gives a reward starting from the epoch the demand is met.
        5 - TOTAL_DEMAND_MIN_SWITCH_HOPS - Identical reward to TOTAL_DEMAND, plus a tiny per-hop
            penalty on flow crossing switch->switch links (e.g. leaf<->spine). Among solutions
            that finish in the same epoch (the TOTAL_DEMAND term dominates), this makes the
            solver prefer routes with fewer switch relays -- e.g. a direct leaf hop over a spine
            detour. The penalty is scaled far below the completion reward so it acts purely as a
            tie-breaker and never trades completion time for fewer hops.
        6 - LEXICOGRAPHIC - A hierarchical (lexicographic) objective solved with Gurobi's
            multi-objective support, in strictly decreasing priority. The tiers differ by
            formulation (LPFormulation / MILPFormulation.hierarchical_objective_tiers):
              LP    latency > host relay > switch chain
              MILP  makespan > last epoch (only with InstanceParams.reduce_last_epoch) >
                    host relay (unless InstanceParams.reduce_relay is off) >
                    switch chain
            where
              makespan       MILP only: the epoch by which EVERY demand is met (the collective's
                             finish time), so the tiers below only choose among the fastest
                             schedules,
              last epoch     MILP only: how many demands complete in the schedule's last epoch, so
                             schedules of the same makespan are told apart by how much arrives
                             at the very end,
              latency        LP only: the demand-weighted completion time,
              host relay     the volume a GPU forwards on behalf of another GPU. On the LP it
                             burns that host's link bandwidth and its copy engines; on the MILP it
                             is what makes dependency chains long, see
                             MILPFormulation.hierarchical_objective_tiers,
              switch chain   the number of switch hops the volume takes (flow entering a switch):
                             a direct link over a one-switch path, and a one-switch path over a
                             leaf->spine->leaf detour.
            Unlike option 5 -- which folds the switch-hop term into ONE objective with a hand
            tuned GAMMA and so depends on that constant being small enough -- the tiers here
            are enforced by the solver: a lower tier can never degrade a higher one by more
            than the tolerance you allow it (InstanceParams.objective_*_rel_tol, all 0 by
            default = pure lexicographic).
    """
    BINARY_USED_EPOCHS = 1
    TOTAL_DEMAND = 2
    PAPER = 3
    TOTAL_DEMAND_MIN_SWITCH_HOPS = 5
    LEXICOGRAPHIC = 6

class Collective(Enum):
    """The uniform collectives, sized by InstanceParams.num_chunks. Any other demand, AllToAllV and
    AllGatherV included, is written in a demand file (InstanceParams.demand_file)."""
    ALLGATHER = 1
    ALLTOALL = 2
    GATHER = 3    # every (non-root) GPU sends its distinct data to a single root GPU
    BROADCAST = 4 # a single root GPU sends its data to every other GPU
    # Reducing collectives, solved as their multicast dual on the transposed topology and mirrored
    # in time (teccl/reduction.py, teccl/reduction_design.md).
    REDUCE_SCATTER = 5  # GPU s ends with the reduction of every GPU's shard s
    REDUCE = 6          # the root ends with the reduction of every GPU's data

class Formulation(Enum):
    """
        Which solver formulation to use for the collective.
            1 - MILP - The chunk-level integer program (MILPFormulation; it is demand-tensor
                       driven and never branches on the collective). Supports
                       switch/GPU copy. Implemented for ALLGATHER and ALLTOALL. A chunk here is
                       INDIVISIBLE and so takes ONE path end to end, which is what makes
                       num_chunks=1 the single-path (no per-pair multipath, ring-like) baseline
                       the LP optimum is measured against.
            2 - LP   - The continuous per-source flow LP (LPFormulation). Demand-matrix driven and
                       collective-agnostic; the default for AllToAll, and usable for AllGather only
                       when switch_copy is disabled (the LP cannot represent copy/replication). It
                       may SPLIT one demand across several paths.
        Leave unset (None) on InstanceParams to use the per-collective default:
            ALLGATHER -> MILP, ALLTOALL -> LP. The defaults are historical, not a restriction:
            AllToAll runs on either formulation, and which one you pick is the multipath question
            above, not a capability question.
    """
    MILP = 1
    LP = 2

class EpochType(Enum):
    """ 
        Epoch_type is used to set the epoch duration. 
            1 - FASTEST_LINK - set epoch duration based on the fastest link (fine-grained epoch duration)
            2 - SLOWEST_LINK - set epoch duration based on the slowest link (coarse-grained epoch duration)
            3 - USER_INPUT - uses the input epoch duration 
    """
    FASTEST_LINK = 1
    SLOWEST_LINK = 2    
    USER_INPUT = 3


def resolve_epoch_policy(instance: "InstanceParams", depth: int = 0) -> Tuple["EpochType", float]:
    """
        The (epoch_type, epoch_duration) pair that applies at hierarchy level `depth`.

        Both fields accept either a SCALAR -- the same policy at every level, which is what every
        flat solve and every pre-existing input file uses -- or a LIST indexed by level depth, so a
        hierarchical solve can size each level's epoch differently. Depths past the end of a list
        take its LAST entry, so `[a, b]` means "a at the root, b everywhere below", and a 1-element
        list is identical to the scalar.

        WHY A LEVEL WANTS ITS OWN EPOCH. The epoch is the model's time quantum, and the makespan is
        always a whole number of them, so the epoch decides how much is lost to the final ceiling.
        FASTEST_LINK/SLOWEST_LINK size it from a LINK, which on a tapered topology is unrelated to
        the CUT that actually binds: on TwoPodRail the fastest coarse link is a 50 GB/s spine
        uplink while the binding constraint is the 4-leaf spine cut, and the mismatch costs a
        whole ceiling epoch (5.33 -> 6, 11%). Pinning the root's epoch so the cut bound lands on
        an integer recovers that -- but the same value would be badly wrong one level down, where
        the fabric is a 900 GB/s NVSwitch. Hence per-level, not global.

        The two fields are resolved TOGETHER at one depth: mixing a scalar epoch_type with a list
        epoch_duration is allowed (the scalar simply applies at every depth), but the pair handed
        back always comes from the same level.
    """
    def at(value, name):
        if not isinstance(value, (list, tuple)):
            return value
        if not value:
            raise ValueError(f"InstanceParams.{name} is an empty list; give a scalar or at least "
                             f"one entry")
        return value[min(depth, len(value) - 1)]
    epoch_type = at(instance.epoch_type, "epoch_type")
    epoch_duration = at(instance.epoch_duration, "epoch_duration")
    if not isinstance(epoch_type, EpochType):
        epoch_type = EpochType(epoch_type)
    return epoch_type, float(epoch_duration)

def _at_depth(value, depth: int, name: str):
    """A scalar, or the entry of a per-level list for hierarchy `depth` (the last entry for every
    deeper level). The list convention resolve_epoch_policy documents, shared by every per-level
    InstanceParams field."""
    if not isinstance(value, (list, tuple)):
        return value
    if not value:
        raise ValueError(f"InstanceParams.{name} is an empty list; give a scalar or at least "
                         f"one entry")
    return value[min(depth, len(value) - 1)]


def resolve_formulation(instance: "InstanceParams", depth: int = 0) -> Optional["Formulation"]:
    """The formulation at hierarchy level `depth` (scalar or per-level list), or None when unset.

    None is NOT resolved to a default here, because the default depends on the mode: a flat solve
    uses the per-collective default (TECCLSolver._resolve_formulation: ALLGATHER -> MILP), while a
    hierarchical level uses LP (hierarchy.solve.level_formulation). Keeping that choice with the
    caller is what stops a hierarchical allgather that never named a formulation from silently
    landing on the MILP.
    """
    f = _at_depth(instance.formulation, depth, "formulation")
    if f is None or isinstance(f, Formulation):
        return f
    return Formulation(f)


# What an unset InstanceParams.switch_copy means where copying is possible: copy at the root level
# only (copying inside a cell needs NVSwitch multicast, NVLS-class hardware).
DEFAULT_SWITCH_COPY = (True, False)


def resolve_switch_copy(instance: "InstanceParams", depth: int = 0,
                        formulation: Optional["Formulation"] = None) -> bool:
    """Whether switches copy at hierarchy level `depth` (scalar or per-level list). A flat solve is
    depth 0. See InstanceParams.switch_copy.

    An unset value resolves per formulation: off on the LP, which cannot copy, and
    DEFAULT_SWITCH_COPY everywhere else (the MILP, and a cell solved without Gurobi). A value the
    user set is returned as set, so an LP level asked to copy can be refused, not ignored."""
    value = instance.switch_copy
    if value is None:
        if formulation == Formulation.LP:
            return False
        value = DEFAULT_SWITCH_COPY
    return bool(_at_depth(value, depth, "switch_copy"))


MILP_CHUNKING_POLICIES = ("fine", "holder", "cell")


def resolve_level_chunking(instance: "InstanceParams", depth: int = 0):
    """The raw chunk policy at hierarchy level `depth` (InstanceParams.level_chunking, scalar or
    per-level list), or None when unset. Parsed by quantize.ChunkPolicy.from_json."""
    value = getattr(instance, "level_chunking", None)
    return None if value is None else _at_depth(value, depth, "level_chunking")


def resolve_milp_chunking(instance: "InstanceParams", depth: int = 0) -> Union[str, int]:
    """The MILP chunking policy at hierarchy level `depth` (scalar or per-level list): one of
    MILP_CHUNKING_POLICIES, or a positive int bundle size. See InstanceParams.milp_chunking."""
    v = _at_depth(instance.milp_chunking, depth, "milp_chunking")
    if isinstance(v, bool) or not (v in MILP_CHUNKING_POLICIES or (isinstance(v, int) and v > 0)):
        raise ValueError(f"InstanceParams.milp_chunking must be one of {MILP_CHUNKING_POLICIES} or "
                         f"a positive int bundle size, got {v!r}")
    return v


class SolutionMethod(Enum):
    """
        1 - One shot - The optimization is run till the time limit is reached or it finds a solution within the specified mip gap
        2 - Iterative - The optimization is run iteratively using binary search to find a solution within limit of num_epochs.
    """
    ONE_SHOT = 1
    ITERATIVE = 2

@dataclass
class InstanceParams:
    # What to solve: a uniform collective, or a demand file. Exactly one.
    collective: Collective = None
    # A demand file (teccl/solvers/demand.py): a list of "src holds these bytes, every GPU in dst
    # needs them", and the collective's name. Its path is relative to the working directory, like
    # topo_file. teccl/demand_gen writes them.
    demand_file: str = ""
    # How a demand file's bytes become chunks: {"unit": ..., "rounding": "exact" | "ceil"}
    # (teccl/solvers/quantize.py; "unit" is usually {"bytes": n}), and optionally "max_chunks", a
    # guard on their number. None = chunks of the topology's chunk_size, rounded up.
    chunk: dict = None
    # Solver formulation. None = the default: per collective for a flat solve (ALLGATHER->MILP,
    # everything else->LP), LP at every level of a hierarchical one. Scalar or a per-level LIST in a
    # hierarchical solve, like epoch_type (see resolve_formulation).
    formulation: Union[Formulation, List[Formulation]] = None
    root: int = 0 # Root GPU index for rooted collectives (GATHER / REDUCE destination, BROADCAST source); ignored otherwise
    num_chunks: int = 1 # Number of chunks to be transferred from each node to each other node
    # Scalar (one policy for the whole solve) or a LIST indexed by hierarchy level depth, so each
    # level can size its own epoch; depths past the end take the last entry. See
    # resolve_epoch_policy, which is the ONLY place either field should be read. Note epoch_duration
    # still WINS over epoch_type at a given level: a level whose resolved duration is not -1 uses it
    # and its epoch_type is ignored, so the list form of both is normally written in step, e.g.
    # epoch_type [USER_INPUT, FASTEST_LINK] with epoch_duration [0.0133, -1].
    epoch_type: Union[EpochType, List[EpochType]] = EpochType.FASTEST_LINK
    epoch_duration: Union[float, List[float]] = -1
    epoch_multiplier: int = 1   # Multiplier for epoch duration (helpful for epoch_type != -1)
    num_epochs:int = -1         # Number of epochs to be run (-1 to automatically figure out the number of epochs)
    epsilon: float = pow(10, -1)
    alpha_threshold: float = 0.1 # Link alpha to epoch duration ratio threshold below which alpha is taken as 0
    alpha_epoch_duration_ratio_max: int = 200 # Maximum ratio of alpha to epoch duration (if exceeded, epoch duration is increased)
    # Whether a switch can copy a chunk to several out-links (scalar or a per-level LIST, see
    # resolve_switch_copy). Read at EVERY level that solves a switch fabric: a MILP level's network
    # switches, and a bottom cell's NVSwitch (the crossbar row turns a fan-out into one multicast).
    # The default copies at the root and nowhere below it: copying inside a cell needs NVSwitch
    # multicast (NVLS-class hardware), so it is opt-in -- give a list, or a scalar for every level.
    # Even where it is on, only PROGRAMMABLE switches copy (Topology.programmable_switch_indices,
    # the set ncclize writes a forwarding program for): a copy is a forwarding decision, so a
    # self-routing switch -- a PCIe root complex, or an NVSwitch a topology declares self-routing --
    # forwards one copy per copy received (MILPFormulation.copy_switches,
    # hierarchy.solve.cell_switch_copy).
    # None (the default) depends on the formulation: (True, False) on the MILP and in the cells,
    # False on the LP, which cannot copy. An explicit True on an LP level is an error.
    switch_copy: Union[bool, List[bool]] = None
    # Opt-in post-solve pass (LP only): average the finished solution over the topology's
    # symmetry group, projecting it onto the symmetric optimum. Default OFF because it changes
    # nothing about the makespan and is not always wanted -- it DENSIFIES the flow, which is how
    # it removes idle epochs but also means more emitted ops and more work for the decomposition.
    # Turn it on when a degenerate face is actually hurting you, i.e. when ncclize reports sends
    # it cannot realize, or when the chunk-path fractions come out with ugly denominators.
    # No effect unless the topology has a symmetry that also preserves the demand matrix; see
    # teccl/solvers/symmetrize.py for the correctness argument and the limits.
    symmetry_average: bool = False
    # Re-time the finished schedule so every send starts as early as its data and the links allow,
    # with routes, spans and fan-outs unchanged (teccl/retime.py). Network sends that start together
    # on one connection move together, so ncclize can still widen their rates; no send starts later, so the
    # makespan and every landing can only improve. Applied to the FINAL schedule only: the flat
    # MILP's records between extraction and output, and the hierarchical stitch's records (never a
    # level of the hierarchy, whose timing the stitch re-lays). Skipped with a warning where there
    # are no records to shift (a flat LP solve), and by the pass itself where its guarantee does
    # not hold (propagation delay, or a store-and-forward switch on a path).
    # None (the default) means off, except for a reducing collective, whose mirrored schedule is
    # re-timed in the reduction's own frame unless this is explicitly False (teccl/reduction.py).
    left_shift: Optional[bool] = None
    switch_pipeline: bool = True # If True, switches are a cut-through (pipelined) fabric: a chunk relayed through switches only pays propagation delay per hop, not a full store-and-forward serialization epoch. If False, every switch hop is store-and-forward. Which hops are made cut-through depends on the formulation: allgather pipelines the switch->switch and switch->gpu (egress) hops; alltoall pipelines the gpu->switch (ingress) and switch->switch hops. (The complementary leg is already handled by each formulation's structure: the first gpu->switch hop for allgather, the final switch->gpu hop for alltoall.)
    debug: bool = False # If True, prints debug information
    debug_output_file: str = "" # If debug is True, prints debug information to this file
    objective_type: ObjectiveType = ObjectiveType.PAPER # The objective function to be used (3 - The objective function used in the paper)
    # Only used by ObjectiveType.LEXICOGRAPHIC: how much a LOWER priority tier is allowed to
    # degrade a HIGHER one, as a fraction of that tier's optimal value (Gurobi ObjNRelTol).
    # 0.0 == pure lexicographic (a tier is fixed at its exact optimum before the next is
    # optimized). On the LP, give latency a small slack (e.g. 0.01) when you would accept 1% more
    # completion time to buy a materially less relay-heavy / shorter-chained routing.
    objective_makespan_rel_tol: float = 0.0  # slack on makespan (MILP only) for the tiers below it
    objective_latency_rel_tol: float = 0.0   # slack on latency (LP only) for relay and switch chain
    objective_relay_rel_tol: float = 0.0     # slack on host relay for the tier below it
    # Only used by ObjectiveType.LEXICOGRAPHIC: a time limit in HOURS (like GurobiParams.time_limit)
    # per tier, highest priority first; None (or a None entry) leaves that tier to the global
    # limit. A tier that hits its limit keeps its incumbent's value and the next tier starts. For a
    # tier whose relaxation is too weak to ever close -- the MILP makespan on a large coarse level,
    # where the incumbent is already provably optimal (e.g. at an ingress bound) -- this is what
    # lets the lower tiers get any time at all.
    objective_tier_time_limit: List[Optional[float]] = None
    # MILP only, LEXICOGRAPHIC: after the makespan solve, reduce traffic -- the tiers below makespan
    # (last_epoch if reduce_last_epoch, host_relay if reduce_relay, switch_chain) -- in a second
    # step with makespan pinned
    # (teccl/solvers/lexicographic.py). False keeps the makespan solve's schedule as it is.
    reduce_traffic: bool = True
    # MILP only, LEXICOGRAPHIC: start that second step by minimizing how many demands complete in
    # the last epoch (MILPFormulation.last_epoch_tier). The makespan counts whole epochs, so it
    # cannot tell a last epoch in which one chunk lands from a full one, and whatever is done with
    # a chunk after it lands can start sooner when it lands sooner. The tier reads only this
    # level's demands and epochs, so every MILP level of a hierarchical solve gets the same one.
    # Does nothing with reduce_traffic off. Off by default.
    reduce_last_epoch: bool = False
    # MILP only, LEXICOGRAPHIC: next in that second step, minimize the sends GPUs forward for
    # others, before switch_chain, for shorter dependency chains. False leaves that tier out, and it
    # does nothing with reduce_traffic off. On by default since 2026-12-20.
    reduce_relay: bool = True
    # MILP only, LEXICOGRAPHIC: solve all the tiers after makespan in ONE Gurobi multi-objective
    # call (lexicographic._tiers_in_one_call); makespan is always a call of its own. False solves
    # them one call each, every tier above pinned by a row, as does compare_traffic_tiers, which
    # needs to start several searches from the same point.
    tiers_in_one_call: bool = True
    # LEXICOGRAPHIC: what the traffic tier charges. "switch_chain" (the default): every unit of flow
    # into a switch, i.e. switch hops. "uplink": only flow into a switch that is not going down --
    # GPU -> first switch, and switch -> switch where the receiver's level (switch_levels: hops
    # from the nearest GPU) is no lower than the sender's. Going down is free, so the tier reads
    # "don't send up the network unless you have to": on pod_tapered_256gpu a chunk enters each
    # pod once and spreads inside it, rather than crossing the aggregation layer once per host.
    traffic_tier: str = "switch_chain"
    # LEXICOGRAPHIC: solve the traffic tier BEFORE host_relay (makespan > traffic > host_relay).
    # With host_relay first and pinned, a relay-free route wins whenever capacity allows it: on
    # pod_tapered_256gpu without switch copies every direct cross-pod delivery saves one relay, so
    # the relay optimum crosses the aggregation layer up to its capacity (31 of 31 chunks a cable,
    # against 24 for once per pod), whatever the traffic tier after it charges.
    traffic_before_relay: bool = False
    # LEXICOGRAPHIC, MILP: a search-speed experiment. The last tier is solved once per traffic_tier
    # kind, each from the same start and pins with the same limits and stop rules, the configured
    # kind last (its schedule is the one kept). Each solve logs its gap to its own LP relaxation,
    # when it first reached 30/20/15/10/5%, its improving schedules over time, and the other
    # objective's value of its schedule (lexicographic.compare_last_tier). Costs one more last tier.
    compare_traffic_tiers: bool = False
    solution_method: SolutionMethod = SolutionMethod.ONE_SHOT
    schedule_output_file: str = "" # If not empty, the schedule is written to this file. Default is "Topology-Chunks-chunksize-timestamp.json"
    lower: bool = False # If true will use the lowering code from Meghan to lower the input.
    lower_xml: str = "" # If not empty, the XML is written to this file. Default is "Topology-Chunks-chunksize-timestamp.xml"
    warmstart: str = "" # If not empty, the warmstart file is used to warmstart the optimization.
    symmetry: bool = False # If true, nodes that are given as symmetric are constrainted to have same number of total flows.
    # MILP only: order a source's interchangeable chunks (identical demand columns) by delivery,
    # so the solver does not search every relabeling of one schedule. Exact -- any solution can be
    # relabeled to satisfy it -- but it may return a different one of several tied optima, and a
    # user MIP start (warmstart) must follow the same order or Gurobi rejects it.
    chunk_symmetry_breaking: bool = True
    # MILP only: a switch must forward everything that reaches it ("==" in place of ">=" in the
    # switch rule), so the model itself holds no dead flow -- a send into a switch that the switch
    # drops. Off (the default), a switch may drop: that was found faster to solve, and the dead
    # flows are pruned after the solve (dfs_remove_unnecessary_flows). But no objective tier above
    # switch_chain charges for them, so that tier inherits an incumbent full of them. Exact for
    # every objective that does not reward dead flow: deleting a dead flow from a solution leaves
    # a solution with the same deliveries. See MILPFormulation._switch_egress_constr.
    # Complete (no dead flow left) for cut-through switches that copy, where the acyclicity rows
    # exist. NOT covered: a same-epoch circulation among cut-through switches that cannot copy
    # (it conserves flow, and those switches get no acyclicity rows), and store-and-forward
    # sends too late to be forwarded or to land inside the horizon.
    switch_no_drop: bool = False
    # --- Hierarchical solve (teccl.hierarchy.solve.solve_hierarchical) -------------------------
    # If True, the topology is solved LEVEL BY LEVEL (abstract -> solve -> lower -> recurse) instead
    # of as one flat problem. Requires a topology that declares cells (Topology.build_hierarchy).
    # The output is still an ordinary flat schedule on the fine topology, written to
    # schedule_output_file exactly as in the flat mode, so everything downstream (ncclize) is
    # unchanged. Every other InstanceParams field keeps its meaning and is applied at each level:
    # formulation/objective_type/symmetry/switch_copy configure the per-level solve, and num_chunks
    # is still per source per destination on the FINE topology.
    hierarchical: bool = False
    # Base-case algorithm for a crossbar cell: "crossbar" (default) or "ring". None leaves
    # teccl.hierarchy.ring_solve.INTRA_ALGO alone, i.e. honors $TECCL_INTRA_ALGO.
    intra_algo: str = None
    # Force the root level's chunk unit g instead of taking the GCD of its coarse demands. Set it
    # to 1 to reproduce the pre-coarsening behaviour (the drivers' `nocoarsen` A/B); None = derive.
    level_chunk: int = None
    # Base name for the hierarchy's side artifacts under Schedules/ (_coarse, _identities, _intra).
    # Empty => "{topology name}_{collective}", plus an "_{algo}" tag when the intra-cell algorithm
    # is not the default, so a ring run never overwrites its crossbar baseline.
    hierarchy_prefix: str = ""
    # If True, also write Schedules/{prefix}_{identities,intra}.json: the resolved inter-cell
    # traffic and the assembled sub-level schedule. Nothing consumes them; they are how a bad run
    # is diagnosed without re-running the (expensive) coarse solve.
    hierarchy_side_outputs: bool = False
    # Which hierarchy level this instance is being solved at, 0 = root. Set by the hierarchy
    # (hierarchy.solve.gurobi_level_solver) from Subproblem.depth, NOT by users -- it is how the
    # per-level list forms of epoch_type / epoch_duration select their entry. A flat solve leaves
    # it at 0, where a list of length 1 and a scalar behave identically.
    level_depth: int = 0
    # Override for teccl.hierarchy.reconstruct.MAX_DENOM (default 64), the largest denominator the
    # identity-resolution grid represents. None => the module default. COUPLED to GurobiParams.
    # feasibility_tol, not independent: grid_resolution = 1/(2*max_denom^2), so raising this makes
    # the grid finer and SHRINKS how coarse feasibility_tol may be before snap_tolerance refuses
    # (see reconstruct.snap_tolerance) -- the default feasibility_tol=1e-4 is only legal up to
    # max_denom~70. Raise this ONLY on an instance whose feasibility_tol is tight enough to still
    # clear that check (reconstruct.snap_tolerance raises at construction time if not), e.g. a
    # topology with an uneven fine-to-coarse grouping (a scattered host's 6/5/5 GPUs-per-leaf
    # split) whose proportional egress split (reconstruct._build_slots) drives a denominator, like
    # 5^3=125, past the default 64. Per-instance rather than global because most inputs run at the
    # default feasibility_tol=1e-4, which a global raise would break outright (not just make thin).
    max_denom: int = None
    # --- Reducing collectives (teccl/reduction.py) ----------------------------------------------
    # Set by TECCLSolver, NOT by users: this instance solves the multicast DUAL of a reducing
    # collective, on the transposed topology. Inherited by every hierarchy level (deep-copied like
    # level_depth). Under it the MILP copies only at reducing switches and adds the in-switch
    # reduction rows.
    reduction_dual: bool = False
    # theta in (0, 1]: the fraction of an epoch by which streams merging at a reducing switch may
    # be skewed; scales the state a merge holds (section 5.2). 1.0 is the worst case.
    reduce_skew: float = 1.0
    # A saved schedule of the DUAL collective (ReduceScatter: an AllGather; Reduce: a Broadcast from
    # the same root) on this same topology. When set, nothing is solved: that schedule is mirrored,
    # checked and written as the reduction (teccl/reduction.py, load_dual). An error, never a
    # silent solve, when it cannot be: the topology is not the same in both directions, or the
    # schedule copies at a switch that is not in reducing_switch_indices. The solve settings
    # (formulation, epochs, switch_copy, hierarchical, GurobiParams) are then not read.
    dual_schedule_file: str = ""
    # How a hierarchy level solved by the MILP groups fine identities into its chunks (scalar or a
    # per-level list). One MILP chunk is a BUNDLE of b identities that rides one path:
    #   "fine"    b = 1, one chunk per identity. No rescale; the largest model.
    #   "holder"  one holder GPU's identities for one destination-cell set (b = that size; their
    #             gcd when sizes differ). Keeps multipath across a cell's uplinks.
    #   "cell"    one cell's identities for one destination-cell set. Smallest model, but voids
    #             multipath on any cell with more than one uplink -- rarely the right choice.
    #   int       b identities of one holder GPU; must divide every holder's class size. A b past
    #             the holder class (between "holder" and "cell") must divide every cell's class
    #             instead, and its bundles span the cell's holders as under "cell".
    # See teccl/hierarchy/milp_design.md §2.1 and hierarchy.milp_routing.
    milp_chunking: Union[str, int, List] = "holder"
    # How every hierarchy level picks its chunk unit, as a ChunkPolicy (teccl/solvers/quantize.py):
    # {"unit": U, "rounding": "exact" | "ceil"} or a bare unit U, scalar or a per-level list. U is
    # "fine", "holder" (MILP levels), "cell", an int bundle, or {"gcd_multiple": k} -- k x the
    # level's gcd (MILP: "key": "holder" (default) | "cell" picks the classes the gcd is over).
    # "ceil" lets a unit leave the last chunk of a class partly full (its padding is reported);
    # "exact" refuses a unit that does not divide every class. Unset: milp_chunking (exact) on a
    # MILP level, "cell" (exact) on an LP level -- exactly what every level did before.
    level_chunking: Union[None, str, int, dict, List] = None
    
@dataclass
class UserInputParams:
    # Use default_factory so each UserInputParams gets its own params objects.
    # Bare mutable defaults would be shared across all instances (and not copied
    # by copy.deepcopy, since they'd live on the class), which silently couples
    # unrelated solves and compounds in-place mutations like the alltoall
    # num_chunks scaling in the scheduler.
    topology: TopologyParams = field(default_factory=TopologyParams)
    gurobi: GurobiParams = field(default_factory=GurobiParams)
    instance: InstanceParams = field(default_factory=InstanceParams)