from collections import defaultdict
import logging
import math
import time
from itertools import product
from types import SimpleNamespace
from typing import Dict, List, Optional, Set, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from teccl.gurobi_env import get_gurobi_env
from teccl.input_data import *
from teccl.sends import Branch, Send, delivery_index
from teccl.solvers import lexicographic
from teccl.solvers.base_formulation import BaseFormulation
from teccl.solvers.demand import has_multicast
from teccl.solvers.switch_levels import layered_levels
from teccl.topologies.topology import Topology


def _send_order(send: Send):
    """The order "10-Sends" lists records in: by start, then sender, identity and fan-out."""
    return (send.epoch, send.sender, send.identity, send.fanout)


def _segment(send: Send, branch: Branch) -> str:
    """One hop of a demand's chain as "8-Chunk paths" / "7-Flows" write it: sender to receiver in
    the send's start epoch, naming the switches in between (teccl_ncclize's PATH_SEGMENT_RE). A
    switch copy is one line per branch, each with the send's sender and epoch."""
    out = f"{send.sender}->{branch.receiver} in epoch {send.epoch}"
    if branch.via:
        out += " via switches " + " -> ".join(str(x) for x in branch.via)
    return out


class MILPFormulation(BaseFormulation):
    # LEXICOGRAPHIC is solved one tier at a time (teccl/solvers/lexicographic.py).
    SEQUENTIAL_LEXICOGRAPHIC = True

    def __init__(self, user_input: UserInputParams, topology: Topology, demand=None) -> None:
        super().__init__(user_input, topology, demand)
        # The chunk-level integer program is demand-tensor driven and never branches on the
        # collective: it just satisfies self.demand. The solver/log/model labels follow the
        # collective actually being solved (collective_name), so an alltoall run does not overwrite
        # an allgather log.
        # Whether this level's switches copy (InstanceParams.switch_copy may be per level).
        self.switch_copy = resolve_switch_copy(user_input.instance, user_input.instance.level_depth,
                                               Formulation.MILP)
        # WHICH switches may copy: only the programmable ones (Topology.programmable_switch_indices),
        # the same set ncclize writes a forwarding program for. A copy is a forwarding decision --
        # the switch must be told to replicate a flow to several ports -- so a self-routing switch
        # (an intra-host NVSwitch, a PCIe root complex) cannot do one, and a schedule that copied
        # there would be refused when the switch table is built ("branches at switch ..., which
        # takes no forwarding program"). Every other switch forwards one copy per copy received.
        programmable = getattr(topology, "programmable_switch_indices", None)
        self.copy_switches = frozenset(
            (topology.switch_indices if programmable is None else programmable)
            if self.switch_copy else ())
        if user_input.instance.reduction_dual:
            # The dual of a reduction: a copy here is a merge there, so a switch may copy only if
            # it can reduce (teccl/reduction_design.md, 5.1). Every copy decision reads
            # copies_at(), so this one line keeps the switch rule, class_copies, the acyclicity
            # rows and the forest extraction consistent.
            self.copy_switches &= frozenset(getattr(topology, "reducing_switch_indices", ()) or ())
        # The switches whose streams are told apart as pass-through or copied (_add_role_vars):
        # in the dual of a reduction, every copying switch is a reducing one -- but only when a
        # merge costs something. With no reduction resource bounded (reduce_max_fanin,
        # reduce_state_gb, reduce_throughput all unset) a merge is free, so two partials of one
        # shard leaving the switch unmerged on one link in one class are dominated by merging them
        # there: the same dominance that caps a copying switch's in-link at one copy per class
        # (class_copies). The switch is then exactly an AllGather copying switch, and the role
        # split would only triple its variables (rail_optimized_256gpu_dual_plane b4 RS: 917K
        # columns against the AllGather's 319K, and no tier-1 incumbent in 50 min).
        bounded = any(getattr(topology, name, None) is not None
                      for name in ("reduce_max_fanin", "reduce_state_gb", "reduce_throughput"))
        self.reducing_switches = (self.copy_switches
                                  if user_input.instance.reduction_dual and bounded
                                  else frozenset())
        self.roles = {}
        self.solver_name = f"{self.collective_name.title()}_MILP"
        self.required_flows = []
        self.flows_str_info = {}
        # Re-derived in initialize_variables; set here too so a model-less instance (a replayed
        # solution, as in milp_trace_test) can still answer _paced / flow_class.
        self.pace = defaultdict(lambda: defaultdict(lambda: defaultdict(
            lambda: defaultdict(dict))))
        self._flow_ub = {}
        self._init_pace_levels()
        self.switch_level = self._switch_level()

    # ------------------------------------------------------------------------------------------
    # Pipelined (cut-through) switch timing: PACE CLASSES
    #
    # With switch_pipeline on, a chunk a GPU sends into the switch fabric streams through every
    # switch to the next GPU without being stored -- one TRAVERSAL. Physically the whole traversal
    # runs at its BOTTLENECK rate: a switch has no room to absorb a chunk-sized speed mismatch, so
    # backpressure paces every link of it, fast ones included, to the slowest link's rate, and the
    # chunk lands when the slowest link has carried it. In epochs that is: every link of the
    # traversal busy from the sender's epoch k (plus propagation) for b + 1 epochs, and the chunk
    # in the receiver's buffer from k + alpha + 1 + b, where b = max beta over the traversal.
    #
    # The flow formulation is per link, so it does not know a traversal's links. Instead every
    # flow on a link with a switch at either end carries a pace class b (pace[s][i][j][c][k] maps
    # b -> its var, the copies sent in that class (max_copies); flow[...] is their sum), allowed
    # only for b >= beta(i, j), and switches
    # conserve flow PER CLASS. A traversal therefore keeps one class end to end, that class is at
    # least the beta of every link it crosses, and the solver picks the smallest one there is no
    # reason to exceed: the bottleneck. A class-b flow occupies 1/(b+1) chunk per epoch on its link
    # for b + 1 epochs (capacity_constraints), and lands b + 1 epochs after it starts
    # (_paced_landing). A link whose own beta is b carrying class b is charged exactly the old
    # beta window, so uniform-bandwidth fabrics and SLOWEST_LINK epochs (beta 0 everywhere) keep a
    # single class and the old model, re-timed (see below).
    #
    # This replaces the old rule, which made the first GPU->switch hop store-and-forward (the
    # switch sent from k + alpha + 1 + beta(first hop)) and every later hop free. That credited a
    # traversal with its FIRST link's beta instead of its slowest link's, so a slow link after a
    # fast one was crossed in less time than it physically takes, and the fast link was freed
    # while the slow one was still draining the same chunk. On uniform links the two models are
    # the same schedule shifted in time: the old one indexed a switch's out-links 1 + beta epochs
    # after the head, this one indexes them at the head. The old one therefore could not use the
    # horizon's last epoch for a switch traversal (use_one_less_epoch existed to compensate).
    # ------------------------------------------------------------------------------------------
    def _paced(self, i: int, j: int) -> bool:
        """Whether link (i, j) is part of a cut-through traversal, i.e. carries pace classes."""
        return self.user_input.instance.switch_pipeline and (
            i in self._switches or j in self._switches)

    def pace_classes(self, i: int, j: int) -> List[int]:
        """The pace classes link (i, j) may carry: every bottleneck class at least its own beta."""
        beta = self.get_beta_num_back(i, j)
        return [b for b in self.pace_levels if b >= beta]

    def _pace(self, s: int, i: int, j: int, c: int, k: int) -> Dict[int, gp.Var]:
        """class -> var for the send of chunk (s, c) on paced link (i, j) in epoch k ({} if none)."""
        if k < 0:
            return {}
        return self.pace[s][i][j][c].get(k, {})

    def _paced_landing(self, s: int, j: int, i: int, c: int, e: int) -> gp.LinExpr:
        """The sends on paced link (j, i) into non-switch node i whose traversal has finished
        landing chunk (s, c) by the END of epoch e: a class-b send started in epoch e - alpha - b."""
        alpha = self.get_alpha_num_back(j, i)
        landing = gp.LinExpr(0.0)
        for b in self.pace_classes(j, i):
            var = self._pace(s, j, i, c, e - alpha - b).get(b)
            if var is not None:
                landing.add(var)
        return landing

    def flow_classes(self, s: int, i: int, j: int, c: int, k: int) -> Dict[int, int]:
        """class -> copies of a solved send (s, i, j, c, k). A send may carry several copies
        (max_copies), possibly of different classes; an unpaced link carries its own beta."""
        classes = self._pace(s, i, j, c, k) if self._paced(i, j) else {}
        if not classes:
            return {self.get_beta_num_back(i, j): 1}
        if len(classes) == 1:
            return {next(iter(classes)): 1}
        return {b: int(round(var.X)) for b, var in classes.items() if var.X > 0.5}

    def flow_class(self, s: int, i: int, j: int, c: int, k: int) -> int:
        """The pace class of a solved send that carries one class (every send of a chunk with a
        single destination, and every send under SLOWEST_LINK epochs)."""
        classes = self.flow_classes(s, i, j, c, k)
        if len(classes) != 1:
            raise ValueError(f"send {(s, i, j, c, k)} carries classes {classes}; "
                             f"read the traced class from per_demand_classes instead")
        return next(iter(classes))

    def _init_pace_levels(self) -> None:
        self._switches = set(self.topology.switch_indices)
        self.pace_levels = sorted({
            self.get_beta_num_back(i, j) for i, j in product(self.nodes, self.nodes)
            if self.topology.capacity[i][j] > 0 and self._paced(i, j)})

    def max_copies(self, s: int, c: int) -> int:
        """How many copies of chunk (s, c) one paced send may carry at once: one per node that
        demands it.

        A paced send is a stream, not a slot: a fast link can carry two class-1 streams of the same
        chunk side by side, each at half rate. That is how a chunk reaches two receivers through a
        switch that cannot copy (switch_copy off) -- e.g. a GPU sending its own data to a far leaf
        and to its leaf neighbour at once over one NIC -- and with a slow class it is the only way
        to use the half of the link the first stream leaves free. Capping a send at 1 would forbid
        it and cost epochs no hardware pays. A chunk wanted by one node (every alltoall chunk) is
        capped at 1, so those models are unchanged.

        Building a model asks this for every (link, chunk, epoch), hundreds of thousands of times
        on a 256-GPU level, so the counts are taken once per demand tensor."""
        cache = getattr(self, "_max_copies_cache", None)
        if cache is None or cache[0] is not self.demand:
            counts = np.count_nonzero(np.asarray(self.demand)[:, self.nodes, :], axis=1)
            cache = (self.demand, np.maximum(counts, 1))
            self._max_copies_cache = cache
        return int(cache[1][s, c])

    def copies_at(self, switch: int) -> bool:
        """Whether `switch` may replicate a chunk to several out-links: switch copy is on at this
        level AND the switch is programmable (see copy_switches in __init__)."""
        return switch in self.copy_switches

    def _switch_links(self) -> List[Tuple[int, int]]:
        switches = sorted(self.topology.switch_indices)
        return [(a, b) for a in switches for b in switches
                if a != b and self.topology.capacity[a][b] > 0]

    def _switch_level(self) -> Optional[Dict[int, int]]:
        """Node levels for the loop rule of teccl/solvers/switch_levels.py, or None where the
        ordering rows on every switch link do that job (switch_acyclicity_constraints): when the
        rule would cost the fabric some max-flow, and at reducing switches with a bounded budget,
        whose two streams (_reducing_switch_constr) the rule is not written for. Also None where no
        loop can form at all."""
        if (not (self.user_input.instance.switch_pipeline and self.copy_switches)
                or self.reducing_switches or not self._switch_links()):
            return None
        return layered_levels(self.topology.capacity, self.topology.switch_indices)

    def loop_rule(self) -> str:
        """How this model keeps same-epoch switch loops out, as a line for the log."""
        if not (self.user_input.instance.switch_pipeline and self.copy_switches
                and self._switch_links()):
            return "no same-epoch switch loop can form"
        if self.switch_level is None:
            return "ordering rows on every switch link"
        sideways = sum(self.switch_level[a] == self.switch_level[b]
                       for a, b in self._switch_links())
        return (f"a switch sends up only what came from below "
                f"({max(self.switch_level.values())} switch levels, ordering rows on {sideways} "
                f"sideways links)")

    def class_copies(self, s: int, c: int, j: int) -> int:
        """Copies of chunk (s, c) one paced send on a link INTO node `j` may carry in ONE pace
        class. With switch copy it is 1: a same-class copy downstream of a copying switch is that
        switch's job, and a GPU needs a chunk once, so a second same-class copy on one link only
        spends its capacity. Concurrent copies then exist only across classes. The exception is a
        link into a switch that cannot copy (copy off, or not programmable): it forwards one copy
        per copy received, so several receivers behind it need several copies -- max_copies, as
        when switch copy is off.

        A REDUCING switch is the other exception: there a copy is a merge, which costs the
        switch's reduction resources, so two same-class copies on one link into it are not
        dominated by one copy and a switch copy -- they are two partials passing through
        unmerged. Its in-links carry max_copies, split by _add_role_vars into pass-through copies
        and at most one copied stream."""
        if j in self.reducing_switches:
            return self.max_copies(s, c)
        if self.switch_copy and not (j in self._switches and not self.copies_at(j)):
            return 1
        return self.max_copies(s, c)

    def send_bound(self, s: int, i: int, j: int, c: int, k: int) -> int:
        """Upper bound of flow[s][i][j][c][k]: how many copies that send may carry (1 if none)."""
        return self._flow_ub.get((s, i, j, c, k), 1)

    def _live_epochs(self):
        """(s, c, k) over live identities and every epoch, in product(sources, chunks, epochs)
        order (see live_chunks in initialize_variables)."""
        return ((s, c, k) for s, c in self.identities for k in self.epochs)

    def flow_copies(self, s: int, i: int, j: int, c: int, k: int) -> int:
        """How many copies a solved send carries (1 for a model-less, replayed solution)."""
        flow = self.flow[s][i][j][c][k] if hasattr(self, "flow") else None
        return int(round(flow.X)) if isinstance(flow, gp.Var) else 1

    def _add_paced_link_vars(self, i: int, j: int) -> None:
        """flow (and, when there is a choice, per-class pace) vars for paced link (i, j)."""
        alpha = self.get_alpha_num_back(i, j)
        classes = self.pace_classes(i, j)
        for s, c, k in self._live_epochs():
            if s == j:
                continue
            # A class-b traversal through this link lands no earlier than the end of epoch
            # k + alpha + b; one that cannot land inside the horizon is never useful.
            live = [b for b in classes if k + alpha + b <= self.num_epochs - 1]
            if not live:
                continue
            per_class = self.class_copies(s, c, j)
            copies = min(self.max_copies(s, c), per_class * len(live))
            flow = self.model.addVar(
                0, copies, vtype=GRB.INTEGER, name='flow_%d_%d_%d_%d_%d' % (s, i, j, c, k))
            self.flow[s][i][j][c][k] = flow
            if copies > 1:
                self._flow_ub[(s, i, j, c, k)] = copies
            if len(live) == 1:
                self.pace[s][i][j][c][k] = {live[0]: flow}
                continue
            pace = {b: self.model.addVar(0, per_class, vtype=GRB.INTEGER,
                                         name='pace_%d_%d_%d_%d_%d_%d' % (s, i, j, c, k, b))
                    for b in live}
            self.model.addConstr(flow == gp.quicksum(pace.values()),
                                 name='pace_sum_%d_%d_%d_%d_%d' % (s, i, j, c, k))
            self.pace[s][i][j][c][k] = pace

    def _add_role_vars(self) -> None:
        """At every reducing switch w, each class-b pace variable of a link at w is split into
        two: the copies w passes through unmerged and the one stream w copies (a merge, mirrored).

            pace = pass + copy,    pass <= max_copies,    copy <= 1

        `self.roles[(w, s, u, v, c, k)] = {b: (pass, copy)}` for link (u, v) at w (in-link v == w,
        out-link u == w) sending in epoch k. A link between two reducing switches gets a pair at
        each end: a stream copied at one may pass through the next. Only the copy part is charged
        to the switch's reduction resources (switch_reduction_constraints, the fan-in row)."""
        self.roles = {}
        if not self.reducing_switches:
            return
        if not self.user_input.instance.switch_pipeline:
            raise NotImplementedError(
                "reducing switches need cut-through switches (switch_pipeline): pass-through and "
                "copied streams are told apart per pace class")
        cap = self.topology.capacity
        for w in sorted(self.reducing_switches):
            links = ([(u, w) for u in self.nodes if cap[u][w] > 0] +
                     [(w, v) for v in self.nodes if cap[w][v] > 0])
            for (u, v), (s, c), k in product(links, self.identities, self.epochs):
                classes = self._pace(s, u, v, c, k)
                if not classes:
                    continue
                pair = {}
                for b, var in classes.items():
                    tag = "w_%d_s_%d_%d_%d_c_%d_k_%d_b_%d" % (w, s, u, v, c, k, b)
                    p = self.model.addVar(0, self.max_copies(s, c), vtype=GRB.INTEGER,
                                          name="role_pass_" + tag)
                    q = self.model.addVar(0, 1, vtype=GRB.INTEGER, name="role_copy_" + tag)
                    self.model.addConstr(var == p + q, name="role_sum_" + tag)
                    pair[b] = (p, q)
                self.roles[(w, s, u, v, c, k)] = pair

    def initialize_variables(self) -> None:
        """
            flow (s, i, j, c, k) : Whether chunk (s,c) is going on link (i,j) in epoch k.
            buffer (s, i, c, k) : Whether the chunk (s, c) is in the buffer at node i at beginning of epoch k.
            total_demand_sat (s, i, c, k):  Whether the demand for chunk (s,c) is satisfied at node i by the end of epoch k.
        """
        logging.debug(f'Initializing flow variables')
        time_start = time.time()
        # Demand-bearing sources: the GPUs that actually originate a chunk (in
        # allgather, every active GPU sources its own data; switches and passive
        # nodes source nothing). Every flow/buffer/demand variable is indexed by a
        # source s; for a zero-demand source flow[s][.] is provably 0 (its chunk
        # never exists), so restricting the source dimension to self.sources
        # removes only structurally-zero variables/constraints -- no change to the
        # feasible set or optimum -- and shrinks the model by num_nodes/#sources.
        # Relaying is preserved: an idle node still forwards an active source's
        # chunk as an intermediate i/j hop in flow[active_source][i][j] (the node
        # dimension stays all num_nodes).
        self.sources = [s for s in self.nodes if self.demand[s].any()]
        # LIVE chunks, per source: the labels some node wants. A DEAD label -- AllToAll's diagonal
        # block (s's chunks for itself), or the padding past a source's own total on a
        # chunk axis as wide as the busiest source -- starts with buffer max-demand = 0 at its
        # source (node_constraint_helper), so the chunk never exists and every flow of it is 0.
        # Its variables and rows are therefore skipped like a zero-demand source's: the feasible
        # set and optimum are unchanged. Every loop below walks (s, c) in the order the full
        # product would, so the surviving columns and rows keep their order.
        self.live_chunks = {s: [c for c in self.chunks if self.demand[s][:, c].any()]
                            for s in self.sources}
        self.identities = [(s, c) for s in self.sources for c in self.live_chunks[s]]
        # Sparse container: the dense num_nodes^3 x num_chunks x num_epochs list this
        # used to be is almost entirely zeros -- only real links carry a variable, and
        # even on real links many (s, c, k) entries are skipped below (s == j,
        # not_necessary_k). A 5-level nested defaultdict makes a missing
        # (s, i, j, c, k) read as 0.0 -- exactly the old np.zeros default -- so every
        # LinExpr.add()/gp.max_() downstream (which already received those 0.0's for
        # skipped entries) is unchanged, while only the created entries are stored.
        self.flow = defaultdict(lambda: defaultdict(lambda: defaultdict(
            lambda: defaultdict(lambda: defaultdict(float)))))
        # pace[s][i][j][c][k] -> {class: var}, paced links only (see the pace-class note above).
        self.pace = defaultdict(lambda: defaultdict(lambda: defaultdict(
            lambda: defaultdict(dict))))
        self._flow_ub = {}
        self._init_pace_levels()

        for i, j, in product(self.nodes, self.nodes):
            if self.topology.capacity[i][j] <= 0:
                continue
            if self._paced(i, j):
                self._add_paced_link_vars(i, j)
                continue
            alpha_num_back = self.get_alpha_num_back(i, j)
            link_type = self.get_link_type(i, j)
            beta_num_back = self.get_beta_num_back(i, j)
            extra_epochs = alpha_num_back + beta_num_back
            not_necessary_k = [self.num_epochs -
                               i - 1 for i in range(extra_epochs)]
            for s, c, k in self._live_epochs():
                if s == j:
                    # Node j never need to receive its chunks from others
                    continue
                if link_type == self.LinkType.GPU_SWITCH and k in not_necessary_k:
                    continue
                if link_type == self.LinkType.GPU_GPU and k in not_necessary_k:
                    # For GPU-GPU link, we don't need to send the chunk in the last epochs as the chunk will not reach the destination.
                    continue
                # We leave the SWITCH_GPU link as it is as it links to the buffers on the GPUs and can not be set arbitarily.
                self.flow[s][i][j][c][k] = self.model.addVar(
                    0, 1, vtype=GRB.INTEGER, name='flow_%d_%d_%d_%d_%d' % (s, i, j, c, k))
        self._add_role_vars()
        logging.debug(
            f'Finished initializing flow variables in {time.time()-time_start}')

        logging.debug(f'Initializing buffer and demand_sat variables')
        time_start = time.time()
        self.buffer = np.zeros((self.num_nodes, self.num_nodes,
                                self.num_chunks, self.num_epochs)).tolist()

        self.total_demand_sat = np.zeros(
            (self.num_nodes, self.num_nodes, self.num_chunks, self.num_epochs)).tolist()

        for s, i, c, k in ((s, i, c, k) for s in self.sources for i in self.nodes
                           for c in self.live_chunks[s] for k in self.epochs):
            self.buffer[s][i][c][k] = self.model.addVar(
                0, 1, vtype=GRB.INTEGER, name='buffer_%d_%d_%d_%d' % (s, i, c, k))
            if self.demand[s][i][c]:
                self.total_demand_sat[s][i][c][k] = self.model.addVar(
                    0, 1, vtype=GRB.INTEGER, name='total_demand_%d_%d_%d_%d' % (s, i, c, k))
        logging.debug(
            f'Finished initializing buffer and demand_sat variables in {time.time()- time_start}')

    def destination_constraints(self) -> None:
        """
            Adds constraints to the model for calculating the demand satisfied at each node after each epoch,
            and that every demand is satisfied by the end of the last epoch.
        """
        logging.debug(f'Adding destination constraints')
        start = time.time()
        for s, d, c, k in product(self.nodes, self.nodes, self.chunks, self.epochs):
            if not self.demand[s][d][c]:
                continue
            if k + 1 < self.num_epochs:
                # The demand satsified by the end of the kth epoch is equal to the
                #   buffer at the beginning of k+1th epoch
                self.model.addConstr(self.total_demand_sat[s][d][c][k] == self.buffer[
                    s][d][c][k + 1], name="dest_total_s_%d_d_%d_c_%d_k_%d" % (s, d, c, k))
            else:
                # k = self.num_epochs - 1
                # For the last epoch B[K+1] does not exist
                # We consider the buffer at the beginning of last round and the flows in the last round that add to the buffer
                dem_sat_constr = gp.LinExpr(0.0)
                dem_sat_constr.add(self.buffer[s][d][c][k])
                for i in self.nodes:
                    if self.topology.capacity[i][d] > 0:
                        if self._paced(i, d):
                            dem_sat_constr.add(self._paced_landing(s, i, d, c, k))
                            continue
                        alpha_num_back = self.get_alpha_num_back(i, d)
                        beta_num_back = self.get_beta_num_back(i, d)
                        if k - alpha_num_back - beta_num_back >= 0:
                            dem_sat_constr.add(
                                self.flow[s][i][d][c][k - alpha_num_back - beta_num_back])
                self.model.addConstr(dem_sat_constr == self.total_demand_sat[
                    s][d][c][k], name="dest_total_last_s_%d_d_%d_c_%d_k_%d" % (s, d, c, k))
                # At the end of the last epoch, the demand must be satisfied.
                self.model.addConstr(self.total_demand_sat[
                    s][d][c][k] == self.demand[s][d][c], name="dest_final_s_%d_d_%d_c_%d_k_%d" % (s, d, c, k))
        logging.debug(
            f'Finished adding destination constraints in {time.time() - start}')

    def hop_timing(self, j: int, i: int, pace: int = None) -> Tuple[int, int]:
        """
            (landing offset, occupancy) of one send on link (j, i), for consumers that read the
            schedule back (the hierarchical solver's tree extraction).

            landing offset: a send in epoch k is usable at i from epoch k + offset -- in a
                non-switch i's buffer (the inverse of _arrival_flow, so the two cannot disagree; the
                epoch during which the bytes LAND is therefore k + offset - 1), or, at a switch on a
                cut-through traversal, forwarded in epoch k + offset.
            occupancy: how many epochs the send holds the link: its pace class + 1 on a paced link,
                else beta + 1 (get_beta_num_back).

            pace: the send's pace class (flow_class); defaults to the link's own beta, the class it
            carries whenever it is its traversal's bottleneck.
        """
        alpha_num_back = self.get_alpha_num_back(j, i)
        beta_num_back = self.get_beta_num_back(j, i)
        if not self._paced(j, i):
            return alpha_num_back + 1 + beta_num_back, beta_num_back + 1
        if pace is None:
            pace = beta_num_back
        if i in self._switches:
            return alpha_num_back, pace + 1
        return alpha_num_back + 1 + pace, pace + 1

    def _arrival_flow(self, s: int, j: int, i: int, c: int, k: int):
        """
            The flow on link (j, i) that lands chunk (s, c) in non-switch node i's buffer at the
            BEGINNING of epoch k, or None if no send on that link can land by then. This is the
            per-in-link arrival term of the buffer recurrence
                buffer[k] = buffer[k-1] + sum_j arrival(j -> i, k)
            factored out so forward_dwell_constraints reads the identical term.
        """
        if self._paced(j, i):
            # landed by the end of epoch k - 1, i.e. in the buffer at the beginning of epoch k
            landing = self._paced_landing(s, j, i, c, k - 1)
            return landing if landing.size() else None
        alpha_num_back = self.get_alpha_num_back(j, i)
        beta_num_back = self.get_beta_num_back(j, i)
        if k - alpha_num_back - 1 - beta_num_back >= 0:
            # -1 is required as Buffer[i] stands for buffer at the "beginning" of epoch i
            return self.flow[s][j][i][c][k - alpha_num_back - 1 - beta_num_back]
        return None

    def node_constraint_helper(self, i: int, s: int, c: int, k: int) -> None:
        """
            Adds contraints to model how the buffer changes with each epoch.
            Adds constraints to model what flows can arise from a node given the buffers.
        """
        buffer_constr = gp.LinExpr(0.0)
        if k == 0 and i != s:
            # The node i is not the source and the epoch is the first epoch.
            buffer_constr.add(self.buffer[s][i][c][k])
            self.model.addConstr(
                buffer_constr == 0, name="node_first_buffer_s_%d_i_%d_c_%d_k_%d" % (s, i, c, k))
        elif k == 0 and i == s:
            # max request for chunk C that originates from node s.
            dem_c = max([self.demand[s][d][c] for d in self.nodes])
            buffer_constr.add(self.buffer[s][s][c][0])
            # we have the chunks that need to be sent at s.
            self.model.addConstr(
                buffer_constr == dem_c, name="node_initial_buffer_s_%d_i_%d_c_%d_k_%d" % (s, i, c, k))
        elif i not in self.topology.switch_indices:
            # constraints on the buffer contents for non-switches for all epochs other than first (k > 0) epoch
            buffer_constr.add(self.buffer[s][i][c][k - 1])
            for j in self.nodes:
                if self.topology.capacity[j][i] > 0:
                    arrival = self._arrival_flow(s, j, i, c, k)
                    if arrival is not None:
                        buffer_constr.add(arrival)
            self.model.addConstr(buffer_constr == self.buffer[
                s][i][c][k], name="node_buffer_s_%d_i_%d_c_%d_k_%d" % (s, i, c, k))
        elif i in self.topology.switch_indices:
            buffer_constr.add(self.buffer[s][i][c][k])
            self.model.addConstr(
                buffer_constr == 0, name="node_switch_buffer_s_%d_i_%d_c_%d_k_%d" % (s, i, c, k))

        # constraint on what can get out of the node in the current epoch
        if i not in self.topology.switch_indices:
            # For non-switch nodes, the buffer already acounts for previous rounds and flows.
            # A node can send in an epoch what is in the buffer at the start of the epoch.
            # Since a node can (copy) send the chunk from its buffer to multiple neighbors, each
            # send is bounded by the buffer on its own: flow_v <= buffer for every v, i.e.
            # buffer >= max_v flow_v written out row by row. (This used to be aux == gp.max_(flows)
            # with buffer >= aux. aux appeared nowhere else, so both allow exactly the same flows
            # and buffers; the max_ only made presolve add a binary and a big-M row per operand.)
            # A send that may carry several copies at once (send_bound > 1, paced links only) is
            # bounded by copies * buffer instead: one held chunk feeds any number of copies.
            for v in range(self.num_nodes):
                if self.topology.capacity[i][v] <= 0:
                    continue
                flow = self.flow[s][i][v][c][k]
                if not isinstance(flow, gp.Var):
                    continue          # a skipped send is 0, and 0 <= buffer is the buffer's bound
                copies = self.send_bound(s, i, v, c, k)
                self.model.addConstr(
                    flow <= copies * self.buffer[s][i][c][k],
                    name="node_flow_s_%d_i_%d_v_%d_c_%d_k_%d" % (s, i, v, c, k))
        elif self.user_input.instance.switch_pipeline:
            # Cut-through switch: it forwards, in the SAME class, what reaches it in this epoch.
            # Conservation per pace class is what keeps a traversal at one class end to end, and
            # hence paced at its slowest link (see the pace-class note at the top of the class).
            # Every in-link counts at k - alpha, the GPU->switch one included: the traversal's
            # links all start in the sender's epoch. Epoch 0 is no exception -- a source GPU's
            # epoch-0 send is relayed in epoch 0.
            if i in self.reducing_switches:
                self._reducing_switch_constr(s, i, c, k)
                return
            # The loop rule (switch_level): an up out-link may draw only on what came from below, a
            # sideways one on what came from below or sideways.
            level = self.switch_level
            inflow = defaultdict(lambda: gp.LinExpr(0.0))
            from_below = defaultdict(lambda: gp.LinExpr(0.0))
            not_from_above = defaultdict(lambda: gp.LinExpr(0.0))
            for j in self.nodes:
                if self.topology.capacity[j][i] > 0:
                    alpha_num_back = self.get_alpha_num_back(j, i)
                    for b, var in self._pace(s, j, i, c, k - alpha_num_back).items():
                        inflow[b].add(var)
                        if level is not None and level[j] <= level[i]:
                            not_from_above[b].add(var)
                            if level[j] < level[i]:
                                from_below[b].add(var)
            outflow = defaultdict(list)
            rises = defaultdict(list)       # per class, aligned with outflow: up 1, sideways 0, down -1
            for v in self.nodes:
                if self.topology.capacity[i][v] > 0:
                    for b, var in self._pace(s, i, v, c, k).items():
                        outflow[b].append(var)
                        rises[b].append(-1 if level is None else int(np.sign(level[v] - level[i])))
            classes = sorted(outflow)
            out_bound = {}
            if self.user_input.instance.switch_no_drop:
                # A class that reaches the switch but has no out-link left in the horizon is dead
                # flow too: give it a row (inflow == 0) instead of leaving it unconstrained.
                classes = sorted(set(outflow) | {b for b, expr in inflow.items() if expr.size()})
                if self.copies_at(i):
                    for v in self.nodes:
                        if self.topology.capacity[i][v] > 0:
                            for b in self._pace(s, i, v, c, k):
                                out_bound[b] = max(out_bound.get(b, 1), self.class_copies(s, c, v))
            for b in classes:
                self._switch_egress_constr(inflow[b], outflow.get(b, []),
                                           "s_%d_i_%d_c_%d_k_%d_b_%d" % (s, i, c, k, b),
                                           switch=i, out_bound=out_bound.get(b, 1),
                                           rises=rises.get(b), from_below=from_below[b],
                                           not_from_above=not_from_above[b])
        else:
            # Store-and-forward switch: it sends what fully arrived in earlier epochs and rounds.
            switch_node_constr = gp.LinExpr(0.0)
            if k > 0:
                for j in range(self.num_nodes):
                    if self.topology.capacity[j][i] > 0:
                        alpha_num_back = self.get_alpha_num_back(j, i)
                        beta_num_back = self.get_beta_num_back(j, i)
                        if k - alpha_num_back - 1 - beta_num_back >= 0:
                            switch_node_constr.add(
                                self.flow[s][j][i][c][k - alpha_num_back - 1 - beta_num_back])

            self._switch_egress_constr(
                switch_node_constr,
                [self.flow[s][i][v][c][k] for v in range(self.num_nodes) if self.topology.capacity[i][v] > 0],
                "s_%d_i_%d_c_%d_k_%d" % (s, i, c, k), switch=i)

    def _switch_egress_constr(self, inflow: gp.LinExpr, outs: List, tag: str, switch: int,
                              out_bound: int = 1, rises: Optional[List[int]] = None,
                              from_below: Optional[gp.LinExpr] = None,
                              not_from_above: Optional[gp.LinExpr] = None) -> None:
        """What `switch` may send in one epoch given what reaches it (`inflow`): conservation, or
        a copy to every out-link when the switch may copy (copies_at).

        By default a switch may DROP what reaches it (">="): found faster to solve, with the dead
        flows pruned after the solve. InstanceParams.switch_no_drop makes it forward everything
        ("=="), so the model holds no dead flow at a switch:

          no copy   inflow == sum(outs)
          copy      inflow == max(outs). With every out-link carrying at most one copy
                    (`out_bound` 1, the usual case: class_copies is 1 into a GPU or a copying
                    switch) that is, without a max_ for presolve to linearize,
                        out <= inflow  per out-link   (the default rows)
                        inflow <= sum(outs)           (what arrives leaves on some link)
                        inflow <= 1                   (a second copy arriving in the same epoch
                                                       and class could feed no out-link the
                                                       first does not: it is dead flow as well)
                    An out-link into a switch that cannot copy may carry several copies
                    (`out_bound` > 1); then the max_ itself is used, as under `symmetry`.

        Under the loop rule (switch_level) `rises` holds each out-link's direction: one that goes
        up (1) may draw only on `from_below`, a sideways one (0) only on `not_from_above`.

        A reducing switch (the dual of a reduction) takes _reducing_switch_constr instead.
        """
        no_drop = self.user_input.instance.switch_no_drop
        rises = rises or [-1] * len(outs)

        def source(rise: int) -> gp.LinExpr:
            return inflow if rise < 0 else from_below if rise > 0 else not_from_above

        if not self.copies_at(switch):
            '''
                switch no-copy version. For every outgoing chunk there has to be a corresponding incoming chunk.
            '''
            switch_outgoing_links = gp.LinExpr(0.0)
            for out in outs:
                switch_outgoing_links.add(out)
            if no_drop:
                self.model.addConstr(inflow == switch_outgoing_links, name="switch_flow_" + tag)
            else:
                # We allow the switch to drop the chunks with ">=" as we found it to be faster.
                # If we use "==" then in allgather case, it will result in no unnecessary flows.
                self.model.addConstr(inflow >= switch_outgoing_links, name="switch_flow_" + tag)
            # One copy out per copy in, so links share what they draw on. Up links are counted
            # against the sideways links' source too: what came from below feeds either, once.
            for name, rise in (("up", 1), ("sideways", 0)):
                if any(r == rise for r in rises):
                    self.model.addConstr(
                        source(rise) >= gp.quicksum(o for o, r in zip(outs, rises) if r >= rise),
                        name=f"switch_{name}_{tag}")
        else:
            '''
                switch copy version. The switch can copy the incoming chunk to multiple outgoing links.
            '''
            # We allow the switch to drop the chunks with ">=" as we found it to be faster.
            # If we use "==" then in allgather case, it will result in no unnecessary flows, which is necessary for the symmetric case.
            if self.user_input.instance.symmetry or (no_drop and out_bound > 1):
                # inflow == max(outs) needs the max itself
                self.aux_var.append(self.model.addVar(
                    0, GRB.INFINITY, vtype=GRB.CONTINUOUS, name='aux_var_switch_' + tag))
                self.model.addConstr(self.aux_var[len(self.aux_var) - 1] == gp.max_(outs),
                                     name="node_switch_flow_" + tag)
                self.model.addConstr(inflow == self.aux_var[len(self.aux_var) - 1],
                                     name="switch_flow_" + tag)
                for n, (out, rise) in enumerate(zip(outs, rises)):
                    if rise >= 0 and isinstance(out, gp.Var):
                        self.model.addConstr(source(rise) >= out, name="switch_rise_%s_%d" % (tag, n))
            else:
                # inflow >= max(outs), written out one row per out-link: the same feasible set
                # without an aux var or a max_ for presolve to linearize. A skipped out-link is 0,
                # and inflow (a sum of nonnegative vars) is >= 0 already.
                sent = []
                for n, (out, rise) in enumerate(zip(outs, rises)):
                    if isinstance(out, gp.Var):
                        self.model.addConstr(source(rise) >= out,
                                             name="switch_flow_%s_%d" % (tag, n))
                        sent.append(out)
                if no_drop and (inflow.size() or inflow.getConstant()):
                    self.model.addConstr(inflow <= gp.quicksum(sent), name="switch_nodrop_" + tag)
                    if inflow.size() != 1 or inflow.getConstant():
                        self.model.addConstr(inflow <= 1, name="switch_single_" + tag)

    def _reducing_switch_constr(self, s: int, w: int, c: int, k: int) -> None:
        """The switch rule at reducing switch w for (s, c) in epoch k, per class b, on the role
        variables (_add_role_vars): pass-through copies are conserved, the copied stream feeds any
        out-link, and reduce_max_fanin caps how many partials one merge combines.

            pass:   sum(pass in) >= sum(pass out)            (== under switch_no_drop)
            copy:   copy in >= copy out, per out-link
                    copy in <= sum(copy out), copy in <= 1   (under switch_no_drop or symmetry,
                                                              i.e. copy in == max(copy out))
            fan-in: reduce_max_fanin * copy in >= sum(copy out)

        As in the other switch rules, in-links count at k - alpha."""
        instance = self.user_input.instance
        no_drop = instance.switch_no_drop
        exact_copy = no_drop or instance.symmetry
        fanin = self.reduce_fanin()
        cap = self.topology.capacity
        pass_in = defaultdict(lambda: gp.LinExpr(0.0))
        copy_in = defaultdict(lambda: gp.LinExpr(0.0))
        for u in self.nodes:
            if cap[u][w] > 0:
                key = (w, s, u, w, c, k - self.get_alpha_num_back(u, w))
                for b, (p, q) in self.roles.get(key, {}).items():
                    pass_in[b].add(p)
                    copy_in[b].add(q)
        pass_out = defaultdict(list)
        copy_out = defaultdict(list)
        for v in self.nodes:
            if cap[w][v] > 0:
                for b, (p, q) in self.roles.get((w, s, w, v, c, k), {}).items():
                    pass_out[b].append(p)
                    copy_out[b].append(q)
        classes = set(pass_out)
        if no_drop:
            # a class that reaches the switch with no out-link left is dead flow too
            classes |= {b for b, expr in pass_in.items() if expr.size()}
        for b in sorted(classes):
            tag = "s_%d_i_%d_c_%d_k_%d_b_%d" % (s, w, c, k, b)
            passed = gp.quicksum(pass_out.get(b, []))
            if no_drop:
                self.model.addConstr(pass_in[b] == passed, name="switch_pass_" + tag)
            else:
                self.model.addConstr(pass_in[b] >= passed, name="switch_pass_" + tag)
            copies = copy_out.get(b, [])
            for n, q in enumerate(copies):
                self.model.addConstr(copy_in[b] >= q, name="switch_copy_%s_%d" % (tag, n))
            if exact_copy and copy_in[b].size():
                self.model.addConstr(copy_in[b] <= gp.quicksum(copies), name="switch_copied_" + tag)
                self.model.addConstr(copy_in[b] <= 1, name="switch_single_" + tag)
            # Implied by the per-out-link rows when there are no more out-links than the fan-in.
            if fanin is not None and len(copies) > fanin:
                self.model.addConstr(fanin * copy_in[b] >= gp.quicksum(copies),
                                     name="reduce_fanin_" + tag)

    def reduce_fanin(self) -> Optional[int]:
        """How many partials one in-switch merge may combine (TopologyParams.reduce_max_fanin), in
        the dual of a reduction; None when unbounded or when this is not a reduction's dual."""
        if not self.user_input.instance.reduction_dual:
            return None
        return getattr(self.topology, "reduce_max_fanin", None)

    def node_constraints(self) -> None:
        logging.debug(f'Adding node buffer and flow constraints')
        start = time.time()
        # s ranges only over demand-bearing sources; i (the node whose buffer/flow
        # conservation we write) stays all nodes, so any node can still relay/buffer
        # an active source's chunk. flow/buffer for a zero-demand source are provably
        # 0 and were not created, so their constraints would be vacuous.
        for i, s, c, k in ((i, s, c, k) for i in self.nodes for s, c in self.identities
                           for k in self.epochs):
            self.node_constraint_helper(i, s, c, k)
        logging.debug(
            f'Finished adding node buffer and flow constraints in {time.time() - start}')

    def forward_dwell_constraints(self) -> None:
        """
            Forwarding dwell at a collapsed CELL node (hierarchical levels only).

            A coarse cell is many GPUs folded into one node, and the node's store-and-forward buffer
            charges one epoch between arrival and re-send. That is exact when the GPU the chunk lands
            on also owns the outgoing link (co-located). When it does not, the bytes must first cross
            the cell's internal fabric to the gateway, and since a send is paced across its whole
            epoch, that relay needs an epoch of its own. So for a non-source cell i and out-link
            i -> j:

                flow[s][i][j][c][k] <= buffer[s][i][c][k-1] + sum_{h in B(i,j)} arrival(h -> i, k)

            B(i,j) = the in-neighbours h whose link into i shares an owning GPU with i -> j
            (topology.forward_bridges, built by hierarchy.abstract). Forwarding is therefore allowed
            in the arrival epoch only over a bridged pair, and otherwise only after the chunk has
            sat in the cell for a full epoch. Consumption is untouched: total_demand_sat still
            reads buffer[k+1], so a cell that WANTS the chunk is never delayed by this.

            Exact per pair, not a per-cell 1-or-2 dwell, because the buffer is binary and its
            recurrence admits at most one arrival -- "the in-link the chunk came on" is well defined.
            Topologies without `forward_bridges` (every flat run) get none.

            MULTI-COPY SENDS (send_bound > 1: no switch copy on the path, so the cell sends one
            unicast per receiver). In the arrival epoch the chunk sits on its landing GPU only, so
            every copy sent then leaves from that GPU, and without a rule for it the coarse model
            reads the cell's uplinks as one pool: on pod_tapered_256gpu nocopy (switch_copy [false,
            false]) a relay host sent a bundle 2-4 times in the epoch it landed (100 of 189 such
            forwards on 4 pods x 2 racks x 2 hosts), and milp_routing.lower_integral refused the
            schedule. The copies are a bin packing over the out-link's GPUs (teccl/solvers/
            forward_copies.py), modelled exactly where hierarchy.abstract found a forwarding POOL
            for the pair (topology.forward_pools: the bridged in-links land on every GPU that owns
            the out-link) and its sends hold the link one epoch:

                flow[s][i][j][c][k] <= U * buffer[s][i][c][k-1] + A + sum_{t=2..T} (t - 1) * u_t
                sum_t u_t <= A,      A = sum_{h in B(i,j)} arrival(h -> i, k),   U = send_bound

            u_t in {0,1} says the chunk leaves in its arrival epoch as t copies (1 needs no
            variable), T = min(U, the largest GPU's identities per epoch). Per (i, j, k), each u_t
            puts b = topology.chunk_factor items of size t on the pool, covered by patterns:

                b * sum_{s,c} u_t <= sum_p count_p(t) * x_p  (t >= 2),   sum_p x_p <= pool GPUs

            A one-GPU pool needs no rows (its capacity row is the packing), so it gets A * U. A
            pair without a pool, or whose sends can hold the link several epochs, keeps one copy:
            A alone. A pair whose B(i,j) is every in-neighbour and whose sends carry one copy (U =
            1) is skipped: there the row is implied by the buffer recurrence itself.
        """
        bridges = getattr(self.topology, "forward_bridges", None)
        if not bridges:
            return
        pools = getattr(self.topology, "forward_pools", None) or {}
        b = int(getattr(self.topology, "chunk_factor", 1))
        start = time.time()
        added = 0
        self.forward_copy_rules: Dict[Tuple[int, int], str] = {}
        for (i, j), bridged in sorted(bridges.items()):
            if self.topology.capacity[i][j] <= 0:
                continue
            in_nbrs = {h for h in self.nodes if self.topology.capacity[h][i] > 0}
            all_bridged = in_nbrs <= set(bridged)
            rule, patterns, largest = self._same_epoch_rule(i, j, pools.get((i, j)))
            self.forward_copy_rules[(i, j)] = rule
            by_size = defaultdict(lambda: defaultdict(gp.LinExpr))     # k -> t -> sum of u_t
            for s, c, k in self._live_epochs():
                if s == i or k == 0:
                    # the source's own data is native (nothing is forwarded), and at k = 0 a
                    # non-source buffer is empty, so the node constraint already forbids the send.
                    continue
                out = self.flow[s][i][j][c][k]
                if not isinstance(out, gp.Var):
                    continue
                copies = self.send_bound(s, i, j, c, k)
                if all_bridged and copies <= 1:
                    continue
                arrival = gp.LinExpr()
                for h in sorted(bridged & in_nbrs):
                    term = self._arrival_flow(s, h, i, c, k)
                    if term is not None:
                        arrival.add(term)
                rhs = gp.LinExpr(copies, self.buffer[s][i][c][k - 1])
                tag = "s_%d_i_%d_j_%d_c_%d_k_%d" % (s, i, j, c, k)
                if rule == "one GPU":
                    rhs.add(arrival, copies)
                elif rule == "patterns" and min(copies, largest) >= 2:
                    rhs.add(arrival)
                    chosen = gp.LinExpr()
                    for t in range(2, min(copies, largest) + 1):
                        u = self.model.addVar(vtype=GRB.BINARY, name=f"fwd_copies_{tag}_t_{t}")
                        rhs.add(u, t - 1)
                        chosen.add(u)
                        by_size[k][t].add(u)
                    self.model.addConstr(chosen <= arrival, name=f"fwd_copies_once_{tag}")
                else:
                    rhs.add(arrival)
                self.model.addConstr(out <= rhs, name=f"fwd_dwell_{tag}")
                added += 1
            for k, sizes in sorted(by_size.items()):
                x = {n: self.model.addVar(vtype=GRB.INTEGER, lb=0, ub=count,
                                          name=f"fwd_pattern_i_{i}_j_{j}_k_{k}_p_{n}")
                     for n, (_cap, count, _p) in enumerate(patterns)}
                for cap in sorted({cap for cap, _n, _p in patterns}):
                    count = next(n for c2, n, _p in patterns if c2 == cap)
                    self.model.addConstr(
                        gp.quicksum(x[n] for n, (c2, _c, _p) in enumerate(patterns) if c2 == cap)
                        <= count, name=f"fwd_pattern_gpus_i_{i}_j_{j}_k_{k}_c_{cap}")
                for t, used in sorted(sizes.items()):
                    self.model.addConstr(
                        b * used <= gp.quicksum(p.count(t) * x[n]
                                                for n, (_c, _g, p) in enumerate(patterns)),
                        name=f"fwd_pattern_cover_i_{i}_j_{j}_k_{k}_t_{t}")
        logging.debug(f'Added {added} forward-dwell constraints in {time.time() - start}')

    def _same_epoch_rule(self, i: int, j: int, pool) -> Tuple[str, list, int]:
        """How many copies cell i may send over i -> j in a chunk's arrival epoch
        (forward_dwell_constraints): ("one copy", [], 1), ("one GPU", [], 0) -- as many as the
        send carries -- or ("patterns", [(capacity, GPUs, pattern)], largest size)."""
        from teccl.solvers.forward_copies import bin_patterns, pool_bins
        if not pool:
            return "one copy", [], 1
        if self._paced(i, j):
            single_epoch = self.pace_classes(i, j) == [0]
        else:
            single_epoch = self.get_beta_num_back(i, j) == 0
        bins = pool_bins(pool, self.epoch_duration) if single_epoch else None
        if bins is None:
            return "one copy", [], 1
        if sum(bins.values()) == 1:
            return "one GPU", [], 0
        largest = max(bins)
        patterns = bin_patterns(bins, largest)
        if patterns is None:
            return "one copy", [], 1
        return "patterns", patterns, largest

    def capacity_constraints(self) -> None:
        logging.debug(f'Adding capacity constraints')
        start = time.time()
        for i, j, k in product(self.nodes, self.nodes, self.epochs):
            if self.topology.capacity[i][j] <= 0:
                continue
            cap_constr = gp.LinExpr(0.0)
            epoch_capacity = self.topology.capacity[i][j] * self.epoch_duration
            beta_num_back = max(0, math.ceil(1 / epoch_capacity) - 1)
            if k - beta_num_back < 0:
                continue
            if self._paced(i, j):
                # Epoch k's load: every class-b send started in k-b..k streams 1/(b+1) chunk through
                # the link in epoch k. Scaled by beta + 1, a link's own class (b = beta) reads
                # exactly as the window row below; a slower class takes a smaller share for longer.
                # The rows for k < beta that the guard above skips are implied by row beta, since
                # every class's window reaches back to epoch 0 there.
                for b in self.pace_classes(i, j):
                    for l in range(b + 1):
                        for s, c in self.identities:
                            var = self._pace(s, i, j, c, k - l).get(b)
                            if var is not None:
                                cap_constr.add(var, (beta_num_back + 1) / (b + 1))
                self.model.addConstr(
                    cap_constr <= ((beta_num_back + 1) * epoch_capacity), name="capacity_i_%d_j_%d_k_%d" % (i, j, k))
                continue
            for l in range(beta_num_back + 1):
                # Only demand-bearing sources carry flow; a zero-demand source's
                # flow is 0 and contributes nothing to the link load.
                for s, c in self.identities:
                    if k - l >= 0:
                        cap_constr.add(self.flow[s][i][j][c][k - l])
            self.model.addConstr(
                cap_constr <= ((beta_num_back + 1) * epoch_capacity), name="capacity_i_%d_j_%d_k_%d" % (i, j, k))
        logging.debug(
            f'Finished adding capacity constraints in {time.time() - start}')

    def switch_acyclicity_constraints(self) -> None:
        """
            Forbid same-epoch switch cut-through CYCLES of any length. Only needed when
            switches BOTH cut through AND copy (see the guard below).

            The switch flow constraint (node_constraint_helper, switch branch) is pure
            flow *conservation*, and a cut-through leg relays within the SAME epoch
            (alpha_num_back == 0). Conservation is satisfied by a circulation with zero
            external injection, so the solver can route chunk (s, c) around a same-epoch
            switch loop (e.g. T0->T1->T0) that no GPU ever fed. Under switch_copy the egress
            is `max(outgoing)`, so that one circulating unit can ALSO be copied to a real
            delivery -- the loop then satisfies a demand that is physically unrealizable
            (nothing produces the chunk at any switch within the epoch). See
            diagnose_switch_phantom_cycles / dfs_remove_unnecessary_flows.

            Fix: an MTZ ordering per (source, chunk, epoch). Give each cut-through-fabric
            switch v a continuous potential u[s][v][c][k] in [1, N] and require, for every
            switch->switch flow that is 1, u[a] < u[b]. A directed cycle would need a value
            strictly less than itself, so no same-epoch switch cycle of ANY length can exist,
            while a legitimate same-epoch multi-hop cut-through chain (GPU->a->b->GPU') is
            still allowed -- it just has strictly increasing potential. A chunk genuinely
            sent one direction never needs to complete a same-epoch loop, so this removes no
            realizable optimum. Potentials are created lazily, only for (s, c, k) that carry
            a switch->switch flow, keeping the added model small.

            The rows are big-M and weak: for a fractional flow they forbid next to nothing, and on
            a fabric with many switch links there are many of them (31% of the rows of
            pod_tapered_256gpu b4, 4% of rail_optimized_256gpu_dual_plane b4). So wherever it costs
            the fabric no max-flow, direction rules the loops out instead (switch_level: the switch
            rows let a chunk go up only if it came from below), and only the sideways links, where
            it cannot, are ordered here. See teccl/solvers/switch_levels.py. Measured 2026-12-13 on
            8 threads, makespan tier: pod_tapered_256gpu b4 from no schedule in 240 s (nor in 2.8 h
            on the remote) to one in 645 s; pods of 24 hosts from none in 240 s to 49-154 s; rail
            b4 unchanged (11 s).
        """
        # Needed only when switches BOTH cut through and copy:
        #  - without cut-through (switch_pipeline), a switch->switch hop advances the epoch,
        #    so no same-epoch cycle can form at all;
        #  - without copy, the switch egress is pure sum-conservation (Sum out <= Sum in,
        #    like the LP): a same-epoch circulation cancels and CANNOT feed a delivery, so it
        #    is a benign/removable waste loop that the backtracking extractor routes around
        #    (and prunes) -- no constraint required.
        # Only the copy (max-egress) case lets a circulation manufacture an ungrounded
        # delivery, which is the physically-unrealizable phantom this constraint forbids.
        # A phantom needs a COPYING switch on the loop; with none (copy off, or no programmable
        # switch) there is nothing to forbid. When some switch copies, the ordering covers the
        # whole switch fabric, which is conservative and cheap.
        if not (self.user_input.instance.switch_pipeline and self.copy_switches):
            return
        ss_links = self._switch_links()
        if self.switch_level is not None:
            ss_links = [(a, b) for a, b in ss_links if self.switch_level[a] == self.switch_level[b]]
        fabric = sorted({v for link in ss_links for v in link})
        if len(fabric) < 2:
            # No switch<->switch pair left -> no same-epoch switch cycle is possible.
            return
        logging.debug('Adding switch acyclicity (MTZ) constraints')
        start = time.time()
        N = len(fabric)
        order = {}

        def order_var(s: int, v: int, c: int, k: int) -> gp.Var:
            key = (s, v, c, k)
            if key not in order:
                order[key] = self.model.addVar(
                    1, N, vtype=GRB.CONTINUOUS,
                    name='switch_order_%d_%d_%d_%d' % (s, v, c, k))
            return order[key]

        for s, c, k in self._live_epochs():
            for (a, b) in ss_links:
                f = self.flow[s][a][b][c][k]
                if not isinstance(f, gp.Var):
                    continue
                copies = self.send_bound(s, a, b, c, k)
                if copies > 1:
                    # a send that may carry several copies (max_copies): order on whether it is
                    # used at all, or two copies would make the row infeasible outright
                    used = self.model.addVar(vtype=GRB.BINARY,
                                             name='switch_used_%d_%d_%d_%d_%d' % (s, a, b, c, k))
                    self.model.addConstr(f <= copies * used,
                                         name="switch_used_s_%d_a_%d_b_%d_c_%d_k_%d" % (s, a, b, c, k))
                    f = used
                # f == 1  =>  u[a] - u[b] <= -1  (u[a] < u[b]); f == 0 leaves it slack.
                self.model.addConstr(
                    order_var(s, a, c, k) - order_var(s, b, c, k) + N * f <= N - 1,
                    name="switch_acyc_s_%d_a_%d_b_%d_c_%d_k_%d" % (s, a, b, c, k))
        logging.debug(
            f'Finished adding switch acyclicity constraints in {time.time() - start}')

    def switch_reduction_constraints(self) -> None:
        """In-switch reduction resources, for the dual of a reduction (teccl/reduction_design.md,
        5.2, 5.4). A copy of (s, c) in class b at switch i in epoch k is, mirrored, a merge of that
        many streams, so with out_b = the class-b copies leaving i:

          state        r_b in {0, 1} with (out-degree - 1) r_b >= copied_b - 1, so r_b = 1 at every
                       real merge (copied_b >= 2, the copied out-streams); a class-b merge holds chunk * theta / (b + 1) of
                       partial sums in each of the b + 1 epochs it streams, so per epoch
                         sum r_b / (b + 1) over the merges live in it <= state / (chunk * theta)
          throughput   sum out_b / (b + 1) over the streams live in an epoch
                         <= reduce_throughput * epoch / chunk  (conservative: counts every stream
                       leaving i, pass-through included)

        The merge indicator reads the copied part of each stream (_add_role_vars): two partials
        passing through unmerged hold no state. Only under reduction_dual, only at reducing switches, only when this level's
        demand fans out at all (a unicast-only level has no merge), and only for a resource the
        topology bounds. r_b is free where there is no merge, so it can only tighten the row and
        never changes an optimum the resources allow.

        The fan-in bound (5.3) is per merge, so it lives in the switch rule itself
        (_switch_egress_constr); these rows sum over every identity merging at a switch."""
        instance = self.user_input.instance
        topo = self.topology
        if not instance.reduction_dual or not self.copy_switches:
            return
        if not has_multicast(self.demand_spec):
            return
        state_gb = getattr(topo, "reduce_state_gb", None)
        throughput = getattr(topo, "reduce_throughput", None)
        if state_gb is None and throughput is None:
            return
        budget = state_gb / (topo.chunk_size * instance.reduce_skew) if state_gb is not None else None
        rate_cap = throughput * self.epoch_duration / topo.chunk_size if throughput is not None else None
        last = self.num_epochs - 1
        for i in sorted(self.copy_switches):
            outs = [v for v in self.nodes if topo.capacity[i][v] > 0]
            state = defaultdict(lambda: gp.LinExpr(0.0))
            thru = defaultdict(lambda: gp.LinExpr(0.0))
            for s, c, k in self._live_epochs():
                streams = defaultdict(list)     # every class-b stream leaving i
                copied = defaultdict(list)      # the copied ones: a merge, mirrored
                for v in outs:
                    for b, (p, q) in self.roles.get((i, s, i, v, c, k), {}).items():
                        streams[b].extend((p, q))
                        copied[b].append(q)
                for b in streams:
                    tag = "s_%d_i_%d_c_%d_k_%d_b_%d" % (s, i, c, k, b)
                    if budget is not None and len(copied[b]) > 1:
                        # copy parts are at most 1 each, so a merge is sum(copied) >= 2
                        r = self.model.addVar(vtype=GRB.BINARY, name="reduce_live_" + tag)
                        self.model.addConstr((len(copied[b]) - 1) * r >= gp.quicksum(copied[b]) - 1,
                                             name="reduce_merge_" + tag)
                        for t in range(k, min(k + b, last) + 1):
                            state[t].add(r, 1.0 / (b + 1))
                    if rate_cap is not None:
                        for t in range(k, min(k + b, last) + 1):
                            thru[t].add(gp.quicksum(streams[b]), 1.0 / (b + 1))
            for t, expr in state.items():
                self.model.addConstr(expr <= budget, name="reduce_state_i_%d_k_%d" % (i, t))
            for t, expr in thru.items():
                self.model.addConstr(expr <= rate_cap, name="reduce_rate_i_%d_k_%d" % (i, t))

    def chunk_symmetry_constraints(self) -> None:
        """
            Order a source's interchangeable chunks by delivery (InstanceParams.chunk_symmetry_breaking).

            Two chunks c, c' of one source s with the same demand column (the same destinations)
            enter the model identically: same initial buffer, same max_copies, and every other row
            and objective tier either is per chunk or sums over chunks. Swapping their labels in a
            solution therefore gives another solution with the same objective, so a source with n
            such chunks has n! copies of every schedule for the branch-and-bound to tell apart.
            (In a hierarchical level, these are the columns of one (cell, dest-cell set) group,
            whose labels milp_routing already treats as arbitrary.)

            Requiring the per-chunk delivery score
                score(c) = sum over (d, k) of total_demand_sat[s][d][c][k]
            to be non-increasing in c within each group keeps one representative of every relabeling:
            sorting any solution's chunks by score is such a relabeling, so no objective value is
            lost. Ties are allowed (>=).
        """
        if not self.user_input.instance.chunk_symmetry_breaking:
            return
        start = time.time()
        added = 0
        for s in self.sources:
            groups = defaultdict(list)
            for c in self.chunks:
                column = tuple(int(self.demand[s][d][c]) for d in self.nodes)
                if any(column):
                    groups[column].append(c)
            for column, members in groups.items():
                wanters = [d for d, want in enumerate(column) if want]
                scores = [gp.quicksum(self.total_demand_sat[s][d][c][k]
                                      for d in wanters for k in self.epochs)
                          for c in members]
                for (c, score), (c_next, score_next) in zip(
                        zip(members, scores), zip(members[1:], scores[1:])):
                    self.model.addConstr(score >= score_next,
                                         name="chunk_order_s_%d_c_%d_%d" % (s, c, c_next))
                    added += 1
        logging.debug(f'Added {added} chunk symmetry-breaking constraints in {time.time() - start}')

    def use_one_less_epoch(self) -> None:
        """
           No-op, kept for the iterative driver (scheduler.get_schedules) that asks for it.

           It used to force every demand to be met one epoch before the horizon when switches cut
           through, because a cut-through switch's out-links were indexed one epoch after the
           chunk's arrival was credited, so a traversal landing in the last epoch needed a send in
           an epoch past the horizon. Pace classes index a traversal at its head and credit it when
           its last byte lands (see the pace-class note at the top of the class), so a horizon of K
           epochs now holds every schedule that finishes in K and nothing needs to be held back.
        """
        return

    def add_symmetry_constraints(self) -> None:
        """
            Constraints to make the solution symmetric.
            If node i and j are symmetric, then the total outflow /inflow from i and j should be the same.
        """
        logging.debug(f'Adding symmetry constraints')
        start = time.time()
        for symmetry_nodes in self.topology.equivalent_node_indices:
            i = symmetry_nodes[0]
            for j in symmetry_nodes[1:]:
                flow_equality_out_constr = gp.LinExpr(0.0)
                flow_equality_in_constr = gp.LinExpr(0.0)
                for s, l, c, k in ((s, l, c, k) for s in self.sources for l in self.nodes
                                   for c in self.live_chunks[s] for k in self.epochs):
                    flow_equality_out_constr.add(self.flow[s][i][l][c][k])
                    flow_equality_out_constr.add(self.flow[s][j][l][c][k], -1)
                    flow_equality_in_constr.add(self.flow[s][l][i][c][k])
                    flow_equality_in_constr.add(self.flow[s][l][j][c][k], -1)
                self.model.addConstr(
                    flow_equality_out_constr == 0, name="symmetry_out_%d_%d" % (i, j))
                self.model.addConstr(
                    flow_equality_in_constr == 0, name="symmetry_in_%d_%d" % (i, j))
        logging.debug(
            f'Finished adding symmetry constraints in {time.time() - start}')

    def objective_formulation(self, objective_type: ObjectiveType = ObjectiveType.PAPER) -> gp.LinExpr:
        logging.debug(f'Adding objective')
        start = time.time()
        # Gurobi minimizes the objective
        objective = gp.LinExpr(0.0)
        mulitplier = 100
        self.epoch_used = []

        demand_total = 0
        for s, d, c in product(self.nodes, self.nodes, self.chunks):
            if not self.demand[s][d][c]:
                continue
            demand_total += 1

        if objective_type == ObjectiveType.BINARY_USED_EPOCHS:
            # Minimize the number of epochs used using a binary variable for each epoch
            for k in self.epochs:
                self.epoch_used.append(self.model.addVar(
                    vtype=GRB.BINARY, name=f'epoch_used_{k}'))
                if len(self.epoch_used) > 1:
                    # If epoch k is not used then all the subsequent epochs also should not be used.
                    self.model.addConstr(
                        self.epoch_used[-2] >= self.epoch_used[-1], name=f'epoch_used_{k}-{k-1}')
                tmp = gp.LinExpr(0.0)
                # An epoch is used if there is some flow in that epoch
                # "some flow" --> the flow variables could all be zero, but the epoch can be used if the flow started
                # in a prior epoch and is still going through
                for i, j in product(self.nodes, self.nodes):
                    if self.topology.capacity[i][j] <= 0 or i in self.topology.switch_indices:
                        continue
                    if self._paced(i, j):
                        # a class-b traversal keeps its first link busy for b + 1 epochs
                        for b in self.pace_classes(i, j):
                            for l in range(b + 1):
                                for s, c in self.identities:
                                    var = self._pace(s, i, j, c, k - l).get(b)
                                    if var is not None:
                                        tmp.add(var)
                        continue
                    beta_num_back = self.get_beta_num_back(i, j)
                    if k - beta_num_back < 0:
                        continue
                    for l in range(beta_num_back + 1):
                        for s, c in self.identities:
                            if k - l >= 0:
                                tmp.add(self.flow[s][i][j][c][k - l])
                self.model.addConstr(
                    self.epoch_used[-1] * demand_total >= tmp, name=f'flows_sum_{k}')
                objective.add(self.epoch_used[-1])

        if objective_type in (ObjectiveType.TOTAL_DEMAND, ObjectiveType.TOTAL_DEMAND_MIN_SWITCH_HOPS):
            # Objective based on total demand: Σ max((Σtotal_demand_k - (Demand-1)), 0)
            # aux_var_obj1 = tmp = Σtotal_demand_k - (Demand-1)
            # aux_var_obj2 = max(aux_var_obj1, 0)
            for k in self.epochs:
                demand_total = 0
                tmp = gp.LinExpr(0.0)
                for s, d, c in product(self.nodes, self.nodes, self.chunks):
                    if not self.demand[s][d][c]:
                        continue
                    demand_total += 1
                    tmp.add(self.total_demand_sat[s][d][c][k])
                self.aux_var.append(self.model.addVar(
                    -demand_total, 1, vtype=GRB.CONTINUOUS, name='aux_var_obj1_%d_%d_%d_%d' % (s, d, c, k)))
                demand_total = demand_total - 1
                tmp.add(demand_total, -1)
                self.model.addConstr(self.aux_var[len(
                    self.aux_var) - 1] == tmp, name="obj1_s_%d_i_%d_c_%d_k_%d" % (s, d, c, k))
                self.aux_var.append(self.model.addVar(
                    0, 1, vtype=GRB.CONTINUOUS, name='aux_var_obj2_%d_%d_%d_%d' % (s, d, c, k)))
                self.model.addConstr(self.aux_var[len(self.aux_var) - 1] == gp.max_(
                    [self.aux_var[len(self.aux_var) - 2], 0]), name="obj2_s_%d_i_%d_c_%d_k_%d" % (s, d, c, k))
                objective.add(
                    self.aux_var[len(self.aux_var) - 1], (-mulitplier))

        if objective_type == ObjectiveType.TOTAL_DEMAND_MIN_SWITCH_HOPS:
            # Tie-breaker layered on the TOTAL_DEMAND reward above: a tiny positive cost on
            # every unit of flow crossing a switch->switch link (leaf<->spine here). The
            # completion reward moves the objective by ~mulitplier per epoch, so with GAMMA
            # this small the solver never delays completion to save hops; it only decides
            # *among equal-makespan solutions*, where it now prefers fewer switch relays
            # (e.g. a direct leaf hop over a spine detour). A direct same-rail cross-node
            # path uses zero switch->switch links; a spine detour uses two, so it is strictly
            # penalized. Only the handful of leaf-spine links carry a term, keeping the added
            # objective size small.
            GAMMA = 1e-4
            switch_switch_links = [
                (i, j)
                for i in self.topology.switch_indices
                for j in self.topology.switch_indices
                if self.topology.capacity[i][j] > 0
            ]
            for s, c, k in self._live_epochs():
                for (i, j) in switch_switch_links:
                    objective.add(self.flow[s][i][j][c][k], GAMMA)

        if objective_type == ObjectiveType.PAPER:
            # Objective based on incremental progress
            # sum_end = self.num_nodes * 2 + self.num_chunks + self.num_epochs
            for s, d, c, k in product(self.nodes, self.nodes, self.chunks, self.epochs):
                if not self.demand[s][d][c]:
                    continue
                # d + 1 to create priority
                # my_contribution = 1 + ((s + d + c + k) / sum_end)
                # objective.add(self.total_demand_sat[
                #     s][d][c][k], -mulitplier * my_contribution * (self.user_input.instance.epsilon / (k + 1)))
                objective.add(self.total_demand_sat[s][d][c][k], -mulitplier)
                """
                  To disallow unnecessary flows, we can give a positive contribution to the objective for each flow.
                  This however affects the solver time significantly and unnecessary flows are pruned in post processing.
                """
                # for i in self.nodes:
                #     if self.topology.capacity[i][d] <= 0:
                #         continue
                #     # my_gamma_cont = (s + d + c + k + i) / (sum_end + self.num_nodes)
                #     objective.add(self.flow[s][i][d][c][k], mulitplier * 0.2)
        logging.debug(f'Finished adding objective in {time.time() - start}')
        return objective

    def link_arrival_bound(self, j: int, d: int, k: int) -> float:
        """
            At most how many chunks can cross link (j, d) and have ARRIVED by the END of epoch k,
            read off the model's own capacity rows; math.inf when this method cannot bound it.

            It bounds both ends of a link (makespan_lower_bound): the chunks a destination d can
            have received over (j, d) by the end of k, and the chunks a source j can have pushed
            over (j, d) early enough to be delivered anywhere by the end of k -- a traversal that
            leaves over (j, d) reaches its destination no earlier than it reaches d, and its pace
            class is at least (j, d)'s own beta, so the window below is necessary for both.

            A send started in epoch t lands by the end of t + alpha + beta (the buffer recurrence
            reads an unpaced send at t + alpha + 1 + beta; a paced one by _paced_landing), so the
            sends that count started in [0, T], T = k - alpha - beta. The capacity row of epoch e
            caps the sends started in [e - beta, e] at (beta + 1) * epoch_capacity, each with
            coefficient 1, and the flows are integers, so at floor((beta + 1) * epoch_capacity)
            (plus FeasibilityTol, which is what Gurobi accepts). Tiling [0, T] with windows ending
            at T, T - (beta + 1), ... gives ceil((T + 1) / (beta + 1)) windows; a window reaching
            below epoch 0 is inside the row of epoch beta (rows below beta are not written), which
            covers [0, beta].

            Only a link whose sends all have coefficient 1 is bounded by that tiling: an unpaced
            link, or a paced one whose only pace class is its own beta (every SLOWEST_LINK model,
            and any fabric whose paced links share one class). A slower class charges a row less
            than 1 per send, for longer.

            A paced link with several classes and beta 0 is bounded by SUMMING rows instead. A
            class-b send started in t charges 1 / (b + 1) to each of the rows t .. t + b, so 1 in
            all, and lands by the end of t + alpha + b. A send landed by the end of k therefore has
            its whole window in rows 0 .. K, K = k - alpha, and with beta 0 every one of those rows
            is written: summed, they hold at most (K + 1) * epoch_capacity landings. This is what
            a short pinned epoch produces: on pod_tapered_256gpu b4 at 0.02 s a host's link
            (2 bundles per epoch, beta 0) also carries the 4-epoch class of the 0.25-bundle
            aggregation cables. With beta > 0 a send started before beta is charged only in part
            of the written rows, so such a link returns math.inf (no bound).
        """
        alpha = self.get_alpha_num_back(j, d)
        beta = self.get_beta_num_back(j, d)
        if self._paced(j, d) and self.pace_classes(j, d) != [beta]:
            if beta != 0:
                return math.inf
            last = k - alpha
            if last < 0:
                return 0
            epoch_capacity = self.topology.capacity[j][d] * self.epoch_duration
            return math.floor((last + 1) * (epoch_capacity + self.user_input.gurobi.feasibility_tol))
        if beta > self.num_epochs - 1:
            return math.inf                     # no capacity row at all on this link
        last_start = k - alpha - beta
        if last_start < 0:
            return 0
        epoch_capacity = self.topology.capacity[j][d] * self.epoch_duration
        per_window = math.floor((beta + 1) * epoch_capacity +
                                self.user_input.gurobi.feasibility_tol)
        return math.ceil((last_start + 1) / (beta + 1)) * per_window

    def makespan_lower_bound(self) -> int:
        """
            The first epoch k by the end of which every demand COULD be met, by counting chunks
            through each GPU's links (link_arrival_bound caps what one link can carry by the end
            of k). Two counts, and the bound is the later of them:

              ingress  a destination d must receive every chunk it demands, each over one of its
                       in-links;
              egress   a source s must send every chunk it owns, each at least once (a switch may
                       copy it later; it leaves s once), over one of its out-links, in time to be
                       delivered.

            If even all of a node's links together carry fewer chunks than it needs by k, no
            schedule meets every demand by k, so all_met[k] is 0 in every schedule.

            Exact, not a heuristic: makespan_tier fixes all_met[k] = 0 only for k before this epoch,
            which removes no schedule. What it removes is the LP relaxation's partial credit: with
            continuous met indicators the relaxation lands a fraction of every chunk each epoch and
            scores those epochs as partly done. On pod_tapered_256gpu b2 (SLOWEST_LINK, 16 epochs)
            a host takes in 8 bundles per epoch against the 124 it needs, so the ingress count is 15
            and the makespan tier is the constant -1 -- a pure feasibility problem, where the root
            LP gave -8.742 (= 1 + 8 * 120 / 124) against that -1. The egress count is what a hot
            SENDER needs: on a 3-GPU star where GPU 0 sends 16 chunks to each peer over one link,
            each peer receives only 18 (ingress count 17), GPU 0 must send 32 (egress count 31).

            Duplicate deliveries only use more capacity, so they do not weaken either count. A link
            that cannot be bounded counts as unbounded. The result is capped at the last epoch.

            When some node's links cannot carry what it needs even by the end of the last epoch,
            no schedule meets every demand inside the horizon (dest_final), and
            horizon_too_short is set: encode_problem then states that as an infeasible row, so a
            horizon the count already rules out -- most feasible-time probes below the answer --
            is refused in presolve instead of by branch and bound. Sets makespan_bound_counts =
            (ingress, egress) and horizon_too_short.
        """
        last = self.num_epochs - 1

        def first_epoch(need: int, links: List[Tuple[int, int]]) -> Optional[int]:
            """The first k whose links carry `need` by its end; None if not even the last."""
            for k in range(self.num_epochs):
                if sum(self.link_arrival_bound(i, j, k) for i, j in links) >= need:
                    return k
            return None

        cap = self.topology.capacity
        counts = {"ingress": [], "egress": []}
        for d in self.nodes:
            if d in self.topology.switch_indices:
                continue
            need = sum(1 for s, c in self.identities if s != d and self.demand[s][d][c])
            if need:
                counts["ingress"].append(first_epoch(
                    need, [(j, d) for j in self.nodes if cap[j][d] > 0]))
        for s in self.sources:
            need = len(self.live_chunks[s])
            if need:
                counts["egress"].append(first_epoch(
                    need, [(s, j) for j in self.nodes if cap[s][j] > 0]))
        self.horizon_too_short = any(k is None for ks in counts.values() for k in ks)
        ingress, egress = (max((last if k is None else k for k in counts[side]), default=0)
                           for side in ("ingress", "egress"))
        self.makespan_bound_counts = (ingress, egress)
        return max(ingress, egress)

    def hierarchical_objective_tiers(self) -> List[Tuple[str, gp.LinExpr, float]]:
        """
        The tiers of ObjectiveType.LEXICOGRAPHIC (highest priority first):

          tier 0, makespan:     the epoch by which every demand is met (makespan_tier), with the
                                epochs before makespan_lower_bound fixed as not done.
          last_epoch:           only with InstanceParams.reduce_last_epoch: the demands that
                                complete in the schedule's last epoch (last_epoch_tier). Which
                                epoch that is comes out of the makespan solve, so the entry here
                                has no expression (None) and solve_lexicographic fills it in.
          next, host_relay:     unless InstanceParams.reduce_relay is off: flow leaving a host for
                                a chunk that did not originate there, one unit per forwarding send
                                (a send a switch copies is still one).
          last,   switch_chain: flow on every link INTO a switch (switch_ingress_links), one unit
                                per hop: 0 for a direct GPU link, 1 for gpu -> switch -> gpu, 3 for
                                leaf -> spine -> leaf. The LP's switch_chain tier counts the same.

        Charging the hop from a GPU into its first switch is what makes a copy worth having: one
        send up to a leaf that copies it to many cells costs one hop, the same deliveries sent
        separately cost one each. Charging only switch -> switch hops (2026-11-28, 69be1d0) lost
        that: on rail_optimized_256gpu_dual_plane b4 AllGather the spine-free optimum is 0, the
        tier took the first zero-spine schedule it found, with 10x the coarse sends of the
        merged-tier one (1526 against 153, fan-out 4 against 25) and a flat finish 0.8% later.

        InstanceParams.traffic_tier = "uplink" charges only the switch_ingress_links that do not go
        down (switch_uplink_links): "don't send up the network unless you have to", with the
        downward half of every route free. traffic_before_relay moves the traffic tier ahead of
        host_relay, and compare_traffic_tiers solves the last tier with both objectives from one
        start (lexicographic.compare_last_tier), to compare how fast each search closes.

        last_epoch is one epoch's term of the latency tier that used to be here (every demand
        paying for every epoch it has not landed). That sum also rewarded landing in epoch 0
        rather than 1, which does not shorten the end of the schedule, and so fixed the routing
        throughout; this one only asks what lands in the last epoch.

        There is no latency half: the left shift (teccl/retime.py) re-times the schedule
        afterwards, and on SyCCL's 32-GPU ReduceScatter latency + hops ran to its 2 h cap at a
        30.6% gap while hops alone gave the same schedule (85 fine epochs, 256 coarse
        switch -> switch hops) at once.

        host_relay is about dependency CHAINS, not traffic: a forward by a GPU that wants the chunk
        replaces a send from its source one for one, so it costs no bandwidth, but it cannot start
        before the chunk has landed, and at small sizes the longest run of such waits is what the
        collective takes. It counts relays, not the longest chain: at 0 (its floor) every delivery
        is one send from its source, the shortest chain there is; above 0, two relays cost the same
        in a row or side by side. On rail_optimized_256gpu_dual_plane b4 a schedule with 0 relays
        has a longest chain of 5 GPU sends after lowering, those with 53-165 relays 9-11. It is on
        by default since 2026-12-20. (It was out of the MILP from 2026-11-28 because it moves sends
        back onto the source and cost up to 96 units of the last tier; what it also guarded before
        that, a cell forwarding in its arrival epoch, is forward_dwell_constraints now.)

        The tiers are solved one at a time (SEQUENTIAL_LEXICOGRAPHIC,
        teccl/solvers/lexicographic.py): makespan first, then -- unless
        InstanceParams.reduce_traffic is off -- the tiers after it, each with those above pinned.
        Both have no negative coefficient, so they are COST tiers: each gets a pre-root NoRel
        search, stops the moment it reaches its floor, and stops after
        lexicographic.LAST_TIER_TIME_LIMIT at the latest (switch_chain also at LAST_TIER_MIP_GAP).

        Only variables that were actually created are read; the sparse flow container returns
        0.0 for the (s, i, j, c, k) combinations initialize_variables skipped, which add into
        a LinExpr as a constant.
        """
        instance = self.user_input.instance
        demanded = [(s, d, c) for s in self.sources for d in self.nodes for c in self.live_chunks[s]
                    if self.demand[s][d][c]]
        if not hasattr(self, "makespan_earliest"):
            self.makespan_earliest = self.makespan_lower_bound()
        makespan = self.makespan_tier(
            lambda k: (self.total_demand_sat[s][d][c][k] for s, d, c in demanded),
            earliest=self.makespan_earliest)

        def traffic_expr(links):
            e = gp.LinExpr(0.0)
            for (i, j) in links:
                for s, c, k in self._live_epochs():
                    e.add(self.flow[s][i][j][c][k], 1.0)
            return e

        traffic_name, traffic_links = self.traffic_tier()
        traffic = traffic_expr(traffic_links)
        # InstanceParams.compare_traffic_tiers: the other traffic objectives, which
        # lexicographic.compare_last_tier solves in the last tier's place (and logs, then drops).
        self.traffic_alternatives = []
        if instance.compare_traffic_tiers:
            for kind in self.TRAFFIC_TIERS:
                if kind != traffic_name:
                    self.traffic_alternatives.append((kind, traffic_expr(self.traffic_tier(kind)[1])))

        tiers = [("makespan", makespan, instance.objective_makespan_rel_tol)]
        if instance.reduce_last_epoch:
            tiers.append(("last_epoch", None, 0.0))     # last_epoch_tier, once K* is known
        if instance.reduce_relay:
            relay = gp.LinExpr(0.0)
            for n in self.host_indices():
                for j in self.nodes:
                    if self.topology.capacity[n][j] <= 0:
                        continue
                    for s, c, k in self._live_epochs():
                        if s != n:
                            relay.add(self.flow[s][n][j][c][k], 1.0)
            # InstanceParams.traffic_before_relay: traffic, then relay among the traffic optima.
            # objective_relay_rel_tol stays the slack host_relay leaves the tier below it, so it
            # only applies with host_relay before traffic.
            if instance.traffic_before_relay:
                tiers += [(traffic_name, traffic, 0.0), ("host_relay", relay, 0.0)]
                return tiers
            tiers.append(("host_relay", relay, instance.objective_relay_rel_tol))
        tiers.append((traffic_name, traffic, 0.0))
        return tiers

    def last_epoch_tier(self) -> Optional[gp.LinExpr]:
        """
        How many demands complete in the last epoch of the schedule the model holds, as an
        expression to MINIMIZE; None when that schedule is one epoch long (all of them do).

        With K* the epoch in which the last demand completes and met[d, k] the indicator that
        demand d is complete by the end of epoch k (total_demand_sat),

            minimize  sum over demands d of (1 - met[d, K* - 1])

        that is, the demands still open when the last epoch starts. It needs no variables of its
        own, and with makespan pinned at K* its value is the number of completions in K*. It is 0
        only for a schedule that ends an epoch sooner, which exists only if the makespan solve
        stopped short of its optimum.

        It says nothing about the order INSIDE the last epoch, and where the links are full in
        every epoch its value is forced. On a reduction this is the dual, so the mirrored schedule
        has the fewest contributions in its FIRST epoch.
        """
        demanded = [(s, d, c) for s in self.sources for d in self.nodes for c in self.live_chunks[s]
                    if self.demand[s][d][c]]
        last = 0
        for s, d, c in demanded:
            met = self.model.getAttr("X", [self.total_demand_sat[s][d][c][k] for k in self.epochs])
            last = max(last, next(k for k, x in enumerate(met) if x > 0.5))
        if last == 0:
            return None
        tier = gp.LinExpr(float(len(demanded)))
        for s, d, c in demanded:
            tier.add(self.total_demand_sat[s][d][c][last - 1], -1.0)
        return tier

    def encode_problem(self, use_one_less_epoch: bool = False) -> int:
        setup_start = time.time()
        self.model = gp.Model(self.solver_name, env=get_gurobi_env())
        self.initialize_variables()
        # The link counts (makespan_lower_bound): the makespan tier's floor, and a proof that the
        # horizon is too short when even its last epoch cannot carry some node's chunks.
        self.makespan_earliest = self.makespan_lower_bound()
        if getattr(self, "horizon_too_short", False):
            logging.info(f"{self.num_epochs} epochs of {self.epoch_duration} s cannot carry every "
                         f"chunk through its node's links (link counts {self.makespan_bound_counts}); "
                         f"the model is infeasible")
            self.model.addConstr(gp.LinExpr(0.0) >= 1, name="horizon_too_short_by_link_counts")
        self.destination_constraints()
        self.node_constraints()
        self.forward_dwell_constraints()
        self.capacity_constraints()
        self.switch_acyclicity_constraints()
        self.switch_reduction_constraints()
        self.chunk_symmetry_constraints()
        if use_one_less_epoch:
            self.use_one_less_epoch()
        if self.user_input.instance.symmetry:
            self.add_symmetry_constraints()
        self.apply_objective()

        log_file = f'Logs/{self.solver_name}_{self.user_input.topology.name}_{self.num_nodes}-nodes_' \
            f'{self.num_chunks}-chunks_{self.num_epochs}-epochs_{self.epoch_duration}-epochduration_{self.user_input.instance.objective_type}'

        if self.user_input.gurobi.output_flag == 1 or self.user_input.instance.debug:
            if self.user_input.gurobi.log_file:
                log_file += self.user_input.gurobi.log_file
            self.model.setParam("LogFile", log_file + ".log")
            self.model.Params.LogToConsole = 0
            # if self.user_input.instance.debug:
            #     self.model.write(log_file + ".lp")

        self.set_gurobi_params()
        setup_end = time.time()

        logging.debug(f'Total time for setup {setup_end - setup_start}')
        logging.debug(f'Epoch duration {self.epoch_duration}')
        logging.debug(f'Starting model optimization {log_file}')

        # warm start option
        # self.model.update()
        # error = self.model.read("<path to .sol file>")

        if self.user_input.instance.warmstart and self.user_input.instance.solution_method == SolutionMethod.ONE_SHOT:
            self.model.update()
            self.model.read(self.user_input.instance.warmstart)

        solve_start = time.time()
        if (self.SEQUENTIAL_LEXICOGRAPHIC and
                self.user_input.instance.objective_type == ObjectiveType.LEXICOGRAPHIC):
            lexicographic.solve_lexicographic(self)
        else:
            self.model.optimize()
        solve_end = time.time()
        logging.debug(
            f'Finished model optimization {log_file} in {solve_end - solve_start} ')

        if self.model.Status != GRB.OPTIMAL:
            logging.warning(
                f"Not_Optimal_{self.solver_name}_Status-{self.model.Status}_{self.user_input.topology.name}_"
                f"{self.num_nodes}-nodes_{self.num_chunks}-chunks_{self.num_epochs}-epochs_{self.epoch_duration}-epochduration")
            if self.user_input.instance.debug and self.model.SolCount > 0:
                logging.debug(
                    f"Epoch at the end of which all demands are satisfied: {self.find_demand_satisfied_k() + 1}")
                # self.model.write(log_file + '.sol')
            # compute an Irreducible Inconsistent Subsystem
            # https://www.gurobi.com/documentation/10.0/refman/py_model_computeiis.html
            # else:
            #     self.model.computeIIS()
            #     self.model.write(log_file + '_unsat.ilp')
            return self.model.Status

        if self.user_input.instance.debug:
            # self.model.write(log_file + '.sol')
            logging.debug(
                f"Epoch at the end of which all demands are satisfied: {self.find_demand_satisfied_k() + 1}")
        return self.model.Status

    def get_flows_buffer_demand(self) -> Tuple[List[Tuple[int, int, int, int, int]], Dict[Tuple[int, int, int], int], Dict[Tuple[int, int, int], int], int]:
        """
            After the model is solved, this function extracts the non-zero flows, non-zero buffers,
                the epoch at which each demand is met and the epoch in which final demand is met.
        """
        demand_met_epoch = {}
        list_of_sends = []
        buffers = {}
        for v in self.model.getVars():
            # Gurobi is not setting flows to be perfectly zero, so we check to ensure it is over 0.9.
            if 'flow' in v.varName and v.x > 0.9:
                if 'future' in v.varName:
                    continue
                components = v.varName.split('_')
                _, s_t, i, j, c, k = components
                list_of_sends.append(
                    (int(s_t), int(i), int(j), int(c), int(k)))
            if 'total_demand_' in v.varName and v.x > 0.9:
                components = v.varName.split('_')
                _, _, s, i, c, k = components
                s, i, c = int(s), int(i), int(c)
                if (s, i, c) in demand_met_epoch:
                    if demand_met_epoch[(s, i, c)] > int(k):
                        demand_met_epoch[(s, i, c)] = int(k)
                else:
                    demand_met_epoch[(s, i, c)] = int(k)
            if 'buffer_' in v.varName and v.x > 0.9:
                if 'buffer_ahead_' in v.varName:
                    continue
                components = v.varName.split('_')
                _, s, i, c, k = components
                s, i, c = int(s), int(i), int(c)
                if (s, i, c) in buffers:
                    if buffers[(s, i, c)] > int(k):
                        buffers[(s, i, c)] = int(k)
                else:
                    buffers[(s, i, c)] = int(k)
        correct_k = max(demand_met_epoch.values())
        return (list_of_sends, demand_met_epoch, buffers, correct_k)

    def get_viable_predecessors(self, flows: Set[Tuple[int, int, int, int, int]], s: int, d: int, c: int, k: int, pred_memo: Dict, pace: int = None) -> List[Tuple[Tuple[int, int, int, int, int], int]]:
        """
            Return every (flow, pace class) that could have delivered chunk (s, c) to node d by
            epoch k,
            i.e. all (s, n, d, c, k') in `flows` where n->d with the epoch offset implied by
            the link type (propagation alpha, per-hop beta, and cut-through switch legs).
            Sorted by send epoch (earliest first) so the DFS in _dfs_trace_to_source tries
            the earliest-arriving predecessor first (mirrors the old greedy min-epoch pick).

            For a switch d on a cut-through traversal, k is one before the epoch d forwards in, and
            `pace` is the class it forwards: only a same-class send reaching d in that epoch fed it.

            Memoized on (s, d, c, k, pace): the result is a pure function of `flows` and the query,
            independent of any back-trace path, so caching is sound. Which inputs the forest
            still has free is decided AFTER this lookup (in _dfs_trace_to_source), never by
            mutating `flows`, so the memo never goes stale.
        """
        key = (s, d, c, k, pace)
        cached = pred_memo.get(key)
        if cached is not None:
            return cached
        viable_flows = []
        # Loop over the neighbors to find every feasible incoming flow.
        for n in self.nodes:
            if self.topology.capacity[n][d] <= 0:
                continue
            alpha_num_back = self.get_alpha_num_back(n, d)
            if not self._paced(n, d):
                beta_num_back = self.get_beta_num_back(n, d)
                expected_flow = (s, n, d, c, k - alpha_num_back - beta_num_back)
                if expected_flow in flows:
                    viable_flows.append((expected_flow, beta_num_back))
            elif d in self._switches:
                # same-class send reaching the switch in the epoch it forwards (k + 1)
                expected_flow = (s, n, d, c, k + 1 - alpha_num_back)
                if expected_flow in flows and pace in self.flow_classes(*expected_flow):
                    viable_flows.append((expected_flow, pace))
            else:
                # end of a traversal: a class-b send finished landing in epoch k
                for b in self.pace_classes(n, d):
                    expected_flow = (s, n, d, c, k - alpha_num_back - b)
                    if expected_flow in flows and b in self.flow_classes(*expected_flow):
                        viable_flows.append((expected_flow, b))
        viable_flows.sort(key=lambda x: x[0][4])
        pred_memo[key] = viable_flows
        return viable_flows

    def stream_copies(self, f: Tuple[int, int, int, int, int], b: int) -> int:
        """How many class-b copies the solved send f carries. A flow var counts copies (pace
        classes made it integer), and a send split over several classes counts each in its own
        pace var; a send with one live class keeps its count in the flow var itself."""
        classes = self._pace(*f) if self._paced(f[1], f[2]) else {}
        if len(classes) > 1:
            var = classes.get(b)
            return int(round(var.X)) if var is not None else 0
        return self.flow_copies(*f)

    def _dfs_trace_to_source(self, flows: Set[Tuple[int, int, int, int, int]], s: int, node: int, c: int, k: int,
                             visited: frozenset, pred_memo: Dict, buffers: Dict, budget: List[int],
                             forest: SimpleNamespace, out_flow: Tuple[int, int, int, int, int] = None,
                             out_pace: int = None):
        """
            Trace how `node` received chunk (s, c) by epoch k back to what is already known --
            the source, or the forest of streams committed for earlier demands -- returning
            (hops, anchor), or None if there is no acyclic route.

              hops:   [(flow, pace class), ...] the NEW streams, destination-first;
              anchor: the committed stream the last of them continues (a switch input it is copied
                      from, or the delivery of the GPU it leaves), None when it leaves the source.

            A stream is one physical transmission, `(flow, class, copy)`: a flow var counts
            copies (stream_copies), so one flow tuple can be several. `out_pace` is the class of
            `out_flow`, the switch output this call traces the input of: a switch forwards in the
            class it received. At a switch the forest decides which inputs are free:
              * switch copy: an input already on the forest is JOINED -- the switch replicates it,
                so a second output reuses it rather than tracing another transmission. It feeds
                each out-link once: a second copy on the same out-link is another input's (_feeds);
              * no copy: each copy of an input feeds one output, so an input whose copies are all
                committed is not a candidate (this replaced the per-flow `claims` map).
            A GPU already on the forest is a join too: it holds the chunk, and the stream that
            delivered it is the parent of whatever it sends.

            At a REDUCING switch the solve says which of its streams are copied and which pass
            through (_add_role_vars, read back as `self.role_counts`), and a stream keeps its role
            across the switch: a pass-through output continues a pass-through input, the copied
            outputs continue the one copied input. So an output is traced in a role it still has
            room for (copy first, so the forest shares what the solve shares), the copied input is
            joined like any copy, and a pass-through input feeds one output. Each hop carries the
            role at its downstream end (None unless that end is a reducing switch), which
            _commit uses to count both ends.

            This is a depth-first search WITH BACKTRACKING: when a switch has several viable
            predecessors (common under switch_copy) the greedy min-epoch pick may dead-end at a
            cut-through top-switch mesh even though a real predecessor reaches the source; on a
            dead end we try the next predecessor instead of dropping the whole demand. Committed
            inputs are tried first, so the forest shares as much as the solution allows.

            `visited` holds the (node, send_epoch) vertices already on the current path. In
            the time-expanded graph GPU forwarding strictly advances the epoch, so the only
            cycles are same-epoch cut-through loops; excluding a predecessor whose
            (node, send_epoch) is already visited breaks exactly those zero-time loops while
            still allowing a node revisited at a DIFFERENT epoch (not a cycle). This also
            bounds recursion: every step consumes a distinct (node, epoch), so depth is at
            most num_nodes * num_epochs; `budget` caps total node expansions to keep a
            pathological (exponential) search from running away.
        """
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        # `node` is a switch whenever out_flow is set: it joins an already-traced input only if it
        # can replicate it (copies_at); a switch that cannot copy forwards each input once.
        copy = self.copies_at(node)
        reducing = out_flow is not None and node in self.reducing_switches
        pace = out_pace if out_flow is not None and self._paced(out_flow[1], out_flow[2]) else None
        candidates = self.get_viable_predecessors(flows, s, node, c, k, pred_memo, pace)
        if out_flow is not None and copy:
            candidates = sorted(candidates, key=lambda fb: forest.used.get(fb, 0) == 0)
        roles = [r for r in ("copy", "pass")
                 if forest.role_used[(node, out_flow, out_pace, r)]
                 < self.role_counts.get((node, out_flow, out_pace, r), 0)] if reducing else [None]
        for role, (f, f_pace) in product(roles, candidates):
            pred = f[1]
            if (pred, f[4]) in visited:
                # picking f would revisit a same-epoch vertex -> a zero-time cycle; skip it.
                continue
            if reducing:
                solved = self.role_counts.get((node, f, f_pace, role), 0)
                if forest.role_used[(node, f, f_pace, role)] >= solved:
                    # every copied input is already joinable (below); a pass-through input feeds
                    # one output per copy the solve passed through
                    if role == "pass" or not solved:
                        continue
                if role == "copy" and (node, f, f_pace) in forest.copy_stream:
                    return [], forest.copy_stream[(node, f, f_pace)]
            elif out_flow is not None:
                used = forest.used.get((f, f_pace), 0)
                if copy and used:
                    if self._feeds(forest, (f, f_pace, 0), out_flow, out_pace):
                        # A second copy on this out-link needs a second arrival (see _feeds).
                        continue
                    return [], (f, f_pace, 0)
                if not copy and used >= self.stream_copies(f, f_pace):
                    continue
            hop = (f, f_pace, role)
            if pred == s:
                # reached the chunk source node.
                return [hop], None
            if pred not in self.topology.switch_indices:
                held = forest.delivered.get((s, c, pred))
                if held is not None:
                    return [hop], held
                # A GPU relays out of its buffer; the epoch it received the chunk is given by
                # buffer. Without a buffer var this branch can't be continued -> try the next.
                if (s, pred, c) not in buffers:
                    continue
                nk = buffers[(s, pred, c)] - 1
            else:
                # A switch's upstream arrival epoch is one before its own outgoing send epoch;
                # get_viable_predecessors resolves the exact offset per incoming link type.
                nk = f[4] - 1
            sub = self._dfs_trace_to_source(
                flows, s, pred, c, nk, visited | {(pred, f[4])}, pred_memo, buffers, budget, forest,
                out_flow=f if pred in self.topology.switch_indices else None, out_pace=f_pace)
            if sub is not None:
                return [hop] + sub[0], sub[1]
        return None

    @staticmethod
    def _feeds(forest: SimpleNamespace, stream: Tuple, out_flow: Tuple, out_pace: int) -> bool:
        """Whether `stream`, entering a copying switch, already feeds a copy of `out_flow`.

        An out-link carries at most as many copies as arrive (_switch_egress_constr: inflow >= out),
        and an in-link of a copying switch brings one per class (class_copies). So two copies on one
        out-link, for two receivers behind a switch that cannot copy, are two arrivals over different
        in-links. An arrival not yet feeding the link is always left for each copy."""
        return any(child[:2] == (out_flow, out_pace) for child in forest.children[stream])

    def _commit(self, forest: SimpleNamespace, s: int, c: int, hops: List, anchor) -> None:
        """Add a traced path's new streams to the forest, source side first.

        A hop's role (None unless its downstream end is a reducing switch) is counted at that
        switch; its upstream end, if that is a reducing switch w, takes the role of the stream it
        continues there (a stream keeps its role across w) and is counted at w too."""
        parent = anchor
        for f, b, role in reversed(hops):
            stream = (f, b, forest.used.get((f, b), 0))
            forest.used[(f, b)] = stream[2] + 1
            forest.parent[stream] = parent
            if parent is not None:
                forest.children[parent].append(stream)
            if role is not None:
                forest.role_of[stream] = role
                forest.role_used[(f[2], f, b, role)] += 1
                if role == "copy":
                    forest.copy_stream[(f[2], f, b)] = stream
            if parent is not None and f[1] in self.reducing_switches:
                forest.role_used[(f[1], f, b, forest.role_of[parent])] += 1
            if f[2] not in self.topology.switch_indices:
                forest.delivered[(s, c, f[2])] = stream
            parent = stream

    def _sends_of_forest(self, forest: SimpleNamespace) -> List[Send]:
        """One Send per committed stream leaving a non-switch node, with every stream it reaches
        through switches as its tree. Under cut-through a switch forwards in the class it received,
        so the whole tree is one class and one span; a store-and-forward fabric (switch_pipeline
        off) holds each hop at its own beta and the send is charged its slowest.

        Checked: a switch that cannot copy continues each stream on one link, and one that can puts
        it at most once on each link. So every link of a send carries exactly one copy, which is what
        a send's paths mean and what every later stage charges (teccl.sends.links)."""
        sends = []
        for head in forest.parent:
            f, b, _ = head
            if f[1] in self.topology.switch_indices:
                continue
            branches, classes = [], set()
            stack = [(head, ())]
            while stack:
                stream, via = stack.pop()
                g, gb, _n = stream
                classes.add(gb)
                if g[2] in self.topology.switch_indices:
                    children = forest.children[stream]
                    onto = [child[0][2] for child in children]
                    if len(set(onto)) != len(onto) or (len(onto) > 1 and not self.copies_at(g[2])):
                        rule = ("copies at most once per link" if self.copies_at(g[2])
                                else "that cannot copy forwards it once")
                        raise AssertionError(
                            f"chunk {(f[0], f[3])} sent by {f[1]} in epoch {f[4]} arrives at switch "
                            f"{g[2]} once and leaves it toward {sorted(onto)}: a switch {rule}")
                    stack.extend((child, via + (g[2],)) for child in children)
                else:
                    branches.append(Branch(g[2], via, g[4] + self.hop_timing(g[1], g[2], gb)[0]))
            if self.user_input.instance.switch_pipeline and len(classes) != 1:
                raise AssertionError(f"send {head} spans pace classes {classes}; a cut-through "
                                     f"traversal keeps one class end to end")
            sends.append(Send(identity=(f[0], f[3]), sender=f[1], epoch=f[4],
                              fanout=tuple(branches), span=max(classes) + 1))
        sends.sort(key=_send_order)
        return sends

    def dfs_remove_unnecessary_flows(self) -> Tuple[List[Tuple[int, int, int, int, int]], Dict]:
        """
            This function removes the unnecessary flows from the list of flows.
            Traces the path of the chunk from the destination to the source accumulating the flows required to satisfy the demand.
            All the flows that are not required are removed.
        """
        flows, demand_met_epoch, buffers, _ = self.get_flows_buffer_demand()
        logging.debug(f'Number of flows before pruning: {len(flows)}')
        # Three steps, each reading only what the previous one produced: the solver's flows become
        # the forest of Sends (`self.sends`, the schedule), the schedule is optionally re-timed, and
        # every output section is rendered from the schedule alone -- so whatever happens to the
        # records between extraction and rendering is what the output describes.
        required_flows = self._extract_sends(flows, demand_met_epoch, buffers)
        self._retime_sends()
        return required_flows, self._render_schedule()

    def _extract_sends(self, flows: List[Tuple[int, int, int, int, int]],
                       demand_met_epoch: Dict[Tuple[int, int, int], int],
                       buffers: Dict[Tuple[int, int, int], int]
                       ) -> List[Tuple[int, int, int, int, int]]:
        """The solver's flows -> the forest of streams every traced demand uses -> `self.sends`.

        Also leaves the per-demand VIEW of that forest as solved (`per_demand_paths`,
        `per_demand_classes`) and the demands no acyclic path was found for (`untraced_demands`).
        Those describe the solver's routing and timing; the output is rendered from `self.sends`.
        Returns the flow tuples the traced demands use, in epoch order.
        """
        required_flows = set()
        flows = set(flows)
        # (s, d, c, k) -> [(s, i, d, c, k'), ...]. Memoizes the viable incoming flows that
        # could have delivered chunk (s, c) to d by epoch k (a pure function of `flows`).
        pred_memo = {}
        # Every demand's trace is committed into ONE forest of streams (stream = (flow, pace class,
        # copy), one physical transmission), so a later trace joins what is already there instead
        # of describing the same transmission again: a GPU that holds the chunk, or -- under
        # switch copy -- a switch input that is already being replicated.
        #   parent:    stream -> the stream it continues (None when it leaves the source)
        #   children:  the inverse, for grouping the forest into sends
        #   used:      (flow, class) -> streams of it committed so far
        #   delivered: (s, c, non-switch node) -> the stream that lands the chunk there
        #   role_of:     stream entering a reducing switch -> "pass" | "copy" there
        #   role_used:   (reducing switch, flow, class, role) -> streams committed in that role
        #   copy_stream: (reducing switch, flow, class) -> the copied stream entering it
        forest = SimpleNamespace(parent={}, children=defaultdict(list), used={}, delivered={},
                                 role_of={}, role_used=defaultdict(int), copy_stream={})
        # What the solve split at each reducing switch: (switch, flow, class, role) -> copies.
        self.role_counts = {}
        for (w, s_, u, v, c_, k), pair in self.roles.items():
            for b, (p, q) in pair.items():
                for role, var in (("pass", p), ("copy", q)):
                    n = int(round(var.X))
                    if n:
                        self.role_counts[(w, (s_, u, v, c_, k), b, role)] = n
        # The traced paths as flow tuples, keyed like the demand, and the demands no acyclic path
        # was found for. The paths are a per-demand VIEW of the forest (walk a demand's delivery
        # up to the source); `self.sends` below is the forest itself.
        self.per_demand_paths = {}
        # (s, d, c) -> the pace class of each hop of per_demand_paths[(s, d, c)], aligned with it
        self.per_demand_classes = {}
        self.untraced_demands = []
        for s, d, c in product(self.nodes, self.nodes, self.chunks):
            if not self.demand[s][d][c]:
                # If the node d did not request the chunk s c, then we can skip it.
                # If d is an intermediate node in the path to the destination, then the flows to d are
                #   accounted when we consider the flows to the destination.
                continue
            if (s, d, c) not in demand_met_epoch:
                logging.warning(f"Demand not satisfied for s_{s}, d_{d}, c_{c}")
                continue
            # We use demand_met as the last step may not have a buffer variable.
            demand_met_k = demand_met_epoch[(s, d, c)]
            # Trace the chunk's delivery back to the source with a backtracking DFS. It follows
            # only real hops and, keying its visited set on (node, epoch), never follows a
            # same-epoch cut-through cycle backedge -- that edge, never traced, is then dropped
            # as an unnecessary flow (the whole point of this pass). Backtracking matters under
            # switch_copy: a switch (esp. a cut-through top-switch mesh) can have several viable
            # predecessors, and the earliest one may dead-end while another reaches the source;
            # on a dead end the DFS backs up and tries the next instead of dropping the demand.
            # A budget bounds the (worst-case exponential) search. This supersedes the earlier
            # unsound whole-cycle removal: with binary flows a legit forward edge and a wasteful
            # reverse edge form one 2-cycle, so removing the cycle would delete the legit edge.
            if (s, c, d) not in forest.delivered:
                budget = [50 * len(self.nodes) * (self.num_epochs + 1)]
                traced = self._dfs_trace_to_source(
                    flows, s, d, c, demand_met_k, frozenset(), pred_memo, buffers, budget, forest)
                if traced is None:
                    # No acyclic route to source: the solver delivers this demand only via a
                    # same-epoch circulation (a phantom cut-through switch cycle -- a formulation
                    # artifact), or the search budget was exhausted. Skip this demand instead of
                    # hanging/crashing; flows collected for other demands are unaffected.
                    logging.warning(
                        f"Could not trace demand s_{s} d_{d} c_{c} back to source "
                        f"(no acyclic path -- likely a same-epoch switch circulation); skipping.")
                    self.untraced_demands.append((s, d, c))
                    continue
                self._commit(forest, s, c, *traced)
            my_path, classes = [], []
            stream = forest.delivered[(s, c, d)]
            while stream is not None:
                my_path.append(stream[0])
                classes.append(stream[1])
                stream = forest.parent[stream]
            required_flows.update(my_path)
            self.per_demand_paths[(s, d, c)] = my_path
            self.per_demand_classes[(s, d, c)] = classes

        # The authoritative result: one Send per physical transmission (teccl/sends.py).
        self.sends = self._sends_of_forest(forest)
        logging.debug(f'Number of flows after pruning: {len(required_flows)}')
        required_flows = list(required_flows)
        required_flows.sort(key=lambda x: x[4])
        return required_flows

    def _retime_sends(self) -> None:
        """The left shift (teccl/retime.py) on `self.sends`, if InstanceParams.left_shift asks for
        it. The ledger is this formulation's own capacity row: link (i, j) carries
        capacity * epoch_duration chunks per epoch, and a send of volume v and span sigma streams
        v / sigma of it in each epoch it holds the link."""
        self.retime_report = None
        if not self.user_input.instance.left_shift:
            return
        from teccl.retime import left_shift
        shifted, report = left_shift(
            self.sends, lambda link: self.topology.capacity[link[0]][link[1]] * self.epoch_duration)
        self.sends = sorted(shifted, key=_send_order)
        self.retime_report = report
        print(f"[MILP] {report.summary()}")

    def _render_schedule(self) -> Dict:
        """Every output section, from `self.sends` and the demand alone.

        A traced demand's chain is read off the records (`delivery_index`: on a forest, the send
        that delivered an identity to a node is unique), so the chunk paths, the flows, the demand
        completion times and the epoch count all describe the records -- re-timed or not.
        """
        index = delivery_index(self.sends)
        chunk_paths = {}
        lines = set()
        demand_met_str = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        epochs_required = 0
        for s, d, c in self.per_demand_paths:
            chain, cur = [], d
            while cur != s:
                send, branch = index[((s, c), cur)]
                chain.append((send, branch))
                cur = send.sender
            chain.reverse()
            ready = chain[-1][1].ready
            epochs_required = max(epochs_required, ready)
            # `ready` is the first epoch d holds the chunk; the demand is met by the end of the
            # epoch before it -- the index total_demand_sat first turns on at.
            demand_met_str[f"GPU {d}"][f"GPU {s}"][f"Chunk {c}"] = self.epoch_duration * ready
            segments = [_segment(send, branch) for send, branch in chain]
            chunk_paths[f"Demand at {d} for chunk {c} from {s} met by epoch {ready - 1}"] = segments
            lines.update((send.epoch, f"Chunk {c} from {s} traveled over {seg}")
                         for (send, _b), seg in zip(chain, segments))
        flows_str_info = {}
        # The collective this MILP actually solved (allgather or alltoall), so ncclize builds the
        # right collective instead of assuming allgather; "0-Formulation" is emitted alongside it
        # because the two are independent axes downstream (teccl_ncclize.is_lp_format) and the
        # structural nested-vs-flat sniff is only a fallback for schedules predating the field.
        flows_str_info["0-Collective"] = self.collective_name
        self.write_participants(flows_str_info)
        flows_str_info["0-Formulation"] = "MILP"
        if self.demand_spec.root is not None:
            flows_str_info["0-Root"] = self.demand_spec.root
        flows_str_info["1-Epoch_Duration"] = self.epoch_duration
        flows_str_info["2-Expected_Epoch_Duration"] = self.expected_epoch_duration
        flows_str_info["3-Epochs_Required"] = epochs_required
        flows_str_info["4-Collective_Finish_Time"] = flows_str_info["1-Epoch_Duration"] * flows_str_info["3-Epochs_Required"]
        # len(self.sources) is the demand-bearing source count, which is right on heterogeneous
        # topologies too (node_per_chassis * chassis assumes uniform GPUs per chassis).
        # A schedule that delivers nothing (every demand untraced) finishes at 0 and moves nothing.
        finish = flows_str_info["4-Collective_Finish_Time"]
        flows_str_info["5-Algo_Bandwidth"] = (len(self.sources) * self.topology.chunk_size
                                              * self.num_chunks / finish) if finish else 0.0
        flows_str_info["6-Demand_Met"] = demand_met_str
        flows_str_info['7-Flows'] = [line for _epoch, line in sorted(lines)]
        flows_str_info['8-Chunk paths'] = chunk_paths
        flows_str_info["9-Chunk_Size"] = self.topology.chunk_size
        # The transmissions themselves (teccl_ncclize.parse_sends): a switch copy is ONE record
        # with a branch per receiver, and each send is paced by its own pace class -- held for
        # `span` epochs at chunk / (span * epoch) -- rather than at one rate for every op.
        flows_str_info["10-Sends"] = [
            {"chunk": x.identity[1], "from": x.identity[0], "sender": x.sender, "epoch": x.epoch,
             "span": x.span, "rate": self.topology.chunk_size / (x.span * self.epoch_duration),
             "volume": x.volume,
             "branches": [{"to": b.receiver, "via": list(b.via), "ready": b.ready}
                          for b in x.fanout]}
            for x in self.sends]
        self.write_demand_section(flows_str_info)
        return flows_str_info

    def find_demand_satisfied_k(self):
        satisfied_epochs = {}
        for v in self.model.getVars():
            if 'total_demand_' in v.varName and v.x > 0.0:
                components = v.varName.split('_')
                _, _, s, i, c, k = components
                if (s, i, c) in satisfied_epochs:
                    if satisfied_epochs[(s, i, c)] > int(k):
                        satisfied_epochs[(s, i, c)] = int(k)
                else:
                    satisfied_epochs[(s, i, c)] = int(k)
        for s, i, c in product(self.nodes, self.nodes, self.chunks):
            if self.demand[s][i][c]:
                if (str(s), str(i), str(c)) not in satisfied_epochs:
                    logging.warning(
                        f"Demand not satisfied for s_{s}, i_{i}, c_{c}")
        return max(satisfied_epochs.values())

    def diagnose_switch_phantom_cycles(self) -> None:
        """
            Post-solve diagnostic that PROVES/locates same-epoch switch phantom cycles in the
            raw solved flow (not the pruned schedule). For each (source, chunk, epoch) it finds
            switch<->switch links carrying the chunk BOTH directions in the same epoch
            (flow[s][a][b][c][k]==1 AND flow[s][b][a][c][k]==1) -- a circulation the switch
            conservation constraint (out==in) satisfies with no GPU grounding -- and, for each
            such source, prints whether/when the chunk ever actually entered the switch fabric
            via a GPU->switch egress. "NO GPU->switch egress" is the smoking gun: the mesh flow
            for that source is conjured out of nothing. Reads model vars only; safe to call
            once a solution exists.
        """
        switches = set(self.topology.switch_indices)
        gpu_to_switch = defaultdict(list)          # (s,c) -> [(gpu, switch, k)]
        ss_edges = defaultdict(set)                # (s,c,k) -> {(a,b) switch->switch}
        for v in self.model.getVars():
            if not v.varName.startswith('flow_') or 'future' in v.varName or v.x <= 0.9:
                continue
            parts = v.varName.split('_')
            if len(parts) != 6:
                continue
            _, s, i, j, c, k = (int(p) if idx else p for idx, p in enumerate(parts))
            if i not in switches and j in switches:
                gpu_to_switch[(s, c)].append((i, j, k))
            elif i in switches and j in switches:
                ss_edges[(s, c, k)].add((i, j))

        phantom_sources = set()
        cycle_count = 0
        for (s, c, k), edges in sorted(ss_edges.items()):
            for (a, b) in edges:
                if a < b and (b, a) in edges:
                    cycle_count += 1
                    phantom_sources.add((s, c))
                    logging.warning(
                        f"[PHANTOM] same-epoch switch cycle: source {s} chunk {c} epoch {k}: "
                        f"flow[{a}->{b}]=1 AND flow[{b}->{a}]=1 (conservation satisfied circularly)")
        for (s, c) in sorted(phantom_sources):
            egress = sorted(gpu_to_switch.get((s, c), []), key=lambda x: x[2])
            if egress:
                logging.warning(
                    f"[PHANTOM] source {s} chunk {c} GPU->switch egress (only real way into the mesh): "
                    + ", ".join(f"{g}->{sw}@ep{k}" for (g, sw, k) in egress))
            else:
                logging.warning(
                    f"[PHANTOM] source {s} chunk {c}: NO GPU->switch egress ANYWHERE -> the mesh flow "
                    f"is pure circulation, conjured with no real origin at the source GPU")
        logging.warning(
            f"[PHANTOM] summary: {cycle_count} same-epoch switch 2-cycle(s) across "
            f"{len(phantom_sources)} (source,chunk) pair(s)")

    def get_schedule(self) -> Tuple[List[Tuple[int, int, int, int, int]], Dict]:
        if self.model.SolCount > 0:
            if self.user_input.instance.debug:
                # Phantom cycles are made infeasible by switch_acyclicity_constraints when
                # switch_pipeline+switch_copy are on, so this is normally a no-op; run it only
                # under debug to confirm/locate any (e.g. if that constraint is disabled).
                self.diagnose_switch_phantom_cycles()
            if not self.required_flows:
                self.required_flows, self.flows_str_info = self.dfs_remove_unnecessary_flows()
            return self.required_flows, self.flows_str_info
        else:
            return [], {}

    def write_schedule_to_file(self, schedule: List[Tuple[int, int, int, int, int]], filename: str):
        with open(filename, 'w') as f:
            for s, i, j, c, k in schedule:
                f.write(
                    f'Chunk {c} from {s} traveled over {i}->{j} at epoch {k}\n')
