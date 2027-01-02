# Reduction collectives by time reversal (ReduceScatter, Reduce)

Status: P1, P2 and P3 IMPLEMENTED 2026-11-27 (uncommitted; §12 has what was built, what was
measured, and two gaps found). P4 (ncclize) not started. Branch `reduction-collectives`
(worktree `../TE-CCL-reduction-collectives`), on main 347aefb. Committed on the branch so far,
all collective-agnostic groundwork:

| Commit | What | Section |
|---|---|---|
| d087a58 | R0: `allgather.py` / `AllGatherFormulation` → `milp_formulation.py` / `MILPFormulation` | §9.4 |
| 9db6367 | a folded child send keeps its span (`pieces_as_flows` + `rebase`); found by the unified ledger | §6.2.1 |
| d4275fd | the left shift in the FORWARD frame, `teccl/retime.py`, opt-in; ncclize's data-held report | §6.2.1 |
| 4e63445 | `verify_ncclize` books a multicast send on every listed peer (left out of the switch-copy-send merge) | §8.4 |
| e71a018 | A* removed (§11.8) | §11 |

Decided 2026-11-26 (§11): reducing set defaults to ∅ (GPU-only); reduction resources in
`TopologyParams`; left shift ON by default for reduction outputs; LP + any copy or reduce at a
switch always raises; host_relay dropped from the MILP altogether (§11.10, 2026-11-28); release tier off; BROADCAST
defaults to the MILP; names as proposed; unset `switch_copy` resolves per formulation (§11.11 a);
A* removed (§11.8). Nothing in §11 is open.

**Base: main 347aefb.** Main squashed the multicast branches (switch-copy-send and
milp-tier-speedups, e0f67b6) and cleaned up after the squash (347aefb). What main changes for this
plan:
- the MILP tiers were makespan > host_relay > latency_chain on main; host_relay has since been
  dropped from the MILP for every collective (§11.10), leaving makespan > latency_chain;
- `switch_no_drop` exists on main (§4.5);
- automatic per-tier stops exist (§6.3);
- two of the five §4.6 fixtures were deleted (§4.6, §6.1).

The revision:
- AllReduce moved to the next stage (§7).
- Collective semantics now come from the demand, through `has_multicast` / `has_reduction`
  (§3.1–3.2, §9.3).
- `allgather.py` / `AllGatherFormulation` are renamed to `milp_formulation.py` / `MILPFormulation`
  (§9.4).

Line numbers below refer to main 347aefb, before the rename (so `allgather.py:N` is now
`milp_formulation.py:N` give or take the R0 comment edits).

Read with `teccl/hierarchy/docs/switch_copy_design.md` (the `Send` model this builds on) and
`teccl/ncclize/docs/multicast_output_design.md` (§8 mirrors its output design).

## 0. Summary

Five decisions:

1. **A reducing collective is solved as its multicast DUAL on the transposed graph, and the
   solution is mirrored in time.** ReduceScatter is AllGather on Gᵀ, and Reduce(r) is Broadcast(r)
   on Gᵀ. §4 proves the mirror is exact for this MILP's timing model: pace classes, cut-through
   switches and propagation delay. Every feasible dual schedule maps to a feasible reduction
   schedule with the same makespan and the same link loads, and the reverse holds too. So the dual
   optimum is the reduction optimum, and a single reducing collective loses nothing by being solved
   through its dual.
2. **Inside TE-CCL, reduction schedules live in the dual frame, as ordinary `Send`s on Gᵀ.** The
   MILP, its forest extraction, the hierarchy and the stitch do not change. The mirror `t ↦ F − t`
   is applied once, when the schedule is written out (`"11-Reduces"`, §8.1). There is no new
   in-memory type.
3. **Where a reduction can happen is a hardware property.** A switch reduces only if it is declared
   reducing, and the reducing set is a subset of the programmable set. In a dual solve a switch may
   copy only if it can reduce. In-switch reduction gets its own state budget and fan-in bound (§5).
4. **A mirrored schedule is idle at its START.** The AllGather's idle tail becomes an idle head, and
   an eager runtime does not honour idle time. Two fixes (§6): an ASAP pass that provably never
   delays anything (on by default for reduction outputs), and an optional mirrored latency tier.
5. **Collective semantics are read off the demand, not the collective name.** A `Demand` records
   whether its tensor is a delivery (fan-out) or a contribution (fan-in), its root, and whether its
   entries are identities or aggregate volumes. Two helpers answer the semantic questions:
   `has_multicast` (copy can help) and `has_reduction` (an owner must ⊕). The driver takes the dual
   path iff `has_reduction`. After that, every level of the hierarchy asks its own tensor and
   inherits the frame, so coarse shapes that are no longer plain RS, R, AG or Broadcast are handled
   (§3.1–3.2). The collective enum survives only at the edges: building the demand, addressing, and
   labels (§9.3).

## 1. Scope

**In scope:**
- REDUCE_SCATTER (and its partial-participation variant) and REDUCE(root), or more generally any
  demand that `has_reduction`.
- The MILP formulation, flat and hierarchical. Hierarchical levels solved by the LP are included:
  their stitched output is whole-sub-chunk forests. A rail LP hierarchy mirrored with 0 violations
  on 2026-11-18 (§4.6); that fixture was deleted on main, so P1 regenerates one.
- Modeling of in-switch reduction capability and resources.
- The schedule output format.
- ncclize lowering for reductions performed at GPUs.
- Clean-up done along the way: the MILP rename (§9.4), and moving semantic collective checks onto the
  demand helpers (§9.3).

**Out of scope, with reasons:**

| Item | Why it is out |
|---|---|
| AllReduce | The next stage (§7). |
| Flat LP formulation | No copy, so its dual has no in-path aggregation. Its fractional pieces would also need provably disjoint sub-ranges for exactly-once (§4.5). |
| Non-commutative ⊕ | Merge order follows tree shape. |
| Reduction compute cost (γ) | Not modeled; reductions are free. |
| In-switch reduction lowering (XML / switch JSON) | §8.3, implemented in ncclize 2026-11-29; no runtime or simulator consumes it yet. |

The mirror itself does not care which collective it reverses. Scatter is the mirror of Gather, with
no ⊕ involved. That is not needed now.

## 2. The model being mirrored

For a link ℓ = (i, j):
- α_ℓ = `get_alpha_num_back(i, j)`: whole epochs of propagation.
- β_ℓ = `get_beta_num_back(i, j)`: extra epochs to serialize one chunk.

A send σ = (ℓ, k, b) of one identity starts its head in epoch k with pace class b:
- b = β_ℓ on a link with no switch at either end;
- any b ≥ β_ℓ in `pace_levels` on a paced link (`pace_classes`).

The constraints encode the following timing:

| Quantity | Value | Where |
|---|---|---|
| occupancy O(σ) | epochs {k, …, k+b}, each loaded (β_ℓ+1)/(b+1) against (β_ℓ+1)·cap_ℓ·Δ | `capacity_constraints`, allgather.py:611-646 |
| head at the far end H(σ) | k + α_ℓ. A cut-through switch forwards it, same class, on its out-links in epoch H(σ) | allgather.py:429-462 |
| landing Λ(σ) | k + α_ℓ + b + 1. A non-switch node holds it from the start of epoch Λ(σ); a store-and-forward switch (b = β_ℓ) forwards it in epoch Λ(σ) | `_arrival_flow` / `_paced_landing` (:98-107, :346-363); :463-481 |
| GPU send rule | sends x only in epochs with buffer[x][k] = 1. The buffer is binary and accumulates arrivals, so **a node receives an identity at most once** | :409-428, :388-402 |
| switch rule | per class: Σout ≤ in (no copy), or each out ≤ in (copy); switch buffer = 0 | `_switch_egress_constr`, :483-545 |
| horizon | a send variable exists only if it can land: k + α_ℓ + b ≤ T − 1 | :182, :247-257 |
| demand | `total_demand_sat[s][d][c][T−1] = 1` | `destination_constraints`, :281-319 |
| objective tiers (LEXICOGRAPHIC, MILP) | makespan > latency_chain (host_relay dropped 2026-11-28, §11.10), where latency_chain = −Σ_{s,d,c,k} `total_demand_sat` + Σ (flow entering a switch), at weight 1 | `hierarchical_objective_tiers`, :924-993 (latency half :981-985) |

Δ is the epoch duration, and T is `num_epochs`.

## 3. Reduction semantics

**The collective.** A reducing collective is a contribution tensor C[s][d][c] ∈ {0,1}: GPU d
contributes x_d[s,c] to shard (s,c), and the result `x_s[s,c] ⊕ (⊕_{d: C[s][d][c]=1} x_d[s,c])`
must end at the owner s. ⊕ must be associative and commutative.

| Reducing collective | C | Dual (multicast) collective, demand D = C |
|---|---|---|
| REDUCE_SCATTER | `all_gather_demand` | ALLGATHER |
| REDUCE(r) | `broadcast_demand(r)` | BROADCAST(r) |

D[s][d][c] = 1 means d wants (s,c) from s. That is the dual reading of "d contributes to (s,c)".

**The schedule.** A reduction schedule is a set of reduce records. A record (x, receiver u,
ready t_u, span σ, legs {(contributor vᵢ, viaᵢ, start eᵢ)}) works as follows:
- each contributor streams its current partial sum of x along viaᵢ toward u;
- legs merge at the switch where their paths join;
- u receives one stream and folds it into its own partial from epoch t_u.

A node's current partial is its own contribution (if C says it has one) ⊕ every partial addressed to
it.

**Feasibility.** A reduction schedule is feasible iff:
- **(R1) capacity:** per link per epoch, the same fluid rows as §2.
- **(R2) join causality:** a node's leg for x starts no earlier than the ready epoch of every record
  addressed to it for x.
- **(R3) exactly-once:** each (x, node) has at most one leg.
- **(R4) merges:** merges happen only at reducing switches (§5), with the switch timing of §2
  mirrored.
- **(R5) completeness:** per x, the receivers form an in-tree rooted at the owner that contains every
  contributor.

### 3.1 Semantics live in the demand, not in the collective name

A request becomes a `Demand` once, at the edge, and every later semantic decision asks the demand.
The type is Gurobi-free and lives in `solvers/demand.py`:

```python
@dataclass(frozen=True)
class Demand:
    tensor: np.ndarray            # [s][t][c] >= 0
    combining: bool = False       # False: t WANTS identity (s, c)                    (fan-out)
                                  # True:  t CONTRIBUTES to shard (s, c), owned by s;
                                  #        s ends with x_s ⊕ (⊕ of the contributions)  (fan-in)
    root: Optional[int] = None    # the root of a rooted collective, else None
    volumes: bool = False         # True: entries are aggregate VOLUMES of distinct data (the LP's
                                  # weighted coarse slot), so per-identity questions have no answer

fan(d)[s, c]     = |{ t : d.tensor[s][t][c] > 0 }|          receivers, or contributors
has_multicast(d) = not d.volumes and not d.combining and max fan ≥ 2
has_reduction(d) = not d.volumes and d.combining and d.tensor.any()
dual(d)          = replace(d, combining = not d.combining)   same tensor, root kept; solved on Gᵀ
```

**Why the thresholds differ.** A copy saves something only with at least 2 receivers. A reduction
always folds the owner's own value with at least one contribution, so a single contributor is
already a reduction: a 2-GPU ReduceScatter has exactly one contributor per shard. Merging along the
path is a different question: it needs at least 2 contributors to meet before the owner. Those
merges are the dual's copies, so "can this reduction merge in the network?" is
`has_multicast(dual(d))`. The helpers need no separate notion of in-network merging.

**Builders.** `build_demand_spec(collective, topology, num_chunks, root)` returns the `Demand`:

| Collective | `combining` | `root` |
|---|---|---|
| REDUCE_SCATTER, from `all_gather_demand` | True | — |
| REDUCE(r), from `broadcast_demand(r)` | True | r |
| GATHER / BROADCAST | False | r |
| ALLGATHER / ALLTOALL | False | — |

`build_demand` keeps returning the tensor (`build_demand_spec(...).tensor`), so its callers do not
change.

**One frame.** A solve hands its formulations an explicit demand (since 2026-12-23,
teccl/docs/demand_input_design.md §5): the user's from `requested_demand`, a level's from `quantize`.
`solved_frame(instance, d)` puts any of them in the solved frame -- `dual(d)` when
`instance.reduction_dual` is set and d is combining -- and `resolve_demand` (the builder's output in
that frame) remains the fallback for a formulation constructed on its own.

So the dual is a frame, not a second tensor. Because `dual(d).tensor` IS `d.tensor`, the formulation
builds exactly the tensor it would build anyway. `BaseFormulation`, `get_solver` and the driver all
apply `solved_frame`. The formulation therefore never sees a combining demand, and it never has to
know which collective was asked for.

### 3.2 Demand shapes at each hierarchy level

**The frame is decided once.** The dual is taken once, on the fine demand, and every level of the
hierarchy solves in the dual frame. The frame travels top-down in `InstanceParams.reduction_dual`,
which is deep-copied into every level's input exactly like `level_depth`. It is never re-inferred
from a level's tensor. This matters because in the dual frame a level's tensor is fan-out shaped,
and nothing in it says "these copies are merges".

**A level's own tensor decides only shape-dependent questions**, chiefly whether copying (= merging)
can help at that level. Those questions are asked of THAT level's tensor:

| Level | Tensor it solves | `has_multicast` of what it solves | In a reduction dual |
|---|---|---|---|
| fine root (flat, or hierarchical input) | identity tensor from `build_demand_spec`, solved as its dual | true iff some shard has ≥ 2 contributors (for RS, ≥ 3 participants) | the dual path is taken iff `has_reduction` of the requested demand |
| MILP coarse level | `milp_routing.coarsify_demand_preserving`: {0,1} columns, one per bundle of a (cell, destination-cell set) group. Identity semantics are kept | per level: true iff some column has ≥ 2 destination cells. An RS or AG over **two** cells is unicast-only here, because every identity has exactly one other cell | copies (= merges in the network) only where this level needs them. The §5 rows are skipped when no column fans out |
| LP coarse level | `abstract.coarsify_demand`: one weighted slot, each identity counted once per destination cell | **false by construction** (tagged `volumes=True`). Fan-out is already folded per destination cell, and the LP is copy-free | partials cross between cells unmerged; the merging happens inside the cells |
| crossbar / ring cell | `IntraCellDemand`; ingress fan-out (`copies_to`) only when `cell_switch_copy` holds | n/a (Gurobi-free) | under `reduction_dual`, the NVSwitch merges only if the cell switch is reducing (NVLS). Otherwise partials go unicast to the gateway and merge at that GPU |

**Tagging coarse demands.** `teccl/solvers/quantize.py` is the only place that builds a coarse
demand: `Demand(tensor, volumes=True)` for an LP level, `Demand(tensor)` for a MILP level.
`gurobi_level_solver` hands it to the level's formulation explicitly (`solve_on_topology(ui, topo,
demand)`), and `BaseFormulation` reads `.tensor`. (Before 2026-12-23 it travelled on
`topo.demand_override`.)

**Where coarse shapes stop being plain RS, R, AG or Broadcast**, and how each is handled:
- **unicast-only coarse levels** (the two-cell case above): no copies at that level;
- **mixed fan-out**, where some columns go to one cell and others to many (heterogeneous or
  partial-participation topologies): copies only on the multicast columns;
- **volume levels**: copy-free by construction;
- **intra-cell-only identities**: dropped from the coarse level and rebuilt by phase 3.

None of these changes the frame. Each only changes which copies are possible at that level.

**One exactly-once gate for everything.** Whatever each level did, the flat record set passes
`check_forest` before the mirror (Theorem 2), so no level's shape can produce an unnoticed double
count. The reducing switch set reaches coarse and cell topologies by the same three paths that
`programmable_switch_indices` already takes: `abstract.py:252-264`, `subtopology.py:70/137`, and
`_CellView` at `solve.py:647`.

## 4. The time-reversal theorem

### 4.1 The epoch map

Fix a horizon T. Let H = Gᵀ: H has a link (j, i) with the same cap, α and β for every link (i, j)
of G. For a send σ = (ℓ, k, b) on H with ℓ = (i, j), its mirror is

```
ρ_T(σ) = (ℓᵀ = (j, i),  k̄,  b)  on G,      k̄ = T − 1 − k − α_ℓ − b.
```

Write φ_ℓ(e) = T − 1 − α_ℓ − e. This is an order-reversing involution on epochs that depends only on
the link. It gives O(ρσ) = φ_ℓ(O(σ)), and ρ is an involution.

**The RS MILP is defined as the AG MILP on H with every send variable relabelled by ρ_T.** The
lemmas below show that each constraint family, once relabelled, states the physical reduction rule
on G. Theorem 1 follows.

### 4.2 Lemmas

**Lemma 1 (capacity).** The row of ℓ at epoch e sums exactly the sends whose occupancy contains e,
with a weight that depends only on (ℓ, b). Because O(ρσ) = φ_ℓ(O(σ)) and φ_ℓ is a bijection fixed by
ℓ, the row of ℓ at e in H equals, term by term, the row of ℓᵀ at φ_ℓ(e) in G.

Boundary rows:
- The code skips rows e < β_ℓ. They are implied by row β_ℓ, because a class b ≥ β_ℓ send that is
  live at e < β_ℓ is also live at β_ℓ.
- Their mirrors near the end of the horizon are implied by row φ_ℓ(β_ℓ), by the same argument.
- The created-variable rule k + α + b ≤ T − 1 is exactly k̄ ≥ 0, and k ≥ 0 is exactly
  k̄ + b ≤ T − 1 − α. So every mirrored send lies inside [0, T).

**Lemma 2 (cut-through switches).** In H, a switch w forwards in class b at epoch t whatever its
in-links (u, w) delivered at t − α_uw. Take a traversal u → w → v whose heads are k and k + α_uw.
After mirroring:
- (v, w) has head T−1−(k+α_uw)−α_wv−b;
- (w, u) has head T−1−k−α_uw−b.

The difference is α_wv = α_G(v, w). That is exactly the rule on G: the out-head equals the in-head
plus α of the in-link.

Per-class conservation maps to per-class conservation. A copy (one in, several out) maps to a merge
(several in, one out) of streams whose heads are simultaneous up to their α offsets. A
store-and-forward switch works the same way, with α+β+1 in place of α.

**Lemma 3 (GPU dependencies become joins).** In H, node v sends x on (v, y) at k_out only if its
unique arrival σ_in (unique because the buffer is binary) has Λ(σ_in) ≤ k_out. Now compute
Λ(ρσ_out) = k̄_out + α + b + 1 = T − k_out and head(ρσ_in) = k̄_in = T − Λ(σ_in). Therefore

```
Λ(σ_in) ≤ k_out   ⟺   head(ρσ_in) ≥ Λ(ρσ_out).
```

On G, v forwards its partial (ρσ_in, toward its former parent) only after the partial from y has
landed. Taken over every out-send of v in H, this is (R2) for v.

**Lemma 4 (end conditions).**
- "Source s holds x from epoch 0" in H ⟺ nothing reaches the owner after T in G.
- "Demand met by T−1" in H ⟺ every contributor's leg starts at or after 0 in G.

### 4.3 Theorem 1 (exact duality)

For every horizon T, ρ_T is a bijection between:
- feasible solutions of the AG MILP on Gᵀ with demand D = C, copies allowed exactly at reducing
  switches, read as their extracted forests (§4.5); and
- feasible reduction schedules on G, in the sense of (R1)–(R5).

It preserves per-link, per-epoch loads (through φ_ℓ). Hence OPT_RS(G, C) = OPT_AG(Gᵀ, C), and every
optimality certificate of the dual solve (its bound, its gap) holds for the reduction.

*Proof.*
- **Forward direction:** Lemmas 1–4 together with Theorem 2.
- **Converse:** mirror a feasible RS schedule, set the flow and pace variables from the mirrored
  sends and the buffers from their landings, and set copies at the merge switches. These are
  reducing, hence in the dual's copy set. Lemmas 1–3 give the capacity, switch and node rows. (R3)
  gives buffer ≤ 1. Lemma 4 together with (R5) gives the demand rows. ∎

### 4.4 The mirror on `Send` records

A `Send` has sender u, epoch k, span σ and branches (rᵢ, viaᵢ, readyᵢ). Its mirror is the reduce
record with:
- receiver u, ready F − k;
- legs (rᵢ, reversed viaᵢ, start F − readyᵢ);
- span σ, with kind, volume and rate unchanged.

Why: readyᵢ is the head of the last hop plus α + b + 1. By the computation in Lemma 3, the mirrored
first hop of leg i starts at T − readyᵢ, and the mirrored last hop of the send lands at T − k. **No α
appears.** On records, the mirror is t ↦ T − t on time points (epoch boundaries), so it needs no
topology.

Use F = `3-Epochs_Required` in place of T. Every ready is ≤ F, and every demand is met by F − 1.
ρ_F shifts the whole RS by T − F so that it starts at 0. A makespan-optimal dual has some source
sending at epoch 0 (otherwise it could be shifted earlier), so the RS ends exactly at F.

### 4.5 Exactly-once (Theorem 2), and why raw flows are never mirrored

**Theorem 2.** Let S be a set of `Send`s on H such that:
- (F1) each (identity, node) is the receiver of at most one branch;
- (F2) every branch lies on the delivery chain of some demand (no dead branch);
- (F3) every demand of D is delivered.

Then in ρ(S) each owner s ends with exactly `x_s ⊕ (⊕_{d: C[s][d][c]} x_d)`, with each term once.

*Proof.* Fix x. By (F1), every node other than s has a unique parent for x. By (F2)–(F3), the parent
pointers form a tree rooted at s that contains every contributor. By Lemma 3, in ρ(S) a node forwards
only after all of its children's partials have landed. Induct on height: the partial a node sends is
its own contribution ⊕ its children's partials, which is the ⊕ over the contributors in its subtree,
each counted once because sibling subtrees are disjoint. At the root this is the full sum. A switch
merge inside one record is the same induction, with the switch as a node that has no contribution. ∎

**Never mirror the raw flow variables.** Copy is idempotent; ⊕ is not.
- By default a copying switch's rule is `inflow ≥ each out` (:533-540). Two in-links may deliver x in the same
  class and epoch. Mirrored literally, the switch would send one partial up both in-links, and the
  owner would count that subtree twice.
- Conservation rows are `≥`, so drops are allowed.

The forest extraction already produces S with (F1)–(F3) by construction:
- `dfs_remove_unnecessary_flows` traces one stream per committed input, joins an input that is
  already committed when the switch copies, and keeps one `delivered` stream per GPU (:1161-1283);
- the hierarchical stitch emits only traced chains (`flat_schedule.back_trace`).

So **no solver change is needed for exactness**, but `check_forest` asserts (F1)–(F3) before every
mirror.

`InstanceParams.switch_no_drop` is now on main (default off, :541-545). At a copying switch it adds
`inflow ≤ Σ outs` and `inflow ≤ 1`. The second row is exactly the model-level form of the hazard
above: no second copy of x may reach a copying switch in the same epoch and class. A reduction dual
may turn it on to keep the model itself free of the hazard. It is not required, because the forest
is the gate. Its own documented gaps (same-epoch circulations among switches that do not copy, and
store-and-forward sends that are too late to land) are only dead flow, which the forest drops.

### 4.6 Prototype check on committed schedules

The scratch script mirrors every `"10-Sends"` record with ρ_F. It then checks the result in forward
time, with no AG semantics:
- every leg at or after 0, and every ready at or before F;
- exactly-once;
- every demander is a contributor;
- every non-owner receiver forwards its partial;
- join causality;
- every sender uplink (link, epoch) load equals its mirror.

| Fixture | F | records | multicast records (max fan-out) | violations |
|---|---|---|---|---|
| mini_2gpu_2nic_hier_allgather_milp_holder_flat | 218 | 42 | 8 (3) | 0 |
| hetero_hier_allgather_milp_holder_flat | 363 | 176 | 6 (2) | 0 |
| hetero_hier_allgather_milp_holder_2chunks_flat | 726 | 352 | 12 | 0 |
| rail_…_dual_plane_hierarchical_allgather_milp_b4_nows_flat (deleted on main) | 614 | 60,512 | 1,880 (14) | 0 |
| rail_…_dual_plane_allgather_flat (LP; deleted on main) | 2555 | 65,280 | 0 | 0 |
| rail_…_dual_plane_hierarchical_allgather_milp_b4_nows_mergedlat_flat (main, merged tier) | 611 | 57,956 | 612 (25) | 0 |

Re-run on 2026-11-25 against main: all four AllGather schedules on main that carry `"10-Sends"` (the
first three rows and the mergedlat row) mirror with 0 violations and 0 load mismatches. The two
deleted rows are the 2026-11-18 results on the old base. Main has no hierarchical-LP schedule with
`"10-Sends"` any more, so P1 regenerates one.

None of the fixtures has a duplicate delivery, so (F1) already holds on the producers' output, and
`check_forest` is a guard, not a repair. In every multicast record, all legs start in the same epoch
(α rounds to 0 there), so the merges are simultaneous.

### 4.7 Transposition

Mirroring a dual that was solved on G instead of Gᵀ is wrong whenever cap or α depends on direction:
the RS would put on (j, i) traffic that the solve budgeted for (i, j).

**18 of the 20 named topologies are transpose-symmetric** in both cap and α, including every
hierarchical one. DGX2 and NDv2 are not.

`transposed(topology)` is a shallow copy with `capacity` and `alpha` transposed. `ports` is already
symmetric (`Topology._check_ports`). When the topology is symmetric, `transposed` returns the same
object, so every symmetric run is unchanged.

For a hierarchical solve, `forward_bridges` (`forward_dwell_constraints`) is rebuilt by `abstract()`
from the transposed fine topology. The co-location relation it encodes is symmetric when both links
are reversed, because a GPU owns a port in both directions. A test asserts this.

## 5. Where switches may reduce, and what it costs

### 5.1 Capability sets

`reducing ⊆ programmable ⊆ switches`. The default for `reducing` is ∅ (decided, §11.1). That covers stock Ethernet and
IB without SHARP, PCIe root complexes, and NVSwitch without NVLS.

In a dual solve:
- `copy_switches := copy_switches ∩ reducing` (allgather.py:37-39);
- `cell_switch_copy` additionally requires the cell's switch to be reducing (hierarchy/solve.py:282-300).

A non-reducing switch can still carry several partials of one shard, one per contributor subtree
(`class_copies` already allows `max_copies` copies on a link into a non-copying switch). Those
partials then merge at a GPU, which Theorem 2 already covers. With `reducing = ∅`, the RS reduces
only at GPUs and every record has a single leg.

### 5.2 Reduction-state budget

**Hardware.** An in-switch reduction holds a partial sum per packet slot, from the first contribution
until the last. In SwitchML a slot is reused only after every worker has contributed; with workers in
lockstep the pool is sized to the bandwidth-delay product and uses under 10% of switch memory. What
binds is **skew**: a stream of rate ρ held for skew θ needs ρθ bytes. Lemma 2 guarantees same-epoch
heads, but not alignment within an epoch, so the worst case is θ = Δ. Write θ = ϑΔ with ϑ ∈ (0, 1].

**Indicator.** For a reducing switch i, identity (s, c), epoch k and class b:

```
out_b = Σ_v pace_b[s][i][v][c][k]          (dual out-links = the reduction's in-links)
r_b ∈ {0,1},     (D_i − 1) · r_b ≥ out_b − 1          D_i = out-degree of i
```

r_b is forced to 1 exactly when out_b ≥ 2, i.e. at a real merge. Otherwise it is free and can only
tighten the budget, so it never changes an optimum. Two classes for one identity at one switch are
two streams, and therefore two reductions.

**State row**, for each reducing switch i and epoch k:

```
Σ_b Σ_{l=0..b} Σ_{s,c}  r_b[s,i,c,k−l] / (b+1)   ≤   R_i,        R_i = M_i / (chunk_size · ϑ)
```

Derivation: a class-b stream runs at rate chunk/((b+1)Δ) for b+1 epochs. In each of those epochs it
holds chunk·ϑ/(b+1) of state, and the live streams together must fit in M_i.
- Δ cancels.
- With ϑ = 1, the budget is the worst case: M_i/chunk_size buffers of one chunk each.
- A small ϑ (contributors held in lockstep by gates) makes the row non-binding, as SwitchML observes.
- The 1/(b+1) weighting is the same as in the paced capacity rows.

The row is written in the dual frame. Its windows mirror like link windows (Lemma 1), so the budget
also holds in the RS frame.

### 5.3 Fan-in

In the switch rule itself, per (s, i, c, k, b) at a reducing switch: `F_i · inflow_b ≥ Σ out_b`.
`inflow_b` is the merged stream leaving toward the owner and `out_b` the partials arriving, so
each merged stream combines at most F_i partials. (Changed 2026-11-28 from `out_b ≤ F_i` in
`switch_reduction_constraints`, at the user's suggestion: the limit is per merge, so it belongs in
the per-merge row, and the product form stays right if more than one merged stream leaves.) This
is for aggregators that are limited by a contributor bitmap or by ports. Measured on mini: F = 2
gives 3 epochs with every merge of fan-in 2 (a 3-leg record merges twice, at leaf 5 then leaf 4);
F = 1 forbids every merge and gives 4 epochs against the GPU-only 3, the §12.3 (1) gap.

### 5.4 Optional: aggregation throughput

```
Σ_b Σ_{l=0..b} Σ_{s,c} out_b[s,i,c,k−l] / (b+1)   ≤   P_i · Δ / chunk_size
```

This row is linear and conservative: it also counts pass-through streams at a reducing switch. It is
for SwitchML-class switches, where full-rate aggregation leaves about 16 of 64 100G ports for
workers.

### 5.5 Not modeled

The following decide whether a switch belongs in `reducing`, and with what budgets. None of them
changes §4.

| Platform | Constraint | How it would enter the model |
|---|---|---|
| Tofino | Registers are local to a pipeline, so contributors on several pipelines need recirculation through loopback ports | a per-pipeline R and a recirculation-capacity row |
| SHARP | Streaming aggregation allows one active tree per switch (one doc page says per port) | all identities share one in-tree per switch: a heavy combinatorial constraint |
| NVLS | Reduction is a pull to ONE GPU over one switch hop. Membership is fixed per multicast object. The issuer's own data crosses NVLink, for both `multimem.st` and `ld_reduce` | the copy model ignores this self-traffic in both directions |
| all | Data types: Tofino adds integers only; NVLS accumulates with `.acc::f32`; no scale-aware FP8 | decides per data type whether the switch is in `reducing` |

## 6. Making the reduction realizable on an eager runtime

### 6.1 The problem, measured

The mirror turns the AG's idle tail into an idle head: GPU d's first RS send is at F minus the epoch
in which d's last AG delivery landed. An eager runtime fires a send as soon as its data dependency
holds. A leaf contribution's data is local from t = 0, so a leg scheduled later fires early unless a
gate holds it back. It then takes capacity the solve gave to other sends, and it reaches a switch
merge before its partners.

Per-GPU first RS send on the mirrored fixtures:

| Fixture | GPUs whose first send is after epoch 0 | median first send / F |
|---|---|---|
| mini_2gpu_2nic hier | 100% | 0.5% |
| **hetero hier** | **86%** | **59.5%** |
| rail dual-plane hier b4, merged tier (main) | 99.6% | 1.1% |
| rail dual-plane hier b4 (deleted on main) | 99.6% | 1.2% |
| rail dual-plane LP (deleted on main) | 87.5% | 1.3% |

The heterogeneous fixture is the straggler case: most GPUs would wait most of the RS for no data
reason.

### 6.2 Left-shift pass (on by default for reduction outputs, §11.3)

The pass re-times records. It never changes a route, a span or a merge.

**Ledger.** The pass keeps the load of every (link, epoch) row and every (reducing switch, epoch) row,
in the solver's own load model:
- a record charges `volume / span` to every link of its tree, for each epoch of its window on that
  link (`sends.link_windows`, as `flat_schedule.assert_link_capacity` charges it);
- the reducing switches get the §5 state rows.

**Order.** Records are processed in nondecreasing original start. Ties are broken first by the
longest remaining tail, i.e. the time from the record's landing to its shard's completion at the
owner in the original schedule, longest first. Any tie left after that is broken by
(receiver, identity, legs), so the pass is deterministic: the same input always gives byte-identical
output.

**Step.** For record R with original start e_R, let e_dep be the earliest epoch at which every
partial addressed to R's contributors for its identity x has landed, among the placed records. Try
e = e_dep, …, e_R and take the first e at which adding R's windows keeps every row R touches within
budget. All of R's legs move together, so merges stay simultaneous. R's ready moves by the same
amount, and R joins the ledger.

**Capacity safety holds for any order.** The invariant is: *the ledger holds only placed records,
and satisfies every row.*
- It holds for the empty ledger.
- Placing R checks every row R touches and leaves every other row unchanged.
- When every record is placed, the ledger is the whole schedule, so the output satisfies every row.

Records that are not yet placed never need to be considered: an overlap between two records is
checked when the second of them is placed. Data dependencies also hold. Anything that depends on R
starts after R lands, so it is placed after R in this order, and placing R never invalidates an
earlier placement.

**Theorem 3 (the search never fails, and nothing moves later).** Suppose every record's windows start
at the record's own start. That is the regime in which `link_windows` is exact: propagation rounds to
zero, which covers every hierarchy level and every SLOWEST_LINK solve. Then e_R always passes the
check at R's turn. Hence the pass never fails, no record starts later than before, and the makespan
is at most the input's.

*Proof.* Every record placed before R has original start q ≤ e_R (that is the order) and new start
q' ≤ q. A window that slides left can only lose load at epochs at or after its old start: if t ≥ q
and t ∈ [q', q'+σ), then t ∈ [q, q+σ). R's windows all lie at epochs ≥ e_R ≥ q. So on every row R
touches, the ledger carries at most what the placed records carried there in the original schedule,
and the original schedule fit R. The dependency condition holds at e_R as well, because R's
predecessors landed no later than they did originally. ∎

Example, on one link of 1 chunk/epoch with every record's data ready at 0:

```
original:  epoch 0 1 2 3 4        after:  epoch 0 1 2 3 4
                 . A A B C                      A A B C .
```

A moves to 0. B tries epochs 0 and 1, which A holds, and takes 2. C takes 3. B's original epoch 3 was
guaranteed to still be free when B's turn came, because A only gave up epochs, never gained any.

**The order matters.**
- **Any dependency-respecting order gives a valid schedule.** Nondecreasing original start is such an
  order, because a predecessor lands before its successor starts.
- **Only nondecreasing original start guarantees that nothing moves later.** Counter-example: in the
  picture above, if C (data ready at 0) were placed before A, C would take epoch 0. A would then find
  its original epoch taken and have no start ≤ its original.
- **Ties can change the result, though never its validity.** Say two records with the same original
  start compete for one free early slot. Either one can take it, and the receiver that gets its
  partial first can forward sooner, so per-shard completion times differ. The tail rule gives the
  early slot to the record whose delay would delay its shard.

**No order makes the pass optimal.** Re-timing with routes held fixed, under capacity, is itself a
capacitated scheduling problem, which is NP-hard in general. The pass has a narrower job: remove the
idle head the mirror creates, at no risk. Optimizing release times, including the choice of routes,
is what the §6.3 tier does.

**With α > 0**, the windows on later hops start at offsets from a record's start, so start order need
not order the windows on every shared link. A shifted record can then gain load at an epoch where a
later record originally sat. Capacity is still never broken, because the check still runs. What can
happen is that a record finds no start ≤ e_R. The pass then returns the input unchanged, which is
feasible because it came from the solver.

The pass is written in the forward frame. In the dual frame it is the same thing as a right-shift
(ALAP) of the AG.

**What is left for gates.** After the pass, the remaining waits are capacity waits; a dependency wait
is enforced by the data itself. Capacity waits are exactly what ncclize's pacing gates express
(finish-before-start on each link window: P1/P2 on the sender's own links, P4 remote). No new
mechanism is needed.

For hierarchical schedules, the intra-cell (unpaced) records were certified by NVSwitch rounds, not
by link rows. The crossbar port model (one chunk per GPU port per round) turned out to BE the link
row at the fine epoch delta, so one ledger covers every record kind (§6.2.1).

### 6.2.1 Implemented in the forward frame (2026-11-26, d4275fd)

The pass is collective-agnostic, so it was built and tested on AllGather/AllToAll schedules first.
The reduction dual will reuse it on mirrored records (§9.2).

**Where it lives.** `teccl/retime.py`, `left_shift(sends, budget) -> (sends, RetimeReport)`: a pure
function on `Send` records, next to `sends.py`, not in a formulation. It runs once, on the FINAL
schedule, after the records exist and before any output is built:
- **flat MILP:** `dfs_remove_unnecessary_flows` is split into `_extract_sends` (the forest,
  `self.sends`), `_retime_sends`, and `_render_schedule`, which builds every section from the
  records alone. Budget: `capacity * epoch_duration` chunks per epoch, the MILP's own row.
- **hierarchical (LP and MILP):** `flat_schedule.build_flat_schedule`, after `build_records` and
  `back_trace`, on `shipped_records` (only the branches some demand chain takes, so pruned records
  hold no capacity); then the capacity check and `back_trace` run again on the shifted records.
  Budget: `flat_schedule.link_budget`, capacity at delta. Never at a level: `rebase` works in
  band-relative coordinates, and the stitch re-lays every level's timing anyway.
- **skipped:** flat LP (no records), with a warning. Opt-in via `InstanceParams.left_shift`
  (default off); hierarchy levels always run with it off.

**What moves is a group (2026-12-26).** Network records on one connection (same sender, receivers and
routes) that start in the same epoch move together, and a group waits for the one before it on its
connection. The runtime sends one connection's records in order, and ncclize makes up for that by
widening the rates of records with EQUAL starts only. Moved one by one, a reduction's records start a
few epochs apart (their inputs land over NVLink one after another) and each queues at its small share
of the link: the 18 hetero W1 ReduceScatterVs had 85-981 such overlaps each, now 0, at the same planned
makespan and nearly the same landings (1b N1, GPUs only: 4.91M of 4.93M epochs of the shift kept).
Theorem 3 is unchanged: a group shares one original start, and its wait is capped there.

**Precondition, checked from the records.** Every branch lands exactly `span` epochs after its send
starts (`ready == epoch + span`), which is what alpha = 0 with cut-through switches produces.
Otherwise (alpha > 0, a store-and-forward switch on a path), or if the input already exceeds its
own ledger, the pass returns the input unchanged with the reason. Under the precondition every
window starts at its record's start, which is the case Theorem 3 needs.

**One ledger for every record kind.** Per (link, epoch), `volume / span` per epoch of the window.
Checked on unshifted records before building anything: 12 hierarchical inputs (mini, hetero,
nested, two_pod_rail, all four dual-plane topologies) and 18 flat MILP inputs peak at exactly 100%
with no violation. The check exposed one real bug: a child level's inter-subcell send lost its
duration when folded into its parent (4x overload on NestedCluster; 9db6367).
`assert_link_capacity` now charges every kind per fine epoch, and the stitch's pacing report runs
on the records (`origin = W`), with the same counts as before on unshifted schedules.

**Neutral when off.** Same solved model, old code vs new: identical output on 18 flat MILP inputs
("7-Flows" is now sorted within an epoch instead of in set order) and on 12 hierarchical inputs plus
SyCCL A100 AllToAll.

**What it buys (forward frame).**
- Flat MILP: makespan unchanged everywhere (the solver's makespan tier is exact); summed landing
  down up to 54% (HeteroTapered 4348 → 1992, IncastSwitch 243 → 162).
- Hierarchical: makespan down 0–1.2%; NestedCluster 1741 → 337 fine epochs, the slack of the nested
  band layout (root network links peak at 17%).
- SyCCL A100 32 GPU (replayed from the saved stitched schedules): AllGather MILP 534 of 932 sends
  earlier, makespan 0.2804 s unchanged, summed landing −1.6%; AllToAll LP: nothing moves.

**Runtime realizability.** ncclize's pin report, split by the new `split_data_held`:
- hierarchical: the shift turns sends that NOTHING held (they waited for a band edge with no clock)
  into sends held by their data, which lands over an unpaced intra-cell hop exactly at their start.
  SyCCL AllGather: 5 early + 1 data-held → 0 early + 1 data-held.
- flat MILP: the remaining unpinned sends are capacity waits whose blocker finishes exactly at their
  start on another GPU. Only P4 could gate them, and `parse_sends` keeps P4 off for
  `"0-Formulation": "MILP"`. Left as is for now (HeteroTapered 17 → 10, IncastSwitch 8 → 1).

**What the reduction dual adds.** Two hooks the current signature does not have yet:
`dependencies` (a record starts when every partial addressed to it has landed: a join, not one
parent) and extra row families (the reducing-switch state rows of §5.2). The core loop, the order,
the precondition and the ledger are unchanged.

### 6.3 Mirrored latency tier (opt-in; MILP levels) -- REMOVED 2026-11-29

*The MILP's last tier lost its latency half on 2026-11-28 (acfc4f6: makespan > switch_chain), so
there is nothing left to flip, and `InstanceParams.reduction_release_tier` was removed with it. The
left shift (§6.2) is what times a reduction early. Kept as the record of the design.*

**Lemma.** Take a delivery of x to d that lands at Λ, so `sat[k] = 1` for k ≥ Λ − 1. Then
Σ_k sat = T − Λ + 1 = ℓ + 1, where ℓ = T − Λ is d's release epoch in the mirror (Lemma 3).

So the AG latency term, −Σ sat = −Σ(ℓ + 1), picks, among makespan-optimal duals, the RS that releases
**as late as possible**. Flipping its sign (+Σ sat) picks the RS that releases as early as possible.

**On main the MILP has no separate latency tier.** Latency shares the last tier with switch_chain at
weight 1: `latency_chain = −Σ sat + Σ switch-ingress flow` (:981-985), then below host_relay. The release
tier therefore flips only the latency half:

```
release_chain = +Σ sat + Σ switch-ingress flow        (one sign at :984, no new variables)
```

**The weight-1 argument mirrors exactly.** On main, a switch hop is worth taking iff it lands a chunk
one epoch earlier. In the mirror, a hop into a switch is worth taking iff it releases a contribution
one epoch earlier. Both terms count the same event ("one chunk, one place, one epoch"), and the
mirror maps events one-to-one.

**It interacts with the automatic tier settings** (base_formulation.py:373-470):
- `release_chain` has no negative coefficient, so `_cost_floor` classifies it as a COST tier with
  floor 0 and sets `BestObjStop = 0`. That stop can never trigger, because the final-epoch `sat`
  rows force Σ sat ≥ the number of demands. So it is inert, and only the log line ("is a cost tier")
  is misleading.
- As the last tier it keeps `LAST_TIER_MIP_GAP` (1%) and the barrier-only root, like
  `latency_chain`.
- Implementation: either accept the inert stop, or return no floor for this tier. A
  `cost_tier=False` tag on the tier tuple would be the explicit form.

**What host_relay means in the mirror.** On the dual it counts flow leaving a GPU for a chunk that
GPU did not originate. Mirrored, that is flow reaching a GPU that is not the shard's owner, i.e. a
merge performed at a GPU. Because relay outranks latency on the MILP, a dual solve prefers, among
makespan-optimal schedules, contributions that go straight to the owner or merge in a reducing switch
over aggregation trees through GPUs.

**That preference is not justified (user review, 2026-11-26).** A reduction tree over N
contributors performs N−1 ⊕ wherever they happen, so the tier does not save reduce work: moving a
⊕ from an intermediate GPU to the owner costs the same kernels but scores better. What it actually
prefers is incast at the owner over GPU aggregation trees, lexicographically, at any latency cost.
GPU ⊕ runs at HBM rate (not the bottleneck), both merge kinds shrink downstream volume equally, and
the real switch-merge limits (state, fan-in) are already hard rows (§5); at a coarse level the
"host" is a cell, where aggregating through cells is the standard hierarchical tree. The switch-
chain half of the last tier already favours switch merges as a weight-1 trade (a fan-in-m switch
merge costs 1, a GPU merge fed through that switch costs m). **Decided (trial, 2026-11-26):** drop
host_relay from the tiers under `reduction_dual` (§11.10), so the dual's tiers are makespan >
latency_chain (or release_chain). The dual solve is then no longer the AG solve on Gᵀ tier for
tier, but the makespan tier, and hence Theorem 1's makespan equality, is unchanged.
**Superseded 2026-11-28:** host_relay is dropped from the MILP for every collective (§11.10), so
the dual solve is again the AG solve on Gᵀ tier for tier.

The tier and the left-shift do different jobs: the tier chooses among routings, and the left-shift
only re-times the routing it is given.

A different target is the earliest **shard completion**, which is what an AllReduce would overlap
on. In the dual it corresponds to the latest first departure of each source chunk. It needs a
cumulative departure indicator per (s, c, k) and is left to the next stage (§7).

## 7. Next stage: AllReduce (not in this plan)

AllReduce is left for the next stage. This plan only fixes the interfaces that stage will build on:
- forward-frame `"11-Reduces"` records;
- per-shard completion times (`"6-Shard_Done"`);
- the shard-completion tie-break of §6.3.

None of this plan's code assumes that a reduction is the last stage of a collective.

## 8. Output and lowering

### 8.1 The `"11-Reduces"` section

`reduction.serialize` writes it from the dual `"10-Sends"` with F, in forward-frame times:

```json
"11-Reduces": [
  {"chunk": 0, "from": 4, "receiver": 4, "ready": 291, "span": 72, "rate": 50.0, "volume": 1,
   "legs": [{"from": 0, "via": [17], "epoch": 219},
            {"from": 8, "via": [17], "epoch": 219}]}
]
```

`from` at the top level is the owner (the identity's source label, as in `"10-Sends"`). The fields
mirror `"10-Sends"` with sender↔receiver, epoch↔ready and branches↔legs, so readers can share code.

Other sections:
- `"0-Collective"`: the requested collective's name (`reduce_scatter` | `reduce`).
- `"0-Dual"`: `allgather` | `broadcast`.
- `"0-Root"`: from `Demand.root`.
- `"3-Epochs_Required"` / `"4-Collective_Finish_Time"` are recomputed after the left-shift.
- `"6-Shard_Done"` is owner → chunk → epoch.
- The AllGather-specific `"6-Demand_Met"` / `"7-Flows"` / `"8-Chunk paths"` are not written.

### 8.2 ncclize: reductions at GPUs

This covers single-leg records, i.e. every record when `reducing = ∅`.

- **Parsing.** `parse_reduces` returns `parse_sends`' tuple: steps from leg epochs, route keys from
  `via`, completion = ready, plus a per-send reduce flag.
- **Collective.** The taccl collective is `reduce_scatter` / `reduce` (taccl_collectives.py:188-195).
  Partial-participation variants are to be added, mirroring `allgather_subset` (:170).
- **Coverage check.** `check_implements` propagates with a union (`|=`). That proves coverage, not
  exactly-once (§8.4).
- **Receive op.** Flagged sends get the receive-reduce-copy op `rrc`. The 9-tuple path at
  taccl_ncclize.py:1059-1061 has it; the TE-CCL 3-tuple path needs the flag plumbed through
  `grouped_sends`.
- **Same-step fan-in.** This is common: it is the mirror of a GPU sending one identity to several
  neighbours in one epoch.
  - **Bug today:** two same-step writes to one buffer key get no edge between them. `recv_depends`
    reads only earlier steps (:1055), and `new_writers` accumulates (:1151-1152). The two receives
    also run in different threadblocks (one per connection), so under `rrc` they race on a
    read-modify-write.
  - **Why not serialize:** serializing them would stall the second sender once its connection FIFO
    fills, i.e. it would serialize the links that the solve ran in parallel.
  - **Lowering:** concurrent plain receives into scratch, then local reduces into the accumulator,
    ordered after every receive of that key in the step.
  - **Pre-flight:** confirm that the vendored msccl-executor runtime supports a local reduce op
    (`re`) and scratch buffers. ncclize already has `use_scratch` / `remap_scratch`.
- **Pacing.** Paced windows come from the records, (e, e + span) per leg. `_finish_before_start_gates`
  is generic over links.
- **XML.** The `coll` attribute handles `reduce_scatter` already (:1387-1392). `reduce` has to be
  added.

### 8.2.1 Implemented (2026-11-28, uncommitted)

- `teccl_ncclize.parse_reduces` reads `"11-Reduces"` into parse_sends' tuple: each leg is a taccl
  send of the shard's ADDRESS (ReduceScatter: owner rank * factor + label; Reduce: label) from the
  contributor to the receiver; pacing windows (leg epoch, epoch + span); the data-held report uses
  when the contributor's partial is complete. A multi-leg record (an in-switch merge) raised
  NotImplementedError (8.3). Port-split links raise for reductions (the split reads "7-Flows").
- `_build_collective` maps `reduce_scatter` / `reduce` to taccl's combining collectives, whose
  union-based check_implements proves coverage. Partial participation raises. (Lifted for
  ReduceScatter(V) on 2026-12-25: a passive relay's first partial is a plain recv into scratch;
  see demand_input_design.md §22.)
- `taccl_ncclize.ncclize`: a combining collective receives with `rrc`. **Same-step fan-in**: the
  first partial of a shard in a step is received with `rrc` into the accumulator; every further
  one is a plain `r` into a fresh scratch slot, followed in the same threadblock by a local `re`
  (accumulator += slot) that waits for the previous reduction of that step. The receives all run
  concurrently; only the local reductions are ordered. (A first version CHAINED the rrc ops
  instead, because the simulator did not execute `re`; with the simulator's 2-op connection FIFO
  credits (b7d2057) a chain holds the second sender, so `re` was added to the simulator.) The
  pacing-gate index skips `re` (it is no reception); a send into scratch names the scratch slot,
  so the FIFO check still pairs it with its receive.
- Simulator (`~/Desktop/ns-3-alibabacloud`, master df6b107, uncommitted): `NonTransferHandler`
  executes `MSCCL_REDUCE` (dst += every fused source, MSCCL's semantics), and the tester and
  mini harness gain `--coll=reduce_scatter|reduce` (`--root`) with an exact-sum check
  (`CollectiveTester::{Setup,Verify}{ReduceScatter,Reduce}`). Built locally (release,
  `--enable-modules=distributed-ml`, macOS needs `-undefined dynamic_lookup` for shared libs and
  Python <= 3.11 for `./ns3`). mini_1gpu_1nic ReduceScatter (8 rrc + 4 scratch r/re) and Reduce(0)
  verify on real data; a broken XML (one rrc turned into r) reports incorrect.
- A non-owner accumulates in its INPUT buffer (taccl's reduction layout maps every shard address
  to the input; the owner's shard is copied to the output first). In-place; a runtime that needs
  the input preserved would accumulate in scratch instead.
- XML `coll="reduce"` added (`reduce_scatter` existed). `redop` stays "nop": the simulator always
  sums.
- `verify_ncclize`: `check_reduction` evaluates the XML symbolically (tokens per input slot,
  snapshot sends, `r` overwrites, `rrc` adds, threadblock order + depid + FIFO matching) and
  requires every owner's output to hold each GPU's contribution exactly once, and reports a
  deadlock; `check_write_races` requires any two writes of one buffer slot on a GPU to be ordered
  by threadblock order or depid chains.
- Verified: mini_1gpu_1nic flat ReduceScatter (8 rrc, 4 scratch receives + re) and Reduce(0); hierarchical
  ReduceScatter solves on mini_2gpu_2nic (MILP and LP levels) and hetero (MILP and LP) all pass
  every check. Test: `teccl/ncclize/tests/reduction_ncclize_test.py` (also mutates the XML to show
  each check fires). Existing XML is byte-identical apart from flow ids, which now start at 1.

### 8.2.2 Fan-in lowering: chained rrc (2026-11-28)

A further partial of a shard arriving in the same step now has two lowerings
(`taccl_ncclize.ncclize(fanin_chain_min_cnt=...)`):
- **scratch** (8.2.1): plain `r` into a fresh scratch slot, then a local `re` into the accumulator,
  ordered after the previous reduction.
- **chain**: an `rrc` straight into the accumulator (src = dst), ordered after the previous
  reduction of that slot. No scratch, no `re`.

Measured on the 3-node V100 testbed (msccl executor a84c69f6, in place, best of 4), by the
experiments session on hand-edited variants of our XML. The separate `re` is the cost: dropping it
(wrong data) brings ReduceScatter down to AllGather's time at every size, so scratch + `re` is
10-17% slower than AllGather (+52 us at 1 MB, +1.8 ms at 64 MB). rrc vs r on the first partial
makes no difference. The chain is correct, and 2-9% faster than scratch + `re` from 256 KB up
(within 0.9% of AllGather at 64 MB). It is about 4 us slower at 16 KB, where the second reduction
waiting for the first dominates. 64 KB was not measured.

Hence the default policy (`teccl_ncclize.fanin_chain_min_cnt`, CLI `--fanin auto`): chain when the
receive is at least `FANIN_CHAIN_MIN_BYTES` = 256 KiB (`--fanin-chain-min-bytes`), where one XML
chunk is `9-Chunk_Size` GB. Below that it uses scratch + `re`. `--fanin chain|scratch` forces one
or the other; `ncclize()` called directly keeps scratch unless it is given a threshold.
`verify_ncclize.generate_xml` uses the CLI's default.

The concern that retired the first chained version stays true in the simulator: with 2-op
connection-FIFO credits a chain holds the second sender. It is just not what the hardware shows,
since the sender's bytes fill the connection buffer while the previous rrc runs. The simulator
charges no GPU-local work either, so it times all of these variants alike. A cost for `re` would be
the targeted model change there.

Verified: reduction_ncclize_test [5] (the chained form passes every check, and an rrc no longer
ordered after its predecessor is a write race). The SyCCL 16/32-GPU and ForestColl hierarchical
ReduceScatter schedules pass every check in all three policies. verify_ncclize's suite fails the
same 2 of 34 as before.

### 8.2.3 The order of a slot's reductions, and `--nvlink-order-window` (2026-12-27)

**Reductions run in planned landing order.** The reductions of one slot run one at a time, and any
order gives the same sum. The lowering loop met them by the step their send STARTS in. A network
partial that starts first and lands last then ran first, and the NVLink partials that had landed long
before waited for it, each holding a connection slot and its threadblock.
`taccl_ncclize._order_reductions_by_landing` re-chains them by planned landing:
- `build_algorithm` hands over the plan's times (`algo.step_starts`, `algo.flow_landings`). Without
  them the old order stays.
- Paced receives of one route sharing a window land one after another, so each is ranked at its own
  share of the window. Ranking them all at its end was slower than the old order.
- One order per GPU, a merge of the receiving threadblocks (whose own order is the sender's), because
  a receive can cover several slots.
- A relay's empty slot takes its first partial as a plain `r`, whichever that now is. If a multi-slot
  receive would be first in one slot and not in another, the slot keeps the first partial it had.
- Waits already implied by threadblock order or by another wait are dropped, which saves nops.

This applies to both fan-in lowerings. Schedules that do not reduce are unchanged, byte for byte.

**`--nvlink-order-window N`** (default 0, off) makes a GPU's NVLink send wait until the send N places
before it in the planned order is done, across threadblocks. It needs per-flow rates: a send without
one is an NVLink send. The gates have their own attributes, `nvdepid`/`nvdeps` (threadblock and step
of a send on the same GPU, numbered as `depid`/`deps`):
- Not `netdepid`: the executor's proxy enforces that one, and it never sees an NVLink send.
- Not `depid`: that is a data dependency, which every run obeys. These gates order bandwidth only, so
  a baseline must be able to run the same XML without them. They add no nop and mark no `hasdep`, so
  the XML without the two attributes is the ungated one, byte for byte.
- A runtime must support them; one that does not know them ignores them. The ns-3 simulator honors
  them with `--nvlinkDeps=1` (off by default, and always off over UET). The executor does not read
  them yet. It would treat them as a second `depid`, and must also publish the progress of the steps
  they name, which may carry no `hasdep`.

`_assert_gates_acyclic` now also follows connections between GPUs, including their two FIFO slots,
and runs whenever either feature is active.

**Simulated** (ns-3, 24 hetero W1 ReduceScatterV schedules, time over plan; `gpu` reduces at GPUs,
`innet` in switches):

| schedules | old order, mean / worst | landing order | landing order + window 8 |
|---|---|---|---|
| 12 `gpu` | +18.5% / +34.8% | +15.8% / +30.7% | +11.0% / +33.5% |
| 12 `innet` | +7.6% / +22.8% | +9.4% / +20.6% | +9.5% / +19.2% |

- Landing order alone is faster on 9 of 12 `gpu` schedules and slower on 6 of 12 `innet` ones, by up
  to 6 points: nothing holds the NVLink sends to the plan the order was derived from.
- Window 8 improves on landing order alone in 14 of 24, and is worse in 10 (case 2 a_n2t `gpu`:
  +18.8% to +33.5%). Windows 1 and 2 doubled the time on case 1 a_n1.
- These runs predate `nvdepid`, and in that simulator a send step still ended when it was posted. The
  window column was measured with the same gates carried on `netdepid`. Rerun on `nvdepid`, window 8 is
  +10.1% / +32.9% (`gpu`) and +7.8% / +18.5% (`innet`). Neither feature has been measured on hardware.

Verified: reduction_ncclize_test [7] and [8]. The 42 hierarchical reducing schedules with a topology
pass the structural, write-race and exactly-once checks in both fan-in lowerings and with window 8;
the 24 flat W1 ones pass in both lowerings, and the 256-GPU pod's passes in the default one. The 24
in the table also deliver correct data in the simulator, with and without the window.

### 8.2.4 `--fanin all-scratch`: no receive ever waits (2026-12-27)

Landing order (8.2.3) makes a chained `rrc` wait less often, but it still waits, holding its
connection and threadblock: on case 1 a_n1 `gpu`, 15233 of 19281 receives have a wait. The older
`--fanin scratch` does not remove this either. It only covers a further partial of the SAME step,
and its `re` sits in the receiving threadblock, where it holds up the receives behind it.

`all-scratch` (`taccl_ncclize._reduce_through_scratch`) rewrites the chained form:
- The first partial of a slot lands in place, since it has nothing to wait for. Every other one is a
  plain `r` into scratch of its own, with no dependency.
- Local threadblocks (`send="-1" recv="-1"`, channel 0) sum the copies. A run of slots that takes the
  same partials between two reads is one group of `re`, waiting for all of them. The whole wait sits
  on the first `re`, so the executor fuses the group into one step (up to 16 sources).
- Groups run in the planned landing order of their last partial, spread over 8 local threadblocks
  per GPU, more if one would exceed 192 steps. A send waits for the sum it reads.

It is opt-in, and the other policies' XML is unchanged. The network transfers are the same ones.

**Cost.** Scratch of 0.56-0.93 times a GPU's input buffer on the 24 W1 schedules, and every summed
byte is written and read once more. On the V100 testbed the older scratch + `re` cost ReduceScatter
10-17% (8.2.2); fusing should lower that, but it has not been measured.

**Simulated** (as in 8.2.3, time over plan, mean / worst; the simulator charges nothing for `re`):

| schedules | landing order | landing order + window 8 | all-scratch | all-scratch + window 8 |
|---|---|---|---|---|
| 12 `gpu` | +15.8% / +30.7% | +11.0% / +33.5% | +9.4% / +24.4% | +5.0% / +9.7% |
| 12 `innet` | +9.4% / +20.6% | +9.5% / +19.2% | +8.2% / +20.7% | +4.2% / +6.5% |

- All-scratch alone is not a safe win: it is slower than landing order on 8 of 24, by up to 6 points.
- With window 8 no schedule is more than 9.7% over plan. The window's worst case in
  8.2.3 (case 2 a_n2t `gpu`, +33.5%) is +7.5% here. A likely reason, not traced: with chains, a gated
  send can also be held by a reduction that waits.
- As in 8.2.3, the window was simulated on `netdepid`. The simulator now ends an NVLink send step when
  its bytes are on the link, which is what `nvdepid` waits for. Rerun that way, all-scratch + window 8
  is +4.6% / +10.0% (`gpu`) and +4.8% / +8.9% (`innet`); the runs without a window did not move.
- The window helps on average, not everywhere: 7 of those 24 are slower with it, by up to 1.8%. At
  1/64 of the size it is much worse, a median 2.25 times the time without it.
- In the executor no send step waits for a completion: it returns after its own stores, a
  `fence.acq_rel.sys` and the tail store. For a network peer those stores fill a LOCAL buffer, so the
  step ends before the NIC has sent anything. For an NVLink peer they go into the peer's memory over
  the link, so the step should take about as long as the transfer. The fence orders the data before
  the step's flag; that it also holds the thread until the last bytes have arrived is likely but not
  documented, and neither has been measured. Between Ampere GPUs the receiver pulls by default
  (`NCCL_P2P_READ_ENABLE`), and gating the send does not order the link.

**Which window.** All-scratch, time over plan, on 10 of the 24 schedules (case 1 a_n1, b_n2, c_n2t and
case 2 a_n1, a_n2t, each `gpu` and `innet`), run on `nvdepid`:

| window | none | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| mean | +10.3% | +8.9% | +6.9% | +4.8% | +5.0% | +7.4% | +9.3% |
| worst | +24.4% | +24.1% | +27.3% | +9.0% | +8.9% | +14.0% | +19.6% |
| 1/64 of the size, median time relative to none | 1.00 | 3.19 | 3.18 | 2.64 | 2.10 | 1.46 | 1.20 |

- 4 and 8 are equally good. The best value differs by schedule, from none to 8; the best of
  none/1/2/4/8 for each one averages +3.7%.
- Gating by planned time, as `netdepid` does (wait for the latest NVLink send planned to land by this
  one's start), gives exactly the window 1 XML on all 10. In the three plans inspected, a GPU never has
  two NVLink sends at once.

**Checks.** `check_write_races` now also requires every read of a slot (`s`, `rrc`, `re`) to be
ordered against every write of it: a sum that did not wait for its partial went unnoticed before.
Verified: reduction_ncclize_test [9]; 66 reducing schedules pass every check, as do the 24 hierarchical
W1 ones with window 8; those 24 deliver correct data in the simulator with and without the window.

### 8.3 In-switch reduction lowering (multi-leg records)

Designed now; implemented when a runtime or simulator exists.
- Each contributor has one send op addressed to the receiver.
- The receiver has one threadblock with `recv="c1,c2,…"` and one `rrc` of the merged stream: the
  mirror of multicast's `send="r1,r2"`.
- There is one `mscclflowid` per reduce tree, using the route-key bijection of
  multicast_output_design §4.6 with the tree reversed.
- Switch JSON format 2 gets one entry per merging switch:
  `{"reduce": {"in_ports": [...], "out_port": p, "expected": n}}`.
- Like multicast, it fails loudly on a stock runtime, by design.
- Merges at non-reducing switches are refused. Merges over port-split links were too, until
  2026-12-18: the in-tree now gets one cable per link (port_split.TreeFlow, as a multicast's
  out-tree), and each reducing switch's `in_ports` name the cables its streams arrive on.

### 8.3.1 Implemented (2026-11-29)

- **Route.** `routes.ReduceTree`: the legs ((contributor dense rank, raw switch path), ...),
  sorted, at least two. It checks that every leg crosses a switch, that all legs reach the
  receiver through one last switch, and that the union is an in-tree (a switch the legs share has
  one next hop). (receiver, ReduceTree) is the route's identity, as (sender, Tree) is a
  multicast's. `first_hop` takes the sender (the legs leave on different switches), `last_hop`
  is the shared last switch, and `route_links` of a leg is the leg's own path.
- **Parse.** `parse_reduces` gives every leg of a multi-leg record the record's `ReduceTree` as
  its path key; a record whose legs are in different epochs is refused (the legs of a merge
  stream together). Pacing: each leg is its own entry in the SEND pool and one arrival at the
  receiver. `merge=False` (`build_algorithm(multicast=False)`, CLI `--no-multicast`) gives each
  leg its unicast key instead: the receiver takes every partial through the same-step fan-in of
  8.2.1 / 8.2.2, which any runtime executes, at the cost of carrying the partials separately
  after the merge point.
- **Ops.** One send op per contributor (each reads its own partial) and ONE recv op at the
  receiver whose `peer` is the contributor tuple. The recv goes through the same-step fan-in as a
  single reception: the first of a step is an `rrc` into the accumulator, a further one chains or
  goes through scratch + `re`, in which case every contributor's send names the scratch slot.
  The send ops, the recv and any `re` form one op set, so one channel; the allocator treats the
  route's edges as every (contributor, receiver), as it does a multicast's (sender, receiver_i).
- **XML.** The receiver's threadblock is `recv="c1,c2,..."` (sorted), with one `rrc` per merged
  stream; each contributor's threadblock is an ordinary `send=<receiver>` on the same channel. All
  carry the tree's one `mscclflowid`. `_assert_merge_pairing` checks that every contributor's send
  threadblock matches the merged recv threadblock op for op. The pacing-gate index files the merged
  recv under every leg's mirror key.
- **Switch JSON (format 2).** The `flows` entry is `{"dst_gpu", "legs": [{"src_gpu",
  "switches"}]}`. Every programmed switch on the tree forwards the stream to its one next hop
  (`ports: [p]`, as a unicast), and a switch where n ≥ 2 of the tree's streams meet adds
  `"reduce": {"expected": n, "from": [predecessors], "in_ports": [their ports]}`.
  - `in_ports` is the raw wire each stream arrives on, so it is load-bearing like `ports`. It is
    omitted with `ports` when no topology is given.
  - `from` names the previous programmed switch or the contributor GPU, chained past
    self-routing switches as for sends; it is debug.
  - The out port lives in `ports`, not inside `reduce`, unlike the sketch above: one rule for
    every entry.
  - A merge at a switch that takes no program is refused.
  - `check_switch_routes` walks every leg through the table to the receiver, and requires a
    `reduce` block exactly where the legs meet, with `expected` and `in_ports` equal to the
    number of predecessors.
- **Not checked by ncclize.** That a merging switch is in the solve's reducing set: the `.topo`
  file does not declare reducing switches (`TopologyParams.reducing_switch_indices` does), and
  the solver already copies in the dual only there.
- **verify_ncclize.**
  - `check_connection_fifo` counts a merged recv on the connection from each listed contributor.
  - `check_reduction` pops the next payload from every listed contributor's FIFO and sums them,
    which is what the switches compute; the exactly-once check then covers merges with no new
    rule.
- **Verified.**
  - `reduction_ncclize_test` [4], mini_1gpu_1nic with every leaf and spine reducing: 4 merged
    `rrc`s and 4 switch `reduce` entries. A contributor dropped from a recv list is caught by the
    FIFO and count checks, and `--no-multicast` lowers the same schedule with the partials summed
    at the GPU.
  - A hierarchical mini_2gpu_2nic ReduceScatter with reducing network switches passes every check
    under the scratch and the chained fan-in, and under `--no-multicast`. Its merges have up to 3
    legs and merge at two levels (two GPUs at a leaf, then that stream and a third GPU at the
    receiver's leaf); 14 switch `reduce` entries.
  - Schedules without merges give byte-identical XML and switch JSON: the SyCCL 32-GPU
    ReduceScatter and multicast AllGather outputs. The multicast, pacing-gate and port-split tests
    pass, and verify_ncclize's suite fails the same 2 of 34 as before.
- **Next.** A consumer: the ns-3 simulator's switch would sum `expected` streams of one flow id
  per packet slot and forward one, and its XML reader must accept the `recv` list.

### 8.4 Verification layers

1. `check_forest` runs before every mirror (§4.5).
2. `check_reduce_schedule` runs on `"11-Reduces"`. It checks (R1)–(R5) in the forward frame,
   independently of the dual. The §4.6 prototype grows into it.
3. `verify_ncclize` gains a count-based propagation for `rrc`: a multiset of contributions per
   (rank, address), which must equal each owner's contributor set, each exactly once.

## 9. Code change plan

**Principle.** The solver (`MILPFormulation` after §9.4), the forest extraction, `sends.py`, the
hierarchy and the stitch stay collective-agnostic multicast machinery. Everything specific to
reduction is one of:
- (a) the `Demand` helpers (§3.1);
- (b) two capability/resource hooks in the MILP;
- (c) one Gurobi-free module that turns a dual schedule dict into a reduction schedule dict, used
  identically by the flat and hierarchical drivers;
- (d) a driver dispatch;
- (e) ncclize.

### 9.1 Where the reversal is decided: the driver, from the demand

The formulation never decides whether to reverse, and it never sees a combining demand. The decision
is made once, in `scheduler.TECCLSolver`, from the requested **demand** rather than the collective's
name:

```
TECCLSolver.__init__   (scheduler.py:58-69)
  topology = get_topology(...)
  demand   = resolve_demand(user_input, topology)       # the requested Demand
  if has_reduction(demand):
      self.reduction = ReductionContext(demand, topology, user_input)   # originals, for the checker
      topology = transposed(topology)                   # a shallow copy, capacity/alpha transposed
      user_input.instance.reduction_dual = True         # the frame; every level inherits it
  self.user_input, self.topology_obj = user_input, topology
  self.solver = get_solver(...)                         # a MILPFormulation; resolve_demand now
                                                        # hands it dual(demand), the same tensor
solve()  /  solve_hierarchy()                           # unchanged: feasible search, epoch search,
  ...                                                   # the hierarchy recursion
  info = <the dual schedule dict>
  if self.reduction:                                    # just before each write (:384, :433)
      info = reduction.reduction_info(info, self.reduction)
          # check_forest -> mirror with F -> left_shift -> check_reduce_schedule -> "11-Reduces"
  write(info)
```

- **The requested name is kept.** `instance.collective` stays REDUCE_SCATTER / REDUCE throughout, so
  logs and labels say what was asked. Nothing between the two hooks branches on it, because every
  semantic check reads the demand (§9.3).
- **No dual-collective table in code.** The dual is a frame on the same tensor (§3.1); the table in
  §3 is documentation only.
- **The hierarchy needs no change for the dual.** `solve_hierarchical` builds the fine tensor with
  `build_demand(collective)`, and the ReduceScatter tensor is numerically the AllGather tensor. It
  could equally be passed in through the existing `fine_demand` argument.

Inside the formulation, `reduction_dual` is the only reduction-specific input. It changes exactly
three things, each gated so that a run with the flag off keeps its model fingerprint:

| Where | What changes under `reduction_dual` | Why it is enough |
|---|---|---|
| `__init__` (:37-39) | `copy_switches &= reducing_switch_indices` | every copy decision already reads `copies_at()` (the switch rule, `class_copies`, the MTZ gate, the trace join), so one line keeps all four consistent |
| new `switch_reduction_constraints()`, called from `encode_problem` beside `switch_acyclicity_constraints` | §5.2–5.4 rows, only when `has_multicast(self.demand_spec)` holds at this level and a reducing switch has a finite budget | a separate method; no existing row is touched. A unicast-only coarse level (§3.2) gets none |
| `hierarchical_objective_tiers` (:924-993) | host_relay tier omitted (§11.10; since 2026-11-28 for every collective); the latency half of `latency_chain` flipped, only if `reduction_release_tier` is set; plus the cost-floor handling of §6.3 | §6.3 |

### 9.2 Files

| File | Change | Phase | ~lines |
|---|---|---|---|
| `solvers/allgather.py` → `solvers/milp_formulation.py` | the rename of §9.4, nothing else | R0 | rename + ~60 references |
| `solvers/demand.py` | `Demand`; `fan`, `has_multicast`, `has_reduction`, `dual`; `build_demand_spec` (adds REDUCE_SCATTER and REDUCE); `resolve_demand`. `build_demand` keeps its signature | P1 | 80 |
| `teccl/retime.py` (DONE, d4275fd) | `left_shift`; for the dual: a `dependencies` hook (join over partials) and extra row families (§5.2) | P2 | +30 |
| `teccl/reduction.py` (NEW; imports `sends.py`, `demand.py` and `retime.py` only) | `ReductionContext`; `transposed(topology)`; `check_forest(sends, demand)`; calls `retime.left_shift` with the join dependencies; `serialize(info, F)` → `"11-Reduces"`; `reduction_info(dual_info, ctx)`, the single entry point; `check_reduce_schedule(info, topology)` | P1/P2 | 280 |
| `teccl/tests/reduction_test.py` (NEW, no Gurobi) | the helpers on every shape of §3.2 (fine RS, R, AG, Broadcast, AllToAll, Gather; a 2-participant RS; the MILP-preserving tensor of a 2-cell and of a heterogeneous mapping; an LP volume tensor); ρ involution and window mirroring; Theorem 2 on hand-built forests, plus a double delivery that `check_forest` rejects; committed fixtures mirrored and checked; left-shift monotone and feasible; the naive NDv2 mirror is caught; bridge symmetry | P1/P2 | 300 |
| `input_data.py` | `Collective += REDUCE_SCATTER, REDUCE`. `TopologyParams += reducing_switch_indices` (None ⇒ ∅), `reduce_state_gb`, `reduce_max_fanin`, `reduce_throughput`. `InstanceParams += reduce_skew` (ϑ, default 1.0), `reduction_release_tier` (default False), `reduction_dual` (set by the driver, like `level_depth`) | P2 | 35 |
| `topologies/topology.py` | `reducing_switch_indices` attribute and subset assert, beside :71-76 | P2 | 8 |
| `solvers/base_formulation.py` | demand through `resolve_demand` (`self.demand_spec`; `self.demand = spec.tensor`); root validation on `spec.root` (:29) | P2 | 15 |
| `solvers/milp_formulation.py` | the three hooks of §9.1; `"0-Root"` from `demand_spec.root` (:1434) | P2 | 60 |
| `solvers/lp_formulation.py` | `"0-Root"` from `demand_spec.root` (:1159) | P2 | 3 |
| `scheduler.py` | the decision point (§9.1); semantic checks moved onto the helpers (§9.3) | P2/P3 | 45 |
| `hierarchy/solve.py` | `gurobi_level_solver` tags the coarse demand (`volumes=True` for LP levels); `cell_switch_copy` requires the cell switch to be reducing under `reduction_dual` (:282-300); `_CellView` carries the reducing set (:647) | P3 | 20 |
| `hierarchy/abstract.py`, `hierarchy/subtopology.py` | carry `reducing_switch_indices` exactly as `programmable_switch_indices` (:252-264; :70, :137) | P3 | 10 |
| ncclize | `teccl_ncclize.parse_reduces`, `build_algorithm` dispatch, `_build_collective` mapping, XML `coll="reduce"`; subset collectives in `taccl_collectives`; reduce flag and same-step fan-in lowering in `taccl_ncclize`; count check in `verify_ncclize` | P4 | 250 |

**Unchanged:** `sends.py`; the forest extraction (`_dfs_trace_to_source` / `_commit` /
`_sends_of_forest`); `milp_routing`; `reconstruct`; `flat_schedule` (its record-level capacity
check and the shift hook are already in, d4275fd);
the crossbar and ring solvers.

**Neutrality.** Every new flag defaults off. R0 and each helper migration must leave the Gurobi model
fingerprint, the log names and the schedule output byte-identical on the existing sample inputs. The
only exceptions are the two behaviour changes listed in §9.3 and decided in §11. That is the same A/B
the pace-class and `switch_no_drop` work used.

### 9.3 Collective checks: what moves onto the helpers, what stays

**Moves:**

| Site | Today | After | Why |
|---|---|---|---|
| driver dispatch (new) | — | `has_reduction(resolve_demand(...))` | §9.1 |
| scheduler.py:167-170, MILP gate | ALLGATHER, ALLTOALL only | any demand that is not `volumes` | The MILP is demand-driven, and the Reduce dual is a Broadcast. |
| scheduler.py:189-193, LP copy check | `collective == ALLGATHER and switch_copy` | **Decided (§11.6b):** raise whenever an LP level has copying enabled (`resolve_switch_copy` at that depth), for any collective and demand; and, under `reduction_dual`, whenever an LP level's topology has a reducing switch (in the dual those are copy switches). Not a demand question any more, so it needs no helper. | The LP can neither copy nor reduce, and a setting the solve silently ignores is an error. **Behaviour change:** of the 38 LP sample inputs, 37 already set `switch_copy: false`; `ndv2_input.json` (AllToAll, LP by default) sets `switch_copy: true` explicitly, which the LP never honoured; it now says false. How an UNSET `switch_copy` resolves on the LP is §11.11. |
| scheduler.py:142, `_resolve_formulation` default | ALLGATHER → MILP, else LP | MILP iff `has_multicast(d) or has_reduction(d)` on the REQUESTED demand, else LP | The LP cannot copy; flat RS / Reduce are MILP-only (§1). `has_multicast(dual(d))` alone would be WRONG: a 2-participant RS has no fan-out, would default to the LP, and fail. **Behaviour change (decided, §11.6a):** BROADCAST now defaults to the MILP. `dgx1_broadcast.json` sets no formulation, so it gets pinned to LP to keep its output. |
| `InstanceParams.switch_copy` default | `(True, False)` | `None` = per formulation: `(True, False)` on the MILP, False on the LP; an explicit True on an LP level raises | §11.11 (a). Fingerprint-neutral: every MILP input sees the old default, and the LP never copied. |
| scheduler.py:167-170 (also) | — | a flat LP solve of a `has_reduction` demand raises `NotImplementedError` | §1: flat LP is out of scope. Hierarchical LP coarse levels are in scope (`volumes`). |
| base_formulation.py:29, root validation | GATHER, BROADCAST | `demand.root is not None` | REDUCE is rooted too. |
| allgather.py:1434 and lp_formulation.py:1159, `"0-Root"` | GATHER, BROADCAST | `demand.root` | same |

**Stays:**

| Site | Why it stays |
|---|---|
| scheduler.py:176/194/362, AllToAll `num_chunks` scaling; flat_schedule.py:290 and teccl_ncclize's `dst_major` | the chunk-axis ADDRESSING convention (AllToAll labels encode the destination), not a shape |
| demand.py's builder dispatch; teccl_ncclize's `_build_collective` and `rooted` | the edges: turning a request into a demand, and a schedule back into a taccl collective |

### 9.4 The MILP rename (R0)

**Status: COMMITTED 2026-11-26 as d087a58.** The diff is names, paths and comments only.

Verified against a baseline taken on 347aefb:
- **Tests:** all 21 `*_test.py` files pass, before and after.
- **Models:** 30 models were built without solving: the 10 flat MILP sample inputs with a fixed
  `num_epochs`, and the first MILP level of all 20 hierarchical MILP sample inputs. Their Gurobi
  fingerprints, row/column/nonzero counts, objective counts, `solver_name` and collective labels are
  identical before and after.
- **No old path left:** `teccl.solvers.allgather` no longer imports.
- **Stale line numbers:** the dated notes in `milp_nonuniform_links.md` and `milp_design.md` keep
  their old line numbers under the new file name. Those numbers were already out of date.

Done the same way as `alltoall.py` → `lp_formulation.py` (9d4a844):
- `git mv teccl/solvers/allgather.py teccl/solvers/milp_formulation.py`, and rename the class
  `AllGatherFormulation` → `MILPFormulation`.
- **Update every reference** (69 in 26 files on main, counted with `git grep`):
  - code: `scheduler.py`, `allgather_astar.py`, and `milp_pipeline_check.py`
    (`import teccl.solvers.allgather as code`);
  - tests: `milp_trace_test`, `switch_copy_programmable_test`, `examples/tests/objective_lexicographic_test`;
  - docstrings and comments: `input_data.py`, `lp_formulation.py`, `hierarchy/{milp_routing, abstract,
    solve}.py`, `ncclize/teccl_ncclize.py`, the examples;
  - design docs: `hierarchy/docs/{milp_design, switch_copy_design}.md`,
    `ncclize/docs/multicast_output_design.md`, `solvers/docs/milp_nonuniform_links.md`;
  - the free-text notes in eight sample inputs: seven `*alltoall_partial*` files, plus
    `rail_optimized_256gpu_dual_plane_hierarchical_allgather_milp_b4_nows_mergedlat.json`.
  - `hierarchy_leaf_broadcast_warmstart.py` is no longer a reference: main deleted it.
- **Delete** the `__init__` comment "The class keeps its AllGather name for the callers that import
  it".
- **Neutral by construction.** `solver_name` and the log file names come from the collective, not
  the class (`f"{collective}_MILP"`), so the rename does not change fingerprints, log names or
  output.
- **One commit, rename only**, so that any branch still carrying edits to `allgather.py` can merge
  across it through git's rename detection. milp-tier-speedups itself is already squashed into main.
- **No compatibility shim**, as for `alltoall.py` (decision 7).
- `allgather_astar.py` kept its name and only its import changed. It was later removed outright
  (§11.8).

## 10. Phases and acceptance

| Phase | Content | Accepted when |
|---|---|---|
| **P0** | this document | user review |
| **R0** MILP rename (DONE, d087a58) | §9.4 | The full local test suite is green, including `objective_lexicographic_test` (6/6 on main). A build-only run (no solve) gives the same model fingerprints on the sample inputs. `grep AllGatherFormulation` finds nothing. |
| **L0** Left shift, forward frame (DONE, d4275fd) | §6.2.1 | Neutral when off on 30 inputs; shifted schedules pass the ledger, causality and back_trace; nothing later; ncclize builds them. |
| **P1** Demand helpers + mirror core, no solver | `Demand` and its helpers; `reduction.py` core; tests | The helpers give the expected answer on every shape of §3.2. All committed AllGather `"10-Sends"` fixtures mirror to schedules that pass `check_reduce_schedule`. A regenerated hierarchical-LP AllGather schedule mirrors as well. A naive mirror on NDv2 is caught. A constructed double delivery is rejected by `check_forest`. |
| **P2** Flat RS / Reduce | dispatch via `has_reduction`; the §9.3 migrations; reducing switches; §5 rows; left-shift; release tier | Local `mini_1gpu_1nic` RS at a fixed `num_epochs` (fits the size-limited licence), and a local Broadcast on the MILP. Remote runs on Star, IncastSwitch, HeteroTapered and NDv2 (asymmetric) show RS makespan = dual AG makespan on Gᵀ, and the checker passes. With `reducing = ∅` every record has one leg. A constructed R_i = 1 limits merges to one per epoch. The hetero median idle head drops well below 59.5% of F. The migrations are fingerprint-neutral apart from the two decided changes of §9.3. |
| **P3** Hierarchical RS / Reduce | coarse demand tagging; reducing-set propagation; crossbar gating; the left shift on the stitched dual (its ledger already covers intra-cell records, §6.2.1) | mini_2gpu_2nic, hetero and rail hierarchical RS pass the checker, with makespan = AG makespan. A 2-cell RS whose coarse MILP level is unicast-only (no copies, no §5 rows) passes. A hetero RS with mixed columns passes. |
| **P4** ncclize, GPU-side reduction | parse, `rrc`, fan-in lowering, count check | The XML for P2/P3 schedules passes `verify_ncclize`, including the count check and the connection-FIFO check. A new check finds no same-step write race. |
| deferred | AllReduce (§7); a runtime / simulator for in-switch merges (ncclize side done, §8.3.1); Tofino pipelines; NVLS pull model; SHARP single tree | |

## 11. Open decisions

1. **Default reducing set** when it is unset: **DECIDED ∅** (GPU-only reduction, for now).
2. **Where reduction resources live:** **DECIDED `TopologyParams`.**
3. **Left-shift on by default** for reduction outputs: **DECIDED yes.** In the forward frame it
   stays opt-in (`InstanceParams.left_shift`, default off); a reduction output turns it on.
   Implementation: `left_shift: Optional[bool] = None`, where None means "on iff reduction".
4. **Release tier as the default** in reduction duals: **DECIDED no** (off). It changes the solve, and the
   left-shift already covers the runtime problem. Revisit after P2 measures the idle head left
   AFTER the left shift (hetero: 59.5% of F before it).
5. **Section names:** **DECIDED as proposed**: `"11-Reduces"`, `"0-Dual"`, `"6-Shard_Done"`.
6. **The two behaviour changes of §9.3.**
   - (a) BROADCAST would default to the MILP (`dgx1_broadcast.json` pinned to LP). Proposed:
     **DECIDED: accept.**
   - (b) **DECIDED:** the LP raises whenever copying or reducing at a switch is enabled at its
     level, for every collective (§9.3).
7. **Compatibility shim for `allgather.py`:** none (decided and done in d087a58, as for
   `alltoall.py`).
8. **A\*: DECIDED 2026-11-26, removed altogether** (not in use): `allgather_astar.py`,
   `ObjectiveType.ASTAR`, the scheduler branch, and the A\*-only hooks in `MILPFormulation`
   (`previous_round_buffers`, `astar_multiple_rounds`, the `astar` branch of
   `dfs_remove_unnecessary_flows`) plus `BaseFormulation.compute_floyd_warshall`. The MILP path
   always ran with those hooks off, so removing them is model-neutral.
9. **Helper names:** **DECIDED** `has_multicast` / `has_reduction`.
10. **host_relay in the dual** (raised 2026-11-26, §6.3): **DECIDED (trial): drop it** under
    `reduction_dual`: makespan > latency_chain / release_chain only; one condition in
    `hierarchical_objective_tiers`, AllGather and AllToAll untouched. Solve time with one tier
    fewer needs a remote measurement on the rail inputs (P2/P3).
    **Extended 2026-11-28: dropped from the MILP altogether.** Measured locally on 16 topologies
    (a local run, kept out of the repository): with the tier, makespan is equal or slightly
    better, but wherever the tier-off solve converged the last tier is worse by 2 to 96 units --
    it charges forwards by GPUs that want the chunk, which replace a send from the source one for
    one and are much of what a solve is for. Its original purpose, a cell forwarding in its
    arrival epoch with no time for the hop to another of its GPUs, is a constraint on the MILP
    (`forward_dwell_constraints`), and a flat GPU forwards from its buffer the epoch after a chunk
    lands. The LP keeps the tier: it has no forward dwell, and an AllToAll relay is pure transit.
11. **An UNSET `switch_copy` on the LP** (raised by §11.6b). The default `(True, False)` is on at
    depth 0, so under 6b every LP input that leaves it unset raises, today only `ndv2_input.json`.
    Options: (a) the user-facing rule is "unset means copy where the formulation can", i.e. the
    default becomes None and resolves to `(True, False)` on the MILP and False on the LP, while an
    explicit True on an LP level always raises (proposed); (b) raise on the default too.
    **DECIDED (a).** Correction 2026-11-27: `ndv2_input.json` sets `switch_copy: true` explicitly
    (it is not unset), so it raises under 6b either way; it now sets false, which changes nothing
    the LP did.

## 12. Implementation (2026-11-27)

### 12.1 What was built

| Piece | Where |
|---|---|
| `Demand`, `fan`, `has_multicast`, `has_reduction`, `dual`, `build_demand_spec`, `resolve_demand`; `Collective.REDUCE_SCATTER = 5`, `REDUCE = 6` | `solvers/demand.py`, `input_data.py` |
| `transposed`, `check_forest`, `flip`, `reduction_joins`, `shift_reduction`, `serialize`, `check_reduce_schedule`, `refine`, `dual_budget`, `reduction_info` | `teccl/reduction.py` (Gurobi-free) |
| `left_shift(..., joins=)`: a record waits for EVERY record it combines; the forward-frame path is unchanged | `retime.py` |
| dispatch on `has_reduction`; MILP iff `has_multicast or has_reduction`; LP + copy or reducing switch raises; flat LP reduction raises | `scheduler.py` |
| copy gate, `switch_reduction_constraints` (§5.2-5.4), host_relay dropped (all MILP solves since 2026-11-28); `reduction_release_tier` removed 2026-11-29 (§6.3) | `solvers/milp_formulation.py` |
| `reducing_switch_indices` + resources on `Topology`, carried by `abstract`, `induce`, `_CellView`; cell copy needs a reducing cell switch; coarse demand tagged `volumes` on LP levels | `topologies/topology.py`, `hierarchy/` |
| tests: helpers on every §3.2 shape, flip/windows, Theorem 2, joins, 7 committed fixtures (flat MILP at real capacity, hierarchical MILP and LP), NDv2 | `teccl/tests/reduction_test.py` |

**The reduction frame is flipped dual `Send`s, not a new type.** `flip` maps a dual record to the
same links with `t -> F - t` (start and landing trade places), so `link_windows`, the ledger and
`left_shift` apply unchanged; only the dependency rule differs (a join over every partial
addressed to a node). `serialize` writes the forward-frame `"11-Reduces"` from the (re-timed)
dual records; `check_reduce_schedule` re-checks (R1)-(R5) on those records against the forward
topology, including a symbolic evaluation of every owner's sum, without using the dual.

**F is the dual's last landing**, not `3-Epochs_Required`. The two differ by one on some
hierarchical schedules; with the last landing, the contributor that streams in the dual's last
epoch starts the reduction at 0. (The 2026-11-18 prototype's "100% of GPUs start after 0" on
mini hier came from that one epoch.)

**The ledger comes from the schedule itself**: capacity of the dual topology x chunk_size x
`"1-Epoch_Duration"` / `"9-Chunk_Size"`, which is the MILP's own row for a flat schedule and
`flat_schedule.link_budget` for a stitched one, so the flat and hierarchical drivers make the
same call.

**Neutrality.** Every one of the 85 sample inputs constructs the same solver (class, nodes,
chunks, epoch, epochs, copy switches, demand hash) as e71a018, and two written `.lp` files are
byte-identical. One input changed on purpose: `ndv2_input.json` set `switch_copy: true` on the LP
(now false, §11.11); `dgx1_broadcast.json` is pinned to the LP (§11.6a). The 22 existing test
files pass.

### 12.2 Measured

Mirroring committed AllGather schedules (no solve), all with 0 forest problems and 0 checker
violations, before and after the shift:

| Fixture | records | makespan before -> after shift | median idle head before -> after |
|---|---|---|---|
| hetero hier MILP holder | 176 | 363 -> 362 | 59.5% -> 0.0% |
| hetero hier MILP holder, 2 chunks | 352 | 726 -> 724 | 59.5% -> 0.0% |
| rail dual-plane hier b4 mergedlat (opt-in test) | 57,956 | 611 -> 605 | 1.1% -> 0.0% |

Solves (local): the reduction's makespan equals its dual's in every case.

| Topology | Collective | reduction | dual on G^T | notes |
|---|---|---|---|---|
| mini_1gpu_1nic, flat | RS, reducing at GPUs | 3 | AG no copy: 3 | 12 records, GPU aggregation trees |
| mini_1gpu_1nic, flat | RS, leaves+spines reduce | 3 | AG copy: 3 | 8 records, 4 merge at a switch |
| mini_1gpu_1nic, flat | Reduce(0) | 3 | Broadcast no copy: 3 | |
| NDv2 1 chassis, 2 chunks | RS / Reduce | 2 / 2 | 2 / 2 | asymmetric (one-way links) |
| Star | RS / Reduce | 2 / 2 | 2 / 2 | |
| IncastSwitch | RS / Reduce | 4 / 1 | 4 / 1 | shift halves summed landing (71 -> 35) |
| mini_2gpu_2nic hier LP | RS | 290 | AG: 290 | coarse level tagged `volumes` |
| hetero hier LP | RS | 364 | AG: 367 | shift gains 3 fine epochs |
| hetero hier MILP holder | RS | 363 | | |
| mini_2gpu_2nic hier MILP holder | RS | FAILS | | §12.3 (2) |

State row: on the in-network mini RS, the unbounded solve peaks at 1.0 chunk of merge state per
(switch, epoch); with `reduce_state_gb` = 0.5 chunk the peak is 0.5, merges drop 4 -> 2, and the
makespan rises 3 -> 4 (see §12.3 (1) for why it should not rise above the GPU-only 3).

### 12.3 Gaps found

1. **Pass-through at a bounded reducing switch — FIXED 2026-11-28.** A link into a copying switch
   carried one stream per class (`class_copies`): for AllGather a second same-class copy is
   dominated by one copy plus a switch copy, but at a reducing switch a copy is a merge, which
   costs resources, so the bound cut off the optimum (mini: fan-in 1 or half a chunk of state gave
   4 epochs against the GPU-only 3). Now every reducing switch w (= copying switch under
   `reduction_dual`) splits each adjacent class-b pace variable into `role_pass` (up to
   max_copies) + `role_copy` (at most 1), one pair per switch end (`_add_role_vars`); its rule
   conserves pass-through and copies the copied stream (`_reducing_switch_constr`), fan-in
   `F * copy_in >= sum(copy_out)` applies to the copied part, and the state indicator counts
   copied streams only. Links into a reducing switch carry max_copies. The forest extraction
   keeps a stream's role across w (a pass-through input feeds one output, the copied input is
   joined), so pass-through partials become separate records, never a merge. The checker now
   verifies fan-in and state from the forward records. mini: GPU-only 3, unbounded 3 (4 merges),
   fan-in 1 3 (0 merges, all four shards pass through), fan-in 2 3, state 0.5 3 (2 merges, 2
   pass-through); `teccl/solvers/tests/reducing_switch_test.py`. Neutral: the 85 inputs of e71a018
   construct identically and two `.lp` files are byte-identical.
2. **Hierarchical MILP lowering cannot land a relay without copy.** mini_2gpu_2nic hier MILP RS
   fails in `reconstruct._assert_rate_within_capacity` (fine downlink at 25 against 12.5). Not a
   reduction bug: an ordinary AllGather with `switch_copy` false and the host_relay tier removed
   fails identically, while either change alone lowers fine. Without host_relay the coarse MILP
   relays through a cell (cell 0 receives (1,0), which it wants, and (2,0), which it forwards, in
   one coarse epoch), and the lowering lands both on one fine GPU. The host_relay tier hides this
   for AllGather; dropping it in the dual (§11.10) exposes it. Options: make the MILP lowering's
   ingress landing capacity-aware for relays (the LP path already is), or keep host_relay on MILP
   coarse levels of a reduction until it is. **Fixed 2026-11-28** in the lowering (4c61474,
   0f68d0a): landings placed in three phases over all columns -- transits forwarded in their
   arrival epoch, then later-forwarded transits, then ordinary landings.

### 12.4 Reusing a saved dual instead of solving (2026-12-20)

`InstanceParams.dual_schedule_file` names a finished schedule of the dual collective (ReduceScatter:
an AllGather; Reduce(r): a Broadcast(r)). Nothing is solved: `reduction.load_dual` checks the file,
`reduction_info` mirrors, shifts and checks it as after a solve, and `TECCLSolver.reuse_dual` writes
it. Flat and hierarchical files take the same path, since both hold `"10-Sends"` on the fine
topology.

**The gate is on the schedule, not on the settings it was solved with.** An AllGather may copy at a
switch, and the mirror of that copy is a merge. So the file is accepted iff every switch where one of
its sends branches is in `reducing_switch_indices`. A copy-on AllGather that never copied (SyCCL-16)
passes; comparing `switch_copy` with the reducing set would have refused it.

**Optimality.** With the same chunks, epochs and horizon, the AllGather model is a relaxation of the
reduction's dual on a symmetric topology: it may copy at more switches and has no reduction
resources. So if the AllGather's makespan is optimal and its mirror is accepted, the reduction's
makespan is optimal. For a hierarchical schedule this holds at the coarse level only. The traffic
tiers below makespan may differ from a separate solve's.

Refused with a `ReductionError`, never solved instead:

| What | Why |
|---|---|
| another collective or root; no `"10-Sends"` (flat LP, older files) | nothing to mirror |
| a topology that differs by direction (§4.7) | the mirror loads (j, i) where the dual budgeted (i, j) |
| a copy at a switch that does not reduce | the message names the switches |
| switch merges with `reduce_throughput` set | only the MILP has that row (§5.4); the checker does not |
| a `Topology_Fingerprint` that is not this topology's | the checker sees capacity, not propagation delay |
| a chunk size that is no refinement of the input's | the labels c * Q + j would not line up |

Every schedule file now carries `Topology_Fingerprint` (bandwidths, delays, switches, passive nodes;
not the chunk size). A file written before it is accepted with a warning. The output records
`Dual_Schedule_File` and `Dual_Solver_Time` beside its own `Solver_Time`, so timing tables can report
the mirroring and the reused solve separately.

Without in-network reduction, one copy-free AllGather solve therefore gives both collectives.
Tests: `teccl/tests/dual_reuse_test.py`. Sample:
`pod_tapered_256gpu_hierarchical_reduce_scatter_milp_b4_from_allgather.json`.

## 13. References

- SCCL (PPoPP'21): https://arxiv.org/abs/2008.08708. Reduce and ReduceScatter by inverting
  Broadcast and AllGather; AllReduce = RS then AG.
- TACCL (NSDI'23): https://arxiv.org/abs/2111.04867. "Simply inverting the sends does not work";
  AllReduce by concatenation.
- TACOS: https://arxiv.org/abs/2304.05301. Time-expanded network; reversal and chaining.
- ForestColl (NSDI'26): https://arxiv.org/abs/2402.06787. In-trees as reversed out-trees; "simply
  combining reduce-scatter and allgather trees does not guarantee allreduce optimality"; AllReduce LP
  in its appendix G.
- Zhao & Krishnamurthy, Bandwidth Optimal Pipeline Schedule: https://arxiv.org/abs/2305.18461. RS
  = AG on the transpose graph, reversed; Theorem 19; "Allreduce optimality remains largely unsolved".
- Karp, Sahay, Santos, Schauser, Optimal Broadcast and Summation in the LogP Model (SPAA'93):
  summation is the time reversal of broadcast.
- Rai & Dey, On Network Coding for Sum-Networks (IEEE Trans. IT 2012):
  https://arxiv.org/abs/0906.0695. A sum-network is equivalent to its reverse multicast network
  under linear coding.
- Sanders, Speck, Träff, Two-tree algorithms (Parallel Computing 2009); Blink (MLSys'20):
  https://arxiv.org/abs/1910.04940. Pipelined reduce and broadcast on full-duplex trees.
- SwitchML (NSDI'21): https://arxiv.org/abs/1903.06701. Slot pool, self-clocking, 64/256 elements
  per packet, 16×100G of worker ports at full rate; SwitchML issue #33 (registers local to a
  pipeline).
- FPISA (NSDI'22): https://arxiv.org/abs/2112.06095.
- NVIDIA SHARP 3.14 docs (streaming aggregation tree limits); PTX ISA 8.2 (`multimem.ld_reduce
  .acc::f32`); MSCCL++: https://arxiv.org/abs/2504.09014.
