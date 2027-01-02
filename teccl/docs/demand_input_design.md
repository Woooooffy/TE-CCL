# Variable-size collectives, one recursive solve call, and active/passive GPU input

Status: DESIGN 2026-12-23 (rev 2), against main 6d883db. P0 and P1 BUILT 2026-12-23 on branch
`demand-identity` (uncommitted); see §16 for what was built and how it deviates from the plan below.
Rev 3 (2026-12-24) adds §17, union demand: several collectives in one solve (phase P8).
Rev 4 (2026-12-26, branch `demand-records`) replaces the demand INPUT: one generic demand file
instead of a `demand` block per collective, and no v-collective enum values. §4 and §6 are rewritten
and current; §23 says what changed. The "as built" sections (§16, §18-§22) are the record of their
phase and still use the old names.

Rev 2 records three decisions (§12):
* XML stays the output, for simulation.
* Typical **predicted** matrices are the first target, with a test suite of patterns (§11).
* Bundling keeps every gcd-multiple.

It also makes **chunk quantization and the hierarchy's coarse solve one recursive call into one
implementation** (§5). That refactor comes first, as a behaviour-preserving phase (P1, §13).

## 1. Goal and scope

The solvers already satisfy an arbitrary demand tensor `demand[s][t][c]` (teccl/solvers/demand.py).
That tensor only ever comes from a closed-form collective, though, and everything downstream decodes
chunk labels with formulas that assume each (source, destination) pair has the same chunk count.

Separately, the demand reaches the formulations by two different routes:
* **Flat solve:** `num_chunks` -> `build_demand_spec`.
* **Hierarchical level:** a side channel, `topology.demand_override` plus `num_chunks = 1`, set by
  `gurobi_level_solver`.

Those two routes choose their chunk unit with two different pieces of code. This design:

1. **One solve call.** It takes an identity-level demand and a chunk policy, quantizes, and then
   either runs a formulation or abstracts and calls itself. The user's solve and a hierarchy level's
   coarse solve become the same call (§5).
2. **One quantizer** that serves all three ways a unit is chosen today:
   * the user's bytes -> chunks;
   * the LP level's gcd;
   * the MILP level's bundle size b.
   It offers gcd, any gcd-multiple, or an explicit size, rounded `exact` or `ceil` (§5.3).
3. **AllToAllV, AllGatherV, ReduceScatterV** from a user matrix or vector, lowered to XML for
   simulation (§4, §6, §7).
4. **An active or passive GPU list**, whichever is shorter (§3). This change is independent and
   ships first.
5. **Union demand** (§17): several collectives, each on its own GPU subset, solved together as one
   demand tensor. All of them start at t = 0; release times are out of scope.

Later, on the same data structures (P7): MoE dispatch with per-node dedup, which is sparse multicast
(one identity, several but not all destinations), and MoE combine, which is sparse reduction.

### What does NOT change

* **LP and MILP formulations.** Both are demand-tensor driven already.
* **Default formulation choice.** `_resolve_formulation` reads it off the demand: multicast or
  reduction goes to the MILP, everything else to the LP.
* **Hierarchy machinery.** `coarsify_demand` and `classify_identities` (collective-agnostic), the
  crossbar and ring intra solvers, identity resolution, and the stitch are all unchanged.
* **Symmetry.** `symmetrize.preserves_demand` and the equivariance chunk bijection check the actual
  demand. They stay correct; skew just removes group elements (§10).
* **Objectives.** Per-chunk sums (MILP) and demand-weighted latency (LP) already weigh a pair by its
  volume.

## 2. What breaks today

| # | Assumption | Where |
|---|---|---|
| B1 | AllToAll's chunk index encodes the destination: `chunk = dst_slot + rep * P`, same `rep` count for every pair | `demand.all_to_all_demand`, `scheduler._scale_alltoall_num_chunks`, scheduler.py:409 |
| B2 | Label decoders invert B1 arithmetically | `teccl_ncclize.parse_flows` (:193-301), `parse_flows_lp` (:761-886), `parse_sends` (:1040-1090), `flat_schedule._chunk_label` (:245) |
| B3 | ncclize's collective is closed form, with one `chunk_up` factor | `teccl_ncclize._build_collective` (:1740), `taccl_collectives.py` |
| B4 | Payload per GPU is uniform | `5-Algo_Bandwidth` (lp_formulation.py:1303, milp_formulation.py:1952, flat_schedule.py:353), `ChunkScale.num_chunks` / `payload_per_gpu` |
| B5 | The feasible-search estimate scales with `num_chunks` | scheduler.py:262 |
| B6 | XML `coll` is matched by substring (`"Alltoall" in name` also matches `"Alltoallv"`) | taccl_ncclize.py:1581-1597 |
| B7 | The simulator derives bytes per chunk from the call's buffer size, and a v-collective has no single size | the XML consumer; fixed by `chunkbytes`, §7.3 |
| B8 | Two solve paths and three unit choosers: the root takes `chunk_size` as given; the LP level uses `level_chunk_units` (gcd, exact); the MILP level uses `coarsify_demand_preserving` (named policy or int b, exact). The level demand arrives through `topology.demand_override` | `hierarchy/solve.py` `_solve_recursive`, `gurobi_level_solver`; `abstract.set_level_chunk`, `rescale_level`; `milp_routing.coarsify_demand_preserving` |

## 3. Active or passive GPU input

### 3.1 Input

```python
# TopologyParams
passive_node_indices: tuple = ()     # existing
active_node_indices: tuple = None    # NEW: GPUs that take part; every other GPU is passive
```

* Give at most one of the two; both non-empty is an error. `None` means not given. Fewer than two
  active GPUs is an error.
* Ids are **topology node ids**: the same numbering as `passive_node_indices`, the `.topo` file and
  the GPU ids in the XML.
* **Compact ranges.** An entry may be an int or an inclusive `"lo-hi"` string, in both lists, for
  example `["0-7", "64-71", 200]`. They are expanded by one helper, `expand_index_list`; tuples of
  ints keep working.

### 3.2 Resolution: one place

In `Topology.__init__` (topology.py:68), right after `set_switch_indicies()`:

```python
gpus = [i for i in range(len(self.capacity)) if i not in self.switch_indices]
active_in = topo_input.active_node_indices
passive_in = expand_index_list(topo_input.passive_node_indices)
if active_in is not None:
    if passive_in:
        raise ValueError("give active_node_indices or passive_node_indices, not both")
    active = _validated(expand_index_list(active_in), gpus, "active_node_indices")
    if len(active) < 2:
        raise ValueError("active_node_indices needs at least two GPUs")
    self.passive_indices = sorted(set(gpus) - set(active))
else:
    self.passive_indices = _validated(passive_in, gpus, "passive_node_indices")
self.active_indices = [g for g in gpus if g not in set(self.passive_indices)]
```

`_validated` rejects non-integers, ids out of range, switch ids and duplicates (including overlapping
ranges), naming the offenders.

* **`DslTopology`** merges `.topo`-declared passives after `super().__init__` (dsl_topology.py:140).
  With an active list given, a GPU that is both listed active and declared `passive=1` is an error.
  Recompute `active_indices` after the merge.
* **Downstream reads only `passive_indices`**, as today: demand sources, root validation, the
  hierarchy's own `TopologyParams` (subtopology.py:125, abstract.py:274), and ncclize.

### 3.3 Rank order

Rank r is the r-th active GPU in ascending node id. That is ncclize's existing participant-slot
order and the order of matrix rows. Warn if `active_node_indices` is given out of order, since the
order is not used. A custom rank -> GPU permutation is O6.

### 3.4 Output

* The schedule JSON records `"0-Participants"`.
* An INFO line suggests the other list form when it would be at least 4x shorter.
* `examples/moe_subsets/gen_moe_subset_inputs.py` writes active lists and drops `passive_of`.

### 3.5 Tests (`teccl/topologies/tests/participation_test.py`)

1. An active list A and the passive complement of A give identical `passive_indices`, identical
   demand tensors, and an identical LP model (`NumVars`, `NumConstrs`), on rail256 and on a DSL
   topology.
2. Errors: both lists; a switch id; an out-of-range id; overlapping ranges; fewer than two active;
   active ∩ declared passive.
3. A root that is not active is rejected.
4. `["0-3", 8]` expands to `[0, 1, 2, 3, 8]`; `"3-1"` is an error.

## 4. Demand input

A demand is a declaration of how much data must go from where to where. The solver reads one generic
form of it and knows no application; anything that computes sizes from a scenario (MoE, FSDP, a
benchmark's pattern) is a generator outside the solver that writes that form.

### 4.1 Two ways to ask

| `InstanceParams` | for | size |
|---|---|---|
| `collective` (1-6) | the uniform collectives: AllGather, AllToAll, Gather, Broadcast, ReduceScatter, Reduce | `num_chunks` x `chunk_size` |
| `demand_file` | everything else, AllToAllV / AllGatherV / ReduceScatterV included | the bytes in the file |

Exactly one of the two; both or neither is an error. With a demand file `num_chunks` stays 1.

### 4.2 The demand file

```json
{ "name": "allgatherv",
  "op": "copy",
  "transfers": [
    {"src": 0, "dst": ["0-3"], "bytes": 1000},
    {"src": 2, "dst": ["0-3"], "bytes": 500} ] }
```

One transfer says: **`src` holds these bytes, and every GPU in `dst` needs all of them.** `dst` is a
set because (src, dst, bytes) triples alone cannot tell "the same block to three GPUs" from "three
different blocks", which is the whole difference between AllGather and AllToAll for a solver that
can copy.

* **`src`, `dst`**: node ids of the topology: an id, or a list of ids and `"lo-hi"` runs. A set that
  includes the transfer's own GPU also keeps the block there: a buffer slot, never network traffic.
* **`op`**: `copy` or `reduce`. A reduction's transfer is the mirror image: `src` is the set of
  contributors and `dst` the one owner that ends with their sum. One op per file, because a reduction
  is solved on the reversed topology.
* **`name`**: what the collective is called: the schedule's `0-Collective`, the XML's `coll`, file
  names. Any name works, with two rules. `alltoallv`, `allgatherv` and `reduce_scatterv` promise that
  collective's shape, which is checked. The uniform collectives' names are taken.
* **Participants** are the GPUs in some transfer. The rest only relay; `active_node_indices` is not
  needed, and if it is given, every GPU in the file must be on it.
* **Refused**: an unknown field, bytes that are not a positive integer, two transfers with the same
  (src, dst), a switch or a passive GPU.

`chunk` in `InstanceParams` says how bytes become chunks (§4.4). It is not in the file, because it is
a solver setting: one demand is solved at several chunk sizes.

**Replay.** For an AllToAllV-shaped demand the run also writes `<prefix>_a2av_matrix.txt`, to run the
same traffic in nccl-tests (`NCCL_TESTS_ALLTOALLV_MATRIX_FILE`).

### 4.3 Generators (`teccl/demand_gen`)

`python -m teccl.demand_gen <generator> ... -o teccl/demands/<name>.json`. The command is recorded in
the file as `generated_by`. The solver never imports the package. Everything is deterministic; the
random ones take a seed.

| generator | writes |
|---|---|
| `matrix`, `counts` | a byte matrix in nccl-tests' format, or one count per GPU, that you already have |
| `nccl-spread`, `rccl-rotated` | the two test suites' own AllToAllV patterns, below |
| `random` | random sizes (uniform or log-uniform), a random choice of pairs and of participants |
| `moe-sample` | one sampled batch of MoE dispatch or combine traffic, below |
| `moe-fit` | each GPU's expert preferences from a recorded routing trace: a file for `moe-sample --preferences`, not a demand (`teccl/docs/moe_workloads.md` §2.1) |
| `fsdp` | a layer sharded in proportion to a weight per GPU, as AllGatherV or ReduceScatterV |

**`nccl-spread`**, after upstream nccl-tests `src/alltoallv.cu`, computed in double precision and
then cast, as the C code does:

```
count      = size_bytes // elt_size
paramcount = (count // P) & ~(16 // elt_size - 1)
total      = paramcount * P * elt_size
d          = (j - i) mod P
B[i][j]    = int((1 - s) * total / P  +  s * d * total / (P*(P-1)/2))  &  ~15
```

**`rccl-rotated`**, after rccl-tests `src/alltoallv.cu`:

```
chunk   = count * 2 // P
C[r][i] = ((i + r) % P) * chunk + (count*P - chunk*(P-1)*P//2 if (i + r) % P == 0 else 0)
B[r][i] = C[r][i] * elt_size
```

Parity with a given `-b` is unverified until rccl-tests' `common.cu` is read (O7).

**`moe-sample`**: one batch of an MoE layer made the way a router makes it. Every token on GPU s picks
`k` different experts in proportion to their popularity, the experts sit evenly on the GPUs at random,
and `B[s][t]` is the picks by s's tokens of t's experts times `token-bytes`; `combine` is the
transpose. Inputs, decisions, the comparison with real routing and the experiments planned are in
`teccl/docs/moe_workloads.md`. It replaced `moe` (the expected matrix; `moe_expected` in the phases below)
on 2026-12-27, which is kept in `demand_gen/archive/`.

A token sent once per host although several of its experts live there is not included. A demand file
can say it (one transfer, several `dst`), but ncclize cannot lower it yet (§7.1).

### 4.4 The root quantization is a `ChunkPolicy`

Bytes become chunks through the same `quantize` the levels use (§5.3):

```json
"chunk": {"unit": {"bytes": 1048576}, "rounding": "ceil", "max_chunks": 65536}
```

* a **class** is one transfer, and its **size** is its bytes;
* `{"bytes": x}` is the explicit chunk size, `"holder"` the gcd of the transfers' bytes, and
  `{"gcd_multiple": k}` is k times that gcd;
* `rounding` is `exact` or `ceil`; `max_chunks` guards the total count;
* without `chunk`: chunks of the topology's `chunk_size`, rounded up.

The chunk size is applied to the topology with `Topology.set_chunk_bytes` (§5.4), not by rebuilding it.

## 5. One solve call, recursive

### 5.1 Today

| | flat (user) solve | hierarchical coarse level |
|---|---|---|
| entry | `TECCLSolver.__init__ -> get_solver(user_input, topology)` | `_solve_recursive -> solve_flat -> gurobi_level_solver -> solve_on_topology(ui, coarse)` |
| demand in | `build_demand_spec(collective, topology, num_chunks)` | `topology.demand_override = Demand(tensor, volumes=LP)`, plus `ui.instance.num_chunks = 1` |
| unit chosen by | user's `chunk_size`, `num_chunks` (a2a pre-scaled by P twice: flat in `get_solver`, hierarchical at scheduler.py:409) | LP: `level_chunk_units` (gcd, exact). MILP: `coarsify_demand_preserving(policy)` (exact) |
| topology rescaled by | nothing; built at `chunk_size` | `CoarseTopology.rescale_to_chunk(g)` via `set_level_chunk` / `rescale_level` (two entries, because the MILP builds its demand already in the bundle unit) |
| scale | `ChunkScale(chunk_size, W)` built in `solve_hierarchical` | `problem.scale.coarsen(g)` |

The two columns do the same thing: take identities, choose a unit, rescale, build a tensor, and
solve. They do it with different code, and the level path smuggles its demand in sideways.

### 5.2 Target: `solve_demand`

New module **`teccl/solve.py`** (core, not under `hierarchy/`, so an installed teccl has it):

```python
def solve_demand(topology: Topology, demand: IdentityDemand, ctx: SolveContext,
                 depth: int = 0) -> SolveResult:
    policy = ctx.chunk_policy(depth, ctx.formulation(depth, demand))
    q = quantize(demand, policy, ctx.formulation(depth, demand))   # §5.3: unit, classes -> units, padding
    topology.set_chunk_bytes(q.unit_bytes)                         # capacities + epoch durations, §5.4
    scale = q.scale                                                # ChunkScale of this call
    if topology.cells and ctx.hierarchical:
        return _solve_hierarchical(topology, q, ctx, depth)        # abstract -> solve_demand(coarse) -> lower -> cells
    formulation = build_formulation(topology, q, ctx, depth)       # LP or MILP from q.tensor(formulation)
    formulation.solve(...)                                         # today's TECCLSolver.solve body
    return SolveResult(formulation=formulation, quantized=q, scale=scale, topology=topology)
```

**The user's solve** is `solve_demand(fine_topology, root_demand, ctx)`, where `root_demand` comes
from the input (§4) or from a fixed collective's generator (§5.6).

**A coarse level** is `solve_demand(coarse_topology, coarse_demand, ctx, depth)`. `_solve_recursive`
calls it in place of `solve_flat`, with
`coarse_demand = demand.collapse(mapping) = classify_identities(...)` over the coarse nodes, keeping
labels and holders (today's `LevelDemand.relabel` / `holders`).

**What each piece becomes:**

| Today | Becomes |
|---|---|
| `gurobi_level_solver` | gone. Its jobs (scalar formulation per level, `level_depth`, output path only at the root) move into `SolveContext` |
| `demand_override`, `num_chunks = 1` | gone |
| `PreservingDemand` assert | gone |
| `set_level_chunk`, `rescale_level`, `level_chunk_units`, `rescale_demand` | replaced by `quantize` + `set_chunk_bytes` |
| `coarsify_demand_preserving` | keeps its grouping and is fed the bundle size by `quantize`; the MILP tensor is `q.tensor(MILP)` |
| crossbar memo, ring, degenerate rows | stay in `solve_level` / `_solve_base` as the base-case table. They receive `IntraCellDemand`s (bands and deadlines), not a tensor, so they are not this call. Only the levels that reach a formulation go through `solve_demand` |
| `TECCLSolver` | stays as the CLI-facing shell: reads input, enters the reduction dual once (it is a property of the whole solve; levels inherit `reduction_dual` as today), calls `solve_demand`, writes outputs. `solve_on_topology` becomes a thin wrapper over `solve_demand`, kept for drivers |

**`IdentityDemand`** extends today's `Demand` (tensor, combining, root):
* `unit_bytes`: the size of one identity;
* `layout`: present at the root of a v-collective (§6);
* `relabel` and `holders`: present below the root (from `LevelDemand`).

The tensor is always **per identity**. The LP's weighted single slot (`volumes=True`) becomes an
internal representation that `q.tensor(LP)` produces after quantization, never an input. So
`has_multicast` and `has_reduction` get a real answer at LP levels too.

### 5.3 `quantize`: one unit chooser for all three cases

```python
@dataclass(frozen=True)
class ChunkPolicy:
    unit: Union[str, int, dict]   # "fine" | "holder" | "cell" | int b | {"gcd_multiple": k, "key": "holder"|"cell"} | {"bytes": x}
    rounding: str = "exact"       # "exact" | "ceil"

def quantize(demand: IdentityDemand, policy: ChunkPolicy, formulation) -> Quantized
```

**Classes** come from `classify_identities`, keyed by what the formulation can tell apart:
* **MILP:** `(holder, destination set)`, or `(cell, destination set)` under the `"cell"` key. It
  can copy, so a destination set is one column.
* **LP:** `(holder, single destination)`, aggregated to `(cell, destination cell)`. It cannot copy,
  so each destination is its own commodity. This is what `coarsify_demand` already folds.
* **Root (bytes):** `(source GPU, destination set)`. At the root a holder is a GPU, so `"holder"`
  and `"cell"` coincide.

Class sizes are in **base quanta**: bytes at the root, the child's identities at a level.

**Unit** b, in base quanta:

| policy | b | exact rounding requires |
|---|---|---|
| `"fine"` | 1 (levels only; at the root a byte is not a useful chunk, so it is refused) | always holds |
| `"holder"` | gcd of `(holder, dests)` class sizes | always holds |
| `"cell"` | gcd of `(cell, dests)` class sizes | always holds |
| `{"gcd_multiple": k, "key": K}` | k x gcd(K classes) | b divides every K class (key `"holder"`, else falls back to cell classes, as today's int policy does) |
| int b | b | same as above (today's `milp_chunking` int, unchanged) |
| `{"bytes": x}` (root) | x bytes | x divides every class |

**Rounding:**
* **`exact`:** b must divide every class, as listed. Otherwise an error names the classes.
* **`ceil`:** any b. A class of n base quanta gets `ceil(n / b)` units, and the last unit is
  partially filled: **fill** = `n - (units - 1) * b`. The padding is recorded per class. This is
  what makes any gcd-multiple usable on uneven classes (decision O3).

**Defaults reproduce today exactly:**
* the root uses `{"bytes": chunk_size}` with `exact` for fixed collectives, and `ceil` for v-input;
* MILP levels use `milp_chunking` (default `"holder"`) with `exact`;
* LP levels use `"cell"` with `exact`, which is `level_chunk_units`' gcd.

**`Quantized`** holds:
* `unit_bytes`;
* per class: its identities in order, its units, and each unit's fill;
* the padding;
* `scale`: today's `ChunkScale` with `num_chunks` replaced by total requested and padded bytes
  (§8, B4);
* `tensor(formulation)`:
  * **MILP:** today's count tensor, built from the classes; columns per `(cell, dests)` group, as
    `coarsify_demand_preserving` does now.
  * **LP:** the weighted slot at a level (volume in units; a padded unit counts as 1). At the root,
    the per-identity tensor.

Exact and uniform cases then reduce to today's tensors, bit for bit (test T1).

**Input** (per level, as the other per-level lists):
* `InstanceParams.level_chunking`: a scalar or list of `ChunkPolicy` JSON. Unset means the defaults
  above.
* `milp_chunking` stays as an alias for MILP levels.
* The root's policy is `demand.chunk` (§4.4).

### 5.4 `Topology.set_chunk_bytes`

`CoarseTopology.rescale_to_chunk(g)` moves to the base `Topology` as
`set_chunk_bytes(x) = rescale capacities by chunk_size / x`, then recompute both epoch durations.
`rescale_to_chunk(g)` stays, as `set_chunk_bytes(chunk_size * g)`.

The root can then take a gcd unit on an already-built topology, without a rebuild. Capacities are
stored in chunks/s at `chunk_size`, so the factor may be non-integer at the root; `ChunkScale`
records the exact byte size.

### 5.5 Padding through the lowering

> Superseded 2027-01-01: every level is lowered by `teccl/hierarchy/lowering.py`, which takes the padding
> out of the volumes that finish last (`_remove_slack`) before it places anything.

**LP levels.** Step A, `reconstruct._solve_assignment`, already places each identity **exactly
once** (`A_eq`) into slots bounded **above** by capacity (`A_ub`). A padded unit is slack, and no
change is needed there. Step B and the stitch drop pieces with no identity. Test T9 checks that this
holds on a padded level.

**MILP levels.** `milp_routing._solve_cell_placement` fixes every column's size at b:
`sum_d y[d,c] = b`, `sum_g n[K,g] = b`, `sum_g f[K,T,g] = b`. Replace b with `fill[c]` from
`Quantized`.
* The integral assignment stays a transportation problem, with supply equal to the real identities.
* `coarsify_demand_preserving`'s `len(g.identities) // b` becomes `ceil` under `ceil`, and the
  divisibility error is raised only under `exact`.

**Coarse solve and lowering.** The coarse MILP and LP still reserve b per unit. That is
conservative: the schedule is feasible, just possibly late by the padding. The padding is reported
per level, so a costly padding choice is visible.

### 5.6 Fixed-size collectives through the same call

`build_demand_spec(ALLTOALL | ALLGATHER | ...)` becomes a generator of `IdentityDemand`.
* **ALLTOALL** is `ALLTOALLV` with a uniform matrix, `num_chunks` chunks per pair.
  `_scale_alltoall_num_chunks` and the hierarchical pre-scaling at scheduler.py:409 are deleted:
  `num_chunks` means chunks per pair everywhere, and the layout builds the axis.
* **ALLGATHER** is `ALLGATHERV` with uniform counts.
* **GATHER, BROADCAST, REDUCE** stay closed-form generators, but return `IdentityDemand`.

This is rev 1's optional P6, now required. One call path means one demand type, and the layout's
uniform addresses equal today's (§6.2), which is what makes the switch provable (T5, T6).

## 6. `DemandLayout`: shared by solver and ncclize

`teccl/solvers/demand_layout.py` depends on numpy and the node-id lists only, because ncclize imports
it. A layout is a set of blocks, the transfers of §4.2 counted in chunks:

```python
class Block:                        # `src` holds `chunks` chunks that every GPU in `dsts` ends with
    src: int; dsts: Tuple[int, ...]; chunks: int

class DemandLayout:                 # DemandLayout(blocks), kept in (dsts, src) order
    ranks, width, num_addresses
    block(s, label), address(s, label), destinations(s, label)
    refine_label(s, label, j, Q), refined(Q), tensor(num_nodes)
```

There is no `kind`: AllToAll is `(s, {t})` for every pair, AllGather `(s, everyone)`, Gather
`(s, {root})`, Broadcast `(root, everyone)`, and any other demand is its own blocks. A reduction is
stored as its multicast dual. `has_shape(pairs, shape)` answers "are these AllToAll's blocks?" for the
one place that must know, the lowering (§7.1).

### 6.1 Labels

A chunk label c of source s interleaves s's blocks: chunk 0 of every block in `dsts` order, then chunk
1 of every block that still has one. For uniform AllToAll that is `k * P + t`. Nothing reads a label
arithmetically; everything goes through `block`, `address` and `refine_label`.

### 6.2 Addresses

Addresses number the blocks' chunks consecutively, blocks in (dsts, src) order. That is the
concatenated receive buffers for AllToAll(V), and the gathered buffer for AllGather(V).

**Why this order.** ncclize assigns buffer slots by sorting addresses, so a sender's input buffer
comes out by destination and a receiver's output buffer by source, the `sdispls` / `rdispls` order,
and `chunk_up(F)`, which maps `a -> a*F + i`, preserves both.

**Regression anchors.** Uniform blocks of S chunks give exactly the indices of `alltoall(P).chunk_up(S)`
and `allgather(P).chunk_up(S)`.

### 6.3 Solve-side plumbing

* A solve of a demand file writes `"12-Demand"`: `collective`, `op`, `unit_bytes`, `rounding`,
  `refinement` (Q; 1 for a flat solve), `transfers` (the file's, each with its `chunks`), `report`, and
  a hierarchy's `levels`. ncclize rebuilds the layout from it (`section_layout`).
* **MILP dead slots** (padding past `send_chunks`, and the diagonal): give their flows `ub=0` in
  `initialize_variables`. Iterate only live slots if build time shows it matters.

## 7. Lowering to XML for simulation

Decision O1: the output stays MSCCL-style XML, consumed by the simulator.

### 7.1 Parsing

**What lowers today:** demands whose blocks have AllToAll's or AllGather's shape, under any name, and
the reduction of the latter. Any other demand solves, and ncclize refuses it with the reason; the work
is the buffer assignment for a block that some but not all GPUs want.

* **`detect_collective`** returns the v-names; a v-schedule must carry `12-Demand`.
* **The three decoders** gain a **layout** addressing mode:

```python
Q, F = demand["refinement"], demand["refinement"] * M          # M from _compute_subdivision
def chunk_id(origin_raw, label, piece=0):
    ci, j = divmod(label, Q)
    return layout.address(rank_of[origin_raw], ci) * F + j * M + piece
```

* Participants come from `layout.ranks`.
* The destination cross-check becomes `rank_of[dst_raw] in layout.destinations(...)`.

### 7.2 The collective

`taccl_collectives.from_layout(num_nodes, layout, rank_map)` calls `build_collective` with explicit
conditions per base chunk:
* precondition = the source rank;
* postcondition = the destination ranks, plus the source for its diagonal or in-place block;
* the number of base chunks is `sum(counts)`;
* then `.chunk_up(F)`.

`check_implements` validates the schedule against this before anything is written. Partial
participation needs nothing extra.

### 7.3 XML

* **`coll`** (B6): match the v-names first. Emit `coll="alltoallv"` with `inplace="0"`; AGV and
  RSV keep their base collective's convention.
* **Buffers:** `i_chunks`, `o_chunks` and copies per `<gpu>` now differ per rank. The format already
  allows this. `nchunksperloop = max(max(i, o))`.
* **`chunkbytes`** on `<algo>`: the bytes of one XML chunk, `unit_bytes / F`. **Simulator
  requirement:** take bytes per chunk from `chunkbytes` when present, instead of buffer size /
  `nchunksperloop`. Without the attribute it behaves as today, so fixed-size XMLs are unaffected.
* **Sidecar** `<xml>.layout.json`: ranks, per-rank `sendcounts / sdispls / recvcounts / rdispls` in
  chunks and bytes, plus padding. Used for replay and for inspection.
* **Padding is simulated as sent**, because ops move whole chunks. That is the honest cost; it is
  reported (§8).
* **Ops are unchanged:** pacing gates, rates, port split, multicast `10-Sends` and the switch JSON.

### 7.4 Verification

`verify_ncclize`'s executor gets a layout postcondition that does not trust ncclize's own
collective. For A2AV, output slot `(rdispl(t,s) + k) * F + i` at rank t must hold exactly
`{(s, 'i', (sdispl(s,t) + k) * F + i): 1}`. AGV gets the analogous check.

## 8. Reporting

**Bandwidth** for v-collectives uses nccl-tests' definition, so the two are comparable:

```
algbw = max_r max(send_bytes_r, recv_bytes_r) / T      (requested bytes, diagonal included)
busbw = algbw * (P - 1) / P
```

This replaces the per-GPU-payload formula (B4) in lp_formulation.py:1303, milp_formulation.py:1952
and flat_schedule.py:353.

**`ChunkScale`** carries `requested_bytes` and `padded_bytes` totals instead of `num_chunks` per
fine GPU. `assert_conserves` checks: requested bytes are equal at every level, and padded bytes are
at least requested.

**`12-Demand.report`:**
* padding bytes and fraction, per root and per level;
* `max_send_bytes` and `max_recv_bytes`, with the ranks that attain them;
* the identity count;
* the symmetry group order found;
* `lower_bound_s`: the per-GPU fluid bound
  `max_g max(out_bytes_g / out_cap_g, in_bytes_g / in_cap_g)`, diagonal excluded.
  `milp_pipeline_check.lower_bound` gives the tighter cut bound.

**Feasible search** (B5): replace `num_chunks * len(capacity) / 2` with
`max_r max(send_chunks_r, recv_chunks_r)` when a layout is present.

## 9. Reductions

`REDUCE_SCATTERV` enters the dual once, in `TECCLSolver`, exactly as REDUCE_SCATTER does: the AGV
tensor with `combining=True`, `DUAL_NAME["reduce_scatterv"] = "allgatherv"`. The levels inherit
`reduction_dual`.

ncclize needs a reduce-scatter builder from the layout, mirroring `reduce_scatter(N)` with
per-owner shard sizes. Check it against `reduction_ncclize_test.py` first.

## 10. Symmetry under skew

Nothing is built here; this is measured.
* **An arbitrary matrix has no symmetry,** so the pod256 speedups (makespan 704 s -> 1.8 s, LP
  99 s -> 36 s) do not carry over.
* **`nccl_spread` is circulant.** The whole-host rotation (shift by GPUs per host) survives on rail
  and pod; single-GPU shifts are not automorphisms.
* **`rccl_rotated`** keeps only shifts with `2k ≡ 0 (mod P)`.
* **`moe_expected` with contiguous placement and the `spread` hot order** has no symmetry in
  general. With uniform popularity it is the uniform matrix.
* **Reporting:** the group order is part of the report (§8).

## 11. Test-case suite (decision O4: predicted matrices first)

`teccl/examples/a2av_suite/gen_inputs.py` writes one input JSON per (topology, pattern) pair.

**Topologies:**
* `mini_2gpu_*` and `star` (flat smoke);
* HeteroTaperedCluster (4/4/6 GPUs, hierarchical);
* SyCCL A100 32-GPU;
* rail and pod subsets at 64 GPUs. 256 GPUs runs on the remote, not the laptop.

| # | pattern | source | what it stresses |
|---|---|---|---|
| 1 | uniform | `matrix` (all S) | must equal ALLTOALL (T4); the baseline |
| 2 | spread 0.5 and 1.0 | `nccl_spread` | distance skew; keeps the host-rotation symmetry |
| 3 | rotated | `rccl_rotated` | rank-pair skew, little symmetry |
| 4 | hot receiver (incast) | `matrix`: one column x8 | one GPU's ingress is the bound; does the solver use every path into it |
| 5 | hot sender | `matrix`: one row x8 | egress-bound |
| 6 | locality skew | block matrix: intra-host x4 / inter-host x4 | NVSwitch-bound vs network-bound |
| 7 | sparse permutation | each rank to one peer | point-to-point, maximal path choice |
| 8 | MoE, popularity 0 | `moe-sample` | sanity: close to #1 scaled |
| 9 | MoE, popularity 0.4 / 0.8 | `moe-sample` | realistic skew (`teccl/docs/moe_workloads.md` §4) |

**Per run, report:**
* makespan vs `lower_bound_s`;
* algbw / busbw;
* padding;
* solve time and model size;
* the symmetry group order;
* for hierarchical runs, the chosen unit per level.

**Policy sweep.** For patterns 2, 9 and 10, sweep the level chunk policy:
* `"holder"` / exact;
* `{"gcd_multiple": 2}` and `{"gcd_multiple": 4}` / ceil;
* `"fine"`.

This shows the bundling trade-off (model size vs padding vs makespan).

## 12. Decisions and open questions

Decided 2026-12-23:
* **O1.** XML for simulation. `chunkbytes` + per-rank buffers + sidecar (§7.3). The simulator must
  read `chunkbytes`.
* **O3.** Bundling keeps every gcd-multiple: an int b or `{"gcd_multiple": k}`, `exact` (b divides
  the classes, as today) or `ceil` (padded last unit). The same `ChunkPolicy` serves the root's
  bytes -> chunks (§5.3).
* **O4.** Predicted matrices first (`moe_expected`, §4.3) and the suite of §11. Per-iteration
  re-solving is out of scope for now.
* **Structure.** A coarse level is a recursive `solve_demand` call with an `IdentityDemand`, through
  the same quantizer and formulation path as the user's solve (§5).

Open:
* **O5. Dense tensor size.** `n x n x W` int32 is about 370 MB at n = 300, W = 1024. Sparse
  identities are the long-term fix, shared with lp_dense_flow_cube_oom.
* **O6. Rank order.** A custom rank -> GPU permutation for placement studies.
* **O7. Benchmark parity.** How rccl-tests derives `count` from `-b`; how nccl-tests rounds under
  `MATRIX_SCALE`.
* **O8. LP root as identity resolution.** The flat LP's per-chunk split (`account_for_consume`) and
  the hierarchy's step A do the same job (aggregate flow -> identities). Merging them would make the
  flat LP root accept the weighted slot too. Not needed for this design; worth doing once P1 has
  landed.
* **O9. Padding-aware coarse capacity.** Under `ceil`, a coarse level reserves a full unit for a
  partial one. Charging the true fill would need weighted MILP chunks. Only pursue it if the §11
  sweep shows padding costs makespan.
* **O10. Unicast inside a reducing union** (§17.3). Point-to-point traffic could ride in a
  reducing union as single-contributor shards. Unverified end to end; refused until it is.
* **O11. Per-component weights** (§17.6). Today every chunk weighs the same in the objective.
* **O12. Concurrent AllReduces** (§17.7). As two unions (reduce phase, then gather phase) with a
  barrier between them; concatenating the two schedules is driver work, not built here.

Decided 2026-12-24:
* **Union demand** (§17): non-reducing components may be mixed freely; reducing components may
  only be mixed with each other. A mix of the two is an error. No release times.

## 13. Phases

| Phase | Content | Done when |
|---|---|---|
| **P0** | §3 active/passive input | tests 3.5; 256-GPU subset inputs regenerated with active lists solve identically |
| **P1** (refactor, no behaviour change) | `solve_demand`, `IdentityDemand`, `ChunkPolicy` + `quantize` (exact only), `Topology.set_chunk_bytes`, `_solve_recursive` calls `solve_demand`; delete `gurobi_level_solver`, `demand_override`, `num_chunks = 1`, `set_level_chunk` / `rescale_level` / `level_chunk_units` | T1, T2: every example schedule (flat and hierarchical, LP and MILP, rail / hetero / pod / NestedCluster) produces an identical schedule JSON, or identical objective + XML where Gurobi order differs |
| **P2** | `DemandLayout`; ALLTOALL / ALLGATHER as uniform layouts (§5.6); delete `_scale_alltoall_num_chunks` and the dst-major branches | T4-T6: every ALLTOALL / ALLGATHER example's XML is byte-identical to before (they keep their own `coll`) |
| **P3** | v-input: enum, `DemandInput`, generators incl. `moe_expected`, root `ceil`, `12-Demand`, reporting, replay file, MILP dead-slot `ub=0` | T3, T7; flat LP and MILP solve suite patterns 1-10 on mini / star |
| **P4** | ncclize layout mode, `from_layout`, `coll` fix, `chunkbytes` + sidecar, verify postcondition (built 2026-12-25, §22; the simulator change is done outside this plan) | T5, T6, T8, T11 |
| **P5** | Levels: `ceil` + gcd-multiple (MILP per-column fill, LP slack check), `level_chunking` input (built 2026-12-25, §21; the §11 policy sweep is still to run) | T9, T10; §11 policy sweep on HeteroTaperedCluster |
| **P6** | ALLGATHERV, REDUCE_SCATTERV (built 2026-12-24, §20; lowered by P4, §22) | T11 |
| **P7** | `source: "identities"` (MoE dedup dispatch = sparse multicast, combine = sparse reduction), explicit buffer index maps in `taccl_ncclize` | a dedup-dispatch example lowers and verifies |
| **P8** | §17 union demand: `UNION` enum, component parsing, chunk-axis offsets, union layout, per-component report. Needs P2-P4 (P6 for reducing components); independent of P7 | T12-T16 |

P1 comes before any feature so that the v-collectives land on one path, and so that a behaviour
change in the refactor cannot hide behind a feature change.

## 14. Tests

* **T1. Quantizer equivalence.** For every exact policy, on rail, hetero and pod:
  * `quantize` gives today's `g` (LP levels: `level_chunk_units`; MILP levels:
    `coarsify_demand_preserving.b`);
  * the tensors are identical;
  * the rescaled capacities are identical.
* **T2. Refactor regression.** All example inputs before and after P1; see the P1 row.
* **T3. Generators.** `nccl_spread` (0, 0.5, 1), `rccl_rotated` and `moe_expected` (alpha 0
  equals uniform; a hand-computed 4-rank, 8-expert case) against hand-computed matrices.
* **T4. Uniform A2AV == ALLTOALL** at the solver: the same aggregated demand and the same LP
  objective.
* **T5. Lowering equivalence.** An existing ALLTOALL schedule, relabelled into layout form, gives
  byte-identical XML. The same for ALLGATHER.
* **T6. Address anchors** (§6.2).
* **T7. Root `ceil`.** Padding equals the hand count; no non-zero entry becomes 0;
  `max_identities` is honoured; `exact` names the offender.
* **T8. End to end, flat.** Suite patterns on mini / star / small DSL, LP and MILP:
  `check_implements`, the `verify_ncclize` FIFO and deadlock checks, the layout postcondition.
* **T9. Padded LP level.** A hetero A2AV with `{"gcd_multiple": 2}` / ceil: step A places every
  identity, empty pieces are dropped, and the stitch checks pass.
* **T10. Padded MILP level.** The same through `milp_routing`: the per-column fill is honoured, the
  placement MIP is feasible, and T8's checks pass.
* **T11. AGV / RSV.** Uneven shards on a 2-host topology; RSV is checked by the reduction verifier.
* **T12-T16. Union demand**, see §17.8.

## 15. Files

(As planned in rev 2. Since rev 4: `solvers/demand.py` parses demand files, `solvers/demand_report.py`
writes the report, `demand_gen/` generates files, `demands/` holds them, `solvers/demand_input.py` is
gone.)

New:
* `teccl/solve.py`: `solve_demand`, `SolveContext`, `SolveResult`
* `teccl/solvers/quantize.py`: `ChunkPolicy`, `quantize`, `Quantized`
* `teccl/solvers/demand_input.py`
* `teccl/solvers/demand_layout.py`
* `teccl/examples/a2av_suite/gen_inputs.py`
* Tests: `teccl/topologies/tests/participation_test.py`, `teccl/solvers/tests/quantize_test.py`,
  `teccl/solvers/tests/demand_layout_test.py`, `teccl/ncclize/tests/vcollective_test.py`

Changed:
* `input_data.py`: enum, `active_node_indices`, `InstanceParams.demand`, `level_chunking`
* `cli/solve.py`
* `topologies/topology.py`: §3.2, `set_chunk_bytes`
* `topologies/dsl_topology.py`
* `solvers/demand.py`: `IdentityDemand`, generators return it
* `solvers/base_formulation.py`: takes the demand as an argument instead of calling
  `resolve_demand`
* `scheduler.py`: `TECCLSolver` delegates to `solve_demand`; delete a2a scaling;
  `solve_on_topology` becomes a wrapper
* `hierarchy/solve.py`: `_solve_recursive` -> `solve_demand`; delete `gurobi_level_solver`
* `hierarchy/abstract.py`: delete `set_level_chunk` / `rescale_level` / `level_chunk_units` /
  `rescale_demand`; `CoarseTopology.rescale_to_chunk` moves to the base class
* `hierarchy/milp_routing.py`: unit from `quantize`, per-column fill
* `hierarchy/scale.py`: bytes totals
* `hierarchy/flat_schedule.py`: `12-Demand` with Q, bandwidth
* `solvers/lp_formulation.py`, `solvers/milp_formulation.py`: `12-Demand`, bandwidth, dead slots
* `ncclize/teccl_ncclize.py`, `ncclize/taccl_collectives.py`, `ncclize/taccl_ncclize.py`,
  `ncclize/verify_ncclize.py`: §7
* `reduction.py`: `DUAL_NAME`
* `examples/moe_subsets/gen_moe_subset_inputs.py`

P8 (§17): `solvers/demand_input.py` (component parsing), `solvers/demand_layout.py` (union layout),
`input_data.py` (`UNION`), the reports in `solvers/lp_formulation.py`, `solvers/milp_formulation.py`
and `hierarchy/flat_schedule.py`; test `teccl/solvers/union_demand_test.py`.

## References

* NVIDIA nccl-tests `src/alltoallv.cu` (spread pattern, matrix-file mode, max-rank bandwidth).
  https://github.com/NVIDIA/nccl-tests
* ROCm rccl-tests `src/alltoallv.cu` (rotated pattern, `ncclAllToAllv`).
  https://github.com/ROCm/rccl-tests
* MPI `MPI_Alltoallv` (`sendcounts / sdispls / recvcounts / rdispls`).

## 16. As built: P0 and P1 (2026-12-23)

**P0, participation input** (`TopologyParams.active_node_indices`):
* Resolved in `Topology._resolve_participation`, called where `passive_indices` used to be set.
  `active_indices` is now always set.
* `expand_index_list` handles `"lo-hi"` ranges; `validated_gpu_list` rejects switches, out-of-range
  ids and repeats. Both live in topologies/topology.py.
* **Stricter than before:** `passive_node_indices` is now validated the same way. A passive list
  naming an out-of-range id or a repeat used to be accepted silently.
* `DslTopology` refuses an active GPU that the file declares `passive=1`.
* `"0-Participants"` is written by the LP, the MILP and the stitch; reductions inherit it from
  their dual.
* Test: `teccl/topologies/tests/participation_test.py`.

**P1, one solve entry + one quantizer.** It differs from §5 in three deliberate ways, each smaller
than planned:
* **No new `teccl/solve.py`.** The shared formulation entry is the existing
  `scheduler.solve_on_topology(user_input, topology, demand, epoch_search_chunks)`.
  * The user's solve (`TECCLSolver.__init__`) and every level (`hierarchy.solve.gurobi_level_solver`)
    hand it an explicit `Demand`.
  * `TECCLSolver` keeps the demand (`self.demand`), and `get_solver` gives it to every formulation
    it builds, including those of the feasible and iterative epoch searches.
  * `BaseFormulation(user_input, topology, demand=None)` falls back to `resolve_demand` only when
    constructed on its own.
  * `topology.demand_override` is gone. So are `_scale_alltoall_num_chunks`, the hierarchical
    a2a pre-scaling, and the `num_chunks = 1` override.
  * AllToAll's per-pair scaling lives in one place: `demand.chunk_axis`, via `requested_demand`.
* **`quantize` lives in `teccl/solvers/quantize.py`.** It covers `ChunkPolicy` ("fine" | "holder" |
  "cell" | int; exact rounding only), `CollapsedDemand`, `Quantized` and `apply_unit`.
  * The user's solve calls it with `ChunkPolicy("fine")`, which is a no-op until P3.
  * `_solve_recursive` calls it with `level_chunk_policy(ctx, depth, milp)`, before
    `solve_flat`. That order is needed because a closed-form (crossbar) level needs the unit and
    no formulation.
  * `abstract.rescale_level` now delegates to `apply_unit`. `set_level_chunk`,
    `level_chunk_units`, `rescale_demand` and `coarsify_demand_preserving` stay as the building
    blocks `quantize` composes; tests and drivers still call them directly.
* **The level's feasible-time search keeps its old size.** It was 1 chunk per (source,
  destination), set before by mutating `num_chunks`. It is now passed explicitly as
  `epoch_search_chunks=1`. Deriving it from the demand (B5) would change a MILP level's search
  start, so that waits for P3.
* **`Topology.set_chunk_bytes` and moving `rescale_to_chunk` to the base class are deferred to
  P3**, the first phase where a fine topology changes unit.
* **Side effect:** the hierarchical root demand now uses `instance.root` (it used to default to
  0). Only a rooted collective solved hierarchically with root != 0 changes.
* Test: `teccl/solvers/tests/quantize_test.py`, which checks quantize against set_level_chunk,
  coarsify_demand_preserving and rescale_level on 4 topologies x 2 collectives.

## 17. Union demand: several collectives in one solve (P8)

### 17.1 Why it is only an input change

Both formulations satisfy `demand[s][t][c]` and never branch on the collective (§1). The formulation
is picked from the tensor (`has_multicast`, `has_reduction`), and equivariance keeps only group
elements that carry the demand (§10). So several collectives that run at the same time are one
tensor: the sum of their tensors, with **disjoint identities**. Nothing in the LP, the MILP, the
hierarchy or the symmetry code changes.

Every component is released at t = 0. Release times (layer-wise KV transfer, staggered gradient
buckets) change the formulation and are out of scope.

Motivating workloads (heterogeneous Case-1 study, 2026-12-24):
* KV-cache transfer from prefill GPUs to decode GPUs, concurrent with MoE dispatch between an
  attention pool and an expert pool (both non-reducing);
* AutoHet-style gradient sync: one ReduceScatter per layer group, each over a different GPU subset
  that shares hosts with the others (all reducing).

### 17.2 Input

**Rev 4 makes most of this section unnecessary.** A demand file already holds several collectives of
one op: write all their transfers in one file, under a name of its own. What is left of P8 is the
lowering (§7.1), a tag per transfer if the report or the simulator must split the buffers back into
calls, and two transfers with the same (src, dst) set, which a file refuses today. The `UNION` enum
value and `components` input below are superseded.

```json
"InstanceParams": {
  "collective": 10,
  "demand": {
    "source": "union",
    "chunk": {"unit": "holder", "rounding": "ceil"},
    "components": [
      { "name": "kv",   "collective": 7, "active_node_indices": ["0-31"],
        "source": "matrix_file", "matrix_file": "kv_prefill_to_decode.txt" },
      { "name": "fsdp", "collective": 8, "active_node_indices": ["0-15", "32-47"],
        "source": "counts", "counts": [ ... ] },
      { "name": "bcast", "collective": 4, "active_node_indices": ["16-23"], "root": 16,
        "size_bytes": 67108864 }
    ]
  }
}
```

```python
class Collective(Enum):
    ...
    UNION = 10           # demand.source == "union"; the components carry their own collectives
```

* **A component** is one collective: `collective` (any value except `UNION`), an optional `name`,
  an optional `active_node_indices`, and that collective's own fields:
  * v-collectives: their `source` and its fields (§4.2);
  * fixed-size collectives: `size_bytes`, meaning bytes per rank (AllGather contribution, AllToAll
    block per pair, Broadcast/Gather/Reduce buffer), plus `root` where the collective has one.
* **Component participants.** A component's `active_node_indices` (default: every active GPU of the
  topology) must be a subset of the topology's active GPUs (§3). Component rank r is the r-th GPU of
  that list in ascending node id (§3.3); the component's matrix or counts are indexed by component
  rank. A GPU active in the topology but in no component holds no data, which is harmless.
* **One root chunk policy** for the whole union, `demand.chunk` (§4.4); components may not set
  their own.
* **Errors:** an unknown key; a nested `union`; a component with no demand; a component GPU that is
  passive in the topology or a switch; a root outside its component; duplicate names; the mixes of
  §17.3. `max_identities` applies to the total.

### 17.3 What may be mixed

`Demand.combining` is one flag for the tensor, and a reducing demand is solved as its dual over the
whole schedule (§9). Hence:

| components | combining | solved as |
|---|---|---|
| non-reducing only (AG, AGV, A2A, A2AV, Broadcast, Gather) | False | as is. Multicast and unicast identities coexist: the copy rules never fire on an identity with one destination |
| reducing only (RS, RSV, Reduce) | True | the dual once: the union of the duals is the dual of the union |
| both | — | **error**. Reversing time turns each into the other, so they cannot share a frame. FSDP's AllGather overlapped with its ReduceScatter is out of scope |

O10: a point-to-point transfer a -> b could ride in a reducing union as a shard owned by b with a as
the only contributor (`tensor[b][a][c]`, b's own value zero). The lowering would emit a
receive-and-reduce where a receive suffices. Refused until verified.

### 17.4 Identities: per-source offsets on the chunk axis

For source GPU s, component k's identities occupy `[off_k(s), off_k(s) + W_k(s))` on the chunk
axis, with `off_0(s) = 0` and `off_{k+1}(s) = off_k(s) + W_k(s)`, in component order. `W_k(s)` is
s's send-chunk count in component k (§6). The tensor width is `W = max_s sum_k W_k(s)`; unused
slots are dead (`ub = 0`, §6.3).

This keeps §6.1's rule: **an identity is an offset in s's send buffer**, where s's send buffer is
the concatenation of its component send buffers in component order.

Quantization (§4.4): a root class is `(component, source GPU, destination set)`, so two components
never share a chunk even when their (source, destination set) pairs coincide, and each component's
fill and padding stay separable. The unit is still one gcd (or explicit size) over all classes.

### 17.5 Layout and lowering

`DemandLayout` gains `kind = "union"` with `components: Tuple[DemandLayout, ...]` and `names`.
* **Ranks** are the whole machine's GPUs (participation already works this way, §7.2); each
  component keeps its own rank map.
* **Addresses** concatenate the components' receive buffers per rank, in component order:
  `address(s, ci) = B_k(t) + address_k(s, ci - off_k(s))`, where `B_k(t)` is the receive-buffer
  length of t in components before k. Within a component §6.2 holds. Across components, both the
  send side (offsets) and the receive side (B_k) are in component order, so the two sort-order
  properties still hold; `__post_init__` asserts them.
* **XML:** `coll="union"`. `chunkbytes` is the common unit. The sidecar `<xml>.layout.json` lists
  the components with their names, collectives, ranks and per-rank counts and displacements, so the
  simulator or a replay can split the fused buffers back into calls.
* **`from_layout`** builds pre- and postconditions per base chunk from each component;
  `check_implements` and the verify postcondition (§7.4) run per component.
* A real runtime would issue the union as one fused call. That is fine for simulation, and is the
  honest statement of what the schedule assumes.

### 17.6 Objective and reporting

* **Objective:** unchanged. Makespan is the finish of the whole union, and the per-chunk sums weigh
  every chunk of every component equally. Per-component priorities would need weights (O11).
* **`12-Demand.report.components`**, per component: requested and padded bytes; **finish time** (last
  delivery, or last contribution for a reducing union, of its identities); its own fluid
  `lower_bound_s` (§8) computed alone; algbw / busbw by the component's own definition. Plus the
  union's `lower_bound_s` computed on the summed traffic.
* `finish_k / lower_bound_k` against `makespan / lower_bound_union` is what shows the interference
  between components.

### 17.7 Concurrent AllReduces (O12)

The solver has no AllReduce collective. Several concurrent AllReduces are two unions solved one after
the other: a reducing union of their ReduceScatters, then a non-reducing union of their AllGathers,
with a barrier between them. This is exact per phase but loses overlap where one AllReduce's gather
could start while another is still reducing. Concatenating the two schedules into one XML is driver
work and is not built here.

### 17.8 Tests (`teccl/solvers/union_demand_test.py`)

* **T12. Singleton.** A union of one component gives a schedule JSON and XML identical to the
  component solved alone, except `coll` and the sidecar.
* **T13. Disjoint components.** Two AllGathers on two hosts that share no link: the union's makespan
  equals the max of the two separate solves, and each component's finish equals its separate
  makespan.
* **T14. Mixed fan-out.** AllGather on a subset ∪ A2AV on another, overlapping, subset on mini / star:
  `check_implements` per component, the `verify_ncclize` FIFO and deadlock checks, the layout
  postcondition.
* **T15. Reducing union.** RS on {hosts A, B, C} ∪ RS on {A, B, D} through the dual, checked by the
  reduction verifier.
* **T16. Errors.** AG ∪ RS; a component GPU passive in the topology; a nested union; duplicate
  names; a root outside its component.

## 18. As built: P2 (2026-12-24)

**`teccl/solvers/demand_layout.py`** (numpy only; ncclize imports it). `DemandLayout(kind, ranks,
counts, root)` with kinds `alltoall` (P x P counts, diagonal included) and `allgather` / `gather` /
`broadcast` (length-P counts). It answers `block(s, label) -> (t, k)`, `label(s, t, k)`,
`address`, `destinations`, `refined(Q)` / `refine_label`, `tensor`, `uniform_chunks`;
`uniform`, `uniform_from_axis` (a demand's chunk-axis width) and `uniform_from_max_label` (a
schedule's largest label) build the fixed collectives' layouts; `uniform_layout_of(kind, ranks,
tensor)` recovers one from a tensor and refuses a tensor it does not reproduce.

**Labels are names; the layout maps them to buffer positions.** The buffers are exactly §6.2's
(send buffer in destination order, receive buffer in source order). Where §6.1 also made the solver
label equal the send-buffer offset, P2 keeps AllToAll's existing label `k * P + slot(t)` instead:
the layout interleaves a source's blocks (chunk 0 of every block in destination order, then chunk
1, ...). Renaming would permute the formulations' chunk axis, and with it which of several tied
optima Gurobi returns, so an old-vs-new comparison could not tell a bug from a tie. Nothing reads a
label arithmetically any more, so the naming costs nothing.

**What moved onto the layout:**
* `demand.py`: the four fixed builders are `uniform_layout(...).tensor(...)`; `participants`
  (was `_demand_sources`, kept as an alias) gives the slot order.
* `flat_schedule.serialize`: `_chunk_label` and its dst-major branch are gone; sub-chunk j of chunk
  c is `layout.refine_label(s, c, j, Q)`, and the layout comes from the fine demand
  (`uniform_layout_of`), so a demand that is not the collective's uniform one is an error for every
  collective, not only AllToAll. The written schedule is a plain `refined(Q)` schedule.
* `teccl_ncclize`: `parse_flows`, `parse_flows_lp` and `parse_sends` decode through
  `_schedule_layout` (participants + largest label + root). No `dst_major` remains. The
  destination check (`dst in layout.destinations(src, label)`) now covers every collective; the LP
  decoder's old rooted check required every demand to end at the root, which rejected Broadcast.
* Not changed: `parse_reduces` (owner rank x factor; P6), `taccl_collectives` (`from_layout` is P4).

**Verified:**
* `teccl/solvers/tests/demand_layout_test.py`: the legacy builders, ncclize decode and stitch labels,
  copied verbatim, against the layout (144 tensor, 48 address, 48 refinement cases); 20 random
  A2AV layouts (labels invert, addresses tile 0..N-1 in send- and receive-buffer order).
* T5: 248 committed schedule JSONs under 8 MB lowered by base (6d883db) and P2 ncclize: the 104
  that lower give byte-identical XML and switch JSON; the rest fail identically on both
  (intermediate files, three pre-existing postcondition failures).
* 16 inputs solved by base and P2 (partial-participation AllToAll LP + MILP, flat and hierarchical
  AllToAll, hierarchical AllGather LP / MILP, NestedCluster, ForestColl RS LP): identical schedule
  JSONs and XML; the two partial MILPs 2C / 3A hit 600 s on both.
* The 37 test modules pass.

## 19. As built: P3 (2026-12-24)

**Input.** `Collective.ALLTOALLV = 7` only; AllGatherV / ReduceScatterV are P6 (§20). `InstanceParams.demand`
is parsed by `DemandInput.from_json` (`teccl/solvers/demand_input.py`, unknown keys refused) inside
`requested_demand`, not in `cli/solve.py`, so a programmatic caller is validated the same way. The
five sources of §4.2 are built; `scale` is rounded half up. `moe_expected`'s `hot_order` deals zipf
popularity ranks round-robin over the ranks (`spread`) or fills each rank's experts in turn
(`packed`); an explicit popularity list is by expert id.

**Root quantization** is `quantize(ByteRequest, ChunkPolicy)` -> `RootUnits` (unit bytes, layout,
requested bytes, padding). Its classes are the OFF-diagonal blocks: the diagonal is a local copy,
never shapes the unit and is always rounded up (its labels are dead slots, below). Default
`{"bytes": chunk_size}` with `ceil`. `max_identities` counts network chunks. A hierarchy level
refuses `ceil` and the dict units until P5.

**`Topology.set_chunk_bytes`** is on the base class (idempotent; `built_chunk_size` remembers the
input chunk for the default unit and a matrix in `"chunks"`). `CoarseTopology.rescale_to_chunk` is
left as it was: its exact integer division keeps every hierarchical capacity bit-identical.

**`12-Demand`** is written only for a v-collective, so fixed-size schedules are unchanged:
`collective`, `layout`, `unit_bytes`, `rounding`, `refinement` (1), `requested_bytes`, `report`.
`5-Algo_Bandwidth` is nccl-tests' algbw for such a schedule. Deviations from §8:
* **`lower_bound_s` is a directed cut bound** on the requested bytes, not the per-GPU port bound.
  On mini_2gpu_1nic the port bound was 100x too weak (a GPU's 900 GB/s NVSwitch port against the
  25 GB/s leg its traffic must leave by, and two GPUs sharing that NIC). Every node subset for at
  most 20 nodes; above that every single node and every declared cell, with their complements.
* `symmetry_group_order` is the LP's orbit size; the MILP's is not stored on the formulation (None).
* The replay matrix is `<schedule file stem>_a2av_matrix.txt`.

**Feasible search (B5):** for a v-collective `epoch_search_chunks = 2 * max_rank_chunks / n`, so the
estimate's `epoch_search_chunks * n / 2` is the busiest port's network chunk count.

**Not yet:** hierarchical v-collectives (`NotImplementedError`, P5, built in §21); ncclize does not read
`12-Demand`, so an AllToAllV schedule cannot be lowered to XML yet (P4).

**MILP dead slots, everywhere** (decided 2026-12-24: also for existing work). The MILP keeps
`live_chunks[s]` (labels some node wants) and `identities`; every (s, c) loop walks them in the
order the full product would. A dead label's buffer starts at max-demand 0, so the removal is exact.
Among fixed collectives only AllToAll has dead labels (its diagonal); AllGather, RS, Gather and
Broadcast models are unchanged, and the LP has no per-chunk variables. On the seven AllToAll MILP
sample inputs the model loses 12-49 % of its columns and 10-42 % of its rows; the three that finish
prove the same optimum as before (the 2B schedule differs, a TOTAL_DEMAND tie with 4 more hops).

**Suite (§11)**, `teccl/examples/a2av_suite/gen_inputs.py`: star (3 GPUs), mini4 (case 2B's four
active GPUs) and mini8, patterns 1-10 (13 variants), LP everywhere and MILP on star / mini4, chunk =
half the base block. 54 of 61 solve within 300 s; every run without padding finishes exactly at its
cut bound, the rest are above it by the padding (up to 37.5 %) and the epoch grid; where the MILP
finishes it equals the LP. The 7 MILP time-outs are the larger chunk counts (27-84 chunks) and
star's hot sender. The hot sender's was the MILP's makespan floor counting only receivers: the
final solve found the optimal schedule (epoch 31) in 2 s and spent the rest proving it against the
ingress count's 17, while the mirrored hot receiver's ingress count was the true 31 and it stopped at
once. (Not, as first written, the feasible-time probes: they took under 5 s.) Fixed collectives never
had a lopsided sender to show it.

**Makespan floor, ingress and egress (2026-12-24).** `ingress_earliest_epoch` /
`ingress_landing_bound` are now `MILPFormulation.makespan_lower_bound` / `link_arrival_bound`: the
same per-link bound read from both ends, and the floor is the later of the ingress count (what a
destination must receive) and the egress count (every chunk a source owns leaves it at least once).
Exact; the floor feeds makespan_tier, the tier's stop value and feasibility_tier, as before. The
counts are now taken in `encode_problem` for every objective, and when some node's links cannot
carry what it needs even by the last epoch (`horizon_too_short`), the model gets the row `0 >= 1`
and presolve refuses it -- the feasible-time search's too-short probes no longer go to branch and
bound (the hot sender's probe at 0.0195 s took 4 s before, and stalled behind the higher floor).
Where neither change applies -- no egress count above the ingress count, no horizon the counts rule
out; every fixed-collective test model and the 26 small MILP sample inputs scanned -- the model is
unchanged. Test: `teccl/solvers/tests/makespan_bound_test.py` (was ingress_bound_test): [6] the star hot
sender, ingress 8, egress 15, finishes in epoch 15 at the floor; [7] 10 epochs of it are refused
without branching. star_hot_send_milp: >300 s -> 9 s, makespan = LP = bound.

**Still weak: per-node counts cannot see a shared port.** The six mini4 MILPs that time out are
bounded by srv1's NIC, shared by two active GPUs behind a non-GPU node; per-GPU counts give 0 there
(a GPU's 900 GB/s NVSwitch port), so the floor is trivial and the solve proves optimality by search.
The fix is the report's cut bound in the model's own units: count over node SETS (cells / hosts, or
every subset on a small graph) with link_arrival_bound on each boundary link. Not built.

## 20. As built: P6 (2026-12-24)

**AllGatherV shares the AllToAllV root path.** `Collective.ALLGATHERV = 8`; sources `counts` (inline)
and `counts_file` (whitespace-separated integers, one per line as the replay writes them), checked
against the collective's layout kind (`SOURCE_KIND`; a matrix source for AllGatherV, or counts for
AllToAllV, is refused by name). `_quantize_bytes` is one function for both kinds: AllToAll's classes
are its off-diagonal blocks, AllGather's are one block per source (every other rank wants it); the
unit choice, `exact` / `ceil`, and the `max_identities` guard are shared. A rank may contribute 0
bytes: it has no labels and is no source, and still receives. Padding counts each padded chunk once
(not once per receiver). No new layout code: the vector kinds have taken per-source counts since P2.

**Report.** The cut bound counts an AllGather block once per cut -- its rank inside, some rank
outside -- because a copy beyond the cut can fan it out; it is the bound with copying allowed, so
an LP (no copy) or a switch_copy=false MILP can sit above it. algbw is nccl-tests' AllGather: the
receive buffer, i.e. the sum of the contributions, over the time; busbw x (P-1)/P. `network_chunks`
counts chunks that leave their rank, the new `delivered_chunks` counts each once per receiver. The
replay file is `<stem>_agv_counts.txt` (nccl-tests has no AllGatherV).

**ReduceScatterV is the existing reduction path.** `Collective.REDUCE_SCATTERV = 9`, the same counts
sources (rank s's count is the shard it owns); `v_demand` returns the AllGatherV tensor with
`combining`, so the scheduler enters the reduction dual exactly as for REDUCE_SCATTER -- solved, or
mirrored from a saved AllGatherV through `dual_schedule_file` (merged from `reuse-dual-schedule` in
this phase; `DUAL_NAME["reduce_scatterv"] = "allgatherv"`). What is new is only the report:
`ReductionContext.request` carries the RootUnits, and `reduction_info` rewrites `12-Demand` in the
reduction's terms -- its name, the mirrored (left-shifted) finish time, send and receive swapped,
the dual's cut bound on the transposed topology (reversing every link maps cuts onto cuts of equal
capacity), and the sub-chunk refinement. `load_dual` refuses a saved schedule whose `12-Demand`
holds other requested bytes; one with no `12-Demand` (a fixed AllGather) is left to the reduction
checker, which compares the records with this input's contributors either way. Replay file
`<stem>_rsv_counts.txt`, also written by a reuse run.

**Tests** (`teccl/solvers/demand_input_test.py`): [8] AllGatherV input and rounding; [9] uniform
AllGatherV = ALLGATHER on the LP and the MILP; [10] a skewed AllGatherV (3, 1, 0, 1 GB on case 2B's
ranks) on the MILP meets all 15 deliveries, builds no variable for its 4 dead labels, 0.40 s vs
bound 0.32 s; [11] uniform ReduceScatterV = REDUCE_SCATTER; [12] the skewed ReduceScatterV solved:
15 reduce records pass the checker, 0.40 s; [13] the same from [10]'s saved AllGatherV with no
solve, 0.40 s, and a saved schedule for other bytes is refused. `teccl/tests/dual_reuse_test.py` passes on
the merge.

**Suite** (`gen_inputs.py`, 5 AllGatherV patterns: uniform, hot (rank 0 x 8), zero (the last rank
contributes nothing), ramp ((r + 1) S / 2), one_host): 22 of 23 runs finish within 180 s
(mini4_agv_hot_milp, 22 chunks, times out). The MILP is at the copy-allowed bound on star (all four
patterns) and on mini4 uniform / zero; mini4 ramp is 1.11x, one_host 1.50x. The LP is 1.0-1.8x on
star and 1.3-6x on mini: without copies every receiver costs its own transfer, which the bound does
not charge.

**Not built (P4 has since built the lowering, §22).** ncclize lowering of either collective (P4: the layout mode, `parse_reduces` from
owner x factor to per-owner shard sizes, a reduce-scatter builder for uneven shards); hierarchical
v-collectives (P5).

## 21. As built: P5 (2026-12-25)

**Input.** `InstanceParams.level_chunking`: a `ChunkPolicy` JSON (`{"unit": U, "rounding": R}` or a
bare unit), scalar or per-level list, read by `hierarchy.solve.level_chunk_policy` before anything
else. Unset keeps every level as it was (`milp_chunking`, exact, on a MILP level; `"cell"`, exact,
on an LP level). The level units: `"fine"`, `"holder"` (MILP), `"cell"`, an int bundle, and
`{"gcd_multiple": k[, "key": "holder" | "cell"]}` (k x the level's gcd; MILP only takes the key, an LP
level has no holder). A byte unit is the root's only; a level refuses it.

> Since 2027-01-01 the slack of both kinds of level is taken out by `lowering._remove_slack`;
> `assign_identities_free`, `column_fills` and `_solve_cell_placement` below are gone.

**LP level.** `rescale_demand(volumes, g, rounding)`: under `ceil` a (cell, destination cell)
volume V becomes ceil(V / g) units. Step A (`assign_identities_free`, new `padded` flag) used to
rescale the slots so their capacity summed EXACTLY to the identity count. Under ceil the slots are
only converted to identity units and keep their extra room, which the assignment leaves unused (its
capacity rows are upper bounds). Shrinking every slot by |ID| / volume would have split identities
into fractions the sub-chunk refinement then pays for. The check is now |ID| <= capacity <
|ID| + g - 1 + tol when padded, equality as before otherwise, and the exact case's arithmetic is
unchanged to the bit.

**MILP level.** `coarsify_demand_preserving(..., rounding)`: a group of m identities gets ceil(m /
b) columns, and `MilpGroup.fills` holds their identity counts, b except one remainder.
`PreservingDemand.padding` is the sum of b - fill. After the coarse solve, `column_fills` picks the
remainder's column: the one whose deliveries finish last (then the highest index). The placement
MIP (`_solve_cell_placement`) takes `fill` in place of b in exactly the per-column rows and bounds:
`sum_d y[d,c] = φc`, `sum_g n[K,g] = φK`, `sum_g f[K,T,g] = φK`, `n, f, r <= φK`, and the ingress
cost bound sums φ. The capacity, gateway and tight-forward rows count identities and are
untouched, and so is `_label_identities` (it checks each column's slots against its members). Under
exact every φ = b, so the model is the same. The coarse MILP still reserves b per column
(conservative; O9).

**Plumbing.** The scheduler no longer refuses a hierarchical v-collective. `solve_hierarchical(...,
layout=)` hands the root layout to `build_flat_schedule`, which checks that it builds the fine
demand. The hierarchical output gets `12-Demand` (`attach_demand_section`, shared with the flat
formulation; `refinement` = the stitch's Q, `levels` = every level's formulation, policy, unit,
rounding and padding from `LevelContext.level_units`), and the replay file.

**Feasible-time search.** A MILP level is searched as one chunk per pair (`epoch_search_chunks=1`),
and a skewed v-demand's level has dozens of columns per cell pair, so its first range was
infeasible throughout and the search raised. `feasible_solution_search` now grows the range 4x and
searches again, at most 6 times; a search that finds a schedule in its first range is unchanged.

**Results** (HeteroTaperedCluster, a seeded AllToAllV with every block 1-6 chunks, 650 network
identities, SLOWEST_LINK, cut bound 2.940 s):

| level | unit (identities) | padding | finish | x bound |
|---|---|---|---|---|
| LP, `"cell"` exact (the gcd) | 1 | 0 | fails: band 0's intra-cell work needs 148-244 rounds of m = 72 | |
| LP, gcd x 2, ceil | 2 | 4 | fails the same way (74-122 rounds) | |
| LP, gcd x 4, ceil | 4 | 6 | 2.9617 s | 1.007 |
| LP, gcd x 8, ceil | 8 | 14 | 3.0461 s | 1.036 |
| MILP, `"holder"` exact | 1 | 0 | coarse MILP past 400 s | |
| MILP, gcd x 2, ceil | 2 | 4 | coarse MILP past 400 s | |
| MILP, gcd x 4, ceil | 4 | 6 | 2.9611 s (347 s) | 1.007 |
| MILP, gcd x 8, ceil | 8 | 14 | 3.0467 s (66 s) | 1.036 |

So on a skewed demand the exact gcd is not merely slow: at unit 1 the hierarchy cannot schedule it
(the first band overruns, a limit of the stitch at a short coarse epoch), and fixed ALLTOALL on the
same cluster at 1 or 3 chunks per pair is fine. A larger, padded unit is what makes it schedulable,
and costs 0.7 % (unit 4) or 3.6 % (unit 8).

**Tests.** `teccl/solvers/tests/quantize_test.py` [5] (a level refuses a byte unit, an LP level a holder
key) and [6] (ceil on a skewed AllToAllV: LP units ceil(V / g), MILP fills sum to each group with one
remainder, exact refuses the same unit, the defaults pad nothing);
`teccl/examples/tests/hierarchy_level_ceil_test.py` [1] `column_fills`, [2] T9 (LP level, gcd x 4), [3]
T10 (MILP level, gcd x 8), both through the stitch's checks.

A skewed hierarchical AllGatherV (counts 1-6 chunks per rank, MILP level gcd x 4 / ceil, 7 empty
slots) also schedules: 0.5733 s against the copy-allowed cut bound 0.48 s, with switch copy off.
The regression A/B under the exact defaults (10 hierarchical sample inputs: hetero, mini, nested,
dual-plane alltoall, forestcoll RS) is identical except dual_plane_clustered_hierarchical_alltoall,
whose coarse LP picks a different optimal flow from run to run on the BASE checkout as well (same
finish; its send count matches the base's own second run).

**Not done.** The §11 policy sweep (patterns x policies on HeteroTaperedCluster); padding-aware
coarse capacity (O9); hierarchical ReduceScatterV (the same path as AllGatherV, untested); ncclize
lowering (P4, since built: §22).

## 22. As built: P4 (2026-12-25)

ncclize lowers every v-collective, flat and hierarchical, LP and MILP. Branch
`vcollectives-ncclize`. Two decisions taken with the user on 2026-12-25: every v-collective gets
its own `coll` name (§7.3 had kept AllGatherV and ReduceScatterV on their base names), and the
fixed-size collectives move onto the same layout builders, guarded by byte-identical XML. The
simulator's reading of `chunkbytes` is done outside this plan.

**Reading the layout** (`ncclize/teccl_ncclize.py`). `demand_layout(schedule, name)` returns
`DemandLayout.from_json(12-Demand.layout).refined(12-Demand.refinement)` for a v-name (and refuses a
v-name without the section, or the section on a fixed name); `base_collective` maps
alltoallv / allgatherv / reduce_scatterv to the name the parser decodes as. **§7.1's pseudo-code
is superseded:** since P2 a source's labels interleave its blocks, and the hierarchical stitch
writes labels of the refined layout, so a label is looked up in `refined(Q)`, never split as
`divmod(label, Q)`. All four decoders (`parse_flows`, `parse_flows_lp`, `parse_sends`,
`parse_reduces`) do the same three things for a v-schedule:
* the participants are `layout.ranks`, and they join the rank space, so a rank with no traffic at
  all (an AllToAllV row and column of zeros) keeps its slot instead of shifting every later rank's
  addresses;
* a label's taccl address is `layout.address(origin, label)`, as for the fixed collectives since
  P2 (`parse_reduces` included: it used to compute `owner_rank * S + label`);
* they return the layout, and a chunk-up factor RELATIVE to it: M (the LP's volume pieces) or 1.

**The collective** (`ncclize/taccl_collectives.py`). `from_layout(num_nodes, layout, rank_of, v)`
builds one chunk per layout address: held by its source, wanted by its destination (AllToAll; the
diagonal is a local copy) or by every rank (AllGather, in place). `reduce_scatter_from_layout` gives
each shard address one chunk per contributor, wanted by the owner, numbered (address, contributor)
so `chunk_up` keeps index and address consistent. `_build_collective` uses them for every
collective but Reduce, fixed or not: AllToAll(V), AllGather(V), ReduceScatter(V), and Gather and
Broadcast (`from_layout` covers both kinds: Gather's chunks are wanted by the root; Broadcast has
chunks only for the root's block, so its addresses are not contiguous, which ncclize does not need).
Reduce has no layout -- its single shard is addressed by its label -- and keeps
`reduce(N, root).chunk_up(S)`. Partial participation needs nothing: a rank outside the layout owns
nothing, which is what the `_subset` builders did. Gather, Broadcast, Reduce and ReduceScatter(V)
with partial participation are still refused, as before.

**A bug fixed on the way: Broadcast from a root other than the first participant.** Since P2 every
parser addressed the root's block at `root_slot x S` (the layout's address), while
`broadcast(N, root)` held it at 0, so any such schedule failed `check_implements` ("rank 0 does not
get chunk 0") -- on `main` too; a root-3 Broadcast on mini_2gpu_1nic (participant slot 2) is the
reproducer. Building Broadcast from the same layout fixes it; root-0 schedules are unchanged.

**The XML** (`ncclize/taccl_ncclize.py`). `coll` matches the v-names first ("AlltoallV" also
contains "Alltoall"): `alltoallv` with `inplace="0"`, `allgatherv` and `reduce_scatterv` with
`inplace="1"` (a rank's own block sits in its output at its displacement). `chunkbytes` =
`unit_bytes / (refinement x M)`, written only for a v-collective; `_attach_demand` also checks that
`9-Chunk_Size` is `unit_bytes / refinement`. Per-rank `i_chunks` / `o_chunks` follow from the
addresses with no change to the writer.

**The sidecar** `<xml>.layout.json` (`write_layout_sidecar`, written by the CLI): the collective,
ranks and their XML ids, `unit_bytes`, refinement, M, `chunk_bytes`, rounding, padding bytes, and
per rank its send / receive chunks and displacements (AllToAllV) or its block's chunks and the
blocks' displacements (AllGatherV, ReduceScatterV), with the requested bytes beside them.

**Verification** (`ncclize/verify_ncclize.py`). The reduction executor is factored out
(`_execute`) and `check_layout(root, layout, rank_of, F)` uses it: it recomputes MPI-style
displacements from the counts alone -- not from the collective ncclize built, which
`check_implements` already trusts -- and requires every buffer to be exactly as large as its
counts, AllToAllV's output slot `rdispl(t, s) + k` at t to hold exactly s's input slot
`sdispl(s, t) + k`, AllGatherV's output slot `displ(s) + k` at every rank to hold s's input slot k,
and ReduceScatterV's output slot k at owner s to be seeded from input `displ(s) + k` (that it ends
with every contribution once stays `check_reduction`'s job). `verify_ncclize` runs it on every
schedule with a `12-Demand` section, and `check_reduction` on `reduce_scatterv` too.

**Checks.**
* T5: 275 committed schedule JSONs under 8 MB, lowered by `main` (7ffb7c3) and by this branch: the
  220 that lower give byte-identical XML, and the other 55 fail with the same error on both.
* `teccl/ncclize/tests/vcollective_test.py`: [1] T6, the layout builders on uniform layouts equal
  alltoall / allgather / reduce_scatter (and the `_subset` variants) chunked up, 15 cases; [2] an
  uneven layout's holders, wanters and buffer order; [3] T8, a skewed AllToAllV with a silent rank,
  LP (M = 2) and MILP; [4] a skewed AllGatherV, MILP and LP; [5] T11, a skewed ReduceScatterV solved
  through its dual and reused from the saved AllGatherV, through the reduction checks too; [6] a
  hierarchical AllToAllV (LP level, gcd x 4, ceil; 2389 XML steps); [7] six committed fixed
  schedules restated as their v-collective (one chunk per block, refinement Q = S) lower to the same
  ops -- legacy flows, LP paths, `10-Sends`, `11-Reduces`, partial participation -- which is the
  only test of Q > 1: no hierarchical v-schedule solved so far refines (the P5 inputs give Q = 1 at
  units 4, 8 and 16); [8] a root-3 Broadcast lowers. [1] also covers Gather and Broadcast at every
  root (Broadcast equal up to the root block's address offset).

**Partial participation for ReduceScatter(V), with passive relays (added 2026-12-25).** On an
idle machine the solver may route partials through a passive GPU and merge the ones that meet there
(RS is the time-reversed AllGather, whose fan-out at a relay becomes a fan-in). It was refused, and
lifting the guard alone was not enough:
* `parse_reduces` took the participants from every leg's sender, so a relay counted as a shard
  owner and contributor. They now come from the layout, else `"0-Participants"`, else the shard
  owners (every ReduceScatter participant owns one); Reduce keeps owners | contributors.
* `_build_collective` builds `reduce_scatter_from_layout` before the partial-participation refusal,
  which now covers only Gather, Broadcast and Reduce.
* `taccl_ncclize.ncclize` lowered every reduction reception as `rrc` into the receiver's own
  partial. A relay has none: its slot is empty scratch, and `rrc` would add the partial to
  uninitialised memory. It now tracks the initialised slots (inputs, copy-seeded outputs, every slot
  a reception wrote); the first reception into an empty slot is a plain `r`, and a reception that
  spans empty and initialised slots is split into runs of one kind (`_split_at_initialized`).
  Without relays no slot is empty, so the XML is unchanged: the 220 committed schedules that lower
  are byte-identical to 0d866d0, and the 55 that do not fail the same way.
* `verify_ncclize`: contributors are the ranks with input, and the executor reports any step that
  reads a slot nothing has written. It used to read such a slot as zero, which hid exactly this
  bug: with the relay's `r` turned back into `rrc` it now reports it.
* Test: `teccl/ncclize/tests/reduce_scatter_partial_test.py`. On a star whose passive hub must relay and
  merge, and a line whose passive GPU only copies through: ReduceScatter, ReduceScatterV, and
  ReduceScatterV from the saved AllGatherV, each lowered with and without the topology. A schedule
  stripped of `"0-Participants"` lowers to the same XML.

Whether relaying through passive GPUs is realistic is a modelling question, outside this fix. It
is only free when those GPUs are idle. When they run concurrent sibling groups (data-parallel
groups under 3D parallelism), the honest model is the union demand of §17, not one group with free
relays.

**Not done.** A hierarchical v-schedule with refinement Q > 1 from a real solve (only the restated
schedules of [7] exercise it). An in-switch reduction (a merged recv) into an empty relay slot is
lowered as a merged `r`, but no test produces one.

## 23. As built: demand files (2026-12-26, branch `demand-records`)

**Why.** Every new kind of demand needed an enum value, a parser branch, a layout kind and a decoder
case, and the MoE and FSDP arithmetic lived in the solver. All of them were one statement, "these bytes
go from here to there", so the solver now reads that statement and nothing else.

| before | now |
|---|---|
| `collective: 7 / 8 / 9` + `demand: {"source": ...}` | `demand_file` + `chunk` |
| `demand.chunk`, `demand.max_identities` | `chunk`, `chunk.max_chunks` |
| `solvers/demand_input.py`: sources, MoE, report | `solvers/demand.py` (file), `demand_gen/` (scenarios), `solvers/demand_report.py` |
| `DemandLayout(kind, ranks, counts)` | `DemandLayout(blocks)` |
| `12-Demand.requested_bytes`, `.layout` | `12-Demand.transfers` |

**What changed in results:** nothing, on what was compared. Every sample input gives the same tensor,
chunk size and capacities as before, and every saved schedule that lowered before gives a
byte-identical XML and sidecar.

**What changed in behaviour:**
* `InstanceParams.collective` has no default; an input that names neither it nor `demand_file` is
  refused (it used to mean AllGather).
* A GPU in no transfer is not a participant. A matrix row and column of zeros used to keep its slot in
  `0-Participants` and the sidecar.
* `<prefix>_agv_counts.txt` and `_rsv_counts.txt` are no longer written: the demand file is that record.
* `max_send_bytes` / `max_recv_bytes` in the report are buffer sizes, own block included. For AllGatherV
  the receive figure used to leave it out.
* A uniform Broadcast's addresses start at 0 for every root.

**Old schedules** hold the old `12-Demand`, which ncclize refuses; `python -m teccl.demand_gen
upgrade-schedule FILE...` rewrites it in place.

**Tests:** `solvers/tests/demand_test.py`, `solvers/tests/demand_layout_test.py`, `demand_gen/tests/demand_gen_test.py`,
`ncclize/tests/vcollective_test.py`, `examples/tests/hierarchy_demand_file_test.py` (some GPUs taking part, through
the hierarchy).
