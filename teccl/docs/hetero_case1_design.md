# Heterogeneous Case 1: two GPU generations, 8 GPUs per host

Status: DESIGN 2026-12-24. Nothing built. Depends on the demand-input phases in
`teccl/docs/demand_input_design.md` (§13; union demand is §17, P8).

## 1. Purpose

Mixed-generation clusters are a real deployment state (incremental purchases; A100 and H100 still in
rental service in 2026), and every heterogeneity-aware training or serving system we found evaluates
on them. None of the collective synthesizers do: ForestColl's "heterogeneity" is intra- vs inter-box
bandwidth, Blink's is NVLink graphs and fragmented allocations. Case 1 fills that gap with the
smallest realistic instance: **4 hosts, 8 GPUs each, two generations, 2 hosts per generation.**

It also serves the experiment plan:
* **S10** (heterogeneous paths, first hop vs slowest link) wants a path whose first hop is not its
  slowest. In 1b and 1c that path exists on real hardware specs: a GPU on the faster-NIC host sending
  to a GPU on the slower-NIC host runs NVLink -> fast NIC -> switch -> **slow NIC** (§3).
* **T3** (irregular and heterogeneous fabrics): solve time on these topologies.

Case 2 (mixed GPU counts per host, the Zorse-style clusters) is deferred.

## 2. Hosts

All rates are **per direction**. Compute is dense BF16.

| | 1a | 1b | 1c (literature anchor) |
|---|---|---|---|
| old hosts (x2) | DGX H100 | DGX H200 | DGX A100 (80 GB) |
| new hosts (x2) | DGX B200 | DGX B300 | DGX H100 |
| compute per GPU, old / new | 989 / ~2250 TF | 989 / ~2250 TF (B300 BF16 unverified) | 312 / 989 TF |
| HBM per GPU, old / new | 80 / 180 GB | 141 / 288 GB | 80 / 80 GB |
| NVSwitch per GPU, old / new | 450 / 900 GB/s | 450 / 900 GB/s | 300 / 450 GB/s |
| NIC per GPU, old / new | 400G / 400G (50 / 50 GB/s) | 400G / **800G** (50 / 100 GB/s) | **200G** / 400G (25 / 50 GB/s) |
| old pool's compute share | 30% | ~30% | 24% |
| NIC asymmetry | none (control) | new host faster | old host slower |

Every DGX of these generations has one compute NIC per GPU (DGX A100: 8x ConnectX-6 200G behind
PCIe switches shared by GPU pairs; DGX H100/H200/B200: 8x ConnectX-7 400G; DGX B300: 8x
ConnectX-8 800G). Model each GPU with its own NIC link at the NIC rate, as rail256 does; the PCIe
leg (Gen4 x16 ~32 GB/s on A100, Gen5 on later) is never the bottleneck and is not modeled.

**Why these pairs** (2026-12-24 decision): adjacent generations whose older pool still contributes
at least ~20% of the compute, so including the old hosts is plausible (Cephalo measured up to 15%
overhead for uneven sharding alone). Dropped: A100 + B200 (12% at 2 + 2), H100 + H200 (identical
NVSwitch and NICs, so the communication problem is homogeneous), anything with V100/T4/A10G.

**NVSwitch rates, checked 2026-12-24.** Every vendor figure per GPU is BIDIRECTIONAL (send plus
receive), and a TE-CCL link carries its rate in each direction, so the model takes half:

| GPU (8-GPU NVSwitch host) | published per GPU | links | per direction (modelled) | sources |
|---|---|---|---|---|
| A100 (DGX A100, AWS p4d, Azure ND A100 v4) | 600 GB/s | 12 x NVLink3 | 300 GB/s | AWS p4d: "600 GB/s bidirectional"; ForestColl: 300 GB/s per GPU |
| H100 / H200 (DGX H100/H200, AWS p5/p5e/p5en, Azure ND H100/H200 v5) | 900 GB/s | 18 x NVLink4, 25 GB/s each way | 450 GB/s | NVIDIA H100 page; Azure ND H200 v5: "900 GB/s bidirectional"; AWS p5: 900 GB/s |
| B200 / B300 (DGX B200/B300, HGX, AWS p6-b200) | 1.8 TB/s | 18 x NVLink5 | 900 GB/s | NVIDIA HGX B300: 1.8 TB/s per GPU, 14.4 TB/s total; AWS p6-b200: 1.8 TB/s per GPU |

Cloud VMs expose the same baseboards, so they add nothing new. Achievable rates are lower:
nccl-tests AllReduce bus bandwidth on 8 x H100 saturates near 360 GB/s without NVLink SHARP (80%
of 450), and NVLS runs report ~480 GB/s, which nccl-tests' own issue tracker attributes to the
busbw formula, not to the link (nccl-tests #312, PR #239). B200 figures (~860-920 GB/s NVLS) are
from secondary guides only; no primary A100 figure was found. Decided 2026-12-24: new
topologies use these per-direction spec rates. Revised 2026-12-25: rail256 and pod256 move from
1800 GB/s (B200's bidirectional number, 2x the per-direction rate) to 900 GB/s too, and their
results are regenerated; see teccl/topologies/README.md, "Link rates are per direction".

Sources: NVIDIA DGX B200 / B300 pages, DGX SuperPOD H200 reference architecture ("eight NDR400
connections per system"), Splitwise Table I, HexiSeq §5.2 (NVLink 450 / 300 GB/s, RDMA 25 GB/s).

## 3. Network

The published heterogeneous testbeds never describe switch-level wiring, so these come from how
4-host clusters are actually built. Decided 2026-12-24: build both, N2 at two tapers.

**N1. One shared switch.** All 32 NICs on one 64-port NDR switch (e.g. a QM9700, 64 x 400G); A100
HDR ports run at 200G, B300's 800G ports need an XDR-class switch or 2 x 400G breakout, so for 1b
model the B300 ports at 100 GB/s on an ideal switch. Heterogeneity is only at the host ports. This
is the "lab bought one switch" case and the cleanest S10 instance.

**N2. One leaf per generation, joined by a spine.** Each generation's 2 hosts (16 NICs) on its own
leaf, as bought separately; both leaves to one spine. This is exactly the shape of
`syccl_a100_32gpu.topo` (2 hosts per leaf, 2 leaves, 1 spine), so it is comparable to our SyCCL
A100 32-GPU results, except DGX hosts have 8 NICs where SyCCL's have 4. Leaf-to-spine bandwidth:
* non-blocking: the sum of the leaf's downlinks (8 x 2 x NIC rate);
* tapered 2:1: half of that. All cross-generation traffic crosses the spine, so the taper is the
  knob that makes cross-generation traffic (W2, W3) the bottleneck.

Not for Case 1: rail-optimized 8-leaf + spine (a SuperPOD scalable unit). With 4 hosts it means 8
switches with 4 ports used each, which nobody builds; keep it for the 256-GPU scale-up.

Files (built 2026-12-24): `teccl/topologies/hetero_case1_{a,b,c}_{n1,n2,n2t}.topo` (9; `n2` is
non-blocking, `n2t` is 2:1). Each host is a cell, so the hierarchical solve folds hosts as it does
on rail and SyCCL. Old hosts are srv0-1 (GPUs 0-15), new hosts srv2-3 (GPUs 16-31). Every GPU links
to its leaf or switch directly at its NIC rate; leaf-to-spine bundles are parallel cables at the
leaf's port rate (16 non-blocking, 8 at 2:1), so the solver sees one link with ports = cables.
Latency 700 ns everywhere (rail256 / pod256 convention). All nine build through `DslTopology`
with 4 cells and the rates of §2.

W0 inputs: `teccl/examples/sample_inputs/hetero_case1_<s>_<net>_{hierarchical,flat}_{allgather_milp
[_holder],reduce_scatter_milp[_holder],alltoall}.json` (54), settings copied from the SyCCL 32-GPU
inputs. AllGather / ReduceScatter: 1 GB chunk per GPU, SLOWEST_LINK epoch (one chunk on the slowest
NIC port), 8 epochs. AllToAll: 1 GB per pair, root epoch pinned so N1's NIC bound is exactly 12
epochs (0.08 s in 1c, 0.04 s in 1a / 1b).

## 4. Workloads

All start at t = 0 (no release times). Model for sizes: Llama-3-70B (80 layers, hidden 8192, 8 KV
heads of 128, BF16), so one transformer layer is ~0.86 B parameters = ~1.71 GB, and KV cache is
2 x 80 x 8 x 128 x 2 B = 320 KB per token. Each workload also sweeps the total size (x0.25 .. x4).

### W0. Controls: uniform AllGather, ReduceScatter, AllToAll

Fixed-size collectives on all 32 GPUs. Needed so every other result has a same-topology baseline,
and runs today.

### W1. FSDP AllGatherV / ReduceScatterV, shards proportional to memory (Cephalo)

One FSDP unit = one layer, 1.71 GB, owned by the 32 ranks in proportion to their HBM:

| | old rank shard | new rank shard | ratio |
|---|---|---|---|
| 1a | 32.9 MB (80 GB) | 74.0 MB (180 GB) | 2.25 |
| 1b | 35.1 MB (141 GB) | 71.7 MB (288 GB) | 2.04 |
| 1c | 53.4 MB | 53.4 MB | 1 (uniform data; heterogeneity is in the NICs only) |

Sharding by compute instead (W1c) was dropped 2026-12-27: on 1a and 2a its ratio is within 10 % of
the HBM one. Demand files: `teccl/demands/hetero_case1_<a|b|c>_w1_*.json` (generator `fsdp`).

Expected bottlenecks on N1 (my fluid estimates, AllGather, one layer; to be checked against the
solver's `lower_bound_s`):
* **1a:** the B200 hosts own 592 MB each and must get it to 3 other hosts: 1.78 GB of egress at
  400 GB/s = 4.4 ms without copies, vs 3.2 ms for the uniform split. Relaying through the H100
  hosts (or switch copy) brings it toward the ingress bound, 3.6 ms (H100 host ingests 1.45 GB).
  A ring, or padding to the largest shard, cannot do this.
* **1b:** the B300's 2x NIC absorbs its 2x data; the bound is H200 host ingress, 1.43 GB at
  400 GB/s = 3.6 ms.
* **1c:** the A100 hosts must ingest 1.28 GB each at 200 GB/s = 6.4 ms, twice the H100 hosts. No
  schedule avoids this; only moving shard ownership to the A100s would (the communication-optimal
  split pushes data toward the slow-NIC host, opposite to compute balancing).

Three topologies, three different bottlenecks for the same collective.

### W2. KV-cache transfer, prefill on the new hosts, decode on the old (Splitwise-HA)

* 1c is Splitwise's own H100-prompt / A100-token design. 1a (B200 -> H100) and 1b (B300 -> H200)
  extend it by the same perf-per-dollar argument; note that the older GPU is not the
  memory-bandwidth-richer one here, so for 1a/1b this is a cost argument, not a performance one.
* TP8 on both sides: each GPU holds one KV head, so prefill GPU r sends to decode GPU r (rail
  aligned). A batch of 4 requests x 4096 tokens per prefill host = 5.4 GB per host, 671 MB per
  GPU, split evenly over the two decode hosts.
* **Variant W2-tp4:** decode runs TP4 (two replicas per decode host). Each decode GPU holds two KV
  heads and receives from two prefill GPUs (rails 2k and 2k+1), so half the traffic is cross-rail.
* Input: a demand file with one transfer per prefill -> decode pair (not generated yet).
* On N2 every byte crosses the spine, so this is the taper test.

### W3. MoE dispatch between an attention pool and an expert pool (HeterMoE)

* Attention on the new hosts' 16 GPUs, experts on the old hosts' 16 GPUs (HeterMoE's direction:
  newer GPUs gain most on attention).
* Generator `moe-sample` (`teccl/docs/moe_workloads.md`; until 2026-12-27 `moe` with zipf 1.2): 4096 tokens
  on each attention GPU, 64 experts on the 16 expert GPUs (4 each, at random), top-8, 16384 bytes per
  token (8192 x BF16), popularity 0, 0.4 and 0.8, one seed. Demand files `teccl/demands/hetero_case1_w3_*.json`, shared by 1a, 1b and 1c.
* That makes a bipartite A2AV with zero blocks inside each pool. Combine is its transpose
  (`--phase combine`): a second A2AV, solved separately.
* Inputs: `teccl/examples/hetero_case1_w3_gen.py`, 54 hierarchical files
  `*_hierarchical_w3_<dispatch|combine>_<load>.json`.
  Bounds in ms, the same for both phases (host NICs, or the spine where larger), and what direct
  sends take (the hot GPU's NIC):

  | load | 1a, 1b: N1 / N2 | 1a, 1b: N2t | 1c: N1 / N2 | 1c: N2t | direct, 1a / 1b | direct, 1c |
  |---|---|---|---|---|---|---|
  | even | 10.7 | 21.5 | 21.5 | 42.9 | 10.8 | 21.6 |
  | pop04 | 11.1 | 21.5 | 22.1 | 42.9 | 17.1 | 34.2 |
  | pop08 | 11.3 | 21.5 | 22.7 | 42.9 | 25.5 | 50.9 |

  `lower_bound_s` in the schedules misses the spine cut (it searches single nodes and hosts), so on
  N2t compare with this table.
* One copy per (token, expert), as HeterMoE's NCCL all-to-all sends. DeepEP-style kernels send one
  copy per host: ~2 instead of 8 at even load, a 4x lower network bound. That is a multicast (P7).

### W4. Concurrent gradient sync with mismatched pipelines (AutoHet), a union

The 1a layout that balances: replicas R1 = new host A, R2 = new host B (whole model each), R3 = old
hosts C + D as a 2-stage pipeline (half the layers each). Throughput ~18,000 : 18,000 : 15,800 TF
in 1a (1c: 7,912 : 7,912 : 4,992), so the batch splits by that ratio.

Gradient sync for one step is two concurrent AllReduces, each over half the parameters:
{A, B, C} for the first half, {A, B, D} for the second; TP8 keeps each one per rail. Solved as the
§17.7 pair: a reducing union of the two ReduceScatters, then a union of the two AllGathers.
Hosts A and B carry both, which is the interference the union report shows.

## 5. Order

| step | workloads | topologies | needs |
|---|---|---|---|
| 1 | W0 | 1c-N1, then 1a/1b N1, then N2 | built; hierarchical runs blocked, §7 |
| 2 | W1 AG/RS | all | built (demand files) |
| 3 | W2, W2-tp4 | all, N2 tapered (kept for 1a / 1b too, 2026-12-24) | built; demand file to generate |
| 4 | W3 | all | built (demand files) |
| 5 | W4 | 1a, 1c | demand P8: one file can hold it, ncclize cannot lower it yet |

1c first everywhere: it reproduces the literature's pairing, and flat ground truth is feasible at 32
GPUs (our SyCCL 32-GPU flat runs are the reference for solve time).

**Per run:** makespan vs `lower_bound_s` (per component for W4); algbw / busbw; which link is
saturated; flat vs hierarchical gap; solve time; and, for S10, predicted vs simulated completion
under store-and-forward, first-hop and bottleneck timing. Baselines: NCCL ring/tree (padded for v
collectives), ForestColl for W0/W1 AllGather.

## 6. Open decisions

1. ~~N1, N2 or both~~: both, N2 non-blocking and 2:1 (2026-12-24).
2. ~~NVSwitch rates~~: per-direction spec rates for new topologies; rail256 / pod256 unchanged (2026-12-24).
3. B300 BF16 figure and its 800G port model on N1 (ideal switch vs 2 x 400G breakout).
4. ~~W2 1c-only?~~ Kept for all three for now (2026-12-24).
6. ~~B1 fix~~: per-cell rounds, implemented (§7).
5. Model sizes: Llama-3-70B for dense; is a 64-expert MoE with hidden 8192 the right W3 stand-in.

## 7. Hierarchy blockers found on Case 1 (2026-12-24)

Found with the hierarchical LP AllToAll on 1c (seconds per run, local). Flat solves are not
affected: they see every link's own capacity.

### B2. Closed-form crossbar level: FIXED (uncommitted, 2026-12-24)

N1's root is 4 hosts on one switch, which the closed-form crossbar row claims. It was 64x slow
(30.72 s against 0.48 s on an all-H100 copy of 1c-N1). The cause is not the port bundles first
suspected. `crossbar_routing` put ONE identity on each port per epoch, while the level's epoch is
one LEVEL chunk on the fastest port and a level chunk is g identities (quantize's unit: 64 here, 8
x 8 GPUs per host pair). So every crossbar level ran g times slow, NestedCluster included (rack
level 3x, top level 9x; its test checks correctness, not makespan). A second, independent bug sat
in the same path: `assign_identities_preserving` looked up `targets[identity]` in a dict keyed
(identity, cell), so no landing ever preferred its target GPU (87.5% of AllToAll landings took an
extra NVLink hop after the last network epoch).

Fix (`crossbar_solve.py`, `solve.py`, one line in `reconstruct.py`; `ring_solve.py` only accepts
the new argument):
* each coarse port gets a budget of floor(capacity x epoch x g) identities per epoch, so ports of
  different speeds run at their own rates (`LevelTiming`, `_per_epoch`);
* per-GPU lanes: an identity's native GPU uplink and, when it has exactly one target GPU in the
  destination cell, that GPU's downlink, each held to its own per-epoch budget;
* pairs are coloured in ring-offset order, so a regular demand packs one permutation per epoch
  (plain sorted order took 3 epochs where 2 suffice on 3 nodes);
* the target lookup uses the (identity, cell) key.

| hierarchical AllToAll, N1 (rerun with B1's per-cell rounds: same numbers) | before | after | bound |
|---|---|---|---|
| all-H100 copy (control) | 30.72 s | 0.48 s | 0.48 s |
| 1a | - | 0.48 s | 0.48 s |
| 1b | - | 0.48 s | 0.48 s |
| 1c | 30.72 s | 0.96 s | 0.96 s (LP at the root gave 0.9667 s) |
| NestedCluster 3-level (recursion test) | 1741 fine epochs | 294 | - |

Every landing is on its target GPU and no link is over capacity. The hierarchy tests pass (crossbar,
recursion, ring, stitch, milp, pipeline replay, roundtrip, identity resolution, switch-copy, DSL).
Still open: the ring row has the same one-identity-per-edge rule (it accepts `timing` and ignores
it). A crossbar level was also never given to the MILP, so N1's AllGather / ReduceScatter root had no
switch copy or relay. FIXED 2026-12-25: a MILP level whose chunks go to several cells was solved. W1
on 1a-N1 went from 5.12 to 4.46 ms. Replaced 2026-12-27 by a check of the result
(`hierarchy.solve._closed_form_level`): the row is kept only if it needs no more epochs than the
busiest host's bytes over that host's bandwidth, which no schedule can beat, and never on a MILP level
whose switch could copy a chunk for several hosts. The old rule still kept it on W3's N1 root, where
the hot GPU's own NIC is the bottleneck: 1.7x (spread) and 3.4x (packed) the bound.

### B1. One fine epoch for hosts with different NVLink speeds: FIXED by per-cell rounds (uncommitted, 2026-12-24)

`flatten.intra_link_bandwidth` sizes the fine epoch (one round = one chunk across one NVSwitch
port) to the FASTEST cell link, so a slower host's NVLinks run over capacity: 1c's A100 links at
exactly 1.5x, which `assert_link_capacity` rejects.

Sizing it to the SLOWEST link instead is not just pessimistic. Two effects, measured on 1c-N1:
* **Infeasible bands.** The band certificate counts a fast host's NVLinks at the slow rate. 1c-N1
  hierarchical AllGather: each H100 host lands 16 identities per coarse epoch and must forward each
  to 7 host-mates, 112 transfers over 8 ports = 14 rounds, against m = 12 at the A100-sized epoch
  (18 at its own). `assert_bands_fit` fails, so the run stops.
* **Reported time.** Intra-host sends are not paced at runtime, so they run at each NVLink's real
  rate. A fast host's intra work then finishes earlier than the schedule says (slowest sizing), or a
  slow host's finishes later (fastest sizing: the 1c-N1 AllGather reports 0.151 s with the A100
  fan-out 1.5x over capacity, so the A100 tail is really about a third longer).

Early firing (a network send released early because its data arrived early over a fast NVLink) did
not happen on any measured schedule. ncclize reports every paced send pinned by a gate landing
exactly at its start, and none "held" only by data: 1c-N1 and 1c-N2 AllToAll (710 and 704 sends),
the all-H100 control (768), 1c-N1 AllGather (96). Early data then just waits for the gate. In Case 1
every GPU owns its NIC, so no network send depends on an NVLink hop at all; the risk is on fabrics
that stage over NVLink before a network send (cross-rail relays, shared-NIC gateways), where
ncclize's `split_data_held` report is the check.

Fix: PER-CELL ROUNDS (`flatten.round_rate`, `flatten.cell_port_cap`, `LevelContext.round_rate`).
One fine round is one chunk at the topology's ROUND RATE: the least common multiple of every bottom
cell's internal link rate, computed once at the root and read by every level (`rebase` adds a
child's rounds straight onto its parent's axis, so the grid must be global). Each bottom cell is
scheduled with `port_cap = its NVLink rate / round rate`, so `_schedule_band` holds a chunk for
`ceil(1 / port_cap)` rounds:

| hosts | round rate | rounds per chunk |
|---|---|---|
| 1a H100 + B200, 1b H200 + B300 | 900 GB/s | 2 / 1 |
| 1c A100 + H100 | 900 GB/s | 3 / 2 |
| uniform hosts (rail256, pod256, SyCCL, NestedCluster, ...) | the NVLink rate | 1 (grid unchanged) |

If the exact common multiple would make the grid more than 8x finer than a chunk on the fastest
link (`MAX_ROUND_SPLIT`), the fastest link is used and a slower host's chunk time rounds up to whole
rounds, which is conservative.

Results, hierarchical, no patches, every link within capacity:

| run | finish | bound / note |
|---|---|---|
| 1a-N1 AllToAll | 0.48 s | 0.48 s |
| 1b-N1 AllToAll | 0.48 s | 0.48 s |
| 1c-N1 AllToAll | 0.96 s | 0.96 s |
| 1c-N2 AllToAll | 0.9667 s | 0.96 s |
| 1c-N2t AllToAll | 1.2867 s | 1.28 s (spine) |
| 1c-N1 AllGather | 0.1511 s | network part 0.12 s (ingress bound); tail set by an H100 host (16 identities x 7 host-mates = 14 rounds x 2 fine epochs); the A100 tails take 21 fine epochs at their real rate |

The AllGather number equals the old fastest-link one by coincidence: the old schedule ran the A100
fan-out at 1.5x capacity, but an H100 tail was the longer one either way. Every hierarchy test
passes; `quantize_test` fails on another session's in-progress `ceil` rounding, unrelated.

## References

* Splitwise (ISCA'24) https://arxiv.org/abs/2311.18677: H100 prompt / A100 token pools, TP8,
  layer-wise KV over InfiniBand.
* HeterMoE https://arxiv.org/abs/2504.03871: attention on new GPUs, experts on old, bipartite
  dispatch / combine.
* Cephalo (ICS'25) https://arxiv.org/abs/2411.01075: batch by compute, state by memory, uneven
  AllGather / ReduceScatter (up to 15% overhead).
* AutoHet https://arxiv.org/abs/2512.20953: mixed-type DP groups, a different AllReduce ring per
  layer, symmetric TP.
* HexiSeq https://arxiv.org/abs/2605.07569: H100 + A100 testbeds, NVLink 450 / 300 GB/s, 25 GB/s
  RDMA.
* HexGen-2 https://arxiv.org/abs/2502.07903: balance memory rather than compute.
* NVIDIA DGX B200, DGX B300, DGX SuperPOD H200 reference architecture.
