# Heterogeneous clusters: test plan

Status: PLAN 2026-12-25. The run list for Case 1 (`teccl/hetero_case1_design.md`) and Case 2
(`teccl/hetero_case2_design.md`). Each group in §4 is meant to be one session. Order revised
2026-12-25: start with 1a (Case 1 §5 said 1c first). 2b is TODO and has no group yet.

## 1. How to run a group

Before starting, read the scenario doc: hosts and networks in §2-§3, workloads in Case 1 §4.

Standing rules:
* Environment: `conda run -n teccl`, with `PYTHONPATH=<repo>` and `PYTHONHASHSEED=0`, from the
  repo root (topology paths are relative). Run `source ~/gurobi.sh` first for the full licence.
* Solve: `python -m teccl solve -i teccl/examples/sample_inputs/<input>.json`.
* One Gurobi process at a time.
* No long solves on the laptop. Run flat MILPs and anything over a few minutes on the remote.
  The hierarchical runs below took seconds locally.
* Solver-timing numbers for the paper come only from the clean protocol (`results/clean/`: EPYC
  9474F, Threads 16), not from these runs.
* Commit only what the session itself wrote. The worktree is shared.

Record per run, in the group's results table:
* makespan, the hand bound in this doc, and the solver's `lower_bound_s` where it reports one
* the saturated resource
* solve time (wall, and the coarse solve alone for hierarchical)
* for each hierarchical run, the matching flat run's makespan: the flat vs hierarchical gap
* `assert_link_capacity` clean, and ncclize pacing report ("k of M not pinned")
* for uniform collectives: XML written, verified, and simulated (DES) makespan

## 2. Dependencies as of main 1850fe2

| need | phase | state |
|---|---|---|
| W0 uniform collectives, XML and simulation | built | ready |
| AllGatherV / ReduceScatterV solve (W1) | P6 | built; its ncclize lowering waits for P4 |
| AllToAllV from `matrix` (W2), `moe_expected` (W3) | P3 | built |
| Per-level chunk units, ceil rounding (hierarchical v-collectives) | P5 | built (§11 policy sweep not run) |
| XML for v-collectives (ncclize layout mode, `chunkbytes`) | P4 | NOT built: W1-W3 solve and report, but no XML or simulation yet |
| Union demand (W4) | P8 | NOT built: W4 blocked |
| Hierarchy: closed-form crossbar levels, per-cell NVLink rounds | 52e6913 | built |
| Hierarchy: folding non-crossbar, non-ring hosts | none | not built; only 2b needs it (TODO) |

## 3. Matrix

H = hierarchical, F = flat. W0 is AG (AllGather MILP), RS (ReduceScatter MILP) and A2A
(AllToAll LP), each H and F.

| group | scenario | networks | workloads | inputs | blocked by |
|---|---|---|---|---|---|
| G1 | 1a | N1, N2, N2t | W0 | 18 built | none |
| G2 | 1b | N1, N2, N2t | W0 | 18 built | none |
| G3 | 1c | N1, N2, N2t | W0 | 18 built | none |
| G4 | 1a, 1b, 1c | all | W1, W1c | to generate | P4 for XML |
| G5 | 1a, 1b, 1c | all, N2t focus | W2, W2-tp4 | to generate | P4 for XML |
| G6 | 1a, 1b, 1c | all | W3 dispatch and combine | to generate | P4 for XML |
| G7 | 1a, 1c | all | W4 | to generate | P8 |
| G8 | 2a | N1, N2, N2t | W0 | topologies and inputs to build | none |
| G9 | 2a | all | W1-W3 (proposed, §5) | to generate | P4 for XML |
| G10 | 2c | 2c-1; 2c-2 at DCI 1/4, 1/16 | W0 | topologies and inputs to build | none |
| G11 | 2c | all | W1-W3 (proposed, §5) | to generate | P4 for XML |
| G12 | Case 1 | N1, N2t | W0, W1 | baseline scripts | NCCL ring/tree, ForestColl AG |
| -- | 2b | -- | -- | TODO | design review; hierarchy folding (Case 2 §3.3) |

## 4. Groups

### G1. 1a (2 x DGX H100 + 2 x DGX B200), W0

Inputs: `hetero_case1_a_<net>_{hierarchical,flat}_{allgather_milp[_holder],reduce_scatter_milp
[_holder],alltoall}.json`. AG/RS: 1 GB per GPU, epoch = one chunk on a 50 GB/s NIC (0.02 s),
8 epochs. A2A: 1 GB per pair, root epoch 0.04 s.

Hand bounds (network only, 1 GB chunks, no latency). Each GPU has 24 remote peers; a host ingests
24 GB through 8 x 50 GB/s.

| | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| A2A | 0.48 s | 0.48 s | 0.64 s | NIC: 24 GB / 50 GB/s. N2t: leaf uplink, 16 x 16 GB / 400 GB/s |
| AG, switch copy | 0.06 s | 0.06 s | 0.06 s | host ingress, 24 GB / 400 GB/s |
| AG, no copy | 0.06 s | 0.06 s | 0.08 s | N2t: each remote chunk enters the leaf twice, 32 GB / 400 GB/s |
| RS | as AG | | | the dual |

Known: hierarchical 1a-N1 A2A = 0.48 s (bound), after 52e6913. Intra spans 1-2 fine epochs. Order:
1. hierarchical A2A on N1, N2, N2t (local);
2. hierarchical AG then RS (remote if the MILP runs past minutes);
3. flat A2A (LP, remote);
4. flat AG / RS MILP (remote; SyCCL's 32-GPU flat AG hit the 2 h cap, so record the gap at the
   cap);
5. ncclize and simulate each W0 schedule.

What 1a tests: heterogeneity is only inside the hosts (NVLink 450 vs 900, same NIC), so W0's
network bounds equal a homogeneous cluster's. Any gap is the NVLink tail or the solver. The
interesting 1a numbers come in W1 (§G4), where the B200 hosts own 2.25x the data.

### G2. 1b (2 x DGX H200 + 2 x DGX B300), W0

Same inputs pattern, `hetero_case1_b_*`. The B300 NIC is 100 GB/s, twice the H200's.

| | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| A2A | 0.48 s | 0.48 s | 0.64 s | H200 NIC ingress 24 GB / 50 GB/s; N2t old-leaf uplink 8 x 50 GB/s |
| AG, switch copy | 0.06 s | 0.06 s | 0.06 s | H200 host ingress |

Also the S10 instance: a B300 GPU sending to an H200 GPU has a fast first hop and a slow last hop.
Record predicted vs simulated completion under store-and-forward, first-hop and bottleneck timing.
Case 1 §6.3 is still open: the B300's 800G port on N1, ideal switch vs 2 x 400G breakout.

### G3. 1c (2 x DGX A100 + 2 x DGX H100), W0

`hetero_case1_c_*`. The A100 NIC is 25 GB/s.

| | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| A2A | 0.96 s | 0.96 s | 1.28 s | A100 NIC 24 GB / 25 GB/s; N2t A100-leaf uplink 8 x 25 GB/s |
| AG, switch copy | 0.12 s | 0.12 s | 0.12 s | A100 host ingress 24 GB / 200 GB/s |
| AG, no copy | 0.12 s | 0.12 s | 0.16 s | N2t: 32 GB / 200 GB/s |

Known (hierarchical, 52e6913): A2A N1 0.96 s, N2 0.9667 s, N2t 1.2867 s; AG N1 0.1511 s (network
done at 0.12 s; the tail is an H100 host's 14 NVSwitch rounds). 1c is the literature anchor
(Splitwise's pairing), and also an S10 instance (H100 NIC 50 GB/s into A100 NIC 25 GB/s).

### G4. W1 / W1c: FSDP AllGatherV / ReduceScatterV, 1a, 1b, 1c

Inputs to generate: `ALLGATHERV` / `REDUCE_SCATTERV` with `counts`, one 1.71 GB layer sharded by
HBM (Case 1 §4 W1 table), and W1c by compute. Size sweep x0.25 .. x4. N1 expectations are in
Case 1 §4 (1a 3.6 ms ingress bound vs 4.4 ms without relay; 1b 3.6 ms; 1c 6.4 ms). Until P4,
record solve results only.

### G5. W2 / W2-tp4: KV-cache transfer, prefill on new hosts, decode on old

`ALLTOALLV` from `matrix` (Case 1 §4 W2). The taper test: on N2 every byte crosses the spine, so
compare N2 against N2t. W2-tp4 makes half the traffic cross-rail.

### G6. W3: MoE dispatch and combine

`moe_expected` (Case 1 §4 W3: 16 attention ranks, 64 experts on 16 expert ranks, top-8, zipf 0
and 1.2). Dispatch and combine are separate A2AV solves.

### G7. W4: concurrent gradient sync as a union

Blocked on P8. 1a and 1c only (Case 1 §4 W4).

### G8. 2a (2 x GB200 4-GPU VM + 2 x DGX H100), W0

Build first:
* `teccl/topologies/hetero_case2_a_{n1,n2,n2t}.topo` per Case 2 §2.3 and §2.5.
  * Old hosts first. Cells of 8, 8, 4, 4.
  * The GB200 module is one `nvswitch` with 4 GPU links at 900 GB/s.
  * N2 leaves are unequal: `leaf_new` has 8 down and 8 or 4 up.
* 18 W0 inputs in the Case 1 format (Case 2 §2.6).
* Check that `round_rate` gives 900 GB/s with port cap 2 (H100) and 1 (GB200).

Bounds (Case 2 §2.4):

| | N1 | N2 | N2t |
|---|---|---|---|
| A2A | 0.40 s | 0.40 s | 0.64 s |
| AG, switch copy | 0.10 s | 0.10 s | 0.10 s |
| AG, no copy | 0.10 s | 0.10 s | 0.16 s |

The binding resource is always on the GB200 side: a GB200 GPU's NIC for A2A, the VM's 200 GB/s
ingress for AG, `leaf_new`'s uplink at N2t. First real test of unequal cells in the Case 1
pipeline: compare against G1 on the same network (same H100 hosts).

### G9. 2a workloads

Proposed in §5; inputs to generate.

### G10. 2c (1 x GB200 NVL72 + 16 x DGX H100, 200 GPUs), W0

Build first:
* `hetero_case2_c_{1,2q,2s}.topo`: one site; two sites with the DCI at 1/4 (18 x 400G); two sites
  at 1/16 (4 x 400G). Each uses 50 us DCI latency and the rail-optimized leaves of Case 2 §4.3.
* Inputs: hierarchical only for AG / RS. Flat A2A LP only if it fits.

Bounds (Case 2 §4.4):

| | 2c-1 | 2c-2, 1/4 | 2c-2, 1/16 |
|---|---|---|---|
| AG, switch copy | 0.48 s | 0.48 s | 0.64 s |
| A2A | 3.84 s | 10.2 s | 46.1 s |

Watch:
* the 72-port crossbar's scheduling time;
* the coarse solve with one 70x-latency link;
* whether the AG schedule actually uses switch copy across the DCI, since 1/16 binds only if it
  does not.

### G11. 2c workloads

Proposed in §5; inputs to generate.

### G12. Baselines

NCCL ring / tree (padded to the largest shard for v-collectives) and ForestColl (AllGather W0 and
W1) on Case 1 N1 and N2t, simulated on the same topologies. Timing comparisons go through the
clean protocol.

## 5. Proposed workloads for Case 2 (to confirm)

| | 2a | 2c |
|---|---|---|
| W0 | yes | yes |
| W1 (shards by HBM) | yes: 186 vs 80 GB, ratio 2.33 | yes: same ratio, at 200 GPUs |
| W2 (prefill new, decode old) | yes: prefill on the GB200 VMs (TP4), decode on the H100 hosts (TP8), so the TP widths differ and the KV mapping is not rail-aligned | yes, and across the DCI in 2c-2 (Splitwise across sites) |
| W3 (attention new, experts old) | yes: 8 attention ranks, 16 expert ranks | yes: 72 attention ranks on the NVL72, experts on the H100 pod |
| W4 (union) | no: AutoHet's balanced replicas do not divide 4-GPU hosts cleanly | no |

## 6. 2b (TODO)

Design proposed in Case 2 §3 and parked 2026-12-25. Before it gets a group:
* decide between leaving the PCIe hosts unfolded and building interior folding (Case 2 §3.3, §6.1);
* settle the RTX PRO 6000 dense BF16 figure;
* check the hierarchical AllGather MILP on a ~42-node coarse graph.
