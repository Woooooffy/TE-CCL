# Heterogeneous clusters: test plan

Status: PLAN 2026-12-25. The run list for Case 1 (`teccl/docs/hetero_case1_design.md`) and Case 2
(`teccl/docs/hetero_case2_design.md`). Each group in §4 is meant to be one session. Order revised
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
| Any demand from a demand file (W1, W2, W3) | P3, rev 4 | built |
| Per-level chunk units, ceil rounding (hierarchical v-collectives) | P5 | built (§11 policy sweep not run) |
| XML for v-collectives (ncclize layout mode, `chunkbytes`) | P4 | built on branch `vcollectives-ncclize` (ed682c1), not merged; W1 lowered and simulated 2026-12-25, see G4 |
| Union demand (W4) | P8 | NOT built: W4 blocked |
| Hierarchy: closed-form crossbar levels, per-cell NVLink rounds | 52e6913 | built |
| Hierarchy: full-mesh hosts (2b's H200 NVL) | mesh_solve.py | built 2026-12-27; other interiors still raise |

## 3. Matrix

H = hierarchical, F = flat. W0 is AG (AllGather MILP), RS (ReduceScatter MILP) and A2A
(AllToAll LP), each H and F.

| group | scenario | networks | workloads | inputs | blocked by |
|---|---|---|---|---|---|
| G1 | 1a | N1, N2, N2t | W0 | 18 built | none |
| G2 | 1b | N1, N2, N2t | W0 | 18 built | none |
| G3 | 1c | N1, N2, N2t | W0 | 18 built | none |
| G4 | 1a, 1b, 1c | all | W1 | 72 built | none |
| G5 | 1a, 1b, 1c | all, N2t focus | W2, W2-tp4 | to generate | P4 for XML |
| G6 | 1a, 1b, 1c | all | W3 dispatch and combine | regenerated 2026-12-27 with sampled loads (`hetero_case1_w3_gen.py`, 54 hierarchical files) | - |
| G7 | 1a, 1c | all | W4 | to generate | P8 |
| G8 | 2a | N1, N2, N2t | W0 | topologies and inputs to build | none |
| G9 | 2a | all | W1; W2, W3 on hold (§5) | W1: 24 built | none |
| G10 | 2c | 2c-1; 2c-2 at DCI 1/4, 1/16 | W0 | topologies and inputs to build | none |
| G11 | 2c | all | W1-W3 (proposed, §5) | to generate | P4 for XML |
| G12 | Case 1 | N1, N2t | W0, W1 | baseline scripts | NCCL ring/tree, ForestColl AG |
| -- | 2b | -- | -- | TODO | design review |

## 4. Groups

### G1. 1a (2 x DGX H100 + 2 x DGX B200), W0

Inputs: `hetero_case1_a_<net>_{hierarchical,flat}_{allgather_milp[_holder],reduce_scatter_milp
[_holder],alltoall}.json`. AG/RS: 1 GB per GPU, epoch = one chunk on a 50 GB/s NIC (0.02 s),
8 epochs. A2A: 1 GB per pair, root epoch 0.04 s.

Hand bounds (1 GB chunks, no latency; corrected 2026-12-25). Each GPU has 24 remote peers; a host
ingests 24 GB through 8 x 50 GB/s.

| | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| A2A | 0.48 s | 0.48 s | 0.64 s | NIC: 24 GB / 50 GB/s. N2t: leaf uplink, 16 x 16 GB / 400 GB/s |
| AG | 0.062 s | 0.062 s | 0.062 s | an H100 GPU's own ingress, 31 GB / (450 + 50) GB/s |
| AG, network part only | 0.06 s | 0.06 s | 0.06 s | host ingress, 24 GB / 400 GB/s |
| RS | 0.062 s | 0.062 s | 0.062 s | the dual: an H100 GPU's own egress |

* Switch copy does not change the AG bound, N2t included. Without copy a chunk need not cross the
  spine twice: one host of the far leaf receives it and relays it to the other through the leaf (3
  epochs of 0.02 s: 16 GB over the spine in epochs 1-2, relays in epochs 2-3). 0.08 s on N2t (32 GB /
  400 GB/s) is only what a schedule with neither copy nor host relay gets.
* RS has no in-network merge: the `.topo` files declare no reducing switch, so it is the dual of the
  no-copy AG.
* Epoch rounding: at the flat MILP's 0.02 s epoch an H100 GPU takes in at most 9 + 1 chunks per
  epoch, so 31 chunks need 4 epochs. Flat AG / RS cannot report less than 0.08 s; compare it with
  the hierarchical makespan only after allowing for that (or rerun flat with a finer epoch).

Known: hierarchical 1a-N1 A2A = 0.48 s (bound), after 52e6913. Intra spans 1-2 fine epochs. Order:
1. hierarchical A2A on N1, N2, N2t (local);
2. hierarchical AG then RS (remote if the MILP runs past minutes);
3. flat A2A (LP, remote);
4. flat AG / RS MILP (remote; SyCCL's 32-GPU flat AG hit the 2 h cap, so record the gap at the
   cap);
5. ncclize and simulate each W0 schedule.

Results, hierarchical, 2026-12-25 (laptop, under 3 s of solve each except N1 AG's 12 s,
link-capacity check clean; N1 AG / RS rerun with the root on the MILP, see below):

| | N1 | N2 | N2t |
|---|---|---|---|
| A2A | 0.4800 s (1.00x) | 0.4844 s (1.01x) | 0.6444 s (1.01x); 8 of its GPUs have an unpinned send |
| AG | 0.0756 s (1.22x) | 0.0756 s | 0.0756 s |
| RS | 0.0778 s (1.25x) | 0.0778 s (1.25x) | 0.0778 s (16 host relays) |

AG's network part is 0.06 s on every network; the rest is the H100 fan-out of the last landing
(7 GB / 450 GB/s = 15.6 ms). N1's root used to take the closed-form crossbar row (direct sends only);
since 2026-12-25 a MILP level whose chunks go to several cells was solved instead, and since
2026-12-27 any level is where direct sends miss the epoch bound or a switch could save traffic by
copying (`hierarchy.solve._closed_form_level`). For AG that is 40 network sends, 32 of them multicast, against 96.
The N2 / N2t AG and RS inputs first failed (no schedule in the
horizon): SLOWEST_LINK on the coarse graph is 0.0025 s, not 0.02 s, because a host's 8 NICs become
one 400 GB/s link. Their root epoch is now pinned at 0.02 s, and all other 1a / 1b / 1c
hierarchical AG and RS inputs likewise (0.02 s and 0.04 s).

What 1a tests: heterogeneity is only inside the hosts (NVLink 450 vs 900, same NIC), so W0's
network bounds equal a homogeneous cluster's, and AG / RS are bound by the H100 hosts' NVLink. Any
gap above the bounds is the NVLink fan-out after the last landing or the solver. The
interesting 1a numbers come in W1 (§G4), where the B200 hosts own 2.25x the data.

### G2. 1b (2 x DGX H200 + 2 x DGX B300), W0

Same inputs pattern, `hetero_case1_b_*`. The B300 NIC is 100 GB/s, twice the H200's.

| | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| A2A | 0.48 s | 0.48 s | 0.64 s | H200 NIC ingress 24 GB / 50 GB/s; N2t old-leaf uplink 8 x 50 GB/s |
| AG | 0.062 s | 0.062 s | 0.062 s | an H200 GPU's own ingress, 31 GB / (450 + 50) GB/s (network part 0.06 s) |

Hierarchical AG / RS on N2 and N2t, 2026-12-25 (root epoch pinned at 0.02 s, see G1): AG 0.0756 s
(1.22x) and RS 0.0778 s (1.25x) on both, and the same on N1. ncclize leaves 4 AG send groups unpinned on each, and 1 RS
group on N2t.

Also the S10 instance: a B300 GPU sending to an H200 GPU has a fast first hop and a slow last hop.
Record predicted vs simulated completion under store-and-forward, first-hop and bottleneck timing.
Case 1 §6.3 is still open: the B300's 800G port on N1, ideal switch vs 2 x 400G breakout.

### G3. 1c (2 x DGX A100 + 2 x DGX H100), W0

`hetero_case1_c_*`. The A100 NIC is 25 GB/s.

| | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| A2A | 0.96 s | 0.96 s | 1.28 s | A100 NIC 24 GB / 25 GB/s; N2t A100-leaf uplink 8 x 25 GB/s |
| AG, copy or host relay | 0.12 s | 0.12 s | 0.12 s | A100 host ingress 24 GB / 200 GB/s |
| AG, neither | 0.12 s | 0.12 s | 0.16 s | not a bound: N2t, 32 GB / 200 GB/s (see G1) |

Known (hierarchical, 52e6913): A2A N1 0.96 s, N2 0.9667 s, N2t 1.2867 s; AG N1 0.1511 s (network
done at 0.12 s; the tail is an H100 host's 14 NVSwitch rounds). 1c is the literature anchor
(Splitwise's pairing), and also an S10 instance (H100 NIC 50 GB/s into A100 NIC 25 GB/s).

Hierarchical AG / RS on N2 and N2t, 2026-12-25 (root epoch pinned at 0.04 s, see G1): AG 0.1444 s
on N2 (1.20x) and 0.1511 s on N2t (1.26x); RS 0.1467 s (1.22x) and 0.1544 s (1.29x). N1: AG 0.1511 s,
RS 0.1500 s (1.25x). ncclize leaves 4
AG send groups unpinned on each, and 1 RS group on N2t.

### G4. W1: FSDP AllGatherV / ReduceScatterV, 1a, 1b, 1c

Demand files `teccl/demands/hetero_case1_*_w1_*.json`: one 1.71 GB layer sharded by
HBM (Case 1 §4 W1 table). Size sweep x0.25 .. x4. N1 expectations are in
Case 1 §4 (1a 3.6 ms ingress bound vs 4.4 ms without relay; 1b 3.6 ms; 1c 6.4 ms). Until P4,
record solve results only.

Inputs (72) written by `python -m teccl.examples.hetero_case1_w1_gen`; per setup AllGatherV with and
without copies at the network switches, and ReduceScatterV as the reversal of each
(`dual_schedule_file`, no solve): the first merges at the network switches too
(`reducing_switch_indices`), the second at GPUs only. NVSwitches never copy or reduce. Shards 1a 32.9 /
74.0, 1b 35.1 / 71.7, 1c 53.4 / 53.4 MB (1c is uniform).

Results 2026-12-25, laptop. All 72 schedules pass `teccl/examples/hetero_case1_w1_check.py`, a replay
that does not use the solver's code. Milliseconds; "bound" is host ingress on the old hosts, the same
on every network.

| | bound | network phase, hier. | hierarchical | flat |
|---|---|---|---|---|
| 1a | 3.617 | 3.617 | 4.086 (1.13x) | 4.439 (1.23x) |
| 1b | 3.573 | 3.587 | 4.052 (1.13x) | 4.305 (1.21x) |
| 1c | 6.413 | 6.413 | 7.16-7.41 (1.12-1.16x) | 8.550 (1.33x) |

1a, 1b and flat are the same on every network, with and without in-network support, AG and RS. 1c
hierarchical, ms:

| 1c | AG copy | AG no copy | RS in-network | RS GPUs only |
|---|---|---|---|---|
| N1 | 7.161 | 7.410 | 7.161 | 7.410 |
| N2 | 7.321 | 7.321 | 7.256 | 7.214 |
| N2t | 7.161 | 7.410 | 7.161 | 7.410 |

* In-network copy or reduction does not change the 1a / 1b makespan; on 1c it is 3.4 % faster on N1
  and N2t and level or 0.6 % slower on N2. All of that is in the NVLink tail: the network phase is
  the same. What it saves is bytes over network links (hierarchical, GB, both directions, without ->
  with): N1 10.3 -> 6.9-7.0, N2 16.3-17.2 -> 10.5-10.6, N2t 15.3-15.5 -> 10.5; and host relays, which
  the no-copy schedules need on 1a everywhere and on 1b / 1c only at N2t.
* Flat is optimal on its own grid (1a / 1b 6 epochs, 1c 4): the old hosts' NICs are full for 5 (3)
  epochs and the last arrivals still have to be fanned out. The grid is coarse (one 36-53 MB chunk per
  epoch), so flat is not a lower bound on hierarchical. Its traffic was not minimized.
* The hierarchical coarse solves meet their floor and the network phase meets the bound (1b: 0.4 %
  padding). The rest is the NVLink fan-out of the last root epoch's arrivals, at least
  7 x E x NIC / NVLink = 0.469 / 0.465 / 0.748 ms; 1a, 1b and four of the twelve 1c schedules are at
  exactly that, the other 1c ones up to 0.25 ms over it (not traced).
* E (0.603 / 0.598 / 1.283 ms) cannot go below a host's fan-out of its own shards (0.58 / 0.56 /
  1.25 ms), all of which runs under the first epoch. The first inputs had E = 0.658 / 0.718 / 1.603
  with 3x / 3x / 5x larger chunks and gave 4.457 / 4.145 / 7.35-7.66 ms.
* 6-13 s per AllGatherV run, 4-7 s per reversal. 1a's ReduceScatterV solved directly
  (`*_hierarchical_w1_reduce_scatterv_milp.json`) takes the same time as the reversal.
* Six finer flat probes (N1: half the epoch on 1a / 1b, half the chunk on 1c) did not finish in 75 s:
  for the remote.
* Four AllGatherV schedules have 1-2 send groups not pinned by a pacing gate, the other 14 none.

**Lowering (2026-12-25, branch `vcollectives-ncclize` ed682c1).** The 36 hierarchical W1 schedules plus
the W0 ones on disk (18 AG / RS, 5 A2A: 1a on all networks, 1b / 1c on N1), XML in `xml/hetero_case1/`.
54 of 59 lower; 5 ReduceScatters on N2t (1a / 1b / 1c GPU-only, 1c in-network, 1c W0) crash in
`port_split._refuse` (StopIteration): the greedy cable packing fails on left-shifted starts. Repacking the
failed link in start order (scratch patch, `patched_packing/`) lowers all 5. All 59 pass
`verify_ncclize`, and a separate discrete-event simulation finds no data error or deadlock in any.

Simulated / planned makespan (zero latency, max-min fair links, one operation at a time per
threadblock, `remotedep` honoured; "stock" ignores it):

| | simulated / planned | stock | with left shift off |
|---|---|---|---|
| W1 AllGatherV, copy and no copy | 1.00-1.02 | 1.00-1.16 | -- |
| W1 ReduceScatterV, in-network | 1.59-2.40 | 1.59-2.39 | 1.00-1.08 |
| W1 ReduceScatterV, GPUs only | 2.04-4.88 | 2.04-4.88 | 1.03-1.35 |
| W0 AllToAll | 1.00 | 1.00 | -- |
| W0 AllGather | 1.00-1.01 | 1.00-1.79 | -- |
| W0 ReduceScatter 1a / 1b / 1c | 1.00 / 1.25-1.31 / 1.27-1.37 | 1.19-1.70 | 1.21-1.55 |

* W1 RS: the left shift staggered starts, so sends of one connection that share the link at 1/11, 1/10 or
  1/12 of its rate (1a / 1b / 1c) overlapped without starting together. `_widen_rates_for_tb_serialization`
  sums rates only within one epoch, so the threadblock ran them one after another at that rate.
  `"left_shift": false` avoids it at 0-1.5 % planned makespan, and packs without the patch;
  `--max-steps-per-tb` 4 / 16 does not (1.6-2.7).
* **Fixed 2026-12-26: the left shift moves the sends of one connection as a group** (`teccl/retime.py`).
  The 18 W1 RS schedules and their XML are regenerated: same planned makespans, no staggered overlap, all
  pass `verify_ncclize`, and the longest threadblock's send time drops from 1.8-29.5 ms to 1.2-6.4 ms,
  below the plan. The W1 RS rows of the table above are from BEFORE this fix; the new XML has not been
  simulated. Superseded by the next bullet for the N2t crashes.
* **Current set, 2026-12-26** (branch `grouped-left-shift` merged with main 4aaef55, so the exact port split
  and the grouped shift together): `xml/hetero_case1/` holds 63 XMLs, 1a / 1b / 1c x N1 / N2 / N2t x W1 AG
  (`ag_copy`, `ag_nocopy`), W1 RS (`rs_innet`, `rs_gpu`) and W0 (`a2a_w0`, `ag_w0`, `rs_w0`). All 63 lower
  and pass `verify_ncclize`; not simulated yet. `patched_packing/` and `w1_rs_no_left_shift/` are gone. The
  four missing W0 AllToAlls were solved: 1b 0.4844 s (N2) and 0.6444 s (N2t), 1c 0.9667 s and 1.2867 s.
* What is left without the shift: the first network sends wait only for their data, which arrives
  early, so they fire early (0.04 for 0.47 ms on 1a) and links are asked for up to 2x their rate.
* W0 RS on 1b / 1c: NVLink sends carry no rate or order, so a GPU's 7 start together, share the link and
  the first lands at 15.6 instead of 2.2 ms; the network sends behind them start late and collide (3x).
  Keep the shift on here: off is worse on 7 of 9 and no real help on the other two.

### G5. W2 / W2-tp4: KV-cache transfer, prefill on new hosts, decode on old

A demand file per variant, not generated yet (Case 1 §4 W2). The taper test: on N2 every byte crosses the spine, so
compare N2 against N2t. W2-tp4 makes half the traffic cross-rail.

### G6. W3: MoE dispatch and combine

Demand files `teccl/demands/hetero_case1_w3_*.json` (Case 1 §4 W3: 16 attention ranks, 64 experts on 16 expert ranks, top-8,
popularity 0, 0.4 and 0.8). Dispatch and combine are separate A2AV solves.

**Status.** The loads changed on 2026-12-27 to sampled ones (`teccl/docs/moe_workloads.md` §8), so all 54 runs
are to be done. Four were tried on the laptop (15-35 s each, all pass `verify_ncclize`):

| run | makespan, ms | bound, ms | ratio |
|---|---|---|---|
| 1a N1 dispatch even | 11.41 | 10.75 | 1.06 |
| 1a N1 dispatch pop08 | 12.08 | 11.33 | 1.07 |
| 1a N2 combine pop04 | 11.41 | 11.06 | 1.03 |
| 1a N2t combine pop08 | 22.15 | 21.47 (spine) | 1.03 |

A root epoch is 0.67 ms, 6 % of the N1 bound, so one extra epoch explains most of the gap.

**Earlier loads, for reference** (`z12_*` files, removed; in git before 2026-12-27).
Hierarchical on 1a, 2026-12-27 (laptop, 1-2 min per skewed case; all 18 pass `verify_ncclize`). Makespan
over the fluid optimum (relaying allowed, no latency or epoch rounding: 10.74 / 15.11 / 18.42 ms for even /
spread / packed on N1 and N2, 21.47 ms for all three on N2t), dispatch / combine:

| load | N1 | N2 | N2t |
|---|---|---|---|
| even | 1.000 / 1.000 | 1.001 / 1.001 | 1.001 / 1.000 |
| zipf 1.2 spread | 1.022 / 1.022 | 1.023 / 1.022 | 1.031 / 1.031 |
| zipf 1.2 packed | 1.024 / 1.020 | 1.023 / 1.020 | 1.034 / 1.031 |

Flat was 1.00-1.07x on the same cases, and its inputs were removed: none of its 12 skewed 1a schedules lowered to XML (the LP splits
chunks into fractions ncclize refuses). Two fixes got hierarchical here: the N1 root is solved when direct
sends miss the epoch bound (they took 1.7x and 3.4x), and hand-offs that do not fit under the first root
epoch are spread over later ones (combine packed did not run at all; combine spread needed a doubled epoch).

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
| AG, copy or host relay | 0.10 s | 0.10 s | 0.10 s |
| AG, neither (not a bound, see G1) | 0.10 s | 0.10 s | 0.16 s |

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

W1 only for now (2026-12-27); W3 is being reworked and W2 waits. Inputs (24) written by
`python -m teccl.examples.hetero_case2_w1_gen`, described with their bounds and first results in Case 2
§2.7. Replay the schedules with `python teccl/examples/hetero_case1_w1_check.py 2a`.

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
* ~~fold the PCIe hosts or not~~: H200 NVL folds, RTX PRO does not (decided 2026-12-27, Case 2 §3.3);
* settle the RTX PRO 6000 dense BF16 figure;
* ~~topologies~~: built 2026-12-27, trial W0 results in Case 2 §3.4;
* AllGather MILP: N1 (34 nodes) finds a schedule in 45 s, unproven; N2 and N2t not tried yet.
