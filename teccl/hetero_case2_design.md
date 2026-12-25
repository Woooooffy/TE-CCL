# Heterogeneous Case 2: mixed GPU generations AND mixed GPU counts per host

Status: DESIGN 2026-12-25. 2a decided; 2c decided at 200 GPUs (§4); 2b proposed and parked as
TODO (§3). Nothing built. Run list: `teccl/hetero_test_plan.md`.
Companion to `teccl/hetero_case1_design.md` (same rate conventions, same workloads W0-W4, same
hierarchy fixes); read that first.

## 1. Purpose

Case 1 holds the GPU count per host fixed, so every cell of the coarse graph has 8 GPUs and only
the rates differ. Case 2 makes the cells unequal, as in Zorse's clusters (Zorse Table 4), where the
newer GPUs come in small allocations next to a larger pool of older 8-GPU hosts. That gives the
coarse level an asymmetric graph (cells of different sizes and egress) and the bottom level
crossbars of different sizes, which no Case 1 topology has.

Each scenario is the current-hardware equivalent of one Zorse cluster:

| | Zorse original (2024 cloud hardware) | Ours |
|---|---|---|
| 2a | Cluster A, Azure: 2 VMs x 2 H100 NVL + 2 VMs x 8 A100 80GB (20 GPUs) | 2 x GB200 4-GPU VM + 2 x DGX H100 (24 GPUs), §2 |
| 2b | Cluster B, AWS: 1 x 8 A100, 2 x 8 A10G, 2 x 8 V100, 3 x 8 T4 (64 GPUs, 4 host interiors) | 1 x DGX B200 + 2 x DGX H100 + 2 x RTX PRO 6000 Server + 2 x 4-GPU H200 NVL server (48 GPUs, 4 interiors), §3 |
| 2c | Cluster C, AWS, two regions: 2 x 8 A10G, 2 x 8 V100, 12 x 8 T4 (128 GPUs) | 1 x GB200 NVL72 rack + 16 x DGX H100 (200 GPUs), one site and two sites, §4 |

What each one adds over the last: 2a unequal cells (4 vs 8 GPUs) on otherwise uniform hardware;
2b unequal host INTERIORS (NVSwitch, NVLink-bridge mesh, PCIe through the NIC), where some
in-host traffic has to leave the host; 2c scale, rail mismatch and a link between sites.

## 2. Scenario 2a: 2 x GB200 VM + 2 x DGX H100

### 2.1 Why not Zorse's literal Cluster A (decided 2026-12-25)

Zorse's new pool is Azure NCads H100 v5: 2 H100 NVL PCIe cards on an NVLink bridge, and 80 Gbps
frontend Ethernet per VM with no RDMA and no InfiniBand. Nobody trains over a non-RDMA frontend
network today, so we do not reproduce it. No 2-GPU Blackwell product exists (AWS P6-B200 and GCP
A4 come only with 8 GPUs). The smallest Blackwell allocation sold is a 4-GPU GB200 VM (Azure ND
GB200 v6, CoreWeave gb200-4x), so the new pool is two of those. GB300 (ND GB300 v6, 800G per GPU)
was considered and dropped: its 4 x 800G host network equals a DGX H100's 8 x 400G, which removes
the per-host inversion of §2.4.

### 2.2 Hosts

All rates per direction; compute dense BF16.

| | GB200 VM (Azure ND GB200 v6) | DGX H100 |
|---|---|---|
| count | 2 (srv2, srv3) | 2 (srv0, srv1) |
| GPUs per host | 4 Blackwell (+ 2 Grace) | 8 H100 |
| compute per GPU | 2,500 TF | 989 TF |
| memory per GPU | 186 GB HBM3e | 80 GB |
| NVLink per GPU | 900 GB/s (NVLink 5, 1.8 TB/s total) | 450 GB/s (NVLink 4) |
| in-host fabric | the rack's NVLink switch trays, one NVLink partition per VM (§2.5) | 4 NVSwitch chips |
| NIC per GPU | 1 x ConnectX-7, 400G NDR InfiniBand = 50 GB/s | 1 x ConnectX-7, 400G NDR = 50 GB/s |
| network per host | 4 x 50 = 200 GB/s | 8 x 50 = 400 GB/s |

Sources: Azure ND GB200 v6 size page (4 Blackwell GPUs, 2 Grace) and Azure blog (400 Gb/s per
GPU, 1.6 Tb/s per VM; the size page's "4 x 400 GB/s" is a unit typo); NVIDIA GB200 NVL72 page
(360 PF FP16/BF16 per 72 GPUs is the sparse figure, so 2.5 PF dense per GPU; 186 GB per GPU);
DGX SuperPOD GB200 reference architecture (compute tray = 4 x CX-7 NDR for the compute fabric,
2 x BlueField-3 for storage/management, compute fabric on QM9700); DGX H100 as in Case 1 §2.

The H100 pool's compute share is 16 x 989 / (16 x 989 + 8 x 2,500) = 44%, which passes the
Case 1 plausibility test (older pool >= ~20%).

### 2.3 Networks

Every NIC is 400G NDR, so the fabric is one QM9700 class (64 x NDR 400G ports) throughout. The
heterogeneity is in the host shapes, not the port rates. Same three networks as Case 1, so a
2a result can be read against the same network on 1a (same H100 hosts, B200 replaced by smaller
GB200 VMs).

**N1. One shared switch.** All 24 NICs on one QM9700 (24 of 64 ports used).

**N2. One leaf per pool, joined by a spine.** The pools were bought separately, so each sits on its
own leaf; both leaves reach one spine. Unlike Case 1 the two leaves are unequal:

| | downlinks | uplinks, non-blocking (`n2`) | uplinks, 2:1 (`n2t`) |
|---|---|---|---|
| `leaf_old` (srv0, srv1) | 16 x 400G | 16 x 400G = 800 GB/s | 8 x 400G = 400 GB/s |
| `leaf_new` (srv2, srv3) | 8 x 400G | 8 x 400G = 400 GB/s | 4 x 400G = 200 GB/s |

The taper is per leaf (half its downlinks), the Case 1 rule. So at 2:1 the new pool's leaf has only
200 GB/s to the rest of the cluster, half of the old leaf's.

**Not built: rail-optimized.** Both SuperPOD reference architectures (H100 and GB200) are
rail-optimized, and the rail counts differ (8 NICs per DGX H100, 4 per GB200 tray). That mismatch,
with rails 4-7 holding only H100 GPUs, is a Case 2 feature worth having, but with 4 hosts it means
8 leaves with 2-4 ports used each, which nobody builds. It belongs in 2c (large scale).

**Assumption: one InfiniBand fabric across both pools.** On Azure, ND H100 v5 and ND GB200 v6 are
separate VM families and nothing published says they share a fabric. 2a models an operator (or a
neocloud) running both on one NDR fabric, stated as the deployment assumption, the way Case 1's
networks are our own choice.

### 2.4 What 2a tests, and its W0 lower bounds

Per GPU the pools have the same NIC; per host the GB200 VM has half the network and 1.26x the
compute (10.0 PF vs 7.9 PF), so 2.5x the compute per GB/s of host network. Any workload that
shards by compute (W1) puts more bytes on the hosts with less egress. Zorse's Cluster A had the
same inversion, about 16x (1,978 TF on 10 GB/s vs 2,496 TF on 200 GB/s).

Hand-computed lower bounds for W0 (1 GB chunks, network only, no latency; NVLink never binds at
these rates). Remote peers: an H100 GPU has 16 (8 + 8), a GB200 GPU 20 (16 + 4).

| W0 | N1 | N2 | N2t | binding resource |
|---|---|---|---|---|
| AllToAll, 1 GB per pair | 0.40 s | 0.40 s | **0.64 s** | GB200 GPU NIC: 20 GB / 50 GB/s; N2t: `leaf_new` uplink, 8 x 16 GB / 200 GB/s |
| AllGather, switch copy | 0.10 s | 0.10 s | 0.10 s | GB200 VM ingress: 20 GB / 200 GB/s (H100 host: 0.04 s) |
| AllGather, no copy | 0.10 s | 0.10 s | **0.16 s** | N2t: each H100 chunk enters `leaf_new` twice, 32 GB / 200 GB/s |

ReduceScatter mirrors AllGather. So the taper binds AllToAll always and AllGather only without
switch copy, and in every case the binding resource is on the new pool's side.

Not served by 2a: S10 (first hop vs slowest link). All NICs are 400G, so no path has a slow last
hop; 1b and 1c remain the S10 instances.

### 2.5 Modelling choices

* **Each GB200 VM is its own 4-GPU NVLink island.** In an NVL72 rack every GPU's NVLinks go to the
  rack's NVLink switch trays; the default is one 72-GPU partition, and administrators can split it
  so that trays in different partitions cannot reach each other over NVLink (NVIDIA Mission
  Control, NVLink partition management). A tenant with two VMs in separate partitions or racks
  gets two islands that meet only over InfiniBand. Modelled as one `nvswitch` node per VM with 4
  GPU links at 900 GB/s. Unverified: that one tray is the smallest partition. If both VMs share a
  partition they are one 8-GPU island and 2a collapses to equal cell sizes, so that variant is not
  built.
* **The NIC is the GPU's own link**, as in Case 1 and rail256: no separate NIC or PCIe node. (In
  the GB200 tray the CX-7s are not one per GPU by construction, but there are 4 of them for 4
  GPUs, and the PCIe leg does not bind at 400G.)
* **Numbering:** old hosts first, srv0, srv1 = DGX H100 (GPUs 0-15), srv2, srv3 = GB200 VM
  (GPUs 16-23). Cells of 8, 8, 4, 4. The hierarchy already handles unequal cells
  (HeteroTaperedCluster, 4/4/6 GPUs).
* **Round rate:** the per-cell NVLink rounds of Case 1 §7 B1 give a 900 GB/s round, port cap 2 on
  the H100 cells and 1 on the GB200 cells, the same as 1a.
* **Latency** 700 ns on every link.

### 2.6 Files (to build)

`teccl/topologies/hetero_case2_a_{n1,n2,n2t}.topo`, and W0 inputs as in Case 1 §3:
`teccl/examples/sample_inputs/hetero_case2_a_<net>_{hierarchical,flat}_{allgather_milp[_holder],
reduce_scatter_milp[_holder],alltoall}.json` (18). Epochs: AllGather / ReduceScatter SLOWEST_LINK
(one 1 GB chunk at 50 GB/s = 0.02 s, so the N1 bound is 5 epochs) with 8 epochs; AllToAll root
epoch pinned so the N1 bound is a whole number of epochs (0.04 s gives 10).

## 3. Scenario 2b: four host interiors on one Ethernet fabric (proposed)

### 3.1 Idea

Zorse's Cluster B has four GPU types whose hosts differ inside: NVSwitch (A100), NVLink hybrid
cube-mesh (V100) and PCIe only (A10G, T4). The current equivalent is an enterprise cluster that
mixes training DGX hosts with NVIDIA's PCIe inference servers, the Enterprise Reference
Architecture (Enterprise RA) "PCIe Optimized" patterns (2-8-5 and 2-4-3: CPUs-GPUs-NICs). The
Enterprise RAs specify a Spectrum-X Ethernet fabric (RoCE), so 2b is the Ethernet counterpart of
2a's InfiniBand. A 4-GPU host keeps the unequal counts.

### 3.2 Hosts

All rates per direction; compute dense BF16.

| | DGX B200 | DGX H100 | RTX PRO 6000 Server (MGX, ConnectX-8) | H200 NVL server, 2-4-3 |
|---|---|---|---|---|
| count | 1 (srv0) | 2 (srv1, srv2) | 2 (srv3, srv4) | 2 (srv5, srv6) |
| GPUs | 8 | 8 | 8 RTX PRO 6000 Blackwell Server Edition | 4 H200 NVL |
| compute per GPU | 2,250 TF | 989 TF | ~500 TF (†) | 835 TF (‡) |
| memory per GPU | 180 GB | 80 GB | 96 GB GDDR7 | 141 GB HBM3e |
| GPU-to-GPU in host | NVSwitch, 900 GB/s | NVSwitch, 450 GB/s | PCIe only: same CX-8 through its PCIe switch (Gen5 x16, ~64 GB/s); different CX-8 **through the network** | 4-way NVLink bridge: full mesh, 150 GB/s per pair (§) |
| network | 8 x CX-7 400G, one per GPU | 8 x CX-7 400G, one per GPU | 4 x CX-8 800G, each shared by 2 GPUs (50 GB/s per GPU) | 2 x 400G SuperNIC, each shared by 2 GPUs over PCIe (25 GB/s per GPU) |
| network per host | 400 GB/s | 400 GB/s | 400 GB/s | 100 GB/s |

Sources:
* RTX PRO Server: NVIDIA's ConnectX-8 PCIe Gen6 blog (May 2025). CX-8 integrates a 48-lane PCIe
  Gen6 switch and 800 Gb/s networking. The server has up to 8 RTX PRO 6000 at a 2:1 GPU-to-NIC
  ratio, "up to 400 Gb/s of network bandwidth per" GPU. For GPUs on different CPU sockets, "NCCL
  routes all traffic directly through the network", at up to 50 GB/s per GPU.
* H200 NVL: NVIDIA's H200 NVL Enterprise RA blog (Dec 2024). 141 GB. The 2-way bridge gives
  900 GB/s; the 4-way bridge gives 1.8 TB/s and a 564 GB pool. The Enterprise RA recommends "a
  dedicated BlueField-3 SuperNIC with a 400 [Gb/s] connection for every two H200 NVL GPUs" on
  Spectrum-X, and notes NCCL "benefits from rail-optimized topology designs".
* 2-4-3-200: NVIDIA Enterprise RA white paper. 2 CPUs, 4 GPUs, 3 NICs (1 north-south, 2
  east-west), 200 GbE east-west per GPU.
* DGX B200 compute: DGX B200's 72 PF FP8 (sparse) over 8 GPUs gives 2.25 PF dense BF16.

Derived, not published as such:
* † NVIDIA lists "1 PFLOP" FP16/BF16 for the RTX PRO 6000 Server Edition without saying whether
  it is dense. NVIDIA's other Blackwell figures include sparsity, so ~500 TF dense is assumed.
  A third-party sheet says 1,000 dense. This only moves the compute shares (§3.5).
* ‡ NVIDIA's H200 table gives TF32 989 TF (SXM) and 835 TF (NVL), both with sparsity. The same
  ratio puts NVL dense BF16 at 835 TF.
* § A 4-way bridge's 1.8 TB/s is 36 NVLink 4 links x 50 GB/s, i.e. each GPU's 18 links split 6 per
  peer: 300 GB/s per pair, 150 GB/s per direction.
* The RTX PRO 6000's PCIe Gen5 x16 host interface is from general knowledge. The CX-8 blog only
  says Gen6 would double peer-to-peer.

### 3.3 Modelling the PCIe hosts

* **What the hierarchy can fold.** A host folds into one coarse node only if it passes two rules:
  * R1 (`dsl_topology.py`, the external-switch assert): every link leaving a cell starts at a GPU,
    because the coarse graph's edges are owned by boundary GPUs.
  * R2 (`solve._solve_base`): the cell's interior is a crossbar (one switch, every GPU on it, no
    GPU-GPU link) or a ring. Anything else raises `NotImplementedError`, because no formulation
    runs on a cell's interior yet.
* **Neither PCIe host passes.**
  * RTX PRO server: the CX-8 is both the pair's PCIe switch and its NIC, so it holds the leaf port.
    A cell around one pair is a crossbar (passes R2) but fails R1. Moving the CX-8 out of the cell,
    the SyCCL way, leaves two GPUs with nothing between them. The whole server fails R1, and its
    four pairs are not even connected inside the server.
  * H200 NVL host: with its NICs outside the cell it passes R1, but a 4-clique of direct NVLink
    links with no switch is neither a crossbar nor a ring (fails R2).
* **So their GPUs are not cells.** They sit at the coarse level as individual GPUs, as
  `syccl_a100_32gpu.topo` already places its shared NICs (`type=pcie`, outside the cell). The DGX
  hosts stay cells.
* **Coarse graph size.** The coarse graph then has 3 DGX cells, 24 PCIe-host GPUs, 12 NIC nodes and
  the switches, about 42 nodes. That is the scalability risk of 2b's hierarchical AllGather MILP.
* **RTX PRO server.** Per CX-8, one `pcie` node.
  * Two GPU links at 64 GB/s, one 800G port to the leaf.
  * No link between CX-8s: cross-pair traffic goes CX-8 -> leaf -> CX-8, as NCCL does on this
    server.
  * The path through the CPU root complex is left out, since NCCL does not use it.
* **H200 NVL server.**
  * Six GPU-GPU links at 150 GB/s.
  * Two `pcie` NIC nodes, each with two GPU links at 64 GB/s (Gen5 x16) and one 400G port.
* **Switch copy.** `pcie` nodes are not programmable switches, so they never copy (memory
  `switch_copy_programmable_only`).

### 3.4 Networks

The ports are 28 x 400G (DGX and H200 NVL) and 8 x 800G (CX-8), 17.6 Tb/s in all. One Spectrum-4
SN5600 (64 x 800G, or 128 x 400G by breakout) holds them.

**N1. One SN5600.** All ports on one switch.

**N2. Training leaf and inference leaf, joined by a spine.** The DGX hosts were bought as a
training pod and the PCIe servers as an inference pod.

| | downlinks | uplinks, non-blocking | uplinks, 2:1 |
|---|---|---|---|
| `leaf_train` (DGX B200, 2 x DGX H100) | 24 x 400G = 1,200 GB/s | 1,200 GB/s | 600 GB/s |
| `leaf_infer` (2 x RTX PRO, 2 x H200 NVL) | 8 x 800G + 4 x 400G = 1,000 GB/s | 1,000 GB/s | 500 GB/s |

An RTX PRO server's cross-pair traffic stays inside `leaf_infer` (one leaf hop) in both
networks. Rail-optimized is again too small to build at 36 ports.

**Assumption: one Spectrum-X fabric.** The PCIe servers' Enterprise RAs specify Spectrum-X, while
the DGX SuperPOD reference architectures specify InfiniBand. DGX's CX-7s also run Ethernet, so 2b
puts everything on Spectrum-X, stated as the deployment.

### 3.5 What 2b tests, and its W0 lower bounds

The binding resource moves inside the host. For the RTX PRO server it is a GPU's own PCIe link;
for the H200 NVL server it is the two shared NICs. Neither depends on the network.

Hand-computed lower bounds (1 GB chunks, network and PCIe only, no latency):

| W0 | bound | binding resource |
|---|---|---|
| AllGather | ~0.73 s | RTX PRO GPU's PCIe link: 47 GB in at 64 GB/s (the CX-8 cannot copy, so a pair-mate's relay also lands on that link). Next: H200 NVL host 0.44 s (44 GB over 100 GB/s), DGX 0.10 s |
| AllToAll, 1 GB per pair | 1.76 s | H200 NVL host NICs: 4 x 44 GB over 100 GB/s. Next: RTX PRO CX-8 port 0.92 s, DGX H100 NIC 0.80 s |

The tapered N2 does not bind at these bounds; it would under a workload that concentrates traffic
across the training/inference boundary (W2, W3).

Compute shares with † at 500 TF: DGX B200 37%, DGX H100 33%, RTX PRO 16%, H200 NVL 14%. Zorse's
Cluster B is 31 / 25 / 25 / 19%, so the smallest pool is comparable.

## 4. Scenario 2c: a GB200 NVL72 rack next to a DGX H100 pod, at scale (proposed)

### 4.1 Idea

Zorse's Cluster C is its largest (128 GPUs, two regions, mostly the weakest GPU). At scale today
the uneven count comes from the NVLink domain itself, not the host. A GB200 NVL72 rack is one
72-GPU NVLink domain, next to a DGX H100 pod's 8-GPU domains.

The two-site variant also has a physical reason: GB200 NVL72 is liquid-cooled, so a new rack often
lands in a new hall or building while the air-cooled DGX H100 pod stays where it is. PDD (2026),
H100 and H200 nodes in different datacenters, is the literature anchor for training across sites.

Scale: 1 rack (72 GPUs) + 16 DGX H100 (128 GPUs, half a SuperPOD scalable unit) = 200 GPUs
(decided; Zorse's largest is 128).

The H100 pool is 16 hosts = 128 GPUs, so it is not a remnant:

| | GB200 NVL72 (72 GPUs) | 16 x DGX H100 (128 GPUs) | H100 share |
|---|---|---|---|
| compute, dense BF16 | 72 x 2.5 PF = 180 PF | 128 x 0.989 PF = 127 PF | 41% |
| memory capacity | 72 x 186 GB = 13.4 TB | 128 x 80 GB = 10.2 TB | 43% |
| memory bandwidth | 72 x 8 TB/s = 576 TB/s | 128 x 3.35 TB/s = 429 TB/s | 43% |
| network | 3.6 TB/s | 6.4 TB/s | 64% |

The older pool is far above the ~20% threshold below which an operator would drop it.

### 4.2 Hosts

| | GB200 NVL72 rack | DGX H100 (as Case 1) |
|---|---|---|
| NVLink domain | 72 B200-class GPUs. Each GPU has one NVLink 5 link to each of the rack's 18 NVLink switch chips (9 switch trays), 1.8 TB/s total, 900 GB/s per direction | 8 GPUs, NVSwitch, 450 GB/s |
| network | 18 compute trays x 4 CX-7 400G NDR = 72 NICs, one per GPU, 3.6 TB/s per rack | 8 x CX-7 400G, 400 GB/s per host |
| cell | one 72-port crossbar (`nvswitch` node) | one 8-port crossbar |

Sources: DGX SuperPOD GB200 reference architecture, "Network Fabrics" (the NVLink switch chip
wiring is quoted from it); GB200 NVL72 product page for compute and memory (as §2.2).

### 4.3 Networks

**2c-1, one site, rail-optimized, non-blocking.** This builds both reference architectures and
joins them at the spine.
* **GB200 side**, from the GB200 reference architecture's compute fabric:
  * Each rack is "rail-aligned", with 4 rails because there are 4 GPUs per compute tray.
  * The SU has one leaf per (rack, rail), so this rack has 4 leaves with 18 trays each.
  * "Traffic between different compute racks, or between different rails, traverses the spine
    layer."
* **H100 side**, from the DGX H100 reference architecture: rail-optimized, 8 rails, so 8 leaves
  with 16 hosts each. The one-leaf-per-rail count is taken from the reference architecture's
  structure; this session did not confirm it against its text.
* **Spine.** One non-blocking spine, written as one switch node with cable bundles equal to each
  leaf's downlinks (Case 1 convention). The real spine is several QM9700s.
* **The rail mismatch.** GB200 rail r and H100 rail g never share a leaf, so every
  cross-generation byte crosses the spine. rail256 has no such case.

**2c-2, two sites.** The same two halves, the rack in site A and the H100 pod in site B. The two
spines are joined by a data-center interconnect (DCI) bundle.
* **Latency.** 50 us: 10 km of fiber at ~5 us/km, the distance NVIDIA used for its Spectrum-XGS
  multi-site NCCL tests.
* **Bandwidth.** No published per-cluster figure was found; StreamRL's 80 Gbps cross-datacenter
  link is the thin extreme and only works for weight sync. So it is a swept knob, as a fraction of
  the smaller site's injection (3.6 TB/s):
  * 1/4: 900 GB/s, 18 x 400G.
  * 1/16: 225 GB/s, 4.5 x 400G, rounded to 4 cables, 200 GB/s.

### 4.4 W0 lower bounds (1 GB chunks, network only, no latency)

* An H100 GPU has 192 remote peers; a GB200 GPU has 128 (its other 71 are on NVLink).
* Host ingress for AllGather:
  * DGX H100: 192 GB over 400 GB/s = 0.48 s.
  * GB200 rack: 128 GB over 3.6 TB/s = 0.036 s.

| W0 | 2c-1 | 2c-2, DCI 1/4 | 2c-2, DCI 1/16 (4 cables) |
|---|---|---|---|
| AllGather, switch copy | 0.48 s (DGX H100 ingress) | 0.48 s (DCI: 128 GB / 900 GB/s = 0.14 s) | **0.64 s** (DCI: 128 GB / 200 GB/s) |
| AllToAll, 1 GB per pair | 3.84 s (H100 NIC, 192 GB / 50 GB/s) | **10.2 s** (DCI: 72 x 128 GB / 900 GB/s) | **46.1 s** (DCI) |

So AllToAll is DCI-bound at both tapers and AllGather only at 1/16. The bottleneck flips sides:
in 2c-1 it is the H100 pod, opposite to 2a, where it is the new pool.

### 4.5 Modelling choices and risks

* **Round rate.** As in 1a: 900 GB/s, port cap 2 on the H100 cells and 1 on the NVL72 cell. The
  72-port crossbar is the largest bottom cell so far; the closed form has no size limit, but its
  colouring cost on 72 ports is untested.
* **Mixed latencies.** 700 ns everywhere except the 50 us DCI. The SyCCL topologies already mix
  us-scale latencies, so this is not new, but it is the first latency 70x the rest.
* **Coarse graph.** 17 cells, 12 leaves and 1-2 spines, about rail256's size.
* **Flat solves at 200 GPUs** are out of reach for the AllGather MILP. 2c is hierarchical-only,
  plus flat LP for AllToAll where it fits.

## 5. Infrastructure each scenario needs

| | new topology features | known gaps it touches |
|---|---|---|
| 2a | unequal crossbar cells (4, 8) | none known |
| 2b | PCIe hosts left unfolded (GPUs at the coarse level), shared `pcie` NICs, NVLink mesh, a CX-8 that is NIC and PCIe switch | coarse graph ~42 nodes for the AllGather MILP; a cell formulation solve (the `NotImplementedError` in `_solve_base`) would let these hosts fold instead |
| 2c | 72-port crossbar cell, rail mismatch, 50 us DCI link | 72-port colouring cost; flat solves infeasible |

## 6. Open decisions

1. 2b: the PCIe hosts as unfolded GPUs (needs nothing new), or build the cell formulation solve
   so they fold.
2. ~~2c size~~ DECIDED 2026-12-25: 200 GPUs (1 rack + 16 DGX H100). Zorse's largest cluster is
   128 GPUs, so there is no reason to force 256.
3. 2c-2 DCI tapers: 1/4 and 1/16 as proposed, or other points.
4. Which of W1-W4 apply to each scenario (W1's shards by memory: 2a 186 vs 80 GB; 2b 180 / 80 /
   96 / 141 GB).

## References

* Zorse (Guo et al.), Table 4, cluster configurations.
* NVIDIA Technical Blog: "NVIDIA ConnectX-8 SuperNICs Advance AI Platform Architecture with PCIe
  Gen6 Connectivity" (May 2025); "Deploying NVIDIA H200 NVL at Scale with New Enterprise
  Reference Architecture" (Dec 2024); Spectrum-XGS scale-across blog (10 km multi-site NCCL tests).
* NVIDIA Enterprise Reference Architectures white paper (2-8-5-200, 2-4-3-200 patterns).
* NVIDIA H200 product page (H200 NVL: 141 GB, 2- or 4-way NVLink bridge, TF32 table).
* NVIDIA RTX PRO 6000 Blackwell Server Edition product page (96 GB GDDR7, "1 PFLOP" FP16/BF16).
* DGX SuperPOD GB200 reference architecture, "Network Fabrics" (NVLink switch trays, 4 rails,
  rail-aligned racks, leaves per rack per rail, non-blocking SLGs).
* StreamRL (arXiv 2504.15930), 80 Gbps cross-datacenter link.
* Azure ND GB200 v6 size page; Azure HPC blog on ND GB200 v6 (400 Gb/s per GPU, 1.6 Tb/s per VM);
  Azure NCads H100 v5 size page (Zorse's new pool).
* NVIDIA GB200 NVL72 product page; DGX SuperPOD GB200 and H100 reference architectures (compute
  fabric, QM9700, rail-optimized); NVIDIA Mission Control, NVLink partition management.
