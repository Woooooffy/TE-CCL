# Topology

Add your own topologies in this module following the same format.
## Topologies from a `.topo` file

A topology can come from a file instead of a Python class. Point `TopologyParams.topo_file` at a
`.topo` written in the topology DSL and `DslTopology` (`dsl_topology.py`) builds the whole thing
-- capacity, alpha, parallel ports, the port map, switch/programmable sets, symmetry groups and
the hierarchy cells -- from the DSL frontend's flattened IR (`topology-dsl-frontend/`, a submodule
shared with the ns-3 simulator, so one file describes both the simulated and the solved fabric).
`name` stays a free-form label: it is what the output filenames are built from.

```json
"TopologyParams": {
    "name": "MyCluster",
    "topo_file": "teccl/topologies/topology-dsl-frontend/examples/nested_cluster.topo",
    "chunk_size": 1
}
```

Node numbering is class-major, declaration order within a class: every `gpu`, then every
`nvswitch`, then every `switch`. That is the numbering the hand-written classes already use, so a
`.topo` port of one of them lands on the same indices -- which `dsl_topology_test.py` asserts
element-wise against `TwoPodRailHostBound`, `HeteroTaperedCluster`, `RailOptimizedSpineLeaf`,
`FatTreePod` and `NestedCluster` (the last one three levels deep, cells and subcells included).

Two DSL constructs exist for the solver rather than the simulator, and ns-3 ignores both:

  * `use server() as srv0 cell;` marks an instance a HIERARCHY CELL -- the group of fine nodes a
    hierarchical solve collapses into one coarse node. Markers nest, so a marked instance inside a
    marked instance is a subcell.
  * `symmetric spine0 spine1;` declares nodes interchangeable. Declared groups are checked against
    the graph, and are unioned with the switch twins `DslTopology` infers on its own (the same
    identical-neighborhood detector, and the same switches-only restriction, as
    `teccl/hierarchy/abstract.py`).

Per-node attributes are read where TE-CCL has a use for them: `radix=8` bounds a switch's port
count (an over-subscribed fabric then fails at construction rather than emitting ports no switch
has), and `passive=1` marks a GPU that forwards but bears no demand.

Requires `lark`. Run the tests with `conda run -n teccl python teccl/topologies/tests/dsl_topology_test.py`.

## Link rates are per direction (decided 2026-12-25)

A DSL `link a b bandwidth=X` gives X to EACH direction (`DslTopology` sets both `capacity[a][b]`
and `capacity[b][a]`), so every figure in a `.topo` must be a per-direction rate. NVIDIA quotes
NVLink per GPU as the two-way sum (A100 600, H100 900, B200/B300 1800 GB/s), so the per-direction
rates are 300, 450 and 900. NIC figures (400G = 50 GB/s) are already per direction.

**Decision.** `rail_optimized_256gpu.topo`, `rail_optimized_256gpu_dual_plane.topo` and
`pod_tapered_256gpu.topo` move from 1800 to 900 GB/s per GPU on the NVSwitch. Before this change
they used the two-way 1800, so the model gave each GPU twice its real NVLink. Every rail256 and
pod256 result is regenerated. This reverses the 2026-12-24 note in `teccl/docs/hetero_case1_design.md`
that kept them at 1800 for comparability. The A100 files (`syccl_a100_*`, `forestcoll_a100_16gpu`)
and the hetero case-1 files were already per direction.

| | rail256 single plane | rail256 dual plane | pod256 |
|---|---|---|---|
| host it matches | DGX B200 (NVLink 5, 8 x 400G) | HGX B300 (NVLink 5, 8 x 800G CX-8 as 2 x 400G) | B200-class; the Llama 3 source is H100 |
| NVSwitch per GPU, each way | 900 GB/s | 900 GB/s | 900 GB/s (H100 would be 450) |
| NIC per GPU, each way | 50 GB/s | 2 x 50 GB/s | 50 GB/s |
| fabric cut | leaf-spine 2:1 (ours; NVIDIA's RA is non-blocking) | 2:1 per plane (ours; RA non-blocking) | rack 1:1, pod 1:1, aggregation 8:1 (source 7:1) |
| latency | 700 ns on every link | 700 ns | 700 ns |

**What the change does to the hierarchical solve.**

* The coarse solve does not change. `abstract()` drops intra-cell edges, so Δ, K and the coarse
  schedule do not depend on NVLink.
* The rounds each band needs do not change. A round is one chunk at the NVLink rate, the
  NVSwitch scheduler never reads its budget, and `port_cap` stays 1.
* What changes is the band budget `m = floor(Δ / round)`, which halves. It was checked against
  every saved schedule (`Schedules/*_intra.json`, busiest aligned band vs new m):
  * pod b4 needs at most 30 rounds of 72.
  * pod fine_relay needs at most 9 of 18.
  * rail dual-plane b4 needs 28-32 of 36.
  * rail half_relay needs 15-16 of 18.
  * The two exceptions are `rail_optimized_256gpu_dual_plane_..._b4_nows_inhops` and
    `..._nows_inhops_norel`, at 37 and 38 of 36. They fail `assert_bands_fit` and are retired.
* The prologue (W rounds) and the last-epoch fan-out (E rounds) are not hidden under network
  time, and each of their rounds now takes twice as long. Makespan becomes
  K·Δ + (W+E)·Δ/m_new, a formula that reproduces every saved finish time exactly at the old m.
  Predicted results:
  * rail dual-plane b4 relay: 0.3361 → 0.3522 s (+4.8%)
  * rail half_relay_eqt: 0.3142 → 0.3183 s
  * pod b4 relay: 0.6556 → 0.6711 s (+2.4%)
  * pod fine_relay: 0.6239 → 0.6278 s

  A rerun whose coarse schedule matches the old `_coarse.json` should hit these numbers.
* The flat schedules, the XML and every flat model see NVLink directly and must be re-solved:
  flat TE-CCL, ForestColl, SyCCL, the flat LP alltoall, and the ns-3 / hardware runs.

**To revisit, found while checking these files.**

1. **pod256's host generation.** The file models the Llama 3 / Grand Teton cluster, which is
   H100 (450 GB/s each way). At 900 the host is a B200 with 400G NICs, a real but different box.
   At 450 the bands still fit: pod b4 would have m = 36 against at most 30 rounds, but pod
   fine_relay would have m = 9 against 9 rounds, with no slack.
2. **The NVSwitch makes no copies.** It is `nvswitch` = self-routing, so `cell_switch_copy` is
   off and an AllGather's last epoch fans out as 7 unicasts per identity (E = 28 rounds at b4).
   H100 and later NVSwitches can multicast (NVLS). At 900 GB/s the dual-plane AllGather
   keeps NVLink 78-89% busy in every band: 4 arrivals x 7 sends = 28 of 36 rounds. Across the
   whole collective that is 256 x 7 chunks over 8 x 900 GB/s = 0.25 s against a 0.31 s network
   bound. The premise that the inner fabric is much faster than the outer one holds here with
   only about 20% slack, and at H100's 450 it would fail.
3. **The coarse epoch choice.** The epilogue now costs about 9% of the rail b4 makespan. The
   finer half_relay epochs (0.318 s) beat b4 (0.352 s) against a 0.31 s ingress bound, so the
   headline configuration should be re-picked from the new runs.
4. **The message size.** `chunk_size` 1 is 1 GB, so the AllGather output is 256 GB per GPU and
   the alltoall input 255 GB per GPU, more than a B200's 180 GB of HBM. Schedules are
   size-invariant because 700 ns of latency is about 1e-5 of a 0.02-0.08 s epoch. The latency
   model therefore never binds in these results. That is fine for algbw claims and the hardware
   runs choose their own sizes, but these results do not exercise latency.
5. **Uniform 700 ns latency, NVLink included.** It only matters if a latency-bound claim is made
   (see 4).
6. **Dual plane implies B300 with PCIe Gen6.** 800G per GPU is 100 GB/s each way, more than PCIe
   Gen5 x16 (about 64 GB/s). The files' premise that the PCIe leg is never the bottleneck
   therefore needs a CX-8 on Gen6, so the paper should name the host B300. The "128-port leaf"
   is probably a 64 x 800G part broken out to 128 x 400G, which is less of a departure from the
   RA than the header says (spec not checked).
7. **The tapers are ours.** Both rail files are 2:1 where NVIDIA's RA is non-blocking, and pod
   is 8:1 where the source is 7:1, with 8 hosts per pod. Both files' headers say so; the paper
   must too.
8. **Stale copies still at 1800 two-way.** The `RailOptimizedSpineLeaf` Python class also has a
   non-blocking 3200 Gbps spine and 0.35 us NVLink latency. No rail256 input uses it, because
   `topo_file` wins over `name`, but its name says rail256, so update or delete it. Also still
   at 1800: `dual_plane_hetero*.topo`, `hetero_tapered_cluster` (.py and .topo),
   `bridged_islands_cluster.py` and `dual_plane_hetero_cluster.py`. These were left untouched.
