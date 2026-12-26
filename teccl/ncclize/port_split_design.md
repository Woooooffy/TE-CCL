# Post-solve port splitting at flow granularity

Realize one modeled link of bandwidth `B` as `P` parallel ports of `B/P`, assigning each
**flow** -- the routed path the solve already chose -- to one port on each link it crosses.

The solver, its capacity model, and the schedule's volumes / epochs / rates are untouched.
This is a relabeling of `via switches`, nothing more. Non-goals: changing routes, changing
the makespan, teaching the solver about ports.

## 0. Why this is not the solver's job

`capacity[i][j]` stays the AGGREGATE bandwidth, so every solve is bit-for-bit unchanged. The
solver's feasibility statement (`sum(rate) <= B` on a link, per epoch) is strictly weaker than
the realized one (`sum(rate) <= B/P` on each port), and the gap is exactly what this pass
closes. It closes it without inflating the makespan whenever the per-port packing succeeds --
which is a property of the flow-size vectors, not of the routing.

## 0.5 The model

Two objects, each a bijection with a physical thing:

    Flow     <-> a path                    (src, switches, dst)
    SubFlow  <-> a path plus its ports     (src, switches, dst, one port per hop)

A SubFlow is what crosses wires, so it is what everything downstream keys on. Its identity is
purely SPATIAL -- `SubFlow.key = (switches, ports)`, with nothing temporal in it. That is not
tidiness: `(channel, peer)` must stay one logical connection with its own FIFO and in-order
delivery, so a key that varied by epoch would scatter one connection's traffic across two of
them and break the ordering the XML runtime depends on.

The packing's job is to give each Flow exactly ONE SubFlow. When a flow will not fit a single
port it falls back to several, and its PIECES are partitioned among them. One mechanism, not
two: partitioning across epochs yields subflows alive at different times, partitioning within an
epoch yields concurrent subflows at finer rates. Same object, same key, same treatment.

A `Piece` is one "7-Flows" line, addressed `(origin, chunk, epoch)` -- the floor, because that
is exactly what a downstream path-key lookup is keyed on
(`flow_path_keys[(step_idx, chunk_id, src, dst)]`, chunk_id from (origin, chunk), step_idx from
epoch). Below a piece there is nothing to partition.

## 1. Port declaration

Ports come in TWO LAYERS, and keeping them apart is what makes the model both packable and
physically honest.

**Cable index**, `0..ports[i][j]-1`, names one of the parallel links realizing edge `(i, j)`.
LINK-local, and meaningful on every edge of every topology. This is what the packing below
assigns, and the whole reason it can: *leaving `u` on cable `c` of `(u,v)` IS arriving at `v` on
cable `c`*, so a flow's choice follows it across hops. `Topology.ports[i][j]` is the count,
defaulting to 1 on every used edge; per-cable bandwidth is `capacity[i][j] / ports[i][j]`.

**Port number**, `0..radix-1`, names a socket on a specific NODE. Node-local, and what real
hardware actually has: a 64-port leaf whose ports 0-31 take GPU downlinks and 32-63 take spine
uplinks. `Topology.port_map[node][(neighbor, cable)]` is the plugging record, read through
`physical_port(node, neighbor, cable)`.

The two ends of one cable need not agree on a number, and generally do not:
`DualPlaneHeteroCluster`'s leaf calls its first spine cable port 32 while the spine calls the
same cable port 0. A port number is only ever meaningful relative to the node holding it.

`port_order(node)` decides the numbering, and the default -- neighbors ascending, a neighbor's
cables consecutive -- is not arbitrary: in a two-tier fabric GPUs hold the low node indices and
spines the high ones, so downlinks land on the low ports and uplinks on the high ones by
themselves. A topology whose real part pins a plug to a specific port overrides it;
`_check_port_map` then enforces that the result is a permutation of the node's connections and
fits `radix(node)`, so a wrong override fails at construction rather than emitting ports no
switch has.

**Only programmable switches are numbered.** A port number is a fiction unless something reads
it, and the one consumer is the emitted forwarding table, which covers exactly those switches.
GPUs and self-routing NVSwitches return `None` -- stating that nothing numbered their sockets,
rather than carrying a number nobody checked. Note what is NOT skipped: a programmable switch
numbers *all* of its connections, downlinks to unnumbered GPUs included, because a leaf's
downlink is a port on the LEAF, which is the end being programmed.

This is also why the packing keys on the CABLE and not the port. Hop 0 leaves a GPU, which has
no port map; if the path key carried port numbers, every cable of a split GPU uplink would
collapse to the same `None` and the channel allocator and `_send_uplink` would stop telling
them apart. Cables are universal, so the identity is built on them and the port number is
looked up only at emission.

`TwoPodRailHostBound` sets `LEAF_SPINE_PORTS = (2, 1)`, making
the fabric uniformly 25 GB/s per port at unchanged aggregate. It carries the declaration itself,
rather than a test-only subclass doing so, because that name is what `scheduler.py`, ncclize's
`--topology` and the sample inputs resolve -- so the whole workflow exercises the split. Its
unsplit twin, for A/B checks, is
`two_pod_rail_variant(..., gpu_leaf_bw=25.0, leaf_spine_ports=(1, 1))`.

Unequal-width ports would need `ports` to hold a list of capacities instead of a count. Not
built; nothing needs it.

## 2. Ordering: sweep by HOP INDEX

*Throughout sections 2-5, "port" means the CABLE INDEX of section 1 -- the packing works
entirely in link-local terms. The node-local port NUMBER enters only at emission (section 6).*

Process hop 0 of every flow, then hop 1, then hop 2, ... Within a hop, every out-link is an
independent problem, because all of its inputs were decided at strictly earlier hops.

**Why hop order and not link order.** The port a flow occupies at hop `k` is decided by its own
hop `k-1`: leaving `u` on port `p` of link `(u,v)` IS arriving at `v` on port `p`. That
dependency lives on `(flow, hop)` pairs and always runs forward in `k`, so it is a disjoint
union of finite chains -- acyclic by construction. Aggregating it to the LINK level is what
creates cycles (a directed cycle in the node graph realized by consecutive hops), and link
order is therefore not always available. Hop order always is.

There is no cross-flow dependency: a relay GPU consumes the data and re-sends it as a new
record whose hop 0 originates in memory, with no inbound port to inherit.

**Price.** A link used at several hop indices is packed INCREMENTALLY across passes rather than
jointly: pass `k` fills into the residual left by passes `< k`, and heavy-first is only
available within a pass. Capacity stays hard-enforced (residuals carry forward), but the
packing is greedier. Measured on `two_pod_rail_hostbound_allgather_fast_epoch_flat.json`: 16 of
80 links are used at more than one hop index (all `leaf->GPU`, at hops 1 and 3 -- intra-pod vs
cross-pod delivery), and all 16 are single-port, so nothing there carries a decision. All 8
links that would be split are single-hop-index. It first bit on pod256 (2026-12-20): CTSW->RTSW
295->288 is hop 2 of an in-pod path and hop 4 of a cross-pod one, and a left-shifted
ReduceScatter left no port free for a deeper piece. A link the packing cannot place is now
repaired over all its depths at once (section 5.1).

**Trees** (multicast sends and in-switch reductions) are one transmission each, so a tree is ONE
route (`TreeFlow`, its set of links) and gets one cable per LINK: branches that share a link share
its cable. The sweep runs by DEPTH, a path's hop index generalized: a link's depth is one more than
the deepest of the route's links into its tail, so every link's in-port is decided first. An
out-tree link has one link into its tail; an in-tree link where streams merge has several, and
its in-port is the lowest of theirs (only the bucket and tie-break rules read it). Otherwise a
tree packs exactly as a path: whole on one cable per link while it fits, its pieces partitioned
when not, one route per part.

**Guard.** Assert each record's switch path is simple (no repeated node), so hop index is
strictly increasing along a record. A hairpin `...u->v->u...` inside one record would break the
ordering argument, and it is already an upstream invariant -- `flat_schedule` raises on a cycle
while tracing a demand back to its source.

## 3. The local problem at one (link, hop)

Fully local. Both ends of every port pair are the same switch, and a switch crossbar imposes
nothing across them, so there is no coupling between a flow's choice at one hop and the next.

> **Given** out-link `b` with `P` ports of per-epoch capacity `C(e)`, a residual `used[q][e]`
> carried in from earlier hops, and flows `F` at this hop each with a fixed in-port label
> `rho(f)` and a per-epoch load vector `n_f(e)`:
>
> **choose** `q(f)` such that `for all e, q:  used[q][e] + sum_{q(f)=q} n_f(e) <= C(e)`
>
> **minimizing** (1) flows split across ports, then (2) distinct `(rho(f), q(f))` combos.

Load spread across ports is not part of this feasibility problem: whether a downstream link can
pack its flows depends only on its own flow set and capacities, both fixed by the solve, and on
nearly full links optimizing for spread costs real splits (see section 4). In-port labels enter
only the bucket heuristic and the combo count.

It does matter once the program runs, which an earlier version of this note missed. `C(e)` holds
on the PLANNED timing, and sends drift off it. OptCCL's rail256 AllToAll (K = 32) loads its
16-cable bundles lightly, and packing put them on 1 to 8 cables: valid per epoch, but with the
net gates off the late sends queued there while the other cables idled, and the run took 17% longer
(1582 us against 1356 us at 128 KB per pair, 2026-12-12). So `assign_ports` first tries to spread:

> **Take flows heavy-first. Place each whole on the port it leaves least loaded: by worst epoch,
> then by total over the schedule.** (`_spread_link`)

No buckets: moving everything that arrived on one port as a unit keeps the load as lumpy as it
came in. If any flow fits no port whole, the WHOLE schedule is redone with the packing of section
4, because the port a later hop needed may have been broken up at an earlier one. Spreading
therefore never costs a split.

### It is VECTOR bin packing

Capacity is per epoch and epochs are independent pools -- a send is epoch-aligned and its rate
fills exactly one epoch, so a piece consumes only its own epoch's capacity. But one port
decision covers a flow's whole lifetime. So the cost is a vector and the decision is a scalar:
`d` simultaneous knapsacks over shared variables, `d` = number of epochs.

That is not a technicality. On the reference schedule the five profile classes are not
proportional, and two pairs are perfectly disjoint in time (`(0,0,0,6,0,3)` never coexists with
`(3,3,3,0,3,0)` or with `(9,9,9,0,9,0)`), so they can share a port for free. Consequences:

* **Order by PEAK relative load, not total.** A port is bound by its worst epoch. Measured
  inversion: `(0,0,0,6,0,3)` is 5th of 5 by total (9 pieces) but 3rd by peak (6); `(3,3,3,0,3,0)`
  is 4th by total (12) but 5th by peak (3).
* **Fit is a max over epochs, not a sum**, evaluated per candidate port -- the binding epoch
  differs per port as packing proceeds. `max_e (used[q][e] + n_f(e)) / C(e)`. This gives
  complementarity for free: co-locating `(9,9,9,0,9,0)` with `(0,0,0,6,0,3)` scores 9/48, two
  9-profiles score 18/48.
* **Keep `d` small.** Work on the coarse epoch grid the flows are paced to (8 here, not the
  12145 fine epochs), then drop epochs where the link is not near capacity -- they constrain
  nothing. `L0->S0` has 5 binding epochs, not 8.

## 4. The packing algorithm

Used when spreading would split a flow.

> **Bucket flows by in-port. Process buckets heavy-first by peak relative load. Place into the
> FULLEST port that still fits (best-fit).**

1. `R[rho] = flows at this hop arriving on in-port rho`.
2. Sort buckets by `max_e (sum_{f in R} n_f(e)) / C(e)`, descending.
3. Place the whole bucket on the fullest port that still fits -> 1 combo. Ties broken by
   `rho.port % P`, then lowest index, for determinism across runs.
4. If the bucket does not fit whole, split it AT FLOW GRANULARITY: sort its flows by peak
   descending and place each by the same rule.
5. A flow that fits nowhere escapes to a piece-level split (section 5).

### Why best-fit and not emptiest-fit

Emptiest-fit is worst-fit: it fragments, leaving every port partially full so nothing large
fits later. That is fatal across hops, where a later pass needs whole ports. Two half-capacity
buckets at hop 1 land on ports 7 and 8 under emptiest-fit and a full-port flow at hop 3 must
then be split; under best-fit they compact onto port 7 and the hop-3 flow takes port 8 intact.

Compaction also wins on the combo objective, on both terms: fewer splits (each split bucket is
+1 combo), and fewer ACTIVE in-ports downstream, which lowers the combo floor
`max(active_in, active_out)`.

The honest counter-case: compaction concentrates a bucket, and a concentrated in-port bucket
can exceed a downstream out-port's capacity and be forced to split there. That is
combos-vs-combos, not combos-vs-feasibility, and it is self-limiting at equal port widths,
where a compacted in-port holds exactly one port's worth and fits exactly one out-port.

### Why heavy-first is still needed

Best-fit chooses well only among ports that ALREADY fit; it cannot undo having partly filled
every port before a large item arrives. Two ports of 10 and items {4,4,6,6}: arrival order
4,4,6,6 forces a split, decreasing order 6,6,4,4 does not. Measured on random instances shaped
like this one (sparse epoch profiles, in-port buckets), mean forced splits:

    utilisation  ports | best-first-heavy | best-arbitrary
           0.70      4 |             1.14 |           1.14
           0.85      2 |             0.49 |           0.75
           0.95      2 |            12.78 |          20.02
           0.95      4 |            19.20 |          28.14

~30% fewer splits at 0.95, nothing at 0.70. These links run at 100%, so that is the regime.
Sorting is free here: at a given (link, hop) every bucket is in hand at once, so there is no
arrival order to be online against.

`first-fit` by lowest index scores within noise of best-fit (12.03 vs 12.78 at 0.95/2 ports,
20.95 vs 19.20 at 0.95/4) and is a one-line swap if determinism ever matters more than the
marginal packing.

## 5. Fallback: three tiers of one rule

The local solve descends only on failure, applying the SAME rule (heavy-first, best-fit) at
three grains:

    tier 1   the whole in-port bucket on one port     one combo, no flow partitioned
    tier 2   each flow in the bucket, whole           still one subflow per flow
    tier 3   individual pieces                        the flow gains subflows

Descending only on failure is what keeps subflow counts at one wherever that is possible, and
having one rule at three grains is what makes an across-epoch partition and a within-epoch
partition the same mechanism instead of two special cases.

Each resulting subflow is a real route: its own port tuple, therefore its own path key, flow id,
channel and switch forwarding entry. Not a bookkeeping annotation on one route -- the emitted
program has to name the wire the bytes actually cross.

`PortAssignment.subflow_of(flow, origin, chunk, epoch)` is the accessor; `only(flow)` raises for
a partitioned flow rather than returning a representative. The piece address SELECTS a subflow;
it is never part of the key.

At tier 3 a single piece can still fail to place: every port's residual is spent by earlier
placements. That is the GREEDY failing, not the instance, and it is common once sends overlap
without starting together, as a left-shifted schedule's do (section 5.1). The link is then
assigned again on its own (`_repair_link`).

Neither inflates the makespan silently. Accepting an extra subflow costs one channel against a
cap of 32; accepting an overloaded port costs the makespan.

### 5.1 Repairing a link the packing cannot place (2026-12-26)

**Why the greedy fails.** A piece holds one port for its whole span. When spans overlap without
starting together, the room left on the ports does not line up: on pod256 a piece spanning
epochs 604-747 found only port 3 free in 604-745 and port 3 full in 747, with the link exactly
full (200 of 200) but never over. Unshifted, every network send starts at one phase of the band
and spans either coincide or are disjoint, which any order packs. The left shift spreads them over
4 phases.

**What is repaired.** A port binds only on its own link, so the links are independent problems; the
sweep's order and in-ports matter only for the greedy's tie-breaks. The repair takes EVERY depth of
the link at once (repairing the failed depth alone, against what earlier depths left, still fails:
`test_repair_covers_every_depth`), skips the link at its later depths, and recomputes its combo
counts from the final choices. Pieces without a rate follow their flow. Only links the greedy
cannot place get here, so every schedule that packed before is unchanged.

**Step 1: start order** (`_start_order`). Take the pieces one by one in order of their first epoch.
Each goes to the port its flow's first piece took if that has room, else to the emptiest port with
room. Everything already on a port started no later than the new piece, so the port's load only
falls from there on: room at the start is room for the whole span. When all pieces hold one rate, a
port is a set of interchangeable lanes and this is interval partitioning, which never fails while
the link carries the total. The port must be the EMPTIEST, not the fullest: a flow stays whole only
if its first port has room again when its next piece starts, and filling ports one after another
leaves them full more often (47-71% of later pieces against 18-51% on the links below; extra ports
119-178 against 43-137).

**Step 2: rejoin split flows** (`_rejoin_flows`). Start order places a piece without seeing the
later ones, so it splits flows it need not. Take the two ports with the most flows on both,
re-solve only the pieces on those two exactly, keep the result if it uses fewer ports, and go on
until no pair improves. Two ports are one choice of two per piece, at most 408 variables on every
schedule seen (inside a size-limited Gurobi licence), a fraction of a second each. The other ports
are untouched, so every step is a valid assignment, and stopping anywhere leaves one.

**All ports at once, only if start order strands a piece.** With unequal rates it can. `_solve_ports`
is the model of both uses; with `x[i, q]` = piece `i` on port `q` and `y[f, q]` = flow `f` uses `q`:

    min sum y   s.t.  sum_q x[i, q] = 1,   x[i, q] <= y[f(i), q],
                      sum_{i live in e} rate_i x[i, q] <= cap      (every port q, epoch e)

Rows are needed only in epochs whose total exceeds one port, and since spans are intervals only
where a piece starts. `teccl.small_mip` solves it: Gurobi when available, HiGHS otherwise.

**Why not all ports at once everywhere.** It is NP-hard (one epoch is bin packing; keeping several
pieces of a flow on one port is multiple-interval colouring), and an earlier version did that. On
pod256 it is optimal in under a second per link. On the hetero Case 1 N2t leaf-spine bundle (113-203
flows, 384-528 pieces, 8 ports, exactly full) it often finds no assignment at all in 30 work units:

| GPU-only W1 ReduceScatter, failing links | start order, extra ports | rejoined, extra ports | rejoined, flows split | all ports at once, flows split |
|---|---|---|---|---|
| 1a N2t, (36, 38) | 102 | 6 | 6 | 21, not proven |
| 1b N2t, (36, 38) and (38, 36) | 129 | 8 | 8 | 13, one of two not proven |
| 1c N2t, (36, 38) and (38, 36) | 244 | 49 | 46 | no assignment found on either |

Emphasising feasibility (`MIPFocus` 1), symmetry detection, ruling out port permutations, a
heuristic start and dropping implied rows each changed that little.

**Measured, pod256 left-shifted GPU-only ReduceScatters (2026-12-26).** 18 to 109 links per schedule
are repaired; four of the five end with no flow split on them, nocopy (01) with 2 (2 extra ports).

**What it does not guarantee** is the fewest splits: some improvements need three or more ports to
change together. `PortAssignment.repaired_links` records, per link, the flows split, the extra ports
and whether that is known to be the fewest possible (no extra port, or proven by the solve over all
ports); ncclize prints a summary.

Without Gurobi, HiGHS does the same more slowly and less well on the hetero links: 1b took 71 s
(on a busy laptop) and left 24 flows split instead of 8, because some pairs reach
`PORT_PAIR_WORK_LIMIT`. HiGHS counts that limit in wall-clock seconds, so there the ports chosen can
differ between runs. The assignment is valid either way.

**What is refused**, each with its own message:

* a piece larger than a port -- nothing left to divide, so the TOPOLOGY cannot carry the schedule;
* a link loaded beyond its ports' total in some epoch -- the schedule overloads the link itself;
  the flows active then are named;
* a load the link carries in aggregate but no assignment of whole pieces to ports can (three 30s
  on two ports of 50).

Expected on the reference schedule: ONE subflow per flow throughout. Nothing that ships
partitions, so the fallback is covered by synthetic tests only -- including one that drives the
emission-side qualifier on a hand-built schedule, since that wiring is otherwise untested.

## 6. Emission -- how the port reaches the program

The port is folded into the path key AT PARSE TIME (`parse_flows` / `parse_flows_lp` take a
`port_qualify` callable), not rewritten afterwards. That is load-bearing: `parse_flows_lp` also
builds `paced_sends` from the path key, and the pacing gate manifest is keyed on
`(step, gpu, peer, path_key)`. Rewriting the keys after parsing would leave the gates keyed on
the unqualified form and `_realize_pacing_gates` would silently match nothing.

The emitted key is `SubFlow.key = (switches, ports)`, one port per HOP -- one longer than
`switches`, since hop i is the link INTO switch i. The qualifier returns the route UNCHANGED
when it touches no multi-port link, so a topology that declares no ports (every topology today)
produces byte-identical output through every consumer. `unqualify_path_key` is the one place
that knows the shape.

Two consumers need it, and both get it for free from the key:

* **Channels.** Allocated per `(srcGPU, dstGPU)` EDGE
  (`_allocate_channels_match_topology`: `chan = path_idx * link + rr`, `path_indices` a dict per
  edge). Each flow keeps exactly one port-qualified tuple, so the per-edge key count is
  unchanged: measured 104 edges with 1 key, 64 with 2, against `max_channels = 32`, identical
  before and after. Only a SPLIT flow adds one. This is why in-port affinity is a tiebreak and
  not an objective -- it was never buying channels.
* **Forwarding.** A flow id is a bijection with `(src, dst, path_key)`, so two flows down the
  same switch sequence on different cables get different flow ids and therefore different
  entries. **The entry is a flow id -> egress port mapping**: `'port'` is the only key a runtime
  needs, and it is the port number on THIS switch, in its own `0..radix-1` numbering, of the
  cable the route leaves on. `next_hop` / `next_hop_type` / `src_gpu` / `dst_gpu` remain in the
  entry to be read by a human -- a reader can check a port against them; a runtime never has to.

  `build_switch_routes` resolves it as `physical_port(raw_key[i], raw_next, cables[i+1])` for
  the programmable switch at original index `i`. Three things have to line up there:

  - `cables[i+1]`, because the cable tuple is one per HOP and hop `i+1` is the one LEAVING
    switch `i`. An unqualified key (a route touching no multi-port link) means cable 0
    everywhere, so a port is still emitted -- a port number is not conditional on the link being
    split, it is what the switch is programmed with either way.
  - the ORIGINAL index, kept while filtering non-programmable switches, because chaining past a
    self-routing switch changes where the packet ends up, not which socket it left by.
  - the RAW next hop, which for the last programmable switch is the destination GPU. The
    manifest carries dense GPU ids and a port lookup is on raw ones, which is why the parsers
    now return `gpu_rank_map` instead of discarding it.

  Without a `--topology` there is nothing that knows a port number, so entries carry none rather
  than a guessed one.

## 7. Validation

* Per-PORT per-epoch capacity assert (the port-granular sibling of
  `flat_schedule.assert_link_capacity`).
* Makespan unchanged; per-`(src,dst)`-edge distinct-path-key count unchanged except by logged
  splits.
* Regression on `two_pod_rail_hostbound_allgather_fast_epoch_flat.json`: exact 48/48 on all 8
  directed spine0 links in coarse epochs 0,1,2,3,5 and 24/24 in epoch 6; zero flow splits; 4
  combos per link, at the floor `max(4, 2)`.
* Unit tests for the two rule choices, since the reference schedule cannot discriminate them
  (at 100% utilization all fit rules and both orderings give identical output there):
  the fragmentation case (best-fit vs emptiest-fit across hops) and the {4,4,6,6} case
  (heavy-first vs arbitrary).
* Unit tests for spreading: a lightly loaded link uses every port, flows active in different
  epochs still separate, and a schedule spreading cannot keep whole falls back to packing.
* Negative control: a random per-`(flow, link)` port hash is 0/20000 feasible, median max port
  load 72/48 = **1.50x** makespan inflation. The pass must produce <= 48.
* Emission: channels per edge, route count and pacing-gate count all unchanged, and every
  `'port'` in the forwarding table checked against `topology.physical_port` directly -- not
  against the tuple the emitter itself used, which would only prove it was self-consistent.
  11520 entries verified on the reference schedule, 6336 of them on split links.
* Port numbering: `DualPlaneHeteroCluster`'s leaf holds its 32 GPU downlinks on ports 0-31 and
  its 2 x 16 spine uplinks on 32-63, filling its 64-port radix exactly, while the spine numbers
  the far end of those same cables from 0. GPUs and NVSwitches report `None`.
* A `port_order` override that double-books a port, drops a cable, or overruns the radix is
  refused at construction, each with its own message.
* Sub-flows: a partitioned flow emits one key per subflow, an unpartitioned one emits a single
  key for every piece (so its `(channel, peer)` connection stays single), and `only()` refuses a
  partitioned flow.
* End to end, real `ncclize()`, split vs unsplit twin on the same schedule: the XML is
  BYTE-IDENTICAL and the forwarding table differs only by the added `next_hop_port`. Every gate
  edge stays on its own producer -- checked as a set, not a count.

### Consumers must DECONSTRUCT a path key, never index it

`_send_uplink` indexed `path_key[0]` for the first switch. On a qualified key that is the whole
switch tuple, so every distinct ROUTE got its own contention pool and sends genuinely sharing an
uplink stopped pacing against each other: 396 of 768 gate edges moved to a different producer,
with the gate COUNT unchanged. Counting caught nothing; comparing the edge SET did.

`unqualify_path_key` is the one place that knows the shape, and any new consumer must go through
it. `_send_uplink` now also takes the first hop's PORT into its identity, which is the
physically contended thing -- two sends leaving one GPU on different ports of a split uplink do
not compete. On an unsplit link that port is 0 for every send, so the grouping is unchanged.

## 8. Build order

1. DONE -- `ports` on `Topology` + `TwoPodRailHostBoundSplitPorts`, defaults 1 everywhere.
   `capacity` and `alpha` verified byte-identical against the unsplit class.
2. DONE -- `port_split.py`: hop sweep + local solver, plus `occupancy_grid` so the packing grid
   is derived from the schedule rather than supplied.
3. DONE (go/no-go) -- port-granular capacity assert. Reference schedule: exact 25/25 GB/s per
   port on all 8 spine0 links, 0 flow splits, 4 combos per link (the floor).
4. DONE -- port folded into the path key at parse time. Channels per edge `{1: 104, 2: 64}`,
   route count and gate count all unchanged; forwarding table gains the egress port and changes
   in no other way.
5. DONE -- `two_pod_rail_allgather_flat` is the spine-bound (`GPU_LEAF_BW = 50`) instance and IS
   paced, so no new solve was needed. It is the only case that exercises the packing: with
   slack on the GPU->leaf links one ingress bucket outgrows a 25 GB/s port and is broken up at
   flow granularity, giving 5 combos on each leaf->spine0 link -- the transportation bound
   `r + c - 1 = 4 + 2 - 1` -- against 4 in the host-bound config. Still zero flow splits.
   All six paced two_pod_rail schedules (both collectives, both configs, both epoch
   granularities) split with zero flow splits and exact per-port balance.

## 9. What is NOT covered

The repair (section 5.1) is exercised by synthetic tests, the pod256 left-shifted
ReduceScatters and the hetero Case 1 N2t ReduceScatters.

Packing's fit rule and bucket ordering are still only discriminated by the synthetic tests. The
spine-bound instance exercises the bucket-split path, but every spine0 link in every schedule
here runs at exactly 100%, so per-port balance is forced by capacity and no fit rule can do
worse. Schedules with partly loaded multi-port links have since appeared (OptCCL's rail256 AllToAll, our
own AllToAll on the tapered 4-pod fabric), and spreading keeps every flow of both whole, so they
never reach the packing. A link used at several hop indices AND declaring more than one port is
what would first distinguish the packing rules on real data. Trees on multi-port links are
covered by synthetic tests and one real schedule (rail256 makespan-only AllGather with switch
copies: 254 tree routes over the 16-cable leaf-spine links, all spread whole, simulated and
verified); no real tree has yet needed partitioning.

6. DONE -- real port NUMBERING (section 1's second layer). `Topology.port_map` plus
   `port_order` / `radix` / `physical_port`, built for every topology at construction and
   populated on programmable switches only. The forwarding entry's `'port'` is now a socket on
   the switch rather than a link-local index, and is emitted unconditionally rather than only
   on split links. `DualPlaneHeteroCluster` declares its 32 leaf up-ports; every other topology
   picks up the default numbering with no code of its own.
