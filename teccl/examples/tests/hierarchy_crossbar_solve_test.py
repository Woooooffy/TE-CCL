"""
Gurobi-free structural tests for the phase-3 intra-cell scheduler (teccl.hierarchy.crossbar_solve).

Steps 1-3 of the algorithm phase:
  [1] _to_jobs: IntraCellDemand -> scheduler jobs, one direct delivery per wanter, deduplicated.
  [2] _schedule_band: EDF-weighted greedy b-matching -> ring recovery on symmetric input, relay
      priority, fractional volumes, port safety, and GPUs that already received a chunk passing it
      on when its holder cannot finish in time.
  [3] schedule_cell: end-to-end on the real HeteroTaperedCluster Host-B resolution (relays +
      internal allgather together): deadlines met, ports never oversubscribed, demand satisfied.

Run from the repo root (in the teccl env):
    python -m teccl.examples.tests.hierarchy_crossbar_solve_test
"""
from collections import defaultdict

import numpy as np

from teccl.hierarchy.abstract import abstract
from teccl.hierarchy.lowering import lower_level
from teccl.hierarchy.reconstruct import IntraCellDemand
from teccl.hierarchy.crossbar_solve import (
    _Job, _to_jobs, _schedule_band, _assert_ports, _assert_deadlines, rounds_in,
    schedule_cell)
from teccl.input_data import TopologyParams
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster

# reuse the hand-built coarse-path helpers / fake solver from the identity-resolution test
from teccl.examples.tests.hierarchy_identity_resolution_test import (
    _fake_solver, _single_switch_path, _two_switch_path)


def _hostB_resolution():
    """The Host-B forced-relay scenario from the identity-resolution test: only B sources, so B
    has 3 egress relays (5/6/7 -> g4) plus its internal allgather, and A/C get ingress fan-out."""
    topo = HeteroTaperedCluster(TopologyParams(name="HeteroTaperedCluster", chunk_size=1))
    _, m = abstract(topo)
    A, B, C, T0, T1 = 0, 1, 2, 3, 4
    B_gpus, A_gpus, C_gpus = [4, 5, 6, 7], [0, 1, 2, 3], [8, 9, 10, 11, 12, 13]
    n = 19
    fine_demand = np.zeros((n, n, 1), dtype=np.int32)
    for s in B_gpus:
        for t in A_gpus + C_gpus + [g for g in B_gpus if g != s]:
            fine_demand[s][t][0] = 1
    # 8 units all leaving on g4's single uplink, so they occupy 8 DISTINCT coarse epochs: one
    # chunk per epoch is what that link can carry, and identity resolution now paces each piece to
    # fill a coarse epoch and asserts the result fits (_assert_rate_within_capacity). Overlapping
    # B->A and B->C on epochs 0..3 would be an infeasible coarse solution no real solve emits.
    pcp = {(B, A, 0): [_single_switch_path(B, A, T0, 1.0, k) for k in range(4)],
           (B, C, 0): [_two_switch_path(B, C, T0, T1, 1.0, k) for k in range(4, 8)]}
    solver = _fake_solver(pcp, switch_indices=[T0, T1])
    res = lower_level(solver, m, fine_demand, topo)
    return topo, m, res


def _by_cell(res):
    by_cell = defaultdict(list)
    for d in res.intra_demands:
        by_cell[d.cell].append(d)
    return by_cell


# ------------------------------------------------------------------------------------------
def test_to_jobs_hostB():
    topo, m, res = _hostB_resolution()
    B = 1
    cellB = m.coarse_cells[B]
    demands_B = _by_cell(res)[B]
    jobs = _to_jobs(demands_B, cellB)

    # egress relays -> exactly 3 HARD deliveries 5->4, 6->4, 7->4. Each absorbs its redundant
    # self_distribution twin (5->4 etc), so those 3 self deliveries are deduped away and promoted
    # to hard.
    egress = sorted((j.src, j.dst) for j in jobs if j.hard)
    assert egress == [(5, 4), (6, 4), (7, 4)], egress
    assert all(j.kind == "egress_stage" for j in jobs if j.hard)

    # after dedup the internal allgather leaves 9 soft self deliveries (the 3 that landed on g4
    # merged into the hard relays); 12 direct deliveries total, none with precedence.
    selfj = [j for j in jobs if not j.hard]
    assert len(selfj) == 9, len(selfj)
    assert all(j.kind == "self_distribution" and j.predecessor is None for j in selfj)
    assert len(jobs) == 12, len(jobs)
    # every B gpu still sends its own chunk to the other 3 (invariant across all 12 deliveries)
    src_counts = defaultdict(int)
    for j in jobs:
        src_counts[j.src] += 1
    assert dict(src_counts) == {4: 3, 5: 3, 6: 3, 7: 3}, dict(src_counts)
    print("  [1a] Host-B _to_jobs: 3 hard relays (redundant self-twins deduped) + 9 soft OK")


def _fanouts(landings, n=8, port=8):
    """A cell of n GPUs where GPU g holds landings[g] chunks that all its neighbours want."""
    from teccl.hierarchy.cell import Cell
    cell = Cell(members=list(range(n)) + [port], gpus=list(range(n)), internal_switches=[port])
    owners = [g for g, c in enumerate(landings) for _ in range(c)]
    dem = [IntraCellDemand(cell=0, kind="ingress_distribution", identity=(100 + i, 0), src_gpu=g,
                           dst_gpus=tuple(x for x in range(n) if x != g), volume=1.0,
                           deadline_epoch=7) for i, g in enumerate(owners)]
    return cell, dem


def _check_causal(flows, demands):
    """Every sender holds the chunk before it sends; returns the most hops any delivery took."""
    have = {(d.identity, d.src_gpu): (0, 0) for d in demands}        # -> (round, hops)
    for f in sorted(flows, key=lambda f: f.local_round):
        for i in f.identities:
            at, hops = have.get((i, f.sender), (float("inf"), 0))
            assert at <= f.local_round, (i, f.sender, f.receiver, at, f.local_round)
            assert (i, f.receiver) not in have, f"{i} reaches {f.receiver} twice"
            have[i, f.receiver] = (f.local_round + f.span, hops + 1)
    return max(h for _r, h in have.values())


def test_to_jobs_is_direct():
    """A fan-out is one delivery per wanter from the GPU that holds the data, however lopsided."""
    cell, dem = _fanouts([1, 0, 0, 0, 0, 0, 0, 0])
    jobs = _to_jobs(dem, cell)
    assert sorted((j.src, j.dst) for j in jobs) == [(0, w) for w in range(1, 8)]
    assert all(j.predecessor is None for j in jobs)
    print("  [1b] fan-out -> 7 direct deliveries OK")


# ------------------------------------------------------------------------------------------
def _symmetric_allgather_jobs(n):
    """Every GPU sends its own chunk to every other GPU (soft), the dense allgather pattern."""
    return [_Job(identity=(s, 0), src=s, dst=d, volume=1.0, release_gap=0, deadline_gap=float("inf"),
                 hard=False, kind="self_distribution")
            for s in range(n) for d in range(n) if s != d]


def test_ring_recovery():
    n = 8
    gpus = list(range(n))
    jobs = _symmetric_allgather_jobs(n)
    flows = _schedule_band(jobs, gpus, switch=n, band=0)
    _assert_ports(flows)
    rounds = max(f.local_round for f in flows) + 1
    assert rounds == n - 1, rounds                         # max port load = n-1
    # every round is a permutation: each GPU sends exactly 1 and receives exactly 1
    for r in range(rounds):
        rf = [f for f in flows if f.local_round == r]
        senders = [f.sender for f in rf]
        receivers = [f.receiver for f in rf]
        assert sorted(senders) == gpus and sorted(receivers) == gpus, (r, senders, receivers)
        # ring structure: round r moves every GPU's data to the (i+r+1)-th neighbor
        for f in rf:
            assert (f.receiver - f.sender) % n == r + 1, (r, f.sender, f.receiver)
    print(f"  [2a] ring recovery: {rounds} rounds, each a distance-(r+1) permutation OK")


def test_relay_priority():
    """A hard relay with a far ring-distance still lands in round 0 because hard/EDF outranks the
    symmetric soft traffic sharing its ports."""
    n = 8
    gpus = list(range(n))
    jobs = _symmetric_allgather_jobs(n)
    hard = _Job(identity=(99, 0), src=0, dst=7, volume=1.0, release_gap=0, deadline_gap=0,
                hard=True, kind="egress_stage")
    jobs.append(hard)
    _schedule_band(jobs, gpus, switch=n, band=0)
    _assert_deadlines([hard])
    assert hard.completion_round == 0, hard.completion_round
    print("  [2b] relay priority: far-distance hard job pulled to round 0 OK")


def test_fractional_pack():
    """Two 0.5-volume transfers on the same src/dst pack into ONE round (b-matching, not a strict
    permutation)."""
    gpus = [0, 1, 2]
    j1 = _Job(identity=(0, 0), src=0, dst=1, volume=0.5, release_gap=0, deadline_gap=float("inf"),
              hard=False, kind="self_distribution")
    j2 = _Job(identity=(0, 1), src=0, dst=1, volume=0.5, release_gap=0, deadline_gap=float("inf"),
              hard=False, kind="self_distribution")
    flows = _schedule_band([j1, j2], gpus, switch=3, band=0)
    _assert_ports(flows)
    assert j1.completion_round == 0 and j2.completion_round == 0
    assert max(f.local_round for f in flows) == 0
    print("  [2c] fractional 0.5+0.5 packs into one round, ports safe OK")


def test_broadcast_doubles():
    """One GPU broadcasting to 7: whoever has the chunk passes it on, so the holders double every
    round (3 rounds for 8 GPUs), and further chunks follow about one round apart (the best possible
    is 2 + chunks; the greedy rounds take one more for 4)."""
    for chunks, rounds in ((1, 3), (2, 4), (4, 7)):
        cell, dem = _fanouts([chunks, 0, 0, 0, 0, 0, 0, 0])
        flows = schedule_cell(0, cell, dem)
        _check_fanout_delivery(flows, dem, cell.gpus)
        _check_causal(flows, dem)
        assert rounds_in(flows) == rounds, (chunks, rounds_in(flows))
    print("  [2d] broadcast from one GPU: 1 / 2 / 4 chunks in 3 / 4 / 7 rounds OK")


def test_passed_on_chunk_waits_for_multi_round_arrival():
    """A host at half the round rate (port_cap 0.5) holds a chunk for 2 rounds, so a GPU may pass it
    on only from the round after those (hetero Case 1a W1, H100 hosts)."""
    cell, dem = _fanouts([1, 0, 0, 0], n=4, port=4)
    flows = schedule_cell(0, cell, dem, port_cap=0.5)
    _check_fanout_delivery(flows, dem, cell.gpus)
    _check_causal(flows, dem)
    assert sorted((f.local_round, f.span) for f in flows) == [(0, 2), (2, 2), (2, 2)], flows
    print("  [2e] a passed-on chunk waits for its 2-round arrival OK")


def test_only_the_excess_is_passed_on():
    """28 chunks landing 4/3/4/3/... (the rail256 dual-plane b4 epilogue): the busiest GPU receives
    25, a 4-chunk GPU would send 28. Each hands over about its excess, and the band takes the 25
    rounds no schedule can beat. Equal landings have no excess, so nothing is passed on."""
    cell, dem = _fanouts([4, 3] * 4)
    flows = schedule_cell(0, cell, dem)
    _check_fanout_delivery(flows, dem, cell.gpus)
    assert _check_causal(flows, dem) == 2
    holder = {d.identity: d.src_gpu for d in dem}
    passed_on = sum(f.sender != holder[f.identity] for f in flows)
    assert rounds_in(flows) == 25 and 12 <= passed_on <= 20, (rounds_in(flows), passed_on)

    cell, dem = _fanouts([3] * 8)
    flows = schedule_cell(0, cell, dem)
    assert rounds_in(flows) == 21 and _check_causal(flows, dem) == 1
    print(f"  [2e] uneven landing: 25 rounds (the bound), {passed_on} of 196 passed on; "
          f"even landing: all direct OK")


def test_no_schedule_longer_than_the_holders_need():
    """Random landings: never longer than the busiest port with every send direct, and within one
    round of the busiest receiver (or the doubling time) almost always."""
    import random
    rng, over = random.Random(1), []
    for _ in range(150):
        land = [rng.randint(0, 4) for _ in range(8)]
        if sum(land) < 2:
            continue
        cell, dem = _fanouts(land)
        flows = schedule_cell(0, cell, dem)
        _check_fanout_delivery(flows, dem, cell.gpus)
        _check_causal(flows, dem)
        need = max(sum(land) - c for c in land)
        direct = max(need, 7 * max(land))
        assert need <= rounds_in(flows) <= direct, (land, need, rounds_in(flows), direct)
        over.append(rounds_in(flows) - need)
    assert max(over) <= 2 and sum(over) <= 0.2 * len(over), over
    print(f"  [2e] {len(over)} random landings: {sum(over)} rounds over the bound in total OK")


def test_direct_where_the_finish_allows():
    """The same uneven landing in a band that may take 28 rounds without the collective finishing later:
    every send is direct. 26 rounds are too few for that, so it is handed over as before."""
    from types import SimpleNamespace
    from teccl.hierarchy.crossbar_solve import band_rounds
    from teccl.hierarchy.problem import Subproblem
    from teccl.hierarchy.solve import LevelContext, _CellView, _solve_bottom_cells

    def passed_on(flows, dem):
        holder = {d.identity: d.src_gpu for d in dem}
        return sum(f.sender != holder[f.identity] for f in flows)

    cell, dem = _fanouts([4, 3] * 4)
    [band] = {f.band for f in schedule_cell(0, cell, dem)}
    for free, rounds, direct in ((28, 28, True), (26, 26, False), (0, 25, False)):
        flows = schedule_cell(0, cell, dem, free_rounds={band: free})
        _check_fanout_delivery(flows, dem, cell.gpus)
        assert rounds_in(flows) <= rounds and (passed_on(flows, dem) == 0) == direct, (
            free, rounds_in(flows), passed_on(flows, dem))

    # After the last epoch the slowest cell sets the finish. Alone, the second cell takes 18 rounds by
    # handing over; the first needs 25, so the second sends everything itself, in 21.
    n = 18
    cap = [[0.0] * n for _ in range(n)]
    cells, demands = [], []
    for c, landings in enumerate(([4, 3] * 4, [3, 2] * 4)):
        base, sw = 9 * c, 9 * c + 8
        one, dem = _fanouts(landings)
        for g in range(8):
            cap[base + g][sw] = cap[sw][base + g] = 1.0
        cells.append(type(one)(members=[base + g for g in range(9)], gpus=[base + g for g in range(8)],
                               internal_switches=[sw]))
        demands.append([IntraCellDemand(cell=c, kind=d.kind, identity=d.identity, src_gpu=base + d.src_gpu,
                                        dst_gpus=tuple(base + g for g in d.dst_gpus), volume=1.0,
                                        deadline_epoch=d.deadline_epoch) for d in dem])
    parent = SimpleNamespace(capacity=cap, switch_indices=[8, 17], chunk_size=1, cells=cells)
    ctx = LevelContext()
    ctx.round_rate = 1.0
    sols = _solve_bottom_cells([Subproblem(topology=_CellView(parent, c), demands=d, scale=None, depth=1,
                                           budget_rounds=100, cell_id=i)
                                for i, (c, d) in enumerate(zip(cells, demands))], ctx, num_epochs=1)
    rounds = [max(band_rounds(s.flows).values()) for s in sols]
    moved = [passed_on(s.flows, d) for s, d in zip(sols, demands)]
    assert rounds == [25, 21] and moved[0] > 0 and moved[1] == 0, (rounds, moved)
    print("  [2h] sends are direct wherever that does not finish later: inside an epoch, and after the "
          "last one in every cell but the slowest OK")


# ------------------------------------------------------------------------------------------
def test_overfull_band_is_spread():
    """The MoE combine shape: GPU 0 holds most of the host's data and hands it to its neighbours
    before their network sends. All of it is ready at the start, so readiness puts 40 rounds in band
    0, where 8 fit; spread_over_bands moves each hand-off to a band that has room and still ends
    before the send that needs it."""
    from teccl.hierarchy.bands import PROLOGUE_BAND, release_of, spread_over_bands
    from teccl.hierarchy.cell import Cell
    from teccl.hierarchy.crossbar_solve import band_rounds
    cell = Cell(members=list(range(9)), gpus=list(range(8)), internal_switches=[8])

    def stage(ci, dst, epoch):
        return IntraCellDemand(cell=0, kind="egress_stage", identity=(0, ci), src_gpu=0,
                               dst_gpus=(dst,), volume=1.0, deadline_epoch=epoch)

    # sends of epochs 2..6 each need 8 chunks from GPU 0, on the other GPUs; listed latest first
    dem = [stage(8 * e + i, 1 + i % 7, e) for e in range(6, 1, -1) for i in range(8)]
    assert band_rounds(schedule_cell(0, cell, dem)) == {(0, 0): 40}
    moved = spread_over_bands(dem, budget=8, num_epochs=7)
    flows = schedule_cell(0, cell, moved)
    rounds = band_rounds(flows)
    assert max(rounds.values()) <= 8 and PROLOGUE_BAND not in {b for _c, b in rounds}, rounds
    need = {d.identity: (d.dst_gpus[0], d.deadline_epoch) for d in dem}
    assert len(flows) == len(dem) and all(
        f.receiver == need[f.identity][0] and f.band < need[f.identity][1] for f in flows)

    # Three epochs' worth due by epoch 2: two bands take 16, the other 8 go before the first send.
    tight = [stage(i, 1 + i % 7, 2) for i in range(24)]
    rounds = band_rounds(schedule_cell(0, cell, spread_over_bands(tight, 8, num_epochs=7)))
    assert rounds == {(0, PROLOGUE_BAND): 8, (0, 0): 8, (0, 1): 8}, rounds

    # Fan-outs of arrivals have no deadline: they wait for room, and only the rest runs at the end.
    # The hand-offs, which a send waits for, keep their bands.
    soft = [IntraCellDemand(cell=0, kind="ingress_distribution", identity=(99, i), src_gpu=0,
                            dst_gpus=(1 + i % 7,), volume=1.0, deadline_epoch=1) for i in range(20)]
    out = spread_over_bands(dem[-8:] + soft, 8, num_epochs=4)
    at = [release_of(d) for d in out if d.kind == "ingress_distribution"]
    assert sorted(set(at)) == [2, 3, 4] and at.count(4) == 4, at
    assert all(release_of(d) < 2 for d in out if d.kind == "egress_stage")
    print("  [2f] hand-offs that overfill a band are spread before their sends, prologue only if forced OK")


def test_network_epoch_bound():
    """Two hosts of two GPUs, one NIC each at 1 chunk/epoch (the host's port carries 2). Direct
    sends meet the bound when both NICs are used alike, and not when one GPU holds everything."""
    from teccl.hierarchy.crossbar_solve import LevelTiming, network_epoch_bound
    from types import SimpleNamespace
    coarse = SimpleNamespace(switch_indices=[3], capacity=[[0, 0, 0, 2], [0, 0, 0, 2], [0, 0, 0, 2],
                                                           [2, 2, 2, 0]])
    ids = [(0, i) for i in range(8)]
    t = LevelTiming(epoch_duration=1.0)
    assert network_epoch_bound(coarse, {(0, 1): ids}, t, copies=False) == 4
    assert network_epoch_bound(coarse, {(0, 1): ids[:7]}, t, copies=False) == 4       # rounds up
    # every chunk wanted by both other hosts: leaves twice without copies, once with
    both = {(0, 1): ids, (0, 2): ids}
    assert network_epoch_bound(coarse, both, t, copies=False) == 8
    assert network_epoch_bound(coarse, both, t, copies=True) == 4
    # the receiving side binds too
    assert network_epoch_bound(coarse, {(0, 2): ids, (1, 2): [(1, i) for i in range(8)]}, t,
                               copies=True) == 8
    print("  [2g] epoch bound: busiest cell in or out, copies counted once only where they exist OK")


# ------------------------------------------------------------------------------------------
def _check_fanout_delivery(flows, demands, cell_gpus):
    """Every wanter of every fan-out demand receives exactly the demanded volume (once)."""
    for d in demands:
        if d.kind == "egress_stage":
            continue
        for w in d.dst_gpus:
            if w == d.src_gpu:
                continue
            got = sum(f.volume for f in flows if f.identity == d.identity and f.receiver == w)
            assert abs(got - d.volume) < 1e-6, (d.kind, d.identity, w, got, d.volume)


def test_schedule_cell_hostB_combined():
    """End-to-end on the real HeteroTaperedCluster Host-B resolution: relays + internal allgather
    scheduled together (cell B), and the ingress fan-out from one gateway into A and C."""
    topo, m, res = _hostB_resolution()
    by_cell = _by_cell(res)
    A, B, C = 0, 1, 2

    # ---- cell B: 3 hard egress relays + dense internal allgather ----
    demands_B = by_cell[B]
    flows_B = schedule_cell(B, m.coarse_cells[B], demands_B)   # asserts deadlines + ports inside
    _check_fanout_delivery(flows_B, demands_B, m.coarse_cells[B].gpus)
    # every hard relay lands in a round of its own deadline gap; the switch id is B's NVSwitch (15)
    assert all(f.via_switch == 15 for f in flows_B)
    relay_flows = [f for f in flows_B if f.sender in (5, 6, 7) and f.receiver == 4]
    assert {f.identity for f in relay_flows} == {(5, 0), (6, 0), (7, 0)}, relay_flows
    bands_B = sorted({f.band for f in flows_B})

    # ---- cells A and C: isolated ingress fan-out from one gateway ----
    flows_A = schedule_cell(A, m.coarse_cells[A], by_cell[A])
    _check_fanout_delivery(flows_A, by_cell[A], m.coarse_cells[A].gpus)
    flows_C = schedule_cell(C, m.coarse_cells[C], by_cell[C])
    _check_fanout_delivery(flows_C, by_cell[C], m.coarse_cells[C].gpus)
    # one gateway g0 broadcasts 4 identities, more than it can send in the rounds A needs, so some
    # other A gpu passes chunks on (is a sender) despite owning none of the source data.
    a_senders = {f.sender for f in flows_A}
    assert a_senders - {0}, ("expected other GPUs to pass chunks on in A", a_senders)

    print(f"  [3] schedule_cell Host-B combined: B gaps {bands_B}, "
          f"{len(flows_B)} B-flows / {len(flows_A)} A-flows / {len(flows_C)} C-flows, "
          f"relays land + fan-out delivered, ports & deadlines OK")


def main():
    test_to_jobs_hostB()
    test_to_jobs_is_direct()
    test_ring_recovery()
    test_relay_priority()
    test_fractional_pack()
    test_broadcast_doubles()
    test_passed_on_chunk_waits_for_multi_round_arrival()
    test_only_the_excess_is_passed_on()
    test_no_schedule_longer_than_the_holders_need()
    test_direct_where_the_finish_allows()
    test_overfull_band_is_spread()
    test_network_epoch_bound()
    test_schedule_cell_hostB_combined()
    print("intra-solve step-1/2/3 tests OK")


if __name__ == "__main__":
    main()
