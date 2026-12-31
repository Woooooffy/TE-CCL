"""The unified lowering (teccl/hierarchy/lowering.py): volumes onto real chunks and GPUs.

Gurobi-free (every model here fits HiGHS and the size-limited licence):
  [1] crossed volumes: a chunk leaves on its owner's own uplink, only GPUs without one relay, and the
      relayed chunks take the later epoch
  [2] every GPU has its own uplink: no relays
  [3] a host with one uplink: one relay per chunk, shared by the sends to both destinations
  [4] a switch copy is one send with two branches, charged once to the sender's port
  [5] AllToAll: chunks land on the GPU that wants them when the ports allow it
  [6] landings spread evenly over the GPUs when every GPU wants every chunk
  [7] a chunk forwarded in the epoch right after it lands leaves from the GPU it landed on, chosen for
      room to forward; an epoch later a relay is allowed, and marked as waiting for the landing
  [8] a send lasting two epochs is charged half its chunks in each
  [9] the LP's fractions become whole by cutting chunks, each volume keeping its path and size
  [10] refusals: no placement in whole chunks, an undelivered pair, a direct cell-to-cell link
  [11] kinds: the closed form's chunks are kept to their volumes up to interchangeable ones
  [12] volumes with more room than chunks: the slack is taken from the one that finishes last
  [13] unavoidable relays spread over the GPUs that can take them

Run from the repo root:  python -m teccl.hierarchy.lowering_test
"""
import collections
from types import SimpleNamespace

import numpy as np

from teccl.hierarchy.abstract import HierarchyMapping, abstract
from teccl.hierarchy.cell import Cell
from teccl.hierarchy.lowering import Volume, _lp_volumes, lower_volumes, read_volumes
from teccl.hierarchy.milp_routing import MilpGroup, PreservingDemand
from teccl.input_data import Collective, TopologyParams
from teccl.sends import Branch, Send
from teccl.solvers.demand import build_demand
from teccl.topologies.dsl_topology import DslTopology
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster

MINI = "teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_2nic.topo"


def send(src, epoch, *branches, span=1):
    """A coarse send; each branch is (destination host, coarse switch path)."""
    return Send(identity=(src, 0), sender=src, epoch=epoch, span=span,
                fanout=tuple(Branch(d, via, epoch + span) for d, via in branches))


def hetero():
    topo = HeteroTaperedCluster(TopologyParams(name="HeteroTaperedCluster", chunk_size=1))
    return topo, abstract(topo)[1]


def dsl(path):
    topo = DslTopology(TopologyParams(name="T", chunk_size=1, topo_file=path))
    return topo, abstract(topo)[1]


def star(*hosts):
    """Hosts on one switch, each a list of its GPUs' (uplink, downlink) in GB/s. GPUs are numbered
    through the hosts, and the switch is node len(hosts) of the coarse level."""
    n, H = sum(map(len, hosts)), len(hosts)
    links = [link for ports in hosts for link in ports]
    host_of = [h for h, ports in enumerate(hosts) for _ in ports]
    gpus = [[g for g in range(n) if host_of[g] == h] for h in range(H)]
    mapping = HierarchyMapping(
        fine_to_coarse=dict(enumerate(host_of)) | {n: H},
        coarse_cells={h: Cell(members=list(gs), gpus=list(gs)) for h, gs in enumerate(gpus)},
        coarse_passthrough={H: n},
        boundary_gpu={(h, H): [g for g in gs if any(links[g])] for h, gs in enumerate(gpus)},
        num_coarse=H + 1)
    capacity = [[0.0] * (n + 1) for _ in range(n + 1)]
    for g, (up, down) in enumerate(links):
        capacity[g][n], capacity[n][g] = float(up), float(down)
    return SimpleNamespace(capacity=capacity, switch_indices=[n], chunk_size=1), mapping


def two_hosts(gpus, rate):
    return star([(rate, rate)] * gpus, [(rate, rate)] * gpus)


def demand(n, wants, chunks=1):
    """wants: {(owner, chunk): GPUs}"""
    out = np.zeros((n, n, chunks), dtype=np.int32)
    for (s, c), gpus in wants.items():
        for t in gpus:
            out[s][t][c] = 1
    return out


def lower(volumes, mapping, fine, topo, epoch, cut=1, slack=0):
    """Lower, then check what must hold for every input: each chunk reaches every host that wants it
    once, and every sender holds what it sends -- as owner, by landing, or by a relay in time."""
    res = lower_volumes(volumes, cut, mapping, fine, topo, epoch, slack=slack)
    f2c, landed = mapping.fine_to_coarse, collections.defaultdict(dict)
    for p in res.pieces:
        for b in p.fanout:
            assert f2c[b.receiver] not in landed[p.identity], (p, "lands twice in one host")
            landed[p.identity][f2c[b.receiver]] = (b.receiver, b.ready)
    relays = {(d.identity, g): d for d in res.intra_demands if d.kind == "egress_stage"
              for g in d.dst_gpus}
    for s, t, c in zip(*np.nonzero(fine)):
        if f2c[s] != f2c[t]:
            for j in range(cut):
                assert f2c[t] in landed[s, c * cut + j], (s, c, j, "never reaches", t)
    for p in res.pieces:
        host, owner = f2c[p.sender], p.identity[0]
        at, since = (owner, 0) if host == f2c[owner] else landed[p.identity][host]
        assert since <= p.epoch, p
        assert p.sender == at or (p.identity, p.sender) in relays, (p, "sends what it does not hold")
    return res


def relays_of(res):
    return [d for d in res.intra_demands if d.kind == "egress_stage"]


def landings(res, mapping, host):
    return [(p.identity, b.receiver, b.ready) for p in res.pieces for b in p.fanout
            if mapping.fine_to_coarse[b.receiver] == host]


def refused(error, text, *args, **kwargs):
    try:
        lower(*args, **kwargs)
    except error as e:
        assert text in str(e), e
        return
    raise AssertionError(f"expected {error.__name__}: {text}")


# ------------------------------------------------------------------------------------------------
def test_uncrossed():
    # Host 0: g0 owns the uplink to T0 (3), g1 the one to T1 (4), g2 and g3 none. One chunk leaves on
    # each uplink in each of two epochs.
    topo, m = hetero()
    volumes = [Volume(0, (1, 2), 1, (send(0, e, (1, (3,)), (2, (3,))),)) for e in (0, 1)]
    volumes += [Volume(0, (1, 2), 1, (send(0, e, (1, (4, 3)), (2, (4,))),)) for e in (0, 1)]
    fine = demand(len(topo.capacity), {(g, 0): range(4, 14) for g in range(4)})
    res = lower(volumes, m, fine, topo, 0.04)
    left = {p.identity[0]: (p.sender, p.epoch) for p in res.pieces}
    assert left[0] == (0, 0) and left[1] == (1, 0), left
    assert {left[2], left[3]} == {(0, 1), (1, 1)}, left
    assert sorted(d.src_gpu for d in relays_of(res)) == [2, 3], relays_of(res)
    print("  [1] own uplinks first, 2 relays, both in the later epoch")


def test_no_relay():
    topo, m = two_hosts(2, 100)
    fine = demand(5, {(g, 0): (2, 3) for g in (0, 1)})
    res = lower([Volume(0, (1,), 1, (send(0, e, (1, (2,))),)) for e in (0, 1)], m, fine, topo, 0.02)
    assert not relays_of(res) and all(p.sender == p.identity[0] for p in res.pieces), res.pieces
    print("  [2] every GPU on its own uplink, no relays")


def test_relay_shared():
    # Host 1's only uplink is g4. Its chunks go to host 0 and host 2 in separate sends, one per epoch.
    topo, m = hetero()
    volumes = [Volume(1, (0,), 1, (send(1, e, (0, (3,))),)) for e in range(4)]
    volumes += [Volume(1, (2,), 1, (send(1, e, (2, (3, 4))),)) for e in range(4, 8)]
    fine = demand(len(topo.capacity),
                  {(g, 0): [t for t in range(14) if t != g] for g in range(4, 8)})
    res = lower(volumes, m, fine, topo, 0.02)
    got = sorted((d.identity, d.src_gpu, d.dst_gpus) for d in relays_of(res))
    assert got == [((g, 0), g, (4,)) for g in (5, 6, 7)], got
    print("  [3] one relay per chunk, serving the sends to both hosts")


def test_switch_copy():
    topo, m = hetero()
    volumes = [Volume(1, (0, 2), 1, (send(1, e, (0, (3,)), (2, (3,))),)) for e in range(4)]
    fine = demand(len(topo.capacity),
                  {(g, 0): [*range(4), *range(8, 14)] for g in range(4, 8)})
    res = lower(volumes, m, fine, topo, 0.02)          # g4's uplink: exactly one chunk per epoch
    assert len(res.pieces) == 4 and all(len(p.fanout) == 2 for p in res.pieces), res.pieces
    print("  [4] a switch copy is one send, charged once")


def test_lands_on_wanter():
    topo, m = two_hosts(4, 50)
    fine = demand(9, {(s, t - 4): (t,) for s in range(4) for t in range(4, 8)}, chunks=4)
    res = lower([Volume(0, (1,), 4, (send(0, e, (1, (2,))),)) for e in range(4)], m, fine, topo, 0.02)
    assert not relays_of(res)
    assert all(g == d[1] + 4 for d, g, _e in landings(res, m, 1)), landings(res, m, 1)
    print("  [5] all 16 AllToAll chunks leave from their owner and land on their wanter")


def test_spread():
    # 6 hosts send 4 chunks each to host 0, whose 8 downlinks could take them all on 6 GPUs.
    topo, m = star([(200, 200)] * 8, *[[(50, 50)] * 4] * 6)
    volumes = [Volume(h, (0,), 4, (send(h, 0, (0, (7,))),)) for h in range(1, 7)]
    fine = demand(33, {(g, 0): range(8) for g in range(8, 32)})
    res = lower(volumes, m, fine, topo, 0.02)
    per_gpu = collections.Counter(g for _d, g, _e in landings(res, m, 0))
    assert per_gpu == {g: 3 for g in range(8)}, per_gpu
    print("  [6] 24 chunks land 3 on each of 8 GPUs")


def test_forward():
    # Host 3 is GPUs 6 and 7, both on leaf1 with two chunks per epoch each way. It forwards two chunks of
    # host 0 to host 2 while its own two fill one GPU's uplink.
    topo, m = dsl(MINI)
    leaf0, leaf1, spine = 4, 5, 6
    assert m.boundary_gpu[(3, leaf1)] == [6, 7]

    def run(forward_epoch, own):
        volumes = [Volume(0, (2, 3), 2, (send(0, 0, (3, (leaf0, spine, leaf1))),
                                         send(3, forward_epoch, (2, (leaf1,)))))]
        volumes += [Volume(3, (2,), 2, (send(3, forward_epoch, (2, (leaf1,))),))] if own else []
        wants = {(0, c): (4, 5, 6, 7) for c in range(2)}
        wants |= {(6, c): (4, 5) for c in range(2)} if own else {}
        return lower(volumes, m, demand(len(topo.capacity), wants, chunks=2), topo, 0.16)

    res = run(1, own=True)
    assert {g for d, g, _e in landings(res, m, 3)} == {7}, landings(res, m, 3)
    assert not relays_of(res), relays_of(res)
    assert not relays_of(run(2, own=True)), "a relay the landing could have avoided"
    # Host 1 can only take the two chunks in on both its GPUs, and only GPU 2 can send them on.
    topo, m = star([(100, 0)], [(0, 50), (100, 50)], [(0, 50), (0, 50)])
    fine = demand(6, {(0, c): (1, 2, 3, 4) for c in range(2)}, chunks=2)

    def relayed(forward_epoch):
        return ([Volume(0, (1, 2), 2, (send(0, 0, (1, (3,))), send(1, forward_epoch, (2, (3,)))))],
                m, fine, topo, 0.02)

    [relay] = relays_of(lower(*relayed(2)))
    assert (relay.src_gpu, relay.dst_gpus, relay.release_band) == (1, (2,), 1), relay
    refused(RuntimeError, "no placement", *relayed(1))             # no time for the relay
    print("  [7] forwards leave from where they landed; relayed only with an epoch to spare")


def test_two_epoch_send():
    topo, m = two_hosts(1, 50)                             # one chunk per 0.02 s epoch
    fine = demand(3, {(0, c): (1,) for c in range(2)}, chunks=2)
    res = lower([Volume(0, (1,), 2, (send(0, 0, (1, (2,)), span=2),))], m, fine, topo, 0.02)
    assert len(res.pieces) == 2 and all(p.span == 2 for p in res.pieces)
    refused(RuntimeError, "no placement", [Volume(0, (1,), 2, (send(0, 0, (1, (2,))),))], m, fine,
            topo, 0.02)
    print("  [8] a two-epoch send is charged half in each epoch")


def test_lp_volumes():
    # Four chunks a pair, solved in units of 4: thirds and sixths of a unit, off by the solver's noise.
    topo, m = two_hosts(4, 50)
    def path(volume, epoch):                            # destination first, as the LP hands them over
        return [(0, 2, 1, 0, volume, epoch), (0, 0, 2, 0, volume, epoch)]
    solution = SimpleNamespace(
        per_chunk_flow_paths={(0, 1, 0): [path(1 / 3 + 1e-6, 0), path(1 / 6 - 1e-6, 1),
                                          path(0.5, 2)]},
        topology=SimpleNamespace(switch_indices=[2]), epoch_duration=0.02)
    volumes, cut = _lp_volumes(solution, m, 4)
    assert cut == 3 and {v.sends[0].epoch: v.size for v in volumes} == {0: 4, 1: 2, 2: 6}, (cut, volumes)
    fine = demand(9, {(s, 0): range(4, 8) for s in range(4)})
    res = lower(volumes, m, fine, topo, 0.04, cut=cut)
    assert res.subdivision == 3 and len(res.pieces) == 12
    print("  [9] LP volumes 4/3, 2/3 and 2 chunks: cut 3, sizes 4, 2 and 6")


def test_refusals():
    # The link takes one chunk per epoch, but as two half-chunk ports.
    topo, m = two_hosts(2, 25)
    fine = demand(5, {(0, 0): (2, 3)})
    refused(RuntimeError, "no placement", [Volume(0, (1,), 1, (send(0, 0, (1, (2,))),))], m, fine,
            topo, 0.02)
    refused(RuntimeError, "delivered nothing", [Volume(1, (0,), 1, (send(1, 0, (0, (2,))),))], m, fine,
            topo, 0.04)
    refused(NotImplementedError, "direct cell-to-cell", [Volume(0, (1,), 1, (send(0, 0, (1, ())),))],
            m, fine, topo, 0.04)
    print("  [10] refused: no fit in whole chunks, an undelivered pair, a direct link")


def test_carried_chunks():
    topo, m = two_hosts(2, 50)
    fine = demand(5, {(s, t - 2): (t,) for s in (0, 1) for t in (2, 3)}, chunks=2)
    first = ((0, 0), (1, 1))
    volumes = [Volume(0, (1,), 2, (send(0, 0, (1, (2,))),), carried=first),
               Volume(0, (1,), 2, (send(0, 1, (1, (2,))),), carried=((0, 1), (1, 0)))]
    res = lower(volumes, m, fine, topo, 0.02)
    assert {p.identity for p in res.pieces if p.epoch == 0} == set(first), res.pieces
    assert not relays_of(res) and all(g == d[1] + 2 for d, g, _e in landings(res, m, 1))
    print("  [11] the closed form's chunks stay in their volumes")


def test_partly_filled():
    topo, m = two_hosts(2, 100)                                         # 2 chunks per GPU and epoch
    ids = [(g, c) for g in (0, 1) for c in range(3)]
    group = MilpGroup(cell=0, dest_cells=(1,), identities=ids, holders={d: d[0] for d in ids},
                      columns=[0, 1], fills=[4, 2])
    solution = SimpleNamespace(
        step_a="integral", milp_demand=PreservingDemand(tensor=[], b=4, policy="holder", groups=[group]),
        sends={(0, 0): [send(0, 1, (1, (2,)))], (0, 1): [send(0, 0, (1, (2,)))]})
    volumes, cut = read_volumes(solution, m, 1)
    assert cut == 1
    fine = demand(5, {d: (2, 3) for d in ids}, chunks=3)
    res = lower(volumes, m, fine, topo, 0.02, slack=3)
    assert collections.Counter(p.epoch for p in res.pieces) == {0: 4, 1: 2}, res.pieces
    refused(AssertionError, "carry 8 chunks for a demand of 6", volumes, m, fine, topo, 0.02)
    print("  [12] 6 chunks in two columns of 4: the later one carries 2")


def test_relays_spread():
    # GPUs 0-3 have no uplink; either of 4 and 5 could send all four chunks.
    topo, m = star([(0, 50)] * 4 + [(200, 50)] * 2, [(50, 200)] * 2)
    fine = demand(9, {(g, 0): (6, 7) for g in range(4)})
    res = lower([Volume(0, (1,), 4, (send(0, 0, (1, (2,))),))], m, fine, topo, 0.02)
    into = collections.Counter(d.dst_gpus[0] for d in relays_of(res))
    assert into == {4: 2, 5: 2}, into
    print("  [13] 4 relays go 2 and 2, not 4 to one GPU")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("lowering_test OK")
