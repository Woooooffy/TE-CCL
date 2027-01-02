"""
Gurobi-free tests for the full-mesh cell solver (teccl.hierarchy.mesh_solve).

  [1] what counts as a full mesh, and which row of the dispatch table serves it; the DSL fixture's
      H200 NVL host is one.
  [2] even demands (allgather, alltoall) take the busiest-link bound, sent direct.
  [3] data landing on one or two GPUs of the cell: chunks go to one receiver each and on from there,
      within one hop of the receivers' bound, against V rounds direct.
  [4] links slower than the round rate, half chunks, a second band and hard staging.
  [5] random demands: the schedule is valid and never longer than direct.
  [6] spread_over_bands budgets each link, not each port.

Run from the repo root (in the teccl env):  python -m teccl.examples.tests.hierarchy_mesh_solve_test
"""
import math
import random
from collections import defaultdict
from types import SimpleNamespace

from teccl.hierarchy import solve
from teccl.hierarchy.bands import release_of, spread_over_bands
from teccl.hierarchy.cell import Cell
from teccl.hierarchy.crossbar_solve import band_rounds
from teccl.hierarchy.mesh_solve import is_full_mesh, schedule_cell
from teccl.hierarchy.reconstruct import IntraCellDemand


def _graph(n, edges, switches=(), passive=()):
    cap = [[0.0] * n for _ in range(n)]
    for u, v, *rate in edges:
        cap[u][v] = rate[0] if rate else 1.0
    return SimpleNamespace(capacity=cap, switch_indices=list(switches), passive_indices=list(passive))


def _mesh_edges(nodes):
    return [(u, v) for u in nodes for v in nodes if u != v]


def _demand(identity, src, dst, kind="self_distribution", epoch=0, volume=1.0):
    return IntraCellDemand(cell=0, identity=identity, src_gpu=src, dst_gpus=tuple(dst),
                           deadline_epoch=epoch, kind=kind, volume=volume)


def _cell(n=4):
    return Cell(members=list(range(n)), gpus=list(range(n)), internal_switches=[])


def _broadcasts(per_gpu, **kw):
    """GPU g sends per_gpu[g] chunks to every other GPU."""
    n = len(per_gpu)
    return [_demand((g, c), g, [t for t in range(n) if t != g], **kw)
            for g, k in enumerate(per_gpu) for c in range(k)]


def _receiver_bound(per_gpu):
    n = len(per_gpu)
    return math.ceil((sum(per_gpu) - min(per_gpu)) / (n - 1))


def _rounds(flows, band=0):
    return band_rounds(flows).get((0, band), 0)


def test_dispatch():
    mesh = _graph(4, _mesh_edges(range(4)))
    row = lambda g, cell_fabric=True: getattr(solve._memoized_row(g, cell_fabric), "name", None)
    assert is_full_mesh(mesh) and row(mesh) == "mesh"
    assert row(mesh, cell_fabric=False) is None, "a LEVEL that is a mesh needs a real solve"
    assert row(_graph(2, _mesh_edges(range(2)))) == "mesh", "a 2-way bridge"
    assert row(_graph(3, _mesh_edges(range(3)))) == "ring"
    assert not is_full_mesh(_graph(4, _mesh_edges(range(4))[1:])), "one link missing"
    assert not is_full_mesh(_graph(4, _mesh_edges(range(4))[1:] + [(0, 1, 2.0)])), "unequal links"
    assert is_full_mesh(_graph(6, _mesh_edges(range(4)), passive=[4, 5])), "others are masked out"
    star = _graph(5, [e for g in range(4) for e in ((g, 4), (4, g))], switches=[4])
    assert not is_full_mesh(star) and row(star) == "crossbar"

    from teccl.input_data import TopologyParams
    from teccl.topologies.dsl_topology import DslTopology
    topo = DslTopology(TopologyParams(name="mesh_hosts", chassis=1, chunk_size=1,
                                      topo_file="teccl/topologies/dsl_test_files/mesh_hosts.topo"))
    assert [row(solve._CellView(topo, c)) for c in topo.cells] == ["mesh", "mesh", "crossbar"]
    print("  [1] dispatch OK: 2- and 4-GPU meshes, and the fixture's H200 NVL hosts")


def test_even():
    flows = schedule_cell(0, _cell(), _broadcasts([3] * 4))
    assert _rounds(flows) == 3 and len(flows) == 36
    pairs = [_demand((s, 4 * c + t), s, [t]) for s in range(4) for t in range(4) if s != t
             for c in range(2)]
    flows = schedule_cell(0, _cell(), pairs)
    assert _rounds(flows) == 2 and len(flows) == len(pairs)
    print("  [2] even demands OK: allgather and alltoall at the link bound, direct")


def test_uneven():
    seen = {}
    for per_gpu in ([12, 0, 0, 0], [6, 0, 6, 0], [7, 0, 5, 1], [9, 3, 0, 0]):
        got = _rounds(schedule_cell(0, _cell(), _broadcasts(per_gpu)))
        bound = _receiver_bound(per_gpu)
        assert bound <= got <= bound + 1, (per_gpu, got, bound)
        assert got < max(per_gpu), "direct needs one round per chunk of the busiest GPU"
        seen[tuple(per_gpu)] = f"{got} (bound {bound}, direct {max(per_gpu)})"
    print(f"  [3] uneven landings OK: rounds {seen}")


def test_spans_bands_hard():
    # A link six times slower than the round rate (H200 NVL's 150 GB/s beside a B200's 900).
    six = [6 * _rounds(schedule_cell(0, _cell(), _broadcasts(p))) for p in ([2] * 4, [6, 0, 0, 0])]
    got = [_rounds(schedule_cell(0, _cell(), _broadcasts(p), port_cap=1 / 6))
           for p in ([2] * 4, [6, 0, 0, 0])]
    assert got == six, (got, six)
    # Two half chunks share a round; one chunk fan-outs go direct (a hop would only add a round).
    halves = [_demand((0, c), 0, [1], volume=0.5) for c in range(4)]
    assert _rounds(schedule_cell(0, _cell(), halves)) == 2
    # Staging for epoch 0 runs in the prologue; an epoch-1 arrival is fanned out from band 2.
    mixed = [_demand((0, 0), 0, [1], kind="egress_stage", epoch=0),
             _demand((9, 0), 2, [0, 1, 3], kind="ingress_distribution", epoch=1)]
    flows = schedule_cell(0, _cell(), mixed)
    assert sorted((f.band, f.hard) for f in flows) == [(-1, True)] + [(2, False)] * 3
    assert all(b.via == () for f in flows for b in f.fanout), "direct links name no switch"
    print("  [4] slow links, half chunks, bands and staging OK")


def test_random():
    rng = random.Random(0)
    better = 0
    for _ in range(200):
        n = rng.choice([2, 3, 4, 5, 8])
        dem = []
        for k in range(rng.randint(1, 30)):
            src = rng.randrange(n)
            others = [t for t in range(n) if t != src]
            dem.append(_demand((src, k), src, rng.sample(others, rng.randint(1, n - 1)),
                               volume=rng.choice([1.0, 1.0, 0.5])))
        cap = rng.choice([1.0, 0.5, 1 / 3])
        # schedule_cell itself asserts link capacity, causality and delivery.
        flows = schedule_cell(0, _cell(n), dem, port_cap=cap)
        delivered = [(i, f.receiver) for f in flows for i in f.identities]
        assert len(delivered) == len(set(delivered)) == sum(len(d.dst_gpus) for d in dem)
        direct = defaultdict(float)
        for d in dem:
            for t in d.dst_gpus:
                direct[d.src_gpu, t] += math.ceil(d.volume / cap - 1e-9)
        assert _rounds(flows) <= max(direct.values())
        better += _rounds(flows) < max(direct.values())
    print(f"  [5] 200 random cells OK: each chunk reaches each GPU once; {better} beat direct")


def test_budget():
    dem = _broadcasts([4, 0, 0, 0])
    assert {release_of(d) for d in spread_over_bands(dem, 4, num_epochs=3, per_link=True)} == {0}
    assert {release_of(d) for d in spread_over_bands(dem, 4, num_epochs=3)} == {0, 1, 2, 3}, \
        "4 chunks to 3 GPUs is 12 on a port"
    print("  [6] band budget OK: per link")


if __name__ == "__main__":
    for test in (test_dispatch, test_even, test_uneven, test_spans_bands_hard, test_random, test_budget):
        test()
    print("hierarchy_mesh_solve_test OK")
