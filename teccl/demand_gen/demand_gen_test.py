"""The demand generators (teccl/demand_gen), Gurobi-free.

  [1] patterns against hand-computed matrices: nccl_spread at spread 0 / 0.5 / 1, rccl_rotated
  [2] MoE: uniform popularity is a uniform matrix; a measured load; zipf with the hot experts spread
      and packed; a token's top-k experts are distinct, against every ordered draw enumerated;
      separate attention and expert GPUs; combine = the transpose
  [3] FSDP shards: proportional to the weights, a common unit, copy and reduce
  [4] matrix and counts files; ragged, fractional and wrong-size ones refused
  [5] random demands: reproducible from the seed, within the size range and alignment, the right
      number of participants
  [6] the command line writes the file its recorded command reproduces; every demand file in
      teccl/demands is exactly what its command generates today
  [7] an old "12-Demand" section converts to the transfers it stood for

    PYTHONPATH=. python -m teccl.demand_gen.demand_gen_test
"""
import contextlib
import glob
import io
import itertools
import json
import os
import shlex
import tempfile

import numpy as np

from teccl.demand_gen.__main__ import generate, main
from teccl.demand_gen.applications import distinct_topk_probability, fsdp, moe
from teccl.demand_gen.basic import from_counts, from_matrix, read_counts_file, read_matrix_file
from teccl.demand_gen.patterns import nccl_spread, random_demand, rccl_rotated
from teccl.demand_gen.upgrade import upgrade_section
from teccl.solvers.demand import load_demand
from teccl.solvers.demand_layout import section_layout


def _refused(f, *needles):
    try:
        f()
    except (ValueError, KeyError) as e:
        for needle in needles:
            assert needle in str(e), (needle, str(e))
        return
    raise AssertionError("accepted")


def _bytes(req):
    return {(t.src, t.dsts): t.bytes for t in req.transfers}


def test_patterns():
    assert (nccl_spread(4, 4096, 4, 0.0) == 1024).all()
    half = nccl_spread(4, 4096, 4, 0.5)
    assert half[0].tolist() == [512, 848, 1184, 1536] and half[1].tolist() == [1536, 512, 848, 1184]
    full = nccl_spread(4, 4096, 4, 1.0)
    assert full[0].tolist() == [0, 672, 1360, 2048]
    assert (full % 16 == 0).all() and (full.sum(axis=1) <= 4096).all()
    rot = rccl_rotated(4, 64)                  # chunk 32, remainder 64 elements, 4-byte elements
    assert rot[0].tolist() == [256, 128, 256, 384] and rot[1].tolist() == [128, 256, 384, 256]
    assert (rot.sum(axis=1) == 64 * 4 * 4).all()
    _refused(lambda: nccl_spread(4, 4096, 3), "divide 16")
    print("  [1] nccl_spread x3 and rccl_rotated match the hand-computed matrices")


def test_moe():
    four = [0, 1, 2, 3]
    uniform = _bytes(moe(four, four, 2, tokens=100, token_bytes=10, top_k=2))
    assert len(uniform) == 16 and set(uniform.values()) == {500}
    load = _bytes(moe(four, four, 2, 100, 10, 2, load=[4, 3, 2, 1, 0, 0, 0, 0]))
    assert load == {(s, (t,)): b for s in four for t, b in ((0, 1400), (1, 600))}
    two = [0, 1]
    spread = _bytes(moe(two, two, 2, 25, 1, 1, zipf=1.0))
    packed = _bytes(moe(two, two, 2, 25, 1, 1, zipf=1.0, hot="packed"))
    # p ∝ (12, 6, 4, 3)/25 by popularity rank; spread deals ranks 0, 2 to GPU 0, packed 0, 1.
    assert (spread[0, (0,)], spread[0, (1,)]) == (16, 9)
    assert (packed[0, (0,)], packed[0, (1,)]) == (18, 7)
    assert _bytes(moe(two, two, 1, [10, 30], 1, 1)) == {
        (0, (0,)): 5, (0, (1,)): 5, (1, (0,)): 15, (1, (1,)): 15}

    # Distinct picks: against the enumeration of every ordered draw of k different experts.
    for w, k in (([12, 6, 4, 3], 2), ([9, 1, 1, 1, 0.01], 3), ([1, 1, 1], 3), ([5, 0, 2, 1], 2)):
        exact = np.zeros(len(w))
        for draw in itertools.permutations([e for e in range(len(w)) if w[e]], k):
            prob, left = 1.0, float(sum(w))
            for e in draw:
                prob, left = prob * w[e] / left, left - w[e]
            exact[list(draw)] += prob
        assert np.allclose(distinct_topk_probability(w, k), exact, atol=1e-8)
    picks = distinct_topk_probability(np.arange(1, 65) ** -1.2, 8)
    assert picks.max() < 1 and (np.diff(picks) < 0).all() and np.isclose(picks.sum(), 8)

    pools = dict(attention=[8, 9], experts=[2, 5], experts_per_gpu=2, tokens=[10, 30],
                 token_bytes=1000, top_k=2, zipf=1.0, hot="packed")
    out, back = _bytes(moe(**pools)), _bytes(moe(phase="combine", **pools))
    assert {k[0] for k in out} == {8, 9} and {k[1] for k in out} == {(2,), (5,)}
    assert [sum(b for (s, _t), b in out.items() if s == g) for g in (8, 9)] == [20000, 60000]
    assert back == {(t, (s,)): b for (s, (t,)), b in out.items()}

    for bad in (lambda: moe(two, two, 2, 1, 1, 2, load=[3, 1, 1, 0]),       # 1.2 picks of one
                lambda: moe(two, two, 2, 1, 1, 2, load=[1, 0, 0, 0]),
                lambda: moe(two, two, 2, 1, 1, 2, load=[1, 1, 1]),          # 3 loads, 4 experts
                lambda: moe(two, two, 1, 1, 1, 1, phase="gather"),
                lambda: moe(two, two, 1, 1, 1, 3),                          # top_k > experts
                lambda: moe(two, two, 1, 1, 1, 1, load=[1, 1], hot="spread"),
                lambda: moe(two, two, 1, [1, 2, 3], 1, 1)):
        _refused(bad)
    print("  [2] MoE: uniform, load, zipf spread / packed, distinct top-k x4, separate pools, combine")


def test_fsdp():
    req = fsdp(1000, [([0, 1], 80), ([2, 3], 180)], align=8)        # 1000 / 26 = 38 -> 32
    everyone = (0, 1, 2, 3)
    assert _bytes(req) == {(g, everyone): 32 * w for g, w in ((0, 4), (1, 4), (2, 9), (3, 9))}
    assert (req.name, req.op) == ("allgatherv", "copy")
    rs = fsdp(1000, [([0, 1], 80), ([2, 3], 180)], align=8, op="reduce")
    assert (rs.name, rs.op) == ("reduce_scatterv", "reduce") and rs.transfers == req.transfers
    _refused(lambda: fsdp(1000, [([0, 1], 1), ([1, 2], 1)]), "two groups")
    _refused(lambda: fsdp(10, [([0, 1], 80), ([2, 3], 180)], align=8), "less than one")
    print("  [3] FSDP: shards are weight x one aligned unit, as a copy and as a reduction")


def test_files():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.txt")

        def put(text):
            with open(path, "w") as f:
                f.write(text)
        put("0 7 9\n3 0 1\n2 5 0\n")
        assert _bytes(from_matrix(read_matrix_file(path), [4, 6, 8])) == {
            (4, (6,)): 7, (4, (8,)): 9, (6, (4,)): 3, (6, (8,)): 1, (8, (4,)): 2, (8, (6,)): 5}
        _refused(lambda: from_matrix(read_matrix_file(path), [4, 6]), "must be 2 x 2")
        put("1 2\n3\n")
        _refused(lambda: read_matrix_file(path), "square")
        put("1 2.5\n3 4\n")
        _refused(lambda: read_matrix_file(path), "integer")
        put("3\n0\n12\n")
        req = from_counts(read_counts_file(path), [1, 2, 3])
        assert _bytes(req) == {(1, (1, 2, 3)): 3, (3, (1, 2, 3)): 12} and req.ranks == (1, 2, 3)
        _refused(lambda: from_counts(read_counts_file(path), [1, 2]), "must hold 2 numbers")
        _refused(lambda: from_counts([1, -2], [1, 2]), "non-negative")
    print("  [4] matrix and counts files read; ragged, fractional and wrong-size ones refused")


def test_random():
    gpus = list(range(32))
    for shape in ("alltoallv", "allgatherv", "reduce_scatterv"):
        args = dict(shape=shape, gpus=gpus, low=1000, high=10 ** 6, participants=12, align=64)
        a, b, c = (random_demand(seed=s, **args) for s in (7, 7, 8))
        assert a == b and a != c
        assert len(a.ranks) == 12 and set(a.ranks) <= set(gpus) and a.name == shape
        assert all(1000 <= t.bytes <= 10 ** 6 and t.bytes % 64 == 0 for t in a.transfers)
    full = random_demand("alltoallv", gpus, 4, 4, seed=0)
    assert len(full.transfers) == 32 * 31 and all(t.network for t in full.transfers)
    sparse = random_demand("alltoallv", gpus, 4, 4, seed=0, density=0.25)
    assert 0.18 < len(sparse.transfers) / (32 * 31) < 0.32
    log = random_demand("alltoallv", gpus, 10 ** 3, 10 ** 9, seed=1, align=1, log=True)
    below = np.mean([t.bytes < 10 ** 6 for t in log.transfers])
    assert 0.4 < below < 0.6, below                            # half the decades, half the pairs
    for bad in (dict(participants=33), dict(participants=1), dict(density=0.0), dict(low=0),
                dict(low=5, high=7, align=8)):
        _refused(lambda: random_demand("alltoallv", gpus, **{**dict(low=4, high=8, seed=0), **bad}))
    print("  [5] random demands: same seed same demand, sizes in range and aligned, participants "
          "and density as asked")


def test_command_line():
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        out = os.path.join(d, "x.json")
        main(["random", "alltoallv", "--gpus", "0-3,8", "--participants", "3", "--min-bytes", "10",
              "--max-bytes", "99", "--seed", "3", "--name", "my-pattern", "-o", out])
        req = load_demand(out)
        with open(out) as f:
            argv = shlex.split(json.load(f)["generated_by"])[3:]
        assert req.name == "my-pattern" and len(req.ranks) == 3 and generate(argv) == (req, out)
    files = sorted(glob.glob("teccl/demands/*.json"))
    assert files, "run from the repo root"
    for path in files:
        with open(path) as f:
            command = shlex.split(json.load(f)["generated_by"])
        assert command[:3] == ["python", "-m", "teccl.demand_gen"], path
        assert generate(command[3:]) == (load_demand(path), path), path
    print(f"  [6] the recorded command reproduces the file: a random one and the {len(files)} in "
          f"teccl/demands")


def test_upgrade():
    old = {"collective": "alltoallv", "unit_bytes": 10, "rounding": "ceil", "refinement": 2,
           "layout": {"kind": "alltoall", "ranks": [1, 4], "counts": [[1, 2], [0, 3]]},
           "requested_bytes": [[5, 20], [0, 21]], "report": {"x": 1}}
    new = upgrade_section(old)
    assert new["op"] == "copy" and new["report"] == {"x": 1} and new["refinement"] == 2
    assert [(b.src, b.dsts, b.chunks) for b in section_layout(new).blocks] == [
        (1, (1,), 1), (1, (4,), 2), (4, (4,), 3)]
    old = {"collective": "reduce_scatterv", "unit_bytes": 10, "refinement": 1, "rounding": "ceil",
           "layout": {"kind": "allgather", "ranks": [1, 4, 5], "counts": [2, 0, 1]},
           "requested_bytes": [15, 0, 10]}
    new = upgrade_section(old)
    assert new["op"] == "reduce" and new["transfers"][0] == {
        "src": [1, 4, 5], "dst": 1, "bytes": 15, "chunks": 2}
    assert section_layout(new).ranks == (1, 4, 5) and len(new["transfers"]) == 2
    _refused(lambda: section_layout(old), "upgrade-schedule")
    print("  [7] old 12-Demand sections convert, and are refused with the command that does it")


if __name__ == "__main__":
    print("demand generators")
    test_patterns()
    test_moe()
    test_fsdp()
    test_files()
    test_random()
    test_command_line()
    test_upgrade()
    print("demand_gen tests OK")
