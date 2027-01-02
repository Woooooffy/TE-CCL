"""The demand generators (teccl/demand_gen), Gurobi-free.

  [1] patterns against hand-computed matrices: nccl_spread at spread 0 / 0.5 / 1, rccl_rotated
  [2] sampled MoE: row sums, pick frequencies against every ordered draw of k different experts
      enumerated, groups, separate token and expert GPUs, combine = the transpose, reproducible
  [3] FSDP shards: proportional to the weights, a common unit, copy and reduce
  [4] matrix and counts files; ragged, fractional and wrong-size ones refused
  [5] random demands: reproducible from the seed, within the size range and alignment, the right
      number of participants
  [6] the command line writes the file its recorded command reproduces; every demand file in
      teccl/demands is exactly what its command generates today
  [7] an old "12-Demand" section converts to the transfers it stood for
  [8] MoE preferences from a trace: a hand-counted trace under each assignment, the counts-to-weights
      rule against sampled picks, one placement for all GPUs, files, and what is refused; every
      file in teccl/demand_gen/preferences samples to the traffic of its trace

    PYTHONPATH=. python -m teccl.demand_gen.tests.demand_gen_test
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
from teccl.demand_gen.applications import fsdp
from teccl.demand_gen.basic import from_counts, from_matrix, read_counts_file, read_matrix_file
from teccl.demand_gen.moe_fit import (
    fit, read_preferences, read_trace, weights, write_preferences)
from teccl.demand_gen.moe_sample import expert_weights, moe_sample, sample_picks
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


def test_moe_sample():
    rng = np.random.default_rng(0)
    for popularity, experts, k in ((1.2, 6, 3), (0.4, 6, 3), ([5, 0, 2, 1], 4, 2), (0, 5, 2)):
        w, T = expert_weights(popularity, experts, k), 40000
        want = np.zeros(experts)
        for draw in itertools.permutations(np.flatnonzero(w), k):
            prob, left = 1.0, w.sum()
            for e in draw:
                prob, left = prob * w[e] / left, left - w[e]
            want[list(draw)] += prob
        got = sample_picks(T, w, k, rng) / T
        assert np.isclose(want.sum(), k) and got.sum() == k
        assert (np.abs(got - want) <= 5 * np.sqrt(np.maximum(want * (1 - want), 0) / T) + 1e-9).all()
    assert list(sample_picks(7, expert_weights(3.0, 4, 4), 4, rng)) == [7] * 4   # k = all of them

    four = list(range(4))
    args = dict(experts_per_group=8, k=2, popularity=3.0, token_bytes=10, seed=5)
    one = _bytes(moe_sample([(four, four)], [100, 0, 50, 7], **args))
    assert [sum(b for (s, _), b in one.items() if s == g) for g in four] == [2000, 0, 1000, 140]
    assert one == _bytes(moe_sample([(four, four)], [100, 0, 50, 7], **args))
    assert one != _bytes(moe_sample([(four, four)], [100, 0, 50, 7], **{**args, "seed": 6}))

    # Two groups: nothing between them, one placement (the hot GPU has the same position in both).
    # One pick each at popularity 3: 5 of 6 tokens pick the hottest expert, wherever it is.
    two = _bytes(moe_sample([([0, 1], [0, 1]), ([8, 9], [8, 9])], 500, **{**args, "k": 1}))
    assert {(s < 8, t < 8) for s, (t,) in two} == {(True, True), (False, False)}
    column = lambda t: sum(b for (_, (d,)), b in two.items() if d == t)
    assert abs(column(0) - column(1)) > 1000
    assert (column(0) > column(1)) == (column(8) > column(9))

    pools = dict(groups=[([8, 9, 10], [2, 5])], tokens_per_gpu=30, **args)
    out, back = _bytes(moe_sample(**pools)), _bytes(moe_sample(phase="combine", **pools))
    assert {s for s, _ in out} == {8, 9, 10} and {t for _, t in out} == {(2,), (5,)}
    assert back == {(t, (s,)): b for (s, (t,)), b in out.items()}

    for bad in (dict(experts_per_group=6), dict(k=9), dict(popularity=-1.0), dict(popularity=[1, 2]),
                dict(popularity=[1] + [0] * 7), dict(phase="gather")):
        _refused(lambda: moe_sample([(four, four)], 1, **{**args, **bad}))
    _refused(lambda: moe_sample([(four, four)], [1, 2], **args))
    _refused(lambda: moe_sample([(four, four), (four, four)], 1, **args), "more than one group")
    print("  [2] sampled MoE: pick frequencies x4, groups, separate pools, combine, reproducible")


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


def _write_trace(d, requests, domains, **meta):
    """A trace of 4 experts, k = 2, MoE layers 3 and 5; layer 3 holds other picks, to be ignored."""
    path = os.path.join(d, "t.npz")
    ids = [np.asarray(r) for r in requests]
    np.savez(path, **{f"ids_{i}_prefill": np.stack([(x + 1) % 4, x], axis=1).astype(np.uint16)
                      for i, x in enumerate(ids)})
    with open(os.path.join(d, "t.json"), "w") as f:
        json.dump({"model": "toy", "num_experts": 4, "top_k": 2, "moe_layers": [3, 5], "requests": [
            {"req": i, "domain": x} for i, x in enumerate(domains)], **meta}, f)
    return path


def test_moe_fit():
    # Request i picks experts (0, 1) if it is "a", (2, 3) if "b". Token 0 of the long one: (0, 3).
    a, b = [0, 1], [2, 3]
    requests = [[a] * 3, [b] * 3, [a] * 2, [b] * 2, [[0, 3]] + [a] * 6 + [[0, 3]]]
    domains = ["a", "b", "a", "b", "c"]
    with tempfile.TemporaryDirectory() as d:
        path = _write_trace(d, requests, domains)
        t = read_trace(path, 5)
        assert (t.model, t.experts, t.k, t.domains) == ("toy", 4, 2, domains)
        assert [r.tolist() for r in t.requests] == requests
        assert read_trace(path, 3).requests[0].tolist() == [[1, 2]] * 3

        # long: the only request of 6 tokens or more, 6 of its 8 from the middle.
        p = fit(t, 1, 6, "long", seed=0)
        assert p.counts.tolist() == [[6, 6, 0, 0]] and p.tokens.tolist() == [6]
        # domain: GPU 0 takes a, 1 takes b, 2 takes c; every request of a and b is needed, one is cut.
        for seed in range(4):
            p = fit(t, 3, [4, 4, 1], "domain", seed, copies=2)
            assert p.counts[[0, 1, 3, 4]].tolist() == [[4, 4, 0, 0], [0, 0, 4, 4]] * 2
            assert p.counts[2].tolist() == [1, 0, 0, 1] and p.tokens.tolist() == [4, 4, 1] * 2
        # mixed: all 18 tokens are dealt, so the totals are the trace's, whatever the order.
        p = fit(t, 1, 18, "mixed", seed=1)
        assert p.counts.tolist() == [[13, 11, 5, 7]]
        two = [fit(t, 2, 5, "mixed", seed).counts.tolist() for seed in range(8)]
        assert two[3] == fit(t, 2, 5, "mixed", 3).counts.tolist() and len({str(c) for c in two}) > 1

        _refused(lambda: fit(t, 1, 19, "mixed", 0), "too short", "finds 18", "hold 18")
        _refused(lambda: fit(t, 2, 6, "long", 0), "GPU 1 of 2", "no unused request")
        _refused(lambda: fit(t, 2, 6, "domain", 0), "too short", "domain 'a' hold 5")
        for bad in (dict(gpus=0), dict(copies=0), dict(tokens_per_gpu=0), dict(tokens_per_gpu=[1, 2, 3]),
                    dict(how="random")):
            _refused(lambda: fit(**{**dict(trace=t, gpus=2, tokens_per_gpu=1, how="mixed", seed=0), **bad}))
        _refused(lambda: read_trace(path, 4), "no MoE layer 4", "[3, 5]")
        _refused(lambda: read_trace(_write_trace(d, [[[1, 1]]], "a"), 5),
                 "1 of 1 tokens pick an expert twice")
        _refused(lambda: read_trace(_write_trace(d, [[a]], "a", num_experts=1), 5), "the model has 1 experts")
        _refused(lambda: read_trace(_write_trace(d, [[a]], "a", top_k=3), 5), "has shape")
        _refused(lambda: fit(read_trace(_write_trace(d, [[a]], [None]), 5), 1, 1, "domain", 0), "two domains")

        # The weights pick each expert as often as the counts say: over 4 noise levels, and within 2 % of
        # the tokens for what the rule approximates. The counts themselves are 8 % off for the hottest.
        n = np.array([[9000, 7000, 5000, 4000, 3000, 1000, 1000, 0], [3750] * 8, [10000] * 3 + [0] * 5])
        prefs = fit(t, 3, [4, 4, 1], "domain", 0)._replace(
            experts=8, k=3, tokens=np.array([10000] * 3), counts=n)
        rng, T = np.random.default_rng(0), 40000
        got = np.array([sample_picks(T, w, 3, rng) / T for w in weights(prefs)])
        assert np.abs(got - n / 10000).max() < 0.02, np.abs(got - n / 10000).max()
        assert abs(sample_picks(T, n[0], 3, rng)[0] / T - 0.9) > 0.05

        file, out = os.path.join(d, "p.json"), os.path.join(d, "x.json")
        write_preferences(file, prefs, "here", "command")
        back = read_preferences(file)
        assert (back.counts == n).all() and (back.tokens == 10000).all() and (back.experts, back.k) == (8, 3)
        assert back.about["source"] == "here" and back.about["layer"] == 5
        for key, value in (("k", 2), ("tokens", [10000] * 2), ("experts", 9)):
            with open(file) as f:
                broken = {**json.load(f), key: value}
            with open(out, "w") as f:
                json.dump(broken, f)
            _refused(lambda: read_preferences(out), "counts must")

        # The command line: fit, then sample. GPU 0's tokens want only experts 0 and 1, GPU 1's only 2 and
        # 3; with one expert per GPU each reaches two others, and never the same.
        path = _write_trace(d, requests, domains)
        with contextlib.redirect_stdout(io.StringIO()):
            main(["moe-fit", "--trace", path, "--layer", "5", "--gpus", "2", "--tokens-per-gpu", "4",
                  "--assign", "domain", "--seed", "0", "--source", "toy", "-o", file])
            sample = ["moe-sample", "--groups", "8-9:0-3", "--preferences", file, "--token-bytes", "10",
                      "--seed", "1", "-o", out]
            main(sample)
        with open(file) as f:
            assert json.load(f)["generated_by"].startswith("python -m teccl.demand_gen moe-fit --trace")
        sent = _bytes(load_demand(out))
        to = {s: {t for (g, (t,)) in sent if g == s} for s in (8, 9)}
        assert set(sent.values()) == {40} and len(to[8]) == len(to[9]) == 2 and not to[8] & to[9]
        with contextlib.redirect_stdout(io.StringIO()):
            assert generate(sample)[0] == load_demand(out)
        _refused(lambda: generate(sample + ["--k", "2"]), "--preferences already says --k")
        _refused(lambda: generate(["moe-sample", "--groups", "0-3", "--k", "2", "--token-bytes", "1",
                                   "--seed", "0", "-o", out]), "--tokens-per-gpu", "or --preferences")
        _refused(lambda: generate(sample[:2] + ["0-3"] + sample[3:]), "2 GPUs", "have 4 GPUs holding")

    # A preference file holds what the trace's tokens really picked. A sampled batch puts nearly the same
    # traffic on every GPU pair, and the same load on the busiest GPU.
    files = sorted(glob.glob("teccl/demand_gen/preferences/*.json"))
    for path in files:
        p = read_preferences(path)
        G = p.about["gpus"]
        groups = [(list(range(g, g + G)),) * 2 for g in range(0, len(p.tokens), G)]
        req = moe_sample(groups, p.tokens, p.experts, p.k, weights(p), 1, seed=0)
        placed = p.counts[:, np.random.default_rng(0).permutation(p.experts)]
        real = placed.reshape(len(p.tokens), G, -1).sum(axis=2)
        sampled = np.zeros_like(real)
        for t in req.transfers:
            sampled[t.src, t.dsts[0] % G] = t.bytes
        moved = np.abs(sampled - real).sum() / 2 / real.sum()
        hot = sampled.sum(axis=0).max() / real.sum(axis=0).max()
        assert moved < 0.03 and abs(hot - 1) < 0.03, (path, moved, hot)
    print("  [8] MoE preferences from a trace: three assignments by hand, weights, files, commands; "
          f"{len(files)} file(s) sample to within 3 % of the trace")


if __name__ == "__main__":
    print("demand generators")
    test_patterns()
    test_moe_sample()
    test_fsdp()
    test_files()
    test_random()
    test_command_line()
    test_upgrade()
    test_moe_fit()
    print("demand_gen tests OK")
