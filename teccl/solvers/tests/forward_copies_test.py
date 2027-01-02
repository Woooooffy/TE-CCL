"""The pattern covering of forward_copies is exactly the bin packing it stands for.

For random pools (GPUs of one or two capacities) and random same-epoch copy counts, the covering
rows MILPFormulation.forward_dwell_constraints writes (items of size t <= sum_p count_p(t) x_p,
sum_p x_p <= GPUs per capacity, total <= total capacity) are feasible iff the items pack, by
exhaustive search. Run: python teccl/solvers/tests/forward_copies_test.py
"""
import itertools
import random

from teccl.solvers.forward_copies import bin_patterns, maximal_patterns, packs, pool_bins


def covered(items, bins) -> bool:
    """Whether some x satisfies the covering rows, by exhaustive search over x."""
    if sum(items) > sum(c * n for c, n in bins.items()):
        return False
    patterns = bin_patterns(bins, max(bins))
    need = {t: items.count(t) for t in set(items) if t >= 2}
    if not need:
        return True
    ranges = [range(count + 1) for _c, count, _p in patterns]
    for x in itertools.product(*ranges):
        if any(sum(xi for xi, (c2, _n, _p) in zip(x, patterns) if c2 == cap) > count
               for cap, count in bins.items()):
            continue
        if all(sum(xi * p.count(t) for xi, (_c, _n, p) in zip(x, patterns)) >= n
               for t, n in need.items()):
            return True
    return False


def test_patterns():
    assert maximal_patterns(4, 4) == [(4,), (3,), (2, 2)]
    assert maximal_patterns(4, 2) == [(2, 2)]
    assert maximal_patterns(5, 5) == [(5,), (4,), (3, 2), (2, 2)]
    assert maximal_patterns(1, 4) == []
    assert maximal_patterns(3, 1) == []
    # (2, 2) in 5 leaves 1, so no further 2 fits: maximal. (3,) in 5 leaves 2: not maximal.
    assert (3,) not in maximal_patterns(5, 5)


def test_pod_examples():
    bins = {4: 8}
    # b = 4 items per bundle: copies 3, 3, 1, 1 fit (the 1s fill the 3s' gaps) ...
    assert packs([3] * 4 + [3] * 4 + [1] * 8, bins) and covered([3] * 8 + [1] * 8, bins)
    # ... while 3, 3, 2 need 4 + 4 + 2 GPUs.
    items = [3] * 8 + [2] * 4
    assert not packs(items, bins) and not covered(items, bins)


def test_pool_bins():
    assert pool_bins({g: (50.0, 50.0) for g in range(8)}, 0.08) == {4: 8}
    assert pool_bins({0: (50.0, 50.0)}, 0.07) is None          # 3.5 identities: not whole
    assert pool_bins({0: (50.0, 25.0)}, 0.08) is None          # downlink takes fewer than uplink


def test_random_against_exhaustive():
    rng = random.Random(7)
    checked = fits = 0
    for _ in range(400):
        if rng.random() < 0.5:
            bins = {rng.choice([2, 3, 4, 5]): rng.randint(1, 4)}
        else:
            a, b = rng.sample([2, 3, 4, 5], 2)
            bins = {a: rng.randint(1, 2), b: rng.randint(1, 2)}
        top = max(bins)
        items = [rng.randint(1, top) for _ in range(rng.randint(1, 7))]
        expect = packs(items, bins)
        assert covered(items, bins) == expect, (items, bins)
        checked += 1
        fits += expect
    assert 50 < fits < checked - 50, (fits, checked)   # both outcomes well represented


if __name__ == "__main__":
    test_patterns()
    test_pod_examples()
    test_pool_bins()
    test_random_against_exhaustive()
    print("forward_copies: all tests passed")
