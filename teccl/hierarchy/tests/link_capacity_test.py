"""The stitch's per-fine-epoch link capacity check (flat_schedule.assert_link_capacity).

The check sweeps window edges instead of visiting every fine epoch. These tests hold it to the
per-epoch definition, written out here as `reference`: the same verdict and the same error message
on random multicast records, plus a few hand-built cases at the boundary.

Volumes are multiples of 1/8 and spans powers of two, so every sum is exact in floating point and
the two forms must agree to the last digit of the message.

Run from the repo root:
    python teccl/hierarchy/tests/link_capacity_test.py
"""
import random
from collections import defaultdict
from types import SimpleNamespace

from teccl.hierarchy.flat_schedule import assert_link_capacity, link_budget
from teccl.sends import Branch, Send, link_windows

# GPUs 0-5, switches 6 and 7. Every link carries `CAP` chunks per fine epoch at delta = 1.
SWITCHES = (6, 7)
CAP = 2.0
TOPOLOGY = SimpleNamespace(capacity=defaultdict(lambda: defaultdict(lambda: CAP)), chunk_size=1.0)
SCALE = SimpleNamespace(bytes_per_chunk=1.0)


def reference(records):
    """The per-fine-epoch definition: every epoch of every window, one addition each."""
    budget = link_budget(TOPOLOGY, 1.0, SCALE)
    load = defaultdict(float)
    for r in records:
        for (a, b), window in link_windows(r).items():
            for e in window:
                load[(a, b, e)] += r.volume / r.span
    over = [(a, b, k, round(v, 4), round(budget((a, b)), 4))
            for (a, b, k), v in sorted(load.items())
            if v > budget((a, b)) * (1 + 1e-9) + 1e-12]
    if over:
        raise AssertionError(
            f"fine link oversubscribed on {len(over)} (link, fine epoch) pairs "
            f"[(src, dst, epoch, chunks, capacity)]: {over[:6]}")


def verdict(check, records):
    try:
        check(records)
    except AssertionError as e:
        return str(e)
    return None


def sweep(records):
    assert_link_capacity(records, TOPOLOGY, 1.0, SCALE)


def send(sender, receivers, epoch, span, volume, via=(6,)):
    return Send(identity=(sender, 0), sender=sender, epoch=epoch, span=span, volume=volume,
                fanout=tuple(Branch(receiver=r, via=via, ready=epoch + span)
                             for r in sorted(receivers)))


def check(name, records, expect_over):
    got, want = verdict(sweep, records), verdict(reference, records)
    assert got == want, f"{name}: sweep says {got!r}, per-epoch says {want!r}"
    assert (got is not None) == expect_over, f"{name}: expected over={expect_over}, got {got!r}"
    print(f"  ok  {name}")


# Exactly at capacity is fine; one eighth more is not, and only where the windows overlap.
check("two sends fill the link exactly", [send(0, [1], 0, 4, 4.0), send(0, [2], 0, 4, 4.0)],
      expect_over=False)
check("overlap of two windows is over", [send(0, [1], 0, 4, 4.0), send(0, [2], 2, 4, 4.5)],
      expect_over=True)
# Back-to-back windows on one link: the first ends where the second starts, no overlap.
check("adjacent windows do not overlap", [send(0, [1], 0, 2, 4.0), send(0, [1], 2, 2, 4.0)],
      expect_over=False)
# A copy charges the shared uplink once, not once per branch.
check("a switch copy charges its uplink once", [send(0, [1, 2, 3], 0, 1, 2.0)],
      expect_over=False)
# Prologue records sit at negative fine epochs.
check("negative epochs", [send(0, [1], -3, 2, 4.0), send(0, [1], -2, 1, 1.0)], expect_over=True)
# More than six over-capacity pairs: the count is the full count, the sample the first six.
check("long overrun reports the first six pairs",
      [send(0, [1], 0, 16, 32.0), send(0, [2], 4, 8, 8.0)], expect_over=True)

rng = random.Random(0)
overs = 0
for trial in range(400):
    records = []
    for _ in range(rng.randint(1, 12)):
        sender = rng.randrange(6)
        receivers = rng.sample([g for g in range(6) if g != sender], rng.randint(1, 3))
        span = rng.choice((1, 2, 4, 8))
        via = rng.choice(((6,), (7,), (6, 7), ()))
        if not via:
            receivers = receivers[:1]
        records.append(send(sender, receivers, rng.randint(-4, 12), span,
                            rng.randint(1, 8 * span) / 4, via=via))
    got, want = verdict(sweep, records), verdict(reference, records)
    assert got == want, f"random trial {trial}: sweep {got!r} != per-epoch {want!r}"
    overs += got is not None
assert 0 < overs < 400, f"random trials did not cover both verdicts ({overs} of 400 over)"
print(f"  ok  400 random multicast record sets agree ({overs} over capacity)")
print("link capacity check tests OK")
