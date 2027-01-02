"""
Gurobi-free tests of the left shift (teccl/retime.py).

  1. The worked example of teccl/docs/reduction_design.md section 6.2: three records on one link of one
     chunk per epoch, every one's data ready at 0, laid out at 1, 2, 3, 4. A moves to 0; B tries 0
     and 1, which A holds, and takes 2; C takes 3. Nothing moves later.
  2. A relay waits for its data: the second hop never starts before the first lands, however much
     room the link has.
  3. A switch copy moves as ONE transmission: every branch keeps its relative landing, and the
     shared uplink is charged once.
  4. The pass declines what its guarantee does not cover, unchanged: a branch that lands later than
     `epoch + span` (propagation delay, store-and-forward), and an input that already breaks its own
     ledger.
  5. Order and ties are deterministic: the same input gives the same output, and input order does
     not matter.
  6. Network sends that start together on one connection move together, at the time the LAST one's
     data allows; unpaced (non-network) sends still move one by one.
  7. A group waits for the group before it on its connection, even where the link has room.
  8. An input that already overlaps sends on a connection at different starts is still accepted, and
     nothing starts later.
  9. Random schedules: no overlap at different starts appears on a connection, starts that were
     equal stay equal, nothing is late, over budget or ahead of its data.

Run from the repo root (in the teccl env):
    python -m teccl.tests.retime_test
"""
import random

from teccl.retime import left_shift
from teccl.sends import Branch, Send, link_windows


def one_hop(identity, sender, receiver, epoch, span=1, via=()):
    return Send(identity, sender, epoch, (Branch(receiver, via, epoch + span),), span=span)


def unit(_link):
    return 1.0


def loads(sends):
    out = {}
    for s in sends:
        for link, window in link_windows(s).items():
            for t in window:
                out[(link, t)] = out.get((link, t), 0.0) + s.volume / s.span
    return out


def test_worked_example():
    # A spans epochs 1-2 on the link, B epoch 3, C epoch 4 (C's data is at its sender from 0).
    a = Send((0, 0), 0, 1, (Branch(1, (), 3),), span=2, volume=2.0)   # fills the link for 2 epochs
    b = one_hop((0, 1), 0, 1, epoch=3)
    c = one_hop((0, 2), 0, 1, epoch=4)
    out, report = left_shift([a, b, c], unit)
    assert [s.epoch for s in out] == [0, 2, 3], out
    assert report.applied and report.moved == 3 and report.epochs_gained == 3, report
    assert report.makespan_before == 5 and report.makespan_after == 4, report
    print("  [1] worked example: A 1->0, B 3->2, C 4->3; makespan 5 -> 4")


def test_relay_waits_for_its_data():
    # 0 -> 1 at epoch 2, then 1 -> 2 at epoch 5. The first hop can start at 0 and lands at 1, so the
    # relay may start at 1 -- never at 0, although link (1, 2) is free there.
    first = one_hop((0, 0), 0, 1, epoch=2)
    relay = one_hop((0, 0), 1, 2, epoch=5)
    out, _ = left_shift([first, relay], unit)
    assert [s.epoch for s in out] == [0, 1], out
    assert out[1].epoch >= out[0].fanout[0].ready
    print("  [2] a relay starts when its data lands (epoch 1), not when its link is free (epoch 0)")


def test_switch_copy_moves_as_one():
    # One copy from GPU 0 through switch 9 to GPUs 1 and 2, laid out at epoch 3; a unicast 0 -> 3
    # through the same switch holds the shared uplink (0, 9) at epoch 0.
    copy = Send((0, 0), 0, 3, (Branch(1, (9,), 4), Branch(2, (9,), 4)))
    other = Send((0, 1), 0, 0, (Branch(3, (9,), 1),))
    out, _ = left_shift([copy, other], unit)
    moved = out[0]
    assert moved.epoch == 1 and {b.ready for b in moved.fanout} == {2}, moved
    assert loads(out)[((0, 9), 1)] == 1.0, "the copy charges its shared uplink once"
    print("  [3] a switch copy moves as one send (3 -> 1, both branches land at 2), uplink charged once")


def test_declines_outside_its_guarantee():
    # A branch landing two epochs after a span-1 send: a store-and-forward hop, or alpha > 0.
    sf = Send((0, 0), 0, 3, (Branch(1, (9,), 5),))
    out, report = left_shift([sf], unit)
    assert out == [sf] and not report.applied and "lands on 1 at 5" in report.reason, report
    # Two span-1 sends on one unit link in the same epoch: the input already breaks its ledger.
    x, y = one_hop((0, 0), 0, 1, epoch=2), one_hop((0, 1), 0, 1, epoch=2)
    out, report = left_shift([x, y], unit)
    assert out == [x, y] and not report.applied and "already exceeds" in report.reason, report
    print("  [4] declines (unchanged) a store-and-forward/alpha>0 landing and an over-budget input")


def test_deterministic_and_order_free():
    sends = [one_hop((s, c), s, 9 if s else 8, epoch=4 + c, span=1 + (c % 2))
             for s in range(3) for c in range(4)]
    ref, _ = left_shift(sends, lambda link: 2.0)
    for seed in range(5):
        shuffled = sends[:]
        random.Random(seed).shuffle(shuffled)
        out, _ = left_shift(shuffled, lambda link: 2.0)
        assert sorted(out, key=repr) == sorted(ref, key=repr), seed
    assert all(v <= 2.0 + 1e-12 for v in loads(ref).values())
    assert all(a.epoch >= b.epoch for a, b in zip(sends, ref))
    print("  [5] deterministic, independent of input order, within budget, nothing later")


def staggered(sends):
    """Pairs that overlap on one connection without starting together."""
    lines = {}
    for s in sends:
        if s.kind == "network":
            lines.setdefault((s.sender, tuple((b.receiver, b.via) for b in s.fanout)), []).append(s)
    return sum(a.epoch < b.epoch < a.epoch + a.span
               for line in lines.values() for a in line for b in line)


def arrivals(kind, start=20):
    """Three chunks reach GPU 1 over one link at epochs 1, 2, 3; GPU 1 sends all three on to GPU 2 at
    `start`, each at a third of the link."""
    first = [one_hop((0, c), 0, 1, epoch=c) for c in range(3)]
    return first + [Send((0, c), 1, start, (Branch(2, (), start + 3),), span=3, kind=kind)
                    for c in range(3)]


def test_group_moves_together():
    out, _ = left_shift(arrivals("network"), unit)
    assert [s.epoch for s in out] == [0, 1, 2, 3, 3, 3] and not staggered(out), out
    out, _ = left_shift(arrivals("ingress"), unit)
    assert [s.epoch for s in out] == [0, 1, 2, 1, 2, 3], out
    print("  [6] sends of one connection start together, at the last one's data (3, 3, 3); "
          "unpaced ones at their own (1, 2, 3)")


def test_group_waits_for_the_previous_one():
    # Two groups on one connection, half the link each: the second would fit beside the first.
    a = one_hop((0, 0), 0, 1, epoch=4, span=4)
    b = one_hop((0, 1), 0, 1, epoch=8, span=4)
    hold = one_hop((2, 0), 2, 0, epoch=0, span=2)
    late = one_hop((2, 0), 0, 1, epoch=12, span=4)
    out, _ = left_shift([a, b, hold, late], unit)
    assert [s.epoch for s in out] == [0, 4, 0, 8] and not staggered(out), out
    print("  [7] a later group starts when the one before it on the connection ends")


def test_staggered_input():
    # b starts inside a's window in the input; there is no room to end the overlap, so it stays.
    a = one_hop((0, 0), 0, 1, epoch=0, span=4)
    b = one_hop((0, 1), 0, 1, epoch=2, span=4)
    out, report = left_shift([a, b], unit)
    assert report.applied and [s.epoch for s in out] == [0, 2], out
    # Mixed spans in one group: they stay together, and the ledger sees both loads.
    c, d = one_hop((0, 2), 0, 1, epoch=9, span=1), one_hop((0, 3), 0, 1, epoch=9, span=3)
    out, report = left_shift([c, d], lambda link: 1.5)
    assert report.applied and [s.epoch for s in out] == [0, 0], out
    print("  [8] an already staggered input is accepted and nothing starts later")


def test_random_groups():
    kept = 0
    for seed in range(200):
        r = random.Random(seed)
        span, share = 4, 4                      # a window of 4 epochs, 4 chunks fill the link
        sends, chunk = [], 0
        for window in range(1, 5):
            for _ in range(r.randint(1, share)):
                # The chunk reaches its sender one epoch at a time, then goes to a random GPU.
                sender, receiver = r.choice([(1, 3), (1, 4), (2, 3), (2, 4)])
                sends.append(Send((0, chunk), 0, chunk, (Branch(sender, (), chunk + 1),),
                                  kind="ingress"))
                sends.append(one_hop((0, chunk), sender, receiver, 16 + span * window, span, (9,)))
                chunk += 1
        out, report = left_shift(sends, unit)
        assert report.applied and not staggered(sends) and not staggered(out), seed
        assert all(b.epoch <= a.epoch for a, b in zip(sends, out)), seed
        assert all(v <= 1 + 1e-9 for v in loads(out).values()), seed
        landed = {(s.identity, s.fanout[0].receiver): s.fanout[0].ready for s in out}
        assert all(s.epoch >= landed[(s.identity, s.sender)] for s in out if s.sender), seed
        network = [(a, b) for a, b in zip(sends, out) if a.kind == "network"]
        for a, b in network:
            for c, d in network:
                if (a.sender, a.fanout, a.epoch) == (c.sender, c.fanout, c.epoch):
                    assert b.epoch == d.epoch, seed
                    kept += a is not c
    assert kept > 100, kept
    print(f"  [9] 200 random schedules: no staggered overlap, {kept // 2} pairs that shared a start "
          f"still do, nothing late, over budget or ahead of its data")


if __name__ == "__main__":
    print("retime (left shift):")
    test_worked_example()
    test_relay_waits_for_its_data()
    test_switch_copy_moves_as_one()
    test_declines_outside_its_guarantee()
    test_deterministic_and_order_free()
    test_group_moves_together()
    test_group_waits_for_the_previous_one()
    test_staggered_input()
    test_random_groups()
    print("retime tests OK")
