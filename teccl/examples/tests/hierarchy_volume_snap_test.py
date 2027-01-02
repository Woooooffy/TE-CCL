"""
Oracles for the float -> exact boundary in the lowering of an LP level: snap_tolerance and _snap_group
(teccl/hierarchy/reconstruct.py), and the refusal of a solution split too finely (lowering._lp_volumes).

The LP's volumes are off the true fractions by up to Gurobi's feasibility_tol: 0.466666 is 7/15. The
tolerance is spent exactly once, at the snap; every later step is exact `Fraction` arithmetic.

  1. MAX_DENOM and the solver tolerance are COUPLED by grid_resolution = 1/(2 D^2), and
     snap_tolerance enforces the coupling (raises when the solver is coarser than the grid).
  2. 0.466666 and 0.533334 snap to 7/15 and 8/15, which sum to EXACTLY 1.
  3. Snapping is group-aware: it repairs a sum that independent rounding would break.
  4. The failure modes are DISTINGUISHABLE: off-grid volume, non-partitioning group, and
     too-finely-split solution each raise their own message.
  5. Near-zero SOLVER RESIDUE is dropped and redistributed, never raised -- a separate question
     from "is this on the grid", with a separate threshold (see dust_threshold).
  6. That threshold sits two orders of magnitude below the finest real volume, so it cannot eat one.

    python -m teccl.examples.tests.hierarchy_volume_snap_test
"""
from fractions import Fraction

from types import SimpleNamespace

from teccl.hierarchy.abstract import HierarchyMapping
from teccl.hierarchy.lowering import _lp_volumes
from teccl.hierarchy.reconstruct import (
    MAX_DENOM, MAX_SUBDIVISION, SNAP_NOISE_FACTOR, _snap_group, dust_threshold, grid_resolution,
    snap_tolerance,
)


class _Solver:
    """Minimal stand-in for a solved formulation: snap_tolerance reads only this attribute."""

    def __init__(self, feasibility_tol):
        self.feasibility_tol = feasibility_tol


def _raises(fn, needle):
    try:
        fn()
    except (AssertionError, ValueError, RuntimeError) as exc:
        assert needle in str(exc), f"expected {needle!r} in the message, got: {exc}"
        return str(exc)
    raise AssertionError(f"expected a raise mentioning {needle!r}, but the call succeeded")


def test_tolerance_is_coupled_to_the_grid():
    """MAX_DENOM is not a free constant: it is bounded by the solver tolerance, and vice versa."""
    # Two distinct rationals with denominator <= D differ by at least 1/D^2, so the unambiguous
    # snap radius is half that.
    for d in (16, 32, 64, 128):
        assert grid_resolution(d) == 1.0 / (2.0 * d * d)
        # Exhibit the witness: two distinct grid points really are that close.
        a, b = Fraction(1, d), Fraction(1, d - 1)
        assert abs(float(a - b)) >= 2 * grid_resolution(d) - 1e-18

    # The declared solver tolerance is AMPLIFIED (SNAP_NOISE_FACTOR), capped by the grid. At
    # MAX_DENOM=64 neither of these two hits the cap.
    for feas in (1e-6, 1e-5):
        expected = min(feas * SNAP_NOISE_FACTOR, grid_resolution(MAX_DENOM) * 0.9)
        assert snap_tolerance(_Solver(feas)) == expected
    # ... but never past what the grid resolves, and never below the solver's own bound, so this is
    # monotone and can only ever be more permissive than the raw tolerance.
    for feas in (1e-7, 1e-6, 1e-5, 3e-5, 1e-4):
        st = snap_tolerance(_Solver(feas))
        assert feas <= st < grid_resolution(MAX_DENOM), (feas, st)
    # No solver at all (closed-form row, test shim): demand the comfortable margin.
    assert snap_tolerance(None) == grid_resolution(MAX_DENOM) / 4.0
    # Coarser than the grid can resolve: snapping could pick the WRONG grid point, so refuse.
    msg = _raises(lambda: snap_tolerance(_Solver(1e-3)), "coarser than the identity grid")
    assert "lower MAX_DENOM to 22" in msg, msg
    # The default pairing (feasibility_tol 1e-4, MAX_DENOM 64) is legal but thin -- 1e-4 against a
    # 1.22e-4 radius. It must still be accepted (capped just under the radius); the thinness is a
    # warning, not an error.
    assert 1e-4 <= snap_tolerance(_Solver(1e-4)) < grid_resolution(MAX_DENOM)
    print("  [1] MAX_DENOM <-> feasibility_tol coupling enforced by snap_tolerance OK")


def test_reported_regression_snaps():
    """0.466666 -> 7/15, and the group sums to exactly 1."""
    vols = [0.466666, 0.533334]
    tol = snap_tolerance(_Solver(1e-4))
    fracs = _snap_group(vols, tol, ((0, 0), 1))
    assert fracs == [Fraction(7, 15), Fraction(8, 15)], fracs
    assert sum(fracs) == 1, sum(fracs)          # exact, not "within 1e-6"
    assert isinstance(sum(fracs), Fraction)
    print("  [2] 0.466666 and 0.533334 snap to 7/15 and 8/15 OK")


def test_snapping_is_group_aware():
    """Independent rounding breaks a sum of 1; the largest-remainder repair restores it exactly."""
    # Floors alone would give 1 + 1 + 1 = 3 sub-chunks on a grid of 4 -- one short. The repair must
    # give the missing unit to the largest fractional remainder (the 0.5 entry).
    vols = [0.4999999, 0.2500001, 0.25]
    tol = snap_tolerance(_Solver(1e-4))
    fracs = _snap_group(vols, tol, ((0, 0), 1))
    assert sum(fracs) == 1, fracs
    assert fracs == [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)], fracs

    # Same property over a three-way split whose floors lose two units.
    thirds = [1 / 3 + 1e-9, 1 / 3, 1 / 3 - 1e-9]
    fr3 = _snap_group(thirds, tol, ((0, 1), 1))
    assert sum(fr3) == 1, fr3
    assert all(f == Fraction(1, 3) for f in fr3), fr3
    print("  [3] group-aware snapping repairs the partition sum exactly OK")


def test_solver_residue_is_dropped_not_raised():
    """A near-zero volume is residue, not an off-grid value: drop it, redistribute, do not crash.

    Regression for an observed alltoall failure: a volume of 2.3000161001596187e-05 was rejected as
    off the grid. Its nearest grid point IS zero; the correct response is to drop it and hand its
    share to a sibling. Two independent mechanisms cover that value, and this asserts both:
    SNAP_NOISE_FACTOR widens snap_tol past it, and the dust branch catches residue that exceeds even
    the widened tolerance.
    """
    tol = snap_tolerance(_Solver(1e-5))
    dust = 2.3000161001596187e-05
    assert dust < dust_threshold(tol), "the regression value must fall under the dust threshold"

    # The dust branch is load-bearing beyond snap_tol: residue LARGER than the tolerance is still
    # residue, and must be dropped rather than raised. (Were the branch removed, this would fail
    # the grid check no matter how the tolerance is sized, short of exceeding grid_resolution.)
    big = 6e-5
    assert big > tol, "this case must exceed snap_tol, or it does not exercise the dust branch"
    assert big < dust_threshold(tol)
    fr_big = _snap_group([0.5, 0.5 - big, big], tol, ((0, 14), 7))
    assert sum(fr_big) == 1 and fr_big[2] == 0, fr_big

    # Two real halves plus the reported residue, summing to 1.
    vols = [0.5, 0.5 - dust, dust]
    fracs = _snap_group(vols, tol, ((0, 14), 7))
    assert sum(fracs) == 1, fracs
    assert fracs[2] == 0, f"residue must snap to exactly zero, got {fracs[2]}"
    assert fracs == [Fraction(1, 2), Fraction(1, 2), Fraction(0)], fracs

    # Negative residue (Gurobi emits small negatives too) is residue just the same.
    fr = _snap_group([0.5, 0.5 + dust, -dust], tol, ((0, 14), 7))
    assert sum(fr) == 1 and fr[2] == 0, fr
    print("  [5] solver residue is dropped and redistributed, not raised OK")


def test_dust_threshold_does_not_swallow_real_slots():
    """The threshold must sit far below the finest representable volume, or it eats real data."""
    tol = snap_tolerance(_Solver(1e-5))
    dt = dust_threshold(tol)
    finest = 1.0 / MAX_DENOM
    assert dt < finest / 50, (dt, finest)      # two orders of magnitude of separation
    # The smallest legitimate slot (1/64) is never mistaken for residue.
    fracs = _snap_group([1.0 / MAX_DENOM, 1 - 1.0 / MAX_DENOM], tol, ((0, 0), 1))
    assert fracs == [Fraction(1, 64), Fraction(63, 64)], fracs
    assert sum(fracs) == 1
    print("  [6] dust threshold cannot swallow a real slot OK")


def test_failure_modes_are_distinguishable():
    """Off-grid, non-partitioning, and too-finely-split must not all look like float noise."""
    tol = snap_tolerance(_Solver(1e-6))

    # (a) A volume genuinely off the 1/MAX_DENOM grid: scaled off MAX_DENOM (not a literal like
    # 1/97) so the witness stays off-grid whatever MAX_DENOM is tuned to. 2*MAX_DENOM+1 is always
    # odd and larger than MAX_DENOM, so it cannot reduce to a denominator the grid already has.
    off = 1.0 / (2 * MAX_DENOM + 1)
    _raises(lambda: _snap_group([off, 1 - off], tol, ((0, 0), 1)),
            f"not within {tol:g} of any rational with denominator <= {MAX_DENOM}")

    # (b) Volumes that do not partition the identity at all -- an assignment defect, not rounding.
    _raises(lambda: _snap_group([0.5, 0.2], tol, ((0, 0), 1)), "not 1")

    # (b2) A group that is ENTIRELY residue carries nothing and is still a defect.
    _raises(lambda: _snap_group([1e-9, 1e-9], tol, ((0, 0), 1)), "not 1")

    # (c) Legal volumes whose LCM exceeds MAX_SUBDIVISION: the coarse solve is split too finely.
    #     Denominators 61, 62, 63 are each <= MAX_DENOM but their LCM is far above the ceiling.
    def path(dst, volume, epoch):                       # cell 0 -> switch 2 -> dst, destination first
        return [(0, 2, dst, 0, volume, epoch), (0, 0, 2, 0, volume, epoch)]
    solution = SimpleNamespace(
        per_chunk_flow_paths={(0, dst, 0): [path(dst, 1 / d, 0), path(dst, 1 - 1 / d, 1)]
                              for dst, d in ((1, 61), (3, 62), (4, 63))},
        topology=SimpleNamespace(switch_indices=[2]), feasibility_tol=1e-6)
    mapping = HierarchyMapping(fine_to_coarse={c: c for c in range(5)}, coarse_cells={},
                               coarse_passthrough={2: 2}, boundary_gpu={}, num_coarse=5)
    _raises(lambda: _lp_volumes(solution, mapping, 1), f"MAX_SUBDIVISION={MAX_SUBDIVISION}")
    print("  [4] off-grid / non-partition / too-finely-split raise distinct errors OK")


def main() -> None:
    print("identity-resolution volume snapping (the float -> exact boundary)")
    test_tolerance_is_coupled_to_the_grid()
    test_reported_regression_snaps()
    test_snapping_is_group_aware()
    test_failure_modes_are_distinguishable()
    test_solver_residue_is_dropped_not_raised()
    test_dust_threshold_does_not_swallow_real_slots()
    print("volume snap tests OK")


if __name__ == "__main__":
    main()
