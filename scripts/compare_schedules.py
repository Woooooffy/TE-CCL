#!/usr/bin/env python3
"""Compare the schedule JSONs two checkouts produced for the same inputs.

    python3 scripts/compare_schedules.py <dir_a> <dir_b> [--ignore KEY ...]

Each directory holds <name>.out.json files (as scripts/regress_schedules.sh writes them). A pair is
IDENTICAL when the two dicts are equal after dropping the ignored top-level keys -- by default the
wall-clock "Solver_Time" and the "0-Participants" header a newer checkout adds. Floats are compared
exactly: the same model solved by the same Gurobi build on the same machine is deterministic, and a
time-limited run that stops at a different point is exactly the difference worth seeing.

Exit status 0 iff every pair present in both directories is identical.
"""
import argparse
import json
import pathlib
import sys

DEFAULT_IGNORE = ("Solver_Time", "0-Participants")


def _first_difference(a, b, path="$"):
    if type(a) != type(b):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'b' if k not in a else 'a'}"
            d = _first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    ap.add_argument("--ignore", nargs="*", default=list(DEFAULT_IGNORE))
    args = ap.parse_args()

    names = sorted(p.name for p in args.a.glob("*.out.json"))
    bad = 0
    for name in names:
        other = args.b / name
        if not other.exists():
            print(f"MISSING  {name} (only in {args.a})")
            bad += 1
            continue
        a, b = (json.loads(p.read_text()) for p in (args.a / name, other))
        for d in (a, b):
            if isinstance(d, dict):
                for k in args.ignore:
                    d.pop(k, None)
        diff = _first_difference(a, b)
        print(f"{'IDENTICAL' if diff is None else 'DIFFERS  '} {name}" + (f"  {diff}" if diff else ""))
        bad += diff is not None
    for p in sorted(args.b.glob("*.out.json")):
        if not (args.a / p.name).exists():
            print(f"MISSING  {p.name} (only in {args.b})")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
