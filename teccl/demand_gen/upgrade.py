"""Convert schedules written before demand files existed: their "12-Demand" section described itself
as {"collective", "layout": {"kind", "ranks", "counts"}, "requested_bytes"} -- a matrix over the ranks
for alltoallv, a vector for allgatherv and reduce_scatterv -- and now lists its transfers. The one
place that still knows the old form.
"""
import json
import os
from typing import Dict

from teccl.sends import schedule_json
from teccl.solvers.demand_layout import ALLTOALL, COPY, REDUCE, write_record


def upgrade_section(old: Dict) -> Dict:
    """The old section as a new one; the report and everything else in it is kept."""
    layout, requested = old["layout"], old["requested_bytes"]
    ranks, counts = layout["ranks"], layout["counts"]
    op = REDUCE if old["collective"] == "reduce_scatterv" else COPY
    if layout["kind"] == ALLTOALL:
        blocks = [(s, (t,), requested[i][j], counts[i][j])
                  for j, t in enumerate(ranks) for i, s in enumerate(ranks) if requested[i][j]]
    else:
        blocks = [(s, tuple(ranks), requested[i], counts[i])
                  for i, s in enumerate(ranks) if requested[i]]
    new = {k: v for k, v in old.items() if k not in ("layout", "requested_bytes")}
    return {**new, "op": op, "transfers": [write_record(s, dsts, op, bytes=b, chunks=c)
                                           for s, dsts, b, c in blocks]}


def upgrade_schedule(path: str) -> bool:
    """Rewrite the schedule at `path` in place if it has an old section; whether it had."""
    with open(path) as f:
        info = json.load(f)
    section = info.get("12-Demand") if isinstance(info, dict) else None
    if section is None or "transfers" in section:
        return False
    info["12-Demand"] = upgrade_section(section)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(schedule_json(info))
    os.replace(tmp, path)
    return True
