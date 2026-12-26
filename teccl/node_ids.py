"""Lists of node ids as a user writes them: ids and inclusive "lo-hi" runs, e.g. ["0-7", 64, "70-71"].

Read by the topology inputs (active_node_indices, ...), the demand files (teccl/solvers/demand.py)
and a schedule's "12-Demand" section, which ncclize reads too, so this module imports nothing.
"""
from typing import Iterable, List, Union


def expand_index_list(entries, field: str = "node index list") -> List[int]:
    """A node-id list as written by a user: each entry an int or an inclusive "lo-hi" string.

    Expanded in order and NOT deduplicated -- a repeated id is the caller's to reject, since a
    repeat (including two ranges that overlap) almost always means a typo in the input.
    """
    out: List[int] = []
    for e in entries or ():
        if isinstance(e, bool):
            raise ValueError(f"{field}: {e!r} is not a node id")
        if isinstance(e, int):
            out.append(e)
            continue
        if isinstance(e, str):
            lo, sep, hi = e.strip().partition("-")
            if sep and lo.strip().isdigit() and hi.strip().isdigit():
                lo, hi = int(lo), int(hi)
                if lo > hi:
                    raise ValueError(f"{field}: range {e!r} is empty (lo > hi)")
                out.extend(range(lo, hi + 1))
                continue
            if e.strip().isdigit():
                out.append(int(e))
                continue
        raise ValueError(f"{field}: {e!r} is neither a node id nor an inclusive 'lo-hi' range")
    return out


def compact_index_list(ids: Iterable[int]) -> List[Union[int, str]]:
    """The inverse of expand_index_list for ascending ids: runs of three or more become "lo-hi"."""
    out: List[Union[int, str]] = []
    run: List[int] = []
    for i in [*ids, None]:
        if run and i is not None and i == run[-1] + 1:
            run.append(i)
            continue
        if len(run) >= 3:
            out.append(f"{run[0]}-{run[-1]}")
        else:
            out.extend(run)
        run = [i]
    return out
