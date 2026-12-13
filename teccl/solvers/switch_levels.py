"""Switch levels: which way is "up" in a switch fabric, for the MILP's loop rule
(MILPFormulation.switch_level, switch_acyclicity_constraints).

A cut-through switch forwards in the epoch a chunk arrives, so a set of copying switches could feed
each other in a circle and deliver a chunk no node ever sent. The MILP rules that out by direction:

    a switch sends UP       only what reached it from BELOW,
                   SIDEWAYS only what reached it from below or sideways,
                   DOWN     anything that reached it.

A switch's level is its number of hops from the nearest non-switch node (the links taken in either
direction); a link goes up, down or sideways as the level does. No loop survives this:

  * up flow out of a switch comes from a lower switch's up flow, and so on down to a node;
  * sideways flow circles only over sideways links, where the MILP keeps its ordering rows, so it
    starts at something that came from below;
  * down flow comes from a higher switch's down flow, and so on up to one of the first two.

The argument holds for ANY numbering of the switches: the choice of levels decides only which
routes are left, never whether a schedule is real. What the rule removes is a same-epoch path that
goes down and then up or sideways again. keeps_max_flow() checks that the fabric does not live off
such paths; where it does, the MILP orders every switch link instead.
"""
from collections import defaultdict
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

# scipy's max-flow is int32: capacities are scaled to add up to _TOTAL, and _UNBOUNDED exceeds that.
_TOTAL = 10 ** 8
_UNBOUNDED = 5 * 10 ** 8


def switch_levels(capacity: Sequence[Sequence[float]], switches: Iterable[int]) -> Dict[int, int]:
    """{node: hops from the nearest non-switch node}, 0 for the non-switch nodes themselves. A
    switch no node can reach gets a level above every other."""
    switches = set(switches)
    num_nodes = len(capacity)
    level = {i: 0 for i in range(num_nodes) if i not in switches}
    frontier = sorted(level)
    while frontier:
        reached = []
        for i in frontier:
            for j in range(num_nodes):
                if j not in level and (capacity[i][j] > 0 or capacity[j][i] > 0):
                    level[j] = level[i] + 1
                    reached.append(j)
        frontier = reached
    for i in switches - level.keys():
        level[i] = num_nodes
    return level


def keeps_max_flow(capacity: Sequence[Sequence[float]], switches: Iterable[int],
                   level: Dict[int, int]) -> bool:
    """Whether the level rule leaves every max-flow through the switches as it is without the rule:
    from each non-switch node to each other one, and from all of them together into each one.
    Non-switch nodes do not relay here, since a relay is a later epoch's send.

    Necessary, not sufficient, for the rule to cost no schedule anything: it looks at one receiver
    at a time. Nodes with the same links are interchangeable, so one of each kind is tested."""
    switches = set(switches)
    hosts = [i for i in range(len(capacity)) if i not in switches]
    kinds = defaultdict(list)
    for h in hosts:
        kinds[tuple(capacity[h]), tuple(row[h] for row in capacity)].append(h)
    plain = _Network(capacity, switches, hosts, None)
    ruled = _Network(capacity, switches, hosts, level)
    for receivers in kinds.values():
        d = receivers[0]
        senders: List[List[int]] = [[h for h in hosts if h != d]]
        senders += [[next(h for h in members if h != d)] for members in kinds.values()
                    if members != [d]]
        for group in filter(None, senders):
            flow = ruled.max_flow(group, d)
            # No flow can pass the senders' and the receiver's own links: at that limit the rule
            # costs nothing and the second max-flow is not needed.
            if flow < ruled.link_limit(group, d) and flow < plain.max_flow(group, d):
                return False
    return True


def layered_levels(capacity: Sequence[Sequence[float]],
                   switches: Iterable[int]) -> Optional[Dict[int, int]]:
    """switch_levels() if keeps_max_flow() allows the rule, else None. Cached: a horizon search
    builds many models of one fabric, and a flat 256-GPU one takes seconds to check."""
    capacity = tuple(map(tuple, capacity))
    return _layered_levels(capacity, tuple(sorted(switches)))


@lru_cache(maxsize=32)
def _layered_levels(capacity, switches) -> Optional[Dict[int, int]]:
    level = switch_levels(capacity, switches)
    return level if keeps_max_flow(capacity, switches, level) else None


class _Network:
    """The fabric as a max-flow network. Each node i is three: i holds what came from below,
    n + i also what came sideways, 2n + i everything (a non-switch node receives there). With
    `level` None every link may carry everything."""

    def __init__(self, capacity, switches, hosts, level) -> None:
        n = self.n = len(capacity)
        scale = _TOTAL / max(sum(capacity[i][j] for i in range(n) for j in range(n)), 1e-12)
        self.source = 3 * n
        self.links = []
        self.sent, self.received = defaultdict(int), defaultdict(int)
        for v in switches:
            self.links += [(v, n + v, _UNBOUNDED), (n + v, 2 * n + v, _UNBOUNDED)]
        for i in range(n):
            for j in range(n):
                if capacity[i][j] <= 0:
                    continue
                rise = 0 if level is None else level[j] - level[i]
                if i not in switches:
                    tail = i
                elif level is None or rise < 0:
                    tail = 2 * n + i
                else:
                    tail = i if rise > 0 else n + i
                if j not in switches:
                    head = 2 * n + j
                elif level is None or rise > 0:
                    head = j
                else:
                    head = n + j if rise == 0 else 2 * n + j
                units = max(1, int(capacity[i][j] * scale))
                self.links.append((tail, head, units))
                self.sent[i] += units
                self.received[j] += units

    def link_limit(self, senders: List[int], receiver: int) -> int:
        return min(sum(self.sent[s] for s in senders), self.received[receiver])

    def max_flow(self, senders: List[int], receiver: int) -> int:
        links = self.links + [(self.source, s, _UNBOUNDED) for s in senders]
        tails, heads, caps = zip(*links)
        size = self.source + 1
        graph = csr_matrix((np.array(caps, dtype=np.int32), (tails, heads)), shape=(size, size),
                           dtype=np.int32)
        return int(maximum_flow(graph, self.source, 2 * self.n + receiver).flow_value)
