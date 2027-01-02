"""
Lowering one hierarchy level: from the coarse volumes to real chunks on real GPUs.

A level's coarse solve says how many chunks move between hosts, on which links and in which epochs. It
does not say which chunks, nor which GPU sends or receives them. This module decides both, the same way
for every coarse solver:

    lower_level     the entry: the three steps below for one solved level
    read_volumes    the solver's output as whole-chunk Volumes (the only solver-specific step)
    name_host       per source host: which chunks ride in each volume that starts there
    place_host      per host: the GPU every chunk leaves from, lands on, and is forwarded from
    _emit           the counts as real chunks: network Sends, and the NVLink work of each host

A HOST here is a coarse node of this level (a Cell); below the root it is a group of GPUs.

WHY TWO PASSES. A volume leaving host A and arriving at host B is the same chunks at both ends, so what
it carries is the one thing that ties hosts together. Naming fixes that first, from A's side, with an
estimate of what can land where at B. After that every GPU port belongs to exactly one host's problem and
the hosts are placed independently.

KINDS. Chunks with one owner and the same wanting GPUs are interchangeable, so both passes count chunks
per kind and never name one. Which chunk of a kind goes where is bookkeeping (_emit).

COST, in strict order (_HostModel.solve):
    1. relays a network send waits for: a chunk leaves from a GPU other than its owner or the one it
       landed on;
    2. chunks that land on a GPU that does not want them, and need an NVLink copy afterwards;
    3. unevenness of the NVLink load over a host's GPUs, per epoch: copies after a landing, and relays
       before a send.

Everything is a whole number of chunks. The MILP's and the closed-form rows' volumes are whole already.
The LP's are made whole on entry by cutting every chunk into `cut` pieces (_lp_volumes). Neither pass
creates a fraction, so nothing is cut again. A host whose whole volumes do not fit its GPU ports in whole
chunks (a link of 1 chunk per epoch made of two half-chunk ports) is refused, not cut.
"""
import logging
from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import lcm
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix, vstack

from teccl.hierarchy.abstract import HierarchyMapping, classify_identities
from teccl.hierarchy.reconstruct import (
    MAX_SUBDIVISION, Identity, IdentityResolution, IntraCellDemand, _extract_routes, _num_fine_chunks,
    _snap_group, finish_resolution, grid_resolution, resolve_max_denom, snap_tolerance)
from teccl.hierarchy.scale import ChunkScale
from teccl.sends import Branch, Send
from teccl.small_mip import NOT_PROVEN, solve_mip
from teccl.topologies.topology import Topology

logger = logging.getLogger(__name__)

# Gurobi work units (about a second each) one solve may spend. The best answer found is used.
WORK_LIMIT = 10.0
# Loads are evened out chunk by chunk, except that name's estimates and place's relays take no more than
# this many steps per GPU and epoch: finer steps only grow the model.
NAME_STEPS = 16
RELAY_STEPS = 32


# ------------------------------------------------------------------------------------------------
# Input: volumes
# ------------------------------------------------------------------------------------------------
@dataclass
class Volume:
    """Chunks that travel together: same source host, same links and epochs, same destination hosts.

    `sends` is the path in causal order, in host and coarse switch ids. Each Send is one departure from
    a host (`via[0]` is the out-link) and each of its branches one arrival (`via[-1]` the in-link; held
    from epoch `ready`). Several branches are a switch copy; a later send from another host forwards.
    """
    source: int
    dests: Tuple[int, ...]                       # the hosts that want the chunks
    size: int                                    # how many chunks it carries (see _remove_slack)
    sends: Tuple[Send, ...]
    carried: Optional[Tuple[Identity, ...]] = None    # the chunks themselves, if the solver chose them


def read_volumes(solution, mapping: HierarchyMapping, unit: int) -> Tuple[List[Volume], int]:
    """A CoarseSolution as (volumes, cut): `cut` is how many pieces every fine chunk is cut into, and
    the sizes count pieces. `unit` is the fine chunks per coarse chunk the level was solved with."""
    if solution.kind == "milp":
        demand = solution.milp_demand
        return [Volume(g.cell, g.dest_cells, demand.b, tuple(solution.sends[(g.cell, c)]))
                for g in demand.groups for c in g.columns], 1
    if solution.kind == "closed_form":
        return _routed_volumes(solution.routed[0], mapping), 1
    return _lp_volumes(solution, mapping, unit)


def _coarse_send(leg, coarse_id: Dict[int, int]) -> Send:
    """One cell -> switch(es) -> cell leg as a Send in coarse ids."""
    return Send(identity=(leg.src_cell, 0), sender=leg.src_cell, epoch=leg.send_epoch,
                span=leg.occupancy,
                fanout=(Branch(leg.dst_cell, tuple(coarse_id[s] for s in leg.via_switches),
                               leg.arrival_epoch + 1),))


def _routed_volumes(carried, mapping: HierarchyMapping) -> List[Volume]:
    """A closed-form row's (piece, chunk) pairs: one volume per (hosts, link, epoch), chunks known."""
    coarse_id = {fine: coarse for coarse, fine in mapping.coarse_passthrough.items()}
    together: Dict[Send, List[Identity]] = defaultdict(list)
    for piece, identity in carried:
        together[_coarse_send(piece, coarse_id)].append(identity)
    return [Volume(S.sender, (S.fanout[0].receiver,), len(ids), (S,), carried=tuple(ids))
            for S, ids in together.items()]


def _lp_volumes(solution, mapping: HierarchyMapping, unit: int) -> Tuple[List[Volume], int]:
    """The LP's volumes, made whole: each path's volume as an exact fraction of a fine chunk, and every
    chunk cut into the least common multiple of the denominators. No volume changes path or size.

    The fractions are read pair by pair (_snap_group), so each pair's volumes still sum to its demand.
    """
    coarse_id = {fine: coarse for coarse, fine in mapping.coarse_passthrough.items()}
    max_denom = resolve_max_denom(solution)
    # A volume in fine chunks is `unit` times the solver's, and so is its error. Past the grid's own
    # resolution a value has no one nearest fraction, whatever the solver's error.
    tol = snap_tolerance(solution)
    tol = max(tol, min(tol * unit, 0.9 * grid_resolution(max_denom)))
    paths, exact = [], []
    for pair, routes in sorted(_extract_routes(solution, mapping).items()):
        volume: Dict[Tuple[Send, ...], float] = defaultdict(float)
        for r in routes:
            volume[tuple(_coarse_send(leg, coarse_id) for leg in r.legs)] += r.volume * unit
        total = round(sum(volume.values()))
        exact += _snap_group(list(volume.values()), tol, pair, max_denom, total=total)
        paths += [(pair, sends) for sends in volume]
    cut = lcm(*(v.denominator for v in exact))
    if cut > MAX_SUBDIVISION:
        raise RuntimeError(
            f"the LP's volumes need every chunk cut into {cut} > MAX_SUBDIVISION={MAX_SUBDIVISION} "
            f"pieces to be whole. The coarse solution is split too finely to lower onto whole chunks; "
            f"regularize the coarse LP.")
    return [Volume(U, (V,), int(v * cut), sends)
            for ((U, V), sends), v in zip(paths, exact) if v], cut


# ------------------------------------------------------------------------------------------------
# Kinds: the interchangeable chunks of one (source host, destination hosts)
# ------------------------------------------------------------------------------------------------
class _Kinds:
    """The chunks host `source` sends to `dests`, grouped by (owner, wanting GPUs in each host).
    Arrays indexed by kind: `size`, and `owner_of` into `owners`. For each destination host V, `sets[V]`
    lists the distinct sets of wanting GPUs and `set_of[V]` is each kind's index into it."""

    def __init__(self, dests: Tuple[int, ...], members: Dict[tuple, List[Identity]]) -> None:
        keys = sorted(members)                                    # (owner, (wanters in dests[0], ...))
        self.dests = dests
        self.members = [members[k] for k in keys]
        self.size = np.array([len(m) for m in self.members])
        self.owners, self.owner_of = np.unique([k[0] for k in keys], return_inverse=True)
        self.sets: Dict[int, List[Tuple[int, ...]]] = {}
        self.set_of: Dict[int, np.ndarray] = {}
        for i, V in enumerate(dests):
            self.sets[V] = sorted({k[1][i] for k in keys})
            at = {w: j for j, w in enumerate(self.sets[V])}
            self.set_of[V] = np.array([at[k[1][i]] for k in keys])
        self._wants: Dict[Tuple[int, Tuple[int, ...]], np.ndarray] = {}

    def wants(self, V: int, gpus: np.ndarray) -> np.ndarray:
        """[set, gpu] -> whether that set of wanters in V holds that GPU."""
        key = (V, tuple(gpus.tolist()))
        if key not in self._wants:
            self._wants[key] = np.array([[g in w for g in key[1]] for w in map(set, self.sets[V])])
        return self._wants[key]


def _kinds_of(volumes: Sequence[Volume], fine_demand, mapping: HierarchyMapping, relabel,
              cut: int) -> Dict[Tuple[int, Tuple[int, ...]], _Kinds]:
    """(source host, destination hosts) -> its _Kinds, following how the volumes carry the demand: a
    chunk several hosts want is one chunk of a volume that reaches them all (the MILP), or one chunk of
    a volume per host (the LP, the closed forms)."""
    reached = {(v.source, v.dests) for v in volumes}
    members: Dict[tuple, Dict[tuple, List[Identity]]] = defaultdict(lambda: defaultdict(list))
    for (s, ci), owner, U, wanters in classify_identities(fine_demand, mapping, relabel=relabel):
        every = tuple(sorted(V for V in wanters if V != U))
        if not every:
            continue
        for dests in ([every] if (U, every) in reached else [(V,) for V in every]):
            if (U, dests) not in reached:
                raise RuntimeError(f"no coarse volume for the demanded pair {(U, dests[0])}: the coarse "
                                   f"solve delivered nothing for it")
            members[U, dests][owner, tuple(tuple(wanters[V]) for V in dests)] += [
                (s, ci * cut + j) for j in range(cut)]
    return {key: _Kinds(key[1], group) for key, group in members.items()}


def _remove_slack(volumes: Sequence[Volume], kinds: Dict[tuple, _Kinds], most: int) -> List[Volume]:
    """The volumes with exactly the demanded chunks. A level solved in units of several chunks rounds
    its demand up to whole units, so a group's volumes can hold up to `most` chunks too many. The slack
    comes out of the volumes that finish last, where it shortens the work after the last epoch."""
    groups: Dict[tuple, List[int]] = defaultdict(list)
    for i, v in enumerate(volumes):
        groups[v.source, v.dests].append(i)
    out = list(volumes)
    for key, indices in groups.items():
        demanded = int(kinds[key].size.sum()) if key in kinds else 0
        slack = sum(volumes[i].size for i in indices) - demanded
        if not 0 <= slack <= most:
            raise AssertionError(f"host {key[0]}'s volumes to {key[1]} carry {demanded + slack} chunks "
                                 f"for a demand of {demanded}")
        for i in sorted(indices, key=lambda i: (max(b.ready for S in volumes[i].sends for b in S.fanout),
                                                i), reverse=True):
            taken = min(slack, volumes[i].size)
            out[i] = replace(volumes[i], size=volumes[i].size - taken)
            slack -= taken
    return [v for v in out if v.size]


# ------------------------------------------------------------------------------------------------
# What each host has to do
# ------------------------------------------------------------------------------------------------
@dataclass
class _Visit:
    """One volume at one host: how it arrives (None at its source) and the sends that take it on."""
    index: int                                    # into the volumes
    arrival: Optional[Tuple[Send, Branch]]
    departures: List[Tuple[int, Send]] = field(default_factory=list)     # (index into its sends, send)


def _visits(volumes: Sequence[Volume]) -> Dict[int, List[_Visit]]:
    hosts: Dict[int, List[_Visit]] = defaultdict(list)
    for i, v in enumerate(volumes):
        here = {v.source: _Visit(i, None)}
        for n, S in enumerate(v.sends):
            if S.sender not in here:
                raise AssertionError(f"volume {v}: host {S.sender} sends in epoch {S.epoch} before "
                                     f"anything delivers to it")
            here[S.sender].departures.append((n, S))
            for b in S.fanout:
                if b.receiver in here:
                    raise AssertionError(f"volume {v} reaches host {b.receiver} twice")
                here[b.receiver] = _Visit(i, (S, b))
        if not set(v.dests) <= set(here):
            raise AssertionError(f"volume {v} does not reach every host that wants it")
        for host, visit in here.items():
            hosts[host].append(visit)
    return hosts


class _Ports:
    """The GPUs behind each coarse link, and what each one's own link carries per epoch, in pieces."""

    def __init__(self, mapping: HierarchyMapping, topology: Topology, epoch_duration: float,
                 cut: int) -> None:
        self.mapping, self.topology, self.per_epoch = mapping, topology, epoch_duration * cut
        self.tol = snap_tolerance()
        self._links: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}

    def link(self, way: str, host: int, neighbor: int) -> Tuple[np.ndarray, np.ndarray]:
        """(GPUs, capacity of each) on `host`'s "out" or "in" link to coarse node `neighbor`."""
        key = (way, host, neighbor)
        if key not in self._links:
            sw = self.mapping.coarse_passthrough[neighbor]
            gpus = self.mapping.boundary_gpu[host, neighbor]
            c = self.topology.capacity
            self._links[key] = (np.array(gpus), self.per_epoch * np.array(
                [c[g][sw] if way == "out" else c[sw][g] for g in gpus], dtype=float))
        return self._links[key]


def _check_switched(volumes: Sequence[Volume]) -> None:
    for v in volumes:
        for S in v.sends:
            if not all(b.via for b in S.fanout):
                # A direct host-to-host link has no switch to measure each GPU's share of it against,
                # so which GPUs own it is undetermined. No topology so far needs it.
                raise NotImplementedError(
                    f"send {S} is a direct cell-to-cell link. Placing it onto GPUs is not implemented: "
                    f"hosts must reach each other through an un-collapsed switch.")


# ------------------------------------------------------------------------------------------------
# The model both passes build
# ------------------------------------------------------------------------------------------------
class _HostModel:
    """One host's mixed-integer program, built in numpy blocks. Variables and rows are arrays of indices,
    and `put` fills in coefficients for whole arrays of them at once."""

    def __init__(self, host: int, ports: _Ports, horizon: int) -> None:
        self.host, self.ports, self.horizon = host, ports, horizon
        self.n = self.m = 0
        self.columns: List[Tuple[np.ndarray, ...]] = []          # (upper, integer, relay, miss, tie)
        self.relayed: List[np.ndarray] = []                      # variables that are 0 without relays
        # (GPU, epoch of the send, whether the relay goes to or from the GPU) -> relay variables
        self.relay_load: Dict[Tuple[int, int, str], List[int]] = defaultdict(list)
        self.bounds: List[Tuple[np.ndarray, np.ndarray]] = []
        self.entries: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.port_rows: Dict[Tuple[str, int, int], np.ndarray] = {}
        self.tie_total = 0.0                                     # the most the tie-breaks can sum to
        self.values: Optional[np.ndarray] = None

    # --- building -------------------------------------------------------------------------------
    def var(self, shape, upper=np.inf, integer=True, relay=False, miss=0.0, tie=0.0) -> np.ndarray:
        """New variables, 0 <= x <= upper. `relay` marks cost 1, `miss` is cost 2, `tie` cost 3."""
        size = int(np.prod(shape))
        self.columns.append(tuple(np.broadcast_to(np.asarray(a, dtype=float), shape).ravel()
                                  for a in (upper, integer, relay, miss, tie)))
        self.n += size
        return np.arange(self.n - size, self.n).reshape(shape)

    def rows(self, count: int, lower, upper) -> np.ndarray:
        self.bounds.append(tuple(np.broadcast_to(np.asarray(a, dtype=float), (count,))
                                 for a in (lower, upper)))
        self.m += count
        return np.arange(self.m - count, self.m)

    def put(self, rows, columns, coefficient=1.0) -> None:
        r, c, a = np.broadcast_arrays(rows, columns, coefficient)
        self.entries.append((r.ravel(), c.ravel(), a.ravel()))

    def charge(self, way: str, neighbor: int, epochs: range, columns: np.ndarray) -> None:
        """`columns[..., gpu]` chunks pass each GPU's port over `epochs`, an equal share in each."""
        gpus, capacity = self.ports.link(way, self.host, neighbor)
        for e in epochs:
            key = (way, neighbor, e)
            if key not in self.port_rows:
                self.port_rows[key] = self.rows(len(gpus), -np.inf, capacity + self.ports.tol)
            self.put(self.port_rows[key], columns, 1.0 / len(epochs))

    # --- what a volume does at this host ----------------------------------------------------------
    def leave(self, sends: Sequence[Tuple[int, Send]], owners: np.ndarray, size: int, owned=0
              ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """A volume that starts here, `owned` chunks of it per owner. Returns per send the variables
        [owner, out-GPU] -> chunks, and the rows [owner] (sent = owned), to which a caller that is still
        deciding the contents adds minus what each owner puts in."""
        out, supply = {}, {}
        links = {S.fanout[0].via[0] for _n, S in sends}
        gpus = np.unique(np.concatenate([self.ports.link("out", self.host, nb)[0] for nb in links]))
        first = min(S.epoch for _n, S in sends)
        away = owners[:, None] != gpus[None, :]
        # One relay to a GPU serves every send from it. Between equal totals, relay for later sends: a
        # relay for the first epoch delays the first send.
        relay = np.full(away.shape, -1)
        relay[away] = self.var(int(away.sum()), size, integer=False, relay=True,
                               tie=(self.horizon - first) / self.horizon)
        self.tie_total += size * len(links)
        for o, g in zip(*np.nonzero(away)):
            self.relay_load[int(gpus[g]), first, "to"].append(relay[o, g])
            self.relay_load[int(owners[o]), first, "from"].append(relay[o, g])
        for n, S in sends:
            nb = S.fanout[0].via[0]
            at, _cap = self.ports.link("out", self.host, nb)
            z = out[n] = self.var((len(owners), len(at)), size)
            supply[n] = self.rows(len(owners), owned, owned)
            self.put(supply[n][:, None], z)
            hop = relay[:, np.searchsorted(gpus, at)]
            needs = hop >= 0
            r = self.rows(int(needs.sum()), 0, np.inf)
            self.put(r, hop[needs])
            self.put(r, z[needs], -1.0)
            self.relayed.append(z[needs])
            self.charge("out", nb, range(S.epoch, S.epoch + S.span), z)
        return out, supply

    def land(self, arrival: Tuple[Send, Branch], counts: np.ndarray, miss=0.0) -> np.ndarray:
        """A volume that arrives here: variables [group of chunks, in-GPU], `counts` chunks per group."""
        S, b = arrival
        gpus, _cap = self.ports.link("in", self.host, b.via[-1])
        x = self.var((len(counts), len(gpus)), counts[:, None], miss=miss)
        self.put(self.rows(len(counts), counts, counts)[:, None], x)
        self.charge("in", b.via[-1], range(b.ready - S.span, b.ready), x)
        return x

    def forward(self, arrival: Tuple[Send, Branch], landed: np.ndarray,
                sends: Sequence[Tuple[int, Send]], size: int) -> Dict[int, np.ndarray]:
        """The sends that take an arrived volume on: per send, variables [out-GPU] -> chunks. In the
        epoch right after landing a chunk is still where it landed and leaves from there; an epoch later
        it can have been relayed."""
        _S, b = arrival
        came = self.ports.link("in", self.host, b.via[-1])[0].tolist()
        out, relay = {}, {}
        for n, T in sends:
            if T.epoch < b.ready:
                raise AssertionError(f"host {self.host} forwards in epoch {T.epoch} what it holds only "
                                     f"from epoch {b.ready}: {T}")
            nb = T.fanout[0].via[0]
            at = self.ports.link("out", self.host, nb)[0].tolist()
            f = out[n] = self.var(len(at), size)
            self.put(self.rows(1, size, size), f)
            self.charge("out", nb, range(T.epoch, T.epoch + T.span), f)
            tight = T.epoch == b.ready
            gpus = sorted(set(at) | set(came)) if tight else at
            rows = self.rows(len(gpus), 0, 0 if tight else np.inf)           # landed (+ relayed) - sent
            for g, r in zip(gpus, rows):
                if g in came:
                    self.put(r, landed[:, came.index(g)])
                if g in at:
                    self.put(r, f[at.index(g)], -1.0)
                if not tight:
                    if g not in relay:
                        relay[g] = self.var(1, size, integer=False, relay=True)
                        self.relay_load[g, T.epoch, "to"].append(relay[g][0])
                    self.put(r, relay[g])
        return out

    def even_out(self, loads: Sequence[Sequence[int]], most: Sequence[float], steps=None) -> None:
        """Cost 3: `loads` are lists of variables and `most` bounds each list's sum. The k-th unit of a
        load costs k, so loads are cheapest when even. A unit is a chunk, or larger where that would take
        more than `steps` units."""
        most = np.asarray(most, dtype=float)
        count = np.ceil(most).astype(int)
        if steps is not None:
            count = np.minimum(count, steps)
        load = np.repeat(np.arange(len(most)), count)
        if not len(load):
            return
        k = np.arange(len(load)) - np.repeat(np.cumsum(count) - count, count) + 1
        width = np.maximum(1.0, most[load] / count[load])
        unit = self.var(len(load), width, integer=False, tie=k)
        rows = self.rows(len(most), 0, 0)
        self.put(np.repeat(rows, [len(x) for x in loads]), np.concatenate([np.array(x) for x in loads]))
        self.put(rows[load], unit, -1.0)
        self.tie_total += float((k * width).sum())

    # --- solving ----------------------------------------------------------------------------------
    def solve(self, even_relays: bool = False) -> None:
        """Minimize the three costs in strict order. Relays come first, on their own: weighted against
        the others they need coefficients beyond the solver's precision, and a solve stopped at its limit
        keeps relays it did not need. Most hosts need none, so that is tried first; if a placement
        exists without relays it is the answer. Otherwise find the fewest, then hold them there.
        `even_relays` puts their NVLink load into cost 3 at that point, when their number is known.
        Cost 3 only breaks ties, so a long solve of it ends near its optimum (solve_mip's `unit`)."""
        if not self.n:
            self.values = np.zeros(0)
            return

        def assembled():
            upper, integer, relay, miss, tie = (np.concatenate(c) for c in zip(*self.columns))
            r, c, a = (np.concatenate(e) for e in zip(*self.entries))
            return (csr_matrix((a, (r, c)), shape=(self.m, self.n)),
                    *(np.concatenate(b) for b in zip(*self.bounds)), upper, integer, relay > 0,
                    (self.tie_total + 1.0) * miss + tie)         # one miss outweighs every tie-break

        def run(cost, A, lo, hi, upper, what, start=None, unit=None):
            # Only the variables that can be nonzero: without relays that is a small part of them.
            keep = np.flatnonzero(upper > 0)
            if len(keep) < len(upper):
                A = A[:, keep]
                used = (np.diff(A.indptr) > 0) | (lo > 0) | (hi < 0)
                A, lo, hi = A[used], lo[used], hi[used]
            x, why = solve_mip(cost[keep], A, lo, hi, integer[keep] > 0, upper[keep], name="lowering",
                               limit=WORK_LIMIT, exact=True, start=None if start is None else start[keep],
                               unit=unit)
            if x is None:
                return None, why
            if why == NOT_PROVEN:
                logger.warning("host %s: %s stopped at the work limit; using the best placement found, "
                               "not proven optimal", self.host, what)
            full = np.zeros(self.n)
            full[keep] = x
            return full, why

        A, lower_row, upper_row, upper, integer, relays, rest = assembled()
        none = np.where(relays, 0.0, upper)
        for z in self.relayed:
            none[z] = 0.0
        x, why = run(rest, A, lower_row, upper_row, none, "placing without relays",
                     unit=self.tie_total + 1.0)
        if x is None and relays.any():
            fewest, why = run(relays.astype(float), A, lower_row, upper_row, upper,
                              "finding the fewest relays")
            if fewest is not None:
                used = round(float(fewest[relays].sum()))
                if used and even_relays:
                    loads = list(self.relay_load.values())
                    self.even_out(loads, [min(used, upper[load].sum()) for load in loads], RELAY_STEPS)
                fewest = np.append(fewest, np.full(self.n - len(fewest), np.nan))        # start: unknown
                A, lower_row, upper_row, upper, integer, relays, rest = assembled()
                x, _why = run(rest, vstack([A, csr_matrix(relays.astype(float))]).tocsr(),
                              np.append(lower_row, -np.inf), np.append(upper_row, used + 1e-6),
                              upper if used else none, "placing with the fewest relays", fewest,
                              unit=self.tie_total + 1.0)
                x = fewest if x is None else x
        if x is None:
            raise RuntimeError(
                f"host {self.host}: its volumes have no placement on its GPUs in whole chunks ({why}). A "
                f"coarse link is the sum of its GPUs' own links; what fits the sum does not fit the "
                f"parts here. If one GPU's link carries less than a chunk per epoch, pin a longer "
                f"epoch_duration for this level (teccl/solvers/docs/milp_nonuniform_links.md, I4).")
        self.values = np.rint(np.where(integer > 0, x, 0.0)).astype(int)

    def __getitem__(self, columns: np.ndarray) -> np.ndarray:
        return self.values[columns]


# ------------------------------------------------------------------------------------------------
# The two passes
# ------------------------------------------------------------------------------------------------
def name_host(host: int, visits: Sequence[_Visit], volumes: Sequence[Volume],
              kinds: Dict[tuple, _Kinds], ports: _Ports, horizon: int) -> Dict[int, np.ndarray]:
    """What each volume that starts at `host` carries: volume -> chunks per kind.

    Out-GPUs are chosen along with the contents, against the host's real port limits, and then dropped:
    place decides them again knowing everything. Volumes the host forwards for others compete for the
    same ports and are included as plain counts.

    Relays are charged per send here, one call of leave or forward each, although a relay to a GPU
    serves every send from it. Place counts them exactly; that count is a maximum over the sends, whose
    relaxation is weak, and with the contents still open it can take many times longer to prove.
    """
    m = _HostModel(host, ports, horizon)
    own = [v for v in visits if v.arrival is None and v.departures]
    x: Dict[int, np.ndarray] = {}
    groups: Dict[tuple, List[int]] = defaultdict(list)
    arriving: Dict[tuple, List[tuple]] = defaultdict(list)        # (host, in-link, epoch) -> volumes
    for v in own:
        vol = volumes[v.index]
        K = kinds[host, vol.dests]
        groups[host, vol.dests].append(v.index)
        x[v.index] = columns = m.var(len(K.size), np.minimum(K.size, vol.size))
        m.put(m.rows(1, vol.size, vol.size), columns)
        for departure in v.departures:
            _out, supply = m.leave([departure], K.owners, vol.size)
            m.put(supply[departure[0]][K.owner_of], columns, -1.0)
        for S in vol.sends:
            for b in S.fanout:
                if b.receiver in vol.dests:
                    arriving[b.receiver, b.via[-1], b.ready].append((vol, K, columns))
    for key, indices in groups.items():
        rows = m.rows(len(kinds[key].size), kinds[key].size, kinds[key].size)
        for i in indices:
            m.put(rows, x[i])
    _expect_landings(m, arriving)
    # Any owners can fill a volume at the same cost, and a solver left to choose takes few. Mix them: the
    # k-th chunk of one owner in a volume costs k.
    loads, most = [], []
    for v in own:
        vol = volumes[v.index]
        K = kinds[host, vol.dests]
        for o in range(len(K.owners)):
            mine = np.flatnonzero(K.owner_of == o)
            loads.append(x[v.index][mine])
            most.append(min(vol.size, K.size[mine].sum()))
    if loads:
        m.even_out(loads, most, NAME_STEPS)
    for v in visits:
        if v.arrival is not None and v.departures:
            size = volumes[v.index].size
            landed = m.land(v.arrival, np.array([size]))
            for departure in v.departures:
                m.forward(v.arrival, landed, [departure], size)
    m.solve()
    return {i: m[columns] for i, columns in x.items()}


def _expect_landings(m: _HostModel, arriving: Dict[tuple, List[tuple]]) -> None:
    """Naming's estimate of the other end. Of the chunks this host sends over one in-link of V in one
    epoch, each GPU there is taken to receive its fair share of them; a chunk no wanting GPU has room for
    is a miss (cost 2) and must reach its wanters over NVLink, which is evened out over them (cost 3).
    Other hosts send to V as well and this solve cannot see them, so it shapes the cost and never makes
    a host infeasible."""
    late: Dict[Tuple[int, int], List[tuple]] = defaultdict(list)            # (V, epoch) -> misses
    for (V, neighbor, ready), items in arriving.items():
        gpus, capacity = m.ports.link("in", V, neighbor)
        room = None
        for vol, K, columns in items:
            wants = K.wants(V, gpus)
            partial = np.flatnonzero(~wants.all(axis=1))         # sets not every GPU here belongs to
            if not len(partial):
                continue
            if room is None:
                total = sum(v.size for v, _K, _c in items)
                room = m.rows(len(gpus), -np.inf, np.ceil(total * capacity / capacity.sum() - 1e-6))
            miss = m.var(len(partial), integer=False, miss=1.0)
            of, g = np.nonzero(wants[partial])
            hit = m.var(len(of), integer=False)
            rows = m.rows(len(partial), 0, np.inf)                          # miss + hit >= carried
            m.put(rows, miss)
            m.put(rows[of], hit)
            m.put(room[g], hit)
            position = np.full(len(wants), -1)
            position[partial] = np.arange(len(partial))
            row_of = position[K.set_of[V]]
            m.put(rows[row_of[row_of >= 0]], columns[row_of >= 0], -1.0)
            most = np.minimum(np.bincount(K.set_of[V], K.size, len(wants)), vol.size)
            for j, w in zip(miss, partial):
                late[V, ready] += [(t, j, most[w]) for t in K.sets[V][w]]
    if late:
        loads, most = [], []
        for items in late.values():
            gpu, j, w = (np.array(a) for a in zip(*items))
            gpus, which = np.unique(gpu, return_inverse=True)
            loads += [j[which == i] for i in range(len(gpus))]
            most += np.bincount(which, w).tolist()
        m.even_out(loads, most, NAME_STEPS)


@dataclass
class Placement:
    """One host's GPUs, as counts. Keys carry the volume's index."""
    # (volume, send) -> (owners, out-GPUs, chunks [owner, GPU])
    leaving: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict)
    # volume -> (its sets of wanters here, in-GPUs, chunks [set, GPU]); one set () where none want it
    landing: Dict[int, Tuple[List[Tuple[int, ...]], np.ndarray, np.ndarray]] = field(
        default_factory=dict)
    # (volume, send) -> (out-GPUs, chunks [GPU])
    forwarding: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def place_host(host: int, visits: Sequence[_Visit], volumes: Sequence[Volume],
               contents: Dict[int, np.ndarray], kinds: Dict[tuple, _Kinds], ports: _Ports,
               horizon: int) -> Placement:
    """The GPUs for everything `host` sends, receives and forwards, with every volume's contents known.

    Contents never decide whether this has a solution, only its cost: any chunk may land on any GPU of
    its in-link, and a departing chunk can be relayed first.
    """
    m = _HostModel(host, ports, horizon)
    result = Placement()
    after: Dict[Tuple[int, int], List[np.ndarray]] = defaultdict(list)       # (GPU, epoch) -> variables
    most: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    room: Dict[Tuple[int, int, int], float] = defaultdict(float)
    for v in visits:
        vol = volumes[v.index]
        K, carried = kinds[vol.source, vol.dests], contents[v.index]
        size = int(carried.sum())
        if not size:
            continue
        if v.arrival is None:
            if v.departures:
                per_owner = np.bincount(K.owner_of, carried, len(K.owners))
                here = per_owner > 0
                out, _rows = m.leave(v.departures, K.owners[here], size, per_owner[here])
                for n, S in v.departures:
                    result.leaving[v.index, n] = (
                        K.owners[here], ports.link("out", host, S.fanout[0].via[0])[0], out[n])
            continue
        S, b = v.arrival
        gpus, capacity = ports.link("in", host, b.via[-1])
        if host in vol.dests:
            per_set = np.bincount(K.set_of[host], carried, len(K.sets[host]))
            here = np.flatnonzero(per_set)
            sets, counts = [K.sets[host][j] for j in here], per_set[here]
            wants = K.wants(host, gpus)[here]
            landed = m.land(v.arrival, counts, miss=~wants)
            for j, w in enumerate(sets):
                for i, g in enumerate(gpus.tolist()):
                    if len(w) > 1 or w[0] != g:                   # someone besides g wants the chunk
                        after[g, b.ready].append(landed[j, i])
                        most[g, b.ready][b.via[-1]] += counts[j]
        else:
            sets, landed = [()], m.land(v.arrival, np.array([size]))
        for i, g in enumerate(gpus.tolist()):
            key = (g, b.ready, b.via[-1])
            room[key] = max(room[key], np.floor((capacity[i] + ports.tol) * S.span))
        result.landing[v.index] = (sets, gpus, landed)
        for n, f in m.forward(v.arrival, landed, v.departures, size).items():
            result.forwarding[v.index, n] = (
                ports.link("out", host, vol.sends[n].fanout[0].via[0])[0], f)
    if after:
        m.even_out(list(after.values()), [sum(min(n, room[g, e, nb]) for nb, n in most[g, e].items())
                                          for g, e in after])
    m.solve(even_relays=True)
    result.leaving = {k: (o, g, m[z]) for k, (o, g, z) in result.leaving.items()}
    result.landing = {k: (w, g, m[z]) for k, (w, g, z) in result.landing.items()}
    result.forwarding = {k: (g, m[z]) for k, (g, z) in result.forwarding.items()}
    return result


# ------------------------------------------------------------------------------------------------
# Counts to chunks
# ------------------------------------------------------------------------------------------------
def _take(pool: List[int], held: List[int], before: List[int]) -> List[int]:
    """Give each chunk one GPU of `pool` (one entry per chunk): the GPU its last send left from or the
    one holding it where the counts allow, so that the relays are the ones the placement paid for."""
    left: Dict[int, int] = defaultdict(int)
    for g in pool:
        left[g] += 1
    chosen: List[Optional[int]] = [None] * len(held)
    for wish in (before, held):
        for i, g in enumerate(wish):
            if chosen[i] is None and left[g] > 0:
                chosen[i] = g
                left[g] -= 1
    rest = [g for g, k in left.items() for _ in range(k)]
    return [g if g is not None else rest.pop() for g in chosen]


def _pair(senders: List[int], wanted: List[Tuple[int, ...]], pool: Dict[Tuple[int, ...], List[int]],
          epoch: int, used: Dict[tuple, int], size: int) -> List[int]:
    """Give each chunk one landing GPU out of `pool[its wanters]` (one entry per chunk, as many per GPU as
    place decided): the one its sender has used least, in this epoch and then overall, so that a GPU's
    arrivals come from many senders. `used` counts both and is kept across volumes; ties go around the
    host's `size` GPUs from the sender's own position."""
    chosen = []
    for s, w in zip(senders, wanted):
        g = min(set(pool[w]), key=lambda g: (used[s, g, epoch], used[s, g], (g - s) % size, g))
        pool[w].remove(g)
        used[s, g, epoch] += 1
        used[s, g] += 1
        chosen.append(g)
    return chosen


def _emit(volumes: Sequence[Volume], contents: Dict[int, np.ndarray], kinds: Dict[tuple, _Kinds],
          placed: Dict[int, Placement], mapping: HierarchyMapping, result: IdentityResolution) -> None:
    """Give the counts real chunks and append the level's Sends and intra-host demands to `result`."""
    pools = {key: [list(reversed(chunks)) for chunks in K.members] for key, K in kinds.items()}
    used: Dict[tuple, int] = defaultdict(int)
    for i, v in enumerate(volumes):
        key = (v.source, v.dests)
        K = kinds[key]
        # Parallel lists over the volume's chunks from here on.
        of = np.repeat(np.arange(len(K.size)), contents[i]).tolist()
        chunks = [pools[key][k].pop() for k in of]
        if not chunks:
            continue
        owners = K.owners[K.owner_of[of]].tolist()
        at = {v.source: owners}
        ready: Dict[int, Optional[int]] = {v.source: None}
        last: Dict[int, List[int]] = {}
        for n, S in enumerate(v.sends):
            U, held = S.sender, at[S.sender]
            if U == v.source:
                rows, gpus, counts = placed[U].leaving[i, n]
                pool = {o: np.repeat(gpus, c).tolist() for o, c in zip(rows.tolist(), counts)}
                senders = list(held)
                for o in pool:
                    mine = [j for j, own in enumerate(owners) if own == o]
                    was = [last.get(U, held)[j] for j in mine]
                    for j, g in zip(mine, _take(pool[o], [o] * len(mine), was)):
                        senders[j] = g
            else:
                gpus, counts = placed[U].forwarding[i, n]
                senders = _take(np.repeat(gpus, counts).tolist(), held, last.get(U, held))
            last[U] = senders
            landings = []
            for b in S.fanout:
                V = b.receiver
                sets, gpus, counts = placed[V].landing[i]
                pool = {w: np.repeat(gpus, c).tolist() for w, c in zip(sets, counts)}
                if V in v.dests:
                    wanted = [K.sets[V][s] for s in K.set_of[V][of].tolist()]
                else:
                    wanted = [()] * len(chunks)
                at[V] = _pair(senders, wanted, pool, b.ready, used, len(mapping.coarse_cells[V].gpus))
                ready[V] = b.ready
                via = tuple(mapping.coarse_passthrough[s] for s in b.via)
                landings.append([Branch(g, via, b.ready) for g in at[V]])
                result.intra_demands += [
                    IntraCellDemand(cell=V, kind="ingress_distribution", identity=d, src_gpu=g,
                                    dst_gpus=w, volume=1.0, deadline_epoch=b.ready - 1)
                    for d, g, w in zip(chunks, at[V], wanted) if w]
            result.intra_demands += [
                IntraCellDemand(cell=U, kind="egress_stage", identity=d, src_gpu=h, dst_gpus=(g,),
                                volume=1.0, deadline_epoch=S.epoch, release_band=ready[U],
                                hard=None if ready[U] is None else True)
                for d, h, g in zip(chunks, held, senders) if h != g]
            result.pieces += [Send(identity=d, sender=g, epoch=S.epoch, span=S.span, fanout=fanout)
                              for d, g, fanout in zip(chunks, senders, zip(*landings))]
    left = {key: sum(map(len, pool)) for key, pool in pools.items() if any(pool)}
    if left:
        raise AssertionError(f"chunks no volume carries, per (source, destinations): {left}")


# ------------------------------------------------------------------------------------------------
# The level
# ------------------------------------------------------------------------------------------------
def lower_level(solution, mapping: HierarchyMapping, fine_demand, fine_topology: Topology,
                unit: int = 1, scale: Optional[ChunkScale] = None, relabel=None) -> IdentityResolution:
    """Lower one solved level (a CoarseSolution): its network sends on real GPUs, and the work its cells
    are left with. `unit` is the fine chunks per coarse chunk it was solved with. `relabel`
    (LevelDemand.relabel) is needed below the root, where a demand tensor's labels are local slots."""
    volumes, cut = read_volumes(solution, mapping, unit)
    return lower_volumes(volumes, cut, mapping, fine_demand, fine_topology, solution.epoch_duration,
                         scale=scale, relabel=relabel, slack=(unit - 1) * cut)


def lower_volumes(volumes: Sequence[Volume], cut: int, mapping: HierarchyMapping, fine_demand,
                  fine_topology: Topology, epoch_duration: float,
                  scale: Optional[ChunkScale] = None, relabel=None,
                  slack: int = 0) -> IdentityResolution:
    """Lower one level: its volumes, in 1/`cut` chunks, onto real chunks and GPUs.

    `relabel` turns a coordinate of `fine_demand` into the chunk it stands for, needed below the root
    (see reconstruct.identity_sets); who holds a chunk is the tensor's first axis at every depth.
    `slack` is the most pieces a (source, destinations) group's volumes may hold beyond its demand.
    """
    _check_switched(volumes)
    root = scale or ChunkScale(bytes_per_chunk=fine_topology.chunk_size,
                               num_chunks=_num_fine_chunks(fine_demand))
    result = IdentityResolution(scale=root.refine(cut), subdivision=cut)
    root.assert_conserves(result.scale)

    kinds = _kinds_of(volumes, fine_demand, mapping, relabel, cut)
    volumes = _remove_slack(volumes, kinds, slack)
    ports = _Ports(mapping, fine_topology, epoch_duration, cut)
    hosts = _visits(volumes)
    horizon = 1 + max((S.epoch for v in volumes for S in v.sends), default=0)

    contents: Dict[int, np.ndarray] = {}
    if any(v.carried is not None for v in volumes):
        # The solver chose the chunks; any of the same kinds will do as well.
        kind_of = {(key, d): k for key, K in kinds.items() for k, ds in enumerate(K.members) for d in ds}
        for i, v in enumerate(volumes):
            key = (v.source, v.dests)
            contents[i] = np.bincount([kind_of[key, d] for d in v.carried],
                                      minlength=len(kinds[key].size))
    else:
        for host in sorted({v.source for v in volumes}):
            contents.update(name_host(host, hosts[host], volumes, kinds, ports, horizon))
    placed = {host: place_host(host, hosts[host], volumes, contents, kinds, ports, horizon)
              for host in sorted(hosts)}
    _emit(volumes, contents, kinds, placed, mapping, result)
    return finish_resolution(result, mapping, fine_demand, fine_topology, epoch_duration,
                             relabel=relabel)
