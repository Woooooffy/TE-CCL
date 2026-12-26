"""Hierarchy levels whose chunk unit leaves some chunks partly full (P5, teccl/demand_input_design.md
§5.3, §5.5, §21): InstanceParams.level_chunking with rounding "ceil".

A skewed AllToAllV on HeteroTaperedCluster (every block 1..6 chunks, seeded) has coprime coarse
volumes, so the exact gcd unit is 1 identity -- and at that unit the hierarchy cannot schedule it at
all: the intra-cell work of the first band overruns its coarse epoch. A unit of 4 or 8 identities,
rounded up, schedules it within a few percent of the cut bound.

Gurobi-free:
  [1] column_fills: a group's remainder goes to the column whose deliveries finish last, every
      other column holds b; a hand-built group (no fills) is full
Gurobi (seconds to a minute each):
  [2] T9: an LP level with {"gcd_multiple": 4} / ceil: step A places every identity (the padding
      stays unused room in its slots), the stitch's back_trace and link-capacity checks pass, and
      the schedule reports the level's unit and padding
  [3] T10: the same through a MILP level with {"gcd_multiple": 8} / ceil: the placement MIP sizes
      each column by its fill (the labelling checks every column's slots against its members)

Run from the repo root:
    PYTHONPATH=. conda run -n teccl python -m teccl.examples.hierarchy_level_ceil_test
"""
import json
import logging
import os
import tempfile

import numpy as np

from teccl.demand_gen.basic import from_matrix
from teccl.hierarchy.milp_routing import MilpGroup, PreservingDemand, column_fills
from teccl.input_data import Collective, Formulation, ObjectiveType, UserInputParams
from teccl.sends import Branch, Send
from teccl.solvers.demand import participants, write_demand
from teccl.topologies.hetero_tapered_cluster import HeteroTaperedCluster

logging.disable(logging.WARNING)


def _send(column, sender, epoch, ready):
    return Send(identity=column, sender=sender, epoch=epoch, span=1,
                fanout=(Branch(receiver=sender + 1, via=(9,), ready=ready),))


def test_column_fills():
    g = MilpGroup(cell=0, dest_cells=(1,), identities=list(range(7)), holders={},
                  columns=[0, 1, 2], fills=[3, 3, 1])
    columns = {(0, 0): [_send((0, 0), 0, 4, 6)], (0, 1): [_send((0, 1), 0, 0, 9)],
               (0, 2): [_send((0, 2), 0, 1, 2)]}
    fill = column_fills(PreservingDemand(tensor=[], groups=[g], b=3, policy={"gcd_multiple": 3},
                                         rounding="ceil"), columns)
    assert fill == {(0, 1): 1, (0, 0): 3, (0, 2): 3}, fill        # column 1 lands last, at 9
    hand = MilpGroup(cell=0, dest_cells=(1,), identities=[0, 1], holders={}, columns=[0, 1])
    assert column_fills(PreservingDemand(tensor=[], groups=[hand], b=1, policy="fine"),
                        columns) == {(0, 0): 1, (0, 1): 1}
    print("  [1] column_fills: the remainder rides the column that finishes last; others hold b")


def _skewed_matrix():
    rng = np.random.default_rng(7)
    return rng.integers(1, 7, size=(14, 14)).tolist()


SAMPLE = "teccl/examples/sample_inputs/hetero_hier_allgather_lp.json"


def _input(formulation, policy, out):
    """The hetero hierarchical sample's settings (as the CLI reads them), with the skewed AllToAllV
    demand, `formulation` at every level and `policy` rounded up."""
    from teccl.input_data import EpochType as E, ObjectiveType as O, SolutionMethod as M

    with open(SAMPLE) as f:
        d = json.load(f)
    ui = UserInputParams()
    for k, v in d["TopologyParams"].items():
        setattr(ui.topology, k, v)
    for k, v in d["GurobiParams"].items():
        setattr(ui.gurobi, k, v)
    for k, v in d["InstanceParams"].items():
        conv = {"objective_type": O, "solution_method": M, "collective": Collective,
                "formulation": Formulation, "epoch_type": E}.get(k)
        setattr(ui.instance, k, conv(v) if conv else v)
    ui.gurobi.log_file = ""
    i = ui.instance
    i.collective, i.formulation = None, formulation
    chunk = round(ui.topology.chunk_size * 1e9)
    gpus = participants(HeteroTaperedCluster(ui.topology))
    i.demand_file = out + ".demand.json"
    write_demand(i.demand_file, from_matrix(np.asarray(_skewed_matrix()) * chunk, gpus))
    if formulation == Formulation.MILP:                 # the sample's LP objective is PAPER
        i.objective_type = ObjectiveType.LEXICOGRAPHIC
    i.switch_copy = False
    i.level_chunking = {"unit": policy, "rounding": "ceil"}
    i.hierarchy_prefix, i.hierarchy_side_outputs = "level_ceil", False
    i.schedule_output_file = out
    return ui


def _solve(formulation, policy, tag):
    from teccl.scheduler import TECCLSolver

    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.makedirs(os.path.join(d, "Schedules"))
        out = os.path.join(d, "flat.json")
        ui = _input(formulation, policy, out)
        os.chdir(d)
        try:
            os.symlink(os.path.join(cwd, "teccl"), "teccl")
            TECCLSolver(ui).solve()        # back_trace and assert_link_capacity run in the stitch
        finally:
            os.chdir(cwd)
        with open(out) as f:
            info = json.load(f)
        assert os.path.exists(out.replace(".json", "_a2av_matrix.txt"))
    sec = info["12-Demand"]
    (level,) = sec["levels"]
    k = policy["gcd_multiple"]
    assert (level["formulation"], level["unit"], level["rounding"]) == (formulation.name, k, "ceil")
    assert level["padding"] > 0, level
    rep = sec["report"]
    assert info["4-Collective_Finish_Time"] >= rep["lower_bound_s"] - 1e-9
    print(f"  [{tag}] {formulation.name} level, unit {k} (ceil): {level['padding']} empty identity "
          f"slots, {info['4-Collective_Finish_Time']:.4f} s vs cut bound "
          f"{rep['lower_bound_s']:.4f} s (x{rep['makespan_over_bound']:.3f})")
    return info


if __name__ == "__main__":
    print("hierarchy levels with partly full chunks (level_chunking, rounding ceil)")
    test_column_fills()
    _solve(Formulation.LP, {"gcd_multiple": 4}, "2")
    _solve(Formulation.MILP, {"gcd_multiple": 8}, "3")
    print("level ceil tests OK")
