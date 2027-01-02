"""A demand file through the hierarchy when only some GPUs take part (teccl/docs/demand_input_design.md).

A uniform collective names its GPUs with active_node_indices, which marks the others passive on the
topology; a demand file names them by its transfers, and no GPU is marked. Either way the rest only
relay, so the schedule must be the same.

  AllToAll (LP level), AllGather and ReduceScatter (MILP level) over 7 of HeteroTaperedCluster's 14
  GPUs: every section of the two schedules is equal, up to the names, the solve time and the
  topology's fingerprint, which covers the passive list.

Run from the repo root (Gurobi, about 20 s):
    PYTHONPATH=. conda run -n teccl python -m teccl.examples.tests.hierarchy_demand_file_test
"""
import json
import os
import tempfile

import numpy as np

from teccl.demand_gen.basic import from_counts, from_matrix
from teccl.examples.tests.hierarchy_level_ceil_test import _input
from teccl.input_data import Collective, Formulation
from teccl.reduction import TOPOLOGY_KEY
from teccl.scheduler import TECCLSolver
from teccl.solvers.demand import write_demand

GPUS = (0, 1, 2, 5, 8, 9, 12)                       # 3 of host 0's, 1 of host 1's, 3 of host 2's
MAY_DIFFER = {"0-Collective", "0-Dual", "5-Algo_Bandwidth", "Solver_Time", TOPOLOGY_KEY}


def _solve(d, collective, formulation, request=None):
    out = os.path.join(d, "flat.json")
    ui = _input(formulation, {"gcd_multiple": 1}, out)
    ui.instance.level_chunking = None
    ui.instance.hierarchy_prefix = "demand_file_test"
    if request is None:
        ui.instance.collective, ui.instance.demand_file = collective, None
        ui.topology.active_node_indices = GPUS
    else:
        write_demand(ui.instance.demand_file, request(round(ui.topology.chunk_size * 1e9)))
    cwd = os.getcwd()
    os.chdir(d)                                     # the coarse schedule goes to ./Schedules
    try:
        TECCLSolver(ui).solve()
    finally:
        os.chdir(cwd)
    with open(out) as f:
        return json.load(f)


if __name__ == "__main__":
    P = len(GPUS)
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "Schedules"))
        os.symlink(os.path.abspath("teccl"), os.path.join(tmp, "teccl"))
        for uniform, level, ask in (
                (Collective.ALLTOALL, Formulation.LP,
                 lambda c: from_matrix(np.full((P, P), c), GPUS)),
                (Collective.ALLGATHER, Formulation.MILP, lambda c: from_counts([c] * P, GPUS)),
                (Collective.REDUCE_SCATTER, Formulation.MILP,
                 lambda c: from_counts([c] * P, GPUS, "reduce"))):
            a, b = _solve(tmp, uniform, level), _solve(tmp, uniform, level, ask)
            assert set(b) - set(a) == {"12-Demand"} and set(a) <= set(b), set(a) ^ set(b)
            differ = [k for k in a if k not in MAY_DIFFER and a[k] != b[k]]
            assert not differ, (uniform.name, differ)
            assert b["0-Participants"] == list(GPUS)
            print(f"  {uniform.name} ({level.name} level): the same schedule from a demand file, "
                  f"{b['4-Collective_Finish_Time']:.4f} s")
    print("hierarchy demand file tests OK")
