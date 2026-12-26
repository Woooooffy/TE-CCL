"""Write the AllToAllV / AllGatherV test-case suite (teccl/demand_input_design.md §11) as solver
input JSONs and the demand files they read.

    PYTHONPATH=. python -m teccl.examples.a2av_suite.gen_inputs [outdir]

One input per (topology, pattern, formulation), named <topology>_<pattern>_<lp|milp>.json, in
`outdir` (default teccl/examples/a2av_suite/inputs), and one demand file per (topology, pattern) in
`outdir`/demands. Every pattern averages about one BASE block of
S bytes per ordered pair, so the patterns are comparable on one topology; the chunk is S / 2, so a
generator's uneven blocks span a few chunks and the ceil rounding pads some of them.

Topologies (flat smoke, phase P3):
    star    Star: 3 GPUs on one switch                                      LP + MILP
    mini4   mini_2gpu_1nic with 4 of its 8 GPUs active (case 2B's [0, 2, 3, 5]: srv1 contributes
            both GPUs, which share one NIC)                                   LP + MILP
    mini8   mini_2gpu_1nic, all 8 GPUs                                       LP only (the uniform
            AllToAll MILP there already runs past an hour)

Patterns (#: §11's numbering):
    1 uniform              every block S
    2 spread05 / spread10  nccl-tests' generated pattern at spread 0.5 / 1.0
    3 rotated              rccl-tests' rotated pattern
    4 hot_recv             column 0 x 8 (incast)
    5 hot_send             row 0 x 8
    6 local_x4 / remote_x4 intra-host blocks x 4 / inter-host blocks x 4 (hosts only: mini)
    7 permutation          rank r sends (P - 1) S to rank r + 1 only
    8 moe_uniform          expected MoE dispatch among all the GPUs, zipf 0 (= #1)
    9 moe_z08 / moe_z12    zipf 0.8 / 1.2, hot experts spread over ranks
   10 moe_z12_packed       zipf 1.2, hot experts packed on rank 0

AllGatherV patterns (S is a rank's contribution):
      agv_uniform          every rank S (= ALLGATHER)
      agv_hot              rank 0 contributes 8 S
      agv_zero             the last rank contributes nothing (it only receives)
      agv_ramp             rank r contributes (r + 1) S / 2, so the blocks span 1..P/2 chunks
      agv_one_host         only the first host's GPUs contribute, 2 S each (hosts only: mini)
"""
import json
import os
import sys

from teccl.demand_gen.applications import moe
from teccl.demand_gen.basic import from_counts, from_matrix
from teccl.demand_gen.patterns import nccl_spread, rccl_rotated
from teccl.solvers.demand import write_demand

MINI = "teccl/topologies/topology-dsl-frontend/examples/mini_2gpu_1nic.topo"

TOPOLOGIES = {
    # name: (TopologyParams, active GPU node ids, base block S in bytes, host of a GPU or None,
    #        formulations)
    "star": ({"name": "Star", "chassis": 1, "chunk_size": 0.0625},
             [0, 1, 2], 62_500_000, None, ("lp", "milp")),
    "mini4": ({"topo_file": MINI, "name": "Mini2GPU1NIC", "chassis": 1, "chunk_size": 1},
              [0, 2, 3, 5], 1_000_000_000, lambda g: g // 2, ("lp", "milp")),
    "mini8": ({"topo_file": MINI, "name": "Mini2GPU1NIC", "chassis": 1, "chunk_size": 1},
              list(range(8)), 1_000_000_000, lambda g: g // 2, ("lp",)),
}


def _matrix(P, f):
    return [[int(f(s, t)) for t in range(P)] for s in range(P)]


def patterns(P, S, gpus, host):
    """AllToAllV pattern name -> its DemandRequest."""
    matrices = {
        "uniform": _matrix(P, lambda s, t: S),
        "spread05": nccl_spread(P, P * S, spread=0.5),
        "spread10": nccl_spread(P, P * S, spread=1.0),
        "rotated": rccl_rotated(P, S // 4),
        "hot_recv": _matrix(P, lambda s, t: 8 * S if t == 0 else S),
        "hot_send": _matrix(P, lambda s, t: 8 * S if s == 0 else S),
        "permutation": _matrix(P, lambda s, t: (P - 1) * S if t == (s + 1) % P else 0),
    }
    if host is not None:
        same = lambda s, t: host(gpus[s]) == host(gpus[t])
        matrices["local_x4"] = _matrix(P, lambda s, t: 4 * S if same(s, t) else S)
        matrices["remote_x4"] = _matrix(P, lambda s, t: S if same(s, t) else 4 * S)
    out = {name: from_matrix(M, gpus) for name, M in matrices.items()}
    # tokens * top_k * token_bytes = P * S per GPU, so a block averages S. Two experts per GPU.
    for name, zipf, hot in (("moe_uniform", 0.0, "spread"), ("moe_z08", 0.8, "spread"),
                            ("moe_z12", 1.2, "spread"), ("moe_z12_packed", 1.2, "packed")):
        out[name] = moe(gpus, gpus, experts_per_gpu=2, tokens=1000, token_bytes=P * S // 2000,
                        top_k=2, zipf=zipf, hot=hot)
    return out


def agv_patterns(P, S, gpus, host):
    """AllGatherV pattern name -> its DemandRequest."""
    counts = lambda f: from_counts([int(f(r)) for r in range(P)], gpus)
    out = {
        "agv_uniform": counts(lambda r: S),
        "agv_hot": counts(lambda r: 8 * S if r == 0 else S),
        "agv_zero": counts(lambda r: 0 if r == P - 1 else S),
        "agv_ramp": counts(lambda r: (r + 1) * S // 2),
    }
    if host is not None:
        out["agv_one_host"] = counts(lambda r: 2 * S if host(gpus[r]) == host(gpus[0]) else 0)
    return out


def make_input(topo_name, pattern, demand_file, formulation, outdir):
    topo, gpus, S, _host, _forms = TOPOLOGIES[topo_name]
    unit = S // 2
    agv = pattern.startswith("agv_")
    tag = f"{topo_name}_{pattern}_{formulation}"
    return {
        "_comment": f"{'AllGatherV' if agv else 'AllToAllV'} suite "
                    f"(teccl/examples/a2av_suite/gen_inputs.py): pattern {pattern} on {topo_name}, "
                    f"{formulation.upper()}. Base block {S} bytes, chunk {unit}.",
        "TopologyParams": dict(topo),
        "GurobiParams": {"time_limit": 120, "feasibility_tol": 1e-06, "optimality_tol": 1e-06,
                         "output_flag": 1, "log_file": "", "log_to_console": 0,
                         "method": -1, "crossover": -1},
        "InstanceParams": {
            "demand_file": demand_file,
            "chunk": {"unit": {"bytes": unit}, "rounding": "ceil"},
            "formulation": 2 if formulation == "lp" else 1,
            "switch_copy": False,
            "epoch_type": 2, "epoch_duration": -1, "epoch_multiplier": 1, "num_epochs": -1,
            "alpha_threshold": 0.1, "switch_pipeline": True, "symmetry": True,
            "objective_type": 6, "solution_method": 1, "hierarchical": False,
            "schedule_output_file": os.path.join(outdir, "schedules", f"{tag}.json"),
        },
    }


def main(outdir):
    os.makedirs(os.path.join(outdir, "demands"), exist_ok=True)
    written = []
    for topo_name, (_topo, gpus, S, host, forms) in TOPOLOGIES.items():
        every = dict(patterns(len(gpus), S, gpus, host), **agv_patterns(len(gpus), S, gpus, host))
        for pattern, request in every.items():
            demand_file = os.path.join(outdir, "demands", f"{topo_name}_{pattern}.json")
            write_demand(demand_file, request, "python -m teccl.examples.a2av_suite.gen_inputs")
            for formulation in forms:
                path = os.path.join(outdir, f"{topo_name}_{pattern}_{formulation}.json")
                with open(path, "w") as f:
                    json.dump(make_input(topo_name, pattern, demand_file, formulation, outdir), f,
                              indent=1)
                written.append(path)
    print(f"wrote {len(written)} inputs to {outdir}")
    return written


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs"))
