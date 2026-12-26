"""Write the hetero Case 1 W3 inputs (MoE dispatch / combine between an attention pool and an expert
pool; teccl/hetero_case1_design.md section 4): 1a / 1b / 1c x N1 / N2 / N2t x hierarchical / flat x
dispatch / combine x three expert loads.

    PYTHONPATH=. python -m teccl.examples.hetero_case1_w3_gen [outdir]

Per setup, in `outdir` (default teccl/examples/sample_inputs), up to six files,
<setup>_w3_<dispatch|combine>_<load>.json:

    even        every expert equally popular
    z12_spread  Zipf 1.2, the 16 hottest experts on 16 different GPUs (GPU 0 the hottest)
    z12_packed  Zipf 1.2, the 4 hottest experts all on GPU 0, the next 4 on GPU 1, ...

Every file is an AllToAllV solved by the LP. The traffic is in
teccl/demands/hetero_case1_w3_<dispatch|combine>_<load>.json, written here too (`python -m
teccl.demand_gen moe`, whose command each file records). It depends on neither the scenario nor the
network, so all the setups share the six files.

Hierarchical runs under skew, as the solver stands:
    N1         the root is the closed-form single-switch row, which sends every chunk straight to its
               GPU: no relaying around the hot GPU's NIC, so this is the direct-send baseline. The
               flat run is the one that relays.
    N2 / N2t   the root is an LP and relays, except combine + z12_packed, which is not written: every
               hand-off from the hot GPU to its host-mates is staged under the first root epoch
               and does not fit in it, at any epoch length tried (1x, 2x, 4x).
"""
import json
import os
import sys

from teccl.demand_gen.__main__ import main as demand_gen
from teccl.examples.hetero_case1_w1_gen import DEMANDS, NETS, SCENARIOS

TOKENS = 4096                            # per attention GPU
BYTES_PER_TOKEN = 8192 * 2               # hidden size x BF16
TOP_K, EXPERTS_PER_GPU = 8, 4            # 64 experts on GPUs 0-15
CHUNK = 64 * BYTES_PER_TOKEN             # 1 MiB = 64 tokens; pads the skewed loads 1.6 %, even 0
CHUNKS_PER_EPOCH = 32                    # on the slowest NIC: whole chunks per NIC and epoch
LOADS = {
    "even": (0.0, "spread", "every expert equally popular"),
    "z12_spread": (1.2, "spread", "Zipf 1.2, hottest experts on different GPUs"),
    "z12_packed": (1.2, "packed", "Zipf 1.2, the 4 hottest experts all on GPU 0"),
}


def runs(net, mode, phase, load):
    """Whether the setup is written: see the module docstring."""
    return not (mode == "hierarchical" and net != "n1" and (phase, load) == ("combine", "z12_packed"))


def chunks_per_epoch(net, mode, phase, load):
    """Doubled for a hierarchical z12_spread combine on N2 / N2t: the hot expert GPU's hand-offs to
    its host-mates need 944 rounds in the first root epoch, which holds 576 at the usual length."""
    longer = mode == "hierarchical" and net != "n1" and (phase, load) == ("combine", "z12_spread")
    return CHUNKS_PER_EPOCH * (2 if longer else 1)


def demand_file(phase, load):
    return f"{DEMANDS}/hetero_case1_w3_{phase}_{load}.json"


def write_demands():
    for phase in ("dispatch", "combine"):
        for load, (zipf, hot, _) in LOADS.items():
            demand_gen(["moe", "--phase", phase, "--attention", "16-31", "--experts", "0-15",
                        "--experts-per-gpu", str(EXPERTS_PER_GPU), "--tokens", str(TOKENS),
                        "--token-bytes", str(BYTES_PER_TOKEN), "--top-k", str(TOP_K),
                        "--zipf", str(zipf), "--hot", hot, "-o", demand_file(phase, load)])


def make_input(s, net, mode, phase, load):
    """(name, input dict) of one run."""
    c, net_name = SCENARIOS[s], NETS[net][0]
    hier = mode == "hierarchical"
    name = f"hetero_case1_{s}_{net}_{mode}_w3_{phase}_{load}"
    epoch = chunks_per_epoch(net, mode, phase, load) * CHUNK / c["nic"]
    inst = {"demand_file": demand_file(phase, load),
            "chunk": {"unit": {"bytes": CHUNK}, "rounding": "ceil"},
            "formulation": 2, "switch_copy": False, "epoch_type": [3, 1] if hier else 3,
            "epoch_duration": [epoch, -1] if hier else epoch, "epoch_multiplier": 1,
            "num_epochs": -1, "alpha_threshold": 0.1, "switch_pipeline": True, "symmetry": True,
            "objective_type": 6, "solution_method": 1, "hierarchical": hier}
    if hier:
        # One chunk per GPU of a host in each root chunk. Left to itself the root takes the gcd of
        # the host-pair volumes, up to 2048 chunks here, and its rounding error grows with it.
        inst.update(hierarchy_prefix=name, level_chunking=8)
    inst["schedule_output_file"] = f"Schedules/{name}{'_flat' if hier else ''}.json"
    way = ("GPUs 16-31 (attention) send tokens to GPUs 0-15 (experts)" if phase == "dispatch" else
           "GPUs 0-15 (experts) return outputs to GPUs 16-31 (attention)")
    return name, {
        "_comment": f"Hetero Case 1{s} W3 MoE {phase}, {c['hosts']}, network {net_name}; generated "
                    f"by teccl/examples/hetero_case1_w3_gen.py. {way}; {LOADS[load][2]}. Chunk "
                    f"{CHUNK / 1e6:.3f} MB, {'root ' if hier else ''}epoch {epoch * 1e3:.4f} ms.",
        "TopologyParams": {"topo_file": f"teccl/topologies/hetero_case1_{s}_{net}.topo",
                           "name": f"HeteroCase1{s.upper()}{net.upper()}", "chassis": 1,
                           "chunk_size": 1},
        "GurobiParams": {"time_limit": 5, "feasibility_tol": 1e-6, "optimality_tol": 1e-6,
                         "output_flag": 1, "log_file": "_" + name, "log_to_console": 0,
                         "method": -1, "crossover": -1},
        "InstanceParams": inst}


def main(outdir="teccl/examples/sample_inputs"):
    os.makedirs(outdir, exist_ok=True)
    write_demands()
    n = 0
    for s in SCENARIOS:
        for net in NETS:
            for mode in ("hierarchical", "flat"):
                for phase in ("dispatch", "combine"):
                    for load in LOADS:
                        if not runs(net, mode, phase, load):
                            continue
                        name, d = make_input(s, net, mode, phase, load)
                        with open(os.path.join(outdir, name + ".json"), "w") as f:
                            json.dump(d, f, indent=4)
                            f.write("\n")
                        n += 1
    print(f"wrote {n} inputs to {outdir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
