"""Write the hetero Case 1 W3 inputs (MoE dispatch / combine between an attention pool and an expert
pool; teccl/hetero_case1_design.md section 4): 1a / 1b / 1c x N1 / N2 / N2t x hierarchical / flat x
dispatch / combine x three expert loads.

    PYTHONPATH=. python -m teccl.examples.hetero_case1_w3_gen [outdir]

Per setup, in `outdir` (default teccl/examples/sample_inputs), up to six files,
<setup>_w3_<dispatch|combine>_<load>.json:

    even        every expert equally popular
    z12_spread  Zipf 1.2, the 16 hottest experts on 16 different GPUs (GPU 0 the hottest)
    z12_packed  Zipf 1.2, the 4 hottest experts all on GPU 0, the next 4 on GPU 1, ...

Every file is an AllToAllV solved by the LP. The traffic is not written out: `moe_expected`
(teccl/solvers/demand_input.py) computes the 32 x 32 byte matrix from the block's fields.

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

from teccl.examples.hetero_case1_w1_gen import NETS, SCENARIOS

TOKENS = 4096                            # per attention GPU
BYTES_PER_TOKEN = 8192 * 2               # hidden size x BF16
TOP_K, EXPERTS = 8, 64
CHUNK = 64 * BYTES_PER_TOKEN             # 1 MiB = 64 tokens; pads the skewed loads 1.6 %, even 0
CHUNKS_PER_EPOCH = 32                    # on the slowest NIC: whole chunks per NIC and epoch
LOADS = {
    "even": ({"zipf": 0.0}, "spread", "every expert equally popular"),
    "z12_spread": ({"zipf": 1.2}, "spread", "Zipf 1.2, hottest experts on different GPUs"),
    "z12_packed": ({"zipf": 1.2}, "packed", "Zipf 1.2, the 4 hottest experts all on GPU 0"),
}


def runs(net, mode, phase, load):
    """Whether the setup is written: see the module docstring."""
    return not (mode == "hierarchical" and net != "n1" and (phase, load) == ("combine", "z12_packed"))


def chunks_per_epoch(net, mode, phase, load):
    """Doubled for a hierarchical z12_spread combine on N2 / N2t: the hot expert GPU's hand-offs to
    its host-mates need 944 rounds in the first root epoch, which holds 576 at the usual length."""
    longer = mode == "hierarchical" and net != "n1" and (phase, load) == ("combine", "z12_spread")
    return CHUNKS_PER_EPOCH * (2 if longer else 1)


def demand(load, phase):
    zipf, order, _ = LOADS[load]
    return {"source": "moe_expected", "phase": phase,
            "tokens_per_rank": [0] * 16 + [TOKENS] * 16, "bytes_per_token": BYTES_PER_TOKEN,
            "top_k": TOP_K, "num_experts": EXPERTS,
            "placement": [e % 16 for e in range(EXPERTS)],
            "popularity": zipf, "hot_order": order,
            "chunk": {"unit": {"bytes": CHUNK}, "rounding": "ceil"}}


def make_input(s, net, mode, phase, load):
    """(name, input dict) of one run."""
    c, net_name = SCENARIOS[s], NETS[net][0]
    hier = mode == "hierarchical"
    name = f"hetero_case1_{s}_{net}_{mode}_w3_{phase}_{load}"
    epoch = chunks_per_epoch(net, mode, phase, load) * CHUNK / c["nic"]
    inst = {"collective": 7, "demand": demand(load, phase), "formulation": 2, "switch_copy": False,
            "num_chunks": 1, "epoch_type": [3, 1] if hier else 3,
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


def _dump(d, path):
    """json.dump, with the two per-rank lists laid out in rows (tokens: one row per host of 8 GPUs;
    placement: one row per 16 experts, so a column is a GPU)."""
    block, rows = d["InstanceParams"]["demand"], {}
    for key, width in (("tokens_per_rank", 8), ("placement", 16)):
        v = block[key]
        rows[key] = ",\n".join(" " * 16 + ", ".join(map(str, v[i:i + width]))
                               for i in range(0, len(v), width))
        block[key] = f"@{key}@"
    text = json.dumps(d, indent=4)
    for key, r in rows.items():
        text = text.replace(f'"@{key}@"', "[\n" + r + "\n            ]")
    json.loads(text)
    with open(path, "w") as f:
        f.write(text + "\n")


def main(outdir="teccl/examples/sample_inputs"):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for s in SCENARIOS:
        for net in NETS:
            for mode in ("hierarchical", "flat"):
                for phase in ("dispatch", "combine"):
                    for load in LOADS:
                        if not runs(net, mode, phase, load):
                            continue
                        name, d = make_input(s, net, mode, phase, load)
                        _dump(d, os.path.join(outdir, name + ".json"))
                        n += 1
    print(f"wrote {n} inputs to {outdir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
