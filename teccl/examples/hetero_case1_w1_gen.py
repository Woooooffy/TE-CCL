"""Write the hetero Case 1 W1 inputs (FSDP AllGatherV / ReduceScatterV; teccl/docs/hetero_case1_design.md
section 4): 1a / 1b / 1c x N1 / N2 / N2t x hierarchical / flat x with / without in-network support.

    PYTHONPATH=. python -m teccl.examples.hetero_case1_w1_gen [outdir]

Per setup, in `outdir` (default teccl/examples/sample_inputs), four files:

    <setup>_w1_allgatherv_milp.json                    AllGatherV, network switches copy
    <setup>_w1_allgatherv_milp_nocopy.json             AllGatherV, no switch copies
    <setup>_w1_reduce_scatterv_innet_reversed.json     ReduceScatterV, network switches reduce: the
                                                       first one's schedule reversed, no solve
    <setup>_w1_reduce_scatterv_gpu_reversed.json       ReduceScatterV, merges at GPUs only: the
                                                       second one's schedule reversed, no solve

NVSwitches neither copy nor reduce in any of them. Run the AllGatherV of a pair first.

The traffic is in teccl/demands/hetero_case1_<a|b|c>_w1_<allgatherv|reduce_scatterv>.json, written
here too (`python -m teccl.demand_gen fsdp`, whose command each file records); a scenario's twelve
AllGatherV and ReduceScatterV setups share the two.

Shards are one 1.71 GB layer split by HBM. The chunk count is rounded up
(1b's 47 : 96 pads its old shards 2.1 %; 1a and 1c hierarchical pad nothing):
    hierarchical   one coarse chunk = 8 fine ones, one per GPU (not "cell": the gcd of a host's
                   chunks can be several times 8, and the epoch with it); the root epoch is
                   `mult` coarse chunks on the slowest host link. It must hold a host's fan-out of its own shards, which all
                   runs under the first epoch: 7 x shard / NVLink rate = 0.58 / 0.56 / 1.25 ms.
                   `fine` and `mult` make it 0.603 / 0.598 / 1.283 ms, the shortest that also
                   divides the network phase evenly: the last epoch's arrivals are fanned out
                   after it, so a longer epoch is a later finish.
    flat           a larger chunk, to keep the model small; epoch = one chunk on the slowest NIC.
                   Makespan only (reduce_traffic off): seconds per solve, but its traffic (relays,
                   switch hops) is whatever the solver found, not minimized.
"""
import json
import os
import sys

from teccl.demand_gen.__main__ import main as demand_gen

DEMANDS = "teccl/demands"
LAYER_BYTES = 1_710_000_000
A_UNIT = 2007 * 4096                     # 1a: 80 : 180 GB = 4 : 9 units
B_UNIT = 16 * 46711                      # 1b: 141 : 288 GB = 47 : 96 units
C_SHARD = 53_437_500                     # 1c: 80 : 80 GB
SCENARIOS = {
    # old / new shard (bytes); its HBM weights and unit alignment, which give those shards;
    # hierarchical chunk and epoch multiplier; flat chunk; hosts; old NIC
    "a": dict(old=4 * A_UNIT, new=9 * A_UNIT, shard=(80, 180, 4096), fine=A_UNIT // 3, mult=11, flat=9 * A_UNIT // 2,
              hosts="2 x DGX H100 + 2 x DGX B200", hbm="80 : 180 GB", nic=50e9),
    "b": dict(old=47 * B_UNIT, new=96 * B_UNIT, shard=(141, 288, 16), fine=4 * B_UNIT, mult=10, flat=48 * B_UNIT,
              hosts="2 x DGX H200 + 2 x DGX B300", hbm="141 : 288 GB", nic=50e9),
    "c": dict(old=C_SHARD, new=C_SHARD, shard=(80, 80, 4), fine=C_SHARD // 20, mult=12, flat=C_SHARD,
              hosts="2 x DGX A100 + 2 x DGX H100", hbm="80 : 80 GB", nic=25e9),
}
# What a scenario may override, for another case's generator (hetero_case2_w1_gen.py): its GPUs, old
# then new, as the demand generator writes them, the NICs of the host with the slowest
# network, the horizons (hierarchical, flat) and the flat time limit.
LAYOUT = dict(case="1", gpus=("0-15", "16-31"), nics=8, epochs=(9, 10), flat_hours=2,
              generator="teccl/examples/hetero_case1_w1_gen.py")
NETS = {"n1": ("N1 (one shared switch)", [36]),
        "n2": ("N2 (one leaf per generation + spine, non-blocking)", [36, 37, 38]),
        "n2t": ("N2t (one leaf per generation + spine, 2:1 taper)", [36, 37, 38])}


def demand_file(case, s, collective):
    return f"{DEMANDS}/hetero_case{case}_{s}_w1_{collective}.json"


def write_demands(scenarios):
    for s, c in scenarios.items():
        c = {**LAYOUT, **c}
        old, new, align = c["shard"]
        old_gpus, new_gpus = c["gpus"]
        for collective, op in (("allgatherv", "copy"), ("reduce_scatterv", "reduce")):
            demand_gen(["fsdp", "--layer-bytes", str(LAYER_BYTES), "--shard", f"{old_gpus}:{old}",
                        "--shard", f"{new_gpus}:{new}", "--align", str(align), "--op", op,
                        "-o", demand_file(c["case"], s, collective)])


def inputs(s, c, net, net_name, switches, mode):
    """(name, input dict) of the four runs of one setup of scenario `s`, described by `c`."""
    c = {**LAYOUT, **c}
    case, (old_gpus, new_gpus) = c["case"], c["gpus"]
    hier = mode == "hierarchical"
    setup = f"hetero_case{case}_{s}_{net}_{mode}_w1"
    chunk = c["fine"] if hier else c["flat"]
    epoch = c["mult"] * 8 * c["fine"] / (c["nics"] * c["nic"]) if hier else c["flat"] / c["nic"]
    head = (f"Hetero Case {case}{s} W1, {c['hosts']}, network {net_name}; generated by "
            f"{c['generator']}. One 1.71 GB layer sharded by HBM, {c['hbm']}: "
            f"{c['old'] / 1e6:.1f} MB per old GPU ({old_gpus}), {c['new'] / 1e6:.1f} MB per new GPU "
            f"({new_gpus}). ")
    for copy in (True, False):
        ag = f"{setup}_allgatherv_milp" + ("" if copy else "_nocopy")
        ag_out = f"Schedules/{ag}{'_flat' if hier else ''}.json"
        topo = {"topo_file": f"teccl/topologies/hetero_case{case}_{s}_{net}.topo",
                "name": f"HeteroCase{case}{s.upper()}{net.upper()}", "chassis": 1, "chunk_size": 1}
        size = {"unit": {"bytes": chunk}, "rounding": "ceil"}
        inst = {"demand_file": demand_file(case, s, "allgatherv"), "chunk": size, "formulation": 1,
                "epoch_type": 2, "epoch_multiplier": c["mult"] if hier else 1,
                "epoch_duration": -1, "num_epochs": c["epochs"][0 if hier else 1], "alpha_threshold": 0.1,
                "switch_copy": [True, False] if hier and copy else copy,
                "switch_pipeline": True, "symmetry": False, "switch_no_drop": True,
                "objective_type": 6, "solution_method": 1, "hierarchical": hier}
        if hier:
            inst.update(hierarchy_prefix=ag, level_chunking=8)
        else:
            inst["reduce_traffic"] = False
        inst["schedule_output_file"] = ag_out
        yield ag, {
            "_comment": head + f"AllGatherV, network switches {'copy' if copy else 'do not copy'}. "
                        f"Chunk {chunk / 1e6:.2f} MB, {'root ' if hier else ''}epoch "
                        f"{epoch * 1e3:.4f} ms.",
            "TopologyParams": topo,
            "GurobiParams": {"time_limit": 2 if hier else c["flat_hours"], "output_flag": 1, "log_to_console": 0,
                             "log_file": "_" + ag, "mip_gap": 1e-4, "mip_focus": 1,
                             "feasibility_tol": 1e-4, "intfeas_tol": 1e-4, "optimality_tol": 1e-4},
            "InstanceParams": inst}

        rs = f"{setup}_reduce_scatterv_{'innet' if copy else 'gpu'}_reversed"
        rs_topo = dict(topo, reducing_switch_indices=switches) if copy else dict(topo)
        yield rs, {
            "_comment": head + "ReduceScatterV, merging at "
                        + (f"GPUs and at the network switches (nodes {switches})" if copy
                           else "GPUs only")
                        + f": the reversal of {ag}'s schedule, no solve. Run that input first.",
            "TopologyParams": rs_topo,
            "GurobiParams": {},
            "InstanceParams": {"demand_file": demand_file(case, s, "reduce_scatterv"), "chunk": size,
                               "formulation": 1, "dual_schedule_file": ag_out,
                               "schedule_output_file": f"Schedules/{rs}.json"}}


def write_inputs(scenarios, nets, outdir):
    os.makedirs(outdir, exist_ok=True)
    write_demands(scenarios)
    n = 0
    for s, c in scenarios.items():
        for net, (net_name, switches) in nets.items():
            for mode in ("hierarchical", "flat"):
                for name, d in inputs(s, c, net, net_name, switches, mode):
                    with open(os.path.join(outdir, name + ".json"), "w") as f:
                        json.dump(d, f, indent=4)
                        f.write("\n")
                    n += 1
    print(f"wrote {n} inputs to {outdir}")


def main(outdir="teccl/examples/sample_inputs"):
    write_inputs(SCENARIOS, NETS, outdir)


if __name__ == "__main__":
    main(*sys.argv[1:])
