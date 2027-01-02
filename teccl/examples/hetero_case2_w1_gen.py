"""Write the hetero Case 2a W1 inputs (FSDP AllGatherV / ReduceScatterV; teccl/docs/hetero_case2_design.md
section 2.7): N1 / N2 / N2t x hierarchical / flat x with / without in-network support, 24 files.

    PYTHONPATH=. python -m teccl.examples.hetero_case2_w1_gen [outdir]

Same four files per setup, names and solver settings as Case 1 (hetero_case1_w1_gen.py, which does the
writing). Demands: teccl/demands/hetero_case2_a_w1_<allgatherv|reduce_scatterv>.json.

One 1.71 GB layer split by HBM, 80 : 186 GB = 40 : 93 units of UNIT bytes. Chunk sizes, rounded up:
    hierarchical   4 units, 4.94 MB: exactly 10 per H100 GPU, 23.25 -> 24 per GB200 GPU (3.2 % padding
                   on those shards). A coarse chunk is 8 of them, so an H100 host owns 10 and a
                   GB200 VM 12. The root epoch is 4 coarse chunks on a VM's 200 GB/s = 0.791 ms, which
                   holds an H100 host's fan-out of its own shards (7 x 49.4 MB / 450 GB/s = 0.769 ms).
                   A VM takes in 2 x 10 + 12 = 32 coarse chunks: exactly 8 epochs, 6.33 ms, against the
                   unpadded bound of 6.25 ms.
    flat           half a GB200 shard, 57.5 MB, as in Case 1, to keep the model small: 0.86 -> 1 per
                   H100 GPU (16 % padding on those shards), 2 per GB200 GPU; epoch = one chunk on a NIC,
                   1.149 ms. A VM takes in 24 chunks on 4 NICs: 6 epochs, and the last arrivals
                   still have to be fanned out: 7 epochs, 8.04 ms, is the least on this grid. The
                   solver usually finds it within 45 s, not always (N2 and N2t without copies each
                   stopped at 8 epochs once), hence the 3 min limit. The limit, not a proof, ends the
                   solve: the solver's floor counts links per GPU, not per host, and stays at 4.
                   24.7 MB (20 units: 2 and 5 per GPU, 14 epochs) would be closer to the bound but is
                   too large for a laptop: its root relaxation alone takes 15 s.
"""
import sys

from teccl.examples.hetero_case1_w1_gen import LAYER_BYTES, write_inputs

UNIT = LAYER_BYTES // (16 * 40 + 8 * 93) // 4 * 4
SCENARIOS = {
    "a": dict(case="2", gpus=("0-15", "16-23"), nics=4, epochs=(11, 10), flat_hours=0.05,
              generator="teccl/examples/hetero_case2_w1_gen.py",
              old=40 * UNIT, new=93 * UNIT, shard=(80, 186, 4), fine=4 * UNIT, mult=4, flat=93 * UNIT // 2,
              hosts="2 x DGX H100 + 2 x GB200 4-GPU VM", hbm="80 : 186 GB", nic=50e9),
}
NETS = {"n1": ("N1 (one shared switch)", [28]),
        "n2": ("N2 (one leaf per generation + spine, non-blocking)", [28, 29, 30]),
        "n2t": ("N2t (one leaf per generation + spine, 2:1 taper)", [28, 29, 30])}


def main(outdir="teccl/examples/sample_inputs"):
    write_inputs(SCENARIOS, NETS, outdir)


if __name__ == "__main__":
    main(*sys.argv[1:])
