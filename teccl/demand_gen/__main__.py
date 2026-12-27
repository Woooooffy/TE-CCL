"""The command line of every generator; see `python -m teccl.demand_gen -h` and the package docstring.

    # one sampled MoE batch: four groups of 64 GPUs, 256 experts in each
    python -m teccl.demand_gen moe-sample --groups 0-63 64-127 128-191 192-255 --tokens-per-gpu 4096 \\
        --experts-per-group 256 --k 8 --popularity 0.4 --token-bytes 7168 --seed 0 -o moe.json
    # the same from a recorded trace: 64 GPUs' expert preferences, then one batch of them
    python -m teccl.demand_gen moe-fit --trace qwen3moe_v1.npz --layer 24 --gpus 64 \\
        --tokens-per-gpu 4096 --assign mixed --seed 0 --source URL -o prefs.json
    python -m teccl.demand_gen moe-sample --groups 0-63 --preferences prefs.json --token-bytes 2048 \\
        --seed 0 -o moe.json
    # FSDP: a 1.71 GB layer sharded 80 : 180
    python -m teccl.demand_gen fsdp --layer-bytes 1710000000 --shard 0-15:80 --shard 16-31:180 \\
        --align 4096 -o fsdp.json
    # 12 random GPUs of 32, sizes from 1 KB to 1 GB
    python -m teccl.demand_gen random alltoallv --gpus 0-31 --participants 12 \\
        --min-bytes 1000 --max-bytes 1000000000 --log --seed 7 -o random.json

GPU lists are node ids and "lo-hi" runs, separated by commas.
"""
import argparse
import shlex
import sys

from teccl.demand_gen import applications, basic, moe_fit, patterns
from teccl.demand_gen.moe_sample import PHASES, busiest, moe_sample
from teccl.demand_gen.upgrade import upgrade_schedule
from teccl.node_ids import expand_index_list
from teccl.solvers.demand import write_demand
from teccl.solvers.demand_layout import COPY, OPS


def _gpus(text: str) -> list:
    try:
        ids = expand_index_list(text.split(","), "GPU list")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    if len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError(f"GPU list {text!r} repeats a GPU")
    return sorted(ids)


def _group(text: str) -> tuple:
    tokens, sep, experts = text.partition(":")
    return _gpus(tokens), _gpus(experts if sep else tokens)


def _shard(text: str) -> tuple:
    gpus, sep, weight = text.rpartition(":")
    if not sep or not weight.isdigit():
        raise argparse.ArgumentTypeError(f"a shard group is GPUS:WEIGHT, got {text!r}")
    return _gpus(gpus), int(weight)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m teccl.demand_gen", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="generator", required=True)

    def add(name, help, gpus=True):
        q = sub.add_parser(name, help=help)
        q.add_argument("-o", "--out", required=True, help="the demand file to write")
        q.add_argument("--name", help="the collective's name (default: alltoallv, allgatherv or "
                                      "reduce_scatterv, by its shape)")
        if gpus:
            q.add_argument("--gpus", type=_gpus, required=True, help="the GPUs, in rank order")
        return q

    q = add("matrix", "a byte matrix file in nccl-tests' format")
    q.add_argument("file")
    q.add_argument("--scale", type=float, default=1.0, help="multiply every entry")
    q = add("counts", "a file of one byte count per GPU")
    q.add_argument("file")
    q.add_argument("--scale", type=float, default=1.0, help="multiply every entry")
    q.add_argument("--op", choices=OPS, default=COPY)
    q = add("nccl-spread", "nccl-tests' generated alltoallv pattern")
    q.add_argument("--size-bytes", type=int, required=True, help="bytes each GPU sends")
    q.add_argument("--elt-size", type=int, default=4)
    q.add_argument("--spread", type=float, default=1.0)
    q = add("rccl-rotated", "rccl-tests' alltoallv pattern")
    q.add_argument("--count", type=int, required=True, help="elements per GPU pair, on average")
    q.add_argument("--elt-size", type=int, default=4)
    q = add("random", "random sizes, pairs and participants")
    q.add_argument("shape", choices=patterns.RANDOM_SHAPES)
    q.add_argument("--participants", type=int, help="pick this many of --gpus (default: all)")
    q.add_argument("--min-bytes", type=int, required=True)
    q.add_argument("--max-bytes", type=int, required=True)
    q.add_argument("--align", type=int, default=4, help="sizes are multiples of this")
    q.add_argument("--log", action="store_true", help="uniform in log(size), not in size")
    q.add_argument("--density", type=float, default=1.0, help="share of the pairs that send")
    q.add_argument("--seed", type=int, required=True)
    q = add("moe-sample", "one sampled batch of MoE dispatch or combine traffic", gpus=False)
    q.add_argument("--groups", type=_group, nargs="+", required=True, metavar="GPUS[:GPUS]",
                   help="each group's GPUs; or the GPUs holding tokens : the GPUs holding experts")
    q.add_argument("--preferences", metavar="FILE", help="a file of moe-fit, one row per token GPU in "
                   "the order of --groups; it replaces the next four options, all needed without it")
    q.add_argument("--tokens-per-gpu", type=int, nargs="+",
                   help="one number, or one per token GPU in the order of --groups")
    q.add_argument("--experts-per-group", type=int, help="the layer's experts")
    q.add_argument("--k", type=int, help="experts each token picks")
    q.add_argument("--popularity", type=float, nargs="+",
                   help="one number: Zipf exponent, 0 = even; or one weight per expert")
    q.add_argument("--token-bytes", type=int, required=True)
    q.add_argument("--phase", choices=PHASES, default="dispatch")
    q.add_argument("--seed", type=int, required=True)
    q = sub.add_parser("moe-fit", help="each GPU's expert preferences from a recorded routing trace, "
                       "as a file for moe-sample --preferences")
    q.add_argument("-o", "--out", required=True, help="the preference file to write")
    q.add_argument("--trace", required=True, help="an .npz with its .json beside it (moe_fit.read_trace)")
    q.add_argument("--layer", type=int, required=True, help="the MoE layer, in the model's numbering")
    q.add_argument("--gpus", type=int, required=True, help="how many GPUs of a group hold tokens")
    q.add_argument("--copies", type=int, default=1, help="how many groups (default 1)")
    q.add_argument("--tokens-per-gpu", type=int, nargs="+", required=True,
                   help="one number, or one per token GPU of a group")
    q.add_argument("--assign", choices=moe_fit.ASSIGNMENTS, default="mixed", help="mixed: whole requests "
                   "in random order; domain: one domain per GPU; long: one long request per GPU")
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--source", required=True, help="where the trace is from, and its licence")
    q = add("fsdp", "a layer sharded in proportion to a weight per GPU", gpus=False)
    q.add_argument("--layer-bytes", type=int, required=True)
    q.add_argument("--shard", type=_shard, action="append", required=True, metavar="GPUS:WEIGHT")
    q.add_argument("--align", type=int, default=1)
    q.add_argument("--op", choices=OPS, default=COPY,
                   help="copy = AllGatherV of the parameters, reduce = ReduceScatterV of the gradients")
    q = sub.add_parser("upgrade-schedule", help="convert saved schedules that predate demand files")
    q.add_argument("files", nargs="+")
    return p


def _command(argv) -> str:
    return f"python -m teccl.demand_gen {shlex.join(argv)}"


def _moe_sample(a, named):
    """moe_sample from its own four options, or from a preference file in their place."""
    four = {f"--{n.replace('_', '-')}": getattr(a, n)
            for n in ("tokens_per_gpu", "experts_per_group", "k", "popularity")}
    if a.preferences:
        given = [n for n, v in four.items() if v is not None]
        if given:
            raise ValueError(f"--preferences already says {', '.join(given)}")
        p = moe_fit.read_preferences(a.preferences)
        holding = sum(len(token_gpus) for token_gpus, _ in a.groups)
        if len(p.tokens) != holding:
            raise ValueError(f"{a.preferences} is for {len(p.tokens)} GPUs, but the groups have {holding} "
                             f"GPUs holding tokens")
        tokens, experts, k, popularity = p.tokens, p.experts, p.k, moe_fit.weights(p)
    else:
        missing = [n for n, v in four.items() if v is None]
        if missing:
            raise ValueError(f"moe-sample needs {', '.join(missing)}, or --preferences")
        one = lambda values: values[0] if len(values) == 1 else values
        tokens, experts, k, popularity = one(a.tokens_per_gpu), a.experts_per_group, a.k, one(a.popularity)
    return moe_sample(a.groups, tokens, experts, k, popularity, a.token_bytes, a.seed, a.phase, **named)


def generate(argv):
    """(DemandRequest, output path) of one generator command line; (None, None) for a command that
    writes something else."""
    a = _parser().parse_args(argv)
    if a.generator == "upgrade-schedule":
        done = [f for f in a.files if upgrade_schedule(f)]
        print(f"converted {len(done)} of {len(a.files)} schedule(s)")
        return None, None
    if a.generator == "moe-fit":
        one = a.tokens_per_gpu[0] if len(a.tokens_per_gpu) == 1 else a.tokens_per_gpu
        p = moe_fit.fit(moe_fit.read_trace(a.trace, a.layer), a.gpus, one, a.assign, a.seed, a.copies)
        moe_fit.write_preferences(a.out, p, a.source, _command(argv))
        print(f"wrote {a.out}: {len(p.tokens)} GPUs, {p.experts} experts, k = {p.k}")
        return None, None
    named = {"name": a.name} if a.name else {}
    if a.generator == "matrix":
        req = basic.from_matrix(basic.read_matrix_file(a.file) * a.scale, a.gpus, **named)
    elif a.generator == "counts":
        req = basic.from_counts(basic.read_counts_file(a.file) * a.scale, a.gpus, a.op, **named)
    elif a.generator == "nccl-spread":
        req = basic.from_matrix(patterns.nccl_spread(len(a.gpus), a.size_bytes, a.elt_size, a.spread),
                                a.gpus, **named)
    elif a.generator == "rccl-rotated":
        req = basic.from_matrix(patterns.rccl_rotated(len(a.gpus), a.count, a.elt_size), a.gpus,
                                **named)
    elif a.generator == "random":
        req = patterns.random_demand(a.shape, a.gpus, a.min_bytes, a.max_bytes, a.seed,
                                     a.participants, a.density, a.align, a.log, **named)
    elif a.generator == "moe-sample":
        req = _moe_sample(a, named)
        print("busiest sender %.3f x the mean, busiest receiver %.3f x" % busiest(req))
    else:
        req = applications.fsdp(a.layer_bytes, a.shard, a.align, a.op, **named)
    return req, a.out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        req, out = generate(argv)
    except (ValueError, OSError) as e:
        sys.exit(f"demand_gen: {e}")
    if req is None:
        return
    write_demand(out, req, generated_by=_command(argv))
    print(f"wrote {out}: {req.name}, {len(req.transfers)} transfers among {len(req.ranks)} GPUs, "
          f"{sum(t.bytes for t in req.transfers) / 1e9:.4g} GB")


if __name__ == "__main__":
    main()
