"""The command line of every generator; see `python -m teccl.demand_gen -h` and the package docstring.

    # MoE dispatch: 16 attention GPUs send tokens to 64 experts on 16 other GPUs, Zipf 1.2
    python -m teccl.demand_gen moe --attention 16-31 --experts 0-15 --experts-per-gpu 4 \\
        --tokens 4096 --token-bytes 16384 --top-k 8 --zipf 1.2 --hot spread -o moe.json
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

from teccl.demand_gen import applications, basic, patterns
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
    q = add("moe", "expected MoE dispatch or combine traffic", gpus=False)
    q.add_argument("--attention", type=_gpus, required=True, help="GPUs holding the tokens")
    q.add_argument("--experts", type=_gpus, required=True, help="GPUs holding the experts")
    q.add_argument("--experts-per-gpu", type=int, required=True)
    q.add_argument("--tokens", type=int, nargs="+", required=True,
                   help="per attention GPU: one number, or one each")
    q.add_argument("--token-bytes", type=int, required=True)
    q.add_argument("--top-k", type=int, required=True)
    q.add_argument("--zipf", type=float, help="popularity r^-ZIPF of the r-th expert (default 0)")
    q.add_argument("--hot", choices=("spread", "packed"), help="where the hot experts sit")
    q.add_argument("--load", help="instead of --zipf: a file with every expert's share of the load")
    q.add_argument("--phase", choices=("dispatch", "combine"), default="dispatch")
    q = add("fsdp", "a layer sharded in proportion to a weight per GPU", gpus=False)
    q.add_argument("--layer-bytes", type=int, required=True)
    q.add_argument("--shard", type=_shard, action="append", required=True, metavar="GPUS:WEIGHT")
    q.add_argument("--align", type=int, default=1)
    q.add_argument("--op", choices=OPS, default=COPY,
                   help="copy = AllGatherV of the parameters, reduce = ReduceScatterV of the gradients")
    q = sub.add_parser("upgrade-schedule", help="convert saved schedules that predate demand files")
    q.add_argument("files", nargs="+")
    return p


def generate(argv):
    """(DemandRequest, output path) of one generator command line."""
    a = _parser().parse_args(argv)
    if a.generator == "upgrade-schedule":
        done = [f for f in a.files if upgrade_schedule(f)]
        print(f"converted {len(done)} of {len(a.files)} schedule(s)")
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
    elif a.generator == "moe":
        load = None
        if a.load:
            with open(a.load) as f:
                load = [float(x) for x in f.read().split()]
        req = applications.moe(a.attention, a.experts, a.experts_per_gpu,
                               a.tokens[0] if len(a.tokens) == 1 else a.tokens, a.token_bytes,
                               a.top_k, a.zipf, load, a.hot, a.phase, **named)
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
    write_demand(out, req, generated_by=f"python -m teccl.demand_gen {shlex.join(argv)}")
    print(f"wrote {out}: {req.name}, {len(req.transfers)} transfers among {len(req.ranks)} GPUs, "
          f"{sum(t.bytes for t in req.transfers) / 1e9:.4g} GB")


if __name__ == "__main__":
    main()
