"""Fetches a part of a public MoE routing trace and writes it in the layout `demand_gen moe-fit` reads
(teccl/demand_gen/moe_fit.read_trace). Only the bytes needed are downloaded.

    # pretraining: 1 M tokens of FLAME-MoE per layer, as sequences of 2,048 (needs pyarrow >= 15)
    python -m teccl.examples.moe_trace_import flame --model 1.7b --iteration 11029 --layers 2 10 18 -o flame.npz
    # coding agents: 4,096 consecutive tokens from the middle of each of 64 trajectories, Qwen3-30B
    python -m teccl.examples.moe_trace_import agent --requests 64 --tokens 4096 -o agent.npz

Sources: CMU-FLAME/FLAME-MoE-Traces (Apache-2.0) and hanspeterlyngsoeraaschoujensen/
qwen3-30b-a3b-swe-rebench-topk-router-traces (CC-BY-4.0), on Hugging Face. Each file's `source` says so.
"""
import argparse
import io
import json
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HUB = "https://huggingface.co"
FLAME = "CMU-FLAME/FLAME-MoE-Traces"
AGENT = "hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces"
FLAME_SEQUENCE = 2048
AGENT_LAYERS, AGENT_K, AGENT_EXPERTS = 48, 8, 128
AGENT_IDS = "data/7"                    # the storage of `topk_indices` in every file


class Remote(io.RawIOBase):
    """A file on the hub, read by byte ranges."""

    def __init__(self, dataset, path):
        self.url, self.at = f"{HUB}/datasets/{dataset}/resolve/main/{path}", 0
        self.size = int(self._get(0, 0)[1])

    def _get(self, first, last, tries=3):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        for left in reversed(range(tries)):
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    return r.read(), r.headers["Content-Range"].split("/")[1]
            except OSError:
                if not left:
                    raise

    def bytes(self, first, count):
        data = self._get(first, first + count - 1)[0]
        if len(data) != count:
            raise OSError(f"{self.url}: {len(data)} of {count} bytes at {first}")
        return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n is None or n < 0 else min(n, self.size - self.at)
        data = self.bytes(self.at, n) if n > 0 else b""
        self.at += len(data)
        return data


def flame_layer(model, iteration, layer, group):
    """[tokens, 6] expert ids: one row group (1,048,576 tokens) of one layer file."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(Remote(FLAME, f"flame-moe-{model}/actives/iter_{iteration}/layer_{layer:02d}.parquet"))
    ids = f.read_row_group(group, columns=["indices"]).column("indices").combine_chunks().flatten()
    return np.asarray(ids).reshape(-1, 6)


def flame(a):
    with ThreadPoolExecutor(4) as pool:
        ids = np.stack(list(pool.map(lambda l: flame_layer(a.model, a.iteration, l, a.row_group), a.layers)),
                       axis=1)
    sequences = ids[:len(ids) // FLAME_SEQUENCE * FLAME_SEQUENCE].reshape(-1, FLAME_SEQUENCE, len(a.layers), 6)
    return list(sequences), dict(model=f"FLAME-MoE-{a.model} iteration {a.iteration}", num_experts=64,
                                 top_k=6, moe_layers=a.layers, source=f"{HUB}/datasets/{FLAME}, Apache-2.0")


def agent_ids(path, tokens):
    """[tokens, 48, 8] expert ids from the middle of one trajectory. The file is a zip without compression
    (torch.save), so a span of tokens is a span of bytes."""
    f = Remote(AGENT, path)
    start = max(0, f.size - 65536)
    tail, i = f.bytes(start, f.size - start), 0
    while (i := tail.find(b"PK\x01\x02", i)) >= 0:              # the zip's directory, one entry per member
        packed, size, name = struct.unpack("<IIH", tail[i + 20:i + 30])
        if tail[i + 46:i + 46 + name].decode().endswith("/" + AGENT_IDS):
            break
        i += 46
    row = AGENT_LAYERS * AGENT_K * 2
    if i < 0 or packed != size or size % row:
        raise ValueError(f"{path} is not laid out as expected")
    length = size // row
    if length < tokens:
        return None
    header = struct.unpack("<I", tail[i + 42:i + 46])[0]
    data = header + 30 + sum(struct.unpack("<HH", f.bytes(header + 26, 4)))
    ids = f.bytes(data + (length - tokens) // 2 * row, tokens * row)
    return np.frombuffer(ids, "<i2").reshape(tokens, AGENT_LAYERS, AGENT_K)


def agent(a):
    with urllib.request.urlopen(f"{HUB}/api/datasets/{AGENT}/tree/main/outputs/full_length/train?limit=1000",
                                timeout=60) as r:
        paths = sorted(f["path"] for f in json.load(r))
    order = np.random.default_rng(a.seed).permutation(len(paths))
    found = []
    with ThreadPoolExecutor(8) as pool:
        while len(found) < a.requests and len(order):
            batch, order = np.split(order, [min(a.requests - len(found), len(order))])
            found += [x for x in pool.map(lambda i: agent_ids(paths[i], a.tokens), batch) if x is not None]
    if len(found) < a.requests:
        raise SystemExit(f"only {len(found)} trajectories have {a.tokens} tokens")
    return found, dict(model="SWE-rebench-openhands-Qwen3-30B-A3B", num_experts=AGENT_EXPERTS, top_k=AGENT_K,
                       moe_layers=list(range(AGENT_LAYERS)), source=f"{HUB}/datasets/{AGENT}, CC-BY-4.0")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="trace", required=True)
    q = sub.add_parser("flame")
    q.add_argument("--model", choices=("290m", "721m", "1.7b"), required=True)
    q.add_argument("--iteration", type=int, required=True)
    q.add_argument("--layers", type=int, nargs="+", required=True)
    q.add_argument("--row-group", type=int, default=0, help="which 1,048,576 tokens, 0 to 49")
    q.add_argument("-o", "--out", required=True)
    q = sub.add_parser("agent")
    q.add_argument("--requests", type=int, required=True)
    q.add_argument("--tokens", type=int, required=True, help="per request")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    if not a.out.endswith(".npz"):
        raise SystemExit("--out must end in .npz")
    requests, meta = flame(a) if a.trace == "flame" else agent(a)
    np.savez_compressed(a.out, **{f"ids_{i}_prefill": r.astype(np.uint16) for i, r in enumerate(requests)})
    with open(a.out[:-len("npz")] + "json", "w") as f:
        json.dump({**meta, "requests": [{"req": i, "prompt_tokens": len(r)} for i, r in enumerate(requests)]}, f)
    print(f"wrote {a.out}: {len(requests)} requests, {sum(map(len, requests))} tokens, "
          f"{len(meta['moe_layers'])} layers")


if __name__ == "__main__":
    main()
