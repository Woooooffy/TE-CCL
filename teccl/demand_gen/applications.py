"""Application traffic: FSDP shards. MoE is in moe_sample.py."""
import math
from typing import Dict, Optional, Sequence, Tuple

from teccl.demand_gen.basic import from_counts
from teccl.solvers.demand import DemandRequest
from teccl.solvers.demand_layout import COPY

def fsdp(layer_bytes: int, groups: Sequence[Tuple[Sequence[int], int]], align: int = 1,
         op: str = COPY, name: Optional[str] = None) -> DemandRequest:
    """One layer's parameters sharded in proportion to a weight per GPU (its HBM, say): the AllGatherV
    that collects them before the forward pass or, with `op` reduce, the ReduceScatterV that sums
    their gradients into the shards. `groups` is (GPUs, weight) pairs.

    A shard is its weight times one unit, layer_bytes / (sum of the weights) rounded down to a
    multiple of `align`, so that shards have a common divisor worth cutting chunks at; the layer
    comes out that much short of layer_bytes."""
    weights: Dict[int, int] = {}
    for gpus, w in groups:
        for g in gpus:
            if g in weights:
                raise ValueError(f"GPU {g} is in two groups")
            weights[g] = w
    if not weights or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0
                          for w in weights.values()):
        raise ValueError("every group needs GPUs and a positive integer weight")
    common = math.gcd(*weights.values())
    total = sum(weights.values()) // common
    unit = layer_bytes // total // align * align
    if unit <= 0:
        raise ValueError(f"{layer_bytes} bytes over a total weight of {total} is less than one "
                         f"{align}-byte unit")
    gpus = sorted(weights)
    return from_counts([weights[g] // common * unit for g in gpus], gpus, op, name)
