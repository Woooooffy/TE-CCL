"""Demands from sizes that are already known.

`from_matrix` is the AllToAllV shape (every pair its own data), `from_counts` the AllGatherV one
(one block per GPU, wanted by, or for a reduction contributed to by, all of them). Zero entries are
simply no transfer.
"""
from typing import Optional, Sequence

import numpy as np

from teccl.solvers.demand import DemandRequest, Transfer
from teccl.solvers.demand_layout import COPY, REDUCE


def whole_bytes(values, what: str) -> np.ndarray:
    """Finite, non-negative sizes rounded half up to whole bytes."""
    v = np.asarray(values, dtype=np.float64)
    if (v < 0).any() or not np.isfinite(v).all():
        raise ValueError(f"{what} entries must be finite and non-negative")
    return np.floor(v + 0.5).astype(np.int64)


def from_matrix(matrix, gpus: Sequence[int], name: str = "alltoallv",
                receivers: Optional[Sequence[int]] = None) -> DemandRequest:
    """matrix[i][j] bytes from gpus[i] to receivers[j] (default: the same GPUs). An entry from a GPU
    to itself is its local copy."""
    receivers = gpus if receivers is None else receivers
    M = whole_bytes(matrix, "matrix")
    if M.shape != (len(gpus), len(receivers)):
        raise ValueError(f"the matrix must be {len(gpus)} x {len(receivers)}, one row per sender and "
                         f"one column per receiver, got shape {M.shape}")
    return DemandRequest(name, COPY, tuple(
        Transfer(s, (t,), int(M[i][j]))
        for i, s in enumerate(gpus) for j, t in enumerate(receivers) if M[i][j]))


def from_counts(counts, gpus: Sequence[int], op: str = COPY,
                name: Optional[str] = None) -> DemandRequest:
    """counts[i] bytes of gpus[i]: its contribution to an AllGatherV, or (`op` reduce) the shard of
    a ReduceScatterV it ends with."""
    c = whole_bytes(counts, "counts")
    if c.shape != (len(gpus),):
        raise ValueError(f"counts must hold {len(gpus)} numbers, one per GPU, got shape {c.shape}")
    everyone = tuple(sorted(gpus))
    return DemandRequest(name or ("reduce_scatterv" if op == REDUCE else "allgatherv"), op,
                         tuple(Transfer(g, everyone, int(b)) for g, b in zip(gpus, c) if b))


def _integers(path: str) -> list:
    with open(path) as f:
        rows = [line.split() for line in f if line.strip()]
    try:
        return [[int(x) for x in row] for row in rows]
    except ValueError as e:
        raise ValueError(f"{path}: entries must be integer byte counts ({e})") from None


def read_matrix_file(path: str) -> np.ndarray:
    """nccl-tests' NCCL_TESTS_ALLTOALLV_MATRIX_FILE: whitespace-separated, row i = sender i."""
    rows = _integers(path)
    if any(len(r) != len(rows) for r in rows):
        raise ValueError(f"{path}: rows have different lengths; the matrix must be square")
    return np.asarray(rows, dtype=np.int64)


def read_counts_file(path: str) -> np.ndarray:
    """Whitespace-separated byte counts, entry i = the i-th GPU's (MPI_Allgatherv's recvcounts)."""
    return np.asarray([x for row in _integers(path) for x in row], dtype=np.int64)
