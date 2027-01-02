"""Hooks a caller sets around a long prefill's routed experts (one element: mutable, read at call time)."""

# FREETOKEN_PREFILL_AR_OVERLAP: called as BLOCK_DONE[0](start, end, out) once the routed output of tokens [start, end)
# is queued, when the experts run a chunk in token blocks (NVFP4 / EXL3 prefill), so the caller can finish and
# all-reduce those rows while the next block computes
BLOCK_DONE: list = [None]

# FREETOKEN_MISTRAL_AR_OVERLAP: called once, as BETWEEN[0](), in the middle of the first projection of a chunk's routed experts
# (moe/fused_mistral_fp4.py); the caller sets it before each layer's experts
BETWEEN: list = [None]

# FREETOKEN_DMA_ALLREDUCE=out: called once a prefill chunk's first expert copies are queued (the all-reduces then take the
# copy engine they did not get)
EXPERTS_QUEUED: list = [None]

# the same: a kernel/ordered_copy.py CopyBatches for a chunk's expert copies, on the engine the all-reduces do not use
EXPERT_BATCHES: list = [None]

# the same: its ManyCopies, for the scattered experts of a slot-cache prompt (FREETOKEN_PREFILL_ENGINE_ROWS)
EXPERT_MANY: list = [None]

# FREETOKEN_DMA_ALLREDUCE=out: true while the caller queues an all-reduce it computes beside (models/mistral5_nano/ops.py)
SIDE_AR: list = [False]

# set when a prefill started an all-reduce on RCCL's stream that the compute stream then waited for on the GPU
# (FREETOKEN_PREFILL_AR_OVERLAP, FREETOKEN_GDN_AR_OVERLAP): the engine synchronizes the device before the next decode
# step, because the decode graphs replayed after such a cross-stream wait ran a third slower at four requests until the
# host synchronized (journey.md section 33)
ASYNC_AR: list = [False]

# FREETOKEN_PREFILL_LATE_AR (default 1): a list while a block's caller reads its output by rows (FREETOKEN_HC_BLOCK); the
# block leaves its closing all-reduces in it as [first row, end, handle] and the caller waits for each row before reading it
LATE_AR: list = [None]


# FREETOKEN_HC_SHARE (models/qwen4_exp/share.py): a RowShare while each rank keeps the residual streams of half the rows
SHARE: list = [None]

# under it, the rows of a block's input on their way from the other rank, [first row, end, handle]: set for a block that
# reads them through ``read_rows`` or ``arrived``
ARRIVING: list = [None]


def reduce_rows(comm, y, start: int, end: int) -> list:
    """Start the closing all-reduce of rows [start, end) of a block's output ``y``: works for ``finish``. Under SHARE each
    row's sum goes to the rank that keeps it."""
    if SHARE[0] is not None and LATE_AR[0] is not None:
        return SHARE[0].reduce(y, start, end)
    return [[start, end, comm.all_reduce_async(y[start:end])]]


def arrived() -> None:
    """Wait for the whole input of the block."""
    works, ARRIVING[0] = ARRIVING[0], None
    if works:
        settle(works)


def read_rows(op, x):
    """``op.forward(x)`` for the projection that reads a block's input first: by rows as they arrive."""
    import torch
    from freetoken.layers.quantization.int8_weight_only import dense_weight

    works = ARRIVING[0]
    weight = dense_weight(op) if works and len(works) > 1 else None
    if weight is None:
        arrived()
        return op.forward(x)
    ARRIVING[0] = None
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    for first, last, work in works:
        settle([[first, last, work]])
        torch.mm(x[first:last], weight.t(), out=out[first:last])
    return out


def finish(works: list) -> None:
    """A block's closing all-reduces, [first row, end, handle or None] in row order: waited for, or left to the caller."""
    if LATE_AR[0] is not None:
        LATE_AR[0].extend(works)
    else:
        settle(works)


def settle(works: list, end: int | None = None) -> None:
    """Make the current stream wait for the rows before ``end`` (None: all of them); works that are done leave the list."""
    while works and (end is None or works[0][0] < end):
        first, last, work = works[0]
        rows = last - first if end is None else min(end, last) - first
        if work is not None:
            ASYNC_AR[0] = True
            if rows < last - first and hasattr(work, "wait_part"):
                work.wait_part(rows, last - first)
                return
            work.wait()
        works.pop(0)


def project(op, x):
    """``op.forward(x)`` for a row-parallel projection that closes a block: its all-reduce left to the caller under LATE_AR."""
    if LATE_AR[0] is None or op._tp_size == 1 or getattr(op, "defer_all_reduce", False):
        return op.forward(x)
    y = op.quant_method.apply(op, x)
    finish(reduce_rows(op._comm, y, 0, y.shape[0]))
    return y
