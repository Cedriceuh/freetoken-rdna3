"""Disk-backed PLE table (--ple-backend disk): the C++ store hashes n-gram windows and batch-reads rows from the checkpoint's fp8 or bf16 shard tensors into pinned staging; the captured ``lookup`` is a fixed-shape H2D copy + dequant.

Hash windows are pure functions of ``req.input_ids`` + ``device_len`` (prefix hits, restores and COW forks need no bookkeeping); the decode input token lives device-side under overlap scheduling and is read back here.
"""

from __future__ import annotations

import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import safetensors
import torch

from freetoken import early_read
from freetoken.mm import MM_PAD_SHIFT_VALUE, restore_placeholder

from freetoken.core import Batch

# FREETOKEN_PLE_FILL_TIMING=N (bench runs): every N decode steps, log the host's mean wait for the step's token
# readback and the mean fill time after it (wait-sync: the captured graph waits on the fill's flag at the PLE layer;
# launch-gating: the GPU idles through both, the forward launches after the fill)
_FILL_TIMING = int(os.environ.get("FREETOKEN_PLE_FILL_TIMING", "0"))
_FILL_ACC: dict = {}


def _fill_tally(m: int, wait: float, fill: float) -> None:
    w, f, n = _FILL_ACC.get(m, (0.0, 0.0, 0))
    _FILL_ACC[m] = (w + wait, f + fill, n + 1)
    if sum(v[2] for v in _FILL_ACC.values()) >= _FILL_TIMING:
        from freetoken.utils import init_logger

        for rows, (w, f, n) in sorted(_FILL_ACC.items()):
            init_logger(__name__).info_rank0(f"[ple-fill] {rows} rows, {n} steps: readback wait {w / n * 1e3:.2f} ms, "
                                             f"fill {f / n * 1e3:.2f} ms")
        _FILL_ACC.clear()
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.spec_decode import rows_of
from freetoken.utils import init_logger

from .weight import (
    _PLE_SCALE_SUFFIX,
    _PLE_SHARD_RE,
    _PLE_ST_DTYPES,
    _ple_table_files,
    _safetensors_header,
)

_IO_URING_ENV = "FREETOKEN_PLE_IO_URING"
# FREETOKEN_PLE_PREFILL_PREFETCH (default 1): a prefill's PLE rows are read on a thread while the forward's layers
# before the PLE layer launch (its lookup waits for them), and while a prefill chunk of one request computes, the
# thread reads the rows of the chunk that request most likely prefills next (the same length, or the rest of its
# prompt) into the other eager slot, which the next chunk uses when its tokens are exactly those: they were read before
# each forward (~1.1 s for 16k tokens on the reference machine's NVMe, ~50 ms for a 600-token turn, the GPUs idle
# meanwhile). The same rows, so the same bits
_PREFILL_PREFETCH = os.environ.get("FREETOKEN_PLE_PREFILL_PREFETCH", "1") == "1"
# FREETOKEN_PLE_PREFILL_RANK0 (default 1): at TP>1 only rank 0 reads a prefill's PLE rows from disk and broadcasts
# their bytes to the other ranks at the lookup (every rank stages every head, so the bytes are the same): half the
# disk reads, and rank 0's no longer compete with another rank's for the same rows
_PREFILL_RANK0 = os.environ.get("FREETOKEN_PLE_PREFILL_RANK0", "1") == "1"
# FREETOKEN_PLE_ROW_CACHE_ROWS (default 1048576): a RAM cache of the rows read before, in the store the thread reads the
# prefills with: an agent session's n-grams recur across its turns (a session reading this repository's source files one
# turn each found ~40 % of a turn's rows read by an earlier turn; a 1M-row cache kept them all). 176 MiB with NVFP4's
# 160-byte rows (16 of them tags and stamps), 118 MiB with EXL3's. The bytes of the reads, so the same bits; 0 turns it
# off
_ROW_CACHE_ROWS = int(os.environ.get("FREETOKEN_PLE_ROW_CACHE_ROWS", str(1 << 20)))
# FREETOKEN_PLE_RAM (default 0): 1 = the whole table in RAM, read and locked on a thread once the model is loaded (one copy
# for all ranks), where that leaves FREETOKEN_PLE_RAM_KEEP_GIB to the rest of the machine; until then, and elsewhere, the
# rows come from the disk. The same bytes, so the same bits
_TABLE_RAM = os.environ.get("FREETOKEN_PLE_RAM", "0") == "1"
_TABLE_RAM_KEEP_GIB = float(os.environ.get("FREETOKEN_PLE_RAM_KEEP_GIB", "30"))
# FREETOKEN_PLE_DRAFT_READS (default 1): a decode step's PLE rows are read while the step before it drafts, on a thread
# into a small RAM cache of the decode store: the first token's rows once the verify step's kept tokens reach the host,
# each draft's once the MTP head has drawn it. The step's own fill then finds them there and reads from disk only what
# they missed (mostly the last draft's rows), instead of one disk round for every row after the drafts. The bytes of
# the reads, so the same bits
_DRAFT_READS = os.environ.get("FREETOKEN_PLE_DRAFT_READS", "1") == "1"
_DRAFT_CACHE_ROWS = 16384  # a few steps' rows (a step reads at most 256 positions x 16 heads, one request ~64)
_SYNC_ENV = "FREETOKEN_PLE_SYNC"  # auto | wait | gate
# FREETOKEN_PLE_FILL_THREAD (default 1 on HIP): under wait-sync a graph decode step's fill runs on a thread started
# before the launch, as upstream's HIP path does: a graph larger than the hardware queue blocks hipGraphLaunch until
# its first packets drain, and those wait for the fill (tests/models/qwen4_exp/test_ple_disk.py::test_wait_sync_large_graph)
_FILL_THREAD = os.environ.get("FREETOKEN_PLE_FILL_THREAD", "1" if torch.version.hip is not None else "0") == "1"

logger = init_logger(__name__)


def _sync_mode() -> str:
    """FREETOKEN_PLE_SYNC, with ``auto`` taking launch-gating on one GPU when the scheduler overlaps its decode steps
    (no MTP head): there the host waits on the readback for the whole previous step before it fills, and a step takes
    ~11 ms longer with wait-sync (NVFP4 on one 7900 XTX, 512-token greedy answers: 26.6 tok/s, 38.3 with launch-gating,
    the same tokens). On two cards, and one step at a time (MTP head), wait-sync stays 2-4 % faster."""
    mode = os.getenv(_SYNC_ENV, "auto")
    if mode != "auto":
        return mode
    from freetoken.distributed import try_get_tp_info
    from freetoken.env import ENV
    from freetoken.spec_decode import MTP_ENABLED

    tp = try_get_tp_info()  # None outside an engine (module tests): the probe decides
    overlapped = not ENV.DISABLE_OVERLAP_SCHEDULING and not MTP_ENABLED
    return "gate" if overlapped and tp is not None and tp.size == 1 else "auto"


def _free_ram() -> int:
    """Bytes another allocation can take: what the system calls available beyond FREETOKEN_PLE_RAM_KEEP_GIB, and the room
    under this container's memory limit (its file pages count as free)."""
    with open("/proc/meminfo") as f:
        info = {k: int(v.split()[0]) << 10 for k, v in (line.split(":") for line in f)}
    free = info["MemAvailable"] - int(_TABLE_RAM_KEEP_GIB * 2**30)
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        if limit != "max":
            with open("/sys/fs/cgroup/memory.current") as f:
                used = int(f.read())
            with open("/sys/fs/cgroup/memory.stat") as f:
                stat = {k: int(v) for k, v in (line.split() for line in f)}
            free = min(free, int(limit) - used + stat["inactive_file"] + stat["active_file"] - (4 << 30))
    except (OSError, KeyError):  # no cgroup v2 limit to read
        pass
    return free


def _context(ids: torch.Tensor, position: int, eos: int) -> list[int]:
    """The two token ids before ``position``; eos pads past the start."""
    return [int(ids[position - 2]) if position >= 2 else eos,
            int(ids[position - 1]) if position >= 1 else eos]


@dataclass(frozen=True)
class PleRowSource:
    """On-disk row layout: equal extents, row i of an extent at ``base + i * row_stride`` (a repacked flat file is one extent with its own stride)."""

    paths: list[str]
    extent_file: list[int]
    extent_base: list[int]
    rows_per_extent: int
    row_bytes: int
    row_stride: int
    scale: float
    # packed ggml rows (a GGUF table) of ``row_values`` values each; None for float rows of ``row_dtype``
    ggml_type: int | None = None
    row_values: int | None = None
    # EXL3 n-gram rings (exllamav3 exl3_ngram_trellis): K bits per element, row_dim elements per row, a bias per hash head;
    # exl3_bits == 0 is the fp8 table, one byte per element
    exl3_bits: int = 0
    row_dim: int = 0
    head_bias: torch.Tensor | None = None
    row_dtype: torch.dtype = torch.float8_e4m3fn

    @property
    def total_rows(self) -> int:
        return len(self.extent_base) * self.rows_per_extent


def source_from_safetensors(folder: str) -> PleRowSource:
    """Map the checkpoint's ``ngram_embedding.shard_<i>`` tensors in place: one extent per shard, no copy."""
    rows = cols = 0
    dtype: torch.dtype | None = None
    scale: torch.Tensor | None = None
    paths: list[str] = []
    path_idx: dict[str, int] = {}
    shards: dict[int, tuple[int, int]] = {}
    for path in _ple_table_files(folder):
        header, base = _safetensors_header(path)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if key.endswith(_PLE_SCALE_SUFFIX):
                with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                    scale = f.get_tensor(key).reshape(())
                continue
            match = _PLE_SHARD_RE.search(key)
            if match is None:
                continue
            shard_dtype = _PLE_ST_DTYPES.get(meta["dtype"])
            if shard_dtype is None or dtype not in (None, shard_dtype):
                raise ValueError(f"PLE shard {key} has dtype {meta['dtype']}, expected one of {sorted(_PLE_ST_DTYPES)} for every shard")
            dtype = shard_dtype
            if rows and tuple(meta["shape"]) != (rows, cols):
                raise ValueError(f"PLE shard {key} is {meta['shape']}, expected {[rows, cols]}")
            rows, cols = meta["shape"]
            if path not in path_idx:
                path_idx[path] = len(paths)
                paths.append(path)
            idx = int(match.group("shard"))
            if idx in shards:
                raise ValueError(f"duplicate PLE shard {idx} in {path}")
            shards[idx] = (path_idx[path], base + meta["data_offsets"][0])
    if sorted(shards) != list(range(len(shards))) or not shards:
        raise ValueError(f"PLE shard indices are not contiguous 0..N-1: {sorted(shards)[:8]}")
    if scale is None:
        if dtype is torch.float8_e4m3fn:
            raise ValueError("PLE table has no weight_scale")
        scale = torch.tensor(1.0)
    order = [shards[i] for i in range(len(shards))]
    row_bytes = cols * dtype.itemsize
    return PleRowSource(paths, [f for f, _ in order], [b for _, b in order], rows, row_bytes, row_bytes, float(scale),
                        row_values=cols, row_dtype=dtype)


_EXL3_NGRAM_FILE = "ngram_embedding.safetensors"
# split in shards (``shard_<i>.trellis``) or one ``trellis`` tensor, depending on the exllamav3 release that wrote it
_EXL3_SHARD_RE = re.compile(r"\.ple\.ple_embedding\.ngram_embedding(?:\.shard_(?P<shard>\d+))?\.trellis$")
_EXL3_HEAD_BIAS_SUFFIX = ".ple.ple_embedding.ngram_embedding.head_bias"


def source_from_exl3_ngram(path: str) -> PleRowSource:
    """exllamav3's ``ngram_embedding.safetensors``: ``shard_<i>.trellis`` (or a single ``trellis``) int16
    ``[rows, 1 + dim*K/16]`` rings mapped in place, plus the per-head bias the decode adds."""
    header, base = _safetensors_header(path)
    meta = header.get("__metadata__") or {}
    if meta.get("format") != "exl3_ngram_trellis" or meta.get("codebook", "mul1") != "mul1":
        raise ValueError(f"{path}: not an exllamav3 mul1 n-gram table (metadata {meta})")
    K, dim = int(meta["K"]), int(meta["row_dim"])
    rows = words = 0
    shards: dict[int, int] = {}
    head_bias = None
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if key.endswith(_EXL3_HEAD_BIAS_SUFFIX):
            with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                head_bias = f.get_tensor(key).to(torch.float16)
            continue
        match = _EXL3_SHARD_RE.search(key)
        if match is None:
            continue
        if info["dtype"] != "I16" or (rows and tuple(info["shape"]) != (rows, words)):
            raise ValueError(f"EXL3 n-gram shard {key} is {info['dtype']} {info['shape']}, expected I16 {[rows, words]}")
        rows, words = info["shape"]
        idx = int(match.group("shard") or 0)
        if idx in shards:
            raise ValueError(f"duplicate EXL3 n-gram shard {idx} in {path} ({key})")
        shards[idx] = base + info["data_offsets"][0]
    if not shards or sorted(shards) != list(range(len(shards))):
        raise ValueError(f"EXL3 n-gram shard indices are not contiguous 0..N-1: {sorted(shards)[:8]}")
    if head_bias is None or head_bias.shape[1] != dim or (words - 1) * 16 != dim * K:
        raise ValueError(f"EXL3 n-gram table: {words} words per row do not hold {dim} x {K} bits, or no head_bias")
    order = [shards[i] for i in range(len(shards))]
    return PleRowSource([path], [0] * len(order), order, rows, 2 * words, 2 * words, 1.0,
                        exl3_bits=K, row_dim=dim, head_bias=head_bias)




def source_from_gguf(model_path: str) -> PleRowSource:
    """The GGUF ``per_layer_token_embd`` table in place: one extent of packed ggml rows."""
    from freetoken.layers.quantization.ggml_types import row_bytes

    from .gguf import ple_table_info

    info = ple_table_info(model_path)
    values, rows = info.ne
    nbytes = row_bytes(info.ggml_type, values)
    return PleRowSource([info.path], [0], [info.offset], rows, nbytes, nbytes, 1.0, info.ggml_type, values)


def resolve_row_source(model_path: str) -> PleRowSource:
    """Pick the row source for a checkpoint; the seam where a repacked format would plug in."""
    from freetoken.models.gguf.reader import gguf_config_source

    if (gguf_src := gguf_config_source(model_path)) is not None:
        return source_from_gguf(gguf_src)
    from freetoken.utils import download_hf_weight

    folder = download_hf_weight(model_path)
    exl3 = os.path.join(folder, _EXL3_NGRAM_FILE)
    if os.path.exists(exl3):
        return source_from_exl3_ngram(exl3)
    return source_from_safetensors(folder)


class _DraftReads:
    """FREETOKEN_PLE_DRAFT_READS: the next decode step's PLE rows, read on one thread while the GPU drafts. Each job
    waits for its tokens' event, hashes one position a request (its two tokens before as context) and reads the rows
    into ``store``'s cache; the step's fill joins the jobs before it stages. The rows are only cached by id, so a
    position guessed wrong (a request that leaves the batch) costs a read, never a wrong row."""

    def __init__(self, store, token_bytes: int, max_positions: int, max_drafts: int = 8) -> None:
        import queue

        self._store = store
        self._token_bytes = token_bytes
        self._max = max_positions
        self._jobs: "queue.Queue" = queue.Queue()
        self._off = False  # set by a failed read: every later job is skipped
        self._tails: list[list[int]] | None = None  # per request: its last two tokens, the next position's context
        # set by kept() (a verify step), cleared by that step's last draft: a step's drafts reuse _tok and _events
        # only after its own kept(), never while an earlier step's jobs may still read them (a prefill's drafts)
        self._armed = False
        # numpy, not torch: an in-place write needs no inference mode
        self._win = np.zeros(3 * max_positions, dtype=np.int64)  # [prev2, prev1, token] per request
        self._scratch = alloc_pinned_tensor(max_positions * token_bytes, dtype=torch.uint8)  # rows land here too
        self._tok = alloc_pinned_tensor(max_drafts * max_positions, dtype=torch.int64)
        self._events = [torch.cuda.Event() for _ in range(max_drafts)]
        threading.Thread(target=self._run, name="ple-draft-read", daemon=True).start()

    def _run(self) -> None:
        with torch.inference_mode():  # as the engine thread (the mode is per thread)
            while True:
                job = self._jobs.get()
                try:
                    if not self._off:
                        job()
                except BaseException:  # only reads ahead: the fills go on reading their own rows; the thread must
                    # outlive any failure, or the next join would wait forever
                    self._off = True
                    logger.exception("PLE draft reads failed; turned off (FREETOKEN_PLE_DRAFT_READS)")
                finally:
                    self._jobs.task_done()

    @staticmethod
    def _wait(event: torch.cuda.Event, spin: bool) -> None:
        """Until ``event`` completed: HIP's synchronize spins a core for the whole wait, which is most of a step here;
        the reads off the critical path poll it with sleeps instead (~60 us late at worst, before the drafts end)."""
        if spin:
            event.synchronize()
            return
        while not event.query():
            time.sleep(5e-5)

    def _read(self, tokens: list[int]) -> None:
        """One position a request: request i's window is its tail and ``tokens[i]``; then one disk round."""
        tails, win = self._tails, self._win
        for i, tok in enumerate(tokens):
            win[3 * i] = tails[i][0]
            win[3 * i + 1] = tails[i][1]
            win[3 * i + 2] = tok
            tails[i] = [tails[i][1], tok]
            self._store.stage(win.ctypes.data + 3 * i * 8, 1, self._scratch.data_ptr() + i * self._token_bytes)
        self._store.flush(0)

    def kept(self, runs: Sequence[torch.Tensor], tokens_cpu: torch.Tensor, n_acc_cpu: torch.Tensor | None,
             event: torch.cuda.Event) -> None:
        """After a decode step whose fill staged ``runs`` (the requests' two context ids, then the step's tokens):
        read the first position of the next step, each request's last kept token, once ``event`` saw the kept tokens
        (``tokens_cpu [reqs, m]`` or ``[reqs]``, ``n_acc_cpu [reqs]`` kept rows, None: one) reach the host."""
        if len(runs) > self._max:
            return  # this step's drafts stay unarmed: nothing read ahead
        self._armed = True

        def job() -> None:
            self._wait(event, spin=False)
            toks = tokens_cpu.view(len(runs), -1).tolist()
            n_acc = [1] * len(runs) if n_acc_cpu is None else n_acc_cpu.tolist()
            self._tails, last = [], []
            for run, kept, n in zip(runs, toks, n_acc):
                # the sequence after this step: the run's context and first token, the kept tokens
                seq = run[:3].tolist() + kept[: n - 1]
                self._tails.append(seq[-2:])
                last.append(kept[n - 1])
            self._read(last)

        self._jobs.put(job)

    def draft(self, j: int, tok: torch.Tensor, real: int, last: bool = True) -> None:
        """Draft ``j`` of each request (``tok [>= real]`` on the GPU): read its rows once it reaches the host;
        ``last``: the step's last draft, whose read the next fill waits for (its wait spins)."""
        if not self._armed:
            return
        if last:
            self._armed = False
        if j >= len(self._events) or real > self._max:
            return
        dst = self._tok[j * self._max : j * self._max + real]
        dst.copy_(tok[:real], non_blocking=True)
        event = self._events[j]
        event.record()

        def job() -> None:
            if self._tails is None or len(self._tails) != real:
                return
            self._wait(event, spin=last)
            self._read(dst.tolist())

        self._jobs.put(job)

    def join(self) -> None:
        """Every queued read done: the store is the caller's again."""
        self._jobs.join()
        self._tails = None  # the next step's positions start from its own kept tokens
        self._armed = False


class DiskRowTable:
    """``PLETableBackend`` whose rows are read from disk per fill (--ple-backend disk)."""

    # every rank stages all hash heads from the host store (hashed from the full constants), so
    # NGramEmbedding neither rebases nor all-gathers at TP>1
    serves_all_heads = True
    # the host hashes each forward's tokens and stages their rows; lookup reads only the row ids' shape, so
    # NGramEmbedding skips hashing them on the GPU (~40 int64 kernels a decode step)
    reads_row_ids = False

    def __init__(
        self,
        source: PleRowSource,
        hash_constants: dict,
        *,
        max_graph_rows: int = 256,
        max_eager_tokens: int = 8192,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from freetoken.kernel.row_store import PleStore
        from freetoken.layers.quantization.ggml_types import float_dtype

        self.num_rows = source.total_rows
        self.head_dim = source.row_dim or source.row_values or source.row_bytes
        self._ggml_type = source.ggml_type
        self._row_bytes = source.row_bytes
        self._exl3_bits = source.exl3_bits
        # float rows (fp8, or F32 / F16 / BF16 in a GGUF) are only cast; quantized ggml rows go through ggml
        self._row_dtype = source.row_dtype if source.ggml_type is None else float_dtype(source.ggml_type)
        self.dtype = dtype
        self.heads = int(hash_constants["num_ngram_heads"])
        self.scale = source.scale
        self.eos_token_id = int(hash_constants["eos_token_id"])
        self.image_token_id = hash_constants.get("image_token_id")
        sizes = [int(x) for x in hash_constants["per_head_vocab_sizes"]]
        offsets = [int(x) for x in hash_constants["per_head_offsets"]]
        need = max(o + s for o, s in zip(offsets, sizes))
        if need > source.total_rows:
            raise ValueError(
                f"PLE row source holds {source.total_rows} rows but the hash addresses {need}; incomplete checkpoint?"
            )
        def store(cache_rows: int = 0) -> PleStore:
            return PleStore(
                paths=list(source.paths),
                extent_file=list(source.extent_file),
                extent_base=list(source.extent_base),
                rows_per_extent=source.rows_per_extent,
                row_bytes=source.row_bytes,
                row_stride=source.row_stride,
                multipliers=[int(x) for x in hash_constants["layer_multipliers"]],
                head_vocab_sizes=sizes,
                head_offsets=offsets,
                eos_token_id=self.eos_token_id,
                use_io_uring=os.getenv(_IO_URING_ENV, "1") != "0",
                cache_rows=cache_rows,
            )

        from freetoken.distributed import try_get_tp_info

        tp = try_get_tp_info()
        self._rank0_reads = (_PREFILL_RANK0 and tp is not None and tp.size > 1 and torch.distributed.is_available()
                             and torch.distributed.is_initialized())
        self._is_rank0 = tp is None or tp.rank == 0
        self._store = store(_DRAFT_CACHE_ROWS if _DRAFT_READS else 0)
        # FREETOKEN_PLE_PREFILL_PREFETCH: a store of its own (its own io_uring ring) for the next chunk's rows, on the
        # ranks that read prefill rows
        self._prefetch_store = (store(_ROW_CACHE_ROWS) if _PREFILL_PREFETCH and (self._is_rank0 or not self._rank0_reads)
                                else None)
        self._map, self._table = None, []  # the table in RAM, and its bytes in the files
        if _TABLE_RAM:
            from freetoken.kernel.row_store import TableMap

            extent = (source.rows_per_extent - 1) * source.row_stride + source.row_bytes
            self._table = [[os.path.abspath(source.paths[f]), b, b + extent] for f, b in zip(source.extent_file, source.extent_base)]

            self._map = TableMap(list(source.paths), list(source.extent_file), list(source.extent_base),
                                 source.rows_per_extent, source.row_bytes, source.row_stride)
            for s in (self._store, self._prefetch_store):
                if s is not None:
                    s.use_map(self._map)
        self._share = False  # this prefill's lookup broadcasts rank 0's rows (FREETOKEN_PLE_PREFILL_RANK0)
        self._next = None  # (slot, run, thread, state) of the read thread (slot / run None: no read ahead)
        self._pending_fill = None  # (ready event, state) of this prefill's rows being read on the thread
        self._device = torch.device("cuda", torch.cuda.current_device())
        self._token_bytes = self.heads * self._row_bytes
        self._head_bias = None if source.head_bias is None else source.head_bias.to(self._device)
        if self._head_bias is not None and self._head_bias.shape[0] != self.heads:
            raise ValueError(f"EXL3 n-gram table has {self._head_bias.shape[0]} head biases, the model hashes {self.heads} heads")
        # allocated up front: pinned alloc inside stream capture is illegal; one replay consumes it at a time
        self._graph_pinned = alloc_pinned_tensor(max_graph_rows * self._token_bytes, dtype=torch.uint8)
        self._graph_pinned.zero_()  # padded decode lanes read whatever sits here
        # outlives any one graph: a cache rebuild recaptures against the same pointer
        self._graph_dev = torch.empty(
            max_graph_rows * self._token_bytes, dtype=torch.uint8, device=self._device
        )
        # completes once the last graph launch that read ``_graph_pinned`` has run (recorded by the
        # dispatch context after the step's fill: a record inside the capture would not be observable)
        self._graph_consumed = torch.cuda.Event()
        eager_bytes = max_eager_tokens * self._token_bytes
        # the overlap scheduler fills batch k+1 while batch k's lookup copy may still be queued: the
        # eager staging alternates two pinned buffers, and each is rewritten only once the H2D copy
        # that last read it has run (``_eager_read[i]``, recorded right after that copy)
        self._eager_pinned = [alloc_pinned_tensor(eager_bytes, dtype=torch.uint8) for _ in range(2)]
        for buf in self._eager_pinned:
            buf.zero_()  # the warmup prefill stages nothing and reads whatever sits here
        self._eager_read = [torch.cuda.Event(), torch.cuda.Event()]
        self._eager_slot = 0
        self._eager_dev = torch.empty(eager_bytes, dtype=torch.uint8, device=self._device)
        # probe picks flag-sync (graph WAITs at the consume, host fills then signals) or launch-gating
        from freetoken.kernel.row_store import probe_wait_sync

        self._wait_sync = probe_wait_sync(_sync_mode(), self._device)
        # one flag for all graphs: the readback event orders a fill after the previous graph, so signals never overlap
        from freetoken.kernel.row_store import alloc_sync_flag

        self._flag = alloc_sync_flag() if self._wait_sync else None
        self._token_readback = alloc_pinned_tensor(max_graph_rows, dtype=torch.int32)
        self._readback_event = torch.cuda.Event()
        self._ahead = _DraftReads(self._store, self._token_bytes, max_graph_rows) if _DRAFT_READS else None
        self._last_fill: tuple[list, list[torch.Tensor]] | None = None  # (reqs, runs) of the last decode fill
        self._fill_worker = None
        if self._wait_sync and _FILL_THREAD:
            from concurrent.futures import ThreadPoolExecutor

            self._fill_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-fill")
        self._failed = False
        sync = "wait-sync" if self._wait_sync else "launch-gating"
        reads = ", prefill rows read by rank 0" if self._rank0_reads else ""
        pf = f"; prefill store: {self._prefetch_store.io_backend()}" if self._prefetch_store is not None else ""
        logger.info_rank0(f"PLE disk backend: {self._store.io_backend()}, {sync}{reads}{pf}")

    def load_in_ram(self, cpu_group=None) -> threading.Thread | None:
        """FREETOKEN_PLE_RAM, once the model is loaded: read the table into RAM on a thread, where it fits (rank 0
        decides for all: the pages the first rank reads would count against the next one's check)."""
        if self._map is None or self._map.ready:
            return None
        size, free = self._map.bytes, _free_ram()
        fits = torch.tensor([size <= free], dtype=torch.int32)
        if cpu_group is not None:
            torch.distributed.broadcast(fits, src=0, group=cpu_group)
        if self._is_rank0:
            early_read.then(self._table if fits.item() else [], int(_TABLE_RAM_KEEP_GIB * 2**30))
        if not fits.item():
            logger.info_rank0(f"PLE table stays on disk: {size / 2**30:.1f} GiB, {max(free, 0) / 2**30:.1f} GiB of RAM free "
                              f"beyond the {_TABLE_RAM_KEEP_GIB:.0f} GiB kept (FREETOKEN_PLE_RAM_KEEP_GIB)")
            return None

        def work() -> None:
            t0 = time.perf_counter()
            try:
                self._map.load()
            except RuntimeError as exc:
                logger.warning(f"PLE table stays on disk: {exc}")
                return
            logger.info_rank0(f"PLE table in RAM: {size / 2**30:.1f} GiB in {time.perf_counter() - t0:.1f} s")

        thread = threading.Thread(target=work, name="ple-load", daemon=True)
        thread.start()
        return thread

    # ---------------- host side (engine thread, before the forward launches) ----------------

    def fill(self, runs: Sequence[torch.Tensor], *, graph: bool) -> None:
        """Stage per-request token runs (two context ids, then the new tokens) in batch order."""
        if self._ahead is not None:
            self._ahead.join()  # the draft reads use this store; theirs are in its cache now
        if graph:
            self._graph_consumed.synchronize()
            pinned = self._graph_pinned
        else:
            if self._next is not None:  # the read thread may be writing the other slot: let it finish, drop its read
                _, _, thread, state = self._next
                self._next = None
                thread.join()
                if state["error"] is not None:
                    raise state["error"]
            self._eager_slot ^= 1
            self._eager_read[self._eager_slot].synchronize()
            pinned = self._eager_pinned[self._eager_slot]
        offset = 0
        for run in runs:
            self._store.stage(run.data_ptr(), run.numel() - 2, pinned.data_ptr() + offset * self._token_bytes)
            offset += run.numel() - 2
        self._store.flush(self._flag.data_ptr() if graph and self._wait_sync else 0)

    def _ple_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.image_token_id is None:
            return input_ids
        return restore_placeholder(input_ids, self.image_token_id)

    def _ple_context(self, ids: torch.Tensor, position: int) -> list[int]:
        if self.image_token_id is None:
            return _context(ids, position, self.eos_token_id)
        return [self.image_token_id if t >= MM_PAD_SHIFT_VALUE else t for t in _context(ids, position, self.eos_token_id)]

    def host_fill_batch(self, batch: Batch, use_graph: bool):
        """Stage this batch's rows; returns the post-dispatch fill callable under flag-sync (with the fill thread, the
        wait for the fill it started), else None."""
        if self._failed:
            raise RuntimeError("a PLE disk fill failed during a launch; recreate the engine before dispatching again")
        eos = self.eos_token_id
        # decode and verify: m tokens per request on the device (rows_of: spec_decode's spec_m, a verify step's
        # rows_per_req), the request's own token first: at device_len - 1 on a decode step (spec_decode's drafts follow
        # it), at device_len - rows_per_req on a verify step (widened by its drafts)
        m = rows_of(batch)
        verify = getattr(batch, "phase", None) == "verify"
        if batch.is_decode or verify:
            reqs = list(batch.reqs)
            first = m if verify else 1
            if use_graph and self._wait_sync:
                bs = batch.padded_size
                self._token_readback[: bs * m].copy_(batch.input_ids, non_blocking=True)
                self._readback_event.record(torch.cuda.current_stream(self._device))

                contexts = [self._ple_context(r.input_ids, r.device_len - first) for r in reqs]

                @torch.inference_mode()
                def _complete() -> None:
                    try:
                        t0 = time.perf_counter() if _FILL_TIMING else 0.0
                        self._readback_event.synchronize()
                        t1 = time.perf_counter() if _FILL_TIMING else 0.0
                        tokens = self._token_readback[: bs * m].to(torch.int64).tolist()
                        runs = [torch.tensor([*contexts[i], *tokens[i * m:(i + 1) * m]], dtype=torch.int64)
                                for i in range(len(reqs))]
                        self.fill(runs, graph=True)
                        self._last_fill = (reqs, runs)
                        if _FILL_TIMING:
                            _fill_tally(m, t1 - t0, time.perf_counter() - t1)
                    except BaseException:
                        from freetoken.kernel.row_store import signal

                        # unblock the stream before surfacing; the step's output is discarded
                        signal(self._flag)
                        raise

                if self._fill_worker is not None:
                    return self._fill_worker.submit(_complete).result
                return _complete
            # launch-gating: this D2H is the step's readback and orders the fill after sampling
            t0 = time.perf_counter() if _FILL_TIMING else 0.0
            tokens = batch.input_ids.to("cpu").to(torch.int64).tolist()
            t1 = time.perf_counter() if _FILL_TIMING else 0.0
            runs = [torch.tensor([*self._ple_context(r.input_ids, r.device_len - first), *tokens[i * m:(i + 1) * m]],
                                 dtype=torch.int64)
                    for i, r in enumerate(reqs)]
            self.fill(runs, graph=use_graph)
            self._last_fill = (reqs, runs)
            if _FILL_TIMING:
                _fill_tally(m, t1 - t0, time.perf_counter() - t1)
            return None
        runs = [
            torch.cat((
                torch.tensor(self._ple_context(req.input_ids, req.cached_len), dtype=torch.int64),
                self._ple_ids(req.input_ids[req.cached_len : req.device_len]).to(torch.int64),
            ))
            for req in batch.padded_reqs
        ]
        if self._rank0_reads:
            self._share = True
            if not self._is_rank0:
                return None  # the rows arrive from rank 0 at the lookup
        adopted = self._adopt_prefetch(runs)
        reqs = batch.padded_reqs
        prompt = getattr(reqs[0], "prompt_ids", None) if len(reqs) == 1 else None  # set on a chunk of a longer prompt
        ahead = None
        if self._prefetch_store is not None and prompt is not None and reqs[0].device_len < len(prompt):
            req = reqs[0]
            end = min(req.device_len + (req.device_len - req.cached_len), len(prompt))
            ahead = torch.cat((
                torch.tensor(self._ple_context(prompt, req.device_len), dtype=torch.int64),
                self._ple_ids(prompt[req.device_len : end]).to(torch.int64),
            ))
        if adopted and ahead is None:
            return None
        if self._prefetch_store is None:
            self.fill(runs, graph=False)
            return None
        self._read_on_thread(None if adopted else runs, ahead)
        return None

    def _read_on_thread(self, runs: Sequence[torch.Tensor] | None, ahead: torch.Tensor | None) -> None:
        """FREETOKEN_PLE_PREFILL_PREFETCH, on a thread with a store of its own (its calls release the GIL): this
        prefill's rows (``runs``, unless they were read ahead) into the next eager slot, which ``lookup`` waits for, so
        the forward's layers before the PLE layer launch meanwhile; then the rows of the chunk the request most likely
        prefills next (``ahead``) into the other slot, which the next fill adopts if its tokens are those."""
        store = self._prefetch_store
        cur = None
        if runs is not None:
            self._eager_slot ^= 1
            cur = self._eager_slot
            self._eager_read[cur].synchronize()  # the H2D copy that last read the slot
        nxt = self._eager_slot ^ 1
        state = {"error": None}
        ready = threading.Event()

        def work() -> None:
            try:
                if runs is not None:
                    offset = 0
                    for run in runs:
                        store.stage(run.data_ptr(), run.numel() - 2,
                                    self._eager_pinned[cur].data_ptr() + offset * self._token_bytes)
                        offset += run.numel() - 2
                    store.flush(0)
                ready.set()
                if ahead is not None:
                    self._eager_read[nxt].synchronize()
                    store.stage(ahead.data_ptr(), ahead.numel() - 2, self._eager_pinned[nxt].data_ptr())
                    store.flush(0)
            except BaseException as exc:  # surfaced by lookup or _adopt_prefetch
                state["error"] = exc
                ready.set()

        thread = threading.Thread(target=work, name="ple-read", daemon=True)
        thread.start()
        self._pending_fill = (ready, state) if runs is not None else None
        self._next = (nxt, ahead, thread, state) if ahead is not None else (None, None, thread, state)

    def _wait_fill(self) -> None:
        """The thread's read of this prefill's rows, before the H2D copy of them."""
        pending, self._pending_fill = self._pending_fill, None
        if pending is not None:
            ready, state = pending
            ready.wait()
            if state["error"] is not None:
                raise state["error"]

    def _adopt_prefetch(self, runs: Sequence[torch.Tensor]) -> bool:
        """Wait for a pending prefetch; use its slot when it staged exactly ``runs`` (one request), else let the fill
        overwrite it."""
        pending, self._next = self._next, None
        if pending is None:
            return False
        slot, run, thread, state = pending
        thread.join()
        if state["error"] is not None:
            raise state["error"]
        if run is None or len(runs) != 1 or not torch.equal(runs[0], run):
            return False
        self._eager_slot = slot
        return True

    @contextmanager
    def forward_host_ctx(self, batch: Batch, use_graph: bool):
        """Around one dispatch: stage on enter, run the deferred fill+signal on exit."""
        deferred = self.host_fill_batch(batch, use_graph)
        if self._fill_worker is not None and deferred is not None:
            try:
                yield
            except BaseException:
                # the fill already runs and signals a flag no WAIT may consume: refuse the next dispatch
                self._failed = True
                try:
                    deferred()
                except BaseException:  # noqa: BLE001 -- the launch's error is the one to surface
                    pass
                raise
        else:
            yield
        # no try/finally: a failed launch leaves no WAIT pending, so the fill must not run
        if deferred is not None:
            deferred()
        if use_graph:
            # only after this step's fill: the next fill waits on this launch, not the fill on it
            self._graph_consumed.record(torch.cuda.current_stream(self._device))

    def ahead_kept(self, batch: Batch, tokens_cpu: torch.Tensor, n_acc_cpu: torch.Tensor | None,
                   event: torch.cuda.Event) -> None:
        """FREETOKEN_PLE_DRAFT_READS, after a decode step's sampling: the next step's first position (each request's
        last kept token) is read once ``event`` saw ``tokens_cpu`` reach the host (``n_acc_cpu``: kept rows, None:
        one). Only for the batch the last fill staged, in its order."""
        last, self._last_fill = self._last_fill, None
        if self._ahead is None or last is None:
            return
        reqs, runs = last
        if len(reqs) != batch.size or any(a is not b for a, b in zip(reqs, batch.reqs)):
            return
        self._ahead.kept(runs, tokens_cpu, n_acc_cpu, event)

    def ahead_draft(self, j: int, tok: torch.Tensor, real: int, last: bool = True) -> None:
        """FREETOKEN_PLE_DRAFT_READS: draft ``j`` of the next step (``tok`` on the GPU, ``real`` requests) is read
        once it reaches the host; ``last``: the step's last draft."""
        if self._ahead is not None:
            self._ahead.draft(j, tok, real, last)

    # ---------------- device side (PLETableBackend protocol) ----------------

    def lookup(self, row_ids: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        rows = row_ids.shape[0]
        stream = torch.cuda.current_stream(self._device)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and self._wait_sync:
            from freetoken.kernel.row_store import wait_reset

            wait_reset(stream, self._flag)
        share, self._share = self._share and not capturing, False
        if not capturing and (self._is_rank0 or not share):
            self._wait_fill()
        pinned, dev = (
            (self._graph_pinned, self._graph_dev) if capturing else (self._eager_pinned[self._eager_slot], self._eager_dev)
        )
        nbytes = rows * self._token_bytes
        if self._is_rank0 or not share:
            dev[:nbytes].copy_(pinned[:nbytes], non_blocking=True)
            if not capturing:
                self._eager_read[self._eager_slot].record(stream)
        if share:
            from freetoken.distributed.impl import NO_RCCL

            if NO_RCCL:
                from freetoken.distributed import DistributedCommunicator

                DistributedCommunicator().broadcast(dev[:nbytes])
            else:
                torch.distributed.broadcast(dev[:nbytes], src=0)
        if self._exl3_bits:
            from freetoken.kernel.triton.exl3 import exl3_ngram_dequant

            packed = dev[:nbytes].view(torch.int16).view(rows * self.heads, self._row_bytes // 2)
            values = exl3_ngram_dequant(packed, self._exl3_bits, self._head_bias,
                                        torch.empty((rows * self.heads, self.head_dim), dtype=self.dtype, device=self._device))
        elif self._row_dtype is not None:
            # copy=True: rows already in self.dtype must not alias the staging buffer the next fill reuses
            values = dev[:nbytes].view(self._row_dtype).to(self.dtype, copy=True)
        else:
            from freetoken.kernel import ggml

            values = ggml.dequantize(dev[:nbytes].view(-1, self._row_bytes), self._ggml_type, self.head_dim, self.dtype)
        if self.scale != 1.0:
            values = values * self.scale
        values = values.view(*row_ids.shape[:-1], -1)
        if out is None:
            return values
        out.copy_(values)
        return out

    def prefetch(self, row_ids: torch.Tensor) -> None:
        return None
