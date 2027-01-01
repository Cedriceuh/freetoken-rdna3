"""Checkpoint-loading entry points, routed per model architecture.

Each loader resolves the model spec from the checkpoint config and dispatches to the
model module (``models/<name>/weight.py``). Passing ``dummy=True`` replaces the
checkpoint read with randomly filled tensors that keep the loader's exact output
contract (shapes, dtypes, pinning), so everything downstream — repack, offload cache,
kernels — runs unchanged without weights on disk. A model whose banks differ from the
default layout opts out by defining the same-named ``dummy_*`` hook in its weight
module; otherwise the defaults below (built purely from the parsed config) apply.
"""

from __future__ import annotations

import json
import mmap
import os
import queue
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator, Tuple

import torch
from freetoken.utils import cached_load_hf_config

from .register import _load_attr, get_model_spec

# safetensors header dtype strings -> torch dtypes (for the parallel reader below)
_ST_DTYPE = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2, "F8_E8M0": torch.float8_e8m0fnu,
}
_ODIRECT_BLK = 4096
# FREETOKEN_SHARD_READ_EXTENTS (default 1): the parallel expert reader reads, of each shard, the byte ranges of the
# expert tensors only; 0 reads every shard whole
_READ_EXTENTS = os.environ.get("FREETOKEN_SHARD_READ_EXTENTS", "1") != "0"


def _idle(buf: mmap.mmap) -> bool:
    """Whether nothing reads from ``buf`` any more: CPython refuses to resize a map with a buffer exported, and
    a tensor made over a memoryview of it holds one for as long as its storage lives. Same size: nothing moves."""
    try:
        buf.resize(len(buf))
    except BufferError:
        return False
    return True


def _idle_probe_works() -> bool:
    probe = mmap.mmap(-1, mmap.PAGESIZE)
    try:
        held = torch.frombuffer(memoryview(probe)[:8], dtype=torch.uint8).view(2, 4)
        busy = not _idle(probe)
        del held
        return busy and _idle(probe)
    except Exception:
        return False


class _ShardBuffers:
    """Read buffers of the parallel expert reader, handed out again once no tensor reads from them.

    A buffer mapped anew for every shard has each of its pages faulted in and zeroed by the kernel under the
    O_DIRECT read, which costs as much as the read itself (one reader over 68 GB of shards on an NVMe that gives
    3.3 GB/s: 1.74 GB/s with fresh buffers, 3.26 GB/s with these). A buffer serves again only a shard of about its
    size (up to a quarter smaller), and an idle one that fits no shard still to come is freed at once, as a buffer
    of its own was: kept, the pages of a 32.6 GB shard (EXL3 3.05 bpw) stayed in RAM to the end of the load.
    FREETOKEN_SHARD_BUF_REUSE=0 maps one per shard."""

    def __init__(self):
        self._lent: list[mmap.mmap] = []
        self._coming: list[int] | None = None  # sizes still to be asked for, when the reader said (expect)
        self._reading: mmap.mmap | None = None  # the last one handed out: the reader may not hold a view of it yet
        self._lock = threading.Lock()  # take: the reader's thread; trim: the consumer's
        self.mapped = 0  # buffers mapped so far
        self.read_bytes = 0  # bytes asked from the disk so far
        self.reuse = os.environ.get("FREETOKEN_SHARD_BUF_REUSE", "1") != "0" and _idle_probe_works()

    @staticmethod
    def _fits(buf: mmap.mmap, nbytes: int) -> bool:
        return nbytes <= len(buf) <= nbytes + nbytes // 4

    def expect(self, sizes: list[int]) -> None:
        """The sizes ``take`` will be called with, in order."""
        self._coming = list(sizes)

    def _free_idle_misfits(self, also_fit: int | None = None) -> None:
        kept = []
        for buf in self._lent:
            wanted = buf is self._reading or any(self._fits(buf, n) for n in self._coming or ())
            if wanted or (also_fit is not None and self._fits(buf, also_fit)) or not _idle(buf):
                kept.append(buf)
            else:
                buf.close()
        self._lent = kept

    def trim(self) -> None:
        """Frees the idle buffers no shard still to come can use; called when the consumer is done with a shard."""
        if self.reuse and self._coming is not None:
            with self._lock:
                self._free_idle_misfits()

    def take(self, nbytes: int) -> mmap.mmap:
        """A buffer of at least ``nbytes``; called by the one reader thread."""
        if not self.reuse:
            self.mapped += 1
            return mmap.mmap(-1, nbytes)
        with self._lock:
            if self._coming is not None and nbytes in self._coming:
                self._coming.remove(nbytes)
            self._reading = None  # the one before is in the queue, a view of it with it
            self._free_idle_misfits(also_fit=nbytes)  # with no list of what comes, every idle buffer of another size
            for buf in self._lent:
                if self._fits(buf, nbytes) and _idle(buf):
                    self._reading = buf
                    return buf
            # an eighth more than asked: shards of one layout differ by a header's length
            buf = mmap.mmap(-1, (nbytes + nbytes // 8 + _ODIRECT_BLK - 1) // _ODIRECT_BLK * _ODIRECT_BLK)
            self._lent.append(buf)
            self.mapped += 1
            self._reading = buf
            return buf

    def close(self) -> None:
        with self._lock:
            lent, self._lent = self._lent, []
        for buf in lent:
            if _idle(buf):
                buf.close()  # one still read from goes with its last tensor


_EXTENT_GAP = 1 << 20  # a hole between two wanted ranges smaller than this is read through


def _extents(ranges: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
    """The byte ranges ``[b, e)`` of a file as O_DIRECT extents: sorted, widened to whole blocks (inside
    ``limit``, itself a whole number of blocks), merged where they touch or leave a small hole."""
    out: list[tuple[int, int]] = []
    for b, e in sorted(ranges):
        if e <= b:
            continue
        lo = b // _ODIRECT_BLK * _ODIRECT_BLK
        hi = min(limit, (e + _ODIRECT_BLK - 1) // _ODIRECT_BLK * _ODIRECT_BLK)
        if out and lo - out[-1][1] < _EXTENT_GAP:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _read_shard_odirect_parallel(path: str, workers: int, chunk: int, pool: _ShardBuffers | None = None,
                                 ranges: list[tuple[int, int]] | None = None) -> mmap.mmap:
    """Read a shard into a page-aligned mmap via CHUNKED multi-threaded O_DIRECT.
    Multi-threading one fd scales even for single-shard checkpoints (measured ~7x at 8
    threads): the kernel issues the parallel preads at high queue depth. DMA bypasses the
    page cache, so there's nothing to drop afterwards. With ``pool`` the buffer comes from it
    (and may be longer than the shard). With ``ranges`` (byte ranges of the file) only those
    are read, at their own offsets: the rest of the buffer holds whatever it held."""
    size = os.path.getsize(path)
    asize = ((size + _ODIRECT_BLK - 1) // _ODIRECT_BLK) * _ODIRECT_BLK
    buf = mmap.mmap(-1, asize) if pool is None else pool.take(asize)
    mv = memoryview(buf)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    spans = [(0, asize)] if ranges is None else _extents(ranges, asize)
    jobs = [(o, min(chunk, hi - o)) for lo, hi in spans for o in range(lo, hi, chunk)]
    if pool is not None:
        pool.read_bytes += sum(want for _, want in jobs)

    def rd(job):
        o, want = job
        os.preadv(fd, [mv[o:o + want]], o)

    try:
        if len(jobs) <= 1:
            for job in jobs:
                rd(job)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(rd, jobs))
    finally:
        os.close(fd)
    return buf


def iter_expert_tensors_parallel(
    model_path: str,
    is_expert: Callable[[str], bool],
    *,
    workers: int = 8,
    chunk: int = 8 << 20,
    drop_cache: bool = True,
    prefetch: int = 2,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Parallel O_DIRECT analog of a model's serial expert ``iter_weights``.

    Common scaffolding for the "parallel" load path: reads every shard that holds >=1 expert
    tensor (``is_expert(name)`` is the model's per-model predicate) with chunked
    multi-threaded O_DIRECT, parses the safetensors header, and yields ``(name, tensor)``
    in checkpoint dtype/shape for the expert tensors.

    A background reader PREFETCHES the next ``prefetch`` shards (each chunked O_DIRECT)
    while the consumer places the current one, so the disk stays busy during placement
    instead of idling between shards (the gap that made the naive sequential version slow).
    Peak host memory is ~(prefetch+1) shards + the banks the caller fills. Order is
    shard-then-header order (NOT global), so the consumer must place by ``name``.

    Inside ``shared_read.sharing`` (the engine's expert load) a process of its own reads the shards, once for all the
    tensor-parallel ranks, in parts of 512 MiB at most; the tensors then come in file order.
    """
    from freetoken.models import shared_read
    from freetoken.models.loader import safetensors_weight_map
    from freetoken.utils.hf import download_hf_weight

    model_path = download_hf_weight(model_path)  # resolve hub id -> local (parity w/ serial)
    weight_map = safetensors_weight_map(model_path)
    shards: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if is_expert(name):
            shards.setdefault(shard, []).append(name)
    shard_list = sorted(shards)

    shared = shared_read.current()
    if shared is not None:
        read = _iter_shared(shared, model_path, shards, workers, chunk)
        if read is not None:
            yield from read
            return

    q: queue.Queue = queue.Queue(maxsize=max(1, prefetch))
    pool = _ShardBuffers()
    pool.expect([(os.path.getsize(os.path.join(model_path, s)) + _ODIRECT_BLK - 1) // _ODIRECT_BLK * _ODIRECT_BLK
                 for s in shard_list])
    _DONE = object()
    stop = threading.Event()
    err: list[BaseException] = []

    def _reader():
        try:
            for shard in shard_list:
                if stop.is_set():
                    break
                path = os.path.join(model_path, shard)
                if drop_cache:
                    try:
                        fd = os.open(path, os.O_RDONLY)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        os.close(fd)
                    except OSError:
                        pass
                ranges = None
                if _READ_EXTENTS:
                    # the header first, then only the bytes of the tensors asked for: a shard may hold others (in
                    # Qwen4-35B-A3B NVFP4 the expert tensors are 18.1 GB of the 24.8 GB of their five shards)
                    with open(path, "rb") as fh:
                        n = struct.unpack("<Q", fh.read(8))[0]
                        hdr = json.loads(fh.read(n))
                    ranges = [(8 + n + hdr[name]["data_offsets"][0], 8 + n + hdr[name]["data_offsets"][1])
                              for name in shards[shard]]
                buf = _read_shard_odirect_parallel(path, workers, chunk, pool, ranges)  # overlaps placement
                # held from here to the consumer's last tensor: a shard waiting in the queue is read from too
                mv = memoryview(buf)
                del buf
                if ranges is None:
                    n = struct.unpack("<Q", bytes(mv[:8]))[0]
                    hdr = json.loads(bytes(mv[8:8 + n]))
                q.put((mv, hdr, 8 + n, shards[shard], os.path.getsize(path)))
                del mv
        except BaseException as e:  # surface reader errors to the consumer
            err.append(e)
        finally:
            q.put(_DONE)

    from freetoken.utils.progress import byte_bar

    th = threading.Thread(target=_reader, name="expert-prefetch", daemon=True)
    th.start()
    bar = byte_bar(sum(os.path.getsize(os.path.join(model_path, s)) for s in shard_list),
                   "Loading experts (parallel)")
    try:
        while True:
            item = q.get()
            if item is _DONE:
                break
            mv, hdr, base, names, shard_sz = item
            del item
            for name in names:
                meta = hdr[name]
                b, e = meta["data_offsets"]
                # over a memoryview slice: it is what marks the buffer as read from (see _idle)
                t = torch.frombuffer(mv[base + b: base + e], dtype=_ST_DTYPE[meta["dtype"]])
                yield name, (t.view(*meta["shape"]) if meta["shape"] else t)
                del t
            bar.update(shard_sz)
            del mv  # idle, and read into again, once the consumer drops the last yielded tensor of this shard
            pool.trim()
    finally:
        bar.close()
        stop.set()
        item = mv = None
        while th.is_alive():  # the consumer stopped early: the reader may be waiting on a full queue
            try:
                q.get(timeout=0.05)
            except queue.Empty:
                pass
        th.join()
        while not q.empty():
            q.get_nowait()
        # unmapping the buffers (gigabytes each) took 1.5 s of the load: nothing waits for it
        threading.Thread(target=pool.close, name="shard-buffers-close", daemon=True).start()
    if err:
        raise err[0]


def _iter_shared(shared, model_path: str, shards: dict[str, list[str]], workers: int, chunk: int):
    """The tensors of ``shards`` through ``shared``, or None if the ranks do not read the same ones."""
    from freetoken.utils.progress import byte_bar

    files, metas = [], {}
    for shard in sorted(shards):
        path = os.path.join(model_path, shard)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        ranges = []
        for name in shards[shard]:
            meta = hdr[name]
            ranges.append((name, 8 + n + meta["data_offsets"][0], 8 + n + meta["data_offsets"][1]))
            metas[name] = (_ST_DTYPE[meta["dtype"]], meta["shape"])
        if max(e for _, _, e in ranges) > os.path.getsize(path):
            raise ValueError(f"{path} is shorter than its header says: an interrupted download?")
        files.append((path, ranges))
    read = shared.read(files, workers=workers, chunk=chunk)
    if read is None:
        return None

    def tensors():
        bar = byte_bar(sum(e - b for _, ranges in files for _, b, e in ranges), "Loading experts (one read)")
        try:
            for view, first, names in read.parts():
                for name, b, e in names:
                    dtype, shape = metas[name]
                    # over a slice of the view: it is what marks the buffer as read from (see _idle)
                    t = torch.frombuffer(view[b - first:e - first], dtype=dtype)
                    yield name, (t.view(*shape) if shape else t)
                    del t
                del view
                bar.update(names[-1][2] - names[0][1])
        finally:
            bar.close()
            read.close()

    return tensors()


_SCATTERED_AVG_BYTES = 16 << 20  # avg expert tensor below this -> "scattered" -> prefer parallel


def experts_scattered(model_path: str) -> bool:
    """Slow-path strategy signal: are the experts stored as many SMALL tensors?

    If yes (per-expert / quantized layouts -> avg expert tensor a few MiB), the serial
    baseline pays per-tensor overhead on thousands of tiny reads and is slow, so the parallel
    parallel whole-shard O_DIRECT reader wins. If experts are pre-packed into a few large
    tensors, the serial read already saturates the disk and parallel only adds read amplification.
    Measured cheaply from the safetensors headers (no tensor data read). This is a best-
    effort heuristic: ANY failure (unresolvable path, no safetensors, GGUF, unreadable
    header) -> False (serial), so the real loader still runs and reports real errors."""
    try:
        from freetoken.models.loader import iter_weight_files

        sizes: list[int] = []
        for path in iter_weight_files(model_path):  # the loader's list: whatever the index is called
            try:
                with open(path, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    hdr = json.loads(fh.read(n))
            except (OSError, ValueError, struct.error):  # unreadable/partial shard -> skip
                continue
            for name, meta in hdr.items():
                if name != "__metadata__" and ".experts." in name:
                    b, e = meta["data_offsets"]
                    sizes.append(e - b)
        if not sizes:
            return False
        return (sum(sizes) / len(sizes)) < _SCATTERED_AVG_BYTES
    except Exception:  # heuristic only -> default to serial; the real loader reports errors
        return False


def _spec_for_model_path(model_path: str):
    hf_config = cached_load_hf_config(model_path)
    spec = get_model_spec(hf_config.architectures[0])
    parse_config = _load_attr(spec.module, spec.parse_config)
    return parse_config(hf_config), spec


def _model_override(spec, name: str):
    """The model module's same-named hook, if it defines one."""
    try:
        return _load_attr(spec.module, name)
    except AttributeError:
        return None


def load_weight(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool = True,
    include_vision: bool = True,
) -> Iterator[Tuple[str, torch.Tensor]]:
    # FTW checkpoint: dense weights are stored post-iter_weights, so we replay them
    # model-agnostically instead of re-running the per-model reader. Which tensors exist is
    # decided at conversion (offload -> experts live in banks, not here); a backend mismatch
    # fails loudly in load_state_dict (strict missing/unexpected expert keys), so the reader
    # just yields the stored weight tensors regardless of the include_moe_experts flag.
    from freetoken.checkpoint.ftw import is_ftw_checkpoint, iter_ftw_weights
    from freetoken.models.config import VISION_KEY_PREFIXES

    # a text-only engine never built the tower, so its tensors are not even read
    keep = None if include_vision else (lambda name: not name.startswith(VISION_KEY_PREFIXES))
    if is_ftw_checkpoint(model_path):
        weights = iter_ftw_weights(model_path, keep=keep)
    else:
        _config, spec = _spec_for_model_path(model_path)
        iter_weights = _load_attr(spec.module, spec.iter_weights)
        # only a family that registers an encoder is asked about the tower; the others never load one
        kwargs = {"include_vision": include_vision} if spec.encoders else {}
        weights = iter_weights(
            model_path,
            device,
            include_moe_experts=include_moe_experts,
            include_non_moe=True,
            **kwargs,
        )
    for name, tensor in weights:
        if keep is not None and not keep(name):
            continue
        yield name, tensor


def load_vision_weight(model_path: str, device: torch.device) -> Iterator[Tuple[str, torch.Tensor]]:
    """The vision encoder tensors alone, named as load_weight names them, read by the family's encoder-only reader."""
    _config, spec = _spec_for_model_path(model_path)
    reader = _model_override(spec, "iter_vision_weights")
    if reader is None:
        raise ValueError(f"{spec.module} has no encoder-only weight reader")
    return reader(model_path, device)


def ftw_lacks_vision(model_path: str) -> bool:
    """True for an FTW that holds no vision encoder tensors: converted by a build before the family served images."""
    from freetoken.checkpoint.ftw import ftw_tensor_names, is_ftw_checkpoint
    from freetoken.models.config import VISION_KEY_PREFIXES

    if not is_ftw_checkpoint(model_path):
        return False
    return not any(name.startswith(VISION_KEY_PREFIXES) for name in ftw_tensor_names(model_path, "weight"))


__all__ = [
    "load_weight",
    "load_vision_weight",
    "ftw_lacks_vision",
    "iter_expert_tensors_parallel",
]
