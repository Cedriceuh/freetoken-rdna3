# Maintaining

How this repository relates to upstream FreeToken and how to keep it current. For maintainers.

## What this tree is

Upstream [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) at `7406070` ("fix(scheduler): measure
prefill log throughput on the GPU (#1063)", after its release 0.2.5), plus the changes listed file by file in
[changes-from-upstream.md](changes-from-upstream.md). The history is upstream's own up to `0d652e7`, then this
project's commits on top (the first one holds everything up to 0.1.0), a merge of upstream up to `ee9789f`, five
upstream commits cherry-picked (`74a3877`, `9c635a1`, `7d6490c`, `9b68e00`, `b6193e8`, authors kept), a merge of the
rest up to `9b68e00`, merges up to `cc56b6b`, `ba31db2`, `e5856ac`, `c84946b`, `173469a` and `7406070`. Once
the `upstream` remote is set up (below), `git diff $(git merge-base HEAD upstream/main)` shows every change against the
upstream version this tree is based on.

## The stack on top of upstream (oldest first)

| Piece | Origin | Leaves the stack when |
|---|---|---|
| LDS clamp of the QSA attend kernel for RDNA's 64 KiB (a fixed 60 KiB budget) | community ROCm port (lukascechovic), upstream issue #349 | beside upstream's clamp (`7d6490c`, #587), which since `27740fe` sizes the tiles with q's itemsize as this one does and reads the device's limit: the same tiles at head_dim 256; can go once checked on both cards |
| TP>1 relay handshake before the first request | community ROCm port (lukascechovic), upstream issue #364 | beside upstream's own fix since `a15ddda` (rank 0 holds its first send until every rank has subscribed): can go once a two-card server is checked without it |
| GDN boundary carried across the prefill chunk seam | community ROCm port (lukascechovic) | upstream carries it |
| qwen4_exp tensor parallelism | rewritten from the community port's | upstream's (`fb70e7d`, NVFP4) also splits unevenly, with the MTP head, EXL3, GGUF and the K/V in RAM |
| unequal cards, uneven split, int8 dense, GEMVs, host all-reduce, sampler, tuned tiles, blocked prefill, multi-request, RAM tier, review fixes | this repository | upstream merges it (to be proposed piece by piece) |
| MTP head, EXL3 checkpoints, K/V in host RAM, short prefills through the expert cache, `--hybrid` on ROCm | this repository | upstream merges it |
| this tree's MTP decoding (`spec_decode.py`, `models/qwen4_exp/mtp_head.py`) beside upstream's `--speculative-algorithm mtp` (`c2c3e82`, `dacac5f`) | this repository | upstream's verify runs on two cards with overlap scheduling, at this tree's speed and bits |
| `kernel/triton/moe_align.py` on ROCm, over upstream's staged align (`0bca88f`); the hybrid ensure kernel's 16-wide route loops, over upstream's `tl.histogram` form (`e4fce0d`) | this repository (Triton 3.8 histogram fix) | upstream's align and ensure kernel are checked on ROCm's Triton 3.8, or Triton fixes the histogram range |
| hybrid publish / merge kernels over pinned flag words; the copies around the doorbell on ROCm | this repository | upstream's kernel IO on ROCm (`9cacd08`) is measured on RDNA3 and matches them |
| the PLE wait-sync's replayed-wait check; the decode fill's verify rows and draft reads on this tree's fill thread | this repository | upstream's HIP fill (a verify step's rows since `dacac5f`) also reads the drafts ahead |
| `LaunchKernel::with_attr` refuses `use_pdl=True` on ROCm | this repository | upstream refuses it too |
| `Dockerfile.rdna3`, `rdna3/`, `docs/rdna3/` | this repository | never |

Left the stack at the merge of `ee9789f`: upstream merged #134 (CUDA-only backends gated off on ROCm, `9b585b7`) and
carries #133's HIP-portable JIT kernels since `803a3b4` (#133 itself was closed). Of both, this tree keeps one line: on
ROCm, `LaunchKernel::with_attr` refuses `use_pdl=True` where upstream ignores it. The YaRN rope table and the split
top-k past 16 chunks, written here first, are upstream's own since `235e201` and `5031e3d`.

At the merge of `9b68e00`: upstream's vendored ggml-cuda kernels (`e5d3bd3`, they build for gfx1100)
replaced this tree's ROCm build of the old GGUF kernels; upstream's hybrid ensure kernel splits the routes (`f02fbb1`),
which this tree's split kernel did, and its executor speaks HIP's memops (`2010271`), which this tree added: both left
the stack. Kept over upstream: `kernel/triton/moe_align.py` on ROCm instead of the staged align of `0bca88f` (the same
Triton 3.8 bug, fixed in the kernel here); the hybrid publish / merge kernels instead of upstream's copies around the
doorbell, which it keeps on ROCm. The prefill through the slot cache needs one slot pool (`b416f85`'s default here).

At the merge of `cc56b6b`: upstream's CPU MoE executor serves a format per MoE layer (`e8c6bf1`) and computes GGUF
experts with ggml-cpu instead of its Q4_0 kernels (`c8559fd`); this tree's EXL3 experts (with their own fp16 decode,
which upstream dropped from the shared header in `0db5023`), route grouping and hybrid flag words sit on it, and
`FREETOKEN_HYBRID_FETCH_FRACTION` fills its per-layer fractions. Upstream moved the NVFP4 launches to
`kernel/nvfp4_moe.py` (`ac6a15d`) and rewrote the Triton prefill GEMM (`03c2c9c`): the RDNA3 decode tiles and the skip
of the CPU's routes moved with the launches, the RDNA3 prefill tiles were swept again on the new GEMM. NVFP4 global
scales are fp32 (`0db5023`); with the rewritten GEMM, NVFP4 answers differ from the build before, EXL3 ones do not. The
qwen4_exp dense reader is upstream's scheme-driven one (`163d1de`), with this tree's tensor-parallel sharding, EXL3
reconstruction and MTP head on top; the expert-piece hook takes upstream's `layers` argument, and the TP slicing keeps
the experts' static activation scales (`e4f69d9`) whole on every rank.

At the merge of `ba31db2`: upstream's row store speaks HIP's memops with a signal-memory flag (`32056cf`), which this
tree added by loading them at run time: that part left the stack; this tree's check that a captured wait holds three
replays runs after upstream's probe, and its decode fill (the verify rows, the draft reads) runs on a thread started
before the launch as upstream's does (upstream's HIP worker fills one row a request). Upstream's ROCm batch copy (`cc4aa08`) sits beside this tree's own module, which keeps its per-copy
fallback. Upstream's loader lists only the shards the index names (`0bf7dbb`); qwen4_exp also reads the safetensors
files beside the index, where the EXL3 checkpoints keep their n-gram hash constants and MTP mixer. The
hybrid ensure kernel took upstream's fetch cap, rounding modes and chunked scan, the router body upstream's sigmoid
routing.

At the merge of `e5856ac`: upstream added rows per request to the graphs and attention backends (`e328cf6`), speculative
decoding with a verify phase (`c2c3e82`: `--speculative-algorithm`, `spec/`, a verify scratch in the GatedDeltaNet state
pool) and an MTP draft for Qwen3.8-Flash-Next (`dacac5f`, one GPU, no overlap scheduling). This tree's MTP decoding
stays the profiles' and refuses `--speculative-algorithm` beside it; both share `rows_of` (spec_decode's rows on a
decode step, `rows_per_req` on a verify step), the graph runner captures spec_decode's row counts on the decode family
or one verify family, and its capture buffer keeps the GatedDeltaNet slots the step-inputs kernel writes (upstream moved
them into a `LinearAttnBackend`, whose per-forward metadata this tree builds from the slots the scheduler staged).
Upstream made one GatedDeltaNet op for every model (`d043fb6`, `layers/linear_attn/gdn.py`): it is this tree's
(tensor-parallel, the prefill in blocks, the all-reduce overlap, the rollback buffers) with upstream's verify branch,
and the `gdn_kernels` helpers live in it. Both trees added `models/qwen4_exp/mtp.py`: upstream's draft keeps the name,
this tree's head is `mtp_head.py`. The QSA index-key ring is sized for the larger of both methods' extra rows (upstream
now passes its size, which skipped spec_decode's rows). The conv update kernel carries both the rollback snapshots and
the verify windows; the LM head's `logits()` keeps a decode step's logits local under `FREETOKEN_SPARSE_LOGITS`; the
drain sends a verify step's kept tokens in one message (upstream's `_commit_tokens`) with the per-request timings, and
upstream's `rollback_tail` lowers this tree's `alloc_len` so the pages it returns are allocated again. On ROCm the CPU
MoE executor keeps its copies around the doorbell and the hybrid layer's in-kernel flags, where upstream now enables its
kernel IO (`9cacd08`).

At the merge of `c84946b`: upstream sizes the QSA attend tiles for RDNA's 64 KiB with q's itemsize (`27740fe`), as this
tree's clamp does. Upstream's CPU expert executor gives work items only to the routes the
CPU computes (`5209c8c`) and groups a step's routes by expert (`c84946b`): this tree's own grouping is gone,
`FREETOKEN_CPU_MOE_GROUP=0` now turns upstream's off, and the EXL3 format keeps its groups (it runs its tasks whole).
Upstream added quantized K/V rows (`--kv-cache-dtype fp8_per_token_head` / `int8_per_token_head`, `27740fe`, one GPU):
every pool takes them as upstream's does except the QSA pool (Qwen3.8-Flash-Next), which refuses them here - its
kernels (K/V in host RAM, the decode K/V cache, the stores fused into the q/k launch) read compute-dtype rows, and
this tree's own int8 K/V (`FREETOKEN_QSA_KV_INT8`) lost points on the agentic benchmark. Graph captures write their
K/V to the dummy page (`340db81`). Upstream's DFlash 2 drafts (`08cee44`, `1ba3e71`) keep per-request states a
proposer copies by slot id, so `--speculative-algorithm` with such states refuses `FREETOKEN_GDN_SNAP_HOST`, and a
draft that reads layer outputs gets them from the plain per-layer forward instead of the fused hyper-connection loop;
`--speculative-algorithm` stays exclusive with this tree's MTP decoding, untested on RDNA3.

At the merge of `173469a`: upstream serves Inkling 2 mini (`42ccacd`, with its fp8 / int8 K/V readers, DSpark drafts
and `--moe-strategy hybrid` / `cpu`), added MXFP8 expert kernels for the GPU and the CPU (`3cdcc80`) and `ft bench
serve` (`bd210ed`); none of it is tried on RDNA3. Its CPU activation `softcap_swiglu` took id 5, so ERNIE 5.5 Flash's
`situ` is id 6 here (the same expression with its own two scalars: it can fold into upstream's). Upstream vectorized the
hybrid ensure kernel with a comparison on `tl.histogram` counts (`e4fce0d`), which Triton 3.8 folds to false on ROCm:
this tree keeps its 16-wide loops over the routes and takes the rest of that commit (the recency score computed only
when a fetch happens). The NVFP4 prefill's down output reuses the gate_up buffer as upstream's does (`a7a8236`), on
this tree's tiles and token blocks; it still returns a new tensor where upstream overwrites its input. Upstream's rank
0 now waits for every rank's subscription before its first send (`a15ddda`): this tree's relay handshake stays beside
it, and its test of a lost first request became a test that the send waits.

At the merge of `7406070`: upstream merged RCCL (#135, `9fa95df`), which left the stack; its communicator is created at
the start, so the cache plan counts its VRAM (Qwen4-35B-A3B Q8_0 on `xtx-xt-4x262k`: 7,118 expert slots instead of
7,169). Upstream splits a model over GPUs by shard specs each model opts into (`d25f458`); qwen4_exp, qwen3_5_moe and
mistral5_nano do not, and keep this tree's readers. Kernels are compiled at run time by hipcc (`d0776c7`) into
`FREETOKEN_JIT_CACHE_DIR`. Not taken, because this tree's kernels do the same work: the hyper-connection mix
(`55ac848`), the attention preparation and block selection (`2847e11`, `d624b39`), the trimmed split tiles (`e34e844`),
fp8 index keys (`0ac4b11`) and NVFP4 / fp8 K/V rows (`d965835`) on Qwen3.8-Flash-Next and Qwen4-35B-A3B. torch's CPU
operations run on one thread while serving (`f3bc558`) unless `OMP_NUM_THREADS` is set.

## Keeping current

```bash
git remote add upstream https://github.com/FlashML-org/FreeToken.git     # once
git remote add luka https://github.com/lukascechovic/FreeToken.git       # optional: the community ROCm port
rdna3/tools/upstream-status.sh        # read-only: new upstream commits, and which stack pieces they touch
git checkout -b sync-upstream && git merge upstream/main              # on a branch, merged into main once validated
```

Upstream is merged, not rebased onto: the published history is never rewritten, so clones and forks keep working.
To take only some upstream commits, `git cherry-pick -x <commit>` keeps their author and records where they came
from; `upstream-status.sh` leaves the commits so recorded out of the new ones.
`upstream-status.sh` also reads an optional `luka` remote (the community ROCm port) when it exists. When upstream lands
one of the pieces of the table above, resolve the conflict in upstream's favour, then update the table and
[changes-from-upstream.md](changes-from-upstream.md).

After a merge, update the base commit named in `NOTICE`, this file and
[changes-from-upstream.md](changes-from-upstream.md), and its line counts
(`git diff --numstat $(git merge-base HEAD upstream/main)`). Then, in this order, each step gating the next:

1. CPU tests ([testing.md](testing.md)): none fails, except the one test it names when the tree is mounted over the image's.
2. `docker build -f Dockerfile.rdna3 -t freetoken-rdna3:<tag> .` (its content checks must pass).
3. GPU validation ([testing.md](testing.md), the procedure): smoke test with sampling and a tool call, greedy answers
   identical to the previous build, decode / prefill windows interleaved against it, the depth sweep, several agents.
4. Release only if speed is at least equal and every check passes; keep the previous image as a fallback.

## Releasing

1. Measure on the image being released, then update every place the numbers appear: [benchmarks.md](benchmarks.md),
   `README.md`, `llms.txt`, [profiles.md](profiles.md), the comments in `rdna3/profiles/`, the banner
   (`docs/rdna3/assets/social-preview.png`, rendered from `social-preview.html`) and `CHANGELOG.md`; then run
   `rdna3/tools/make-llms-full.sh`. `rdna3/bench/depth_sweep.py` takes the headline numbers, every row on the same text.
2. `rdna3/tools/privacy_scan.sh` (machine names as extra patterns): no personal paths, e-mail addresses, secrets or AI co-author lines in the
   tree or the history being published.
3. Tag the release `rdna3-vX.Y.Z` (upstream's own tags are `vX.Y.Z`, so a fetch from upstream never clashes), with
   an annotated tag; the image records the commit it was built from (`/opt/FreeToken-BUILD-PROVENANCE.txt`).

## Tuned tiles

The NVFP4 tile tables (`FREETOKEN_NVFP4_*_TUNED`) were produced with `rdna3/bench/nvfp4_*_sweep.py`; rerun them for a
new model, split or card, keeping only tiles that preserve the summation order (M / N tiles, warps, stages). The EXL3
decode GEMV table (`_GEMV_TUNED` in `kernel/triton/exl3.py`) came from `rdna3/bench/exl3_gemv_bench.py` and is keyed
to this model's 384 / 256 shapes; there the N tiles per program keep the sums, the K tile and split change them, and
some warp counts do too (check the outputs bit for bit). The int8 GEMV configs (`_CONFIGS` in
`kernel/triton/int8_gemv.py`): only BLOCK_N keeps the sums; the K block, split and warps change them (checked on the
uneven split's shapes). Sweep cold (48 distinct matrices or 48 layers' own slots, as a decode step reads
them) with a warm-up pass, and time the current config first and last: a warm microbenchmark keeps the weights in the
Infinity Cache and promises gains that serving does not see.
