# Changes from upstream

This repository is a modified version of [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) (Apache
License 2.0), taken at `0d652e7` and merged with upstream up to `ee9789f`, then up to `9b68e00` (five of its commits
cherry-picked first, then the rest merged), then up to `cc56b6b`, then up to `ba31db2`, then up to `e5856ac`, then up to `c84946b`, then up to `173469a`, then up to `7406070`. Every
file changed or added relative to upstream is listed here with the reason. Line counts are `added/removed`, against the
upstream commit a section or row names, `0d652e7` otherwise; `git diff 7406070` gives the current ones. Files the merge made
identical to upstream again are gone from the tables ([maintaining.md](maintaining.md#the-stack-on-top-of-upstream-oldest-first)).
Who wrote what: [credits.md](credits.md).

## ROCm portability (upstream PRs #133-#135 by zihaomu, and fixes on top)

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/backend.py` | 2/2 against `ee9789f` | the module docstring (the gating itself is upstream's #134, `9b585b7`) |
| `python/freetoken/kernel/csrc/include/freetoken/utils.cuh` | 1/1 against `ee9789f` | on ROCm, `with_attr` refuses `use_pdl=True` (upstream ignores it); the HIP-portable JIT kernels are upstream's (`803a3b4`) |
| `python/freetoken/kernel/pynccl.py` | 7/1 | tensor parallelism routed to RCCL on ROCm |
| `python/freetoken/kernel/triton/qsa/attend.py` | 51/3 | BLOCK_N clamped to RDNA's 64 KiB LDS, sized with q's itemsize (upstream's own clamp, `7d6490c`, sized with the K/V cache's, runs after it and changes no tile; alone it would keep 64 with 1-byte K/V); int8 K/V path (off, not recommended) |
| `tests/engine/test_rocm_communication.py`, `tests/kernels/test_backend.py`, `tests/kernels/test_jit_index_store.py` | new | tests of the above |

## Qwen3.8-Flash-Next (qwen4_exp) on several GPUs

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/qwen4_exp/weight.py` | 203/11 | per-rank sharding of the split weights (even or uneven split; the rest, the vision tower included, replicated), ahead of upstream's scheme-driven dense reader (`163d1de`) |
| `python/freetoken/models/qwen3_vl/vision.py` | 18/23 | the Qwen VL vision tower never split (whole on a rank) instead of tensor-parallel modules whose weights nothing sharded; a rank without a tower places nothing |
| `python/freetoken/models/qwen4_exp/model.py` | 3/1 | the vision tower built on rank 0 only (rank 0 encodes for every rank) |
| `python/freetoken/models/qwen4_exp/attention.py` | 20/7 | attention heads and output projection sharded |
| `python/freetoken/layers/linear_attn/gdn.py` | 41/14 | GatedDeltaNet heads sharded, unevenly when a split is set |
| `python/freetoken/models/qwen4_exp/moe.py` | 30/2 | routed / shared experts sharded; one all-reduce per MoE block |
| `python/freetoken/models/qwen4_exp/ple.py` | 106/3 | PLE heads sharded (except with the disk source, which serves every head to every rank); the PLE convolution processed in time blocks for long and batched prefills |
| `python/freetoken/models/qwen4_exp/ple_disk.py` | 4/0 | the disk source declares that it serves every PLE head, so each rank reads them all |
| `python/freetoken/layers/quantization/moe/nvfp4.py`, `layers/quantization/moe/base.py` | 60/3, 14/1 | NVFP4 expert banks sliced per rank, unevenly when a split is set |
| `python/freetoken/models/qwen3_5_moe/moe.py` | 7/3 | `_SharedExpert` accepts a rank-local width (used by qwen4_exp's uneven split) |
| `python/freetoken/layers/linear.py`, `layers/moe.py` | 14/4, 4/1 | uneven shard sizes; the fused MoE all-reduce |
| `python/freetoken/kvcache/linear_state_pool.py` | 10/3 | GDN state pool sized per rank |
| `tests/models/qwen4_exp/test_tp_shard.py`, `test_tp_uneven.py`, `test_ple_conv_blocks.py`, `test_ple.py` | new / 2/1 | sharding, uneven split and blocked PLE tests; the snapshot test compares with a tolerance |
| `tests/models/qwen4_exp/common.py` | 16/2 | `as_rank()`: run a test block as one rank of a TP group; `meta_state_dict(vision=True)` |

## Two unequal cards

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/distributed/split.py` | 134/0 | the uneven split (`FREETOKEN_TP_SPLIT`): which dimensions split, rounding to NVFP4 scale blocks |
| `python/freetoken/engine/engine.py` | 124/8 | memory planned on the smaller card (`FREETOKEN_TP_ALLOW_IMBALANCE`); runtime cache rebuild refused under an uneven split; rank 0's sampled tokens broadcast (`FREETOKEN_TP_SYNC_TOKENS`); rank 0 encodes images and broadcasts the embeddings (the other ranks load no tower); int8 conversion; profiling hooks |
| `python/freetoken/distributed/impl.py`, `distributed/__init__.py` | 38/0, 2/1 | host-memory all-reduce wiring |
| `python/freetoken/kernel/host_allreduce.py`, `kernel/csrc/jit/host_allreduce.cuh` | 143/0, 179/0 | the host-memory all-reduce (`FREETOKEN_HOST_ALLREDUCE`) |
| `python/freetoken/scheduler/io.py` | 73/0 | the TP>1 relay handshakes before the first request |
| `tests/scheduler/test_io_relay_handshake.py` | new | |
| `tests/engine/test_mm_encoder.py` | 59/4 | rank 0's image embeddings reach rank 1, which never encodes |

## Dense layers

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/layers/quantization/int8_weight_only.py` | 173/0 | weight-only int8 conversion of the dense layers (`FREETOKEN_INT8_DENSE`; the vision tower stays bf16), allocator compaction |
| `python/freetoken/kernel/triton/int8_gemv.py` | 132/0 | int8 decode GEMV for RDNA3, row-looped for several requests |
| `python/freetoken/kernel/triton/dense_gemv.py` | 92/0 | split-K bf16 decode GEMVs for RDNA3, row-looped (batch-invariant) |
| `python/freetoken/layers/quantization/linear/unquantized.py` | 33/0 | route bf16 decode projections to those GEMVs on gfx11 |
| `tests/layers/test_int8_weight_only.py` | new | |

## Experts and prefill

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/moe/fused_nvfp4.py`, `kernel/nvfp4_moe.py` | 73/8, 23/1 against `cc56b6b` | tuned NVFP4 prefill / decode tiles for RDNA3 (opt-in, bit-exact); token-blocked prefill MoE. The decode tiles were swept again for upstream's marlin decode kernel (`7644984`) and live in `kernel/nvfp4_moe.py`, where upstream moved the launches (`ac6a15d`); the prefill tiles were swept again for upstream's rewritten prefill GEMM (`03c2c9c`) |
| `python/freetoken/moe/offload_cache.py` | 16/2 | expert reuse during prefill on ROCm |
| `python/freetoken/kernel/batch_memcpy.py`, `kernel/csrc/jit/batch_memcpy.cuh` | 61/8, 82/22 against `ba31db2` | `hipMemcpyBatchAsync` (HIP >= 7.1) with a per-copy fallback, in a module of its own name (a cached build from before ROCm support panics), a failed mode logged; upstream's ROCm batch copy (`cc4aa08`) has no fallback |

## Sampling

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/sampling_topk.py` | 71/0 | top-k-first sampler for small `top_k` |
| `python/freetoken/kernel/triton/sampling.py` | 55/4 | on ROCm, top-k / top-p from an exact sorted threshold + the barrier-free draw kernels (upstream's cooperative kernels hang on RDNA3); renormalize API from the same threshold |
| `python/freetoken/engine/sample.py` | 38/4 against `9b68e00` | routing between the two paths, under upstream's presence / frequency penalties (`c818639`), which `engine.py` also applies on MTP verify rows |

## Several requests and scheduling

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/engine/graph.py` | 5/0 | CUDA graphs captured for every batch size up to an explicit `--cuda-graph-max-bs` <= 8 |
| `python/freetoken/scheduler/scheduler.py` | 16/5 | optional decode interleaving between prefill chunks (`FREETOKEN_DECODE_INTERLEAVE`, off); RAM-tier hooks |
| `python/freetoken/scheduler/prefill.py`, `scheduler/cache.py` | 19/1, 93/3 | the GDN boundary carried across prefill chunk seams; RAM-tier matching and promotion |
| `tests/scheduler/test_gdn_boundary_carry.py` | new | |
| `python/freetoken/server/api_server.py`, `tests/server/test_backend_death_exit.py` | 12/4, new | a worker dead after start ends the API server with exit code 1 after a 10 s grace, streams still open included: it stops the surviving workers itself (SIGKILL after 5 s); upstream's SIGTERM to itself went through uvicorn's graceful stop, which waits for open streams without a timeout, and a stream to a dead backend never ends |

## Conversations kept in RAM

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kvcache/host_kv_pool.py` | 334/0 | the RAM tier's buffers and copies (`FREETOKEN_HOST_KV`) |
| `python/freetoken/kvcache/hybrid_radix_cache.py` | 296/27 | demotion on eviction (with node split), promotion on match, pins |
| `python/freetoken/kvcache/radix_cache.py`, `kvcache/mha_pool.py`, `kvcache/qsa_pool.py` | 13/0, 3/0, 74/1 | node state for the tier; pools opt in explicitly; int8 QSA K/V (off, not recommended) |
| `python/freetoken/attention/qsa_sparse.py`, `kernel/triton/qsa/kv_int8.py` | 3/0, 67/0 | int8 QSA K/V (off, not recommended) |
| `tests/kvcache/test_host_kv_tier.py`, `tests/kvcache/test_qsa_kv_int8.py` | new | |

## Speculative decoding with the MTP head

Line counts in this section and the next are relative to `d72e5cb` (0.1.0 plus image input), not to upstream.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/spec_decode.py` | 274/0 | new: rows per step (capped by the tokens a request may still emit), the rollback targets, the adaptive depth with step costs per card count, the phase timing and stall probe |
| `python/freetoken/models/qwen4_exp/mtp_head.py` | 106/0 | new: the MTP head, and the NVFP4 quantizer for its bf16 experts |
| `python/freetoken/models/qwen4_exp/model.py`, `config.py`, `weight.py`, `__init__.py`, `models/config.py` | 30/0, 11/0, 74/3, 3/3, 4/1 | the head built and loaded as layer 48 (not without verify rows; unsupported head layouts refused); the streams it reads kept in buffers stable after capture |
| `python/freetoken/engine/engine.py` | 253/1 | the verify step, the drafts (chained), the rollback; the first token streamed before the head; image pad ids kept out of the head's lookup; the runtime cache rebuild refused while verify rows are on (the rollback holds the state pools); `FREETOKEN_MTP=1` on a model without the head refused at start |
| `python/freetoken/engine/spec_sample.py` | 106/0 | new: exact speculative sampling, with each sampler's own truncation |
| `python/freetoken/engine/graph.py` | 48/30 | a graph set per row count; `FREETOKEN_SPEC_BS_MAX` checked against them |
| `python/freetoken/scheduler/scheduler.py`, `scheduler/cache.py`, `scheduler/prefill.py`, `core.py` | 134/40, 15/2, 2/0, 6/0 | rows per step, pages allocated ahead, several kept tokens per step, the overlap loop with the head, no donated state from a verify step in flight; decode throughput counted in tokens (upstream's `generated` count since `e5856ac`) |
| `python/freetoken/layers/linear_attn/gdn.py` (with its decode helper, once `models/qwen3_5_moe/gdn_kernels.py`), `models/qwen4_exp/ple.py`, `ple_disk.py` | 48/2 + 3/0, 57/3, 37/6 | m rows per request, with the states after each row saved; one row per norm program in decode; the PLE fill probe |
| `python/freetoken/kernel/triton/causal_conv1d_triton.py`, `kernel/fla/fused_sigmoid_gating_recurrent.py`, `kernel/fla/layernorm_gated.py`, `layers/norm.py` | 58/0, 2/1, 7/1, 4/2 | the conv over m rows in one launch; intermediate states; rows per norm program settable |
| `python/freetoken/kernel/triton/int8_gemv.py` | 53/1 | up to 4 rows share each weight tile (`FREETOKEN_INT8_ROW_GROUPS`) |
| `python/freetoken/attention/qsa_sparse.py`, `kernel/triton/qsa/attend.py`, `attention/linear.py`, `kvcache/qsa_pool.py`, `kvcache/__init__.py` | 22/13, 7/2, 4/1, 6/2, 2/1 | m rows per request in the attention metadata; decode keeps the one-row tile profile; the index ring sized for the drafts; the head's KV layer |
| `python/freetoken/layers/embedding.py` | 2/2 | the LM head's one-row shortcut keyed on rows; no second last-row gather |
| `python/freetoken/tokenizer/detokenize.py` | 20/0 | several tokens of one request in a step |
| `tests/test_spec_decode.py`, `tests/engine/test_spec_sample.py`, `tests/kernels/test_conv1d_decode_rows.py`, `tests/models/qwen4_exp/test_mtp.py`, `test_qsa_spec_rows.py`, `tests/layers/test_gdn_spec_rows.py`, `tests/scheduler/test_spec_alloc_ahead.py`, `test_scheduler_status.py`, `tests/tokenizer/test_detokenize_multi_token.py`, `tests/layers/test_int8_weight_only.py`, `tests/kvcache/test_qsa_pool.py` | new, except `test_scheduler_status.py` 11/0, `test_int8_weight_only.py` 18/0, `test_qsa_pool.py` 1/1 | tests of the above (`test_qsa_spec_rows.py` computes its toy projections a row at a time: ROCm 10's `F.linear` changes its sums with the row count for such shapes) |

## ROCm 10 image, PLE wait-sync, memory lock

| File | Lines | Change |
|---|---:|---|
| `Dockerfile.rdna3` | 13/5 | ROCm 10.2 / PyTorch 2.15 base with its own Triton 3.9; at install, pyproject's torch and Triton ceilings raised to them and its torchvision floor lowered to ROCm's pre-release (0.29.0a0) |
| `python/freetoken/kernel/triton/block_ptr.py`, `kernel/fla/` (nine files), `kernel/triton/minimax_m3_sparse.py`, `tests/kernels/test_no_block_pointers.py` | new, 323/804, new | Triton 3.9 has no `tl.make_block_ptr`: the GatedDeltaNet, KDA and MiniMax-M3 kernels address each tile themselves, with a mask in place of `boundary_check` (the same bits on Triton 3.8 and 3.9) |
| `python/freetoken/kernel/triton/moe_align.py`, `tests/kernels/test_moe_align.py`, `moe/fused.py` | 13/9, new, 10/12 against `9b68e00` | ROCm keeps this align over upstream's staged one (`0bca88f`, upstream's fix for the same bug); no comparison on `tl.histogram` counts: Triton 3.8's AMD range analysis gives them an empty range and folds such comparisons to false, which left the expert ids unwritten (up to 1024 routes) or every count at zero (more), and the expert GEMMs then read wild addresses |
| `python/freetoken/kernel/row_store.py`, `models/qwen4_exp/ple_disk.py` | 39/2 against `ba31db2`, 18/1 | the PLE wait-sync on HIP: after upstream's probe (`32056cf`, which brought HIP's memops), a captured wait must hold three replays with the PLE copy behind it (`FREETOKEN_PLE_SYNC`); on one GPU without the MTP head (overlapped decode steps) `auto` takes launch-gating, 44 % faster there |
| `tests/models/qwen4_exp/test_ple_disk.py` | 27/0 | `FREETOKEN_PLE_SYNC=auto` takes launch-gating on one GPU when the decode steps overlap (no MTP head) |
| `python/freetoken/kernel/host_allreduce.py`, `kernel/csrc/jit/host_allreduce.cuh` | 20/5, 11/5 | the optional wait log (`FREETOKEN_HOST_ALLREDUCE_WAITLOG`), removed at a clean shutdown |
| `python/freetoken/layers/moe.py`, `moe/offload_cache.py`, `models/qwen4_exp/moe.py` | 35/0, 20/0, 13/1 | the optional side-stream copy of the missing experts (`FREETOKEN_MOE_COPY_OVERLAP`) |
| `python/freetoken/engine/engine.py` | 30/0 | the process's memory locked once loaded (`FREETOKEN_MLOCK`) so that, with `vm.compact_unevictable_allowed=0`, memory compaction leaves the pages the GPU driver maps alone; a warning while it is 1 |
| `tests/kernels/test_row_store.py`, `tests/engine/test_lock_memory.py` | 32/0, new | the captured-wait probe; when the memory lock applies |

## EXL3 checkpoints

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/layers/quantization/exl3_codec.py` | new | the EXL3 format in plain torch (trellis rings, codebooks, tile order, Hadamard reconstruction, n-gram rings): the reference the kernels are checked against |
| `python/freetoken/kernel/triton/exl3.py` | new | gfx1100 Triton kernels: tile dequant, split-K decode GEMV, grouped prefill GEMM, Hadamard rotations, n-gram row decode |
| `python/freetoken/layers/quantization/configs/exl3.py`, `configs/__init__.py`, `configs/base.py` | new, 4/3, 6/1 | the `exl3` dialect: routed experts stay EXL3 (bitrate read from the checkpoint), every other linear unquantized; dialects can see the checkpoint path |
| `python/freetoken/layers/quantization/scheme.py`, `moe/exl3.py`, `moe/__init__.py` | 17/0, new, 4/3 | the EXL3 kind and expert method: bank layout, per-rank slicing on 128-blocks, forward |
| `python/freetoken/moe/fused_exl3.py`, `moe/legacy_format.py` | new, 1/0 | the expert forward (decode GEMVs, blocked prefill GEMMs) and its bank tag |
| `python/freetoken/models/exl3_weights.py` | new | dense EXL3 linears decoded to bf16 at load; the expert reader |
| `python/freetoken/models/qwen4_exp/weight.py`, `config.py`, `ple_disk.py` | 108/7, 6/2, 69/5 | qwen4_exp reads EXL3 checkpoints: hash constants, expert and MTP-expert pieces, the trellis n-gram table in the disk PLE backend |
| `python/freetoken/distributed/split.py`, `models/register.py` | 10/1, 1/0 | a format can widen the intermediate split unit (EXL3: 128); the checkpoint path reaches the dialect |
| `python/freetoken/layers/quantization/moe/base.py`, `engine/engine.py`, `tests/engine/test_cache_budget.py` | 8/0, 17/2, 13/0 | an expert kernel can declare the temporaries of a prefill chunk (EXL3: 0.6 GiB per card at 16k tokens); the cache planner keeps them out of the expert cache and the KV pages on every rank |
| `tests/layers/test_exl3_codec.py`, `rdna3/tests/exl3_check.py`, `rdna3/tests/exl3_moe_check.py`, `rdna3/bench/exl3_gemv_bench.py`, `rdna3/bench/exl3_moe_bench.py` | new | CPU tests, GPU checks, micro-benchmarks |

## Fewer decode kernels (bit-exact fusions)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/moe_shared_gate.py`, `moe/fused_nvfp4.py`, `models/qwen4_exp/moe.py` | 64/1, 5/0, 32/6 | the MoE epilogue in one kernel (`FREETOKEN_FUSED_MOE_EPILOGUE`): the NVFP4 decode can hand over its per-expert outputs |
| `python/freetoken/kernel/triton/hc.py`, `models/qwen4_exp/hc.py`, `models/qwen4_exp/model.py` | 67/0, 9/1, 59/4 | each hyper-connection combine fused with the next grouped RMSNorm (`FREETOKEN_FUSED_HC_NORM`) |
| `python/freetoken/kernel/triton/dense_gemv.py` | 7/6 | one split-K reduce launch for all the rows |
| `tests/kernels/test_moe_shared_gate.py`, `test_hc_combine_rmsnorm.py`, `test_gemv_bf16_rows.py`, `tests/models/qwen4_exp/test_moe_epilogue.py` | new | bit-exactness on the GPU; which expert paths take the fused epilogue |

## Fewer copies (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/qwen4_exp/attention.py`, `layers/linear_attn/gdn.py`, `layers/norm.py`, `kernel/triton/attn_gate.py` | 29/6, 7/1, 7/0, new | q / k normalized where the projection wrote them, the output gate in one kernel, the GDN gate read in place (`FREETOKEN_FEWER_COPIES`) |
| `python/freetoken/kernel/fla/layernorm_gated.py`, `kernel/triton/qsa/compress.py`, `attention/qsa_sparse.py` | 24/4, 23/5, 1/1 | the gated norm and the QSA indexer's norm + rope take token / head strides |
| `python/freetoken/kernel/triton/dense_gemv.py`, `layers/quantization/linear/unquantized.py` | 38/7, 10/1 | the split-K bf16 GEMV's last program reduces (`FREETOKEN_GEMV_LAST_REDUCES`), counters allocated at layer finalize |
| `tests/kernels/test_fewer_copies.py` | new | bit-exactness on the GPU |

## Lower prefill peaks, kernels that no longer spill (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/hc.py`, `models/qwen4_exp/hc.py`, `models/qwen4_exp/model.py`, `models/qwen4_exp/ple.py` | 7/3, 7/2, 9/3, 50/2 | the hc combines write over their input, the PLE output is added to the streams in place, block by block for one request (`FREETOKEN_HC_INPLACE`) |
| `python/freetoken/layers/linear_attn/gdn.py`, `attention/linear.py` | 66/12, 10/2 | the GDN delta rule of a prefill 4096 tokens of a request at a time (`FREETOKEN_GDN_PREFILL_BLOCK`); the host bounds of each request and track entry in the metadata |
| `python/freetoken/models/qwen4_exp/mtp_head.py`, `engine/engine.py` | 16/7, 44/4 | the MTP head frees the prompt's streams and their normed copy once read and adds the embedding in place; the torch allocator capped short of the card on ROCm (`FREETOKEN_VRAM_MARGIN_MIB`) |
| `python/freetoken/kernel/triton/qsa/attend.py` | 9/0 | at least 4 warps on ROCm (`FREETOKEN_QSA_MIN_WARPS`) |
| `python/freetoken/kernel/fla/utils.py`, `chunk_delta_h.py`, `wy_fast.py` | 6/0, 2/1, 3/2 | two GDN prefill kernels at 8 warps on ROCm (`FREETOKEN_GDN_PREFILL_WARPS`) |
| `tests/kernels/test_gdn_prefill_blocks.py`, `test_prefill_warps.py`, `test_fewer_copies.py`, `tests/models/qwen4_exp/test_ple_conv_blocks.py` | new, new, 20/0, 34/0 | bit-exactness (GPU; the PLE one on the CPU) |

## Long contexts with the K/V in host RAM

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/qwen4_exp/config.py` | 6/1 | `FREETOKEN_ROPE_MAX_POSITION` positions of the plain rope (YaRN's `original x factor` table is upstream's `RotaryConfig.table_positions`, `235e201`, as is YaRN under the multi-axis rope) |
| `python/freetoken/kvcache/qsa_pool.py`, `kvcache/mha_pool.py`, `kernel/host_mapped.py`, `kernel/triton/qsa/stage.py`, `attention/qsa_sparse.py`, `kvcache/host_kv_pool.py` | 48/3, 7/8, new, new, 11/2, 4/0 | `FREETOKEN_QSA_KV_HOST`: the K/V slab in pinned, device-mapped host memory seen by torch as a GPU tensor (DLPack), allocated non-coherent on ROCm so that L2 keeps what the verify rows of one request share, a VRAM buffer that a prefill fills with the pages of one layer at a time, the VRAM budget without the slab; refused with `FREETOKEN_QSA_KV_INT8`, the RAM tier off with it |
| `python/freetoken/engine/engine.py` | 8/1 | with `FREETOKEN_QSA_KV_HOST` the planned K/V pool stays at `--kv-reserve-tokens` (a page past it pins ~0.9 MB of RAM); the rope-length error names `FREETOKEN_ROPE_MAX_POSITION` |
| `python/freetoken/layers/embedding.py` | 32/0 | `FREETOKEN_DUMP_PROMPT_TOPK` (tests only): every prefill row's top-40 log-probabilities and the input ids, saved by rank 0 |
| `rdna3/serve.sh` | 22/10 | `KV_TOKENS` in the settings: the K/V pool shared by the requests, apart from one request's `CTX`; `--list` prints a table (cards, context, pool, requests at once) |
| `tests/models/qwen4_exp/test_qsa_kernels.py` | 19/4 against `ee9789f` | upstream's split top-k (`5031e3d`, which replaced this tree's own) also on the 1M profile's 250,000-column table, its boundary row cut where a reduction level divides the candidates; the plan's levels |
| `rdna3/bench/qsa_topk_bench.py` | new | the block top-k on the profiles' page tables |
| `tests/layers/test_rotary_yarn.py`, `tests/kernels/test_qsa_kv_host.py`, `rdna3/profiles/two-cards.env` | new | YaRN and the longer table against HF's rotary embedding (CPU); the host-mapped tensor and the page staging (GPU); one conversation of 1M, four of 262,144 at once |

## Expert misses on the CPU (`--hybrid`, off by default)

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp`, `format.h`, `kernels/exl3.cpp` | 126/9, 19/0, new against `cc56b6b` | on upstream's executor split into formats, a format per MoE layer (`e8c6bf1`), and GPU sync backends (`2010271`, which also brought HIP's own memops): EXL3 experts (mul1, 2-4 bits, AVX2 + F16C, software prefetch, one decode for the rows sharing an expert, column blocks `FREETOKEN_CPU_MOE_EXL3_COLS`) as a format that runs its tasks whole (`MoeFormat::run_task`); the routes of rows sharing an expert run back to back (`FREETOKEN_CPU_MOE_GROUP`); two pinned flag words polled beside the doorbell for the hybrid kernels, and the task word exported; `FREETOKEN_CPU_MOE_ROUTE_STATS`; `kernels/exl3.cpp` keeps its own fp16 decode (upstream dropped the shared one, `0db5023`) |
| `python/freetoken/moe/cpu_executor.py` | 144/4 against `cc56b6b` | each tensor-parallel rank's pool on its own half of the cores; the EXL3 banks read in place; the hybrid publish / merge path (`FREETOKEN_HYBRID_FLAG_IN_KERNEL`) over device views of the pinned IO rows and flag words; the pools' cores by slice size (`FREETOKEN_CPU_MOE_CORES_BY_SLICE`, off) or with SMT siblings (`FREETOKEN_CPU_MOE_SMT`, off) |
| `python/freetoken/kernel/triton/hybrid_split.py`, `kernel/host_mapped.py` | new, 7/0 | the hybrid layer's two GPU ends as one kernel each, carrying the handshake (system-scope atomics on the pinned flag words); a device view of an existing pinned tensor |
| `python/freetoken/moe/offload_kernels.py`, `moe/offload_cache.py` | 35/21, 2/2 | upstream's hybrid ensure kernel (which splits the routes, `f02fbb1`) reads the routes as vectors and tells this step's slots by their usage stamp (same decisions; 1.1-2.2x faster at 4 rows, 1.5-8.5x at 16, synthetic routing), with barriers between its phases |
| `python/freetoken/layers/moe.py` | 35/3 | the publish / merge path; steps of fewer than `FREETOKEN_HYBRID_MIN_REQS` requests take the offload path |
| `python/freetoken/engine/engine.py` | 13/5 | the executor's row bound counts the MTP verify rows (sized up front, a larger task refused); `FREETOKEN_HYBRID_FETCH_FRACTION` (one share for every layer, in upstream's per-layer fractions); the TP CPU group handed to the executor |
| `python/freetoken/layers/quantization/moe/nvfp4.py`, `layers/quantization/moe/exl3.py` | 8/2, 14/3 | CPU decode allowed under tensor parallelism with NVFP4; an EXL3 CPU format (mul1, 2-4 bits); both kernels take inactive slots (`FREETOKEN_HYBRID_SKIP_CPU_ROUTES`) |
| `python/freetoken/kernel/triton/nvfp4_fused_moe.py`, `kernel/nvfp4_moe.py`, `kernel/triton/exl3.py`, `moe/fused_exl3.py` | 7/0, 4/0, 17/7, 6/3 | the decode GEMVs write zeros for a slot of -1 without a read; the EXL3 rotation and scale kernels read slot 0's scales for it |
| `tests/moe/test_cpu_moe_exl3.py`, `tests/moe/test_cpu_moe.py`, `tests/moe/test_nvfp4_backends.py` | new, 56/0 against `cc56b6b`, 24/0 | the EXL3 path against the reference codec, tensor-parallel slices, skipped routes, rows sharing an expert, the size check; the publish / merge path eager and replayed in a graph, a step without a CPU route among them; the GPU skip of the CPU's routes bit-identical (NVFP4, EXL3) |

## Decode on two cards, bit-exact

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/exl3.py` | 6/2 | the output kernel's split count left unspecialized (Triton's constant-1 variant ran ~2x slower: rank 1's single K split); 4 N tiles a program for rank 1's gate\|up GEMV (the same sums) |
| `python/freetoken/kernel/triton/int8_gemv.py` | 225/15 | `hc_silu` in the store of the int8 GEMV (`silu_hc`); the up projection and `hc_gate_mix` in one kernel (`gemv_int8_hc_mix`, each weight row loaded once for up to 8 rows); a gate \| up GEMV storing SiLU-and-mul (`gemv_int8_act_mul`, tiles shared across rows); K blocks of 512 for the uneven split's shapes, opt-in and not bit-exact (`FREETOKEN_INT8_TP_TILES=1`) |
| `python/freetoken/models/qwen4_exp/hc.py`, `models/qwen3_5_moe/moe.py` | 37/2, 25/1 | the hyper-connection mix and the shared expert call them on int8 decode rows (`FREETOKEN_HC_SILU_EPILOGUE`, `FREETOKEN_HC_MIX_IN_GEMV`, `FREETOKEN_SHARED_ACT_IN_GEMV`) |
| `tests/layers/test_int8_weight_only.py`, `tests/moe/test_cpu_moe_exl3.py` | 68/0, 39/0 | each fused kernel bit-identical to the separate path over several random draws, 1-8 rows; one split against two exact halves in the output kernel, rank 1's 4 N tiles against 1 (GPU) |

## Decode glue in kernels, bit-exact

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/qsa/plan.py`, `attention/qsa_sparse.py` | 84/0, 22/1 | the QSA layers' per-forward index-write plan in two kernels instead of ~30 torch ops (`FREETOKEN_QSA_PLAN_KERNEL`); `qsa_forward(kv_only=True)` stops once the K/V and the index keys are written |
| `python/freetoken/models/qwen4_exp/ple_conv_kernel.py`, `models/qwen4_exp/ple.py` | 78/0, 16/3 | the PLE's m-row decode conv in one kernel on gfx11 (`FREETOKEN_PLE_CONV_KERNEL`; no FMA contraction, torch's sum order there); its rollback target described for the fused copy |
| `python/freetoken/models/qwen4_exp/attention.py`, `models/qwen4_exp/mtp_head.py` | 16/6, 9/0 | the MTP head's KV-only pass attends to nothing (`FREETOKEN_MTP_KV_ONLY_STOP`; the QSA backend protocol and the dense reference take `kv_only` too) |
| `python/freetoken/kernel/triton/spec_glue.py`, `spec_decode.py`, `layers/linear_attn/gdn.py`, `engine/engine.py`, `scheduler/scheduler.py` | 156/0, 27/2, 11/3, 65/11, 11/1 | a verify step's glue in kernels (`FREETOKEN_SPEC_GLUE_KERNELS`): the rollback copies (one kernel per state), the token-pool writes, the kept counts of greedy rows, the MTP head's rows and the chained guesses' addressing; the acceptance tally summed on the host |
| `tests/kernels/test_decode_glue.py` | 169/0 | each kernel bit-identical to the torch ops it replaces over random batches (GPU) |

## Agent turns and cold reads, bit-exact: short prefills through the expert cache, the prompt tokens reused, the K/V pages read, the GDN conv token-major; `--default-temperature`

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/moe/offload_cache.py`, `moe/offload_kernels.py` | 134/1, 115/0 | with one slot pool (upstream's default for a model whose MoE layers share one layout, `b416f85`), `ensure_prefill_routed`: a short prefill chunk's routed experts made resident in the slot cache (LRU by (usage, slot), the routed hits and the predicted ones protected), the misses copied by decode's copy, the next layer's predicted experts by the copy engine on the copy stream; the bookkeeping in three Triton kernels and one top-k a layer; the experts brought in demoted after their GEMMs |
| `python/freetoken/layers/moe.py`, `layers/quantization/moe/base.py`, `exl3.py`, `nvfp4.py` | 67/5, 8/0, 2/0, 6/1 | `FREETOKEN_PREFILL_CACHED_MAX` (default for the layers of a model that predicts: the expert kernel's `prefill_cached_max`, 2400 for NVFP4, else 1280); `ExpertView.slot_map` for the EXL3 / NVFP4 Triton prefill |
| `python/freetoken/moe/fused.py`, `moe/fused_exl3.py`, `moe/fused_nvfp4.py` | 7/0, 8/3, 9/3 | `blocks_to_slots`: the tiles of the expert-id alignment read their weights from the slots (the same tiles, the same bits) |
| `python/freetoken/models/qwen4_exp/moe.py`, `models/qwen4_exp/mtp_head.py` | 18/0, 1/0 | layer L+1's router on layer L's MoE input, each token's top-10, as the prediction (`FREETOKEN_PREFILL_PREDICT`) |
| `python/freetoken/kernel/triton/exl3.py`, `tests/kernels/test_exl3_mid_cols.py`, `tests/kernels/test_exl3_gemm_stages.py` | 79/7, 34/0, new | the prefill's mid step 32 Hadamard columns at a time (`FREETOKEN_EXL3_MID_COLS`): the tile kernel's bits without its 2.7 KB of scratch per lane, 1.7-3.3x faster; the prefill GEMMs with two pipeline stages (the same bits, checked against one stage) |
| `Dockerfile.rdna3`, `rdna3/serve.sh` | 5/2, 2/0 | `TVM_FFI_CACHE_DIR` in the kernel-cache volume |
| `python/freetoken/kernel/triton/qsa/stage.py`, `kvcache/qsa_pool.py`, `attention/qsa_sparse.py`, `tests/kernels/test_qsa_kv_host.py` | 66/1, 26/5, 2/1, 84/0 | host K/V: a prefill stages only the K/V rows of the tokens it selects (`FREETOKEN_QSA_STAGE_SELECTED`), marked by the attention kernel's mapping |
| `python/freetoken/kernel/triton/causal_conv1d_triton.py`, `layers/linear_attn/gdn.py`, `tests/kernels/test_conv_rows.py` | 46/0, 38/3, new | the GatedDeltaNet prefill conv token-major (`FREETOKEN_GDN_CONV_ROWS`): the projection's q / k / v columns read in place, each group written to its own contiguous buffer, the same kernel and taps |
| `python/freetoken/server/args.py`, `server/api_server.py`, `docs/cli.md`, `tests/server/test_default_temperature.py` | 13/0, 16/3, 1/0, 43/0 | `--default-temperature`: the temperature of requests that send none, in place of the checkpoint's |
| `python/freetoken/tokenizer/prefix_cache.py`, `tokenizer/tokenize.py`, `tests/tokenizer/test_prefix_cache.py` | 167/0, 11/5, 133/0 | `PromptPrefixCache`: a templated prompt reuses an earlier prompt's tokens up to the last `<\|im_start\|>` of their shared prefix and encodes the rest, the same tokens (`FREETOKEN_TOKENIZE_PREFIX_CACHE`) |
| `python/freetoken/tokenizer/qwen4_chat.py`, `tokenizer/tokenize.py`, `tokenizer/detokenize.py`, `server/generation.py`, `server/openai_api.py`, `server/api_server.py`, `tests/tokenizer/test_qwen4_chat.py` | new, 38/19, 11/2, 20/1, 3/2, 3/1, new | Qwen4's chat protocol encoded by segments, message text never a control token, and an answer's spelled-out control strings kept from the parsers (`FREETOKEN_QWEN4_SEGMENTS`) |
| `tests/README.md` | 1/0 | `FREETOKEN_TOKENIZE_CACHE_MODEL`, the checkpoint the prefix-cache test tokenizes with |
| `tests/moe/test_prefill_cached.py` | 273/0 | prefill from slots bit-identical to the full-layer buffers (EXL3, NVFP4), the LRU claims and demotion, the predicted prefetch then the fix-up copy, the split prefetch by DMA or shader copy (GPU) |
| `python/freetoken/layers/linear_attn/gdn.py`, `moe/fused_nvfp4.py`, `moe/fused_exl3.py`, `tests/models/qwen4_exp/test_gdn_host_bounds.py`, `tests/moe/test_nvfp4_prefill_tiles.py`, `tests/moe/test_short_prefill_tiles.py` | 6/3, 17/1, 7/3, new, new, new | short prefills (agent turns): the GDN prefill conv takes its longest request from the host bounds (a host sync in every GDN layer before); NVFP4 prefills of up to 1536 tokens take 4-warp tiles (`FREETOKEN_NVFP4_PREFILL_TUNED`), EXL3 ones of up to 512 tokens 16-row tiles (the same K order, the same bits) |
| `python/freetoken/layers/moe.py`, `moe/offload_cache.py`, `models/qwen4_exp/moe.py`, `tests/moe/test_prefill_cached.py` | 36/0, 23/2, 21/1, 13/6 | a short prefill's fix-up copy (the routed experts the prediction missed) on the prefill copy stream while the shared expert runs (`FREETOKEN_PREFILL_COPY_OVERLAP`, the same copies and GEMMs); the test runs the predicted prefetch then the fix-up copy both ways |
| `python/freetoken/kernel/triton/fast_launch.py`, `server/launch.py`, `tests/kernels/test_triton_fast_launch.py` | new, 4/0, new | Triton launches through a shorter host path (`FREETOKEN_TRITON_FAST_LAUNCH`): the compiled kernel kept under a key computed from what Triton's specialization reads, its C launcher called with the same arguments; the test checks that equal keys specialize alike and that launches through it run the kernel Triton would |
| `python/freetoken/moe/offload_cache.py`, `tests/moe/test_prefill_cached.py` | 81/9, 9/2 | a slot-cache prefill reads its predicted experts' copy plan (the copy engine's host addresses) once the layer's GEMMs are queued, from pinned memory behind an event, instead of a sync right after the plan (`FREETOKEN_PREFILL_PREFETCH_DEFER`); the prefetch test runs both ways |
| `python/freetoken/kernel/triton/int8_dequant.py`, `layers/quantization/int8_weight_only.py`, `tests/kernels/test_int8_dequant.py` | new, 9/1, new | a prefill's int8 dense weights dequantized in one Triton pass with `torch.mul`'s bits (`FREETOKEN_INT8_PREFILL_DEQUANT`) |
| `python/freetoken/models/qwen4_exp/moe.py`, `moe/prefill_hooks.py`, `moe/fused_nvfp4.py`, `moe/fused_exl3.py`, `kernel/triton/moe_shared_gate.py`, `distributed/impl.py`, `tests/moe/test_prefill_block_hook.py` | 89/7, new, 4/0, 4/0, 7/4, 20/0, new | each prefill block of routed experts finishes its rows and starts their all-reduce while the next block computes (`FREETOKEN_PREFILL_AR_OVERLAP`, two ranks, the layer's path agreed across them once; the epilogue keeps the whole chunk's warps, an async all-reduce on the torch.distributed path); `FREETOKEN_PREFILL_COPY_OVERLAP=auto` with EXL3 experts too |
| `python/freetoken/layers/linear_attn/gdn.py`, `tests/models/qwen4_exp/test_gdn_ar_overlap.py` | 82/2, new | a one-request prefill chunk of whole GDN blocks: each block's gated norm, output projection and all-reduce started as its delta rule finishes (`FREETOKEN_GDN_AR_OVERLAP`), after a check, agreed across the ranks, that hipBLASLt's block rows equal the whole call's |
| `python/freetoken/kernel/triton/qsa/score.py`, `attention/qsa_sparse.py`, `tests/kernels/test_qsa_score_rows.py` | 128/1, 1/0, new | the QSA indexer's scoring of a one-request prefill 16 query rows a program, the heads unpadded and summed in the padded reduction's order (`FREETOKEN_QSA_SCORE_ROWS`) |
| `tests/models/qwen4_exp/test_predict_votes.py` | new | with NVFP4 experts (`auto`), a short prefill copies ahead only the experts at least two tokens predict (`FREETOKEN_PREFILL_PREDICT_MIN_VOTES`, in `models/qwen4_exp/moe.py`) |
| `python/freetoken/models/qwen4_exp/ple_disk.py`, `scheduler/prefill.py`, `tests/models/qwen4_exp/test_ple_disk.py` | 140/18, 1/0, 36/0 | a prefill's PLE rows read on a thread with a store of its own (the lookup waits for them), and the next chunk's rows read ahead while a chunk of a longer prompt computes, taken when its tokens match (`FREETOKEN_PLE_PREFILL_PREFETCH`; a chunked request carries the whole prompt); at TP>1 only rank 0 reads them and broadcasts the bytes at the lookup (`FREETOKEN_PLE_PREFILL_RANK0`) |
| `python/freetoken/engine/engine.py` | 6/1 | one device synchronize before the decode step that follows a prefill whose compute stream waited for RCCL's on the GPU (`moe/prefill_hooks.py`'s flag): the decode graphs replayed after such a wait ran a third slower at four requests |
## Disk reads on four rings, tail tiles, the input embedding in RAM (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/row_store/row_store_ext.cpp`, `models/qwen4_exp/ple_disk.py`, `tests/kernels/test_row_store.py` | 333/49, 12/3, 57/0 | the disk row store splits a fill of 256 rows or more over four io_uring rings, one helper thread each (`FREETOKEN_ROW_STORE_RINGS`), reads a row across a 4 KiB page as its two pages, the second after another row's read (on the reference NVMe, reads spanning two 4 KiB units, even 2.5 % of a batch, halved the batch's rate), and can keep the rows it read in a RAM cache, which the store reading the prefills does (`FREETOKEN_PLE_ROW_CACHE_ROWS`) |
| `python/freetoken/kernel/triton/moe_align.py`, `moe/fused_nvfp4.py`, `moe/fused_exl3.py`, `tests/moe/test_prefill_tail_tiles.py` | 107/1, 35/17, 15/1, new | `moe_align_split`: each expert's full tiles in one launch, its remaining rows in smaller tiles in a second; NVFP4 prefill blocks of more than 6144 tokens, 128 + 32-row tiles in both GEMMs (`FREETOKEN_NVFP4_PREFILL_TAIL_TILES`), EXL3's gate-up GEMM 64 + 32-row tiles from 3072 tokens (`FREETOKEN_EXL3_PREFILL_TAIL_TILES`); the same K order, the same bits |
| `python/freetoken/layers/embedding.py`, `engine/engine.py`, `tests/layers/test_embed_host.py` | 49/0, 7/0, new | an input embedding not tied to the LM head kept in pinned, device-mapped host memory, read by the same lookup kernel (`FREETOKEN_EMBED_HOST`); the engine moves it after the int8 compaction, before the memory reading that sizes the expert cache and the K/V pool |

## On upstream up to `cc56b6b`

Line counts here are against the merge of `cc56b6b`, on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/moe/fused_nvfp4.py`, `tests/moe/test_nvfp4_prefill_tiles.py`, `tests/moe/test_short_prefill_tiles.py`, `tests/moe/test_prefill_tail_tiles.py` | 14/13, 20/16, 3/2, 3/3 | the RDNA3 prefill tiles swept again on upstream's rewritten prefill GEMM (`03c2c9c`): 4 warps and 2 stages on both GEMMs from 1537 to 6144 tokens and on the down GEMM up to 64 and from 641 to 1536, a 64-row tile up to 6144 tokens, the 128-row one with tail tiles above (the same K step, the same bits); untuned prefills take upstream's tiles |
| `python/freetoken/models/qwen4_exp/weight.py`, `layers/quantization/moe/nvfp4.py`, `tests/models/qwen4_exp/test_weight.py`, `tests/models/qwen4_exp/test_tp_shard.py` | 6/3, 2/0, 11/0, 11/0 | the expert-piece hook takes the `layers` upstream's reader passes; the tensor-parallel slicing keeps the experts' static activation scales (`e4f69d9`) whole on every rank |
| `python/freetoken/layers/embedding.py`, `tests/layers/test_lm_head_dump.py` | 2/2, new | the prompt top-k dump of a tied LM head (`FREETOKEN_DUMP_PROMPT_TOPK`) computes its logits as the forward does (it called an `F.linear` that was never imported) |
| `rdna3/tests/exl3_moe_check.py` | 17/0 | the torch reference on as many CPU threads as the container's quota: oversubscribed, it decoded the same tiles differently now and then and the check failed |
| `tests/moe/test_cpu_moe_exl3.py`, `tests/moe/test_prefill_cached.py`, `tests/models/qwen4_exp/test_mtp.py`, `rdna3/bench/nvfp4_*_sweep.py`, `rdna3/bench/exl3_*_bench.py`, `rdna3/tests/moe_block_check.py` | 3/3, 4/4, 1/1, 9/7, 3/3, 2/2 | the executor's per-layer formats, fp32 NVFP4 globals, the launches in `kernel/nvfp4_moe.py` |
| `python/freetoken/spec_decode.py`, `engine/graph.py`, `tests/test_spec_decode.py`, `tests/engine/test_graph_sizing.py` | 27/10, 44/6, 20/0, new | `FREETOKEN_SPEC_BS_DEEP`: past it (up to `FREETOKEN_SPEC_BS_MAX`) a verify step runs at most 2 rows per request and the head drafts one guess, the graphs of more rows only up to it; the spec_decode buffers sized by eager forwards of the most rows, then the most requests, before any capture (they grow with the requests and freed the old ones under graphs captured before); `FREETOKEN_SPEC_SAMPLED_DRAFTS` on by default |

## A decode step's glue: the LM head's candidates, one-kernel sampling, the router, the all-reduce, the rollback (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/layers/embedding.py`, `kernel/triton/vocab_topk.py`, `engine/engine.py`, `engine/spec_sample.py`, `tests/kernels/test_vocab_topk.py`, `tests/engine/test_sparse_draft_q.py` | 42/4, new, 138/21, 86/23, new, new | `FREETOKEN_SPARSE_LOGITS`: at TP > 1 a decode step's LM head returns this rank's shard (`gather_full` when a step needs whole rows); a step drawing from each row's top-k gathers every rank's k largest and merges them into `torch.topk`'s values, ids and order for the call's row count, and `torch.argmax`'s pick; the drafts' distributions kept as (ids, probabilities) |
| `python/freetoken/kernel/triton/spec_sampling.py`, `engine/spec_sample.py`, `tests/kernels/test_spec_sampling.py` | new, (above), new | `FREETOKEN_SAMPLE_KERNELS`: a verify step's speculative sampling and a draft's draw on the candidates in one Triton kernel each, torch's `exp`, `log`, softmax, sum and cumsum orders on gfx1100 written out |
| `python/freetoken/distributed/split.py`, `layers/embedding.py`, `models/qwen4_exp/model.py`, `models/qwen4_exp/weight.py`, `kernel/triton/int8_gemv.py`, `tests/layers/test_lm_head_split.py` | 16/0, (above), 1/0, 7/0, 18/3, new | `FREETOKEN_LMHEAD_SPLIT`: qwen4_exp's LM head rows follow `FREETOKEN_TP_SPLIT`; any shard height takes the head's int8 GEMV tiles |
| `python/freetoken/engine/graph.py` | 6/3 | the graphs' mrope positions in a flat buffer, a contiguous `[3, rows]` view per shape |
| `python/freetoken/models/qwen4_exp/ple.py`, `models/qwen4_exp/ple_disk.py`, `tests/models/qwen4_exp/test_ple_disk.py` | 6/1, 3/0, 17/0 | a PLE table that stages its rows from the host (the disk store) gets uninitialized row ids of the right shape: no n-gram hashing on the GPU |
| `python/freetoken/kernel/triton/moe_router.py`, `tests/kernels/test_router_keys.py` | 53/13, new | `FREETOKEN_ROUTER_KEYS`: the router's top-k picks each expert with one reduction of (value, id) keys and computes its weight with the softmax's operations; the pick loop is no longer unrolled |
| `python/freetoken/kernel/host_allreduce.py`, `kernel/csrc/jit/host_allreduce.cuh` | 10/2, 51/14 | `FREETOKEN_HOST_ALLREDUCE_AHEAD`: a thread loads four of the peer's chunks before summing any, in 16-byte loads on uncached pages |
| `python/freetoken/kernel/triton/spec_glue.py` | 14/4 | `FREETOKEN_SPEC_ROLLBACK_SKIP`: the rollback copy of a request that kept every row exits instead of writing the padding slot |

## A decode step's waits and launches: the PLE rows ahead, wider programs, the missing experts read in the GEMVs (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/qwen4_exp/ple_disk.py`, `engine/engine.py`, `tests/models/qwen4_exp/test_ple_disk.py` | 146/1, 16/0, 41/0 | `FREETOKEN_PLE_DRAFT_READS`: a thread reads the next decode step's PLE rows into the decode store's RAM cache as the verify step's kept tokens and each draft reach the host; the fill joins it |
| `python/freetoken/kernel/csrc/jit/store.cu`, `kernel/store.py`, `kernel/aot.py`, `models/qwen4_exp/attention.py`, `tests/kernels/test_jit_index_store.py` | 16/8, 9/1, 3/3, 13/3, 19/0 | the K/V store takes k and v with their own row strides (v no longer copied contiguous); the JIT module renamed (its cache keys on the wrapper) |
| `python/freetoken/kernel/triton/qsa/compress.py`, `qsa/attend.py`, `qsa/__init__.py`, `attention/qsa_sparse.py`, `tests/kernels/test_qsa_fused_writes.py`, `test_qsa_fused_gate.py`, `tests/models/qwen4_exp/common.py` | 182/1, 31/6, 2/1, 48/22, new, new, 2/2 | `FREETOKEN_QSA_FUSED_WRITES`: the index keys' and queries' norm and rope and the ring's store in one launch; `FREETOKEN_QSA_FUSED_GATE`: the output gate in the sparse attention's split merge |
| `python/freetoken/kernel/triton/exl3.py`, `tests/kernels/test_exl3_rotate_blocks.py` | 185/40, new | `FREETOKEN_EXL3_ROTATE_BLOCKS`, `FREETOKEN_EXL3_VEC_WARPS`: the decode rotation five 128-blocks a program, it and the mid step at 2 warps |
| `python/freetoken/kernel/triton/exl3.py`, `kernel/triton/route_groups.py`, `moe/fused_exl3.py`, `tests/kernels/test_exl3_shared_routes.py` | (above), new, 22/5, new | `FREETOKEN_EXL3_SHARED_ROUTES`: the decode GEMV gives the routes of one slot one program (up to four), each tile decoded once; the input rotation writes which program takes which routes |
| `python/freetoken/moe/offload_cache.py`, `layers/moe.py`, `layers/quantization/moe/base.py`, `moe/exl3.py`, `moe/nvfp4.py`, `kernel/triton/nvfp4_fused_moe.py`, `kernel/nvfp4_moe.py`, `moe/fused_nvfp4.py`, `tests/kernels/test_exl3_miss_reads.py`, `test_nvfp4_miss_reads.py` | 31/0, 10/2, 3/0, 4/1, 4/1, 192/0, 70/1, 35/10, new, new | `FREETOKEN_MOE_MISS_READS`: the decode GEMVs read the slots the cache fills this step from the host bank (the step's copy plan) and write them on the way; the cache copies the other banks only. `FREETOKEN_NVFP4_ACT_IN_GEMV`: SiLU in NVFP4's gate \| up GEMV |
| `python/freetoken/moe/host_banks.py` | 21/1 | `FREETOKEN_BANK_COARSE`: the pinned expert banks registered coarse-grained on ROCm |
| `python/freetoken/kernel/triton/dense_gemv.py`, `kernel/triton/int8_gemv.py`, `tests/kernels/test_gemv_shared_tiles.py`, `tests/kernels/test_nvfp4_act_in_gemv.py`, `tests/layers/test_int8_weight_only.py` | 38/7, 27/2, new, new, 1/1 | `FREETOKEN_GEMV_SHARED_TILES`: the router's bf16 GEMV loads a tile once for a verify step's rows; `FREETOKEN_INT8_ACT_PAIR4`: the shared expert's gate \| up and SiLU in one launch at 3-4 rows |
| `python/freetoken/engine/sample.py` | 21/9 | `FREETOKEN_SAMPLE_ARGS_REUSE`: the sampling parameters' device tensors reused while they do not change |
| `python/freetoken/server/api_server.py`, `tests/server/test_sigterm_exit.py` | 29/1, new | on SIGTERM the API server reaps its workers and runs multiprocessing's cleanup before dying of the signal (no semaphores left in `/dev/shm`) |
| `rdna3/tests/host_allreduce_check.py` | 27/1 | per-size timings of the host all-reduce in a CUDA graph |

## A decode step's launches, again: the inputs in one copy, the admission with its copy, the norms with the rope, the router with the shared expert (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/engine/step_inputs.py`, `kernel/triton/step_inputs.py`, `scheduler/scheduler.py`, `engine/graph.py`, `attention/qsa_sparse.py`, `tests/kernels/test_step_inputs.py` | new, new, 34/2, 3/2, 9/0, new | `FREETOKEN_STEP_INPUTS`: a graph decode step's inputs staged in one pinned buffer, one copy and one kernel write the graph's input buffers and the QSA block table (the graph's `copy_from` and the QSA restage skipped); `FREETOKEN_DECODE_INTERLEAVE_LONG`: the interleaved decode steps only after a chunk that leaves prompt to read |
| `python/freetoken/kernel/triton/ensure_copy.py`, `moe/offload_cache.py`, `layers/moe.py`, `tests/kernels/test_moe_ensure_copy.py` | new, 21/0, 2/2, new | `FREETOKEN_MOE_ENSURE_COPY`: flashlib's LRU admission and the small banks' copy in one launch |
| `python/freetoken/kernel/triton/qk_norm_rope.py`, `models/qwen4_exp/attention.py`, `layers/rotary.py`, `layers/norm.py`, `tests/kernels/test_qk_norm_rope.py` | new, 20/4, 6/0, 1/0, new | `FREETOKEN_QK_NORM_ROPE`: the q / k norms and the rope in one launch |
| `python/freetoken/kernel/triton/router_shared.py`, `kernel/triton/dense_gemv.py`, `kernel/triton/int8_gemv.py`, `kernel/triton/moe_router.py`, `models/qwen4_exp/moe.py`, `models/qwen3_5_moe/moe.py`, `tests/kernels/test_router_shared.py` | new, 11/2, 18/3, 11/1, 52/5, 15/7, new | `FREETOKEN_ROUTER_SHARED`: the router GEMV with the shared expert's gate \| up, the shared down projection with the router's top-k, one launch each (the kernels' program bodies callable) |
| `python/freetoken/kernel/triton/spec_glue.py`, `tests/kernels/test_decode_glue.py` | 8/7, 18/0 | the chained guesses' page-table rows read with their stride (a second request's guesses wrote at the first one's rows) |
| `python/freetoken/models/qwen4_exp/ple.py`, `scheduler/cache.py`, `engine/engine.py` | 9/4, 2/1, 5/2 | the decode PLE metadata reuses the GDN indptr, skips the placeholder restore and an unused arange; no copy of an unchanged free-page list; a draft's draws used as they are when no row is padded |
| `tests/models/qwen4_exp/test_qsa_backend.py`, `test_qsa_kernels.py`, `tests/engine/test_cache_budget.py`, `tests/moe/test_offload.py` | 18/1, 5/2, 6/2, 5/1 | tests that failed on ROCm: the toy projections a row at a time, the top-k reference's ties toward the lowest column, the Triton backend named instead of flashinfer's |

## On upstream up to `ba31db2`

Line counts here are each file's whole difference from `ba31db2` (the sections above included).

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/qwen4_exp/weight.py`, `tests/models/qwen4_exp/test_weight.py` | 414/21, 34/0 | qwen4_exp reads the safetensors files beside the index as well as the shards it names: upstream's loader takes the index's list alone (`0bf7dbb`), and the EXL3 checkpoints keep the n-gram hash constants and the MTP head's mixer in files the index does not name |
| `python/freetoken/moe/offload_kernels.py` | 143/18 | the hybrid ensure kernel takes upstream's fetch cap, rounding modes (`FREETOKEN_HYBRID_FETCH_ROUND`) and memory scan of a pool past 8192 slots (`161ffa5`, `c5b5b72`) on this tree's vector route reads and hit stamps, with upstream's barrier between the route loads and stores (a warp could read a route already rewritten) |
| `python/freetoken/kernel/triton/moe_router.py`, `kernel/triton/router_shared.py` | 70/15, 121/0 | the router body `FREETOKEN_ROUTER_SHARED` reuses takes upstream's sigmoid and grouped routing (`19a60a5`); the (value, id) keys stay on the softmax path, whose operations are unchanged |
| `python/freetoken/kernel/row_store.py`, `models/qwen4_exp/ple_disk.py`, `tests/models/qwen4_exp/test_ple_disk.py` | 39/2, 435/96, 121/0 | upstream's HIP wait-sync (`32056cf`: HIP's memops, a signal-memory flag, a capture probe) with this tree's replayed-wait check after its probe; a graph decode step's fill runs on a thread started before the launch, as upstream's does on HIP, but with this tree's fill (upstream's reads one row a request: the verify rows and the draft reads need this tree's), `FREETOKEN_PLE_FILL_THREAD`; upstream's test of a 16,384-kernel graph behind the wait hangs with the fill after the launch |
| `tests/moe/test_offload.py` | 6/1 | the Triton attention backend named on ROCm; upstream's pin-probe test also stubs the coarse-grained bank registration (`FREETOKEN_BANK_COARSE`) |

## The drafts over the Latin-script vocabulary, EXL3's codebook in fp16, a bounded stop (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/layers/draft_vocab.py`, `kernel/triton/vocab_topk.py`, `engine/engine.py`, `tests/kernels/test_vocab_topk.py`, `tests/layers/test_draft_vocab.py` | new, 23/10, 31/8, 50/0, new | `FREETOKEN_DRAFT_VOCAB`: the MTP head's decode drafts scored over part of the vocabulary (`latin`: the Latin-script tokens and the added ones, from `tokenizer.json`), the rows split over the ranks as the LM head's and gathered once at start; the candidates' kernels map their columns to the token ids |
| `python/freetoken/kernel/triton/exl3.py`, `tests/kernels/test_exl3_codebook.py` | 21/1, new | `FREETOKEN_EXL3_FAST_MUL1`: the `mul1` codebook's affine map as one fp16 fma on the byte sum's fp16 bits (the same value for each state, one ALU instruction fewer a weight in the decode GEMV); `FREETOKEN_EXL3_ALIGNBIT`: a trellis window's funnel shift as one `v_alignbit_b32` |
| `python/freetoken/server/api_server.py`, `tests/server/test_sigterm_exit.py`, `tests/server/test_backend_death_exit.py` | 31/15, 62/0, 12/2 | `FREETOKEN_STOP_GRACE_S`: a stopping server cancels its open streams after 5 s (uvicorn waits for them without a limit by default); the exit of a server whose backend died releases its multiprocessing semaphores, as a stop does |

## A long read's all-reduces by the copy engines, the sparse attention's next rows ahead (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/dma_allreduce.py`, `distributed/impl.py`, `rdna3/profiles/two-cards.env`, `rdna3/tests/dma_allreduce_check.py`, `tests/engine/test_dma_allreduce_route.py` | new, 23/6, new, new, new | `FREETOKEN_DMA_ALLREDUCE` (on for the XTX + XT): a two-rank all-reduce of 20 MiB or more through a shared pinned host region, moved by the copy engines in pieces flagged from the streams (`hipStreamWriteValue64` / `hipStreamWaitValue64`), each rank adding the other's pieces to its own: RCCL's additions, every call issued on the caller's thread |
| `python/freetoken/kernel/triton/qsa/attend.py`, `attention/qsa_sparse.py`, `tests/kernels/test_prefill_warps.py` | 78/27, 1/0, 53/2 | the sparse attention's prefill profile (over 512 rows) on ROCm: one pipeline stage, 4 warps, each tile looking up the next tile's selected rows while it computes (`FREETOKEN_QSA_PREFILL_STAGES` / `_WARPS` / `_PREFETCH`); the decode profile over host K/V at one stage (`FREETOKEN_QSA_DECODE_HOST_STAGES`) |
| `python/freetoken/kernel/triton/qsa/score.py` | 10/2 | the 16-row scoring kernel at one stage and 16 tiles a program on ROCm (`FREETOKEN_QSA_SCORE_ROWS_STAGES` / `_TILES`) |

## The int8 decode GEMVs in HIP with the Triton kernels' sums (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/jit/int8_gemv_exact.cuh`, `kernel/int8_gemv_exact.py`, `kernel/triton/int8_gemv.py`, `layers/quantization/int8_weight_only.py`, `tests/kernels/test_int8_gemv_exact.py` | new, new, 29/0, 12/1, new | `FREETOKEN_INT8_EXACT_GEMV` (on by default on ROCm): four int8 decode GEMV tiles at 1-8 rows (the GDN projections and the attention output from 2 rows and the draft head at one, attention qkv, the hyper-connections' down projection with `hc_silu`, their up projection with the stream mix) as HIP kernels adding in the Triton kernels' order, the module built at load |

## Missing experts read whole, the cache's admission (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/nvfp4_fused_moe.py`, `kernel/nvfp4_moe.py`, `moe/fused_nvfp4.py`, `layers/quantization/moe/nvfp4.py`, `tests/kernels/test_nvfp4_miss_reads.py` | 66/2, 33/7, 7/4, 9/2, 25/16 | `FREETOKEN_NVFP4_MISS_BULK`: a decode GEMV program whose slot is being filled copies its rows from the host bank into the slot in contiguous spans (the scales as 4-byte words), then reads the slot; `FREETOKEN_NVFP4_MISS_GLOBALS`: the global scales' rows too, the cache's admission copying nothing for NVFP4; the tests both ways |
| `python/freetoken/kernel/triton/exl3.py`, `moe/fused_exl3.py`, `tests/kernels/test_exl3_miss_reads.py` | 37/6, 5/2, 14/6 | `FREETOKEN_EXL3_MISS_BULK`: the same for the trellis GEMVs from two rows a step, a K row of a program's tiles at a time; the tests both ways |
| `python/freetoken/kernel/triton/ensure_copy.py`, `tests/kernels/test_moe_ensure_copy.py` | 102/31, 88/3 | `FREETOKEN_MOE_ENSURE_COPIERS`: the admission's copier programs in slices of the misses; `FREETOKEN_MOE_ENSURE_STRIPES`: the victims in one pass, each miss the oldest slot of its stripe of the pool; `FREETOKEN_MOE_HIT_BONUS`: the slots a call finds stamped 480 calls ahead (Phase 1 of flashlib's `lru_ensure` copied with that stamp); the tests: exact against flashlib with neither, a consistent cache and each stripe's oldest victim with them |
| `python/freetoken/moe/offload_kernels.py`, `tests/moe/test_prefill_cached.py` | 5/3, 47/0 | the short-prefill planner and the hybrid admission take only the slots stamped by their own call as theirs (they took any stamp at or past the clock: with the hit bonus a prefill could run short of victims and give away a slot it routes); the test plans a prefill over slots all stamped ahead |

## The decode's K/V rows kept in VRAM, the indexer's top-k at 16 warps (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/qsa/attend.py`, `kvcache/qsa_pool.py`, `attention/qsa_sparse.py`, `tests/kernels/test_qsa_kv_host.py` | 205/25, 36/0, 44/1, 188/0 | `FREETOKEN_QSA_DECODE_CACHE` (on with `FREETOKEN_QSA_KV_HOST`): a decode call's sparse attention first copies into VRAM slots the K/V rows of the tokens it selects that no slot holds yet (each token once a request, slots of a layer shared by the requests and reused by a clock hand, skipping those the call reads), then reads a token from its slot when the slot's tag names it and the physical page its table points to, else across PCIe; the slots and maps carved out of the prefill staging buffer, the tags cleared by every prefill, carved anew after a runtime rebuild of the pool; the tests: the uncached bits over calls, a request slot handed over, a CUDA graph, a slab past 2 GB, a page the table points elsewhere |
| `python/freetoken/kernel/triton/qsa/topk.py` | 11/3 | `FREETOKEN_QSA_TOPK_DECODE_WARPS`: the split path's programs at 16 warps for up to 16 rows |
| `tests/kernels/test_vocab_topk.py` | 3/2 | the draft head's test sets the TP info only when no earlier test of the session did (it failed in a whole-suite run) |

## The router in HIP, a decode step's rows scored together, the MoE epilogue in the routes' kernels, lane moves by DPP (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/jit/router_shared_exact.cuh`, `kernel/router_shared_exact.py`, `kernel/triton/router_shared.py`, `tests/kernels/test_router_shared_exact.py` | new (448), new (31), 13/4, new (46) | `FREETOKEN_ROUTER_SHARED_HIP`: the router \| shared gate-up launch at 1-4 rows as a HIP kernel with the Triton kernel's sums (its K-blocked and one-pass gate \| up tiles); on request one block a row also computes the shared expert's gate with the epilogue's 16-warp sums |
| `python/freetoken/kernel/triton/exl3.py`, `moe/fused_exl3.py`, `models/qwen4_exp/moe.py`, `tests/kernels/test_exl3_decode_epilogue.py` | 16/2, 10/1, 19/4, new (47) | `FREETOKEN_EXL3_DECODE_EPILOGUE`: an EXL3 decode layer's epilogue in the kernel that sums its routes, the gate from the router launch |
| `python/freetoken/kernel/triton/nvfp4_fused_moe.py`, `kernel/nvfp4_moe.py`, `moe/fused_nvfp4.py`, `models/qwen4_exp/moe.py`, `tests/kernels/test_nvfp4_decode_epilogue.py` | 32/0, 29/2, 13/0, 6/0, new (80) | `FREETOKEN_NVFP4_DECODE_EPILOGUE`: the NVFP4 decode down GEMV's last program of a token over a row block (an atomic counter) adds the routes and applies the epilogue, the gate from the HIP router launch |
| `python/freetoken/kernel/triton/qsa/score.py`, `tests/kernels/test_qsa_score_rows.py` | 16/0, 4/1 | `FREETOKEN_QSA_SCORE_DECODE_ROWS`: a decode step's rows of one request scored by the multi-row kernel |
| `python/freetoken/kernel/csrc/jit/int8_gemv_exact.cuh`, `kernel/int8_gemv_exact.py` | 36/27, 1/1 | the HIP int8 GEMVs' lane sums by DPP row moves and `permlanex16` instead of `__shfl_xor` |

## Fewer launches: the selection's expansion, the K/V store, the candidates' gather, the PLE gate, the combine in the all-reduce, the MoE layer's launches at 5-8 rows, the MTP head's combines, the hyper-connection's two projections at 6-8 rows (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/triton/qsa/expand.py`, `kernel/triton/qsa/topk.py`, `attention/qsa_sparse.py`, `tests/kernels/test_qsa_topk_expand.py` | 36/8, 74/10, 14/15, new (50) | `FREETOKEN_QSA_TOPK_EXPAND`: the program that emits a row's top-k blocks (the merge, or the one-program kernel) also expands them into the row's token indices (the expand kernel's code, shared); `FREETOKEN_QSA_TOPK_DECODE_WARPS` at 32 |
| `python/freetoken/kernel/triton/qk_norm_rope.py`, `models/qwen4_exp/attention.py`, `attention/qsa_sparse.py`, `tests/kernels/test_qk_norm_rope.py` | 25/4, 32/5, (above), 38/0 | `FREETOKEN_QK_STORE_KV`: the k heads' programs of the norms + rope launch copy k and v into the K/V cache; the backend skips its store |
| `python/freetoken/kernel/csrc/jit/host_allreduce.cuh`, `kernel/host_allreduce.py`, `distributed/impl.py`, `models/qwen4_exp/model.py`, `tests/kernels/test_host_allreduce_two_ranks.py` | 295/2, 34/2, 15/0, 36/7, new (131) | `FREETOKEN_HOST_ALLGATHER`: small all-gathers through the host all-reduce's slots; `FREETOKEN_HOST_AR_HC_COMBINE`: a decode block's closing all-reduce also runs the hyper-connection's combine + RMSNorm (the all-reduce body shared by both kernels) |
| `python/freetoken/kernel/triton/ple_gate.py`, `models/qwen4_exp/ple.py`, `tests/kernels/test_ple_gate.py` | new (55), 13/3, new (44) | `FREETOKEN_PLE_GATE_FUSED`: the PLE gate's eight bf16 ops in one kernel, checked on every bf16 input |
| `python/freetoken/kernel/triton/router_shared.py`, `kernel/csrc/jit/router_shared_exact.cuh`, `kernel/router_shared_exact.py`, `models/qwen4_exp/moe.py`, `tests/kernels/test_router_shared.py`, `tests/kernels/test_router_shared_exact.py`, `tests/kernels/test_exl3_decode_epilogue.py`, `tests/kernels/test_nvfp4_decode_epilogue.py` | 36/15, 41/14, 3/3, 2/1, 10/5, 3/3, 2/2, 2/2 | `FREETOKEN_ROUTER_SHARED` and `FREETOKEN_ROUTER_SHARED_HIP` at 5-8 rows (two to four requests): the K-blocked gate \| up in two groups of rows, the HIP kernel's input rows four at a time; hence the decode epilogues there too |
| `python/freetoken/models/qwen4_exp/mtp_head.py` | 13/0 | the MTP head's two combines with the next norm (`FREETOKEN_FUSED_HC_NORM`), in the blocks' closing all-reduces (`FREETOKEN_HOST_AR_HC_COMBINE`), as in the layers |
| `python/freetoken/kernel/csrc/jit/int8_gemv_exact.cuh`, `kernel/int8_gemv_exact.py`, `kernel/triton/int8_gemv.py`, `models/qwen4_exp/hc.py`, `tests/kernels/test_int8_gemv_exact.py` | 254/13, 15/2, 23/1, 26/3, 59/4 | `FREETOKEN_HC_DOWN_MIX`: at 6-8 rows the hyper-connection's down GEMV and its up GEMV mixed into the streams in one launch (the down blocks count their columns done, the mix blocks load their weights then wait for the count; the down column a device function shared with the standalone kernel, the standalone mix kernels unchanged) |

## On upstream up to `e5856ac`

Line counts here are each file's whole difference from `e5856ac` (the sections above included). Upstream added
speculative decoding with a verify phase (`c2c3e82`, `e328cf6`) and an MTP draft for Qwen3.8-Flash-Next (`dacac5f`, one
GPU); this tree's MTP decoding stays the profiles' and the two are exclusive.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/engine/engine.py` | 742/18 | `--speculative-algorithm` refused beside `FREETOKEN_SPEC_VERIFY_M`; the CPU MoE executor's IO rows sized for the larger of both methods' rows; upstream's `forward_logits` with this tree's step timer, profiler and expert-cache health read; the LM head's local decode logits (`FREETOKEN_SPARSE_LOGITS`) set before every capture |
| `python/freetoken/engine/graph.py` | 128/39 | upstream's generalized runner (a forward callable, a phase, rows per request, its outputs) capturing spec_decode's row counts on the decode family, one graph per (batch size, rows); its capture buffer keeps the GatedDeltaNet slots and indptrs the step-inputs kernel writes (upstream moved them into `LinearAttnBackend`); a spec_decode verify step's output per padded request |
| `python/freetoken/spec_decode.py`, `attention/linear.py`, `attention/qsa_sparse.py` | 322/0, 20/7, 177/54 | `rows_of` reads a verify batch's `rows_per_req` (its requests' rows when a test batch has none); the decode and verify GDN metadata take the slots the scheduler staged (from the requests otherwise); the QSA graph buffers for every row count of both methods |
| `python/freetoken/scheduler/scheduler.py`, `scheduler/cache.py`, `core.py` | 181/10, 116/6, 9/0 | a spec_decode verify step's kept tokens committed by upstream's `_commit_tokens`, one message a request a step, with the per-request timings and draft counts; the sampling arguments built before any widening; the finish donation keeps upstream's lookahead keys and this tree's state-ahead guard; upstream's `rollback_tail` lowers `alloc_len`, so the pages it returns are allocated again; `Batch` keeps `linear_table_idx`, which upstream dropped |
| `python/freetoken/kvcache/__init__.py`, `kvcache/qsa_pool.py` | 11/2, 183/3 | the QSA index-key ring sized for the larger of spec_decode's verify rows and `decode_rows_per_req` (upstream now passes its size, which left spec_decode's rows out) |
| `python/freetoken/layers/linear_attn/gdn.py` | 382/49 | upstream's shared GatedDeltaNet op (`d043fb6`) is this tree's (tensor-parallel, the prefill in blocks, the all-reduce overlap, the rollback buffers) with upstream's verify branch; the decode and chunk helpers once in `models/qwen3_5_moe/gdn_kernels.py` |
| `python/freetoken/kernel/triton/causal_conv1d_triton.py` | 103/0 | the conv update kernel carries both the rollback snapshots and upstream's verify windows |
| `python/freetoken/layers/embedding.py` | 125/6 | upstream's `logits()` keeps a decode step's logits local under `FREETOKEN_SPARSE_LOGITS` |
| `python/freetoken/models/qwen4_exp/mtp_head.py` | 138/0 | this tree's MTP head, formerly `mtp.py` (upstream's draft took the name) |
| `python/freetoken/models/qwen4_exp/model.py`, `ple.py`, `ple_disk.py` | 130/7, 250/13, 467/96 | the fused hyper-connection loop with upstream's verify stash and feature export; the PLE verify conv beside the spec_decode rows; the disk table's fill reads a verify step's rows on this tree's fill thread |
| `python/freetoken/moe/cpu_executor.py`, `tests/moe/test_cpu_moe.py`, `tests/moe/test_cpu_moe_fp8_block.py` | 156/10, 67/0, 4/1 | on ROCm the copies around the doorbell and the hybrid layer's in-kernel flags stay, where upstream enables its kernel IO (`9cacd08`; `FREETOKEN_CPU_MOE_KERNEL_IO_ROCM=1`); upstream's graph IO probe kept; its tests that expect the kernel IO on ROCm skip without it, and the graph test of the FP8 block skips on a ROCm build without a GPU instead of failing |
| `tests/layers/test_gdn_spec_rows.py`, `tests/scheduler/test_scheduler_status.py`, `tests/tokenizer/test_detokenize_multi_token.py` | new, 11/0, new | the verify-row GDN tests on upstream's GDN test harness; the status and detokenizer tests on upstream's `generated` count and token lists |
| `tests/kvcache/test_qsa_pool.py`, `tests/layers/test_lm_head_dump.py` | 15/1, new | the ring sized for both methods' rows; a decode step's LM head logits local under `FREETOKEN_SPARSE_LOGITS` (fails on the unresolved merge) |
| `tests/models/qwen4_exp/test_tp_shard.py`, `test_tp_uneven.py`, `tests/scheduler/test_gdn_boundary_carry.py` | new | on upstream's signatures (`_linear_local_dims`' k heads, `_build_track_metadata`'s conv width, the engine's draft budget) |
| `Dockerfile.rdna3` | (this repository's) | the content check reads the GatedDeltaNet op at its new path |

## On upstream up to `c84946b`

Line counts here are each file's whole difference from `c84946b` (the sections above included). Upstream added quantized
K/V rows (`--kv-cache-dtype`, `27740fe`), DFlash 2 drafts (`08cee44`, `1ba3e71`), `--online-quant` (`56e7f3a`) and its
own grouping of the CPU expert executor's routes by expert (`5209c8c`, `c84946b`).

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp`, `format.h` | 110/7, 19/0 | on upstream's work items for the routes the CPU computes and its grouping by expert, which replaces this tree's: `FREETOKEN_CPU_MOE_GROUP=0` turns upstream's off; a format that runs its tasks whole (EXL3) still gets its own groups and every row's input prepared; the in-kernel flags and `FREETOKEN_CPU_MOE_ROUTE_STATS` as before |
| `python/freetoken/kvcache/mha_pool.py`, `kvcache/base.py`, `kvcache/__init__.py`, `kvcache/host_kv_pool.py` | 16/10, 13/2, 11/2, 349/0 | upstream's `_alloc` (quantized rows and their scales) allocates compute-dtype K/V through this tree's `_new_kv_buffer` (host-mapped for QSA) and frees through `release_cached_vram`; the per-token cost takes upstream's format and this tree's local heads; the RAM tier refuses a pool of quantized rows (it does not copy their scales) |
| `python/freetoken/kvcache/qsa_pool.py`, `kernel/triton/qsa/attend.py`, `attention/qsa_sparse.py`, `attention/__init__.py`, `server/args.py` | 188/5, 369/92, 177/57, 1/1, 18/3 | the QSA pool, backend and attend kernel refuse `--kv-cache-dtype` rows: this tree's kernels (K/V in host RAM, the decode K/V cache, the stores fused into the q/k launch) read compute-dtype K/V, or `FREETOKEN_QSA_KV_INT8`'s; upstream's second LDS clamp sized with q's itemsize, as upstream's now is |
| `python/freetoken/engine/engine.py`, `engine/graph.py`, `attention/linear.py` | 782/22, 141/41, 26/10 | `--speculative-algorithm` with a proposer's per-request states refuses `FREETOKEN_GDN_SNAP_HOST` (the proposer copies their track snapshots by slot id on the device tensors); upstream's capture on the dummy page in this tree's capture buffer; the track metadata carries upstream's live slots beside this tree's track rows |
| `python/freetoken/models/qwen4_exp/model.py`, `layers/embedding.py`, `layers/quantization/int8_weight_only.py` | 136/10, 127/8, 238/0 | a draft that reads layer outputs (DFlash) gets them from the plain per-layer loop, the fused hyper-connection loop otherwise; upstream's kept-rows head beside the local decode logits; the int8 method carries upstream's `online` flag |
| `tests/models/qwen4_exp/test_qsa_kernels.py`, `tests/kvcache/test_kv_cache_rebuild.py` | 38/6, 5/1 | upstream's quantized-K/V tests skip on QSA; a test that the QSA attend kernel and pool refuse those rows |

## On upstream up to `173469a`

Line counts here are each file's whole difference from `173469a` (the sections above included). Upstream added Inkling
2 mini (`42ccacd`), MXFP8 expert kernels (`3cdcc80`), DSpark drafts (`aadcbf2`) and `ft bench serve` (`bd210ed`).

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/cpu_moe/common.h`, `cpu_moe_ext.cpp`, `format.h`, `moe/cpu_executor.py`, `tests/moe/test_cpu_moe_situ.py` | 5/0, 117/10, 27/0, 169/12, new | ERNIE 5.5 Flash's `situ` activation is id 6, after upstream's `softcap_swiglu` (5); the EXL3 format registered beside upstream's MXFP8 one |
| `python/freetoken/moe/offload_kernels.py` | 150/24 | the hybrid ensure kernel keeps its 16-wide loops over the routes where upstream compares `tl.histogram` counts (`e4fce0d`; Triton 3.8 folds that to false on ROCm), with upstream's recency score computed only when a fetch happens |
| `python/freetoken/moe/fused_nvfp4.py` | 169/26 | upstream's shared buffer for the gate_up and down outputs (`a7a8236`) on this tree's tiles, tail tiles and token blocks; the result is a new tensor, where upstream overwrites its input |
| `python/freetoken/engine/engine.py`, `layers/moe.py`, `scheduler/cache.py`, `layers/quantization/configs/__init__.py`, `moe/legacy_format.py` | 782/22, 178/10, 199/12, 4/3, 1/0 | the uneven split's cache plan with upstream's per-format slot floor; the prefill through the slot cache before upstream's prefill step; the pages a verify step allocated ahead beside upstream's window tiers; the EXL3 names beside Inkling 2's and MXFP8's |
| `tests/scheduler/test_io_relay_handshake.py` | new | on upstream's `distributed_timeout`; without this tree's handshake the first send now waits for a late subscriber (upstream's `a15ddda`) instead of being lost |

## The states a verify step keeps for its rollback in one flat buffer, a sampled step's token sync without RCCL (bit-exact)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/layers/linear_attn/gdn.py`, `spec_decode.py`, `engine/graph.py` | 26/17, 6/3, 4/3 | the GatedDeltaNet states a verify step keeps (after each row but the last) in one flat buffer, request b's state after row j of a step of m rows at b (m - 1) + j: the 6 states a step keeps at most with `FREETOKEN_SPEC_BS_MAX=4` and `FREETOKEN_SPEC_BS_DEEP=2` (two requests x 3 rows, four x 1) where requests x (rows - 1) held 12, i.e. 364 MiB less on the 7900 XTX and 283 on the XT; a rollback target may lay its snapshots out by the step's rows (`RollbackTarget.by_rows`); the eager forwards before the captures include the shape that keeps the most states |
| `tests/layers/test_gdn_spec_rows.py`, `tests/kernels/test_decode_glue.py`, `tests/test_spec_decode.py`, `tests/engine/test_graph_sizing.py` | 46/0, 36/0, 18/0, 4/3 | the states after a rollback from 2-4 rows of 1-4 requests are those of single-row steps (the kernel's copy and the torch one; `FREETOKEN_SPEC_VERIFY_M=4` to run them); the copy laid out by the step's rows; the sizing shapes |
| `python/freetoken/engine/graph.py`, `engine/engine.py`, `tests/engine/test_graph_sizing.py` | 11/1, 1/0, 8/1 | a server started for fewer requests than its profile's `FREETOKEN_SPEC_BS_MAX` (`--max-running-requests 3 --cuda-graph-max-bs 3` under `xtx-xt-4x262k`) verifies up to its own count instead of refusing to start: the check counts the requests the scheduler runs at once (`verify_requests`) |
| `python/freetoken/distributed/impl.py`, `engine/engine.py`, `tests/kernels/test_host_allreduce_two_ranks.py` | 19/0, 12/4, 24/1 | the broadcasts of rank 0's sampled tokens, kept counts and drafts after a sampled step (`FREETOKEN_TP_SYNC_TOKENS`) go through the host all-gather's slots when the host all-reduce is on (`DistributedCommunicator.broadcast`), rank 1 keeping rank 0's half, instead of RCCL's broadcast (13 µs of host time a call against 43-51) |
| `rdna3/profiles/two-cards.env`, `rdna3/serve.sh`, `tests/rdna3/test_serve_sh.py` | new | the freed VRAM goes to the expert cache: `--memory-ratio 0.81` (NVFP4, 3 contexts: 9,246 slots instead of 9,077) and a settings key `EXL3_RATIO`, `serve.sh`'s ratio for an EXL3 checkpoint on two cards (0.78 here, 0.77 without it: 11,647 slots instead of 11,437 at 3.05 bpw), both with lower VRAM peaks than before |

## Serving without RCCL: mid-size all-reduces and broadcasts through host memory (bit-exact, off by default)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/csrc/jit/host_allreduce.cuh`, `kernel/host_allreduce.py` | 225/0, 65/2 | `FREETOKEN_HOST_ALLREDUCE_MID_MB`: four mid slots in the shared region; an all-reduce above the small slots goes by pieces (`host_mid_step_kernel`: add the peer's piece while copying the next one; the one-block kernel on no element as the handshake between two launches), a broadcast by bytes (`host_mid_copy_kernel`, `host_mid_fetch_kernel`) |
| `python/freetoken/distributed/impl.py`, `engine/engine.py` | 60/0, 22/6 | `FREETOKEN_NO_RCCL`: the default process group is the CPU one, the host-staged communicator routes small / copy-engine / mid all-reduces and gather / mid broadcasts, a CPU-staged implementation takes what is left, `agree()` settles a first-use agreement between the ranks on the CPU group |
| `python/freetoken/models/qwen4_exp/moe.py`, `layers/linear_attn/gdn.py`, `models/qwen4_exp/ple_disk.py` | 3/3, 3/4, 8/1 | the ranks' first-use agreements through `agree()`; a prefill's PLE rows broadcast through the communicator under `FREETOKEN_NO_RCCL` |
| `tests/kernels/test_host_allreduce_two_ranks.py`, `tests/engine/test_dma_allreduce_route.py` | 37/0, 24/0 | the mid slots' all-reduces and broadcasts on two GPUs (bits, sizes past a slot, every dtype by bytes); which path a size takes |

## The GatedDeltaNet states no request runs on in mapped RAM, the snapshot the prefix cache gives up (the same answers)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kvcache/linear_state_pool.py`, `engine/engine.py` | 100/6, 6/1 | `FREETOKEN_GDN_SNAP_HOST=1` (the profiles): beside its device slots (one a running request and the padding one) the pool holds host slots, pinned device-mapped memory (`kernel/host_mapped.py`) with ids after the device ones: `track_recurrent` / `track_conv` / `track_slot_state` give a prefill the tensor its chunk-boundary state goes to, `copy_from` and `slot_rows` take either kind of id, the slot counts and the bytes the cache plan prices follow (`_linear_pool_num_slots`, `_linear_pool_snap_slots`) |
| `python/freetoken/scheduler/cache.py`, `scheduler/prefill.py`, `scheduler/scheduler.py` | 89/12, 2/7, 2/1 | the scheduler's side: a request takes one device slot and its two track slots from the host ones (`reserve_state_slots`, `alloc_state_slots`), the cache gets a track slot as it did (no copy), a finished request's live state is copied to a host slot (`_donate_slot`) and its device slot returns to the pool, the RAM tier's promotion takes its snapshot slot there; `ensure_snap_slots` evicts for them |
| `python/freetoken/attention/linear.py`, `layers/linear_attn/gdn.py`, `models/qwen4_exp/ple.py`, `models/glm5_next/kda.py` | 5/3, 2/2, 20/4, 2/2 | a prefill's track writes (the recurrent and conv states, the PLE's conv history and n-gram context) go to the pool's track tensors, their rows counted from the first host slot |
| `python/freetoken/kvcache/host_kv_pool.py` | 10/4 | the RAM tier copies a snapshot to and from whichever slot holds it (`slot_rows`) |
| `python/freetoken/kvcache/hybrid_radix_cache.py` | 33/1 | `FREETOKEN_GDN_EVICT_CHEAP_TOKENS` (2048; 0 = upstream's order): `evict_mamba` gives up first, oldest first, the snapshots whose loss costs a returning request fewer tokens than that to read again (`_snapshot_costs`: the tokens since the snapshot above on the path), then the others least recently used first |
| `tests/scheduler/test_gdn_snap_host.py`, `tests/kvcache/test_host_kv_tier.py`, `tests/kvcache/radix/model.py`, `tests/kvcache/radix/test_hybrid_radix.py` | 248/0, 49/9, 14/1, 21/0 | the donation, restore, eviction, admission and rebuild paths with host slots (CPU: plain tensors) and on a GPU what a prefill's writes and the two copies leave in mapped memory; the RAM tier's lifecycle with the real pool in that mode; a conversation that waits keeps its snapshot while another takes turns (and loses it in upstream's order); the reference model's eviction check follows the rule |
| `rdna3/profiles/two-cards.env`, `one-card.env`, `rdna3/serve.sh`, `tests/rdna3/test_serve_sh.py` | new | the setting in the profiles; `serve.sh` counts its 2.2 GiB (0.8 on one card) of RAM (`--check`, the warning at start) and `--low-ram` drops it |

## Tensors read back after the int8 compaction, a wait after a release of VRAM, EXL3 on two identical cards

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/layers/quantization/int8_weight_only.py`, `models/qwen4_exp/ple.py`, `models/qwen4_exp/model.py` | 49/5, 17/0, 2/0 | after the compaction every device tensor is read back against its host copy (`_verify_copies`: copied again, then two clean read-backs a second apart, or the load stops); the PLE n-gram hash constants are checked before the row store is built (`check_hash_constants`) |
| `python/freetoken/utils/torch_utils.py`, `utils/__init__.py`, `engine/engine.py`, `engine/graph.py`, `kvcache/mha_pool.py`, `kvcache/linear_state_pool.py`, `layers/embedding.py`, `moe/offload_cache.py` | 37/0, 3/1, 2/2, 2/2, 2/2, 2/1, 2/2, 2/2 | `release_cached_vram` in place of `torch.cuda.empty_cache()`: it waits `FREETOKEN_VRAM_RELEASE_SETTLE` seconds when VRAM went back to the driver (unset: a second, once the read-back has seen a difference in this process) |
| `python/freetoken/distributed/split.py`, `models/qwen4_exp/moe.py`, `models/qwen4_exp/weight.py` | 63/11, 3/3, 14/5 | `FREETOKEN_TP_SPLIT_DENSE`: shares of their own for the GatedDeltaNet heads, the shared expert and the LM head (`tp_shares(dense=True)`, `shared_intermediate_partition`); `FREETOKEN_ATTN_RANK`: `attn_owner`, `attn_local_heads`, the loader gives the attention's tensors whole to the owner and none to the other ranks |
| `python/freetoken/models/qwen4_exp/attention.py`, `layers/linear.py`, `kvcache/base.py`, `kvcache/mha_pool.py`, `kvcache/qsa_pool.py` | 18/5, 3/1, 13/2, 3/1, 3/4 | under `FREETOKEN_ATTN_RANK` the owner builds the attention with every head (`LinearOProj(local_input_size=...)`), the other ranks add zeros to the all-reduce of its output; the K/V pools and their cost count the rank's own heads |
| `rdna3/serve.sh`, `rdna3/profiles/two-cards.env` | new | the automatic GPU choice keeps the cards of the architecture of the one with the most compute units (`pick_gpus`); an EXL3 checkpoint on two identical cards gets `FREETOKEN_TP_SPLIT=0.6` and `FREETOKEN_TP_SPLIT_DENSE=0.4` |
| `rdna3/tests/vram_release_check.py` | new | GPU check: fill a card, release, allocate again, copy from RAM, read back twice (torch only), or `--engine`: the engine's int8 conversion and compaction on a model of linears |
| `tests/layers/test_int8_weight_only.py`, `tests/utils/test_vram_release.py`, `tests/models/qwen4_exp/test_ple.py`, `tests/models/qwen4_exp/test_tp_uneven.py`, `tests/rdna3/test_serve_sh.py` | 37/0, new, 23/0, 51/0, 32/4 | the read-back (a copy made again, one that never holds, a late write), the settle time, damaged hash constants, the dense shares and the attention on one rank, an integrated GPU and EXL3 on an even-split profile on the fake machine |

## Qwen4-35B-A3B on the same profiles

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/register.py`, `kernel/aot_models.py`, `server/args.py` | 11/0, 10/0, 2/2 | `Qwen4MoeForConditionalGeneration` (model type `qwen4_moe`) registered on the Qwen3.8-Flash-Next model, its kernels in the ahead-of-time list, its tool-call and reasoning parsers those of Qwen3.8-Flash-Next |
| `python/freetoken/utils/hf.py`, `layers/draft_vocab.py` | 17/1, 3/2 | `tokenizer_file`: a checkpoint whose root has no `tokenizer.json` and that ships `tokenizer-compat/` is tokenized, and its chat template read, from that directory |
| `python/freetoken/kernel/csrc/jit/host_allreduce.cuh`, `kernel/host_allreduce.py` | 1/1, 1/1 | the stream combine inside the host-memory all-reduce takes stream widths from 1,032 (this model's is 2,048); the same text with it on and off |
| `rdna3/serve.sh`, `rdna3/download.sh` | 29/13, 5/3 | the checkpoint kind `nvfp4-35b` with its measured RAM figures on two cards and one (`--check`, the warning at start), the served name `qwen4-35b-a3b`; `download.sh qwen4-35b` |
| `tests/tokenizer/test_tokenizer_compat.py`, `tests/server/test_parser_auto_selection.py`, `tests/rdna3/test_serve_sh.py` | new, 7/0, 21/0 | the compat tokenizer and a root tokenizer that wins, the parsers picked for the architecture, the RAM lines and the served name on the fake machine |
| `python/freetoken/models/gguf/tokenizer.py`, `tests/models/test_gguf_qwen4_tokenizer.py` | 9/2, new | a GGUF whose pre-tokenizer is `qwen4` takes the release's split pattern and whole vocabulary words as they are, instead of the GPT-2 split an unknown name falls back to (17 % more tokens on a Python file); the same ids as `tokenizer-compat/` |
| `python/freetoken/engine/engine.py`, `tests/engine/test_spec_sample.py` | 25/6, 21/0 | a verify step under a presence or frequency penalty counts the drafts its rows have seen in one indexed add (no draft id read on the host) and keeps the candidates path, each rank penalizing its shard (`FREETOKEN_SPARSE_PENALTIES`); the same answers |
| `python/freetoken/server/generation.py`, `tests/server/test_think_budget.py` | 58/20, 39/1 | `FREETOKEN_THINK_LOOP` / `chat_template_kwargs.thinking_loop` (off by default): a thought that writes one line that many times is cut and resumed as the thinking budget does, with a note of its own |
| `python/freetoken/engine/vram_guard.py`, `engine/engine.py`, `scheduler/scheduler.py`, `server/generation.py`, `server/openai_api.py`, `server/anthropic_api.py`, `server/responses_api.py`, `tests/engine/test_vram_guard.py`, `tests/scheduler/test_prefill_vram_refuse.py`, `tests/server/test_insufficient_vram_reply.py` | new, 16/23, 67/1, 2/0, 5/3, 5/1, 3/0, new, new, new | `FREETOKEN_PREFILL_VRAM_GUARD`: the allocator's cap follows what lives outside torch on the card, a prefill chunk is sized by the room under it less what the CUDA graphs' pools hold (the ranks take the smallest answer on the CPU group), a prompt is refused with `insufficient_vram` when no card can read 256 tokens (HTTP 503 on the OpenAI routes, 529 `overloaded_error` on the Anthropic one); `FREETOKEN_VRAM_PLAN_DRIVER`: the cache plan reads free VRAM as the driver counts it |
| `python/freetoken/moe/host_banks.py`, `kernel/host_mapped.py`, `tests/moe/test_bank_early_lock.py` | (with the row below), 14/0, new | `FREETOKEN_MLOCK_EARLY`: a bank locked before it is registered, a device-mapped block once allocated; the time the driver took to map the banks and a slow device-mapped allocation logged |
| `python/freetoken/moe/host_banks.py`, `moe/expert_banks.py`, `models/weight.py`, `tests/moe/test_bank_prefault.py`, `tests/models/test_shard_buffer_reuse.py` | 116/0 (with the row above), 18/6, 173/19 (with the row below), new, new | `FREETOKEN_BANK_PREFAULT`: the expert banks' pages asked from the kernel two layers ahead of the fill by background threads; `FREETOKEN_SHARD_BUF_REUSE`: the parallel expert reader's buffers used again, for shards of about their size, once no tensor reads from them; a consumer that stops early no longer leaves the reader waiting on its queue |
| `python/freetoken/server/generation.py`, `server/openai_api.py`, `server/anthropic_api.py`, `server/responses_api.py`, `tests/server/test_nonstream_disconnect.py` | 46/0, 10/4, 10/2, 8/1 (each with the `insufficient_vram` row above), new | a non-streamed request whose client closed the connection is cancelled and aborted in the engine (`until_client_gone`: waits for the connection's next message beside the generation) |
| `python/freetoken/layers/quantization/moe/base.py`, `layers/quantization/moe/nvfp4.py`, `tests/layers/test_copy_fused.py` | 17/0, 3/3, new | `copy_fused`: separate gate / up pieces of an expert written straight to their rows of the bank by the Triton NVFP4 pack, instead of a concatenated copy first |
| `python/freetoken/models/weight.py`, `tests/models/test_shard_read_extents.py` | (with the buffers' row above), new | `FREETOKEN_SHARD_READ_EXTENTS`: the parallel expert reader reads each shard's header, then only the byte ranges of the expert tensors; its buffers unmapped by a thread |

Measurements: [qwen4-35b.md](qwen4-35b.md).

## Mistral 5 Nano (mistral_large5)

Line counts here are against `2077004`, this repository's commit the port started from (on top of the RDNA3 work
above). Measurements: [mistral5-nano.md](mistral5-nano.md).

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/models/mistral5_nano/args.py`, `config.py`, `weight.py`, `model.py`, `ops.py`, `quant.py`, `__init__.py` | new (447), new (111), new (508), new (284), new (519), new (59), new (29) | `MistralLarge5ForCausalLM` for the consolidated `params.json` checkpoint: the 72-char pattern map (40 blocks: 32 GDP, 8 SDSA, 28 MoE, 4 dense FFN, 8 without FFN), `ModelConfig` wiring (explicit MoE layer ids + online MTP bank slot 28, GDP/SDSA groups, wide residual), sharded dense reader and MXFP4 expert pieces, the 40-block forward, and the BF16/fp32 torch-first block ops |
| `python/freetoken/models/mistral5_nano/reference.py`, `reference_model.py` | new (1169), new (412) | the CPU reference oracle (precision helpers, wide residual, GDP 3-Householder recurrence, SDSA indexer/top-k/sparse attention, MXFP4 experts, shortcut MoE, 40-block model and MTP skeleton) and the tiny fixture goldens |
| `python/freetoken/models/mistral5_nano/gdp.py`, `attention.py`, `mtp.py` | new (216), new (142), new (200) | `Mistral5GDP` (checkpoint projections/conv/decay/gated norm, TP head slices, verify conv/recurrence branch), `Mistral5SDSA` (SDSA MQA + indexer op), and the MTP draft (`Mistral5MTPDraft`, `draft_config`, `mtp_expert_method`, resident MTP expert banks, `verify_concurrency_cap`; CPU loading and mapping, GPU forward check passes on the XTX) |
| `python/freetoken/kernel/triton/gdp.py`, `mistral_mxfp4.py`, `sdsa.py`, `sdsa_indexer.py` | new (586), new (112), new (200), new (280) | gfx1100 Triton kernels: exact recurrent GDP decode/prefill (with 64-token snapshot store) and verify stash/replay commit, MXFP4 expert activation rounding/clamped-relu2, SDSA indexer quantization/scoring/top-k helpers and sparse attention wiring, and the paged 132-byte indexer score kernels (decode graph and prefill row kernel) |
| `python/freetoken/moe/fused_mistral_fp4.py`, `moe/fused_ds_fp4.py`, `kernel/triton/dsv4/fused_moe.py`, `layers/quantization/moe/mxfp4.py` | new (236), 7/3, 36/0, 70/1 | Mistral non-gated MXFP4 expert path (decode GEMV + grouped prefill, TP intermediate slicing, `mistral_fp4` bank schema, slot-map prefill, inline decode miss reads); optional `miss_kwargs` on the DSV4 decode GEMV and `FREETOKEN_MOE_MISS_READS` fill in its kernel |
| `python/freetoken/kvcache/sdsa_pool.py`, `kvcache/__init__.py`, `kvcache/base.py`, `kvcache/linear_state_pool.py`, `attention/sdsa_sparse.py`, `attention/__init__.py`, `attention/base.py` | new (194), 24/0, 2/1, 45/14, new (390), 16/0, 3/0 | `SDSAKVCache` (paged BF16 MQA K/V + 132-byte FP8 indexer rows, host-mapped K/V option `FREETOKEN_SDSA_KV_HOST`, selected-row VRAM staging `FREETOKEN_SDSA_STAGE_SELECTED`), the `sdsa_sparse` backend (eager paginated decode/verify score, paged graph capture, prefill staging, hybrid-radix pages), GDP verify scratch/commit in the linear-state pool, and the `AttnType.SDSA` / GDP pool geometry plumbing (conv width, state dims, `num_householder`) |
| `python/freetoken/models/config.py`, `models/register.py`, `models/loader.py`, `kernel/aot_models.py`, `engine/engine.py`, `moe/expert_pieces.py`, `moe/legacy_format.py`, `moe/offload_cache.py`, `layers/norm.py` | 129/2, 19/1, 17/4, 20/0, 13/8, 15/0, 1/0, 15/1, 14/3 | architecture registration and consolidated-checkpoint index support; explicit non-contiguous MoE layer ids/bank mapping and `mistral_fp4` format; AOT entry and expert row shape; SDSA host-KV page clamp in `--moe-cache-auto`; grouped RMSNorm group_size/norm_before_gate knobs |
| `python/freetoken/tokenizer/tekken.py`, `tokenizer/mistral_chat.py`, `utils/hf.py`, `server/reasoning_parser.py`, `server/function_call_parser.py`, `server/args.py`, `server/generation.py` | new (305), new (422), 42/0, 114/0, 238/80, 3/1, 1/1 | minimal Tekken v15 tokenizer (no `mistral-common`), v15 chat template, `mistral` reasoning `[THINK]` parser and streaming `[TOOL_CALLS]name[ARGS]{json}` tool parser, `params.json` config shim and parser auto-inference |
| `python/freetoken/kernel/triton/mistral5_fused.py`, `models/mistral5_nano/{ops,gdp,attention,model,mtp}.py`, `attention/sdsa_sparse.py`, `moe/fused_mistral_fp4.py`, `spec/mtp/chain_graph.py`, `tests/kernels/test_mistral5_fused.py` | new, edited, new | `FREETOKEN_MISTRAL_FUSED` (set by this model's profiles, not bit-exact): Mistral 5 Nano's decode and verify steps in fused kernels; the MTP draft chain of an SDSA draft in a CUDA graph (always, with the MTP head); `spec/mtp/proposer.py` looks its graphs up by requests and rows, as they are stored, so other models' MTP drafts replay theirs too on one card |
| `python/freetoken/kernel/{expert_dma,mistral5_expert_step,mistral5_int8,mistral5_experts,gdp_blocks,sdsa_score,sdsa_topk,sdsa_attend,ordered_copy}.py` with their `csrc/jit/*.cuh`, `kernel/triton/mistral5_prefill.py`, `kernel/{dma_allreduce,host_allreduce,batch_memcpy}.py`, `kernel/triton/qsa/attend.py`, `moe/{offload_cache,prefill_hooks}.py`, `layers/moe.py`, `layers/quantization/int8_weight_only.py`, `distributed/impl.py`, `tests/kernels/test_{mistral5_prompt_kernels,mistral5_decode_kernels,dma_allreduce_two_ranks}.py` | new, edited | the rest of the `FREETOKEN_MISTRAL_FUSED` path: HIP kernels for the prompt's experts, GDP recurrence, key selection and fp8 attention; int8 dense rows; missing experts on the copy engines in decode, and the decode experts in one launch; ordered copies and exchanges between the cards during a prompt (`FREETOKEN_DMA_ALLREDUCE=out`), GDP heads swapped between the ranks; sparse attention profiles without scratch memory (`FREETOKEN_QSA_NO_SPILL`, `tests/kernels/test_qsa_no_spill.py`) |
| `python/freetoken/kvcache/sdsa_pool.py`, `mha_pool.py`, `server/args.py`, `tests/kvcache/test_sdsa_pool.py`, `tests/kernels/test_sdsa.py` | 12/13, 1/1, 1/1, 26/7, 41/0 | `--kv-cache-dtype fp8_ds_mla` with the K/V in host memory (`FREETOKEN_SDSA_KV_HOST=1`), refused before |
| `python/freetoken/server/api_server.py`, `tests/server/test_frontend_warm.py` | 3/0, new | the API process loads its tokenizer while the engine loads, for every model (first request 7.3 -> 2.0 s on Mistral 5 Nano) |
| `python/freetoken/scheduler/scheduler.py`, `engine/engine.py`, `moe/offload_cache.py`, `models/mistral5_nano/config.py`, `tests/models/test_mistral5_nano.py` | edited | `FREETOKEN_SCHED_ONE_STREAM` (on with the fused kernels): the scheduler on the engine's GPU stream, against starts that decode at half speed; the plain decode graphs beside a draft head padded with a one-row request; the prefetch and the warm fill of the expert cache limited to the trunk's 28 layers |
| `python/freetoken/utils/torch_utils.py`, `server/launch.py`, `scheduler/scheduler.py`, `engine/engine.py`, `engine/vram_guard.py`, `moe/offload_cache.py`, `kvcache/host_kv_pool.py`, `models/qwen4_exp/ple.py`, `models/mistral5_nano/ops.py`, `tests/kernels/test_prime_streams.py` | edited, test new | the first memory of every GPU stream and the largest prompt chunk's scratch are mapped at the end of the start, while the card is idle (`side_stream`, `prime_streams`, `map_ahead`), against a rare GPU page fault at the first prompts |
| `python/freetoken/kernel/triton/dense_gemv.py` | 21/7 | opt-in fp32-output BF16 GEMV for the dense/head/router path (`FREETOKEN_MISTRAL_FAST_DENSE`; off by default, not bit-exact) |
| `python/freetoken/kvcache/format.py`, `kernel/triton/kv_rows.py`, `kernel/triton/qsa/attend.py` | 11/2, 82/0, 53/9 | `FP8_DS_MLA` now carries Mistral's 528-byte row layout (E4M3 codes, two 128-group fp32 scales a slab); the Triton row store matches `write_fp8_ds_mla_rows` bit for bit (signed zero included) and the sparse attention kernel dequantizes the fp8 cache (bit-identical to the dequantized BF16 path); `--kv-cache-dtype fp8_ds_mla` works at TP=2, set by this model's profiles |
| `rdna3/profiles/mistral5-nano-{two-cards,one-card}.env`, `rdna3/serve.sh`, `rdna3/download.sh`, `rdna3/README.md`, `rdna3/bench/depth_sweep.py` | new, edited | the settings on two cards and on one, `--no-mtp` for a head turned on by the engine's flags, the sweep counting the tokens of a thought; consolidated checkpoint kind, Mistral RAM accounting and host-KV rows in `--check`, `--agents` native 1M positions, and `download.sh mistral5-nano` |
| `tests/models/test_mistral5_nano*.py`, `tests/models/mistral5_nano_fixture.py`, `tests/kernels/test_{sdsa,gdp,mistral_mxfp4,mistral_prefill_slots,gemv_bf16_rows}.py`, `tests/kvcache/test_{sdsa_pool,linear_state_pool_alloc}.py`, `tests/moe/test_mistral_fp4_cpu.py`, `tests/server/test_mistral_parsers.py`, `tests/tokenizer/test_{tekken,mistral_chat}.py`, `tests/engine/test_{attention_backend_matrix,cache_budget}.py`, `tests/rdna3/test_serve_sh.py` | new (4,006 total), 18/0, 10/1, 19/0, 30/0, 51/0 | CPU tests for config/reader/reference/kernels/parsers/tokenizer/launcher and GDP verify scratch, MTP concurrency cap; GPU kernel checks incl. GDP verify/replay bit-exactness; `serve.sh` Mistral cases |
| `rdna3/tests/gdp_check.py`, `gdp_snapshot_check.py`, `sdsa_check.py`, `sdsa_paged_check.py`, `sdsa_indexer_prefill_check.py`, `sdsa_stage_check.py`, `mxfp4_check.py`, `indexer_select_check.py`, `model_check.py`, `model_tp2_check.py`, `model_reference_check.py`, `model_precision_check.py`, `mistral5_shape_check.py`, `tokenizer_check.py`, `mtp_check.py` | new (2,491 total) | real-checkpoint GPU checks: GDP and its snapshot/resume, SDSA eager/paged/prefill/staging, indexer selection, MXFP4 experts, single-card, TP=2, reference parity, precision, tokenizer, MTP forward |
| `python/freetoken/spec/proposer.py`, `spec/mtp/proposer.py`, `spec/runner.py` | 16/2, 30/2, 17/0 | speculative draft agreement across TP ranks (rank-0 broadcast of drafts and verify rows, `supports_tp` hook, full-logit gather under sparse logits) and `sdsa_sparse` verify-graph declaration; the proposer's `use_verify`/`decode_graphs_needed` concurrency fallback (verify only while at most `FREETOKEN_SPEC_BS_MAX` requests decode for a draft with `verify_concurrency_cap`) |
| `python/freetoken/engine/engine.py`, `engine/graph.py`, `engine/spec_protocol.py`, `scheduler/scheduler.py` | 52/23, 5/1, 4/0, 7/2 | the scheduler picks a verify or plain decode phase from the proposer's `use_verify`; the engine captures a second target decode graph family (`decode_graph_runner`, `graph_runner_for`, `GraphRunner(init_attn_capture=False)` sharing the SDSA capture scratch) for the fallback, and tears both down on shutdown/rebuild |
| `python/freetoken/layers/embedding.py`, `tests/layers/test_lm_head_dump.py` | 4/2, 3/3 | `ParallelLMHead.forward` keeps a verify step's logits local like a decode row under `FREETOKEN_SPARSE_LOGITS` (`phase == "verify"`), so the spec runner gathers once, contiguous, outside the verify graph; a second `gather_full` returned a non-contiguous slice whose row stride made the sampling kernels write past `probs`; test covers the verify phase |
| `docs/rdna3/mistral5-nano.md`, `docs/rdna3/options.md`, `docs/rdna3/options-internals.md`, `docs/rdna3/README.md`, `docs/rdna3/journey.md`, `llms.txt`, `llms-full.txt`, `progress-mistral5-nano.md` | new (208), 43/1, 2/2, 4/4, 107/1, 8/7, 431/24, new (1,787) | the model page, Mistral options and journey section, index/llms-full and the port's progress/task log (working file); MTP opt-in measurements, verify-logits fix and concurrency fallback |
| `python/freetoken/models/mistral5_nano/vision.py`, `python/freetoken/mm/processors/mistral5_nano.py`, `python/freetoken/tokenizer/renderers/mistral5.py`, `tests/models/test_mistral5_nano_vision.py` | new (138), new (153), new (17), new (249) | image input for Mistral 5 Nano: the vision encoder, the resizing and normalization of mistral-common 2.0.0rc1 without OpenCV, the renderer that places the images in the prompt |
| `python/freetoken/models/mistral5_nano/{args,config,weight,model}.py`, `models/register.py`, `mm/processor.py`, `tokenizer/mistral_chat.py`, `tokenizer/tekken.py`, `server/args.py` | edited | the encoder's configuration and tensors, built on rank 0 only; images in user messages and tool results, tool results in the order of their calls, control tokens written in a text read as text |
| `python/freetoken/models/weight_stream.py` | 5/1 | every streamed vision tower: its bank takes its own size in RAM instead of the next power of two, and the load's pinned buffers are given back |

## On upstream up to `7406070`

Line counts here are each file's whole difference from `7406070` (the sections above included). Upstream added tensor
parallelism for its GQA models and Qwen3.8-Flash-Next (`d25f458`, `2f018cc`, `fb70e7d`), RCCL (`9fa95df`, PR #135),
kernels compiled at run time (`d0776c7`), its own Qwen4 loader, encoder and parsers (`c1476c4`, `1df11bf`, `3bb9061`,
`d4a5be2`) and split-K kernels for small bf16 and int8 linears on RDNA3 and RDNA4 (`7e7d6f6`, `c793afd`).

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/distributed/plan.py`, `split.py`, `impl.py`, `__init__.py`, `tests/distributed/test_parallel_plan.py` | 31/1, new, 205/1, 6/0, 10/24 | the uneven split, the host and copy-engine all-reduces beside upstream's parallel groups; qwen4_exp, qwen3_5_moe and mistral5_nano keep their own per-rank readers instead of upstream's shard specs, so upstream's GatedDeltaNet shard test is left out |
| `python/freetoken/models/register.py`, `tests/distributed/test_parallel_plan.py` | 45/5 | a GGUF on two cards stays allowed for a model whose module reads one per rank (Qwen4-35B-A3B), where upstream refuses every GGUF above one GPU |
| `python/freetoken/kernel/jit.py`, `Dockerfile.rdna3`, `tests/kernels/test_jit_host_module.py` | 10/1, edited, new | `FREETOKEN_HOST_MODULE`: a source tree mounted over the image takes the image's compiled host module; the run-time kernels are cached in the image's cache volume |
| `python/freetoken/kernel/triton/sampling.py` | 71/8 | on ROCm the sampling launches stay one program per row; upstream's plain launch of several (`7c46229`) is `FREETOKEN_SAMPLING_LAUNCH=plain` |
| `python/freetoken/kernel/triton/bf16_linear.py` | 5/1 | upstream's gfx11 split-K rule (`7e7d6f6`) behind `FREETOKEN_GFX11_BF16_SPLITK`, off: this tree's own measured GEMVs stay |
| `python/freetoken/utils/hf.py`, `tokenizer/qwen4_chat.py`, `tokenizer/tokenize.py` | 61/1, 335/0, 44/23 | an EXL3 Qwen4 repack with its tokenizer at the root loads; Qwen4 prompts go through upstream's renderer, with this tree's reuse of a prompt's leading tokens and its guard on the answer |
| `python/freetoken/moe/host_banks.py` | 138/1 | the early page lock skips upstream's shared banks (`--moe-host-pool numa`) |
| `python/freetoken/engine/engine.py` | 888/64 | `--indexer-kv-dtype fp8` refused at the start with a message: the sparse attention kernels here read bf16 index keys |
| `python/freetoken/kernel/triton/hc_mix.py`, `kernel/triton/qsa/prepare.py` | absent | upstream's one-kernel hyper-connection mix (`55ac848`) and attention preparation (`2847e11`): this tree's fused kernels do that work |

## Qwen4-35B-A3B's decode steps and prompts in kernels written for gfx11 (sums in another order)

Line counts against this repository's `0a37e0e`.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/kernel/int8_gemm_wmma.py`, `kernel/csrc/jit/int8_gemm_wmma.cuh`, `layers/quantization/int8_weight_only.py` | new, new, 10/0 | `FREETOKEN_INT8_WMMA`: the int8 projections of a step of several rows on the matrix cores, the weight decoded once |
| `python/freetoken/kernel/nvfp4_grouped.py`, `kernel/csrc/jit/nvfp4_grouped.cuh`, `moe/fused_nvfp4.py`, `layers/quantization/moe/nvfp4.py` | new, new, 57/5, 10/1 | `FREETOKEN_NVFP4_GROUPED`: a decode step's routed experts, each decoded once for the rows that share it |
| `python/freetoken/kernel/nvfp4_prompt.py`, `kernel/csrc/jit/nvfp4_prompt.cuh` | new, new | `FREETOKEN_NVFP4_PROMPT`: a prompt's routed experts without scratch memory |
| `python/freetoken/kernel/moe_front.py`, `kernel/csrc/jit/moe_front.cuh`, `models/qwen4_exp/moe.py`, `models/qwen3_5_moe/moe.py` | new, new, 29/4, 4/2 | `FREETOKEN_MOE_FRONT`: the router, its top-k, the shared expert and its gate in one launch |
| `python/freetoken/kernel/gdn_step.py`, `kernel/csrc/jit/gdn_step.cuh`, `layers/linear_attn/gdn.py`, `kvcache/linear_state_pool.py` | new, new, 47/1, 31/0 | `FREETOKEN_GDN_STEP`: a linear-attention layer in one launch, the rows' terms kept beside the state |
| `python/freetoken/kernel/csrc/jit/hc_chain.cuh`, `kernel/host_allreduce.py`, `kernel/csrc/jit/host_allreduce.cuh`, `models/qwen4_exp/hc.py` | new, 35/7, 112/8, 35/3 | `FREETOKEN_HC_CHAIN`: the small all-reduce, the combine and the next two projections in one launch; every small all-reduce streamed in parts (the same bits) |
| `python/freetoken/kernel/qsa_prefill.py`, `kernel/csrc/jit/qsa_prefill.cuh`, `kernel/triton/qsa/attend.py` | new, new, 9/0 | `FREETOKEN_QSA_NATIVE`: the sparse attention of prompts, and of decode steps with the K/V in VRAM |
| `python/freetoken/kernel/csrc/jit/code_warm.cuh` | new | those kernels read their own code ahead |
| `python/freetoken/kernel/triton/ensure_copy.py`, `moe/offload_cache.py`, `layers/moe.py` | 68/54, 33/3, 11/0 | a step whose experts all hold a slot skips the deduplication; experts that lost their slot are back before a decode that reads the slot map |
| `python/freetoken/kernel/triton/fast_launch.py` | 88/42 | a Triton launch in 9.5 us of host time instead of 14.5 (the same bits) |

## Qwen4-35B-A3B: one card's decode in the fused kernels, short prompts, two causes of a stuck server

| File | Change |
|---|---|
| `python/freetoken/kernel/qsa_step.py`, `kernel/csrc/jit/qsa_step.cuh`, `kernel/csrc/jit/qsa_ops.cuh` (new), `kernel/csrc/jit/qsa_prefill.cuh` | `FREETOKEN_QSA_NATIVE=3`: a decode step's K/V fill, sparse attention, merge and gate in one launch, over K/V in host RAM too |
| `python/freetoken/kernel/gdn_step.py`, `moe_front.py`, `nvfp4_grouped.py`, `host_allreduce.py` and their `.cuh`, `models/qwen4_exp/hc.py`, `tests/kernels/test_hc_chain_alone.py` | the fused decode kernels at one card's shapes: every head, whole columns, the hyper-connection's chain without an exchange, missing experts read where they are used |
| `python/freetoken/kernel/moe_front.py`, `moe/offload_cache.py`, `tests/kernels/test_moe_front_admission.py` | `FREETOKEN_MOE_FRONT_ADMIT`: the expert cache's admission in the routing launch |
| `python/freetoken/kernel/triton/qk_norm_rope.py`, `kernel/triton/qsa/compress.py`, `attention/qsa_sparse.py`, `models/qwen4_exp/attention.py` | the norms and the rope in one launch without `--vision` too; `FREETOKEN_QSA_FUSED_POOL`: the group compression in the launch that writes the K/V |
| `python/freetoken/layers/quantization/int8_weight_only.py`, `tests/kernels/test_int8_join.py` (new) | `FREETOKEN_INT8_JOIN`: two projections of the same input read as one matrix |
| `python/freetoken/kernel/triton/gdn_prompt.py`, `layers/linear_attn/gdn.py`, `tests/kernels/test_gdn_prompt.py` | `FREETOKEN_GDN_PROMPT`: a prompt's linear-attention inputs in two launches |
| `python/freetoken/models/qwen4_exp/hc.py`, `moe/prefill_hooks.py`, `layers/moe.py`, `tests/models/qwen4_exp/test_hc_blocks.py`, `tests/moe/test_late_all_reduce.py` | `FREETOKEN_HC_BLOCK`, `FREETOKEN_PREFILL_LATE_AR`: a prompt's hyper-connections by blocks, started on the blocks already exchanged |
| `python/freetoken/kernel/row_store.py`, `kernel/csrc/row_store/row_store_ext.cpp`, `models/qwen4_exp/ple_disk.py` | `FREETOKEN_PLE_RAM`: the n-gram table mapped and locked in RAM, one copy for every rank |
| `python/freetoken/kernel/dma_allreduce.py` | `FREETOKEN_DMA_ALLREDUCE_SMALL_KB`: a short prompt's exchanges both ways at once on the copy engines |
| `python/freetoken/kernel/csrc/jit/ordered_copy.cuh`, `kernel/ordered_copy.py`, `utils/torch_utils.py`, `engine/engine.py` | a completion signal is armed again only once its end was read; `FREETOKEN_PLAIN_START` |
| `python/freetoken/engine/vram_guard.py`, `scheduler/scheduler.py` | `FREETOKEN_PREFILL_VRAM_WAIT_S`: prompts wait for VRAM another program took |
| `python/freetoken/engine/vram_guard.py`, `engine/engine.py`, `tests/engine/test_vram_guard.py` | the plan reads the free VRAM once the driver's count stands still (`settled_free_vram`) |
| `rdna3/bench/depth_sweep.py` | the three composed answers of a step stay out of the conversation |
| `python/freetoken/kernel/no_spill.py`, `tests/kernels/test_no_spill.py` (new), `kernel/triton/{qsa/attend,spec_sampling,ensure_copy,exl3}.py`, `kernel/fla/{chunk_fwd,wy_fast}.py`, `moe/{offload_kernels,fused_nvfp4}.py` | `FREETOKEN_NO_SPILL` (off by default): no Triton kernel of the Qwen path in scratch memory |
| `python/freetoken/kernel/sdsa_score.py`, `kernel/csrc/jit/sdsa_score.cuh` | Mistral 5 Nano's indexer scores without scratch memory |
| `python/freetoken/kernel/hc_prompt.py`, `kernel/csrc/jit/hc_prompt.cuh`, `tests/kernels/test_hc_prompt.py` (new), `models/qwen4_exp/hc.py`, `layers/quantization/int8_weight_only.py` | `FREETOKEN_HC_PROMPT`: the activation, the up projection and the mix of a prompt's hyper-connections in one launch |
| `python/freetoken/models/qwen4_exp/share.py` (new), `models/qwen4_exp/{model,moe,attention}.py`, `moe/prefill_hooks.py`, `distributed/impl.py`, `kernel/dma_allreduce.py`, `tests/kernels/test_dma_allreduce_two_ranks.py` | `FREETOKEN_HC_SHARE`: each card keeps the residual streams of half a prompt's rows; half-exchanges on the copy engines |
| `python/freetoken/kernel/gdn_delta.py`, `kernel/csrc/jit/gdn_delta.cuh`, `layers/linear_attn/gdn.py`, `tests/kernels/test_gdn_prefill_blocks.py` | `FREETOKEN_GDN_WMMA` for prompts whose state is saved on the way |
| `python/freetoken/kernel/nvfp4_prompt.py`, `kernel/csrc/jit/nvfp4_prompt.cuh` | two blocks of routes a program for prompts of up to about 1,500 tokens |

## Pictures in groups on the matrix cores, and the decider-4b decision server's prompts

| File | Change |
|---|---|
| `python/freetoken/models/qwen3_vl/vision.py`, `engine/engine.py`, `models/qwen4_exp/model.py`, `tests/engine/test_mm_encoder.py`, `tests/models/test_qwen3_vl_vision.py` | `FREETOKEN_VIT_GROUP`: the pictures of a prompt chunk through the vision tower together; `FREETOKEN_VIT_SPLIT`: a tower on each card, each encoding its share |
| `python/freetoken/kernel/vit_packed.py`, `kernel/packed_gemm.py`, `kernel/csrc/jit/{vit_packed,packed_gemm,wmma}.cuh` (new), `kernel/csrc/jit/int8_gemm_wmma.cuh` | `FREETOKEN_VIT_WMMA`: the tower's blocks on the matrix cores, rows packed from one product to the next; what the matrix-core kernels share |
| `python/freetoken/mm/processor.py`, `mm/processors/qwen_vl.py`, `tests/mm/test_processor.py` | a Qwen picture travels as the bytes of one frame, normalized on the card to the values of the checkpoint's processor; the pictures of a request prepared eight at a time |
| `python/freetoken/kernel/gdn_delta.py`, `kernel/prompt_attention.py` and their `.cuh`, `tests/kernels/test_prompt_wmma.py` (new), `layers/linear_attn/gdn.py`, `layers/rotary.py`, `attention/triton.py`, `models/qwen3_5_moe/attention.py` | `FREETOKEN_GDN_WMMA`, `FREETOKEN_PROMPT_ATTN_WMMA`: the delta rule and the full attention of whole prompts, one launch a layer each |
| `python/freetoken/models/qwen3_5_moe/decision_server.py`, `models/qwen3_5_moe/model.py`, `layers/embedding.py`, `tests/models/test_qwen3_5_decision.py` | the decision server reads waiting requests together, its last layer only on the rows the answers are read from; few heaps and one PyTorch thread for its connections, so that its RAM stays flat; the counts of `/v1/stats` for `rdna3/ui.py`; the scores in fp32; `--peer`, `--keep-images` (with `mm/encoder_cache.py`) |

## Prompts on one card, servers that share requests, Mistral 5 Nano's prompts

| File | Change |
|---|---|
| `python/freetoken/server/peer.py` (new), `server/args.py`, `server/api_server.py`, `tests/server/test_peer.py` (new) | `--peer URL`: two servers of one card each share their requests |
| `python/freetoken/kernel/prompt_plan.py`, `kernel/csrc/jit/prompt_plan.cuh` (new), `moe/offload_cache.py`, `moe/fused_nvfp4.py`, `tests/kernels/test_prompt_plan.py` (new) | `FREETOKEN_PROMPT_PLAN`: a prompt layer's slots, copies and sorted routes in two launches |
| `python/freetoken/moe/offload_cache.py`, `tests/moe/test_prefill_cached.py` | the copies planned for the next layer keep their list until they are done (two lists in turn); a prefetch by the copy kernel no longer waits for the one before |
| `python/freetoken/layers/moe.py`, `models/qwen4_exp/moe.py`, `tests/models/qwen4_exp/test_predict_votes.py` | `voted_experts` shared by the two models; one vote is enough to fetch an expert ahead where the cache holds three quarters of them |
| `python/freetoken/moe/fused_mistral_fp4.py`, `kernel/mistral5_experts.py`, `kernel/csrc/jit/mistral5_experts.cuh`, `models/mistral5_nano/gdp.py`, `tests/kernels/test_mistral5_prompt_kernels.py` | a prompt chunk's experts and GDP recurrence in pieces (`FREETOKEN_MISTRAL_EXPERT_PART_MIB`, `FREETOKEN_GDP_PIECE`): half the VRAM a token |
| `python/freetoken/models/mistral5_nano/ops.py`, `models/mistral5_nano/model.py`, `tests/models/test_mistral5_nano_prompt.py` (new) | `FREETOKEN_MISTRAL_PROMPT_EARLY`: a prompt's experts routed and copied before the block's mixer, the next block's after them |
| `python/freetoken/tokenizer/prefix_cache.py`, `tests/tokenizer/test_mistral_prefix_cache.py` (new) | the prompt prefix cache cuts after the ends of Mistral's turns |


## A start in half the time (the same bytes in the banks, the same answers)

Line counts here are on top of the lines listed in the sections above.

| File | Lines | Change |
|---|---:|---|
| `python/freetoken/expert_reader.py`, `models/shared_read.py`, `models/weight.py`, `moe/expert_banks.py`, `tests/models/test_shared_read.py` | new, new, 55/11, 35/2, new | `FREETOKEN_SHARED_EXPERT_READ`: the experts read once for all ranks by a process without PyTorch, in parts of 512 MiB at most; pieces of a few experts packed by one thread |
| `python/freetoken/moe/early_load.py`, `engine/engine.py`, `moe/host_banks.py`, `tests/moe/test_early_load.py` | new, 80/26, 65/29 (with the row below), new | `FREETOKEN_EARLY_EXPERTS`: the banks filled while the dense weights load, locked as they fill and registered when the engine asks for them; the encoder's first pass during the wait |
| `python/freetoken/kernel/host_pages.py`, `kernel/host_mapped.py`, `moe/host_banks.py`, `tests/kernels/test_host_pages.py`, `tests/moe/test_bank_prefault.py` | new, 25/10, (with the row above), new, 3/2 | `FREETOKEN_HUGE_PAGES`: the banks are private maps in 2 MiB pages, a large device-mapped block the same instead of `hipHostMalloc`'s |
| `python/freetoken/page_cache.py`, `models/dense_read.py`, `models/loader.py`, `cli.py`, `tests/test_page_cache.py`, `tests/models/test_dense_read.py` | new, new, 2/2, 3/0, new, new | `FREETOKEN_WARM_DENSE`: the weights other than the experts read during the imports; `FREETOKEN_DENSE_READ`: from the file to the GPU through a pinned buffer |
| `python/freetoken/layers/quantization/int8_weight_only.py`, `models/qwen4_exp/mtp_head.py`, `models/qwen4_exp/weight.py`, `models/mistral5_nano/model.py`, `tests/kernels/test_int8_convert_gpu.py`, `test_int8_join.py` | 96/23, 11/9, 37/18, 1/1, new, 3/0 | the int8 conversion on the GPU with the CPU's bits, the compaction through free VRAM, the MTP head's experts quantized eight at a time |
| `python/freetoken/tokenizer/tekken.py`, `tests/tokenizer/test_tekken.py` | 31/2, 18/0 | the merges derived from a Tekken vocabulary kept in the cache directory |
| `python/freetoken/kernel/utils.py`, `Dockerfile.rdna3`, `rdna3/serve.sh`, `tests/rdna3/test_serve_sh.py` | 20/2, 10/2, 4/1, 15/1 | a digest of the kernel sources in the compiler's flags, so that the images built on one ROCm base can share their kernel-cache volume (the image's `freetoken.kernel-cache` label); MIOpen's caches in it; Python's bytecode in the image |
| `rdna3/profiles/mistral5-nano-two-cards.env`, `mistral5-nano-one-card.env` | 1/1, 1/1 | `--expert-load parallel`, which no longer holds whole shards in RAM |
| `python/freetoken/early_read.py`, `expert_reader.py`, `models/shared_read.py`, `page_cache.py`, `cli.py`, `engine/engine.py`, `tests/test_early_read.py`, `tests/models/test_shared_read.py` | new, 238/60, 87/44, 23/9, 13/6, 24/5, new, 28/0 | `FREETOKEN_EARLY_READ`: the reads of a load kept, and started with the server at the next one, as long as the machine keeps a sixth of its RAM available; the dense weights locked in the page cache until the ranks have them; buffers given back without stopping the threads that read |
| `python/freetoken/models/qwen4_exp/ple_disk.py`, `engine/engine.py`, `server/launch.py`, `llm/llm.py`, `tests/models/qwen4_exp/test_ple_disk.py` | 7/1, (with the row above), (with the row below), 1/0, 4/1 | `FREETOKEN_PLE_RAM`: the n-gram table read behind the experts by the process that reads them, locked once the server has nothing left to map |
| `python/freetoken/kernel/host_pages.py`, `kernel/host_mapped.py`, `moe/host_banks.py`, `tests/kernels/test_host_pages.py`, `tests/moe/test_bank_early_lock.py` | 26/7, 5/3, 33/11, 23/0, 72/0 | 2 MiB pages asked for only while the kernel has free blocks of that size; pages locked as they come instead of walked through again; eight threads for the large blocks |
| `python/freetoken/early_workers.py`, `server/launch.py`, `tests/test_early_workers.py` | new, 48/64, new | `FREETOKEN_EARLY_WORKERS`: the ranks and the tokenizers start before the server's own imports |
| `python/freetoken/moe/expert_banks.py`, `layers/quantization/moe/{base,nvfp4,mxfp4,exl3}.py`, `tests/moe/test_pack_threads.py`, `tests/layers/test_copy_fused.py` | 122/23, 61/34, new, 6/6 | `FREETOKEN_PACK_THREADS`: a pack given as the copies it comes down to, made by other threads |
| `python/freetoken/moe/early_load.py`, `kernel/ordered_copy.py`, `kernel/dma_allreduce.py`, `scheduler/scheduler.py`, `tests/moe/test_early_load.py`, `tests/kernels/test_ordered_copy_engines.py` | 15/4, 10/0, 2/0, 27/1, 53/3, new | the bank thread on its creator's card, the exchange's two copy engines claimed when it is set up; the tokenizer loaded while the engine waits for the experts |
| `python/freetoken/models/loader.py`, `models/qwen4_exp/mtp_head.py`, `models/qwen4_exp/weight.py`, `models/mistral5_nano/weight.py`, `models/mistral5_nano/mtp.py`, `layers/draft_vocab.py`, `tests/models/test_models_loader.py`, `tests/models/qwen4_exp/test_mtp.py` | 30/8, 2/2, 2/7, 13/33, 1/1, 11/8, 20/0, 18/0 | the checkpoint's index parsed once; the draft heads' experts quantized by thresholds (Flash-Next) and read through the pinned buffer (Mistral 5 Nano); the Latin tokens found in one pass |
| `python/freetoken/kernel/build_ahead.py`, `kernel/utils.py`, `engine/engine.py`, `tests/kernels/test_build_ahead.py`, `tests/kernels/test_kernel_sources_flag.py` | new, 89/47, (with a row above), new, new | `FREETOKEN_BUILD_AHEAD`: a compiled module named after its own sources instead of every kernel's; those a model calls listed, and the changed ones built together at the next start |
| `python/freetoken/kernel/first_use.py`, `engine/engine.py`, `tests/kernels/test_first_use.py` | new, (with a row above), new | `FREETOKEN_FIRST_USE`: PyTorch's GPU code for a prompt loaded while the engine waits for its experts |
| `python/freetoken/kernel/csrc/jit/ordered_copy.cuh`, `kernel/ordered_copy.py`, `kernel/dma_allreduce.py`, `moe/prefill_hooks.py`, `moe/offload_cache.py`, `models/mistral5_nano/{ops,model}.py`, `rdna3/profiles/mistral5-nano-two-cards.env`, `tests/kernels/test_many_copies.py`, `tests/kernels/test_dma_allreduce_two_ranks.py`, `tests/moe/test_prefill_cached.py` | 110/2, 35/8 (with a row above), 12/4 (with a row above), 3/0, 78/7, 22/12, 1/1, new, 5/3, 20/5 | `FREETOKEN_PREFILL_ENGINE_ROWS`: a prompt's missing experts through one copy engine in the runtime's batch call, the exchanges between the cards on the other; up to 6,656 tokens through the expert cache on two cards, the exchanges under the experts from 4,096 |

## Tooling and documentation

| File | Change |
|---|---|
| `python/freetoken/engine/ftprof.py` (106/0) | env-gated decode profiling (`FT_STATS_EVERY`, `FT_PROF_*`) |
| `python/freetoken/server/args.py` (3/1) | `--cuda-graph-max-bs` help |
| `python/freetoken/server/stats.py`, `server/request_ring.py`, `server/generation.py`, `tests/server/test_generation_accounting.py` | for the monitor of `rdna3/ui.py`: `/v1/stats` lists the requests in flight (`requests.running`: age, first token, prompt, cached and generated tokens), a row of `/v1/requests` says how much of its prompt was cached (`cached_tokens`) |
| `Dockerfile.rdna3`, `.dockerignore` | the ROCm image |
| `rdna3/` | `serve.sh` (the settings picked from `profiles/` by the model, the cards, `--agents` and `--ctx`, the names of fixed setups in `profiles/names.txt`; `--max-ram`; `--no-mtp`; `--hybrid`; `--low-ram`, an EXL3 3.05 bpw checkpoint on a 64 GB machine; a lower `--memory-ratio` for EXL3 on two cards; `--check` and the RAM warning at start; `--oom-score-adj -999`), `download.sh` (the checkpoints, or any Hugging Face repository by its name), `ui.py` and `ui/index.html` (a local web page: check, choose, start, monitor), GPU checks, micro-benchmarks and `bench/depth_sweep.py`, maintenance tools |
| `tests/rdna3/test_serve_sh.py`, `test_ui.py` (new) | `serve.sh` and `ui.py` on a fake machine (topology, RAM, docker stub): the RAM arithmetic and the commands it suggests or prints, `--low-ram` on a 64 GB one, `--check` outside a git checkout |
| `README.md`, `NOTICE`, `CHANGELOG.md`, `llms.txt`, `llms-full.txt`, `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/rdna3/` | this repository's documentation (the banner rendered from `docs/rdna3/assets/social-preview.html`); upstream's README moved to `docs/FREETOKEN_UPSTREAM_README.md` |
| `.github/` | upstream's release workflows and issue templates replaced by this repository's |
