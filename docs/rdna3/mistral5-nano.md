# Mistral 5 Nano: 95B MoE on two cards

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, model type `mistral_large5`) is a 95B-parameter
mixture of experts with about 7B active per token. The checkpoint is 59 GiB on disk: BF16 dense weights and MXFP4
routed experts. It is served by the same `ft serve` and `rdna3/serve.sh` as the other models, tensor-parallel on two
cards, from three profiles of its own.

This page describes what the port implements, how to run it, and what was measured on an RX 7900 XTX + RX 7900 XT
machine (125 GiB RAM). All three profiles stay `TESTED=0` until the maintainers' private benchmark has run.

## The model in this build

- 40 decoder blocks in a shortcut-MoE layout: 32 GDP (Gated DeltaProduct) linear-attention blocks, 8 SDSA sparse
  attention blocks (top-2048 keys, an FP8 indexer, one replicated KV head of 256 dims, NoPE), 28 MoE blocks with
  a wide-residual shortcut, 4 dense clamped-relu2 FFN blocks, and 8 blocks without an FFN.
- Wide residual is 3 streams (read/write/retention logits, BF16 streams, fp32 mixing). Hidden size 3,072, MoE latent
  768, 512 routed experts per layer with top-10 per token, intermediate 4,096 (2,240/1,856 split across the two
  ranks at `FREETOKEN_TP_SPLIT=0.55`), MXFP4 e2m1 weights with e8m0 scales and a W4A8 activation round-trip.
- Vocabulary 262,144, untied, fp32 logits from a BF16 head (widened once to fp32 at load in the default path).
- The exact recurrent GDP prefill kernel tiles 8 V columns a program (192 programs for a 24-head block at
  TP=1): at an 8,192-token chunk on a 7900 XTX it takes 11.8 ms a layer against 22.5 ms at 32 columns (0.38 s
  against 0.72 s across the 32 GDP layers), with bit-identical outputs and states; the decode kernel keeps 32
  columns (0.10-0.11 ms a layer).
- Tekken v15 tokenizer through the in-tree loader (`tokenizer/tekken.py`, no `mistral-common` dependency), the v15
  chat template (`tokenizer/mistral_chat.py`), and automatic `mistral` reasoning and tool parsers
  (`[THINK]`/`[/THINK]`, `[TOOL_CALLS]name[ARGS]{json}`). `reasoning_effort` is `low`, `high`, or `max` (default
  `high` unless a request sets it).
- Default precision decisions: BF16 dense and shared MLP weights, BF16 SDSA K/V, FP8 indexer rows (132 bytes a
  token), FP32 head and router. On real weights and a fixed continuation, BF16 dense serving had NLL 1.002 and
  top-1 5/5; the CPU reference with FP8 dense had NLL 1.020 and top-1 5/5, and FP8 vs BF16 SDSA K/V differed by
  rms_rel 0.0356 with the top-1 stable. The FP8 indexer vs a BF16 indexer at 2,600 tokens selected the same top-2048
  set on 99.49 % of slots on average (minimum overlap 95.51 %). The defaults are not validated on the maintainers'
  agentic benchmark; see [options.md](options.md#mistral-5-nano-specifics).

SDSA K/V also has an opt-in fp8 row format (`--kv-cache-dtype fp8_ds_mla`, off by default): E4M3 codes with
two 128-group pow2 fp32 scales per slab (528 bytes a token and layer, K and V each 264 bytes), stored in VRAM on
both cards and read by `sdsa_sparse` without a host copy. The layout and quantization match the reference
`write_fp8_ds_mla_rows` bit for bit (including -0.0) and attention on the fp8 cache is bit-identical to attention on
the dequantized BF16 rows (`tests/kernels/test_sdsa.py`, both cards). On `mistral5-nano-xtx-xt` (same graph build):
KV allocation 2.26 -> **1.29 GiB a card**, expert cache 5,588 -> **6,233 slots**, greedy 128-token decode
17.95 vs **17.96 tok/s**, cold 8.3k reads 6.275/6.228 s vs 6.305/7.217 s, smoke 12/12 both arms, VRAM min free
XT/XTX 1.34/2.32 -> 1.47/2.28 GiB. It is not bit-exact to BF16 K/V: the real-weight CPU report gives continuation
NLL **1.04994 (BF16) vs 1.03758 (fp8)**, logits rms_rel 0.0356, top-1 identical on all positions; not
agent-validated, so it is off by default and not in the profiles. `FREETOKEN_SDSA_KV_HOST=1` rejects it.

Not served yet: vision (`Pixtral`, P5), the MTP draft head (P4: `Mistral5MTPDraft` and its real-weight loader
are in the tree, the GPU forward, GDP verify/rollback and the speculative loop are untested), and 1M-token decode
CUDA graphs. Text serving does not need them.

## Running it

```bash
rdna3/download.sh mistral5-nano                                             # 59 GiB into ~/models/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh --check --model /mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh mistral5-nano-xtx-xt --model /mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh mistral5-nano-xtx-xt-1m --model /mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh mistral5-nano-xtx-xt-4x262k --model /mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview
```

`mistral5-nano-xtx-xt` serves a 262,144-token context with decode CUDA graphs (buckets 1-4), 4 concurrent requests
sharing the pool, and `FREETOKEN_SPARSE_LOGITS=1` for the LM head's all-gather. `mistral5-nano-xtx-xt-1m` serves a
1,048,576-token context with the SDSA BF16 K/V in pinned device-mapped host RAM (`FREETOKEN_SDSA_KV_HOST=1`, 8,192
bytes a token per card, 8.0 GiB per card at 1M) while the 132-byte FP8 indexer rows stay in VRAM (1.03 GiB per
card) with decode graphs on (buckets 1-4). `mistral5-nano-xtx-xt-4x262k` is the same host-K/V layout sized for four
262,144-token conversations at once (`KV_TOKENS=1050000`, derived from the 262k and 1M profiles, `TESTED=0`), also
with decode graphs (buckets 1-4): a single greedy 128-token prompt decodes at 18.01 tok/s against 10.40 tok/s with
graphs off on the same build (+73 %), a 4x4 multi-turn soak of 16 requests ran 49.5 s (35.82 tok/s aggregate
completion/wall) against 87.2 s torch-eager, and smoke passed 12/12; `serve.sh --check` prints its predicted RAM. `--agents N --ctx C` sizes the shared K/V pool for N
conversations of C tokens using Mistral's native 1,048,576 positions.

The server reports `mistral5-nano` (`--served-name` changes it). `/v1/stats` reports `attn: hybrid_linear`, `moe: true`.

## Contexts, prefix cache and memory

The 262,144-token contract was verified on the served TP=2 profile before decode graphs: a 259,618-token planted
retrieval read answered `7741-ALPHA` after a 434.68 s TTFT (597 tok/s), a repeat at 259,609 tokens answered
`8392-BETA` after 315.67 s (822 tok/s), and a follow-up turn on the cached 259,584-token prefix had TTFT 2.24-2.35 s.
Hybrid-radix prefix caching with GDP state snapshots at 64-token boundaries and raw conv windows resumes exactly at
the kernel level (snapshot/restore `torch.equal` on output and state in `tests/kernels/test_gdp.py`; real block-0
diff 0.0039 = one BF16 ULP in `rdna3/tests/gdp_snapshot_check.py`). On the graph build, a 22,354-token prompt
followed by its 22,360-token sibling reused 22,336 cached tokens: TTFT 1.14 s versus 22.3 s cold, answer correct.

| profile | RAM locked after `/health` | K/V | decode graphs |
|---|---:|---|---|
| `mistral5-nano-xtx-xt` (262,144) | 50.5 GiB | VRAM, 2.26 GiB | on, buckets 1-4 |
| `mistral5-nano-xtx-xt-1m` (1,048,576) | 70.1 GiB (77.9 GiB after a 1M read) | host-mapped, 8.0 GiB/card + 1 GiB staging | on, buckets 1-4 |
| `mistral5-nano-xtx-xt-4x262k` (4 x 262,144) | 66.5 GiB after `/health` (measured with graphs and the slot cache) | host-mapped, 8.0 GiB/card + 1 GiB staging | on, buckets 1-4 |

VRAM on the 262k profile reached at most 21.72/23.98 GiB used on the XTX (2.27 GiB free) and 18.30/19.98 GiB on the
XT (1.68 GiB free) during `quick_bench`, with graph pools 0.19/0.13 GiB a rank and 5,560 expert slots. The 1M profile
starts with 19.2/24.0 GiB used on the XTX and 15.9/20.0 GiB on the XT at 1,048,576 pool tokens (num_pages 16,384,
6,388 expert slots) and 8.0 GiB of host-mapped K/V a rank.

On `mistral5-nano-xtx-xt-1m` with `FREETOKEN_SDSA_PREFILL_TRITON=1`, a cold 1,038,499-token prompt prefilled in
3,088.9 s (336 tok/s over 128 chunks of 8,192) with peak VRAM 21.60/23.98 GiB used on the XTX (2.39 GiB free) and
18.41/19.98 GiB on the XT (1.58 GiB free); `ram-locked.sh` read 70.1 GiB after `/health` and 78.0 GiB after the run.
The first answer (160-token budget) spent the whole budget thinking and returned no code, and a follow-up on the
cached 1,038,464-token prefix (216 new tokens, TTFT 8.32 s, 512-token budget) did too. A retry on the same cached
prefix with a direct instruction and 1,024-token budget (48 new tokens, TTFT 18.4 s) returned the planted `9042-GAMMA`
in content after 468 tokens (finish stop). With selected-row staging on (the 1M profile's default), a cold
1,038,512-token prompt (the long prompt plus the direct code instruction) prefilled in **2,536.3 s (410 tok/s)**,
1.22x faster, and returned `9042-GAMMA` in content after 89 tokens (finish stop); peak VRAM was 21.04/23.98 GiB used
on the XTX (2.95 GiB free) and 18.22/19.98 GiB on the XT (1.76 GiB free), and `ram-locked.sh` read 70.1 GiB after
`/health` and 77.9 GiB after the read. Staging also cut a cold 64,053-token read from 126.383 s (506.8 tok/s) to
57.856 s (1,107.1 tok/s, 2.18x) and a cold 8,332-token read from 7.77-8.31 s to 6.17-6.22 s (matching the 6.25-6.31 s
of the K/V-in-VRAM profile). The one-layer 1 GiB staging slab is priced by `--moe-cache-auto` (6,389 -> 5,679 expert
slots; VRAM min free 2.61 / 3.69 GiB at 8.3k against 1.54 / 2.09 GiB without staging). Decode at 1M without graphs
ran 1.69-1.78 tok/s with the old eager torch indexer scoring; the eager decode path now uses the same paged Triton
score + radix top-k as the graph path (64k-context decode measured 9.61 tok/s). Host-KV decode graphs (buckets 1-4)
are on in the 1M and 4x262k profiles and captured cleanly on both pools: on 1M a short greedy 128-token prompt
decoded at 17.97 tok/s and a cold 8,331-token read took 5.70 s TTFT (VRAM min free XT 1.62 / XTX 2.65 GiB), with
deep-context 1M decode still untested; on 4x262k the single-request decode went from 10.40 tok/s eager to 18.01
tok/s with graphs, and the 4x4 soak fell from 87.2 s to 49.5 s (VRAM min free XT 1.66 / XTX 2.63 GiB during the
soak; XT min free 3.34 / XTX 4.53 during the final short-turn check). At 64,045 tokens of context on 4x262k
(with the Triton prefill scorer for the timing), 128 tokens decoded at 17.1 tok/s; a repeated cold 64,054-token
read prefilled in 49.5 s (1,294 tok/s; the first run on a fresh image paid ~27 s of first-use Triton compile),
unchanged with the slot cache off, at VRAM min free XT 1.54 / XTX 2.62 GiB.

## Speeds

One request at a time on `mistral5-nano-xtx-xt`:

| | value |
|---|---:|
| `quick_bench` decode, 512 tokens | 18.0-18.3 tok/s (eager same build 2.8; the original pre-graph baseline 2.7) |
| controlled unique-tag greedy 128-token prompts (3 prompts, mean) | 18.45 tok/s (18.04 / 18.75 / 18.56) vs 9.21 eager same build |
| cold read of 8,338 tokens | 6.37-7.74 s (1,077-1,309 tok/s over runs) |
| agent turn, ~1.5k new tokens on a cached ~8.3k conversation | 1.20-2.98 s across runs |
| cold read of 22,354 tokens | 22.3 s |
| cached sibling of 22,360 tokens | 1.14 s TTFT |

The decode speed depends strongly on the generated tokens and expert-cache trajectory, as on the other profiles:
the same eager build measured 3.3-10.3 tok/s on 128-token runs, and near-tie greedy branches still vary between runs
even with identical kernels. Eager SDSA decode spent its time in ~6,400 eager kernels a step and rank-0 spin-waiting
at host all-reduces; decode graphs removed both. The graph SDSA path scores the paged 132-byte slab with a
device-bounded Triton kernel and runs the QSA radix top-k over static buffers; on 2,600 real block-3 tokens its
top-2048 selection matched the eager path exactly on every row (logits max difference 4.5e-8,
`rdna3/tests/sdsa_paged_check.py`). With `FREETOKEN_MISTRAL_FAST_DENSE=1` (off by default) the same controlled
128-token prompts measured 23.57 tok/s against 17.93 default (+31 %, smoke 12/12); the path accumulates the BF16
weights in a different fp32 order than the default fp32-cast linear, so greedy outputs can differ at rounding level
and it is not agent-validated.

Earlier, non-graph measurements at 262k context (8,132 tokens: 8.15 s / 998 tok/s; 63,906: 79.9 s / 800 tok/s;
127,739: 152.3 s / 839 tok/s) are kept in `progress-mistral5-nano.md` and [benchmarks.md](benchmarks.md).

## Options and knobs

[options.md](options.md#mistral-5-nano-specifics) lists the Mistral-specific environment variables:
`FREETOKEN_SDSA_KV_HOST` (1M and 4x262k profiles), `FREETOKEN_SDSA_STAGE_SELECTED` (1M and 4x262k profiles, with
host K/V: stages a prefill's selected K/V rows into a one-layer VRAM slab; 1M-profile 8.3k reads 8.24-8.31 ->
6.17-6.22 s, 64k 126.4 -> 57.9 s, full 1M 3,088.9 -> 2,536.3 s with the Triton prefill scorer, bit-exact copies),
`FREETOKEN_SDSA_PREFILL_TRITON` (off by default: paged Triton prefill indexer scoring, 22.6 ms -> 2.0 ms per
chunk-rowblock at 475,000 tokens; logits differ at ~1e-8, not agent-validated), `FREETOKEN_MISTRAL_FAST_DENSE` (off
by default: faster dense GEMV/GEMM, 17.93 -> 23.57 tok/s under graph decode, not bit-exact and not agent-validated),
`FREETOKEN_PREFILL_CACHED_MAX=8192` (set in all three profiles: short prefills through the expert slot cache,
bit-exact; 1,432-token TTFT 1.78 -> 1.19-1.33 s, cold 8,331-token read 6.30 -> 5.92 s, 4x262k 4x4 soak 94.8 -> 87.2 s
eager and 49.5 s with decode graphs),
`--kv-cache-dtype fp8_ds_mla` (off by default: SDSA K/V in the 528-byte fp8 row format, 2.26 -> 1.29 GiB a card,
expert cache 5,588 -> 6,233 slots, decode 17.95 vs 17.96 tok/s, cold read unchanged; not bit-exact, NLL 1.04994 ->
1.03758), and `FREETOKEN_SPARSE_LOGITS` (the LM head's per-rank logit shard). Decode
CUDA graphs use the standard `--cuda-graph-max-bs` flag (buckets 1-4 in all three profiles, host-K/V pools
included); `--cuda-graph-max-bs 0` returns to the eager torch SDSA path. The Mistral MXFP4 prefill also implements the slot-map path (`supports_prefill_slot_map`), bit-exact in
`tests/kernels/test_mistral_prefill_slots.py`; the three Mistral profiles set `FREETOKEN_PREFILL_CACHED_MAX=8192`
(a short 1,432-token prompt TTFT 1.78 -> 1.19-1.33 s, an 8,331-token read 6.30 -> 5.92 s, the 4x262k soak 94.8 ->
87.2 s, bit-exact).

## Tests and checks

- `tests/kernels/test_sdsa.py` (11 tests, both cards): FP8 indexer quant rows, eager score/top-k vs the CPU reference,
  tie/empty rules, paged sparse attention vs dense, host-mapped K/V rows, the paged Triton decode score + graph
  capture/replay, the paged prefill scoring kernel (scattered pages, ragged visibility, exact selection), the
  host-KV selected-row staging bit-exactness check, the fp8_ds_mla row store/attention check, and the 32k memory bound.
- `tests/kernels/test_mistral_mxfp4.py`, `tests/moe/test_mistral_fp4_cpu.py`,
  `tests/kernels/test_mistral_prefill_slots.py`: MXFP4 expert kernels, TP slices and slot-map prefill bit-exactness.
- `tests/kernels/test_gdp.py` (10 cases, both cards) and `rdna3/tests/gdp_snapshot_check.py`: GDP recurrence, prefill
  tile/warps equivalence (prefill BV 8 default, decode BV 32), snapshot/resume, and bit-exact verify stash +
  replay commit (`gdp_verify`/`gdp_state_replay`); `tests/kvcache/test_linear_state_pool_alloc.py` covers the GDP
  verify scratch shapes and byte pricing.
- `tests/models/test_mistral5_nano_mtp.py` (CPU, 10 tests): MTP draft config, checkpoint mapping and sharding,
  tiny-checkpoint loader, resident expert method and KV pool; `rdna3/tests/mtp_check.py` (GPU, XTX) passes the TP=1
  real-weight draft forward against the CPU reference: hidden max_abs 0.25, rms_rel 0.0047 on scale 70.5; GDP
  verify/rollback and the served MTP path are untested.
- `rdna3/tests/model_check.py`, `model_tp2_check.py`, `model_reference_check.py`, `model_precision_check.py`,
  `mxfp4_check.py`, `sdsa_check.py`, `sdsa_paged_check.py`, `tokenizer_check.py`, `indexer_select_check.py`: real
  checkpoint checks on both cards.
- Served smoke 12/12 (`work/mistral5-nano/smoke.py`), prefix-cache check, concurrency buckets 1-4, `serve.sh` tests.
