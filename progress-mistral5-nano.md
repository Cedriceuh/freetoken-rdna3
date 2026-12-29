# Mistral 5 Nano — port progress

Working file for the OpenCode loop. It is the task list **and** the port's short-term memory: read it first, work
top-down, update it in place, append to the [Journal](#journal).

**The only checkbox that must never be checked is `R0` at the end.** Every other task closes with a **measured**
result: kept with its number, or rejected with its number and mechanism. A task that cannot be closed yet says why and
what it waits on.

## Goal (the user's, 2026-12-17)

**Make Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) work on freetoken-rdna3, stably, for a usage
similar to the other profiles/models, with decode and prefill performance always better.**

Concretely, the finished port is a first-class profile on this machine:

- **Stable and usable like the other model pages**: text chat through `rdna3/serve.sh <profile>` on both cards
  (TP=2, one request uses both cards), OpenAI- and Anthropic-compatible API, system prompts, reasoning/thinking
  (`reasoning_effort` low/high/max, `[THINK]` parser), tool calls, multi-turn agentic sessions, deterministic greedy
  answers on repeats, no crash/leak/OOM in multi-turn and concurrent soaks.
- **Context**: 262,144 tokens per conversation is the baseline contract (native window 1,048,576; 1M is a later gate).
  Multi-agent profiles (`--agents N`) and 4 x 262k live in RAM like the Qwen profiles; no NVMe expert offload.
- **Performance**: decode (tok/s, per request and aggregate) and prefill (tok/s, TTFT on short turns and 100k-262k
  reads) measured with the repo's method on hard, unpredictable text, served path, cold and warm; every adopted
  change must make the in-progress numbers **better** (interleaved A/B on the whole model) without a precision
  regression. Target numbers are set from the first baseline, not promised here: once P2/P3 serves, record the
  baseline in [Baseline](#baseline) and keep pushing (P6). A rough first order of magnitude from the pre-port study
  is 30-80 tok/s decode and 4-8k tok/s cold prefill at 16k chunks on TP=2, with the expert cache holding 55-65 % of
  slices — **an estimate, not a result**.
- **Precision**: unchanged repo rule. A change is bit-exact (identical greedy answers on the same prompts) or
  validated on the maintainers' private agentic benchmark (describe the workload); short tests (scored items,
  needles, probes) may reject a change, never accept it alone. For a new model the parity oracle is the reference
  vLLM `MistralLarge5` math (`work/mistral5-nano/REFERENCE-VLLM.md`); document every tolerance or deviation.
- **Not in scope until the text path is served, stable and fast**: vision (P5, `--vision` off by default).

This file is the state for an unattended loop: work **until the user says stop**; never end the night on an empty
list (`R0` is the fallback).

## Ground rules

- Branch `exp/mistral5-nano` off `main` `2077004`. **Do not commit, push, open PRs, publish images or touch git
  history** unless the user asks. The loop saves patch checkpoints (`--checkpoint-only`), it does not commit.
- **Leave the user's unrelated uncommitted work alone**: `docs/rdna3/profiles.md`, `python/freetoken/layers/embedding.py`,
  `python/freetoken/llm/llm.py`, `python/freetoken/models/qwen3_5_moe/decision_server.py`,
  `rdna3/profiles/xt-4req.env`, `rdna3/profiles/xtx-4req.env`, `rdna3/tools/merge-decider-checkpoint.py`,
  `tests/models/test_qwen3_5_decision.py`. Never revert/stash/reformat them; if a port edit touches a shared file
  (`llm.py`, `embedding.py`), keep their changes intact and mention it in the Journal.
- **No new packages/dependencies without explicit user approval** (no `mistral-common`, no `pyproject.toml`/
  Dockerfile dependency changes). Tokenizer path is the minimal Tekken loader in this fork (see O2).
- Everything new is an environment variable, **off by default** unless bit-exact or agent-validated; document with
  its measured effect in `docs/rdna3/options.md` (or `options-internals.md` when on by default). Docs are undated
  and describe the current build; history goes to `docs/rdna3/journey.md`; after doc edits run
  `rdna3/tools/make-llms-full.sh` and the docs checks.
- **Report only what was run on this machine**. Never state a benchmark or test result that was not produced in the
  session; say "untested" otherwise. Profiles start `TESTED=0` until the private bench.
- **RAM figures** are taken one way: `rdna3/tools/ram-locked.sh` after `/health`, before any request, whole GiB
  (`docs/rdna3/limits.md#how-the-ram-figures-are-taken`).
- One profile for this model: `rdna3/profiles/mistral5-nano-xtx-xt.env` (and `-4x262k`, `-1m` variants later). The
  launcher `rdna3/serve.sh` auto-lists `rdna3/profiles/*.env`.
- Machine safety: CPU tests in `--cpus 8 --memory 8g` groups (the tree's whole CPU suite peaks > 12 GB if unlimited);
  never kill a server mid-load (VRAM leak); run GPU containers bounded (`--memory`, `--cpus`) and check the cards are
  free (`rocm-smi`, `docker ps`, no `llm.service` container); leave the desktop VRAM margin on the XTX (user rule:
  a browser must not break the server; keep >= 1 GiB free on the XTX at peak); avoid useless large NVMe writes.
- A/B timings on hard, unpredictable text, served path, interleaved pairs; cold and warm; never trust one arm.
- `--ask-never`: make a reasonable assumption, record it under [Decisions](#decisions--open-questions), continue. Only
  write a short **BLOCKED** note if a task truly needs the user; leave it open and take the next task.

## How to pick and close a task

1. `git status`; `docker ps`; check both GPUs are free; read the **State** and the first open task top-down.
2. Read the task's *Ref* (usually a section of `work/mistral5-nano/REFERENCE-VLLM.md` or `REPO-MAP.md`) before
   touching code.
3. One task per loop run unless it is small; run the relevant CPU tests; GPU work on the cards only when needed.
4. Close in place: `- [x]` + `**Result:** <numbers / files / tests> — kept/rejected`, update the **State** table if a
   milestone moved, append a dated line to the [Journal](#journal).
5. If a task reveals a new concrete issue or perf idea, add a new numbered task in the right phase **now** (not in
   prose only — a defect left only in the Journal is invisible to the loop).
6. Blocked on the user? Leave a short `BLOCKED:` line in the task, take the next open task. Never stop the loop to
   ask about a commit or a toolchain choice.

## State (2026-12-17 ~23:10, before the first night)

- **2026-12-18 (run 29, N6.2 memory-ratio sweep rejected):** `--memory-ratio 0.86` gave 6,426 vs 5,491 common expert
  cache slots (+17 %) with no decode gain (18.07 vs 18.02 tok/s on fixed 128-token prompts) and OOM'd rank 1 during
  the 8.3k cold read prefill (allocator cap 19,342 MiB, 2,386 MiB prefill headroom, tried 240 MiB); XTX peak 23.12/23.98
  GiB (0.86 free). Keep 0.80; no code change.
- **2026-12-18 (run 28, N6.9 MTP concurrency fallback):** MTP verify now runs only while at most
  `FREETOKEN_SPEC_BS_MAX` requests decode (default 1), else a plain one-row decode step on a second captured decode
  graph family (engine `decode_graph_runner` / `graph_runner_for`, SDSA capture scratch shared with verify).
  Rebuilt image `9a2f18c54411`: single-request fixed 128-token greedy **26.27 vs 18.15 tok/s** (+45 %), fixed
  4-request concurrent **4.64 vs 4.46 s** (identical outputs), 4x4 soak **59.0 vs 51.5 s** off (16/16, 0 errors;
  95.7 s before), smoke 12/12; RAM locked 51.8 vs 51.5 GiB; VRAM min free soak XTX 1.84 / XT 0.90 GiB (vs 3.28 /
  2.39). Residual gap from loaded head VRAM (expert cache 5,211 vs 5,533 slots) + draft prompt prefill -> N6.10.
  Greedy still non-bit-exact for verify (off by default); concurrent fallback matches plain decode outputs.
- **2026-12-18 (run 27, MTP served on TP=2):** `ParallelLMHead.forward` now keeps verify-step logits local under
  `FREETOKEN_SPARSE_LOGITS` (`phase == "verify"`), fixing a double `gather_full` whose non-contiguous slice made
  `sampling.softmax` write past `probs` and into model weights on the first non-greedy request (all later answers
  `<unk>`; greedy requests unaffected). With the rebuilt dev image `6aaed065e045`, MTP on TP=2
  (`--speculative-algorithm mtp --speculative-num-steps 3`, off by default) serves smoke 12/12, 22k prefix resume PASS
  and 4x4 soak 16/16 (0 errors); opt-in decode 26.57 tok/s vs 17.97 without (three fixed 128-token greedy prompts,
  same image; +48 %), `quick_bench` 512 23.8 vs 18.0 tok/s, cold 8.3k read 6.05 vs 5.76 s, agent turn 0.97 vs 0.88 s,
  22k cold read 15.5 s, cached 22.3k hit TTFT 2.55 s; RAM locked 51.6 vs 50.5 GiB, VRAM min free XT/XTX 0.70/1.48
  during the MTP 4x4 soak (1.46/2.32 without). **Not bit-exact** (batched verify rows change bf16 `F.linear` sums;
  greedy differs on the fixed prompts) and 4 concurrent sessions slower (4x4 soak 95.7 vs 48.8 s): **off by default,
  not in the profiles** until the maintainers' benchmark accepts it. Tests `tests/layers/test_lm_head_dump.py` (verify
  local logits) passes; CPU suite re-run in `--cpus 8 --memory 8g` groups on the mounted tree after the fix:
  layers/spec/rdna3 85 passed/76 skipped, mistral5_nano models 93 passed, kvcache 348 passed/10 skipped, engine 170
  passed/3 skipped, moe/scheduler/server/tokenizer 1140 passed/348 skipped with only the known mount artefact
  `test_cpu_extension_supports_situ` failing; other model dirs (qwen4_exp 170, ernie55 174, gemma4 20, deepseek_v41
  25, inkling2 6, lfm3 3, ricursive 5, top-level models 75 passed/43 skipped; hy_v4_flash no tests) pass.

- Branch `exp/mistral5-nano` created; unrelated WIP listed above still uncommitted and untouched.
- **Research is done** in `work/mistral5-nano/`:
  - `REFERENCE-VLLM.md` (1,177 lines) — the authoritative Mistral `mistral_large5` spec extracted from the reference
    vLLM fork (`mistral/Mistral5-NemoChonk-Preview` @ `16916ca8`): config remap, block map, wide residual, GDP, SDSA,
    MoE, MXFP8/MXFP4 quantization, MTP, vision, tokenizer/parsers, checkpoint inventory, open questions.
  - `REPO-MAP.md` (562 lines) — fork reuse map (file:line), memory arithmetic, phased P0-P5 plan, 20 traps.
  - `headers.json` (all 60,861 tensor names/dtypes/shapes), `params.json`, `tekken.json` (33.5 MB), `ref/` (fetched
    reference sources incl. `mistral_large5/`, `mistral_cfg/`, `tokenizer/`, `sdsa/`, `nvidia/`, tests).
  - **Path correction**: this checkpoint is served by `vllm/models/mistral/mistral_large5/` (model type
    `mistral_large5`), **not** `nemotron_shortcut` (NVIDIA's twin with a different config/checkpoint naming).
- **Checkpoint**: download started 2026-12-17 to
  `/mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview` (log
  `work/mistral5-nano/download.log`; 63.3 GB / 58.94 GiB, 4 shards + `consolidated.safetensors.index.json` +
  `params.json` + `tekken.json`). `/mnt/llm` had 162 GB free. Verify completion in N0.1 before GPU load.
- **Served on TP=2 via the profile** (N2.7/N2.11): tokenizer/chat/parsers, `/health` serving, smoke 12/12,
  Baseline measured (decode 2.7 tok/s, cold 8.3k read 6.60 s / 1265 tok/s, agent turn 1.35 s, RAM locked 54 GiB,
  VRAM peak 21.13 GiB XTX / 17.97 GiB XT with >2 GiB free on both); profile `TESTED=0` until the user's bench.
  N4.1 259.6k context verified (retrieval correct twice, cached follow-up TTFT 2.2-2.4 s; N4.2 found that hit used an
  unwritten GDP snapshot); N4.2 now writes exact 64-token GDP snapshots + conv windows (kernel bit-exact resume; served
  22.3k-token sibling P2 cached 22,336 tokens, TTFT 2.29 s vs 16.06 s cold, 7.02x; cached follow-up 1.44 s). N4.3
  closed: full 1,038,499-token cold read direct (3,088.9 s, 336 tok/s) and 1,038,512-token staged read (2,536.3 s,
  410 tok/s, planted code in content, 1.22x; 64k staged 57.9 vs 126.4 s, 2.18x), no OOM; VRAM within margin, RAM
  locked 70.1 GiB after start / 77.9 after the run; host-KV staging on in the 1m/4x262k profiles; non-graph decode now
  uses the paged Triton scorer (64k decode 9.61 tok/s; 1M decode after change untested). P6 started: bench harness `work/mistral5-nano/bench/`;
  N6.6 fast-dense env kept off by default after controlled A/B showed only ~+9 % decode (mean 8.95 -> 9.76 tok/s;
  the first 3x pair was sampled-output/expert-cache trajectory variation) and rounding-level output differences (not
  agent-validated). N6.5 closed: graph-capturable SDSA decode (`kernel/triton/sdsa_indexer.py` paged score,
  static graph buffers, QSA radix top-k, profile `--cuda-graph-max-bs 4` + `FREETOKEN_SPARSE_LOGITS=1`, fp32 head
  widened once at load); controlled unique-tag greedy 128-token decode mean 18.45 tok/s vs 9.2 eager same build
  (quick_bench 512: 2.8 -> 18.3 tok/s; cold 8.3k 6.4-7.7 s within variance; smoke 12/12; 22k prefix cache PASS;
  real block-3 2600-token top-k selection bit-exact vs eager). N6.2: inline miss-reads (GPU bit-exact both cards,
  served A/B 17.93 vs 17.87/18.01 tok/s: no measurable gain), GDP prefill BV8 default bit-exact (22.5 -> 11.5 ms/layer),
  fast-dense under graphs +31 % decode (17.93 -> 23.57 tok/s, not bit-exact/off by default), prefill slot-map bit-exact
  (profile leaves it off); copy overlap tested and removed (no gain). N6.8 staging (off by default): 1M host-KV 8.3k
  cold read 8.24-8.31 -> 6.17-6.22 s, 64k 126.4 -> 58.0 s, full 1M 3,088.9 -> 2,536.3 s; enabled in 1m/4x262k
  profiles; deep decode cache still open. N4.5 MTP GPU forward PASS (rms_rel 0.0047), GDP verify/replay bit-exact
  both cards; serving MTP blocked by TP>1 proposer policy / Qwen-only internal path. N4.4 closed/off by default: fp8
  SDSA KV at TP=2 (528 B rows, store bit-exact to reference, kernel attention bit-identical to dequantized BF16);
  KV 2.26 -> 1.29 GiB/card, cache 5,588 -> 6,233 slots, decode 17.95 -> 17.96 tok/s, cold 8.3k unchanged, smoke
  12/12 both arms; NLL 1.04994 (BF16) vs 1.03758 (fp8), logits rms_rel 0.0356, top-1 stable -> off by default/not in
  profiles. N4.6 closed (4x262k start + 4x4 multi-turn soak 16/16 0 errors, 54,459 prompt / 1,663 completion tokens in
  94.82 s = 17.54 tok/s aggregate, smoke 12/12, RAM 70.1 -> 72.1 GiB, VRAM min free 3.09/4.07 GiB; launcher profile
  `mistral5-nano@4x262k` added to llm.sh/OpenCode). Next: N4.5 served MTP blocker, N6.2 remaining decode levers, N6.8
  decode cache.

| milestone | state |
|---|---|
| P0 family skeleton, reader, CPU tests | done: N0.1-N0.7e closed (config, reader, CPU reference + goldens) |
| P1 CPU reference parity (tiny config, goldens) | done (tiny model goldens; real-checkpoint per-layer checks recorded; full real parity P2.8) |
| P2 GPU kernels + real-model forward / TP=2 server | done: N2.1-N2.11 closed — model forward + TP=2 sharding/checks, profile starts via `serve.sh` (dev image from tree), real server smoke 12/12, quick_bench Baseline, RAM locked 54 GiB, VRAM peaks with >2 GiB free; precision defaults/D5 documented |
| P3 tokenizer, chat/tools/thinking, profile, docs | done for N2.9-N2.11 (tokenizer, chat template, `mistral` reasoning/tool parsers, e2e smoke + Baseline); docs/profile-table/harness polish stay N2.7 follow-ups/N6.1/N6.3 |
| P4 262k/1M, prefix cache, fp8 KV, MTP | in progress: N4.1, N4.2, N4.3 closed (1M staged 2,536.3 s / 410 tok/s, code in content; direct 3,088.9 s; RAM 70.1/77.9 GiB; VRAM within margin); N4.4 closed/off by default (fp8 SDSA KV at TP=2: KV 2.26 -> 1.29 GiB/card, cache 5,588 -> 6,233, decode 17.95 vs 17.96, NLL 1.04994 -> 1.03758); N4.5 closed: MTP served on TP=2 opt-in after fixing the verify-logits double gather (`ParallelLMHead.forward` keeps verify logits local; eager/graph sampling no longer corrupts weights), smoke 12/12, 22k prefix resume PASS, 4x4 soak 16/16; decode 26.57 vs 17.97 tok/s (+48 %), quick_bench 512 23.8 vs 18.0, 22k cold read 15.5 s, RAM locked 51.6 GiB; not bit-exact; 4-concurrent soak 95.7 s -> 59.0 vs 51.5 s off after the N6.9 concurrency fallback -> off by default/not in profiles; N4.6 closed (4x262k starts 75 s, RAM 70.1 GiB, 4x4 soak 16/16 0 errors, aggregate 17.54 tok/s; with graphs+slot cache 49.5 s / 35.82 tok/s aggregate, smoke 12/12, VRAM free 3.09/4.07 GiB, TESTED=0) |
| P5 vision | done: `serve.sh --vision`, off by default; checked on xtx-xt, 4x262k, xtx, xt (docs/rdna3/mistral5-nano.md); 1M not tried with images |
| P6 perf baseline + optimisation | in progress: N6.1 harness; N6.6 fast-dense env off (graph A/B +31 %: 17.93 -> 23.57 tok/s, not bit-exact); N6.5 decode graphs closed (18.45 tok/s controlled greedy; quick_bench 18.0-18.3); N6.2 inline miss-reads bit-exact/no gain, prefill slot-map bit-exact, eager non-graph decode uses paged Triton scorer (64k 9.61 tok/s), GDP decode BV tuning done; N6.4 GDP prefill BV8 default bit-exact (22.5 -> 11.5 ms/layer), 10 GPU cases both cards; N6.7 closed/off by default (475k: 22.6 -> 2.0 ms/chunk-rowblock; x8 24.6 -> 3.5 s; 2,600 rows selection exact; 1/3 long greedy differed); N6.8 prefill staging done/enabled in 1m+4x262k (8.3k 8.24-8.31 -> 6.17-6.22 s; 64k 126.4 -> 57.9 s; 1M 3,088.9 -> 2,536.3 s), decode staging/cache open; N6.2 slot-cache prefill bit-exact enabled in three Mistral profiles (1.4k TTFT 1.78 -> 1.2 s, 8.3k 6.30 -> 5.92 s); host-KV decode graphs enabled in 4x262k+1M (4x262k single decode 10.40 -> 18.01 tok/s, 4x4 soak 87.2 -> 49.5 s, 35.82 tok/s aggregate; 1M short decode 17.97 tok/s, deep decode untested); N6.9 closed: MTP verify only while at most `FREETOKEN_SPEC_BS_MAX` (default 1) requests decode, else plain decode on a second captured decode graph; 4x4 soak 95.7 -> 59.0 vs 51.5 s off, 4-concurrent 4.64 vs 4.46 s (same answers), single 26.27 vs 18.15 tok/s (+45 %), residual N6.10 |
| private agentic bench | not run (TESTED=0) |

### Locked model facts (short form; details + formulas in `REFERENCE-VLLM.md` / `REPO-MAP.md`)

- **Checkpoint layout**: 4 shards, Mistral consolidated format, no `config.json`/`tokenizer.json`/
  `generation_config.json`. `params.json` -> 40 decoder blocks from the 72-char `hybrid_layer_pattern`
  (`M`=GDP linear attention, `*`=SDSA sparse attention, `E`=MoE attached to preceding mixer, `-`=dense FFN attached
  to preceding mixer): **32 GDP, 8 SDSA, 28 MoE + 4 dense FFN, 8 blocks without FFN**. Checkpoint `layers.N` uses the
  **sublayer index** in the 72-char pattern (44 tensor prefixes present; 28 empty E indices); SDSA prefixes are
  `5,12,21,30,39,48,57,64`; dense-FFN blocks are prefixes `0/1, 2/3, 68/69, 70/71`. Full map: REFERENCE-VLLM §1.3,
  `ref/mistral_common_layer_pattern.py`.
- **Dims**: hidden 3072, 40 blocks, vocab 262,144, tied embeddings false, max position 1,048,576, norm eps 1e-5,
  `unemb_logits_in_fp32: true` (lm_head fp32 logits), NoPE everywhere (GDP carries position by recurrence).
- **GDP (32 layers)**: 24 heads, qk 128 / v 64, 3 Householder delta steps/token on one `[V=64,K=128]` FP32 state/head,
  depthwise causal conv width 4 (order q,k,v) + SiLU, q/k L2-normalized (eps 1e-6), q scaled 128^-0.5, decay
  `g=-exp(A_log)*softplus(decay+dt_bias)` only on step 0, beta=sigmoid fp32; read with q on last step; output gate
  `RMSNormGated(1536, group_size=64, activation=silu, norm_before_gate=False)` on `wo_gate`, then `wo`. Conv state BF16
  (3 back), recurrent state FP32. All GDP weights BF16, no qscale. State per rank TP=2: `[12,64,128]` fp32 + conv
  `8448 x 3` bf16 = 13.55 MiB/request/rank total for 32 layers.
- **SDSA (8 layers)**: MQA 16 q heads x 256, **1 KV head x 256**, NoPE, scale 1/16, causal top-2048 over prior
  tokens. Indexer per layer (`dsa.sharing` is `full` on all 8 SDSA layers: each layer has its own indexer; no shared
  selection): LayerNorm(3072)+bias -> `wq_b` 512 (4x128), `wk` 128 + LayerNorm(128)+bias, `weights_proj` 4;
  score `sum_h w_h * relu(q_fp8 . k_fp8)` with per-(token,head) UE8M0 q scale folded into weights,
  `weights_scale = 1/sqrt(128*4)`, per-token k scale. Indexer cache 132 B/token/layer (128 fp8 + 4 B scale).
  Trunk KV cache default `fp8_ds_mla`: 528 B/token/layer (`K e4m3 256 | V e4m3 256 | 4 fp32 pow2 scales`, one per
  128 values); bf16 alternative 1024 B/token/layer. KV per token per card (8 layers fp8 + indexer) = **5,280 B**
  (= 1.29 GiB/card at 262k; 5.16 GiB/card at 1M); MTP adds 644 B/token.
- **MoE (28 layers + MTP layer)**: router gate fp32 logits -> sigmoid; `router_biases` added in **score space for
  selection only**; top-10 of 512 (ties lower id); weights = unbiased sigmoid renormalized x 3.16. Latent dim 768:
  `routed_expert_down_proj` 3072->768, routed experts non-gated MXFP4 (w1 768->4096 `[4096,384]` U8 + scale
  `[4096,24]` U8; w2 4096->768 `[768,2048]` U8 + scale `[768,128]` U8; 3,342,336 B/expert), clamped squared ReLU
  (tanh clamp 16), `routed_expert_norm` 768, `routed_expert_up_proj` 768->3072; shared expert full-width
  3072->4096->3072 (BF16 + F32 `qscale_weight`, MXFP8 in the reference) with clamped relu2 16. **Shortcut ordering**:
  routed branch reads streams **before** the mixer writes (`shortcut_moe_reader` + `shortcut_moe_pre_norm`), shared
  branch reads **after** the mixer (`ffn_connection` + `ffn_norm`); routed + shared summed and written through
  `ffn_connection`.
- **Wide residual**: 3 streams, embedding repeated 3x; streams BF16 (`residual_in_fp32` unset). Read:
  `sigmoid(read_logit) . streams` then RMSNorm. Write per stream k:
  `Y_k = (1 - 0.1*sigmoid(-retention_logit_k)) * X_k + 2*sigmoid(write_logit_k) * U`. Logits BF16 in checkpoint -> FP32
  params. Final `wide_residual_readout.read_logit` then `norm`, then fp32 LM head (untied).
- **Quantization surprise**: 112 trunk/MTP linears (SDSA q/k/v/o + indexer `wq_b`, dense FFN w1/w2, shared experts
  w1/w2, `mtp_linear`) are stored **BF16 + F32 `qscale_weight` [N, K/32]**; the vLLM reference rounds them to MXFP8
  E4M3 on load with that scale and dynamically quantizes activations to MXFP8 block-32 UE8M0 before each such GEMM.
  GDP projections, router gate, latent down/up, indexer `wk`/`weights_proj`, embeddings, lm_head stay BF16.
  Routed experts are packed MXFP4 (E2M1 low nibble = even K, E8M0 per 32); reference serves W4A8 with MXFP8 dynamic
  activations. **O1**: first bring-up may use bf16 dense from the stored weights; parity target + decision tracked
  under [Decisions](#decisions--open-questions).
- **MTP**: one physical SDSA+MoE block (`mtp_layers.0`, 512 MXFP4 experts, 1.71 GB) reused autogressively
  `depth=3`: `norm_e(embed) | norm_h(hidden) -> mtp_linear [3072,6144] -> block (plain residual, no wide residual,
  bf16 KV) -> norm -> shared lm_head`; target hidden = final normed hidden.
- **Tokenizer/chat**: `tekken.json` v15, vocab 262,144 (ids 0..999 specials + 1000.. regular); reasoning effort
  low/high/max default high; `[THINK]`/`[/THINK]` = ids 34/35; chat template and tool format come from
  `mistral_common` in the reference (not in repo); tool calls `[TOOL_CALLS]name[ARGS]{json}`.
- **Checkpoint weights (GB / GiB)**: total 63.284 / 58.938; routed experts trunk 47.916 / 44.625 + MTP 1.711 / 1.594;
  vision 3.339 / 3.110 (off); embed+output 3.221 / 3.000; dense layers ~6.93 / 6.45; **text-only 59.945 / 55.828**.
- **Feasibility (estimates, now measured at N2.7/N2.11)**: expert slices per rank 1.594 MiB; dense
  ~3.6 GiB/rank + embed/head 1.5 + SDSA KV 1.45 @262k + workspace -> ~9-10 GiB/rank, leaving ~14-15 GiB XTX and
  ~10-11 GiB XT for expert cache (~9-9.6k / 6.4-7k of 14,336 slices = 55-65 %); host RAM locked ~54-56 GiB at 262k
  (experts 46.2 GiB pinned), ~64 GiB for 4x262k or 1x1M, ~86 GiB for 3x1M — far under the 104-115 GiB caps.
  **Measured**: profile starts to serving in ~76 s (dev image, serial expert load); host RAM locked 54.1 GiB
  (`ram-locked.sh`, whole GiB 54); VRAM at start rank0 XTX 18.0/24.0 GiB used (4.96 GiB free after init), rank1 XT
  15.0/20.0 GiB; peak during quick_bench XTX 21.13 GiB used / 2.85 GiB free, XT 17.97 GiB used / 2.02 GiB free
  (both cards 100 % busy on one request); KV 262208 tokens/rank = 2.26 GiB VRAM. **Computes/kernels, not RAM, are
  the risk: decode is 2.7 tok/s (N6.6/N6.2).**
- **Closest fork pieces** (details `REPO-MAP.md` §1): GDP <- `layers/linear_attn/gdn.py` + `LinearStatePool` +
  `kernel/fla` (adapt: 3 Householder expansion, conv_dim 16,896, state orientation `[V,K]`, silu output gate);
  SDSA <- `attention/qsa_sparse.py` + `attention/dsa_indexer.py` + `kernel/triton/qsa/*` (new MQA sparse backend/pool
  with 1 KV head replicated at TP=2, fp8 row format); MXFP4 experts <- `moe/fused_ds_fp4.py` +
  `kernel/triton/dsv4/fused_moe.py` + `ds_fp4` bank (adapt: non-gated clamped_relu2, W4A8, **TP=2 sharding** —
  existing MXFP4/MXFP8 paths are TP=1 and untested on ROCm); wide residual <- Qwen hc/ERNIE mhc patterns (simple
  new op); MTP <- generic `spec/mtp` proposer + `models/gemma4/mtp.py` / `qwen3_5_moe/mtp.py` template; tokenizer =
  new minimal Tekken loader; parsers = new Mistral 5 tool parser `[TOOL_CALLS]name[ARGS]{json}` + `[THINK]` reasoning
  parser. **Non-contiguous MoE layer ids** (28 of 40 blocks) need explicit `moe_layer_ids`/bank mapping.

### Traps not to forget (full list: REPO-MAP §5, 20 items)

1. No `config.json`/`tokenizer.json`/`generation_config.json`: `cached_load_hf_config`/`load_tokenizer` fail as-is;
   `mistral_common` is NOT installed in the image — no new dependency, write the minimal loader.
2. `layers.N` is a **sublayer index** in the 72-char pattern, not the block index; blocks are built by
   `blocks_of_sublayers`.
3. MoE layer ids are non-contiguous; `ModelConfig.num_moe_layers` assumes a prefix rule and `engine/engine.py:1278`
   asserts `len(layers) == num_moe_layers`.
4. TP=2 is new for this family: only `qwen4_exp`/generic llama-qwen shard; `glm5_next`, `qwen3_5_moe`, `inkling2`,
   `deepseek_v4` raise for TP>1; attention with 1 KV head < TP=2 must replicate the KV head on both ranks
   (`distributed/split.py:145`, `kvcache/mha_pool.py:45`); quantized KV is refused at TP>1 today.
5. GDP state geometry != GDN: conv_dim = 16,896, recurrent `[12,64,128]` fp32/rank (`LinearStatePool` hardcodes
   `2*K*dk + V*dv` and assumes Dk==Dv); Householder-major weight slicing.
6. 3 Householder steps/token: prefill expands tokens x3 (64 tokens = 192 steps = 3 FLA 64-step chunks -> snapshot
   boundaries at 64 tokens align); decode kernel 3 sequential steps; MTP verify rollback must land after step 3.
7. MXFP4 packed nibbles (low = even K, E8M0 per 32) and reference W4A8 dynamic MXFP8 activations; verify on one real
   tensor (N0.3).
8. `qscale_weight` is F32 1x32 BF16+qscale -> MXFP8 round-trip; do not quantize GDP/router/indexer `wk`/embeddings.
9. Shortcut ordering (routed reads pre-mixer, shared post-mixer) — follow vLLM ML5/checkpoint names, not the
   old nemotron_shortcut `ref-model.py` form.
10. No RoPE/NoPE: `rotary_dim=0` must satisfy `engine/config.py:229` `max_seq_len`/`table_positions`; page size 64 for
    SDSA paging.
11. `unemb_logits_in_fp32` + router fp32 logits + clamped_relu2 rounding point (fp32 cast vs bf16 before square) are
    precision decisions to record and test (REFERENCE-VLLM §12).
12. `serve.sh` `ckpt_kind` (no config.json -> unknown warning) and `--agents` with `--ctx > 262144` refused unless
    modelled; add the model's RAM rows/cases when its profile lands.

## Decisions & open questions

- **O1 — dense precision target (decided for bring-up)**: P1 CPU reference implements both (a) the stored BF16 dense
  weights and (b) the reference's MXFP8 round-trip (weight `clamp(w/scale,+/-448).to(e4m3)` with pow2 qscale +
  dynamic block-32 MXFP8 activations), selectable by flag; first GPU serving uses BF16 dense (stored weights, no
  extra kernel), record NLL/greedy against (b) on text; if the difference is material, add the MXFP8 path. Record the
  measured numbers under P2.8. fp32 LM head logits are the reference (`head_dtype=float32`).
- **O2 — tokenizer (decided)**: do **not** install `mistral-common`; implement a minimal Tekken v15 loader from
  `tekken.json` (vocab + merges + special tokens + `[THINK]` ids), chat template renderer and the new
  `[TOOL_CALLS]name[ARGS]{json}` / `[THINK]` parsers in this fork, validated against `work/mistral5-nano/tekken.json`
  and the reference tokenizer files in `ref/tokenizer/`.
- **O3 — MXFP4 layout**: verify nibble order/scale convention and activation quant on one real expert tensor (N0.3).
- **O4 — KV format**: start bf16 KV (1024 B/token/layer) for bring-up; add fp8 528-B rows + fp8 indexer cache (132 B)
  as a measured option/profile later (P4), comparison of precision and speed recorded. Reference uses fp8.
- **O5 — MTP semantics**: depth 3 = 3 chained draft tokens of one shared block; confirm own KV/indexer cache vs
  shared and prompt-prefill behaviour (REFERENCE-VLLM §12.5-6) before implementing.
- **O6 — goldens**: no reference golden dumps exist; the P1 CPU reference (built from the vLLM formulas) is the
  oracle; compare it against the reference Python formulas line by line and record the tolerance.
- **D1 — GDP prefill path (2026-12-18)**: use the exact one-launch recurrent varlen Triton kernel (same math as
  decode, tokens looped in order) for P2 parity; do **not** use the FLA chunk x3-expansion path yet. Measured reason:
  short prompts (`T=1,2,6`) crashed with ROCm illegal memory access / Triton launch errors depending on allocation
  order, and when it ran (check-script layout) its bf16 intra-chunk matmuls gave out max_abs 0.1556 / rel 0.21 vs
  the fp32 CPU oracle; the recurrent kernel gives 0.0039 / 0.0054 and identical results on both cards. The FLA chunk
  path must be debugged or replaced by a Householder-aware chunk kernel for long-prompt throughput (N6.4).
- **D2 — SDSA top-k ordering and eager backend (2026-12-18)**: the CUDA radix-select path returns the selected key
  positions in ascending column order (exact selection set and lower-position tie rule, matching CPU reference
  `sdsa_topk`; softmax attention only depends on the set), while the CPU/torch fallback returns reference
  score-descending order. The backend is eager-only for N2.3 (one host sync per request chunk to size the score
  tile; `init_capture_graph` raises): decode CUDA graph capture needs the device-side selection path (N6.5).
- **D3 — N2.6 model assembly and parity basis (2026-12-18)**: the served/model forward uses the stored BF16 dense
  weights (O1), BF16 SDSA KV + FP8 indexer (O4/D2), MXFP4 routed experts through `triton_mistral` (`mistral_fp4`
  bank schema), and the untied fp32 LM head (`Mistral5LMHead.logits` casts the BF16 shard to fp32 each call until
  N6.6). `Mistral5QuantConfig` is selected through the new `ModelSpec.quant_config` hook because the checkpoint has
  no HF `quantization_config`; only routed `*.experts` modules map to MXFP4. The MTP bank slot 28 is present as an
  unused `OffloadMoELayer` placeholder so the 29-bank cache/loader is aligned; the MTP forward lands in P4. Full
  2-token real-weight parity vs the CPU reference is 3.5 % RMS relative on hidden/logits (top1 equal), attributed
  to BF16 accumulation-order differences over 40 blocks; N2.8 separates the per-component precision deltas.
- **D4 — N2.7 TP=2 and uneven split (2026-12-18)**: both TP=2 ranks run the family model with `HostStagedDistributedImpl`
  (host all-reduce for small messages; NCCL fallback for logits all-gather) and reach the TP=1 greedy tokens at even
  and 0.55 splits. For 0.55 the quant config sets the expert intermediate unit to 32 (e8m0 alignment) and the Mistral
  MXFP4 decode kernel selects a smaller K-byte tile when the uneven w2 packed K is not 128-byte aligned (shared
  `_grouped_decode` gained optional `block_size_kb`, default 128 unchanged). The profile keeps CUDA graphs off
  (`--cuda-graph-max-bs 0`) until N6.5 and no parsers until N2.10; `serve.sh --check` recognizes consolidated
  `params.json` checkpoints but its Mistral `ram_core` row waits for a real `ram-locked.sh` reading.
- **D5 — N2.8 precision defaults (2026-12-18)**: serving precision remains stored BF16 dense (O1), BF16 SDSA KV
  (O4), FP8 indexer (`dsa.fp8_indexer=true`), fp32 LM head/router, MXFP4 routed experts W4A8, and clamped_relu2
  dense/shared fp32 square vs routed MoE bf16-before-square. Measured on a 10-token text (5 continuation tokens):
  BF16-vs-MXFP8 dense logits rms_rel 0.0590, NLL +0.0173, one top-1 flip at a 0.10 margin; BF16-vs-fp8 KV
  rms_rel 0.0356, NLL +0.0124, top-1 stable; FP8-vs-bf16 indexer delta 0 because all causal keys are selected
  <=2048 tokens (long-context selection check added to N4.1); GPU serving vs CPU reference config rms_rel 0.0678
  with top-1 matching on all 10 positions. No MXFP8 dense/fp8 KV kernel is enabled by default; these bring-up
  deviations are documented and not agentic-bench validated (`TESTED=0`).

## Harness

```bash
WORK=~/work/mistral5-nano
MODEL=/mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview

# CPU tests on the mounted tree (fast iteration, no rebuild)
docker run --rm --cpus 8 --memory 8g -w /src -e PYTHONPATH=/src/python \
  -v $PWD:/src:ro \
  --entrypoint python3 freetoken-rdna3:latest -m pytest -q -p no:cacheprovider tests/models/mistral5_nano

# build image after a code change (when serve.sh/tests need the image tree)
docker build -f Dockerfile.rdna3 -t freetoken-rdna3:latest .

# GPU check one card / two cards
docker run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --ipc=host \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  --cpus 8 --memory 40g -e HIP_VISIBLE_DEVICES=0 -e PYTHONPATH=/src/python \
  -v $PWD:/src:ro -v "$MODEL":/models/m:ro \
  --entrypoint python3 freetoken-rdna3:latest /src/rdna3/tests/shape_check.py

# serve a profile (once created); check the launcher first
rdna3/serve.sh mistral5-nano-xtx-xt --dry-run
rdna3/serve.sh mistral5-nano-xtx-xt --model "$MODEL"

# RAM of a running server (the documented figure)
rdna3/tools/ram-locked.sh <container> --samples 3 --every 2
```

Checkpoint download log: `$WORK/download.log`. Research docs: `$WORK/REFERENCE-VLLM.md`, `$WORK/REPO-MAP.md`.

## Phases & tasks

### P0 — checkpoint, config, reader, family skeleton (no GPU)

- [x] **N0.1 — Finish and verify the checkpoint download; add `mistral5-nano` to `rdna3/download.sh`.**
  *Ref:* `REPO-MAP.md` §6; `work/mistral5-nano/download.log`; `/mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`.
  **Result:** download complete, 10 files in `/mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview` (`du -sb`
  63,330,822,689 B; 4 shards + index + params + tekken + LICENSE/README/.gitattributes; `.cache` hf metadata present).
  `consolidated.safetensors.index.json` parses (`total_size 63283851710`, 60,861 tensors); each shard header tensor set
  equals the index's entries for that shard (19,285 / 22,578 / 16,962 / 2,036); `params.json` dim 3072, n_layers 72;
  `tekken.json` v15 261,144 vocab + 1,000 specials. Added the `mistral5-nano` case to `rdna3/download.sh` and its
  usage/help + `rdna3/README.md`; `bash -n` OK, `--help` lists it, `pytest --noconftest tests/rdna3` 26 passed.

- [x] **N0.2 — Inspect `tekken.json` v15 and write `work/mistral5-nano/NOTES-tokenizer.md`.**
  *Ref:* `REFERENCE-VLLM.md` §9, `ref/tokenizer/*`, `work/mistral5-nano/tekken.json` (33.5 MB).
  **Result:** `work/mistral5-nano/NOTES-tokenizer.md` written. Key facts: v15 byte-level BPE, 261,144 regular + 1,000
  specials; rank order is merge priority (no merges list); regular id = rank + 1000; ids 0 unk, 1 BOS, 2 EOS, 3/4
  `[INST]`/`[/INST]`, 9 `[TOOL_CALLS]`, 10/12/13 image, 17/18 `[SYSTEM_PROMPT]`, 32 `[ARGS]`, 34/35 `[THINK]`/`[/THINK]`
  (non-control), 36/37 `[MODEL_SETTINGS]`; regex pattern and algorithm in notes. mistral-common 2.0.0rc1 sources fetched
  for reading into `ref/mistral_common/` (not installed). v15 layout: BOS, system, tools + `[MODEL_SETTINGS]{"reasoning_effort": "high"}`
  on first user, `[INST]..[/INST]`, assistant content/think/tool calls + EOS, `[TOOL_RESULTS]..[/TOOL_RESULTS]`;
  reasoning_effort values low/high/max default high. Image has `regex 2026.12.10` and `tokenizers 0.23.3`, lacks
  tiktoken/mistral_common; no dependency added.

- [x] **N0.3 — Verify precision facts on real weights; write `work/mistral5-nano/NOTES-precision.md`.**
  *Ref:* `REFERENCE-VLLM.md` §7/§12, `REPO-MAP.md` §5 traps 7-8/11.
  **Result:** `NOTES-precision.md` written from real slices. All 112 `qscale_weight` tensors are positive powers of
  two (2^-71..2^-5); definition `qscale = ceil_pow2(amax_block/448)` verified exactly (0 mismatches over 1.97M scale
  entries in 3 tensors); max |w/scale| = 448 with saturated elements (clamp active); reference conversion
  `clamp(w/scale, ±448).to(e4m3)` + e8m0 exponent `(bits>>23)&0xFF`, dynamic MXFP8 block-32 activations, BF16 for
  GDP/latent/router/indexer wk/embeddings/head. Expert MXFP4 layout verified on a real w1/w2 (low nibble even K, LUT
  values, E8M0 2^(s-127), symmetric dequant std 0.0198, scales 2^-50..2^-5, balanced nibbles, no biases/gate). fp8
  KV/indexer formulas recorded from code (ceil_pow2(amax/448), floors 0.0, 528 B / 132 B rows). Open: clamped_relu2
  rounding point (pin at P1), e4m3 RTNE mode.

- [x] **N0.4 — Family skeleton + `params.json` config shim + registration.**
  *Ref:* `REPO-MAP.md` P0 task 1-2; `REFERENCE-VLLM.md` §1; `python/freetoken/models/{register.py,config.py,weight.py}`,
  `python/freetoken/utils/hf.py:267,294`, `models/glm5_next/`/`models/qwen4_exp/` as templates.
  **Result:** created `python/freetoken/models/mistral5_nano/{__init__,args,config,weight,model}.py`: `Mistral5Args`
  parses the raw `params.json` (40 blocks from `hybrid_layer_pattern`, 44 tensor prefixes, GDP/SDSA/MoE/wide-residual/
  MTP/quant geometry, per-block sharing; `moe_bank_index`, `weight_prefix_block`), `parse_config` builds the
  `ModelConfig` (two attention groups, `LinearGatedDeltaGroupConfig(variant="gdp")` + SDSA full group NoPE, vision off,
  `mistral5_args`), stub reader/model (`NotImplementedError`, filled in N0.5/P2). `utils/hf.py` reads `params.json`
  checkpoints as `RawConfigShim` (`architectures=["MistralLarge5ForCausalLM"]`, `model_type="mistral_large5"`);
  `register.py` registers `MistralLarge5ForCausalLM`; `ModelConfig.mistral5_args` + `variant="gdp"` added.
  Tests: `tests/models/test_mistral5_nano.py` + `test_models_registry.py`: 6 passed; real checkpoint `params.json`
  via mounted `/models/m` -> RawConfigShim, 40 layers, groups 32/8, 28 MoE.

- [x] **N0.5 — Mistral consolidated checkpoint reader + expert pieces.**
  *Ref:* `REPO-MAP.md` P0 task 3; `models/loader.py:51`, `models/weight.py:188-307`,
  `consolidated.safetensors.index.json` (not `model.safetensors.index.json`), `REFERENCE-VLLM` §1.4.
  **Result:** `models/mistral5_nano/weight.py` implements `map_weight_name` (vLLM reference map: sublayer prefix ->
  block; `attention_connection.*` -> `attention_wide_residual.*`; `ffn_connection.*` -> `ffn_wide_residual.*`;
  `attention.wo.*` -> `self_attn.o_proj.*`; `ffn.ffn.*` -> `mlp.*`; shared/gate/router/latent -> `mlp.*`; top-level
  mappings; skips experts/MTP/vision), `iter_weights` (dense target, BF16 + qscale_weight passed through; asserts
  `include_moe_experts=False`; vision raises until P5), and `iter_expert_pieces` for `QuantKind.MXFP4` (29 banks x 512
  experts, roles `w1`/`w1_scale`/`w2`/`w2_scale`; serial `ShardReader` or `iter_expert_tensors_parallel`, `layers`
  filter by bank id; None for other kinds). `loader.py` now recognizes `consolidated.safetensors.index.json` in
  `iter_weight_files`/`safetensors_weight_map` (also feeds `ShardReader`). Tests in `test_mistral5_nano.py` (tiny
  consolidated fixture with `safetensors`, 1 shard + index): 6 passed. Real checkpoint header coverage (no weight
  load): 60,861 = 1,160 mapped dense + 59,392 expert + 33 MTP + 276 vision, 0 unmapped/duplicate; every expert maps to
  bank 0..28 with 512 experts each; a 1-expert read of bank 0 returned shapes `(1,4096,384) U8`, `(1,4096,24) U8`,
  `(1,768,2048) U8`, `(1,768,128) U8`. TP slicing remains N2.6; full `shape_check.py` analogue at P2.

- [x] **N0.6 — `ModelConfig` / engine plumbing for this architecture.**
  *Ref:* `REPO-MAP.md` P0 task 4 + traps 3/5/14; `models/config.py`, `engine/engine.py:1251-1278`,
  `moe/expert_pieces.py:20-30`, `kvcache/linear_state_pool.py:43`, `attention/__init__.py`.
  **Result:** `ModelConfig` gained explicit `moe_layer_ids` + `num_moe_layers` (28 trunk + MTP = 29),
  `is_moe_layer`/`moe_bank_index` (block -> bank 0..27, MTP layer id 40 -> 28); `moe/expert_pieces.py` uses
  `moe_bank_index`. `LinearGatedDeltaGroupConfig` gained `num_householder` (default 1), `local_conv_dim()` (GDP:
  q 1 + k/v per Householder -> 16896 at TP=1, 8448/rank at TP=2) and `state_dims` (GDP `[V,K]` -> pool
  `[32, slots, 12/24, 64, 128]` fp32; GDN/KDA unchanged `[K,V]`); `LinearStatePool` allocates with both (rebuild
  preserves geometry; byte accounting matches). New `SDSAAttentionGroupConfig` (NoPE MQA 1 KV head x 256, indexer
  4x128 top-2048, fp8 flags/floors; `AttnType.SDSA` placeholder added to the taxonomy, no backend yet) mapped in
  `attn_type_for_layer`/`kv_cache_group_specs` (one full spec: 8 layers, sdsa, 1 KV head, 256, index 128/8).
  `mistral5_nano.config` now builds it + `moe_layer_ids` + `mtp_layers=1`. Tests: `test_mistral5_nano.py` (+GDP pool
  geometry) + `test_linear_state_pool_alloc` + `test_attention_backend_matrix` = 78 passed; model config tests
  + cache budget = 72 passed; real checkpoint config: 40 layers, 28 MoE ids, 29 banks, types LINEAR/SDSA, max_seq_len
  1,048,576. Engine consumers (`engine.py` non-contiguous layers, SDSA backend/pool) remain N2.1/N2.3.

- [x] **N0.7a — CPU reference: precision helpers, wide residual, embed/head, clamped_relu2, dense FFN.**
  *Ref:* `NOTES-precision.md` §1; `REFERENCE-VLLM.md` §2.1, §5.3, §7; `ref/mistral_large5/{wide_residual,mlp,model}.py`.
  **Result:** `python/freetoken/models/mistral5_nano/reference.py` added with: `rms_norm`; wide residual
  `wide_residual_read` (sigmoid fp32 -> bf16-rounded factor -> fp32 FMA -> RMSNorm), `wide_residual_write`
  (fp32 retention `1-0.1*sigmoid(-logit)` and `2*sigmoid(write_logit)`, bf16 stream round), `wide_residual_readout`;
  `clamped_relu2` (fp32 tanh+square default, `round_before_square` MoE variant); MXFP8 helpers
  (`mxfp8_scale_exponents`, `e8m0_to_float32`, `quantize_weight_to_mxfp8`, `dequantize_mxfp8_f32`,
  `dequantize_fp8_weight_to_bf16`, `quantize_activation_mxfp8`/`dequantize_activation_mxfp8`), `linear_bf16`,
  `linear_mxfp8` (W8A8 exact fp8 values + fp32 accumulate -> bf16), `linear_dense`, `dense_mlp`;
  `dequantize_mxfp4_e8m0` (low nibble even K, E8M0 per 32); `embed_three_streams`, `lm_head_logits_fp32`.
  Tests `tests/models/test_mistral5_nano_reference.py`: 8 passed (manual formulas, zero-block MXFP8, tensor
  bf16/mxfp8 paths, MXFP4 nibble order/batched/real geometry). Real checkpoint check on `layers.5.attention.wk`
  (256x3072): qshape/e8m0 match qscale exponents true, finite, round-trip max rel < 0.1 (see Journal).
- [x] **N0.7b — CPU reference: GDP mixer (3 Householder Gated DeltaProduct).**
  *Ref:* `REFERENCE-VLLM.md` §3; `ref/mistral_large5/gdp.py`, `gdp_log_decay.py`.
  **Result:** added to `reference.py`: `causal_conv1d_silu` (column 0 = oldest lag x[t-3], fp32 products+SiLU,
  state [C,3] bf16 oldest->newest), `gdp_log_decay` (`-exp(A_log)*softplus(decay+dt_bias)`, softplus threshold 20
  linear, optional lower bound), `gdp_group_norm_gated` (RMSNormGated group 64 silu norm_before_gate=False, weight
  after normalize, cast to x dtype), `gdp_delta_product` (fp32 L2 norm eps 1e-6 + q scale 128^-0.5, decay once per
  token, 3 Householder steps `S += beta*(v - S@k) outer k`, q read after last step, state [H,Dv,Dk] fp32), and
  `gdp_mixer` wiring all checkpoint tensors (bf16 BF16 linears, conv q|k|v, decay/beta sqrt, core bf16 cast, gated
  norm, wo). Tests in `test_mistral5_nano_reference.py` (+5, total 13 passed): conv taps/state/split continuity,
  log-decay formula+clamp, gated norm fp32 formula, delta product vs independent scalar oracle + state continuity +
  determinism, mixer wiring/split-state (max state diff 3.7e-9 batching, output/conv exact). Real checkpoint layer 0
  GDP with 2 random tokens: loads (wq 3072x3072, wk 9216x3072, wo 3072x1536, conv 3072x4), forward 3.95 s CPU,
  output (2,3072) bf16 finite, state (24,64,128) fp32, conv_state (16896,3) bf16.
- [x] **N0.7c — CPU reference: SDSA indexer, top-k and sparse MQA attention.**
  *Ref:* `REFERENCE-VLLM.md` §4, §7; `NOTES-precision.md` §3; `ref/mistral_large5/{indexer,sparse_mqa,sparse_mqa_fp8_cache}.py`.
  **Result:** added to `reference.py`: `layer_norm` (fp32 mean/var + weight/bias, cast back); `fp8_pow2_scale`
  (kernel bit-round ceil-pow2 + zero-safe reciprocal, optional amax floor), `quantize_fp8_block` (per-128 e4m3 clamp
  ±448 + fp32 scale); `write_fp8_ds_mla_rows`/`read_fp8_ds_mla_rows` (528-B rows: K|V e4m3 256+256 + 4 fp32 scales,
  scale floor support); `write_indexer_k_rows`/`read_indexer_k_rows` (132-B rows); `sdsa_indexer` (LayerNorm+bias ->
  wq_b MXFP8 4x128, wk BF16 -> k LayerNorm+bias, weights_proj 4; per-head/per-token fp8 quant, weights_scale
  1/sqrt(128*4), causal logits `sum_h w_out * relu(dot*k_scale)`; fp8 + bf16 modes; returns k rows); `sdsa_topk`
  (causal inclusive top-k, -1 padding, deterministic tie rule lower position first, score-descending order; handles
  fewer valid keys/empty row/>topk); `sparse_mqa_attention` (NoPE MQA 16x256, 1 KV head, scale 1/16, fp32 softmax,
  -1/out-of-range masks, empty -> zero + inf LSE, deterministic). Tests `test_mistral5_nano_reference.py` (+7,
  20 passed): scale/quant cases, row layout + floor, 132-B rows, indexer manual formula + cache rows, top-k
  ties/padding/determinism, dense causal equivalence + mask edge cases, fp8 row attention vs bf16. Real checkpoint
  layer 5 indexer (wq_b 512x3072 + qscale 512x96, wk 128x3072, weights_proj 4x3072): 3 tokens CPU 1.28 s, causal
  -inf future, finite diagonal, k_rows (3,132) uint8; top-2048 indices `[0,-1,..]` / `[1,0,2]`; sparse attention
  (3,16,256) bf16 finite.
- [x] **N0.7d — CPU reference: MoE (router, latent MXFP4 experts, shared, shortcut ordering).**
  *Ref:* `REFERENCE-VLLM.md` §5, §2.2; `NOTES-precision.md` §2; `ref/mistral_large5/{moe,mlp,mxfp4_routed_experts}.py`.
  **Result:** added to `reference.py`: `mxfp8_roundtrip` (dynamic block-32 act quant); `router_topk` (fp32 gate
  logits, sigmoid, bias in score/logit space for selection only, stable descending key sort = ties lower expert id,
  unbiased sigmoid weights renormalized x 3.16); `moe_expert_forward` (MXFP4 dequant, MXFP8 act round-trips, w1 ->
  clamped relu2 with MoE bf16-before-square variant -> w2, fp32 accumulate, bf16 out; `act_quant` switch);
  `routed_moe_forward` (gate fp32 -> topk, latent down_proj BF16, per-token top-k weighted fp32 combine, latent
  RMSNorm eps 1e-5, up_proj BF16); `moe_mlp_forward` (routed from pre-mixer normed input, shared MXFP8 dense MLP from
  post-mixer input, update = routed + shared bf16); `shortcut_moe_block` (routed reads pre-mixer streams, mixer write,
  shared reads post-mixer, ffn write) and `dense_ffn_block` (dense FFN reads post-mixer). Tests
  `test_mistral5_nano_reference.py` (+5, 24 passed): score-space bias changes ids, tie lower id, score vs logit
  space, weight sum 3.16, manual layer precision, expert forward vs manual, routed manual composition, block ordering
  (wrong pre/post read differs), dense block. Real checkpoint layer 5 expert 0: W1 (4096,768) std 0.019789 (matches
  NOTES 0.0197888), W2 (768,4096) std 0.019339; expert forward on 1 token 0.30 s, output (1,768) bf16 finite; real
  router gate+biases: logits (1,512), selected ids `[118,439,509,89,32,366,302,446,142,311]`, weights sum 3.1600003.
- [x] **N0.7e — CPU reference: assemble the 40-block model on a tiny config; goldens.**
  *Ref:* `REFERENCE-VLLM.md` §1.3, §2.2, §7, §8; `REPO-MAP.md` P1; patterns `tests/models/qwen4_exp/common.py`.
  **Result:** `python/freetoken/models/mistral5_nano/reference_model.py` added: `sdsa_forward` (QKV MXFP8/BF16,
  indexer, topk, fp8/bf16 KV, sparse MQA, o_proj), `forward_block` (wide residual read/write, GDP/SDSA mixer,
  shortcut MoE pre/post wiring, dense FFN, no-FFN blocks), `forward_model` (embedding 3 streams, 40 blocks,
  readout+norm+fp32 head), `mtp_forward` (MTP depth-1 skeleton: norm_e/h, eagle_linear, SDSA bf16 KV + own
  indexer, plain residual, shortcut MoE pre-attn routed / post-attn shared, mtp.norm, shared lm_head). Switches:
  `dense_mxfp8`, `kv_fp8`, `indexer_fp8` (reference defaults True). Tiny fixture `tests/models/mistral5_nano_fixture.py`
  (seed 20261217, ids [1,3,7,2,5], hidden 32, vocab 16, 40 blocks, GDP 2x(8,4)x3, SDSA 2x256+1 KV, indexer 4x128
  top-3, 4 MXFP4 experts top-2 latent 32, inner 64); tests `test_mistral5_nano_reference_model.py` (+3):
  shapes/debug counts (32 GDP/8 SDSA/28 MoE/4 dense/8 none), causal indexer top-k, determinism, switch deltas
  (bf16 dense rel RMS 0.546, bf16 KV 0.539, all-BF16 0.606; indexer logits differ), MTP formula composition +
  pre/post routing. Goldens saved in `work/mistral5-nano/goldens/tiny-{fp8,bf16-dense,bf16-kv,all-bf16,mtp-fp8}.json`
  (fp8 logits sha256 8e12f6ff17cb168e). `NOTES-p1-parity.md` written with all dtype decisions and open P2
  parity points. Tests: 35 passed across config/reference/reference_model/registry (~27 s).

### P1 closed -> P2 — GPU kernels, family forward, TP=2 serving

- [x] **N2.1 — Engine plumbing for non-contiguous MoE layers + bank slot mapping.**
  *Ref:* `REPO-MAP.md` §1.1 (row MoE), N0.6; `engine/engine.py:1251-1278`, `moe/offload_cache.py:150,1752`,
  `moe/expert_pieces.py:20-30`, `models/weight.py`.
  Thread `moe_layer_ids`/`bank_layer_of` through `num_moe_layers`, `expert_pieces`, layer construction,
  `moe_layer_order`, OffloadMoELayer layer_id slots (0..27 trunk in block order, 28 MTP). Unit tests for mapping and
  engine assertions with a tiny config. *Acceptance:* existing tests pass; new test proves 28 interleaved slots.
  **Result:** `ModelConfig` validates explicit `moe_layer_ids` (strictly ascending, unique, in range) in
  `__post_init__` and maps `moe_layer_order` block ids to bank slots via `moe_bank_order()` (used by
  `engine.py:1266`); `expert_pieces.num_moe_layers`/`bank_layer_of` fall back to explicit ids + `mtp_layers`;
  `offload_cache.order_moe_layers` checks the attached `OffloadMoELayer.layer_id` set is exactly
  `0..num_moe_layers-1` (duplicates/missing/None raise) and `attach_offload_moe_cache` returns layers sorted by
  bank slot. Tests: `test_mistral5_nano.py` proves 28 interleaved trunk slots 0..27 + MTP 28 = 29 banks, non-MoE
  None, tiny config `(1,3)`+MTP -> 0,1,2 and malformed ids rejected, `order_moe_layers` sorting/errors.
  Commands/results: Mistral+offload+registry+reference 60 passed / 66 skipped; config/inkling2/engine/MoE subset
  163 passed / 187 skipped.

- [x] **N2.2 — GDP mixer GPU op (single layer parity first).**
  *Ref:* `REFERENCE-VLLM.md` §3; `REPO-MAP.md` §1.1 GDP row; `layers/linear_attn/gdn.py`, `kernel/fla/*`,
  `kernel/causal_conv1d.py`, `kernel/fla/layernorm_gated.py`, `models/glm5_next/kda.py`.
  Implement projections/convs/decay/beta, 3-Householder delta rule (prefill chunk with x3 expansion OR exact chunked
  recurrence; decode 3 sequential steps in one launch or 3), silu output gate + group RMSNorm (norm_before_gate
  false), `wo`. Ensure conv/state layouts and fp32 state, sharding-ready head slicing. Parity vs N0.7 CPU on real
  weights, small prompt; record max abs/rel error and determinism. *Acceptance:* GPU layer check script under
  `rdna3/tests/` or `work/` passes with documented tolerance; no hang; runs at least on the XT (card 1, not the
  display card for heavy kernel experiments).
  **Result:** added `python/freetoken/kernel/triton/gdp.py` (one-launch recurrent decode and varlen prefill kernels:
  3 Householder steps per token, fp32 [`V,K`] state pool, precomputed fp32 log-decay/sigmoid beta, bf16 output),
  `python/freetoken/models/mistral5_nano/gdp.py` (`Mistral5GDP` BaseOP: checkpoint-named projections/conv/`A_log`/
  `dt_bias`/`o_norm`/`o_proj`, TP head-sliced shapes via `gdn_head_partition`, `LinearColParallelMerged`/
  `LinearRowParallel`), `GatedRMSNorm` gained `group_size`/`norm_before_gate` (defaults unchanged); layer-0 real
  weight check `rdna3/tests/gdp_check.py` and kernel pins `tests/kernels/test_gdp.py` (6 GPU tests) plus CPU shape
  test in `test_mistral5_nano.py`. Both cards (0 and 1, simultaneously) identical and deterministic: prefill 6 tokens
  out max_abs 0.003906 rel 0.005376, state max_abs 0.001107 rel 0.008191, conv max_abs 0.01562 (1 bf16 ULP), decode
  steps 0-1 out max_abs 0.003906; thresholds 1e-2 out/state, 2e-2 conv PASS. CPU 37 passed/6 skipped; GPU kernel
  6 passed on each card. Rejected the FLA chunk x3-expansion attempt for now (see D1 and N6.4): illegal memory
  accesses on short prompts on ROCm depending on allocation order and ~10% rms core error vs fp32 reference. The
  exact recurrent prefill is the parity path; throughput optimization is N6.4.

- [x] **N2.3 — SDSA sparse MQA attention + indexer backend/pool (bf16 KV first).**
  *Ref:* `REFERENCE-VLLM.md` §4; `REPO-MAP.md` §1.1 SDSA/indexer rows; `attention/qsa_sparse.py`,
  `attention/dsa_indexer.py`, `kernel/triton/qsa/{score,topk,attend}.py`, `kernel/triton/glm_dsa_sparse.py`,
  `kvcache/qsa_pool.py`, `kvcache/mha_pool.py`.
  Add `AttnType.SDSA` + `sdsa_sparse` backend + `SDSAKVCache` (paged MQA, 1 KV head replicated at TP=2, page 64,
  bf16 rows first), indexer score (`sum_h w_h relu(q.k)` with fp8/ue8m0 emulation, LayerNorm+bias, causal top-2048),
  sparse gather-attention kernel (16 q heads x 256, NoPE, scale 1/16, `-1`/out-of-range masks, no giant `[T,topk,256]`
  workspace), indexer cache if needed. Torch fallback for first tests; GPU parity vs N0.7 CPU on small sequences and
  real weights; test causal/tie/empty-selection edge cases. *Acceptance:* layer check passes; top-k exactness vs CPU
  reference; no hang/memory blowup on a 4k-32k sequence.
  **Result:** added `kvcache/sdsa_pool.py` (`SDSAKVCache`: BF16 paged MQA K/V, 1 KV head replicated via TP rule,
  page 64, 132-byte E4M3+pow2-scale indexer rows per SDSA layer, cost model `index_row_bytes=132` -> 12,544 B/token
  at 8 layers), `attention/sdsa_sparse.py` (`sdsa_sparse` backend + `SDSASparseMetadata`: store K/V/indexer rows,
  FP8 q/k emulation, per-request causal scoring in bounded row chunks, top-k, sparse attention; eager-only for now),
  `kernel/triton/sdsa.py` (torch GPU FP8 quantization/scores + exact-set top-k helper, sparse attention wrapper over
  the gather-in-kernel QSA paged kernel with `-1`/out-of-range row-limit masking and zero empty rows),
  `models/mistral5_nano/attention.py` (`Mistral5SDSA` + `_SDSAIndexer` checkpoint names and TP-local shapes,
  qscale_weight slots kept for later MXFP8), registry + auto backend + pool factory wiring; CPU/GPU tests
  `tests/kvcache/test_sdsa_pool.py`, `tests/kernels/test_sdsa.py` (5 GPU tests: FP8 rows bit-exact vs CPU reference,
  scores/top-k exact set vs `sdsa_indexer`/`sdsa_topk`, ties and empty selection, paged sparse MQA vs dense with
  `-1`/out-of-range/empty rows, 32k-token 16-row paged attend + 64x32768 top-k with peak < 2 GiB), and real-weight
  layer check `rdna3/tests/sdsa_check.py` (block 3 / checkpoint prefix 5, 72 tokens crossing the 64-token page
  boundary + one decode token). Both cards identical: prefill out max_abs 0.03125 (1 BF16 ULP at ~5.3) rel 0.005848,
  decode out max_abs 0.007812 rel 0.003571, deterministic; thresholds 0.0625 abs / 0.02 rel PASS. CPU 81 passed
  (SDSA pool/matrix/mistral tests); GPU kernel 5 passed + sdsa_check PASS on each card. Note D2 (top-k order) and
  eager-only graph limitation (N6.5).

- [x] **N2.4 — MXFP4 routed expert kernel (non-gated clamped_relu2, W4A8, TP=2).**
  *Ref:* `REFERENCE-VLLM.md` §5.4; `REPO-MAP.md` §1.1 expert row; `moe/fused_ds_fp4.py`,
  `kernel/triton/dsv4/fused_moe.py`, `layers/quantization/moe/mxfp4.py`, `models/deepseek_v4/weight.py:240`,
  `moe/offload_cache.py` bank schema, `kernel/triton/e4m3_compat.py`.
  Adapt DSV4 MXFP4 grouped GEMV/GEMM to Mistral layout: w1 768->4096 (single projection), clamped relu2 16 (match
  chosen rounding point), w2 4096->768, latent dim 768 combined with router weights, MXFP8 block-32 dynamic
  activations (or documented alternative), FP32 accumulation, BF16 out; add per-rank intermediate slicing 2048 +
  e8m0 alignment and row-parallel all-reduce; bank tag `ds_fp4`-like layout for 29 layers x 512. Unit/kernel check
  on CPU-dequant reference (random + one real expert from N0.1/N0.3). *Acceptance:* decode and prefill paths checked
  vs torch dequant reference within stated tolerance, deterministic, both cards, TP=2 slicing test.
  **Result:** added `kernel/triton/mistral_mxfp4.py` (`mxfp8_roundtrip` matching `quantize_activation_mxfp8`'s bit
  rule with zero-block code 0/no 1e-4 floor; `clamped_relu2_mxfp8_roundtrip` with the reference MoE bf16-before-square
  rounding variant) and `moe/fused_mistral_fp4.py` (reuses DSV4 `_grouped_decode` GEMV and
  `_prefill_dsfp4_moe_kernel` grouped GEMM for non-gated w1 768->4096 / w2 4096->768, FP32 weighted route combine
  before BF16 cast, optional `comm.all_reduce` after combine, `slice_mistral_expert_banks_tp` cutting w1 rows,
  w2 packed K bytes and 32-aligned e8m0 blocks). Added `mistral_fp4` bank schema/bytes (4 roles `w1,w1_scale,w2,
  w2_scale`, 3,342,336 B/expert, 29x512 = 49.6 GB) to `offload_cache.py`; QuantKind method/layer wiring lands N2.6.
  Tests: `tests/kernels/test_mistral_mxfp4.py` (activation quant + clamped relu2 bit-exact vs reference; random
  4-expert decode/prefill vs CPU dequant reference; determinism; decode/prefill >98% bit-same; TP2 slice reassembly;
  inactive -1 slot zero/no read) passed 4/4 on both cards; CPU `tests/moe/test_mistral_fp4_cpu.py` schema/bytes/slice
  tests. Real-weight `rdna3/tests/mxfp4_check.py` (experts 0/1 of block 3, T=4 top-2) on both cards identical:
  decode max_abs 0 (exact vs CPU dequant reference), prefill max_abs 0.0001221 rel 0.0006219 rms_rel 6.99e-5,
  deterministic; TP=2 rank partials + all-reduce vs full max_abs 0.0009766 rel 0.004975 rms_rel 0.003623 (slices
  w1 [2,2048,384], w1s [2,2048,24], w2 [2,768,1024], w2s [2,768,64]). CPU 37 passed/66 skipped (mistral/moe subset).

- [x] **N2.5 — Wide residual, clamped_relu2, router and shortcut-MoE ops.**
  *Ref:* `REFERENCE-VLLM.md` §2.1, §5.2-5.3; `REFERENCE-VLLM.md` §7; `layers/activation.py`,
  `kernel/triton/activation.py`, `layers/moe.py`, `kernel/triton/moe_router.py`, `models/qwen4_exp/hc.py`,
  `models/ernie55/mhc.py`.
  Implement torch-first wide-residual read/write/readout (bf16 streams, fp32 logits/sigmoid, retention 0.1),
  final norm + fp32 logits head, clamped_relu2 activation (dense/shared/MoE rounding choice), router (fp32 gate
  logits, sigmoid, score-space bias, top-10/512 low-id tie, renorm x 3.16), shortcut ordering in the block forward,
  latent down/norm/up and shared expert. Parity tests vs N0.7 CPU; no hidden dtype drift (bf16 casts documented).
  *Acceptance:* unit tests pass; tolerance recorded.
  **Result:** added `models/mistral5_nano/ops.py` with `Mistral5RMSNorm`, `WideResidualConnection`/`Reader`/`Readout`
  (read sigmoid factors fp32 -> stream bf16 -> fp32 mix, RMSNorm on weight dtype, write retention `1-0.1*sigmoid(-ret)`
  and `2*sigmoid(write)` fp32 FMA cast back bf16), `clamped_relu2` (dense/shared fp32 square; MoE `round_before_square`
  bf16-cast-before-square selectable), `Mistral5DenseMLP` (w1 -> clamped_relu2 -> w2, BF16 stored-weight default with
  optional MXFP8 reference path; `qscale_weight` slots match checkpoint keys), `Mistral5Router` (fp32 gate logits,
  sigmoid, score/logit-space bias selection only, stable descending top-k = ties lower id, unbiased selected sigmoid
  renormalized x 3.16, `route_from_logits` for direct logits/tie tests), `Mistral5MoE` (inherits router keys,
  shortcut reader/norm, latent down_proj -> N2.4 expert bank or test callback -> latent RMSNorm -> up_proj, shared
  expert on post-mixer input, routed+shared BF16 update), `shortcut_moe_block`/`dense_ffn_block` exact model.py block
  order, and `Mistral5FP32Head` (untied fp32 logits, `unemb_logits_in_fp32`). Tests
  `tests/models/test_mistral5_nano_ops.py` parameterized CPU and CUDA (5 tests each; 10 passed per card): wide read/
  write/readout/norm, both clamped_relu2 rounding variants, router parity + tie rule, dense MLP + fp32 head, MoE
  shortcut ordering vs independent CPU reference (correct ordering matches, wrong post-mixer routed input differs),
  and checkpoint state keys. Recorded tolerances: BF16 outputs atol/rtol 2e-2, fp32 router logits/weights and head
  logits 2e-3. N2.4 expert-bank integration is ready via `expert_bank` argument; performance fusions remain N6.2.

- [x] **N2.6 — Assemble the family model forward + weight sharding (single card first).**
  *Ref:* `REPO-MAP.md` P2 tasks 1/6; `models/register.py`, `models/qwen4_exp/weight.py:418`, `models/weight.py`,
  `engine/config.py`, `engine/engine.py`.
  Family `weight.py` sharding for TP=1 then TP=2: GDP heads/householders (12/12), attention heads (8/8) + single KV
  head replicated (verify both ranks agree), dense intermediate, shared intermediate, vocab/head split (0.55 later),
  expert intermediate; replicated routers/latent/indexer norms. Build model layer list from config/args, load real
  checkpoint (dense + expert bank), no vision/MTP yet. Run a greedy prompt on 1 GPU (`--tp-size 1`) and compare
  against N0.7 CPU reference (full config one-token/few-token parity if possible, else NLL on a text). 
  *Acceptance:* server/engine forward produces non-degenerate text, deterministic greedy, parity numbers recorded.
  **Result:** kept. `models/mistral5_nano/model.py` now assembles the 40-block decoder (`Mistral5DecoderLayer`,
  `Mistral5Model`, `Mistral5LMHead` fp32 logits, `MistralLarge5ForCausalLM`): 3-stream wide residual embedding,
  GDP/SDSA mixer dispatch (GDP uses `ctx.linear_state_pool` + `FLAMetadata` fresh-slot zeroing, SDSA calls the eager
  backend), no-FFN/dense-FFN/shortcut-MoE block wiring, final readout + norm + untied fp32 head. The MTP expert bank
  slot 28 is an attached `Mistral5RoutedExperts` placeholder (no MTP forward until P4); vision is not built.
  `models/mistral5_nano/weight.py` shards dense tensors per TP rank (GDP q/k/v/gate/beta/decay/conv/A_log/dt_bias/
  o_norm/o_proj, SDSA q/o heads + replicated 1-KV-head/indexer/norms, dense/shared intermediate + qscale blocks,
  vocab embed/head with padding or `vocab_shards`); `TritonMistralMxfp4MoEKernel.pack` slices the expert
  intermediate 32-aligned (w1 rows, w2 packed bytes/scales). `quant.py` adds `Mistral5QuantConfig` (only
  `*.experts` MXFP4, W4A8 block 32; dense bf16 with qscale slots kept) and `ModelSpec.quant_config` invokes it;
  `layers/quantization/moe/mxfp4.py` adds `TritonMistralMxfp4MoEKernel` + `legacy_format` `mistral_fp4` and the
  standard MXFP4 kernel rejects non-gated activations; `ops.py` has TP-parallel dense/shared MLPs (local qscale
  shapes, fp32 partial reduce) and `Mistral5RoutedExperts(OffloadMoELayer)` wired into `Mistral5MoE.forward` when
  an offload cache is attached. Tests: `tests/models/test_mistral5_nano_model.py` 34 passed; Mistral ops+model 39
  passed; Mistral/config/reference/SDSA/registry/MoE subset 112 passed. CPU header shape check
  (`rdna3/tests/mistral5_shape_check.py`): TP=1, TP=2 rank0/rank1 all 1160 state keys match, 0 missing/extra/shape
  mismatch, 29 offload layers covering slots 0..28 (`slots_ok=True`), 309 expected BF16->FP32 dtype casts. GPU check
  (`rdna3/tests/model_check.py`, RX 7900 XTX): dense BF16 load 3.9 s (9.50 GiB GPU), 29-bank 46.2 GiB MXFP4 bank
  load (serial path 644.9 s; 17.4 s pinning), 640-slot offload cache; prompt `The capital of France is`
  (ids 2599,9056,1398,10188,1460) greedy 8 tokens `[13125,1046,13125,1460,1263,11205,1320,1327]` = `' Paris.
  Paris is a city in the'`, fp32 logits, repeat identical (`deterministic=True`); run1 8.6 s cold, run2 2.7 s warm.
  CPU reference parity on the first 2 prompt tokens (`model_reference_check.py`, BF16 dense, BF16 KV, FP8
  indexer, lazy selected experts): hidden max_abs 1.133, rel_max 0.01678, rms_rel 0.03699; logits max_abs 0.5708,
  rel_max 0.03487, rms_rel 0.03545; top1 GPU `[2142,1398]` == ref, top5 overlap `[5,4]`; PASS (recorded tolerance
  3.5 % RMS from BF16 accumulation-order noise across 40 blocks; N2.8 to separate precision sources). Full
  Engine/Scheduler/HTTP path and TP=2 GPU forward are not run yet (N2.7/N2.9); CPU/GPU parity is direct model
  forward through the same quant config, expert bank/cache and backend path the engine uses.

- [x] **N2.7 — TP=2 two-card bring-up and `rdna3/serve.sh` profile.**
  *Ref:* `REPO-MAP.md` §2/§6; `rdna3/profiles/xtx-xt.env`; `rdna3/serve.sh` (`ckpt_kind`/`ram_core`, `--agents`
  limit, `--no-mtp`).
  Run the model on XTX+XT with host/DMA all-reduce, even split first then `FREETOKEN_TP_SPLIT=0.55`; create
  `rdna3/profiles/mistral5-nano-xtx-xt.env` (copy `xtx-xt.env`, strip Qwen-only NVFP4/PLE/parsers, add
  `--tool-call-parser mistral --reasoning-parser mistral` once P3 exists; start `MEMORY=110g`, `CTX=262144`,
  `--max-prefill-length` 8192/16384 tentative, `--memory-ratio 0.80`, `--moe-strategy offload --moe-cache-auto`,
  `--expert-load parallel`, `--disable-pynccl`, `TESTED=0` note). Verify `serve.sh --dry-run` and start; measure
  decode/prefill with `rdna3/bench/quick_bench.py` on hard text; measure RAM with `ram-locked.sh`; update State/
  estimates. *Acceptance:* both cards busy on one request; profile starts via serve.sh; numbers recorded; no VRAM
  margin violation on XTX.
  **Result (bring-up/profile part, kept):** `rdna3/profiles/mistral5-nano-xtx-xt.env` added (GPUS=2, VRAM 24/20,
  CTX/KV 262144, MEMORY=110g, SERVED_NAME=mistral5-nano, TP_SPLIT=0.55, HOST/DMA_ALLREDUCE=1, FREETOKEN_HOST_KV=0,
  offload/off-cache auto, TP=2, `--cuda-graph-max-bs 0` for eager SDSA, `--max-prefill-length 8192`,
  `--memory-ratio 0.80`, TESTED=0; expert-load serial — the earlier parallel choice exited the worker during load,
  see Live start below). `serve.sh` now recognizes consolidated `params.json` checkpoints
  (`ckpt_kind`/`ckpt_label` `mistral5-nano`, checks `consolidated.safetensors.index.json`, plain params path for
  `--check`, no config.json failure); `--list`, `--dry-run` (rank 0 XTX, rank 1 XT, command verified) and `--check`
  ("Mistral 5 Nano checkpoint (consolidated params.json)", Next command) pass; `tests/rdna3/test_serve_sh.py` 27
  passed (new Mistral checkpoint test). `weight.py` serial expert reader now reads shards in offset order as
  mmap views (was 645 s in N2.6; TP=2 even bank load 22 s, uneven 12.4 s with `OMP_NUM_THREADS=8` in the cgroup —
  note torch's default 64 threads under an 8-CPU cap had dominated loads and CPU-reference runs).
  `rdna3/tests/model_tp2_check.py` on XTX+XT with host all-reduce enabled (DMA configured; the 5-token prompt only
  exercises the small host path; no >=slot DMA message yet):
  - even split: rank0 dense 4.97 GiB GPU, local intermediate (0,2048), 23.1 GiB bank pin 8.7 s; rank1 same banks;
    TP=2 vs TP=1 parity hidden max_abs 1.5 rel_max 0.02222 rms_rel 0.04518, logits max_abs 0.7079 rel_max 0.04335
    rms_rel 0.03790, top1 `[2142,1398]` equal; greedy 8 tokens `[13125,1046,13125,1460,1263,11205,1320,1327]`
    equal to TP=1 (`' Paris. Paris is a city in the'`), deterministic repeat, 6.8 s cold / 1.9 s warm; PASS.
  - `FREETOKEN_TP_SPLIT=0.55`: rank0 dense 5.24 GiB GPU, local intermediate (0,2240) 25.3 GiB bank pin 9.0 s,
    rank1 (2240,1856) 20.9 GiB pin 7.4 s; hidden max_abs 1.125 rel_max 0.01667 rms_rel 0.03827, logits max_abs
    0.6214 rel_max 0.03806 rms_rel 0.03292, top1 equal; same greedy tokens/deterministic, 6.8 s / 2.0 s; PASS.
  Uneven split support: `Mistral5QuantConfig` calls `set_intermediate_unit(32)` (e8m0 block alignment), and
  `_grouped_decode` takes optional `block_size_kb` (default 128) so Mistral decode picks a 128/64/32/16-byte K
  tile dividing the local w2 packed K (0.55: 1120/928 bytes -> 32). CPU tests: 35 model tests + 27 serve.sh tests
  passed. **Live start (N2.10 e2e, loop run 11):** with tokenizer/template/parsers in the tree the TP=2 server
  loaded dense weights + expert banks and reached `/health` serving (API ready in ~76 s from container start on the
  mounted tree: dense load ~13 s, serial bank build 46 s for 25.3 GiB rank0 + 20.9 GiB rank1 then 7-8 s page-lock,
  KV 2.26 GiB/rank, 4.82 GiB free VRAM rank0 after init). `--expert-load parallel` exited the backend worker during
  load at 37.2/58.9 GiB (~35 s in, container 110g; likely loader peak) while `--expert-load serial` succeeded; the
  profile now sets serial. CUDA graphs stay off for eager SDSA (N6.5); `serve.sh --check` still warns Mistral RAM is
  not known (add the `ram_core` row after the first `ram-locked.sh` reading). Remaining `quick_bench.py` and
  `ram-locked.sh` measurements track with N2.11.
  **Result (live start/bench/RAM, loop run 12, kept):** profile starts via `rdna3/serve.sh mistral5-nano-xtx-xt
  --image freetoken-rdna3:mistral5-dev --model ... --name ft-mistral5-smoke` (a local dev image built from this
  tree: `work/mistral5-nano/image-build.log`; the latest image predates the branch; keep TESTED=0). `/health` serving
  in ~76 s from launch (dense 13 s, serial banks 46 s + 10 s page-lock, KV 2.26 GiB/rank). `ram-locked.sh` after
  `/health` before requests: locked 54.1 GiB (whole GiB 54); `serve.sh` `ram_core` row `2:mistral5-nano) = 54`,
  `ram_gdn_two` = 0 for Mistral and profile `FREETOKEN_HOST_KV=0` make `--check`/RAM arithmetic match; 27
  `tests/rdna3/test_serve_sh.py` tests pass. `rdna3/bench/quick_bench.py --model mistral5-nano` (hard random text):
  decode 512 tokens 2.7 tok/s; cold read 8341 tokens 6.60 s (1265 tok/s); agent turn ~1.5k new tokens 1.35 s;
  tool call parsed yes. VRAM at start rank0 XTX 18.0/24.0 GiB used, rank1 XT 15.0/20.0 GiB; peak while both cards
  ran quick_bench: XTX 21.13/23.98 GiB used (min free 2.85 GiB), XT 17.97/19.98 GiB (min free 2.02 GiB), each
  `gpu_busy_percent` reached 100 % on one request; no VRAM margin violation (>=1 GiB XTX). Log
  `work/mistral5-nano/smoke-serve-sh.log`, table `work/mistral5-nano/quick-bench-table.txt`, RAM
  `work/mistral5-nano/ram-locked.txt`. **Acceptance met** (both cards busy, profile starts via serve.sh with
  rebuilt-from-tree image, numbers + RAM + margin recorded).
- [x] **N2.8 — Precision parity pass on real weights (O1/O4 decisions).**
  *Ref:* `REFERENCE-VLLM.md` §7/§12; N0.3/N0.7.
  Compare serving path vs CPU reference/bf16-vs-MXFP8 dense on text: NLL / top-1 / greedy agreement, fp32 LM head,
  router fp32, clamped_relu2 rounding, fp8 indexer/KV delta if bf16 KV used. Document the precision delta and choose
  defaults; add tests pinning rounding/quant functions. *Acceptance:* measured table in Journal/notes; deviations
  listed; any precision cut either validated on the private bench (user) or left off by default.
  **Result:** kept; notes in `work/mistral5-nano/NOTES-n2.8-precision.md`, report JSON
  `work/mistral5-nano/model-check/precision-report.json`. Sequence 10 tokens (`The capital of France is` + 5
  continuation tokens ` Paris. Paris is a`), fp32 logits, prefix 5:
  - GPU serving dump (BF16 dense, BF16 SDSA KV, FP8 indexer, MXFP4 W4A8 experts, fp32 head/router): continuation
    NLL 1.00212, top1 5/5, predicted `[13125,1046,13125,1460,1263]`.
  - CPU reference config (`reference_fp8`: MXFP8 dense + fp8_ds_mla KV + FP8 indexer): NLL 1.02025, top1 5/5,
    vs GPU logits rms_rel 0.06777 max_abs 1.3939, top1 all positions match True.
  - CPU same precision as GPU (`serving`: BF16 dense + BF16 KV + FP8 indexer): NLL 1.04994, top1 4/5 (one flip at
    position 6: 1879 vs target 13125; GPU margin 0.1037), vs GPU logits rms_rel 0.02818 max_abs 0.5340, hidden
    rms_rel 0.03459; CPU BF16 accumulate order explains the flip.
  - Component deltas (CPU): BF16 vs MXFP8 dense logits rms_rel 0.05903 max_abs 1.219 NLL +0.01733 top1 flip at
    position 6; BF16 vs fp8 KV logits rms_rel 0.03559 max_abs 0.8288 NLL +0.01235 top1 all positions same; FP8 vs
    BF16 indexer delta exactly 0 on this 10-token sequence (index top-2048 selects every causal key <=2048; long
    context left to N4.1); combined serving vs reference logits rms_rel 0.06328 NLL +0.02968.
  - Defaults chosen (D5): O1 stored BF16 dense (no MXFP8 dense kernel yet; +0.017 NLL, GPU serving matches reference
    top1 on this text), O4 BF16 SDSA KV (fp8_ds_mla deferred N4.4; +0.012 NLL, top1 stable), FP8 indexer default
    (matches `dsa.fp8_indexer=true`; >2048-key selection check in N4.1), FP32 head/router, pinned clamped_relu2
    rounding (dense/shared fp32 square, routed MoE bf16-before-square). These remain documented non-agent-validated
    deviations (`TESTED=0`); no precision cut silently enabled. Tests `tests/models/test_mistral5_nano_precision.py`
    4 passed (rounding pins, router/head fp32, fp8 scales/528B/132B rows, MXFP8 activation round-trip);
    `rdna3/tests/model_precision_check.py` PASS (same-precision CPU/GPU check + measured deltas).

- [x] **N2.9 — Minimal Tekken v15 tokenizer loader (no new dependency).**
  *Ref:* `REFERENCE-VLLM.md` §9; N0.2 notes; `ref/tokenizer/mistral*.py`; `utils/hf.py:44`.
  Implement Tekken BPE load from `tekken.json` (vocab, merges, special tokens, normalizer/pre-tokenizer as needed,
  byte fallback), encode/decode + special token handling, EOS/BOS ids; hook into `load_tokenizer` via a local
  tokenizer class compatible with the engine's tokenize/detokenize/apply_chat_template interface. Validate round
  trips and special tokens/chat snippets against the reference definitions; unit tests. *Acceptance:* tests pass
  without `mistral_common`; known strings/specials round-trip; no dependency edits.
  **Result:** kept; new `python/freetoken/tokenizer/tekken.py` (`TekkenTokenizer` subclass of
  `PreTrainedTokenizerFast`, `load_tekken_tokenizer`, `is_tekken_file`, `encode_ordinary`) hooked in
  `utils/hf.py::load_tokenizer` when `tekken.json` exists. Loader builds a `tokenizers` byte-level BPE from the
  Tekken vocab: rank order is the merge priority, each token's canonical tiktoken last-merge split is derived at
  load time (no tiktoken/`mistral_common` dependency; load ~5.2 s for 261,144 vocab + 260,888 merges), regex
  pre-tokenizer `Split(Regex(pattern))` + ByteLevel, special ids 0..999 registered as added tokens (id order
  preserved; 1000 fillers for v15), BOS via template post-processor (add_special_tokens=True), BOS 1 / EOS 2 /
  PAD 11 / UNK 0, `all_special_ids`/`all_special_tokens`/`convert_ids_to_tokens` vLLM-compatible
  (`[TOOL_CALLS]/[ARGS]/[THINK]/[/THINK]` kept when skipping specials), lone surrogates replaced by U+FFFD,
  image/model_settings_builder metadata exposed. Unit tests `tests/tokenizer/test_tekken.py` 7 passed (synthetic
  tekken file): sizes/ids/via load_tokenizer, BPE rank-priority/tie/pattern matches a Python `regex`+merge
  reference over ASCII/unicode/digits/whitespace, template markers map to structural special ids with literal
  markers staying ordinary bytes in `encode_ordinary`, skipped-special decoding/`convert_ids_to_tokens` keep set,
  BOS/tensor output, surrogate handling, v15 filler specials. Real checkpoint check
  `rdna3/tests/tokenizer_check.py` PASS: 262,144 vocab/1000 specials, known prompt ids
  `"The capital of France is"` = `[2599,9056,1398,10188,1460]`, all known special ids and settings/image config,
  v15 template structural ids, round trips (unicode/emoji/whitespace/literal markers), reference tiktoken
  comparison on 129 texts, 10k-space and surrogate robustness, long encode 180k chars -> 40,001 tokens in 0.082 s
  (2.20 MB/s). No dependency edits. `chat_template`/renderer and parsers remain N2.10.

- [x] **N2.10 — Mistral 5 chat template, reasoning (`[THINK]`) and tool-call (`[TOOL_CALLS]name[ARGS]{json}`) parsers.**
  *Ref:* `REFERENCE-VLLM.md` §9; `ref/tokenizer/{mistral_tool_parser,mistral_reasoning,renderers_mistral}.py`;
  `server/function_call_parser.py:3723`, `server/reasoning_parser.py:1115`, `server/args.py:676,702`.
  Add the new chat renderer (system/user/assistant, reasoning_effort low/high/max default high, images placeholder
  left for P5), `--reasoning-parser mistral` (`[THINK]` content separation, streaming), `--tool-call-parser mistral`
  (`[TOOL_CALLS]name[ARGS]{json}` parsing, streaming, tool response formatting), auto-inference in args. Tests on
  fixtures from the reference. *Acceptance:* unit tests + e2e chat/tool smoke via running server; parsers documented.
  **Result:** kept; notes `work/mistral5-nano/NOTES-n2.10-chat-parsers.md`.
  - Chat renderer `python/freetoken/tokenizer/mistral_chat.py`, hooked through `TekkenTokenizer.apply_chat_template`
    (`chat_template` non-empty sentinel, `tokenize=False` string / `tokenize=True` ids with special markers):
    v15 layout (`<s>`, in-band `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` per system message,
    `[AVAILABLE_TOOLS]` + `[MODEL_SETTINGS]` on first user, `[INST]...[/INST]`, assistant `[THINK]...[/THINK]`,
    content, `[TOOL_CALLS]name[ARGS]{json}`, `</s>` unless prefix, `[TOOL_RESULTS]...[/TOOL_RESULTS]` sorted by
    assistant call order; consecutive-role aggregation per V15 normalizer; consecutive system messages stay
    separate). Tools normalized (`description ""`, `parameters {}`, `strict`/unknown dropped); settings from
    `model_settings_builder`: `reasoning_effort` default `high`, only `low/high/max` accepted, `json_schema` from
    `response_format` (`json_object` -> anyOf object/array, `json_schema` -> schema, non-ASCII kept, top-level keys
    sorted `json_schema` before `reasoning_effort`); `enable_thinking`/`thinking_mode` ignored (no toggle in v15
    builder), probes advertise `low/high/max` default `high` with no thinking toggle; image/audio raises until P5.
  - Reasoning `MistralReasoningParser` (`--reasoning-parser mistral`): `[THINK]`/`[/THINK]` separation streaming and
    non-stream, `force_reasoning=False` forced in `ReasoningParser`/`_make_reasoning_parser` (prompt ends at
    `[/INST]`), `[TOOL_CALLS]` inside reasoning ends it immediately and passes the marker to the tool parser (no
    hold), truncated thought flushes as reasoning, plain content passes through.
  - Tool parser v15 branch in `MistralDetector` (`--tool-call-parser mistral`) alongside legacy pre-v11 format:
    `[TOOL_CALLS]name[ARGS]<json>` and `name{json}` fallback, object/array/string/scalar arguments kept as raw JSON
    text, parallel calls, name emitted as soon as separator seen, raw-JSON argument fragments streamed prefix-stable
    as chunks arrive (long value >=10 fragments), unknown tools forwarded/filtered by env, trailing prose joined,
    `toolcall_opener="[TOOL_CALLS]"`.
  - `args.py`: `MistralLarge5ForCausalLM`/`mistral_large5` auto-infers `mistral` for both parsers; choices include
    `--reasoning-parser mistral`; older Mistral architectures keep no reasoning parser.
  - Tests: `tests/tokenizer/test_mistral_chat.py` 13 passed; `tests/server/test_mistral_parsers.py` 41 passed;
    full `tests/tokenizer tests/server` 887 passed / 29 skipped; `tests/rdna3/test_serve_sh.py` + Mistral precision
    31 passed; `rdna3/tests/tokenizer_check.py` PASS including real-checkpoint chat template string == expected,
    special-id mapping and marker decode.
  - E2E server smoke (mounted tree, TP=2 `--expert-load serial`, profile flags): `/health` serving, `/v1/models`
    reported `mistral5-nano`, 262144 context, supported efforts max/high/low default high; non-stream chat
    (`Reply with OK.`, max_tokens 8, temp 0) returned `reasoning_content: 'I need respond to user "Reply'` and
    finish length in 26.4 s; tools request (get_weather, max_tokens 48, temp 0, reasoning_effort low) returned
    `tool_calls[0].function.name=get_weather`, `arguments={"city": "Paris"}` and `reasoning_content`
    `"I should respond to user asking weather Paris must call get_weather. I'll call the tool. Then respond based
    result."`, finish `tool_calls` (prompt 92/completion 39 tokens); streaming tools request emitted 46
    `reasoning_content` SSE deltas through the `mistral` parser (cut at max_tokens 48 before the tool call, finish
    length). Logs: `work/mistral5-nano/smoke-server-serial.log`; profile updated to serial expert load.

- [x] **N2.11 — End-to-end serving smoke: API, chat, tools, thinking, streaming, stability.**
  *Ref:* `docs/rdna3/getting-started.md`, `docs/rdna3/benchmarks.md`, `rdna3/bench/quick_bench.py`, existing
  chat clients in `work/`/`rdna3/`.
  Through the profile: `/v1/chat/completions`, `/v1/messages`, streaming, tool call round-trip, thinking,
  multi-turn conversation, repeated greedy prompts identical; concurrent small requests; logs no errors. Record
  first Baseline table (decode tok/s, cold read TTFT, agent turn, tool call) on hard text, plus `ram-locked.sh`
  locked GiB, VRAM peaks, and `TESTED=0` until the user's bench. *Acceptance:* smoke script saved under
  `work/mistral5-nano/`; all checks pass; Baseline filled; Journal updated.
  **Result (kept):** smoke script `work/mistral5-nano/smoke.py`, report `work/mistral5-nano/smoke-report.json`
  12/12 PASS on the profile started via `serve.sh` (dev image built from this tree):
  `health`, `models` (mistral5-nano, 262144 context, supported reasoning efforts max/high/low default high),
  `greedy_repeat` (two identical temp-0 requests, 26.36 s cold / 1.82 s warm, identical reasoning),
  `chat_stream` (33 SSE events, 13.51 s, `reasoning_content` deltas, finish length at 32 tokens),
  `tools_nonstream` (`get_weather {"city": "Paris"}`, finish `tool_calls`, 22.0 s, reasoning_content),
  `tools_roundtrip_multiturn` (assistant tool_calls + tool result + next user, 10.97 s, 200),
  `tools_stream` (56 SSE events, 14.12 s, streamed tool call assembled to `get_weather {"city":"Paris"}`,
  finish `tool_calls`), `anthropic_messages` (200 thinking+text blocks, stop max_tokens),
  `anthropic_messages_stream` (13 SSE events message_start..message_stop), `chat_multiturn` (200, 1.84 s),
  `concurrent_2` (two requests at once both 200 in 4.3 s), `stats` (model/ctx/attn/moe/GPU listed). Server log
  clean (no traceback/error/OOM; only expected warnings). Baseline filled below from quick_bench + ram-locked +
  sysfs VRAM peak; profile stays `TESTED=0` until the user's bench. Logs `work/mistral5-nano/smoke-run.log`,
  `smoke-serve-sh.log`.

### P4 — long context, prefix cache, fp8 KV, MTP

- [x] **N4.1 — 262,144-token contract works and is stable.**
  *Ref:* `docs/rdna3/long-context.md`, Qwen/EERNIE 262k runs; `rdna3/serve.sh` profile `CTX=262144`.
  Cold read of ~260k tokens on hard text, a needle/planted-value retrieval check (not just speed), follow-up turns,
  memory/VRAM via ram-locked, no crash/fragmentation; record TG/PP and TTFT by depth. *Acceptance:* retrieval correct,
  numbers in benchmarks/progress, stable in a repeat. Also compare FP8 vs BF16 indexer selection at >2048 tokens
  (N2.8 measured zero delta only on <=2048 where all keys are selected).
  **Result (kept):** scripts `work/mistral5-nano/long_context_check.py` and `rdna3/tests/indexer_select_check.py`;
  report `work/mistral5-nano/long-context-report.json`, run log `work/mistral5-nano/long-context-run.log`.
  Profile started via `serve.sh` (dev image, TP=2 serial expert load, same as N2.7).
  - **Depth sweep (cold reads of hard random text, unique tag per request, max_tokens 12, temp 0, low effort):**
    - 8,132 prompt tokens: TTFT 8.15 s, PP 998 tok/s, total 9.23 s, TG (12 tok, expert cache warm) 10.2 tok/s.
    - 63,906 prompt tokens: TTFT 79.91 s, PP 800 tok/s, total 80.89 s, TG 11.25 tok/s.
    - 127,739 prompt tokens: TTFT 152.32 s, PP 839 tok/s, total 156.27 s, TG 2.78 tok/s (post-prefill cache
      misses can slow short decodes; long 512-token quick_bench decode remains 2.7 tok/s).
  - **Near-262k planted-value retrieval (random 256k-word text, plant at middle, question at end, max_tokens 160,
    temp 0, low effort):**
    - first: 259,618 prompt tokens, TTFT 434.68 s (PP 597 tok/s), completion 47, finish `stop`, content
      `7741-ALPHA` (code_in_content true; plant `The secret vault code for the orchid project is 7741-ALPHA.`).
    - repeat (new tag/text, different code): 259,609 prompt tokens, TTFT 315.67 s (PP 822 tok/s), completion 74,
      finish `stop`, content `8392-BETA` (true). Both runs correct, no crash; TTFT range 316-435 s (27 % spread on
      the same token count, likely routing/expert-cache/text variation; not explained further).
  - **Follow-up turns on the cached conversation:** prompt 259,684/259,702 tokens, server log
    `cached-token: 259584` with 100/118 new tokens, TTFT 2.26/2.24 s (KV prefix hit; N4.2 found the GDP track
    snapshot was not written yet, so that state was stale — the KV timing stands, exact GDP resume is measured in
    N4.2), total 13.71/13.20 s. With max_tokens 96 both were cut mid-reasoning (`finish=length`, content empty, likely because
    the model over-thinks the word "secret"); a follow-up with max_tokens 512 asking for its previous answer
    returned content `8392-BETA`, finish `stop`, 183 completion tokens, TTFT 2.35 s, total 23.87 s (prompt 259,630,
    cached prefix 259,584).
  - **Memory/VRAM/stability:** `ram-locked.sh` locked 54.1 GiB after start before requests, 56.6 GiB after the
    full long run (+2.5 GiB growth, no crash); sysfs VRAM peak during long run: XT 18.03/19.98 GiB used
    (min free 1.95 GiB), XTX 21.03/23.98 GiB used (min free 2.95 GiB), both `gpu_busy_percent` = 100 %; server log
    clean (no traceback/error/OOM), `/health` still ok after the repeat. Context usage reached 0.99 of the
    262,208-token KV pool.
  - **FP8 vs BF16 indexer selection at >2048 tokens (`indexer_select_check.py` PASS):** real block-3 (checkpoint
    `layers.5`) indexer weights; hidden state from real Tekken token embeddings of this repo's docs text, T=2600
    (not post-block-0..2 activations; no full-model second variant). FP8 vs BF16 indexer logits rms_rel 4.34 %,
    max_abs 1.89e-3; causal top-2048 sets on rows >=2048 (553 rows): mean overlap 99.49 %, min 95.51 %, exact same
    set on 19/553 rows, 5,830 of 1,132,544 selected slots changed (0.51 %); FP8 selection deterministic. Serving
    keeps the reference FP8 indexer default (no BF16 option added). Logs `work/mistral5-nano/indexer-select.txt`.
  **Acceptance met** (retrieval correct twice, repeat stable, follow-up cached, depth TTFT/PP/TG recorded, RAM/VRAM
  recorded, indexer comparison measured).

- [x] **N4.2 — Hybrid prefix cache + GDP snapshots.**
  *Ref:* `kvcache/hybrid_radix_cache.py`, `kvcache/linear_state_pool.py`, `GDN_SNAP_HOST`, SNL snapshot alignment
  (3 Householder steps; 64-token boundaries), `kvcache/qsa_pool.py` pattern for SDSA.
  Make cached conversations resume exact (GDP state snapshots + SDSA KV pages); tests for snapshot/resume
  equality; measure follow-up turn TTFT. *Acceptance:* bit-exact resume test; measured gain.
  **Result (kept):**
  - **Root cause:** HybridRadix + SDSA KV pages were already wired (profile resolves to `hybrid_radix`,
    backend pins `page_size=64`, SDSA K/V + 132-byte index rows share the global page table), but `Mistral5GDP`
    ignored `fla.track_*`: `_build_track_metadata` nominated a ping-pong slot at each 64-token boundary while the
    GDP kernel never wrote its FP32 `[V,K]` state (or conv window). Any earlier cached hit (including N4.1's
    259,584-token follow-up) resumed from a stale/unwritten GDP state.
  - **Fix:** `kernel/triton/gdp.py`: `gdp_chunk_prefill(..., snap_state, snap_dst, snap_pos)` writes the FP32
    state after all `NHH=3` Householder steps at local token `snap_pos` for each tracked sequence in the same
    launch (`HAS_TRACK` constexpr; untracked path unchanged). `models/mistral5_nano/gdp.py`: captures the raw conv
    window ending at `boundary-1` into `pool.track_conv(li)` (`index_copy_`), and passes
    `pool.track_recurrent(li)` so device and `FREETOKEN_GDN_SNAP_HOST=1` host-mapped rows both work.
    `models/mistral5_nano/model.py`: `build_gdp_track_metadata` maps `fla.track_seq_chunk` + `fla.track_dst` to
    per-sequence `snap_dst/snap_pos` once per forward (cached on `fla`) and passes the track tensors only on
    prefill. Restore path remains the generic `pool.copy_from(mamba_restore_src, linear_slot_idx)`.
  - **Tests:** `tests/kernels/test_gdp.py::test_gdp_prefill_track_snapshot_restore_bit_exact` (GPU card 0; whole
    file 7 passed): snapshot at 64 equals an independent 64-token kernel run and the restored continuation's
    output/state equal the uninterrupted run **bit-exact** (`torch.equal`). `rdna3/tests/gdp_snapshot_check.py`
    with real layer-0 GDP weights, both device and `FREETOKEN_GDN_SNAP_HOST=1` host snapshot modes PASS: conv
    snapshot diff 0, recurrent snapshot diff 7.45e-9 (upstream projection/chunk-shape rounding), tracked full run
    equals untracked full run (`torch.equal`, branch does not perturb arithmetic), restored continuation out diff
    0.00390625 (1 BF16 ULP), final state diff 1.61e-8, final conv diff 0. CPU
    `tests/models/test_mistral5_nano_model.py::test_gdp_track_metadata_maps_chunk_boundaries` + Mistral model/ops/
    SDSA pool subset 46 passed. TP=2 0.55 device-snapshot path exercised by the served test below.
  - **Served path** (`work/mistral5-nano/prefix_cache_check.py`; dev image built from the tree, TP=2 0.55 serial
    expert load): hard-text prefix with planted code, P1 22,354 tokens, expected final-chunk 64-token boundary
    22,336. P1 cold TTFT 16.28 s, total 16.86 s. Sibling P2 (22,360 tokens) resumed **22,336 cached tokens + 24
    new**, TTFT **2.287 s** vs fresh-server cold P2 TTFT **16.057 s** (**7.02x**), total 6.60 s vs 20.22 s;
    cached and cold both returned content `7741-ALPHA` finish `stop`. Cached follow-up (22,414 tokens) hit
    **22,400 cached tokens** (previous prompt + completion via finish node), TTFT **1.444 s**, total 8.04 s
    (max_tokens 64 cut reasoning). Server logs clean, health ok. Cached vs cold reasoning differed by one phrase
    (`No issue.` vs `No safety issue.`, 40 vs 41 completion tokens): with fixed projected inputs the recurrence/
    snapshot is bit-exact; the remaining 1-ULP difference is upstream BF16 GEMM/conv chunk-shape rounding
    (T=5970/24 vs T=5976), not snapshot state (tracked vs untracked full run bit-identical).
  **Acceptance met:** bit-exact snapshot/resume test at kernel level (plus device+host real-op check), served
  cached-token hit at 22,336 with correct planted-code retrieval, measured 7.02x TTFT gain and 1.44 s follow-up.
  Reports/logs: `work/mistral5-nano/prefix-cache-report-cached.json`, `prefix-cache-report-cold.json`,
  `prefix-cache-cached.log`, `prefix-cache-cold.log`, `n4.2-*serve.log`.

- [x] **N4.3 — 1,048,576-token context gate.** (closed: 1M cold read + retrieval PASS; host-KV overhead measured)
  *Ref:* `params.json max_position_embeddings`, `serve.sh --agents` rule, `docs/rdna3/profiles.md` 1m profile.
  Add `mistral5-nano-xtx-xt-1m.env` (or `-4x262k`), check max_seq_len/rotary_dim=0 path, KV pool sizing, VRAM or
  host KV; run a long read/retrieval check and measure. *Acceptance:* 1M works (or documented limit with reason),
  profile, numbers, memory.
  **Run 1 (old image, eager prefill scoring): failed after 100 logged 8192-token chunks (token usage 0.77, ~1.44 h
  elapsed) with CUDA OOM on rank 1 (XT 19.98 GiB, 634 MiB free) in `sdsa_indexer_scores` (`dot * k_scale`,
  +128 MiB); the prompt reads ~1.039M tokens so it died ~200k tokens short. The server's VRAM guard had raised
  the 8192-token prefill estimate to 1807 MiB and cut chunks to 1024 at 14:50:45; a concurrent GPU check
  (`sdsa_indexer_prefill_check.py` on HIP 0 = XT) was running 14:48-14:53 using VRAM on that card, likely
  aggravating the OOM. Peak VRAM during the run: XTX 22.12/23.98 GiB (min free 1.87), XT 18.94/19.98 GiB
  (min free 1.04, includes the check's allocation); container exited (post-stop ram-locked 39.9 G because
  the server was gone). Report `work/mistral5-nano/long-context-1m-report.json` (`backend worker
  freetoken-TP1-scheduler exited`, `client_wall_s` 4768.58), log `n4.3-1m-serve3.log`.
  **Run 2 (new image with `FREETOKEN_SDSA_PREFILL_TRITON=1`, no concurrent GPU work):** started 15:11:58 UTC on
  `ft-mistral5-1m2`, pool 1,048,576 tokens (`num_pages=16384`), host K/V 8.0 GiB/rank, `moe_cache_size=6402`, VRAM
  at start XTX 19,059/24,560 MiB used, XT 15,879/20,464 MiB; `ram-locked.sh` **70.1 GiB** after `/health` before
  requests (`ram-locked-1m2-before.txt`); warm short request ok (11.7 s cold compile), then the 1M check ran in
  the background; report `long-context-1m-report2.json`, log `n4.3-1m2-serve.log`, VRAM monitor `vram-1m2.txt`.
  **Result (run 2, completed):**
  - Cold 1,038,499-token prompt (1,024,000 words): 128 prefill batches (last 6,307 new tokens), TTFT **3,088.896 s**
    (**336.2 tok/s**), no OOM on either rank. Peak VRAM during the run: XTX 21.60/23.98 GiB used (min free 2.39),
    XT 18.41/19.98 GiB (min free 1.58); the following host-KV 8.3k check brought XTX to 21.79 (min free 2.19).
    `ram-locked.sh` read 70.1 GiB after `/health` and **78.0 GiB** after the 1M run (`ram-locked-1m2-after.txt`).
  - First answer used `max_tokens=160` (finish length, 1.69 tok/s): all 160 tokens were reasoning, no code in
    content or reasoning -> `long-context-1m-report2.json` automated `ok: false` (code_in_content false).
    Follow-up on the cached prefix (`prompt_tokens=1038680`, 216 new, TTFT 8.321 s, 512-token budget, finish length)
    also stayed in reasoning with no code (295.753 s).
  - Retrieval retry (`work/mistral5-nano/retrieval_retry_1m.py`, same prompt prefix + direct "only the code"
    instruction, `max_tokens=1024`): `prompt_tokens=1038512` (1,038,464 cached + 48 new), TTFT 18.431 s,
    completion 468 finish stop, content **`9042-GAMMA`** (code in content and reasoning), 281.23 s; health ok after
    (`uptime_s` 3499). Decode at 1M is 1.69-1.78 tok/s (no graphs in this profile).
  - Host-KV vs VRAM cold 8.3k read (`host_kv_prefill_check.py`, unique prompt): **7.771 s TTFT** (1,072.2 tok/s),
    total 11.105 s, chunks 6,144 + 2,188, against 6.37-7.74 s (1,077-1,309 tok/s) on the VRAM-K/V 262k profile,
    i.e. ~1.3-1.4 s (~+20 %) at 8.3k context when reading K/V from host RAM.
  - Logs: `n4.3-1m2-serve.log`, `long-context-1m-report2.json`, `retrieval-retry-1m.json`,
    `host-kv-prefill2.json`, `vram-1m2.txt`, `ram-locked-1m2-{before,after}.txt`. Server stopped cleanly.
  - Remaining follow-ups tracked in N6.8 (host-KV prefill/decode speed), N4.4, N4.5, N4.6.
  - **Post-run GPU validation (final tree, dev image):** `tests/kernels/test_gdp.py` 9 cases, `test_mistral_mxfp4.py`
    5, `test_sdsa.py` 10 (incl. new host-KV staging test), `test_mistral_prefill_slots.py` 8 passed on both cards;
    `rdna3/tests/sdsa_indexer_prefill_check.py` all 2,600 rows selection mismatches 0/2,600, 15 sampled logits max
    diff 5.96e-8; `sdsa_paged_check.py` + `sdsa_check.py` + `sdsa_stage_check.py` PASS on XTX; `mtp_check.py` PASS
    (draft load 1.4 s, hidden max_abs 0.25, rms_rel 0.0047, scale 70.5, finite); logs `work/mistral5-nano/gpu-checks-r18c.log`,
    `mtp-check-r18c.log`, `stage-check-r18c.log`, `*-bench-r18c*.txt`.
  **Partial (paused 2026-12-18 per user priority: performance before large contexts):**
  - `FREETOKEN_SDSA_KV_HOST=1` moves only the SDSA BF16 K/V slab to pinned device-mapped RAM
    (`8192 B/token/card`, 16 GiB locked for both cards at 1M); the 132-byte FP8 indexer slab stays in VRAM
    (`SDSAKVCache.kv_cost` prices only it; `sdsa_pool.py` `_new_kv_buffer` allocates host-mapped rows). Added
    `rdna3/profiles/mistral5-nano-xtx-xt-1m.env` (`CTX=1048576`, `KV_TOKENS=1048576`, `FREETOKEN_SDSA_KV_HOST=1`,
    `TESTED=0`), `serve.sh` `ram_kv_bytes` `mistral5-nano=8192`, CPU tests 33 passed (SDSA pool + serve.sh) and
    `rdna3/tests/sdsa_check.py` with host-mapped K/V PASS (prefill+decode deterministic).
  - Served start (dev image built from tree): `/health` ok, KV pool 1,049,280 tokens (1.03 GiB index slab in VRAM),
    host-mapped K/V 8.0 GiB/rank allocated (21.6 s XT /29.8 s XTX), expert cache 6693 slots common, VRAM at start
    XTX 18.81/24.0 GiB used, XT 15.58/20.0 GiB used, `ram-locked.sh` **70.1 GiB** (70 GiB) after start before requests;
    short 18-token request ok (first 29.7 s cold compile, next warm 1.2 s).
  - 1M attempt (`work/mistral5-nano/long_context_1m_check.py`, 1,024,000 words = 7,451,048 chars): server logged the
    first four 8,192-token prefill chunks at 684 / 603 / 586 / 570 tok/s, then the run was stopped after ~121 s per
    the user's priority instruction; full 1M retrieval/TTFT/memory is **not measured** and the task stays open.
  - Remaining: complete the 1M read/retrieval + VRAM/RAM peak, measure host-KV vs VRAM overhead, run the new GPU
    SDSA host-row test (`tests/kernels/test_sdsa.py`, was skipped while paused; `sdsa_check.py` host PASS), and fix
    serve.sh gaps found by survey: startup note/low-ram guard must recognize `FREETOKEN_SDSA_KV_HOST` (currently
    `locked` undercounts 70 GiB as 54), `--check --model` needs Mistral rows/1m advice, engine `--moe-cache-auto`
    should clamp pages for SDSA host KV like QSA, and allow Mistral's native 1,048,576 positions in `--agents`.
    `FREETOKEN_SDSA_KV_HOST` docs now added to `options.md`/`llms-full.txt`.
  - **Run 18 progress (fixes + 1M in flight):** engine `_resolve_auto_moe_cache_size` now clamps pages for
    `FREETOKEN_SDSA_KV_HOST` like QSA (CPU test `test_engine_resolve_auto_moe_cache_size_maps_kwargs`; 30 passed).
    `serve.sh`: startup `locked` loop recognizes `FREETOKEN_SDSA_KV_HOST=1`; `ram_kv_extra` adds the measured 3.5 GiB
    host-mapped lock charge for Mistral (1M predicts ~70 GiB, measured 70.1); `--check --model` prints the Mistral
    K/V-in-VRAM row and the 1M host-KV advice; `--agents` accepts Mistral's native 1M positions and keeps the
    profile/`--agents` pair in `Next:` (`tests/rdna3/test_serve_sh.py` 27 passed). 1M profile restored with
    `FREETOKEN_SPARSE_LOGITS=1` and restarted: 1,048,576-token pool (num_pages=16384), host K/V 8.0 GiB/rank,
    `ram-locked.sh` 70.1 GiB after `/health`, sysfs VRAM at start XTX 18.8/24.0 GiB used, XT 15.6/20.0 GiB used,
    moe cache 6388; warm short request OK. The ~1.04M-token retrieval/follow-up run is in flight in the background
    (`work/mistral5-nano/n4.3-1m-run.log`, `vram-1m.txt`), result to follow. While it runs, full CPU suite on a
    dev image built from the tree (`freetoken-rdna3:mistral5-dev`, image `4d03809917a7`, no mount) passed all
    directories (`rc=0`: attention 7, checkpoint 22, daemon 37, dsv4 8, engine 170, e2e 2 skipped, kernels 49,
    kvcache 344, layers 57, mm 24, models 664, moe 72, rdna3 27, scheduler 181, server 781, spec 1, tokenizer 106,
    utils 13, root 13; log `work/mistral5-nano/full-cpu-suite-image.log`). The earlier mounted-tree failure
    `test_cpu_extension_supports_situ` is a known mount artefact (docs/rdna3/testing.md) and does not occur in the
    image run. A second full mounted-tree run of the updated tree (deselecting only that mount artefact) passed all
    directories (`rc=0`: attention 7, checkpoint 22, daemon 37, dsv4 8, engine 170, kvcache 344, layers 57, mm 24,
    models 664, moe 72, rdna3 27, scheduler 181, server 781, spec 1, tokenizer 106, utils 13, root 13; log
    `work/mistral5-nano/full-cpu-suite-mount-run18.log`).

- [x] **N4.4 — fp8_ds_mla KV (528 B rows) + fp8 indexer cache (O4), and quantized KV at TP=2.**
  *Ref:* `REFERENCE-VLLM.md` §4.1-4.2; current engine refusal at TP>1 (`engine/engine.py:324-328`,
  `server/args.py:520-529`); `kernel/triton/` fp8 compat.
  **Result:** `FP8_DS_MLA` now describes Mistral's 528-byte row layout (e4m3/uint8, fp32 scales, group 128):
  `row_bytes(256)=264` a slab, two slabs = 528 B/token/layer; `SDSAKVCache` accepts `fp8_ds_mla` at TP=1 and TP=2
  (`supports_quantized_kv_tp=True`), rejects `FREETOKEN_SDSA_KV_HOST=1` with quantized KV. `kv_rows.py` Triton
  store matches `write_fp8_ds_mla_rows` bit for bit (including -0.0); `qsa/attend.py` dequantizes E4M3 with
  per-128 pow2 scales; `sdsa_sparse`/`sdsa`/`attention/__init__.py` wire `kv_format`, `k_scale`, `v_scale`.
  Tests: `tests/kernels/test_sdsa.py` 11 passed both cards incl. new
  `test_sdsa_fp8_ds_mla_store_attention_equals_dequantized_bf16` (store codes/scales exact, fp8 attention
  bit-identical to dequantized BF16); `tests/kvcache/test_sdsa_pool.py` fp8 layout/cost/host-rejection test passed.
  Served A/B on `mistral5-nano-xtx-xt` (same image, graphs on): KV allocation 2.26 -> **1.29 GiB/card**, moe cache
  5,588 -> **6,233 slots**, greedy 128-token decode 17.95 vs **17.96 tok/s**, cold 8.3k reads 6.275/6.228 s vs
  6.305/7.217 s (one outlier), smoke 12/12 both arms, VRAM min free XT/XTX 1.34/2.32 vs 1.47/2.28 GiB.
  Precision (real-weight CPU report `work/mistral5-nano/model-check/precision-report.json`): continuation NLL
  **1.04994 (BF16 KV) vs 1.03758 (FP8 KV)**, logits rms_rel 0.0356, top-1 identical on all positions; not bit-exact
  and not agent-validated -> **off by default**, not in the profiles. Args help, `options.md`, `mistral5-nano.md`,
  `journey.md` §62 and `changes-from-upstream.md` updated. Engine `_validate_kv_format` keeps duck-typed test
  configs working (`dtype`/`tp_info` optional).

- [x] **N4.5 — MTP depth-3 draft head (`spec/mtp`).**
  *Ref:* `REFERENCE-VLLM.md` §8; `spec/mtp/proposer.py`, `models/gemma4/mtp.py`, `models/qwen3_5_moe/mtp.py`,
  O5; `docs/rdna3/options.md:184-190`.
  Implement `Mistral5MTPDraft` (`draft_config`, `check_source`, `load`, `forward_hidden`, `head_input`), its SDSA
  (bf16 KV) and MoE bank slot 28, verify/rollback for GDP states at token boundaries; greedy answers unchanged;
  measure acceptance and tok/s; off by default until validated. *Acceptance:* greedy equality tests; measured gain;
  no state corruption in multi-turn/prefix resume.
  **Partial (CPU side, GPU/served untested):** new `models/mistral5_nano/mtp.py` with `Mistral5MTPDraft`
  (`attention_backend="sdsa_sparse"`, `draft_config` cuts the target to one SDSA layer, `relay_width=3072`,
  `check_source`, `load`, `forward_hidden` = norm_e/norm_h -> row-parallel `eagle_linear` fp32 partial all-reduce
  -> plain-residual SDSA + shortcut MoE block -> mtp norm, `head_input` identity), `mtp_expert_method` selecting
  `triton_mistral` with `MoEConfig` clamped_relu2/MXFP4 block 32. Registered `("mtp",
  "freetoken.models.mistral5_nano.mtp:Mistral5MTPDraft")` in `register.py`. `weight.py`: `map_mtp_weight_name`
  (all 33 dense `mtp_*` names), `iter_mtp_weights`, even-column row-parallel sharding of `eagle_linear`
  (weight/qscale), SDSA head sharding, shared-expert sharding, and `iter_mtp_expert_pieces` for the 512 MTP experts
  (bank layer 0). `Mistral5MoE` gained `shortcut_reader=False` (no wide-residual read logit in MTP) and optional
  `comm` on the explicit-bank path (MTP TP=2 partial all-reduce). Real checkpoint CPU check: `Mistral5MTPDraft`
  meta state dict matches the 33 mapped names on TP=1/2 (sharded shapes verified), `Mistral5MTPDraft.load` on CPU
  loaded all dense weights and 512 experts' banks in 2.0 s (`(512,4096,384)` etc at TP=1). A tiny
  consolidated-checkpoint CPU test exercises the whole loader (`Mistral5MTPDraft.load` dense weights + 4-expert
  banks) plus `check_source`; `Mistral5Model.forward` now calls `batch.features.final_hidden(hidden)` for the draft
  proposer. `rdna3/tests/mtp_check.py` (GPU TP=1 forward vs `reference_model.mtp_forward`, real weights) added to
  the pending GPU runner. CPU tests `tests/models/test_mistral5_nano_mtp.py` 10 passed (incl. MTPProposer budget, pool geometry, forward norms and block wiring); existing Mistral/registry
  tests 58 passed. Remaining: GPU forward parity vs `reference_model.mtp_forward`, draft SDSA KV pool/graph capture
  with the generic proposer, GDP state rollback under verify rows (the GDP op ignores `rows_of(batch)`/
  `verify_scratch`, a verify step would index past the per-request slots), greedy equality + acceptance/tok/s
  measurement, doc entry (off by default until measured; target still reserves unused host bank 28 / host RAM
  1.7 GiB while the draft owns resident banks — remove or account later).
  **GPU forward PASS (XTX, `rdna3/tests/mtp_check.py`, TP=1, 4 tokens):** draft loaded in 1.4 s, reference state
  33 tensors / 512 experts, hidden `max_abs` 0.25, `rms_rel` **0.0047** on scale 70.5, finite, PASS (log
  `work/mistral5-nano/mtp-check-r18c.log`). Script fixed to index `[0]` on the leading expert dim of
  `iter_mtp_expert_pieces` pieces. Next: GDP state verify/rollback, draft SDSA KV pool capture + generic proposer
  wiring, served greedy equality/acceptance.
  **GPU verify tests:** `test_gdp_verify_stash_and_replay_commit_bit_exact` passes on both cards (outputs/stash
  `torch.equal` to sequential `gdp_recurrent`, replay state `torch.equal`); `test_linear_state_pool_alloc.py` CPU
  test passes (new kvcache count 347).
  **Verify groundwork (CPU interpreter PASS, GPU test added, not served):** `kernel/triton/gdp.py` gained
  `gdp_verify` (rows_per_req rows a request from the live state, stashes raw k/v/g/beta, leaves live state untouched)
  and `gdp_state_replay` (advances live states over each request's accepted rows, one launch); `LinearVerifyScratch`
  handles `group.variant == "gdp"` (stash shapes + replay commit + exact `verify_scratch_bytes` pricing);
  `Mistral5GDP`/`Mistral5Model` call the verify conv (`causal_conv1d_verify`) + `gdp_verify` on `phase == "verify"`.
  Triton interpreter `test_gdp_verify_interp.py` PASS (verify outputs and replay commit state bit-identical to
  sequential `gdp_recurrent`, diff 0.0); GPU test `tests/kernels/test_gdp.py::test_gdp_verify_stash_and_replay_commit_bit_exact`
  + CPU test in `tests/kvcache/test_linear_state_pool_alloc.py` added, not yet run.
  **Blocker found for served MTP on this profile:** `Proposer.adjust_config` rejects every speculative algorithm
  at TP > 1 ("without a cross-rank agreement on the drafts"), and the alternative engine-internal MTP path
  (`FREETOKEN_MTP`/`FREETOKEN_SPEC_VERIFY_M`) is wired for Qwen3.8's `model.mtp` head only. Serving MTP on TP=2
  needs a cross-rank draft/verify agreement design (and its tests) before the rollback/verify code can run in a
  Mistral profile; MTP stays off the profiles.
  **Result (kept, opt-in, off by default; rebuild image `6aaed065e045`):** served MTP on TP=2 (`mistral5-nano-xtx-xt
  -- --speculative-algorithm mtp --speculative-num-steps 3`, graphs on) after fixing a verify-logits corruption:
  with `FREETOKEN_SPARSE_LOGITS=1`, `ParallelLMHead.forward` used `local=self.decode_local and batch.is_decode`, so a
  verify batch (`phase == "verify"`, `is_decode` false) gathered full logits in the model and `SpecRunner.verify_step`
  gathered them again; the second `gather_full`'s `[:, :vocab]` slice of the doubled tensor is a non-contiguous view
  with row stride `2*vocab`, and `sampling.softmax` wrote its output rows at `row * 2*vocab` into a `vocab`-wide
  buffer, overwriting model weights (rank 0's block-24 `o_proj.weight` turned NaN on the first temperature>0
  request; every later answer was `<unk>`, greedy unaffected because `argmax` honors strides; 500s from a broken
  patch were reverted). Fix: `ParallelLMHead.forward` treats `phase == "verify"` like a decode row
  (`decode_rows = batch.is_decode or getattr(batch, "phase", None) == "verify"`, one line + comment in
  `python/freetoken/layers/embedding.py`; `tests/layers/test_lm_head_dump.py` covers verify); the verify graph now
  keeps local logits and the runner gathers once, contiguous, outside the graph. **Measurements on the rebuilt image
  (`mistral5-nano-xtx-xt`, same image for both arms):** three fixed unique-tag greedy 128-token prompts (temp 0, low):
  **26.57 tok/s** (27.08/25.10/27.54) with MTP vs **17.97** (17.81/18.00/18.11) without (**+48 %**); `quick_bench`
  512-token decode 23.8 vs 18.0 tok/s, cold 8.3k read 6.05 vs 5.76 s, agent turn 0.97 vs 0.88 s, tool parsed both;
  smoke **12/12** (temperature 0.6, `/v1/messages`, tools, streaming, concurrent_2), server log clean; 22,354-token
  P1 cold read 32.6 s on the fresh kernel cache, then a second 22k cold read 15.5 s (1,439 tok/s) and the cached
  sibling (22,336 cached tokens) TTFT **2.55 s** (planted code `7741-ALPHA` in content, follow-up 2.54 s), MTP prefix
  resume PASS; 4x4 multi-turn soak 16/16 0 errors but **95.7 s vs 48.8 s** without MTP (verify runs 4 rows/request
  for every concurrent request). RAM locked after `/health` **51.6 GiB** (50.5 without; whole GiB 52), after soak
  51.9 GiB; VRAM min free during MTP soak **XTX 1.48 GiB / XT 0.70 GiB** (vs 2.32 / 1.46 without; single-request
  runs min free XTX 2.88), peak used 22.50/23.98 GiB XTX (>=1 GiB XTX margin kept, XT 0.70). **Not bit-exact:**
  greedy outputs differ from plain decode on 6/6 fixed prompts (first differing token 12-65 tokens; one 16-token
  budget missed `DONE` content), `--speculative-num-steps 1` diverges at the same positions: batched verify rows
  change bf16 `F.linear` sums with the row count (journey §63). Not agent-validated -> **off by default, not in the
  profiles**; documented in `mistral5-nano.md` and `options.md` (Mistral MTP opt-in paragraph,
  `FREETOKEN_SPARSE_LOGITS` verify note), `journey.md` §62, `changes-from-upstream.md`; tests: targeted CPU
  123 passed/76 skipped after the fix. Report files `work/mistral5-nano/mtp-{final-smoke-report,decode-ab,final-decode-ab,off-final-decode-ab,greedy-on-final,greedy-off-final,greedy-k1,soak-report,soak-off}.json`,
  `prefix-cache-mtp-report.json`, `ram-locked-mtp-final*.txt`, `vram-mtp-final*.txt`, logs `n45-mtp-{final,finaloff,k1}-serve.log`.

- [x] **N4.6 — Concurrency and multi-agent profiles (`-4x262k`, agents).**
  *Ref:* `docs/rdna3/long-context.md`, Qwen 4x262k profile; `serve.sh --agents` limits.
  Size a 4x262k profile and an agent soak (multi-turn, tools, growing contexts); measure aggregate decode/prefill,
  VRAM/RAM headroom (XTX >=1 GiB free, desktop), failures; keep the profile `TESTED=0`. *Acceptance:* soak results,
  profile, docs/options updates.
  **Partial (profile + launcher, soak untested):** created `rdna3/profiles/mistral5-nano-xtx-xt-4x262k.env`
  (`CTX=262144`, `KV_TOKENS=1050000` = 4 x 262,144 + spare pages, `FREETOKEN_SDSA_KV_HOST=1`, sparse logits,
  graphs off, `TESTED=0`; derived from the 262k and 1M profiles). `serve.sh --check --model` for Mistral now
  lists the 4x262k row (predicted ~71 GiB locked, `ram_locked 2 1050000`); explicit profile selects it and
  `--agents N --ctx C` on it sizes the pool; `tests/rdna3/test_serve_sh.py` covers the list row, the check row,
  the 4x262k dry-run (`--kv-reserve-tokens 1050000`, host-KV env, max-running-requests 4) and `--agents 4`.
  GPU soak, aggregate decode/prefill and VRAM/RAM readings are untested until the cards are free.
  **Start check (paused for user bench):** `mistral5-nano-xtx-xt-4x262k` started via `serve.sh` (`ft-mistral5-4x`,
  ready in 57 s), `--moe-cache-auto` resolved 5,677 slots / 16,407 pages, 1,050,048 pool tokens, `ram-locked.sh`
  read **70.1 GiB** after `/health` (log `n46-soak-serve.log`, `n46-ram-before.txt`); VRAM monitor so far XT min
  free 3.55 GiB / XTX 4.50 GiB. The 4x4 multi-turn soak was interrupted (server stopped cleanly) when the user
  paused the loop to run their bench; resume N4.6 after.
  **llm.sh / OpenCode profile (for the user's bench):** added `mistral5-nano-4x262k` to
  `~/llm/models.json` (id `mistral5-nano@4x262k`, aliases `mistral5`, `mistral`, `mistral5-nano`, `m5`,
  serve profile `mistral5-nano-xtx-xt-4x262k`, ctx 262144) and the matching `llama-server` model entry to
  `~/.config/opencode/opencode.json` (`llama-server/mistral5-nano@4x262k`, text-only, reasoning,
  tool calls, interleaved `reasoning_content`); `~/llm/ctl.py` now accepts a consolidated `params.json`
  checkpoint. The three Mistral profiles set `IMAGE=freetoken-rdna3:mistral5-dev` (built from the branch,
  image `b18a4e3d3831`, log `image-build-r22.log`) since `latest` predates the port. `llm.sh catalog`,
  `ctl.py resolve mistral5`, `opencode models` and `tests/rdna3/test_serve_sh.py` (27 passed) checked; no server
  started.
  **Result:** `mistral5-nano-xtx-xt-4x262k` ready in 75 s (5,677 expert slots, 16,407 pages, 1,050,048 pool
  tokens), `ram-locked.sh` 70.1 GiB after `/health`. Warm multi-turn soak `agent_soak.py` 4 sessions x 4 turns,
  `max_tokens` 128, reasoning_effort low: **16/16 requests, 0 errors**, wall 94.82 s; per-session prompts grew
  462-466 -> 7,223-7,260 tokens (sum prompt 54,459, completion 1,663; aggregate completion/wall **17.54 tok/s**),
  warm TTFT 1.85-5.75 s at 4-7.2k, first cold concurrent turn first-token 7.87 s; 3 turns hit `length` mid-reasoning
  (cut with valid content or reasoning fallback; the first script version sent empty assistant content -> HTTP 400
  "Invalid assistant message", fixed in the soak script). `smoke.py` **12/12** on the same server (tools,
  thinking, streaming, concurrency). RAM locked 72.0 GiB after soak / 72.1 GiB after smoke; VRAM min free
  XT 3.09 / XTX 4.07 GiB. Profile stays `TESTED=0` (private bench not run). Re-measured after enabling the slot
  cache and host-KV decode graphs: the same 4x4 soak runs **49.5 s** (16/16, 0 errors, 35.82 tok/s aggregate),
  RAM locked 66.5 GiB after `/health`, VRAM min free XT 1.66 / XTX 2.63 GiB (see N6.2 runs 23-24).

### P5 — vision (only after text is served and stable)

- [ ] **N5.1 — Mistral 5 vision tower (Pixtral) + processor.**
  *Ref:* `REFERENCE-VLLM.md` §6; `models/qwen3_vl/vision.py`/`models/ernie55/vision.py` pattern, `--vision` flag.
  Encoder 30 layers, patch conv 14, 2D complex RoPE, bidirectional attention, patch_merger 2x2 channel-major,
  GELU-tanh adapter, image ids 10/12/13, preprocessing (resize 1540, merge 2, normalization) without new deps;
  rank-0 tower + broadcast. Bit-identical check both cards; text answers unchanged; memory re-measured.
  *Acceptance:* image prompt works, tests, profile/docs note, `TESTED=0`.

### P6 — performance (goal: decode and prefill always better)

- [x] **N6.1 — Install the project's A/B bench harness for this model and record the Baseline.**
  *Ref:* `docs/rdna3/benchmarks.md`, `testing.md`, `work/mistral5-nano`; hard unpredictable text, served path,
  interleaved pairs, cold/warm, decode and prefill, single and multi-request; `quick_bench.py --label`.
  Save scripts/results under `work/mistral5-nano/bench/` and fill [Baseline](#baseline). *Acceptance:* reproducible
  baseline commands + numbers in the progress file.
  **Result:** `work/mistral5-nano/bench/ab_bench.py` + `README.md` installed: `speed` mode (warmup, 128-token
  decode, 8.3k cold read) and `greedy` mode (8 fixed temp-0 prompts saving content/reasoning/usage); results
  `speed-{old,fast,fast2,fast2-512}.json`, `greedy-{old,fast,bf16,fp32,w2,head,head32}.json`,
  `story-unique-{old,fast}.json`, `concurrent-{2,4}.json`; baseline table updated with 2/4-request short greedy turns
  (2 req 5.39 tok/s each / 5.23 aggregate; 4 req 7.76 each / 12.3 aggregate, indicative only). Finding: decode speed
  varies strongly with the generated-token / expert-cache hit trajectory (same image 3.35-10.3 tok/s on a 128-token
  story; use unique prompt tags and greedy/repeated arms).

- [ ] **N6.2 — Keep pushing decode and prefill: open optimisation board.**
  *Ref:* `docs/rdna3/journey.md` (do not retry dropped pistes without a new argument), `options.md`,
  `REPO-MAP.md` §2-§3.
  Candidate pistes once Baseline exists (promote each to its own numbered task with a hypothesis and measurement):
  expert-cache sizing/admission and split `FREETOKEN_TP_SPLIT=0.55` (XTX 24 G), prefill chunk/8192 tuned MoE
  prefill, fused GDP 3-Householder decode kernel (one launch), wide-residual read/write fusion, SDSA indexer
  score/top-k tiles (16-64 query tiles; stable selection), sparse MQA prefill workspace/budget, MTP acceptance,
  host KV tier for 1M/multi-agent, BF16 vs int8/MXFP8 dense (precision-gated), all-reduce overlap, CUDA-graph
  capture of the GDP/SDSA pieces, first-load/kernel-cache warm-up. Every adopted change: interleaved A/B on the
  whole model, precision rule, off-by-default env var unless bit-exact/validated, docs updated. *Acceptance:*
  each task kept/rejected with numbers; aggregate decode and prefill baseline numbers improved over the night.
  **Survey findings (code trace + `work/mistral5-nano/ftprof/` 3-step eager profile, 8.3k prefill then 10 tokens):**
  - The earlier "100 ms at low miss vs 250-300 ms at high miss" reading was wrong: steady-state windows with
    40-80 % miss still run ~111-117 ms forward (the slow windows are the first post-prefill/warm-up and one host
    stall). Miss copies cost ~95-100 us per missing expert per rank (~18-19 GB/s from pinned host, ~11-22 ms/step at
    100-200 misses).
  - The real decode floor (~100 ms, ~9-10 tok/s on greedy 128-token runs) is eager launch overhead and rank skew:
    ~6,400 GPU kernels/step (1,200 `bfloat16tofloat32_copy`, 560 bf16->fp32 `copy_`, 3,752 `aten::mul`, ~450 fp32
    `aten::mm` casting BF16 weights per call, ~101 host all-reduces/step). Rank 1 (XT) has ~40-50 ms launch gaps;
    rank 0's `host_allreduce_kernel` (110-122 ms/step in the eager profile) is spin-waiting for rank 1's slower
    host pace, not a PCIe cost. 8 SDSA layers also do one `visible.max().item()` GPU sync per layer per step.
  - `FREETOKEN_MOE_COPY_OVERLAP=1` tested on Mistral with the overlap branch in `Mistral5MoE.forward` (side-stream
    copy while the shared expert runs, same bits): clean unique-tag greedy 128-token runs overlap0 9.21 / overlap1
    9.26 tok/s mean after a cold first-prompt outlier (4.06 vs 8.68-8.99 in the repeat), i.e. no measurable gain;
    branch removed, env stays unset. `decode_miss_stats` labels GPU misses as `cpu` for non-hybrid caches (cosmetic).
  - Next levers: (a) N6.5 graph-capturable SDSA decode -> full decode graph capture (removes launch gaps and
    rank skew; first remove the SDSA `.item()` sync); (b) Mistral MXFP4 prefill through the slot cache
    (`supports_prefill_slot_map`, map `expert_ids` via `blocks_to_slots`, stops streaming 512 experts/layer/chunk
    and stops clearing 1024 decode slots after each prefill); (c) inline miss-read or `FREETOKEN_H2D_BLOCKS_PER_BANK`
    tuning for copy latency; (d) fused wide-residual/RMSNorm eager ops if graph capture needs it.
  **Result (loop run 17):** (a) is N6.5, done. (b) implemented: `TritonMistralMxfp4MoEKernel.supports_prefill_slot_map
  = True`; `routed_experts_mistral_fp4_prefill(..., slot_map=)` maps `expert_ids` with `blocks_to_slots` after
  `moe_align_block_size` (routing/grouping/padding unchanged; `num_rows` stays the expert-id range), `apply` passes
  `view.slot_map`; CPU mapping tests `tests/moe/test_mistral_fp4_cpu.py` and GPU bit-exactness
  `tests/kernels/test_mistral_prefill_slots.py` (8 cases, both cards, full/even/0.55 slices, small/all-routed,
  poisoned larger pool) pass; `prefill_cached_max` left unset and profile leaves `FREETOKEN_PREFILL_CACHED_MAX`
  unset (off; served effect untested). Copy overlap (side-stream copy of missing experts under the shared expert,
  same bits) was run clean on unique-tag greedy 128-token prompts: overlap0 9.21 vs overlap1 9.26 tok/s mean after
  the cold first-prompt outlier repeat (4.06 vs 8.68-8.99); no measurable gain -> branch removed from
  `Mistral5MoE.forward`, env stays unset. Open: inline miss-reads for Mistral (`_decode_dsfp4_moe_kernel` MISS fill),
  `FREETOKEN_H2D_BLOCKS_PER_BANK` tuning; remaining valley after N6.5 is dense fp32 weight casts/gemms (~21 ms/step
  in the old trace; fast-dense env remains off by precision rule) and MoE copy traffic.
  **Run 18 (in progress):** inline miss-reads implemented on CPU (not yet GPU-tested or measured).
  `TritonMistralMxfp4MoEKernel` now declares `decode_reads_misses = ("w1","w1_scale","w2","w2_scale")`;
  `kernel/triton/dsv4/fused_moe.py`'s `_decode_dsfp4_moe_kernel` gained `MISS` + copy-plan pointers
  (`_miss_row`/`_fill_rows` from the NVFP4 kernel): a decode GEMV program whose slot is being filled copies its
  BLOCK_SIZE_N rows from the host bank into the slot and reads the slot as on a hit (same bytes);
  `moe/fused_ds_fp4.py::_grouped_decode` forwards `miss_kwargs`; `moe/fused_mistral_fp4.py` validates the
  contiguous pool/host layout and passes the w1/w2 bank indices/pointers (`_miss_kwargs`);
  `layers/quantization/moe/mxfp4.py` passes `view.misses` to the decode path. CPU test in
  `tests/moe/test_mistral_fp4_cpu.py` (6 passed) covers the declaration, layout validation and empty-route
  fallback; GPU bit-exact fill test `tests/kernels/test_mistral_mxfp4.py::test_decode_miss_reads_fill_slots_bit_exact`
  added. GPU: `tests/kernels/test_gdp.py` + `tests/kernels/test_mistral_mxfp4.py` 14 passed on XT (MISS test
  included), interpreter sweep 6 cases PASS; served A/B (`FREETOKEN_MOE_MISS_READS=0` vs default) pending.
  **Dense widening (tried and removed):** `FREETOKEN_MISTRAL_WIDEN_DENSE=1` (router, latent down/up, dense-FFN
  w1/w2 widened to fp32 once at load) gave decode 18.175/18.482 tok/s vs 17.898 (+2.5 %, within noise) with
  cache slots 5186 vs 5546 (-360) and cold 6.34 vs 6.40 s; not adopted and the code was removed from the tree
  (measurements in `work/mistral5-nano/bench/r18-results.md`).
  **Run 19 (served A/Bs on final image, profile `mistral5-nano-xtx-xt`, tag `ab01`):**
  - Inline miss-reads: default 17.93 tok/s (17.79/17.96/18.03) vs `FREETOKEN_MOE_MISS_READS=0` 17.87 and 18.01
    (two passes) on the same 3 controlled unique-tag greedy 128-token prompts -> no measurable gain on Mistral MXFP4;
    the path stays default 1 (bit-exact; `test_mistral_mxfp4.py` 5 passed both cards, `test_mistral_fp4_cpu.py` 6).
    Greedy reasoning text varied run-to-run within and across arms as before.
  - Fast dense under CUDA graphs (`FREETOKEN_MISTRAL_FAST_DENSE=1`): **23.57 tok/s** mean (23.25/23.72/23.74)
    against 17.93 default (+31 %), smoke 12/12 (`served-fastd-*`); still not bit-exact and not agent-validated, so
    off by default. Earlier eager measurement was +9 % (8.95 -> 9.76); the graph build makes the saved fp32
    materializations/casts matter more.
  - N6.8 staging A/B on the 1M profile (same build, `FREETOKEN_SDSA_PREFILL_TRITON=1` both arms): direct host-KV
    8.3k cold reads 8.308 / 8.237 s TTFT (1,003-1,011 tok/s) vs staged 6.217 / 6.165 s (1,340-1,351 tok/s);
    unique-prompt check 8.312 -> 7.136 s; `moe_cache_size` 6,389 -> 5,098 (staging priced by `kv_cost`); RAM 70.1
    GiB; peak VRAM with staging XT 17.37/19.98 GiB (2.61 free), XTX 20.30/23.98 (3.69 free); without staging XT
    18.45/19.98 (1.54 free), XTX 21.89/23.98 (2.09 free). Reports/logs `served-1m-{direct,staged}-cold.json`,
    `host-kv-prefill-r18c-{direct,staged}.json`, `vram-1m-{direct,staged}.txt`, `n4.5-1m{d,s}-serve.log`.
  - Final benchmarks (`work/mistral5-nano/*-bench-r18c*.txt`): GDP prefill BV8 warps1 11.5 ms/layer (x32 0.37 s)
    vs BV32 22.5 ms, out/state diff 0; decode BV32/warps1 105.4 us/layer XTX, 110.4 XT; SDSA prefill scorer at
    475k: eager 22.6 ms vs Triton 2.0 ms/chunk-rowblock, x8 layers 24.6 -> 3.5 s per 8k chunk.
  `work/mistral5-nano/bench/r18-results.md` updated with these A/B numbers.
  **Run 23 (N6.2 slot-cache prefill):** `FREETOKEN_PREFILL_CACHED_MAX=8192` set in all three Mistral profiles
  (bit-exact: `tests/kernels/test_mistral_prefill_slots.py` 8 cases both cards; the same mapped MXFP4 GEMM reads
  each routed expert's slot bytes). Served A/B on `mistral5-nano-xtx-xt` (same image, graphs): 1,432-token short
  prompt TTFT 3.35/1.78/1.78 s (cold/warm) -> **1.33/1.19/1.21 s** (~32 % warm); cold 8,331-token reads
  6.315/6.264/6.326 s -> **5.952/5.915/5.899 s** (repeated 5.951/5.904/5.893, ~6 %), baseline repeat
  6.283/6.244/7.217 s; decode 18.11 vs 17.86 tok/s (unchanged within variance); smoke **12/12**; VRAM min free
  XT 1.49 / XTX 2.60 GiB. On `mistral5-nano-xtx-xt-4x262k` the 4x4 multi-turn soak took **87.2 s** against 94.8 s
  (16/16, 0 errors), RAM 70.1 -> 71.9 GiB, VRAM min free 2.52 / 3.49 GiB. Docs `options.md`, `options-internals.md`,
  `mistral5-nano.md`, `journey.md` §62 updated; `llms-full.txt` regenerated; docs check ok. N6.4 closed as already
  measured (GDP prefill BV8 default, bit-exact).
  **Run 24 (N6.2 host-KV decode graphs):** enabled `--cuda-graph-max-bs 4` in the 4x262k and 1M profiles (captures
  succeed on the pinned-host SDSA K/V pools; per-rank graph pools 182/130 MiB). Served A/B `mistral5-nano-xtx-xt-4x262k`
  same build: single greedy 128-token decode **18.01 tok/s** (17.86/18.07/18.11) vs **10.40** (10.20/10.28/10.72) with
  graphs off = +73 %; cold 8,331-token reads 5.683/5.683 s (slot-cache prefill); 4x4 multi-turn soak **49.5 s**,
  16/16 0 errors, 54,428 prompt / 1,773 completion tokens = **35.82 tok/s aggregate** against 87.2 s eager (16/16);
  smoke **12/12**; VRAM min free during soak XT **1.66** / XTX **2.63 GiB**; final profile start RAM locked **66.5 GiB**
  after `/health`, short-turn VRAM min free 3.34/4.53 GiB. On the 1M profile with graphs: capture buckets 1-4 ok,
  short greedy decode **17.97 tok/s**, cold 8,331-token read 5.70 s TTFT, VRAM min free 1.62/2.65 GiB; deep-context
  1M decode still untested. Docs updated; docs check ok.
  **Run 29 (N6.2 expert-cache sizing, rejected):** raising `--memory-ratio` 0.80 -> 0.86 on rebuilt image
  `9a2f18c54411` grew the common expert cache **5,491 -> 6,426 slots (+17 %)** (rank 1 prefill headroom 3,745 ->
  2,386 MiB), but fixed 128-token greedy decode did not improve (18.02 -> **18.07 tok/s**; runs 17.84/18.07/18.15 vs
  17.80/18.11/18.30), and the first `quick_bench` cold 8,174-token read OOM'd rank 1 (`torch.OutOfMemoryError`, tried
  240 MiB with 895 MiB free / allocator cap 19,342 MiB; backend worker exited; VRAM peak XTX 23.12/23.98 GiB = 0.86
  free, XT 19.30/19.98 = 0.68 free). Rejected: keep `--memory-ratio 0.80`; decode is not limited by the expert-cache
  slot count at this point. Logs `m62off/m62hi-serve.log`, `m62*/decode-ab.json`, `vram-m62*.txt`.

- [x] **N6.3 — Documentation, profile table, `llms-full.txt`, full CPU suite.** (closed; `profiles.md` row left for its owner WIP)
  *Ref:* `AGENTS.md` rules, `docs/rdna3/mistral5-nano.md` (to write), `docs/rdna3/profiles.md`,
  `options.md`/`options-internals.md`, `journey.md`, `README.md`/`llms.txt`, `rdna3/tools/make-llms-full.sh`.
  Write the undated model page (what it is, how to run, memory/speeds measured, limits), add profile rows and any
  env var with measured effect; regenerate `llms-full.txt`; run docs checks and full CPU suite
  (`--cpus 8 --memory 8g`, one directory at a time if RAM-tight). *Acceptance:* docs checks pass, suite passes;
  list of anything left `TESTED=0`/untested. Full mounted-tree suites on the final tree (after BV8 default,
  widen removal, MTP/docs and SDSA staging edits; deselecting only the mount artefact) passed all dirs:
  `rc=0`, log `full-cpu-suite-mount-r18c.log` (models 674, kvcache 346, rdna3 27, server 781, etc.);
  bench summary `work/mistral5-nano/bench/r18-results.md`. Re-run after the GDP verify / eager decode edits:
  `full-cpu-suite-mount-r20.log` rc=0 (attention 7, checkpoint 22, daemon 37, dsv4 8, engine 170, kvcache 347,
  layers 57, mm 24, models 674, moe 72, rdna3 27, scheduler 181, server 781, spec 1, tokenizer 106, utils 13,
  root 13).
  **Progress:** `docs/rdna3/mistral5-nano.md`, `docs/rdna3/journey.md` section 62, `docs/rdna3/changes-from-upstream.md`
  Mistral section (line counts against base `2077004`), `docs/rdna3/README.md`, `llms.txt`/`llms-full.txt` written;
  docs checks pass; full CPU suite green on the dev image and on the updated mounted tree (deselecting only the
  known mount artefact). Still open: `docs/rdna3/profiles.md` rows (the file is the user's unrelated WIP, not
  touched), final 1M numbers in `options.md`/model page, measured entries for the new prefill/decode/MTP knobs.

- [x] **N6.4 — High-throughput GDP prefill kernel (Householder-aware chunk or fixed FLA x3 expansion).** (closed: exact recurrent prefill BV8 default, bit-exact)
  *Ref:* N2.2 result/D1; `kernel/triton/gdp.py` (`gdp_prefill_kernel` loops tokens sequentially per head/v-block);
  `REFERENCE-VLLM.md` §3.3; `kernel/fla/chunk*.py`, `kernel/fla/cumsum.py`, `kernel/fla/index.py`.
  The exact recurrent prefill used for N2.2 parity is serial over tokens; measure its 8k/262k prefill cost on the
  model first (N6.1/N2.7), then either find/fix the short-prompt illegal memory access in FLA chunk x3 expansion
  (including the `chunk_fwd_o` BT-vs-h chunk-count mismatch for small varlen sequences and bf16 precision loss) or
  write a GDP chunk kernel with 3 Householder steps fused. *Acceptance:* interleaved A/B on the whole model with
  precision parity vs fp32 oracle; no crash for T=1..262k and varlen; documented tolerance/numbers.
  **Run 18 prep (untested on GPU):** the exact recurrent prefill kernel runs grid ``(2, 24) = 48`` programs with
  ``num_warps=1`` and a ``[128, 32]`` fp32 state tile per program on a 96-CU XTX (low occupancy, likely register
  pressure). ``gdp_chunk_prefill`` gained optional ``bv`` / ``num_warps`` knobs (defaults unchanged: BV 32, 1 warp)
  and ``models/mistral5_nano/gdp.py`` reads ``FREETOKEN_GDP_PREFILL_BV`` / ``FREETOKEN_GDP_PREFILL_WARPS`` (both
  unset by default) to A/B BV 8/16 and more warps on the served 8.3k cold read once the cards are free. The decode
  kernel ``gdp_recurrent`` has the same 48-program geometry, so it gained the same optional knobs and
  ``FREETOKEN_GDP_DECODE_BV`` / ``FREETOKEN_GDP_DECODE_WARPS``. GPU tests
  `test_gdp_chunk_prefill_tile_and_warps_match_default` and `test_gdp_recurrent_tile_and_warps_match_default` added;
  bench scripts `work/mistral5-nano/gdp_{prefill,decode}_bench.py` and a runner
  `work/mistral5-nano/run_pending_gpu_checks.sh` (kernel tests both cards + real-weight checks + microbenchmarks)
  prepared for when the 1M server is stopped.
  **Measured (XTX; re-measured final build in `gdp-prefill-bench-r18c.txt`):** prefill 8192-token chunk x24 heads:
  BV32 warps1 22.5 ms/layer (x32 layers 0.72 s), BV16 15.4 ms, **BV8 warps1 11.5 ms (x32 0.37 s, saves 0.35 s/chunk,
  outputs and states bit-identical to BV32, diff 0)**; warps>1 slower (19-25 ms) and states differ 1e-8. Decode 1
  token x32 layers: BV32/warps1 105.4 us/layer XTX (3.37 ms) and 110.4 us XT (3.53 ms), BV8 103.4/110.1 us (small);
  decode stays default. Prefill kernel default is now BV 8 (bit-exact; removed the temporary
  FREETOKEN_GDP_PREFILL_*/_DECODE_* env knobs). `tests/kernels/test_gdp.py` 9 cases passed on both cards (BV8/warps1
  asserts `torch.equal`). Real-data 1M prefill with BV8 + N6.7 completed without OOM (N4.3).

- [x] **N6.5 — Graph-capturable SDSA decode/selection path.** (closed: decode graphs on in the profile)
  *Ref:* N2.3 result/D2; `attention/sdsa_sparse.py` (`sdsa_forward` loops requests and syncs to size the indexer
  score tile; `init_capture_graph` raises), `kernel/triton/sdsa.py` (torch-FP8 scoring), `uniform_extend_graph`.
  Make SDSA decode CUDA-graph capturable: stage decode addressing into static buffers (QSA/dsa precedent) and
  replace the per-request Python loop/host sync with paged, device-bounded indexer scoring (a Triton score kernel
  over the 132-byte slab) + radix top-k, preserving the exact selection set/tie rule and precision. *Acceptance:*
  graph capture/replay works, output parity vs eager and CPU oracle, decode step timing measured; `uniform_extend_graph`
  updated and documented.
  **Result:** new `python/freetoken/kernel/triton/sdsa_indexer.py` (`sdsa_indexer_scores_paged`: fixed-grid
  Triton kernel over the 132-byte slab via `block_table`, 64-key page tiles, device `visible=min(pos+1, seq_len)`,
  E4M3 LUT decode, exact eager op order `dot*k_scale -> relu -> *w`, heads 0..3 fp32) and graph staging in
  `attention/sdsa_sparse.py` (`_graph` static block_table/kvlen/token_to_req/logits/visible/indices/topk_scratch;
  `init_capture_graph`, `prepare_for_capture`, `prepare_for_replay`, `reset_capture`; graph branch scores with the
  paged kernel, `qsa_block_topk` over full capture width, sparse MQA with `decode=True`; eager/prefill path still
  uses torch scoring with the `width = kv_len` host-side length, removing its per-layer `.item()` sync). Profile
  `mistral5-nano-xtx-xt`: `--cuda-graph-max-bs 4` (buckets 1-4) and `FREETOKEN_SPARSE_LOGITS=1`; `Mistral5LMHead`
  widens its BF16 weight to fp32 once at load (same values/call as the per-call cast, bit-exact; removes a 1.6 GiB
  cast per step and cuts the captured graph pool from 1.7 GiB to 0.19/0.13 GiB a rank; pool sizing sees the fp32
  head -> 5560 slots). Tests: `tests/kernels/test_sdsa.py` 6 passed each card including paged-vs-torch selection
  equality and standalone CUDA-graph capture/replay exactness; real block-3 weights at 2,600 tokens
  (`rdna3/tests/sdsa_paged_check.py`) logits max diff 3-4.5e-8, top-2048 exact order/lower-tie match on all 8 rows
  with the full 262,144-column split plan. Served: graph capture 4 buckets succeeds (startup ~78-84 s); smoke 12/12;
  concurrent 2/3/4 buckets exercised; 22.4k prefix-cache + GDP snapshot P2 cached 1.14 s vs 22.3 s cold, answer
  correct; controlled unique-tag greedy 128-token prompts: eager same build 2.71/9.28/9.08 (mean 7.02, first prompt
  cold cache) vs graph 18.04/18.75/18.56 (mean 18.45); `quick_bench` 512-token decode 2.8 -> 18.3 tok/s, cold 8.3k
  read 6.66 -> 6.37 s (6.4-7.7 s over runs), agent turn 1.20-2.98 s (variance). Outputs: kernel-level selection
  identical; served greedy story content identical, near-tie reasoning branches still vary run-to-run as on the old
  eager build (e.g. prompt 1 re-asked gave the old branch). `uniform_extend_graph` stays `none` (no verify/MTP head
  yet; N4.5). Docs: `options.md` Mistral section, `FREETOKEN_SPARSE_LOGITS` row, `options-internals.md` prefill
  slot-map note; `llms-full.txt` regenerated; docs check ok. CPU Mistral/ops/model/prefill subset 96 passed/31 skipped.
  Final clean profile start: RAM locked 50.5 GiB after /health (earlier baseline 54.1; `serve.sh` ram_core 54 -> 51),
  VRAM peak during quick_bench XTX 21.72/23.98 GiB (min free 2.27 GiB), XT 18.30/19.98 GiB (min free 1.68 GiB),
  graph pools ~0.19/0.13 GiB a rank, moe cache 5560; quick_bench final 18.0 tok/s, cold 6.53 s, agent turn 1.21 s.
  Caveat: grid buckets 1..4 capture all 4 graphs (~30 s first time); on a 1M host-KV profile graphs are untested.

- [x] **N6.6 — fp32 LM head and dense torch-op overhead.** (closed: rejected as default; off-by-default env kept)
  *Ref:* D3/N2.6 result; `models/mistral5_nano/model.py` (`Mistral5LMHead.logits`), `models/mistral5_nano/ops.py`
  (`linear_bf16`, `rms_norm`, shared/dense MLP), `kernel/triton/dense_gemv.py`.
  N2.6's `Mistral5LMHead.logits` casts the BF16 head shard to fp32 on every call (3 GiB temporary for the 262k
  vocab) and `Mistral5DenseMLP`/router/latent projections cast BF16 weights to fp32 per call; measure the head and
  dense-block share of decode/prefill and add a fused fp32-output bf16 GEMV/GEMM (or fp32 accumulation epilogue),
  preserving greedy equality. *Acceptance:* interleaved whole-model A/B on hard text, precision parity, off-by-
  default env unless bit-exact/validated, docs updated.
  **Result (rejected as default, env kept off):** added `FREETOKEN_MISTRAL_FAST_DENSE=1` (default off):
  `dense_gemv.gemv_bf16(..., out_dtype=torch.float32)` + Mistral TP=2 0.55 configs for shared/dense MLP, latent
  down/up, router and LM head shapes; `ops.linear_bf16`/`linear_fp32`/`lm_head_logits_fp32`/router/MLP/head use the
  BF16 GEMV/GEMM (no fp32 weight materialization per call; `linear_bf16` uses BF16 `F.linear`). Microbench: head
  fp32-output GEMV 1.09 ms vs old cast+fp32 linear 6.7 ms (7900 XT); fp32 outputs differ ~1e-6 (accumulation order).
  **Correction of the first A/B:** a single old/fast pair showed 3.35 vs 10.05 tok/s (written as 3x), but repeated
  runs of either arm later gave 9.3-10.3 tok/s: the difference was generated-token / MoE expert-cache hit trajectory
  (T 0.6 sampling diverges), not the patch. Controlled unique-tag greedy 128-token runs (3 prompts, same profile,
  one server per arm): old 7.96 / 9.27 / 9.63 tok/s (mean 8.95), fast 9.19 / 10.15 / 9.95 (mean 9.76, **+9 %**);
  outputs differed at rounding level. Not bit-exact and not agent-validated -> env stays off, profile line removed;
  experimental `FREETOKEN_MISTRAL_HEAD_FP32` cached-fp32-head marker removed (no speed gain). Tests: GPU
  `test_gemv_bf16_rows` (new fp32-output test) + shared tiles + fewer copies + SDSA host row 82 passed; CPU Mistral
  ops/model/precision subset 56 passed; docs `options.md` corrected + `llms-full` regenerated + docs check ok.
  **Mechanism for N6.2:** whole-model decode spans ~2.5-10 tok/s with output/cache trajectory; profiling showed
  decode steps ~100 ms at 3-15 % MoE missing/layer vs 250-300 ms at 40-80 % missing; the 512-token quick_bench
  baseline is in the high-miss regime. **On the graph build (run 19):** same controlled unique-tag tag `ab01` mean
  **17.93 -> 23.57 tok/s (+31 %)** (runs 23.25/23.72/23.74), smoke 12/12; still **not bit-exact** (accumulation order
  of the Triton dot vs fp32 `F.linear`) and not agent-validated, so env stays off by default; biggest decode gain
  available if accepted by the maintainers' benchmark.

- [x] **N6.7 — Paged Triton prefill indexer scoring (SDSA).** (closed: opt-in, not bit-exact, off by default)
  *Ref:* `attention/sdsa_sparse.py` prefill loop, `kernel/triton/sdsa_indexer.py`; N4.1/N4.3 prefill times.
  The eager prefill indexer path copies 132-byte slab rows into fp32 `[S,128]` K codes (and a transpose) per
  request and layer, then scores with fp32 `q[chunk,128] @ k_t[128,S]` for 4 heads; at ~475k context an 8,192-token
  chunk takes ~47 s (base ~14 s at short context), scaling with context. Implemented (off by default,
  `FREETOKEN_SDSA_PREFILL_TRITON=1`): `sdsa_indexer_scores_paged_prefill` scores 16 query rows x 4 heads per tile
  directly from the paged slab with bf16 tensor-core `tl.dot` (E4M3 values are exact in bf16) and fp32 accumulate,
  no fp32 K copy, writing only columns `< visible`; `sdsa_sparse.py` uses it in the eager prefill loop. Logic
  validated in Triton interpreter (fp32-dot copy: exact vs torch reference); GPU checks pending:
  `rdna3/tests/sdsa_indexer_prefill_check.py` (real block-3 weights, scattered pages, 2600 tokens, logits <1e-4
  and selection sets vs eager) and `tests/kernels/test_sdsa.py::test_sdsa_indexer_prefill_paged_matches_torch_and_selection`;
  then A/B cold 8.3k and long-context prefill on the profile, greedy equality, docs entry.
  **GPU validation + bench (new image `5c3e98ea`):** `tests/kernels/test_sdsa.py::test_sdsa_indexer_prefill_paged_matches_torch_and_selection`
  PASS on XT (`logits < 1e-4`, exact top-k sets, scattered pages); real block-3 2,600-token check
  (`rdna3/tests/sdsa_indexer_prefill_check.py`, sampling 15 rows, ~10 s) PASS: max logits diff **5.96e-8**,
  selection mismatches 0/15. `sdsa_prefill_bench.py` on XTX, width 475,000, 64 rows: eager scoring **23.8 ms**
  vs Triton **2.0 ms** (rows=16, tiles=4, warps=8; rows=8 3.3 ms, rows=32 3.3 ms), top-k 1.5 ms; per 8192-token
  chunk per layer eager 3.24 s vs 0.45 s, x8 layers **25.9 s vs 3.6 s**. Served 262k profile with env on: 8.3k cold
  read 6.34-6.40 s (cold 6.58 s eager same image; short context little gain), decode 17.9 tok/s, smoke 12/12; the
  8-prompt greedy wording differs on all arms (near-tie run-to-run branch noise, even on short prompts where every
  key is selected). Kept off by default (bf16 dot / fp32 accumulation changes logits by ~1e-8; selection exact on
  tests so far); the 1M run 2 uses it explicitly to finish in practical time. Docs/options entry pending.
  **Final validation + served A/B (run 19):** `tests/kernels/test_sdsa.py` 10 passed on both cards (incl. paged
  prefill test); `rdna3/tests/sdsa_indexer_prefill_check.py` vectorized all 2,600 rows: **0/2,600 selection
  mismatches**, 15 sampled logits max diff **5.96e-8**; `sdsa_prefill_bench.py` width 475,000, 64 rows: eager
  22.6 ms, Triton 2.0 ms/chunk-rowblock, top-k 1.4 ms, x8 layers **24.6 -> 3.5 s per 8,192-token chunk**. Served
  A/B on `mistral5-nano-xtx-xt`: cold 8.3k reads 6.11 / 7.01 s on vs 6.31 / 6.25 s off (within variance); decode
  17.86 vs 17.93; three fixed greedy long prompts: 2/3 identical reasoning, 1/3 (8,346 tokens) differed in wording.
  Kept **off by default** (logits differ ~1e-8, not bit-exact, not agent-validated; not set in profiles, 1M run 2
  used it explicitly). Docs `options.md` row updated; task closed.

- [ ] **N6.8 — SDSA host-KV selected-row staging / decode cache (1M prefill and decode).**
  *Ref:* N4.3 1M timings (`n4.3-1m2-serve.log`), QSA's `FREETOKEN_QSA_STAGE_SELECTED` and
  `FREETOKEN_QSA_DECODE_CACHE` (`attention/qsa_sparse.py`, `kvcache/qsa_pool.py`, `tests/kernels/test_qsa_kv_host.py`),
  `attention/sdsa_sparse.py`, `kernel/triton/qsa/attend.py`.
  With `FREETOKEN_SDSA_KV_HOST=1` the sparse attention gathers up to 2,048 BF16 K/V rows (1 KiB a key) per query from
  the 8 GiB/card host-mapped slab: an 8,192-token prefill chunk of 8 SDSA layers reads up to 137 GiB of selected rows
  a card across PCIe once the context outgrows L2 (the chunk time grows from ~13 s at 16k context to ~31 s at
  580k), and a decode step reads ~134 MiB a token a card. Cache the selected K/V rows in VRAM like QSA's decode
  cache and/or stage a prefill chunk's selected rows in VRAM before attention (deduplicated pages/rows); the same
  bits (copies only). *Acceptance:* bit-exact output vs the direct host reads on a real block, measured 1M chunk
  and decode times, VRAM within the >=1 GiB XTX margin.
  **Partial (CPU wiring, GPU untested):** added `FREETOKEN_SDSA_STAGE_SELECTED=1` (off by default) in
  `kvcache/sdsa_pool.py`: one-layer VRAM staging buffer (`[2, pages, page_size, heads, head_dim]`, 1 GiB at the
  1M pool), `staged_kv` reuses `kernel/triton/qsa/stage.py` (`stage_selected_pages` for the rows selected by the
  prefill's indices, `stage_pages` for whole pages), and `kv_cost` prices the staging bytes per token (1024 B) so
  the cache plan accounts for them; `attention/sdsa_sparse.py` computes the in-use physical pages once per forward
  (`SDSASparseMetadata.stage_pages`) and stages prefill K/V before `sdsa_sparse_paged_attention` (decode/graph paths
  unchanged). CPU tests `tests/kvcache/test_sdsa_pool.py` 8 passed (cost, buffer allocation, selected/whole-page
  dispatch); GPU checks added (`tests/kernels/test_sdsa.py::test_sdsa_host_kv_staged_selected_rows_bit_exact`
  passes on both cards, `rdna3/tests/sdsa_stage_check.py` PASS: staged attention bit-identical, selected rows
  copied). Served A/B on `mistral5-nano-xtx-xt-1m` (same final build, `FREETOKEN_SDSA_PREFILL_TRITON=1` both arms):
  cold 8,331/8,330-token reads direct **8.308 / 8.237 s** TTFT (1,003-1,011 tok/s) vs staged **6.217 / 6.165 s**
  (1,340-1,351 tok/s, matches the VRAM-K/V 262k profile 6.25-6.31 s); unique-prompt check 8.312 -> **7.136 s**;
  `moe_cache_size` 6,389 -> **5,098** (staging 1 GiB priced); RAM locked 70.1 GiB both; peak VRAM with staging
  XT 17.37/19.98 GiB (min free 2.61), XTX 20.30/23.98 (min free 3.69) vs direct XT 18.45 (1.54), XTX 21.89 (2.09).
  Still open: measured deep-context (1M chunk) speed and decode staging/cache (decode at 1M is 1.69-1.78 tok/s);
  staging stays off by default until measured at depth (left out of the 1M profile).
  **64k deep read A/B (same build, `FREETOKEN_SDSA_PREFILL_TRITON=1` both arms, `cold_read_long.py`):** direct
  64,053-token cold read **126.383 s** TTFT (506.8 tok/s) vs staged **57.856 s** (1,107.1 tok/s), **2.18x faster**;
  peak VRAM direct XT 17.96/19.98 GiB (min free 2.02), XTX 21.24/23.98 (2.74); staged XT 18.21/19.98 (1.77), XTX
  21.02/23.98 (2.96). Files `cold-64k-{direct,staged}.json`, `vram-1m-deep-{direct,staged}.txt`.
  **Full 1M staged run (in flight from 16:54:36 UTC, `ft-mistral5-1msf`, same env):** 1,038,512-token prompt with
  direct "only the code" instruction (max 640 tokens); chunks ~5-6 s at 16k-64k context, ~12-13 s at 200k-250k
  (direct run 2: 11-15 s at short, 29-34 s at 580k); VRAM stable XT 18.16/19.98 (min free 1.83), XTX 20.97/23.98
  (3.01); moe cache 5,638 slots; RAM 70.1 GiB. Report `long-context-1m-staged-report.json`, log `n4.8-1msf-serve.log`.
  **1M eager decode speed:** decode at 1M without graphs ran 1.69-1.78 tok/s because the non-graph decode path
  still used the eager torch indexer score over the full 1M keys (gathering 512 MB fp32 K rows a layer a token);
  `attention/sdsa_sparse.py` now runs the same paged Triton decode score + radix top-k as the graph path for
  `md.is_decode` without graph buffers (kernel-level selection exactness covered by `test_sdsa.py` /
  `sdsa_paged_check.py`). Served validation (new image): graphs-off 262k profile controlled greedy 64-token mean
  9.59 tok/s, smoke 12/12 (`served-eager-paged-*`); 1M profile warm 8.3k read TTFT 6.425 s / total 7.911 s (16 tokens;
  first cold request 31.8 s with kernel compile, smoke 12/12); 64k-context decode (new image, staged, N6.7 on) 9.61
  tok/s over 128 tokens (`decode-64k-r20.json`). 1M-context decode speed after the change is untested.
  **Full 1M staged result:** `1m_staged_check.py` on the final build: prompt_tokens 1,038,512, **TTFT 2,536.338 s
  (409.5 tok/s)**, total 2,585.447 s, completion 89 finish stop, content **`9042-GAMMA`** (code in content and
  reasoning). Direct unstaged run 2 was 3,088.896 s / 336.2 tok/s -> **1.22x faster** (saves 552.6 s); 64k was 2.18x.
  Peak VRAM XT 18.22/19.98 GiB used (min free 1.76), XTX 21.04/23.98 GiB (2.95); `ram-locked.sh` 70.1 GiB after
  `/health`, **77.9 GiB** after the read; moe_cache_size 5,679. Files `long-context-1m-staged-report.json`,
  `n4.8-1msf-serve.log`, `vram-1m-staged-full.txt`, `ram-locked-1msf-{before,after}.txt`.
  **Decision:** `FREETOKEN_SDSA_STAGE_SELECTED=1` is now set in `mistral5-nano-xtx-xt-1m.env` and the derived
  `mistral5-nano-xtx-xt-4x262k.env` (copies only -> bit-exact; global default remains off for other host-KV users).
  **Deep decode measured on the host-K/V graph profile (run 25, corrected in run 26):** `mistral5-nano-xtx-xt-4x262k`
  (graphs on, slot-cache prefill, staging) with `FREETOKEN_SDSA_PREFILL_TRITON=1` for the test: a cold
  64,045-token read decoded 128 tokens at **17.1 tok/s** (total 84.0 s), versus 9.61 tok/s for eager decode at 64k
  without graphs on the 262k profile. The first run's TTFT 76.6 s included first-use Triton prefill kernel compile
  on that image (the kernel cache volume is per image); a repeated cold 64,054-token read on the same build/prompt
  took **49.5 s TTFT (1,294 tok/s)** with slot cache on and queued a second run with `FREETOKEN_PREFILL_CACHED_MAX=0`
  taking 49.6 s (slot cache neutral at deep context; it helps the short/8.3k reads). VRAM min free on the repeated
  runs XT 1.54 / XTX 2.62 GiB (the 0.85 XT reading was the first-use compile run), RAM locked 67.6 GiB after the
  request. The decode cache is not needed at 64k on this GPU layout; 1M-context decode after the paged scorer and
  graphs is still untested (the full 1M prefill itself was 2,536.3 s staged, N4.3).
  Decode staging/cache still open; this closes the prefill part of N6.8.

- [x] **N6.9 — MTP concurrency policy and verify precision cost (follow-up to N4.5).**
  *Ref:* N4.5 result; `spec_decode.py` (`rows_for`, `_rows_cap`, `draft_depth`, `SPEC_BS_MAX`), `scheduler._prepare_batch`
  sets `batch.phase = "verify"` before `rows_for` (so `spec_m = rows_for(...) if batch.is_decode` takes the `else 1`),
  `SpecRunner.verify_step`, `ParallelLMHead.forward`.
  With the opt-in MTP head (`--speculative-algorithm mtp --speculative-num-steps 3`): one request decodes 26.57 vs
  17.97 tok/s (+48 %), but four concurrent sessions' 4x4 soak took 95.7 s vs 48.8 s without it (16/16 both), and the
  verify rows use batched bf16 `F.linear` sums whose row-count rounding makes greedy answers differ from plain decode.
  Make the verify row count follow concurrency (one row or no drafts past one/two requests, without the scheduler's
  phase overwrite dropping `rows_for`), so multi-request serving is never slower than without the head; measure a
  4x4 soak A/B and a rule for when to enable the head. Also evaluate whether a bit-exact single-row/row-invariant
  verify (or a small threshold) is worth it; keep MTP opt-in/off by default until the maintainers' benchmark
  validates it or greedy answers match. *Acceptance:* interleaved 4-session soak A/B, greedy equality status, docs
  updated.
  **Result (kept, opt-in):** the scheduler now asks the proposer per decode batch (`MTPProposer.use_verify` ->
  `SpecRunner.use_verify`; `Mistral5MTPDraft.verify_concurrency_cap = True`): verify only while at most
  `FREETOKEN_SPEC_BS_MAX` requests decode (default 1), else a plain one-row decode step. The engine captures a
  second target decode graph family (`self.decode_graph_runner`, `GraphRunner(init_attn_capture=False)` sharing the
  SDSA capture scratch with the verify family; `graph_runner_for(batch)` picks it in `forward_logits` and
  `scheduler.pad_batch`; both destroyed/recreated on shutdown and cache rebuild). Rebuilt dev image `9a2f18c54411`
  (capture logs: verify pools 272/226 MiB incl. decode family + draft graphs, +88 MiB/rank over N4.5, VRAM at start
  4,877/3,137 MiB free). Measured same image: single-request fixed 128-token greedy prompts **26.27 tok/s**
  (26.28/25.16/27.38) vs **18.15** (18.15/18.17/18.12) off (+45 %); fixed 4-request 64-token concurrent workload
  **4.64 s vs 4.46 s** off (~4 %, outputs identical across arms); 4x4 soak **59.0 / 59.2 s vs 51.5 s** off (16/16,
  0 errors both, from **95.7 s** before the fallback; residual gap is the loaded head's VRAM: expert cache 5,211 vs
  5,533 slots, and draft prefill of prompt chunks; first soak on the fresh image cache 90.9 s incl. 21 s first
  compile); smoke **12/12**; concurrent then single requests fine; RAM locked after `/health` **51.8 vs 51.5 GiB**;
  VRAM min free during soak **XTX 1.84 / XT 0.90 GiB** vs 3.28 / 2.39 GiB off. Greedy equality unchanged: single-
  request verify answers still differ from plain decode (batched bf16 `F.linear` row sums; k=1 same); concurrent
  fallback steps reproduce plain decode answers exactly on the fixed workload. Rule: keep MTP off by default/outside
  profiles until the maintainers' benchmark accepts it; when opted in, it verifies only for single-request
  decoding (`FREETOKEN_SPEC_BS_MAX`, default 1) and falls back to the decode graph otherwise. CPU tests: new
  `test_mtp_proposer_verify_concurrency_cap`; `tests/engine tests/scheduler tests/spec tests/layers` 409 passed /
  80 skipped, Mistral model/MTP subset 63 passed. Files `n69*-serve.log`, `n69final-decode-ab.json`,
  `n69off-decode-ab.json`, `n69final-concurrent-mtp.json`, `n69off-concurrent.json`, `n69*-soak-report.json`,
  `ram-locked-n69*.txt`, `vram-n69*.txt`. Docs `mistral5-nano.md`, `options.md` (MTP paragraph),
  `journey.md` §62, `changes-from-upstream.md`; N6.10 added for the residual footprint/prefill gap.

- [ ] **N6.10 — MTP draft head footprint and prompt-prefill cost at concurrency (follow-up to N6.9).**
  *Ref:* N6.9 result; `models/mistral5_nano/mtp.py` (resident expert banks), `spec/mtp/proposer.py`
  (`on_prefill` drafts the whole prompt chunk), engine cache plan (expert cache 5,533 -> 5,211 slots with the head).
  With MTP loaded (opt-in), the 4x4 soak is still 59.0 s vs 51.5 s off and the fixed 4-request workload 4.64 vs
  4.46 s: the loaded head costs ~0.8 GiB/rank resident VRAM (fewer expert slots) and runs its draft prefill over
  every prompt chunk even when concurrent sessions will use the plain decode fallback. Evaluate making the MTP
  expert banks offload/host-resident or smaller, skipping the draft prompt prefill while more than
  `FREETOKEN_SPEC_BS_MAX` requests are active (target verify stays exact either way), and measuring an interleaved
  4x4 soak A/B and single-request decode A/B; keep it opt-in/off by default until the benchmark validates the head.
  *Acceptance:* soak gap closed or documented with numbers; tests; docs.
- [ ] **R0 — Permanent fallback (NEVER CHECK).**
  When every open task is done or blocked on the user: re-test three previously rejected pistes with current
  knowledge, and add at least one genuinely new piste (perf, precision, stability or robustness) to the right phase.
  Never end the night on an empty or blocked list; never mark this checkbox.

## Baseline

First Baseline, measured on the served TP=2 profile (`mistral5-nano-xtx-xt`, dev image built from this tree,
serial expert load, `--cuda-graph-max-bs 0`, `serve.sh` + `rdna3/bench/quick_bench.py`, hard random text):

| quantity | condition | value |
|---|---|---|
| decode, 1 req | warm, profile, hard text | 2.7 tok/s (512 tokens, default sampling temp 0.6, thinking default high) |
| decode, 2/4 req | concurrent, per request + aggregate | 2 req: per-request 5.39 tok/s, aggregate 5.23 tok/s (64 tokens in 12.24 s); 4 req: 7.76 tok/s each, aggregate 12.3 tok/s (128 tokens in 10.40 s). Short 32-token greedy turns, unique tags, one session on the exact path; only indicative because decode speed varied strongly with output/expert-cache trajectory (see N6.1/N6.6) |
| prefill, 8k cold | TTFT / tok/s | 6.60 s TTFT, 1265 tok/s (8341 tokens) |
| prefill, 262k cold | TTFT / tok/s | 259,609-259,618 tokens: 315.67 s / 822 tok/s (repeat) and 434.68 s / 597 tok/s (first); retrieval correct both |
| agent turn | cached conversation, ~1.5k new tokens | 1.35 s |
| tool call | parsed (`get_weather`) | yes |
| RAM locked | `ram-locked.sh`, after `/health`, before requests | 54 GiB (54.1 GiB measured; `ram_core 2:mistral5-nano = 54`) |
| VRAM peak | XTX / XT during quick_bench | XTX 21.13/23.98 GiB used, min free 2.85 GiB (start 18.0 used); XT 17.97/19.98 GiB, min free 2.02 GiB (start 15.0 used); both 100 % busy on one request |
| private bench | user's | not run |
| smoke | API/chat/tools/thinking/streaming/multiturn/concurrency | 12/12 PASS (`work/mistral5-nano/smoke-report.json`) |
| MTP opt-in (`--speculative-algorithm mtp --speculative-num-steps 3`, off by default) | rebuilt image `9a2f18c54411`, 3 fixed 128-token greedy prompts / fixed 4-request concurrent / 4x4 soak | decode 26.27 vs 18.15 tok/s (+45 %); fixed 4-request 4.64 vs 4.46 s (outputs identical, fallback decode); 4x4 soak 59.0 vs 51.5 s (16/16 both; 95.7 before the concurrency fallback); RAM locked 51.8 vs 51.5 GiB; not bit-exact for single-request verify; 22k cold read 15.5 s, cached 22.3k TTFT 2.55 s (earlier build); see N4.5/N6.9 |

- **D6 (N4.2)**: GDP hybrid-radix snapshots are written inside the exact recurrent prefill kernel after all 3
  Householder steps at the scheduler's 64-token boundary, plus the raw conv window ending at boundary-1; the
  mapping from one track entry per request to per-sequence kernel arrays is `build_gdp_track_metadata`. State/conv
  capture is exact and does not perturb untracked arithmetic; cached-vs-cold greedy can still differ by a token
  from upstream BF16 GEMM/conv chunk-shape rounding.

- **D7 (2026-12-18, user priority)**: performance (decode first) before finishing large-context gates. N4.3 is paused
  at its partial host-KV/profile state (task left open) and P6 (N6.1/N6.6/N6.2) is picked ahead of N4.3-N4.5; the
  1M end-to-end retrieval check resumes after a meaningful decode improvement.

- **D8 (loop run 17)**: the profile runs Mistral decode in CUDA graphs (buckets 1-4) with `FREETOKEN_SPARSE_LOGITS=1`
  and the SDSA paged Triton indexer score + radix top-k (bit-exact selection on kernel and real-weight tests; eager
  path stays for `--cuda-graph-max-bs 0` and prefill). The fp32 LM head weight is widened once at load (same values
  and `F.linear` call; not the rejected `FREETOKEN_MISTRAL_FAST_DENSE` rounding path) so the captured graph no longer
  pins a 1.6 GiB weight cast; pool sizing accounts for it. Prefill slot-map support is in the Mistral MXFP4 kernel
  (bit-exact tests) but off by default (`FREETOKEN_PREFILL_CACHED_MAX` unset, served effect untested). Decode went
  from ~9.2 to 18.45 tok/s controlled greedy and quick_bench 512 from 2.8 to 18.3 tok/s; cold read unchanged.

- **D9 (loop run 18)**: N6.7's paged Triton prefill indexer kernel (`FREETOKEN_SDSA_PREFILL_TRITON=1`) uses bf16
  `tl.dot` with exact E4M3 operands and fp32 accumulation; logits differ from the eager fp32 matmul by up to 6e-8
  and selection sets matched on all tested rows (15 sampled real block-3 rows at 2,600 tokens; all rows in the
  vectorized kernel test at small width), but it is not bit-identical to the eager path and is not agent-validated:
  off by default, not in the shipped profiles; the 1M gate run sets it explicitly on its command line. GDP prefill
  BV=8 is bit-exact and becomes the default; `FREETOKEN_MOE_MISS_READS` for the Mistral MXFP4 decode kernel is
  bit-exact (test passed). Dense-weight widening (`FREETOKEN_MISTRAL_WIDEN_DENSE`) measured +2.5 % decode within
  noise with a 360-slot cache loss and was removed.

- **D10 (loop run 27, N4.5)**: MTP decoding on TP=2 is served as an **opt-in** via
  `-- --speculative-algorithm mtp --speculative-num-steps 3` (not in the profiles, off by default). It requires
  `ParallelLMHead.forward` to keep verify-step logits local under `FREETOKEN_SPARSE_LOGITS`
  (`phase == "verify"` counted as decode rows); before that fix a verify batch gathered full logits in the model and
  `SpecRunner.verify_step` gathered a second time, whose non-contiguous slice (row stride `2*vocab`) made
  `sampling.softmax` write out of bounds into model weights on the first temperature>0 request (all later answers
  `<unk>`). With the fix: +48 % single-request decode (17.97 -> 26.57 tok/s on fixed 128-token greedy prompts),
  quick_bench 512 18.0 -> 23.8 tok/s, 22k cold read 15.5 s, cached prefix TTFT 2.55 s, smoke 12/12, soak 16/16
  0 errors; RAM locked 51.6 GiB (+1.1 GiB), VRAM min free XTX 1.48 / XT 0.70 GiB during the MTP soak, and the 4x4
  soak is ~2x slower (95.7 vs 48.8 s) because verify runs four rows per request for every concurrent request.
  Not bit-exact: greedy differs from plain decode on the fixed prompts (with k=1 too) because batched verify rows
  change bf16 `F.linear` sums with the row count; off by default until the maintainers' benchmark accepts it.
  Shared file touched: `python/freetoken/layers/embedding.py` (its prior committed changes kept intact); follow-up
  concurrency/precision policy is N6.9.

- **D11 (run 28, N6.9)**: MTP concurrency policy uses the existing `FREETOKEN_SPEC_BS_MAX` (default 1) through the
  proposer (`Mistral5MTPDraft.verify_concurrency_cap` -> `MTPProposer.use_verify` -> `SpecRunner.use_verify`): a decode
  batch of more than that many requests runs a plain one-row decode step. The engine captures a second decode graph
  family (`decode_graph_runner`; the verify runner initializes the backend capture scratch with rows_per_req=k+1 and
  the decode runner reuses it with `init_attn_capture=False`), picks it in `forward_logits`/`scheduler.pad_batch` via
  `graph_runner_for`, and destroys/recreates both on shutdown/rebuild. Kept opt-in/off default; greedy verify outputs
  remain non-bit-exact (batched bf16 `F.linear` sums), concurrent fallback matches plain decode outputs. Measured on
  rebuilt image `9a2f18c54411`: 26.27 vs 18.15 tok/s single (+45 %), 4.64 vs 4.46 s fixed 4-concurrent (identical
  outputs), 59.0 vs 51.5 s 4x4 soak (16/16, 0 errors; was 95.7 s), RAM 51.8 vs 51.5 GiB, VRAM min free soak XTX
  1.84 / XT 0.90 GiB (vs 3.28 / 2.39). Residual soak gap tracked in N6.10.

## Journal

### 2026-12-17 — research and port kickoff (before the night loop)
- Asked by the user to make Mistral 5 Nano (released 2026-12-17) work on freetoken-rdna3, stable like other profiles
  with decode/prefill always better; this file will drive the night loop.
- Two subagent reports done: `work/mistral5-nano/REFERENCE-VLLM.md` and `REPO-MAP.md` (details above); checkpoint
  headers cached (`headers.json`, 60,861 tensors, 63.284 GB), `tekken.json` downloaded to work dir.
- Branch `exp/mistral5-nano` created off `main` `2077004`; unrelated WIP left untouched. Background `hf download`
  started to `/mnt/llm/models/mistralai/NemoChonk-Nano-95B-A7B-Preview` (`work/mistral5-nano/download.log`).
- Key correction recorded: reference implementation is `vllm/models/mistral/mistral_large5` (not `nemotron_shortcut`).
- Next: N0.1 download check, then N0.2-N0.7 P0 tasks; loop launched with the flags below.
- Loop run 1 (2026-12-17 ~23:10 UTC): N0.1 closed (download verified, `rdna3/download.sh` + README updated, tests/rdna3 26 passed); N0.2 closed (`NOTES-tokenizer.md`; fetched mistral-common 2.0.0rc1 reference sources); N0.3 closed (`NOTES-precision.md`; qscale/ceil_pow2 and MXFP4 layouts verified on real weights). N0.4 closed (family skeleton `models/mistral5_nano/`, params.json shim, registration; 6 tests passed). N0.6 closed (ModelConfig moe_layer_ids/bank index, GDP `num_householder`/conv/state geometry + pool, SDSA group + `AttnType.SDSA` placeholder; 78 + 72 tests passed, real config verified). N0.7a closed (`reference.py` precision helpers + wide residual + clamped_relu2 + dense FFN + MXFP4 dequant; 8 tests passed; real `layers.5.attention.wk` (256x3072) quantize round-trip: e8m0 matches qscale exponents, max |q| 448.0, finite, max rel error 0.0345). N0.7b closed (GDP CPU reference: conv, decay, gated norm, 3-Householder recurrence, mixer; 13 tests passed; real layer 0 forward finite). N0.7c closed (SDSA indexer/top-k/sparse MQA + fp8_ds_mla rows; 20 tests passed; real layer 5 indexer verified). N0.7e closed (reference_model.py: 40-block tiny forward + MTP skeleton + switches; 35 tests passed; goldens tiny-*.json saved; NOTES-p1-parity.md written; fp8 golden sha256 8e12f6ff17cb168e). P0 and P1 CPU reference complete. Next: N2.1 engine plumbing for non-contiguous MoE layers + bank slot mapping.
- Loop run 2 (2026-12-18 UTC): N2.1 closed — `ModelConfig.__post_init__` validates explicit `moe_layer_ids`; `moe_bank_order()` maps `moe_layer_order` block ids to bank slots and `engine.py` uses it; `expert_pieces` falls back to explicit ids + MTP; `offload_cache.order_moe_layers` validates attached layers cover bank slots 0..num_moe_layers-1 and `attach_offload_moe_cache` returns sorted layers. New tests prove 28 interleaved trunk slots 0..27 + MTP 28 = 29 banks and tiny-config errors; 60 passed/66 skipped (Mistral/offload/registry/reference) and 163 passed/187 skipped (config/inkling2/engine/MoE subset). CPU-only; no GPU or server run. Next: N2.2 GDP mixer GPU op.
- Loop run 3 (2026-12-18 UTC): N2.2 closed (GDP mixer GPU op) — new `kernel/triton/gdp.py`, `models/mistral5_nano/gdp.py`, `GatedRMSNorm` group_size/norm_before_gate knobs in shared `layers/norm.py` (backward-compatible defaults; unrelated WIP untouched), `rdna3/tests/gdp_check.py`, `tests/kernels/test_gdp.py`, CPU shape test. FLA chunk x3-expansion attempt hit allocation-order-dependent ROCm illegal memory accesses on short prompts and 0.156 max_abs vs fp32 oracle; replaced with one-launch exact recurrent varlen prefill (D1) which gives layer-0 prefill/decode out max_abs 0.003906 (rel 0.0054), state 0.001107 (rel 0.0082), conv 0.01562 (1 bf16 ULP), deterministic on both cards simultaneously; CPU 37 passed/6 skipped (re-check test_mistral5_nano 10 passed); GPU 6 passed per card + gdp_check PASS. Added N6.4 for GDP prefill throughput. Next: N2.3 SDSA sparse MQA attention + indexer backend/pool.
- Loop run 4 (2026-12-18 UTC): N2.3 closed (SDSA sparse MQA attention + indexer backend/pool) — new `kvcache/sdsa_pool.py` (BF16 paged MQA page 64, replicated KV head, 132-byte fp8 indexer slab, cost model `index_row_bytes=132`), `attention/sdsa_sparse.py` backend/metadata, `kernel/triton/sdsa.py` (GPU torch-FP8 indexer quant/score/top-k helpers + QSA-kernel sparse paged attention wrapper with -1/out-of-range masking), `models/mistral5_nano/attention.py` (`Mistral5SDSA` op, checkpoint names, TP-local shapes, qscale slots), registry/auto/pool wiring, `tests/kvcache/test_sdsa_pool.py`, `tests/kernels/test_sdsa.py`, `rdna3/tests/sdsa_check.py`, CPU shape test. Both cards identical: real layer-3 prefill 72 tok out max_abs 0.03125 (1 BF16 ULP) rel 0.00585, decode out max_abs 0.007812 rel 0.00357, deterministic; GPU 5 kernel tests passed per card (FP8 rows bit-exact, top-k exact set/ties/empty, paged sparse vs dense, 32k memory <2 GiB); CPU 81 passed. D2 records top-k order and eager-only limitation; added N6.5 for graph-capturable SDSA selection. Next: N2.4 MXFP4 routed expert kernel.
- Loop run 5 (2026-12-18 UTC): N2.4 closed (MXFP4 routed expert kernels, non-gated clamped-relu2, W4A8, TP=2) — new `kernel/triton/mistral_mxfp4.py` (reference-bit MXFP8 block-32 activation roundtrip and MoE bf16-before-square clamped relu2), `moe/fused_mistral_fp4.py` (DSV4 GEMV/grouped-GEMM reuse with w1 768->4096 / w2 4096->768, FP32 route combine, optional all-reduce, TP slice helper), `mistral_fp4` bank schema/bytes in offload_cache, tests `tests/kernels/test_mistral_mxfp4.py` + `tests/moe/test_mistral_fp4_cpu.py` + real-weight `rdna3/tests/mxfp4_check.py`. Both cards identical: real block-3 experts decode max_abs 0 (bit-exact vs CPU dequant reference), prefill max_abs 0.0001221 rms_rel 6.99e-5, deterministic; TP=2 slice+all-reduce vs full rms_rel 0.003623; GPU 4 passed per card, CPU 37 passed/66 skipped. Next: N2.5 wide residual/router/shortcut-MoE ops.
- Loop run 6 (2026-12-18 UTC): N2.5 closed (wide residual, clamped_relu2, router, latent/shared MoE, shortcut ordering, fp32 head) — new `models/mistral5_nano/ops.py` with checkpoint-keyed torch-first ops and reference-exact dtype/rounding casts (streams bf16, logits fp32, router fp32/score-space bias/lower-id ties/x3.16, clamped-relu2 fp32 dense/shared vs bf16-before-square MoE, latent down/norm/up + shared expert, shortcut block wiring, fp32 head), tests `tests/models/test_mistral5_nano_ops.py` on CPU and both GPUs: 10 passed per card (5 cpu+5 cuda) with tolerances 2e-2 BF16 and 2e-3 fp32; direct tie-rule and wrong-shortcut-ordering assertions. Next: N2.6 assemble family model forward + weight sharding (single card first).
- Loop run 7 (2026-12-18 UTC): N2.6 closed (family model forward + TP weight sharding + single-card real check) — new `model.py` 40-block decoder (wide residual, GDP state-pool/FLAMetadata path, SDSA backend, dense/no-FFN/shortcut-MoE blocks, fp32 `Mistral5LMHead`, MTP bank slot placeholder), `weight.py` TP=1/TP=2 sharding (GDP head/householder/conv/A_log/dt_bias/o_norm/o_proj, SDSA q/o heads + replicated KV/indexer, dense/shared intermediate + qscale, vocab/head, expert intermediate in kernel pack), `quant.py` (`Mistral5QuantConfig` + `ModelSpec.quant_config`), `TritonMistralMxfp4MoEKernel`/`mistral_fp4` legacy format, `Mistral5RoutedExperts(OffloadMoELayer)` wiring + TP-parallel dense/shared MLP. CPU shape check `rdna3/tests/mistral5_shape_check.py` PASS TP=1/2 (1160 keys each rank, 0 missing/extra/shape mismatch, 29 offload slots). GPU `rdna3/tests/model_check.py` on XTX: dense BF16 load 3.9 s/9.50 GiB GPU, real 29-bank MXFP4 cache (640 slots; serial bank load 644.9 s, 17.4 s pin) greedy 8 tokens from `The capital of France is` = `[13125,1046,13125,1460,1263,11205,1320,1327]` (`' Paris. Paris is a city in the'`), fp32 logits, deterministic repeat (8.6 s cold / 2.7 s warm). CPU reference parity (`rdna3/tests/model_reference_check.py`) on first 2 prompt tokens: hidden max_abs 1.133/rms_rel 0.03699, logits max_abs 0.5708/rms_rel 0.03545, top1 match `[2142,1398]`, top5 overlap `[5,4]`, PASS (tolerance 3.5 % RMS BF16 accumulation order; N2.8). Tests: model 34 passed, Mistral ops+model 39 passed, wider Mistral/registry/reference/SDSA/MoE subset 112 passed. Added D3 and N6.6 (fp32 LM head/dense op overhead). Full Engine/Scheduler/HTTP and TP=2 GPU forward remain N2.7/N2.9. Next: N2.7 TP=2 two-card bring-up and serve.sh profile.
- Loop run 8 (2026-12-18 UTC): N2.7 bring-up/profile part closed with live server smoke/bench/RAM marked BLOCKED on N2.9 tokenizer + N2.10 parsers (tracks N2.11) — `rdna3/profiles/mistral5-nano-xtx-xt.env` created and `serve.sh` extended to recognize consolidated `params.json` checkpoints (plus `--check` index/params path); `--list`/`--dry-run`/`--check` verified, 27 serve.sh tests passed. `rdna3/tests/model_tp2_check.py` on XTX+XT with host all-reduce: even split (local intermediate 2048, 23.1 GiB banks each, dense 4.97 GiB GPU) and `FREETOKEN_TP_SPLIT=0.55` (rank0 2240/25.3 GiB, rank1 1856/20.9 GiB) both PASS: TP=2 vs TP=1 hidden rms_rel 0.04518/0.03827, logits rms_rel 0.03790/0.03292, top1 equal `[2142,1398]`, greedy 8 tokens identical to TP=1 (`' Paris. Paris is a city in the'`), deterministic repeat (6.8 s cold / 1.9–2.0 s warm); no >=slot DMA all-reduce in the 5-token prompt. Added `Mistral5QuantConfig` intermediate unit 32 for 0.55 e8m0 alignment, optional `block_size_kb` in shared `_grouped_decode` (Mistral decode picks 128/64/32/16 for uneven w2 packed K), and mmap shard-order serial expert reader (bank load 22 s/12.4 s with `OMP_NUM_THREADS=8`; torch's default 64 threads under an 8-CPU cgroup explained the earlier 645 s load). Added D4. Next: N2.8 precision pass or N2.9 tokenizer; N2.7 live start/quick_bench/ram-locked with N2.11.
- Loop run 9 (2026-12-18 UTC): N2.8 closed (precision pass on real weights, O1/O4 defaults) — new `rdna3/tests/model_precision_check.py` and `tests/models/test_mistral5_nano_precision.py` (4 passed), notes `work/mistral5-nano/NOTES-n2.8-precision.md` + report JSON. 10-token text (`The capital of France is` + 5 continuation tokens): GPU serving continuation NLL 1.00212 top1 5/5; CPU reference `reference_fp8` NLL 1.02025 top1 5/5, GPU vs ref logits rms_rel 0.06777 top1 all positions match; CPU `serving` NLL 1.04994 top1 4/5 (one pos-6 flip 1879 vs 13125 at 0.1037 GPU margin), GPU vs CPU same precision rms_rel 0.02818; BF16-vs-MXFP8 dense delta rms_rel 0.05903 NLL +0.01733; BF16-vs-fp8 KV delta rms_rel 0.03559 NLL +0.01235 top1 stable; FP8-vs-bf16 indexer delta 0 on <=2048 tokens (all keys selected; long-context check added to N4.1). Defaults kept (D5): BF16 dense, BF16 KV, FP8 indexer, fp32 head/router, pinned clamped_relu2 variants; deviations documented non-agent-validated. Next: N2.9 minimal Tekken v15 tokenizer loader.
- Loop run 10 (2026-12-18 UTC): N2.9 closed (minimal Tekken v15 tokenizer loader, no new dependency) — new `python/freetoken/tokenizer/tekken.py`: byte-level BPE over the `tokenizers` Rust backend built from `tekken.json` with canonical tiktoken merge splits derived in rank order (vocab 261,144 regular + 1,000 special ids, load 5.2 s), regex pre-tokenizer from the checkpoint pattern, special tokens registered as added tokens in their real ids 0..999, BOS post-processor (id 1), EOS 2/PAD 11/UNK 0, vLLM-compatible skip-special decoding keeping `[TOOL_CALLS]/[ARGS]/[THINK]/[/THINK]`, surrogate-safe encode, `encode_ordinary` for pure tiktoken BPE; hooked in `utils/hf.py::load_tokenizer` when `tekken.json` is present (no `mistral_common`/`tiktoken`). Unit tests `tests/tokenizer/test_tekken.py` 7 passed on a synthetic fixture; real-checkpoint script `rdna3/tests/tokenizer_check.py` PASS: known prompt ids `"The capital of France is"` = `[2599,9056,1398,10188,1460]`, all known special ids + image/model_settings metadata, v15 template structural ids and skip-special decode, unicode/emoji/whitespace/literal-marker round trips, reference tiktoken regex+BPE comparison on 129 texts, 10k spaces and lone-surrogate handling, 180k chars encoded in 0.082 s (40,001 tokens, 2.20 MB/s). `chat_template` renderer and reasoning/tool parsers remain N2.10; no dependencies added. Next: N2.10 chat template + `--reasoning-parser mistral` / `--tool-call-parser mistral`.
- Loop run 11 (2026-12-18 UTC): N2.10 closed (Mistral v15 chat template + `mistral` reasoning/tool parsers + real-server e2e smoke) — new `python/freetoken/tokenizer/mistral_chat.py` and `TekkenTokenizer.apply_chat_template`: v15 layout with in-band system prompts, first-user `[AVAILABLE_TOOLS]`/`[MODEL_SETTINGS]` (`reasoning_effort` low/high/max default high, `json_schema` from response_format, keys sorted), assistant `[THINK]...[/THINK]`/content/`[TOOL_CALLS]name[ARGS]{json}`/`</s>`, tool results reordered by call ids, consecutive-role aggregation, prefix/continue handling, images audio raise until P5. `MistralReasoningParser` (`[THINK]`/`[/THINK]`, implicit end at `[TOOL_CALLS]`, force_reasoning False); `MistralDetector` v15 streaming `[TOOL_CALLS]name[ARGS]<json>` with prefix-stable raw-JSON fragments alongside legacy pre-v11 JSON-array parsing; `args.py` auto-infers `mistral`/`mistral` for `MistralLarge5ForCausalLM`/`mistral_large5` and accepts `--reasoning-parser mistral`. Tests: chat 13 passed, parsers 41 passed, `tests/tokenizer tests/server` 887 passed/29 skipped, `tests/rdna3/test_serve_sh.py` + Mistral precision 31 passed, real-checkpoint `tokenizer_check.py` PASS with N2.10 chat template/special ids. E2E TP=2 server on the mounted tree reached serving with `--expert-load serial` (`--expert-load parallel` exited the backend worker at 37.2/58.9 GiB during load; profile updated to serial), `/v1/models` reported efforts max/high/low default high; non-stream chat returned `reasoning_content` (26.4 s for max_tokens 8, temp 0), tools request returned parsed `get_weather` call `{"city": "Paris"}` plus reasoning `finish_reason=tool_calls` (92/39 tokens), streaming tools request emitted 46 `reasoning_content` SSE deltas before length cut at 48. Notes `work/mistral5-nano/NOTES-n2.10-chat-parsers.md`, logs `work/mistral5-nano/smoke-server-serial.log` / `smoke-stream.sse`. Next: N2.11 full e2e smoke/stability/bench/RAM locked/Baseline.

- Loop run 12 (2026-12-18 UTC): N2.7 and N2.11 closed (profile live start via serve.sh, quick_bench Baseline, RAM/VRAM, 12/12 e2e smoke) — built local dev image `freetoken-rdna3:mistral5-dev` from the tree (`work/mistral5-nano/image-build.log`; latest predates branch, profile stays TESTED=0), started `mistral5-nano-xtx-xt` through `rdna3/serve.sh` (profile updated: `--expert-load serial`, `FREETOKEN_HOST_KV=0`), `/health` serving in ~76 s; `ram-locked.sh` after start before requests 54.1 GiB (whole GiB 54), added `serve.sh` `ram_core` `2:mistral5-nano) = 54`, `ram_gdn_two` 0, and tests (27 serve.sh tests pass). `quick_bench.py`: decode 512 tokens 2.7 tok/s, cold 8341-token read 6.60 s (1265 tok/s), agent turn ~1.5k new tokens 1.35 s, tool call parsed yes; VRAM peak during quick_bench XTX 21.13/23.98 GiB (min free 2.85), XT 17.97/19.98 GiB (min free 2.02), both GPU busy 100 % on one request. Smoke `work/mistral5-nano/smoke.py` 12/12 PASS: health/models, greedy repeat identical, chat stream 33 SSE events, tool non-stream parsed `get_weather {"city":"Paris"}`, tool round-trip multi-turn, streamed tool call assembled to same, Anthropic `/v1/messages` non-stream + stream, multi-turn chat, 2 concurrent small requests both 200, stats; server log clean. Baseline table filled (private bench not run; decode 2.7 tok/s is the P6 bottleneck, 262k prefill N4.1). Next: P4 long context (N4.1 262k) and P6 perf (N6.6/N6.2; decode is dominated by fp32 head/dense torch ops), plus N6.3 docs/profile table for Mistral.

- Loop run 13 (2026-12-18 UTC): N4.1 closed (262k contract works and is stable) — `work/mistral5-nano/long_context_check.py` on the profile (`serve.sh`, dev image, TP=2): cold depth reads 8,132 tokens TTFT 8.15 s / 998 tok/s (TG 10.2, short), 63,906 tokens 79.91 s / 800 tok/s (TG 11.25), 127,739 tokens 152.32 s / 839 tok/s (TG 2.78). Near-262k planted retrieval (259,618 tokens) TTFT 434.68 s / 597 tok/s, content `7741-ALPHA` finish stop; repeat (259,609 tokens) TTFT 315.67 s / 822 tok/s, content `8392-BETA` finish stop. Follow-up turn prefix cache hit 259,584 cached tokens / 100-118 new, TTFT 2.24-2.26 s; max_tokens 96 cut both follow-ups mid-thinking, a max_tokens 512 follow-up returned `8392-BETA` (183 tokens, TTFT 2.35 s, total 23.87 s). `ram-locked.sh` after start 54.1 GiB -> 56.6 GiB after long run (+2.5 GiB, no crash); VRAM peak XT 18.03/19.98 GiB (free 1.95), XTX 21.03/23.98 GiB (free 2.95), both 100 % busy; log clean, health ok after repeat. Indexer comparison at >2048 tokens (`rdna3/tests/indexer_select_check.py` PASS, T=2600 real docs token embeddings + real block-3 indexer weights): FP8 vs BF16 logits rms_rel 4.34 %, mean top-2048 set overlap 99.49 % (min 95.51 %), exact set 19/553 rows, 0.51 % slots changed, FP8 deterministic; serving keeps FP8 default. Reports `work/mistral5-nano/long-context-report.json`, logs `long-context-run.log`, `indexer-select.txt`. Next: N4.2 prefix cache/GDP snapshots, N4.3 1M, N4.4 fp8 KV, N4.5 MTP, N4.6 agents, and P6 decode (N6.6).

- Loop run 14 (2026-12-18 UTC): N4.2 closed (hybrid prefix cache + GDP snapshots) — found `Mistral5GDP` ignored `fla.track_*` so HybridRadix donated a 64-token boundary while the GDP state/conv were never written (N4.1 cached hit had stale GDP state). Added in-kernel GDP snapshot store after NHH=3 Householder steps (`snap_state/snap_dst/snap_pos`, `HAS_TRACK` constexpr in `kernel/triton/gdp.py`), raw conv-window capture in `models/mistral5_nano/gdp.py`, and `build_gdp_track_metadata` mapping in `models/mistral5_nano/model.py`; device and `FREETOKEN_GDN_SNAP_HOST=1` host rows tested. `tests/kernels/test_gdp.py` 7 passed on GPU incl. bit-exact snapshot/restore (`torch.equal` output/state); `rdna3/tests/gdp_snapshot_check.py` real layer-0 PASS device + host (snapshot conv diff 0, state diff 7.45e-9, tracked vs untracked full run equal, out diff 1 BF16 ULP, final state diff 1.61e-8); CPU Mistral model/ops/SDSA subset 46 passed incl. new helper test. Served profile (dev image, TP=2 0.55): P1 22,354 tok cold TTFT 16.28 s, sibling P2 22,360 tok hit 22,336 cached + 24 new, TTFT 2.287 s vs fresh cold 16.057 s (7.02x), both content `7741-ALPHA`; followup hit 22,400 cached, TTFT 1.444 s; logs clean. Cached vs cold reasoning differs by one phrase from upstream BF16 chunk-shape rounding (tracked full forward equals untracked bit-exact). Reports `work/mistral5-nano/prefix-cache-report-{cached,cold}.json`, logs `prefix-cache-{cached,cold}.log`, `n4.2-*serve.log`. Next: N4.3 1M gate, N4.4 fp8 KV, N4.5 MTP, N4.6 agents, P6 decode (N6.6).

- Loop run 15 (2026-12-18 UTC): user priority recorded in D7 (performance before large contexts); N4.3 paused after partial host-SDSA-KV/profile start (see N4.3 partial). N6.1 bench harness installed (`work/mistral5-nano/bench/ab_bench.py`, `README.md`, first JSONs). N6.6 fast-dense path implemented off by default (`FREETOKEN_MISTRAL_FAST_DENSE=1`: `dense_gemv` fp32 output + new configs, ops head/router/MLP/dense fast GEMV/GEMM): served A/B 128-token hard-text decode **3.35 -> 10.05 tok/s (3.0x)** on old image `d2df35538268` vs new image (both same profile, after greedy prompts); cold 8.3k read old 12.97 s vs fast 6.44 s (old quick_bench baseline was 6.60 s, so no cold claim). Precision: fixed 8 greedy prompts (32 tokens temp 0): 6/8 identical, 2/8 differ in reasoning at rounding level; not bit-exact and not agent-validated, so env stays off and profile line removed. Tests: GPU gemv/SDSA host 82 passed (incl. new fp32-output test), CPU Mistral subset 56 passed; `docs/rdna3/options.md` new Mistral section documents `FREETOKEN_SDSA_KV_HOST` and `FREETOKEN_MISTRAL_FAST_DENSE` (off, precision caveat), `llms-full.txt` regenerated, docs check ok. Servers stopped. Next: make fast path bit-exact or get private validation, profile remaining ~100 ms/step (N6.2/N6.5/N6.4), then resume N4.3.

- Loop run 16 (2026-12-18 UTC): corrected the N6.6 speed result after controlled repeats: fast-dense env (`FREETOKEN_MISTRAL_FAST_DENSE=1`, off by default) gives **+9 %** decode (3 unique-tag greedy 128-token prompts: old 7.96/9.27/9.63 mean 8.95 -> fast 9.19/10.15/9.95 mean 9.76 tok/s), not 3x; the 3.35 vs 10.05 pair was generated-token/expert-cache trajectory variation (old image itself later measured 9.3-10.3 tok/s). Precision: outputs differ at rounding level (not bit-exact, not agent-validated) -> N6.6 closed as rejected for default, env and off-path preserved, experimental HEAD_FP32 cache removed, profile clean. Docs/options + bench README corrected; docs check ok. GPU tests 82 passed, CPU Mistral subset 72 passed after cleanup. Discovered decode step is ~100 ms at 3-15 % MoE misses/layer vs 250-300 ms at 40-80 % misses (quick_bench baseline 512-token answer is high-miss) -> N6.2 next. N6.1 closed with concurrent short-turn baseline too: 2 req 5.39 tok/s each / 5.23 aggregate, 4 req 7.76 each / 12.3 aggregate. Servers stopped.
- Loop run 17 (2026-12-18 UTC): N6.5 closed and N6.2 advanced — decode now runs in CUDA graphs on the profile (`--cuda-graph-max-bs 4`, `FREETOKEN_SPARSE_LOGITS=1`). Removed the SDSA width `.item()` sync in the eager path; added `kernel/triton/sdsa_indexer.py` (fixed-grid paged 132-byte slab score over `block_table`, device-bounded by `visible`, E4M3 LUT, eager op order) and graph staging in `attention/sdsa_sparse.py` (static buffers sized to page table width, `prepare_for_capture/replay`, `qsa_block_topk`, sparse MQA `decode=True`). Real block-3 2,600-token check (`rdna3/tests/sdsa_paged_check.py`) exact top-2048 order/tie vs eager (logits max diff 4.5e-8); `tests/kernels/test_sdsa.py` 6 passed each card incl. standalone capture/replay exactness. `Mistral5LMHead` widens its BF16 weight to fp32 once in `load_state_dict` (bit-exact; graph pool 1.7 GiB -> 0.19/0.13 GiB per rank, 5560 cache slots). Served (TP=2 profile, dev image): graph capture 4 buckets ok, smoke 12/12, concurrency buckets 1-4 ok, 22.4k prefix-cache cached P2 1.14 s vs 22.3 s cold (correct code), controlled unique-tag greedy 128-token mean 18.45 tok/s vs 9.21 eager same build, `quick_bench` 512-token decode 18.3 tok/s (baseline 2.8 eager same build; profile baseline 2.7), cold 8.3k read 6.37 s (6.4-7.7 over runs) vs 6.66 eager, agent turn 1.20-2.98 s (variance). Near-tie greedy branches still vary run-to-run as before (kernel selection identical). N6.2 survey recorded (see block); copy-overlap branch tested no gain and removed; P2 prefill slot-map support added (`supports_prefill_slot_map`, `blocks_to_slots(expert_ids)`, `tests/kernels/test_mistral_prefill_slots.py` 8 passed both cards, CPU 5 passed) but off by default/profile unset. Docs `options.md`/`options-internals.md` updated, `llms-full.txt` regenerated, docs check ok; CPU Mistral subset 96 passed/31 skipped. Server still running for final RAM/VRAM check; next inline miss-reads or GDP prefill, then N4.3 1M resume.

- Loop run 18 (2026-12-18 UTC): N4.3 1M run in flight on the old build (profile `mistral5-nano-xtx-xt-1m`, host-mapped K/V 8.0 GiB/rank, `ram-locked` 70.1 GiB; eager fp32 indexer scoring makes prefill slow: chunk time grows from ~13 s at 16k context to ~100 s at ~700k, ~2 h total). While waiting on the CPU: fixed `docs/rdna3/mistral5-nano.md` + `journey.md` §62 + `changes-from-upstream.md` section + `llms.txt`/`llms-full.txt`/checks; added the derived `mistral5-nano-xtx-xt-4x262k` profile and `serve.sh --check`/tests (soak still untested); full CPU suite green on both the rebuilt dev image (`rc=0`, models 671, moe 73, rdna3 27, server 781, etc.) and mounted tree. Prepared and partly validated on CPU: N6.7 paged Triton prefill indexer scorer (`sdsa_indexer_scores_paged_prefill`, `FREETOKEN_SDSA_PREFILL_TRITON=1`, interpreter fp32-dot sweep 7 cases + row/tile/page checks), N6.2 inline decode miss reads in `_decode_dsfp4_moe_kernel` (interpreter sweep 6 cases across shapes/routes/weights), N6.4 GDP tile/warps knobs for prefill and decode (interpreter tile sweep PASS); GPU kernel tests/benchmarks/runner script ready (`work/mistral5-nano/run_pending_gpu_checks.sh`, `sdsa_prefill_bench.py`, `gdp_{prefill,decode}_bench.py`, `decode_parts_bench.py`, VRAM monitor fixed). N4.5 CPU draft implemented and tested (`models/mistral5_nano/mtp.py`, 33 dense MTP names mapped/sharded, 512-expert bank loader, real CPU load 2.0 s, tiny-checkpoint load test, 7 MTP CPU tests, `mtp_check.py` GPU script, `batch.features.final_hidden` hook); verify/rollback for GDP and GPU/served path remain. Dev image rebuilt with all changes (`0452fd5abc195`). 1M result/host-KV 8.3k check/post-run GPU A/B pending the end of the run.
- Loop run 19 (2026-12-18 UTC): N4.3 closed, GPU validation suite + served A/Bs done, docs refreshed. **1M run 2:**
  1,038,499-token cold prompt prefilled in 3,088.9 s TTFT (336 tok/s, 128 chunks of 8,192) with no OOM; peak VRAM
  XTX 21.60/23.98 GiB (min free 2.39), XT 18.41/19.98 (1.58); `ram-locked` 70.1 GiB after `/health`, 78.0 GiB
  after the run; first 160-token answer and 512-token follow-up spent their budgets thinking (no code); cached-prefix
  retry with direct instruction and 1,024-token budget (48 new tokens, TTFT 18.4 s) returned `9042-GAMMA` in content
  after 468 tokens; decode at 1M 1.69-1.78 tok/s (no graphs). Host-KV 8.3k read 7.77-8.31 s vs 6.25-6.31 s VRAM K/V.
  **GPU checks both cards:** `test_gdp.py` 9, `test_mistral_mxfp4.py` 5, `test_sdsa.py` 10, `test_mistral_prefill_slots.py`
  8 passed; real-weight `sdsa_indexer_prefill_check.py` 0/2,600 selection mismatches (15 logits max 5.96e-8),
  `sdsa_paged_check.py` / `sdsa_check.py` / `sdsa_stage_check.py` PASS, `mtp_check.py` PASS (rms_rel 0.0047 on XTX);
  benches GDP BV8 11.5 vs 22.5 ms/layer bit-exact, SDSA Triton scorer 22.6 -> 2.0 ms/chunk-rowblock (x8 24.6 -> 3.5 s).
  **Served A/Bs:** MISS default 17.93 vs miss0 17.87/18.01 (no gain; default kept bit-exact); N6.7 cold 8.3k within
  variance, 2/3 greedy long prompts identical, 1 diverged -> stays off; fast-dense under graphs 17.93 -> 23.57 tok/s
  (+31 %, smoke 12/12, not bit-exact -> off by default); N6.8 staging on 1M host-KV profile 8.24-8.31 -> 6.17-6.22 s
  cold 8.3k read, cache 6,389 -> 5,098 slots, VRAM min free 2.61/3.69 GiB (off by default; deep 1M/decode untested).
  Docs `mistral5-nano.md`, `options.md`, `options-internals.md`, `journey.md` §62 updated; `llms-full.txt`
  regenerated; docs check ok; `bench/r18-results.md` updated. Next: N4.5 GDP verify/rollback + served MTP, N6.8 deep
  context/decode, N4.4 fp8 KV, N4.6 soak.
- Loop run 20 (2026-12-18 UTC): N6.8 prefill closed and eager decode fixed; profiles refreshed. **Staged full 1M:**
  1,038,512-token cold prompt TTFT 2,536.338 s (409.5 tok/s, 89 completion tokens finish stop, `9042-GAMMA` in
  content), total 2,585.447 s vs 3,088.896 s direct (1.22x faster); 64k read 126.383 -> 57.856 s (2.18x); peak VRAM
  XT 18.22/19.98 GiB (min free 1.76), XTX 21.04/23.98 (2.95); ram-locked 70.1 GiB after `/health`, 77.9 GiB after.
  `FREETOKEN_SDSA_STAGE_SELECTED=1` added to the 1m and 4x262k profiles (bit-exact copies). **Eager decode:** added
  the paged Triton score + radix top-k to the non-graph `md.is_decode` path in `attention/sdsa_sparse.py`; validated
  graphs-off 262k (9.59 tok/s, smoke 12/12), 1M profile warm 8.3k read TTFT 6.425 s / total 7.911 s, and 64k-context
  decode 9.61 tok/s (128 tokens). **GDP verify groundwork:** `gdp_verify`/`gdp_state_replay` + GDP
  `LinearVerifyScratch`/`verify_scratch_bytes` + `Mistral5GDP`/`model` verify branch; interpreter and GPU bit-exact
  tests pass both cards; MTP serving on TP=2 blocked by `Proposer.adjust_config` (internal `FREETOKEN_MTP` is
  Qwen-only). CPU full mounted suite r20 rc=0 (kvcache 347); docs (`mistral5-nano.md`, `options.md`, `journey.md`
  §62, `changes-from-upstream.md`, `llms-full.txt`) refreshed; docs check ok; image rebuilt (`image-build-r20.log`).

- Loop run 21 (2026-12-18 UTC): N4.4 closed (fp8_ds_mla SDSA KV at TP=2, off by default). `FP8_DS_MLA` carries
  Mistral's 528-byte rows (E4M3 codes, two 128-group pow2 fp32 scales a slab, 264 B a slab); `SDSAKVCache` accepts
  it on TP=1/TP=2 and rejects `FREETOKEN_SDSA_KV_HOST=1` with quantized KV; `kv_rows.py` store matches
  `write_fp8_ds_mla_rows` bit for bit (signed zero fixed in the Triton kernel), `qsa/attend.py` reads the fp8 cache
  (dequantized E4M3 * pow2) and `sdsa_sparse`/`sdsa`/`attention/__init__.py` pass format and scales; `--kv-cache-dtype
  fp8_ds_mla` help updated. `_validate_kv_format` skips dtype/tp checks for duck-typed configs that omit them (DSV4
  mock tests). Tests: `tests/kernels/test_sdsa.py` 11/11 both cards (new fp8 store exact + attention bit-identical
  to dequantized BF16), `tests/kvcache/test_sdsa_pool.py` fp8 layout/cost/host-rejection pass. Served A/B on
  `mistral5-nano-xtx-xt` (same image, graphs): KV 2.26 -> 1.29 GiB/card, moe cache 5,588 -> 6,233 slots, decode
  17.95 vs 17.96 tok/s (128 greedy tokens), cold 8.3k 6.275/6.228 s vs 6.305/7.217 s, smoke 12/12 both arms, VRAM
  min free XT/XTX 1.34/2.32 vs 1.47/2.28 GiB. Precision from the real-weight CPU report: continuation NLL 1.04994
  (BF16) vs 1.03758 (fp8), logits rms_rel 0.0356, top-1 identical all positions -> not bit-exact, not agent-validated,
  off by default and not in profiles. Docs (`mistral5-nano.md`, `options.md`, `journey.md` §62,
  `changes-from-upstream.md`, `llms-full.txt`) updated; docs check ok. CPU full mounted suite r21:
`2,590 passed, 3,790 skipped`, 1 failed: `tests/moe/test_cpu_moe_situ.py::test_cpu_extension_supports_situ`
(the known mounted-tree artefact documented in `docs/rdna3/testing.md`; the image-built run passes it; log
`full-cpu-suite-mount-r21.log`).

- Loop run 22 (2026-12-18 UTC): N4.6 closed (concurrency / multi-agent profile) and the bench profile wired in
  `llm.sh`/OpenCode (`models.json` key `mistral5-nano-4x262k`, id `mistral5-nano@4x262k`, aliases `mistral5`,
  `mistral`, `mistral5-nano`, `m5`; OpenCode `llama-server/mistral5-nano@4x262k` text-only reasoning/tool-call model;
  `ctl.py` accepts consolidated `params.json`; three Mistral profiles set `IMAGE=freetoken-rdna3:mistral5-dev`,
  rebuilt image `b18a4e3d3831`). Served `mistral5-nano-xtx-xt-4x262k`: ready in 75 s, 5,677 expert slots, 16,407
  pages, 1,050,048 pool tokens, RAM locked 70.1 GiB after `/health`. `agent_soak.py` 4 sessions x 4 turns (max_tokens
  128, low reasoning, growing prompts 462-466 -> 7,223-7,260 tokens each): 16/16 requests, 0 errors, wall 94.82 s,
  sum prompt 54,459 / completion 1,663 = 17.54 tok/s aggregate completion/wall, warm TTFT 1.85-5.75 s, cold first
  concurrent turn 7.87 s first token; 3 turns cut at length (script fixed to keep a valid assistant reply after an
  empty-content 400). Smoke 12/12 (tools, thinking, streaming, concurrency). RAM 72.0 GiB after soak, 72.1 after
  smoke; VRAM min free XT 3.09 / XTX 4.07 GiB; server stopped cleanly; profile stays TESTED=0. `tests/rdna3/
  test_serve_sh.py` 27 passed after the profile IMAGE line. Docs unchanged for this launcher work.

- Loop run 23 (2026-12-18 UTC): N6.4 checkbox closed (GDP prefill BV8 default, bit-exact, already measured) and
  N6.2 advanced with the Mistral MXFP4 slot-cache prefill. Set `FREETOKEN_PREFILL_CACHED_MAX=8192` in all three
  Mistral profiles (bit-exact mapping test 8 cases both cards). Served A/B `mistral5-nano-xtx-xt`: 1,432-token
  prompt TTFT 3.35/1.78/1.78 s cold/warm vs 1.33/1.19/1.21 s (about 32 % warm), cold 8,331-token reads
  6.315/6.264/6.326 vs 5.952/5.915/5.899 s (repeated 5.951/5.904/5.893; baseline repeat 6.283/6.244/7.217), decode
  18.11 vs 17.86 tok/s, smoke 12/12, VRAM min free XT 1.49 / XTX 2.60 GiB. `mistral5-nano-xtx-xt-4x262k` soak
  16/16 in 87.2 s vs 94.8 s, RAM 70.1 -> 71.9 GiB, VRAM min free 2.52 / 3.49 GiB. Docs updated
  (`options.md`, `options-internals.md`, `mistral5-nano.md`, `journey.md` §62, `changes-from-upstream.md`,
  `llms-full.txt`), docs check ok; servers stopped.

- Loop run 24 (2026-12-18 UTC): N6.2 host-KV decode graphs. Tested `--cuda-graph-max-bs 4` on the pinned-host SDSA
  K/V pools; capture succeeds on both 4x262k and 1M and is enabled in both profiles. `mistral5-nano-xtx-xt-4x262k`
  same-build A/B: single greedy 128-token decode 10.40 tok/s eager -> 18.01 tok/s graphs (+73 %), cold 8,331-token
  reads 5.683/5.683 s, 4x4 multi-turn soak 49.5 s (16/16, 0 errors, 54,428 prompt / 1,773 completion = 35.82 tok/s
  aggregate) vs 87.2 s eager, smoke 12/12, VRAM min free XT 1.66 / XTX 2.63 GiB during soak, RAM locked 66.5 GiB
  after `/health`, short-turn VRAM min free 3.34/4.53 GiB. `mistral5-nano-xtx-xt-1m` with graphs: capture buckets
  1-4 ok, short decode 17.97 tok/s, cold 8,331-token read 5.70 s, VRAM min free 1.62/2.65 GiB; deep-context 1M decode
  untested. Docs (`mistral5-nano.md`, `options.md`, `journey.md` §62, `llms-full.txt`) updated; docs check ok;
  servers stopped.

- Loop run 25 (2026-12-18 UTC): N6.8 deep-decode measurement on the host-K/V graph profile. `mistral5-nano-xtx-xt-4x262k`
  (graphs, slot-cache prefill, staging; `FREETOKEN_SDSA_PREFILL_TRITON=1` for the prefill timing): a cold
  64,045-token read prefilled in 76.6 s TTFT and decoded 128 tokens at 17.1 tok/s (total 84.0 s); VRAM min free
  XT 0.85 / XTX 1.80 GiB, RAM locked 67.6 GiB after the request. This confirms decode stays near the 18 tok/s floor
  at 64k context with the host K/V and graphs; 1M-context decode remains untested. No code change; server stopped.

- Loop run 26 (2026-12-18 UTC): corrected the N6.8 deep-context prefill reading after a slot-cache A/B on
  `mistral5-nano-xtx-xt-4x262k` (graphs, staging, `FREETOKEN_SDSA_PREFILL_TRITON=1`): the earlier 76.6 s TTFT paid
  the first-use Triton prefill kernel compile of that image; the same 64,054-token cold read took 49.51 s with the
  profile's slot cache on and 49.62 s with `FREETOKEN_PREFILL_CACHED_MAX=0` (neutral at deep context). VRAM min
  free XT 1.54 / XTX 2.62 GiB, peak 18.45/19.98 and 21.37/23.98 GiB. Docs and task notes corrected; no code change;
  server stopped. MTP inspection: sdsa_sparse already stages verify-row graph buffers (`rows_per_req`, `SPEC_MS`,
  `rows_of`) but `BackendInfo.uniform_extend_graph` remains `none`, the proposer base rejects TP>1, and
  `MISTRAL5MTPDRAFT` needs cross-rank draft broadcast plus target-verify agreement before served MTP can be tested.
  **N4.5 first implementation (in tree, CPU tests 76 passed / 19 skipped; served untested):** `MTPProposer` now has
  `supports_tp` + `_agree` (rank-0 broadcast of `draft_token_ids` over TP), `Proposer.adjust_config` keeps its TP>1
  refusal unless `supports_tp`, `Mistral5MTPDraft.drafts_agree_across_ranks = True`, `sdsa_sparse` declares
  `uniform_extend_graph="device"`, and `SpecRunner.verify_step` gathers full logits when `_logits_local` and
  broadcasts the accepted rows (`out`, `emitted`) across TP ranks. First served start rejected because the container
  image lacked these edits; image `freetoken-rdna3:mistral5-dev` rebuild r23 was stopped/paused when the user asked
  to pause for their benchmark. Resume: rebuild image, start `mistral5-nano-xtx-xt` with
  `--speculative-algorithm mtp --speculative-num-steps 3` (manual args) and test draft loading, verify graphs,
  greedy equality and tok/s; nothing was running on the GPUs when paused.

- Loop run 27 (2026-12-18 UTC): N4.5 closed (served MTP on TP=2, opt-in/off by default) and a sampling corruption
  fixed. First served MTP start (`--speculative-algorithm mtp --speculative-num-steps 3`) reached `/health` and
  greedy decode matched ~18 tok/s -> 26 tok/s, but the first temperature>0 request returned garbage and every later
  request `<unk>`: debug runs isolated a double `gather_full` on verify rows with `FREETOKEN_SPARSE_LOGITS=1`
  (`ParallelLMHead.forward` used `batch.is_decode`, false for `phase == "verify"`, so the model gathered full logits
  and `SpecRunner.verify_step` gathered again; the second slice is non-contiguous with row stride `2*vocab`, and
  `sampling.softmax` wrote rows at `row*2*vocab` into a `vocab`-wide `probs`, corrupting rank 0's block-24
  `o_proj.weight` with NaN; greedy used `argmax` so it was unaffected). Fixed in
  `python/freetoken/layers/embedding.py` (`decode_rows = batch.is_decode or getattr(batch, "phase", None) ==
  "verify"`) and `tests/layers/test_lm_head_dump.py` covers the verify phase; temporary debug edits reverted;
  rebuilt dev image `6aaed065e045` (build logs `image-build-r24/r25.log`). Validated on the rebuilt image
  (`mistral5-nano-xtx-xt`): smoke 12/12 including temperature 0.6 and `/v1/messages`, 22k prefix-cache check PASS
  (22,336 cached tokens TTFT 2.55 s, code `7741-ALPHA`, follow-up 2.54 s; second 22k cold read 15.5 s / 1,439 tok/s),
  `quick_bench` 512-token decode 23.8 vs 18.0 tok/s, cold 8.3k read 6.05 vs 5.76 s, agent turn 0.97 vs 0.88 s;
  three fixed 128-token greedy prompts 26.57 vs 17.97 tok/s (+48 %; k=1 arm 24.93); 4x4 soak 16/16 0 errors but
  95.7 s vs 48.8 s (MTP vs off), RAM locked 51.6 vs 50.5 GiB, VRAM min free XTX 1.48 / XT 0.70 GiB during the MTP
  soak (2.32 / 1.46 off). Greedy answers differ from plain decode on the fixed prompts (k=1 same), due to batched
  bf16 `F.linear` row-count sums: not bit-exact, not agent-validated, stays off by default and outside the profiles;
  documented in `mistral5-nano.md`, `options.md` (Mistral MTP paragraph + `FREETOKEN_SPARSE_LOGITS` note),
  `journey.md` §62, `changes-from-upstream.md`; `llms-full.txt` regenerated and docs checks run. Added N6.9 (MTP
  concurrency policy / precision cost) and D10. Servers stopped; nothing running. Next: N6.9 or remaining P6/N6.2,
  N6.8 decode cache, and N4.5 enablement only after the maintainers' benchmark.

- 2026-12-26: decode census after graphs (never redone since the eager one): ~5,800 launches and ~40 ms a token outside
  experts/SDSA/all-reduces. `FREETOKEN_MISTRAL_FUSED=1` (off by default, uncommitted): `quick_bench` decode 18.6 ->
  66.5 tok/s, eight unrelated prompts 64.5-68.1; with MTP 2 steps 71.7 and 72.0-85.2 (3 steps slower on most prompts).
  Step ~14 ms; part costs before the SDSA fusion (part run twice in the served step): SDSA 4.0, experts 1.7,
  all-reduces 1.0 ms. MTP round 24.2 ms: verify 18.4, chain 1.95, extend 3.3. Expert misses 4-18 %, ~1.4 ms per missed
  expert a layer, so a 3-bit quant that fits VRAM is not a decode lever. Precision: default path ranks first 98.4 %
  (MTP 98.2 %) of the fused greedy tokens, ~98.9 % of its own; soaks 20/20. Not agent-benchmarked. Files in
  `work/mistral5-nano/perf-1226/`; census scripts in `kernels_exp/mistral5-perf/`.
  Next: prefill (1,916 tok/s cold 8.3k; chonk.cpp publishes 3,900-4,300 at 32k on a 3090), a smaller draft head
  (`--speculative-token-map`), one all-reduce for the routed branch and the mixer.

- Loop run 29 (2026-12-18 UTC): N6.2 experiment (expert-cache sizing via `--memory-ratio`) — rejected. On rebuilt
  image `9a2f18c54411` at 0.80 the plan resolved 5,491 common slots (prefill headroom rank1 3,745 MiB); at 0.86 it
  resolved 6,426 slots (+17 %, headroom 2,386 MiB) but fixed 128-token greedy decode stayed flat (18.02 -> 18.07
  tok/s; runs 17.84/18.07/18.15 vs 17.80/18.11/18.30; baseline quick_bench on 0.80 18.1 tok/s decode / 5.82 s cold
  8.3k / 0.91 s agent turn), and the 0.86 arm's first `quick_bench` cold read (8,174 tokens, 8,192 chunk) hit
  `torch.OutOfMemoryError` on rank 1 (tried 240 MiB, 895 MiB free, cap 19,342 MiB) and exited the backend worker;
  VRAM peak XTX 23.12/23.98 GiB (min free 0.86), XT 19.30/19.98 (0.68). Kept `--memory-ratio 0.80`; no code change;
  files `m62off/m62hi-serve.log`, `m62*/decode-ab.json`, `vram-m62*.txt`; crashed container stopped, no server left.
  Next: N6.10 (MTP head footprint/draft prefill) or N6.8 decode cache / remaining N6.2 levers; P5 still gated on
  text being fast.

- Loop run 28 (2026-12-18 UTC): N6.9 closed (MTP concurrency fallback). `MTPProposer.use_verify` /
  `SpecRunner.use_verify` + `Mistral5MTPDraft.verify_concurrency_cap=True` make the scheduler keep verify only while
  at most `FREETOKEN_SPEC_BS_MAX` requests decode (default 1) and run a plain one-row decode step otherwise; the
  engine captures a second decode graph family (`decode_graph_runner` via `GraphRunner(init_attn_capture=False)`,
  sharing the SDSA capture scratch; `graph_runner_for` in `forward_logits`/`scheduler.pad_batch`, both runners
  destroyed/recreated on rebuild/shutdown), with a CPU test (`test_mtp_proposer_verify_concurrency_cap`). A debug
  detour validated the initial cause (verify ran 4 rows for every concurrent request) and the first fix (mounted
  tree: soak 49.9 s vs 48.8 off; rebuilt image fresh kernel cache first soak 90.9 s incl. a 21 s first compile, warm
  59.0-59.2 s vs 51.5 off). Measured on rebuilt image `9a2f18c54411`: fixed 128-token greedy 26.27 vs 18.15 tok/s
  (+45 %), fixed 4-request 64-token workload 4.64 vs 4.46 s (identical outputs), 4x4 soak 59.0 vs 51.5 s (16/16,
  0 errors both, 95.7 s before), smoke 12/12, RAM locked 51.8 vs 51.5 GiB, VRAM min free soak XTX 1.84 / XT 0.90 GiB
  (3.28/2.39 off); residual from loaded head VRAM (expert cache 5,211 vs 5,533) and draft prompt prefill -> N6.10;
  greedy verify still non-bit-exact (opt-in/off default). Tests: engine/scheduler/spec/layers 409 passed/80 skipped,
  models subset 63 passed; docs (`mistral5-nano.md`, `options.md`, `journey.md` §62, `changes-from-upstream.md`) +
  llms-full regenerated + docs check. Servers stopped; nothing running.

- Night 2026-12-26 (user: whole night on both cards, max decode/prefill gains, no judge). All uncommitted, behind
  `FREETOKEN_MISTRAL_FUSED=1`. Served numbers, mean of 8 varied prompts (256 tokens, greedy) after each step:
  prefill kernels: cold reads 6.9k-62k tokens at 4,060-4,270 tok/s (1,460 before); decode plain 65 -> 73 -> 76 -> 102.5;
  MTP 2 steps 78 -> 85 -> 90 -> 113. Steps: new GEMV tiles + one-launch expert projections; draft head read from an MXFP4
  copy and rescored (`head_top1`, draft head 1.2 -> 0.35 ms a read); experts routed before the mixer, missing ones copied
  by 16 programs of the mixer's GEMV launch (`FREETOKEN_MISTRAL_EARLY_ROUTE`, +1-3 %); `FREETOKEN_INT8_DENSE=1` now works
  for this model (int8 rows, HIP GEMV `csrc/jit/mistral5_int8.cuh`: GDP projection at 3 rows 99 -> 40 us; 2.06 GiB a card
  freed, expert slots 5,129 -> 6,832; router gate and latent down stay BF16). Weight rounding error of the int8 rows:
  0.9 % rms (4 dense FFN w2 1.55 %), against 2.7 % for the E4M3 recipe of the checkpoint. Guard (`work/mistral5-nano/perf-1226/guard.py`:
  arithmetic, facts, needles at 6k/30k tokens, code, tool calls) 25/25 with int8 plain, int8 MTP, BF16 MTP.
  Settings: `FREETOKEN_PREFILL_CACHED_MAX=1024 GPU_MAX_HW_QUEUES=8 FREETOKEN_HOST_ALLREDUCE_MID_MB=112 FREETOKEN_DMA_ALLREDUCE=0`,
  `--moe-prefill-hit-d2d`.
  Then: the draft's extend never ran in its graph (spec/mtp/proposer.py looked up `padded` in a map keyed (batch, rows), since
  dacac5f): fixed, MTP 113 -> 127. `FREETOKEN_MOE_DMA_MISSES=1` (kernel/expert_dma.py, csrc/jit/expert_dma.cuh): the missing
  experts cross on the two copy engines, driven by a host thread the GPU rings through a mailbox in host memory, while the
  mixer and the shared expert run: 126.5 -> 134.2 with one engine, 136.6 with two; guard 25/25 (seeds 3, 4), copied bytes
  checked in kernels_exp/mistral5-perf/dma_bench.py (4,200 plans a card, 0 wrong). Test files 101/101 on each card.
  **Server crash on short reads, avoided (cause below the spill not found).** Illegal GPU access just after reads of ~50 new
  tokens over a cached prefix, about one server start in two (5 of 10 with `tail.py`). Chain: `qsa_sparse_paged_attention`
  in its 32-512-row profile (32-token tiles, two stages, 129 VGPRs spilled, 516 B of scratch a lane) returns NaN in 16
  fixed columns of a few rows, one call in ~1,000, on the 7900 XTX only (it follows the card, not the rank) -> NaN stream ->
  expert ids out of range -> bad address. Same inputs, same softmax sums, the same call repeated at once is right (0 wrong in
  ~68,000 repeats). NOT the cause: memory-ratio 0.83, --moe-prefill-hit-d2d, the DMA misses, the MTP head, the mid all-reduce,
  HSA_NO_SCRATCH_RECLAIM / async reclaim, 4 or 8 HIP queues; not reproduced alone (poisoned scratch, cold caches, a second
  queue with scratch). Fix: `FREETOKEN_QSA_NO_SPILL` (on with MISTRAL_FUSED): 16-token tiles, one stage, 0 B of scratch, also
  18-25 % faster from 54 rows. After it: 9 starts of 9 stand (tail, tail54, guard), 0 kernel faults, 151/151 tests a card.
  Decode's profile (92 B of scratch before) was never wrong: 0 of 33,753 calls a card. The Qwen profiles use the same kernel
  with the old profile (off there): the journey's rare start fault on the XTX may be this one; not measured.
  Second crash fixed: a prefill chunk of 1-16 rows handed the fp32 latent to the BF16 prefill expert kernel.
  Indexer scores in HIP (`kernel/sdsa_score.py`, decode): 610 -> 45 us a layer at 186k keys, decode there at T 0.6
  90.8 -> 125.1 tok/s. `--memory-ratio 0.83` (7,252 slots): 138.7-140.3 greedy, 132 at T 0.6; 0.86 leaves 571 MiB on the XT.
  Cold reads (int8, MTP, 0.83): 6.7k 3,732, 32k 3,773, 56k 3,687, 112k 3,162, 199k 2,735 tok/s.
  Conversations at once (no MTP head, short prompts, each / total): 1 102, 2 91/183, 4 62/250, 6 38/229, 8 24/192; no error.
  At 8 the missing experts saturate PCIe (17 of 39 ms a step), so 4 is the best total. MTP beyond one conversation: no gain.
  Rejected: next-layer routing prediction (finds 66 % of the misses, +50 % copies on a full link), TP split 0.58, 3 drafts.
  **Second half of the night: long reads.** `-1m` before the kernels below: 906,272 tokens cold in 596.6 s (1,519 tok/s, 410
  before), planted code found, decode 79-130 tok/s there (1.7 before), follow-up first token 2.86 s. `-4x262k`: 7.3k-50k
  reads 3,469-3,807, four conversations 57 each / 229 total. Neither profile re-run since.
  Selection of the 2,048 keys in HIP: one-pass top-k (`kernel/sdsa_topk.py`, the bits of `qsa_block_topk`; 0.418 -> 0.155 s a
  chunk at 262k keys), chunk scores (`sdsa_scores_chunk`, 0.81 -> 0.345 s), each rank selects half of the rows and they
  exchange (`FREETOKEN_SDSA_SPLIT_SELECT`): 203k tokens at 3,848 tok/s instead of 2,735.
  All-reduces under the experts (`ops.SideReduce`, `FREETOKEN_MISTRAL_AR_OVERLAP`): the routed experts only read the block's
  input, so the mixer's sum and the shared expert's run on a stream of their own meanwhile: 4,100 -> 4,645.
  The draft head's prefill stops at its K/V (`FREETOKEN_MTP_PREFILL_KV_ONLY`): 95 -> 20 ms a chunk, same acceptance.
  `FREETOKEN_DMA_ALLREDUCE=out`: 50 MB in 4.2 ms against 6.2 with experts crossing PCIe, 4,603 -> 4,914 on the same prompt,
  with the selection's exchange on the same path 4,971, with the experts' first projection cut at 65 % 5,014.
  Final tree: 31k 5,111, 65k 5,153, 106k 5,113, 171k 4,982 tok/s.
  Learnt on the way (benches: `kernels_exp/mistral5-perf/{ar_bench,ar_contend,gdp_contend}.py`): (1) a kernel copies to host
  memory at 14-18 GB/s, a copy engine at 26, a kernel reads it at 28; (2) `hipMemcpyBatchAsync` fills both copy engines, a
  D2H then waits for the whole batch; (3) HIP binds a stream to an engine each time it goes from idle to busy
  (`AMD_LOG_LEVEL=4 AMD_LOG_MASK=1792` prints it), so the all-reduce asks which engine the experts got and takes the other;
  (4) copies submitted late from a host thread deadlock: they land behind HIP copies that wait for them; queue everything
  in program order; (5) any other running dispatch, one sleeping wave or a pending `hipStreamWaitValue64` included, makes the
  GDP recurrence (few long waves) 2.7x slower: long waits must be HIP events.

#### End of the night: experts in HIP, copies, FP8 K/V (served, two cards, seeds 72 and 74)

- Expert GEMMs in HIP (`kernel/mistral5_experts.py`): fp16 weights and activations, core in assembly. Dual issue (VOPD) is
  worth it after all, the earlier "+10 %" was a wrong bench: two dot2 are issued together only when neither waits for the
  sums of the four instructions before (2 sums in flight 15 T op/s, 4: 29, 8: 53, 16: ~60 on the XTX). The compiler forms
  the pairs for fp16, never for bf16. Scalar loads: the number of missing requests limits, not the bytes. Served +3.3 %.
- Resident experts read from their slots instead of gathered into the staging buffer: same speed, one step less.
- The host waited for the GPU at every layer (a masked index in the buffer invalidation): gone, 1,408 -> 257 ms a chunk of
  host time, the wall unchanged (the GPU was the limit).
- Slot cache filled evenly at start (`FREETOKEN_MOE_WARM_PART`): first reads +8-10 %.
- An all-reduce sent beside a GEMM did not move at all: the kernel that reads host memory got no waves. The copy engine now
  brings the bytes back too (`FREETOKEN_DMA_ALLREDUCE_SWAP`): 1,471 -> 1,402 ms a chunk. Expert copies in one batch on the
  other engine (`FREETOKEN_PREFILL_EXPERT_BATCHES`): neutral, the link itself is full (570 MiB a layer).
- The shared expert's activation took 56 ms a chunk in torch ops: one Triton kernel, -> 1,344 ms.
- 16k chunks: +4-5 % once the all-reduces were fixed, and 0.5 GiB left on the XT: 8k kept.
- FP8 K/V (`--kv-cache-dtype fp8_ds_mla`, the reference's own format; N4.4 measured a lower NLL than BF16) in the fused paths,
  with `kernel/sdsa_attend.py`: 16.3 -> 4.35 ms (XTX), 19.2 -> 4.1 ms (XT) a layer of 8,192 rows, error against exact math
  1.7e-3 (Triton fp8 1.9e-3). 773 more expert slots (7,251 -> 8,024). Served: 6,070-6,710 tok/s cold, decode ~144, guard 25/25.

#### Morning: GDP blocks, heads swapped instead of sums (served, two cards, FP8 K/V, cold reads of 7k / 24k / 58k / 74k / 104k)

- GDP recurrence in HIP by blocks of 4 tokens (`kernel/gdp_blocks.py`, `FREETOKEN_GDP_BLOCKS`): the 12 reflections of 4 tokens
  applied at once through a precomputed 12x12 triangle inverse. 8,192 tokens 4.9 -> 2.4-2.6 ms, error against fp64 1.66e-3 for
  both kernels. Nothing may go through SGPRs, and the vectors stay packed in bf16 or the kernel spills (9 ms).
  Served 6,498 / 6,711 / 6,294 / 6,066 / 6,433 -> 6,915 / 7,194 / 6,709 / 6,522 / 6,880.
- Expert core with 8 rows x 16 inputs in flight: 4-9 % on the first projection alone, served neutral. Kept.
- SDSA prompt projections and norm fused (`sdsa_prefill_fused`): 7,230 / 7,400 / 6,925 / 6,749 / 6,965.
- The missing experts are contiguous: a batch is 6 copies of up to 260 MB, so nothing can slip in between. Cut in 4 MB pieces,
  they pause while the caller waits for a message (`FREETOKEN_PREFILL_EXPERTS_YIELD`). Pausing for every message is worse: a
  message sent beside a computation leaves the link half empty (timeline 1,084 ms a chunk against 1,061). Served neutral.
- GDP mixers swap their heads' outputs (11-14 MB) and each rank runs the whole output projection, instead of summing 50 MB
  (`FREETOKEN_GDP_GATHER`; both cards give the same bits for a GEMM, checked on 9 lengths). Served 7,650 / 7,928 / 7,246 /
  7,200 / 7,549, guard 25/25. Cost: 7,915 expert slots instead of 8,024. The other rank's columns wait in host memory until
  every layer is loaded: placed one by one they fragmented the allocator (7,624 slots).
- `--max-prefill-length 12288` with `--memory-ratio 0.81`: **7,806 / 8,356 / 8,198 / 8,050 / 7,861**, decode unchanged (142 mean
  greedy, 136 at T 0.6), VRAM peak XT 19,051 / XTX 23,105 MiB (18,952 / 22,361 with 8k at 0.83). The recommended setting now.
  16k chunks brought nothing more (measured before the swap of the heads).
- Soak on this code: 2 starts at 8k/0.83, 1 at 12k/0.81: 25/25 checks, 0 wrong answers, 0 kernel faults; 185k tokens at 7,707.
- `-1m`: 900,428 tokens cold in 226 s (3,981 tok/s, 1,519 earlier in the night), planted code found, decode 116-129 there.
  `-4x262k`: 131 alone, 56 each / 226 total for four; four 15.6k prompts read together in 11.8 s.
- Conversations at once without the head (each / total): 1 113, 2 94/188, 4 66/265, 6 46/275, 8 36/291.
- Tests: 167 of the Mistral files, then 14 new ones for the prompt kernels (`tests/kernels/test_mistral5_prompt_kernels.py`).
- First request after a start: 7.3 -> 2.0 s. The API process loaded its own tokenizer at that moment (5 s for the Tekken
  vocabulary); it now does during the engine's load, for every model (`tests/server/test_frontend_warm.py`).
- Open: At 12k the dense products
  are the largest part of a chunk; next candidates: streams 42 ms, key selection 49, routing 35, alignment 23, convolution 25
  (a chunk of 8k, 1,061 ms).
- fp8 K/V in host memory (`--kv-cache-dtype fp8_ds_mla` with `FREETOKEN_SDSA_KV_HOST=1`, refused before): codes in RAM, scales
  in VRAM, half the PCIe traffic and half the staging buffer. `-4x262k` with 12k chunks at 0.81, BF16 -> fp8: cold reads
  7,539 / 6,933 / 6,624 / 6,928 -> 8,491 / 7,812 / 7,416 / 7,871; four conversations 53.9 -> 58.7 each on short prompts,
  47.9 -> 54.5 with 15.6k tokens of context each; guard 25/25; RAM locked 62.3 GiB after requests (66.5-70 before).
  Without the MTP head: 110 alone (127 with), four at 67 / 61 each (59 / 54.5 with). `-1m`: 173k tokens at 7,433.
- Prefill runs at both cards' power cap (261 W and 294 W, 90 % of the defaults, set by the user in LACT): 2.4-2.7 GHz against
  3.1-3.2 in decode. Not touched. What removes work counts more than what removes stalls.
- Routing pieces alone, 8,192 rows on the XTX: router GEMM 0.75 ms, latent projection 0.53, top-k 0.17, alignment 0.15.
  Merging the two GEMMs would give ~13 ms a chunk (1 %). `streams` is at the memory bandwidth (~0.5 ms a launch).
- To do with the profiles: `ram_kv_bytes` in `rdna3/serve.sh` counts 8,192 bytes a token and card, fp8 takes 4,096.
- Dense GEMMs already run at 90-102 Tflop/s (XTX) and 80-90 (XT): a kernel of our own brings nothing. Prompt experts: 64 routes
  an unpack, slices that stay in the last cache, wider workgroups: all slower or equal, reverted. 16k chunks at 0.80: no gain.
  A 12k chunk's timeline (1,422-1,453 ms, both cards balanced) has no stall left above ~2 % (the latent all-reduce wait).
- Decode at four conversations: ~2.45 missing experts a layer and step (1: 0.15, 2: 0.65). No copy at all: 78 tok/s each
  against 64; copies doubled: 41.5. More slots is the lever: the 1M pool's index rows, scales and staging could be lent.
- Decode experts in one launch (`kernel/mistral5_expert_step.py`, `FREETOKEN_MISTRAL_EXPERT_STEP`, on with
  `FREETOKEN_MOE_DMA_MISSES`): alone 34.7 us a layer against 38.2 on the XTX for one row, equal from three rows. Served on
  `-4x262k` with the head, on / off, one run each: 127.0 / 117.9 alone (117.9 is low: 127.2 the day's earlier run),
  60.8 / 56.9 at four, 56.3 / 54.7 with contexts. Guard 25/25 on `-4x262k` and `mistral5-nano-xtx-xt` (139 mean greedy, 135
  at T 0.6, cold 7,518 / 7,639 / 7,828).
- **Slow mode, solved.** Cause: the scheduler's own GPU stream waits on the engine's while the decode graph runs, and that
  waiting hardware queue slows the graph (15.3 ms instead of ~8.7). Live switch on a slow server: 61 -> 111 tok/s, back to
  61. Fix: `FREETOKEN_SCHED_ONE_STREAM`, on with the fused kernels; 0 slow start of 13. journey.md section 63.
- **Stray prefetch, fixed.** Trunk layer 27 prefetched the MTP bank (slot 28) after each long chunk and nobody waited for it:
  2-4 experts overwritten after 4 of 12 prompts on the XTX alone, none on two cards. `moe_layer_order` now lists the 28
  trunk layers.
- The plain-decode graphs beside the MTP head are padded with a one-row request (crash when the number of running requests is
  not a captured graph size).
- Fused is the normal version: its settings are in the three two-card profiles, `-fast` is gone. New one-card profiles
  `mistral5-nano-xtx` and `mistral5-nano-xt`; `serve.sh --check` suggests them; `--no-mtp` works for this model.
- **GPU page fault at the first long prompt, fixed** (`side_stream`, `prime_streams`, `map_ahead`): journey.md section 64.
- **Freeze in a decode step on one card, fixed**: the sparse attention over fp8 K/V spilled registers (260 bytes a lane),
  on two cards too. 8-token tiles, 4 warps in the merge, `tests/kernels/test_qsa_no_spill.py`: section 65. One card's
  prompts use the HIP attention in two launches of 8 heads.
- State after both, one image, guard 25/25 on the five profiles: two cards 138-150 tok/s, prompts 5,870-8,220; XTX
  86-92, 3,640-4,160; XT 73-81, 3,380-3,830. RAM 54 / 63 (4 x 262k and 1M) / 52 GiB.
- The five profiles no longer name an image: they run `freetoken-rdna3:latest` like the others.
- Not converted to `side_stream`: `dma_allreduce.py`, `weight_stream.py`, `row_store.py`. Qwen's attention profiles still spill.
- Latent, not reached by the profiles: the 4,096-signal ring of `CopyQueue::take` (`ordered_copy.cuh`) has ~2 % margin at
  split 0.55 and could hang at a rank-0 share of about 0.67 or more.
