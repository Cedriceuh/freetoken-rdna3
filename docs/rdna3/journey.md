# The journey

How this build came about: measured experiments from 2026-09-25 to 2026-10-19 on one machine, an RX 7900
XTX 24 GB + RX 7900 XT 20 GB (gfx1100, no GPU peer-to-peer), a Threadripper 3970X and 128 GB of DDR4, serving
Qwen3.8-Flash-Next NVFP4 to the author's coding agent (OpenCode) with a 262k-token context (250k from 2026-10-03 to 2026-10-16). Every number was measured
on that machine (changes in interleaved A/B runs), except the few marked as estimates. The choices and their
trade-offs are summed up in [decisions.md](decisions.md).

## 0. Method, learned the hard way

- **One change at a time**, sessions interleaved (A B A B); a change counts only beyond the spread between sessions.
- **Never benchmark on predictable text**: speculative decoding and caches look great on repeated content (MTP
  acceptance 0.87 on code continuation, ~0.6 on real chat).
- **Watch every run**: a stall watchdog, a smoke test first (always with temperature > 0: greedy hides sampler bugs),
  abort a stall within minutes.
- **Never build images while measuring** (a concurrent build tripled a prefill), and give every image a persistent
  kernel cache (a cold JIT made a 52 tok/s build look like 23.9).
- **Microbenchmarks mislead twice**: weights stay hot in the 80-96 MB Infinity Cache, and the kernel mix differs from a
  real step. Only the full model decides.
- **Short fidelity tests are not enough** (section 8): an agentic, multi-turn benchmark is the referee.

## 1. Starting point: FreeToken on two unequal cards

A community ROCm port of FreeToken, plus a patch so the two ranks accept unequal free memory: tensor parallelism over
both cards worked, 28 tok/s flat to 111k tokens, 1480-1680 tok/s of prefill, 4/4 needles found at 256k. Its MTP
branch gave nothing (acceptance 0.56-0.66 against a break-even of 0.618).

## 2. Profiling the decode step: 27 -> 36 tok/s

GPUs busy 99 % of every step. 53-56 % of the time went to bf16 dense GEMMs running at ~20 % of VRAM bandwidth (the
checkpoint keeps every non-expert tensor in bf16), 14 % to PCIe copies of missing experts, 7-14 % to all-reduces (the
XTX waiting for the XT). PyTorch TunableOp, read-only with tuned files, plus a larger memory ratio (0.85: more
expert-cache slots): **27.0 -> 35.9 tok/s**. Online TunableOp would retune every new prompt length (16 s prefills).
Power caps and undervolting did not limit decode; a VRAM overclock on the XT corrupted memory from ~88 °C (29 bad reads
in 4 minutes) and was abandoned.

## 3. A branch of its own on upstream main

Merging upstream into the community port gave 46 conflicting files, so the needed pieces were ported onto upstream main
instead: upstream's pending ROCm PRs, an LDS budget clamp for RDNA, a relay handshake for TP>1, a GDN boundary fix, a
qwen4_exp tensor-parallel port, opt-in unequal-card planning, and a fallback for upstream's new sampling kernels, which
hang on RDNA3 (section 13 has the end of that story). Same speed as the port: 36.1 tok/s, 6.3 s for an 8.4k prompt.

## 4. Decode, first round: +46 %

| Change | Decode | Note |
|---|---:|---|
| baseline | 35.8 | |
| one all-reduce per MoE block instead of two | +2.7 % | also -4.5 % prefill time |
| split-K Triton GEMV for 5 bf16 shapes | +3.5 % | |
| weight-only int8 dense layers (routers stay bf16) | +20 % -> +28 % | quantize on the host and compact the allocator, or the freed memory is lost to fragmentation |
| int8 GEMV v2 (2D accumulator, one reduction, fused scale) | +8.5 % | |
| all together | **52.4** | 59/60 HumanEval-60 like bf16, 4/4 needles at 227k |

Expert-cache policy: LFU = LRU, and even the offline optimum (Belady) only halves the misses. Capacity, not policy, is
the lever.

## 5. Decode, second round: +6 %

- **Top-k-first sampler**: one `torch.topk` + one small kernel instead of a chain of separate kernels: +1.7 %. It also turned out that
  the sampler used so far was inexact (it could draw outside the top-k and approximated top-p).
- **Uneven split**: the XTX takes 55 % of the expert widths and 9 of the 16 GDN key heads: +4 %, and the expert cache
  of both cards 7683 -> 8708 slots (the XT's smaller share of each expert; the ranks use the smaller card's plan).
  57.5 % or 60 % overload the XTX in prefill (compute-bound; the XTX has ~14 % more compute).
- **int8 KV cache** for the attention layers: 3.19 -> 1.71 GiB per card. The attention kernel took three versions to
  cost nothing (dequantizing every element: 48 µs against 14 µs; folding the scales into the tiles: 30 µs; fp16 dots,
  native on RDNA3: 15 µs). Later removed (section 8).
- Together: 55.5 tok/s, 8.4k prefill 5.5 s (-9 %); at 227k, prefill +17 % and decode +11 %.

## 6. Precision: is the speed paid for?

- A 12-prompt "identical text" count suggested drift (8-9/12 identical to bf16). Misleading: it counts differences, not
  errors.
- A scored benchmark (671 items: HumanEval 164, MBPP 257, GSM8K 250; greedy): the community port (bf16) 636, the
  upstream-based baseline (bf16) 632, int8 builds 635. Two bf16 builds already differ by 4 items and on a quarter of the answers.
- A teacher-forced probe (next-token distributions against bf16 over 73k positions): merely reordering the bf16 additions
  of the MoE all-reduce moves the distributions half as much as int8 does. The model is extremely sensitive to rounding
  order, which is why answers diverge without getting worse.
- Grouped int8 (one scale per 128 values, 3x less weight error) got closer on the probe but lost the scored benchmark
  twice (625 against 635). Rejected: a prefill probe does not predict long greedy generations.

## 7. Faster long reads

Each prefill chunk streams all 512 experts of every layer over PCIe (~700 MB per layer per card), so bigger chunks
stream less: 16k-token chunks read an 8.4k prompt in 4.3 s instead of 5.5 s, and 54-101k-token reads at depth 2-6 %
faster. They only fitted at depth once the PLE layer and the prefill MoE ran 4096 tokens at a time inside the chunk
(the MoE blocks bit-identical, the PLE blocks within rounding) and the memory ratio went to 0.80. Cost: -2 to -3 %
decode beyond 100k context (fewer cache slots).

## 8. The benchmark that mattered: an agent's own work

Everything so far had been judged on speed plus short fidelity tests (the scored benchmark, the probe, needles at
227k). The author's own (private) benchmark disagreed: a coding agent in OpenCode fixing 29 bugs planted in a ~50k-line codebase,
over long sessions. Every build with the int8 attention KV fixed 8-9 bugs, every bf16-KV build 12-14, and the int8-KV
agent stopped exploring early (it declared the task done at ~180k tokens instead of filling the context, compacting
and finding more). A single-turn bug-hunting proxy at 46k-183k tokens did not reproduce it. The int8 KV was removed
from every profile. From then on the rule was: **bit-exact changes, or changes validated by the agentic benchmark**.

## 9. Bit-exact speed after that

- **Expert reuse in prefill**: upstream's `--moe-prefill-hit-d2d` needed `cudaMemcpyBatchAsync`; HIP 7.1+ has
  `hipMemcpyBatchAsync`. A third of the experts no longer cross PCIe per chunk: agent turn 1.55 -> 1.18 s.
- **Host-memory all-reduce**: RCCL stages each 5 KB decode all-reduce through host memory with its proxies (~12 µs in a
  graph). A shared host region and a one-block kernel do it in 6 µs with the same bits: +2.5-4.8 % decode.
- **Expert GEMM tiles** re-swept for this model on these cards, changing only the tiles that keep the summation order:
  prefill MoE 1.5-1.8x, long reads -11 %, decode GEMMs ~13 % faster at one request (kernel sweep).
- **Several requests**: the decode GEMVs run their unchanged per-row body once per request, so a request's decode gets
  the same bits alone or batched (prompts prefilled together can differ at rounding level); CUDA graphs for every batch
  size up to 4. 57 / 82 / 113 tok/s in total at 1 / 2 / 4 requests on that first build; reserving the recurrent states
  of four requests then cost ~650 expert-cache slots, and the release build does 55 / 81 / 98 / 105 at 1 / 2 / 3 / 4.
  Four agents doing the same work finished ~2.7x sooner (97-100 s against 270 s one at a time).
- One multi-request crash found on the way: several requests prefilled together made the PLE layer allocate ~2.6 GiB
  of temporaries and ran the XT out of memory; blocking it for several requests too brought it to 0.7 GiB, same output.

## 10. Conversations kept in RAM

With parallel sub-agents, the ~262k tokens of GPU context memory fill up and the least recently used conversation is
thrown away: its agent re-reads 90-110k tokens at its next turn (~45-55 s). The fix copies what must leave the GPUs to
pinned RAM and back (~20 GB/s), exactly. Making it work took two wrong theories (snapshot rows, promoting whole
paths) before the real cause of the lost contexts showed up in diagnostic logs: an agent turn is a single node of the
prefix tree, so eviction had to take a whole turn and overshot, dropping what it had just demoted. Splitting a node on
eviction fixed it. Result: 4 agents with 82-117k-token conversations, 3 turns each, rounds after the first reads:
**599 s -> 35 s** (without the RAM tier, 1.15M tokens recomputed), first token ~47 s -> ~2 s (1.9-2.3 s for each
turn); 4 agents x 12 short turns on a small pool: 133 s -> 94 s. Cost: 9.0 GiB of RAM locked.

## 11. Tested and not kept: grouping prefills

A prefill pass has a large fixed cost whatever its size, since it streams every expert (short ones no longer do since
section 27; in one test at a 20k-token
context: ~1.35 s, plus ~0.2 ms per new token), so holding a prefill for a moment to batch it with another agent's
looked attractive. Measured: -3 to -6 % total time and median time
to first token -37 % with 4 agents, but agents already pair themselves (11 of 46 turns unaided), catching simultaneous
spawns needed a ~150 ms wait, and batched prefills are not bit-exact. Dropped. Mixing prefill chunks and decode steps
in one batch was estimated at ~3 % and not done.

## 12. One card

At TP=1 on the XTX alone: 36 tok/s, 131k context, one request. 16k prefill chunks do not fit a single card's working
memory (a 60k-token prompt took 166 s and decode fell to 1.9 tok/s); 8k chunks read it in 45 s. The XT alone works
too (28.5 tok/s, 0.8 GiB free at 124k).

## 13. Reviewing everything before publishing

Six parallel reviews of the whole diff against upstream, each finding checked by hand, found real bugs that the
benchmarks had not shown:

- The ROCm sampler fallback, used for requests without a small `top_k` and for every row of a batch mixing greedy
  and sampled requests, was wrong: its top-k could keep the whole row (with `top_k=20` on one distribution, 89 % of
  the draws fell outside the top 20).
  Upstream's exact kernels, run with one block per row so they cannot hang, were exact but took 10 ms per step for
  top-p alone and 33-60 ms on a flat distribution. The final ROCm path takes an exact threshold from a sort and draws
  with barrier-free kernels: 0.2-1 ms on any distribution, the same draws as upstream's kernels for a given seed
  (except within fp32 rounding of a boundary between two tokens).
- Each rank sampled on its own; nothing stopped two different GPUs from continuing on different tokens. Rank 0's tokens
  are now broadcast (15 µs per step).
- Memory planning with unequal cards used the larger card's free memory in one place; a runtime cache rebuild under an
  uneven split could make the ranks disagree and hang; three edge cases of the RAM tier; a copy engine that failed on
  HIP < 7.1; an unhelpful error for the vision tower at TP>1.

The GPU validation of the review-fix branch (before its last sampler changes): 120/120 identical greedy answers,
decode -0.5 % (noise), prefill ~1 % faster. The published image itself was measured afterwards
([benchmarks.md](benchmarks.md)).

## 14. Images (2026-09-30)

- **The dead check.** The TP>1 error the review had added for the vision tower never fired: the loader renames the
  tower's keys to `visual.` before the check, which looked for `model.visual.`. So a TP=2 start with the tower got as
  far as a shape assertion (165 tower tensors the wrong size).
- **Never split.** The tower (0.45 B parameters, prefill only) is now never split. Rank 0 encodes and broadcasts the
  embeddings, which keeps the ranks' residual streams identical whatever the cards round. The two cards turned out to
  encode bit-identically, so the broadcast is insurance here.
- **Only rank 0 holds it.** A first version kept the tower on both ranks. Rank 1 then planned 351 fewer experts
  (-4.9 %), and decode measured 51.5-52.8 tok/s against 54.1 (single sessions). With the tower on rank 0 only, the
  plan loses 11 experts, and decode and prefill are within the spread between sessions.
- **Answers unchanged.** Greedy answers stayed identical with the switch to mrope.
- **Two cards, to 255k.** The depth sweep to 255k showed no difference beyond noise.
- **One card.** One-card profiles lose ~1.5-2 % of decode, because the tower shares the only card and the expert
  cache holds 165 fewer experts (436 MiB). Measured with the tower alone, the streamed weights take 130 MiB and the
  first encode takes ~170 MiB outside PyTorch's allocator, 94 MiB of that for MIOpen's Conv3d. Replacing that Conv3d
  with the equivalent matmul would win back ~36 experts but round differently, so it is left as it is.
- **Default cap.** 1024 image tokens: a full-HD screenshot of 16-pixel text stays readable, with half the prompt
  tokens of a 2048 cap (1.6 s instead of 1.9 s). Numbers: [benchmarks.md](benchmarks.md#images---vision-xtx-xt).

## 15. Speculative decoding with the MTP head (2026-10-01)

- **The head.** `mtp.*` is one more decoder layer (full attention, 512 bf16 experts, its own hyper-connection mixer,
  the main LM head). Replayed offline, its guess matched the next greedy token 0.875 of the time, the same with its
  experts quantized to NVFP4, so they ride the existing expert banks.
- **Verify inside the captured step.** A decode step runs m rows per request (the last token, then m - 1 drafts) and
  keeps the matching prefix. The recurrent states roll back to the last kept row from copies the kernels write after
  every row (GDN state, conv and PLE windows); attention KV needs nothing.
- **Where the gain is.** One request, greedy: 55.9 -> 76.9 tok/s at 3 rows once the head chained its own guesses and
  the kept tokens went to the host before drafting. Then the head's MoE, mixer and LM head ran on the kept row only, and
  each request picks 2-4 rows from its measured acceptance and the step costs. Up to 4 rows share each int8 weight
  tile in the GEMVs that loop over K (`FREETOKEN_INT8_ROW_GROUPS`, bit-exact).
- **Several requests.** Fixed 3 rows at 4 requests: -26 %. So it verifies only while one request decodes; with more,
  the head only writes its KV and the scheduler overlaps steps as without it. With the adaptive depth, two requests
  verifying together later paid on `xtx-xt` (+8-15 % each for two agents, 2026-10-04): `FREETOKEN_SPEC_BS_MAX=2` there.
  In the runs that chose it (2026-10-03) one of six 3-request rounds took 10.1 s instead of ~8, unexplained; the one crash seen
  during the loads of 2026-10-03 and 04 (an illegal memory access while the weights loaded, once) happened before this
  setting is read.
- **One card (2026-10-03).** The first one-card runs used the two-card step costs, so mostly 4 rows, and the head made
  one card slower (`xtx` / `xt`): chat prompts 38.0 -> 34.6 / 31.2 -> 27.6 tok/s, agent turns on a 3.5k-token prompt
  34.9 / 38.5 / 32.4 -> 34.4 / 29.9 / 29.8 and 28.8 / 30.7 / 27.4 -> 26.8 / 23.8 / 23.6, the 108k-token prompt and its
  follow-up 35.1 / 35.1 -> 32.3 / 34.6 and 29.1 / 28.8 -> 26.1 / 27.9, one 1500-token answer 41.4 -> 39.6 and 33.4 ->
  31.2, the 60 code / math items 516 -> 495 s and 613 -> 591 s, 2.1-3.9 tokens kept per request step (512-step
  averages). At 2 rows the head pays on one card too:
  [benchmarks.md](benchmarks.md#speculative-decoding-mtp-head).
- **Bugs found on the way.** The detokenizer repeated text when a request got several tokens in one step; the LM head
  gathered prompt rows twice (a GPU memory fault). 4 rows were not bit-exact: the GDN output norm picked its rows per
  program from the row count (also for 4 requests decoding together), and the QSA attention its tile profile; decode
  now pins both to the one-row choice. A review after the merge (2026-10-03): within a few tokens of the context's end
  the verify rows and the chained drafts indexed past the page table (now capped by the tokens left), image pad ids
  reached the head's embedding unchecked at TP=1, and a verify step in flight could let a finishing request donate an
  over-advanced GDN state to the prefix cache.
- **Validated.** Greedy answers identical to plain decode on the 120-item precision set (657 -> 426 s), a 124k-token
  conversation, a 35k-token read and a 1500-token answer. Sampled requests use exact speculative sampling. Numbers:
  [benchmarks.md](benchmarks.md#speculative-decoding-mtp-head). The head's experts take cache room: on `xtx-xt`
  (2026-10-03, ROCm 10, the 250k context of then) 7,127 experts on each card with the head, 7,395 without, of 24,576.

## 16. EXL3 checkpoints (2026-10-04)

- **Why.** At 3 bits per weight the experts take 42.6 GiB instead of 63.3, the 64 GB question of
  [limits.md](limits.md#can-it-run-with-64-gb-of-ram); turboderp publishes EXL3 builds of this model. exllamav3's
  kernels are CUDA with PTX inline (`lop3`, `mma.sync`, `ldmatrix`, `cp.async`), so they were rewritten: first a torch
  reference of the format, checked on real tensors (5-bit dense layers against the bf16 originals: cosine 0.9993; a
  3-bit expert against its NVFP4 copy: 0.986; every wrong tile layout tried: ~0), then Triton kernels checked against
  it (the dequant bit-exact for K = 1-8 and the three codebooks).
- **Decode GEMV.** First version 1.3-2.9x slower than the NVFP4 one; then a 32-bit window extraction, the reduction
  moved out of the K loop, `v_dot4_u32_u8` for the codebook's byte sum (inline asm) and split-K: on par with the
  default NVFP4 tiles or faster, per shape. Skipping the codebook's per-weight fp16 rounding (an affine form of `mul1`)
  gained nothing once the byte sum was one instruction: dropped.
- **The rotations cost more than the products.** With the Hadamards as 16-row `tl.dot` tiles, the decode MoE took
  16.9 ms per step for 48 layers against 2.6 ms for NVFP4 (the step between the two products 164 us, three programs);
  one program per 128-vector with the matrix built from bit parity brought it to 3.06 ms, and decode to NVFP4's speed
  with the same settings. In prefill the same rotations went from 14.5 to ~5.4 ms per 2048-token layer (one fp16 dot
  instead of two, swept tile sizes), and a tile sweep of the grouped GEMM gained 35-42 %.
- **Prefill, second pass.** 1024-token blocks fed each expert ~20 routes for 64-row tiles: 4096-token blocks with
  32-row tiles cut the MoE time per token by 36 %. The down GEMM then took the rotation out as its epilogue (a program
  owns a 128-column block; per-route bf16 rows, then the existing per-token sum): another -15 %. The same epilogue
  for gate|up plus the step between the products was slower (7.8 against 5.7 + 1.5 ms per 4096-token layer: two
  accumulators per program, half the programs) and was dropped. Loading the Hadamard matrix once per program and
  looping over the 128-blocks helps prefill (-25 % on the input rotation) but kept the matrix in registers in decode,
  where the rotation out also ran on 2 warps: 12 -> 165 us per call, the decode step lost a fifth before the
  kernel profile caught it; decode now loads the matrix per dot, on 4 warps.
- **Second checkpoint, two loader bugs.** The 4.05 bpw branch stores its n-gram table as one tensor (not shards) and
  its vision tower in a file the index does not list, so its codebook markers were missed and the tower would have
  decoded as 3inst: cosine ~0 against the bf16 originals, no error. Both fixed; three vision linears per branch now
  at cosine 0.9994-1.0 against the originals. exllamav3 zero-pads the vision MLP to 128-multiples: cut back at load.
- **The first agent test crashed.** Every check so far had used prompts up to 8.3k tokens; the first opencode turn
  (a ~21k-token prompt, prefilled in 16k chunks while the title request decodes) killed the 7900 XTX's rank on an
  illegal memory access, and about one cold start in six hung at a collective in the same place. The driver's
  `evicted_ms` showed 1-3 s of stopped queues during the first such turn after a start, never later, ~0 for NVFP4.
  The EXL3 kernels alone in a fresh process stopped nothing. Sampling VRAM every 50 ms found it: the first 16k chunk
  took the 7900 XTX to 24,539 of its 24,560 MiB, and the queue stops came with it; NVFP4 peaked at 23,243 MiB
  there. With the expert intermediate cut 384 / 256, the 7900 XTX is the card that bounds the shared cache size for
  EXL3, so it kept only 2.65 GiB free after the CUDA graphs (3.98 for NVFP4), and an EXL3 layer's prefill needs
  620 MiB of temporaries (measured; 2048-token blocks would bring them to 350 MiB for +26 % MoE time per token). The expert
  kernel now declares them and the cache planner keeps them free (5 % fewer cached experts). Then, 10 cold starts
  (7 on 3.05 bpw, 3 on 4.05), each with that first turn and two agents taking five turns: no stopped queue, no
  error, the 7900 XTX at 24,360 MiB at most with `--memory-ratio 0.80`, 24,010-24,149 with 0.78.
- **Where it stands.** [how-it-works.md](how-it-works.md#exl3-checkpoints), measured on every tested profile the same
  day: at 3.05 bpw, decode 83-107 tok/s up to 248k tokens on `xtx-xt` (NVFP4: 72-86), agent turns 0.9-1.6 s (1.3-2.0),
  59 GiB of RAM locked instead of 82, 9.9k experts cached per card instead of 7.1k; at 4.05 bpw, NVFP4's speed with 74
  GiB. On the agentic benchmark (one run each) 13 of 29 at 3.05 bpw and 12 at 4.05, where NVFP4 scored 12 and 18 in
  two runs.

- **`FREETOKEN_EXL3_PREFILL_BLOCK`**, swept on the XT (one layer, 8192 tokens): 1024-token blocks cost 5.4 ms per 1k
  tokens before the down GEMM took the rotation out as its epilogue, 4096-token blocks 3.4, then 2.8-3.0 with that
  epilogue; 8192 saved 5-7 % more before that epilogue, for 0.5 GiB more.

## 17. Dropped along the way

| Idea | Why not |
|---|---|
| Predicting the next layer's experts to prefetch them in decode | co-occurrence: 31 wasted copies per useful one; a next-layer router: 65 % recall, still 5 wasted per useful one and an extra router per layer (for a prefill's many tokens the same router predicts 79-84 %: kept there, section 27) |
| More router warps | upstream's single warp is fastest on RDNA3 |
| Sampled-LRU expert cache | estimated +0.3 %, not worth an A/B |
| A gated activation computed inside the GEMV that reads it (hyper-connection up, expert down projections) | exact, but every output tile recomputes it: HC up 7.9 -> 14.2 µs a call on the XTX (8.8 -> 16.4 on the XT), routed NVFP4 down 10.8 -> 12.7 (13.1 -> 19.7), shared-expert int8 down 5.5 -> 4.6 at one row but 5.9 -> 6.3 at two (2026-10-06, graph replay); added to the kept fusions of section 19 on the server: 16.07 against 15.45 ms a step |
| Interleaving decode steps between prefill chunks | hurts the short prefills of agent turns |
| Even split of the GDN heads under the uneven split | -2.5 % decode |
| Grouped int8, int8 KV | precision (sections 6 and 8) |
| Speculative decoding (MTP), first estimate | acceptance ~0.6 on real traffic, about break-even; measured since (section 15) |
| Verifying drafts for several requests at once | 2 requests: 60.5 ms a step for 8 rows against 23.7 ms for one row each; 4 requests: 133 against 41.5 ms |
| Online TunableOp | retunes every new prompt length |
| TunableOp for the full 16k prefill chunks (ROCm 10) | the dense GEMMs gain 1.5-1.7 % (some shapes lose) and are 5-10 % of a chunk (~0.85 s of GEMMs at 16k rows on rank 0): < 0.2 % on prompt reading |
| Decoding the NVFP4 codes with integer ops instead of the 16-entry table | exact, but 0.59-0.89x: the expert GEMV is sensitive to every extra instruction (at 4 rows it already reads 764 GB/s, 80 % of the XTX's peak) |
| Missing experts copied by the expert GEMV itself (the route reads its host bank and fills its slot) | exact, but slower: the GEMV's tiles read PCIe at ~15-19 GB/s against 28 for the copy kernel (64-byte rows for `down`), and no other tile is bit-exact; per layer 1 miss 126 against 99 µs, 3 misses 339 against 207 |
| The missing experts' copy on a side stream ahead of the shared expert in decode (`FREETOKEN_MOE_COPY_OVERLAP`) | bit-exact, but measured end to end on 2026-10-03 (one request, agent turns at 77-99k of context, MTP head on): 47.5 tok/s decode against 71.1 without it (-33 %; 48.9 with `expandable_segments:False`) and cold reads 13 % longer |
| HIP graph segment scheduling (`DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1`) | a captured graph's independent branches run one after the other by default; with it they overlap a little in a microbenchmark, not measurably on the server |
| Thread trace (ATT) of the expert GEMV under ROCm 10 | the image's profiler could not load its aqlprofile library, and with it on the loader path the traced process spun for 20 min without a trace |
| EXL3: the codebook's per-weight fp16 rounding replaced by an affine form | gained nothing once the byte sum was one `v_dot4_u32_u8` |
| EXL3: the Hadamard rotations as 16-row `tl.dot` tiles in decode | 16.9 ms of decode MoE per step against 3.06 ms for one program per 128-vector |
| EXL3: gate\|up and the step between the products fused in one epilogue | 7.8 against 5.7 + 1.5 ms per 4096-token layer (two accumulators per program, half the programs) |
| EXL3: the Hadamard matrix loaded once per program in decode | it stayed in registers: the rotation out went from 12 to 165 us per call |
| Moving a verify step's PLE fill off its critical path | the ~2 ms wait seen under the profiler is probably its own doing (~30 ms steps under trace against ~16), and busy-waiting on the token readback changed nothing (70.9-85.5 against 71.0-85.5 tok/s) |
| A bigger tensor-parallel share for the XTX | in decode the XTX waits ~0.9 ms a step for the XT (the all-reduce wait log), but 0.575 and 0.6 overload it in prefill: 0.55 stays |
| Pinning the registered host memory from the engine (io_uring buffers) against the stall below | the pages stayed put, but compaction kept retrying around them and moved the runtime's own buffers: worse |
| The experts a short prefill's prediction missed copied by the copy engine while the GEMMs run the resident experts' blocks (two passes per GEMM, the same bits) | ~50 ms of copies a turn on the XTX in a kernel trace, but measured untraced: +0 to +2 % (2026-10-14) |
| A larger VRAM margin (`--memory-ratio 0.77`) against the prefill out-of-memory retries | the allocator's cache grew into it: the same retry at the same chunk (expandable segments removed them) |

The stall seen since 2026-09-28 (the GPU stopping for seconds mid-step, in bursts) was found on 2026-10-03: the
kernel's memory compaction moving host pages the GPU driver maps without pinning, which stops every GPU queue of the
process for 5-22 s. Turning off proactive compaction was not enough (background reclaim still woke the compaction
daemon: three stops in nine minutes, once 140 s and a dead server); the engine now locks its memory and
`vm.compact_unevictable_allowed=0` keeps compaction off it (a forced compaction during decoding: no stop). An endurance
run the next day (2026-10-04, `xtx-xt` as shipped then, `FREETOKEN_SPEC_BS_MAX=1`): 2 h 07 of rounds of agent turns
(one conversation, then two at once, 6 turns each, then 4 short requests and `quick_bench.py`; 90 conversations at
70-121k tokens, 540 turns), no GPU queue stop, no out-of-memory retry, no error, memory and VRAM flat after the first
round; one conversation decoded at 69.3 tok/s median over the 30 rounds (65.9-76.9), turns of two at once at 31.3
each (204 turns timed from round 12 on), its cold read (68-93k tokens) at 1860 tok/s, 4 short requests took 10.1-10.3 s. The prefill
out-of-memory retries at 14-16k-token chunks past ~26k of context (seen on the ROCm 10 image) went away with
expandable segments. After a pause, the VRAM clock stayed at 96 MHz for ~10 s under the default power profile. The
host settings: [troubleshooting.md](troubleshooting.md#long-pauses-in-the-middle-of-a-run).

## 18. ROCm 10's own Triton (2026-10-05)

- **The detour.** On the ROCm 10 image its Triton 3.8 crashed the first prefill (an illegal memory access in an expert
  GEMM, then a hang), so the image carried an older base's Triton 3.7.1, a second 29 GB image pulled for one package.
  PyPI's Triton 3.7.1 was no way out: its library exports its LLVM symbols, which clash with the LLVM torch has already
  loaded (a segfault at `import triton` after `import torch`).
- **Not a miscompile.** The GEMM ran fine on random inputs, and its inputs captured from the crashing run crashed
  both Tritons: they came from `moe_align_block_size`, which sorts the routes by expert and had left its expert ids
  unwritten. Triton 3.8's AMD integer range analysis gives `tl.histogram`'s counts the range [0, -1] (the unsigned
  maximum read as signed; Triton's main branch has the fix), and the pass that folds always-true comparisons turned
  `j < nblk` and `h > 0` into `false`. Four lines show it: `tl.where(h > 0, h, -1)` over a histogram gives -1
  everywhere on 3.8 and the counts on 3.7.1.
- **The fix.** `moe_align` no longer compares histogram counts: the small path reads its block counts back from the
  scratch it already writes, the large one adds the zero bins too. The same integers on both Tritons;
  `tests/kernels/test_moe_align.py` fails on 3.8 without it. The sampler and the QSA top-k also call `tl.histogram`
  but compare only sums and prefix sums of it, which the analysis does not bound: the GPU checks, the sampler tests
  and the pytest suite run on the GPUs fail nothing on 3.8 that passes on 3.7.1.
- **Measured** (`xtx-xt`, the same code on both Tritons, one server per run, 3.8 / 3.7.1 / 3.8): decode within 1 %
  (greedy, 512 tokens: NVFP4 83.8-83.9 against 83.3-83.4 tok/s with the MTP head, 58.0-58.6 against 57.9-58.4
  without; EXL3 3.05 bpw 86.8-87.2 against 87.4-87.7 and 58.3-58.8 against 58.8-59.4), prompt reading ~5 % faster
  (a cold 8.3k-token read in 4.00-4.02 s against 4.20-4.22 s for NVFP4, 3.80-3.83 against 3.99-4.02 s for EXL3),
  agent turns the same. Greedy answers are identical from one 3.8 server to the next (11 of 11) but not to 3.7.1 (3
  to 5 of 11; the texts part at a word and stay coherent): another compiler rounds differently. Not yet run on the
  agentic benchmark. The two-card tables of [benchmarks.md](benchmarks.md) were measured again on it (2026-10-06):
  decode the same to +3 %, prompts read 3-6 % faster, from 9k to 248k tokens.

## 19. Fewer decode kernels (2026-10-06)

- **What a short kernel costs.** An eager profile of an NVFP4 decode step on `xtx-xt` (no MTP head) runs ~1770
  kernels, ~950 of them under 6 µs: ~3.2 ms of a 16 ms step. An earlier look counted only the gaps between the kernels
  of a captured step (~0.26 ms) and concluded fusing would not pay; but each short kernel's own time counts too. A test
  build that skipped 144 of them (wrong answers, timing only) saved 0.73 ms a step, ~5 µs per kernel once its extra
  expert misses were discounted.
- **Kept, bit-exact:** each fused kernel does the arithmetic of the kernels it replaces in the same order, on the same
  tile and warps (so the same sums); GPU tests compare the bits on both cards
  (`tests/kernels/test_moe_shared_gate.py`, `test_hc_combine_rmsnorm.py`, `test_gemv_bf16_rows.py`).
  - The MoE epilogue (`FREETOKEN_FUSED_MOE_EPILOGUE`): the routed sum, the shared expert's gate and the mul-add in one
    kernel, two launches fewer per layer.
  - The hyper-connection combine with the grouped RMSNorm that reads the streams next (`FREETOKEN_FUSED_HC_NORM`),
    within a layer, across layers and into the final mixer, two launches fewer per layer. A first version kept the
    normed streams alive through each block: 320 MiB more at a 16k-token prefill chunk, enough to bring the XT to its
    last 28 MiB with the MTP head, and the server hung at the first long prompt, three times out of three. They are now
    freed once read: XT peak 20213 MiB against 20193 without the fusion.
  - The bf16 split-K GEMV reduces every row of a verify step in one launch instead of one per row.
- **Measured** on `xtx-xt` (greedy, 512 tokens, median of four prompts, one server per build; 11 greedy prompts, up to
  34k tokens, identical between the builds):

  | Checkpoint | Without | With | With the MTP head: without | with |
  |---|---:|---:|---:|---:|
  | NVFP4 | 57.8 | 59.8-60.0 | 82.9 | 85.6 |
  | EXL3 3.05 bpw | 58.4 | 59.7 | 86.4 | 89.2 |
  | EXL3 4.05 bpw | 55.3 | 56.5 | 81.6 | 83.3 |

  GPU time of an NVFP4 step: 16.05 -> 15.45 ms, 29.68 -> 28.56 ms with the head; prompt reading the same (~1960 tok/s
  NVFP4, ~2150 EXL3). A depth sweep to 248k with the head: decode +2-3 % at every depth (71.9-90.4 against
  70.4-88.4 tok/s), prompt reading and agent turns the same, no new eviction. The image built with the fusions
  against the one before, sessions interleaved (A B A B, greedy, with the head): NVFP4 83.0 / 83.2 -> 85.6 / 85.7 tok/s,
  EXL3 4.05 bpw 81.5 -> 83.4, the same answers.

## 20. ROCm 10.1, and fewer copies (2026-10-07)

- **ROCm 10.1** (released 2026-10-05: HIP 7.16, RCCL 2.30.7, PyTorch 2.12-2.14 images; its notes list nothing for
  gfx1100). The image builds on `rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.13.0` with two changes: that base has
  no virtual environment (the system Python, `python3` only) and no git. Against the ROCm 10.0 image, the same code,
  sessions interleaved (`xtx-xt`, MTP head, greedy, 12 prompts of 512 tokens):
  - NVFP4: the same answers (12 of 12); decode 0.5 % slower on every prompt (83.0 against 83.5 tok/s); prompts read
    1.5-2 % slower (a 6.2k-token prompt 1895 against 1937 tok/s, 25k 1940 against 1969).
  - EXL3: other answers (0 of 12 the same; each build agrees with itself). At load the dense EXL3 weights are rebuilt
    with two fp32 Hadamard products in torch (`models/exl3_weights.py`), and 10.1's BLAS picks another kernel for the
    batched left one: 45 % of its fp32 outputs differ, 0.02-0.03 % of the bf16 weights by one unit in the last place.
    The Triton dequantization and the bf16 products give the same bits. Prompts 1.5-2 % slower, as with NVFP4.
  - Its Triton (3.8.0+git669b31ac) still has the `tl.histogram` range bug of section 18.
  - Adopted the next morning anyway (the newer stack is the one to be on): each component measured alone in both
    images on the XT gave the same time on 10.1 (the bf16 prefill GEMMs at 4.7k-16k rows with either BLAS, the NVFP4
    prefill MoE GEMMs, the QSA prefill attention, RCCL's all-reduce of a 16k chunk, kernel launches, pinned host-to-GPU
    copies), so the 1.5-2 % on prompts could not be pinned on one; tonight's +2.3-2.9 % of decode more than covers it.
    The EXL3 rebuild runs its two products in fp64 (`FREETOKEN_EXL3_RECON_FP64`, on): the bf16 weights are then the
    same on 10.0 and 10.1 (0 of 39M differ in a check), so are the greedy answers (12 of 12), at the cost of a one-time
    change from the fp32 rebuild. No BLAS setting reproduces 10.0's fp32 product on 10.1 (hipBLASLt changed its
    batched kernel; rocBLAS sums in a third order).
  - Profiling on 10.1 (rocprofv3 `--kernel-trace`, torch.profiler) hung RCCL's all-reduce of a prefill chunk on two
    cards, twice out of two (60 s watchdog); the same load without a profiler ran normally, and 10.0 profiled fine.
  - With PyTorch 2.14 (offered with 10.1; it needs C++20, the C++ extensions now build with `-std=c++20`): greedy
    answers identical to PyTorch 2.13 on 10.1 (NVFP4 and EXL3, 12 of 12), the same decode and prompt reading
    (NVFP4 84.9 tok/s, a 6.2k-token prompt at 1903 against 1896 tok/s). The image uses it.
- **Fewer copies.** A profile tied to the lines that launch each kernel (`FT_PROF_STACK=1`) showed ~110 small copies
  and elementwise kernels per verify step of the MTP head (q, the output gate, k, v, the GDN gate z, the indexer's q and
  k made contiguous; the gate's sigmoid and product) and the router's 48 split-K reduces. The norms and the indexer
  kernels now read the projections' outputs through their strides, the gate is applied in one kernel, and the router
  GEMV's last program sums the partials (`FREETOKEN_FEWER_COPIES`, `FREETOKEN_GEMV_LAST_REDUCES`): the same
  arithmetic, the same bits. In a graph, an attention block's part went from 22.3 to 11.8 µs at one row and from 26.0
  to 11.9 at four. On the server (interleaved, the same 12 answers): NVFP4 83.2 -> 85.1-85.2 tok/s, EXL3 3.05 bpw
  99.1 -> 101.9-102.0, the GPU time of the same decode steps 2.6-3.3 % lower; prompt reading unchanged, VRAM peaks
  ~100 MiB lower.
- **Where a verify step goes** (NVFP4, `xtx-xt`, MTP head, four rows; a kernel trace of captured steps with
  `rocprofv3 --kernel-trace`, which sees graph replays: started with `-P` after the load, the rank processes stopped
  with SIGTERM so they write their trace; the packaged `rocprofv3 --attach` lacks its helper on 10.0 and 10.1): ~2000
  kernels per step; the copies of the missing experts 30-35 % of the kernel time (rank 0 11.9 ms, rank 1 9.7 ms, under
  the profiler), the int8 GEMVs ~7.5 ms, the NVFP4 expert GEMVs 3.9 ms, the host all-reduce 2.2-2.9 ms, the kernels
  under 6 µs ~1000 per step for 2.9 ms. Without the profiler (`FT_MOE_STATS`, a long greedy answer): 20-25 experts per
  layer per step, 1.5-4 of them missing (7-17 %), and each extra miss per layer adds ~3.5 ms to a step (23 ms at 1.5,
  31.6 ms at 4). Four rows route to ~2.4x the experts of one, so misses weigh far more with the MTP head than the
  ~1 ms per token measured without it.
- **Expert-cache policies, replayed offline** on a recorded routing sequence (67,828 MoE calls of three answers,
  6979 slots as served): the engine's LRU 3.67 misses per call (15.3 %); a decaying-frequency policy -8 to -9 % with a
  12-16 step half-life but -1 % at 24 steps and +13 % at 32; segmented LRU (2Q) -1 %; the offline optimum (Belady)
  -56 %. Not implemented: ~2 % of decode at best, and tuned to one trace. What would move misses is more cache, smaller
  experts (EXL3 3.05 bpw moves ~2/3 of NVFP4's bytes per miss: 3.05 against 4.5 bits per weight) or copies that
  overlap compute.
- **KFD evictions at start.** The ~1 s per GPU queue that `evicted_ms` shows after a start (4.5 s summed over the
  four queues, EXL3 3.05 bpw) all happen 10-23 s into the weight load, while the expert banks are registered with the
  GPU, and not once while serving (unchanged through a whole agent run and depth sweep). Locking the process memory
  before the load instead of after it did not remove them (6.5 s).
- **Dropped:** the router reading the GEMV's fp32 partial sums itself. The experts chosen were the same, their
  weights not always: the partial sums load 4 values per lane where the bf16 logits load 8, Triton lays the tile out
  differently, and the softmax adds its terms in another order.
- **Method.** `--moe-cache-auto` sizes the expert cache from the VRAM free at start: a GPU test run on a card while
  another server loaded shrank that server's cache (6732 against 6979 slots) and its speed. And a source tree mounted
  into a server must not change during a series (two sessions picked up an unfinished change).

## 21. Prefill peaks, spills and the VRAM outside torch (2026-10-07)

- **Why.** Expert misses are a third of a verify step (section 20) and the cache is what VRAM leaves: `--memory-ratio`
  0.80 -> 0.83 on `xtx-xt` gives 7487 slots instead of 6977 and +3.8 % decode (85.1 -> 88.3 tok/s, the same answers).
  The first worst-case run at 0.83 (two agents growing to ~150k tokens, one's prefill chunks between the other's decode
  steps) ended in a `[gfxhub] page fault` on the 7900 XT, the card at 20420 of 20464 MiB, like the earlier faults and
  the hung all-gather of [troubleshooting.md](troubleshooting.md#a-gpu-fault-or-a-hung-collective-with-a-full-card).
- **The cap.** `FREETOKEN_VRAM_MARGIN_MIB` (512 on ROCm) caps the torch allocator once the engine is built, at the
  card's VRAM minus what lives outside torch then minus 512 MiB. The same run at 0.83 then stopped on a plain
  out-of-memory error instead of a fault, and the error named the peak: the MTP head's pass over a 16k-token prefill
  chunk.
- **Prefill peaks, the same bits.** At a 16k-token chunk each `[T, 5 x hidden]` tensor of the hyper-connection streams
  is 320 MiB:
  - the hc combines write over their input (`FREETOKEN_HC_INPLACE`): -312 MiB on the XT;
  - the GDN delta rule runs 4096 tokens of a request at a time (`FREETOKEN_GDN_PREFILL_BLOCK`): -289 to -327 MiB on
    the XT, -893 on the XTX;
  - the PLE output is added to the streams block by block for one request;
  - the MTP head frees the prompt's streams and their normed copy once read, and adds the embedding in place (two of
    five such tensors at its pass).

  At 0.83 the XT's allocated peak over the worst-case run is 18545 MiB, against a cap of 18989.
- **Outside torch**: ~1 GiB per card at start (962 MiB on the XT), +200-250 MiB while serving:
  - each Triton kernel module the HIP runtime loads takes 2 MiB of VRAM (20 trivial kernels: +40 MiB), whatever its
    size; no runtime setting changes it;
  - the scratch of kernels that spill registers, per GPU queue (the QSA prefill attention: 62 MiB, a 16k-token GDN
    prefill: 101 MiB);
  - RCCL: ~8 MiB (no P2P between these two cards, it goes through the host).
- **Spills.** The QSA sparse attention's prefill profile (tuned on GB300) runs 2 warps: on RDNA3 at head_dim 256 that
  is ~2.2 KB of scratch per lane. At 4 warps (`FREETOKEN_QSA_MIN_WARPS`) it spills nothing and gives the same bits (8
  shapes of 128-16k rows), 39-45 % faster. Two GDN prefill kernels spilled 484 and 796 B per lane at 4 warps; at 8
  (`FREETOKEN_GDN_PREFILL_WARPS`) the same bits, a 16k-token GDN prefill 8.56 -> 5.43 ms. Server, sessions at 0.83:
  prompt reading +2.6 to +3.5 % at each of 10 depths from 8.8k to 248k tokens, decode unchanged.
- **The copies of the missing experts already run at the bus's speed** (both cards on PCIe 4.0 x16 to the CPU): the
  shader copy from pinned RAM moves 26-28 GB/s from two experts on (20 GB/s for one), whatever its grid (8 to 64
  blocks of 256-1024 threads per bank); DMA copies, one `hipMemcpyAsync` per expert and bank, 15.6 GB/s. Only fewer
  misses (a bigger cache) or smaller experts make them cheaper.
- **The desktop decides, so the ratio stays 0.80.** The 7900 XTX drives the display, and the desktop's buffers on it do
  not show in the free memory HIP reports (sysfs `mem_info_vram_used` counts them; the cap reads it): 0.66 GiB at
  noon, 1.4-1.8 GiB later the same day with the desktop in use. The runs above had the light desktop. Through the
  launcher with the desktop in use:
  - 0.83 (7487 slots): the worst-case workload clean, but the XTX at most 107 MiB from full and the XT 62 MiB (a first
    start after a new image loads every autotune candidate's kernel module);
  - 0.81 (7147 slots, decode +1-2 %): the XTX 273 MiB from full;
  - 0.80 (6977 slots, as before): both cards ~970 MiB from full at worst (the desktop at 1.43 GiB), the same 12
    greedy answers, the workload clean.

  Each 0.01 of ratio is ~170 expert slots, ~260 MiB on the XTX and ~210 on the XT. Without today's reductions (~0.9
  GiB on the XTX), 0.80 would have left the XTX within ~0.1 GiB of full with a desktop that size, which fits the faults
  seen on it. The profiles keep 0.80, and the reductions are headroom. EXL3 3.05 bpw splits its experts 384 / 256, so
  the XTX bounds it: at 0.83 it came within 56 MiB of full with the light desktop; it keeps 0.77, where the XTX stayed
  531 MiB from full with the desktop at 1.5 GiB (the workload clean, the same answers).

## 22. Four conversations of 262k, or one of 1M: the K/V in host RAM (2026-10-10)

Qwen3.8-Flash-Next is trained to 262,144 positions and Qwen's model card extends it to 1M with YaRN. The attention K/V
costs 14,144 bytes per token on each card, so 1M tokens is 13.2 GiB per card: the plan refuses it on `xtx-xt`.
`FREETOKEN_QSA_KV_HOST=1` keeps the K/V in pinned, device-mapped host RAM that torch sees as a GPU tensor: decode and
verify read their ~2051 selected tokens of each row across PCIe in place, and a prefill first copies one layer's pages
at a time to a VRAM buffer (reading across PCIe instead ran at 789 tok/s at 118k). The answers are bit-identical to the
K/V in VRAM. Past 262,144 positions, YaRN now composes with the multi-axis rope (bit-identical to HF transformers'), or
`FREETOKEN_ROPE_MAX_POSITION` lengthens the plain rope's table. Two profiles, measured with EXL3 3.05 bpw:
`xtx-xt-1m` read 988k tokens at 1775 tok/s and decodes at 83.6 tok/s there, with ~75 GiB of RAM locked;
`xtx-xt-4x262k` takes four conversations of 262,144 tokens at once: four cold reads, 1,027,138 tokens in 463 s (2218
tok/s), then 29.4-30.1 tok/s each with the four decoding at 257-260k, 91.3 alone at 261k. Retrieval of planted values
100 % from 29k to 988k. Details: [long-context.md](long-context.md).

The first cold reads (stdlib code, then a 700-token greedy answer; PP / TG tok/s), before the decode changes below:
`xtx-xt` at 250k with the K/V in VRAM 2268 / 93.2 at 29k, 2185 / 90.6 at 118k, 2128 / 94.1 at 237k; `xtx-xt-1m` with
the K/V on the host 2376 / 84.3 at 118k, 2293 / 86.6 at 237k (YaRN), 2048 / 85.8 at 498k, 1891 / 75.1 at 699k, 1711 /
72.1 at 988k (9.6 min to read).

Decode with the K/V on the host, measured in the afternoon of 2026-10-10:

- **Coherent host memory.** One QSA decode attention layer, 4 verify rows of one request (2051 selected tokens each,
  90 % shared), on the 7900 XT: 122 us with the K/V in VRAM, 313 us from host memory allocated `Portable | Mapped` (8
  rows: 565 us; 1 row: the same as VRAM). A mapped allocation is coherent, so the GPU's L2 does not keep its lines and
  each row crosses PCIe again. Allocated `hipHostMallocNonCoherent` (now the default on ROCm): 129 us (8 rows: 220 us),
  the same bits. In the server it gave less than the kernel time suggests: decode 84.2 tok/s at 118k (84.3 before),
  88.5 at 237k, 87.9 at 498k (85.8 before); the MoE weights going through the same L2 probably evict the K/V lines
  between rows (not measured).
- **The indexer's top-k on a 1M-token table** fell back to one program per row: its split path held at most 16 chunks
  of 8192 columns, and the page table is 250,000 block columns wide. 504 us per decode layer at 988k visible tokens
  against 77-83 us split (4 rows, the same winners, ties included). The split first took more chunks past 16 (tables
  up to 131,072 columns, contexts up to 524,288 tokens, so the 262k profiles, kept their plan) and merged them in one
  spilled tile; since the merge of upstream `ee9789f` (section 23) it runs upstream's reduction
  levels (`5031e3d`): at 247,000 visible columns 53 / 64 / 96 us for 1 / 4 / 8 rows against 65 / 75 / 101 with the
  spilled tile, 4-7 us more at 30,000 visible columns, the same as before on the 65,536-column tables of the 262k
  profiles. Below ~100k visible tokens the wide table's split costs ~40 us per layer more than the one-program scan
  did.
- **With both changes** (the spilled tile): 498k read at 1973 tok/s (first request after a start), decode 91.9 tok/s
  (85.8 before); 988k read at 1775 tok/s in 9.3 min (1711 in 9.6 min), decode 83.6 tok/s (72.1); the same text as
  before both changes. With upstream's levels: the same text again at 498k (read 2014 tok/s, decode 93.0) and 988k (1780, 84.7), XTX peak 22.76 GiB.
- **Tried and dropped: the first 262,144 tokens' pages also in VRAM** (decode reads them there, the allocator hands
  them out first). Bit-identical, but those 3.5 GB per card leave 7,400 expert slots: decode 84.4 tok/s at 237k, below
  the host K/V alone (88.5). The prefix cache also keeps the low pages of finished conversations.
- **Measurement traps** of the quality runs: teacher-forcing a text sent as a chat *user* turn measures mostly the
  probability of `<|im_end|>` (~94 % at every position); the stdlib is memorized (raw NLL 0.06, top-1 98.5 %), so it
  only serves retrieval with planted values.
- **YaRN or the plain rope past 262,144.** YaRN is the model card's setting (`rope_type: yarn`, `factor: 4`,
  `original_max_position_embeddings: 262144`); upstream's `--hf-overrides` sets it without editing `config.json`, the
  section replaced whole: `{"text_config": {"rope_parameters": {"rope_type": "yarn", "factor": 4.0,
  "original_max_position_embeddings": 262144, "rope_theta": 10000000, "partial_rotary_factor": 0.25,
  "mrope_interleaved": true, "mrope_section": [11, 11, 10]}}}` (EXL3 3.05 at 497k: the same text as the `config.json`
  edit, 12/12, read at 2036 tok/s, decode 85; the config it builds is checked on the CPU by
  `tests/models/qwen4_exp/test_config.py`). Its table covers `original x factor` positions, bit-identical to HF
  transformers 5.16.1's rotary embedding, within two float32 ulps of 5.18's (`tests/layers/test_rotary_yarn.py`).
  Retrieval 100 % from 29k to 988k with both. Harder set (30 code questions, 6 notes, 3 two-hop notes): YaRN 19/19 at
  237k, 25/25 at 498k, 33/36 at 988k; the plain rope 32/36 at 988k; the two-hop questions fail at 988k with both (the
  answer is the pointer note). Short texts (12 texts of 2.6-5.2k tokens of this repository, teacher-forced, raw
  completions): next-token NLL 1.1298 without YaRN, 1.1339 with factor 4 (+0.4 %), 1.1307 with factor 2; KL to no-YaRN
  0.032 and 0.018, top-1 agreement 93.4 % and 95.1 %. A 988k-token text of this repository: the plain rope's NLL
  0.46-0.79 nats per token at every depth, YaRN factor 4 0.2-1.3 % worse up to ~650k and 1-3 % better beyond. Kept:
  the plain rope (`xtx-xt-1m`), the same bits as without it below 262,144.
- **What the host K/V and the wide table cost** (decode tok/s at 118k, EXL3 3.05): K/V in VRAM, 262k table (`xtx-xt`
  at 250k of context, 9,932 expert slots) 90.6; K/V on the host, 262k table (12,667 slots) 86.6; K/V on the host, 1M
  table (11,261 slots) 84.2.
- **Two cold requests at once** (498k + 237k): both 12/12 with the same answers as alone; the 7900 XTX peaked at 23.09
  of 23.98 GiB (sysfs, desktop included), the 7900 XT at 17.44 of 19.98. The 498k request decoded at 6.3 tok/s while
  the other one was read (prefill goes first, upstream's policy).

NVFP4 on `xtx-xt-4x262k`, 2026-10-15: the four-context pool locked 100.3 GiB and, with benchmark tools running beside
it, ran the 126 GiB host out of memory (a global OOM). With three contexts (`--kv-reserve-tokens 787500`) it locked
94.4 GiB, left 16 GB free and served 751 requests cleanly; that became the reference machine's NVFP4 launcher entry,
and the ~30 GiB `rdna3/serve.sh --check` keeps for the system sits between the two.

## 23. Upstream up to ee9789f (2026-10-10)

Upstream's top-k and YaRN replaced this tree's, and `--api-key` and `--hf-overrides` came with the merge
([changes-from-upstream.md](changes-from-upstream.md)). The NVFP4 decode tiles, swept on the previous kernel, ran with
layout conversions on upstream's rewritten marlin decode kernel: swept again, the down GEMV takes one trip per tile,
every entry bit-identical to the tiles shipped before. That kernel itself is not bit-exact with the previous one:
greedy answers changed on 5 of 15 prompts, all still right. Swept for it (`7644984`, merged with `ee9789f`), it takes
8-16 % less time per GEMV at 1 request than the previous kernel with its tuned tiles; decode with the MTP head on
`xtx-xt` 76.4 tok/s against 73.8 (12 sampled answers).

## 24. Expert misses on the CPU: `--hybrid` (2026-10-11)

`rdna3/serve.sh --hybrid` runs upstream's `--moe-strategy hybrid`: part of each decode step's expert misses is computed
by the CPU from RAM instead of crossing PCIe. It could not run as shipped on ROCm. The executor now signals with HIP's
stream memops, upstream's own since `2010271` (it fell back to two host callbacks per layer), sizes its buffers for the
MTP verify rows, runs under tensor parallelism with NVFP4 (each rank's pool on half the cores) and reads EXL3 experts
(AVX2). Opt-in: greedy answers differ from the offload path's at rounding level, the CPU summing in fp32 in another
order (measured as precise as the GPU, section 27). Decode, one request, re-measured on 2026-10-13: NVFP4 `xtx` 42.7 ->
62.3 tok/s (+46 %), `xt` 34.6 -> 52.1 (+51 %), `xtx-xt` 82.9 -> 84.5 and 25.2 -> 28.9 each with four at once; EXL3 3.05
bpw `xtx` 54.8 -> 57.8 (+5 %), `xtx-xt` even. Details and the settings tried without gain:
[cpu-experts.md](cpu-experts.md).

How it got there. A first try on 2026-10-01 fell back to two `hipLaunchHostFunc` callbacks per MoE layer (~1-1.5 ms
each) and decoded at 5.9-8.3 tok/s against 55-56 on `xtx-xt`; the idea was dropped on that number then. The first working version was slower than offload for one request on two cards (NVFP4 `xtx-xt` 71.0
tok/s against 78.4), so `FREETOKEN_HYBRID_MIN_REQS` kept such steps on the offload path; the hybrid layer's kernels
took it to 74.3, the rest of the changes to 78.3, and `serve.sh --hybrid` stopped setting it. Measured on 2026-10-11
(NVFP4, 12 sampled answers, MTP head on): `xtx` 39.4 -> 56.2 (+43 %), `xt` 31.4 -> 46.6 (+48 %), `xtx-xt` one request
78.2 -> 81.2-82.7 (+4-6 %), four at once 24.4 -> 28.2-28.6 each (87-96 -> 107-112 in total). The one-request gain on
`xtx-xt` is a mean over 12 answers (one run's answers spread over +-13 tok/s), about two standard errors; a second run
at 40 % gave the same answers and speeds, a third through `rdna3/serve.sh xtx-xt --hybrid` after a 118k-token prompt
(9/9, 61 s) other answers at 81.2 tok/s. The decode kernels of section 25 then sped up both columns, hence the
2026-10-13 numbers above. Every change after the first working version kept the greedy answers bit for bit (14/14 on `xtx` and on `xtx-xt`) until 2026-10-14. Two runs of one image gave the
same greedy answers on 2026-10-12, and on only 7 of 14 prompts on 2026-10-16 (cause not looked for).

## 25. A decode step, kernel by kernel (2026-10-11 and 12)

A `rocprofv3` trace of the decode step on `xtx-xt-4x262k`: 22.9 ms of GPU time a step on the 7900 XTX, and ~1750
kernels for a 4-row step, ~400 of them small torch ops. Kept, each with the bits of what it replaces (bitwise tests over
random inputs, greedy answers identical): the EXL3 output kernel's split count left unspecialized (Triton's
constant-1 variant ran ~2x slower on rank 1's single K split); the hyper-connection's and the shared expert's
activations in the stores of their GEMVs; and the glue in kernels (the QSA index-write plan, the PLE's 4-row decode
conv, the MTP head's KV-only pass, a verify step's rollback copies, token-pool writes, draft addressing). The PLE conv
matched torch only with Triton's FMA contraction off and torch's sum order on gfx1100, (p0 + p1) + (p2 + p3).
`xtx-xt-4x262k` 85.5 -> 93.9 tok/s at one request (sampled), 33.9 -> 36.0 each at four; NVFP4 `xtx-xt` 77.8 -> 82.5.
Every profile and checkpoint was re-measured on that image: greedy decode over the whole context on `xtx-xt`, NVFP4
77-96 tok/s, EXL3 3.05 bpw 98-117, 4.05 bpw 86-94 (2026-10-12; [benchmarks.md](benchmarks.md) has the 2026-10-16 figures).
The sampled benchmark answers used the checkpoint's temperature 1.0 until 2026-10-12, 0.6 (`rdna3/serve.sh`'s default)
since.

**The trace** (night of 2026-10-11; EXL3 3.05 bpw, `offload`, one request, sampled decode; `rocprofv3 --kernel-trace`
over a 20 s window, run with a writable `-w` directory and the GPU workers stopped with SIGTERM before the container:
killed, they write nothing; ROCm's `torch.profiler` in this image records no GPU kernel). GPU time per step on rank 0:
the int8 dense GEMVs 6.7 ms, the routed experts' EXL3 GEMVs 3.4, the host all-reduce 2.4 (99 calls, 24.6 us each on
average, mostly waiting for the other card), the expert misses copied from host RAM 2.0, the graph waiting at layer 1
for the PLE rows 0.6 (mostly the tracer's doing), RCCL 0.5 (4-6 calls a step, ~92 us each: the LM head's all-gathers
and the broadcasts of rank 0's sampled tokens). Under the tracer each kernel of the replayed graph starts 3.2-3.5 us
after the previous one ends (a GDN layer is ~28 kernels, an attention layer ~40; the median layer's attention part
164 us of wall time for 127 us of kernels, its MoE part 262 us for 197). A chain of tiny kernels replayed from a graph
takes 2.7-2.8 us per kernel on either card, the same with `HIP_FORCE_DEV_KERNARG=1` or `0` (in serving too: one request
90.3 / 90.4 tok/s against 90.5 unset): no runtime setting found, fewer kernels would help. Rank 1's trace covers another
stretch of the run (212 steps in its window, 404 on rank 0), so they compare per step only roughly. The two ranks'
kernels take about the same GPU time per step (20.5 and 21.1 ms without the all-reduces); at the median all-reduce
rank 0 waits 17-18 us against 8 on rank 1, so rank 1 arrives late, and its `_exl3_out_kernel` took 14.6 us against 6.9
on rank 0 at the same grid. On one card (`xtx`, EXL3 3.05, one request) the expert misses dominate: 12.0 of 32.4 ms a
step (37 %), 251 us a layer, the time `--hybrid` takes back. Four agents on distinct ~257k contexts (as in section
22): the last first token after 442 s, then 28.2-30.2 tok/s each decoding together (a step ~32 ms, 96 % of it GPU
time; ~33 experts active per layer, 3-6 % of them missing the cache), 92.0 alone at 259k. The profile's depth sweep
that night (`rdna3/bench/depth_sweep.py`, one request, one pass): an agent turn (~1k new tokens on the cached
conversation) 0.87 s at 25k, 1.76 s at 248k.

**Kept** (each against the code without it, same session: 12 sampled 512-token answers at one request, 4 requests x 3
rounds, 14 greedy prompts, `FREETOKEN_SPEC_TIMING` for the forward pass; greedy answers identical):

| Change | One request | Four requests, each | Forward pass, 2 / 3 / 4 rows; 4 requests |
|---|---:|---:|---|
| Rank 1's EXL3 kernels: `SPLITS` no longer specialized (Triton's constant-1 variant of `_exl3_out_kernel` ran ~2x slower), gate\|up with 4 N tiles a program | 85.8 -> 87.4 tok/s (+1.8 %) | +0.4 % | -2.3 / -2.2 / -1.6 %; -0.4 % |
| `hc_silu` in the down GEMV's store (`FREETOKEN_HC_SILU_EPILOGUE`) | 87.4 -> 88.5 (+1.2 %) | 34.3 -> 35.0 (+1.9 %) | -1.3 / -1.3 / -1.3 %; -1.9 % |
| `hc_gate_mix` inside the up GEMV, weights loaded once (`FREETOKEN_HC_MIX_IN_GEMV`) | 89.4 -> 89.9 (+0.6 %) | 34.6 -> 35.1 (+1.4 %) | -0.1 / -0.1 / -1.2 %; -1.5 % |
| SiLU-and-mul in the shared gate \| up GEMV's store, weight tiles shared across rows (`FREETOKEN_SHARED_ACT_IN_GEMV`) | 89.4 -> 90.0 (+0.8 %) | 34.6 -> 35.0 (+1.3 %) | -1.3 / -1.1 / -0.7 %; -1.4 % |
| All of these, against the code before the night (8.4 h apart) | 85.5 -> 90.6 (+5.9 %, 12 of 12 answers faster) | 33.9 -> 35.4 (+4.5 %) | |

Rank 1's EXL3 kernels, cold: `_exl3_out_kernel` without the constant-1 variant, the 7900 XT 13.6 -> 7.8 us at 1 token,
20.2 -> 6.8 at 4, the XTX 12.0 -> 8.5 and 17.7 -> 6.0; the gate|up GEMV with 4 N tiles a program 33.8 / 62.2 / 69.7 ->
29.4 / 53.0 / 53.5 us at 2 verify rows / 4 rows / 4 requests.

NVFP4 `xtx-xt` (the EXL3 kernels do not apply): `hc_silu` in the store 78.0 -> 78.8 tok/s (+1.1 %), four requests
24.2 -> 24.5; all of these 77.8 -> 79.8 (+2.6 %), four requests 24.5 -> 24.7 (+0.7 %); the mix +0.5 % / +1.1 %, the
activation +0.1 % / -0.1 % (its shapes are K-blocked). The mix and the activation together, against the night's final
code: `xtx-xt-4x262k` 89.0 -> 90.6 tok/s (+1.8 %) and +2.1 % at four requests, NVFP4 `xtx-xt` 79.2 -> 79.8 (+0.8 %)
and +1.0 %; a 256k-token prompt in `check` mode read in 114 s, 13/13 answers, 92.6 tok/s, no disagreement between the
ranks. The first version of the mix accumulated `sigmoid(g) * x`
through another expression than `_hc_gate_mix_kernel`: a single-seed test matched, but 53 of 120 random cases had
values one bf16 step apart and 7 of 14 greedy answers changed in serving; with the kernel's own expression, 0 of 240
cases (0 of 960 for the activation), and the tests draw several seeds. The first versions also reloaded the weights
for every row (on NVFP4 the mix -1.8 % at four requests, the activation -0.8 %); on `xtx-xt-4x262k`, one request, the
first mix (up to 3 rows) gave 88.4 -> 89.1 tok/s (+0.8 %), the first activation 89.0 -> 89.3 (+0.4 %).

**The glue** (afternoon of 2026-10-12). A 4-row step launched ~1750 kernels, ~400 of them small torch ops (rocprofv3,
rank 1), each costing its own run plus the ~2.8 us between two kernels: ~300 in the eager part of a verify step, ~25
for the first QSA layer's index plan and ~25 for the PLE layer's 4-row conv inside the graph. The kernels that replace
them give the torch ops' bits (bitwise tests over random batches, `tests/kernels/test_decode_glue.py`; greedy answers
identical, 14 / 14). For the PLE conv, with Triton's FMA contraction 90-121 of 150 random cases differed whatever the
sum order; without it, torch's order on gfx1100 matched 150 of 150 (the two other orders: 81 and 97 differed). Each
change against the same tree with it switched off ("greedy": the mean of 9 greedy 512-token answers whose texts do not
depend on the drafts; four requests over two passes):

| Change | Greedy, one request | Sampled, one request | Four requests, each |
|---|---:|---:|---:|
| plan + PLE conv + KV-only stop, `xtx-xt-4x262k` | 103.4 -> 105.3 tok/s (+1.8 %) | 90.7 -> 92.3 (+1.8 %) | 35.48 -> 36.15 (+1.9 %) |
| same, NVFP4 `xtx-xt` | 91.0 -> 92.5 (+1.6 %) | 80.2 -> 81.4 (+1.5 %) | 24.77 -> 25.02 (+1.0 %) |
| verify glue, `xtx-xt-4x262k` | 105.5 -> 107.1 (+1.5 %) | 92.4 -> 93.7 (+1.4 %) | 35.83 -> 36.02 (+0.5 %) |
| same, NVFP4 `xtx-xt` | 92.4 -> 93.9 (+1.6 %) | 81.3 -> 82.5 (+1.5 %) | 25.23 -> 25.15 (-0.3 %) |

The code as kept, one pass: `xtx-xt-4x262k` greedy 107.5 tok/s, sampled 93.9, four requests 35.9, a ~256k-token
conversation read in 111 s (13/13 answers, then 96.0 and 101.6 tok/s); NVFP4 `xtx-xt` greedy 93.8, sampled 82.5, four
requests 24.5. The four agents above on the night's final code: the same scores, the cold reads in 445 s, then
29.6-31.6 tok/s each decoding together and 95.1 alone at 259k.

**Dropped:**

- Rank 0's sampled tokens through the host all-reduce instead of RCCL broadcasts: one request -0.3 % (EXL3) and -0.2 %
  (NVFP4), four requests +2.2 % on EXL3 but -0.5 % on NVFP4 (+0.2 % for the plain decode step only): within the noise
  of that test.
- A RAM cache of the PLE rows (512 MiB per rank; the disk backend reads every row with O_DIRECT, since the 30.4 GiB
  table does not stay in the page cache: a buffered read took ~70 us a row). A fill of 4 tokens (64 rows, 16 hash
  heads) took 415 us alone in a microbenchmark, 500-560 with both ranks reading, 0.84-0.90 ms in serving at 4 rows (a
  pread pool of 32 threads instead of io_uring: 360 us). The cache took the fill at four requests 0.88 -> 0.57 ms, and
  decode nothing (one request +0.0 %, four 34.7 -> 34.3 tok/s; NVFP4 +0.1 % and 0.0 %). The fill is not on the step's
  critical path: the 1.6 ms PLE waits a trace shows (the median of runs of consecutive steps, 40 % of the steps, 0.68 ms
  a step on average, in the 2-row steps) are the tracer's doing (`hipGraphLaunch` held the host 1.3-1.9 ms under it; the launch takes 0.05 ms
  without). A fill on a helper thread from the start of the dispatch: one request +0.2 %, four +0.5 %;
  `ROC_ACTIVE_WAIT_TIMEOUT=5000` -0.1 %, a 0.5 ms GIL switch interval +0.1 %.
- Bit-exact int8 tiles for the uneven split at 2-4 rows (only BLOCK_N is free; a 4-wide tile for the GDN in_proj took
  3-11 % less per call cold): one request -0.3 % (EXL3) and -0.2 % (NVFP4), four +0.5 % and +1.6 % (within that test's noise). K blocks of 512
  are faster (forward pass -1.5 / -2.6 / -2.9 % at 2 / 3 / 4 rows, -2.3 % at four requests, 34.0 -> 34.8 tok/s each)
  but changed 6 of 14 greedy answers: opt-in (`FREETOKEN_INT8_TP_TILES=1`).
- `hc_silu` and SiLU-and-mul computed inside the consuming GEMV: 87.3 -> 78.4 tok/s (-10 %), forward +8 to +15 %
  (likely every program recomputing the activation of the whole row it reads, 10,240 programs for the up projection;
  not profiled).
- Grouping the verify rows that share an expert in one EXL3 GEMV (each tile decoded once for up to four routes,
  bit-identical): rank 0's shapes 104 -> 51 us (gate|up) and 54 -> 30 us (down) in a microbenchmark that called the
  same 22 experts over and over, which then sat in the Infinity Cache; as a step reads them, 7.95-8.09 ms for its
  expert GEMVs with or without the grouping; in serving the forward pass 26.4 -> 26.8 ms at 4 rows, EXL3 on `xtx`
  -1.5 %; NVFP4 grouped slower in 17 of 18 shapes, by up to 63 %.
- The MTP cost table measured again (`FREETOKEN_SPEC_TIMING`, GPU ms per step at 2 / 3 / 4 rows, one request): EXL3
  `xtx-xt-4x262k` 24.3 / 26.2 / 30.8, NVFP4 `xtx-xt` (`--hybrid`) 25.2 / 27.5 / 32.9, against 25.3 / 30.7 / 35.5 in
  `spec_decode.py`. With the measured table: EXL3 85.8 -> 86.4 tok/s, NVFP4 80.8 -> 81.6, within the noise (the depth
  already ran 3-4 rows most of the time, 1202 + 1465 of 3300 steps). On one card (`xtx`, `--hybrid`) the depth stays at 2 rows (4593 of 4593
  steps), and forcing 3 or 4 rows was slower (NVFP4 50.6 / 44.5 tok/s, EXL3 47.4 / 40.4, against 56.1 and 52.8 at 2
  rows).
- `num_stages` 1-4 on the decode GEMVs, the router's top-k in one packed int64 reduction (~0.5 us a call saved), several
  hidden indices per program of the fused mix: nothing beyond the ~2 % spread of the cold timings. Run-to-run noise,
  the same code in two sessions: one request +-0.1 %, four requests +-1 %.
- Verifying drafts with three or four requests (`FREETOKEN_SPEC_BS_MAX=4`): four requests 26.3 tok/s each against
  35.35. The depth, costed for one request, picks 4 rows for each (a forward pass of 94 ms against 27 for one row each,
  ~2.55 tokens kept per request and step; the only 2-row step seen cost 64 ms); greedy answers of four at once changed
  in 3 of 12.
- MTP drafts over part of the vocabulary (the draft's argmax over 38-75k frequent token ids): the head and the chained
  guesses 1.36 -> 1.0-1.07 and 2.25 -> 1.5-1.65 ms of GPU time at 4 rows, but fewer drafts kept (greedy 103.7 against
  103.5 and 104.1 tok/s with 75k and 52k ids) and the copied LM-head rows (~92 MiB a card with 75k ids) came off the
  expert cache: four requests 35.9 -> 34.8 tok/s (one pass each, -3 %; forward pass +2.8 %). A first set built from
  code only missed 4.6 % of English prose tokens; with man pages, READMEs and word lists, 0.5-1.5 % of held-out ones.
- Narrower V tiles in the GDN recurrent kernel (the same bits): 1-3 us a call, ~0.25 % of a step (estimated), not run
  in serving.

## 26. The PLE fill on one card (2026-10-13)

Without the MTP head the scheduler overlaps its decode steps: the host launched step N+1, then waited for step N's
readback before filling N+1's PLE rows, while N+1's captured wait held the GPU, ~11 ms more a step on one GPU.
`FREETOKEN_PLE_SYNC=auto` takes launch-gating there (one GPU, no MTP head): NVFP4 `xtx --no-mtp` 26.6 -> 38.3 tok/s, the
same tokens. Two cards and the MTP head keep the wait-sync, 1.6-4.3 % faster in their A/B.

## 27. Agent turns: short prefills through the expert cache (2026-10-14)

An agent turn is a short prefill (a tool result of 100-3000 tokens on a cached conversation) and a short answer. In
NVFP4 `xtx-xt`'s depth sweep of 2026-10-12 the ~1k-token agent turn took 1.3 -> 2.1 s along the sweep (0.8-0.9 s at
every depth after the changes below: [benchmarks.md](benchmarks.md#depth-sweep-nvfp4)). On
`xtx-xt-4x262k` (EXL3 3.05 bpw) a turn of 128-334 new tokens took 0.77-0.82 s to its first token at 25k tokens of
context and 1.13-1.17 s at 150k, about as long as a turn of 1.2k tokens. In a rocprofv3 trace of those turns the 7900
XTX computed for 0.17-0.52 s of a ~0.9 s prefill and waited for the rest. Each prefill chunk streams every expert the
cache lacks into the two full-layer buffers (the 40 % the cache held are gathered device-side; the other ~15k of the 25k
layer-experts crossed PCIe, ~17 GB on the XTX by the slice sizes), whatever its length: at 128 tokens 62 % of the
layer-experts are routed to (71 % at 334, 82 % at 1.2k, 90 % at 3.1k). With the copies skipped (a measurement with wrong
answers) the same turns took 0.39-0.48 s. The bus itself was not the limit: 28.1-28.4 GB/s per card, by DMA or the
shader copy, alone or both cards at once, and the batched DMA of a layer's misses 26 GB/s; the shader copy instead of
the DMA gave nothing on short turns and cost 6-15 % from 1k tokens on (it takes compute units from the GEMMs).

What was tried, in order (each against the code without it, same session; answers compared token for token):

- **Only the routed misses, into the slot cache**, by decode's copy, then the prefill GEMMs reading each expert from its
  slot (the tiles are still built on expert ids, so the same bits): slower (1.2k tokens 0.88 -> 1.44 s). The copy no
  longer overlapped anything, since a layer's routing is known only when it runs, and the prefill's ~15k experts pushed
  the decode's working set out of the 11k-slot cache: the answer after the turn decoded slower too.
- **The experts a prefill brought in demoted** to the next victims once their GEMMs are queued: the decode after a turn
  became faster than before (the full-layer path also drops the 1024 slots its buffers borrow), short turns -10 to
  -22 %, 1-3k-token turns still slower.
- **The next layer's experts predicted and copied while this layer computes.** Layer L+1's router applied to layer L's
  MoE input, the union of each token's top-10 (its own top-k), recalls 79-84 % of the experts layer L+1 then routes to
  (88-91 % with the top-14, which predicted 14-27 % more experts, with 53-97 % more of them not routed to; those copies
  cost more than the misses they saved: short turns up to 6 % slower with the top-14 than with the top-10, 1-3 % slower
  with the top-8). They
  cross PCIe on a copy stream during layer L's GEMMs and layer L+1's attention; layer L+1 waits for that copy and
  fetches only what the prediction missed. A wrong prediction
  costs a copy, never a result: the GEMMs read only the experts the routing picked, all resident by then.
- **The slot bookkeeping in three kernels** (marks and hit stamps, LRU keys, the slots of the routed misses and of the
  predicted experts claimed together, one top-k over the cache per layer) instead of small torch ops (~74 more kernels
  a layer than a full-layer prefill in a trace) and up to five host syncs a layer: 7-10 % lost at 3k tokens before,
  2-4 % after. One host sync per layer remains (the DMA takes host pointer lists).

Kept as `FREETOKEN_PREFILL_CACHED_MAX`: on by default up to 1280 tokens for Qwen3.8-Flash-Next (the model that
predicts). Measured (with the top-14 prediction of the time) against the code without it on the
same image (greedy answers on 14 prompts and the answers of the agent conversations identical on every profile; time to
the first token of a turn, seconds; one conversation per profile):

| Profile | Context | 132-148 new tokens | 329-339 | 910-1046 | 2.7-3.2k |
|---|---|---|---|---|---|
| EXL3 3.05 `xtx-xt-4x262k` | 25k | 0.76-0.79 -> 0.50 | 0.76-0.78 -> 0.55-0.56 | 0.84-0.88 -> 0.76-0.82 | 1.46-1.54 -> 1.47-1.56 |
| EXL3 3.05 `xtx-xt-4x262k` | 173k | 1.13-1.23 -> 0.88-0.99 | 1.21-1.25 -> 1.01-1.03 | 1.29-1.33 -> 1.18-1.21 | 1.95-2.02 -> 1.96-2.02 |
| NVFP4 `xtx-xt` | 25k | 1.19-1.21 -> 0.77-0.80 | 1.20-1.22 -> 0.87-0.88 | 1.29-1.32 -> 1.10-1.15 | 1.75-1.84 -> 1.74-1.85 |
| EXL3 3.05 `xtx` | 25k | 1.50-1.51 -> 1.06-1.08 | 1.50 -> 1.10-1.19 | 1.54-1.55 -> 1.34-1.39 | 1.95-2.04 -> 1.95-2.04 |

On a 224k-token conversation (`xtx-xt-4x262k`, the same answers): turns of 142-360 tokens 1.31-1.43 -> 1.15-1.27 s,
1-3k-token turns unchanged, the cold read 95.9 / 96.2 s. Four agents at once on distinct 25k-token conversations (one
run each; batched answers differ from run to run, the code without it included): the median turn under the threshold
0.89 -> 0.77 s, the median decode 21.2 -> 23.3 tok/s per agent, the four conversations' summed turn time 447 -> 380 s.
The answer after the turn decodes faster too (EXL3 `xtx-xt-4x262k` at 25k: +0.5 to +1.9 tok/s over the 88-131 tokens
answered after the turns under the threshold); the cold read of 173k tokens is unchanged (71.4 / 71.6 s). Past 1.2-1.4k
tokens the turn is compute-bound and the full-layer path, which overlaps its copy with the previous layer, stays: there
the cache path was 2-4 % slower.

Under `--moe-strategy hybrid` it is on as well. There the cache contents decide which decode routes the CPU computes, so
the answers move with them, as they did before. With the cache path off (the answers of main: the same 9 of 9 on a
25k-token conversation on EXL3 `xtx`), that conversation gave other answers from its second turn on when the 14
greedy prompts had run before it in the same server. The CPU is not the less precise side. At the
model's sizes (hidden 2560, expert width 640, top-10, NVFP4 banks, 300 tokens), the relative error of one MoE output
against an fp64 reference: GPU decode kernel (bf16 between the steps) 3.9e-3, CPU (fp32 inside) 2.3e-3, 8 to 2 of the
10 routes on the CPU (two bf16 partial sums added) 3.3-4.0e-3; rounding the exact result to bf16 alone is 1.7e-3. The
CPU and GPU results differ from each other by 4.5e-3, which is what moves a greedy answer. Time to the first token of a
turn of 132-337 new tokens at 25k, path off -> on: NVFP4 `xtx-xt` 1.19-1.24 -> 0.78-0.89 s, EXL3 `xtx` 1.50-1.52 ->
1.05-1.18 s, NVFP4 `xtx` 2.32-2.34 -> 1.63-1.80 s.

**Then the tokenizer.** A short turn at 173k of context still took 0.93-1.03 s against 0.49-0.56 s at 25k. The GPU part
of a turn grows little with the context (the K/V staged from RAM: 0.1-0.2 s of it at 196k, measured with the K/V in VRAM
instead); the rest was on the host. The tokenizer worker encoded the whole conversation at every request: with the
model's tokenizer on one core of the 3970X, 41-47 ms at 24k tokens, 0.27-0.40 s at 174k, 0.36-0.51 s at 224k. An
agent's prompt extends its previous one, and a fast tokenizer encodes the text between two added tokens on its own,
so the tokens up to an added token depend only on the text up to it. The worker now keeps its last prompts, takes the
tokens of the longest shared prefix up to the last `<|im_start|>` inside it and encodes only the rest
(`FREETOKEN_TOKENIZE_PREFIX_CACHE`): 1.0-2.6 ms a turn. The same tokens: compared with the whole encoding on the 8
turns that reuse a prompt in an agent run (`FREETOKEN_TOKENIZE_PREFIX_CHECK=1`, no difference; prompts under 16k
characters, such as the greedy prompts, are encoded whole), and in tests on agent
conversations, edited and branched ones, and prompts cut at random places (inside a word, a multi-byte character, a
special token's text). That worker also detokenizes the running streams between two encodes, so with several agents
their streams waited for each encode too. Time to the first token on EXL3 3.05 `xtx-xt-4x262k` (one conversation each,
the same answers):

| Context | 132-360 new tokens | 910-1118 | 2.7-3.2k |
|---|---|---|---|
| 25k | 0.49-0.56 -> 0.42-0.51 | 0.74-0.80 -> 0.69-0.73 | 1.43-1.51 -> 1.36-1.45 |
| 173k | 0.93-1.03 -> 0.53-0.58 | 1.23-1.29 -> 0.81-0.84 | 1.91-1.98 -> 1.48-1.54 |
| 224k | 1.17-1.21 -> 0.58-0.70 | 1.45-1.57 -> 0.90-0.98 | 2.23-2.35 -> 1.60-1.73 |

(At 224k the earlier run had the mid step at 16 columns a program instead of 32, the same bits.)

What still grows with the context in a short turn is mostly on the GPU. With the K/V in RAM (`xtx-xt-4x262k`), each
prefill copied every page of the conversation to VRAM before each of the 12 attention layers: in kernel traces, 1.1 ms
a layer at 25k, 6.3-6.9 ms in a cold read's chunk at 164-180k (the trace of the 224k read stopped there), for a turn whose ~220 rows read 2048 tokens each. Those rows select 11-21 %
of the history's tokens but touch 40-66 % of its 64-token pages (21-58 % of the tokens and 73-95 % of the pages for
600-3200 rows). A prefill now copies only the K/V rows of the selected tokens, marked from the attention's own indices
with the attention kernel's mapping (`FREETOKEN_QSA_STAGE_SELECTED`): the same rows read, so the same bits (tested with
NaN in every row left out). At 224k, every page / the selected pages / the selected rows: 142-360-token turns 0.57-0.70
/ 0.52-0.66 / 0.49-0.62 s, 1.0-1.1k 0.90-0.98 / 0.88-0.94 / 0.84-0.89, 2.8-3.2k 1.61-1.74 / 1.59-1.73 / 1.56-1.70; the
same answers (greedy and agent conversation), and unchanged at 25k.

Where a short turn's time goes after that, counted per layer during an agent run at 25k with 64-token answers between
the turns: a turn of 131-232 rows routes ~220-290 distinct experts a layer, 61-73 % of them already cached; the rest
cross PCIe. For a 131-row turn that is 5275 expert copies, about 5.9 GB on the XTX and 3.9 GB on the XT (estimated
from the bank sizes), 0.15-0.23 s at 26 GB/s of a 0.34 s turn. Half of the predicted copies were for experts the next
layer did not route to (2441 of 4693 with each token's top-14): the top-10 is the default now (above). The two EXL3
prefill GEMMs also run with two pipeline stages (and 16-block groups for gate|up), the same bits: -5 to -8 % on gate|up
and -2 to -3 % on down in isolation on both cards. Both together, against the image of the previous commit: 132-337-token
turns 0.42-0.50 -> 0.39-0.47 s at 25k, 0.44-0.52 -> 0.43-0.50 at 173k, and with the launcher's arguments on the two
images 0.49-0.62 -> 0.46-0.59 at 224k (cold read 94.1 -> 92.2 s); 1-3k-token turns and the other cold reads unchanged;
the same answers.

Found on the way:

- **A hang, and the kernel behind it.** A rocprofv3 trace of a short turn after a 196k-token cold read hung both
  ranks: an all-reduce timed out after 60 s (the RCCL watchdog then stops the server). With a profiler or a tracer
  slowing the host, the cache path hung there in 7 of 8 runs; the code without it in none of 3 runs (24 turns); without
  instrumentation, 5 runs of that conversation ran clean. `rocgdb` on the two ranks at the hang: rank 1 inside the
  RCCL kernel; rank 0 with no kernel running, its compute queue stopped at a valid dispatch of the EXL3 mid kernel
  (between the two expert products) that was never launched, every packet before it complete. That kernel's 64-row
  tile version spilled 861-866 VGPRs, 2.7 KB of scratch per lane; the dispatch waiting for a scratch grant fits what
  the queue showed (not proven: the runtime has no symbols). The same kernel ran in every EXL3 prefill before, the
  full-layer path included. It now takes the Hadamard 32 columns at a time, 32 rows and 4 warps a program
  (`FREETOKEN_EXL3_MID_COLS`): the same bits (each output is one dot of a row with one column), 572 B of scratch,
  1.7-3.3x faster alone (7900 XTX: 1394 -> 826 us for a 4096-token block, 416 -> 125 us for 222 tokens); the cold read
  of 173k tokens 71.4 -> 69.8 s. 6 runs of the same instrumented test with it (with 32 columns, and an earlier 16-column
  version at 264 B), 24 of 24 turns, no hang. 8 or 16 HIP hardware queues (`GPU_MAX_HW_QUEUES`) also avoided it,
  which only moves the kernel to another queue.
- **The JIT modules were rebuilt at every server start.** tvm-ffi builds them under `~/.cache/tvm-ffi`, outside the
  per-image cache volume: the first request after a start took ~10 s, and the first long prefill 1.5-5.6 s more. The
  image and `serve.sh` now set `TVM_FFI_CACHE_DIR` in the volume: first request 1.3-1.9 s.
- **That exposed a race in the batched-DMA probe**: it filled its target on one stream and copied on another without
  ordering them, and the seconds of compilation used to hide it. With the module loaded from the cache the probe failed
  at random, and that rank fell back to one copy per expert: full-layer short prefills ~10 % slower. Fixed (the copy
  waits for the fill), and a failed mode is now logged.

All of it against the `main` before (time to the first token at 25k of context, arms alternated, 9/9 answers
identical): 130-340-token turns NVFP4 `xtx-xt-4x262k` (3 x 262k pool) 1.22-1.24 -> 0.58-0.70 s and EXL3 3.05 bpw
0.86-0.89 -> 0.40-0.48 s, ~1k-token turns 1.33-1.34 -> 0.93-0.98 s and 0.94-0.99 -> 0.69-0.74 s, 3k-token turns -2 to
-8 %; decode unchanged (-2 to +4 %). At 173k / 224k on EXL3 3.05 bpw: 1.13-1.25 -> 0.43-0.50 s and 1.31-1.43 ->
0.46-0.59 s. The tokenizer's prompt prefix: ~0.5 s -> 1-3 ms at 224k.

## 28. Upstream up to 9b68e00 (2026-10-16)

Five commits cherry-picked, then the rest merged. Upstream had rewritten the files this tree's `--hybrid` lives in: its
CPU MoE executor split into weight formats and GPU sync backends (with HIP memops of its own), its hybrid ensure kernel
now splitting the routes (what this tree's split kernel did), and the expert cache cut into slot pools. The port kept
upstream's structure and moved this tree's pieces onto it: the EXL3 CPU experts behind a whole-task hook of the format
interface, the publish / merge kernels on upstream's task-word handshake (until then they counted step numbers in per-(layer,
batch) slots; now two pinned words, rung and reset by one lane:
a review of the port found that a reset repeated by every thread could make the coordinator run a step twice), the
prefill through the cache gated to one slot pool of at least two layers of experts. transformers 5.18 rounds a few
values of its YaRN reference up to two ulps away from 5.16: the test now allows that, the engine's rows are unchanged.
Upstream's fix of the Triton 3.8 histogram bug (a staged align, `0bca88f`) was left out: `moe_align.py` here has no such
compare. The image took transformers 5.18 (the config, the chat-template tokens, tool calls, a ~105k-token text and the image
preprocessing read the same as with 5.16, bit for bit), flashlib 0.4.0 and numpy 2.5.3. Against the build before the
merge (`xtx-xt-4x262k`, NVFP4 with three 262k contexts and EXL3 3.05 bpw with four): greedy with the MTP head 14/14 and
a 25k-token agent conversation 9/9, the same answers on both; decode per turn -0.8 to +0.9 %; agent-turn time to the
first token 0.59-1.69 s against 0.59-1.66 (NVFP4), 0.40-1.46 against 0.40-1.45 (EXL3); cold reads of 36k / 46k tokens
2375 / 2512 tok/s against 2387 / 2525 (NVFP4), 2565 / 2680 against 2552 / 2661 (EXL3); four 20k-token requests decoding
together (NVFP4) 29.0-29.9 tok/s each against 28.9-29.9; a 259,728-token prompt read at 2338 tok/s, 400 tokens at
74.7 tok/s. One card without `--hybrid`: greedy 14/14 the same. `--hybrid` was not compared: two runs of the build
before the merge already gave different greedy answers (7 of 14 the same).

## 29. Three and four requests, and cold reads (2026-10-16)

Decode at three and four requests (NVFP4 `xtx-xt-4x262k` 3 x 262k, 20k-token conversations decoding together,
`FT_STATS_EVERY` + `FT_MOE_STATS`): a step takes 26-29 ms at three and 31-35 ms at four, the GPU busy 98-99 % of it;
33-35 experts are active a layer, 2-4.6 of them missing the cache (8-13 %), each copied across PCIe in ~55 us: ~9 ms of
a four-request step by that count (misses x 55 us, not timed apart), its largest part. The PLE fill costs 0.9 ms a step
(rows read with O_DIRECT, no RAM cache); launch-gating instead of wait-sync -3 %; the side-stream miss copy
(`FREETOKEN_MOE_COPY_OVERLAP`) +0.7 %. Prefetching layer L+1's predicted experts on a side stream while layer L computes
cut the misses by 42 % but made the step 20 % longer at four requests and 2.2x at one (probably the fork and join edges
inside the replayed graphs, not measured apart; a narrower copy grid was slower still): dropped. The sparse attention
reads its 2048 selected rows a request from the host K/V each step, 66-81 % of them the same as the step before: a cache
that kept them in VRAM per request and layer gave the same bits and steps 0.6-3.5 % shorter at three or four requests,
0.8-1.7 % longer for one (the VRAM it took from the expert cache): not kept, too little for ~440 lines of code. A kernel
trace of these steps lost 37 % of its records in whole chunks of dispatches
([testing.md](testing.md#micro-benchmarks-rdna3bench)).

Cold reads on NVFP4 `xtx-xt-4x262k` (a kernel trace of 16k-token chunks on the 7900 XTX, busy 98 % of the time inside
the reads): the NVFP4 expert GEMMs 37 % of the GPU time, the RCCL all-reduces 17 % (7.9 ms for 80 MiB when both ranks
arrive together, ~10 GB/s: the cards have no peer access and stage through host memory), the sparse attention 11 %,
hipBLASLt's dense GEMMs 13 %, the indexer 4.5 %, strided copies of the GatedDeltaNet q / k / v 3.5 % (gone with
`FREETOKEN_GDN_CONV_ROWS`). A many-block all-reduce through shared host memory, pipelined in pieces so both PCIe
directions work, gave RCCL's bits but took 9.0 ms: dropped. The sparse attention reads each query row's 2048 selected
rows apart; sharing them between neighbouring rows would change the sums' order.

The NVFP4 prefill MoE ran 4096 tokens at a time since the 16k-token chunks (section 7), when the memory was short at
depth. On two cards an 8192-token block reads 8 % faster (NVFP4 `xtx-xt-4x262k`: 98k tokens 43.4 -> 40.2 s, 245k 112.6
-> 103.7 s) and 16384 13 % (38.7 and 99.9 s); an expert gets ~160 / ~320 rows a block instead of ~80 on average. Every
tile keeps the 32-byte K step, so no bit changes. 16384 took the XT's VRAM peak of a 255k-token read from 19,146 to
19,806 MiB (0.65 GiB left), 8192 to 19,346: `xtx-xt` and `xtx-xt-4x262k` take 8192. In a one-layer kernel benchmark
(random routing, the XTX's slice), the gate_up GEMM took 1.53 / 1.51 / 1.15 ms per 1k tokens at 4096 / 8192 /
16384-token blocks and the down GEMM 1.09 / 0.85 / 0.79; gate_up's 128-row tiles are on average 62 % full at 4096 and
8192 tokens (80 or 160 rows an expert) and 83 % at 16384, which fits its times (not measured apart). A 12288-token
block, the fastest per token there (gate_up 1.11 ms per 1k), read 98k / 116k tokens in 40.5 / 47.1 s, as 8192 did (a
16k-token chunk also runs a 4096-token block there; its share was not measured apart). Two variants of the GEMM with the
same values were slower and dropped: the E2M1 codes decoded by bit arithmetic instead of the 16-entry table (+17 to +23
%), and the activations loaded as one contiguous tile and split into even / odd columns in registers (gate_up up to
2.3x).

With the token-major GatedDeltaNet conv, the NVFP4 MoE in 8192-token blocks (NVFP4) and two pipeline stages in the
EXL3 prefill GEMMs (EXL3), against the `main` before (the same texts, arms alternated): NVFP4 `xtx-xt-4x262k` (3 x 262k pool) 98k tokens 44.8-44.9 -> 40.2-40.3 s, 116k
52.8 -> 46.8-46.9 s (+11 to +13 %); EXL3 3.05 bpw 98k 40.2 -> 38.2 s, 116k 47.0-47.1 -> 44.3-45.5 s (+3 to +6 %).

## 30. A rank killed by the host's OOM killer (2026-10-17)

Three times in a morning (07:26, 08:16, 09:55) the host's 125.6 GiB filled up (no swap) and the kernel's OOM killer took
a rank, the largest process (52 GiB of RSS, the other rank 43 GiB; rank 0 the second time), while 86-90 `MainThread`
processes (Node.js; 63-64 of them one burst) held 13-14 GiB beside the desktop. Rank 1 kept its 18.7 GiB on the 7900 XT
and looped on `TCPStore ... Broken pipe`; the port no longer answered, but the container stayed up, its service stayed
active, and stopping it ran into the 30 s timeout. The logs went with the container; the cause found in the code and
reproduced on the CPU: on a worker's death the API server sent itself a SIGTERM, and uvicorn's graceful stop (0.54,
`timeout_graceful_shutdown=None`) waits for open connections first. A stream to a dead backend only sends keepalives, so
the lifespan shutdown that terminates the workers never ran. The server now stops the workers itself and exits with code
1 (a test with an open stream and a worker ignoring SIGTERM: no exit in 60 s before, exit 1 after; live, rank 0 killed
under a stream: the container exited 37 s later, both cards freed, `llm.service` restarted it 5 s after), and `serve.sh`
gives the container `--oom-score-adj -999`. What filled the RAM, from the kernel's task dumps of these events: a burst
of 63-64 Node.js processes, consecutive pids started together, 11.6-13.8 GiB, under an `npm exec jest` the first time
(Jest's default pool is one worker per core but one: 63 on the 64 threads); the later dumps show the same burst, its
command not named. Five more events the same day (bursts of 63-66 workers, 12.2-17.3 GiB as the dumps went on, two of
them under `timeout ... | grep | head` and `timeout ... | tail` pipelines) filled the RAM again: with `--oom-score-adj
-999` the kernel killed browsers, an editor's helper process, a VPN window and a command-line tool instead, and the
server kept serving.

## 31. Short agent turns (2026-10-17 and 18)

Measured on `xtx-xt-4x262k` through the launcher's arguments (NVFP4 with a 3 x 262k pool, EXL3 3.05 bpw), arms
alternated, each on a fresh server. The workloads: an agent conversation (a 34k-token document, then 9 questions of
~200-250 new tokens, each after a 200-token greedy answer), 9 one-word turns of ~20-30 new tokens on a 26k-token
conversation, 15 greedy prompts; their answers were identical to the build before on every arm.

**Where a short turn goes.** A kernel trace of the agent turns (NVFP4, rank 0): ~4,020 kernels a turn, the GPU busy
80-83 % of its 400-500 ms, ~1,700 gaps over 10 us adding to 80-100 ms, 14-23 ms of which a copy kernel on another queue
covers; the routed experts' GEMMs 100-160 ms, the missing experts' copies on the compute stream 34-65 ms, the int8
weights' dequantization 26-28 ms, hipBLASLt 16-23 ms. PyTorch's sync debug mode (`torch.cuda.set_sync_debug_mode`)
found the host waiting on the GPU ~83 times a forward: 36 in the GDN prefill conv, which read the longest request back
(`.item()`) in every GDN layer, and ~47 where the predicted experts' copy builds the copy engine's host pointer lists.

**Kept, the same bits:**
- The GDN conv takes the longest request from the host bounds the metadata already has: NVFP4 agent turns (turns 2-9)
  0.447-0.448 -> 0.415-0.416 s (two starts), one-word turns 0.394 -> 0.350 s.
- NVFP4 prefill tiles for a few rows an expert (`FREETOKEN_NVFP4_PREFILL_TUNED`): the tiles were swept for chunks of
  thousands of tokens (64-row tiles at 8 warps above 64 tokens, the shipped 16-row tile at 8 warps and 4 stages below),
  where a 250-token turn gives an expert ~5 rows. 4-warp tiles with the same K step, compared bit for bit with the tiles
  they replace on both cards at 22 sizes from 1 to 1537 tokens (and by `rdna3/tests/moe_block_check.py`): one layer's
  gate_up / down 5-13x faster at 32-64 tokens, 1.7-2.5x at 128-512, 1.4-1.8x at 768-1536, within 9 % from 2048 (left as
  they were). With the GDN fix: agent turns 0.448 -> 0.398-0.399 s, one-word turns 0.394 -> 0.227 s; the first use of a
  new tile compiles it (1.3-2.5 s, once per image).
- EXL3: 16-row tiles instead of 32 up to 512 tokens (the whole MoE block 11-19 % faster at 32-512 tokens on both cards,
  slower from 1024; bit-identical): with the GDN fix, agent turns 0.328 -> 0.287 s, the first turn 1.18-1.21 -> 1.13 s,
  one-word turns 0.230 -> 0.218 s.
- Decode (the agent passes' decode speeds within 0.6 tok/s), four requests (NVFP4 35.0-35.7 tok/s each, EXL3 37.3-37.5)
  and a 133k-token cold read (NVFP4 56.3-56.5 s, EXL3 53.3-53.5 s): unchanged.
- Through the launcher's two entries with an image built from the tree (fresh servers, the image before against this
  one): the 15 greedy prompts, the agent conversation, the one-word turns and a 256,393-token prompt answered
  identically; that prompt read in 108.5 / 108.1 s on EXL3 (2,363 / 2,373 tok/s) and decoded at 93.6 tok/s on both;
  NVFP4 114.3 / 113.8 s (2,242 / 2,254 tok/s; 118.6 s on the new image's first start, still compiling), decoded at 85.5
  / 82.8-85.8 tok/s (after another workload on each start). The first start of a new image compiles each new tile once
  (1.3-2.5 s on the turns that first use it). Three agent conversations at once (25k-token documents, 9 turns each,
  NVFP4, two passes an image): the turns' median time to the first token 0.481-0.502 -> 0.426-0.427 s, the first reads
  and the decode as before (once the new image's tiles had compiled: in its first pass the last of the three documents
  was read after 43 s against 34-35).
  One card (`xtx`, EXL3 3.05 bpw, 131k, two starts an image): the same answers, the agent turns unchanged (the turns
  there wait on the experts crossing PCIe), the one-word turns 0.281-0.283 -> 0.264-0.267 s.

**Dropped:**
- The predicted experts through the shader copy (device indices, no host sync) instead of the copy engine: agent turns
  0.427-0.436 s against 0.401 without it (three passes of 9 turns each): slower.
- The missing experts of a short prefill copied on a side stream while the shared expert runs (eager, no captured
  graph): agent turns 0.398 s against 0.404-0.407 (-2 %), one-word turns 0.223-0.227 against 0.235-0.239 (-5 %), the
  same answers, but every decode after it slower: 4-6 % for one request, 23.2-23.5 tok/s each for four instead of
  35.0-35.2.
  The cause was not found (`GPU_MAX_HW_QUEUES=8` changes nothing, with or without it; the decode graphs are captured at
  start either way). On the prefill copy stream instead, kept (section 32).
- The int8 dense weights dequantized for a prefill by a Triton kernel instead of torch's mixed-dtype multiply (the same
  bits; 4.5-7.7x faster on the weights of 4M elements or more): agent turns as before, one-word turns 0.246 s with it
  against 0.240 without, a 133k-token cold read at 2378 tok/s (2368-2369 before): the GPU ran them while it waited
  anyway.
- Decode, a kernel trace of one-request steps (MTP verify, 4 rows): 1,560 kernels, ~24 ms traced, 22 % of it between
  kernels; the int8 dense GEMVs 7.2 ms, the routed experts' GEMVs 2.7 ms and their copies 2.2 ms, the host all-reduces
  1.6 ms. The HIP runtime's settings against the gap between dependent kernels (a graph of 1,000 tiny kernels: 2.9-3.3
  us a kernel): `DEBUG_CLR_AQL_BARRIER_OPT`, `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING`, `DEBUG_HIP_GRAPH_BATCH_SIZE`,
  `ROC_SYSTEM_SCOPE_SIGNAL`, `GPU_FLUSH_ON_EXECUTION`, `HIP_FORCE_DEV_KERNARG` change nothing,
  `DEBUG_HIP_GRAPH_CLASSIC_PATH=1` and `ROC_USE_FGS_KERNARG=1` lengthen it.
- The missing experts' copy in the same launch as the shared expert's gate_up GEMV, so that the PCIe copy and the GEMV
  overlap without the fork and join that slowed the side-stream copy: the copy rewritten in Triton moves 24-27 GB/s
  alone (the C++ kernel 25-28), but the launch must keep the GEMV's single warp (its bits change at 2 or 4 warps), where
  the copy is slower: 1-5 us saved a layer with 0-1 misses, up to 12 us lost with 2-5.
- The GDN gated norm inside the recurrent kernel: the kernel splits a head's 128 value columns over 4 programs and the
  norm needs all of them; one program per head spills at one warp and more warps reorder the sums over K. The conv
  inside it: its state is shared by the value heads of a key head, written by one program while others read it.
- Cold reads: overlapping one half of a chunk's all-reduce with the other half's compute first needs the dense GEMMs to
  keep their bits on fewer rows; hipBLASLt gives other bits for the shared expert's gate_up (704 x 2560) at 8192 rows
  and the hyper-connection's down projection (336 x 10240) at 4096 (29 of 32 shape and split pairs identical).
- The host side of a short prefill, measured with a forward timed on the host and then synchronized: the host finishes
  queuing a 30-280-token prefill only 0.1-8 ms before the GPU finishes it (a 16k-token chunk 170 ms before), so the host
  paces these prefills. Under cProfile (inflated times, 9 one-word turns): ~1,500 Triton launches a prefill took the
  largest share, about a third of it the AMD backend's specialization of every tensor argument at each launch
  (`get_tensor_specialization`, `is_within_2gb`, active while `AMDGCN_USE_BUFFER_OPS` is on); the ~47 `.cpu()` syncs of
  the predicted experts' copy plan, `torch.topk` (the prediction and the victim candidates, neither of which syncs on
  its own: 11 and 39 us of host time measured apart) and `F.linear` (hipBLASLt, ~44 us of host time a call) the rest.
  Measured apart, a Triton launch costs 25 us of host time, 3 us of which a leaner version of that specialization (the
  same keys) saves: ~4.5 ms of a short prefill, not kept. The CPU ran the `powersave` governor (`amd-pstate-epp`,
  `balance_performance`); its energy preference set to `performance` shortens the one-word turns by 10 % (section 32).
  Without the buffer ops (`AMDGCN_USE_BUFFER_OPS=0`, which drops that specialization and compiles every kernel without
  them; the same answers): short turns as before, decode 2.5-3 % slower for one request, a 133k-token cold read 85.9 s
  against 56.4.
- A short prefill's all-reduces on the host path instead of RCCL (`FREETOKEN_HOST_ALLREDUCE_MAX` at 1 and 4 MiB instead
  of 256 KiB, so that 200-800-token messages take it; the same answers): agent turns, one-word turns, a 133k-token cold
  read and decode as before (RCCL's ~230 us a call there were not on the turn's critical path).
- More VRAM for the expert cache from fewer Triton modules: 145 (7900 XTX) and 179 (7900 XT) distinct Triton kernels ran
  in a session (load, prefill, decode), all in use, at 2 MiB each (section 21).

## 32. Streams, queues and the GDN chain (2026-10-18)

The dropped leads of section 31 measured again, on NVFP4 `xtx-xt-4x262k` with the launcher's arguments, each arm a
fresh server on the image of section 31 with the changed files mounted: 15 greedy prompts, the agent conversation, the
one-word turns, three agent conversations at once, then one-request decode, a 133k-token cold read and four requests
decoding together (some arms with `FT_STATS_EVERY=50` and `FT_MOE_STATS=1`: the GPU time of each decode step, the
expert misses). Every arm gave the 15 greedy answers of the build without its change, except the first version of
the conv prototype below.

**A short prefill's fix-up copy overlapping the shared expert, on the prefill copy stream (kept,
`FREETOKEN_PREFILL_COPY_OVERLAP`).** Section 31 dropped it on a side stream of its own for a slower decode afterwards.
That slowdown is real but came only in the runs without the step statistics: four requests 22.7-23.5 tok/s each (three
runs, one with `GPU_MAX_HW_QUEUES=8`) against 34.4-35.7 in every run without the change, three agents decoding at 27.5
tok/s against 32.6, one agent's turns slowing from 30 to 20 tok/s over the conversation; with `FT_STATS_EVERY=50` (a
device synchronize every 50 decode steps), 34.2 and 35.6 (two runs). The cause was not found: a single-card
micro-benchmark (a graph of 1,800 tiny kernels replayed after 6,000 fork / join pairs around host copies on a side
stream, with and without device-wide synchronizes) barely slowed (at most 3 %, on the 7900 XT after 6,000). The same
copy on the prefill copy stream, which already carries the predicted experts (the next layer's prefetch then queues
behind it): four requests 35.4-35.5, three agents 31.5-33.4 tok/s, turns that do not slow, in two runs; one-word turns
0.239 -> 0.225-0.228 s (-5 %), agent turns (2-9) 0.407 -> 0.398-0.399 s (-2 %). EXL3 3.05 bpw, four runs against two:
agent turns 0.286 -> 0.274 s, one-word turns 0.225 -> 0.218 s, three agents' median turn 0.307 -> 0.286 s, but the
decode after them slower in every run (one request 93.4 -> 91.7 tok/s on average, four 37.2-37.3 -> 36.6-37.1 each; two
of the four runs with a host synchronize of the copy stream at each prefill, 36.8 and 37.1, not clearly better): for an
agent turn of a few hundred tokens a net loss, so the switch defaults to NVFP4 experts decoded on the GPU (`--hybrid`
was not measured); that default, through the tree's files, gave one-word turns of 0.219 s. The ~256k-token prompt of
section 31 through either checkpoint gave the same answer as there, read in 113.6 s (NVFP4) and 108.4 s (EXL3).

**The CPU's energy preference.** The host paces short prefills (section 31), and the reference machine's CPU (Ryzen
Threadripper 3970X, `amd-pstate` in active mode) ran the `powersave` governor with the energy preference
`balance_performance`. The same image and workload under each setting, two runs each: with the preference at
`performance` (under either governor, `performance` or `powersave`), one-word turns 0.240-0.242 -> 0.216-0.217 s
(-10 %), agent turns (2-9) 0.408-0.410 -> 0.403-0.404 s, three agents' median turn 0.403-0.405 -> 0.395-0.397 s; the
decode at four requests 34.4 -> 35.5-35.7 tok/s each, within what other runs with the original setting gave that day
(34.4-35.7); a 133k-token cold read 56.4-56.5 s either way. The governor itself made no difference. The power the
preference costs at idle was not measured.

**Decode prefetch of the next layer's predicted experts, again (dropped).** The patch of section 29 on today's cache
(the router of layer L+1 on layer L's input, the absent experts copied on a side stream inside the replayed graphs):
with the top-10 a row, the misses at four requests 2.07 -> 1.34 a layer and at one request (4 verify rows) 2.16 ->
1.33, but a step's GPU time 29.1 -> 37.0 ms and 22.7 -> 32.8 ms; with the top-4, 1.30 and 1.63 misses, 29.9 and 24.4
ms. Each miss costs ~2.7 ms a step at four requests and ~4.3 at one (a fit of the step's GPU time over its misses,
48 layers x ~55 us), so the prefetch cost more than the misses it saved. Two causes, measured apart:
- The side stream shares a hardware queue: `GPU_MAX_HW_QUEUES=4` (HIP's default) and each rank already has five
  compute queues (KFD's `/sys/class/kfd/kfd/proc/<pid>/queues`). With it, even the prefill slowed, where the prefetch
  does not run (the speed workload's ~1k-token turns 0.68-0.78 -> 0.87-1.07 s; the cold read 56.7 -> 58.1 s with the
  top-10); with `GPU_MAX_HW_QUEUES=8` the prefill was back (0.67-0.79 s, 56.8-56.9 s) and the baseline unchanged (34.8
  tok/s at four).
- On a queue of its own the copy runs beside the compute and slows it: a copy kernel reading host memory holds CUs for
  the whole PCIe transfer. With 8 queues, top-10: 32.6 ms a step at four requests, 35.7 at one; top-4: 31.4 and 36.1.
The copy engine (SDMA) takes no CUs, but its addresses come from the host, which a replayed graph does not have for
experts the GPU picks. Fork / join edges themselves are cheap: a graph of 1,800 tiny kernels replays 0.10-0.24 ms
slower with 48 pairs and 0.26-0.39 ms with 96 (2-5 us a pair, the XTX the lower).

**The GDN decode chain.** Per GDN layer, in a graph at rank 0's shapes (9 key heads): the conv 3.1-3.4 us, the
recurrent kernel 13.3 us for a 4-row verify step (5.4 for one row), the gated norm 2.7-3.0 us: ~0.73 ms of a ~21 ms
verify forward over 36 layers. Two prototypes, each bit-exact against the kernels they replace over random inputs on
both cards and in serving (15/15: the prefetch alone and both together; the conv alone ran only in its first
version, below):
- The conv in the int8 in_proj GEMV's store (a channel's conv state belongs to one program there, unlike in the
  recurrent kernel where several programs read it).
- The recurrent kernel loading step t+1's inputs while step t computes: 16.8 -> 14.7 us a layer (7900 XTX) and 19.1 ->
  16.1 (7900 XT) at 4 rows, 6.7 -> 5.3 and 7.9 -> 5.9 at one, ~0.1 ms of a step.
Both together against neither (one run each, the step's GPU time fitted over its misses): -0.01 +- 0.33 ms at one
request, +0.59 +- 0.08 ms at four. Not kept.
A trap found on the way: the recurrent kernel gives other bits when its q / k / v rows are 9,270 elements apart (the
in_proj output) instead of 5,760 (the conv's own output), 41k-161k elements of its output and state in each of 6
random cases (Triton specializes a kernel on whether its integer arguments are multiples of 16; the variant built for
the other stride gives other bits, why was not looked into). The first version of the conv prototype passed its
bitwise test (which checked the conv's outputs) and changed 7 of 15 greedy answers. A fused kernel's test has to run
the kernel after it on the layout it hands over.

## 33. Short turns: the host waiting at every layer (2026-10-18 and 19)

Measured on `xtx-xt-4x262k` with the launcher's arguments, each arm a fresh server, the changed files mounted over the
image of section 32, arms alternated. The workloads: 15 greedy prompts; one-word turns (9 turns on a 34k-token
conversation, 40-90 tokens to read each); an agent conversation (a 45k-token document, then 9 turns of 500-750 tokens to
read, each after a 200-token greedy answer); one request decoding 512 tokens; four requests of ~8k tokens each decoding
together (the window where all four decode); cold reads of 164k and 214k tokens. Every arm gave the answers of the build
without its change (the greedy prompts, both conversations and the cold reads).

**Where a short turn's host time goes.** A wrapper around Triton's launch counted ~1,550 Triton launches a one-word turn
and ~78 ms of host time inside them (~50 us a launch; ~18 us for a small kernel in isolation). Launching faster (below)
gained little on NVFP4, so the host was not the bound: under cProfile, then py-spy (native stacks), the main thread of
rank 0 spent ~74 % of its samples (EXL3) waiting in the `.cpu()` of the predicted experts' copy plan, ~47 a turn, ~3 ms
each, and `torch.topk`, which cProfile showed at ~1 ms a call, took 50 us in isolation and was barely sampled (a
cProfile artefact). Each of those syncs emptied the GPU's queue, which the host then refilled at its launch pace.

**Kept, the same bits:**
- The copy plan read once the layer's expert GEMMs are queued (`FREETOKEN_PREFILL_PREFETCH_DEFER`): the plan goes to
  pinned memory with an event; the host waits on that event, by then usually passed, while the GPU still has the layer's
  GEMMs to run. EXL3 one-word turns 0.246 -> 0.220 s, agent turns 0.508 -> 0.494 s; NVFP4 0.263 -> 0.258 s, agent turns
  unchanged.
- A shorter launch path for every Triton kernel (`FREETOKEN_TRITON_FAST_LAUNCH`): the compiled kernel is kept under a
  key computed from what Triton's specialization reads, and later launches call its C launcher with the same arguments
  (empty launch hooks passed as none). A small kernel 17.4 -> 9.7 us of host time; a check mode runs Triton's binder at
  every launch and compares the kernels (clean through every NVFP4 workload, the two long reads included). EXL3 one-word
  turns 0.235 -> 0.214 s alone, 0.188-0.195 s with the deferred plan read; NVFP4 0.260 -> 0.255 s.
- The prefill's int8 dequantization in one Triton pass (`FREETOKEN_INT8_PREFILL_DEQUANT`), bit for bit `torch.mul`'s:
  EXL3 agent turns 0.495 -> 0.487 s, NVFP4 0.718 -> 0.713 s.
- With the deferred plan read, the EXL3 fix-up copy on the prefill copy stream (`FREETOKEN_PREFILL_COPY_OVERLAP`,
  section 32) no longer slows the decode after it (two runs each: one request 92.0 against 91.9-92.1 tok/s, four
  36.1-36.2 each): agent turns 0.487-0.488 -> 0.475-0.476 s, one-word turns 0.197-0.201 -> 0.191-0.192 s. `auto` now
  takes it with EXL3 too.

All four, the image of section 32 against its tree (one run each, the answers identical):

| | NVFP4 3 x 262k | EXL3 3.05 bpw |
|---|---|---|
| one-word turns | 0.261 -> 0.251 s | 0.243 -> 0.192 s |
| agent turns | 0.718 -> 0.717 s | 0.507 -> 0.477 s |
| one request, decode | 92.9 -> 93.2 tok/s | 91.9 -> 91.9 tok/s |
| four requests, each | 33.8 -> 34.0 tok/s | 36.1 -> 36.2 tok/s |

NVFP4's agent turns wait on the routed experts crossing PCIe (section 31), which none of this changes. Fully cold reads
(on a fresh server after the greedy prompts, two starts each): EXL3 164k tokens 66.8 s on the image, 66.7 s with these
four, 96k 37.5 and 37.4 s. The same 164k-token read after the four-request workload, one of whose prompts is its
beginning (9,856 tokens found in the cache): NVFP4 65.7-66.1 s in three runs (the image, these four, these four in the
check mode), EXL3 62.6 s with these four but 67.2 s on the image, a slow run without a cause found (with the NVFP4 read
of 23.4 s below, two slow reads among the night's ~40).

**Cold reads: the GatedDeltaNet output's all-reduce behind the next block (kept, `FREETOKEN_GDN_AR_OVERLAP`).** The
delta rule of a 16k-token chunk already runs in 4096-token blocks. A one-request chunk of whole blocks now runs each
block's gated norm (with the whole chunk's rows per program) and output projection as the block finishes, and starts its
all-reduce while the next block's delta rule runs. hipBLASLt keeps a row's bits across row counts for some shapes only:
the output projections (2560 x 3456 / 2688 on the two ranks with GDN, 2560 x 3328 / 2816 for attention) gave the whole
call's rows in 4096-row blocks of 8k-16k-row calls on both cards, but 2560 x 2688 and 2560 x 2816 not in 2048-row
blocks, and the shared expert's 704 x 2560 not even in 8192-row ones. So the first chunk of each size checks a block
against the whole call on random data, and the ranks keep the overlap only if all pass (one all-reduce of the verdict).
The same bits (greedy prompts and both cold reads identical). Two runs each, with the MoE overlap above: NVFP4 164k
tokens 66.9-67.0 -> 65.8-65.9 s, 96k 37.5 -> 37.0 s; EXL3 96k 35.0-35.1 -> 34.7 s, 164k 62.7 -> 62.1 s in one run (the
other took 67.5 s, two of its 16k-token chunks 10 and 8 s instead of 6, the slowdown seen twice before).

**The decode after the overlapped all-reduces.** A validation of the whole tree with the decode measured after the cold
reads (the overlap series had measured only reads) found four NVFP4 requests decoding at 22.7 tok/s each against 33.9:
the compute stream waits for RCCL's on the GPU, the mechanism of the next paragraph. A device synchronize at the end of
every prefill forward that ran such an all-reduce restored them (34.2) but lengthened the 164k-token read by 1.4 s (67.3
against 65.9 s: the host prepares each chunk while the GPU sits idle); one before the next decode step instead restored
them (34.0) and left the reads unchanged (65.9 s). EXL3's four requests had not slowed (36.5).

**Cold reads: the PLE rows read ahead (kept, `FREETOKEN_PLE_PREFILL_PREFETCH`).** The GPUs' busy percentage sampled at
20 Hz during a 164k-token read showed both cards idle for 0.9-1.4 s at the start of every 16k-token chunk, ~16 % of the
read. A prefill reads its tokens' per-layer-embedding rows from the checkpoint on the host, before the forward starts:
1.09-1.21 s per 16,384 tokens on each rank (each reads every head). While a chunk of a longer prompt computes, a thread
now reads the next chunk's rows (assumed of the same length, or the rest of the prompt) into the other pinned buffer
through a store of its own (the store's calls release the GIL); the next chunk takes them when its tokens are exactly
those, and every chunk of a long read did. The scheduler hands the whole prompt to each chunk for it. The same rows, the
same bits. Fully cold reads, two runs each: NVFP4 164k tokens 65.9-66.0 -> 56.7 s, 96k 37.0 -> 32.0 s, the 45k-token
document of the agent conversation 17.0 -> 15.3 s; EXL3 3.05 bpw 62.1 -> 53.4 s, 34.7 -> 30.1 s, 15.9 -> 14.3 s; short
turns and decode unchanged. Against the image of section 32, with the two all-reduce overlaps: NVFP4 reads 70.2 -> 56.7
s and 39.5 -> 32.0 s, EXL3 66.9 -> 53.4 s and 37.6 -> 30.1 s (-19 to -20 %). The slow reads above (two 16k-token chunks
taking 10 and 8 s instead of 6) fit a slower disk read for a while, which the read-ahead now hides; not verified.

**Short prefills: the PLE rows read on the thread too.** The same read takes 46-66 ms for an agent turn of 500-740
tokens (EXL3, both ranks reading at once) and 4-10 ms for a one-word turn of 40-94 tokens, before the forward. A
micro-benchmark of the row store on the checkpoint's table (9,600 random rows of 160 bytes, one process) took 36-44 ms
with io_uring at a queue depth of 64, no less at 128-1024, and the same with 64 threads of `pread`: ~250k random reads a
second, taken then for the disk's limit for this pattern (section 34: it was the store, one thread driving one io_uring
ring, and its 8 KiB reads of the rows across a page, which halve this disk's rate; a container without
`seccomp=unconfined` falls back to 16 `pread` threads, 53 ms). So the thread now also reads the current prefill's rows,
while the host launches the layers before the PLE layer (layer 2), and the lookup waits for them; an eager fill on the
host thread (a decode step without a graph) waits for the thread and drops what it read ahead. Two runs each, the same
answers: EXL3 one-word turns 0.199-0.202 -> 0.194 s, agent turns 0.477 -> 0.465-0.466 s, the 45k-token document 15.8 ->
14.1 s; NVFP4 (one run) 0.253 -> 0.243 s, 0.714 -> 0.694 s, 17.0 -> 15.1 s; decode unchanged.

**One rank reads the PLE rows (kept, `FREETOKEN_PLE_PREFILL_RANK0`).** Each rank read every head, the same rows,
from the same disk at the same time. Now only rank 0 reads a prefill's rows and broadcasts their bytes (~1.5 MB for a
600-token turn) at the lookup; the same bytes, the same answers, and the four requests after it did not slow (EXL3
36.2, NVFP4 34.1 tok/s each). One run each: EXL3 agent turns 0.466 -> 0.435 s, one-word turns 0.192 -> 0.188 s, the
45k-token document 14.1 -> 13.8 s; NVFP4 0.693 -> 0.662 s, 0.243 s either way, 15.1 -> 14.7 s.

**NVFP4: copy ahead only the experts several tokens predict (kept, `FREETOKEN_PREFILL_PREDICT_MIN_VOTES`).** Counted
in the plans, an NVFP4 agent turn of 500-750 tokens copies 8,400-10,000 predicted and ~1,600 missed experts on rank 0,
14.5-17 GiB at 1.46 MiB each over the turn's 0.65-0.70 s: PCIe is busy throughout, so an expert copied ahead that the
next layer does not route to costs the turn its transfer time. Keeping only the experts that at least 2 tokens predict
(the others go through the fix-up copy if routed; only copies, the same answers), two runs each: NVFP4 agent turns
0.663 -> 0.624-0.625 s, one-word turns 0.244-0.245 -> 0.228-0.229 s; at 3, 0.616 and 0.235-0.236 s. EXL3, whose turns
lean on the copies overlapping the compute, lost at 2 (0.435-0.436 -> 0.440-0.441 s, 0.191-0.193 -> 0.199-0.205 s): the
default takes 2 for NVFP4 only.

**The decode slowed by copies on another stream (cause narrowed, section 32).** The fix-up copy put back on a third
stream of its own (NVFP4): one request decoded at 88.4 tok/s after the turns against 92.9-93.0, the four requests after
long prefills unchanged (33.9). With a device synchronize after every prefill: 92.7. With a host synchronize of that
stream alone after every prefill: 92.9 and 33.9. With the compute stream waiting on it on the GPU (`wait_stream`) after
every prefill instead: 92.9 for one request but 22.3 tok/s each for four, the slowdown of section 32. So a cross-stream
wait on the GPU leaves the decode graph replayed after it slow until the host synchronizes the other stream; what in the
HIP runtime keeps that state was not found (its stream wait inserts a marker that depends on the other queue's command).

The NVFP4 read of 23.4 s: an arm read the agent conversation's 45k-token document in 23.4 s instead of ~18, two
16k-token chunks taking 10 and 7 s instead of 6 and 5, and decoded the answer at 87 tok/s instead of 93, around
midnight; the system journal shows nothing.

**Cold reads: the MoE all-reduce block by block (kept, `FREETOKEN_PREFILL_AR_OVERLAP`).** A 16k-token chunk's routed
experts already run in token blocks (8192 tokens with NVFP4, 4096 with EXL3) whose rows are independent. Each block now
finishes its rows (the fused epilogue, with the warps the whole chunk would take, since the gate's sum follows them) and
starts their all-reduce on RCCL's stream while the next block computes; the layer waits for all of them at its end.
Every element is the same epilogue, then the sum of the two ranks' values: the same bits (greedy prompts and both cold
reads identical). Two runs each, on a fresh server after the greedy prompts, nothing of either text cached: NVFP4 164k
tokens 70.1-70.2 -> 67.0-67.1 s, 96k 39.4-39.5 -> 37.6 s (-4.5 %); EXL3 66.6-66.7 -> 62.7-62.9 s and 37.4 -> 35.0-35.1 s
(-6 %).

**Cold reads: the indexer's scoring 16 rows at a time (kept, `FREETOKEN_QSA_SCORE_ROWS`).** The QSA indexer scores
every query row against every visible compressed key (a quarter of the tokens) in a program of its own: a [64 x 128]
x [128 x 16] dot a tile, its 4 heads padded to 16, the keys reloaded for every row; 47.3 ms a layer for a 16k-token
chunk 150k deep on the 7900 XTX, 12 ms at 30k (12 attention layers a chunk). A kernel for a prefill of one request
scores 16 rows a program, one [64 x 128] x [128 x 64] dot a tile for their 64 (row, head) pairs: 11.1 ms. A score
keeps its bits: the dot's K order is the same, and of three explicit orders for the sum of the 4 heads, (h0 + h2) + (h1
+ h3) is the one the padded reduction gives (the two others differed in ~14k and ~12k of ~1M scores). Bit for bit
against the one-row kernel from 70 to 16,384 rows and 0 to 150k deep on both cards; the same answers. Cold reads: NVFP4
164k tokens 56.0-56.2 -> 52.7-53.7 s, 96k 31.5-31.6 -> 30.5 s (two runs each); EXL3 52.6 -> 49.7 s and 29.5 -> 28.5 s
(one); short turns unchanged.

**Long agent turns.** Turns of ~2k tokens (beyond `FREETOKEN_PREFILL_CACHED_MAX`, they stream whole layers) took 1.19
s (NVFP4) and 0.89 s (EXL3); with the slot cache up to 4096 tokens, 1.17 and 0.90 s, the same answers: the threshold
stays.

**Dropped:** the row store's reads through the page cache instead of O_DIRECT (a micro-benchmark on the table: on text
not read before, 600-token turns 31-55 ms against 23-40 and 16k-token chunks 650-780 ms against 510-710; faster only on
rows already read, for RAM the experts and the K/V need); a deeper io_uring queue (above).

**The night's build against the image of section 32**, `xtx-xt-4x262k` with the launcher's arguments, two fresh
servers each, alternated, every answer identical (the greedy prompts, both conversations, the 164k and 96k-token
prompts, and with NVFP4 the four requests at once; with EXL3 two of those four differ between two starts of the image
itself as well, batching, so they are not compared):

| | NVFP4 3 x 262k | EXL3 3.05 bpw |
|---|---|---|
| one-word turns at 34k (40-90 tokens to read) | 0.256-0.261 -> 0.227-0.228 s | 0.237-0.243 -> 0.185-0.197 s |
| agent turns at 45k (500-750 tokens to read) | 0.718 -> 0.621-0.622 s | 0.509-0.512 -> 0.432-0.434 s |
| a 45k-token document, cold | 18.2 -> 14.5 s | 17.2 -> 13.6 s |
| a 96k-token prompt, cold | 39.5-39.6 -> 30.3-30.4 s | 37.5-37.6 -> 28.4-28.7 s |
| a 164k-token prompt, cold | 70.2-70.3 -> 52.7-52.8 s | 66.8-67.0 -> 49.5-49.9 s |
| one request, decode | 92.8-92.9 -> 93.3 tok/s | 91.2-91.7 -> 91.7-92.1 tok/s |
| four requests, each | 33.8-33.9 -> 33.8-34.0 tok/s | 35.9-36.2 -> 36.0 tok/s |

One card (`xtx`, EXL3 3.05 bpw, 131k, one request at a time; the launcher's third entry), two starts each, the same
answers: one-word turns 0.408-0.411 -> 0.388 s, agent turns 1.070-1.074 -> 1.009-1.010 s, the 45k-token document 24.6
-> 23.4 s, the 96k-token prompt 53.4 -> 50.6-50.7 s, decode 51.3-51.6 -> 52.2-52.4 tok/s (there the all-reduce and
rank-0 changes do not apply; measured before the indexer's 16-row scoring, not run on one card).

## 34. Disk reads on four rings, tail tiles, the input embedding in RAM (2026-10-19)

Measured on `xtx-xt-4x262k` with the launcher's arguments (NVFP4 and EXL3 3.05 bpw, both with the NVFP4 entry's 3 x 262k
pool, `--kv-reserve-tokens 787500`), each arm a fresh server, the changed files mounted over the image of section 33,
arms alternated, two runs each. The workloads: 13 greedy prompts; one-word turns on a 55k-token conversation; an agent
conversation (a 45k-token document, then 9 turns of ~520 tokens to read); one request decoding 512 tokens; four requests
decoding together; cold reads of 40k, 113k, 159k and 210k tokens. Every arm gave the answers of the image (the four
requests at once excepted, now and then in a run of either build: the load's timing). The final build below is the image
with the PLE rows on four rings and the tail tiles, then the PLE row cache; the input embedding in RAM came after it
(its own paragraph, measured against the final build). The figures are the final build's, the image against it, unless
stated.

**The PLE rows: the store, not the disk.** Section 33 took ~250k random reads a second for the disk's limit. A C
benchmark of `O_DIRECT` reads on the checkpoint's table (512 B or 4 KiB, the same) gave ~190k at 16 threads, 416k at 64,
490k at 128; with io_uring, one ring on one thread stayed at 240-290k whatever its depth (deeper was slower: 64 -> 256
entries, 33 -> 41 ms for 9,600 reads), while four rings on four threads read 9,600 rows in 19.5 ms. The engine's store
with four rings, though, still took ~40 ms: on this disk (the reference machine's NVMe, PCIe 3 x4), reads spanning two 4
KiB units halve the rate of the whole batch, whatever their share (all 4 KiB: 19.3 ms; 2.5 % of 8 KiB reads among them:
41.7 ms; 1 KiB reads at 512-byte offsets: 48 ms, at 1 KiB offsets: 19.0 ms), and the store read a row that crosses a
page as one 8 KiB read. Read as its two pages instead, those rows were still slow: the block layer merged the two
adjacent reads back (~750 merges in 7 batches); with another row's read between them, no merge. Kept
(`FREETOKEN_ROW_STORE_RINGS`, 4 rings, the second page deferred): 9,600 random rows NVFP4 42.1 -> 25.9 ms, EXL3 40.4 ->
20.7 ms, the bytes of the previous store. In serving (the rings alone, EXL3): agent turns 0.523-0.526 -> 0.494 s (one
ring on the new code 0.522), a 40k-token cold read 12.46-12.49 -> 12.09-12.11 s, longer reads within 1 %; NVFP4 agent
turns 0.741 -> 0.730 s with the tail tiles below (PCIe-bound: section 33's 14.5-17 GiB of expert copies a turn);
one-word turns within their spread (0.191-0.202 s between arms of one build), decode unchanged.

**Tail tiles.** An 8192-token NVFP4 block gives each expert ~160 rows, which the gate-up GEMM's 128-row tiles cover with
two tiles, the second mostly padding (section 29: 62 % full). Each expert's full 128-row tiles now run in one launch and
its remaining rows in 32-row tiles in a second (`moe_align_split` sorts the routes into both; the down GEMM, 64-row
tiles before, takes the same split): the same K order, so the same bits (`tests/moe/test_prefill_tail_tiles.py`, against
the one-launch tiles). One MoE block, this model's shapes: 20.3 -> 16.5 ms (XTX slice), 19.8 -> 16.6 ms (XT), 16.4 ->
15.1 ms with skewed routing. In serving (`FREETOKEN_NVFP4_PREFILL_TAIL_TILES`, with the rings): cold reads of 113k
tokens 36.2-36.3 -> 34.1-34.2 s, 159k 51.5-51.6 -> 48.6-48.8 s, 210k 68.7 -> 64.9-65.0 s, 40k 13.4 -> 12.4-12.5 s.
EXL3's prefill tiles are 32 rows (80 routes an expert in a 4096-token block): full 64-row tiles plus 32-row remainders
gave the gate-up GEMM 4.27 -> 3.74 ms (XTX) and 4.03 -> 3.67 ms (XT), the down GEMM nothing; the whole MoE block on 96
dumped 4096-token blocks 919 -> 884 ms (XTX) and 790 -> 762 ms (XT); kept for the gate-up from 3072 tokens
(`FREETOKEN_EXL3_PREFILL_TAIL_TILES`, the final build with it off -> on): cold reads of 113k / 159k / 210k tokens 33.8 /
48.1 / 64.2 -> 33.2-33.3 / 47.4-47.5 / 63.1-63.2 s. The image -> the final build, EXL3: 40k 12.5 -> 11.9 s, 113k
34.0-34.1 -> 33.2-33.3 s, 210k 64.4 -> 63.1-63.2 s.

**Through the depth sweep** (`rdna3/bench/depth_sweep.py`, a conversation grown to 260k with blocks of new text, median
of two passes, the image -> the final build without the PLE row cache below; PP of the new block in tok/s, a following
~1k-token agent turn in s; decode within 0.4 tok/s at every depth but EXL3's first, 93.8 -> 92.6):

| Depth | NVFP4 PP | NVFP4 agent turn | EXL3 PP | EXL3 agent turn |
|---:|---:|---:|---:|---:|
| 8.8k | 2653 -> 2820 | 0.63 -> 0.60 | 2809 -> 3059 | 0.50 -> 0.46 |
| 16.0k | 2635 -> 2953 | 0.65 -> 0.62 | 2941 -> 3219 | 0.52 -> 0.48 |
| 25.0k | 2689 -> 2979 | 0.67 -> 0.66 | 3000 -> 3313 | 0.52 -> 0.48 |
| 40.0k | 2948 -> 3297 | 0.59 -> 0.56 | 3124 -> 3446 | 0.52 -> 0.48 |
| 60.0k | 2851 -> 3093 | 0.63 -> 0.62 | 3074 -> 3321 | 0.53 -> 0.49 |
| 86.9k | 3081 -> 3279 | 0.62 -> 0.59 | 3196 -> 3416 | 0.53 -> 0.49 |
| 122.9k | 2949 -> 3148 | 0.63 -> 0.61 | 3145 -> 3325 | 0.54 -> 0.50 |
| 164.9k | 2964 -> 3165 | 0.64 -> 0.61 | 3137 -> 3295 | 0.55 -> 0.51 |
| 206.9k | 2902 -> 3091 | 0.65 -> 0.63 | 3062 -> 3217 | 0.55 -> 0.52 |
| 259.8k | 2871 -> 3028 | 0.66 -> 0.63 | 3010 -> 3138 | 0.54 -> 0.52 |

**One card** (`xtx`, EXL3 3.05 bpw, a 131k context, the launcher's one-card entry), the image -> the final build, two
runs each: the same answers (40 of 40), cold reads of 40k tokens 21.0-21.1 -> 20.5-20.6 s and 113k 59.1-59.2 ->
58.1-58.2 s; one-word turns 0.429-0.431 s, agent turns 1.119-1.121 s and decode 52.6-52.8 tok/s unchanged.

**Three agents at once**, the final build, NVFP4 with the 3 x 262k pool: three conversations sampled at 0.6 (a 30k-token
document, then tool outputs of 0.5-8k tokens and answers of up to 300 tokens, each restarted near 230k) for 25
minutes: 476 requests, no error, contexts up to 234k tokens; the container's memory 95.66 -> 95.81 GiB, VRAM steady
(XT 19,599 of 20,464 MiB, XTX 23,424 of 24,560); 20.5 GiB of the host's RAM left available. The same on EXL3 3.05
bpw (the same 3 x 262k pool): 595 requests, no error, contexts up to 237k, 73.25 -> 73.37 GiB, 43 GiB left available.

**Starts.** One start of the final build's EXL3 server crashed at its first request (an illegal memory access on the XT,
`sq_intr` in the kernel log, surfaced in the copy-plan code of the first prefill), like section 35's rare start fault;
the cause was not found. 12 more starts of the image and 12 of the final build (start, one answer, stop) all came up:
that night's EXL3 starts, 16 of 16 for the image and 24 of 25 for the final build.

**A RAM cache of the PLE rows** (`FREETOKEN_PLE_ROW_CACHE_ROWS`, 8-way, 1M rows, 176 MiB with NVFP4, 118 MiB with EXL3):
in a simulated agent session reading this repository's source files one a turn, ~40 % of a turn's rows had been read
by an earlier turn, and a 1M-row cache kept them all. Put first in the store of the eager and graph fills, it changed
nothing (EXL3 agent turns 0.495 against 0.496 s): a prefill's rows are read by the thread's own store. In that store,
two runs each, the same answers: turns of ~2,600 tokens on a 45k conversation NVFP4 1.208-1.214 -> 1.160-1.163 s,
EXL3 0.987-0.990 -> 0.940-0.941 s; ~8k-token turns NVFP4 2.89-2.91 -> 2.81 s, EXL3 2.70 -> 2.62 s (median of four,
the last two of which gained nothing in either); EXL3 agent turns 0.492-0.494 -> 0.485-0.488 s, NVFP4's unchanged;
cold reads unchanged.

**The input embedding in host memory (kept, `FREETOKEN_EMBED_HOST`).** The vision tower already stays in host memory;
the input embedding (248,320 x 2560 bf16, not tied to the LM head: 606 MiB a rank at TP=2) was the largest tensor left
in VRAM that a token reads one row of. In pinned, device-mapped host memory (`kernel/host_mapped.py`, as the K/V of
section 22) the same lookup kernel reads the same bytes across PCIe. The table moves after the int8 compaction, so the
memory reading that sizes the pools sees it gone: 8,768 -> 9,255 expert slots with NVFP4, 11,554 -> 12,095 with EXL3.
Two runs each, every answer the image's (the four requests excepted in one EXL3 run, as above): NVFP4 agent turns
0.728-0.729 -> 0.707-0.711 s, ~2,600-token turns 1.162-1.165 -> 1.142-1.148 s, decode 89.7-89.9 -> 91.2-91.7 tok/s, four
requests 29.0-29.3 -> 30.5 tok/s each; EXL3 agent turns 0.485-0.487 -> 0.472 s, ~2,600-token turns 0.940-0.942 against
0.943 s, decode 93.5-93.6 -> 94.3-94.5 tok/s, four requests 36.2 -> 36.8-37.1. Cold reads unchanged (NVFP4 40k / 113k /
159k tokens 12.45-12.53 / 34.14-34.16 / 48.63-48.66 s without, 12.47 / 34.14 / 48.61 s with in one run; the other run's
first two reads took 13.58 and 34.70 s, not seen again). One card (`xtx`, EXL3 3.05 bpw, 131k), two runs each, the same
40 answers as the image: 4,783-4,793 -> 5,459-5,468 slots, one-word turns 0.432-0.433 -> 0.410-0.413 s, agent turns
1.120-1.126 -> 1.083-1.086 s, decode 52.3-52.7 -> 55.4 tok/s, cold reads of 40k / 113k tokens unchanged (20.50-20.70 /
58.17-58.87 against 20.59-20.76 / 58.18-58.66 s); the container's locked memory 1.18-1.19 GiB more (the table), which
`serve.sh --check` now counts.

**Dropped:**
- Lossless compression of the NVFP4 experts for the PCIe copies: the FP4 codes carry 3.968 bits of entropy of 4, the
  FP8 block scales 4.64 of 8: 5.4 % fewer bytes at most, before the cost of decoding them on the GPU.
- A smaller VRAM margin for more expert-cache slots (8,768 slots with the 3 x 262k pool before the embedding moved):
  at start the XT has 2.9 GiB free, of which a 255k-token read takes all but ~1.1 GiB (section 29); ~400 more slots
  (+5 %, estimated) would leave a deep read ~0.5 GiB. (The embedding's move above gave as many from VRAM the weights
  held instead.)
- `--hybrid` made bit-exact: on this profile (K/V in RAM) it did not gain ([cpu-experts.md](cpu-experts.md)).
- NVFP4 prefill tiles chosen on the model's own routing. The tile tables had been swept with random routing; this
  model's routing (dumped from serving, then the first M tokens of 48 real 8192-token blocks replayed, both cards) puts
  the 16- -> 32-row switch at ~352 tokens instead of 640 (32-row tiles 6 % faster at 512, 10 % at 640) and the 64-row
  tiles nowhere (1.2x the 32-row time at 1536-2048; 128-row tiles with the tail tiles win from ~2048). In serving, the
  same answers but no change: agent turns 0.729-0.730 against 0.729 s, 2,600-token turns 1.197-1.204 against
  1.189-1.201 s (PCIe-bound, section 33). EXL3's switch at 512 tokens is where its replay put it (~480).
- The 12 attention layers' all-reduce block by block (estimated ~1.7 % of a cold read from section 29's trace): the
  sparse attention run by 4096-row query blocks (the kernel computes each row alone, with one tile profile above its
  small-batch limits: the same bits, checked on both cards with bf16 and int8 K/V), each block's gate, `o_proj` and
  all-reduce started behind the next block's attention. The same answers; two runs each, cold reads of 113k / 159k /
  210k tokens NVFP4 33.89-33.94 / 48.33-48.38 / 64.55-64.66 -> 33.84-33.86 / 48.20-48.23 / 64.36-64.45 s, EXL3
  33.05-33.09 / 47.12-47.13 / 62.85-62.90 -> 33.01-33.05 / 47.00-47.09 / 62.66-62.82 s: 0.1-0.3 %, too little for ~70
  lines (why it fell short of the estimate was not measured).
- The GatedDeltaNet delta rule: a 4096-token block on the 7900 XTX's 9 / 27 heads takes 1.77 ms (`recompute_w_u` 0.46,
  the state recurrence 0.39, the output 0.31, the fused `kkt` + solve 0.23 ms), ~5 % of a 16k-token chunk over 36
  layers (estimated). A sweep of the first three kernels' tile widths, warps and stages (every variant bit-identical)
  found the shipped launches fastest.
- EXL3 MoE tiles on the model's own routing: 48 dumped agent-turn calls (540 tokens, the XTX's 384 columns), one
  parameter of either GEMM at a time (tile width, warps, stages, grouping; all bit-identical): none faster than the
  shipped tiles (111.09 ms; within 0.3 % or slower).
- 256-row NVFP4 tiles: no gain (a 256 x 128 tile would also exceed the 64 KiB of LDS).
- A RAM cache in the decode fills' store as well: on text that repeats the conversation, the fill on the step's path
  0.86 -> 0.38 ms, the decode unchanged (one request 93.1 / 94.2 against 92.3 / 94.5 tok/s, four requests 38.0 each in
  both): the fill hides behind the GPU's work.
- Graph-capturing the MTP head's pass (not attempted): at one request (NVFP4) the head and its chain run eagerly, host 3
  + 2.6-5.7 ms a step against GPU 1.2 + 1-2 ms, but the host stays ahead; the GPU idles 0-6 % of a 24-25 ms step, which
  bounds the gain.
- Waiting block by block for the first chunk's PLE rows (not attempted): the layers after the first need the whole
  chunk's rows.
- Thermal throttling: through cold reads the NVMe peaked at 63 °C, the XT's junction at 90 °C, the XTX's at 76 °C.
- The expert cache after agent turns: the decode right after a turn 88.4 against 88.3 tok/s, no pollution.
- The hyper-connection mix (11 % of a 16k-token chunk, NVFP4): hipBLASLt's GEMMs at 673-813 GB/s, and fusing them would
  change their sums.
- `rocprofv3 --attach` is not usable here (it needs a rocprofiler-register built with attach support), and a server
  launched under `rocprofv3` lost its workers (signal 6) ~2 minutes into the trace.
- The QSA top-k (the indexer's selection, ~2 % of a 16k-token chunk): a 512-row call at ~60k visible blocks takes
  0.6-1.0 ms, reading its scores at ~125-145 GB/s. Its launch geometry (warps of both kernels, 4- to 8-bit digits, 4k
  or 8k slices; every variant the same indices) found the shipped one the fastest (the best within 1.6 %); a faster
  select needs another algorithm, for ~1 % of a cold read: not attempted.

## 35. Upstream up to cc56b6b (2026-10-20)

29 commits merged, the authors' kept. Two of them change NVFP4's numbers on purpose: the global scales stay fp32
(`0db5023`; as fp16 most were subnormal, up to 1.7e-3 relative error per row) and the Triton prefill GEMM is rewritten
(`03c2c9c`: the weight tile is the MMA's A operand, one dot per K step instead of two). EXL3 kept its bits: 42 of 42
answers the same in two runs on `xtx-xt-4x262k`. Nine files conflicted; upstream had moved the NVFP4 launches to
`kernel/nvfp4_moe.py`, given the CPU executor a format per layer and rewritten the qwen4_exp dense reader, and this
tree's pieces moved onto those. The CPU and GPU suites passed where they passed before, yet the first two NVFP4 starts
failed while loading the experts: upstream's expert reader now hands the family hook a `layers` argument, and its
pieces now carry the experts' static activation scales, which the tensor-parallel slicing had no rule for (both fixed
with a test each; only a real load reaches them).

The RDNA3 prefill tiles had been swept on the old GEMM. On the new one, with the same tiles, an 8192-token MoE block was
1.8x faster (19.4 -> 10.7 ms) but a 2048-token one 1.4x slower (8.2 -> 11.6 ms; the XT with the XTX's 352-wide slice):
the 8-warp 1-stage tile of 1537-3071 tokens suits it badly. A grid of 72 tiles at one K step (all of them the same bits)
per size and card found 4 warps and 2 stages best from 1537 tokens, and the 64-row tile ahead of the 128-row one with
tail tiles up to 6144 tokens (from 7168 the 128-row one wins). The grid's first-timed config read 1.5x slow (the same
tile timed again later was fast), so the table was settled by an interleaved A/B of whole MoE blocks. Those ran each
card on the other's slice width (`HIP_VISIBLE_DEVICES=0` is the XT here, 1 the XTX); run again on each card's own slice:
1600-2560 tokens 2.8-3.0x faster, 1280 1.4-1.5x, 32 1.3-1.4x, 4096-6144 1.1-1.2x, 7168-8192 even, the same bits
everywhere. Whole model, `xtx-xt-4x262k` (NVFP4 with a 3 x 262k pool, EXL3 3.05 bpw with 1,050,000 tokens), the build before
(three NVFP4 runs, two EXL3) against this one (two each): NVFP4 cold reads of 40k / 113k / 159k / 210k tokens
12.39-12.42 / 34.11-34.25 / 48.66-48.78 / 64.77-64.93 s -> 10.89-10.91 / 29.87-29.90 / 42.57-42.58 / 56.85-56.95 s
(-12 %), decode 90.1-91.1 -> 92.4-92.5 tok/s, four requests 30.2-30.4 -> 31.2-31.3 tok/s each, agent turns
0.710-0.720 -> 0.709-0.728 s, 2k-token turns 1.142-1.153 -> 1.132-1.133 s; NVFP4 greedy outputs 17 of 42 the same (a
sample of the others, read by hand, says the same in other words). EXL3 42 of 42 answers the same in both runs, agent
turns 0.490-0.497 -> 0.485-0.487 s, decode 92.4-93.4 -> 92.8-93.7 tok/s, cold reads within 0.5 %. NVFP4 expert slots
-0.5 % (9,255 -> 9,209: the globals take 4 bytes). The CPU suite fails only where it failed before, minus one; the GPU
tests (the 93 files with GPU-gated tests, each card) only where they failed before, minus three.

## 36. Verify rows from the head's confidence, sampled drafts, three and four requests verifying (2026-10-20 and 21)

A published inference engine schedules its verification from a trained confidence head that predicts each draft's
acceptance. Qwen3.8-Flash-Next's MTP head has none (no such tensor in the NVFP4 or EXL3 checkpoints); its own top-1
probability stood in. Runs on `xtx-xt-4x262k` with a 300k-token pool, 14 prompts x 1024 tokens greedy and at T 0.6.

- **The head's probability predicts acceptance.** Over ~10k verify steps per quant, the head's top-1 probability (T 1)
  predicts whether the first draft is kept far better than the running per-position acceptance that picks the rows
  (Brier 0.126 against 0.177 greedy, 0.133 against 0.197 at T 0.6; EXL3 the same), and it is close to calibrated
  (drafts at 0.5-0.7 kept 0.67 of the time, above 0.999 0.997). The first draft's probability also predicts the deeper
  ones (draft 1 kept 0.58 of the time after a first draft below 0.5, 0.92 after one above 0.999; the running acceptance
  stays at 0.72-0.82). Computed in a fixed-order kernel so both cards get the same bits and pick the same rows.
- **But the choice comes too late to pay.** The rows of the next step are chosen while the GPU still drafts. Waiting
  for every draft's probability (the head always drafting 3): 1.8-3.3 % slower (the host waits 2.7 ms a step, a 2-row
  step pays the whole chain: 25 ms against 20-21). Waiting for the first draft only (0.6 ms, while the GPU runs the
  chain), the running acceptance past it: greedy +0.4-0.5 % on NVFP4 (101.8-102.0 against 101.0-101.4 tok/s), +0.1-0.4 %
  on EXL3, the same answers. At T 0.6 the arms read +2 % (NVFP4) and -1.1 % (EXL3): the row count changes how the
  draws fall, so each arm samples other texts; a simulation with the real step costs (the chain is drafted before the
  choice, so fewer rows save only the rows) gives +0.4-0.7 % for both. A logistic fit of the deeper drafts on the
  first one: +0.4 % greedy and -2.6 % at T 0.6 against the first draft alone. A 1-row step when the first draft is
  doubtful: with the head such a step takes 17.6 (NVFP4) and 18.2 ms (EXL3) against 18.6 and 19.9 at 2 rows, so it
  pays only below ~0.06-0.09. All dropped.
- **Real step costs.** The period of a step (one request, every step at the same row count; NVFP4 from the decode rate
  and the tokens kept per step, EXL3 3.05 bpw on the host clock): NVFP4 18.6 / 22.6 / 25.6 ms at 2 / 3 / 4 rows, EXL3
  19.9 / 23.5 / 27.6: about the ratios of the shipped table. A table built from the GPU events (forward + verify + head
  + chain) has the wrong shape, as the captured step's GPU time includes its wait for the host's PLE fill: 1.5-3.3 %
  slower with it. Both cards stay 99 % busy (`gpu_busy_percent`) at one request.
- **Sampled drafts at T 0.6.** `FREETOKEN_SPEC_SAMPLED_DRAFTS=1`, measured only at T 1.0 before: a drawn draft is kept
  with probability Σ min(p, q), the argmax with p(argmax), and the arms kept more tokens per step in almost every
  512-step window. 14 prompts x 1024 tokens NVFP4 91.0-91.5 -> 94.0-94.2 tok/s, EXL3 92.9-93.0 -> 97.0; 5 prompts at
  28k-130k of context NVFP4 82.6-82.7 -> 82.8-83.0, EXL3 85.8-85.9 -> 91.9; 2 prompts at 75k-89k EXL3 88.5-88.6 ->
  87.9-88.0; two requests NVFP4 62.3 -> 61.5-61.6, EXL3 65.0 -> 65.9; single prompts -9 to +18 % (other texts). Greedy
  answers unchanged. Now the default.
- **Three and four requests verifying, 2 rows each.** Verifying was off past two requests (4 rows each at four requests
  had given 26.3 tok/s against 35.35). On this build, four requests with every step at one row count (NVFP4, one run
  each): 31.3 tok/s each at 1 row, 35.2 at 2, 31.7 at 3, 30.4 at 4 (GPU time per step 30.5 / 49.0 / 73.3 / 86.8 ms). So
  `FREETOKEN_SPEC_BS_DEEP`: past it, up to `FREETOKEN_SPEC_BS_MAX`, a step verifies 2 rows each. `xtx-xt-4x262k` with 4
  / 2: three requests +6.4 % (NVFP4) and +8.9 % (EXL3), four +3 to +6 % greedy (at T 0.6 -0.3 % and +2.5 %). `xtx-xt`
  (K/V in VRAM, smaller expert cache, one run each, two series): three requests NVFP4 +2 % and +17 %, EXL3 +5 % and +12
  %, four at T 0.6 -1 to +8 %; its sweep to 260k the same and no out-of-memory with the two more graphs. `xtx-xt-1m`
  (EXL3): +10 % at three, +4-12 % at four. All three take 4 / 2. The same greedy answers on prompts read apart
  ([benchmarks.md](benchmarks.md#several-requests-and-agents-at-once-xtx-xt)).
- **A capture-order bug on the way.** The first runs of that setting stopped on an illegal memory access as soon as two
  requests verified 4 rows. The verify step's rollback buffers (GDN states, PLE conv and n-gram windows) are sized by
  the eager forward before each capture and grow with the requests, freeing the old ones; the captures ran the most
  rows first, so 2 requests x 4 rows was captured before 4 requests x 2 rows, whose eager forward freed the buffers the
  first graph writes. The shapes with the most rows, then the most requests, now run eagerly before any capture. No
  profile before captured a shape with more requests after one with fewer (`FREETOKEN_SPEC_VERIFY_MS=2,4` with
  `FREETOKEN_SPEC_BS_MAX=2` would have).
- **The rare start fault again.** Once in ~70 starts over the night (NVFP4, the first prefill, the XTX this time: a
  write permission fault at a host-range address, surfaced in the expert cache's copy plan), with the changes above
  switched off. The test servers' memory maps were saved at each start since, for the next one to name its buffer.

## 37. A decode step's glue: the LM head's candidates, one-kernel sampling, the router, the all-reduce (2026-10-21 and 22)

A kernel trace of a decode step (`xtx-xt-4x262k`, EXL3 3.05 bpw, one request at T 0.6, `rocprofv3 --kernel-trace`):
1,833 kernels a step, 346 of them small torch ops (1.25 ms of kernels and 1.3 ms of gaps in a ~27 ms traced step), most
of them the sampling of the verify step and of each draft; after each of the ~3 LM-head passes a step makes (the verify
step and the drafts, up to 4), the two cards all-gathered the whole vocabulary's logits (113-122 µs pure on the XT for 3
rows, 51-55 for one; the XTX waited 180 and 114, its half of the head being done 75 µs earlier: 366 against 440 µs). All
measurements below on the same setting, 12 prompts x 1024 tokens at T 0.6 (`calib6`), 3 greedy 512-token answers
(`speed`), four requests started 1.5 s apart (`fourst` greedy, `four6` T 0.6), arms interleaved with the image.

- **The candidates instead of the logits** (`FREETOKEN_SPARSE_LOGITS`). Each rank takes the k largest logits of its own
  shard (the request's top-k, 20 by default; 1 for greedy rows), the ranks all-gather those (2k floats a row), and a
  kernel merges them. What decides a sampled token is their order, which has to be `torch.topk`'s over the whole row:
  the int8 LM head returns bf16 logits, so a row's top 20 often hold equal values, and topk orders them differently by
  the number of rows in its call (one row: ascending index; 2 to 16 rows: the layout of its gather sorted by its bitonic
  sort; checked over rows of many equal bf16 values). The merge reproduces both. The first version, ascending ids for
  every call, gave the same greedy answers but other sampled texts (0 of 12 identical), as did the bitonic order alone
  (drafts are drawn over one row a request). Not followed: `torch.topk` puts -0.0 below +0.0 and NaN above everything,
  where `torch.argmax` takes them as equal or ignores them; the merge keys follow argmax (a review found it; a logit of
  exactly 0 or NaN among a row's 20 largest is not expected from the head, not checked).
- **The draw in one kernel** (`FREETOKEN_SAMPLE_KERNELS`). On the candidates, a verify step's speculative sampling
  (~60 torch ops) and a draft's draw (~25) run as one Triton kernel each, with the torch ops' bits: torch's `exp` and
  `log` on gfx1100 are LLVM's AMDGPU expansions of `llvm.exp.f32` / `llvm.log.f32` (`v_exp_f32` / `v_log_f32` with
  `fma` corrections; Triton's own `exp` and the device library's differ in 88 % of values, compiled for flushed
  denormals), written out with inline assembly and FMA contraction off; softmax sums per lane then a butterfly over
  min(next power of two, 32) lanes; a row sum of K <= 64 over the largest power of two <= K lanes (at most 32), then
  adjacent pairs (wider rows change their order with the row count); `cumsum` depends on the call's shape: one row as
  rocprim (4 elements a thread, the threads' totals summed in order, a thread's first element plus the total before
  it), several rows as ATen's Sklansky scan over blocks of 2^(clamp((9 + log2 K - log2 rows) / 2, 4, 9) + 1). The
  uniforms come from the same `torch.rand` calls. Checked bit for bit against the torch ops (88 shapes and parameter
  sets), and in serving the same sampled texts as the torch ops on the candidates (12 / 12, two runs).
- **An uneven LM head** (`FREETOKEN_LMHEAD_SPLIT`). The vocabulary rows follow `FREETOKEN_TP_SPLIT`: 136,576 on the
  XTX, 111,744 on the XT at 0.55. Each logit is one rank's dot product with the even head's K tiles: the same bits
  (the int8 GEMV keyed its tiles on the head's shape: any shard height now takes them).
- **Measured** on `xtx-xt-4x262k`, EXL3 3.05 bpw, against the previous build (two interleaved runs each; greedy answers
  identical in every arm, the sampled `calib6` texts identical to the previous build's in every run): one request greedy
  94.1 -> 95.1 tok/s (+1.0 %), at T 0.6 95.2 -> 99.8 (+4.8 %); four requests greedy 40.7 -> 41.2 each (+1.1 %), at T 0.6
  39.7 -> 40.7 (+2.5 %). NVFP4 (a 300k-token pool): one request 94.8 -> 96.5 (+1.8 %), at T 0.6 94.0 -> 99.3 (+5.6 %);
  four requests 36.1 -> 36.9 (+2.1 %), at T 0.6 34.5 -> 36.7 (+6.4 %). That build also held the flat positions buffer and
  the PLE change below (the PLE one alone changed nothing on two cards; on one card the two together: +1.1 % greedy,
  +0.6 % at T 0.6).
  By part (EXL3), on the same texts: the fused sampling +2.0 % at T 0.6 against the torch ops on the candidates; the
  uneven LM head +0.5 % greedy, +0.3 % at T 0.6.
- **Smaller things.** Each rank's top k comes from two Triton kernels (each block's k largest, then the row's)
  instead of `torch.topk`'s radix select: 85 -> 40 µs for one row at k = 20, 176 -> 48 for three (CUDA graph, XT).
  The graphs' mrope positions sit in a flat buffer viewed `[3, rows]` per shape: each attention layer copied a strided
  slice before its rope (12 kernels a step). The disk PLE store's lookups no longer hash the n-grams on the GPU (~40
  int64 kernels a step it never read): no change measured. A step now launches 1,625 kernels, 133 of them torch ops.
- **The router's top-k in one reduction a pick** (`FREETOKEN_ROUTER_KEYS`). The router kernel (a softmax over 512
  experts, the top 10, one wave a row) took 10-15 µs a call in serving (traced), ~50 calls a step, against 3-6 µs alone:
  each pick ran three reductions over the 512 values (the largest, the lowest id holding it, its weight by a masked
  sum). One reduction of 64-bit keys (the value's ordered bits, -0.0 as 0.0, then the inverted id) picks the same
  expert, and the weight is the softmax's own operations on that one value (`exp(x - max) / sum`; the masked sum only
  added zeros to it). A picked lane keeps a -inf key with its id: in a row with fewer values above -inf than picks, the
  old loop picks the lowest id among the -inf lanes, picked ones included, with that lane's weight (the first version
  moved on to the next lane; found by a review, out of reach of real router logits). The same experts and weight bits
  over bf16 and fp32 rows full of equal values, signed zeros, infinities, NaN, rows of fewer finite values than picks,
  widths of 4 warps and not powers of two; 5-7 µs a call in serving. Not the instruction cache: the old kernel took the
  same time between twelve code-heavy kernels as back to back. Measured (before that fix, which adds one check a pick):
  one request 94.5 -> 95.6 tok/s (+1.2 %), four requests +1.0 % (greedy, two runs each); at T 0.6 101.4 -> 102.7 (+1.3
  %, one run each); greedy and sampled texts identical to the image's. A trap on the way: a sampled workload run after
  four concurrent sampled requests (`four6`) starts from a generator state that depends on timing (how many steps a
  request decodes alone before the next joins), so its texts differ between runs of the same build; the identity checks
  run the sampled prompts first.
- **The host all-reduce's reads ahead** (`FREETOKEN_HOST_ALLREDUCE_AHEAD`). A decode step runs ~100 of them, 14.5 µs
  on average on the XT and 19 on the XTX in the one-request trace (the wait for the other rank included). After the
  handshake each thread read the peer's 16-byte chunks one at a time (two 8-byte system-scope atomic loads, the sum and
  the store before the next chunk's loads): a 20 KB message (four rows) took three rounds of PCIe reads. Four chunks a
  thread loaded before any sum, in single 16-byte loads (the pages are registered uncached and read after the
  system-scope acquire), the same sums: per call in a CUDA graph on both cards 15 KB 8.4 -> 7.6-7.9 µs, 20 KB 10.0 ->
  8.5, 40 KB 14.1 -> 12.0, 80 KB 23.8 -> 19.5, one row unchanged (~8 µs: the write, the flag's round trip, the data's
  round trip). Bit-identical to RCCL at every size checked. In serving: +0.2 % greedy, +0.5 % at T 0.6, +0.45 % at four
  requests (two runs each, the same answers).
- **The first request's all-gather.** With the decode logits kept local, the graph capture no longer runs the LM head's
  whole-row gather, and the first all-gather of a process sets up RCCL's path for it: the first request after a start
  read its 41k-token prompt in 14.1 s against 13.1 for the image (the 112k- and 159k-token reads after it equal). The
  engine now gathers once at start (0.9 s): 13.1 s.
- **No rollback copy for the requests that kept every row** (`FREETOKEN_SPEC_ROLLBACK_SKIP`). After a verify step
  each request's GatedDeltaNet states are put back where its last kept row left them, one copy of every layer's state
  a call (~35 µs at one request, ~130 at four, several calls a step); a request that kept every row wrote its copy to
  the padding slot, the fixed-shape sink of the torch path. Its programs now exit: +0.5 % at one request (greedy and
  T 0.6), +0.6 % at four greedy, +0.1 % at T 0.6 (two runs each, the same answers).
- **All of this section against the image** (two rounds each, greedy and sampled texts identical in every arm): one
  request 94.7 -> 97.8 tok/s greedy (+3.3 %), 96.3 -> 103.1 at T 0.6 (+7.1 %); four requests 43.2 -> 44.6 greedy (+3.4
  %), 42.5 -> 43.3 at T 0.6 (+1.9 %). NVFP4 (one pair): 94.1 -> 97.3 greedy, 93.3 -> 100.2 at T 0.6, four requests +3.8
  / +3.0 %. `xtx-xt` and `xtx-xt-1m` (EXL3, one pair each): 90.8 -> 93.5 and 92.6 -> 95.4 greedy, 92.7 -> 99.1 and 93.8
  -> 100.0 at T 0.6. One card (`xtx`: the router before its fix, the flat positions buffer and the skipped PLE hashing):
  +1.9 % greedy, +1.8 % at T 0.6. Long contexts (before the router's fix, the start-up gather and the rollback skip):
  cold reads of 41-159k tokens and agent turns on a warm conversation unchanged, five 28-130k prompts at T 0.6 +6.2 %;
  with all of it, the cold reads again equal to the image's.
- **Dropped: a RAM cache for the decode steps' PLE rows.** At layer 1 the GPU waits for the host to stage the step's PLE
  rows (0.85-1.65 ms a step under the tracer): the host's fill takes 0.5-0.9 ms at one request and 1.0-1.2 at four
  (timed without the tracer), most of it likely one NVMe read round (the store alone reads 16 rows in ~210 µs, 64 in
  ~470), after the GPU has run 0.4-0.9 ms of the step. The prefill store's row cache in the decode store too: 15-30 % of
  the rows hit (an empty cache, new prompts), the fill ~0.1 ms shorter, speeds within the noise (one run each).
- **Dropped: a VRAM ring of evicted experts on the XT** (`FREETOKEN_MOE_VICTIM`, patch kept). Under the uneven split
  every rank plans its expert cache on its own memory and all take the smallest plan; the XT's own plan held 12,956
  slots against the common 11,638 (EXL3 3.05 bpw), 2.8 GiB of its VRAM unused. Replayed on a recorded decode routing
  (294,000 MoE calls), an LRU of 12,956 slots misses 24 % less than one of 11,638 (5.09 -> 3.85 %). Kept as a ring of
  the experts its decode evicts (the cache's decisions unchanged on both ranks, the XT copying a miss from the ring
  instead of host RAM): its copies took 19.4 µs a layer instead of 24.8, but its plan kernel 9.6 µs against
  flashlib's 4.8 (traced): decode 0.7 % slower at one request. Its plan simplified (a save landing on an entry the call
  reads is skipped): even with the rest, within 0.6 % at one and four requests. Its test found two bugs on
  the way (two saves into one entry within a call; Triton's `%` keeps a negative operand's sign), and a trap: the JIT
  extensions' cache keys on the `#include` line, not the header's text, so an edited `.cuh` is not rebuilt.
- **Dropped: 128-row tiles for the EXL3 prefill expert GEMM** (each weight tile decoded once per 128 routes instead
  of 64): 3.86 -> 3.72 ms for a 4096-token block's gate|up on the XT, nothing at 1024 tokens; the same bits.

## 38. A decode step's waits and launches: the PLE rows ahead, fewer copies, wider programs (2026-10-22 and 23)

All on `xtx-xt-4x262k`, EXL3 3.05 bpw (a 300k-token pool), arms interleaved with the image of section 37's build:
three greedy 512-token answers (`speed`), 12 prompts x 1024 tokens at T 0.6 (`calib6`), four requests started 1.5 s
apart (`fourst`); greedy and sampled answers identical to the image's in every arm (13 short answers, the 12 sampled
ones, the 3 and the 4 long ones).

- **The PLE rows read while the GPU drafts** (`FREETOKEN_PLE_DRAFT_READS`). A decode step's fill (the host reading its
  rows from the NVMe after the drafts, while the GPU runs layer 0, then signalling the graph's wait at layer 1) took
  0.72-0.79 ms at one request, 0.65-0.69 of it one disk round for the 48-64 rows (16 a token, both ranks reading their
  own), the rest under 0.1 ms; 1.07-1.20 ms at four requests. A thread now reads the next step's first token's rows
  once the verify step's kept tokens reach the host and each draft's once it is drawn, into a 16,384-row cache of the
  decode store: 99-100 % of the fill's rows found there, the fill 0.17 ms at one request (0.1 ms of it waiting for the
  last draft's read), 0.17-0.28 at four. Decode +0.7 % greedy, +0.5 % at T 0.6 at one request (two pairs); four
  requests unchanged, the host reaching each step there after the GPU has finished the one before (its readback wait
  ~0; py-spy: the scheduler thread busy 15 % of the time, mostly waiting for the step's tokens). The thread first
  spun a core in HIP's event wait for most of every step (checked: the wait releases the GIL but burns its core); it
  now polls with short sleeps except for the last draft. A first version crashed: the table is built under inference
  mode, which a thread does not inherit, and the thread wrote an inference tensor.
- **v stored from the qkv projection's rows.** The K/V store kernel took one row stride for k and v, so each
  attention layer copied v contiguous first (a 7-10 µs torch copy, 17 a step with the MTP head's): k and v now each
  take their own (the JIT module renamed, since its cache keys on the wrapper, not the `.cu`). With the PLE reads:
  +1.7 % greedy, +1.4 % at T 0.6, +0.9 % at four requests (two pairs).
- **Two launches fewer per QSA layer** (`FREETOKEN_QSA_FUSED_WRITES`, `FREETOKEN_QSA_FUSED_GATE`): after the group
  compression, the index keys' and the queries' norm and rope and the pending ring's store in one launch; the output
  gate in the sparse attention's split merge. +0.4-0.9 % at one request against both off (one pair and two image
  runs).
- **Wider programs for small decode kernels.** The EXL3 input rotation ran one program per (vector, 128-block), ~1,600
  programs at four rows doing a 128 x 128 product and one reduction each: 14.7 µs on the 7900 XTX, 28.3 at eight rows;
  five blocks a program (the same tile, the same bits) 9.4 and 18.7 (the XT 37.9 -> 20.3 at eight)
  (`FREETOKEN_EXL3_ROTATE_BLOCKS`); one row keeps one block a program (6.7 against 8.5 µs). The mid step lost from the
  same grouping (it has 5x fewer programs: 8.1 -> 13.9 µs at four rows), but both kernels run faster at 2 warps a
  program than at 4, with the same reduction order (1, 2 and 4 warps give the same bits, 8 does not)
  (`FREETOKEN_EXL3_VEC_WARPS`): the mid step at four rows 8.7 -> 5.1 µs on the XTX, 10.7 -> 5.6 on the XT; the rotation
  9.8 -> 7.2 and 11.9 -> 8.3. The output step's `tl.dot` tiles at other warps were slower or changed bits. The router's
  bf16 GEMV loaded its weight tile once per verify row: once for the 2-4 rows, each row summed in the same order
  (`FREETOKEN_GEMV_SHARED_TILES`), 11.2 -> 7.4 µs at four rows on the XTX, 14.0 -> 9.3 on the XT. The sampling
  parameters' device tensors are reused while they do not change (`FREETOKEN_SAMPLE_ARGS_REUSE`, four copies fewer a
  step).
- **The SiLU in the GEMVs that feed it, NVFP4.** A trace of the NVFP4 build (one request) still ran 86 SiLU-and-mul
  kernels a step: one after each MoE layer's gate | up GEMV (the marlin kernel), and the shared expert's at 3-4 rows,
  whose K-blocked shapes had the pair kernel only up to 2 rows (its four accumulators of [2, 512] a warp). The marlin
  GEMV now computes both halves of a program's columns on its own tiles and stores the activation
  (`FREETOKEN_NVFP4_ACT_IN_GEMV`), and the shared expert's pair kernel takes 3-4 rows one column a program
  (`FREETOKEN_INT8_ACT_PAIR4`): +0.8 % greedy, +0.9 % at T 0.6 against both off (two pairs).
- **One decode of an expert's trellis for the routes that share it, EXL3** (`FREETOKEN_EXL3_SHARED_ROUTES`). The
  decode GEMV ran one program a route, each decoding its expert's trellis tiles for that route alone: a route whose
  expert another route of the step also reads cost about as much as a distinct one (the decode is the cost, not the
  bytes). On recorded routing a third of the routes share an expert at four rows of one request (81 / 74 / 63 % distinct
  at two / three / four rows), and 32 % at four requests of two rows. The routes of a slot now share a program, up to
  four: each tile decoded once, each route summed in its own accumulator in the single-route order (the same bits).
  Which program takes which routes is written by the input rotation's kernel: a launch of its own cost 3.3 µs, and
  finding the group inside every GEMV program (a scan of the step's slots before the K loop, the routes' branches in
  it) made the GEMV slower than one program a route. The whole decode MoE layer in a CUDA graph on that routing, the
  XTX's 384-wide slice: four rows 131 -> 111 µs, four requests 227 -> 195, two rows 79 -> 78; the XT's 256: 117 -> 101,
  199 -> 168, 79 -> 75. In serving against the tree without it (two pairs): one request 101.8-102.2 -> 103.7-103.8
  tok/s greedy (+1.8 %), 107.6-107.8 -> 110.0-110.2 at T 0.6 (+2.3 %); four requests started apart 44.4-46.2 ->
  47.6 (greedy), four sampled ones together 46.3-46.4 -> 47.0-47.4.
- **The missing experts read by the GEMVs that need them** (`FREETOKEN_MOE_MISS_READS`, `FREETOKEN_BANK_COARSE`).
  At four requests the copies of the missing experts took 5.0 ms of an EXL3 step on the XTX (51 copies at 99 µs,
  traced), each on the main queue between its layer's cache lookup and its GEMVs: the PCIe transfer and the GEMV work
  ran one after the other. A GEMV program whose slot the cache fills this step now finds the slot in the step's copy
  plan, reads its tiles from the layer's pinned host bank and stores them into the slot as it loads them (an EXL3
  tile's windows cover all its words for K <= 8; NVFP4's GEMV loads each word once); the cache copies only the small
  banks first (the rotation scales, the global scales). The same words, the same sums, and the slot ends up as the
  copy would have left it (tests on both cards). From the banks as registered (fine-grained, so not cached in the
  GPU's L2) the EXL3 gate | up GEMV moved a 0.74 MB slice in 58.8 µs, twice the copy kernel's 33.6: it loads most
  words twice. Registered coarse-grained (`hipExtHostRegisterCoarseGrained`) it takes 32.5, and the copy kernel 33.6
  either way. In serving, EXL3 3.05 bpw against the tree without both (two pairs): one request 103.6-103.8 ->
  104.4-104.9 tok/s greedy, 110.1-110.2 -> 111.8-112.1 at T 0.6; four requests started apart 47.6 -> 49.7-52.2, four
  sampled ones together 47.1-48.1 -> 50.4-50.9; NVFP4: 101.1-101.2 -> 103.2 greedy, 104.2-104.3 -> 106.8-107.1 at T
  0.6, 38.0 -> 40.5 and 38.3 -> 38.6-40.1; the same answers. The coarse-grained banks cost NVFP4's cold reads 0.8 %
  (the launcher's pool, 164k tokens 42.56-42.61 -> 42.85-43.03 s, 214k 56.78-56.84 -> 57.20-57.33, two pairs); EXL3's
  are unchanged.
- **Dropped: each rank its own expert slots.** Under the uneven split both ranks take the smaller plan: 12,943 slots
  where the XT could hold 14,842 (EXL3 3.05 bpw, a 300k-token pool). A slot decides only whether an expert is copied
  or found, so each rank could keep its own count (the pages, which the scheduler decides on, stay common): the same
  answers, but 104.6-105.0 against 104.7-105.1 tok/s at one request and the same at four (two pairs): the XT is not
  the card the step waits for.
- **Dropped: shared routes in NVFP4's GEMVs.** There too a shared route costs nearly a distinct one at eight rows (gate
  | up 60 µs against 41 for the distinct routes alone on the XTX), but the FP4 decode is cheap and no kernel before them
  can write the table (the router runs one program a row): with a launch of its own for it, the whole layer at four
  requests 106.3 -> 106.1 µs on the XTX, 107.7 -> 104.3 on the XT, and slower at one request (two rows 44.2 -> 48.1).
  Bit-exact (its test passed), not kept.
- **All of this section against the image** (every arm's greedy and sequential sampled answers identical to the
  image's; two runs of the final tree against one of the image): EXL3 3.05 bpw one request 98.2 -> 104.4-104.9 tok/s
  greedy (+6.5 %), 103.6 -> 111.8-112.1 at T 0.6 (+8.1 %); four requests started 1.5 s apart (`fourst`, greedy) 44.9
  -> 49.7-52.2 each (+14 %), four sampled ones together (`four6`) 43.6 -> 50.4-50.9 (+16 %). NVFP4: 98.2 -> 103.2
  (+5.1 %), 101.0 -> 106.8-107.1 (+5.9 %), `fourst` 37.6 -> 40.5 (+7.7 %), `four6` 36.5 -> 38.6-40.1 (+8 %). One card
  (`xtx`, EXL3 3.05 bpw, before the shared routes and the miss reads, where the expert misses took 37 % of a step in
  section 25's trace): 57.1 -> 57.5 greedy, 58.0 -> 58.4 at T 0.6 (+0.6 %, two runs against one). Cold reads of 45k /
  96k / 164k tokens, agent turns, 2k-token turns and one-word turns on a 45k conversation unchanged (164k 46.9 s both,
  agent turns 0.68 s both, one pair after the shared routes; NVFP4's 0.8 % longer with the coarse-grained banks, above),
  the same answers. The texts of `four6` differ between any
  two runs, the image's too (2 of 4 identical from one image run to the next): four sampled requests at once draw in an
  order set by timing (which request joins a step when), so they check speed, not bits.
- **Dropped: the host all-reduce's data and call number in one 8-byte word** (an LL protocol: the peer polls the data
  itself, no fence, flag store or flag round trip). The same sums as RCCL, but per call in a CUDA graph 5 KB 6.13 ->
  6.06 µs (one lane a wave polling), 6.63 (every lane polling), 10 KB 7.00 -> 7.62, 20 KB 8.25 -> 12.2: the floor is
  the PCIe round trips, not the protocol, and the words double the bytes.
- **Dropped: one host-to-device copy for a decode step's inputs.** The ~40 small operations between the drafts and the
  graph (39 kernels, 353 µs of wall time for 137 µs of kernels in the trace) come from the scheduler's positions and
  mappings, the QSA metadata, the graph's input copies and the sampling parameters (attributed with a profiler over
  whole scheduler iterations); packing them would touch the scheduler every model shares for ~0.1-0.2 ms a step.
- **Not reproduced: the rare start fault.** One more at the first request after a start (the XTX, an illegal memory
  access surfaced in `offload_cache._subset_copy_plan`, the kernel log only `sq_intr: error, type 2`, rate-limited,
  no page-fault address). Ruled out: the batched copy reading its pointer arrays after the call (it reads them at the
  call: rewriting them right after changed nothing); ROCr's asynchronous scratch reclaim on a failed allocation taking
  scratch from a running kernel (77 failed allocations while the QSA prefill attention, 468-592 bytes of scratch a
  lane, looped on another stream: no fault, with or without `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`).
- **A cold read's kernels by rank: not traced.** `rocprofv3 -P` stops the workers (signal 6) two minutes into a
  prefill window, as in section 34.
- **The server's stop left 5 semaphores** in the host's `/dev/shm` each time (`docker run --ipc=host`): uvicorn
  re-raises the SIGTERM it stopped on and the process died of it before its exit handlers. It now reaps its workers,
  runs multiprocessing's exit handler and the resource tracker's cleanup, then dies of the signal (0 left, against 5
  for the image).

## 39. Fewer launches a decode step: the inputs, the cache admission, the norms, the router (2026-10-25 and 26)

A kernel trace of the build of section 38 (`xtx-xt-4x262k`, EXL3 3.05 bpw, one request at T 0.6): a step 24.3 ms,
1,558 kernels, 18.7 ms of them in kernels and 5.6 ms between them (~3.5 µs each); 37 kernels and 321 µs between the
token-pool write that ends a step and the graph of the next one, 35 of them copies, casts and gathers. At one request
the step is ~1,300 graph kernels of the 48 layers (a MoE layer launches 12), ~130 for the three drafts (each a decoder
layer, the 390 µs LM head and its sampling), ~30 for the verify step's sampling and rollback and ~37 for the step's
inputs. All measurements below on `xtx-xt-4x262k` with arms interleaved with the image of section 38: three greedy
512-token answers (`speed`), 12 prompts x 1024 tokens at T 0.6 (`calib6`), two greedy 1024-token answers at once
(`two`), four requests started 1.5 s apart (`fourst`); greedy and sampled answers compared with the image's.

- **A step's inputs in one copy and one kernel** (`FREETOKEN_STEP_INPUTS`): section 38 dropped it as too invasive for
  ~0.1-0.2 ms; measured, it pays. The scheduler writes each row's position and mrope positions, each request's
  page-table row, GatedDeltaNet slot and K/V length, and the write tuple into one pinned buffer; one copy and one kernel
  write the graph's input buffers (the token and the K/V slot each row reads, the QSA block table), the graph's own
  copies and the QSA restage skipped. EXL3, two pairs: +0.8 % greedy, +0.7 % at T 0.6, +0.7 % at two requests, +1.2 %
  at four.
- **The cache admission and the copy of the small banks in one launch** (`FREETOKEN_MOE_ENSURE_COPY`): flashlib's LRU
  admission (its code, so its slots and plan) in the first program; the others wait for its plan on a release /
  acquire flag, then copy the missing experts' small banks (EXL3's rotation signs; the big banks are read by the GEMVs,
  section 38). EXL3, two pairs: +0.7 % greedy, +0.5 % at T 0.6, four requests within the noise.
- **The q / k norms and the rope in one launch** (`FREETOKEN_QK_NORM_ROPE`): one program per row and head, the norm as
  the Triton norm kernel (same code, tile and warps), stored, then the head's first 64 dims rotated as the rope kernel
  does. NVFP4, two pairs: +0.5 % greedy and at T 0.6, +0.4 % at two requests.
- **Three constant ops fewer in the PLE layer's decode** (its indptr is the GatedDeltaNet's, the placeholder restore
  only in prefill, an unused arange) and no copy of the free-page list when nothing was freed.
- These four against two runs of the image, EXL3: one request 105.05 / 104.67 -> 106.90 / 107.20 tok/s (+2.1 %), T
  0.6 112.00 / 111.75 -> 113.68 / 113.77 (+1.7 %), two requests 76.63 / 76.54 -> 78.58 / 78.50 (+2.5 %), four 51.32 /
  51.37 -> 52.55 / 52.10 (+1.9 %); 22 greedy and 12 sampled answers identical. A trace of that build: 1,452 kernels a
  step (1,558 before), 23.7 ms.
- **Fixed: the chained drafts of a second request** wrote their MTP K/V at the first request's page-table row
  (`chain_meta` read the strided per-request rows as contiguous; CHANGELOG). Only two requests chain drafts on this
  profile (three and four verify two rows, no chain): `two` is part of the +2.6 % above.
- **The router GEMV with the shared expert's gate | up, the shared expert's down projection with the router's top-k**
  (`FREETOKEN_ROUTER_SHARED`): each pair reads the same input or nothing of each other, so one launch runs both
  programs' unchanged bodies at one warp count. A first version ran them at 1-2 warps (the shapes it was tested on kept
  their bits there) and changed the answers: EXL3's shared expert is 768 rows a rank, whose default tiles run at 4
  warps, and its sums changed with them (found by computing both paths in the server, eager decode, and comparing every
  layer's outputs). The launch now takes the shared expert's own warps (the router GEMV keeps its bits at 1, 2, 4 and
  8). In a graph of 48 layers: 13.3 -> 9.5 µs a layer at one row, 14.1 -> 9.9 at two, 17.8 -> 13.6 at four.
  `xtx-xt-4x262k`, two pairs: EXL3 one request +2.5 % greedy, +2.3 % at T 0.6, two and four requests +0.2 / +0.4 %;
  NVFP4 +2.4 %, +2.3 %, +0.1 / +0.3 %; the same answers. The cost a microbenchmark gave (~4 µs a layer, ~0.8 % of a
  step) understates it: the step loses two launches a layer and their waits.
- **Long reads and the other requests** (`FREETOKEN_DECODE_INTERLEAVE_LONG`): section 17 dropped the interleaving for
  the agent turns it delayed; it now follows only a chunk that leaves prompt to read. One request decoding while a
  130k-token prompt is read cold (EXL3, one run each): without it the read 38.1 s and the decoding request stopped for
  38.0 s; 8 steps a chunk 39.1 s (+2.7 %), stops of one chunk (4.9 s) at most; 32 steps 42.2 s (+10.8 %). Off by
  default.
- **Dropped: the GatedDeltaNet output norm inside the delta-rule kernel.** The head's last V block to finish (a counter)
  normed the head's rows with the norm kernel's own program body (one warp, the same tile): the same bits (outputs,
  normed rows and states, both cards), one launch fewer per GDN layer (36 a step), but EXL3 `xtx-xt-4x262k` 110.1 /
  109.7 tok/s against 109.9 without it, 116.6 / 116.4 against 116.7 at T 0.6 (likely the last block normalizing every
  row of its head alone, on one warp, after the others: not timed apart). Patch not kept.
- **Tests that failed on ROCm, fixed in the tests**: the chunked-prefill comparisons of `test_qsa_backend.py` (the toy
  layer's `F.linear` changes its sums with the row count: computed a row at a time, all three pass), the block top-k
  case with ties (`torch.topk` keeps an unspecified order of equal values, the kernel the lowest column: the reference
  now sorts stably) and three sizing tests that named flashinfer's backend.
- **All of the above** (two runs against one of the image): EXL3 104.92 -> 109.68 / 109.92 tok/s greedy at one
  request (+4.7 %), 112.04 -> 116.35 / 116.50 at T 0.6 (+3.9 %), two requests 76.56 -> 78.77 / 78.68 (+2.8 %), four
  51.35 -> 52.74 / 52.57 (+2.5 %); NVFP4 103.00 -> 107.45 / 107.54 (+4.4 %), 106.82 -> 110.73 / 110.83 (+3.7 %), two
  requests 74.10 -> 73.95 / 73.90 (unchanged, below), four 40.47 -> 40.74 / 40.75 (+0.7 %); the same greedy and
  sampled answers.
  A kernel trace of this build (EXL3, one request, T 0.6): 1,348 kernels a step, 22.8 ms (24.3 before). One card
  (`xtx`, the launcher's 131,072-token context, one run each): EXL3 61.57 -> 63.27 tok/s greedy (+2.8 %), 62.43 ->
  64.10 at T 0.6 (+2.7 %), agent turns 1.054 -> 1.053 s; the same answers. Twenty minutes of four agent-like
  sessions on each checkpoint with the launchers' settings (tool outputs of 200-3000 tokens, 64-600-token answers
  at T 0.6, one request in ten dropped mid-answer, contexts to 137k / 143k): 367 and 333 requests, no error; forty
  minutes more on EXL3: 727 requests, contexts to 154k, no error.
- **NVFP4 at two requests gains nothing** where EXL3 gains 2.8 %: each change turned off in turn (three runs of `two` an
  arm) 72.2-72.4 tok/s, the image 72.3 twice, the build with all of them 72.4. Yet in a kernel trace of two sampled
  requests the build's step is shorter (36.5 against 38.9 ms, 1,478 against 1,646 kernels). Sampled (three runs of
  `two6` an arm) the build is slower: 65.4 / 65.7 tok/s against 67.3 / 67.8, with or without any one of the four launch
  changes (65.3-65.7), and its drafts are kept less often (2.6-2.9 tokens a request step against 2.8-3.0 in the `[mtp]`
  log). Put back for an experiment, the old chained-draft addressing (above) gave 66.7 / 67.8 against 65.5 / 66.5 for
  the fixed one, its drafts kept more often (2.8-3.0 against 2.6-2.9). A possible reading: with the old addressing the
  second request's chained guesses read the K/V the head's pass over the verify rows had written at those positions,
  where now they read their own. Tried for every request (next item), it does not carry over. The fix stays (the old
  addressing wrote into another request's slots); why NVFP4's two sampled requests lose ~2 % is open.
- **Dropped: the chained guesses keeping the K/V of the head's pass over the verify rows.** Where a chained guess's
  position is one of the step's verify rows, its K/V went to a junk slot and the guess read the pass's instead (EXL3,
  two pairs): greedy drafts kept more often over the first 512 steps (2.53 -> 2.87 tokens a request step) but greedy
  decode +0.5 % only, T 0.6 -2.2 % (116.7 / 116.9 -> 113.3 / 115.0), two sampled requests unchanged; greedy answers
  identical. Not kept.

## 40. Upstream up to ba31db2 (2026-10-26)

27 commits merged (upstream's 0.2.0 and 0.2.1), the authors' kept; fourteen files conflicted, and two changes that
merged without a conflict needed this tree's attention:

- **The shards the index names, and the files beside it.** Upstream's loader now lists only the shards
  `model.safetensors.index.json` names (`0bf7dbb`, for checkpoints that keep them in a subdirectory). The EXL3
  checkpoints keep tensors in files the index does not name: 3.05 bpw the n-gram hash constants
  (`ngram_embedding.safetensors`) and the MTP head's mixer, 4.05 bpw the hash constants and a vision patch. Loaded as
  merged, the hash constants would not have reached the model (the loader test: `KeyError` on `layer_multipliers`).
  qwen4_exp lists the index's shards, then the folder's other safetensors files.
- **The PLE wait-sync on HIP.** Upstream added HIP's memops with a signal-memory flag and a capture probe (`32056cf`),
  which this tree had by loading the memops at run time: upstream's are kept, this tree's check that a captured wait
  holds three replays runs after its probe, and both profiles still pick wait-sync. Upstream fills a decode step's
  rows on a worker thread on HIP, one row a request; this tree's fill (the verify rows, the draft reads) stayed, run
  after the launch. Upstream's test of a 16,384-kernel graph behind an unsatisfied wait then hangs: the launch call
  blocks once the hardware queue is full, before the host reaches the fill that would release it (8,192 kernels
  still pass; a decode step's graph launches ~1,350 at one request). On a thread started before the launch
  (`FREETOKEN_PLE_FILL_THREAD`, on by default on ROCm) it passes; the same answers, and on `xtx-xt-4x262k` (EXL3 3.05
  bpw, two pairs) 110.13 / 110.15 tok/s greedy against 110.27 / 110.15 with the fill after the launch, 116.90 /
  117.07 at T 0.6 against 116.87 / 116.99, two requests 79.67 / 79.76 against 79.69 / 79.71, four 53.2-53.3 in both
  (the first four-request run after a start reads ~47 with either).
- The hybrid ensure kernel took upstream's fetch cap, rounding modes and chunked scan of a large pool on top of its
  vector route reads, with upstream's barrier between the route loads and stores; the router body that
  `FREETOKEN_ROUTER_SHARED` reuses took the sigmoid and grouped routing, the softmax path unchanged; this tree's ROCm
  batch copy (with its per-copy fallback) stays beside upstream's; the package keeps its ROCm classifier.

Measured on `xtx-xt-4x262k` with a 300k-token pool, the merge's image against the build before (two runs against
one): EXL3 3.05 bpw 109.25 / 110.08 tok/s greedy against 109.67, 116.17 / 116.82 at T 0.6 against 116.53; NVFP4
107.48 / 108.13 against 107.81, 111.08 / 111.30 against 111.25; cold reads of 40k / 112k / 159k tokens the same
(12.09 / 33.05 / 47.61 s against 12.12 / 33.03 / 47.60, EXL3; the first start of a new image compiles, its first 112k
read 36.6 s); agent turns, two and four requests within their run-to-run spread. Answers: the same as the build before
(EXL3 40 of 40 greedy and 12 of 12 sampled, NVFP4 36 of 36 and 12 of 12), and as the runs of section 39; in the second
run of each, the two greedy requests started together came out otherwise, as they do between two runs of the same image
(when each request starts sets its batches). GPU tests (43 files, each card): 1,478 passed, the one failure the
large-graph test above, which passes with the fill thread; CPU suite 1,849 passed.
Fifteen minutes of four agent-like sessions with the launcher's EXL3 settings: 243 requests to 124k tokens, no error.
`/v1/cache/flush` (upstream's, `e0a7e23`) answers "unsupported" with two cards.

## 41. The drafts over the Latin-script vocabulary, EXL3's codebook in fp16, a stop that waits five seconds (2026-10-26 and 27)

All measurements on `xtx-xt-4x262k` with a 300k-token pool unless named, arms interleaved, against the build of
section 40: three greedy 512-token answers (`speed`), 12 prompts x 1024 tokens at T 0.6 (`calib6`), three greedy
512-token answers in French (`fr`), two greedy answers at once (`two3`, three runs), four requests started 1.5 s apart.

- **The drafts' LM head over part of the vocabulary** (`FREETOKEN_DRAFT_VOCAB`). Each of the three drafts of a
  one-request step ran the whole LM head (248,320 rows, int8: 390 µs on the XTX, section 39), ~1.2 ms of a ~25 ms step.
  The verify step keeps the whole head, so the greedy answers cannot change; a narrower draft head only costs the drafts
  that would have been a token outside it. Byte-level BPE gives the first ids to the most frequent merges: the first
  98,304 ids cover 99.9 % of the generated tokens of this repository's saved English and code answers (a frequency
  ranking over 61 MB of Python and docs did no better), and gave EXL3 3.05 bpw 109.70 -> 112.09 / 111.26 tok/s greedy,
  116.01 -> 118.06 / 118.72 at T 0.6, two requests 78.0 -> 80.1 / 80.0; but French answers 112.46 -> 107.45 / 106.67
  (French words have ids from 160,000 to 230,000: the first 98,304 ids cover 93.3 % of a French answer's tokens). The
  Latin-script tokens instead (ASCII, Latin-1, Latin Extended, punctuation, the symbols code and markdown use, a partial
  UTF-8 character's bytes, the added tokens: 143,589 + 33 ids) cover 99.998 % of the English and code tokens and 100 %
  of the French ones. Split over the ranks as the LM head is (78,979 / 64,619 rows), its rows copied from the rank that
  holds them once at start: EXL3 109.46 / 109.83 -> 111.40 / 111.73 greedy (+1.7 %), 116.52 / 116.73 -> 117.50 / 118.79
  at T 0.6 (+1.3 %), French 112.28 / 112.22 -> 113.96 / 114.06 (+1.6 %), two requests 78.83 -> 79.44 (+0.8 %), four the
  same (one draft a step there); NVFP4 107.87 -> 108.71, 111.28 -> 112.62, French 115.44 -> 116.64, two and four
  requests the same. The drafts' acceptance did not move, and every answer, greedy and sampled, was the same (EXL3 29 of
  29 and 12 of 12 in both pairs, NVFP4 25 and 12). Computed at start from `tokenizer.json`
  (`FREETOKEN_DRAFT_VOCAB=latin`, 143,589 + 33 ids), the same speeds and answers. On one card (`xtx`, a 131,072-token
  context, two pairs) no gain: 63.55 / 63.42 -> 63.06 / 62.99 greedy, the same at T 0.6 and in French (the step waits on
  the missing experts there, the drafts' head is a smaller part of it). On in the two-card profiles only; `xtx-xt` (the
  K/V in VRAM, one pair): 105.63 -> 106.72 greedy, 112.94 -> 114.58 at T 0.6, French 108.05 -> 109.19, the same answers.
  A kernel trace of the build (EXL3, one request, T 0.6): 21.85 ms a step, 1,348 kernels, 17.0 ms of them in kernels,
  4.84 ms between them.
- **One launch for a layer's chain: not tried.** In that trace a MoE block runs 13 launches, each reading what the one
  before wrote, at workgroup sizes 128, 256, 32, 128, 32, 512, 64, 256, 64, 64, 128, 512 and 512 threads; one launch
  runs one size, and a part run at other warps reduces in another order (section 39's router fusion lost its bits
  that way). The one pair of equal size, the experts' weighted sum (Triton) and the host all-reduce (HIP), would need
  the sum rewritten in HIP with Triton's rounding: left for later. The host all-reduces are 100 launches a step,
  15.5 µs each on average (1.6 ms), against a floor of ~6 µs a call (section 38): what the rest is was not split.
- **A stop during a long answer.** The service's stop timed out twice in the launcher's journal (systemd's 30 s,
  2026-10-23 and 26): the server waits for every open stream before it stops (uvicorn's graceful stop has no limit),
  and a SIGKILL'd `docker run` leaves its container stopping, so the restart of 2026-10-23 failed on the container's
  name. Measured: a SIGTERM 10 s into a 6,000-token streamed answer stopped the container 53.9 s later, once the answer
  had ended; with `FREETOKEN_STOP_GRACE_S=5` (the default now) 16.5 s, 19.1 s with the launcher's pool, the stream cut.
- **Semaphores left by a crash.** `/dev/shm` held 50 multiprocessing semaphores, in groups of ~5 dated at the night's
  failed starts (out of memory, traced servers): the exit of a server whose backend died ran no exit handler. It now
  releases them as a stop does; a start that crashed at 00:08 (below) left none.
- **More expert slots on the XTX: no room.** The VRAM in use under the launcher's EXL3 settings, 10 minutes of four
  agent-like sessions then cold reads of 40k to 159k tokens, sampled every 0.25 s: the XTX peaked at 23,476 of 24,560
  MiB (1,084 free, with an idle desktop, which takes 0.4-1.8 GiB more by day), the XT at 17,327 of 20,464. The expert
  cache's size is the ranks' common one (11,677 slots, the XTX's; the XT alone would hold 12,984), and a step waits
  for its slower rank: the XT's spare VRAM would not shorten it.
- **EXL3's codebook: one instruction fewer a weight** (`FREETOKEN_EXL3_FAST_MUL1`). In that trace the EXL3 GEMVs
  take 3.7 ms of the XTX's step (the gate | up call at four rows decodes up to ~79M weights in ~49 us). The compiled
  loop (AMDGCN, per weight): the state's extraction, `v_mul_lo_u32` (the hash), `v_dot4_u32_u8` (the byte sum), `v_cvt_f32_u32`,
  `v_fma_mixlo_f16` (the affine map in fp32, rounded to fp16) and `v_fma_mix_f32` per route. The map's product and sum
  are exact in fp32, so one fp16 fma rounds it the same: the byte sum now lands on 0x6400 (the fp16 bits of 1024 +
  the sum, as the CUDA kernels build it), and a `v_pk_fma_f16` with a `v_perm_b32` maps two weights (7.88 -> 6.88
  VALU instructions a weight in that loop). All 65,536 states give the reference's value; the GEMVs, the tile
  dequant and their outputs at K 3-6 are the same bits (50 outputs, both cards). Gate | up at four rows 60.4 -> 56.8
  us, down 32.8 -> 30.5 (XTX; the XT 80.5 -> 74.6): an eighth fewer instructions, 6-7 % less time, so the decoding's
  ALU work, not the bytes read, sets most of it. In serving (EXL3, two pairs): 111.43 / 111.19 -> 112.01 / 111.90
  tok/s greedy, 118.84 / 118.26 -> 119.20 / 119.08 at T 0.6, French 113.93 / 113.38 -> 114.44 / 114.35, two requests
  79.72 / 79.40 -> 80.13 / 80.14, four 52.66 / 52.59 -> 52.86 / 52.91; 29 greedy and 12 sampled answers identical. The
  hash's 32-bit multiply split into two 16-bit ones made it slower: the compiler kept a `v_mul_lo_u32` (the shift
  folded into the constant) and added two instructions.
- **The trellis window in one instruction** (`FREETOKEN_EXL3_ALIGNBIT`). The 32 bits that hold a window's states
  came out of two words as `(wb >> s) | ((wa << 1) << (31 - s))`, three instructions; `v_alignbit_b32` is that
  funnel shift (s = 0 included): 6.88 -> 6.38 instructions a weight, the same 50 outputs on both cards, gate | up at
  four rows 56.6 -> 53.9 us (XTX) and 75.4 -> 71.4 (XT). In serving (two pairs, on top of the codebook): 112.37 /
  112.07 -> 112.38 / 112.52 greedy, 119.63 / 119.38 -> 119.58 / 119.79 at T 0.6, French 114.67 / 114.52 -> 114.78 /
  114.93, two requests 80.22 / 80.14 -> 80.42 / 80.30, four 53.00 / 52.89 -> 53.20 / 53.12 (+0.2-0.4 %, near the
  noise); the same answers.
- **Both, against neither, elsewhere** (two pairs each): cold reads on `xtx-xt-4x262k` (the prefill's grouped GEMM
  decodes its tiles through the same code) 112k tokens 32.72 / 32.70 -> 32.51 / 32.49 s, 159k 47.18 / 47.23 -> 46.91 /
  46.95 s (-0.6 %), 40k 13.24 -> 13.20 / 13.18 s (the first arm's first read, 18.23 s, left out: the other three arms
  13.2 s); one card (`xtx`, 131,072 tokens) 63.54 / 63.52 -> 63.72 / 63.75 tok/s greedy, 64.37 / 64.33 -> 64.52 /
  64.56 at T 0.6 (+0.3 %); 16 greedy and 12 sampled answers identical.
- **Dropped: the hash in 24-bit multiplies.** `v_mul_lo_u32` written as two `v_mul_u32_u24` and a `v_lshl_add_u32`
  (the state has 16 bits, the same product modulo 2^32; inline assembly, the compiler keeping the 32-bit multiply
  otherwise): two instructions more a weight, yet gate | up at four rows 54.7 -> 51.8 us on the XTX and 70.3 -> 63.5
  on the XT, the same 50 outputs, so the 32-bit multiply takes several issue cycles. In serving nothing: 112.17 /
  112.64 against 112.57 / 112.17 tok/s greedy, 119.30 / 119.90 against 119.77 / 119.60 at T 0.6, the pairs in
  opposite directions. Not kept.
- **Dropped: a fourth draft** (`FREETOKEN_SPEC_VERIFY_M=5`, its step costed 40 ms, the table's per-row increase
  extrapolated; EXL3, two pairs against `M=4`): greedy 110.89 / 111.26 -> 111.09 / 111.42 tok/s, but T 0.6 118.08 /
  118.54 -> 113.24 / 113.43 (-4.3 %), French 113.11 / 113.67 -> 110.85 / 110.81, two requests 79.21 / 79.51 -> 75.13 /
  75.29 (-5.3 %). The single greedy answers stayed the same (19 of 19), the two-request ones did not (0 of 6: ten
  rows a step, other kernel shapes likely; not looked into).
- **Two requests: the depth holds.** The adaptive depth costs its rows with one request's step times. At two
  requests (EXL3, `FREETOKEN_SPEC_TIMING`, GPU ms a step, head and chain included) 2 / 3 / 4 rows cost 23.5 / 29.1 /
  35.3, in the same ratios (1 : 1.24 : 1.50 against the table's 1 : 1.21 : 1.40). Two rows each
  (`FREETOKEN_SPEC_BS_DEEP=1`, two pairs) against the profile's deep rows: greedy 78.72 / 79.19 against 78.29 / 79.80
  tok/s, T 0.6 78.07 / 78.88 against 79.89 / 77.54 (1.8 kept tokens a step against 2.4-2.9); the greedy answers
  identical. Nothing to change.
- **The second request's drafts are kept as often as the first's.** The kept tokens of every verify step logged per
  request (a diagnostic patch, not kept), one prompt alone then twice at once, two prompts: greedy, the two requests
  kept the same tokens step for step (NVFP4 2.876 a step each, EXL3 2.470); at T 0.6 the first request 2.726 and
  the second 2.662 (NVFP4), 2.713 and 2.845 (EXL3), within the spread of the runs. Not where NVFP4's two sampled
  requests lose their ~2 % (section 39).
- **Alone or beside another request, the same answer; on a cached prefix, not always.** Greedy, 512 tokens, both
  checkpoints: a prompt answered alone, twice at once, beside another prompt read 2 s before or after it gave one
  text. The first read of a prompt (76 or 90 tokens) differed from the later ones, whose first 64 tokens come from
  the prefix cache (12 or 26 read): both prompts on both checkpoints, each diverging at a near-equal choice (a newline
  against a space, "if full" against "if over capacity") ~30-130 tokens into the answer; a short prefill on a cached
  prefix rounds otherwise than the whole prompt's. The cache flush that would have read each case cold is refused at
  TP > 1 (`/v1/cache/flush`: "unsupported"), so the cases after the first read compare cached reads.
- **The rare start fault, once more.** One start of ~70 since the merge (EXL3, the merge's image, the night's tree)
  died at the end of its start, after the graphs were captured and before the API was ready: `[gfxhub] page fault` on
  the XTX, a write (RW 1) permission fault from a shader (TCP) at a host-range address, like the one of 2026-10-20.
  The memory maps saved at ready came too late (rank 0 was already exiting), so the test servers then saved them
  every 3 s during the start: the 30 starts in a row after that (the same image, tree and settings) were clean, and
  15 more with the final tree, EXL3 and NVFP4 in turn, each with a ~3k-token first request: the fault not caught
  again.
- **The tests of this tree** (the image of section 40, the changed files mounted): the GPU list on each card 1,496
  passed, the CPU suite 1,853 passed, no failure.
- **The final tree under the launchers' settings** (EXL3 with the profile's pool, NVFP4 with 787,500 tokens): ten
  minutes of four agent-like sessions then cold reads of 40k / 112k / 159k tokens: 164 and 160 requests (25 and 23
  dropped mid-answer on purpose), contexts to 124k, no error, no degenerate answer, no GPU fault; cold reads EXL3
  11.83 / 33.00 / 47.53 s, NVFP4 11.14 / 30.11 / 43.51 s; the VRAM in use at its peak (the idle desktop included) XTX
  23,491 and 24,055 MiB of 24,560 (the allocator capped 512 MiB short of full), XT 17,808 and 19,836 of 20,464. The
  Latin draft head takes 190 expert slots (EXL3, a 300k-token pool: 12,924 -> 12,734), inside the measured gains.

## 42. A drafter from another engine, copy drafts, and what a verify row costs (2026-10-27 and 28)

Ideas from other engines serving this model (a block-diffusion drafter, prompt-lookup drafts, layer-major prefill),
measured against this build on `xtx-xt-4x262k` with a 300k-token pool, EXL3 3.05 bpw unless named.

- **The DFlash2 drafter: no better than the MTP head here.** `incoai/Qwen3.8-Flash-Next-DFlash2` (five dense layers,
  0.6B parameters, trained for this model) drafts a block of 8 tokens in one pass from the main model's hidden state
  after layers 5, 15, 25, 35 and 45 (the mean of the four hyper-connection streams); its card reports 2.83-3.26 tokens a
  verify step against the MTP head's 2.50-3.08 at three drafts (FP8, one GB300, T 1.0). Measured offline: the engine's
  own greedy runs (17 prompts: 12 questions, 3 in French, 2 file edits whose answer copies most of a file), every
  verified row's features recorded, the drafter replayed on them with a plain-torch port (the target's bf16 embedding
  and head from the NVFP4 checkpoint). Tokens a verify step, MTP head (three drafts, the engine's steps) / DFlash2 block
  4 (three drafts) / block 8 (seven): EXL3 questions 3.15 / 3.09 / 4.35, French 2.48 / 2.38 / 2.74, edits 2.77 / 2.56 /
  2.98; NVFP4 3.13 / 3.01 / 4.19, 2.69 / 2.51 / 2.93, 2.88 / 2.52 / 2.96. At three drafts it keeps a little less than
  the MTP head; its longer blocks would need cheap verify rows (below). With the measured row costs, even a 0.6 ms
  drafter pass would be -9 % to +3 % against the MTP head. Both drafters at once, with a perfect choice of the better
  one at each of the engine's steps (DFlash2 replayed at the MTP head's own anchors): EXL3 3.15 -> 3.36 tokens a step
  on the questions, 2.48 -> 2.73 in French, 2.77 -> 2.99 on the edits (NVFP4 +5 to +7 %), an upper bound that a real
  choice would only approach, for a second drafter's pass every step. Not integrated.
- **Copy drafts: +1-2 %.** The tokens that followed the most recent earlier occurrence of the longest suffix match
  (prompt and answer so far), taken over the MTP window when the match is at least 2-8 tokens long, replayed on the
  same texts with the measured row costs: at best +1.2 to +1.8 % (6-8 token matches), +2.4 % on the two file edits;
  2-token matches lose 6 to 41 %.
- **What a verify row costs** (one request, rows forced by a diagnostic patch, GPU time of the forward a step from
  `FREETOKEN_SPEC_TIMING`): EXL3 13.6 / 17.2 / 20.3 / 22.7 / 27.5 / 30.5 / 33.7 / 36.2 ms for 1-8 rows, NVFP4 14.2 /
  19.1 / 22.3-23.9 / 27.1-29.1 / 32.3 / 35.6 / 39.0 / 42.3; the MTP head 0.87 ms for its first draft and 0.74 for each
  chained one. Decode tok/s at 1 / 2 / 3 / 4 / 8 forced rows (EXL3, three answers): 64 / 101 / 122 / 126 / 111: four
  rows stay the best. A kernel trace at 2, 4 and 8 rows: from 2 to 4 rows a step takes 5.6 ms more, to 8 rows 20.3; the
  int8 dense GEMVs account for 4.4 and 8.5 ms of it, the EXL3 expert GEMVs 2.6 and 5.0, the copies of missing experts
  0.3 and 0.7. A row costs GEMV time on the cards, not PCIe: the int8 GEMV's sums (a tree in each thread, lanes, then
  warps through shared memory, 37.5 % of the lanes on zeros where K = 2560 sits in a 4096 block) run per row, about
  236 compiled instructions a thread a row for the GDN input projection.
- **Dropped: the int8 GEMVs on the matrix cores** (`tl.dot`, the int8 weight converted to bf16 exactly, fp32
  accumulation; not bit-exact, up to one output in a thousand differs). A warm microbenchmark promised 2x at 8 rows;
  with the weights read from VRAM (as in a step) it gave nothing at 4 rows and 1.5-1.9x at 8. In serving (two pairs):
  one request -4 % (greedy and T 0.6), two requests +3.6 %, four +2.5 to +6.8 %, every greedy answer changed, and the
  four-request answers changed run to run (tiles chosen by row count break the per-row invariance); only from 5 rows
  on: two requests +1.7 %, four +3.8 %, and the T 0.6 answers changed too (prefills of 5-8 tokens take that path).
- **Dropped: persistent int8 GEMVs** (a program per few compute units looping over the tiles with the shipped body:
  the same bits, every shape and row count on both cards). With the weights read from VRAM, per call: GDN input
  projection on the XTX 52.6 -> 31.8 us at one row, 87.4 -> 43.3 at four; attention qkv on the XT 43.3 -> 29.2 and
  88.4 -> 43.3; the HC up projection and mix on the XT 13.4 -> 11.2 and 23.6 -> 13.4. In serving nothing (EXL3 two
  pairs: one request 109.6 -> 109.3-109.4 tok/s, T 0.6 the same, two requests 80.1 / 80.0 -> 79.0; NVFP4 one pair:
  106.0 -> 106.1, two requests 73.6 -> 72.8), all answers identical. In a trace at four rows the XTX's kernels took
  4.1 ms less a step and the step 0.5 ms less: the XTX then idled or waited for the XT.
- **Dropped: the int8 GEMVs in Gluon** (`triton.experimental.gluon`, in the image's Triton 3.8): the shipped
  kernel's own layout for the weight tile and its reduction (blocked `[1, 16] x [1, 32] x [1, W]`), so the same tree
  and the same bits on every shape, row count and card; the activation loaded straight into that layout (no layout
  conversion through shared memory a row), or every row reduced in one 3-D sum. Faster in a microbenchmark on the
  XTX's shapes and on attention qkv (4 rows on the XT 86.5 -> 61.3 us with the 3-D sum), not on the XT's input
  projection; in serving (two pairs: greedy +0.3 / -0.4 %, T 0.6 +0.5 / +0.5 %, two requests the same) within the
  noise. In a decode step the int8 GEMVs take more per row than their arithmetic needs (the XT's input projection 33
  / 53 / 69 us a call at 2 / 4 / 8 rows in serving, where its weights alone would take ~26), and the cold
  microbenchmark does not predict those serving times (86 and 45 us for the two cards' input projections at 4 rows,
  56 and 53 in serving). A GEMV whose warps reduce their rows alone (no shared memory, no barrier, another summation
  order) took 20-30 % less on the XT's input projection and on qkv at 1-4 rows in a microbenchmark and more on the
  others; with each weight tile read once for the rows it is `FREETOKEN_INT8_TP_TILES` (section 25: the
  forward pass -1.5 to -2.9 % at 2-4 rows, not bit-exact), the most this way gives.
- **Two cards: balanced.** At four rows, the two ranks' kernels take 20.5 and 20.7 ms a step; taking the slower rank
  between each pair of all-reduces gives 21.9 ms: the MoE stretches wait for the XTX (it holds 384 of 640 expert
  columns), the GatedDeltaNet and attention stretches for the XT. At two rows the XTX waits ~0.7 ms a step (its
  all-reduces 13 us median against 7). `FREETOKEN_TP_SPLIT=0.60` (not bit-exact): one request -4 %, T 0.6 -2.6 %, two
  requests +1-3 %, with or without the persistent GEMVs.
- **Dropped: a lighter draft head.** The MTP head's routed experts cut from 10 to 6 or 4 (drafts only: the verify
  step decides every token, so the greedy answers stayed the same, 6 of 6): its drafts are kept less often (2.36 ->
  2.25 / 2.20 tokens a step) and the step saves less than that: greedy 109.7 -> 95.5 / 95.6 tok/s, T 0.6 119.4 ->
  117.5 / 112.2, French 114.4 -> 113.1 / 112.5.
- **Dropped: sharper or flatter sampled drafts.** The drafts drawn at a multiple of the request's temperature (the
  verify uses the distribution they were drawn from, so sampling stays exact; greedy answers the same, 3 of 3): at
  T 0.6 (12 prompts x 1024 tokens) x1.0 118.9 tok/s, x0.7 115.7, x0.5 112.4, x1.3 115.1.
- **A long read beside a decoding request, again** (`FREETOKEN_DECODE_INTERLEAVE=N` with `_LONG`, off by default): on
  this build a 130k-token cold read took 37.7 s and the other request stopped for 37.6 s; with `N` = 2 / 4 / 8 / 16 the
  read took +1.1 / +1.7 / +2.7 / +5.5 % and the stops one chunk at most (4.9 s), both answers the same. Over a day of
  agent sessions served with `xtx-xt-4x262k`, 205 of the 414 chunks longer than 4k tokens were read while another
  request decoded.
- **The cards' clocks.** Sampled every 0.1 s: in decode the XT runs at 2,834 MHz (192 W, below its cap) and the XTX at
  3,097 MHz, at its power cap (283 W median for a 294 W cap); in a cold read both run at 2.4-2.6 GHz while busy. The
  machine's caps are 261 and 294 W, 90 % of the cards' defaults (290 and 327 W); what the defaults would give was not
  measured. Both links are PCIe 4.0 x16 to the CPU.
- **Layer-major prefill: nothing to win on the copies.** The kernel tracer cannot follow a cold read (its queue
  interposition keeps waiting on a signal until the 60 s collective watchdog fires), so GPU events on the streams
  instead, from diagnostic patches (a 112k-token EXL3 read 32.51 and 32.55 s with them, 32.48 s without). EXL3, that
  read's 16k-token chunks take 4.5-4.7 s each; the compute stream waits 0.2 ms a chunk for the layers' expert copies,
  which keep the copy stream busy 0.90 s on the XTX and 0.70 s on the XT. NVFP4: chunks of 4.1-4.3 s, copies 1.3 /
  1.1 s, waits 0.2 ms. Shorter reads (EXL3, 1.6-4k tokens, above the 1,280 that go through the slot cache): the XTX's
  copies take 0.72-0.79 s whatever the length and every layer's copy ends before the compute stream reaches its wait
  (the same clock for both streams); a read takes 0.72 s at 1.6-1.7k tokens, as long as its copies, then 0.84 s at
  2.2k and 1.18-1.22 s at 3.5-4k. Reading each layer's experts once for a whole read would not shorten it.
- **A long read's chunk on both cards** (section 48 has rank 0's parts in NVFP4). The same read, one 16k-token chunk
  at 16-96k of context (XTX / XT): routed experts 1.79 / 1.56 s, after which the XT waits 0.35 s for the XTX's
  all-reduces (the XTX 0.16 s); the sparse attention kernel 0.69 / 0.77 s over the 12 attention layers (each query row
  gathers its 2048 selected keys and values), after which the XTX waits ~0.1 s more in the output projection's
  all-reduce; GatedDeltaNet 0.75-0.78 s; the hyper-connection mixes and norms 0.53 / 0.61 s; the indexer's key
  selection 0.03 s at the first chunk, 0.15-0.17 s at 80-96k; everything else (projections, shared expert, router, PLE,
  K/V staging) 0.3-0.4 s. With NVFP4 the experts and their waits take 1.54-1.59 s instead of 1.98-2.05, the rest the
  same.
- **Short reads: the host waited for each layer's copy.** The kernel tracer does follow short cold reads: in two of
  1.5-3.3k tokens (EXL3) one rank ran 70 % of a ~0.9 s prefill, idle in 39-40 gaps of 1-18 ms (187-215 ms), most
  after a layer's gather of its cached experts, while the other rank waited for it in its all-reduces. Emptying a
  staging buffer's slots used a masked torch index whose count the host read back: a sync behind the copy before it,
  at every layer. Done by one kernel instead (the same writes, a test against the torch form on both cards), the host
  ran ahead (layers 0 to 48 queued in 165-238 ms of 720-1225 ms of GPU time) and the GPU's waits for the copies showed
  instead: 75-112 ms in a 1.6-1.7k-token read, 50 ms at 2.2k, ~9 ms from 2.5k. Cold reads, two pairs, the same
  answers: 1.8k, 2.2k and 4.4k tokens -2 to -3 %, 2.7-3.7k -0.8 to +1.1 %. Dropped: the short ones are bound by the
  copies (the XTX's take 0.7-0.8 s whatever the length), and the next bullet's threshold sends them through the slot
  cache.
- **Short reads through the slot cache up to 2,400 tokens.** `FREETOKEN_PREFILL_CACHED_MAX=2400` instead of 1,280
  (EXL3 3.05, cold reads of one request, three pairs, the same answers in all six servers): 1,375 tokens 0.71-0.73 ->
  0.57 s, 1,524 0.69-0.71 -> 0.59 s, 1.6-2k -3 to -13 % (depending on the text), 2.2-2.4k -0.4 to -1.9 %, 2.8k and
  14k unchanged; the same with or without the kernel above. Agent turns (two pairs, the same answers): a 55.8k-token
  conversation, then eight tool outputs of 1.5-2.5k tokens each answered with one token, then a 256-token answer.
  Turns of 1.6-2.3k tokens 3-10 % shorter (1.09-1.13 -> 1.00-1.09 s), 2.5k unchanged; the first turn after the long
  read slower (1,482 tokens 1.23 -> 1.61-1.68 s: the full-layer read had emptied the slots its buffers borrow, so the
  slot cache then copies more); the final short question's first token 0.81 -> 0.26 s (with 1,280 the turns before it
  had taken the full-layer path); the conversation's nine prefills 9.85 -> 9.17-9.24 s; its decode the same (93.3-93.4
  -> 93.6 tok/s). NVFP4, the same cold reads (one pair, the same answers): 1.4-2.4k tokens -16 to -30 % (1,524 tokens
  1.07 -> 0.76 s; 1,375 tokens 1.61 -> 0.72 s), 2.8k -2 %, 14k unchanged, and a 1,048-token read, which takes the slot
  cache either way, -40 % (with 1,280 the full-layer reads before it had emptied the cache). NVFP4, the same
  conversation (one pair, the same answers): every turn shorter, the first after the long read too (1.62 -> 1.50 s),
  1.6-2.3k-token turns -10 to -13 % (1.46-1.49 -> 1.28-1.34 s), the nine prefills 12.45 -> 11.09 s, the decode the
  same (99.2 -> 99.5 tok/s). Three NVFP4 conversations at once (two pairs): their turns are read together, 4.5-6k
  tokens a chunk, above either threshold, so the same (the 18 turns' first tokens 45.5-45.7 s in all four runs); the
  greedy answers of three requests decoding together already change from run to run at 1,280 (0 of 3 final answers
  the same, the decode 35.2 / 49.6 / 48.9 then 32.8 / 47.4 / 45.8 tok/s), so neither compares across the settings.
  NVFP4, 4,096 against 2,400 (cold reads, one pair, the same answers): 2.4-3.3k tokens -3 to -12 %, 3.4-3.8k within
  1 %, a 4,182-token read (above both) +15.6 % once, 14k unchanged. EXL3, 3,200 against 2,400 (one pair, the same
  answers): 2.8-3.2k tokens -1.6 to -2.4 %, above unchanged. Either way a read that changes path pays for the cache
  the reads before it left: the first read above the threshold after reads below it +16-21 %, the first below it
  after one above -40 to -44 % (the full-layer path empties the slots it borrows).
  With the launcher's NVFP4 pool (787,500 tokens): three conversations of ten 1.2-2.4k-token tool outputs beside a 60k
  and a 100k cold read, at 2,400 and at 1,280: no error, no GPU fault, the same VRAM peaks (XT 19,805 MiB both, XTX
  23,760 against 23,856 MiB), the turns 124 s in all both ways.
  The same 55.8k-token conversation with every turn answered (up to 128 tokens, one pair each, the same answers):
  NVFP4 turns -13 to -19 % (1.05-1.23 -> 0.86-1.07 s, the first after the long read included), the eight 11.9 %
  shorter in all, each answer's decode -0.5 to +4 %; EXL3 turns -2.3 to +0.5 % (the decode before each warms the
  cache the full-layer path gathers from: 0.70-0.98 s at 1,280 instead of 1.09-1.13 with one-token answers), the
  first after the long read 0.86 -> 1.21 s, the eight 4.3 % longer in all, each answer's decode 0-5 % faster (the
  full-layer path no longer empties the slots the decode reads), the final short question 0.87 -> 0.24 s. The
  one-token-answer figures above overstate EXL3's gain.
  The NVFP4 kernel now takes 2,400 by default (`prefill_cached_max` on the expert kernel; EXL3 keeps 1,280, the
  variable still overrides both): an NVFP4 server with no setting reads like the 2,400 one (1.4-2.4k tokens -16 to
  -33 %, within 1 % of it), the same answers.

## 43. A long read's all-reduces by the copy engines, the sparse attention's next rows ahead (2026-10-28 and 29)

Each part of a 16k-token chunk timed against what the card can do (events per layer phase on the compute stream,
`xtx-xt-4x262k` with a 300k-token pool), then the parts furthest from their limit reworked with the same bits.

- **Where the dense and expert GEMMs stand.** At serving shapes (16,384 rows, rank 0's slices) hipBLASLt's bf16 GEMMs
  run at 100-110 TFLOPS on the 7900 XTX and 62-93 on the XT (the GatedDeltaNet input and output projections, the
  attention's, the hyper-connection mix, the shared expert): nothing to take there, and a plain Triton GEMM summing K in
  order does not give their bits anyway. The NVFP4 prefill expert GEMMs: their full 128-row tiles 73 TFLOPS on the XTX
  (60 on the XT), the 32-row tail tiles 47 (39); a kernel reading pre-decoded bf16 weights in the same order was not
  faster, so decoding e2m1 costs nothing measurable. With a layer's real routing (dumped from a read: up to 3,389 routes
  for one expert of an 8192-token block, 18 experts unused) a third tile size for the rows between (128 / 64 / 32) gave
  3-9 % on the GEMMs alone, within run-to-run noise of ±6 %: 1-2 % of a read, not kept. The EXL3 block (4096 tokens,
  XTX): rotate-in 1.0 ms, gate | up 3.4, mid 0.8, down with its rotation out 2.7 (36 TFLOPS, 32-row tiles), the sum 0.3.
  The GatedDeltaNet's delta rule is ~0.2 s of a chunk's 0.8 s; the rest is its two projections in hipBLASLt.
- **A chunk waits for its all-reduces.** NVFP4, rank 0, 4.1-4.2 s a 16k-token chunk: routed experts 1.13 s,
  GatedDeltaNet 0.80, the sparse attention kernel 0.68 (0.77 on the XT), the hyper-connection mix 0.53, the wait for the
  MoE blocks' all-reduces 0.39 (0.34 on the XT: both cards wait, the transfer is exposed), `o_proj` with its all-reduce
  0.25. RCCL moves a 40 MiB all-reduce in 3.6-3.9 ms and 80 MiB in 7.2-7.8 (~10.7 GB/s; its debug log: "Could not enable
  P2P"), while the copy engines move 28 GB/s each way on each card, 47 GB/s with both directions at once (pinned host
  buffers, both cards at the same time). RCCL's own copy-engine mode for its host transport
  (`NCCL_SHM_USE_CUDA_MEMCPY=1`) took 80 MiB in 5.7 ms alone but hung the server at its third all-reduce (60 s
  watchdog), twice: dropped.
- **No peer access, and a 256 MiB BAR.** Both cards expose 256 MiB of their VRAM to the host (`lspci` region 0, the
  kernel's "BAR=256M"); `resource0_resize` lists sizes up to 32 GiB: Resizable BAR is off (an ASUS TRX40 board; no ASUS
  statement found that its BIOS offers it). ROCm's peer access needs the whole VRAM in the BAR (and recommends the IOMMU
  in pass-through, which both cards' IOMMU groups already use: type `identity`), so the small BAR is the likely reason.
  Not tried: a machine setting.
- **The all-reduces by the copy engines (`FREETOKEN_DMA_ALLREDUCE`, kept).** A prefill all-reduce of 20 MiB or more:
  each rank copies its message to its half of a shared pinned region with `hipMemcpyAsync` in 8 MiB pieces and raises a
  flag per piece from the stream (`hipStreamWriteValue64`); the other rank's stream waits for the flag
  (`hipStreamWaitValue64`), copies the piece into a 4-piece VRAM ring and adds it to its own (`torch.add_`, one addition
  per element like RCCL's: the same bits, `rdna3/tests/dma_allreduce_check.py` bf16 and fp32 from 20 to 80 MiB, two in
  flight, thirty in a row). Alone: 20 / 40 / 80 MiB in 1.46 / 2.67 / 5.14 ms against RCCL's 2.00 / 3.92 / 7.78 (a first
  version in 4 MiB pieces: 2.5 / 4.8 ms at 40 / 80 MiB); ten 8192-row GEMMs with four 40 MiB all-reduces beside them on
  another stream 37.6-38.2 ms against 36.5 alone (RCCL: 53.2-56.1, its kernels hold CUs while the bytes cross PCIe). In
  serving, issuing ~14 runtime calls a piece cost 0.5-1.8 ms of host time a call, and a long read's host runs close
  behind its GPU: seven calls a piece (the sum on the copy-in stream, which also orders the ring) brought it to 0.2-0.6
  ms. Issued from a thread instead (0.015 ms a call) a 96k read on EXL3 hung on an RCCL all-reduce of the read's last,
  partial block: the thread reorders the submissions, and a stream waiting for the other rank's flag can sit behind
  RCCL's spinning kernel in a shared hardware queue, the two ranks then waiting on each other; every call is now made on
  the caller's thread, in program order. Below 20 MiB (short prefills, whose experts stream over PCIe at the same time)
  the copies queued behind the experts' and 3k-token reads took 30 % longer (`GPU_MAX_HW_QUEUES=8` did not help): those
  stay on RCCL. With it the MoE blocks' wait went 0.39 -> 0.16-0.21 s a chunk and the GatedDeltaNet's 0.80 -> 0.69-0.72,
  but the routed experts took ~0.08 s longer and the sparse attention ~0.07 (not from the host time, not from the
  hardware queues; not understood): NVFP4 96k read 29.64 -> 29.02 s, EXL3 32.59 -> 32.23 s, the 3k reads unchanged, the
  same answers. With the attention below (off one run, on two, the same answers): NVFP4 27.82 -> 27.01-27.16 s, EXL3
  30.68 -> 30.18-30.23 s, the 3k reads unchanged.
- **The sparse attention's next rows looked up ahead (`FREETOKEN_QSA_PREFILL_PREFETCH`, kept).** The prefill profile
  (over 512 rows) gathers each tile's 32 selected rows after two dependent loads (the indices, then the page table),
  then the K / V rows. With two pipeline stages its K / V tiles take 2 x 32 KB of LDS a workgroup. One stage: 11-16 %
  faster (8 warps best then); the next tile's indices and pages loaded while the current tile computes, at one stage and
  4 warps: 30-41 % faster than the shipped launch from 600 to 16k rows on both cards (selections dumped from a 96k read,
  chunks 1 and 6), the same bits (each tile's K / V and sums unchanged; decode keeps its profile and bits). Loading the
  next tile's K / V too was slower (registers). Two more lookahead shapes (the indices two tiles ahead, 2 or 8 warps)
  were no better.
- **On `xtx-xt` (K/V in VRAM) the attention was a quarter to a third of a chunk.** The image against the tree (the image
  without the copy-engine all-reduces either, and its NVFP4 at the 1,280-token slot-cache threshold of section 42, which
  the turns of 1.2-2.1k tokens cross; two pairs, the tree first in the second; every tree run gave the image's first
  run's answers, and the image's second NVFP4 run ended its 256-token summary otherwise from character 1,058: the
  image's own run-to-run variation): NVFP4 96k read 37.49 / 35.51 -> 28.63 / 26.84 s (-24 %), 16k 4.45-4.47 -> 3.48-3.49
  s, the 45k first read 17.88-17.90 -> 13.70 s, the eight turns 9.26-9.27 -> 8.07 s (-13 %); EXL3 3.05 bpw 38.24 / 38.33
  -> 30.20 / 30.12 s (-21 %), 3k 1.15-1.16 -> 0.99-1.00 s, the first read 19.09-19.16 -> 14.93-14.95 s, the turns 7.02
  -> 6.32-6.33 s (-10 %); decode unchanged (its K/V is not on the host there). Timed by parts (NVFP4, a 16k-token
  chunk): the image's sparse attention kernel 1.32 s on the XTX and 1.58 on the XT (0.68 / 0.77 over the staged host K/V
  of `xtx-xt-4x262k`), the tree's 0.53 / 0.61; the XTX then no longer waits for the XT in `o_proj` (0.46 -> 0.22 s) and
  the MoE blocks (0.42 -> 0.17): the chunk 4.96 -> 3.72 s. The gathers from the VRAM pool waited longer than from the
  staging buffer (not measured why).
- **One card** (`xtx`, EXL3 3.05 bpw, the image then the tree, one run each, the same answers): a 74k-token read 38.26
  -> 29.91 s, a 14k one 7.85 -> 5.57 s, three greedy answers 66.3 / 61.1 / 64.5 -> 66.1 / 60.9 / 64.3 tok/s.
- **At 203k on `xtx-xt-4x262k`** (EXL3 3.05 bpw with the launcher's pool, the image then the tree, one run each, the
  same answers): the read 61.66 -> 56.81 s, its 512-token answer 110.2 -> 111.0 tok/s, then a 1.5k-token turn 0.764 ->
  0.758 s with its answer 108.4 -> 112.2 tok/s. NVFP4 (pool 787,500; its turn also takes the 2,400-token slot-cache
  threshold of section 42): the read 57.21 -> 50.65 s, the answer 99.1 -> 102.0 tok/s, the turn 1.130 -> 1.069 s with
  its answer 91.0 -> 93.7 tok/s.
- **`xtx-xt-1m`** (EXL3 3.05 bpw, the image then the tree, one run each, the same answers): a 96k-token read 34.77 ->
  32.27 s, three greedy answers 107.7 / 98.8 / 119.0 -> 111.9 / 100.6 / 121.3 tok/s.
- **What the copy-engine all-reduce still costs the compute.** A kernel trace of a cold read now runs (the long
  reads' large all-reduces no longer go through RCCL, which hung under the tracer): each `hipStreamWaitValue64` is a
  kernel that spins on the GPU until the other rank's flag arrives (`__amd_rocclr_streamOpsWait`, 747 of ~2 ms each in
  a 2.8 s window). Forty such waits of ~1.5 ms beside ten NVFP4 expert GEMMs: 29.9 -> 30.8 ms on the 7900 XTX, 30.3 ->
  31.8 on the XT; a gather of 385 MB of cached experts beside them +3-5 %, host-to-device copies nothing; the GEMMs run
  at the same clock sustained as in a short burst (2.52 / 2.44 GHz). RCCL's kernels spin the same way. Waiting on
  the host instead (a thread polling the flags, then queuing the copy in and the sum) would drop the spinning kernels;
  not tried, as a thread reorders the submissions (above). In serving the expert GEMMs of a 16k-token chunk take
  ~22 % longer than the same GEMMs alone on the five dumped layers' routing; the waits and the gathers explain part.
- **The decode's attention over host K/V at one stage (`FREETOKEN_QSA_DECODE_HOST_STAGES`, kept).** With the K/V
  in RAM (`xtx-xt-1m`, `xtx-xt-4x262k`) a decode step's selected rows cross PCIe; the decode profile's partial kernel
  at four rows took 208 us with two stages and 151-180 with one (looking the next tile's rows up ahead did not help
  there), the same bits; on VRAM K/V no difference. In serving (two pairs, greedy): one request EXL3 3.05 bpw
  +1.7-2.1 % at short context and +3.4-3.8 % at 75-89k, NVFP4 +2.0-2.1 % and +3.0-3.2 %, four requests at once ~+1 %;
  the answers of one request the same in every run (two of the four concurrent answers moved in one EXL3 run, as
  concurrent greedy answers do from run to run).
- **The indexer's selection at depth.** A 210k-token NVFP4 read in 52 s (4,050 tok/s): the selection grows with the
  context, 29 ms of the first 16k-token chunk and 300 ms of the twelfth (~200k), split at the deepest chunk into the
  top-k 150 ms, the scores 137, the K/V pages brought from RAM 83 (the attention's staging, at PCIe speed) and the
  expansion 6. The scoring kernel at one stage and 16 tiles a program (`FREETOKEN_QSA_SCORE_ROWS_STAGES` / `_TILES`,
  kept, the same bits): 26-29 % faster on synthetic scores, in serving the deepest chunk's selection 300 -> 290 ms and
  the read 52.05 -> 51.72 s. The top-k already runs one stage.
- **Together** (`xtx-xt-4x262k`, 300k-token pool; a 96k, a 16k and a 3k-token cold read, then a conversation of a
  45k-token document and eight tool outputs of 1.2-2.1k tokens each answered with up to 128 tokens, then a 256-token
  summary; the tree without both twice, with both four times; every answer the same in all eight runs of each
  checkpoint, the intermediate pair below included): NVFP4 96k read 29.65 -> 26.86-26.90 s (-9 %), 16k 3.77 -> 3.46-3.49
  s, 3k 1.20-1.21 s unchanged, the 45k first read 14.95 -> 13.63-13.86 s, the eight turns 7.61 -> 7.41-7.42 s (-2.6 %),
  decode 98.5 tok/s unchanged; EXL3 3.05 bpw 96k 32.52-32.58 -> 30.16-30.18 s (-7.4 %), 16k 4.11-4.12 -> 3.90-3.92 s, 3k
  1.04 -> 1.00-1.01 s, the first read 16.2 -> 14.91-14.93 s (-8 %), the turns 6.53-6.54 -> 6.32-6.34 s (-3.2 %), decode
  106.6-107.0 tok/s unchanged. (The first server of each series read slower, NVFP4 31.3 and 28.3 s: a cold page cache,
  its PLE phase alone up to 0.7 s longer.) An intermediate pair, one stage and 8 warps without the lookahead (with the
  all-reduces): NVFP4 96k 28.2-29.0 s, EXL3 31.58-31.66 s.
- **The final tree** (all of the above with its defaults, the same workload four times a checkpoint against the same
  references; every answer the same, the decoded ones included): NVFP4 96k read 26.83-27.19 s, 16k 3.47-3.48 s, the
  45k first read 13.65-13.67 s, the turns 7.32-7.43 s, the summary decoding at 101.5-101.6 tok/s against 98.5 (+3.1 %)
  and the turns' answers at a median 104.4-104.6 against 100.9; EXL3 3.05 bpw 30.16-30.21 s, 3.91 s, 14.91-14.95 s,
  6.32-6.33 s, 110.6-111.0 tok/s against 107.0 (+3.6 %), the turns' answers 113.5-113.9 against 109.4. With the
  launcher's pools (EXL3 its profile's 1.05M tokens, NVFP4 787,500) three agents of 20k-token conversations and ten
  tool outputs each, beside a 60k and a 192k cold read: no error, VRAM peaks 17,474 / 23,292 MiB (EXL3) and 19,762 /
  23,512 MiB (NVFP4) on the XT / XTX, host RAM in use up to 95,642 / 110,338 MiB. Four agent sessions (20-90k-token
  reads, tool outputs of 0.2-3k tokens, 64-600-token answers at T 0.6, one request in ten cut short) for 30 and 45
  minutes on EXL3 and 20 on NVFP4: 602, 925 and 348 requests, no error, no degenerate answer.
- **The benchmarks re-measured** (2026-10-29, the build with all of the above; one server per row, the depth sweep to
  the profile's maximum context): one request's greedy decode from 9k to 260k on `xtx-xt` NVFP4 78-96 -> 92-115 tok/s,
  EXL3 3.05 bpw 95-117 -> 117-145, 4.05 bpw 86-94 -> 105-112; on one card `xtx` 36-44 -> 38-47 / 52-58 -> 62-70 / 37-47
  -> 43-56 and `xt` 29-34 -> 30-36 / 41-46 -> 49-56 / 29-36 -> 35-44; reading a new block on `xtx-xt` 1910-2280 ->
  3100-4150 tok/s, on one card 1350-1820 -> 2040-2890; the ~1k-token agent turn on `xtx-xt` 0.7-1.0 -> 0.44-0.69 s, on
  one card 1.0-1.8 -> 0.79-1.40 s; RAM locked +1-2 GiB. These gains add up every build since the last measurement
  (2026-10-16, sections 31 on), not this section alone. One `xt --no-mtp` server decoded its 15 answers at 24.6 tok/s
  for five minutes, then its sweep as usual; started again, the build before and this one gave 34.5 and 34.4 (not
  explained).
- **Not kept.** EXL3's down product with 64-row tiles for each expert's full rows and 32-row tiles for the rest (as its
  gate | up product does), real routing, both cards: 5-7 % faster at 8 warps and 4 tile rows of K, the same bits, under
  1 % of a read. The NVFP4 tiles above. A thread issuing the copy-engine all-reduce (above). The EXL3 decode GEMV at
  two pipeline stages instead of Triton's three: 8-18 % faster alone (the same bits), +0.1-0.6 % decode in serving,
  within the noise; the NVFP4 decode GEMVs were slower at one or two.

## 44. A decode step on both cards, and the int8 GEMVs with Triton's sums in HIP (2026-10-29 and 30)

Where a one-request decode step goes on both cards at once, then the int8 decode GEMVs rewritten with the same sums.
`xtx-xt-4x262k` with a 300k-token pool and `--vision` as the launcher passes it, EXL3 3.05 bpw unless named.

- **Tracing both ranks.** `rocprofv3 --attach` finds no attach thread in the engine's processes, even with
  `ROCP_TOOL_ATTACH=1`. What worked: the server under `rocprofv3 --kernel-trace --selected-regions`, a diagnostic hook
  (not shipped) calling `roctxProfilerResume` / `Pause` around 48 decode steps when a flag file appears, and the ranks
  ended with SIGTERM so that the tool writes their files. Both ranks' timestamps share the host clock.
- **A step is balanced across the cards, and a fifth of it is launch gaps.** EXL3, one request, greedy: 23.0 ms a
  step, 1,356 kernels on each card, ~18 ms of them busy (the all-reduces 1.6 ms on the XTX, 1.2 on the XT, waits
  included) and 4.9-5.1 ms of gaps, ~3.5 µs between any two kernels (10th-90th percentile 3.2-3.8 µs). Between two
  all-reduces each card computes about as long: the MoE stretches 9.82 ms a step on the XTX against 9.71 on the XT,
  the GatedDeltaNet and attention ones 3-10 % longer on the XT, which reaches 72 % of the all-reduces last. A kernel
  faster on one card alone therefore barely shows, as the persistent int8 GEMVs of section 42 did; a gain has to come
  on both. The verify pass is 20.9 ms of the step (1,207 kernels), the three drafts 1.1, 0.8 and 0.8 ms.
- **The gap is the dispatch's.** A chain of 1,000 dependent kernels in a graph: 3.2-3.9 µs a kernel on either card.
  Launched without the AQL barrier bit (`hipExtAnyOrderLaunch`, which survives graph capture) and waiting on a counter
  the previous kernel raises: 2.3 µs for tiny kernels, but 2-3 µs slower for long ones on small grids (the waiting
  programs hold the CUs). `AMD_OPT_FLUSH=0` (system-scope fences) is slower, and `DEBUG_HIP_FORCE_GRAPH_QUEUES`,
  `DEBUG_HIP_GRAPH_MIN_OVERLAP`, `DEBUG_CLR_AQL_DEV_QUEUE` and `ROC_AQL_QUEUE_SIZE` change nothing.
- **The int8 GEMVs at four rows are bound by instructions.** The compiled GDN input projection (7210 x 2560 on the
  XT) runs 1,113 instructions a thread at four rows, with a barrier and a cache invalidation per row for the cross-warp
  sums and two instructions per weight to convert it: ~36 µs of issue for its waves against 39 µs measured, where its
  weights alone take ~26.
- **Only the order of the additions sets the bits.** An int8 weight (7 bits) times a bf16 activation (8 significant
  bits) is exact in fp32, so the products, fused into the additions or not, are the same values; what remains is the
  order of the sums. It was found by matching the Triton kernels' fp32 row sums against candidate orders on random
  data (12 of 12 sums for the order below, the next candidate 10): each thread holds 16 consecutive columns of each
  2048-column half of the tile and adds its 32 products as a pairwise tree of adjacent pairs, the lanes add across
  distances 8, 4, 2, 1 then 16, the warps as (w0 + w2) + (w1 + w3); with 8 warps w pairs with w + 4, then + 2, then
  + 1 (24 of 24); a K-blocked tile adds each block's products to the thread's columns in K order before its tree.
  The hyper-connections' SiLU epilogue and gate mix use Triton's sigmoid, 1 / (1 + 2^(x * -log2 e)) with the hardware
  exp2 and a correctly rounded division (its two compiled forms differ only where 1 + e is 1), and the mix adds the
  streams with fused multiply-adds in stream order.
- **HIP kernels with those sums (`FREETOKEN_INT8_EXACT_GEMV`, kept).** Four tiles at 1-4 rows (1-8 below): the one-pass
  (2, 4096, 4 warps) tile from 2 rows (the GDN projections, the attention output), the 8-warp (4, 4096) tile (attention
  qkv), the K-blocked (1, 2048, 8 warps) tile of the HC down projection with its `hc_silu` epilogue, and the HC up
  projection with the stream mix. A lane, or a whole warp, that would only add zeros past K is skipped (a sum plus zero
  is the sum), all rows share one cross-warp exchange, and the mix reduces two hidden indices' 32 gates together, one
  gate a lane at the end, so their sigmoids run once across the lanes. Every output the same as the Triton kernels' on
  every shape, 1-4 rows, both cards (a million SiLU values among them). Four rows, in a graph, XT / XTX: GDN input
  projection 45.3 -> 33.9 / 47.3 -> 35.1 µs, the output projection 20.3 -> 17.8 / 19.9 -> 15.9, attention qkv 61.7 ->
  40.4 / 43.3 -> 30.5, HC down 13.8 -> 10.4 / 14.4 -> 10.6, HC up and mix 17.8 -> 11.2 / 15.2 -> 10.6; one row about the
  same for the first tile (kept on Triton there), 7-21 % less for the others. In serving (one request, 6 prompts twice,
  greedy then T 0.6; EXL3 two runs against one of the image, NVFP4 one each; every answer the same and the drafts kept
  at the same rate, 512 steps by 512): EXL3 137.9 -> 146.8-146.9 tok/s greedy (+6.5 %), 135.6 -> 144.0-144.2 at T 0.6
  (+6.3 %); NVFP4 129.4 -> 136.9 (+5.8 %), 125.6 -> 132.7 (+5.6 %). The first tile alone gave +3.0 % on both (EXL3 two
  pairs, NVFP4 +2.6 / +2.8 %). With the launcher's pools (EXL3 its profile's 1.05M tokens, NVFP4 787,500; one run each):
  EXL3 133.8 -> 142.1 greedy (+6.2 %), 131.9 -> 139.7 at T 0.6 (+5.9 %), NVFP4 124.7 -> 131.1 (+5.1 %), 121.4 -> 128.0
  (+5.5 %); a 169k-token read then 256 greedy tokens: the read 46.2 / 46.1 s (EXL3) and 40.9 / 41.8 s (NVFP4, the tree's
  server the first started), the decode 113.6 -> 119.5 (+5.2 %) and 101.0 -> 106.1 tok/s (+5.0 %), a 1k-token turn on it
  0.76 / 0.89 s both, its answer +5.3 / +4.4 %; every answer the same. Two and four requests at once were unchanged then
  (their steps run 5-8 rows, which kept the Triton kernels).
- **The same sums at 5-8 rows** (two or four requests decoding), in kernels of their own: rows 5-8 in a second pass over
  the same weight tile (read again from the caches), the HC mix one hidden index a warp; every output the Triton
  kernels', and faster at 8 rows on the XT: GDN input projection 74.6 -> 64.9 µs, qkv 78.2 -> 67.6, HC down 26.2 ->
  19.4, HC mix 26.7 -> 17.1. NVFP4 (300k-token pool, two pairs, 4 rounds of two requests and 3 of four a server): two
  requests 66.3 / 66.4 -> 67.4 / 69.9 tok/s each (+3.6 %), four 30.5 / 30.5 -> 31.6 / 31.4 (+3.4 %), with one kernel for
  1-8 rows (below); with the final kernels (one pair): two requests 66.9 -> 69.9 (+4.5 %), four 30.5 -> 32.3 (+5.7 %),
  one request 129.9 -> 137.3 greedy and 126.0 -> 133.1 at T 0.6 (+5.7 %), EXL3 (two runs against one) 138.1 -> 146.9 /
  147.2 greedy (+6.5 %), 135.7 -> 144.1 / 144.5 at T 0.6 (+6.4 %); every answer the same; with the launcher's pools (one
  server each) EXL3 134.2 -> 142.3 greedy (+6.0 %) and 132.3 -> 140.4 at T 0.6 (+6.2 %), NVFP4 125.3 -> 131.8 (+5.2 %)
  and 121.9 -> 128.3 (+5.3 %). NVFP4 with its launcher pool, a 169.7k-token read then 256 greedy tokens and a 1k-token
  turn (one server each): the read 41.7 / 41.8 s, the decode 91.6 -> 99.3 tok/s (+8.4 %), the turn 0.88 s both and its
  answer 98.8 -> 103.9 (+5.2 %), the same texts; EXL3 the same way (169.8k tokens): the read 46.3 s both, the decode
  108.3 -> 114.0 (+5.3 %), the turn 0.77 s both and its answer 95.9 -> 101.0 (+5.2 %), the same texts. The NVFP4 soak
  below ran the one-kernel version, the EXL3 one the 1-4 row kernels alone. One card (`xtx`, EXL3 3.05 bpw, a 131k-token
  context, one run each): 66.5 -> 67.4 tok/s greedy (+1.4 %), 64.8 -> 66.0 at T 0.6 (+1.9 %), the same answers (there a
  step waits mostly on the missing experts). One kernel for 1-8 rows instead (the 1-4 row path rewritten as its first
  pass) made one request 0.8 % slower (EXL3, two runs each: 145.6-145.9 against 146.6-147.1 tok/s), so 1-4 rows keep
  their kernels. The draft head (64,615 / 78,974 rows) at one row through the one-pass HIP kernel too: 354 -> 253 µs on
  the XT in a microbenchmark, +0.2 % in serving (two runs each).
- **Soaks** (the launcher's pools, three agent sessions at once: 20-60k-token first reads, tool outputs of 0.3-3k
  tokens, 64-400-token answers at T 0.6, one request in ten cut short): EXL3 30 minutes, 799 requests; NVFP4 20 minutes,
  503 requests; no error, no degenerate answer, no GPU fault; VRAM at most 17,484 / 23,456 MiB (EXL3) and 19,791 /
  23,697 MiB (NVFP4) on the XT / XTX, host RAM in use up to 93,025 / 108,829 MiB. The final kernels the same way, EXL3
  30 minutes and NVFP4 15: 834 and 390 requests, no error, no degenerate answer, no GPU fault; VRAM at most 17,497 /
  23,437 and 19,763 / 23,720 MiB, host RAM up to 93,682 / 109,057 MiB.
- **The committed tree, checked again** (the HC down projection's 5-8 rows through the 1-4 row kernel's template,
  their separate kernel being the same code; the launcher's pools, one server each, the image's run after): EXL3 3.05
  bpw 145.9 -> 153.1 tok/s greedy (+5.0 %), 144.1 -> 152.0 at T 0.6 (+5.5 %), two and four greedy requests at once
  75.3 -> 79.3 (+5.3 %) and 40.6 -> 41.9 tok/s each (+3.3 %); NVFP4 124.5 -> 130.9 (+5.1 %), 121.5 -> 129.1 (+6.3 %),
  62.7 -> 66.0 (+5.3 %) and 27.3 -> 28.3 (+3.8 %); the 12 single-request answers the same, no degenerate answer among
  the concurrent ones. The kernels alone in a graph, the median of three passes, XT / XTX at 4 rows: GDN input
  projection (each card's shard, 7210 / 9270 rows) 44.1 -> 34.7 / 48.0 -> 37.8 µs, attention qkv 42.6 -> 33.0 / 36.5 -> 28.9, the output projection 20.7 ->
  16.8 / 18.2 -> 15.5, HC down 9.8 -> 8.3 / 8.5 -> 7.2, HC up and mix 12.5 -> 9.1 / 10.6 -> 8.4 (the figures above
  came from single passes: Triton's qkv on the XT 61.7 µs there, 42.2-43.0 in these three).
- **What a NVFP4 step holds now** (the same trace, with the kernels above): 23.1 ms, 1,219 kernels; the routed experts'
  marlin GEMVs 5.9 ms on the XT and 6.5 on the XTX (gate | up with its SiLU 3.9 / 4.3, down 2.1 / 2.2), the int8
  one-pass tile 2.4, the all-reduces 1.4 / 1.7, the HC kernels 1.8, the router with the shared expert 0.7-0.75.
- **Not kept: an int4 draft head** (`FREETOKEN_DRAFT_INT4`, a scale per 64 columns): the three drafts' LM head read
  165 MB on the XT at 218-245 µs each; in int4, 128-131 µs against 233-237 in a microbenchmark, but the drafts were
  kept less often (512-step windows 3.17 -> 3.11, 3.16 -> 3.01, 3.12 -> 2.93 tokens a step): +0.2 % greedy, +0.3 % at
  T 0.6 (EXL3, two pairs), the same greedy answers.
- **Not kept, again: shared routes in NVFP4's GEMVs** (section 38 dropped them for the launch that wrote the table;
  the expert cache's admission kernel could write it without one). The gate | up and down marlin GEMVs with up to 4
  routes of a slot in one program, each word decoded once and each route's sums as alone (the same bits), timed on
  their own with 28-35 % of the routes shared at four rows: gate | up 67.6 -> 72.8 µs on the XTX, 80.3 -> 90.4 on the
  XT, down +1-2 %; at two rows mixed. The programs that take several routes become the tail.
- **Not kept, again: a fourth draft** (`FREETOKEN_SPEC_VERIFY_M=5`, section 41), now that a verify row costs less:
  EXL3 (two pairs) 146.7 / 146.9 -> 145.7 / 145.7 tok/s greedy (-0.7 %), 144.1 / 144.1 -> 143.8 / 143.9 at T 0.6
  (-0.2 %); NVFP4 (one pair) 136.8 -> 136.5 (-0.3 %), 132.7 -> 130.8 (-1.4 %); the same greedy answers. Section 41
  measured -4.3 % at T 0.6.
- **A trap when testing:** without `--vision` the model gets the plain rope and the fused q / k norms and rope
  (`FREETOKEN_QK_NORM_ROPE`) never run (0 launches in a trace, 706 with it); the launcher's entries pass `--vision`.
  The answers are the same either way.

## 45. Missing experts read whole, the cache's admission (2026-10-30 and 31)

Where a one-request decode step still goes on this build (both cards traced as in section 44), then the expert
cache's missing experts. `xtx-xt-4x262k` with `--vision` as the launcher passes it.

- **The trace, both checkpoints** (300k-token pool, one request, greedy, 48 steps): EXL3 3.05 bpw 21.1 ms a step,
  1,346 kernels, 4.8 / 5.1 ms of gaps (XTX / XT); NVFP4 23.0 ms, 1,219 kernels, 4.2 / 4.5 ms of gaps. Of the EXL3
  gaps, 1,294 a step are 3-4 µs (4.43 ms) and those above 6 µs add up to ~0.3 ms: the dispatch floor of section 44,
  not the host. A hyper-connection (the combine with its norm, the down projection, the mix) takes 1.9-2.2 ms of
  kernels a step and ~290 launches; the three drafts and the head's pass over the verify rows ~3 ms (the draft head
  220-237 µs a draft).
- **Dropped: two dependent kernels in one launch.** The hyper-connection's down projection and its mix (both HIP,
  section 44) in one grid, the mix's programs placed after the down projection's (dispatched in order, they never wait
  on a program not yet started) and waiting on a counter the latter raise: the same bits (eager and in a graph, both
  cards), but 48 layers in a graph at one row 14.70 -> 13.59 µs a layer (XTX) and 16.67 -> 15.93
  (XT), at four rows 16.83 -> 16.71 and 18.87 -> 18.88: the wait across the grid costs about what a launch does.
- **NVFP4's missing experts.** With the launcher's 787,500-token pool the decode steps found 82-95 % of their experts
  in the cache (1.0-4.6 missing a layer and step depending on the text; `--moe-collect-stats`). In the trace above
  (300k-token pool) the gate | up GEMV took 38 µs at the 10th percentile of its calls, 66 at the median, 139 at the
  90th, 84 on average, which the missing experts crossing PCIe would explain (not measured apart in serving). Measured
  apart (48 layers in a graph, the misses read from host rows registered coarse-grained as the engine's banks are), at
  four rows one missing expert added ~29 µs to the gate | up GEMV on the XTX (1.0 MB of rows): the GEMVs read a slot
  being filled straight from the host bank in their tile loop, 64- or 128-byte pieces of each row one tile after
  another, the e4m3 scales a byte a lane. (With fine-grained
  host memory the down projection crossed PCIe at 9-15 GB/s that way; the banks are coarse-grained since section 38.)
- **The program's rows first** (`FREETOKEN_NVFP4_MISS_BULK`). A program whose slot is being filled now copies its
  whole rows (contiguous in the bank and in the slot) from the host into the slot, the scales as 4-byte words, then
  runs its loop on the slot as for a cached expert: the same words, so the same bits (the outputs and the slots are
  those of the tile-by-tile reads and of a slot filled beforehand, both cards; the GPU tests run both ways). Four
  rows, XTX: gate | up with one, two, four misses 80.2 / 106.8 / 178.9 -> 58.7 / 84.8 / 154.5 µs a call, the down
  GEMV within 2.3 µs either way; XT 75.4 / 95.5 / 151.8 -> 55.8 / 71.9 / 129.8, its down GEMV up to 6.7 µs faster.
  One row (the drafts) 50.5 -> 44.9 µs with one miss. Copying the scales a byte a lane first made the XT's down GEMV
  slower than before. In serving (launcher pool, two
  pairs, six prompts twice greedy and at T 0.6): greedy 131.82 / 131.39 -> 136.58 / 136.74 tok/s (+3.6 / +4.1 %),
  T 0.6 128.02 / 127.80 -> 132.85 / 133.17 (+3.8 / +4.2 %), all 24 answers of every arm the same; two requests at once
  63.99 / 65.32 -> 68.03 / 68.50 tok/s each (+5.6 %), four 29.38 / 29.00 -> 31.15 / 31.29 (+7.0 %). After a
  170k-token read, decoding 110.4 -> 114.5 tok/s and the next ~1.5k-token turn's 97.2 -> 101.1, the read itself
  41.7 s both ways, the same answers (a first pair, the copy's arm first, read in 46.1 against 40.9 s; the other order
  gave equal reads, and no prefill runs the copy: cause not found).
- **Dropped: the down rows copied by the gate | up GEMV.** The gate | up programs of a missing expert also copied a
  share of its down rows, so that the down GEMV found them in place: in the microbenchmark faster with two to four
  misses a layer, 1-3 µs slower at four rows without or with one, and in serving 137.04 / 136.61 -> 133.58 /
  133.64 tok/s greedy (-2.3 %), the same answers. The same for EXL3 (below): 145.68 / 145.38 with the tiles alone
  against 144.46 / 143.94.
- **EXL3** (`FREETOKEN_EXL3_MISS_BULK`). The trellis GEMVs read a slot being filled window by window (two words a
  lane per window, out of 96-byte tiles); a program now copies its tiles first, a K row of its NT tiles at a time,
  then decodes them from the slot. In serving with the launcher's pool, the copy at every row count, two pairs:
  142.62 / 143.19 -> 145.68 / 145.38 tok/s greedy (+1.5-2.1 %), 140.73 / 140.72 -> 143.75 / 143.38 at T 0.6, the same
  answers. Measured apart, the copy is faster at four rows with one or two misses (two, XTX: 90.9 -> 69.3 µs), not
  always with four (XT 84.6 -> 93.4), and slower at one row (the drafts: XTX 59.4 -> 66.3 µs, XT 40.9 -> 51.2): it
  now runs from two rows on, its copy 16 words a thread at a time (a 2048-word step, 32 words a thread on the XT's
  two warps, had taken its down GEMV from 78 to 108 registers). That build, two pairs: 143.11 / 142.63 -> 146.11 /
  146.03 tok/s greedy (+2.1 / +2.4 %), 140.65 / 140.73 -> 143.66 / 143.56 at T 0.6, the same answers; after a
  170k-token read 119.6 -> 121.4 tok/s, the next turn 105.5 -> 107.0, the read 46.4 s both ways. Soaks of that build
  (before the admission changes below; agent-like sessions at the launcher's pools, EXL3 30 minutes, NVFP4 20): 855
  and 523 requests, no error, no degenerate answer, no GPU fault; the GPU suite has the image's failures only.
- **The cache's admission, at three and four requests.** A kernel trace of four requests decoding (NVFP4, the
  launcher's pool, 8 rows a step): 69.8 ms a step, of which the expert GEMVs 44 (gate | up ~595 µs a call on the XTX,
  down ~299) and the admission 64-68 µs a call; the XT waits 8.4 ms a step in the all-reduces for the XTX, which reads
  55 % of every missing expert: the expert GEMVs with their misses take most of these steps. The admission measured
  apart (a pool of 9,077 slots, 40 routes, 48 calls in a graph): ~2.6-2.9 µs a miss for picking the victims (one
  argmin over the pool each) and ~3 µs a miss for copying the small banks, its copier programs taking the misses one
  PCIe round trip after another. Copiers in eight slices (`FREETOKEN_MOE_ENSURE_COPIERS`) take them at once (2 / 4 /
  8 misses 22.5 / 33.5 / 55.1 -> 20.0 / 26.2 / 41.0 µs); for NVFP4 the GEMVs' copy now takes the global scales too
  (`FREETOKEN_NVFP4_MISS_GLOBALS`) and the admission copies nothing (15.2 / 31.3 µs at 2 / 8 misses). The same plan
  and words; in serving NVFP4 one request +0.3 / +0.9 %, two requests +1.4 %, four the same (one pair, rounds 29.5-33
  tok/s), EXL3 +0.6 / +0.3 %, the same answers. Choosing every victim first and installing them at once (as flashlib's
  streaming strategy does) was slower at two misses and 2.6 µs faster at eight: dropped.
- **Dropped: each card's own expert cache.** The ranks plan their caches on their own memory, then all take the
  smallest plan, which leaves 3.5 GiB of the XTX free after the graphs with NVFP4 (its plan 9,642 slots, the XT's
  9,077). Nothing needs the ranks' slots to agree (each reads its slice of an expert from its own slot or its own host
  bank; the paths are decided from the chunk and the common pages), and with each rank at its own size NVFP4 gained
  (the launcher's pool) 137.90 / 137.83 -> 139.72 / 139.34 tok/s greedy, 133.88 / 133.85 -> 135.59 / 135.66 at T 0.6,
  two requests 67.71 -> 71.51 tok/s each, four 31.79 -> 33.27, every answer the same (EXL3: the XT gets the extra
  slots; no change measured). But the agent-like soak's first 20-60k-token reads ran the XTX into its allocator cap
  (an out-of-memory two minutes in, 21.76 of 21.84 GiB allowed). With the common plan the XTX had kept ~1 GiB free at
  its peak in the earlier soak (23,534 of 24,560 MiB used); the 565 slots more (~0.8 GiB) left too little under the
  cap. A smaller share of that surplus was not tried.
- **At two to four requests EXL3 serves faster than NVFP4 here** (the launcher's pools, this build):
  85.0 / 43.9 tok/s a request at two / four requests against NVFP4's 67.7-69.6 / 31.1-31.8 (two runs). A four-request
  NVFP4 step reads an estimated ~20 missing experts a layer (from its expert GEMVs' time against the microbenchmark's,
  ~1.5 MB each on the XTX; the recorded one-request routes replayed as four requests of two verify rows through the
  9,077-slot LRU give 13.5): EXL3's experts are 0.74 + 0.37 MB on the XTX and its cache holds 26 % more of them.
- **The next layer's experts predicted and copied early: not yet.** The next layer's router applied to this layer's
  input (as for short prefills) was recorded over 2,000 decode steps (NVFP4, the launcher's pool, 12 answers), and the
  steps replayed through an LRU cache of the engine's 9,077 slots: 2.26 missing experts a layer and step; admitting
  each layer's top 10 predicted ones it lacks (at most 4) while the layer before computes leaves 27 % fewer misses but
  copies 59 % of the predicted experts for nothing (61 % more experts across PCIe in all), the top 6 22 % fewer for
  28 % more, the top 4 16 % for 15 %; the share of the copies used stays at 40-63 %, and asking two of the four rows
  to agree does not raise it (53 %).
  A prototype (the prediction in the router's and the top-k's launches, the admission in the cache's, the copies by
  extra programs of the gate | up GEMV) gave the same answers but 136.61 -> 117.63 tok/s greedy, the predicted
  experts likely competing for the PCIe time of the layer's own misses (not measured apart). Copied during the next
  layer's attention or GatedDeltaNet part, where the expert GEMVs do not use PCIe (how busy it is there was not
  measured), the top 6 would at best save ~0.5 of the 2.26 misses a layer and step; not built.
- **Dropped again: the hash in 24-bit multiplies** (section 41's, as inline assembly): the same weights (16 outputs a
  card), alone at four rows gate | up 3.6-5.1 % faster (55.1 -> 53.1 µs on the XTX, 44.9 -> 42.6 on the XT) and down
  0.3-4 %, in serving 146.11 / 146.03 -> 146.16 / 145.63 tok/s greedy and 143.66 / 143.56 -> 144.17 /
  143.59 at T 0.6: nothing.
- **The admission's victims in one pass** (`FREETOKEN_MOE_ENSURE_STRIPES`). Its one argmin over the 9,077-slot
  pool a miss (~2.7 µs each) is gone: the pool is read as 128 interleaved stripes, each stripe's least recently used
  slot found in one reduction, and miss i takes the slot of stripe (i + a point moving with every call) mod 128. The
  plan goes through its two arrays (the missing experts by rank, the victims by stripe) and one barrier. Replayed over
  the 2,000 recorded steps the stripes miss as often as the whole-pool LRU (-0.1 % at four requests, +0.5 % at one).
  48 calls in a graph, 7900 XTX: 40 routes 12.5 / 15.3 / 20.5 / 31.5 µs at 1 / 2 / 4 / 8 misses -> 12.8 at any
  count, 80 routes 18.4 / 21.8 / 27.2 / 40.6 -> 18.4. A first version that matched misses and stripes with
  [128, 128] reductions in registers cost 15.6 µs at 40 routes and 29.5 at 80 whatever the misses, and a sequential
  fallback compiled beside the stripes took 16.3 µs at one miss (12.5 alone): the stripes now serve from one miss on.
  Predicted from the recorded misses a call (27 % of one-request calls have none, a four-request call 13.5 on
  average): 0.76 -> 0.57 ms a step at one request, 2.77 -> 0.90 at four. In serving, two pairs: NVFP4 138.33 /
  137.90 -> 138.71 / 138.81 tok/s greedy, 134.33 / 134.21 -> 134.59 / 134.67 at T 0.6; EXL3 146.67 / 146.59 ->
  147.37 / 147.22, 144.75 / 144.66 -> 144.97 / 145.16; the same answers. Four requests (one pass): NVFP4 31.86 ->
  32.24 tok/s a request, EXL3 44.44 -> 44.94; two requests within the noise (69.57 -> 69.07, 85.59 -> 85.34).
- **Experts used again kept longer** (`FREETOKEN_MOE_HIT_BONUS`). The same 2,000 steps replayed against other ways of
  choosing victims: the optimal one (which knows the future) would miss 54 % less at one request, 60 % less at four,
  so the LRU leaves room. Stamping the slots a call finds in place B calls ahead of the clock, and the slots it fills
  at the clock, keeps an expert used again over one used once: B = 480 (about ten decode steps) 1.8 / 2.2 / 6.6 %
  fewer misses at one / two / four requests with NVFP4's 9,077 slots, 0.1 / 7.7 % at one / four with EXL3's 11,458
  (whole-pool LRU; with the stripes, NVFP4 1.6 / 5.9 % at one / four);
  B = 960 missed 4.5 % more at four (the recently used then hold the pool and new experts leave first), stamps
  weighted by a decaying use count or rarely used experts admitted lower did at best 7.5 %. The kernel stamps
  `step + B` and keeps the slots stamped by the call (now `step + B`) out of the victims. One request, two pairs:
  NVFP4 138.67 / 138.59 -> 139.54 / 139.78 tok/s greedy, 134.81 / 134.72 -> 135.21 / 135.43 at T 0.6; EXL3 147.23 /
  147.13 -> 147.57 / 147.54 and 145.21 / 145.12 -> 144.97 / 144.89; the same answers. Several requests, two passes in
  either order (tok/s a request): NVFP4 two requests 69.07 -> 70.86 and 70.13 -> 71.85, four 32.24 -> 33.68 and
  32.18 -> 33.42; EXL3 85.34 -> 86.44 and 86.17 -> 86.51, four 44.94 -> 45.97 and 44.18 -> 46.30. On by default.
  A review before the push found two older kernels that took any slot stamped at or past the clock as stamped by their
  own call: the short-prefill planner and the hybrid admission. With stamps ahead, a prefill at three or four requests
  (most of the pool used within ten steps) could run short of victims and give away a slot holding one of its routed
  experts; a test planning a prefill over slots all stamped ahead failed that way (a routed hit moved). Both now
  exclude only their own call's stamps, as they effectively did before the bonus.
- **EXL3 at four requests, traced** (the striped admission, before the hit bonus; the launcher's pool, 8 rows a
  step): 50.1 ms a step, the trellis GEMVs 24.2 ms of it on the XTX against 16.9 on the XT (their 384- and 256-wide
  slices of every missing expert), and the XT waiting 7.6 ms a step in the all-reduces (XTX 2.2): as with NVFP4, the
  XTX's PCIe link sets the pace.

## 46. The decode's K/V rows kept in VRAM, the indexer's top-k at 16 warps (2026-11-01 and 02)

With the K/V in RAM (`xtx-xt-4x262k`), a long conversation's decode reads the K/V rows its sparse attention selects
across PCIe at every step. This section keeps the rows read lately in VRAM (`FREETOKEN_QSA_DECODE_CACHE`, on by default
with the K/V in RAM; bit-exact).

- **What it costs first.** A cold kernel (12 layers with their own selections, a 192k history, one request) reads host
  K/V at 18-24 GB/s of distinct rows, 88-151 µs a call against 18-33 µs with the same rows in VRAM: PCIe-bound. (The 20
  µs an earlier microbenchmark gave were the L2 keeping the rows between replays.) In serving at 192k (NVFP4, one
  request, 48 traced steps): 2.35 ms of a 28.2 ms step, 158 µs a call over 14.9 calls a step (the MTP head's included).
- **What a step selects.** The selections of one 170k-token decode (NVFP4, greedy, 3.36 rows a step) recorded per layer:
  the verify rows select 1.4-2.2k tokens besides row 0's (3,866 distinct a call), and row 0 shares 62-77 % of its tokens
  with the previous step's rows. Replayed against VRAM policies: the previous step's rows kept -> 45 % of a call's
  tokens still from the host; a least-recently-used set of 8k / 16k / 32k tokens a layer -> 29 / 19 / 12 %; the last 64k
  positions -> 46 % (no locality worth a window).
- **Versions.** (1) The attention's first rows writing next step's copy: -22 % a call (the rows still read the same
  tokens across PCIe each). (2) A copy kernel first, each token once a request, into one of two buffers: -42 % a call in
  a microbenchmark; in serving (one pair) nothing on the answer after the read, +2.9 % on the next turn. (3) A
  clock-hand cache per request, 13k slots, the copy taking only the tokens no slot holds: -44 % a call; in serving at
  192k the attention 2.35 -> 0.6 ms a step plus 0.7 ms of copy (traced), +4 % decode with both checkpoints (two pairs).
  (4) The slots shared by the requests (~52k a layer with the 787,500-token pool): 343 tokens a call from the host
  instead of 1,053, the copy 0.32 ms a step. With the copy also fused into the selection's expansion kernel (a launch
  fewer a layer), (4) was as fast as (3) at long context and 0.5 % slower at short context: the fusion not kept.
- **Kept**: (4) with the copy as its own launch; traced at 192k (NVFP4, 48 steps), the attention 0.52-0.61 ms a step and
  the copy 0.31-0.32 ms (2.35 ms without the cache). Two pairs each, the same answers: one request at 192k, NVFP4
  115.8-116.0 -> 122.1-122.2 tok/s mid-answer (+5.5 %), the next turn 114.4-114.7 -> 119.4-119.5 (+4.3 %); EXL3 3.05
  124.8-125.1 -> 132.4 (+6.0 %), 120.0-120.1 -> 125.3-125.4 (+4.4 %); short prompts -0.4 % with both (likely the extra
  launch, not measured apart). Two agents at 113k: NVFP4 65.4-65.5 -> 69.2 tok/s each (+5.7 %), EXL3 81.2 -> 87.0 (+7.1
  %, one pair); three agents NVFP4 47.0 / 50.5 -> 53.7 / 54.0, EXL3 59.9 -> 63.4 (one pair). Three agents' answers
  change from run to run without the cache as with it (four runs a side on one server: NVFP4 two runs off the others'
  answers without, none with; EXL3 three different sets of answers without, two with): the prompts prefilled together
  differ with the timing (how-it-works.md); one or two agents' answers are identical across all arms.
- **Both together against neither** (two pairs each, the same answers, another 192k document): NVFP4 116.4 ->
  124.4-124.9 tok/s mid-answer (+7.1 %), the next turn 109.5-109.6 -> 114.7-115.0 (+4.9 %); EXL3 3.05 112.7 ->
  120.8-121.0 (+7.3 %), the next turn 102.8 -> 106.3-106.6 (+3.6 %, a short answer); short prompts -0.1 % (NVFP4) and
  +0.1 % (EXL3). Four agents at 113k (one server a side, two passes, answers changing between runs): NVFP4 39.1 / 39.7
  -> 44.4 / 44.5 tok/s each (+12.9 %, most of it the slowest request of each pass: 30.0 and 31.3 -> 42.2 and 42.9), EXL3
  49.4 / 50.1 -> 53.8 / 54.2 (+8.7 %). Soaks of 20 minutes, three agent sessions (20-60k reads, tool turns, one request
  in ten cut short): NVFP4 563 requests, EXL3 582, no error or degenerate answer, the cards' VRAM peaks within ~0.4 GiB
  of an earlier build's soaks without the cache; 40 minutes with four sessions (NVFP4): 1,106 requests, none failed. On
  `xtx-xt-1m` (EXL3 3.05, ~46k slots a layer, two pairs, the same answers): the next turn at 192k 111.8-111.9 ->
  119.4-119.6 tok/s mid-answer (+6.9 %); the answer after the read 112.9 / 129.5 -> 139.0 (the arms without the cache
  varied, with it not); short prompts +0.3 %. With the 525,000-token pool (two NVFP4 agents, ~32k slots a layer, one
  pair, the same answers): 131.5 -> 140.8 tok/s mid-answer (+7.1 %), the next turn 120.4 -> 127.5 (+5.9 %), short
  prompts +0.1 %. Without the MTP head (`--no-mtp`: one row a call, overlapped scheduling; NVFP4, one pair, the same
  answers): 70.9 -> 75.1 tok/s (+6.0 %), the next turn 67.8 -> 72.0 (+6.2 %), short prompts +0.4-0.6 %.
- **Reviewed** (an independent reading of the code, nothing run): no way found for the attention to read a row that is
  not the request's current one in the normal paths (a prefill always runs before a request slot changes owner and
  clears the tags; prefill and decode never share a forward; the margin covers the verify and draft rows). Two findings,
  fixed: with overlapped scheduling the prefix cache can point a decoding request's pages at the tree's copy of the same
  tokens without a prefill in between, so a slot's tag now holds the physical page too and such a token is read across
  PCIe again (a test: it failed before); and a runtime rebuild of the pool (no MTP head) replaced the staging buffer
  under the cache, which is now carved anew (not tested: no rebuild was run).
- **Not kept: the next tile's lookups ahead** in the cached attention (index, page, slot, tag while the tile loads): 58
  -> 81 µs a call on the XTX, 70 -> 91 on the XT (more registers spilled).
- **The cache load as the host load's fallback** (`tl.load(cache, other=tl.load(host))`) makes the cache load wait for
  the host one: two independent loads and a select are 14-15 % faster in the attention, though they spill more.
- **A trap.** One load through pointers selected between the host slab (a storage past 2 GB: no 32-bit range hint) and
  the cache (with the hint) fails AMD's pointer canonicalization at compile time ("'tt.addptr' op failed to verify that
  result type matches ptr type"): the tests, with small allocations, passed, and the server failed at graph capture. A
  test now builds the slab past 2 GB.
- **The indexer's top-k at 16 warps for a decode step** (`FREETOKEN_QSA_TOPK_DECODE_WARPS`), now the largest part of the
  context's cost in a decode step (0.77-0.82 ms at 192k): its split and merge programs at 16 warps instead of 8 for up
  to 16 rows. An exact selection, so the same winners whatever the launch. 4 rows, 20-65k live columns: 32.3-34.4 ->
  25.4-27.8 µs a call on the XTX, 38.3-41.0 -> 30.3-34.4 on the XT; at 1024 rows 16 warps are ~6 % slower, so a prefill
  keeps 8. In serving at 192k, the same answers: NVFP4 130.4-130.7 -> 132.3 tok/s mid-answer (+1.3 %, two pairs), EXL3
  126.1 -> 127.6 (+1.2 %, one pair); short prompts +0.1-0.2 %. Also tried: a merge at 4 warps and 4096-column chunks
  (slower), 4-, 6- or 8-bit digits (no better), a 32-warp split with an 8-warp merge (27.2-29.8 µs on the XTX, 31.6-34.6
  on the XT: close; not taken further).
- **Starts.** 2 of the ~85 server starts of the night failed while loading the weights (an illegal address, `sq_intr`
  errors on one card), before any attention ran, one of them with the cache off: the rare start fault of section 48.

## 47. Near the window, the router and the indexer's scoring for a decode step, EXL3's epilogue, lane moves (2026-11-02 and 03)

The long-context numbers of the sections before were taken at 170-192k, the size of the test document then, not a
choice: this section measures near the window (a 255,030-token read, a ~1.2k-token turn and their answers inside
262,144), on a corpus frozen for the night (the documentation and the engine's sources, cut by the tokenizer at 255k,
192k and 120k), so that editing the docs no longer changes the prompts.

- **Section 46's cache and top-k at 255k** (both on against both off, one pair a checkpoint, the same answers): NVFP4
  121.2 -> 129.5 tok/s mid-answer (+6.9 %), the next turn 138.4 -> 145.0 (+4.8 %); EXL3 3.05 133.4 -> 142.7 (+7.0 %), the
  next turn's short answer 97.0 -> 100.9; short prompts unchanged. The read takes 61.7-63.2 s (NVFP4), 70.7 s (EXL3).
- **Where a step goes after a 255k read** (NVFP4, one request, a 700-token answer about the code, 48 traced steps):
  27.75 ms. The routed experts' GEMVs 10.1 ms on the XTX (8.7 on the XT), the int8 dense GEMVs 2.4, the host
  all-reduces 1.8-2.0 (most of it one card waiting for the other), the hyper-connections ~2, the context's kernels ~2.1
  (the sparse attention 0.58-0.66 ms, its rows' copy 0.39, the indexer's scoring 0.47-0.57, its top-k 0.50-0.53), the
  gaps between launches 4.3-4.5. The same prompt on a 1k-token document: 25.45 ms a step, the experts 9.0 ms: most of
  the experts' time is this kind of text's misses, the context adds ~1 ms there. EXL3 3.05 after the 255k read: 24.27
  ms a step.
- **After a long read the expert cache misses more** (`--moe-collect-stats`): 82.8 % hits and 4.4 misses a
  layer-step over the first decode interval after the 255k read, 89-94 % and 1.2-3.0 on short prompts, back within tens
  of steps. A staged prefill borrows the cache's first 1,024 slots (11 % of 9,077) for its whole-layer buffers and
  clears them: ~1.5 GB to fetch again after a long read, ~60 ms once at 25 GB/s (estimated, not timed). Not worth
  changing.
- **The indexer's scoring of a decode step's rows together** (`FREETOKEN_QSA_SCORE_DECODE_ROWS`, kept): the one-row
  kernel read each layer's compressed keys once per verify row; section 33's multi-row kernel (the same bits as the
  one-row one) now takes a decode step's rows of one request, 4 a program (2 tiles, one stage, 4 warps). 4 rows 255k
  deep, 12 layers: 37.3 -> 29.6 µs a call on the XTX, 47.1 -> 35.1 on the XT, the same logits. In serving at 255k
  (measured with the router's 2-row-slice HIP version below, which gave nothing at short context): +0.6 % decode
  (NVFP4), +0.8 % (EXL3), the same answers.
- **The router | shared gate-up launch in HIP** (`FREETOKEN_ROUTER_SHARED_HIP`, kept). Triton's layouts read from the
  production kernel cache (an offline compile, without the runtime's divisibility hints, showed one byte a lane, a
  misleading layout), the sums reproduced: the router's 8-column trees over 16 lanes and its four splits in order, the
  gate | up's 16-column trees over 32 lanes at the K-blocked tile (NVFP4) and the one-pass tile (EXL3); the same bits at
  the first try. Versions: one block a Triton tile with every load hoisted spilled (up to 190 registers) and ran 2.5x
  slower at 4 rows; the router in 2-row slices with the gate and the up on their own warps ran faster in a
  microbenchmark but not in serving, where its 4-row variant still spilled; at 3-4 rows two warps a weight row, no spill
  (207 registers). Cold (rocprof, a 128 MB write between layers): 4 rows 18.9 -> 13.9 µs on the XTX, 22.0 -> 15.2 on the
  XT; 1 row 15.0 -> 13.0 / 15.8 -> 14.2. Traced in serving: 0.68 -> 0.53 ms a step on the XTX, 0.75 -> 0.68 on the XT.
- **The lanes' sums by DPP** in the HIP kernels of section 44 (kept, no switch: the same additions): HIP's `__shfl_xor`
  goes through `ds_bpermute` (the LDS), Triton's reductions through DPP row moves and `permlanex16`. Attention qkv at 4
  rows 27.3 -> 25.6 µs on the XTX, 31.9 -> 30.0 on the XT; traced in serving the hyper-connection kernels 1-5 % and qkv
  3.5-4.7 % shorter.
- **The three together against the build before them** (`xtx-xt-4x262k`, the same answers in every arm): NVFP4 short
  prompts 139.5 / 139.0 -> 140.0 / 140.2 tok/s greedy (+0.4 / +0.9 %, two pairs), 135.1 / 135.0 -> 135.8 / 136.2 at T 0.6;
  after the 255k read 130.1 -> 130.9 mid-answer (+0.7 %), the next turn 145.9 -> 147.0 (+0.7 %); EXL3 3.05 147.3 -> 148.7
  greedy (+1.0 %), 144.7 -> 146.0 at T 0.6, after the read 143.1 -> 145.2 (+1.5 %, one pair). With the epilogue below
  too, two agents on one 120k document (two passes a side, the same answers): NVFP4 70.7 / 72.8 -> 71.5 / 73.9 tok/s each
  (+1.2 / +1.5 %), EXL3 85.4 / 88.7 -> 86.3 / 89.9 (+1.0 / +1.3 %).
- **EXL3's epilogue in the kernel that sums the routes** (`FREETOKEN_EXL3_DECODE_EPILOGUE`, kept): with EXL3 the routed
  sum is already one row a token when the epilogue runs, so the kernel that sums the routes applies it (the row as
  stored, added onto 0, then routed + gate x shared, a multiply and an add); the gate, a 16-warp sum in the Triton
  epilogue, comes from one more block a row of the HIP router launch, the 16 warps' tree emulated (the same bits as
  `shared_gate_sigmoid` on every test). One pair, the same answers: 148.7 -> 150.1 tok/s greedy (+1.0 %), 146.0 -> 147.5
  at T 0.6, after the 255k read 144.9 -> 146.4 mid-answer (+1.1 %); a 10-minute soak (three sessions) 297 requests, none
  failed.
- **NVFP4's epilogue in its down projection's kernel** (`FREETOKEN_NVFP4_DECODE_EPILOGUE`, kept). NVFP4's routes come
  out of separate programs, one a route and block of rows, so the sum cannot run in one of them as EXL3's does: each
  program stores its rows, then the last of a token's ten over the same rows (an atomic counter after a barrier, the
  others' rows read back from L2, the counter reset by that program) adds them in order, rounds, and computes routed +
  gate x shared, the gate from the HIP router launch. One launch fewer a layer (1,234 -> 1,183 kernels a step), the
  down GEMV 2 µs longer a call: traced 25.29 -> 24.97 ms a step. Two pairs, the same answers: +0.9 / +0.9 % greedy,
  +0.9 / +0.9 % at T 0.6, after the 255k read +0.8 % mid-answer, +0.9 % on the next turn; a 10-minute soak, 272
  requests, none failed. The arm run first read its prompts slower (66.8 against 64.0 s): editing the kernels' file
  had changed every one of its kernels' cache keys, and 14 prefill variants compiled during its reads.
- **Not kept.** The shared down projection with the router's top-k in HIP: the same bits (ties, NaN and -inf picks
  tested) but twice as slow as Triton cold (13.9 against 6.0 µs at 4 rows); its first microbenchmark, 24-48 layers of
  ~0.9 MB, kept the weights in the 96 MB infinity cache and showed it faster. More outputs a block for the one-pass int8
  tile (activations read once for 4 or 8 output rows): faster at 1-3 rows, slower at 4 (215-249 registers); two outputs a
  block for the hyper-connections' down projection: slower (9.3 against 7.2 µs on the XTX at 4 rows; 168 blocks for 96
  CUs). The MoE epilogue (the routed sum, the shared expert's gate and mul-add) inside the host all-reduce kernel, one
  launch fewer a layer: the same bits (also between the two ranks in serving), but its one 512-thread block took 11.7 µs
  at 4 rows against the Triton kernel's 4.3 (4 blocks of 16 warps), on the all-reduce's path: NVFP4 -0.8 % greedy and
  -1.2 % after the 255k read, EXL3 unchanged. Copying predicted experts during the next layer's attention / GatedDeltaNet
  part (the variant section 45 left): PCIe is free there (a copier alone 24-28 GB/s), but a copier beside the GDN
  projections slows them 16-53 %; with the predictor's 41-55 % precision, ~1-2 % at best for a large change.
  NVFP4's down projection in HIP: in a 48-layer graph, 4 rows, 40 experts read cold, the Triton down GEMV took 33.0 µs a
  layer against 23.6 for a plain read of the same bytes (the gate | up 51.1 against 45.5), ~2 µs of it its copy plan's
  lookup (a block reduction with barriers in every program, even without a miss). Its compiled code, read from the
  production launcher (a word's 8 products as one fma chain onto +0, the partial updated by one fma with the scale,
  each lane's pair, then the lanes at distances 4, 2, 1), redone in HIP with 4 lanes a row, 16-byte loads, the
  activation row in LDS and the plan by one ballot a wave: the same bits at the first try (1,728 cases a card), 4 rows
  33.7 -> 28.2 µs on the XTX, 32.8 -> 28.4 on the XT, and with missing experts read from host memory 55.6 -> 38.9 µs
  (one a layer) to 165.2 -> 92.9 (four), once its copy issued every read before its writes (a loop of read then write
  waits a PCIe round trip for each piece). In serving it was slower: -0.6 to -1.1 % with the serialized copy, -0.2 to
  -0.4 % with the fix, the same answers; traced, 67 µs a call against Triton's 62. The bench replays the same host rows
  (some of them probably cached on the way: ~50 GB/s a miss is more than PCIe carries) and its experts are random,
  where a verify step's rows share many; not taken further.
- **Traps.** A decode step waits on values the host writes (the PLE rows' wait-sync, the staged inputs): compile jobs on
  the host during a trace gave 5-9 ms stalls (`__amd_rocclr_batchMemOp`, 2.5 ms a step at 120k). A JIT module's build is
  found by its name and version string, not by its source: a test container on a kernel-cache volume that had built
  another version of `int8_gemv_exact` under the same version loaded that build (49 tests failed on its old signature).
- **All of it against the build before it** (two interleaved pairs a checkpoint, the same answers in every arm): NVFP4
  139.5 / 139.1 -> 140.6 / 140.1 tok/s greedy (+0.8 / +0.8 %), 135.2 / 135.2 -> 135.9 / 136.3 at T 0.6, after the 255k
  read 130.0 -> 131.6 mid-answer (+1.3 %, one pair); EXL3 3.05 147.5 / 146.8 -> 150.1 / 149.8 greedy (+1.8 / +2.1 %),
  144.8 / 144.7 -> 147.4 / 147.6 at T 0.6, after the read 143.1 -> 146.4 (+2.3 %). Soaks of 20 minutes (three sessions):
  NVFP4 546 requests, EXL3 584, none failed, no error in the logs; the XTX's VRAM peak 23,532 MiB (NVFP4), 23,290
  (EXL3). NVFP4's epilogue below came after these and adds its own +0.8-0.9 %.

## 48. Where the two cards wait, what a GEMV cannot carry, launches folded into the top-k, the norms, the all-reduce and the PLE gate (2026-11-05 and 06)

- **Where the two cards wait.** The host all-reduces align the ranks' traces (their ends agree within 0.3-0.4 µs), so a
  step splits into phases, the kernels between two all-reduces, and each phase shows which card arrived last (NVFP4, one
  request, `xtx-xt-4x262k`; 255k read / 1k document): the MoE phases end on the XTX 0.49 / 0.70 ms a step later than on
  the XT, the attention and GatedDeltaNet phases on the XT 0.64 / 0.61 ms later. Both cards hold the same number of
  expert slots (the cache's plan is the smaller card's), but `FREETOKEN_TP_SPLIT=0.55` gives the XTX 352 of an expert's
  640 rows against 288: 1.22x the bytes of a missing expert over the same PCIe 4.0 x16 link (both cards on the CPU's
  lanes). The attention and the hyper-connections are split evenly or replicated, and the XT is the slower card. A
  perfect balance would save the sum of the phases' maxima minus their means, ~0.65-0.79 ms a step (~3 %); a different
  split moves terms between the two partial sums the all-reduce adds, so it changes the bits.
- **The LM head's verify pass is at the card's bandwidth.** The vocabulary is 248,320 tokens: the XTX's shard (~350 MB
  of int8) is read in 397 µs at 3 rows, ~880 GB/s of the card's 960; the drafts' reduced head reads its rows at ~857
  GB/s. Nothing left there.
- **A GEMV does not take another kernel's work for free.** Two fusions gave the same bits and lost: the
  hyper-connection's combine and RMSNorm (`_hc_combine_rmsnorm_kernel`, 95 launches a step) inside the HC down
  projection's HIP kernel: its sums reproduced from the compiled Triton kernel (each thread's 32 values as registers `8
  rr + j` of element `1024 rr + 8 t + j`, a pairwise tree, the lanes at distances 8, 4, 2, 1 then 16, the warps as `(w0
  + w2) + (w1 + w3)`, a correctly rounded division by 2560, `v_rsq`; the combine `fma(inj, block, res)`, the norm weight
  `fma(y, w, y)`), the same bits at the first try, but every block must redo the norms of all its columns: 48 layers in
  a graph 11.1-11.8 µs a layer separate against 15-28 fused at 2-4 rows. And the GatedDeltaNet's causal conv update as
  the epilogue of the input projection's HIP kernel (a block owns its two channels for every row: no work done twice):
  the conv's bf16 products are `v_dot2_bf16_bf16` with a zero second lane, which rounds toward zero on gfx11 (clang's
  `__bf16` builtin for it returned wrong values; inline assembly gives the instruction), the same bits for the outputs,
  the states and the rollback snapshots, but the projection's kernel ran 1.2-3.4 µs slower from the epilogue's structure
  alone: 36 layers 36.8 / 39.0 µs a layer separate against 37.1 / 41.8 fused at 3 / 4 rows. These GEMVs are bound by
  latency and occupancy; a small kernel and its gap cost ~4.3 µs in a graph, not the 7 a trace's durations suggest.
- **The sparse attention's next rows looked up ahead at decode** (index and page, then also the decode cache's slot and
  tag), as the prefill profile does: the same bits, slower (4 rows, 255k, 12 layers, cold: 33.4 -> 47.6 / 54.0 µs a call
  on the XTX). Not kept.
- **The selection's expansion in the top-k kernel and the K/V store in the norms' launch** (`FREETOKEN_QSA_TOPK_EXPAND`,
  `FREETOKEN_QK_STORE_KV`, kept): integer indices and copies, two launches fewer a QSA layer. One pair, the same
  answers: NVFP4 +0.3-0.5 % on every short prompt, +0.5 % mid-answer after a 255k read; EXL3 3.05 bpw +0.5-1.0 %, +0.8
  %.
- **The LM head's candidates gathered through host memory, the PLE gate in one launch, the combine in the all-reduce**
  (`FREETOKEN_HOST_ALLGATHER`, `FREETOKEN_PLE_GATE_FUSED`, `FREETOKEN_HOST_AR_HC_COMBINE`, kept). The candidates'
  all-gather (three a step) went to RCCL: its kernel took 15-18 µs with gaps of 7-12 µs around it; through the
  all-reduce's slots and sequence counter it takes 7-11 µs. The PLE gate's eight bf16 launches (torch divides by the CPU
  scalar sqrt(hidden) as a multiplication by its fp32 reciprocal) in one, checked on every bf16 input. The
  hyper-connection's combine and RMSNorm after each block (95 launches a step) in the launch of the block's closing
  all-reduce: block 0 all-reduces and raises a flag, one block per row and stream redoes the Triton program in HIP (two
  ranks, eager and in a graph: the same bits); the last of them resets the flag for the next launch. Traced (short
  prompt, NVFP4): 1,153 -> 1,051 kernels a step, 23.76 -> 23.59 ms, the gaps 4.05 -> 3.68 ms but the all-reduces 1.67 ->
  2.32 ms: with element loads the combine in the all-reduce cost about what its launch and kernel had. One pair, the
  same answers: NVFP4 +0.5 % greedy, +0.6 % at T 0.6, +0.5 % mid-answer after a 255k read; EXL3 3.05 +0.7 / +0.7 / +0.7
  %. Then 16-byte loads and stores, and the residual and the norm weight read while block 0 waits for the peer (against
  the element version, one pair, the same answers): NVFP4 +0.7 % greedy and at T 0.6, +0.5 % after the read; EXL3 +1.1 /
  +1.0 / +0.9 %; traced 23.59 -> 23.20 ms a step, the all-reduces 2.32 -> 1.97 ms.
- **The indexer's top-k at 32 warps** (`FREETOKEN_QSA_TOPK_DECODE_WARPS`, kept): the selection is a set (the lowest
  column wins a tie), the same at any warp count or digit width, so the split path's warps are free to tune. In a
  microbenchmark the first variant run is always slower (the same merge configuration 16.6 against 9.6 µs), so it was
  decided in serving: after a 255k read (NVFP4, 3-4 rows) the split and merge took 0.49 -> 0.37 ms a step on the XTX,
  0.52 -> 0.39 on the XT. The expert cache's ensure kernel was swept the same way (4-32 warps, the same plans): 16, its
  default, is the fastest.
- **All of it against the build before it** (`xtx-xt-4x262k`, two interleaved pairs a checkpoint, the first with the
  255k read, the same answers in every arm): NVFP4 141.2 / 141.3 -> 144.5 / 144.1 tok/s greedy (+2.3 / +2.0 %), 136.7 /
  136.9 -> 139.6 / 139.6 at T 0.6 (+2.2 / +2.0 %), after a 255k read 120.8 -> 124.0 mid-answer (+2.6 %), the next turn
  109.6 -> 112.5 (+2.6 %); EXL3 3.05 149.7 / 149.9 -> 153.1 / 153.1 greedy (+2.3 / +2.1 %), 147.1 / 147.2 -> 150.3 /
  150.6 at T 0.6 (+2.2 / +2.4 %), after the read 140.2 -> 144.2 (+2.9 %), the next turn 151.3 -> 155.4 (+2.7 %). Two
  agents on one 120k document (two passes a side): NVFP4 +0.8 / +1.1 %, EXL3 +0.4 / +1.1 % (two requests make 6-8 rows a
  step, where that build's combine still had its own kernel); the combine in the all-reduce up to 16 rows on top, four
  agents (two passes a side, against the build without it): NVFP4 41.6 / 45.8 against 44.4 / 45.5 tok/s each (its first
  pass slowed by one request's 31.5), EXL3 56.0 / 56.7 against 52.9 / 55.9; the first EXL3 pass's four answers the same
  in both builds (concurrent requests' texts move with how their prompts were grouped, see how-it-works). Soaks of 20
  minutes (three sessions): NVFP4 532 requests, EXL3 605, none failed, no error in the logs; the XTX's VRAM peak 23,776
  MiB (NVFP4), 23,237 (EXL3). Traced (one request): a short prompt's step (NVFP4) 23.85 -> 23.27 ms, 1,183 -> 1,051
  kernels; after a 255k read 21.74 -> 21.04 ms (NVFP4, 1,150 -> 1,019 kernels) and 21.81 -> 20.99 ms (EXL3, 1,294 ->
  1,163). The first long read after the change compiles new kernels (its first 16k chunk at 2,075 against 3,085 tok/s);
  the other chunks run as before.
- **The MoE layer at 5-8 rows.** Four requests traced (NVFP4, one 120k document, 8 rows a step): 45.3 ms a step, a
  MoE layer ~400 µs on the XTX, nearly all of it the two expert GEMVs (263 and 135 µs), and ten launches where 1-4
  rows take five: the router, the shared expert and the top-k fusions and the epilogues stopped at four rows. All the GEMVs involved compute each row as alone, so the same launches serve 5-8 rows: the
  Triton router | gate-up launch with NVFP4's K-blocked gate | up in two groups of programs (the first four rows, then
  the others, each as the shared expert's kernel takes that many), the down projection with the top-k as is; then the
  HIP kernel with the same two groups, which also gives the epilogues their gate. Its 7-8-row builds spilled 71-129
  registers (every input row's loads hoisted) until the router's and the one-pass tile's rows went four at a time
  (scheduling barriers between them; each row's additions unchanged). 48 layers in a graph at 8 rows, the router,
  shared expert and top-k: 51.2 µs a layer on the XTX, 36.7 with the Triton launches, 20.9 with the HIP one. Against
  the build before (`xtx-xt-4x262k`), the Triton launches alone: two requests NVFP4 +1.6 / +1.6 %, EXL3 +2.6 / +2.2
  %; with the HIP kernel and the epilogues: two requests NVFP4 +3.8 / +3.9 %, EXL3 +3.9 / +4.3 %, the same answers;
  four requests NVFP4 +3.4 % (two pairs), EXL3 +4.2 / +5.4 %; one request unchanged with the same answers, after a
  255k read too.
- **The MTP head's combines like the layers'.** The draft head still ran each hyper-connection combine and the norm
  after it as separate launches; it now takes the layers' path (each combine with the next norm, in the block's
  closing all-reduce). Checked by the drafts themselves: a deterministic short run counts the same decode steps with
  and without it (2,162-2,163 NVFP4, 2,223-2,224 EXL3), with the same answers (24 / 24, and the 255k read's and the
  next turn's). Speed within the noise of one pair (NVFP4 +0.2 % greedy, at T 0.6 and mid-answer after the 255k read;
  EXL3 0.0 %, -0.2 % mid-answer); kept so the head runs the layers' kernels.
- **The hyper-connection's two projections in one launch at 6-8 rows** (`FREETOKEN_HC_DOWN_MIX`, kept). Each
  hyper-connection runs its down projection (336 x 10240, the hc_silu epilogue) then its up projection mixed into the
  streams (10240 x 320), twice a layer, on both cards. In one launch, the down projection's blocks first, each counting
  its column done, then the mix's blocks, which load their weights, wait for the count and read the down output: the
  same code for every output, the same bits. 96 hyper-connections of distinct weights in a graph, per hyper-connection
  against the two launches: 1-5 rows -1.3, +1.3, +6.5, +6.7, +0.2 % on the XTX (+0.3 to +11.0 % on the XT); without the
  wait (wrong outputs, timing only) the launch saved 0.2-2.2 µs at 1-4 rows, what section 45 found for two dependent
  kernels; a longer sleep between the polls changed nothing. At 6-8 rows 25.8 -> 19.8, 27.7 -> 20.9, 32.3 -> 21.5 µs on
  the XTX, 28.5 -> 23.0, 31.1 -> 24.5, 36.7 -> 25.7 on the XT. There the down projection alone is slow: 14.9-21.3 µs a
  launch on the XTX against 8.4 at 5 rows, and at 8 rows the fused launch takes as long (21.6 against 21.3). Its
  compiled code waits on each row's load before the next from 6 rows on (5 rows issue them together); issuing them
  together gained ~1 µs at 6-7 rows and nothing at 8, and capping its occupancy with LDS made it slower (8 rows 21.3 ->
  25.3 µs at 32 KiB a block): why the mix hides in it was not found. So the fusion serves 6-8 rows only. Loading the
  mix's weights first in the standalone kernels too (one source for both) cost registers (one row 43 -> 63) and 0.2-1.6
  µs at 1-4 rows: they keep their loads where they are used. `xtx-xt-4x262k` against the build before: two requests
  NVFP4 +1.5 / +1.4 %, EXL3 +1.9 / +1.7 %, the same answers; one request (two launches there) the same decode step
  counts on the deterministic run (2,162-2,163 NVFP4, 2,223-2,224 EXL3) and the same answers; four requests, means of
  two pairs (a noisy case whose answers vary between runs of either build): NVFP4 46.96 -> 48.02 tok/s (+2.2 %), EXL3
  58.69 -> 60.11 (+2.4 %). The first start of the fused build hit a GPU page fault (the XT, a write, at its first
  request, the signature in "Still open"); the next start under ROCm's debug agent, the 15 after it and a 20-minute soak
  (three sessions, NVFP4, 575 requests) ran clean.
- **Not kept.** Every load of a thread issued before its sums in the int8 HIP GEMVs (the compiled kernels wait on each
  weight row's load before its products: ~6 round trips a thread for the GDN projections, 11 for the HC mix): the same
  bits, but slower on most shapes (the HC down projection up to +16 %, the GDN output projection +3-8 % on the XTX), the
  input projection 1.4-2.7 % faster at 1-3 rows: a wave's waits are hidden by the other waves, and the preloads cost
  registers. The one-pass tile with 4 or 8 outputs a block at 1-3 rows (activations loaded once): slower on both cards
  (the XTX's input projection 30.9 -> 36.2 µs at one row). The launch options that leave every sum's order alone, for
  the NVFP4 expert GEMVs and the GatedDeltaNet's delta rule: `num_stages` 1-4 within ±2 %, `waves_per_eu` slower (the
  expert down projection at 3-4 rows 25.6 -> 38.9 and 33.2 -> 51.0 µs on the XTX). The cache's admission and copies
  in the launch of the shared down projection and the top-k (one program waiting on the router programs' count, the
  victims scanned 512 slots at a time, the copiers' chunks halved to keep the warp's registers): the same slots, plan
  and copied rows (60 steps against the two launches), but a launch runs at one warp where the admission alone runs at
  16. 48 layers in a graph, the EXL3 pool's 11,458 slots: one row 12.3 -> 11.9 µs a layer on the XTX with every route
  a hit, 13.9 -> 14.5 with a tenth of them missing, 16.2 -> 17.9 with 30 %; two to four rows 6-30 % slower on both
  cards; with the copiers' full chunks (their registers spilled) 1.9-2.2x slower. The GatedDeltaNet's gated norm in
  the delta rule's decode launch, applied by the last of a head's four programs (a counter) with the norm kernel's own
  program for each row at the same one warp: the same bits (outputs, states, per-step states), but that program's rows
  run one after another after everything else. 36 layers in a graph on the XTX (a rank's 24 value heads), one request
  of 1 / 3 / 4 rows 13.6 -> 11.3, 15.5 -> 14.6, 16.5 -> 17.5 µs a layer, two requests of 3 rows 19.4 -> 20.5, four of
  2 rows 28.6 -> 28.5 (two passes, the XT alike); the rows unrolled were no better. About 0.2 % of a one-request step.

## 49. Upstream up to e5856ac (2026-11-06)

31 commits merged, the authors' kept; 31 files conflicted. The largest piece of upstream's is speculative decoding
(`c2c3e82`, `e328cf6`, `dacac5f`): a `verify` batch phase with `rows_per_req` rows per request through the graphs, the
attention backends and the GatedDeltaNet state pool (which stashes each row's inputs and replays the accepted ones),
`spec/` with an MTP proposer, and a draft for Qwen3.8-Flash-Next from the checkpoint's `mtp.*` layer, on one GPU and
without overlap scheduling. This tree's MTP decoding (section 15 onwards) does the same job on two cards with overlap
scheduling, its own rollback and the drafts drawn under each request's sampling; it stays the profiles', and
`--speculative-algorithm` refuses to start beside `FREETOKEN_SPEC_VERIFY_M` > 1.

- **One GatedDeltaNet op.** Upstream moved qwen4_exp's op to `layers/linear_attn/gdn.py` for every model (`d043fb6`).
  The merged op is this tree's (heads sharded, the prefill in 4096-token blocks, the all-reduce overlap, the rollback
  buffers) with upstream's verify branch; the conv update kernel carries both the rollback snapshots and the verify
  windows.
- **Rows per request, twice.** Upstream's `rows_per_req` and this tree's `spec_m` meet in `rows_of`: spec_decode's
  rows on a decode step, `rows_per_req` on a verify step. The graph runner took upstream's form (a forward callable, a
  phase, its outputs) and keeps one graph per (batch size, rows); its capture buffer keeps the GatedDeltaNet slots the
  step-inputs kernel writes, where upstream moved them into a `LinearAttnBackend`.
- **Three changes that merged without a conflict but not without harm.** Upstream now passes the QSA index-key ring's
  size when it builds the pool (for its verify rows); the pool's own default, which counted spec_decode's verify rows,
  was no longer used, so a 4-row verify step would have kept too short a ring. The ring takes the larger of both
  methods' rows. Upstream split the LM head's `forward` into `forward` and `logits()`, and this tree's
  `FREETOKEN_SPARSE_LOGITS` test, merged into `logits()`, read a `batch` no longer in scope: it moved back into
  `forward`. And upstream's `rollback_tail` (its verify step returns the pages of the rejected rows) did not lower this
  tree's `alloc_len`, so the next step would not have allocated those pages again; upstream's own test found it.
- **What the test suite found.** The merge dropped `Batch.linear_table_idx` with upstream's removal (the scheduler sets
  it before every read when serving, so the servers ran; a batch built elsewhere failed); upstream's verify tests of
  the QSA backend build verify batches without `rows_per_req`, which `rows_of` now reads from the requests' rows (the
  pytest process aborted after those two failures); upstream's CPU MoE tests expect its kernel IO on ROCm, which this
  tree leaves off: they skip unless `FREETOKEN_CPU_MOE_KERNEL_IO_ROCM=1`, and with it all 70 pass on the XTX. Tests
  were added for the ring and the LM head (the latter fails on the unresolved merge with `NameError`).
- Both trees added `models/qwen4_exp/mtp.py`: upstream's draft keeps the name, this tree's head is `mtp_head.py`.
  A verify step's kept tokens reach the detokenizer in one message (upstream's list of tokens), so the decode log
  line now shows the drafts' acceptance (`accept len`) for this tree's MTP too. On ROCm the CPU MoE executor keeps its
  copies around the doorbell and the hybrid layer's in-kernel flags; upstream now enables its kernel IO there
  (`9cacd08`), not measured here.

Measured on `xtx-xt-4x262k` (`--kv-reserve-tokens 787500` for NVFP4, the default for EXL3), the merge's image against
the build before, servers in turn: one request, six prompts greedy and six at T 0.6: the same 12 answers on both
checkpoints, and the same decode step counts (NVFP4 2,162-2,163, EXL3 2,223-2,224: the same drafts kept); greedy 109.36
against 109.53 tok/s (NVFP4) and 114.20 against 114.22 (EXL3), at T 0.6 100.38 against 105.60 (NVFP4; the build before
read 101.07 in its run of the morning) and 110.01 against 109.63 (EXL3). A 255k-token cold read, its 256-token answer
and the turn after it: the same texts; the read 63.08 against 64.12 s (NVFP4) and 70.60 against 70.56 s (EXL3), the
answer 119.68 against 119.77 tok/s and 135.98 against 135.00. The new image's first read after its first start took 69.9
and 72.3 s, its second the times above (an image's first start compiles its kernels; the merge changed some). Four
agents on a 120k-token document, the second run of three servers each: NVFP4 48.1 against 48.0 tok/s each, EXL3 60.5
against 60.3; the first run after a start had one request near 15 tok/s on both images once (the three others' prefill
came 11 s after the first one's; not looked into further). Starts: one GPU page fault, at the new image's first EXL3
load (the XTX, a write by the copy engine SDMA0, a permission fault, while the int8 conversion read the dense weights
back to the host), then none in the other 16 starts of the new image (10 EXL3) and the 14 of the old one (9 EXL3); the
first at a load in this journal, cause not found. `rdna3/serve.sh xtx --hybrid` (NVFP4, one card): the graphs captured,
70.90 tok/s greedy against 71.00 and 71.77 for two runs of the build before; those two runs agree on 2 of 6 answers, and
the merge's on 2 of 6 with each (the hybrid answers move with the expert cache's contents, section 27). The whole test
suite on each card: 5,023 passed on the XTX and 5,022 on the XT, the failures the ones of the build before (9, and
`test_qsa_hf`'s borderline tolerance on the XT).

The release figures and the banner measured again on the merge's image, as at the last measure (section 43): one server
per row started by `rdna3/serve.sh` with the profile as shipped, the first of each checkpoint and card count run once
before to fill the kernel cache, 18 servers, no GPU fault. Greedy decode from 9k to the maximum context, against that
measure: `xtx-xt` NVFP4 107-133 tok/s (92-115), EXL3 3.05 bpw 134-168 (117-145), 4.05 bpw 118-128 (105-112); `xtx`
NVFP4 45-54 (38-47), EXL3 67-74 (62-70) and 46-59 (43-56); `xt` NVFP4 36-42 (30-36), EXL3 52-58 (49-56) and 36-45
(35-44); one request at `rdna3/serve.sh`'s sampling on `xtx-xt` 122.1 tok/s (106.2), 78.7 without the head (73.1). The
decode work of sections 44 to 48 is in between; reading a new block, the cold read and the agent turns are where they
were (NVFP4 `xtx-xt` 3100-4020 tok/s, 2.36 s, 0.56-0.65 s). The banner's full track went from 150 to 175 tok/s. The
first `xtx --no-mtp` server decoded its 15 answers at 29.8-32.9 tok/s for four minutes, then at the expected speed
(43.5 in `quick_bench.py` right after, 38-46 along its sweep); a second server gave 46.0 and 47.1 from its start. The
first `xt --no-mtp` server of the last measure did the same at 24.6 tok/s; not explained.

## 50. PyTorch 2.15 tried, a decode step at three requests, the VRAM beside the expert cache (2026-11-11)

**PyTorch 2.15.0** (released 2026-10-28) has ROCm wheels for ROCm 10.0 only (download.pytorch.org); AMD's index and
the `rocm/pytorch` images stop at 2.14.0 for ROCm 10.1. The 10.0 wheel carries no ROCm library of its own (it asks pip
for the ROCm 10.0 SDK wheels), so it was installed without its dependencies over the image's ROCm 10.1 SDK, the engine's
extensions rebuilt against it, Triton 3.8 kept (2.15 asks for 3.9; the kernels' sums depend on Triton's version). That
test image against the image of section 49, `xtx-xt-4x262k`, the launcher's command:

- **The same answers.** NVFP4 (3 x 262k): 12 greedy and 12 seeded T 0.6 answers of 400 tokens identical in two
  interleaved pairs, a 255k-token read's answer and the turn after it identical; EXL3 3.05 bpw: 12 + 12 identical, and
  a greedy answer about an image.
- **The same speed.** NVFP4 greedy 127.7 -> 127.2 tok/s (-0.4 %), T 0.6 121.8 -> 121.5 (-0.2 %) on the second pair
  (the first server of a new image compiles: -3 %); the 255k read 61.8 -> 61.7 s to the first token (its first read on
  the new kernel cache took 77.8 s: compiles), its answer 136.5 -> 135.9 tok/s, the turn 0.44 -> 0.46 s; three
  conversations decoding together 171.8 / 162.4 -> 167.6 / 162.2 tok/s in all; EXL3 greedy 135.1 -> 134.8, T 0.6 134.4
  -> 134.2.
- **A little less VRAM, 112 fewer expert slots.** 2.15 frees hipBLASLt's workspace after each call where 2.14 keeps it
  (80 MiB after the first `F.linear`, 80 more in a captured graph that holds one, torch alone); the servers used 82 /
  229 MiB less after their start (XT / XTX) and 326 / 174 MiB less after the 255k read. And 2.15 creates the RCCL
  communicator in `init_process_group` (170 MiB a card) where 2.14 waits for the first all-reduce (two ranks alone:
  the same 462 / 450 MiB after it): the free VRAM the cache plan starts from, read after that init, is 164 MiB lower,
  so the plan gives 8,965 slots instead of 9,077 for the same VRAM in use; a ratio 0.007 higher would give them back.
- **Stability.** 7 server starts, a 12-minute soak (3 sessions, NVFP4: 334 requests, no error, no degenerate answer,
  VRAM at most 19,607 / 23,571 MiB) and the runs above: no error line, no GPU fault; the 2.14 image's starts of the same
  day had none either, so the rare page fault (Still open) is not settled by this. What 2.15's notes list that
  could bear on it: graphs captured separately on one stream shared hipBLASLt's cached workspace and could fail on
  replay with an illegal memory access (the workspace is now freed after each call), and `torch.cuda.empty_cache()` with
  expandable segments.
- **The test suite** on that image with this section's tree (its rollback buffer; the start check came after): the known
  failures on both cards (the dsv41 vision, indexer and e4m3 tests and gemma4's router: 9 of 5,038), and on the XT one
  more, a CPU-executor test whose graph probe ended in `hipErrorStreamCaptureInvalidated`. Not 2.15's:
  `tests/moe/test_cpu_moe.py` run alone fails one such test every time on both images and both cards (13 runs of 13, the
  2.14 image's own tree among them), where the whole suite usually passes them. Without a GPU 1,926 passed and one
  failed, a test that asks for a GPU, on both images. The same tree and its start check on the 2.14 image: the known
  failures only (9 on the XTX; 10 on the XT, where `test_qsa_hf` is one of them).

Not adopted here: a wheel built against ROCm 10.0 running on ROCm 10.1's libraries is a mix nobody publishes; the
image stays on AMD's 2.14 build until a 2.15 for ROCm 10.1 exists or the mix is chosen.

**A decode step at three requests** (NVFP4, 3 x 262k, three conversations of 71-89k tokens decoding together: 6 rows a
step, 2 a request) takes 38.5 ms for 872 kernels, 3.6 ms of it between kernels. On the XTX the routed experts' two GEMVs
take 20.0 ms of it (13.1 + 6.9; 16.7 on the XT, which then waits ~2 ms in the all-reduces), the GatedDeltaNet
projections' int8 GEMVs 3.0, the hyper-connections 2.1, the sparse attention with its rows' copy and the indexer 2.4.
Alone in a graph with every expert cached, the same two GEMVs take 78 + 47 µs a layer at 6 rows (51 + 34 at 4, 100 + 59
at 8: linear in the rows, the gate | up at ~800 GB/s): 6.1 ms a step. The other ~14 ms, 36 % of the step, is missing
experts crossing PCIe.

- **The admission changes nothing, the cache's size everything.** The hit bonus at 0, 480, 2,400 or 9,600 calls: 7.2
  misses a layer and step at three requests either way, the same speed (`--moe-collect-stats`, whose counters cost ~6 %
  in every arm here). The cache made smaller through `--memory-ratio`: 9,077 slots (0.80) 90.1 % of hits and 2.4 misses
  a layer-step at one request, 83.7 % and 7.3 at three; 8,401 slots (0.76) 2.7 and 8.5, one request -3.4 %, three -7.8 /
  -8.5 %; 7,726 slots (0.72) 3.0 and 9.9, -7.9 % and -16.0 / -16.3 %. At three requests one percent of the slots is
  about one percent of the speed (half that at one request), and one percent of the slots is 133 MiB on the XTX and 108
  on the XT.
- **What the VRAM holds beside the experts** (the tensors alive at the end of a start, 7900 XTX, MiB): the expert slots
  13,274; the GatedDeltaNet states 1,518 (25 slots of 36 layers x 27 heads x 128 x 128 fp32: four a running request,
  eight cached snapshots, one for padding) and the states a verify step keeps for its rollback 729; the int8 dense
  weights ~2,400; the staging buffer a prefill's attention reads its K/V from, which the decode steps' K/V cache lives
  in, 769; the indexer's keys 624; the LM head 333 and the copy of its Latin-script rows for the drafts 192; the routers
  122. On the XT the states take 1,181 and 567. Outside torch's allocator, RCCL's communicator takes 274 MiB a card once
  the first all-reduce ran (two ranks alone; the same with `NCCL_MAX_NCHANNELS` at 1, 2 or 4 and `NCCL_BUFFSIZE` at 0.5
  or 1 MiB). A read's temporaries on top (a 16,384-token chunk, torch's allocation history): 1,281 MiB at the peak on
  the XTX, in the MoE: the 8192-token block's per-route outputs 400, the chunk's four hyper-connection streams 320, the
  block's gate | up 110, four chunk-sized tensors of 80, and 95 more; the block's part is
  `FREETOKEN_NVFP4_PREFILL_BLOCK`'s known cost, nothing to take there without its read speed.
- **The states a verify step keeps, in one flat buffer** (kept, bit-exact). A step of m rows keeps each request's
  GatedDeltaNet state after every row but the last, to roll back to the last row kept. The buffer was requests x
  (rows - 1) at the most of each, 4 x 3 with `FREETOKEN_SPEC_BS_MAX=4`, although past two requests
  (`FREETOKEN_SPEC_BS_DEEP=2`) a step verifies two rows: a step keeps 6 states at most (two requests x 3, four x 1).
  Now one flat buffer of those 6, request b's state after row j of a step of m rows at b (m - 1) + j: the delta-rule
  kernel already took its depth from the buffer's second dimension (it now gets the step's view), the rollback's copy
  takes its request stride from the step's rows. The same values at other addresses, 364 MiB less on the XTX and 283
  on the XT (tests: the states after a rollback from 2-4 rows of 1-4 requests against single-row steps, with the
  kernel's copy and the torch one, both cards). The buffer is not in the cache plan (it lives in the headroom
  `--memory-ratio` leaves), so the same 9,077 slots at 0.80, the VRAM 259 / 360 MiB lower at the start (XT / XTX), the
  same answers. Given to the cache: `--memory-ratio 0.81` (`xtx-xt-4x262k`'s from this section on) plans 9,246 slots,
  against the image of section 49 in the same sequence: 12 greedy and 12 sampled answers, three conversations' turns
  twice and a 255k read with its turn all identical; greedy 129.4 -> 130.9 tok/s (+1.2 %), T 0.6 122.0 -> 123.4
  (+1.1 %), three conversations together 170.1 / 162.1 -> 174.9 / 166.4 in all (+2.8 %), the answer after the 255k
  read 141.2 -> 142.3; the VRAM after the read 19,574 / 23,742 MiB against 19,655 / 23,789 before (lower, with more
  slots). At 0.814 (9,313 slots, the VRAM of before at the start): +1.9 % and +4.1 %, the XTX's peak 96 MiB above
  before: not taken. `xtx-xt` and `xtx-xt-1m` keep the same states and their 0.80: more headroom, not measured at more.
  EXL3 3.05 bpw (four contexts), `--memory-ratio 0.78` where `serve.sh` gives 0.77: 11,647 slots instead of 11,437,
  the 12 + 12 answers, four conversations' first turns and the 255k read with its turn identical; greedy 134.7 -> 136.4
  tok/s (+1.3 %), T 0.6 134.1 -> 135.7 (+1.2 %), four conversations together 231.2 -> 235.6 in all (+1.9 %); the VRAM
  after the read 17,390 / 23,218 MiB against 17,450 / 23,382 (the XTX 164 MiB lower: room above 0.78, not measured).
  `serve.sh` takes 0.78 for this profile (its `EXL3_RATIO`); from 4 bpw it keeps 0.76, not measured.
- **The pools sized for three requests** (two arguments). `xtx-xt-4x262k` sizes the GatedDeltaNet states and the
  graphs for four requests whatever the K/V pool holds. With `--max-running-requests 3 --cuda-graph-max-bs 3` and
  `FREETOKEN_SPEC_BS_MAX=3` on the image of section 49 (NVFP4, 3 x 262k; two interleaved pairs): 19 state slots
  instead of 25, 9,319 expert slots instead of 9,077, the 12 greedy answers identical, 128.6 / 129.2 -> 130.2 / 130.9
  tok/s (+1.2 / +1.3 %), three conversations together 169.0 / 160.9 and 170.5 / 161.7 -> 174.4 / 165.5 and 175.6 /
  168.4 in all (+3.0 / +3.5 %), the VRAM's peak 203 / 240 MiB lower (the states a step keeps shrank with the requests
  too). A fourth request at once would wait. The engine refused to start when `FREETOKEN_SPEC_BS_MAX` exceeded the
  graphs' largest batch; it now counts the requests the scheduler runs at once, so the two arguments are enough under
  the profile's `FREETOKEN_SPEC_BS_MAX=4` (the same graphs as with 3). With this section's buffer and 0.81 as well,
  `rdna3/serve.sh xtx-xt-4x262k --model DIR -- --kv-reserve-tokens 787500 --max-running-requests 3 --cuda-graph-max-bs
  3`: 9,488 slots, the 12 + 12 answers, the three conversations' turns twice and the 255k read with its turn identical
  to the image of section 49's; greedy 129.4 -> 132.1 tok/s (+2.0 %), T 0.6 +1.9 %, three conversations together
  170.1 / 162.1 -> 179.1 / 171.2 in all (+5.3 / +5.6 %), the answer after the 255k read 141.2 -> 145.4; the VRAM after
  the read 19,593 / 23,462 MiB against 19,655 / 23,789.
- **A sampled step's tokens between the ranks without RCCL** (kept, bit-exact). After a sampled step rank 0's tokens,
  kept counts and drafts go to rank 1 (`FREETOKEN_TP_SYNC_TOKENS`), two or three `torch.distributed.broadcast` a step
  through RCCL: 43-51 µs of host time each (two ranks alone, beside a running test suite). Through the host all-gather's
  slots, rank 1 keeping rank 0's half: 13 µs. `xtx-xt-4x262k` in the three-request form, against the build without it:
  the 12 greedy and 12 sampled answers and the three conversations' turns identical, T 0.6 124.3 -> 124.7 tok/s (+0.4 %,
  every prompt at or above), greedy the same. What RCCL still carries is in Still open.
- **Serving without RCCL** (`FREETOKEN_NO_RCCL`, off by default; bit-exact). RCCL's 274 MiB a card come back only if its
  communicator is never created, so what it still carried went to host memory: a short prefill's all-reduces (256 KiB to
  20 MiB) through mid slots of the host all-reduce's region, the broadcasts (a prefill's PLE rows, an image's
  embeddings) through the gather's slots or the mid slots by bytes, the ranks' two first-use agreements through the CPU
  group. A first mid all-reduce copied the whole message, exchanged a sequence number and added the peer's: 33-44 %
  slower than RCCL above 2 MiB (7.8 MiB: 1.05 ms against 0.78), and eight 1.2k-token agent turns took 0.786 s to their
  first token against 0.745. By pieces, a launch adding the peer's piece while it copies the next one (both PCIe
  directions at once), four loads ahead a thread and a few large blocks a piece: 0.83 ms at 7.8 MiB (RCCL 0.77), equal
  or faster up to 2 MiB; smaller blocks (64 KiB) and eight pieces were slower. `xtx-xt-4x262k` in the three-request
  form, against the same build with RCCL: 220 MiB less outside torch at the start on each card; given to the cache
  (`--memory-ratio` 0.81 -> 0.8235: 9,716 slots instead of 9,488) one request +0.9 %, T 0.6 +1.0 %, three conversations
  together 179.1 / 171.6 -> 184.0 / 175.8 tok/s in all (+2.7 / +2.4 %), the answer after a 255k read 145.4 -> 149.6, the
  turns 0.744 s, the VRAM after the read 19,662 / 23,696 MiB; the 12 + 12 answers, the three conversations' turns twice,
  the 255k read, an image's answer and the eight turns identical. A 12-minute soak at 0.8235 (three sessions): 344
  requests, no error, no GPU fault, the XTX at 24,063 MiB at its peak, where the allocator's cap holds it (23,721 in the
  same soak with RCCL at 0.81): too high a ratio for that load, the right one not measured; EXL3 and a cold 255k read
  not measured either. The first server started without RCCL died at its second request on a GPU page fault (the XT, a
  write: the signature of the rare fault below); the 19 starts after it were clean (ten in a row with the same
  requests), the kernels run one at a time too, and neither the mid slots alone nor the mode without the PLE rows'
  broadcast showed it: not told apart from the rare fault, so the mode stays off.

**64 GB of RAM: `serve.sh --low-ram`.** The path limits.md described by hand (the RAM tier off in the profile file,
`--memory 56g -- --expert-load serial`) became one option: `--low-ram` on `xtx-xt`, `xtx` or `xt` sets
`FREETOKEN_HOST_KV=0`, `--expert-load serial` and a container limit of the machine's RAM minus 6 GiB, and `--check`
proposes it (with its command) where an EXL3 3.05 bpw checkpoint fits no other way; NVFP4 and 4.05 bpw still get a
`FAIL`, the first with a line naming the 3.05 bpw checkpoint. Measured with the image of section 49, EXL3 3.05 bpw on
`xtx-xt`, under `--memory 56g` (what a machine reporting 62.7 GiB gets) against the profile as it is, one run each:

- **RAM.** 52.3 GiB locked after the start and 52.6 after the requests (61.4 and 61.8 with the profile: the 9.5 GiB
  tier); the container's memory apart from its page cache at most 54.1 GiB, no kill. The profile's parallel loader
  reached 76.4 GiB while loading, which is why the option loads one file at a time: a start in 138 s instead of 96.
- **The same speeds and answers.** 10,122 expert slots both ways; greedy 129.0 against 129.2 tok/s, T 0.6 128.7 and
  128.7, the 12 + 12 answers identical; agent turns 0.620 and 0.622 s to the first token, the same texts; cold reads
  of 116k and 205k tokens 31.4 and 56.1 s against 31.6 and 56.3. The first long read after the start, 60k tokens, took
  19.6 s against 16.3, and 16.3 s on a second start under the same limit (the 19.6 not explained).
- **What is lost.** Two conversations that do not fit the GPUs' 262k tokens together (116k, then 205k): back on the
  first, the first token after 31.3 s (the whole conversation read again) where the RAM tier gives 0.27 s; back on the
  second 55.8 s against 0.34. A turn on the conversation still on the GPUs: 0.20 s both ways.
- **In use.** That second start then served a 12-minute agent-like soak (three sessions): 342 requests, no error, no
  degenerate answer, no GPU fault; 52.3 GiB locked at the end, the container's memory apart from its page cache at
  most 53.8 GiB of the 56, the VRAM at most 18,203 / 23,449 MiB.

A real 64 GB machine and one card are not measured.

Two things found on the way: `serve.sh --check` stopped without a word after `Docker reachable` when its files were
not in a git checkout (a downloaded archive) and the image was there, now it goes on; and the CPU suite of the image
had one failure, a graph test of the FP8 block that asked for a GPU on a ROCm build without one, now skipped (1,930
passed, none failed, with `--cpus 8` in 310 and 330 s).

## 51. The GatedDeltaNet states: the saved ones in RAM, and which one the cache gives up (2026-11-12)

Section 50 left the GatedDeltaNet state pool as the largest thing in VRAM beside the experts and the weights: 25 slots
at four requests, 1,518 MiB on the XTX and 1,181 on the XT (60.7 and 47.2 MiB a slot), and one percent of the expert
slots worth about one percent of the speed at three requests. Of those 25 a decode step touches four: each running
request's live state. The others are written and read by copies only: two a request that a prefill writes its state
into at a chunk boundary (the pair it alternates between, the one written last given to the prefix cache when the
chunk commits), the snapshots the prefix cache holds (one locked by each running request, the rest for conversations
to come back to), and one for padding rows.

- **Those slots in mapped host memory** (`FREETOKEN_GDN_SNAP_HOST=1`, the two-card profiles; the same answers). The
  pool keeps one device slot a running request and the padding one (5 at four requests); the 20 others are slots of
  pinned host memory the GPU maps, like the K/V of `xtx-xt-4x262k`. A prefill's layers write their boundary state there
  directly (36 writes of 1.7 MiB a chunk on the XTX, beside the ~25 GB of experts the chunk streams), the cache takes
  such a slot as it took a device one, and a returning conversation's first chunk copies its snapshot to its live slot
  (61 MiB across PCIe once a turn). Only the end of a request changed: its live state used to become the cache's
  snapshot in place, now it is copied to a host slot and the live slot returns to the pool. The copies are issued by
  the scheduler between forwards, in the engine's stream order, as the restore and the tool-call snapshot already were.
  The cache plan prices the pool by its device slots, so the 1,214 MiB (XTX) and 944 MiB (XT) go to the expert cache
  without a setting. 2.2 GiB more RAM is locked (20 slots of 108 MiB over the two cards).
- **Measured** against the image of section 50, the launcher's command, two interleaved pairs for NVFP4:

  | | slots | one request, greedy | T 0.6 | answer after a 255k read | conversations together | 1.2k-token agent turns |
  |---|---|---|---|---|---|---|
  | NVFP4, `xtx-xt-4x262k`, 3 contexts | 9,246 -> 10,052 | 130.2 / 130.5 -> 135.1 / 135.0 tok/s (+3.8 / +3.5 %) | 122.8 / 123.3 -> 127.2 / 127.3 (+3.5 / +3.2 %) | 136.1 / 137.0 -> 144.1 / 144.0 (+5.9 / +5.1 %) | three: 172.2 / 173.3 -> 188.0 / 187.1 in all, then 182.3 / 178.2 -> 193.1 / 191.5 (+7.5 / +7.7 % a request) | 0.758 -> 0.724 / 0.726 s |
  | EXL3 3.05 bpw, `xtx-xt-4x262k`, 4 contexts | 11,647 -> 12,806 | 135.8 -> 138.8 (+2.2 %) | 136.0 -> 138.6 (+2.0 %) | 149.3 -> 153.2 (+2.6 %) | four: 234.8 -> 248.0, then 231.2 -> 244.7 (+5.7 %) | 0.601 -> 0.576 s |
  | NVFP4, `xtx-xt` (the RAM tier) | 7,294 -> 8,101 | 115.5 -> 121.9 (+5.6 %) | 109.9 -> 115.9 (+5.4 %) | 109.6 -> 117.8 (+7.5 %) | three: 134.1 -> 149.2, then 139.1 -> 155.4 (+11.5 %) | 0.836 -> 0.804 s |
  | EXL3 3.05 bpw, `xtx-xt-1m` | 11,373 -> 12,533 | 133.6 -> 137.0 (+2.5 %) | 133.9 -> 136.8 (+2.2 %) | 149.8 -> 153.5 (+2.5 %) | | 0.616 -> 0.587 s |

  Every text the same in each pair: 12 greedy and 12 seeded T 0.6 answers of 400 tokens, eight agent turns on a 28k
  conversation (each resumes from a snapshot), a 255k-token read and the turn after it, an image's answer; the
  conversations decoding together gave the same texts where their steps fell alike (NVFP4's second pair 6 of 6, EXL3 8
  of 8, `xtx-xt` 6 of 6; texts of requests decoding together depend on arrival order, with or without this). On
  `xtx-xt`, a conversation pushed to the RAM tier and promoted back (116k, then 204k tokens that do not fit beside it):
  the same five answers, the first token on the way back after 0.33 s both ways.
- **Reads.** A cold 255k-token read on a server just started: 63.69 and 63.49 s before, 63.66 and 63.56 s after, and
  63.57 s with the host slots and the cache held at the old slot count (`--memory-ratio 0.762`), where the answer after
  it is also the old one (139.2 tok/s against 139.0 / 139.1, and 146.8 with the slots): the host slots cost nothing,
  the gain is the slots. The same on `xtx-xt-1m` (71.9 and 72.0 s) and for `xtx-xt`'s 116k and 204k reads (29.0 ->
  28.6 s, 51.2 -> 51.3). A read that resumes from another conversation's prefix (255k tokens of which the first 82k
  were read before), alone on a server: 44.39 and 44.35 s before, 44.34 and 44.32 s after. In the measure sequence, where that read
  comes right after three conversations decoded together, it took 44.2 s before (five runs, 43.4-44.6) and 45.6 s
  after (seven runs, 44.8-45.8), ~0.12 s more on each of its eleven chunks, with the cache held at the old slot count
  too: the host slots, not the experts. Not explained: with the scheduler waiting for the GPU around each chunk the
  two builds take the same time to the millisecond a chunk (44.9 and 45.0 s), the restore from a host slot takes 3 ms
  (0.2 from VRAM), a chunk's 36 boundary writes 2.5 ms (0.5 into VRAM; the XT alone, whether the GPU had read the
  slot before or not), no commit or admission more than 5 ms, and the container's RAM headroom is not it (the old
  build under 102g: 44.5 s; the new one under 106g: 45.8). What it needs, one start each: three conversations of 80k
  read before it, decoded together or not (45.43, 45.43, 45.45, 45.49 s against the old build's 44.22); after one
  conversation the new build takes 44.24 s. The host slots and not the eviction rule below (host slots with plain
  LRU 45.56 s; the states in VRAM with the rule 44.33, without 44.35), and not the snapshot store running full (32
  host slots instead of 20: 45.63 s). Every one of the read's 16k chunks is ~2.8 % slower, not one of them. A kernel
  trace of three of those chunks (rocprofv3, the two builds of the pool on this tree) shows the same 5.62 s a chunk
  both ways and no kernel more than 4 ms a chunk apart (the 65 boundary copies into host slots: 40 ms against 36):
  like the per-chunk wait, the trace makes the difference go, so it sits in how the host issues a chunk behind the
  one before, not in a kernel.
- **In use.** A 12-minute agent-like soak (NVFP4, three sessions): 351 requests, no error, no degenerate answer, no GPU
  fault, the VRAM at most 19,641 / 23,716 MiB (the pair's runs: the same VRAM as before after the start and after the
  read, the plan fills what the states left). RAM locked: NVFP4 with three contexts 94.9 GiB after the start before,
  97.0-97.3 after, 97.6 after the long read; EXL3 with four 79.5 -> 81.7; `xtx-xt` with NVFP4 84.9 -> 87.1.
  `serve.sh` counts the 2.2 GiB (`--check`, the warning at start), and `--low-ram` leaves the states in VRAM: a 64 GB
  machine has no room for them.
- **One card** (`xtx`, `xt`; NVFP4, the image against this tree with the setting, one sequence each): the pool keeps
  2 device slots and 7 host ones of 110 MiB (0.8 GiB of RAM; a state is not split between two cards there). `xtx`
  3,937 -> 4,228 slots, 51.75 -> 53.88 tok/s greedy (+4.1 %), 49.04 -> 51.48 at T 0.6 (+5.0 %), the answer after a
  120k-token read 48.61 -> 50.74 (+4.4 %); `xt` 2,701 -> 2,992 slots, 39.73 -> 42.22 (+6.3 %), 37.56 -> 40.23
  (+7.1 %), 36.89 -> 39.23 (+6.3 %). The 120k read the same (44.43 -> 44.46 s, 49.36 -> 49.27 s), the agent turns the
  same (1.74 -> 1.73 s, 1.86 -> 1.85 s), every text the same (12 greedy, 12 sampled, the read and its turn, eight
  agent turns). EXL3 3.05 bpw on the XTX through the profile: 5,892 slots, 68.21 -> 70.20 tok/s greedy (+2.9 %),
  66.73 -> 67.69 at T 0.6 (+1.4 %), after the 120k read +2.7 %, the same texts. Set in `xtx`, `xt` and the untested
  `gre`, which follows `xt`.
- **Without the MTP head** (`--no-mtp`, where the scheduler issues its copies beside a running decode step; NVFP4,
  3 contexts): 9,474 -> 10,281 slots, 82.42 -> 83.30 tok/s greedy (+1.1 %), 81.07 -> 82.37 at T 0.6 (+1.6 %), the
  answer after a 255k read 77.35 -> 78.91 (+2.0 %), three conversations together 49.28 -> 53.12 each (+7.8 %), the
  agent turns 0.816 -> 0.704 s; the same texts (12, 12, the read and its turn, eight turns, an image). The
  three decoding together: 1 text of 6 the same, and 0 of 6 between two runs of this tree: arrival order.
- **Serving without RCCL, again** (section 50's `FREETOKEN_NO_RCCL`, left off for one GPU page fault in its first 20
  starts). 40 starts in a row on this tree with ROCm's debug agent loaded to name a faulting kernel (each: three
  128-token answers, a 9.7k-token first prompt, six greedy answers): 40 clean, so one fault in 60 starts in all, and
  none to name; the agent's own effect on timing is not told apart. What the mode gives here (NVFP4, 3 contexts,
  against this tree with RCCL, one sequence each): alone +0.4 % for one request (135.06 -> 135.56 tok/s greedy,
  127.39 -> 127.95 at T 0.6), three together +0.7 %; with `--memory-ratio 0.82` 10,221 slots instead of 10,052,
  +1.1 % and +1.0 %, the answer after a 255k read +2.3 %, three together +2.2 %, the VRAM after the read 23,553 MiB on
  the XTX; the same texts. Still off by default: a small gain against a fault not explained.
- **The tests**: the scheduler's donation, restore, eviction and rebuild paths with host slots on the CPU (plain
  tensors there), the RAM tier's random lifecycle with the real pool in that mode, and on both cards what a prefill's
  writes and the two copies leave in mapped memory (`tests/scheduler/test_gdn_snap_host.py`). The suites on this
  tree: 1,956 passed on the CPU; on each card 5,059 passed and 10 failed, the nine known ones and `test_qsa_hf`,
  whose tolerance is borderline on the XTX too: alone there it failed once and passed once on the image of
  section 50 (0.9655 for 0.97) and the same on this tree (0.9692).

- **Dropped again: each rank its own expert slots** (section 38 had it for EXL3, where the XT had room and the step
  does not wait for the XT). With NVFP4 the plan of the XTX alone gives 10,629 slots against the common 10,052, and
  the XTX is the card a step waits for: one request +1.1 % (135.1 -> 136.6 tok/s greedy, T 0.6 +1.2 %, the same
  answers), then the first 28k-token read ran the XTX out of memory (a 400 MiB block, 21.7 GiB allowed): that plan
  counts the XTX's surplus over the XT as free, and a desktop and what lives outside torch sit in it. The common plan
  was what kept the XTX's headroom.
- **The drafts' copy of the LM head's Latin-script rows** (192 MiB on the XTX, ~1.4 % of the slots), looked at, not
  built: without the copy the drafts' rows follow the LM head's shards, where the XTX holds two thirds of the
  Latin-script ids instead of the 55 % the copy gives it, on the card the step waits for, and every reader of the full
  logits needs the rows' order back.
- **Outside torch** (section 21's ~1 GiB a card): the capture of the twelve decode graphs takes ~120 MiB of it on the
  XTX, not the GiB section 50 guessed; nothing new to take there.

**A conversation that waits lost its place.** The prefix cache holds a GatedDeltaNet snapshot wherever a request can
resume: at the last 64-token boundary of a prompt's last chunk, at a tool call, at an answer's end. They share the
pool's 24 slots with the running requests, and when a slot is wanted the cache gave up the least recently used
snapshot (upstream's order), a leaf's with its K/V. A conversation that takes turn after turn leaves a snapshot a turn,
each newer than anything of a conversation that waits; so the waiting one loses its snapshots one by one, the last
with the whole conversation's K/V behind it, while the busy one keeps a chain of snapshots a few dozen tokens apart
that it will never need again. (A walk also stamps every node of a path with one clock read, so within a conversation
the order of its own snapshots is whatever the heap makes of a tie.)

- **Measured**: a 60k-token conversation C is read and takes one turn; a 65k-token conversation A is read and takes 60
  short turns one after the other; then C's next turn. On the image of section 50: 14.1 s to C's first token, the whole
  conversation read again (and with the host slots above, which change nothing to the order: 14.1 s). With 24 turns
  of A the store had not turned over yet (0.19 s).
- **By what a snapshot costs to lose** (`FREETOKEN_GDN_EVICT_CHEAP_TOKENS`, 2048 by default; 0 is upstream's order).
  Without a snapshot, a request resumes from the one above it on its path and reads the tokens between the two again:
  that count is the snapshot's cost, a few dozen tokens for a turn's end, tens of thousands for the boundary a long
  read left. The cache now gives up, oldest first, the snapshots that cost less than 2,048 tokens (about half a
  second of reading), and only when none is left the others, least recently used first. A snapshot whose
  predecessor went stands for both spans, so a busy conversation keeps one every couple of thousand tokens. The same
  test: 0.18 s to C's first token with the host slots, 0.19 s without; A's turns 0.23 s on average in every run; the
  64 other answers identical to the old order's (C's differs: there it was a conversation read again in other chunks).
  The whole measure sequence above with both changes: every text identical to the host slots alone, the same speeds.
- **Tried first, dropped**: giving up the snapshots that have a deeper one below them on the same conversation,
  whatever their cost. It kept the waiting conversation too, but a read that started from another conversation's
  prefix found the boundary snapshot it would have resumed from gone (it had a deeper one below it): 63.7 s instead
  of 45.7, the whole 255k tokens read. What tells the snapshots apart is not their depth but what they save.
- **Not the cause of anything else, measured on the way**: in a 16,384-token chunk a third of the expert rows come
  from the cache device-side (32.8 % with 9,246 slots, 36.0 % with 10,052), gathered before the layer's GEMMs, the
  rest streamed from RAM by the copy engine. Streaming them all (the gather off above 4,096 tokens): a 255k-token read
  64.6 s against 63.7. The gather stays.

## 52. A report from two RX 7900 XTX: copies lost after a release of VRAM, EXL3 on identical cards (2026-11-13 to 15)

The first report on the untested `xtx-xtx` profile (EXL3 3.05 bpw, kernel 7.2.11, both cards on Gen4 x8 links, an
integrated GPU beside them) came with a crash: a rank died on a division by zero in the PLE row store at the first
decode step.

- **What was lost.** The n-gram hash constants read zeros or other values after the int8 compaction
  (`FREETOKEN_INT8_COMPACT`), which moves the model's tensors to RAM, releases their VRAM and allocates it again. They
  were only the first thing that could crash: read back against their host copies, 730 to 1,013 of a rank's 1,232
  tensors differed after every compaction there, a second copy into the same tensors held, two read-backs in a row
  could differ and values right just after the copies were wrong seconds later. Not reproduced on the XTX + XT
  (kernel 7.0, no P2P link between the cards in the KFD topology, where that machine lists two): 1,232 of 1,232 at
  every start. That kernel has `drm/amdkfd: Clear VRAM on allocation` too, so that change alone is not it.
- **A wait is enough.** On that machine 0.5 s between the release and the next allocations, or between the
  allocations and the copies, left no tensor wrong (14 starts of 14; 3 of 3 without a wait had 971-1,013 wrong a
  rank). Allocating everything before copying, without a wait, changed nothing. So something still runs on VRAM that
  was just released, for well under half a second; what, in the kernel or the runtime, is not known.
- **What the engine does.** The compaction reads every tensor back, copies the differing ones again and asks for two
  clean read-backs a second apart; the hash constants are checked before the row store is built; and once a process
  has seen a difference it waits a second after each later release of cached VRAM
  (`FREETOKEN_VRAM_RELEASE_SETTLE` sets that wait from the start).
- **EXL3 on two identical cards.** The experts' intermediate is five 128-wide blocks: 3 + 2 on two ranks, never 2.5,
  so `serve.sh` gives such a profile `FREETOKEN_TP_SPLIT=0.6`. The expert cache is then planned on rank 0 and rank 1
  keeps VRAM the cache cannot use. `FREETOKEN_TP_SPLIT_DENSE=0.4` (the GatedDeltaNet heads and the shared expert the
  other way round) was kept: on the two XTX 10,332 expert slots instead of 9,190 and decode 93.8 -> 100.0 tok/s
  (medians of 7 runs), 11,106 slots and 101.7 tok/s with the whole profile. On the XTX + XT it gives the smaller card
  the work: +5.5 % slots, decode ~6 % slower.
- **Tried, not kept as a default: the attention on one rank** (`FREETOKEN_ATTN_RANK`). The model has two K/V heads,
  one a rank, so the attention cannot follow an uneven split, only move whole. It frees 8 GiB on the other rank
  (20,838 -> 12,684 MiB on the XTX, 14,837 expert slots planned instead of 11,336) and answers as before on 110k-token
  prompts, four requests at once and conversations taken back from the RAM tier. On the two XTX it gave the slots
  (10,404, and 11,833 with `FREETOKEN_TP_SPLIT_DENSE=0.7`) but an 8.3k-token cold read 11-15 % slower and decode
  78-91 tok/s against 94-102: one rank then computes all the attention. Long contexts and several requests were not
  measured there.
- **Also from that report**: the automatic GPU choice took the integrated GPU as rank 0 (it reports 62 GiB, a share
  of the RAM); it now keeps the cards of the architecture of the one with the most compute units. And a command
  copied from an older `--dry-run` lacked `FREETOKEN_GDN_SNAP_HOST=1`: 9,190 slots instead of 11,106.

## 53. Upstream up to c84946b (2026-11-21)

27 commits merged, the authors' kept; 15 files conflicted. What upstream brought: quantized K/V rows
(`--kv-cache-dtype fp8_per_token_head` / `int8_per_token_head`, `27740fe`, one GPU), DFlash 2 drafts (`08cee44`,
`1ba3e71`), `--online-quant df11` (`56e7f3a`), `--speculative-token-map`, Gemma-4 E2B / E4B and its assistant draft,
DeepSeek-V4.1 GGUFs, a ripple-65b preview, timings on every streamed chunk, the `developer` role rendered as `system`,
graph captures writing their K/V to the dummy page (`340db81`), and the CPU expert executor's work split by expert
(`5209c8c`, `c84946b`).

- **The CPU executor's grouping is upstream's now.** Upstream groups a step's routes by expert as this tree's
  `FREETOKEN_CPU_MOE_GROUP` did, for every format and in the second pass too; this tree's grouping is gone and the
  variable turns upstream's off. The EXL3 format, which runs its tasks whole, keeps its own groups.
- **Quantized K/V rows: every pool but QSA's.** The QSA kernels of this tree (K/V in host RAM, the decode K/V cache,
  the stores fused into the q/k launch) read compute-dtype K/V; rather than a second path nobody measured, the QSA
  pool, backend and attend kernel refuse `--kv-cache-dtype` at start. This tree's own int8 K/V
  (`FREETOKEN_QSA_KV_INT8`) lost points on the agentic benchmark, so nothing asks for it today.
- **Found by the test suite:** the RAM tier's new guard read `kv_format` on pools that have none (56 tests). **Found
  by a second read of the merge:** the int8 dense method lacked upstream's `online` flag (no path reads it there
  today), the `--kv-cache-dtype` help still named `qsa_sparse`.
- **Checked** (`xtx-xt-4x262k` as the launcher starts it, the image of the merge against the one before, kernel cache
  filled): NVFP4 12 of 12 greedy answers identical, 149.4 tok/s against 148.0; a 255,420-token read at
  4085 tok/s against 4182 (one pass each), the answer after it at 128.8 against 128.5, the next turn the same text.
  EXL3 3.05 bpw: 12 of 12 identical, 161.9 against 161.3; the read at 3648 against 3647, the answer at 134.7 against
  134.5, the next turn the same text. `--hybrid` on `xtx` (NVFP4): 72.2 and 71.6 tok/s against 71.4; its answers
  differ from run to run on one image as much as between the two (6 of 12 identical either way). No GPU fault or error
  in the nine servers. The CPU suite passes (the GPU tests skip).
- Not tried on RDNA3: `--speculative-algorithm dflash`, `--online-quant`, the quantized K/V rows on the other pools.

## 54. Upstream up to 173469a (2026-12-04)

20 commits merged, the authors' kept; 13 files conflicted. What upstream brought: Inkling 2 mini (`42ccacd`, its
fp8 / int8 K/V readers `90f44fa`, `--moe-strategy hybrid` / `cpu` `81c162b`, verify rows `4378f74`, DSpark drafts
`aadcbf2`, the decode attention split `173469a`), MXFP8 expert kernels for the GPU and the CPU (`3cdcc80`), `ft bench
serve` (`bd210ed`), fp8 K/V read as fp16 bit patterns in the gfx11 decode kernel (`73150e4`), rank 0 waiting for
every rank's subscription before its first send (`a15ddda`), generations ended when the backend worker dies
(`d819084`), release 0.2.3.

- **Two activations wanted id 5.** Upstream's CPU `softcap_swiglu` (Inkling 2) and this tree's `situ` (ERNIE 5.5
  Flash) both took the next free id of the CPU expert executor: `situ` is 6 now. Both compute the same expression
  (cap * tanh(x / cap) on each half, the gate's times its sigmoid), each with its own two scalars.
- **Upstream's vectorized hybrid ensure kernel (`e4fce0d`) compares `tl.histogram` counts**, the form Triton 3.8
  folds to false on ROCm (section 18): this tree's 16-wide loops over the routes stay, the rest of the commit is taken.
- **The NVFP4 prefill** takes upstream's shared buffer for the gate_up and down outputs (`a7a8236`) on this tree's
  tiles and token blocks, and still returns a new tensor.
- **Found by a second read of the merge and by the suite:** `tests/scheduler/test_io_relay_handshake.py` (4 tests)
  built a config without upstream's new `distributed_timeout`, and its test that the first request is lost without
  this tree's handshake no longer holds: upstream's rank 0 now waits for the subscriptions itself. The test checks
  that instead; the handshake stays beside upstream's wait until a two-card server is checked without it.
- **Checked** (the image of the merge against the one before, each model started as the launcher starts it, kernel
  cache filled, twelve greedy prompts then a long read and the turn after it):
  - NVFP4 on `xtx-xt-4x262k`: 12 of 12 answers identical, 134.1 tok/s on average against 130.7; a 220,012-token read
    in 72.4 s against 73.8, the answer after it at 125.9 tok/s against 125.6 and the next turn at 146.7 both, the same
    texts.
  - EXL3 3.05 bpw on `xtx-xt-4x262k`: 12 of 12 identical, 140.7 against 140.2; the read in 65.4 s against 65.6, the
    answer at 112.3 both, the next turn at 130.8 both, the same texts.
  - ERNIE 5.5 Flash on `ernie55-q3km-2x262k`: 12 of 12 identical, 22.2 against 22.0; a 37,395-token read in 66.7 and
    61.3 s against 61.5 and 61.8. The answer after that read differs between two starts of one image (both images,
    two starts each), so it says nothing about the merge.
  - No GPU fault or error in the eleven servers. The CPU suite passes (the GPU tests skip).
- Not tried on RDNA3: Inkling 2 mini, MXFP8 experts, DSpark, `ft bench serve`, the fp8 K/V reader (the QSA pool of
  Qwen3.8-Flash-Next refuses `--kv-cache-dtype` rows).

## 55. Qwen4-35B-A3B: message text encoded apart from the control tokens (2026-12-06)

Reported: agent sessions on Qwen4-35B-A3B that come back to the same exchanges and runs that never end, about one in
two or three with several sub-agents on six conversations at once, not seen with Qwen3.8-Flash-Next.

- **Not reproduced.** The sampling defaults are the same for both checkpoints; the prompt the server renders is the
  release's protocol; six conversations of ten turns, one by one then at once, all end with no answer repeated; six
  streaming tool agents at temperature 0.6 on audits of this repository: five of six end with their report (39-62
  steps, up to 152k tokens), none repeats a call.
- **Found on the way.** The sixth agent searched the code for the reasoning tags and died at its second step. The
  server encoded the template's flat string, where a `</think>` in a message is the control token: asked to search
  for `<think>|</think>|reasoning_content`, the model read `|reasoning_content` (6 of 6). And its own call naming
  the tags came back cut by the text parsers, its arguments not JSON, the next request refused with HTTP 400. The
  release's encoder (`encoding_qwen4.py`) encodes message text apart, segment by segment.
- **Changed** (`FREETOKEN_QWEN4_SEGMENTS`, on): the server builds the release's segments and encodes each on its
  own; the detokenizer, which has the token ids, marks the control strings spelled with ordinary tokens for the
  parsers. The same six-request probe: 6 of 6 patterns read and returned whole, streamed or not; the six audits again:
  six of six end (10-68 steps, up to 163k tokens), no request refused.
- **Not checked:** the release's own tokenizer class was not run beside it (the joined segments are the template's
  string on 400 random conversations, and the published example gives the published ids); whether this is what the
  reported sessions hit depends on their text, which was not looked at.

## 56. Qwen4-35B-A3B: penalties, thoughts in a loop, the GGUF's tokenizer, NVFP4 against Q8_0 (2026-12-10)

- **Presence penalty against the endless thoughts: no.** Four turns that had thought to the token limit, 12 replays
  each, six at once, T 0.6, without and with `presence_penalty` 1.0 (median thinking tokens, replays at the limit):
  25,079 -> 5,637 (3 -> 0), 17,950 -> 14,816 (literal loops 5 -> 3), 25,601 -> 16,121 (3 -> 0), 87 -> 8,722 (0 -> 1).
  0.5 on the first: 17,597, 3 at the limit. `frequency_penalty` 0.5: short thoughts, broken sentences.
- **Found on the way: a penalty cost 40 % of the decode speed.** 139-143 tok/s for 230-250 on one request, 59-62 for 82
  on six. Two causes in a verify step: penalties sent it off the candidates path (`FREETOKEN_SPARSE_LOGITS`) to a
  gather of the whole rows, and the rows' counts indexed by draft ids read one at a time, each a wait for the forward.
  The counts are now one indexed add, and each rank penalizes its shard before its candidates
  (`FREETOKEN_SPARSE_PENALTIES`): 239 and 80 tok/s; the indexed add alone 218-232 and 74-75. Six greedy prompts under
  the penalty: the same texts on the image and on each step of the change.
- **A thought in a literal loop** writes one line 21-146 times (5 of 12 replays of one turn); the others repeat a line
  at most 7 times. `FREETOKEN_THINK_LOOP` cuts at the N-th copy and resumes like the thinking budget: with 6, 12 of 12
  end with a tool call, 3 cut, one of them on a list's line. Three whole reviews (orchestrator and sub-agents, 1,500 s
  each, the harness guard on) with 10: two end (1,259 s, 1,109 s), one is in its third round at the time limit; 2 of
  508 responses cut, both followed by a tool call; 5 at the token limit, their most repeated line written 7 times at
  most. The long thoughts of a real session wander, they seldom loop. Off by default.
- **The Q8_0 GGUF was tokenized wrong.** Its `tokenizer.ggml.pre` is `qwen4`, a name the loader did not know: GPT-2's
  split and merges applied inside whole words. 12,000 characters of Python: 3,221 tokens for 2,754; a 12,404-token
  agent request: 13,505. Seen when the two checkpoints' dumps could not be aligned. With the release's pattern and
  `ignore_merges`: the same ids as `tokenizer-compat/`.
- **NVFP4 against Q8_0**, teacher-forced over 458,044 positions (`FREETOKEN_DUMP_PROMPT_TOPK`), each position's top
  40: same first choice 83.3 %, KL 0.367 overall, which says little: NVFP4 on two cards against NVFP4 on one (the
  floor) agrees no better on the same positions. By the role of the text: the model's own turns 97.1 % (KL 0.013) for
  a floor of 98.0 % (0.006); raw files 92.7 % for 94.8 %; tool results 80.2 % for 83.1 %; the system prompt 67.7 %
  for 71.5 %. The untuned prefill kernels give the tuned ones' dump bit for bit, and two starts of one profile the
  same dump.
- **Where the floor comes from.** Sent alone as raw text, the tool definitions give KL 0.33 between two cards and one,
  Python and this README 0.01; with or without the control tokens, the `system` line or the effort line. The same
  between a 0.55 and a 0.50 split of the two cards, with NVFP4 (0.334) as with Q8_0 (0.339). The residual streams of
  two cards and one differ by 1.2-1.3 % after the first layer on all three texts (bf16 sums in another order) and
  by 12-14 % after the last on Python and the README, 33 % on the tool definitions, apart from about layer 17.
- **What amplifies it: the experts' routing.** A debug hook saved every layer's router logits and a projection of its
  MoE input on five raw texts (823-2,382 tokens), on two cards and on one; a third server on one card then routed
  with the two-card run's logits. Two cards against one: the first 1,430 tokens of the tool definitions agree on the
  first choice 58.5 % of the time (KL 0.90), their next 824 tokens 88.5 % (0.15), a tool result, Python and the
  README 95-97 % (0.025-0.031). With the routing imposed: 95.3 % (0.018), 97.7 % (0.008), 98-99 % (0.004-0.005);
  routed with its own saved logits, the one-card server gives its own dump bit for bit. At the first layer the MoE
  inputs differ by 2 % and 34-39 % of the positions already choose another set of eight experts; without the imposed
  routing the tool definitions end with 2-3 experts of 8 changed at 95 % of the positions and inputs 35-45 % apart
  (Python: 54-58 %, 18 %), with it the inputs stay 1.4-4.2 % apart through the 40 layers. The router is flat (the
  eighth expert weighs 8-11 % of the eight) and its bf16 logits, around -3.8, move by steps of 1/64 to 1/32: the
  eighth and the ninth are exactly tied at 28-55 % of a layer's positions, within one step at 62-92 %. Not the sum
  over the two cards: a rank's partial output is 0.62-0.77 of the sum's norm. The eight chosen on fp32 logits instead
  (a prefill-only trial, the weights unchanged): 10-14 % of the first layer's positions differ instead of 34-39 %, but
  the end moves little (the tool definitions 62.3 %, KL 0.81; the others 10-35 % lower KL), and the same cards with
  and without it are as far apart as two cards and one. Not built. Why the tool definitions more than the rest is
  still a guess: text the chat training never asked the model to predict (the system prompt, the tool schemas, tool
  results and user turns are the low rows of the table above; a tool result sent raw behaves like Python).
- **Three more things that do not shorten the long thoughts.** The experts chosen on fp32 logits (a trial patch, decode
  included): the 12 replays of the first turn above think 28,159 tokens in the median, 4 at the limit, against 14,557
  and 2 on the same build without it the same evening (25,079 and 3 the day before: the spread of 12 replays is that
  wide). Temperature 1.0 for the whole server, on the agent stack itself (an orchestrator and its workers reviewing a
  repository, a guard against repeated tool calls on): 22 of 342 responses think 8,000 tokens or more and 1 reaches
  the limit, against 43 of 509 and 5 at 0.6; two runs against three, too few to call it a gain. And the closing tag
  kept at the probability the model gives it at temperature 1 while everything else stays at 0.6 (a trial): 16,342
  and 3 of 12. Counted on that server: `</think>` is among a row's 20 candidates on 13 % of the verify rows, and above
  5 % on 14 rows of 322,000. None of the three is in the tree. Nor is it the NVFP4 quantization: the Q8_0 GGUF on the
  same four turns, 12 replays each, thinks 8,000 tokens or more in 37 replays of 60 (5 at the limit), NVFP4 in 77 of
  114 (the first turn 11 of 24 against 52 of 78, the fourth 7 of 12 against 3 of 12). The lengths fall in two groups,
  under ~2,000 tokens or over ~10,000, so a median of 12 replays says little: count the long ones. Nor does the
  template's `reasoning_effort` `low` shorten them: 31 long replays of 48 on the same four turns, 9 at the limit (sent
  inside `chat_template_kwargs`: beside an `enable_thinking` there, a top-level `reasoning_effort` is not read). What
  such a thought holds, read on 17 of them: not a loop but the work itself. Asked to find bugs in code it has already
  read, the model reviews it inside the thought, one function after the other (up to 100 numbered sections, 91-100 % of
  the lines unique, some functions visited again), then calls its tools: 11 of the 17 did, the others reached the
  client's 32,768-token limit first and were lost. The short ones stop at "let me look at the rest of" and call a tool.
  With 65,536 tokens a response on the four turns, 12 replays each: 9 of 48 thoughts pass 32,768, 6 of them end by
  themselves (33,186-43,487 tokens, tool calls after), 3 fill the 65,536. The whole
  review twice with that limit: both ended, 5 of 355 responses pass 32,768 and 4 of them end by themselves; twice at
  32,768 on the same build: both ended as well, 2 of 296 responses lost, and no slower.
- **`softmax` on more than 2^22 rows** (the fp32 sampler's kernel; `tests/spec/test_rejection.py` draws 18 M rows) was
  refused by HIP on the 7900 XT when its first call was that large (`invalid argument`: a launch of more than 2^32
  threads). It now runs such a batch in slices of 2^22 rows; serving never came near it. Also: the server's line for a
  thought cut by the budget or the loop cut was written to a logger without a handler and never reached the log.
- A test server of this session took an amdgpu page fault on the 7900 XTX 21 minutes after its start (one request
  decoding at 107k tokens; GPU reset, the desktop session lost); both ranks raised and the server exited within 20 s.
  Not out of memory (the card had ~4.6 GiB free in steady state); not seen again in the servers after it.

## 57. A prompt that ended the server: the desktop's VRAM, prefill chunks sized by what is left (2026-12-11)

- **Seen:** a served Qwen3.8-Flash-Next NVFP4 (two contexts of 262,144) died on the first long prompt of a session,
  twelve times over two days, each a `torch.OutOfMemoryError` on the 7900 XTX in a prefill chunk of 5.5-9k tokens; the
  client sent the prompt again after each restart.
- **Cause:** the cache plan read the card's free VRAM from HIP, which leaves the graphics stack out (1.6 GiB of desktop
  buffers that day); the allocator's cap (`FREETOKEN_VRAM_MARGIN_MIB`) does count them. The plan gave that VRAM to
  expert slots, the cap took it back from the prefill's share: about 1.1 GiB left for a chunk that peaks at 1.2 GiB
  for 16,384 tokens, and an out-of-memory error in the scheduler's loop ends the rank.
- **Reproduced** on the image with the allocator's margin raised until 1.0 GiB was left: an 8k-token prompt passes, a
  14.6k-token one ends the server (HTTP 500).
- **The plan** now counts free VRAM as the driver does (`FREETOKEN_VRAM_PLAN_DRIVER`).
- **The guard** (`FREETOKEN_PREFILL_VRAM_GUARD`): the cap follows what lives outside torch, and each prefill chunk is
  sized by the room under it, the ranks taking the smallest answer. Peaks measured first (the same on both ranks, the
  same for one or four prompts in the chunk): 400 MiB at 1k tokens, 1,225 at 16,384 (1,306 for a start's first chunk);
  Qwen4-35B-A3B 310 and 1,030. A first estimate learned from the first chunk (400 KiB a token) cut every chunk to 4,096
  with gigabytes free; the plan is 768 MiB + 40 KiB a token. Same margin as the reproduction: the 14.6k-token prompt, a
  72k-token one and four at once pass.
- **A program started beside the server** (a second process holding VRAM on the XTX): 1.3 GiB, 38k tokens read in
  13.6-14.9 s instead of 10.6; 2.1 GiB, chunks of 256 tokens, 9.4k tokens in 23.7 s; 2.5 GiB, HTTP 503 at once and the
  server lives; the program gone, full chunks from the next prompt. Two faults found on the way: the allocator kept its
  cached blocks above a lowered cap (the card stayed 15 MiB from full; they are released now), and a refusal was kept
  for the next prompt after the VRAM came back.
- **Under six tool agents** (Qwen4-35B-A3B, `--agents 6`, a program taking 6 GiB on the XTX in the middle of the run)
  the first version died on its first shrunk chunk: it counted as free the 544 MiB that the CUDA graphs' private pools
  hold, which `memory_allocated` leaves out and the allocator's cap counts (988 MiB "left", 444 in fact). The room is
  now the cap less the allocated bytes less what stays reserved once the cached blocks are released (584 and 480 MiB
  a card there, 81 and 63 on Qwen3.8-Flash-Next with two requests). The same run after: six prompts refused while the
  program held the VRAM, the requests already writing went on, and once it left a whole run of the six agents (195
  turns, conversations of 38k-111k tokens) with no error: first token after 0.53 s (median; 1.27 s one turn in ten),
  65 tok/s each on turns of 200 tokens or more.
- **With room, nothing moves:** 14 greedy answers a model (six 2-3k-token prompts twice, a 116k- and a 69k-token read)
  identical to the image's; Qwen3.8-Flash-Next NVFP4 reads 4,148 and 4,239 tok/s (image 4,147 and 4,192), Qwen4-35B-A3B
  6,773 and 6,983 (6,732 and 6,976), decode within 1 % on every answer but one.
- Not done: giving expert slots back at run time when VRAM stays short (the cache cannot be rebuilt on two ranks).

## 58. Starts that took twice as long: the GPU queues stopped while the banks load (2026-12-12)

- **Seen:** the same server started in 121 s or in 4-7 min (the restarts of section 57: 3 min 52 to 6 min 56; a first
  start of an evening: 14 min 12).
- **Where a normal start goes** (Qwen3.8-Flash-Next NVFP4, two contexts, 121 s): 86 s in the expert banks, 75 s of it
  while each rank reads the 63.3 GB of expert files with O_DIRECT, 135 GB in all at 1.8 GB/s (the drive's ceiling,
  eight to thirty-two `dd` at once: 3.0-3.3 GB/s on its PCIe 3 x4 link). Read here as the disk's time; section 59
  shows it was not. Qwen4-35B-A3B: 68 s, 28 s of banks.
- **Not the page cache as such:** 60 GB of clean page cache before a start: 129 s.
- **Reproduced three times in five** with the page cache full: 284, 298 and 214 s (125 and 128 s the other two). The
  reads and the registration of the banks take what they always take (the last bank is mapped 0.5 s after the last
  read); the time goes after them: the 6.7 GiB of K/V in host RAM allocated in 102-112 s a rank instead of 4, a 4 MiB
  block in 10 s. The kernel reclaims and compacts little meanwhile (140k pages moved in 165 s), but the driver's
  `evicted_ms` reads 198-207 s for each rank and card: every moved page of a bank already mapped stops the queues
  while the driver revalidates, and the process's memory was locked only once the model was loaded.
- **Fix** (`FREETOKEN_MLOCK_EARLY`): a bank is locked when filled, before it is registered; a device-mapped block as
  soon as allocated. Same conditions, alternated: with it 119, 116 and 129 s (`evicted_ms` 1.2-3.5 s twice, 16 s once,
  inside the K/V block's own allocation); without it 214 and 125 s (105 and 7 s). Qwen4-35B-A3B: 70 s, 0.8 s. The same
  greedy answers.
- Two log lines stay: the time the driver took to map the banks, and a device-mapped allocation slower than
  0.25 GiB/s (6.7 GiB take 5-6 s on a normal start).

## 59. The expert load waited on fresh pages, not on the disk (2026-12-12)

- **The disk was the suspect** (section 58): two ranks, 63.3 GB each, 74 s. With every expert file in the page cache
  and read from there, the same phase took 68 s: no disk in it at all.
- **Timed in the fill** (a rank: 25,088 experts, 68-73 s): 55-57 s inside the pack of the pieces into the banks,
  12-15 s waiting for the reader. The pack is two concatenations and four copies; alone, one expert takes 0.24 ms into
  pages already touched and 1.24 ms into fresh ones (2.2 ms in the server). A bank is a lazy anonymous map: each first
  write to a page traps into the kernel for a zeroed page, up to 36 GiB a rank, from the one thread that packs.
- **The reader had the same cost:** a buffer mapped anew for each shard. One reader over the shards:
  1.74 GB/s with fresh buffers, 3.26 GB/s with buffers used again (the drive's ceiling).
- **Two changes, both on by default, neither touches a computed value:**
  - `FREETOKEN_SHARD_BUF_REUSE`: the reader's buffers are used again once no tensor reads from them. A first version
    handed a buffer out again while its shard still waited in the queue: the model answered `!!!!`. The test now makes
    the reader run ahead of its consumer and failed on that version; the 294,914 expert tensors of the checkpoint have
    the same CRC with and without reuse, each checked 300 tensors after it was read.
  - `FREETOKEN_BANK_PREFAULT` (4 threads): the banks' pages are asked from the kernel ahead of the fill
    (`MADV_POPULATE_WRITE`: 1.5 GiB/s a thread, 5.2 GiB/s with four, no trap), through ctypes: `mmap.madvise` keeps
    the interpreter lock for the whole call and four threads of it went no faster than one. All at once in this
    first version; two layers ahead of the fill since (below).
- **Measured** (Qwen3.8-Flash-Next NVFP4, `xtx-xt-4x262k`, two contexts, from `docker run` to ready): 115-116 s
  before; 108-110 s with the buffers; 92, 93 and 99 s with both (the expert phase 74 s to 46-55 s, the driver's
  mapping of the banks 26-31 s to 15 s a rank). The same greedy answers, seven of seven, the 115k-token read included.
  Qwen4-35B-A3B, whose banks are a third of the size: 66 and 72 s against 71 s, the same answers.
- **Tried and dropped:** packing on two to four threads (97 s without the prefault; 92 against 93 s with it); reading
  through the page cache so that the ranks share one read (38.5 s for both ranks against 41.3 s with O_DIRECT, the
  reader alone).
- **Left:** the expert phase is now the disk's: both ranks read all 63.3 GB to keep a 55 % and a 45 % slice of it,
  127 GB at the drive's 3.2 GB/s. One read shared by the ranks would take half of that.
- **The next items of a Qwen4 start** (four contexts, 69-71 s to ready through the launcher's command line):
  - **Shards that hold more than experts:** the reader read every shard with an expert tensor whole. In
    Qwen4-35B-A3B NVFP4 the experts are 18.1 GB of the 24.8 GB of their five shards, in two or three runs a shard;
    in Qwen3.8-Flash-Next the expert shards hold nothing else. `FREETOKEN_SHARD_READ_EXTENTS` (on by default): the
    header first, then only the byte ranges of the tensors asked for, at their own offsets in the buffer (a hole
    under 1 MiB is read through). The 122,882 tensors of Qwen4 and the 294,914 of Flash-Next have the same CRC as
    from whole shards; the reader alone 10 s against 12 s.
  - **The pack copied each expert twice:** profiled, a rank's fill of 23 s held 5.4 s of `torch.cat` (gate and up
    joined in a fresh 1.5 MB tensor for each expert) and 5.0 s of copies into the banks. The two halves now go
    straight to their rows of the bank (`copy_fused`); unmapping the reader's buffers, 1.5 s, moved to a thread.
  - **Measured, the same night, the same prompts, through the launcher's command lines:** Qwen4-35B-A3B four
    contexts 62, 62 and 63 s against 69, 70 and 71 s for the image before; six contexts 67 s (71 s before these two
    changes). Qwen3.8-Flash-Next NVFP4 two contexts 96 s against 124 s, three contexts 98 s against 126-163 s; EXL3
    3.05 bpw four contexts 88 and 89 s against 97, 98 and 118 s, on the XTX alone 74 and 76 s against 90 s. The same
    greedy answers on each, seven of seven, the long read included. The GGUF Q8_0 of Qwen4, whose banks come another
    way: 78 s against 77 s; its greedy answers differ from one start of the same image to the next, so they compare
    nothing.
- **What the first version of the two changes above cost in RAM, found on EXL3:** its expert shards are 8.2 GB
  each, not 0.35 GB. With every bank's pages asked for in the first seconds, and buffers kept for the next shard
  whatever its size, the load of the one-card profile peaked at 72.5 to 78.7 GiB of anonymous and shared memory
  against 60.0 GiB for the image (56.2 GiB at ready for both). Now the prefault threads stay two layers in front of
  the fill, a buffer serves again only a shard of about its size, and an idle buffer that fits no shard still to
  come is freed at once. Peak against the image's, in GiB: Qwen4 49.7 / 49.6, Flash-Next NVFP4 two contexts
  92.0 / 91.8, three 98.4 / 98.6, EXL3 four contexts 83.2 / 83.1 (each the figure at ready); EXL3 on the XTX
  alone 66.2-67.0 / 60.0, where two 8.2 GB buffers still stand beside banks that fill faster than they did.
- **Tried and removed, the host K/V allocated during the expert load:** one `hipHostMalloc` of 11.0 GiB a rank
  with four contexts of Qwen4 (16.5 GiB with six) takes 8.9 to 14.0 s after the weights, and its size follows from
  the reserve. A thread making the same call while the experts load gave 62 s against 65 s to ready: only part of
  the call overlaps, since while the driver allocates, the threads of the process that map memory wait (the
  checkpoint's index parsed in 5.8 s instead of 0.27 s). And it brings the block forward into the moment the reader's
  buffers and the banks peak: the EXL3 3.05 bpw profile with four contexts, 83 GiB at ready, reached its
  container's 104 GiB during the load and was killed there, three starts out of three. Removed; the allocation's
  time is now logged.
  Mapping the block ourselves (pages asked ahead, locked, then registered) took 9.8 s against 15.4 s for 16.5 GiB,
  but it is another kind of mapping than the one the decode attention was measured on: not done.
- **Left for Qwen4:** each rank still reads every expert whole to keep its slice. Gate and up are cut on rows, which
  are contiguous bytes of each tensor (two thirds of the expert bytes); down is cut on its packed columns.

- **Measured again for the release, on the image built from this tree** (a first server per row to compile the
  kernels, a second for three `quick_bench.py` runs and the two-pass depth sweep): the nine rows of the banner and
  the three `--no-mtp` rows of benchmarks.md. Qwen3.8-Flash-Next NVFP4 `xtx-xt` 115-142 tok/s (107-133 in the docs
  before), EXL3 3.05 bpw 135-172 (134-168); Qwen4-35B-A3B `xtx-xt` 181-281 (218-269): its 40k step gives 180.7
  tok/s where the docs had 217.6, and the image before this work gives 179.8 on the same step the same morning, so
  the step moved with an earlier commit, not with this one. The banner's full track went from 280 to 300 tok/s; its
  RAM figures for Flash-Next on two cards, 83 and 62 GiB, were behind the docs' 85 and 63 (85.1 and 63.4 measured).
  One cold 8.35k read of Qwen4 on `xtx` took 3.89 s against 1.76-1.80 s; ten more runs, two of them with 500 MiB
  taken on the card beside the server, gave 1.69-1.82 s.
- **A buffer freed under the reader, found on rereading:** the consumer's `trim` could close a buffer the reader had
  just taken and held no view of yet, when no later shard was of its size. The pool now keeps the last buffer it
  handed out; a test takes one, trims, and writes to it.

## 60. A non-streamed request read to the end for a client that had left (2026-12-12)

- **Seen** while testing section 57: a client that gave up on a non-streamed request left the server reading its
  prompt in 256-token chunks for minutes.
- **Measured** (Qwen4-35B-A3B, a 150k-token prompt, the socket closed after 3 s): streamed, the request is aborted
  after its first 16,384-token chunk; non-streamed, the engine read every chunk to the end of the prompt.
- **Cause:** only the streamed path watched the connection. The usual check, `request.is_disconnected()`, sees
  nothing here: its zero-time receive is cancelled inside the wait of the server's `@app.middleware("http")`.
- **Fix:** the three non-streamed routes (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`) wait for the
  connection's next message beside the generation; after the body it can only be the disconnect, which cancels the
  generation and aborts the request in the engine. Same test: aborted at the second the socket closes, one chunk read.

## 61. A tour of the pages, and one card at 262,144 tokens (2026-12-12)

Every page except this one was read against the code, the profiles and `rdna3/serve.sh`, and the same figure
compared across pages. About forty statements were corrected: the head's gains still quoted from before the last
re-measure (`decisions.md`, `limits.md`, `profiles.md`), the cached experts in `decisions.md`, Qwen4-35B-A3B's
decode in `limits.md`, what `--agents` past four does with Qwen4-35B-A3B (it keeps its drafts), the switches a
derived profile lacks, the test that fails on a mounted tree (`test_cpu_extension_supports_situ`), the length of the
CPU suite, the counts of default-on switches, `--low-ram`'s saving (11 GiB since the GatedDeltaNet states moved to
RAM), ERNIE's pointers to a page that does not hold its variables.

**131,072 tokens on one card was a setting, not a limit.** The pages gave it as what fits, from one VRAM peak of
Qwen3.8-Flash-Next NVFP4 on the XT. Measured with `--ctx 262144` on the image of `a4b6e7f`, one server per row and a
depth sweep to 260k: all six rows (three checkpoints, `xtx` and `xt`) read and answer to 259.8k without an error,
Qwen4-35B-A3B 5-9 % slower in decode than at 131,072 and Qwen3.8-Flash-Next 18-28 % slower, the VRAM peaking at
21.3-22.0 of 24.0 GiB on the XTX and 17.6-18.2 of 20.0 on the XT
([benchmarks.md](benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)). The profiles keep 131,072 as
their default.

- Past 262,144 on one card: Qwen4-35B-A3B on the XTX with `FREETOKEN_QSA_KV_HOST=1` put in place of
  `FREETOKEN_HOST_KV=1` in the launcher's command and `--ctx 1000000` started in 68 s, locked 42.4 GiB, decoded at
  152-162 tok/s up to 24k and read a 974,131-token prompt in 268.4 s (3,630 tok/s) with the planted value returned,
  the XTX peaking at 21.4 GiB. One run; no profile ships this.
- One start out of nine (EXL3 3.05 bpw on `xtx`, the first with this context on the image) stopped answering at the
  first agent turn of the sweep (a 1,106-token turn on 8,768 cached tokens): one thread of the rank at 100 % CPU for
  sixteen minutes, nothing in the log, no kernel message. The same command ran twice more without it, with
  `PYTHONFAULTHANDLER=1` ready to give the stack, once on an empty kernel cache. Not explained.

## 62. Mistral 5 Nano: a second architecture on the engine (2026-12-17 and 18)

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, model type `mistral_large5`) was a second architecture
on the same engine, tensor-parallel on the two cards, text-only 59 GiB: 40 blocks in a shortcut-MoE layout, 32 GDP
(Gated DeltaProduct) linear-attention blocks and 8 SDSA sparse-attention blocks (top-2048 keys, one KV head of 256
dims, NoPE, 132-byte FP8 indexer rows), a 3-stream wide residual, 28 MoE blocks with 512 non-gated MXFP4 experts of
latent dim 768 (top-10, 4,096 intermediate), 4 dense clamped-relu2 FFN blocks, 8 blocks without an FFN, hidden 3,072,
vocabulary 262,144 untied, no `config.json` and no `mistral-common` (a minimal Tekken v15 loader and the v15 chat
template and parsers are in the tree).

- **Precision defaults kept from the decisions:** stored BF16 dense weights and BF16 SDSA K/V, FP8 indexer, FP32 head
  and router, MXFP4 routed experts W4A8. On a 10-token real-weight text the BF16-dense serving NLL was 1.002 with
  top-1 5/5; the reference's MXFP8-dense round-trip gave NLL 1.020 top-1 5/5; BF16 against fp8 K/V differed by
  rms_rel 0.0356 with top-1 stable; the FP8 indexer selected on 99.49 % of slots the same top-2048 set as BF16 at
  2,600 tokens (minimum overlap 95.51 %). Not agent-validated (`TESTED=0`).
- **TP=2** splits the expert intermediate 2,240/1,856 (`FREETOKEN_TP_SPLIT=0.55`) and replicates the SDSA KV head; the
  29 expert banks (46.2 GiB) stay pinned in host RAM. The profile locked 54 GiB at start.
- **Hybrid prefix cache:** the GDP state was not written at the scheduler's 64-token boundaries until the recurrent
  kernel learned to store its FP32 state and raw conv window there; snapshot/resume is bit-exact at the kernel level
  (`tests/kernels/test_gdp.py`). Served, a 22,360-token sibling of a 22,354-token prompt reused 22,336 tokens at
  TTFT 1.14 s against 22.3 s cold (7.02x on the earlier build), answer correct.
- **Decode:** eager Mistral ran ~6,400 kernels a step with rank 0 spin-waiting at host all-reduces (~9 tok/s on
  greedy 128-token prompts, 2.7 tok/s on `quick_bench`'s 512-token high-miss decode). The paged 132-byte indexer slab
  score became a device-bounded Triton kernel and the QSA radix top-k runs over static buffers, so a Mistral decode
  step fits in a CUDA graph (buckets 1-4); the fp32 LM head weight is widened once at load (bit-exact, removing a
  1.6 GiB cast per step and cutting the graph pool from 1.7 GiB to 0.19/0.13 GiB a rank). On the profile decode is
  now 18.45 tok/s (mean of three controlled unique-tag greedy 128-token prompts) and 18.0-18.3 tok/s on a
  512-token `quick_bench`; cold 8.3k reads stayed at 6.4-7.7 s. Kernel-level selection matched eager exactly on
  2,600 real block-3 tokens (max logit difference 4.5e-8); near-tie greedy reasoning branches still vary run to run
  as on the eager build. RAM locked is 50.5 GiB.
- **Fast dense path:** an opt-in fp32-output BF16 GEMV/GEMM path (`FREETOKEN_MISTRAL_FAST_DENSE`) measured +9 % decode
  (mean 8.95 -> 9.76 tok/s on the eager build) with rounding-level output changes; left off by default.
- **1M context:** `FREETOKEN_SDSA_KV_HOST=1` puts the 8 GiB/card BF16 K/V slab in pinned device-mapped host RAM while
  the 1.03 GiB FP8 indexer slab stays in VRAM; the 1,048,576-token profile locks 70.1 GiB of RAM after start and
  77.9-78.0 GiB after a full 1M read. The first run (eager fp32 indexer scoring, old image) died of a CUDA OOM near
  0.8M tokens with a concurrent GPU check on the XT; with the paged Triton prefill scorer (`FREETOKEN_SDSA_PREFILL_TRITON=1`)
  and no concurrent GPU work a cold 1,038,499-token prompt prefilled in 3,088.9 s (336 tok/s, 128 chunks of 8,192)
  within VRAM margin (XTX 21.60/23.98 GiB used, XT 18.41/19.98 GiB). Retrieval of the planted code succeeded in
  content on a cached-prefix retry with a 1,024-token budget (the 160- and 512-token first attempts spent their
  budgets thinking); decode at 1M without graphs ran 1.69-1.78 tok/s; a cold 8,332-token read took 7.77-8.31 s TTFT
  against 6.25-6.31 s with the K/V in VRAM. Selected-row staging (`FREETOKEN_SDSA_STAGE_SELECTED=1`, copies only, one
  1 GiB slab a card priced into the expert cache) took the 8.3k reads to 6.17-6.22 s, a 64k read from 126.4 to
  57.9 s (2.18x) and the full 1,038,512-token read to 2,536.3 s (410 tok/s, 1.22x; planted code in content after 89
  tokens), with 1.76 / 2.95 GiB free at peak (XT / XTX); it is enabled in the 1M and 4x262k profiles. The eager
  non-graph decode path was still gathering full fp32 indexer rows over the context every layer (1.7 tok/s at 1M),
  so it now uses the graph path's paged Triton score + radix top-k without static buffers (64k decode 9.61 tok/s).
  An opt-in fast-dense path measured 23.57 tok/s against 17.93 on the graph profile (+31 %) but is not bit-exact and
  stays off. The served 1M read and its measured speed are on
  [mistral5-nano.md](mistral5-nano.md#contexts-prefix-cache-and-memory).
- **Host-K/V decode graphs:** capturing decode graphs on the pinned-host SDSA K/V pools works (the same buffers read
  across PCIe): both the 1M and 4x262k profiles run buckets 1-4. On 4x262k a single greedy 128-token prompt decoded
  at 18.01 tok/s against 10.40 tok/s eager on the same build (+73 %), and the 4x4 multi-turn soak ran 49.5 s
  (35.82 tok/s aggregate, 16/16, 0 errors) against 87.2 s eager (VRAM min free XT 1.66 / XTX 2.63 GiB, RAM locked
  66.5 GiB after `/health`, smoke 12/12). On 1M a short decode measured 17.97 tok/s and a cold 8,331-token read
  5.70 s (VRAM min free 1.62 / 2.65 GiB). At 64,045 tokens of context on 4x262k (Triton prefill scorer for the
  timing), 128 tokens decoded at 17.1 tok/s; a repeated cold 64,054-token read prefilled in 49.5 s (the first run
  paid ~27 s of first-use Triton compile; the slot cache makes no difference at this depth) with VRAM min free
  XT 1.54 / XTX 2.62 GiB; deep-context 1M decode is still untested.
- **Slot-cache prefill:** `FREETOKEN_PREFILL_CACHED_MAX=8192` now runs short prefills through the expert slot cache on
  Mistral's MXFP4 banks (the mapped GEMM is bit-identical to streaming, `tests/kernels/test_mistral_prefill_slots.py`);
  on `mistral5-nano-xtx-xt` a 1,432-token prompt TTFT fell 1.78 -> 1.19-1.33 s and a cold 8,331-token read
  6.30 -> 5.90-5.95 s (~6 %), decode stayed 18.1 tok/s, smoke 12/12; the 4x262k 4x4 soak ran 87.2 s against 94.8 s.
  All three profiles set it.
- **fp8 SDSA K/V:** `--kv-cache-dtype fp8_ds_mla` now describes Mistral's 528-byte rows (E4M3 codes, two
  128-group pow2 fp32 scales a slab) and works at TP=2: the Triton store matches `write_fp8_ds_mla_rows` bit for bit
  (including -0.0) and the sparse attention kernel reads the quantized cache (bit-identical to attention on the
  dequantized BF16 rows in `tests/kernels/test_sdsa.py`, 11/11 on both cards). Served A/B on the graph profile:
  KV 2.26 -> 1.29 GiB a card, expert cache 5,588 -> 6,233 slots, decode 17.95 vs 17.96 tok/s, cold 8.3k read
  6.275/6.228 s vs 6.305/7.217 s, smoke 12/12 both arms; not bit-exact (real-weight continuation NLL 1.04994 ->
  1.03758, logits rms_rel 0.0356, top-1 identical), so it stays off by default and outside the profiles;
  `FREETOKEN_SDSA_KV_HOST=1` rejects it.
- **MTP served on two cards (2026-12-18):** the checkpoint's MTP head loads on CPU (33 dense tensors, 512 MXFP4
  experts) and its TP=1 GPU forward matches the CPU reference (`rms_rel` 0.0047); `gdp_verify`/`gdp_state_replay` are
  bit-exact to sequential `gdp_recurrent` in the Triton interpreter and on both cards. Cross-rank draft agreement
  (`MTPProposer.supports_tp`, rank-0 broadcast of drafts and verify rows) and `sdsa_sparse`'s verify graph let
  `SpecRunner` verify on TP=2. The first served attempt exposed a sampling corruption: with `FREETOKEN_SPARSE_LOGITS=1`
  a verify batch (phase `verify`) made `ParallelLMHead.forward` gather the logits inside the model (`is_decode` is
  false for `verify`), and `SpecRunner.verify_step` gathered that already-full slice again; `gather_full`'s
  `[:, :vocab]` slice of the doubled tensor is a non-contiguous view whose row stride is twice its width, so
  `sampling.softmax` wrote its output rows past `probs` and into model weights (rank 0's layer-24 `o_proj.weight`
  turned NaN on the first non-greedy request; every later answer was `<unk>`; greedy requests were unaffected because
  `torch.argmax` honors strides). `ParallelLMHead.forward` now treats `phase == "verify"` like a decode row
  (`local=self.decode_local and decode_rows`; `tests/layers/test_lm_head_dump.py` covers verify), so the verify graph
  keeps local logits and the runner gathers once, contiguous, outside the graph. Served on `mistral5-nano-xtx-xt`
  (rebuilt dev image): smoke 12/12 including temperature 0.6 and `/v1/messages`, a 22,336-token prefix-cache hit at
  2.55 s TTFT with the planted code `7741-ALPHA` and a cached follow-up 2.54 s, a 22k-token cold read 15.5 s
  (1,439 tok/s), `quick_bench` 512-token decode 23.8 tok/s (18.0 off), cold 8.3k read 6.05 vs 5.76 s, agent turn 0.97
  vs 0.88 s; three fixed 128-token greedy prompts 26.57 tok/s (27.08/25.10/27.54) against 17.97 (17.81/18.00/18.11)
  off on the same image (+48 %); `--speculative-num-steps 1` gave 24.93. Greedy answers differ on the fixed prompts
  (first differing token after 12-65 tokens on five of six, and one 16-token budget missed `DONE` because of the
  divergence; the one-step arm diverges at the same places): batched verify rows change bf16 `F.linear` sums with the
  row count, as section 63 records. Off by default and not in the profiles until the maintainers' benchmark accepts
  it. RAM locked 51.6 GiB after `/health` (50.5 without the head), VRAM min free XTX 1.48 / XT 0.70 GiB during a
  4-session soak (2.32 / 1.46 without); four concurrent sessions' 4x4 soak took 95.7 s against 48.8 s (16/16, 0
  errors both), because the verify step runs four rows per request for every request of the batch.
  **Concurrency fallback (run 28, 2026-12-18):** the scheduler asks the proposer per decode batch
  (`Mistral5MTPDraft.verify_concurrency_cap`, `Proposer.use_verify`, `SpecRunner.use_verify`): verify only while
  at most `FREETOKEN_SPEC_BS_MAX` requests decode (default 1), a plain one-row decode step otherwise (the engine
  captures a second graph family on its own buffers; the SDSA capture scratch holds both row counts, and the draft
  graphs keep the verify family's pool). Rebuilt image `9a2f18c54411`: fixed 4-request 64-token workload
  4.46 s off vs 4.64 s on (outputs identical), 4x4 soak **51.5 -> 59.0 s** (16/16, 0 errors; was 95.7), single-request
  fixed 128-token greedy 18.15 -> 26.27 tok/s (+45 %), RAM locked 51.5 -> 51.8 GiB, VRAM min free during soak XTX
  3.28 -> 1.84 / XT 2.39 -> 0.90 GiB; the residual gap is the loaded head's VRAM (expert cache 5,533 -> 5,211 slots)
  and draft prefill of prompt chunks; CPU tests `test_mtp_proposer_verify_concurrency_cap` plus engine/scheduler/spec
  suites pass (409 + 63).

## 63. Mistral 5 Nano: a decode step made of launches (2026-12-26)

Other engines published several times our decode speed on this model (chonk.cpp, Strata, strata-nano, NInferno: see
[credits.md](credits.md)). No per-kernel census had been made since decode
moved into CUDA graphs. Replaying each part of a step alone gave ~5,800 launches and ~40 ms a token, most of them
one-line torch ops of 2.8 us or more, and linears that widened their BF16 weight to fp32 at every call.

- **Fused kernels** (`FREETOKEN_MISTRAL_FUSED`): the same parts, 40.0 -> 7.1 ms on the XT and 39.2 -> 9.0 ms on the
  XTX. Served: 18.7 -> 54 tok/s.
- **What was left**, measured by running one part twice in the served step (the added time is its cost): SDSA 4.0 ms for
  8 blocks, experts 1.7 ms, all-reduces 1.0 ms. The SDSA decode still ran as separate torch ops; one kernel for the
  K/V store, the indexer key and the query quantization, and merged projections: 54 -> 67 tok/s.
- **MTP** then gained nothing (a 3-row verify 19.8 ms, the chained draft step 3.4 ms, eager). A fused GDP verify kernel
  and a CUDA graph for the SDSA draft chain: 66 -> 78 tok/s at 2 steps; 3 steps are slower on most prompts.
- **A smaller quant** (3-bit GGUFs that would fit both cards) was considered for the expert misses and not tried: a
  miss-free step would be only ~0.5-2.5 ms shorter.

The night after went on with the decode, then with the prompts (decode at temperature 0 with the MTP head, cold reads of
repository text):

- **Decode, 78 -> 144 tok/s**: dense layers in int8, the missing experts on the copy engines driven by a host thread, the
  indexer's scores in HIP (610 -> 45 us a layer at 186k keys), and the VRAM this freed given to the expert cache.
- **A crash** found on the way: the sparse attention kernel's 32-512-row profile spilled registers and returned NaN in a
  few rows about once in 1,000 calls under load; the server then died of an illegal memory access. A profile meant to use
  no scratch memory (`FREETOKEN_QSA_NO_SPILL`) ended that; over fp8 K/V it still spilled (section 65).
- **Prompts, 1,460 -> 7,800-8,350 tok/s.** A chunk's time was spread over some twenty pieces, so no single change made it.
  The largest: the selection of the 2,048 keys in HIP and split between the cards, the exchanges between the cards sent
  under the experts' projections, the experts and the GDP recurrence in HIP, fp8 K/V with its own attention kernel, the
  GDP heads swapped instead of their sums, chunks of 12,288 tokens.
- **The K/V in RAM** (the 1M and 4 x 262k profiles) crossed PCIe in BF16. In fp8 (codes in RAM, scales in VRAM) half of it
  does: 901,038 tokens in 197 s against 226, and four conversations of 15,600 tokens at 54.5 tok/s each against 47.9.
- **PCIe was the limit of an 8,192-token chunk**: about 570 MiB of missing experts a layer on the slower card's 26 GB/s.
  What did not help: experts in smaller batches, a pause of their copies during the exchanges, longer runs ahead. At
  12,288 tokens the computation is, with both cards at their power limit.
- **The first request took 7.3 s**: the API process loaded its tokenizer when it came. It now does while the engine loads:
  2.0 s.
- **Four conversations** miss ~2.5 experts a layer and step where one misses 0.15. Without any copy a step would take 12.8
  ms instead of 16.0. The experts in one launch, each waiting for its own weights only (`FREETOKEN_MISTRAL_EXPERT_STEP`),
  gave 3 to 7 %. More VRAM slots would give more: the misses come from the cache's size.
- **A slow mode, and its cause.** Without the MTP head, some starts (4 of 24, later 2 of 3) decode at half speed until
  the restart: 61 tok/s instead of 110. Timestamps in the captured graphs first showed the same GPU work a step and more
  time between two; on later slow starts the graph itself took 15.3 ms instead of 8.7. More or fewer hardware queues,
  synchronizing every stream or another process's queues changed nothing, but attaching and detaching a debugger, which
  suspends and maps the queues again, cured a slow server. The scheduler has a GPU stream of its own, which waits on the
  engine's while the decode graph runs, and a hardware queue that waits slows the one that works. Switched live on a slow
  server, the scheduler on the engine's stream decodes at 111 tok/s and back on its own at 61. It now stays on the
  engine's (`FREETOKEN_SCHED_ONE_STREAM`): 0 slow start of 13. With the MTP head the scheduler already worked there, and
  0 start of 21 was slow. Why only some starts: not found; how the driver places the queues is a guess.
- **Experts written over**, found while reading the code again: the cache holds 28 layers of experts and the draft head's.
  After each long chunk the last layer prefetched the head's as if they were a 29th layer, and nothing waited for that
  copy. Late, it could land on experts a decode step had just loaded. Comparing every resident expert with its copy in
  RAM found 2 to 4 wrong ones after 4 of 12 prompts on a 7900 XTX alone, and none on two cards. The prefetch now stops at
  the 28th layer: none in 30 checks (12 on two cards, 12 on the XTX, 6 on the XT).
- **One card**: the same kernels serve the model on one RX 7900 XTX or XT. The draft head keeps its 512 experts in VRAM,
  about 10 % of the cache, and still pays: 82 tok/s against 75 on the XTX, 69 against 66 on the XT.
- **Agent turns**: a chunk of up to 2,048 tokens (1,024 before) reads its experts through the expert cache, where only the
  missing ones are copied, instead of streaming every layer's: a turn of ~1k tokens 1.66 -> 1.16 s on one card, 0.76 ->
  0.32 s on two.
- **The depth sweep was wrong for this model**: it timed the answer only, and this model always thinks first. Thoughts are
  timed now, and no longer sent back as answers. No figure here comes from the sweep before that.
- **Where it ended**, once sections 64 and 65 were fixed (one request, contexts of 9k tokens up to 260k on two cards, 124k
  on one): 138-150 tok/s and prompts at 5,870-8,220 on two cards, 86-92 and 3,640-4,160 on the XTX, 73-81 and
  3,380-3,830 on the XT.
- **What the RDNA3 cards taught.** A kernel copies to host memory at 14-18 GB/s, a copy engine at 26. HIP picks the engine
  of a stream each time it goes from idle to busy. A copy submitted late from another thread can deadlock behind copies
  that wait for it. Any other running dispatch, a sleeping wave included, made the GDP recurrence 2.7x slower. Two dot
  products are issued together only when neither waits for the sums of the four instructions before: 2 sums in flight
  give 15 T op/s on the XTX, 8 give 53. The compiler forms such pairs in fp16 and never in bf16.

## 64. The rare GPU page fault: memory used before the card can see it (2026-12-27)

A Mistral 5 Nano server alone on the RX 7900 XTX stopped answering at its first long prompt. The kernel's log had a
`[gfxhub] page fault`, a write refused for lack of permission, the kind seen since October about once in 70 starts and
listed below as unexplained. This time the process had hung instead of dying, so it could be questioned:

- The address was the first byte of the first segment PyTorch had ever mapped for the prompts' copy stream, 14,848 bytes
  of it in use. The mapping was there when looked at later.
- **Reproduced alone in seconds, on both cards**: blocks taken on idle streams with expandable segments and written at
  once, while another stream copies from host memory. The same fault status. Without the copies, 25,000 such blocks a card
  gave none; with PyTorch's plain segments (`expandable_segments:False`) and the copies, 1,184 blocks gave none.
- **Cause, as far as this shows**: the mapping call of an expandable segment returns before the driver has written the
  pages in the GPU's tables. The driver does that on a copy engine, so behind the copies already there. A stream with
  work queued hides the delay, an idle one starts its kernel at once and faults. Two milliseconds of wait were not enough.
- **Fix for the side streams**: each takes its first 2 MiB while the card is idle, at the end of the start and after each
  release of cached VRAM (`utils.side_stream`, `utils.prime_streams`). The reproduction with it: no fault in 24 programs
  of 96 first writes; without it, a fault each time.
- **The main stream grows too**, during the first prompts: blocks of 1 MiB taken one by one on it faulted in 5 of 12 runs,
  blocks of 24 MiB in 1 of 6. Mapping one large block ahead did not help the small ones, which the allocator keeps in
  segments of their own (4 faults in 6 runs). So the start now maps both: the scratch of the largest prompt chunk, and
  64 MiB for the small blocks (`utils.map_ahead`). No fault in 18 runs.
- **What it does not cover**: a stream that outgrows what was mapped, or a release of the cache while requests run (the
  VRAM guard's, when another program takes VRAM), which maps the main stream's memory again beside the copies.
- A plain allocation right after the mapping makes the driver wait most of the time, not always: not used.
  `tests/kernels/test_prime_streams.py` keeps the two cases.
- The writes reported lost right after a release on two RX 7900 XTX (kernel 7.2) may have the same cause. Not checked.

## 65. A server that stops in the middle of a step: kernels short of registers (2026-12-27)

With the page fault gone, the same bench on the RX 7900 XTX alone stopped twice in one start, each time in a decode step
after a prompt: no answer, no error, the card idle. The first time it went on by itself twelve minutes later, when the
driver took the queues off the card and put them back.

- The kernel's log had no page fault, only a burst of `sq_intr: error` of type 1, an illegal instruction, with `priv 1`:
  raised in the driver's trap handler, not in one of our kernels.
- **The stuck launch**, read from the queue in the hung process's memory: the sparse attention of a decode step (3 rows,
  64 splits), compiled with 260 bytes of scratch memory a lane. Section 63's crash came from the same kernel in another
  shape, also spilling.
- **Our own profile was at fault**: `FREETOKEN_QSA_NO_SPILL` was checked with BF16 K/V. Over `fp8_ds_mla` K/V, which the
  profiles use, the scales take registers too: 260 bytes a lane up to 512 rows, on one card and on two, and 68 in the
  merge of the splits. Prompt chunks on one card spilled as well (160 bytes).
- **Fix**: tiles of 8 tokens over fp8 K/V, four warps in the merge. A decode step's attention costs the same.
  `tests/kernels/test_qsa_no_spill.py` reads the compiled kernels and fails on any scratch.
- **One card's prompts, by the way**: the HIP attention of two cards took at most 9 heads and left the 16 of a
  single card to the spilling kernel. In two launches of 8 heads, a layer of 8,192 rows takes 10.4 ms instead of 20.9 on
  the XT. Served on the XTX, prompts are read 0 to 4 % faster: there the attention is a small part of a chunk.
- **Not found**: why a kernel with scratch memory fails there. The illegal instruction points at the trap handler
  meeting a wave it cannot handle; the kernel driver's code was not looked into. The Qwen profiles keep their kernels,
  some of which spill, and have not shown it.

## 66. Upstream up to 7406070 (2026-12-27)

61 commits merged, the authors' kept: releases 0.2.4 and 0.2.5 and what followed. What upstream brought is listed in
[changes-from-upstream.md](changes-from-upstream.md#on-upstream-up-to-7406070).

- **Found by reading the merge again, not by the suite:** upstream refuses every GGUF above one GPU, which stopped the
  Q8_0 of Qwen4-35B-A3B on two cards; an EXL3 repack of Qwen4 with its tokenizer at the root no longer loaded; a source
  tree mounted over the image had no compiled host module. All three work again, with a test each.
- **Found by the suite:** the early page lock took upstream's shared banks for mappings of its own; four tests had
  to follow the merged code.
- **Found by starting each model:** Mistral 5 Nano ended its server at the first long prompt on two cards. The layers
  now hold upstream's parallel group, which has no exchange between two ranks; that path asks the engine's
  communicator again, with a test.
- **Checked:**
  - The CPU suite: 2,899 pass, none fails, and no test that passed before is skipped. The kernel, layer and attention
    tests on the cards: 3,192 pass (3,095 before), the same 9 fail before and after (kernels for NVIDIA cards, ggml
    batch sizes gfx1100 has no kernel for, ties in a top-k, one rounding).
  - Token ids of 596 rendered conversations a checkpoint: the same, but for `reasoning_effort` on Qwen4.
  - Qwen4-35B-A3B NVFP4 on `xtx-xt-4x262k`: 12 of 12 greedy answers identical, 242.9 tok/s on average against 243.5; a
    255,437-token read at 6,659 tok/s against 6,579 and the turn after it, the same texts.
  - Its Q8_0 GGUF: 12 of 12 identical, 172.4 against 166.0; the read at 6,277 tok/s against 6,201. The answers after that
    read differ, as they do between two starts of the build before the merge.
  - Qwen3.8-Flash-Next EXL3 3.05 bpw on `xtx-xt-4x262k`: 14 of 14 identical, a 255,420-token read and the turn after
    it included, 153.2 tok/s against 152.1.
  - Mistral 5 Nano on `mistral5-nano-xtx-xt-4x262k`: 12 of 12 identical, 145.9 tok/s against 146.5 and 147.4 (two
    starts). After a 236,390-token read the two starts of the build before the merge differ from each other; the merge
    gives the text of the second.
  - decider-4b (text, a 5,205-token state, an image): the same probabilities to the last digit.
- **Not started on the merge:** ERNIE 5.5 Flash and the NVFP4 checkpoint of Qwen3.8-Flash-Next; only their tests ran.

## 67. Qwen4-35B-A3B up to twice as fast at six requests: fused decode steps, native prompt kernels (2026-12-28)

Two cards (7900 XTX + XT), NVFP4, six requests of room, temperature 0.6. The build before (0a37e0e) and this one on the same
loads:

| | before | after |
|---|---|---|
| six requests writing, together | 515 tok/s | 1,017 |
| three requests | 371 tok/s | 689 |
| one request, greedy | 261 tok/s | 348 |
| first token, prompts of 600 / 1,336 / 3,965 tokens | 151 / 222 / 615 ms | 130 / 190 / 516 |
| six clients, 1,386-token prompts, 64 tokens written | 2.63 requests/s | 3.64 |
| a cold prompt of 198,941 tokens | 29.6 s | 23.8 |

The released image against that build with `--agents 6`, 600 tokens each on eight prompts hard to predict: one request 233 ->
316 tok/s, two together 268 -> 383, three 310 -> 491, four 383 -> 610, six 422 -> 751. The default two-card setup and one
card got the same kernels where they apply ([qwen4-35b.md](qwen4-35b.md#depth-sweep-two-cards-and-one)); on one card the
decode's own (written for each card's share of a layer) do not, and one request gains little.

- **Decode.** A step of six requests spent its time re-reading the same weights once a row, and a step of one request in the
  gaps between ~1,000 launches. The int8 projections on the matrix cores (six requests 484 -> 673 tok/s), the routed experts
  decoded once for the rows that share them (-> 750), the router with the shared expert in one launch (-> 824), each waiting
  program reading its kernel's code ahead (-> 855: after the experts of a wide step the code itself came from VRAM a line at
  a time), the linear-attention layer in one launch without a copy of its state after every row (-> 940), both expert
  projections in one launch (-> ~1,000). Up to 5 drafts a request instead of 3: code rewrites 342 -> 387 tok/s at one
  request, 181 -> 200 each at six; hard text unchanged within the drift; 380-440 MiB more VRAM a card.
- **Prompts.** The server's log showed that with six requests about half of the active time goes to reading prompts, most of
  them 400 to 4,200 new tokens. The sparse attention in one native kernel (3x faster, no scratch memory) and the experts'
  prompt GEMMs in another. A 600-token read is paced by Python, ~1,400 Triton launches: the fast launch path rewritten,
  14.5 -> 9.5 us a launch.
- **Answers.** The bits of a row now depend on how many rows its step has (matrix cores from 5 rows, the recurrent state's
  terms folded every few steps), so a greedy answer written with drafts is no longer the same from one run to the next: the
  build before repeated 8 long-prompt answers of 8, this one 0 or 1 of 8. Without drafts (`FREETOKEN_SPEC_VERIFY_M=1`) it
  repeats 8 of 8, over three passes. On 18 conversations of four turns, six at once, with codes hidden in 30k tokens, both
  builds gave 284 right answers of 284 at temperature 0.6. On two recorded histories where the model tends to repeat its
  previous answer instead, this build was wrong 64 times of 120, the one before 66.
- **Not kept: the exchange between the cards through a coarse-grained mapping.** A kernel writes to host memory at 11-12.6 GB/s
  through an uncached mapping and at 27 through a coarse-grained one, but gfx11 has no instruction to write its L2 cache back:
  an event with a system-scope release has to do it. 40 results of 40 were right in a bench, none wrong in ~4,700 calls of a
  stress test, alone, beside other streams, with pauses before the release; yet in a Mistral 5 Nano server 1 long-prompt
  answer of 32 changed, and the two 236k-token reads tried gave two texts, where the uncached mapping changed none of 32. The
  cause was not found. It gained 3-7 % of a prompt's first token; the code is removed.
- **Read again before the release.** Three reviews of the diff found what the tests had not: the decode admission's new
  shortcut (every model) tested its hits without waiting for the counters written before it, the prompt attention read the
  values of empty entries (masked, but a NaN there would have passed), and a decode reading the experts by the slot map
  relied on none having lost its slot. None had given a wrong answer in the runs; each is fixed, with a test.
- **The depth sweep measured the guessing, not the decode.** It read lists of random words and asked to describe them line by
  line: the model copied, and with up to 5 drafts it kept 5.1 tokens a step. The first figures published for this build,
  296-498 tok/s on two cards against 181-281 before, came from there, and put two cards at up to three times one card, which
  is what gave it away. The sweep now reads this repository's files and asks for thirty different things to compose, at
  temperature 0.6 (2.2 tokens a step): the same questions on both builds give 172-197 -> 245-270 tok/s (+37 %) and prompts at
  5,400-7,030 -> 7,180-8,900 tok/s (+25 %), and two cards write 1.7 times as fast as the XTX alone. Every model's row was
  taken again: Mistral 5 Nano hardly moved (138-150 -> 130-148), Qwen3.8-Flash-Next lost up to a quarter (EXL3 135-172 ->
  109-134, NVFP4 115-142 -> 100-124). In the journal of the reference machine's everyday server one request alone kept 3.1-3.4
  tokens a step with Qwen4-35B-A3B (at most 4 then): that use is easier to guess than the sweep, which errs on the slow side.
- **Seen on the way, in both builds:** three answers asked from the same point of a conversation and dropped can make the
  prefix cache give up the state saved there; the next turn then reads tens of thousands of tokens again (3 to 36 s to its first
  token instead of 0.2): section 68.
- **Not kept either.** Stopping a draft chain on the head's own probability (+3 % at most in a replay of 4,390 acceptances);
  the matrix cores for a prompt's dense layers (rocBLAS already does 68-95 TFLOPS); an all-reduce of a prompt in one launch;
  the launching thread tied to one L3 cache (the forward -5 %, the first token unchanged).

## 68. The state a conversation forks from (2026-12-28)

A request resumes from a saved GatedDeltaNet state, and only the last chunk of a prompt and the end of an answer leave one. Two
defects made requests that part from a common start read it again, both older than section 67's build:

- **The state every branch needs went first.** When its slots run out, the cache gives up the states a deeper one has replaced
  (section 51): one child, a state below. Answers asked from one point fork at a node split off later, which holds no state; the
  state above it has that one child, so it counted as replaced and went before the dropped answers' own. Each branch then read
  its context again, and the state that read left behind went the same way. A state now counts as replaced only when the
  path does not fork before the next one. The random tests of the cache never drew that shape; one of its own now does.
- **Nothing was kept at the fork.** The first prompt's state lies past the point where the second one parts, so each new
  sub-agent read the whole system prompt it shares with the others. The second prompt now ends a pass at that point and keeps
  the state in a slot of its own until its commit (`FREETOKEN_GDN_FORK_TOKENS`).

Tokens read for nothing in a replay on the real cache code, every resumed state and page checked by content:

| | before | the rule | and the state at the fork |
|---|---:|---:|---:|
| three answers from one point at ten depths, twice (20 slots) | 1,334k | 546k | 152k |
| the same with the 7 slots of one card | 1,487k | 1,290k | 152k |
| four agents on a 12k system prompt, 60 rounds | 107k | 107k | 0 |

A chat where each answer is asked a second time read nothing for nothing, before as after. On the cards, Qwen4-35B-A3B, three answers from
one point at eight depths up to 204k tokens and a turn after them, six sub-agents before: 242 s of first tokens in all
-> 55 on two cards, 143 -> 44 on the XTX alone up to 112k. At 204k the third answer and the turn after wait 0.12-0.19 s instead
of 23; a sub-agent past the second 0.12 s instead of 1.0. The second request to part somewhere still reads the shared text,
~0.1 s longer than before. Eight agents at once with requests cut while they were read: 0 wrong answers of 160 on Qwen4-35B-A3B
and of 120 on Qwen3.8-Flash-Next EXL3, before and after.

One pair of runs had an agent answer as if it had not seen its question. The same 200 prompts sent alone and eight at once
failed on the same four: the model refusing the role, not the engine.

## 69. ROCm 10.2, PyTorch 2.15, Triton 3.9 (2026-12-28)

AMD publishes an image with the three together, so nothing is mixed by hand this time (section 50 had put PyTorch 2.15's
ROCm 10.0 wheel over ROCm 10.1). PyTorch 2.16 is out too, without an AMD image: not tried.

- **What broke:** Triton 3.9 has no `tl.make_block_ptr` any more, and the GatedDeltaNet prefill, Kimi Delta Attention and
  MiniMax-M3 kernels were written with it: Qwen3.8-Flash-Next and Qwen4-35B-A3B could not have read a prompt. Those
  kernels address each tile themselves now (`kernel/triton/block_ptr.py`), with a mask where they had `boundary_check`.
  The GatedDeltaNet prefill gives the same bits as before on Triton 3.8, and the same on 3.9, in the same time (2.8-2.9 ms
  against 3.1 for 14,000 tokens in two requests). Only tests that need a GPU saw it; a CPU test now looks for block
  pointers.
- **What would have hidden:** the short launch path (`FREETOKEN_TRITON_FAST_LAUNCH`) turns itself off on a Triton it does
  not know. 3.9.0's launcher makes the same call as 3.8.0's, and is accepted.
- **Speed: no gain.** Both images in turn, `depth_sweep.py`: Qwen4-35B-A3B NVFP4, four requests of 262k, two starts each,
  7k to 122k tokens: 271 tok/s on average against 275, prompts at 7,980 tok/s against 8,190, an agent turn 0.24 s against
  0.23. Mistral 5 Nano, four of 262k, one start each, up to 58k tokens: 137 tok/s against 139, 7,110 against 7,200, 0.65 s
  both. The same locked RAM (46.9 GiB against 46.7, 63.9 against 64.0) and the same VRAM after the start
  within 0.1 GiB (0.2 GiB more a card at the end of the Qwen4 runs); a start with its kernels compiled in 73 s against 69.
- **Answers:** each image repeats its own (11 greedy answers of 11 between two starts, Qwen4), but only 1 of 11 is the same
  between the two, 7 of 11 on Mistral 5 Nano: the rounding changed, where was not looked for. Codes hidden in long
  prompts, six conversations at once, Qwen4: 12 wrong of 692 on the new image, 11 of 664 on the one before. In each, 8 are two
  conversations the model refuses, taking the codes for a prompt injection; the others are 4 answers in 3 conversations
  (another code of the same conversation) against 3 in 3 (the question left aside). The first 208 answers had 3 wrong against
  0 of 180: too few to tell. Mistral 5 Nano: 28 right of 28, not run before. The agentic benchmark was not run on it.
- **Registers:** the Triton kernels that spill to scratch memory (section 65) are the same on both images, most of them with as
  many bytes or fewer.
- **Tests:** without a GPU 2,931 passed. On the cards (the kernel, cache, layer, expert, scheduler and model tests, shared
  between the two), what fails also fails on the image before, the one ggml batch size gfx1100 has no kernel for aside
  (known since section 66, not run again there).
- **Not looked at:** HIP ignores stream priorities since 10.1 unless `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`
  (read in its source), so the priorities this tree gives to its side streams probably do nothing.

## 70. Images for Mistral 5 Nano (2026-12-28)

The checkpoint's vision encoder is served (`--vision`). What was learned on the way:

- **Which reference.** mistral-common 1.13.1 resizes with a cubic filter, 2.0.0rc1 with OpenCV's `INTER_AREA`, and only the second is this
  model's. OpenCV's area filter blends two pixels on both axes as soon as one axis grows: averaging the axis that shrinks was wrong on
  images that shrink one way and grow the other. After that, 28 conversations of 28 had the reference's tokens and pixels.
- **The size limit.** The launcher's 1,024 tokens of the Qwen models cost too much here: 50 ids of 90 read right instead of
  82. A limit of 2,048 still scaled down a 2560x2100 picture and lost a character. The limit is now the encoder's own.
- **RAM.** The encoder first locked 6.9 GiB for 3.1 of weights. Three causes: `pin_memory` rounds a bank up to a power of two (4 GiB),
  PyTorch keeps the pinned buffers of the load (2.3 GiB), and the heap keeps the loader's freed buffers, which `mlockall`
  then locks. `malloc_trim` before the lock gave nothing back; `MALLOC_MMAP_THRESHOLD_=1048576` did (61.0 -> 54.8 GiB with images). The
  heap was not the encoder's alone: without images the server went from 55.1 to 51.6 GiB on two cards.

## 71. One card's decode, short prompts, and two ways a server could stop (2026-12-29)

Qwen4-35B-A3B NVFP4, answers the model composes at temperature 0.6. The released image with its own profiles (ROCm 10.1) and this
build on ROCm 10.2, on two cards:

| | released image | this build |
|---|---:|---:|
| four conversations of 262k, K/V in RAM (`xtx-xt-4x262k --vision`): one request, at 0 / 60k tokens | 264 / 251 tok/s | 283 / 278 |
| two requests together / four | 370 / 569 tok/s | 422 / 651 |
| first token, new prompts of 156 / 370 / 1,042 tokens | 128 / 130 / 184 ms | 73 / 98 / 147 |
| first token, new prompts of 4.5k / 16.1k tokens | 616 / 1,861 ms | 466 / 1,377 |
| K/V in VRAM: one request, at 0 / 60k tokens | 271 / 255 tok/s | 286 / 272 |
| K/V in VRAM: four requests together | 602 tok/s | 646 |
| the RX 7900 XTX alone: one request, at 0 / 60k tokens | 151 / 146 tok/s | 198 / 195 |
| the XTX alone: first token, 156 / 370 / 1,042 tokens | 170 / 198 / 266 ms | 178 / 216 / 256 |
| the XTX alone: first token, 4.5k / 16.1k tokens | 771 / 2,548 ms | 690 / 2,263 |

One card reads its shortest prompts 5-9 % slower than before; which of the new prompt kernels costs it was not looked for.
Two one-card servers at once, one on each card, served four agents each for 4 minutes: 390 requests, none failed.
The first setup of the table then served four agents for 12 minutes: 1,609 requests, none failed, 447 codes of 458 hidden in earlier turns given
back (the wrong answers read are the model refusing, taking the code for a trap), the longest silence 5.2 s, the locked RAM 48.5 -> 48.6 GiB.

- **One card was left behind.** The fused decode kernels of section 67 were written for each card's share of a layer: the 7900
  XTX alone still made ~1,060 launches a step. They have its shapes now, and its missing experts are read by the kernel that uses
  them (579 launches). Two settings were two-card only for no reason: the candidates' sampling asked for two cards, and the
  drafts a step were chosen from Qwen3.8-Flash-Next's step times, so that this model hardly ever checked a second one. The XTX
  alone, each image on ROCm 10.1 and without `--vision`: 152 and 150 tok/s -> 204 and 204, and at 60k tokens 147 and 145 -> 199 and 198; a
  step 11.1 -> 9.5 ms, 1.68 -> 1.98 tokens kept.
- **Two cards.** The attention layer's fill, attention, merge and gate in one launch gave most of it (a step 7.96 -> 7.50 ms), the last
  fusions 2 %. What is left of a step is the experts' own reads and the exchange between the cards.
- **Short prompts** are paced by launches and by exchanges, not by arithmetic: two launches instead of about fifteen for a
  linear-attention layer's inputs, the matrix cores up to 512 rows, the small exchanges on both copy engines at once. Long ones: the
  hyper-connections by blocks that stay in the last-level cache, the selection over a table as wide as the prompt and not as the
  context, the n-gram table in RAM.
- **Two causes of a stuck server, fixed.** (1) While a model loads, a kernel could start before the card saw the memory it was given:
  section 64 had covered the end of the start only. In a reproduction with 32 streams, expandable segments faulted on both cards in
  each of 2 runs, plain ones never in 2,304 first writes a card; the start uses plain ones now. The kernel of the start that failed
  was not identified. (2) The copies between the cards take their completion signals from a ring of 4,096, and one could be armed
  again before its end had been read: both ranks then waited for each other. It takes two 16k chunks of Qwen3.8-Flash-Next queued
  one behind the other. A bench found it, and the test hangs on the code before. Whether a served hang ever came from it is not known.
- **Kernels that spill to scratch memory** (section 65) can be found without a card: Triton and the runtime compiler both build for gfx1100 on
  the CPU, and the compiled object says how much it needs. Qwen4-35B-A3B's sparse attention no longer goes through Triton; the other
  kernels have settings without scratch (`FREETOKEN_NO_SPILL`), 2-4 % slower, so off by default. Mistral 5 Nano's indexer scores need none
  any more.
- **PyTorch 2.15** takes the 80 MiB workspace of a matrix product at each call where 2.14 kept it: the allocator hands the same block
  back, but a peak measured around one call now includes it.
- **Not kept.** The matrix cores for a prompt's dense layers, tried again (3 times slower than the library, as section 67 said); a prompt's
  linear-attention layers by blocks (no gain: they are bound by arithmetic); the scores, the top-k and the expansion of the
  selection in one launch (30 -> 28 us a layer in a bench, nothing in the server); the native attention over the decode cache as a
  launch of its own (replaced by the one above).

## 72. decider-4b: images in groups, waiting requests in one prompt pass (2026-12-29 and 30)

Mapika decider-4b (a Qwen3.5-4B with the Qwen vision tower, bf16) answers questions about up to 16 pictures from one prompt pass
(`python -m freetoken.models.qwen3_5_moe.decision_server`), one server a card on the 7900 XTX and the XT, four requests in flight
each. Public photos (Open Images, with human-checked labels), 8 to 16 a request and six questions on them:

| pictures a second, both cards | before | now |
|---|---:|---:|
| 240x180 to 480x270, most around 300x300 (192 requests) | 53.6 | 149 |
| 1280x720 (48 requests) | 9.9 | 14.6 |
| the two sets together | 26.1 | 46.1 |
| every picture its own size, 180 to 480 pixels a side | 51 | 119 |

- **Where the time went.** Of a request with 16 pictures of 320x240 on the XTX, 394 ms of 578 were the vision tower: each picture
  alone, the tower's weights copied from RAM two blocks at a time for every one. In VRAM and by groups of up to 10,240 patches
  (`FREETOKEN_VIT_GROUP`), 3.4 ms a picture instead of 25; the tower's blocks on the matrix cores (`FREETOKEN_VIT_WMMA`: each
  product's rows stay packed for the next one, the attention of every picture of a group in one launch) take 7-16 % less again.
- **Seconds lost at every new group size.** The first version was slower than before: batches stopped for 3 to 9 s. The tower's patch
  embedding is a convolution, and every group brought MIOpen a new patch count. As a matrix product, which it is (the kernel is as
  large as its step), the stops went away.
- **The prompt.** Waiting requests are read together (8 requests and 8,192 tokens at most), the last layer only on the rows the answers
  are read from, the full attention layers and the delta rule of the linear ones each in one launch on the matrix cores
  (`FREETOKEN_PROMPT_ATTN_WMMA`, `FREETOKEN_GDN_WMMA`): 34 small requests, 408 pictures, the tower's kernels included, 6.04 -> 4.8 s
  on the XTX, 6.88 -> 5.6 on the XT.
  What is left is matrix products at 103-108 TFLOPS, what the matrix cores alone reach once the card is at its power cap.
- **The interpreter.** The server prepares pictures in the threads that hold the requests, and the engine's thread shares their
  interpreter: decoding a request's pictures on a pool of threads made the server 4-5 % slower. The same pool in a server whose
  tokenizer is another process is a gain (section 73). With no preparation at all: 151.
- **Precision.** Against the tower in fp32, a group's embeddings are as far (4.5-6.0 %) as a picture's alone (4.2-6.3 %). Right
  answers of 1,440: 880 before, 871-880 now, 19 answers changed in the first comparison.
- **Load.** 25,920 pictures in nine minutes, then 20,416 of all sizes in three: no error, 4.8 GiB of RAM a server at most, flat. A picture that
  cannot be read, a 4000x3000 one, 16 of 1500x1500 or 20,000 words among ordinary requests get an answer or a clear refusal.
- **RAM that grew all the same.** Longer in use, a server reached the 16 GiB of its container and the kernel killed it: 10.5 GiB
  were in 515 heaps of glibc, which gives threads their own, up to eight a CPU thread, and keeps in each what was freed there. Every
  connection is a thread, and PyTorch started its team of threads under each. The request side alone, without a card, a connection a
  request, pictures of all sizes: 1.4 -> 5.4 GiB in four minutes and still climbing; with four heaps at most, buffers of 1 MiB or
  more given back when freed and one PyTorch thread a connection, 0.9-1.1 GiB, flat over 48,000 pictures, and a request takes 0.32 s
  instead of 1.33. On the cards, photos of up to 1600x1200 for three and a half minutes: 2.2-2.4 GiB, flat, 881 requests; before,
  2.6 -> 3.1 GiB in 443 requests.
- **Two servers, one queue** (`--peer URL`, 2026-12-30): a server hands a request to the other card's when that one has fewer. A client
  that sends to both in turn: 145 -> 150 pictures/s, since the RX 7900 XTX no longer waits for work; one that keeps four requests on each
  gains nothing.
- **Pictures seen before** (`--keep-images MIB`, 1,024 by default): their embeddings stay in VRAM. Half the pictures sent again: 145 -> 178
  pictures/s.
- **The scores in fp32.** bf16 holds a score of 16 to 32 in steps of 0.125, which a temperature of 0.05 turns into jumps of the answer
  (0.50, then 0.78). The letters' scores alone are now computed in fp32: 151 pictures/s against 150. What is left of the noise comes from
  the other requests of the batch: 7 to 11 answers of 1,152 change from one run to the next, before and after.
- **Not kept.** The tower's attention in fp16 (no faster); groups of 20,000 patches (15-25 % slower than 5,000-10,000); 4,096 or 16,384 prompt
  tokens a pass instead of 8,192 (the same within 3 %); Strassen's seven products of eight (the same precision, but 10 % slower: twice the
  memory read a product); int8 products (the matrix cores do them at bf16's rate); the text layers' products packed (1-2 %);
  8 or 12 requests in flight (+2 % at most).

## 73. Qwen4-35B-A3B's pictures, together and on both cards (2026-12-29 and 30)

`xtx-xt-4x262k --vision`, the same photos, time to the first token of a prompt never seen:

| pictures of the prompt | before | now |
|---|---:|---:|
| 1 of 300x300 | 0.105 s | 0.105 s |
| 8 of 300x300 | 0.414 s | 0.162 s |
| 16 of 300x300 | 0.753 s | 0.223 s |
| 1 of 1280x720 | 0.277 s | 0.213 s |
| 8 of 1280x720 | 1.864 s | 0.990 s |
| four requests of 16 of 300x300 at once | 21.1 pictures/s | 79.4 pictures/s |

- **By steps.** The pictures of a prompt through the tower together (`FREETOKEN_VIT_GROUP`): 16 small ones 0.753 -> 0.298 s, large ones
  unchanged. The blocks on the matrix cores (`FREETOKEN_VIT_WMMA`), the kernels of section 72 taught this tower's 72-wide heads: a
  1280x720 picture 99 -> 59 ms on the XTX, 115 -> 67 on the XT, where PyTorch's attention was most of it. Half the patches on each card
  (`FREETOKEN_VIT_SPLIT`; rank 0 alone encoded, the XT waiting): the tower 456 -> 261 ms for 8 large pictures.
- **Outside the cards.** 397 of the 1,525 ms of 8 large pictures were the processor's and the transfers between processes. A picture now
  travels as the bytes of one frame instead of the bf16 values of two (a quarter of the size) and is normalized on the card through a
  table made by the checkpoint's own processor, bit for bit its values; decoding, resizing and hashing go eight pictures at a time: 80 ms.
- **Precision.** 288 questions on photos: 219, 207 and 216 right before (20-23 answers change from one run to the next), 217 now. 360 turns of
  four conversations up to 178k tokens, 1,369 pictures: 209 right of 294 against 205, and 185 s instead of 492.
- **Load.** Eight minutes of the same conversations up to 214k tokens: 954 turns, 3,495 pictures, no error, RAM and VRAM flat. It takes
  1.6 GiB more RAM and 0.35 GiB more VRAM on the XT (the second tower).
- **Not kept.** The tower's weights in VRAM: one small picture 0.105 -> 0.086 s, the rest the same, 0.5 GiB a card.

## 74. Qwen4-35B-A3B's prompts, half the work on each card (2026-12-30)

New texts, two prompts a size, time to the first token (ms); the n-gram table in RAM:

| tokens | two cards, before | now | RX 7900 XTX alone, before | now | RX 7900 XT alone, before | now |
|---:|---:|---:|---:|---:|---:|---:|
| 640 | 116 / 115 | 105-109 | | | | |
| 1,100 | 148 / 150 | 134-137 | | | | |
| 4,000 | 387 / 454 | 362 / 393 | 608 / 574 | 539 / 512 | 645 / 771 | 587 / 700 |
| 8,000 | 841 / 723 | 696 / 633 | 1,362 / 1,106 | 1,214 / 976 | 1,556 / 1,261 | 1,423 / 1,140 |
| 16,000 | 1,349 / 1,347 | 1,201 / 1,190 | 2,557 / 2,364 | 2,251 / 2,071 | 2,507 / 2,492 | 2,270 / 2,269 |
| 32,000 | 3,009 / 2,778 | 2,699 / 2,446 | 4,487 / 5,017 | 3,923 / 4,402 | 5,552 / 5,110 | 5,079 / 4,635 |
| 105,000 | 10,054 / 9,553 | 9,008 / 8,539 | 15,088 / 14,938 | 13,278 / 13,117 | | |

- **Where a 16k chunk went.** A census of its kernels on the XTX: 1,463 ms, of which 249 in the two products of the hyper-connections' mix, the
  same on both cards. Each card now keeps the residual streams of half the rows (`FREETOKEN_HC_SHARE`): a block's sum goes to the card that
  keeps the row, and the mixed rows cross in the other half's place, as many bytes as before. The second product, its activation and the
  mix became one launch (`FREETOKEN_HC_PROMPT`): 8,192 gates a row no longer cross VRAM twice.
- **The delta rule.** Its matrix-core kernel (section 72) never ran here: a long prompt saves a state on the way, and the kernel could only end
  at the end of a text. It now stops where a state is asked for. One card, every head on it, gains the most.
- **Short prompts wait for the card, not for the host**, which has launched everything at 72 ms of 152. The experts' kernel takes two blocks of
  routes a program up to 12,288 routes: 143-146 -> 134-137 ms at 1,100 tokens.
- **Answers.** 120 facts hidden in 30 prompts of 1,600 to 58,000 tokens: 120 right. Ten conversations of three turns, up to 60,000 tokens, read
  again from a saved state: 30 right of 30. Twelve minutes of four conversations with pictures, up to 203,000 tokens: 1,479 turns, no error, VRAM
  flat, as many right answers as the version before (795 of 1,200 on pictures against 740 of 1,133).
- **More of the experts for the faster card: no.** On prompts both cards compute as long (1,223 ms on the XTX, 1,181 on the XT, for 16k tokens).
  Writing, with the same kernels and only the experts moved, one request and four: 16/32 on the XTX 249 and 670 tok/s, 18/32 (the profile) 256
  and 676, 20/32 248 and 664.
- **Not kept.** Blocks of 128 or 256 routes, other shapes of the experts' waves, half the weight rows a wave (1.5 to 2 times slower),
  weights asked for a step ahead: decoding the weights takes ~30 % of that kernel, and none of these shortens it. The image tower's MLP by blocks of rows
  (4 to 7 % slower).

## 75. Prompts on one card, two servers that share requests, Mistral 5 Nano's prompts (2026-12-30 and 31)

**Qwen4-35B-A3B on one card.** Time to the first token of a new prompt (ms), the release before and this one in turn, two servers each, seven
prompts a size; the two agree within 2 %:

| tokens | 64 | 140 | 370 | 1,120 | 1,950 | 2,580 | 4,050 | 8,170 | 19,750 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RX 7900 XTX, before | 121 | 162 | 201 | 237 | 296 | 369 | 508 | 983 | 2,468 |
| now | 85 | 114 | 150 | 201 | 274 | 336 | 484 | 965 | 2,395 |
| RX 7900 XT, before | 149 | 205 | 252 | 296 | 356 | 437 | 590 | 1,159 | 2,931 |
| now | 116 | 159 | 204 | 256 | 335 | 408 | 580 | 1,145 | 2,869 |

- **More experts in VRAM.** `MEMORY_RATIO` 0.80 -> 0.87: 7,523 -> 8,515 of the 10,496 experts on the XTX, 5,836 -> 6,678 on the XT. The first
  try, 0.90, looked better still with `--vision` and was a loss without it: 664 MiB left on the XT, its prompts cut into chunks of 1,024 tokens, half the
  speed. A ratio is to be checked both ways.
- **Every chunk through the expert cache** (`FREETOKEN_PREFILL_CACHED_MAX=8192`), where chunks above 2,400 tokens streamed whole layers.
- **What a layer decides, in one launch** (`FREETOKEN_PROMPT_PLAN`): the slots and copies 180 -> 13 µs, the sorted routes 141 -> 15 µs a layer.
- Writing between the prompts: 192 -> 202 tok/s on the XTX, 155 -> 161 on the XT, for the larger cache.
- **The bits.** Greedy answers changed (3 to 5 of 36 the same), where nothing but copies had. The experts' kernel (`FREETOKEN_NVFP4_PROMPT`) starts its sums at a
  column that follows the slot an expert holds, so any change of the cache moves the last bits: the release before gives 12 and 13 of 36 between
  ratios 0.80 and 0.87. With that start fixed in a test copy: 37 prompts of 37 and their 1,480 layer outputs the same to the bit, 36 answers of 36, on
  each card.

**Two servers of one card each** (`--peer`). Eight requests in flight, ~1,300 tokens read and 60 to 75 written, a client that sends to both in turn; two
passes each: with a picture 3.24 / 3.35 -> 4.11 / 4.08 requests a second (95th percentile 4.60 / 4.28 -> 2.81 / 2.69 s), text 3.77 / 3.68 -> 4.92 / 4.91 (3.78 / 3.79 ->
2.15 / 2.07 s). Before, the faster card waited while the other had a queue. One server stopped during a run: its share goes to the other, 60 answers of
60. 334 requests of 20 to 20,000 tokens at once on both, pictures' tower loaded: no error, 1,091 MiB (XTX) and 657 MiB (XT) free at the least.

**Mistral 5 Nano.** Its routed branch reads only a block's input, so a short prompt's missing experts can cross PCIe under the mixer, as a decode step's
do, and the next block's after them (`FREETOKEN_MISTRAL_PROMPT_EARLY`). Time to the first token of a new prompt (ms), eight
prompts a size, two servers each (one for the XT, now):

| tokens | 46 | 125 | 330 | 1,150 | 1,900 | 2,800 | 4,200 | 5,500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| two cards, before | 203 | 329 | 432 | 588 | 681 | 834 | 883 | |
| now | 180 | 280 | 356 | 457 or 517 | 530 or 606 | 670 or 725 | 896 | |
| RX 7900 XTX, before | 428 | 735 | 980 | 1,271 | 1,508 | 1,563 | 1,591 | 1,621 |
| now | 386 | 651 | 876 | 1,090 | 1,173 | 1,253 | 1,353 | 1,434 |
| RX 7900 XT, before | 452 | 785 | 1,065 | 1,391 | 1,655 | 1,693 | 1,722 | 1,758 |
| now | 409 | 717 | 989 | 1,226 | 1,309 | 1,386 | 1,488 | 1,620 |

Chunks of up to 3,584 tokens on two cards and 6,144 on one take that path, 2,048 before; past them, streaming whole layers is as fast.

- **A copy list overwritten too soon.** The first version was faster still on one card (-38 % at 1,900 tokens), and wrong: 2 greedy answers of 36 as before, some in loops. A
  layer's plan rewrote the list from which the copies of the layer before were still being read: 164 to 311 wrong rows a layer in a bench of 512 experts. Each of
  two plans now has its own list, in turn; the test fails without it. Speed alone would have passed.
- **The copy engine for those copies: no on two cards.** A batch there holds back the exchange between the cards until its end. The copy kernel reads
  host memory as fast (~26 GB/s). On one card the two are the same.
- **Two starts of 20 ran slower** from 1,000 to 3,000 tokens (+13 %, for the server's whole life), still 11 to 13 % under the time before. Nothing in their logs tells
  them apart, and nine starts in a row looked for it in vain. Not explained.
- **The text encoded whole at every turn.** The Qwen models take a conversation's earlier tokens from the prompt before (section 27's
  `FREETOKEN_TOKENIZE_PREFIX_CACHE`); that cache knew no turn marker of Mistral's template and was off for it, without a word in the log. It now cuts after `[/INST]`,
  `[/TOOL_RESULTS]` and `</s>`: a turn's encoding 270 -> 8 ms at 134k tokens, 600 -> 12 ms at 290k, 400 prompts cut at random places all with the tokens of the
  whole encoding. On two cards an agent turn of ~1k tokens no longer grows with the conversation: 0.49 s at 8k, 0.54 s at 253k (1.17 s without it), and a block of 43k tokens
  read there comes 7 % sooner (5,969 -> 6,409 tok/s).
- 36 greedy answers of 36 the same on one card and on two; 168 requests of 20 to 20,000 tokens, four at once: no error.
- **Longer chunks on one card.** A chunk there costs ~0.75 s whatever its length, the experts' way across PCIe, so longer is faster, and VRAM was the limit: ~143 KiB a
  token, where the guard planned 40. A chunk of 16,384 tokens ended the server on the XT. The experts' intermediate rows (640 of the 1,149 MiB of 8,192 tokens) now go 320 MiB at
  a time, then the GDP recurrence 4,096 tokens at a time: ~79 KiB a token, and the guard's figures are the model's own. First token, ms:

  | tokens | 4,400 | 11,900 to 12,200 | 26,500 | 124,600 |
  |---|---:|---:|---:|---:|
  | RX 7900 XTX, chunks of 8,192 | 1,309 | 3,077 | 6,313 | |
  | 16,384 | 1,314 | 2,127 | 4,690 | 23,014 |
  | 24,576 | 1,314 | 2,127 | 5,344 | 23,437 |
  | RX 7900 XT, chunks of 8,192 | 1,473 | 3,344 | 6,835 | |
  | 16,384 | 1,462 | 2,446 | 5,445 | 26,976 |

  Of 14 prompts of 9,000 to 105,000 tokens with a code hidden in each, both releases gave the 14 codes. The sentences around them differ (1 answer of 14 the same), as they do between
  chunks of 8,192 and 6,144 in the release before (0 of 14). 103 requests on the XT with `--vision`: no error, 603 MiB free. On two cards chunks stay at 12,288: 16,384
  read 124,600 tokens 4 % sooner, and make the other conversations wait a third longer.

**Tried, not kept.**

- Mistral 5 Nano's experts on the matrix cores, as Qwen4's: exact, and slower in three forms (one layer, 16,384 tokens, XTX: 43 to 45 ms against 32).
- The VRAM the shorter chunks leave on two cards given to the expert cache (`MEMORY_RATIO` 0.81 -> 0.85, 7,258 -> 7,809 slots): the same writing speed (127 tok/s, four at once 294 and 295), first tokens
  2 to 5 % sooner, 1 GiB less free on each card.
- Keeping the experts prompts ask for most, instead of the last used: 30 % fewer missing in prompts, twice as many while writing.
- Waking the cards when a request arrives. After 20 to 100 ms of rest both run at less than half their clock and take 25 ms to climb back, 9 to 11 ms lost a prompt.
  Small regular work does not keep the clock up (+20 to 27 W for nothing); a first launch at the request's arrival gained 0 to 2 %.
- Filling the idle cache with the experts asked for most, in simulation only: 3 to 11 % of a first token for a server used alone. It needs the decode kernels to count
  their routes.

## 76. A bench that taught the model to stop, and 1.2 GiB the plan did not see (2026-12-31)

**The depth sweep.** Taken again for the release, Qwen3.8-Flash-Next NVFP4 on two cards fell to 69-81 tok/s at three depths out of ten, and one answer was empty. The answers were
short: 43 of 60 under 150 tokens, 25 under 20, some cut in the middle of a word, more of them as the conversation grew; the release before did the same (33 and 20 of 60).
The answers of 150 tokens and more were written at 120 tok/s, 109 at the least. The sweep asks for 300 tokens at most and put each cut answer back into the
conversation, and the model did as it had seen. One conversation of 76,000 tokens, its next request asked eight times:

| history | cache | answers under 20 tokens |
|---|---|---:|
| answers cut at 300 tokens | warm | 8 of 8 |
| | cold | 8 of 8 |
| the same requests, whole answers | warm | 0 of 8 |
| | cold | 0 of 8 |

So neither the engine nor its caches. The sweep now asks its three requests from the same point and leaves their answers out: 109-121 tok/s at every depth. Every figure of
the release was taken again with it; the ones before carry the defect, by an amount that was not measured.

**The plan of the expert cache.** Qwen3.8-Flash-Next EXL3 on one card wrote ~8 % slower than published, with 1.2 GiB more VRAM left free. Since section 71 the
start uses plain allocator segments. VRAM given back then stays in the driver's count for a moment, under 50 ms, and the plan read that count right after the input table
(1,212 MiB) had moved to host memory. It now waits until two readings 0.2 s apart agree. Expert slots, and writing speed over the depths (the sweep's earlier form, the same
text for both):

| | slots, before | now | writing, before | now | VRAM free after it |
|---|---:|---:|---:|---:|---:|
| RX 7900 XTX | 4,985 | 5,684 | 55-67 tok/s | 62-72 | 2,553 MiB |
| RX 7900 XT | 3,389 | 4,073 | 48-55 tok/s | 51-57 | 1,877 MiB |
| both | 10,315 | 10,470 | 102-129 tok/s | 100-128 | 1,831 and 2,593 MiB |

Qwen4-35B-A3B's and Mistral 5 Nano's plans did not change.

## 77. A start in half the time (2027-01-01)

Where a start went, by stacks taken every 50 ms in every process of Qwen3.8-Flash-Next NVFP4 on two cards (110 s): imports and process groups 13 s, the dense
weights 7, their int8 conversion and compaction 10, the experts 43 and the MTP head's 8, the K/V in RAM 9 to 12, the rest captures and warm-ups. The drive was
idle a third of the time, and read every expert twice.

- **One read for both cards.** A reader thread in one rank gained nothing: it shared the interpreter with the packing and read 1.75 GB/s. In a process of its own,
  without PyTorch, it reads at the drive's 3.4 GB/s, in parts of 512 MiB: whole shards (up to 18.6 GB in Mistral 5 Nano) had cost 19 GiB more RAM at the peak.
- **The experts beside the dense weights.** A thread fills the banks from the moment the model's structure is known. It locks them in RAM and registers them only when
  the engine asks for the banks: the VRAM plan is read before that, and the driver refuses a registration while another thread captures a graph.
- **The dense weights before they are needed**, read during the imports. The first attempt gained nothing and made Mistral 5 Nano's dense part take 20 s: the expert
  reader, opening a shard, dropped the whole file from the page cache, what had just been read included. It now drops the bytes it reads itself.
- **2 MiB pages.** `hipHostMalloc` takes its memory 4 KiB at a time, on one thread: 6 GiB in 4.3 s; mapped as huge pages by four threads, locked and registered: 0.35 s,
  with the same GPU reads (28 GB/s) and writes. Near the end of the RAM the kernel makes such pages by moving others: without a limit, the same Flash-Next start took
  123 s. A first limit gave up too early: Qwen4-35B-A3B started right after Flash-Next had stopped took 51 s instead of 32. The limit is now what small pages cost.
- **Small ones.** One expert packed by one thread instead of PyTorch's 64: 565 -> 253 us. The int8 conversion on the GPU, with the CPU's bits (PyTorch divides a GPU tensor by a
  Python number through its reciprocal: the divisor has to be a tensor). The picture encoder's first pass while the experts are read. Mistral's tokenizer: 5 s of
  merges, kept on disk. Python's bytecode in the image, which had 14 files of 684.
- **A block that stayed.** The compaction keeps its copies in one block of free VRAM, which the allocator rounds up to 2 MiB. On Qwen4-35B-A3B and the XTX the rest was
  over 1 MiB, a weight of the model settled in it, and the whole 2.8 GiB stayed reserved, 430 MiB of it for good. The block now leaves no rest.
- **Kernels kept from one image to the next.** A volume an image meant 2 to 4 minutes of compilation after each build. tvm-ffi names a module after the path of its source, not its
  content: a digest of the sources went into the compiler's flags first. An image built again with other Python code then started without compiling anything.

Seconds until `/health` says `ok`, the files out of the page cache, kernels compiled, the launcher's own command:

| | before | now | RAM at the peak, before | now |
|---|---:|---:|---:|---:|
| Qwen3.8-Flash-Next NVFP4, 2 x 262k | 110-121 | 62-70 | 92.3 GiB | 88.9 |
| Mistral 5 Nano, 4 x 262k | 110-113 | 36-38 | 67.3 GiB | 65.9 |
| Qwen4-35B-A3B NVFP4, 4 x 262k | 62-68 | 31-38 | 52.0 GiB | 50.0 |
| Qwen3.8-Flash-Next EXL3 3.05 bpw, 4 x 262k | 127 | 79 | 82.7 GiB | 80.3 |
| the same on the RX 7900 XTX alone | 99 | 60 | 59.2 GiB | 51.8 |

The same greedy answers to five prompts on each (one start each way for EXL3). What is left of Flash-Next's start: 78 GiB to read, 22 s of this drive, and 11 s of imports and process groups.

The writing and reading speeds of Qwen3.8-Flash-Next did not change, from 8k to 259k tokens, nor its agent turns. Qwen4-35B-A3B's turns did: section 78.

## 78. A start from its first second, and two cards on one copy engine (2027-01-02)

**The slow turns of Qwen4-35B-A3B.** Since section 77 an agent's turn of ~900 tokens waited 0.43 to 0.49 s for its first token on most starts, instead of 0.14 to 0.22. Timed layer by
layer, the wait was in the small exchanges between the cards, whose two directions held each other up for 5 ms. The thread that fills the expert banks was new, and a new thread
sits on device 0: on the second rank it opened its queues on the first card. The driver then gave the first rank's two copy engines, asked for by name, the same physical one. The
thread now takes the card of the one that made it, and the exchange opens both engines' queues when it is set up. Either is enough: three starts of three with each alone, three of three with both.
Five turns on each of two servers then waited 0.13 to 0.18 s, against 0.43 to 0.46 on two servers of section 77 started between them. Qwen3.8-Flash-Next had it too: one of its two servers of section 77 took 0.78 to 0.95 s a turn instead of 0.61 to 0.77. The XTX gets 270 MiB back.

**A start from its first second.** What was left of section 77's starts began with ten seconds of imports and process groups, the drive idle after the dense weights.

- **The experts read from the first second** (`FREETOKEN_EARLY_READ`). What the ranks read does not change from one start to the next: it is written down, and the next start of the same command
  on the same files begins with it, up to a third of the free RAM ahead of the ranks and as long as the machine keeps a sixth of its RAM available. They take the read over if it is the one they
  want, and drop it if not.
- **The ranks too** (`FREETOKEN_EARLY_WORKERS`). Each spends 4 to 5 s importing PyTorch and the engine, and did it after the server's process had done the same. Without this one, reading early
  gained nothing on Mistral 5 Nano or Qwen4-35B-A3B.
- **Half the drive's speed, from the 18th second on** (1.85 GB/s of 3.3). Not heat: 62 C at the most, for a limit of 83. The reader gives back the buffers it no longer needs, and Python's
  `mmap.madvise` keeps the interpreter lock while the kernel works, 130 ms for 512 MiB: its eight reading threads stopped each time. Called through ctypes, in a thread, it stops nobody.
  Flash-Next's last expert is read at 31 s instead of 37.
- **The copies into the banks by four threads** (`FREETOKEN_PACK_THREADS`). Packing whole experts in several threads had been slower than in one, each of their dozen calls waiting for the interpreter lock. One
  thread now lists the copies and hands them over 16 MiB at a time. Flash-Next, three pairs: 45.1 / 42.4 / 41.1 s against 46.3 / 52.5 / 44.3, and 89 to 90 GiB of RAM at the peak against 95
  to 97. No difference on the two others.
- **The draft heads' experts.** Flash-Next's are quantized at each start, by the distance of each weight to the eight levels: counting the midpoints below it gives the same codes (all 512 experts, both
  cards) in 0.7 s instead of 2.3 to 3.3. Mistral 5 Nano's were copied to the card from a map of their file, which section 77 had stopped doing for the other weights: 1.5 to 6 s beside the
  threads that fill the banks, and the reason why its starts took anything from 28 to 34 s.
- **Qwen4-35B-A3B's n-gram table behind the experts.** Its 19 GiB were read once the server was up, and its first prompts read their rows from the disk meanwhile. The process that reads the experts
  goes on with the table: it is in RAM 2.4 s after the server is ready, instead of 14.5, and the server is ready at the same second. Read any earlier, beside the dense weights, it cost the start 1.8 s.
- **The first prompt** (`FREETOKEN_FIRST_USE`). Each start's first long prompt took 0.5 to 1 s more than the next ones. HIP loads an operation's code the first time it runs: 350 ms for `topk`, 250 for the first large product, 80 for a
  `maximum`, about fifteen of them. A thread now runs each once on a few values while the engine waits for its experts. First prompt of ~6,500 tokens: Mistral 5 Nano 1.9 to 2.1 s -> 1.3 (the next ones 0.95),
  Qwen4-35B-A3B 1.05 -> 0.9 (0.53), Flash-Next 3.1 -> 2.6 (2.25). Five starts of Qwen4-35B-A3B with it and four without, in turn: 25.7 and 25.5 s. What is left is in some thirty kernels of Triton's, 5 to 10 ms each.
- **The start after an update** (`FREETOKEN_BUILD_AHEAD`). A compiled kernel was filed under a digest of all the kernels' sources: a line changed in one compiled the twenty others again, each where it is first called, ten seconds one
  after the other. The digest is now of a kernel's own files, what they include and the shared headers. And each model keeps the list of the kernels it calls: the next start builds those that changed together. Qwen4-35B-A3B
  with every kernel to build: ready in 44.7 s instead of 149.2, first prompt in 1.8 s instead of 29.9.
- **Small ones.** The checkpoint's index (34 MB for Flash-Next) parsed once a process instead of at each use; the tokenizer loaded while the engine waits for its experts.

**A page cache full of other files**, after a download or a copy for instance. Section 77's measurements began with free RAM; with 110 GB of other models' files in the page cache, Flash-Next took 71 to
75 s with section 77's code, and 63 with all of the above. Three causes:

- The dense weights, read in the first seconds, were dropped again before the ranks came for them, and read a second time (9.5 s) beside the experts. The process that read them keeps them locked until
  every rank has them on its card, or until the machine is short of RAM.
- 2 MiB pages come at 1.4 GiB/s when the kernel has to clear a place for them, from 6 threads or from 32; 4 KiB pages at 6.5 GiB/s from 16. The large ones are now asked for only while the kernel has free
  blocks of that size (`/proc/buddyinfo`). Judged on the free RAM instead, which can be large and in pieces, the start was slower than without any check (55.7 s, against 50.2 and 53.4; 48.5 with the blocks).
- Small pages were walked through twice, to be handed out and then to be locked: 1.6 s for the 11 GiB of K/V a rank keeps in RAM. They are now locked as they come (`mlock2`), and that K/V is asked for
  by eight threads instead of four: 4.5 s instead of 7.

Seconds until `/health` says `ok`, measured as in section 77, the two versions in turn, the kernels compiled:

| | section 77 | now | RAM at the peak |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next NVFP4, 2 x 262k | 60.7 / 54.6 | 43.6 / 48.1 | 88-89 -> 89-92 GiB |
| Mistral 5 Nano, 4 x 262k | 40.5 / 36.3 | 31.3 / 29.2 | 66 -> 66 |
| Qwen4-35B-A3B NVFP4, 4 x 262k | 31.3 / 30.8 | 25.5 / 25.6 | 50 -> 52 |
| Qwen3.8-Flash-Next EXL3 3.05 bpw, 4 x 262k | 43.7 | 41.2 / 40.0 | 80 -> 80 |
| the same on the RX 7900 XTX alone | 35.1 | 30.8 / 31.1 | 55 -> 58 |
| *page cache full:* Qwen3.8-Flash-Next NVFP4 | 71.1 / 74.9 | 53.6 / 53.7 | 89 -> 91-93 |
| Mistral 5 Nano | 67.6 | 43.2 / 45.1 | 66 -> 66 |
| Qwen4-35B-A3B NVFP4 | 36.5 | 33.2 / 33.3 | 50 -> 51 |

The same greedy answers to five prompts on each. Flash-Next's start depends on the state of the RAM: 41 to 45 s when it is free in large blocks, 48 to 51 when other programs have left it in pieces; Mistral 5 Nano's took 30 to 35 s in the hours after this table. Two
starts took ten seconds more, not explained: Flash-Next 65 s, the drive giving nothing for 8 s in the middle, and Qwen4-35B-A3B 36 s, its dense weights ten seconds late. At its lowest the machine keeps 14 to 17 GiB available during Flash-Next's start, 17 to 19 before.

Once the servers are up, blocks of 6,000 to 17,000 tokens of this repository read 17 to 80 % faster on Qwen4-35B-A3B (5,900 tokens at 11.6k tok/s instead of 6.5k, 16,000 at 12.4k instead of 9.6k; one of
7,000 the same): the slow exchanges were in every chunk of a prompt. Its writing, and the two other models, unchanged. With four agents at once (20,000 to 44,000 tokens each, then turns of 300 to 6,000 new ones at temperature 0.6, two
passes each way), a turn under 1,000 tokens starts in 0.13 s instead of 0.43, and each agent gets 144 to 148 tok/s instead of 110 to 117: the others' prompts hold its writing back for less time.

**Tried, not kept.**

- More threads to take RAM that is free: 11 GiB a rank in 0.65 to 0.85 s with 4, 8 or 16.
- RAM taken back from a full page cache before the ranks need it, by a process that takes what the last start used and gives it back: 85 GiB in 7 to 14 s, and the same start to the second (58.1 and 57.7 s
  with, 57.7 and 59.0 without).
- Large blocks kept for the K/V when the RAM is in pieces, the banks going without: 49.9 and 50.8 s with, 49.4 and 50.0 without.
- The expert cache's contents kept from one start to the next. After five answers Flash-Next reads 14 to 29 % faster than after a start, but filling its empty cache costs the start as much; Mistral 5 Nano fills its own already, evenly,
  and would gain 40 ms on its first short prompts. Estimated from those figures, not built.
- What is left of Qwen4-35B-A3B's start is not the drive: its ranks are busy from one end to the other, with the imports, the dense weights and the graphs.

## 79. Mistral 5 Nano's prompts at the speed of the bus (2027-01-02)

On two cards, a new prompt of 1,000 to 3,500 tokens brings 6,400 to 7,300 of the 14,336 experts into VRAM: 12 to 13 GB on the XTX, whatever its length. Section 75 had them copied while the block's mixer runs. Timed block
by block, the experts were there when they were needed, but the mixer took twice as long as alone (203 ms instead of 96 at 950 tokens, the whole prompt 500): the copies were made by a kernel, which keeps waves and memory busy
beside it. The copy engines had been tried then and dropped, because a batch on them held back the exchange between the cards.

- **Why an engine was slow.** Asked for by name, an engine takes one call a copy, and each call costs it 8 us of cache flushes and signals: 15 GB/s with pieces of 256 KiB, where HIP's batch call gives 28. HIP's call
  takes both engines, and the exchange waits behind it, except when every piece is between 16 and 64 KiB: the runtime then sends them back to back on the first engine only.
- **What is done.** The runtime's batch call, directly, with the experts cut to that size and sent in groups of 8 MiB that pause while an exchange is under way: 25.6 GB/s at every size, on one engine, the exchanges on the
  other. The host reads the list of copies once the mixer is queued: the GPU has work meanwhile.
- **What limits it now.** 12 GB at 25.6 GB/s are 470 ms: up to ~1,900 tokens the prompt takes what the bus takes.

Time to the first token of a new prompt (ms, medians of 12, of 6 past 4,000 tokens; two starts of each version in turn, 4 x 262k):

| Tokens | 489 | 737 | 956 | 1,829 | 2,558 | 3,213 | 3,694 | 4,654 | 6,057 | 8,794 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| before | 383 | 466 | 485 | 578 | 682 | 781 | 880 | 911 | 964 | 1,140 |
| now | 383 | 442 | 452 | 501 | 547 | 596 | 643 | 687 | 841 | 1,133 |

An agent's turn of ~1,000 tokens: 0.50 -> 0.43 s. Writing is unchanged, and so are the greedy answers to 13 prompts of 757 to 8,587 tokens.

- A prompt under 640 tokens keeps the kernel: its copies start with the plan, before the host has read it (489 tokens: 383 ms, 397 with the engine).
- This path is now the faster one up to ~6,900 tokens (`FREETOKEN_PREFILL_CACHED_MAX`, 6,656 instead of 3,584). From 4,096 on, the exchanges run under the experts, as in longer chunks: 2 to 4 % there, nothing below, where the
  experts are what the prompt waits for.

**Tried, not kept.**

- The batch call for the longer chunks, which stream whole layers: 4,771 tokens 914 -> 1,029 ms, 8,817 1,170 -> 1,423. Their experts are long runs already, and their exchanges lose the bus.
- On one card: 23 GB a prompt, the bus is the limit from the first token on. Same times within 2 % with both engines, 3 % longer with one.
- Another threshold for the experts predicted for the next block (2, 6, 8, 11 or 16 votes instead of 4): 8 looked 4 % better on two starts. Three more starts of each in turn gave the same times: two starts of one version
  differ by up to 4 % from beginning to end, for a reason not found.

## 80. Still open

- Qwen3.8-Flash-Next EXL3 3.05 bpw, two cards, `--low-ram`: an answer made of `!!!!` alone (2026-12-30), the token a NaN gives. Three runs of
  the same 16 prompts failed within twenty minutes, all at the last one, 1,723 tokens read right after 58,000; with the release's
  code and with section 74's. The text's saved start stayed bad: asked again, `!!!!` again. A fourth run answered right, but one
  of its saved states held NaN from the 20th linear layer on, on both cards. Then nothing: ten more runs of the same prompts, three of them with the
  expert cache at other sizes, and 132 other prompts. After the clean runs checked, every expert in VRAM had the bytes of its copy in RAM. A second hunt (101 requests, VRAM taken and given back
  beside the server as a desktop does): none. In the one saved state kept, layer 24's experts are the first place a NaN can have come from; its kernels, 2,500 calls each on
  the XT under load, gave the same bits every time, but so did a kernel known to fail in service, so that bench clears nothing. The cause is not
  known. Not tried: `FREETOKEN_NO_SPILL=1` (EXL3's middle product keeps registers in scratch memory). Other modes and the 4.05 bpw
  checkpoint were not run.
- Section 74's settings on Qwen3.8-Flash-Next, same checkpoint and mode: from 8,000 tokens on, reads 12 to 20 % shorter (16k tokens 4,126 / 3,914 ->
  3,302 / 3,292 ms), nothing clear below. Not in its profiles until the line above is explained.
- A server that froze once in the middle of an answer (2026-12-28): Qwen3.8-Flash-Next NVFP4 on the RX 7900 XTX alone, `--no-mtp`,
  at 17k tokens. Its log stops, with no error; at that second the kernel's log has `sq_intr: error` of type 1 with `priv 1`, as for
  the kernels short of registers of section 65. Some kernels of the Qwen profiles spill too, but which one was running was
  not read before the server was stopped, so the cause is not established. The same command then ran its whole sweep.
- Qwen4-35B-A3B: two numerically different runs route 30-40 % of a layer's positions to another set of experts
  (section 56: a flat router, bf16 logits tied between the eighth and the ninth expert), which is where the floor of
  its precision comparisons comes from. Whether choosing the experts on fp32 logits, or any other way of routing more
  alike from run to run, changes what an agent does was not measured (it needs an agentic benchmark); it does not
  shorten the long thoughts (section 56).

- In NVFP4 the model needs ~63 GiB of RAM for its experts alone (the engine keeps every expert in RAM). The EXL3 3.05
  bpw checkpoint needs 42.6 GiB and serves under a 56 GiB container limit with `serve.sh --low-ram` (section 50), but
  a real 64 GB machine is untested, and so is one card ([limits.md](limits.md#can-it-run-with-64-gb-of-ram)).
- Not run on the agentic benchmark since its last run: Triton 3.8, not bit-exact with that run's 3.7.1 (section 18);
  upstream's NVFP4 decode kernel (section 23, 5 of 15 greedy answers changed); the fp64 rebuild of EXL3's dense
  weights (section 20); `--hybrid` (section 24), whose answers also move with the expert cache's contents (section 27);
  the two profiles with the K/V in RAM, `xtx-xt-1m` and `xtx-xt-4x262k` (section 22); and the drafts drawn under each
  request's sampling, with three and four requests verifying on `xtx-xt-4x262k` (section 36).
- ROCm 10 / PyTorch 2.13 and ROCm 10.1 / PyTorch 2.14 (rechecked 2026-10-10), the image's bases since 2026-10-02:
  `F.linear` changes its sums with the row count for some shapes ((3072, 256), (6656, 2560)): serving does not use it
  for them (int8 or table GEMVs), but `test_qsa_spec_rows`' toy projections did, which made it fail on 3-4 rows;
  computed a row at a time they pass (the test now does so).
- A rare GPU page fault (cause and fix in section 64, with what the fix leaves out; the record before that). `[gfxhub] page fault`, permission fault, `sq_intr` errors: those while serving came with a
  card within tens of MiB of full (section 21; the torch allocator is now capped 512 MiB short of that). One at start on
  2026-10-07, ~3 s after the CUDA graphs were captured, with 3.9 GiB free on the XTX (EXL3 3.05 bpw; 1 start in ~32 that
  night, the 16 starts of a series after it were clean); one more at the first request of a start on 2026-10-19 (on the
  XT, 1 of the night's 41 EXL3 starts, section 34), one on 2026-10-20 (NVFP4, the XTX, the first prefill, 1 in ~70
  starts, section 36) and one on 2026-10-22 (EXL3, the XTX, the first request, 1 in ~20 starts, section 38): cause not
  found; two hypotheses ruled out in section 38. Not seen in ~80 starts on 2026-10-25 and 26 (section 39's build, both
  checkpoints), 31 of them in a row with the launcher's pools (19 EXL3, 12 NVFP4), a 7.5k-token first request and ROCm's
  debug agent asked for to name the faulting kernel (`HSA_TOOLS_LIB=librocm-debug-agent.so.2`, in the image; it costs
  ~0.2 µs a kernel, so only for such a hunt; on the current image the variable alone does not load it, see the end of
  this item). One more on 2026-10-27 (EXL3, the XTX, the end of a start, 1 in ~70, section
  41), then 45 clean starts in a row, 60 more on 2026-10-28 (EXL3 and NVFP4 in turn, a ~3k-token first request), and
  none in the other starts of both nights. One on 2026-10-29 while serving, not at a start (EXL3 3.05 bpw, `xtx-xt`, the
  XT, a write: a 1k-token agent turn on 207k cached tokens in the depth sweep's first pass, after 16k-token chunks); the
  next server passed the same point twice, its XT at most 18.2 GiB of 20, and none in the other 19 servers of that day's
  benchmarks. One on 2026-11-06 at the first request of a start (NVFP4, the XT, a write, section 48's first build with
  the hyper-connection's projections in one launch); the next start under the debug agent, the 15 after it and a
  20-minute soak were clean. One the same day at a load, a first (section 49: the copy engine, while the int8 conversion
  read the dense weights back); the 30 starts after it were clean, and the 19 servers of the release measure after them
  (section 49). One on 2026-11-11 at the second request of a start (NVFP4, the XT, a write), on the first server started
  without RCCL (section 50): the fault does not need RCCL; the 19 starts of that mode after it were clean. The host
  all-reduce's shared region is mapped without any page touched by the host, so GPU kernels write each page first, at a
  start's first requests; GPU kernels writing 2.9 M never-touched pages of freshly registered host memory, alone on the
  idle XT, did not fault (nor with the pages written by the host first). The debug agent on the current image: with
  `HSA_TOOLS_LIB` alone no server process maps it (`import torch` starts the HSA runtime without its tools); it loads
  when `hsa_init()` is called before that import (a `.pth` line in the container doing so through `ctypes`), and then
  every process of the server maps it. With it, 150 starts in a row of `xtx-xt-4x262k` with six conversations (NVFP4;
  each a cold 28k-token read, then six requests decoding) were clean. In the next series, one fault while a server was
  shutting down, after its last request: both cards in the same second, a read by the CPC in the kernel's own address
  space (`vmid:0 pasid:0`, permission fault 0x3, pages `0x7fff008b6000` and `0x7fff008b7000`), no reset, the next start
  normal; one stop in about 185 that night. Not a process's address space, so the debug agent names nothing; it
  suggests the driver's side of a queue's removal (kernel 7.0) rather than a kernel of the engine. Not reproduced on
  purpose.
- A one-card `--no-mtp` server decoding ~30 % below its speed for its first minutes, then at it: 2 of the 7 such
  servers of the last two release measures (sections 43 and 49), the next start each time normal from its first
  answer; not explained.
- Expert misses (section 20): the decode GEMVs now read them from host memory while computing the cached experts
  (section 38), a program's rows copied whole first (section 45), so their PCIe time shows where it exceeds that work (a
  layer's GEMVs at one request, EXL3: 40.5 µs against 32.5 when the copy came first, the copy 34.6 -> 4.2 µs). Fewer of
  them is the lever left: a larger cache, not a cache policy (an online one gains ~8 % of the misses at best on a
  recorded trace), or the transfer moved off the MoE GEMVs: with the launcher's pool NVFP4 still misses 1.0-4.6 experts
  a layer and step (~1.5 MB each on the XTX), and during a layer's attention or GatedDeltaNet part PCIe is free (a
  copier alone reaches 24-28 GB/s there, section 47). Section 29's prefetch of predicted experts (42 % fewer misses) ran
  on a side stream inside the graphs and lost; section 45's copied from the gate | up GEMV and lost 14 %; a copier
  beside the GatedDeltaNet projections slows them 16-53 % (section 47, not built into the model). On one card `--hybrid`
  computes part of them on the CPU (section 24). More VRAM for the cache: a desktop-aware plan for the card that drives
  the display (the ~145-179 Triton kernels a card loads are all in use, section 31). What the VRAM holds beside the
  experts is listed in section 50, where the states a verify step keeps came down by half, and section 51 moved the
  GatedDeltaNet states no request is running on to RAM (two cards; the one-card profiles keep them in VRAM, not
  measured: 5 of their 7 slots, ~0.5 GiB); left there: the drafts' copy of the LM head's Latin-script rows (192 MiB;
  it splits them 55 / 45 between the cards, where two thirds sit in the XTX's shard: section 51), and a higher
  `--memory-ratio` for `xtx-xt` and `xtx-xt-1m` (their ratio not measured above 0.80).
- A decode step at long context (NVFP4, one request, after a 255k read, section 47's trace): the context's kernels ~2.1
  ms of 27.75 (the same answer on a 1k document: 25.45 ms): the sparse attention 0.58-0.66 ms and its rows' copy 0.39,
  the rows' lookups (index, page, slot, tag) one after the other before the K/V loads (looked up a tile ahead, slower:
  section 48); the indexer's top-k 0.50-0.53 ms at 16 warps, 0.37-0.39 at 32 (section 48; its merge over one program a
  row) and its scoring 0.47-0.57 ms before its decode rows were scored together (~-21-25 % a call). With ~52k slots a call reads ~9 % of its tokens across PCIe at 170k (343 of
  3,866 on the recorded selections); the attention's lookups are likely most of the call now (an inference from the
  copy's and the attention's times, not broken down).
- On two cards `serve.sh` lowers `--memory-ratio` to 0.77 / 0.76 for EXL3 (3.05 bpw at 0.77 measured in section 21; 4.05
  bpw at 0.76 not measured again).
- Short agent turns (section 27): about half of a 130-row turn at 25k is the routed experts the cache lacks crossing
  PCIe (4-6 GB a card; estimated from the bank sizes at 26 GB/s, not timed apart), the rest compute and the host. An
  NVFP4 agent turn of 500-750 tokens at 45k copies 8,400-10,000 predicted and ~1,600 missed experts on rank 0 (counted
  in the plans: 14.5-17 GiB at 1.46 MiB each, ~24-28 GB/s over the turn's 0.65-0.70 s): PCIe is saturated throughout.
  The levers left are a larger expert cache or fewer bytes per expert; a cache policy gains ~8 % of the misses at best
  (above). The host's part (section 33): the per-layer sync of the predicted experts' copy plan is gone, Triton launches
  cost ~10 us instead of ~50 and the PLE rows are read by one rank on a thread over four io_uring rings (section 34:
  ~20-26 ms for a 600-token turn's rows, which likely ends within the first two layers; not measured in serving);
  `F.linear` (hipBLASLt) takes ~44 us of host time a call (~500 a turn).
- A decode step's PLE rows (section 38): read while the GPU drafts, the step's fill takes 0.17 ms, most of it waiting
  for the last draft's rows (16 a request, one disk round of ~0.1 ms). Alone on the host the store reads 16 rows in
  ~210 µs and 64 in ~470 (4 KiB direct reads, io_uring). Not tried: polled NVMe queues, the IOMMU in passthrough (it
  translates, lazy invalidation) -- machine settings.
- What a verify row costs (section 42): from 2 to 4 rows a step took 5.6 ms more, the int8 dense GEMVs 4.4 of it and
  the EXL3 expert GEMVs 2.6, the missing experts' copies 0.3. Four of the int8 tiles now run in HIP with Triton's sums
  (section 44), the router with the shared expert's gate | up too (section 47); left in Triton at four rows: the LM
  head's verify pass (~0.40 ms a step: ~880 GB/s on the XTX, its bandwidth, section 48) and the shared expert's down projection with the
  router's top-k (0.4 ms; in HIP twice as slow cold, section 47). The routed experts' NVFP4 marlin GEMVs are now the
  largest part of an NVFP4 step (9.0-10.1 ms of 25.5-27.8 on the XTX for an answer about code, most of it misses):
  their products are exact as well (an e2m1 code times a bf16 activation), then each word's sum of eight is scaled by
  its e4m3 block scale into the row's partial (its compiled form not read yet); not tried. Each phase between two all-reduces ends on its slower card (section 48): the XTX in the MoE phases (its
  larger share of each expert crossing the same PCIe link on a miss), the XT in the others; a kernel gain counts where
  it speeds the card that arrives last.
- The EXL3 decode GEMV (3.2-3.7 ms of a one-request step, section 44's trace) accumulates with `v_fma_mix_f32` (one
  rounding of the fp16 weight times the fp32 activation plus the sum), so a kernel adding in the same order with fused
  multiply-adds gets its bits. Compiled for the XT's gate | up tiles it runs 1,835 instructions a thread, among them 193
  moves, 110 64-bit address additions and 111 integer multiplies. Its order, from its fp32 partial sums on both cards
  and the four tuned configurations: accumulator slot kt adds the products of every KT-th tile in K order, then a
  column's values reduce as (i0 + i1) + (i2 + i3), then (tq0 + tq2) + (tq1 + tq3), then the slots as (kt0 + kt2) + (kt1
  + kt3) (or kt0 + kt1). A HIP prototype with those sums (the four configurations, shared routes) gave the same bits on
  both cards but no clear speed: one specialized version ran 54 against 84 µs, the general one slower than the Triton
  kernel, in a microbenchmark whose Triton times moved from 53 to 76 µs between runs; in serving (EXL3, the missing
  experts' host reads off in both arms, which it lacks) every answer the same but 142.2 -> 112.7 tok/s (-21 %). Not in
  the tree; the Triton kernel's tiling is what a faster one would have to beat.
- About 3.5 µs separate any two dependent kernels of a decode step (~1,200-1,350 a step, a fifth of it): the dispatch's
  floor (section 44); fewer launches is what is left there, and two dependent kernels in one launch, waiting on a
  counter across the grid, saved ~1.1 µs at best (section 45). Work folded into a GEMV's kernel costs about what its
  launch did (the combine in the HC down projection, the conv in the GDN input projection, section 48): a small kernel
  and its gap cost ~4.3 µs in a graph.
- The host all-reduce's floor: ~6 µs a call for one row in a CUDA graph (the write, the flag's round trip, the data's
  round trip). The data and the call number in one word did not lower it (section 38).
- RCCL's 274 MiB of VRAM a card (section 50; ~230 expert slots): `FREETOKEN_NO_RCCL` gives them back with the same
  answers and no slower agent turn, measured on `xtx-xt-4x262k` with NVFP4 only. It stays off: one page fault at the
  second request of the first server started with it (one in 60 starts, section 51), not told apart from the rare
  fault below, and with the GatedDeltaNet states in RAM it adds +1 % at most (section 51); EXL3, a cold 255k read
  and the other profiles are not measured with it, and the `--memory-ratio` that turns its VRAM into slots is not
  settled (0.8235 held the 255k read and three conversations at the VRAM of before, but a three-session soak reached the
  allocator's cap).
- Decode at three requests (NVFP4, three contexts on `xtx-xt-4x262k`, section 50; not traced again with section 51's
  10,052 slots): about a third of a 38.5 ms step is
  missing experts crossing PCIe (7.2 a layer and step with 9,077 slots; the two expert GEMVs take 20 ms on the XTX where
  6 would do with every expert cached), so the cache's size sets the speed, about one percent for one percent of the
  slots; the admission's hit bonus changes nothing, and `--hybrid` gained nothing on this profile (section 24's page).
- Decode at four requests (EXL3 3.05 bpw, `xtx-xt-4x262k`, a kernel trace of section 38's build): per step on the
  XTX the EXL3 GEMVs take 9.9 ms with the missing experts read inside them (8.6 + 5.0 ms of copies before), the int8
  dense GEMVs ~11 ms (eight rows; their sums run per row, section 42), the sparse attention 2.5;
  the two cards now wait about as long in the all-reduces (2.5 and 2.3 ms). Prefetching the misses on a side stream
  inside the replayed graphs made the step longer (section 29): a copy kernel beside the compute holds CUs for the
  whole PCIe transfer, and the copy engine would need host-known addresses (section 32).
  At four requests with `FREETOKEN_SPEC_BS_MAX=2` (no verify step then) the host spends 23.7-25.0 ms of a 26.3-27.7 ms
  forward inside it (`FREETOKEN_SPEC_TIMING`, one run), then 1.4-1.5 ms launching the MTP head's KV pass (0.33 ms of GPU
  time). What holds it there (py-spy on rank 0, NVFP4, one run): 72 % of the scheduler thread's samples wait on the
  step's sampled tokens before the PLE fill, so the host is ahead of the GPU, not its limit.
- NVFP4 decoding two requests: greedy as fast with section 39's changes as without them (72.3-72.4 tok/s), sampled ~2 %
  slower after the chained-draft fix, the drafts kept less often (section 39); the chained guesses reading the K/V of
  the head's pass over the verify rows instead did not help EXL3 (section 39). Not understood.
- A decode step at one request (EXL3 3.05 bpw, T 0.6, section 39) launches 1,348 kernels (1,558 before it), ~3.5 µs
  apart under the tracer (4.9 ms of a 22.8 ms traced step). Left of the small torch ops and copies: 7 of the 10 kernels
  between a step's token writes and its first layer (among them the PLE rows' copy, the tokens read back for the PLE
  store, the embedding lookup), 23 in the layers (most in the PLE layer: its gate in bf16 torch ops, whose sum order a
  fused kernel would have to reproduce), 17 around the verify step and 17 in the drafts (most keeping `torch.topk`'s
  order, the draws' random numbers, the drafts' copies to the host). Inside a layer every launch left reads what the one
  before wrote: a MoE layer's ten (two of them two kernels' programs each), a GatedDeltaNet layer's eight; one launch
  for such a chain would need a wait across the grid, and its parts run at different warps, which set their sums.
  Sampling with a `top_k` above 64 keeps the torch ops (ATen's sum order then changes with the row count).
- A cross-stream wait on the GPU leaves the decode graph replayed after it slow until the host synchronizes the other
  stream (section 33: the fix-up copy on a stream of its own, one request -5 %; joined on the GPU after each prefill,
  four requests a third slower); what in the HIP runtime keeps that state was not found. The shipped copies on the
  prefill copy stream do not show it.
- Cold reads on two cards: the all-reduces are staged through host memory (no peer access between the cards, each
  exposing a 256 MiB BAR: section 43); from 20 MiB the copy engines move them (section 43), below that RCCL, whose
  kernels hold CUs meanwhile. The MoE's and the GatedDeltaNet output's run block by block behind the next block's work
  (section 33); the attention layers' output (12 of 48) and the last, partial chunk of a read still all-reduce in one
  piece (the attention's by blocks gained 0.1-0.3 %, section 34). With the copy engines the routed experts and the
  sparse attention took ~0.08 and ~0.07 s longer a 16k-token chunk while the waits fell by ~0.3 s (section 43): not
  understood. Where a 16k-token chunk's GPU time goes (NVFP4, rank 0, timed by parts): the MoE 45 %, the GatedDeltaNet
  layers 17 %, the sparse attention kernel 14 % (before section 43's lookahead), the hyper-connection mix 11 %, `o_proj`
  with its gate and all-reduce 6 %, the indexer's selection 2 % (both cards and EXL3 in section 42: the expert copies
  stay under the compute).
- Cold reads: in a kernel trace of 16k-token chunks on the 7900 XTX (5.2-5.9 s of kernels each), the all-reduce took
  ~1 s (most of it likely waiting for the slower XT, which was not traced), the EXL3 expert GEMMs ~1.35 s, the sparse
  attention ~0.66 s (each tile's K/V gathers waited for two dependent loads before them: section 43 looks the next
  tile's rows up ahead, 30-41 % faster) and the indexer 0.15-0.55 s, growing with the context.
- `tests/moe/test_cpu_moe.py` run alone sometimes fails one of its graph tests (`hipErrorStreamCaptureInvalidated` at the
  capture of the CPU executor's probe): 13 runs of 13 on section 50's image, 2 of 15 on the ROCm 10.1 image after it, 7 of 22 on
  the ROCm 10.2 one. Something cancels the capture before its first copy; capturing in `thread_local` mode, which other
  threads cannot cancel, changes nothing (4 of 10). Seen only on an executor built after others in one process, where a
  server builds one.
- More than two GPUs, other RDNA3 cards, RDNA4 and NVIDIA are untested.
- Image input (`serve.sh --vision`) is measured on `xtx-xt`, `xtx` and `xt` only. The derived profiles (`xtx-xtx`,
  `xt-xt`, `gre`) are untested with it, as they are without it.
