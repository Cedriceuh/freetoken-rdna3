# How it works

What this build changes in FreeToken, and why, for Qwen3.8-Flash-Next on RDNA3; what is Mistral 5 Nano's own is on
[its page](mistral5-nano.md#the-model-in-this-build). Upstream's own design (expert
offload, radix cache, FTW weights, APIs) is described in [FREETOKEN_UPSTREAM_README.md](../FREETOKEN_UPSTREAM_README.md).

## The whole picture

What runs where, from the files on your disk to a token of the answer. The numbers are the order things happen in.

![Your client talks to ft serve in the container; serve.sh starts the container from your git clone; the checkpoint on disk is loaded into system RAM, whose experts are copied to the VRAM of the cards as tokens need them; the compiled GPU kernels are kept in a Docker volume.](assets/whole-picture.png)

1. **`docker build` makes the image**, once per update: ROCm, PyTorch, Triton and the engine at the commit of your
   clone. Nothing of ROCm is installed on the PC itself: it only needs the kernel's `amdgpu` driver and Docker.
2. **`rdna3/serve.sh --model DIR` starts the container.** It reads the settings for your cards in your clone
   ([profiles.md](profiles.md)) and turns them into one `docker run`: which cards (`/dev/kfd`, `/dev/dri`), which checkpoint, the context, the port.
3. **The model is loaded.** The checkpoint directory is mounted read-only, never copied into the image. Every expert
   goes into system RAM and is locked there; the dense weights go to the cards. The n-gram tables stay on the disk
   and are read row by row.
4. **Your client talks to `ft serve`** on `http://127.0.0.1:1919`, through the OpenAI or the Anthropic API.
5. **Each token** runs on the cards. An expert the token needs that is not in VRAM yet is copied there from RAM, and
   the VRAM left free keeps the experts used most ([where everything lives](#where-everything-lives)).

The GPU kernels are compiled at the first start and kept in a Docker volume named after the image, so the next
starts are shorter; a new image compiles them once more.

| You changed | What to do |
|---|---|
| a file of `rdna3/profiles/`, or `rdna3/serve.sh` | start the server again |
| the engine's code (`git pull`) | build the image again, then start the server ([updating](getting-started.md#updating)) |
| the checkpoint | start the server again with `--model` on the new directory |

## The problem

Qwen3.8-Flash-Next: 48 layers (12 attention "QSA" layers + 36 GatedDeltaNet (GDN) linear-attention layers), 512
experts per layer (24,576 in all), ~6B parameters active per token, per-layer n-gram embeddings (PLE),
hyper-connections, 262k context. In NVFP4 the experts alone are 68 GB and the n-gram tables 51 GB, against 44 GB of
VRAM on an XTX + XT. The two cards cannot read each other's memory (no GPU peer-to-peer on the reference machine, as
usual on consumer boards): every exchange between them goes through system RAM.

## Where everything lives

| Where | What |
|---|---|
| GPU VRAM | dense weights (int8) except the input embedding, the KV cache of the attention layers, the GDN recurrent states of the running requests, and an **expert cache** filling everything else (on `xtx-xt`: 8.1k of the 24,576 experts, on each card) |
| System RAM | **every expert** (~63 GiB, pinned; each rank holds its own share of every expert), the input embedding (1.2 GiB, a row per token read across PCIe), the PLE rows prefills read (a RAM cache, 0.12-0.17 GiB), conversations moved off the GPUs (the RAM tier), the GDN states saved for the conversations in the prefix cache (2.2 GiB on two cards, 0.8 on one), the ranks' exchange buffer |
| Disk | the n-gram embedding tables, read row by row on demand (direct I/O, no page cache; a large fill over four io_uring rings) |

## One decode step

For each token, on both cards at once (tensor parallel): the dense projections (int8 GEMVs), then in each MoE layer
the router picks the experts, the ones in the GPU cache are used in place and the missing ones are copied from RAM over
PCIe (a least-recently-used cache), then an all-reduce joins the two halves of the layer, then sampling. Profiling
the untuned build: the GPUs were busy 99 % of the step; 53-56 % of it went to bf16 dense GEMMs running at ~20 % of VRAM
bandwidth, 14 % to PCIe expert copies, 7-14 % to all-reduces (the XTX waiting for the XT). The work below attacks those
three shares.

## Dense layers: int8 weights (+28 % decode)

The checkpoint keeps every non-expert tensor in bf16. At load, each dense linear layer is converted to int8 weights
with one scale per output channel and rank (routers stay bf16), and decode uses Triton GEMVs written for RDNA3 (2D
accumulator, one reduction, fused scale). Half the bytes per token, and ~2.4 GiB per card freed for the expert cache.
This is lossy (8-bit weights): no measurable loss on the scored benchmark, and it was in the builds validated on the
agentic one. The allocator is compacted after the conversion, or the freed memory stays fragmented and is lost.
Several concurrent requests run the same per-row kernel once per row, so a request's decode gets the same bits alone
or batched. Four of these GEMVs at 1-8 rows (the GDN projections, attention qkv and output, the hyper-connections' down
and up projections) run as HIP kernels that add in the Triton kernels' order: an int8 weight times a bf16 activation is
exact in fp32, so the same order gives the same bits, with fewer instructions a row (`FREETOKEN_INT8_EXACT_GEMV`,
+5-6 % decode at one request); their lanes' sums move by DPP, as Triton's reductions do. At two to four requests
(6-8 rows) a hyper-connection's down and up projections share one launch, the up projection's blocks waiting on a
count of the down projection's columns (`FREETOKEN_HC_DOWN_MIX`, the same bits). A MoE layer's router GEMV
(bf16) with its shared expert's gate | up runs the same way at 1-8 rows, up to four requests' verify rows
(`FREETOKEN_ROUTER_SHARED_HIP`).

## Two unequal cards: uneven tensor parallelism (+4 %)

Upstream serves Qwen3.8-Flash-Next on one GPU only (its loader and NVFP4 expert kernels refuse TP>1) and refuses TP
ranks whose free memory differs by more than 2 GiB. This build's tensor-parallel port splits evenly by default. With
`FREETOKEN_TP_ALLOW_IMBALANCE` the memory plan uses the smaller card, and with `FREETOKEN_TP_SPLIT=0.55` the experts'
intermediate dimension (routed and shared) is split 55 / 45 (60 / 40 with an EXL3 checkpoint, whose slices must be
whole 128-wide blocks) and the GDN heads 9 / 7 (key) and 27 / 21 (value): the XTX has 20 % more VRAM and
~14 % more compute, so both finish together, and the XT's smaller share of each expert lets both cards cache more
experts (the ranks all use the smallest card's plan). Attention stays even (2 KV heads cannot be split unevenly). The
input embedding stays even; the LM head's rows follow the same shares with `FREETOKEN_LMHEAD_SPLIT` (on in the two-card
profiles: each logit is one rank's dot product, so its bits do not depend on the split); the hyper-connection
mixers, the PLE projections, the attention indexer, the norms and the routers are replicated; with
`--ple-backend disk` (every profile) each rank reads every PLE head from disk, hashed on the host.

## Talking between the cards: host-memory all-reduce (+2.5-4.8 %)

Without peer-to-peer, RCCL stages each small decode all-reduce (5 KB) through host memory with its proxy threads:
~12 µs inside a CUDA graph, ~97 times per token. Here both ranks map one shared host-memory region and a one-block
kernel copies, signals, waits and adds (fp32, rounded to bf16 exactly as RCCL does): 6 µs, same bits. The same region
and sequence counter carry the small all-gathers too (the LM head's candidates, three a decode step), and a decode
step's hyper-connection combine and RMSNorm after each block run in the launch of the block's closing all-reduce: one
block all-reduces, then one block per row and stream redoes that Triton program in HIP with its order of additions (the
same bits; one launch fewer a block). Separately, the two MoE all-reduces of a layer (routed and shared experts) are
merged into one (+2.7 % decode): that change reorders sums and was validated on the agentic benchmark.

A prefill's large all-reduces (20 MiB and up: a block of a long chunk) go through shared host memory too, moved by the
copy engines: each rank copies its message there in 8 MiB pieces and flags each one, the other copies it back and adds
it to its own, both PCIe directions at once. ~1.5x faster than RCCL's (40 MiB in 2.7 ms instead of 3.9) and no CU held
while the bytes cross PCIe; the same additions, so the same bits. There is no peer-to-peer between the cards here, and
each exposes only 256 MiB of its VRAM to the PCIe bus (Resizable BAR off), where ROCm's peer access needs the whole
VRAM exposed; whether enabling it would give peer access on this machine is untested.

## The expert cache

Upstream's LRU cache over the GPU memory left after weights and KV (`--moe-cache-auto`). Policies were compared on
real traces: LFU = LRU, and even the offline optimum (Belady) only halves the misses; capacity is the main lever,
which is why every freed megabyte goes to the cache. Expert GEMM tiles were re-swept for this model on these
cards, changing only tiles that keep the summation order (bit-exact). In decode the expert GEMVs read a missing
expert from its pinned host bank themselves while the cached ones compute (`FREETOKEN_MOE_MISS_READS`), each program
copying its rows into the slot in contiguous spans first (`FREETOKEN_NVFP4_MISS_BULK`:
NVFP4 decode +4 % with the launcher's pool). The admission picks all its victims in one pass, the oldest slot of each
of 128 stripes of the pool (`FREETOKEN_MOE_ENSURE_STRIPES`), and stamps the experts a step finds in place ten steps
ahead, so that an expert used again outlives one used once (`FREETOKEN_MOE_HIT_BONUS`): 6-8 % fewer misses at four
requests in replays of recorded steps, NVFP4 +4 % a request there.

## Prefill

A prefill chunk runs every token through every layer, so a long chunk streams all 512 experts of every layer over PCIe
(~700 MB per layer per card). What this build does about it ([benchmarks.md](benchmarks.md) has the current speeds):

- **Big chunks.** 16k-token chunks on two cards, 8k on one (its working memory is smaller): each chunk streams the
  experts once, so in the A/B test an 8.4k prompt read in 4.3 s instead of 5.5 s with 4k chunks, and 54-101k-token
  reads at depth 2-6 % faster. To fit, the MoE and the PLE layer run 4096 tokens at a time inside the chunk (the NVFP4
  MoE 8192 in `xtx-xt` and `xtx-xt-4x262k`). The NVFP4 MoE blocks are bit-identical (an EXL3 block of 25 tokens or
  fewer rounds differently: [options.md](options.md#experts-moe)); the PLE blocks can round differently, checked to
  tolerance and validated on the agentic benchmark for one request.
- **Experts already on the GPU** are gathered there instead of crossing PCIe again (`--moe-prefill-hit-d2d`, with
  `hipMemcpyBatchAsync` on ROCm, or one copy per entry on older HIP): a third of the experts stay off PCIe per chunk.
- **The all-reduces overlap the compute** on two cards: each block of a chunk's routed experts and of its
  GatedDeltaNet output starts its all-reduce while the next block computes (the same bits).
- **The per-layer-embedding rows come from disk** without stopping the GPUs: rank 0 alone reads them, on a thread,
  over four io_uring rings, and broadcasts them; while a chunk computes, the next chunk's rows are read (they took
  ~1.1 s per 16k-token chunk with the GPUs idle). The rows read before stay in a RAM cache, since an agent session's
  n-grams recur across its turns.
- **Kernels shaped for RDNA3**, all with the same bits: the QSA indexer scores 16 query rows a program, a long expert
  block runs its full tiles in one launch and its remaining rows in smaller tiles in a second, kernels that spilled
  registers run more warps, and the sparse attention looks each next tile's selected rows up (indices, then pages)
  while the current tile computes, 30-41 % faster.
- **The input embedding lives in RAM**, a row per token read across PCIe, and its VRAM goes to the expert cache.

The PLE reads on a thread, the all-reduce overlap and the indexer's 16 rows together made fully cold reads ~25 %
shorter ([journey.md](journey.md#33-short-turns-the-host-waiting-at-every-layer-2026-10-18-and-19)).

### Short chunks: agent turns

A short chunk (up to 1280 tokens on Qwen3.8-Flash-Next, 2400 with NVFP4 experts, typically an agent's tool result)
routes to only part of the experts, so it does not stream whole layers:

- **It reads its routed experts through the expert cache**, and only the missing ones cross PCIe. The next layer's
  experts are predicted by that layer's router applied to this layer's input, and copied while this one computes;
  with NVFP4, whose short turns keep PCIe saturated, only the experts at least two tokens predict are copied ahead.
  The same bits: the GEMM tiles follow the expert ids.
- **With the K/V in host RAM** it copies to VRAM only the K/V rows its tokens select.
- **The tokenizer reuses the previous prompt's tokens** instead of encoding the whole conversation again.
- **The host keeps the GPU busy**: the predicted experts' copy plan is read once the layer's GEMMs are queued (not in a
  sync at every layer), Triton kernels launch through a shorter host path, the int8 weights are dequantized in one
  pass, and the expert tiles are sized for a few rows an expert.

On `xtx-xt-4x262k`, a ~520-token agent turn at 45k of context takes ~0.49 s to its first token with EXL3 3.05 bpw and
0.71-0.73 s with NVFP4 (three 262k contexts).
How each step was measured: [journey.md](journey.md#27-agent-turns-short-prefills-through-the-expert-cache-2026-10-14),
[section 31](journey.md#31-short-agent-turns-2026-10-17-and-18) and
[section 33](journey.md#33-short-turns-the-host-waiting-at-every-layer-2026-10-18-and-19).

## Sampling on ROCm

Upstream's exact top-k / top-p kernels coordinate several blocks per row with a spin barrier that needs every block
of the row running at once; the cooperative launch does not give that on this ROCm stack, and they hang on gfx1100.
Here:

- when every request of a batch has a small `top_k` (the model's default is 20), the batch samples from its top-k
  candidates: one `torch.topk`, then one small kernel does temperature, softmax, top-p and the draw (~0.07 ms);
- otherwise an exact threshold comes from a sort of the probabilities (top-k = the k-th largest value, top-p = the
  largest value whose cumulative mass reaches p), and the draw uses upstream's multi-block inverse-CDF kernels, which
  need no barrier: 0.2 ms for one request, 1 ms for four, on any distribution (upstream's kernels with one block per
  row took 10 ms on a peaked row and 33-60 ms on a flat one);
- every rank samples its own copy of the logits, and rank 0's tokens are broadcast after each sampled step, so two
  different GPUs can never drift onto different tokens;
- with the MTP head on two cards (`FREETOKEN_SPARSE_LOGITS`, on in the two-card profiles), a decode step needs only
  each row's top-k: each rank takes the k largest of its half of the logits, the ranks exchange those (2k floats a row
  instead of the half vocabulary) and a kernel merges them back into `torch.topk`'s values, ids and order (equal bf16
  logits are frequent, and topk orders them differently for one row and for several: both reproduced); the verify
  step's speculative sampling and each draft's draw then run as one Triton kernel each, written to give the torch
  ops' bits (`FREETOKEN_SAMPLE_KERNELS`). Greedy and sampled answers are identical to the whole-vocabulary path.

The sorted path is checked by kernel tests (same kept sets as the float64 definition, seeded draws identical to
upstream's kernels), the broadcast by `FREETOKEN_TP_SYNC_TOKENS=check` server runs (0 disagreements over ~8k sampled
tokens); neither was run on the agentic benchmark. Why not the older vendored sampling module:
[decisions.md](decisions.md#sampling-on-rocm).

## Several requests at once

Up to 4 requests decode together (`--max-running-requests 4`), with CUDA graphs captured for every batch size up to 4.
The decode GEMVs run their unchanged per-row body once per request (the weight tile loaded once when the reduction fits
one tile), so batching changes the speed of a request's decode, not its tokens. Prompts prefilled in the same forward can differ at rounding level (the dense GEMMs run at
another size), as prefix caching already makes them. A request alone gives the same answers as with one request at a
time (120 prompts); batched runs were not run on the agentic benchmark. Prefills are not mixed with
decode steps in one batch (estimated at ~3 %, not done); agents naturally overlap their prefills.

## Conversations kept in RAM

Upstream's hybrid radix cache keeps, per conversation prefix, the attention KV pages and a snapshot of the GDN
recurrent state at the end of the last prompt; a returning conversation resumes from there. When the GPU pool is full
it evicts the least recently used prefixes, and their conversations are re-read from scratch (~45-55 s for 100k
tokens). With `FREETOKEN_HOST_KV=1` an evicted node is **demoted** instead: its KV pages and GDN snapshot are copied to
pinned RAM and the node stays in the tree; a later match **promotes** it back (fresh GPU pages and state slot,
host-to-device copies, ~20 GB/s). The copies are exact. Eviction splits a node when only part of it has to leave (an
agent turn is one node), capacities are counted in pages and snapshots so both ranks take identical decisions, and
nodes being promoted are pinned against eviction. It pays when conversations together outgrow the GPU pool, as
parallel sub-agents do; a single conversation that fits the GPUs gains nothing, and the tier's RAM stays locked for
the whole run ([options.md](options.md#conversations-kept-in-ram)).

**The GatedDeltaNet states.** A request that continues a conversation needs the recurrent state of the 36 GatedDeltaNet
layers at the point it resumes from: 61 MiB on the 7900 XTX and 47 on the XT, saved at the last 64-token boundary of a
prompt's last chunk, at a tool call and at the end of an answer. The pool that holds them has 24 slots at four requests.
With `FREETOKEN_GDN_SNAP_HOST` (the profiles set it) only the state each running request computes on stays in VRAM; the
saved ones live in RAM the GPU maps (2.2 GiB on two cards, 0.8 on one), written there by the prefill and copied back once when a conversation returns, and
the VRAM they took (1.2 GiB on the XTX at four requests) holds ~800 more experts (~290 on one card). When the slots run out, the cache gives up first the
snapshots that cost little to do without, a turn's end a few hundred tokens after the previous one, and keeps the ones
a long read stands behind (`FREETOKEN_GDN_EVICT_CHEAP_TOKENS`): an agent that waits while another takes dozens of
turns finds its conversation where it left it. When a prompt parts from what the cache holds (a sub-agent on a system
prompt others share, another question on the same document), it leaves a state at that point too (`FREETOKEN_GDN_FORK_TOKENS`): the
second request that parts there reads the shared text once more, the next ones only what is new.

## Images (`--vision`, off by default)

The Qwen3.8 vision tower (27 ViT blocks, ~0.45 B parameters) is upstream's, and it was never split across the GPUs.

- **Where the tower runs.** Rank 0 builds it whole and encodes every image. The embeddings are broadcast to the
  other rank (5 MiB for a 1024-token image), so both ranks put the same numbers in their residual stream. Rank 1
  holds no tower, and its expert cache keeps the room.
- **Weights.** The tower's blocks stream from pinned RAM two at a time, and the tower stays bf16 under
  `FREETOKEN_INT8_DENSE`.
- **Positions.** The text model switches to the 3-axis rope (mrope) that the image positions need. For text it gives
  the same rotation: greedy answers are identical, and speed is the same up to 255k of context on two cards.

Numbers: [benchmarks.md](benchmarks.md#images---vision-xtx-xt).

Mistral 5 Nano's tower (30 ViT blocks, ~1.7 B parameters) is this build's own and runs the same way: whole on rank 0, streamed
from RAM, its embeddings broadcast. The text model has no positions to adapt
([mistral5-nano.md](mistral5-nano.md#images---vision-off-by-default)).

## EXL3 checkpoints

[exllamav3](https://github.com/turboderp-org/exllamav3)'s EXL3 format is read directly: a variant of QTIP where each
16x16 tile of a weight is a tail-biting trellis of K bits per weight, decoded through a procedural codebook, between
two 128-point Hadamard rotations with per-channel scales (`W = diag(suh) H Wq H diag(svh)`). Nothing to switch on: a
checkpoint whose `quantization_config` says `quant_method: exl3` selects it, e.g. `turboderp/Qwen3.8-Flash-Next-exl3`,
branch `3.05bpw_h5_ng5` (routed experts at 3 bits per weight, most other linears at 5, the n-gram table at 5).

- **Routed experts stay EXL3**, in the host banks and in the GPU cache: 1.86 MB per expert against 2.76 MB in NVFP4.
  Triton kernels written for gfx1100 decode the trellis in registers (the byte sum of the `mul1` codebook is one
  `v_dot4_u32_u8`, its affine map one packed fp16 fma for two weights, a window of states one `v_alignbit_b32`):
  split-K GEMVs in decode, a grouped GEMM over expert-sorted tokens in prefill, and the Hadamard rotations around
  them. Every expert has its own input scales, so the input is rotated once per routed expert.
- **Every other linear** (attention, GDN, shared expert, LM head, MTP head, vision tower) is decoded to bf16 on the
  GPU as it loads (a few seconds), then follows the usual path: `FREETOKEN_INT8_DENSE=1` converts it to int8 as for
  NVFP4 (the vision tower stays bf16, as it does with NVFP4). exllamav3 zero-pads a linear to 128-multiples (the
  vision MLP: 4304 -> 4352); the loader cuts it back. Codebook markers are looked up in every file of the checkpoint,
  the index and the files beside it; a linear without a
  marker is 3inst, as in exllamav3.
- **The n-gram table** (one 160-wide 5-bit trellis ring per row and a bias per hash head: 33 GB instead of 51 GB) is
  read by the disk PLE backend (`--ple-backend disk`, the profiles' setting) and decoded on the GPU after each fill.
- **The MTP head's experts** are EXL3 too and join the bank as they are.
- A card's slice of the 640-wide expert intermediate must be whole 128-wide Hadamard blocks: two cards get 384 / 256
  (`FREETOKEN_TP_SPLIT=0.55` rounds to that), the shared expert too; an even split (320 / 320) is refused at start, so
  two equal cards get `FREETOKEN_TP_SPLIT=0.6` from `rdna3/serve.sh` (untested).
- Prefill rotates the inputs in one kernel, runs the gate|up GEMM, the step between the products, then the down GEMM
  with the rotation out, the scales and the router weight as its epilogue (a program owns a 128-column block), and a
  plain per-token sum.
- **Prefill temporaries are kept out of the cache.** A 4096-token block holds the rotated inputs of both projections
  per route (fp16) and the gate|up products (fp32): 0.61 GiB on the 384-wide slice, 0.57 on the 256-wide one, for a
  16k-token chunk, more than the generic `(1 - memory_ratio)` headroom absorbs. The expert kernel declares them
  (`prefill_workspace_bytes`) and the cache planner leaves them free (`MoE prefill temporaries` in the start log; 5 %
  fewer cached experts). Without that, the first 16k-token prefill after a start filled the 7900 XTX; on two cards
  `rdna3/serve.sh` also lowers `--memory-ratio` to 0.77 (0.78 with the K/V in RAM): see
  [journey.md](journey.md#16-exl3-checkpoints-2026-10-04).
- Not supported: half-integer bitrates, mixed expert bitrates across layers, the pinned PLE backend, the encoder-only
  weight reader (the CPU expert executor of `--hybrid` does read EXL3 experts: [cpu-experts.md](cpu-experts.md)). FTW conversion is untested. The vision tower reads the checkpoint's bf16
  `qkv` (image input checked with one image).

Measured with the profiles' settings, MTP head on, one request (decode: composed text, temperature 0.6, from ~10k tokens to the setup's maximum context;
RAM: locked while serving;
[benchmarks.md](benchmarks.md#depth-sweep-exl3-checkpoints) has every step, the cold reads and the sampled decode):

| | NVFP4 | EXL3 3.05 bpw |
|---|---:|---:|
| download | 135 GB | 85 GB |
| experts in RAM (without the MTP head's) | 63.3 GiB | 42.6 GiB |
| decode, `xtx-xt` / `xtx` / `xt` | 100-124 / 50-56 / 42-47 tok/s | 109-134 / 64-71 / 54-61 tok/s |
| reading a new block, `xtx-xt` | 2510-4070 tok/s | 3290-3650 tok/s |
| agent turn, first token, `xtx-xt` | 0.84-0.90 s | 0.58-0.72 s |
| RAM locked, `xtx-xt` / one card | 85 / 74 GiB | 63 / 53 GiB |
| expert cache per card, `xtx-xt` | 8.1k | 11.3k |
| agentic benchmark (29 bugs) | 12 and 18 (two runs) | 13 (one run) |

The agentic benchmark scores come from earlier builds than the other rows. The checkpoints answer differently, so the MTP head
keeps a different share of its guesses: compare decode rates as an order of magnitude. Greedy answers are identical
with and without the head. With `serve.sh --low-ram` (the RAM tier off, the experts loaded one file at a time) the 3.05 bpw server ran under a
56 GiB container limit with 52.6 GiB locked, at the profile's speeds and with its answers
([limits.md](limits.md#can-it-run-with-64-gb-of-ram)); a real 64 GB machine is untested.

## What stays upstream's

The HTTP APIs and parsers and the FTW format are upstream's. The scheduler, the radix cache, the offload engine and the
qwen4_exp loader are upstream's with this build's hooks (RAM tier, GDN boundary carry, relay handshake, tensor-parallel
sharding, expert reuse in prefill on ROCm, tuned and blocked NVFP4 kernels); every changed file is listed in [changes-from-upstream.md](changes-from-upstream.md).
