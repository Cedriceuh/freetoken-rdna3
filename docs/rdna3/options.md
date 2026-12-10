# Options

Every tunable this build adds on top of upstream FreeToken is switched by an environment variable (set it in a
profile, or with `-e` on `docker run`). This page starts with [what each choice costs in RAM and VRAM](#at-a-glance-what-each-choice-costs-in-ram-and-vram),
then lists the settings a user or a profile sets: the ones the profiles turn on and the ones that are off by default.
The other switches, kernels and paths that are on by default and that nobody needs to touch (each can be turned off to
bisect a problem), are in [options-internals.md](options-internals.md); ERNIE 5.5 Flash Preview's own variables are in
[ernie55.md](ernie55.md#environment-variables). Unless stated otherwise the default is upstream's behavior. A few fixes have
no switch: the ROCm sampling routes, CUDA graphs for every batch size up to an explicit `--cuda-graph-max-bs` (8 or
less), the GDN boundary carried across prefill chunks, the TP>1 relay handshake, the refusal of a cache rebuild under
an uneven split, and RCCL instead of PyNCCL on ROCm ([limits.md](limits.md#does-it-work-on-nvidia-gpus)).
Measurements are from the reference machine (RX 7900 XTX + RX 7900 XT, TP=2), with the Qwen3.8-Flash-Next NVFP4
checkpoint unless a row names another. Each option's effect was measured on the build that added it, as an A/B of that
option (a row says when something else changed with it): compare its two arms with each other, not with
[benchmarks.md](benchmarks.md). The runs behind them, with their dates: [journey.md](journey.md).

The labels:

- **Bit-exact**: the same results as without the option (identical greedy answers on a fixed set of 120 prompts, or a
  kernel check with identical outputs).
- **Reorders sums**: the same math, but floating-point additions happen in another order, so answers can differ at
  rounding level without being worse.
- **Lossy**: the numbers themselves change (8-bit weights).
- ***Agent-validated***: part of the two-card builds that scored 12-13 on the author's private agentic benchmark (29
  planted bugs, long OpenCode sessions; see [benchmarks.md](benchmarks.md#precision)). The one-card profiles were not
  run on it. `FREETOKEN_TP_SPLIT`, `FREETOKEN_INT8_DENSE`, `FREETOKEN_FUSE_MOE_ALLREDUCE` and `FREETOKEN_TRITON_GEMV`
  were also checked on a 671-item scored benchmark.

For every `ft serve` flag, see upstream's [CLI reference](../cli.md); the flags the profiles use are explained in
[profiles.md](profiles.md).

## At a glance: what each choice costs in RAM and VRAM

The switches a user is likely to touch, and where their memory goes. Two things to keep in mind when reading it:

- **System RAM is locked**: what the server takes cannot be swapped or given back while it runs
  ([how to count yours](limits.md#how-much-ram-do-i-need); `rdna3/serve.sh --check` does the arithmetic).
- **VRAM is always full by design**: whatever the weights, the K/V and the states leave free is the expert cache. So
  "frees VRAM" below means more experts cached and a faster decode, never an emptier card.

The figures are Qwen3.8-Flash-Next's on the RX 7900 XTX + RX 7900 XT unless a cell names Qwen4-35B-A3B; the rows of
the reference tables further down, and of [options-internals.md](options-internals.md), give how each was measured.

**The base: one model on one profile** (RAM locked after the start, to the whole GiB:
[how it is counted](limits.md#how-the-ram-figures-are-taken); the VRAM is the cards', full):

| | `xtx-xt` | `xtx` or `xt` | `xtx-xt-4x262k` |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next NVFP4 | 85 GiB | 74 GiB | 97 GiB with three conversations (four do not fit 128 GB) |
| Qwen3.8-Flash-Next EXL3 3.05 bpw | 63 GiB | 53 GiB | 82 GiB with four |
| Qwen4-35B-A3B NVFP4 ([qwen4-35b.md](qwen4-35b.md)) | 32 GiB | 26 GiB | 47 GiB with four |

ERNIE 5.5 Flash Preview has its own profiles and server: 105 to 113 GiB of RAM in the container and both cards full
([ernie55.md](ernie55.md)).

**Launcher flags** (`rdna3/serve.sh <profile> --model DIR ...`):

| Flag | What it does | System RAM | VRAM | Speed, and what else it changes |
|---|---|---|---|---|
| `--vision` | accepts images: the vision tower on rank 0 | the tower's weights stay in pinned RAM (856 MiB in bf16); Qwen4-35B-A3B: +2.1 GiB locked | 294 MiB of weights on rank 0, and 97 MiB more while a 1024-token image is encoded; on one card the cache loses 436 MiB (~165 experts); Qwen4-35B-A3B: +0.4 GiB on the XTX | none measurable on two cards, decode 1.5-2 % slower on one ([limits.md](limits.md#images-vision)) |
| `--no-mtp` | serves without the MTP draft head | 0.9-1.3 GiB less (the head's experts) and a RAM tier of 9.0 GiB instead of 9.5 | the head's experts leave the cache to the model's (an earlier build: 7,268 experts per card instead of 6,990) | a request alone loses the head's +55 % on `xtx-xt` (+14-19 % on one card); prompts read up to 5 % faster ([limits.md](limits.md#speculative-decoding-mtp)) |
| `--hybrid` | the CPU computes part of the experts missing from VRAM | none: it reads the experts already in RAM | none | NVFP4 decode +46 % on `xtx`, +51 % on `xt`, +2 % on `xtx-xt`; 31 of 32 cores busy while generating on one card; answers not reproducible from one run to the next, not agent-validated ([cpu-experts.md](cpu-experts.md)) |
| `--low-ram` | a 64 GB machine with EXL3 3.05 bpw: no RAM tier, the experts loaded one file at a time | 9 GiB less: 52.3 GiB locked instead of 61.4 on `xtx-xt` | the saved GatedDeltaNet states stay in VRAM | the same speeds and answers; a conversation pushed off the GPUs is read again when it comes back (31-56 s instead of 0.3 s at 116k-205k tokens) ([limits.md](limits.md#can-it-run-with-64-gb-of-ram)) |
| `--ctx N` | a shorter context for one request | on `xtx-xt-1m`, a smaller K/V pool: 14,144 bytes less per token and card | where the K/V is in VRAM, its room goes to the expert cache: 250,000 instead of 262,144 gives back 134-152 expert slots per card | 0.2-1.7 % of agent-turn decode at 250,000 |
| `--agents N` | on `xtx-xt-4x262k`: N conversations of `--ctx` tokens at once (the pool, and N requests run together past four) | the pool: per conversation of 262,144 tokens on two cards 6.9 GiB (Qwen4-35B-A3B: 5.5 GiB; 10.5 GiB at 500,000, 21 GiB at 1,000,000) | Qwen4-35B-A3B on the XTX after the start: 17.5 GiB with a 1.6M-token pool, 20.0 GiB with 3.0M | past four requests decoding together, no drafts; `--check` lists what fits ([long-context.md](long-context.md#how-many-conversations-at-which-context)) |
| `-- --kv-reserve-tokens N` | the K/V pool of `xtx-xt-4x262k`, shared by the requests | 6.9 GiB per conversation of 262,500 tokens on two cards (Qwen4-35B-A3B: 5.5 GiB) | none | `787500` holds three conversations, `525000` two ([long-context.md](long-context.md)) |
| `-- --memory-ratio X` | the share of each card's free VRAM the engine plans on | none | higher: more expert slots and less room for a prefill's working memory. The profiles use 0.80 (0.81 in `xtx-xt-4x262k`; EXL3 on two cards 0.77, 0.78 in `xtx-xt-4x262k`; a GGUF on two cards 0.68) | too high and a long prompt runs out of VRAM ([troubleshooting.md](troubleshooting.md#out-of-memory-at-start-up-or-on-long-prompts)) |
| `--memory SIZE` | the container's RAM limit | a ceiling, not a use: 110g in the profiles, 104g with the K/V in RAM, 115g for ERNIE 5.5 Flash Preview's two and three 262k requests | none | a server that passes it is killed |

**What the profiles already set** (an environment variable or an `ft serve` flag in `rdna3/profiles/*.env`):

| Setting | What it does | System RAM | VRAM | Speed, and what else it changes |
|---|---|---|---|---|
| `--moe-strategy offload --moe-cache-auto` | every expert in pinned RAM, the most used ones cached in VRAM | the bulk of the server: ~63 GiB of experts in NVFP4, ~43 in EXL3 3.05 bpw | everything the rest leaves free | decode speed follows the number of cached experts |
| `--ple-backend disk` | the n-gram embedding tables read from the checkpoint on demand | 176 MiB for a cache of rows (`FREETOKEN_PLE_ROW_CACHE_ROWS`); the tables' 51 GB (33 in EXL3 3.05 bpw) stay on disk, without page cache | none | the rows a prompt needs are read from the drive as it is processed |
| `FREETOKEN_HOST_KV=1`, the RAM tier (`xtx-xt`, `xtx`, `xt`) | conversations pushed off the GPUs are kept in RAM | 9.5 GiB on two cards, ~5 on one (estimated; Qwen4-35B-A3B on two cards: 7.3) | none | a returning conversation resumes in ~2 s instead of being read again |
| `FREETOKEN_QSA_KV_HOST=1`, the K/V in RAM (`xtx-xt-4x262k`, `xtx-xt-1m`) | the attention K/V of every conversation lives in RAM | 6.9 GiB per 262k conversation on two cards, 26 GiB for 1M tokens, in place of the RAM tier's 9.5 | the K/V's VRAM goes to the expert cache (earlier builds: ~11.3k experts per card instead of 9.8k) | four full contexts at once, or one of 1M; a request alone a few percent slower on an earlier build ([long-context.md](long-context.md)) |
| `FREETOKEN_GDN_SNAP_HOST=1` | the saved GatedDeltaNet states of the cached conversations in RAM | 2.2 GiB on two cards, 0.8 on one (Qwen4-35B-A3B on two cards: 1.2) | frees 1,214 MiB on the XTX and 944 on the XT at four requests | NVFP4 on `xtx-xt-4x262k`: +3.5 % for one request, +7.6 % for three |
| `FREETOKEN_EMBED_HOST=1` (the default on ROCm) | the input embedding in RAM | 1.2 GiB with the cache of PLE rows | frees 606 MiB per card on two cards, 1.18 GiB on one | the same answers |
| `FREETOKEN_INT8_DENSE=1` | the dense layers in int8 | none | frees ~2.4 GiB per card | +28 % decode; lossy, agent-validated |
| `FREETOKEN_MTP=1` | the MTP draft head | see `--no-mtp` above | see `--no-mtp` above | see `--no-mtp` above |
| `FREETOKEN_DMA_ALLREDUCE=1` (two cards) | a long read's large exchanges through the copy engines | 160 MiB | a 32 MiB ring per card | a 96k-token read 1.5-3 % shorter |
| `FREETOKEN_NVFP4_PREFILL_BLOCK=8192` (`xtx-xt`, `xtx-xt-4x262k`) | the NVFP4 experts of a prompt 8192 tokens at a time | none | ~600 MiB of working memory on the XTX while a prompt is read | cold reads +7.9 % |
| `--max-running-requests 4` (two cards) | four requests decoded together | none | each request's live states and graphs; the one-card profiles keep 1 (four would take ~2 GiB more, estimated) | a fifth request waits |
| `FREETOKEN_VRAM_MARGIN_MIB` (`512` on ROCm) | keeps the torch allocator this far from a full card | none | 512 MiB per card that only the driver and the desktop use | protects from the faults of a full card |
| `FREETOKEN_MLOCK=1` (the default) | locks the server's memory | makes all of the above unswappable | none | avoids pauses of several seconds |

**Off by default**, for a specific need:

| Setting | What it does | System RAM | VRAM | Why it is off |
|---|---|---|---|---|
| `FREETOKEN_NO_RCCL=1` (two cards) | no RCCL communicator | none | 274 MiB less per card, which only a higher `--memory-ratio` turns into expert slots | one GPU page fault on the first server started with it, none in the 59 starts after |
| `FREETOKEN_HOST_ALLREDUCE_MID_MB=N` | mid-sized exchanges through host memory | four times N MiB | none | no faster than RCCL alone; `20` comes with `FREETOKEN_NO_RCCL=1` |
| `FREETOKEN_QSA_KV_INT8=1` | the attention K/V in int8 | none | 1.71 GiB of K/V per card instead of 3.19 | **not recommended**: the agentic benchmark fell from 12-14 to 8-9 bugs fixed |
| `FREETOKEN_TP_SPLIT_DENSE`, `FREETOKEN_ATTN_RANK` | move layers between the two ranks | none | move VRAM from one card to the other (819 MiB with the first, measured on the XTX + XT) | for two identical cards with an EXL3 checkpoint; slower on `xtx-xt` |

## Two or more GPUs

The settings below are the ones a profile sets or that are off by default. This section's 11 switches that are on
by default: [options-internals.md](options-internals.md#two-or-more-gpus).

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_TP_SPLIT` | unset (even) | Uneven tensor parallelism: rank 0's share at TP=2 (`0.55`) or one weight per rank (`11:9`). XTX + XT at `0.55`: +4 % decode. With an EXL3 checkpoint the expert slices round to whole 128-wide blocks (`0.55` gives 384 / 256, the even split is refused). Reorders sums (and, with `FREETOKEN_INT8_DENSE=1`, changes the int8 scales of two layers: see below), *agent-validated*. |
| `FREETOKEN_TP_SPLIT_DENSE` | unset (the shares of `FREETOKEN_TP_SPLIT`) | With `FREETOKEN_TP_SPLIT`, same syntax: shares of their own for the axes other than the routed experts (GatedDeltaNet heads, shared expert, and the LM head with `FREETOKEN_LMHEAD_SPLIT`). For an EXL3 checkpoint on two identical cards, whose experts split 3 + 2 blocks (`0.6`): `0.4` puts the larger part of the other axes on rank 1, whose VRAM the expert cache cannot use. Measured on the XTX + XT with EXL3 3.05 bpw (rank 0 on the XTX, as on a pair of XTX): rank 0 uses 819 MiB less VRAM and plans 11,965 expert slots instead of 11,336 (+5.5 %), 12,021 with `FREETOKEN_LMHEAD_SPLIT=1`; rank 1 uses 717 MiB more. On that unequal pair it gives the slower card more work and decode is ~6 % slower (110 -> 104 tok/s, four runs each): not for `xtx-xt`. Reported from two RX 7900 XTX (the case it is for), without `FREETOKEN_GDN_SNAP_HOST`: 10,332 expert slots instead of 9,190 and decode +7 % (median of 7 runs each, 93.8 -> 100.0 tok/s), the cold read unchanged; with the whole profile 11,106 slots and 101.7 tok/s (median of 7); `serve.sh` sets it with the `0.6` it adds for an EXL3 checkpoint on `xtx-xtx` and `xt-xt`. Other shapes than `0.6`, so other sums: not the same bits. |
| `FREETOKEN_ATTN_RANK` | unset (each rank its share of the heads) | `1` (or `0`), with `FREETOKEN_TP_SPLIT` (qwen4_exp): that rank holds the attention whole, its weights, every head and the K/V; the other ranks build none of it and add zeros to the all-reduce of its output, so the collectives stay the same. Qwen3.8-Flash-Next has two K/V heads, one a rank: they cannot follow an uneven split, only move together. For an EXL3 checkpoint on two identical cards (`FREETOKEN_TP_SPLIT=0.6`), `1` takes the K/V off the rank whose expert slices bound the cache. Measured with EXL3 3.05 bpw at 262,144 tokens, each role on the XTX: rank 0 without the attention uses 12,684 MiB instead of 20,838 (K/V 0.20 GiB instead of 3.45: the index keys stay) and plans 14,837 expert slots instead of 11,336; rank 1 with it (K/V 6.70 GiB) plans 12,837: +13 % for a pair of XTX. Answers checked on the XTX + XT: 110k-token prompts, four requests at once and a conversation taken back from the RAM tier answer as without it; greedy answers differ at rounding level (3 of 6 short ones identical): not the same bits. Not for `xtx-xt`: with the XT as rank 1 the cache is bounded at 7,172 slots (decode 80-87 tok/s instead of 104-114), with the XT as rank 0 decode is 86-94 tok/s. Reported from two RX 7900 XTX: 10,404 expert slots instead of 9,190, but an 8.3k-token cold read 11 % slower and decode no faster (87-91 tok/s against a median of 93.8), and worse with `FREETOKEN_TP_SPLIT_DENSE=0.4` on top (8,675 slots): with `FREETOKEN_TP_SPLIT_DENSE=0.7` instead, which brings the two ranks' plans closer (11,833 slots against 11,106 for `FREETOKEN_TP_SPLIT_DENSE=0.4` alone), decode 78-83 tok/s against 101.7 and the cold read 2.96-3.01 s against 2.57-2.67. `FREETOKEN_TP_SPLIT_DENSE=0.4` alone is the better setting there on short requests; long contexts and several requests were not measured. |
| `FREETOKEN_LMHEAD_SPLIT` | `0`; `1` in `xtx-xt`, `xtx-xt-1m`, `xtx-xt-4x262k` | With `FREETOKEN_TP_SPLIT` (qwen4_exp), the LM head's vocabulary rows follow the ranks' shares instead of an even split: 136,576 / 111,744 at `0.55`. The head is bandwidth-bound (its even halves took 366 µs a pass on the XTX and 440 on the XT), and a decode step runs it ~3 times with the MTP head (up to 4). Each logit is one rank's dot product with the same K tiles: bit-exact with the int8 head (`FREETOKEN_INT8_DENSE`, the profiles; `tests/layers/test_lm_head_split.py`), not checked with a bf16 head (`F.linear` may pick other kernels for other heights). With `FREETOKEN_SPARSE_LOGITS` on `xtx-xt-4x262k` (EXL3 3.05 bpw): greedy decode +0.5 %, T 0.6 +0.3 %. |
| `FREETOKEN_TP_ALLOW_IMBALANCE` | unset | `1`: accept ranks whose free memory differs by more than 2 GiB (upstream refuses them) and plan every pool on the smallest one. Needed for unequal cards; below a 2 GiB difference it changes nothing. |
| `FREETOKEN_HOST_ALLREDUCE` | unset | `1` (two ranks, ROCm): small all-reduces through one shared host-memory region and a one-block kernel instead of RCCL's proxy path. 6 µs instead of ~12 µs per decode all-reduce, **+2.5-4.8 % decode, bit-exact** (fp32 accumulation, rounded to bf16 like RCCL). |
| `FREETOKEN_HOST_ALLREDUCE_MID_MB` | `0` (`20` with `FREETOKEN_NO_RCCL=1`) | Above `FREETOKEN_HOST_ALLREDUCE_MAX` and up to this many MiB (a short prefill's all-reduces: an agent turn's), all-reduces go through four more slots of that size in the shared region instead of RCCL, by pieces: a launch copies a piece into this rank's slot while it adds the other rank's piece before it, and between two launches the one-block kernel exchanges a sequence number (no block waits for another). The same `a + b` in fp32: **bit-exact** (`tests/kernels/test_host_allreduce_two_ranks.py`, two GPUs: bf16 and fp32, 16-byte aligned or not, small ones in between). Alone against RCCL (bf16, 0.5 / 2 / 7.8 / 11.7 / 18.6 MiB): 0.13 / 0.27 / 0.83 / 1.21 / 1.95 ms against 0.15 / 0.27 / 0.77 / 1.14 / 1.76. Takes four times that size of pinned host memory. `0`: RCCL. |
| `FREETOKEN_NO_RCCL` | `0` | `1` (two ranks, ROCm, with `FREETOKEN_HOST_ALLREDUCE=1`): the engine never creates the RCCL communicator, which takes 274 MiB of VRAM on each card once it is used. The process group is the CPU one; the all-reduces go through the host slots, the mid slots above (`FREETOKEN_HOST_ALLREDUCE_MID_MB`, 20 then) and the copy engines (`FREETOKEN_DMA_ALLREDUCE`), the broadcasts (a prefill's PLE rows, an image's embeddings, a sampled step's tokens) through the gather's slots or the mid slots by bytes, the ranks' first-use agreements through the CPU group, and anything else there too. The same bytes and sums: the same answers. The start log's `outside torch` falls by ~220 MiB a card; the cache plan does not see it (RCCL's VRAM was taken after its baseline), so only a higher `--memory-ratio` turns it into expert slots. `xtx-xt-4x262k`, NVFP4, three contexts, 0.8235 against the same build with RCCL at 0.81: 9,716 slots instead of 9,488, one request +0.9 % (T 0.6 +1.0 %), three together +2.4 to +2.7 %, the answer after a 255k read +2.9 %, eight 1.2k-token agent turns 0.744 s to the first token against 0.745, the VRAM's peak the same; every answer identical (greedy, sampled, three conversations, an image, the turns). A 12-minute soak at 0.8235 (three sessions): 344 requests, no error, no GPU fault, but the 7900 XTX reached 24,063 MiB, where the allocator's cap holds it (23,721 with RCCL at 0.81): under that load the ratio must stay lower, and how much lower is not measured. Not measured with it either: EXL3, a cold 255k read, the other profiles. Off by default: one GPU page fault at the second request of the first server started with it, none in the 19 starts after, none in 40 more with ROCm's debug agent loaded (the rare fault of [journey.md](journey.md)'s open list has that signature; not told apart). With the GatedDeltaNet states in RAM (`FREETOKEN_GDN_SNAP_HOST`) the mode adds less: +0.4 % alone, +1.1 % at `--memory-ratio 0.82` (10,221 slots against 10,052), three together +2.2 %. |
| `FREETOKEN_HOST_ALLREDUCE_WAITLOG` | unset | Debug, `1`: each call stores how long its rank waited for the other one (100 MHz ticks, `[rank][seq % 65536]` after the four slots), and the shared region stays in `/dev/shm` (`freetoken-hostar-*-waitlog`) for a reader inside the container until a clean shutdown (a killed container leaves it: `--ipc=host` puts it in the host's `/dev/shm`, owned by root). Same speed. On `xtx-xt` it showed the XTX waiting ~0.9 ms a decode step for the XT, at every all-reduce. |
| `FREETOKEN_DMA_ALLREDUCE` | unset; `1` in `xtx-xt`, `xtx-xt-1m`, `xtx-xt-4x262k` | With `FREETOKEN_HOST_ALLREDUCE` (two ranks, ROCm): an all-reduce of 20 MiB or more (a prefill block's, a 16k-token chunk's attention output) goes through a shared pinned host region moved by the copy engines, in 8 MiB pieces, each rank adding the other's pieces to its own: the same additions as RCCL, **bit-exact** (`rdna3/tests/dma_allreduce_check.py`, bf16 and fp32). Alone 20 / 40 / 80 MiB in 1.46 / 2.67 / 5.14 ms against RCCL's 2.00 / 3.92 / 7.78, and no CU held while the bytes cross PCIe. On `xtx-xt-4x262k` with the attention of `FREETOKEN_QSA_PREFILL_PREFETCH` (off one run, on two, the same answers): a 96k-token read NVFP4 27.82 -> 27.01-27.16 s, EXL3 3.05 bpw 30.68 -> 30.18-30.23 s, 3k-token reads unchanged. Takes 160 MiB of pinned host memory and a 32 MiB ring per card. `FREETOKEN_DMA_ALLREDUCE_MIN_KB` (`20480`): smaller messages stay on RCCL (a short prefill's experts stream over PCIe meanwhile; from 2 MiB, 3k-token reads took 30 % longer); `_SLOT_MB` (`80`): the largest message; `_PIECE_KB` (`8192`). Every call is issued on the caller's thread: issued from a thread, a read hung on an RCCL all-reduce ([journey.md](journey.md#43-a-long-reads-all-reduces-by-the-copy-engines-the-sparse-attentions-next-rows-ahead-2026-10-28-and-29)). |

**`FREETOKEN_TP_SPLIT`** splits the experts' intermediate dimension (routed experts on the NVFP4 Triton expert kernels,
and the shared expert) and the GatedDeltaNet heads, the last two on qwen4_exp (Qwen3.8-Flash-Next's model code, the
only one tested); attention, the input embedding and the PLE stay even or replicated, the LM head too unless
`FREETOKEN_LMHEAD_SPLIT` ([how-it-works.md](how-it-works.md)). Each rank then holds a smaller or larger share of every
expert, and because the ranks all use the smallest card's expert-cache plan, the XT's smaller share raises the number
of cached experts on both cards (7,683 -> 8,708 slots when it was measured). With int8 dense layers the split also
changes the int8 scales of the two row-parallel layers it cuts unevenly (GDN output and shared-expert down
projections), not only the order of the sums.

**`FREETOKEN_TP_SYNC_TOKENS`**: every rank samples its own copy of the logits, so two different GPUs could in principle
continue on different tokens; the broadcast makes rank 1 follow rank 0. It changes no answer while the ranks agree (0
disagreements over ~8k sampled tokens in `check` mode). It is on the torch.distributed path (ROCm always; NVIDIA with
`--disable-pynccl`), and was not run on the agentic benchmark.

## Dense layers

The settings below are the ones a profile sets or that are off by default. This section's 13 switches that are on
by default: [options-internals.md](options-internals.md#dense-layers).

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_INT8_DENSE` | unset | `1`: every dense (non-expert) linear layer in int8, weights only, one scale per output channel and rank; routers and the vision tower stay bf16. Converted at load. **+28 % decode**, frees ~2.4 GiB per card for the expert cache. Lossy, not bit-exact; no measurable loss on the scored benchmark, *agent-validated*. |
| `FREETOKEN_INT8_DENSE_SKIP` | empty | Comma-separated module names to keep in bf16. |
| `FREETOKEN_GGUF_DENSE_BF16` | `0`; `1` when `rdna3/serve.sh` is given a `.gguf` file as `--model` | `1` (a qwen4exp GGUF): every tensor but the routed experts is dequantized to bf16 at load and takes the path of a safetensors checkpoint (tensor parallelism on two cards, the int8 dense layers, the MTP head from the file's last block); the experts stay in their packed GGUF rows, a rank holding its slice of each. Experimental: no profile uses it; the Q8_0 file served this way is the reference of [qwen4-35b.md](qwen4-35b.md#precision-against-the-q8_0-file). |
| `FREETOKEN_VRAM_RELEASE_SETTLE` | unset | Seconds the engine waits after it gave cached VRAM back to the driver (the compaction above, the pools' re-allocations, before the graphs' capture and the memory plan), before that memory is allocated again. Unset: no wait, until the read-back after the compaction finds a difference in this process, then 1 s after each release. Reported from two RX 7900 XTX on a 7.2 kernel: copies into VRAM allocated right after a release were lost for most tensors, at every start; a wait of 0.5 s after the release, or between the allocation and the copies, left none (14 starts of 14). On such a machine `0.5` avoids the lost copies, hence the warning, from the first release on. `0`: never wait. Not needed on the reference machine (no difference at any start). |
| `FREETOKEN_EMBED_HOST` | `1` on ROCm, `0` elsewhere | The input embedding, when it is not tied to the LM head (Qwen3.8-Flash-Next's is not), stays in pinned, device-mapped host memory instead of VRAM: the same lookup kernel reads the same rows across PCIe, a 5 KiB row per token. Its VRAM (606 MiB a rank at TP=2, 1.18 GiB on one card) goes to the expert cache: on `xtx-xt-4x262k` (a 3 x 262k pool) 8,768 -> 9,255 slots with NVFP4 and 11,554 -> 12,095 with EXL3 3.05 bpw, on `xtx` 4,783 -> 5,459 (EXL3); decode 1-6 % faster, agent turns ~3 % shorter, cold reads unchanged. The same bits (`tests/layers/test_embed_host.py`). The server locks 1.2 GiB more RAM (the table). `0`: the table in VRAM. |
| `FREETOKEN_INT8_TP_TILES` | unset | `1` (opt-in, **not bit-exact**): K blocks of 512 for three int8 shapes of the uneven split (GDN in_proj 9270 / 7210 x 2560, attention qkv), which then run 2-4 verify rows through the row-group kernel, and an 8-wide tile for the HC up projection. Forward pass -1.5 / -2.6 / -2.9 % at 2 / 3 / 4 rows, -2.3 % at four requests on `xtx-xt-4x262k`. Each row is summed in another order, so greedy answers change at rounding level (6 of 14 prompts); not run on the agentic benchmark. |
| `FREETOKEN_MOE_COPY_OVERLAP` | unset | `1`: in decode, the copy of the missing experts goes to a side stream ahead of the shared expert and its gate; the expert GEMVs wait for it (offload backend, GPU decode, Qwen3.8-Flash-Next). Bit-exact, but slower end to end: 47.5 tok/s decode against 71.1 without it (-33 %; one request, agent turns at 77-99k of context, MTP head on) and cold reads 13 % longer, cause not found. Leave it off. |

## Experts (MoE)

The settings below are the ones a profile sets or that are off by default. This section's 30 switches that are on
by default: [options-internals.md](options-internals.md#experts-moe).

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_NVFP4_PREFILL_TUNED` | unset | `1`: NVFP4 expert GEMM tiles for prefill swept on RX 7900 XTX / XT for this model, chosen by token count (any split, one or two cards). Only the M / N tiles, warps and stages change (a different K tile would reorder the sums): **bit-exact**, the bits of upstream's default tiles (16 to 8192 tokens, checked on one card). One prefill MoE block of 1600-2560 tokens 2.8-3.0x faster than the tiles it replaced, 1280 tokens 1.4-1.5x; prefills of up to 1536 tokens (agent turns, a few rows an expert) take 4-warp tiles (NVFP4 one-word turns at 26k 0.350 -> 0.227 s on `xtx-xt-4x262k`, an earlier build); long prompts -11 % on the prefill GEMM before upstream's rewrite. |
| `FREETOKEN_NVFP4_DECODE_TUNED` | unset | `1`: the same for decode (upstream's marlin decode kernel), per (N, K) and batch size, for the two-card shapes at a 0.55 split; other shapes (one card, other splits) keep the default tiles, logged once per shape. The down GEMV x1.06-1.19 in the kernel sweep (gate_up keeps the default tiles, the best of the sweep). **Bit-exact** against the default tiles. |
| `FREETOKEN_NVFP4_PREFILL_BLOCK` | `4096`; `8192` in the `xtx-xt` and `xtx-xt-4x262k` profiles | The prefill MoE runs the chunk this many tokens at a time on the same expert banks (`0` = the whole chunk). The block size changes no bit (`rdna3/tests/moe_block_check.py`, both cards; greedy answers and an agent conversation identical at 8192 and 16384). Its temporaries grow with it, ~75 KiB a token on the 7900 XTX's slice (~600 MiB at 8192), and the cache planner does not set them aside. 8192 instead of 4096: cold reads +7.9 % (arms alternated, an earlier build); 16384 read faster again but left the XT 0.65 GiB of VRAM at the peak of a 255k-token read, hence 8192. One card keeps 4096 (8k chunks, less working memory). |
| `FREETOKEN_HYBRID_FETCH_FRACTION` | unset | With `--moe-strategy hybrid` ([cpu-experts.md](cpu-experts.md)): the share of each decode step's expert misses fetched over PCIe (strictly between 0 and 1), the rest computed on the CPU, the same share on every MoE layer (`rdna3/serve.sh --hybrid` sets `0.25` on one card and `0.4` on two with NVFP4, `0.6` with EXL3). Unset: the split `ft bench bw --model <checkpoint>` measured for each layer's kind, or a fixed cap of one fetch per layer without one (EXL3 is not benched). |
| `FREETOKEN_CPU_MOE_KERNEL_IO_ROCM` | `0` | CPU expert executor on ROCm: `1` tries upstream's kernel IO there too (a publish kernel copies the inputs and rings the doorbell, a combine kernel adds the result back), kept only when its start-up probe matches a CPU reference; `0` keeps the copies around the doorbell with upstream's event before it. Upstream's CPU MoE tests pass both ways on the 7900 XTX; not measured in serving. |
| `FREETOKEN_CPU_MOE_ROUTE_STATS` | unset | Measurement: every `n` CPU expert tasks, print how many of the CPU's routes repeat an expert of another row of the same step (8-13 % in the `--hybrid` runs). |
| `FREETOKEN_CPU_MOE_CORES_BY_SLICE` | `0` | `1`: under tensor parallelism each rank's CPU expert pool takes a share of the cores proportional to its expert slice (an uneven `FREETOKEN_TP_SPLIT`) instead of half. Measured without gain. |
| `FREETOKEN_CPU_MOE_SMT` | `0` | `1`: the CPU expert pool also runs on its cores' SMT siblings. 5-11 % faster alone on the CPU (EXL3), 14-42 % slower in serving. |
| `FREETOKEN_BATCH_MEMCPY_ROCM` | unset | Copy engine for `--moe-prefill-hit-d2d` on ROCm: `batch` = `hipMemcpyBatchAsync` (HIP >= 7.1), `loop` = one copy per entry (full-layer short prefills ~10 % slower); unset tries `batch`, then `loop`, and logs a mode that fails its probe. |
| `FREETOKEN_PREFILL_HIT_LOG` | unset | `1`: log, per prefill chunk, the share of expert rows reused from the GPU cache instead of crossing PCIe. |

## Qwen3.8-Flash-Next specifics

The settings below are the ones a profile sets or that are off by default. This section's 39 switches that are on
by default: [options-internals.md](options-internals.md#qwen38-flash-next-specifics).

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_QSA_KV_INT8` | unset | **Not recommended.** `1`: int8 KV cache for the attention (QSA) layers, 3.19 -> 1.71 GiB per card. Short benchmarks and 227k-token needle tests looked fine, but the agentic benchmark fell from 12-14 to 8-9 bugs fixed and the agent stopped exploring early. |
| `FREETOKEN_QSA_KV_HOST` | unset | `1` in `xtx-xt-1m` and `xtx-xt-4x262k`. `1`: the attention K/V slab in pinned, device-mapped host memory instead of VRAM, so the pool the requests share is bounded by RAM, not VRAM ([long-context.md](long-context.md)). Decode and verify read the selected tokens across PCIe, the ones read lately from VRAM (`FREETOKEN_QSA_DECODE_CACHE`); a prefill first copies the rows its tokens select to VRAM (`FREETOKEN_QSA_STAGE_SELECTED`). Bit-identical answers. On ROCm the memory is allocated non-coherent, so L2 keeps what the verify rows share. Decode a few percent slower than with the K/V in VRAM on an earlier build without the decode cache (EXL3 3.05 bpw at 118k: 86.6 tok/s with a 262k page table, 84.2 with a 1M one, 90.6 in VRAM), more expert slots. The pool stays at `--kv-reserve-tokens` (a page past it would pin ~0.9 MB of RAM for ~0.1 MB of VRAM); `FREETOKEN_HOST_KV=1` is ignored with it (a warning) and `FREETOKEN_QSA_KV_INT8=1` refused. |
| `FREETOKEN_GDN_SNAP_HOST` | unset | `1` in the profiles. `1` (the hybrid radix cache): the GatedDeltaNet state pool keeps in VRAM only the live state of each running request (and one for padding): the two slots a prefill writes its chunk-boundary states into and the prefix cache's snapshots live in pinned, device-mapped host memory, as many as the pool held beside the live ones (20 at four requests). A prefill's kernels write their boundary states there, a finished request's state is copied there once, a returning conversation's first chunk copies its snapshot back (61 MiB on the 7900 XTX, 47 on the XT). The freed VRAM (1,214 MiB on the XTX, 944 on the XT at four requests) goes to the expert cache through the cache plan: NVFP4 with 3 contexts 10,052 slots instead of 9,246, one request +3.5 to +3.8 % greedy and +3.2 to +3.5 % at T 0.6, the answer after a 255k-token read +5.1 to +5.9 %, three conversations together +7.5 to +7.7 % each, a 255k-token cold read the same (63.6 s); EXL3 3.05 bpw with 4 contexts 12,806 slots instead of 11,647, +2.2 % and +5.7 % (four together). One card (NVFP4, 7 host slots of 110 MiB): `xtx` 4,228 slots instead of 3,937, +4.1 % greedy, +5.0 % at T 0.6, +4.4 % after a 120k-token read; `xt` 2,992 instead of 2,701, +6.3 %, +7.1 %, +6.3 %; the 120k read and the agent turns the same. With `--no-mtp` on two cards (NVFP4, 3 contexts): +1.1 %, +1.6 % at T 0.6, three together +7.8 % each. The same answers (copies only). 2.2 GiB more RAM locked on two cards, 0.8 on one. |
| `FREETOKEN_ROPE_MAX_POSITION` | unset | `1048576` in `xtx-xt-1m`. `N`: the plain rope's table runs to N positions instead of `max_position_embeddings` (262,144), so one request can go past the positions the model was trained on. Below 262,144 the table is the same, so shorter contexts get the same bits. With `1048576` the model kept its retrieval and its next-token loss flat to 988k tokens ([long-context.md](qwen3.8-flash-next.md#quality-past-262144-tokens)). |

## Speculative decoding with the MTP head (Qwen3.8-Flash-Next)

The settings below are the ones a profile sets or that are off by default. This section's 9 switches that are on
by default: [options-internals.md](options-internals.md#speculative-decoding-with-the-mtp-head-qwen38-flash-next).

The checkpoint ships a multi-token-prediction head (`mtp.*`: one decoder layer with its own 512 experts). With it, a
decode step of one request verifies the head's guesses in the same forward: m rows (the last token, then m - 1
drafts), of which it keeps the matching prefix. How it works and what it costs:
[decisions.md](decisions.md#speculative-decoding-with-the-mtp-head), measurements:
[benchmarks.md](benchmarks.md#speculative-decoding-mtp-head). The profiles except `gre` turn it on (`FREETOKEN_MTP=1`,
`FREETOKEN_SPEC_VERIFY_M=4`); `rdna3/serve.sh --no-mtp` serves without it. Upstream's own speculative decoding
(`--speculative-algorithm mtp`, one GPU, no overlap scheduling; untested on RDNA3) is the other way to draft with the
head: the server refuses the two together.

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_MTP` | unset (`1` in the profiles) | `1`: load the MTP head and draft with it; its experts share the expert cache (an NVFP4 checkpoint's stacked bf16 head experts are quantized to NVFP4 at load, an EXL3 checkpoint's are read as they are). Only with `FREETOKEN_SPEC_VERIFY_M` > 1 (else a warning, and no head) and a checkpoint whose head experts are in one of those two forms (others are refused). |
| `FREETOKEN_SPEC_VERIFY_M` | `1` (`4` in the profiles) | The most rows a verify step runs (1 + drafts). With the head, `4` is the measured setting (the adaptive depth then picks 2-4 rows per request); greedy answers stay identical to plain decode with `FREETOKEN_INT8_DENSE=1`, as every profile sets (bf16 dense layers outside the GEMV table go through `F.linear`, whose sums can change with the row count) and the default fp32 GDN state (`FREETOKEN_MAMBA_SSM_DTYPE`). Without the head, `m` > 1 runs placeholder rows (a cost measurement only). |
| `FREETOKEN_SPEC_BS_MAX` | `1`; `4` in `xtx-xt`, `xtx-xt-1m`, `xtx-xt-4x262k` (`--agents N` past four with Qwen4-35B-A3B) | Verify drafts only while at most this many requests decode (at most `--cuda-graph-max-bs`, checked at start; a server started for fewer requests, `--max-running-requests` below it, verifies up to its own count). With more, steps run one row per request, the head only writes its KV (so drafts stay good when a request is alone again) and scheduling overlaps as without the head. `2` against `1` (`xtx-xt`, an earlier build): two agents at ~100k of context decode 33.6-34.4 tok/s each instead of 30.8-31.1, 2-3 short requests finish 3-4 % sooner, 1 and 4 requests take the same time; a sweep to 248k ran without an out-of-memory retry. More than 2 rows each at four requests lose (an earlier build: four requests at 4 rows each 26.3 tok/s against 35.35 without verifying), hence `FREETOKEN_SPEC_BS_DEEP=2` beside it. Greedy answers as with `1`; past 8 rows per step answers can change. `xtx-xtx` and `xt-xt` leave it unset (not measured there). |
| `FREETOKEN_SPEC_BS_DEEP` | `FREETOKEN_SPEC_BS_MAX`; `2` in `xtx-xt`, `xtx-xt-1m`, `xtx-xt-4x262k` (with Qwen4-35B-A3B the running requests' count: its step costs ~8 ms plus ~1 ms a row, see `FREETOKEN_SPEC_STEP_COSTS` in [options-internals.md](options-internals.md)) | More than 2 rows per request only while at most this many requests decode (at most `FREETOKEN_SPEC_BS_MAX`); past it, up to `FREETOKEN_SPEC_BS_MAX` requests, a step verifies 2 rows each and the head drafts one guess (1 row and no drafts if `FREETOKEN_SPEC_VERIFY_MS` has no 2). Each row of a wide step brings its own missing experts, so the second row pays where the third and fourth do not: four requests (NVFP4, `xtx-xt-4x262k`, one row count for every step) 31.3 tok/s each at 1 row, 35.2 at 2, 31.7 at 3, 30.4 at 4. `4` / `2` against `2` / `2` on `xtx-xt-4x262k`: three requests +6-9 % each, four +3-6 % greedy (-0.3 to +2.5 % at T 0.6), one request unchanged; `xtx-xt` and `xtx-xt-1m` gain at three requests too ([benchmarks.md](benchmarks.md#several-requests-and-agents-at-once-xtx-xt)). At the profile's own 1,050,000-token pool (EXL3 3.05 bpw, one run each): three requests 43.1 -> 45.9 tok/s each, four at T 0.6 38.2 -> 39.3; cold reads, decodes at 28k-130k of context and agent turns unchanged, 17 of 17 answers the same. Greedy answers the same on prompts read apart; four sent at once can differ, as between two runs without it (their prompts are read in one batch). At most 8 rows per step; a step of 3-4 requests no longer overlaps with the next one's scheduling, as a verify step must not. Two more CUDA graphs per card: ~280-380 MiB less VRAM free after the capture, the expert slots unchanged. |
| `FREETOKEN_SPARSE_LOGITS` | `0`; `1` in `xtx-xt`, `xtx-xt-1m`, `xtx-xt-4x262k` | ROCm, TP > 1, with the MTP head: a decode step's LM head keeps each rank's shard of the logits. A step whose choices need only each row's largest logits (greedy rows, or sampling from a `top_k` of at most 256; under a presence or frequency penalty each rank first penalizes its shard: [`FREETOKEN_SPARSE_PENALTIES`](options-internals.md)) all-gathers every rank's k largest (two Triton kernels a shard) instead of the whole vocabulary's logits, and a kernel merges them into the values, ids and order `torch.topk` of the whole row gives (one row: equal values by ascending index; several rows: its bitonic sort's order) and `torch.argmax`'s pick. Other steps gather the whole rows as before; the engine runs one such gather at start (the first all-gather of a process sets up RCCL's path for it, 0.9 s, which the first request's prefill paid otherwise). Bit-exact: the same greedy and sampled answers (the sampled texts identical to the whole-row path's in every run), except for a logit of exactly -0.0, +0.0 or NaN among a row's k largest (`torch.topk` orders those otherwise than `torch.argmax`, and one merge follows the latter). With `FREETOKEN_SAMPLE_KERNELS` and `FREETOKEN_LMHEAD_SPLIT` on `xtx-xt-4x262k` (and two smaller changes of the same build: the graphs' positions in one flat buffer, no GPU hashing for the disk PLE store), two runs each: EXL3 3.05 bpw one request greedy 94.1 -> 95.1 tok/s (+1.0 %), at T 0.6 95.2 -> 99.8 (+4.8 %), four requests +1.1 % / +2.5 %; NVFP4 (a 300k-token pool) 94.8 -> 96.5 (+1.8 %), at T 0.6 94.0 -> 99.3 (+5.6 %), four requests +2.1 % / +6.4 %. |
| `FREETOKEN_DRAFT_VOCAB` | `0`; `latin` in `xtx-xt`, `xtx-xt-1m`, `xtx-xt-4x262k` | The MTP head's decode drafts score part of the vocabulary instead of all of it: `latin` the tokens whose text is Latin script, punctuation or the symbols code and markdown use, and the tokenizer's added tokens (143,589 + 33 of 248,320 for Qwen3.8-Flash-Next, read from `tokenizer.json` at start); `n` the first n ids; a path, a JSON list of ids. Needs the int8 LM head (`FREETOKEN_INT8_DENSE`); the rows split over the ranks as the LM head's do, copied once at start. The verify step keeps the whole LM head, so greedy answers are the same whatever the drafts; Latin script covers 99.998 % of the tokens of the measured English and code answers and 100 % of French ones, and on them the drafts did not change: greedy and sampled answers the same (`xtx-xt-4x262k`, EXL3 29 of 29 and 12 of 12, NVFP4 25 and 12). Two pairs: EXL3 3.05 bpw one request +1.7 % greedy, +1.3 % at T 0.6, French +1.6 %, two requests +0.8 %; NVFP4 +0.8 / +1.2 / +1.0 %; four requests unchanged (one draft a step there); `xtx-xt` (the K/V in VRAM, EXL3, one pair) +1.0 % greedy, +1.5 % at T 0.6, French +1.1 %, the same answers. One card (`xtx`, a 131,072-token context, EXL3, two pairs): 63.55 / 63.42 -> 63.06 / 62.99 greedy, the same at T 0.6 and in French: off there (the step waits on the missing experts, the head is a smaller part of it). The first 98,304 ids instead (most English and code tokens): +2 % greedy but French answers 2-5 % slower, French words having ids above 160,000. The reduced head's int8 rows take VRAM the expert cache would hold: EXL3 at a 300k-token pool 12,924 -> 12,734 slots; the speeds above include it. |

## Sampling

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_FAST_TOPK_MAX` | `256` on ROCm, `0` elsewhere | When every request of the batch has a `top_k` of at most this value (the model's default is 20), the batch samples from its top-k candidates only: one `torch.topk` + one small kernel, ~0.07 ms per step, exact. Otherwise the batch takes the full-vocabulary path (below). |
| `FREETOKEN_THINK_BUDGET` | `0` (no limit) | Qwen4-35B-A3B. A thought still open after this many tokens is cut: the server ends it with a sentence saying time is up, closes it, and the model goes on to its answer or tool call in the same response (the client sees one stream; the cut thought and that sentence are in `reasoning_content`). The prompt stays cached; the thought itself is read again once (~1-2 s for 8,192 tokens after a 118k-token prompt). A request sets its own with `chat_template_kwargs.thinking_budget`. Changes what the model writes: off unless set. See [qwen4-35b.md](qwen4-35b.md#thoughts-that-never-end-tool-calls-that-repeat). |
| `FREETOKEN_THINK_LOOP` | `0` (off) | Qwen4-35B-A3B. A thought that writes the same line (30 characters or more, spaces at its ends aside) this many times is cut the way a budget cuts it, with a sentence saying it repeats itself; the model goes on to its answer or tool call in the same response. A request sets its own with `chat_template_kwargs.thinking_loop`. A thought that is not looping can repeat a line too (up to 7 times in the replays measured, a looping one 21 to 146 times): `10` leaves those alone. Changes what the model writes: off unless set. See [qwen4-35b.md](qwen4-35b.md#thoughts-that-never-end-tool-calls-that-repeat). |
| `FREETOKEN_SAMPLE_ARGS_REUSE` | `1` | A decode step whose requests sample under the same parameters as the step before reuses that step's device tensors of them (temperatures, top-k, top-p, greedy mask; read-only downstream) instead of copying them to the GPU again: four host-to-device copies fewer a sampled step. The same values: **bit-exact**. `0`: copied every step. |

On ROCm, top-k / top-p sampling never uses upstream's cooperative kernels: their multi-block rows spin on a barrier
that needs every block of a row running at once, which the cooperative launch does not give on this ROCm stack (they
hang on gfx1100), and with one block per row their top-p costs 10-60 ms per step. The full-vocabulary path takes an
exact threshold from a sort instead: 0.2 ms (1 request) to 1 ms (4 requests), the same kept set as the float64
definition, and for a given seed the same draws as upstream's kernels except when a draw lands within fp32 rounding of
a boundary between two tokens. One request without `top_k`, or with a larger one, sends its whole batch there. At a
tie on the k-th logit the top-k path keeps exactly k tokens, the sorted path keeps all the tied ones. The sorted path
is checked by kernel tests, not run on the agentic benchmark (greedy decoding and the model's default `top_k` of 20 do
not use it).

## Conversations kept in RAM

For hybrid models (attention + GatedDeltaNet, e.g. Qwen3.8-Flash-Next). When the GPU context memory is full, the least
recently used conversation parts are copied to pinned RAM instead of being dropped, and copied back when their
conversation returns. Exact: a conversation brought back gives the same greedy answer as one that never left (four
conversations checked). Checked for exactness, not on the agentic benchmark.

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_HOST_KV` | unset | `1`: enable. For several conversations that together outgrow the GPU pool, such as parallel sub-agents: a returning conversation is copied back instead of read again from scratch ([how-it-works.md](how-it-works.md#conversations-kept-in-ram)): four agents with 82-117k-token conversations, 3 turns each, got their first token in ~2 s instead of ~47 s after the first reads. No gain for a single conversation that fits the GPUs; costs the pinned RAM below. |
| `FREETOKEN_HOST_KV_TOKENS` | `262144` | RAM tier size in tokens (Qwen3.8-Flash-Next, TP=2: 4.91 + 4.59 GiB pinned for the two ranks with the MTP head, 4.64 + 4.32 without, with the snapshots below). |
| `FREETOKEN_HOST_KV_SNAPSHOTS` | `24` | GatedDeltaNet state snapshots kept in RAM (50-65 MB each at TP=2). |
| `FREETOKEN_HOST_KV_LOG` | unset | `1`: log every move to and from RAM. |

Beyond the GPU pool + the RAM tier, the least recently used conversations are dropped as upstream does.

## Scheduling

| Variable | Default | Effect |
|---|---|---|
| `FREETOKEN_DECODE_INTERLEAVE` | `0`; `8` for Qwen4-35B-A3B on `xtx-xt-4x262k` | `N`: after each prefill chunk, the requests already decoding get up to N decode steps before the next chunk. Keeps other agents moving during a long read, but measured to hurt the short prefills of agent turns: alone, keep `0`; see `FREETOKEN_DECODE_INTERLEAVE_LONG`. |
| `FREETOKEN_DECODE_INTERLEAVE_LONG` | `0`; `1` for Qwen4-35B-A3B on `xtx-xt-4x262k` (three requests writing beside a cold 105k-token read: silent 15.4 s without, 2.7 s at most with `N=8`, the read 15.7 -> 16.6 s; six tool agents' turns the same) | `1`, with `FREETOKEN_DECODE_INTERLEAVE=N`: the N decode steps follow only a chunk that leaves prompt to read (a long read), never a turn read in one chunk, so agent turns are as without it. Prefill first otherwise (upstream's policy): a request decoding while another reads a long prompt waits for the whole read. EXL3 3.05 bpw `xtx-xt-4x262k`, one request decoding while a 130k-token prompt is read cold (one run each): the read 37.7 s and the decoding request stopped for 37.6 s without it; with it its stops last at most one chunk (4.9 s) at any `N`, and the read takes `N=2` 38.2 s (+1.1 %), `N=4` 38.4 s (+1.7 %), `N=8` 38.8 s (+2.7 %), `N=16` 39.8 s (+5.5 %; `N=32` +10.8 % on an earlier build), the stream chunks reaching the decoding request during the read 58 / 81 / 126 / 212 against 34. Both answers are the same at every `N`, and the decoding request's total time too (78.2-78.6 s against 78.4). |
| `FREETOKEN_VRAM_MARGIN_MIB` | `512` on ROCm, `0` elsewhere | Once the engine is built, cap the torch allocator at the card's VRAM minus what lives outside torch then (HIP runtime, RCCL, loaded kernel modules, scratch, a desktop's buffers: the card's used VRAM is read from sysfs, since the free memory HIP reports leaves the graphics stack out) minus this margin. A prefill that reaches the cap makes the allocator release its cached blocks, or fail with a plain out-of-memory error, before the card is full: within tens of MiB of full the driver's evictions ended in GPU page faults and a hung collective ([troubleshooting.md](troubleshooting.md#a-gpu-fault-or-a-hung-collective-with-a-full-card)). The cap and the VRAM outside torch are logged at start. `0`: no cap. |
| `FREETOKEN_TOKENIZE_PREFIX_CACHE` | `32` | The tokenizer keeps the last N prompts it encoded (a few MiB each at most; agents with sub-agents hold more conversations than the server runs at once, and one more than N encodes every prompt whole again). A prompt that shares a prefix with one of them takes that prompt's tokens up to the last turn start (`<\|im_start\|>`) inside the shared part and encodes only the rest: the same tokens (a fast tokenizer encodes the text between two added tokens on its own; the split is checked on probe strings at start, else off; `tests/tokenizer/test_prefix_cache.py`). An agent turn's encode at 173k of context ~0.4 s -> 2 ms: a short turn's first token 0.93-1.03 -> 0.53-0.58 s (EXL3 `xtx-xt-4x262k`), the same answers. `0` = off. |
| `FREETOKEN_TOKENIZE_PREFIX_CHECK` | `0` | `1`: also encode every prompt whole, log a mismatch and keep the whole encoding (validation). |
| `FREETOKEN_TRITON_FAST_LAUNCH` | `1` | A Triton launch skips Triton's per-launch Python (the binder specializing every argument, the cache key, the launch metadata and two empty launch hooks): the kernel compiled for a launch is kept under a key computed from what that specialization reads (each tensor's dtype, 16-byte alignment and storage under 2 GiB; each integer's 1 / multiple of 16 / width; the constexprs and options), and later launches with the same key call its launcher directly. The same compiled kernel with the same arguments: **bit-exact** by construction (`tests/kernels/test_triton_fast_launch.py`). A launch took ~18 us of host time in isolation (~10 us this way) and ~50 us in the server, and a short agent turn launches ~1,550: EXL3 one-word turns 0.235 -> 0.214 s on `xtx-xt-4x262k`, NVFP4 (PCIe-bound) 0.260 -> 0.255 s. A launch hook (a profiler), a pre-run hook, an argument type the key does not cover, or a Triton other than 3.8.0 takes Triton's path (no `Triton launches: fast path` line in the log then). `check`: also runs Triton's binder at every launch and raises if it would pick another kernel (validation). `0`: Triton's path. |
| `FREETOKEN_MLOCK` | `1` | Lock the process's memory once the model is loaded (`mlockall`, current and future pages, on fault), so that with `vm.compact_unevictable_allowed=0` the kernel's memory compaction leaves the pages the GPU driver maps alone; each move stopped the GPU queues for seconds ([troubleshooting.md](troubleshooting.md#long-pauses-in-the-middle-of-a-run)). Skipped, with a log line, under a finite `RLIMIT_MEMLOCK`. `0`: off. |
| `FREETOKEN_STOP_GRACE_S` | `5` | A stopping server (SIGTERM, `docker stop`, a service stop) lets its open streams run this many seconds, then cancels them and stops. `0`: no limit (uvicorn's own default), a stop then waits for every answer in progress: a SIGTERM 10 s into a 6,000-token streamed answer stopped the container 53.9 s later, past systemd's 30 s here (which then kills the `docker run` client, leaves the container stopping and fails the next start on its name); with 5 s, 16.5 s (EXL3, a 300k-token pool) and 19.1 s (the launcher's pool), the stream cut. |

## Diagnostics (off by default)

| Variable | Effect |
|---|---|
| `FT_STATS_EVERY=N` | Every N graph-replayed decode steps, log the host step period vs the GPU time of the forward. |
| `FT_MOE_STATS=1` | With `FT_STATS_EVERY`: also the expert-cache miss counters. |
| `FT_PROF_STEPS=N`, `FT_PROF_START=S` | torch.profiler over N decode steps from step S; tables and a chrome trace in `FT_PROF_DIR`. |
| `FREETOKEN_DUMP_PROMPT_TOPK=<dir>` | Tests only: rank 0 saves the top-40 log-probabilities and the input ids of every prefill chunk to `<dir>/prompt-<n>.pt` (teacher-forced comparisons; send raw completions, a chat user turn mostly measures `<\|im_end\|>`). Needs `FREETOKEN_MTP=0`; at 1M of context, `--max-prefill-length 4096`. |
| `FT_PROF_EAGER=1` | Also profile eager decode (run with `--cuda-graph-max-bs 0`): ROCm's profiler does not see kernels replayed from a CUDA graph. |
| `FT_PROF_STACK=1` | With `FT_PROF_STEPS`: also record Python stacks and input shapes; the chrome trace then ties each kernel to the line that launched it (ops by input shape in `rank<r>_ops_by_shape.txt`). |
| `FREETOKEN_SPEC_TIMING=N` | Every N decode steps, the GPU and host time of each phase (forward, verify, MTP head, draft chain) per (requests, rows); one stream sync per report. |
| `FREETOKEN_SPEC_STALL_MS` | `500`; with `FREETOKEN_SPEC_TIMING`, every decode step whose GPU or host time, or distance to the previous step, exceeds it is logged on its own with its phases and the time of day (every rank): to catch the occasional stall. |
| `FREETOKEN_PLE_FILL_TIMING=N` | Every N decode steps, the host's wait for the step's tokens and the PLE disk fill time after it (the GPU idles through the fill when stream memops are unavailable). |

`FT_PROF_DIR` defaults to `./ftprof`, i.e. `/opt/FreeToken/ftprof` inside the container, which is lost when the
container stops: set `FT_PROF_DIR=/root/.cache/freetoken-rdna3/ftprof` to keep it in the kernel-cache volume, or
`docker cp` it out first.

## PyTorch TunableOp

Not used: tuning the dense GEMMs of the 16k-token prefill chunks gained 1.5-1.7 % on those GEMMs and < 0.2 % on
prompt reading ([journey.md](journey.md#17-dropped-along-the-way)). Never enable tuning in service
(`PYTORCH_TUNABLEOP_TUNING=1`): each new prompt length would be tuned on the spot (16 s prefills).

## Container settings the engine does not check

`PYTORCH_ALLOC_CONF=expandable_segments:True` and `OMP_WAIT_POLICY=PASSIVE` (set by `serve.sh`; the engine also turns
expandable segments on by itself when neither `PYTORCH_ALLOC_CONF` nor `PYTORCH_CUDA_ALLOC_CONF` is set; without expandable
segments the allocator's cache filled the free VRAM and every 14-16k-token prefill chunk past ~26k of context failed
once and retried after emptying it, with or without the MTP head and with a larger margin too), an explicit
`HIP_VISIBLE_DEVICES` (rank 0 first), `--ulimit memlock=-1` (pinned RAM for the experts and the RAM tier) and
`--ipc=host` (shared memory between the two ranks). `TVM_FFI_CACHE_DIR` (set by the image and `serve.sh`) keeps the JIT
modules in the per-image cache volume: without it they are rebuilt at every start (first request ~10 s instead of
1.3-1.9 s).
