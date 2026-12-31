# Profiles: where the settings come from

You start a model, not a profile:

```bash
rdna3/serve.sh --model DIR                             # the machine's cards, the default context
rdna3/serve.sh --model DIR --agents 2 --ctx 500000     # two concurrent requests of 500,000 tokens each
rdna3/serve.sh --model DIR --gpus 1                    # one card, by its number in rdna3/serve.sh --list-gpus
```

`rdna3/serve.sh` picks the settings from four things: the model, the cards, how many requests run at once (`--agents`)
and how long each can be (`--ctx`). They live in `rdna3/profiles/`, one file per model family and number of cards;
`--dry-run` prints the `docker run` command they give, and `rdna3/ui.py` offers the same choices on a local web page.

| File | Serves | On |
|---|---|---|
| `one-card.env` | Qwen3.8-Flash-Next, Qwen4-35B-A3B | one card |
| `two-cards.env` | Qwen3.8-Flash-Next, Qwen4-35B-A3B | two cards |
| `mistral5-nano-one-card.env` | Mistral 5 Nano ([its page](mistral5-nano.md)) | one card |
| `mistral5-nano-two-cards.env` | Mistral 5 Nano | two cards |
| `names.txt` | names for fixed setups ([below](#names)) | |

ERNIE 5.5 Flash Preview has a server of its own and a file per setup, started by its name ([ernie55.md](ernie55.md)).

What `serve.sh` decides by itself:

| | Without an option | With one |
|---|---|---|
| the cards | the two largest with 16 GB or more, or the only one | `--gpus 1`, or `--gpus 1,0` (rank 0, the larger one, first) |
| the context | 262,144 tokens on two cards, 131,072 on one | `--ctx N`, as far as the model goes |
| requests at once | four sharing one context on two cards, one on one card | `--agents N`: N with a full context each |
| the place of the K/V | VRAM up to 262,144 tokens in all, host RAM past that ([long-context.md](long-context.md)) | follows `--agents` x `--ctx` |
| the positions | the checkpoint's own | past them, its rope table is extended (a note says so) |

## File format

```bash
GPUS=2                  # how many cards the file is for (the engine's --tp-size)
CTX=262144              # context of one request (--ctx replaces it): --max-seq-len-override
REQUESTS=4              # requests at once (--agents replaces it): --max-running-requests, --cuda-graph-max-bs
MEMORY=110g             # the container's RAM limit (--memory replaces it; it follows the RAM with --agents)
MEMORY_RATIO=0.80       # share of the free VRAM the engine plans on: --memory-ratio
PREFILL=16384           # tokens of a prompt chunk: --max-prefill-length
FREETOKEN_...=...       # any other KEY=value line is an environment variable of the container
FT_ARGS="..."           # other flags passed to `ft serve`

[ram]                   # the lines below replace those above when the K/V is in host RAM
MEMORY_RATIO=0.81
EXL3_RATIO=0.78         # --memory-ratio for an EXL3 checkpoint on two cards (default 0.77)
FREETOKEN_HOST_KV_TOKENS=   # nothing after the = : the setting is removed
```

The first lines always apply. A `[section]` applies when each of its words does, and a later line replaces an earlier one:

| Word | When |
|---|---|
| `ram` | the K/V is in host RAM |
| `several` | more than one request at once |
| `even` / `uneven` | two cards with the same VRAM / with different VRAM |
| `16gib` | one card under 20 GB |
| `35b` | Qwen4-35B-A3B |

`REQUESTS` as a value stands for the number of requests at once. `TESTED=0` marks settings nobody measured:
`serve.sh` says so at start. A comment may follow a value on the same line.

## Names

A name is a fixed setup, for a script or to compare with the measurements: `rdna3/serve.sh xtx-xt --model DIR`. The pages
of measurements call each setup by its name. Options apply to a name as they do without one (`xtx-xt --agents 2`).

| Name | Cards | Context | Requests at once | The same without a name, on those cards |
|---|---|---:|---:|---|
| `xtx`, `xt` | RX 7900 XTX; RX 7900 XT | 131,072 | 1 | nothing to add (`--gpus N` beside another card) |
| `xtx-4req`, `xt-4req` | the same | 131,072, shared | 4 | none: `--agents 4` gives each its own context |
| `gre` *(estimated)* | RX 7900 GRE 16 GB | 65,536 | 1 | nothing to add |
| `xtx-xt` | RX 7900 XTX + XT | 262,144, shared | 4 | nothing to add |
| `xtx-xtx`, `xt-xt` *(estimated)* | two XTX; two XT | 262,144, shared | 4 | nothing to add |
| `xtx-xt-4x262k` | RX 7900 XTX + XT | 262,144 each | 4 | `--agents 4` |
| `xtx-xt-1m` | RX 7900 XTX + XT | 1,000,000, shared | 4 | `--ctx 1000000`, with the settings of [the K/V in RAM](#the-kv-in-host-ram-ram) |
| `mistral5-nano-xtx`, `mistral5-nano-xt` | RX 7900 XTX; RX 7900 XT | 131,072 | 1 | nothing to add |
| `mistral5-nano-xtx-xt` | RX 7900 XTX + XT | 262,144, shared | 4 | nothing to add |
| `mistral5-nano-xtx-xt-4x262k` | RX 7900 XTX + XT | 262,144 each | 4 | `--agents 4` |
| `mistral5-nano-xtx-xt-1m` | RX 7900 XTX + XT | 1,048,576, shared | 4 | `--ctx 1048576` |

A name picks its cards by VRAM: `xt` takes the smallest card with at least 20 GiB, `xtx` the smallest with 24 GiB, so a
machine with both keeps the other card free. In `names.txt` a line holds the name, its settings file, the VRAM of each
card, then the values that replace the file's: add a line for a setup of your own; it shows up in
`rdna3/serve.sh --list`.

Their speeds: [benchmarks.md](benchmarks.md) (Qwen3.8-Flash-Next), [qwen4-35b.md](qwen4-35b.md),
[mistral5-nano.md](mistral5-nano.md).

## Two cards, tensor parallel (`two-cards.env`)

Measured on an RX 7900 XTX + RX 7900 XT with Qwen3.8-Flash-Next.

| Setting | Value | Why |
|---|---|---|
| `--tp-size 2` | | every layer is split over both cards, which work at the same time |
| `FREETOKEN_TP_SPLIT` | `0.55` | the XTX (rank 0) takes 55 % of the split work: it has more VRAM and ~14 % more compute. Measured optimum; 57.5 % and 60 % overload it during prefill |
| `FREETOKEN_TP_ALLOW_IMBALANCE` | `1` | plan memory on the smaller card (upstream refuses ranks whose free memory differs by more than 2 GiB) |
| `FREETOKEN_INT8_DENSE` | `1` | dense layers in int8 (weights only, routers stay bf16): +28 % decode, frees ~2.4 GiB per card for the expert cache; lossy, agent-validated |
| `FREETOKEN_HOST_ALLREDUCE` | `1` | small all-reduces through shared host memory instead of RCCL's proxies (no GPU peer-to-peer here): +2.5-4.8 % decode, bit-exact |
| `FREETOKEN_DMA_ALLREDUCE` | `1` | a prefill's all-reduces of 20 MiB or more through shared host memory too, moved by the copy engines instead of RCCL's kernels: ~1.5x faster alone, no CU held meanwhile, bit-exact ([options.md](options.md#two-or-more-gpus)) |
| `FREETOKEN_NVFP4_PREFILL_TUNED` / `_DECODE_TUNED` | `1` | expert GEMM tiles swept on these cards for this model (the decode ones for this split's shapes), bit-exact against the default tiles |
| `FREETOKEN_NVFP4_PREFILL_BLOCK` | `8192` | the NVFP4 prefill MoE 8192 tokens at a time instead of 4096: cold reads +7.9 %, the same bits; 16384 left the XT 0.65 GiB of VRAM at the peak of a 255k-token read ([options.md](options.md)) |
| `FREETOKEN_HOST_KV` | `1` | conversations evicted from the GPUs go to RAM (9.5 GiB locked) and come back in ~2 s; exact |
| `FREETOKEN_MTP` / `FREETOKEN_SPEC_VERIFY_M` | `1` / `4` | the checkpoint's MTP head drafts up to 3 tokens a step for a request decoding alone (up to four at once, 2 rows each past two: `FREETOKEN_SPEC_BS_MAX=4`, `FREETOKEN_SPEC_BS_DEEP=2`): +46 % decode (+14 % on one card), greedy answers unchanged; `rdna3/serve.sh --no-mtp` turns it off ([limits.md](limits.md#speculative-decoding-mtp)) |
| `FREETOKEN_SPARSE_LOGITS` / `FREETOKEN_LMHEAD_SPLIT` | `1` / `1` | a decode step's sampling needs each row's top-k only: the cards exchange their k largest logits instead of the whole vocabulary's, the draw runs in one kernel, and the LM head's rows follow the 0.55 split; the same greedy and sampled answers. One request: EXL3 3.05 bpw greedy +1.6 %, at T 0.6 +4.9 %; NVFP4 +2.6 % and +3.2 % (one run each, with the same build's flat graph positions and skipped PLE hashing; with the K/V in RAM: [options.md](options.md)) |
| `--moe-strategy offload --moe-cache-auto` | | experts live in RAM; every byte of VRAM left after the dense weights and the KV is an expert cache (7.5k of the 24,576 experts, on each card; 10.4k with EXL3 3.05 bpw) |
| `--expert-load parallel` | | reads the expert files into RAM with parallel readers; `auto` (the engine's default) does the same but falls back to a slower serial read when free RAM is short: use `auto` on a machine with little RAM to spare |
| `--quant-backend moe.nvfp4=triton` | | the Triton NVFP4 expert kernels (the other backends need NVIDIA hardware) |
| `--ple-backend disk` | | the 51 GB n-gram embedding tables are read from the checkpoint files on demand |
| `--max-running-requests 4 --cuda-graph-max-bs 4` (`REQUESTS`) | | up to 4 requests decoded together (1 / 2 / 3 / 4 greedy answers sent at once finish in 3.6 / 5.9 / 8.4-8.6 / 10.1 s) |
| `--default-temperature 0.6` | | added by `rdna3/serve.sh` to every setup: requests that send no temperature get 0.6 instead of the checkpoint's 1.0 (`-- --default-temperature T` changes it) |
| `--max-prefill-length 16384` (`PREFILL`) | | 16k-token prompt chunks: each chunk streams every expert once (chunks of up to 1280 tokens, 2400 with NVFP4 experts, read only their routed experts through the cache), so bigger chunks read long prompts faster (an 8.4k prompt in 4.3 s instead of 5.5 s with 4k chunks, in the A/B that chose them) |
| `--memory-ratio 0.80` (`MEMORY_RATIO`) | | VRAM budget; 0.80 leaves the headroom 16k chunks need on the 20 GB card |
| `--moe-prefill-hit-d2d` | | in a chunk that streams whole layers (over 1280 tokens, 2400 with NVFP4 experts), experts already cached on the GPU are copied on the GPU instead of crossing PCIe again |
| `--disable-pynccl` | | ROCm uses RCCL through torch.distributed |
| `--tool-call-parser qwen3_coder --reasoning-parser qwen3` | | tool calls and thinking in the model's format |
| context | 262,144 | Qwen3.8-Flash-Next's native maximum (Qwen4-35B-A3B reads 1,048,576 positions: [qwen4-35b.md](qwen4-35b.md#contexts-and-concurrent-requests)); a longer prompt than `--ctx` is refused (`context_length_exceeded`). A 259,728-token prompt reads in 121.9 / 116.7 s (NVFP4 / EXL3 3.05 bpw) and is answered at 75.8 / 71.3 tok/s. The K/V of the last 12k tokens (250,000 -> 262,144) costs 134-152 expert slots per card (1.5-1.9 %) and 0.2-1.7 % of agent-turn decode, the same answers: `--ctx 250000` takes them back if you never need the full context |

With several requests, each one's decode is computed row by row as if it were alone; prompts prefilled in the same
batch can differ at rounding level. The 4-request setting, the tuned decode tiles and the RAM tier are checked for
exactness, not on the agentic benchmark ([benchmarks.md](benchmarks.md#precision)).

RAM: 85 GiB while serving, all of it locked (~63 GiB of experts, 9.5 GiB for the RAM tier, 2.2 GiB for the GatedDeltaNet states of the cached conversations, 1.2 GiB for the input embedding and the PLE row cache, the rest the two processes); 63 GiB with the EXL3 3.05 bpw checkpoint.

With an EXL3 checkpoint
([how-it-works.md](how-it-works.md#exl3-checkpoints)) the same settings apply: the
experts go through the EXL3 kernels (the start log says `MoE experts: exl3 via triton`), so `--quant-backend
moe.nvfp4=triton` and the `FREETOKEN_NVFP4_*_TUNED` tiles do nothing; the split rounds to whole 128-wide blocks (384 /
256, i.e. 60 / 40, which NVFP4 avoids; the EXL3 numbers are measured at it); the n-gram tables take 33 GB (3.05 bpw)
instead of 51. On two cards `serve.sh` lowers `--memory-ratio` to 0.77 (`EXL3_RATIO` replaces it:
0.78 with the K/V in RAM): the card holding the
384-wide slice bounds the expert cache, and at 0.80 the 7900 XTX peaked 200 MiB under full VRAM
([journey.md](journey.md#16-exl3-checkpoints-2026-10-04)); `-- --memory-ratio X` overrides it.


## The K/V in host RAM (`[ram]`)

Past 262,144 tokens in all, or with the names `xtx-xt-4x262k` and `xtx-xt-1m`, the attention K/V lives in pinned host
RAM instead of VRAM, so the pool of tokens the requests share is no longer bounded by VRAM. What differs on two cards:

| Setting | Value | Why |
|---|---|---|
| the pool | `--agents` x (`--ctx` + 356), or one `--ctx` without `--agents` | what every request shares: a full context each, and the decode's spare page per request |
| `FREETOKEN_QSA_KV_HOST` | `1` | the K/V in RAM, 14,144 bytes per token on each card for Qwen3.8-Flash-Next (6.9 GiB per 262k request on two cards) |
| `FREETOKEN_HOST_KV` | `0` | no RAM tier: the pool already lives in RAM |
| `FREETOKEN_ROPE_MAX_POSITION` | `1048576` past the positions the checkpoint declares | Qwen3.8-Flash-Next past the 262,144 it was trained on (the same rope below them) |
| `MEMORY` | `104g`, more when `--agents` needs it | the container's RAM limit |
| `FREETOKEN_GDN_SNAP_HOST` | `1` | as with the K/V in VRAM: the GatedDeltaNet states no request is running on live in mapped RAM (2.2 GiB for four requests), their VRAM holds experts (NVFP4, 3 contexts: 10,052 slots instead of 9,246, +3.5 % for one request, +7.6 % for three; EXL3 3.05 bpw, 4 contexts: 12,806 instead of 11,647, +2.2 % and +5.7 %; [journey.md](journey.md#51-the-gateddeltanet-states-the-saved-ones-in-ram-and-which-one-the-cache-gives-up-2026-11-12)) |
| `--memory-ratio` (`MEMORY_RATIO`) | 0.81 | gives the expert cache the VRAM a verify step's rollback states do not take (NVFP4, 3 contexts: 9,246 slots instead of 9,077 at 0.80, +1.2 % for one request, +2.8 % for three; [journey.md](journey.md#50-pytorch-215-tried-a-decode-step-at-three-requests-the-vram-beside-the-expert-cache-2026-11-11)) |
| `EXL3_RATIO` | 0.78 | the same for an EXL3 checkpoint, whose ratio `serve.sh` sets (3.05 bpw, 4 contexts: 11,647 slots instead of 11,437, +1.3 % for one request, +1.9 % for four) |

The name `xtx-xt-1m` keeps the settings its runs were measured with: `--memory-ratio` 0.80 (0.77 with EXL3) and
4096-token NVFP4 prefill blocks.

Measured with EXL3 3.05 bpw (four contexts of 262,144: 82 GiB of RAM locked; one of 1,000,000: ~80 GiB by
`rdna3/serve.sh --check`'s count) and with NVFP4 and three contexts (97 GiB; four do not fit 128 GB). Prompts are read a
little faster than with the K/V in VRAM (more expert slots). How it works and what it costs:
[long-context.md](long-context.md); what each model holds: [Qwen4-35B-A3B](qwen4-35b.md#contexts-and-concurrent-requests),
[Qwen3.8-Flash-Next](qwen3.8-flash-next.md#contexts-and-concurrent-requests),
[Mistral 5 Nano](mistral5-nano.md#running-it); how to count your RAM: [limits.md](limits.md#how-much-ram-do-i-need).

**On one card** the K/V moves to RAM the same way (`--gpus 1 --agents 4`): not measured.

**Qwen4-35B-A3B on an uneven pair** (`[uneven 35b]`): every running request verifies drafts at full depth, the rows of
a step chosen from its measured times (`FREETOKEN_SPEC_STEP_COSTS`), a long read leaves decode steps to the requests
that write (`FREETOKEN_DECODE_INTERLEAVE`), and its decode steps and prompts run in fused kernels written for gfx11
(`FREETOKEN_INT8_WMMA`, `_NVFP4_GROUPED`, `_MOE_FRONT`, `_HC_CHAIN`, `_GDN_STEP`, `_QSA_NATIVE`, `_NVFP4_PROMPT`:
[options.md](options.md)): [qwen4-35b.md](qwen4-35b.md#several-requests-at-once). Its prompts take fewer launches
(`_GDN_PROMPT`, `_INT8_WMMA_MAX`), blocks of 2,048 rows in the hyper-connections (`_HC_BLOCK`) and the copy engines for
the smaller exchanges between the cards (`_DMA_ALLREDUCE_MIN_KB`, `_SMALL_KB`:
[options-internals.md](options-internals.md#qwen38-flash-next-specifics)).

## One card (`one-card.env`)

Measured on an RX 7900 XTX and on an RX 7900 XT, each alone.

Same settings minus the two-card ones (split, imbalance, host all-reduce, 4 requests and the verify of several at once,
the 8192-token prefill blocks). `FREETOKEN_NVFP4_DECODE_TUNED`
stays set but its table has no one-card shapes: it only logs a note. Qwen3.8-Flash-Next's MTP head gains less on one card (+14 %: its
verify steps mostly stay at 2 rows, the extra rows' missing experts crossing PCIe). Plus:

| Setting | Value | Why |
|---|---|---|
| `--tp-size 1` | | one card |
| `--max-running-requests 1` (`REQUESTS`) | | the GDN state of 4 requests would take ~2 GiB more at TP=1 (estimated); `--agents N` past one runs four or more |
| `--max-prefill-length 8192` (`PREFILL`) | | with 16k chunks a single card runs out of working memory: a 60k-token prompt took 166 s and decode fell to 1.9 tok/s |
| `FREETOKEN_HOST_KV_TOKENS` / `_SNAPSHOTS` | `131072` / `16` | the RAM tier sized to the context (~5 GiB locked, estimated) |
| `FREETOKEN_GDN_SNAP_HOST` | `1` | as on two cards: the saved GatedDeltaNet states in mapped RAM (7 of 110 MiB, 0.8 GiB), their VRAM as expert slots (NVFP4: `xtx` 4,228 instead of 3,937, +4.1 % greedy and +5.0 % at T 0.6; `xt` 2,992 instead of 2,701, +6.3 % and +7.1 %) |
| context | 131,072 | the faster setting, not a limit: `--ctx 262144` serves the full context on either card, its K/V taking VRAM from the expert cache (decode 13-25 % slower with Qwen3.8-Flash-Next, 4-22 % with Qwen4-35B-A3B: [benchmarks.md](benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)) |

RAM: ~74 GiB while serving, locked (EXL3 3.05 bpw: ~53 GiB).

**Qwen4-35B-A3B on one card** (`[35b]`): the fused kernels of the two cards, for prompts and for decode steps
(`FREETOKEN_QSA_NATIVE=3`, `FREETOKEN_NVFP4_PROMPT=1`, `FREETOKEN_GDN_STEP=1`, `FREETOKEN_MOE_FRONT=1`,
`FREETOKEN_HC_CHAIN=1`, `FREETOKEN_NVFP4_GROUPED=1`, `FREETOKEN_INT8_WMMA=5`), their settings for prompts that do not
concern an exchange (`FREETOKEN_GDN_PROMPT=1`, `FREETOKEN_GDN_WMMA=1`, `FREETOKEN_INT8_WMMA_MAX=512`, `FREETOKEN_HC_BLOCK=2048`,
`FREETOKEN_HC_PROMPT=1`), up to 5
drafts a request (`FREETOKEN_SPEC_VERIFY_M=6` with this card count's own `FREETOKEN_SPEC_STEP_COSTS`) drawn from the
candidates (`FREETOKEN_SPARSE_LOGITS=1`) and scored over the Latin-script tokens (`FREETOKEN_DRAFT_VOCAB=latin`), the
expert cache filled at the start (`FREETOKEN_MOE_WARM_PART=1`: the first answers after a start only) and the n-gram table
in RAM where it fits (`FREETOKEN_PLE_RAM=1`). The cache holds 81 % of the experts on the XTX, 64 % on the XT, and once a conversation
runs a decode step misses only a few of its several hundred: the missing ones no longer set the speed. A new prompt still reads
every missing expert across PCIe, so prompts of every length read their experts through the cache, the next layer's copied ahead
(`FREETOKEN_PREFILL_CACHED_MAX=8192`, `FREETOKEN_PROMPT_PLAN=1`), and `MEMORY_RATIO` is 0.87 instead of 0.80: a prefill chunk of 8,192
tokens peaks at 0.75 GiB, and what 0.80 left beside it holds experts. At 0.90 the XT without `--vision` keeps 664 MiB for a prompt and reads it by
1,024 tokens, at half the speed. When another program takes VRAM, the prefill chunks shrink. Time to the first token of a new
prompt, ms, the servers of the names `xtx-4req` and `xt-4req`, each alone:

| tokens | 64 | 140 | 370 | 1,120 | 1,950 | 2,580 | 4,050 | 8,170 | 19,750 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RX 7900 XTX | 85 | 114 | 150 | 201 | 274 | 336 | 484 | 965 | 2,395 |
| RX 7900 XT | 116 | 159 | 204 | 256 | 335 | 408 | 580 | 1,145 | 2,869 |

The one-card settings were measured for speed, not run on the agentic benchmark.

### Qwen4-35B-A3B, one server a card

For many short requests (a prompt of 1,000 to 2,000 tokens, an answer under 100), two servers of one card each do more than one
server on both. Give each the other's address, so that neither waits while the other has a queue:

```bash
rdna3/serve.sh xtx-4req --model DIR --gpus 1 --port 1944 --name qwen-a --memory 60g --vision -- --peer http://127.0.0.1:1946
rdna3/serve.sh xt-4req  --model DIR --gpus 0 --port 1946 --name qwen-b --memory 60g --vision -- --peer http://127.0.0.1:1944
```

A client may send to both or to one only: a request that finds four others in a server goes to the other one when that one has
fewer. Eight requests in flight, ~1,300 tokens read and 60 to 75 written each, requests a second:

| | with a picture | text |
|---|---:|---:|
| one server on both cards, `--agents 6` | 3.59 | 4.32 |
| two servers | 4.1 | 4.9 |

The four requests of a server share its context. Conversations are better served by one server on both cards: a request alone writes
276-334 tok/s there, against 204-245 on the XTX and 168-185 on the XT.

**Four requests on one card** (`--agents 4`, or the names `xtx-4req` and `xt-4req`, whose four requests share one context
of 131,072 tokens): MTP drafts for all four (`FREETOKEN_SPEC_BS_MAX=4 FREETOKEN_SPEC_BS_DEEP=4`). Measured with those
names on the Qwen4-35B-A3B NVFP4 uncensored checkpoint with vision, a workload of 50 videos: two independent servers, one
per card, processed them in 24.9-25.7 s together (1.95 videos/s), against 1.20-1.21 for one server on both cards with
`--agents 6`.

## Cards nobody measured

The settings for other cards are derived from the measured ones and from the memory plans the engine logged on them;
`serve.sh` prints a note when you start on such cards. Please send your numbers ([CONTRIBUTING](../../CONTRIBUTING.md)).

- **Two cards with the same VRAM** (`[even]`; two RX 7900 XTX, two XT): an even split, the NVFP4 prefill MoE 4096 tokens
  at a time and drafts verified for one request at a time. Two XTX plan on 24 GB each instead of the XT's 20, each
  holding half of every expert: more cached experts than the XTX + XT's 7.5k, so decode should be at least as fast. Two
  XT hold slightly fewer (~6.5k, estimate): expect a little below. The tuned NVFP4 decode tiles are keyed to the 0.55
  split, so the even split's shapes use default tiles. An EXL3 checkpoint cannot take the even split (its expert slices
  must be whole 128-wide blocks, five in all): `serve.sh` adds `FREETOKEN_TP_SPLIT=0.6` for it (3 blocks on rank 0, 2 on
  rank 1) and `FREETOKEN_TP_SPLIT_DENSE=0.4`, which puts the larger part of the other layers on rank 1: the expert cache
  is planned on rank 0's memory, and rank 1 keeps VRAM the cache cannot use. Reported from two RX 7900 XTX on Gen4 x8
  links with EXL3 3.05 bpw: 11,106 expert slots, decode 101.7 tok/s (median of 7 runs of `quick_bench.py`), an 8.3k-token
  cold read in 2.57-2.67 s; `FREETOKEN_TP_SPLIT_DENSE=0.4` gave +7 % decode against the `0.6` alone
  ([options.md](options.md), with `FREETOKEN_ATTN_RANK`, which measured slower there).
- **One card with 16 GB** (`[16gib]`; RX 7900 GRE): from the XT's plan (int8 dense weights 5.7 GiB, K/V 3.1 GiB at 131k
  tokens, 20 % headroom) it keeps only ~3-4 GiB for the expert cache (4-7 % of Qwen3.8-Flash-Next's experts, most
  expert reads cross PCIe), with 576 GB/s of VRAM bandwidth instead of 800: ~20 tok/s at best. It starts at 65,536 tokens
  of context with 4k prefill chunks; raise `--ctx` only after checking the free memory printed at start-up.
- **Another unequal pair** gets the XTX + XT's settings. Set `FREETOKEN_TP_SPLIT` to about rank 0's share of the total
  VRAM, then try +/-2.5 %; `11:9` style weights also work (an EXL3 checkpoint moves in steps of 128 of the 640-wide
  intermediate, 20 %). Other splits than 0.55 use the default NVFP4 decode tiles (a log line names each untuned shape
  once).
- **Other RDNA3 cards**: the RX 7800 XT (16 GB, gfx1101) needs its own image (`--build-arg GPU_ARCH=gfx1101`); the
  7700 XT (12 GB, gfx1101) and 7600 (8 GB, gfx1102) have less VRAM than any of these settings plan for.
- **Less RAM**: `--low-ram` sets a 64 GB machine up for the EXL3 3.05 bpw checkpoint, and `--max-ram GIB` keeps a server
  within a figure of yours or refuses to start it: [limits.md](limits.md#can-it-run-with-64-gb-of-ram).

`FREETOKEN_TP_ALLOW_IMBALANCE=1` stays set on every pair: upstream refuses ranks whose free memory differs by more than
2 GiB, which happens as soon as one card drives a display.

What each setting costs in RAM and VRAM is summed up in
[options.md](options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram). Every environment variable in these files is
explained in [options.md](options.md); the `ft serve` flags in the tables above and in upstream's
[CLI reference](../cli.md).
