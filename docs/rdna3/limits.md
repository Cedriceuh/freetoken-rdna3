# Limits and FAQ

## How much RAM do I need?

The server locks the RAM it uses: nothing of it can be swapped or given back while it runs. The system, the desktop and
your other programs live in what is left. The rule `rdna3/serve.sh --check` applies, from the reference machine (125.7
GiB as Linux reports it, a desktop on):

**what the server locks + ~3 GiB it grows by in use + ~30 GiB for everything else <= your RAM (`free -g`)**

- With ~31 GiB left beside it after the start (NVFP4, three requests of 262k in RAM), it served 751 requests with
  16 GB still free.
- With ~29 GiB left and 13-15 GiB of other programs beside the desktop, the host ran out of memory
  ([journey.md](journey.md#30-a-rank-killed-by-the-hosts-oom-killer-2026-10-17)); with ~25 GiB left (four
  requests, 100.3 GiB locked) and benchmark tools running beside it, too.

So between 25 and 30 GiB left, a setup only fits with little else running; below 25 it does not. A machine without a
desktop needs less (untested). `rdna3/serve.sh --check` does this arithmetic for your machine (with `--model DIR`,
for your checkpoint) and gives the command for what fits; `serve.sh` warns at start when a server would not fit.

What the server locks after its start ([how these figures are taken](#how-the-ram-figures-are-taken)):

| | NVFP4 | EXL3 3.05 bpw |
|---|---:|---:|
| two cards, the K/V in VRAM | 85 GiB | 63 GiB |
| one card | 74 GiB | 53 GiB |

Qwen4-35B-A3B NVFP4 locks 32 GiB on two cards, 26 GiB on one and 47 GiB with four requests of 262k
([every layout](qwen4-35b.md#contexts-and-concurrent-requests)), and its n-gram table takes 19 GiB more where 30 GiB stay
free beside it. Mistral 5 Nano locks 52 GiB on two
cards, 49 GiB on one and 61 GiB with four requests of 262k ([its layouts](mistral5-nano.md#running-it)). The rest
of this section is Qwen3.8-Flash-Next's ([its layouts](qwen3.8-flash-next.md#contexts-and-concurrent-requests)). What each option
adds or frees: [options.md](options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram).

1.2 GiB of each is the input embedding kept in RAM rather than VRAM (`FREETOKEN_EMBED_HOST`) and a RAM cache of the PLE
rows prefills read (`FREETOKEN_PLE_ROW_CACHE_ROWS`): +1.18 GiB measured on `xtx-xt` with NVFP4, +1.19 GiB on one card
with EXL3 3.05 bpw. On two cards 2.2 GiB more are the GatedDeltaNet states of the conversations in the prefix cache, kept in RAM
rather than VRAM (`FREETOKEN_GDN_SNAP_HOST`, 20 states of 108 MiB over the two cards: 84.9 -> 87.1 GiB measured on
`xtx-xt` with NVFP4), and on one card 0.8 GiB (7 states of 110 MiB); `--low-ram` leaves them in VRAM.

Where it goes: the experts first (the engine keeps **every** expert in pinned RAM, each rank its own share of each one,
and the GPUs cache the most used ones: ~63 GiB in NVFP4, ~43 GiB in EXL3 3.05 bpw), then the RAM tier that keeps
conversations pushed off the GPUs (9.5 GiB on two cards, ~5 GiB on one; `FREETOKEN_HOST_KV=0` removes it), and a few GiB
for the processes. The n-gram tables (51 GB; 33 GB in EXL3 3.05 bpw) stay on disk, read with direct I/O (no page cache).
Two identical cards should lock about what the XTX + XT do, a 16 GB card ~70 GiB (estimates).

**Past 262,144 tokens in all** (`--agents`, a longer `--ctx`), the attention K/V moves to RAM in place of the RAM tier,
14,144 bytes per token on each card, so **6.9 GiB per request of 262k** on two cards and 26 GiB for 1M tokens
(estimates within 2 GiB of the measured layouts). On the 125.7 GiB reference machine:

- EXL3 3.05 bpw: 63 - 9.5 + 4 x 6.9 = ~81 GiB for four requests of 262k (81.7 measured): ~44 GiB left, fits.
- NVFP4: two requests of 262k, ~90 GiB: fits. Three, ~97 GiB (97.0 measured after the start, 97.6 after a first long
  read): fits with little else running (`--agents 3`). Four, ~104 GiB: does not.

**A limit of your own**: `--max-ram GIB` refuses a setup that would not fit in it and limits the container to it. Lower
than usual, it keeps room for other programs; higher (up to 6 GiB under the machine's RAM), it is for a machine kept for
the server.

### How the RAM figures are taken

A RAM figure in these pages is **what the server's container locks, read once `/health` answers `ok` and before the
first request, rounded to the whole GiB**:

```bash
rdna3/tools/ram-locked.sh            # the container serve.sh started (another --name: give it as argument)
```

It reads the container's own memory group, so what else runs on the machine does not count: with a program holding
4 GiB beside the server the figure did not move. What does move it, on one server (`xtx-xt`):

| | NVFP4 | EXL3 3.05 bpw |
|---|---:|---:|
| the container, after the start (the figure of these pages) | 85.1 GiB | 63.2 GiB |
| the container, after a few requests and a 42k-token prompt | 85.4 GiB | 63.5 GiB |
| the whole machine's `Mlocked` count, at the same two moments | 85.6; 85.9 GiB | 63.7; 64.0 GiB |

So one server reads 63 or 64 GiB depending on the counter and the moment, which is why the figures are rounded and
taken one way. A figure of these pages is replaced only when a new reading taken that way differs from it by more than
1 GiB. Over hours of use a server grows by ~3 GiB, which `rdna3/serve.sh --check` counts apart. The figures that were
not read again this way (one card, the profiles with the K/V in RAM, Qwen4-35B-A3B) are the machine's `Mlocked` count
after the start, which reads ~0.5 GiB higher.

## Can it run with 64 GB of RAM?

Yes, with an **EXL3 checkpoint at 3 bits per weight** ([how-it-works.md](how-it-works.md#exl3-checkpoints)) and
`--low-ram`, on a machine kept for the server (a light desktop at most):

```bash
rdna3/serve.sh --model ~/models/Qwen3.8-Flash-Next-exl3-3.05bpw --low-ram
```

`--low-ram` works with the K/V in VRAM (262,144 tokens in all). It turns the RAM tier off
(`FREETOKEN_HOST_KV=0`), loads the experts one file at a time (`--expert-load serial`: the parallel loader needs 76 GiB
for a moment) and limits the container to the machine's RAM minus 6 GiB. `rdna3/serve.sh --check --model DIR` proposes
it when it is what fits, and ends with that command.

Measured on the 125.7 GiB reference machine, under the 56 GiB container limit a machine reporting 62.7 GiB gets, against
the same start without it (two cards, one run each); a real 64 GB machine is untested:

| EXL3 3.05 bpw on the XTX + XT | `--low-ram`, 56 GiB limit | without it |
|---|---:|---:|
| RAM locked after the start; after the requests below | 52.3; 52.6 GiB | 61.4; 61.8 GiB |
| the container's memory at its highest, page cache apart | 54.1 GiB | 76.4 GiB (while loading) |
| start | 138 s | 96 s |
| decode, greedy; at T 0.6 (12 answers of 400 tokens each) | 129.0; 128.7 tok/s | 129.2; 128.7 tok/s |
| cold read of 60k tokens (the first long one; a second start: 16.3); 116k; 205k | 19.6; 31.4; 56.1 s | 16.3; 31.6; 56.3 s |
| agent turn (~1.2k new tokens on 28-37k), first token | 0.62 s | 0.62 s |
| back to a conversation pushed off the GPUs: 116k; 205k tokens | 31.3; 55.8 s | 0.27; 0.34 s |

The answers are the same (the 12 greedy and 12 seeded ones, the 60k read's, the eight turns'), the expert cache too
(10,122 slots). **What is lost is the RAM tier**: two conversations that do not fit the GPUs' 262k tokens together (here
116k + 205k) push each other out, and each return then reads its conversation again instead of copying it back from RAM.
One conversation, or several that fit the 262k tokens together, lose nothing. A second start under the same limit read
the 60k tokens in 16.3 s, then served 12 minutes of agent-like load (three sessions, 342 requests) without an error:
52.3 GiB locked at the end, 53.8 GiB of the container's 56 in use apart from the page cache. That leaves the system
and a light desktop the machine's other ~6 GiB: keep the machine for the server.

Not with the NVFP4 checkpoint: its experts alone need ~63 GiB of RAM, and the engine has no mode that reads experts from
disk. The EXL3 3.05 bpw checkpoint needs 42.6 GiB for them (63.3 in NVFP4; 43.5 and ~64.6 with the MTP head's experts,
which an NVFP4 checkpoint stores in bf16, 4.7 GiB, and the engine quantizes to NVFP4 at load). On one card the 3.05 bpw checkpoint should lock ~47 GiB with `--low-ram` (the two-card
arithmetic, not measured). Without it, `serve.sh --check` keeps 25-30 GiB beside a server for a desktop
and its programs, which 64 GB cannot give: hence the option. On the agentic benchmark the 3.05 bpw checkpoint fixed
13 of 29 bugs (one run; NVFP4: 12 and 18 in two runs).

## How much VRAM?

20 GB per card runs everything here (the XT is the reference small card: its VRAM peaked at 19,367 of 20,464 MiB over a sweep to 124k tokens). 16 GB (RX
7900 GRE) is expected to work with a shorter context and a small expert cache (untested). More VRAM means more
cached experts, which is where decode speed comes from.

## Which GPUs?

| GPU | Status |
|---|---|
| RX 7900 XTX, RX 7900 XT (gfx1100) | tested, alone and together |
| RX 7900 GRE (gfx1100, 16 GB) | untested; uses this image, with estimated settings |
| RX 7800 XT (gfx1101, 16 GB) | untested; needs `--build-arg GPU_ARCH=gfx1101`; the same estimated settings (same VRAM) |
| RX 7700 XT (gfx1101, 12 GB), RX 7600 (gfx1102, 8 GB) | untested; less VRAM than these settings plan for |
| Radeon PRO W7900 / W7800 (gfx1100) | untested; should behave like a larger XTX |
| RDNA4 (RX 9070, gfx1201) | untested; needs `--build-arg GPU_ARCH=gfx1201`. The bf16 GEMV tiles are gfx11-only (generic path there); the int8 GEMV, tuned NVFP4 tiles, samplers and host all-reduce are ROCm-wide but were tuned on RDNA3. The community port this work started from targets gfx1201 |
| NVIDIA | untested: see below |

## Does it work on NVIDIA GPUs?

Probably, but nothing was run on NVIDIA. The upstream engine targets NVIDIA first, and this build keeps its CUDA paths:
the ROCm pieces (sampling routes, host-memory all-reduce, RDNA3 GEMVs, ROCm copy engine) are only active on ROCm, and
the other tuning options are off unless set or bit-exact. Some changes are active everywhere: tensor parallelism for
Qwen3.8-Flash-Next itself (with its one all-reduce per MoE block and blocked PLE and prefill MoE), the TP>1 relay
handshake, a GDN boundary fix in the prefix cache, CUDA graphs captured for every batch size up to `--cuda-graph-max-bs`
(when it is 8 or less), rank 0's token broadcast on the torch.distributed path (with `--disable-pynccl`), the
tokenizer's prompt prefix cache (the same tokens), short prefills through the expert cache with the Triton NVFP4 / EXL3
expert kernels (the same bits), and the Qwen VL vision tower never split (Qwen3.8 builds it on rank 0 only), with rank
0's image embeddings broadcast at TP>1. On NVIDIA, upstream FreeToken is the better-tested choice.

## More than two GPUs?

Not for Qwen3.8-Flash-Next in this build. With 2 KV heads, TP=4 stops at an assertion on the attention projection
width (the heads would have to be replicated, which the model code does not do yet), and TP=3 divides neither the KV
nor the GDN heads. The uneven split itself accepts any number of ranks, and the host-memory all-reduce is two-ranks
only (more ranks would use RCCL). Nothing beyond two GPUs has been run.

## Other models?

The settings are tuned for Qwen3.8-Flash-Next NVFP4 (the tuned kernel tiles, the chunk sizes and the memory ratios are
this model's). Qwen4-35B-A3B NVFP4, the 35B model of the same family, runs on them with kernels of its own: 240-264 tok/s with room for
four requests of 262k in ~47 GiB of RAM on two cards ([qwen4-35b.md](qwen4-35b.md)). Mistral 5 Nano (95B)
runs on one card or two with settings of its own ([mistral5-nano.md](mistral5-nano.md)). ERNIE 5.5 Flash Preview has a server
of its own ([ernie55.md](ernie55.md)). Other models FreeToken supports ([models.md](../models.md)) should load with upstream's behavior plus
the ROCm fixes (untested here); the tuning options may or may not apply to them.

## Images (vision)?

The two Qwen models and Mistral 5 Nano. What follows is the Qwen models'; Mistral 5 Nano has a tower and a size limit of its
own ([its page](mistral5-nano.md#images---vision-off-by-default)).

Off by default: `rdna3/serve.sh` passes `--text-model-only` unless it is started with `--vision`. Measured on
`xtx-xt`, `xtx` and `xt`, up to each setup's full context ([benchmarks.md](benchmarks.md#images---vision-xtx-xt)).
With `--vision`:

- **Rank 0 holds the tower and encodes.** The vision tower (27 ViT blocks, ~0.45 B parameters, 856 MiB in bf16) is
  built whole on rank 0 only, never split, so encoding adds no all-reduce. Rank 0 broadcasts the embeddings, so every
  rank feeds the text model the same numbers. On the reference pair both cards encode bit-identically anyway, but
  other cards may round the tower's GEMMs differently, and a per-rank difference would stay in the residual stream.
- **Qwen4-35B-A3B on two cards: a tower on each.** The pictures of a prompt go through it together, each card its share,
  and the cards exchange the rows: 16 pictures of 300x300 give a first token in 0.22 s, 8 of 1280x720 in 0.99 s
  ([the switches](options-internals.md#images-and-whole-prompts-on-the-matrix-cores)). Qwen3.8-Flash-Next still encodes a
  picture at a time on rank 0: its tower has the same shape, but these switches were not tested with it.
- **The tower stays bf16.** `FREETOKEN_INT8_DENSE` skips it.
- **Weights streamed from RAM.** Its blocks stream from pinned RAM two at a time (`--mm-encoder-weights host`, the
  default). It keeps 294 MiB of VRAM instead of 1034 MiB resident, at the same encode speed.
- **Images are capped at 1024 tokens.** Images are scaled down to 1024 tokens (one per 32x32 pixels, about one
  megapixel). `-- --image-max-tokens N` changes it; the checkpoint allows 16384. The tower attends over the whole
  image, so its cost grows faster than the image: 0.1 s at 1024 tokens, 0.9 s at 4096 and 12 s at 16384 on the XTX.
  Every image token is also a prompt token.
- **Text is unchanged.** The text model switches to the 3-axis rope (mrope). The greedy answers were identical to the
  text-only build.
- **Speed on two cards.** Decode, prompt reading and the agent turn stayed within the spread between sessions at
  every depth up to 255k.
- **Speed on one card.** The tower shares the only card, so the expert cache holds ~165 fewer experts and decode is
  ~1.5-2 % slower. Use `--vision` there only if you send images.

## Speculative decoding (MTP)?

On, except on a card under 20 GB (`FREETOKEN_MTP=1 FREETOKEN_SPEC_VERIFY_M=4`); `rdna3/serve.sh --no-mtp` serves without it
([options.md](options.md#speculative-decoding-with-the-mtp-head-qwen38-flash-next)). Measured on `xtx-xt`,
`xtx` and `xt` with Qwen3.8-Flash-Next ([benchmarks.md](benchmarks.md#speculative-decoding-mtp-head)):

- **One request gains the most.** On `xtx-xt`, a request alone decodes 46 % faster (100-124 tok/s against 73-81 along the
  depth sweep of an earlier release, at temperature 0.6); text the model copies gains more.
- **Up to four at once in `xtx-xt` and its K/V-in-RAM variants.** There up to four requests decoding together verify
  drafts (`FREETOKEN_SPEC_BS_MAX=4`), 2 rows each past two (`FREETOKEN_SPEC_BS_DEEP=2`): on `xtx-xt-4x262k` +6-9 % each
  at three, +3-6 % at four greedy (-0.3 to +2.5 % at T 0.6). Where more requests decode than `FREETOKEN_SPEC_BS_MAX`
  allows (1 in the other profiles), steps run one row per request: on `xtx-xt` with `1`, 3-4 requests took 3-4 % longer
  than without the head (an earlier build).
- **One card gains less**: +14 % on `xtx` or `xt`. Its step costs
  keep the verify steps mostly at 2 rows: the extra rows' missing experts cross PCIe there.
- **Greedy answers are unchanged**: identical to plain decode on every profile (chat prompts, 60 code and math items,
  108k-token turns, the functional checks), with the default fp32 GDN state (`FREETOKEN_MAMBA_SSM_DTYPE`). Sampled requests use exact speculative sampling: the same
  distribution, not the same draws.
- **Reading a prompt is up to 5 % slower** (the head reads it too), and the head takes room in the expert cache (an
  earlier build: 6,990 experts per card on `xtx-xt` instead of 7,268).
- **Agentic benchmark** (an earlier build): 12 and 18 of 29 in two runs on `xtx-xt`, in line with the builds before
  it (without the head: 12-14).
- **Not covered**: other cards (`FREETOKEN_SPEC_COSTS` holds the step costs measured on `xtx-xt` and on `xt`), images.
- **Tool-call snapshots**: the GDN state saved at a tool-call opener for the next turn's prefix reuse is skipped when a
  verify step jumps over that token; the next turn then reuses less of its prefix. Likewise the state at the end of an
  answer is not kept when the step that wrote its last token kept rows after it (then the next turn reads that answer
  again); over 6 turns ending on their own, the reuse was the same as without the head.

## Anything else to know?

- **No authentication by default**: the API accepts any request. Keep `--host 127.0.0.1`, or require a key with
  upstream's `--api-key` (`rdna3/serve.sh --model DIR -- --api-key KEY`; clients then send `Authorization: Bearer
  KEY`, every route but `/health` answers 401 without it; the key shows in `docker inspect` and `ps`), or put an
  authenticating proxy in front before serving a network. `rdna3/bench/` scripts send no key.
- **Runtime cache rebuild** (`/v1/cache/rebuild`) is refused under an uneven split (the ranks could disagree) and
  with the MTP head (its rollback holds the state pools): change the sizes by restarting the server.
- **Host settings matter**: unless `vm.compact_unevictable_allowed=0` keeps memory compaction off the engine's locked
  memory, the GPU queues stop for 5-22 s each time it moves registered host memory; with the default power profile,
  the first request after a pause waits ~10 s for the VRAM clock ([troubleshooting.md](troubleshooting.md#long-pauses-in-the-middle-of-a-run)).
- **Linux only** (the ROCm container needs `/dev/kfd`); no Windows or WSL support.
