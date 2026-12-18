# Profiles

A profile is one file in `rdna3/profiles/` holding every setting of one hardware setup (measured, or derived and
marked `TESTED=0`). `rdna3/serve.sh <profile>` turns it into a `docker run` + `ft serve` command (`--dry-run` prints
it); `rdna3/serve.sh --check` says which ones fit your GPUs. Speeds below are with the NVFP4 checkpoint unless a cell
names another (every model and checkpoint: [README](../../README.md#what-you-get-on-your-cards)).

| Profile | GPUs | Context | Decode, MTP head on (off) | Deep decode, greedy | Cold 8.3k prompt | Agent turn | At once |
|---|---|---:|---:|---:|---:|---:|---:|
| `xtx-xt` | RX 7900 XTX 24 GB + RX 7900 XT 20 GB | 262,144 | 122.1 (78.7) tok/s | 115-142 (74-81) tok/s | 2.29 s | 0.55-0.65 s | 4 requests |
| `xtx` | RX 7900 XTX 24 GB | 131,072 | 54.9 (46.0) tok/s | 46-55 (38-46) tok/s | 3.48 s | 1.18-1.28 s | 1 request |
| `xt` | RX 7900 XT 20 GB | 131,072 | 42.9 (37.7) tok/s | 37-43 (32-38) tok/s | 3.79 s | 1.30-1.39 s | 1 request |
| `xtx-xtx` *(untested)* | 2x RX 7900 XTX 24 GB | 262,144 | expected >= `xtx-xt` | – | – | – | 4 requests |
| `xt-xt` *(untested)* | 2x RX 7900 XT 20 GB | 262,144 | expected a little below `xtx-xt` | – | – | – | 4 requests |
| `gre` *(untested)* | RX 7900 GRE 16 GB | 65,536 | expected ~20 tok/s at best (head off) | – | – | – | 1 request |
| `xtx-xt-4x262k` | RX 7900 XTX 24 GB + RX 7900 XT 20 GB | 262,144 each, 4 at once | EXL3 3.05: 95.1 tok/s alone at 259k, 29.6-31.6 each with 4 | – | – | EXL3 3.05: 142-360-token turns alone 0.46-0.59 s at 224k | 4 requests |
| `xtx-xt-1m` | RX 7900 XTX 24 GB + RX 7900 XT 20 GB | 1,000,000, shared | EXL3 3.05, greedy: 84.2 / 93.0 / 84.7 tok/s at 118k / 498k / 988k | – | – | – | 4 requests |

"Decode" is one request's 512-token answers at the sampling `rdna3/serve.sh` gives (temperature 0.6; median of 12);
"deep decode" is greedy decode at every context step from 9k to 260k on two cards and 124k on one; "agent turn" is the
time to the first token when ~1k new tokens are added to a cached conversation, over the same steps. The two profiles
with the K/V in RAM were measured with EXL3 3.05 bpw on earlier builds ([qwen3.8-flash-next.md](qwen3.8-flash-next.md#contexts-and-conversations-at-once)). The
profiles except `gre` turn the MTP head on; `rdna3/serve.sh <profile> --no-mtp` turns it off (numbers in brackets). All numbers:
[benchmarks.md](benchmarks.md). `--hybrid` (off by default) has the CPU compute part of the expert misses: NVFP4 decode
+46 % on `xtx`, +51 % on `xt`, +2 % on `xtx-xt`, measured on an earlier build than this table
([cpu-experts.md](cpu-experts.md)).

The same profiles serve Qwen4-35B-A3B NVFP4, the 35B model of the same family (measured on `xtx-xt`,
`xtx-xt-4x262k`, `xtx` and `xt`: [qwen4-35b.md](qwen4-35b.md)).

Mistral 5 Nano has three two-card profiles of its own: `mistral5-nano-xtx-xt` (262k, decode graphs, 50.5 GiB locked;
18.0-18.3 tok/s on 512 tokens, cold 8.3k read 5.9-6.3 s), `mistral5-nano-xtx-xt-4x262k` (four 262k conversations in
host K/V RAM, 66.5 GiB after `/health`; 4x4 soak 49.5 s, 35.8 tok/s aggregate) and `mistral5-nano-xtx-xt-1m` (native
1,048,576-token context in host K/V RAM, 70.1 GiB after `/health`; staged 1M prefill 2,536.3 s). The shared profiles
above do not serve Mistral 5 Nano; details in [mistral5-nano.md](mistral5-nano.md).

`xtx-4req` and `xt-4req` are the single-card `xtx`/`xt` profiles with `--max-running-requests 4
--cuda-graph-max-bs 4` and `FREETOKEN_SPEC_BS_MAX=4 FREETOKEN_SPEC_BS_DEEP=4` (MTP drafts for all four
requests). Measured on the Qwen4-35B-A3B NVFP4 uncensored checkpoint with vision, tag-check 50-video
workload: two independent servers (one per card) processed 50 videos in 24.9-25.7 s together (1.95 videos/s),
against 1.20-1.21 for `xtx-xt-4x262k --agents 6` on both cards.

`ernie55-q3km` (two requests at 32,768 tokens), `ernie55-q3km-1x262k` (one at 262,144), `ernie55-q3km-2x262k` and
`ernie55-q3km-3x262k` (two and three at 262,144, a 115 GiB container) are another family and do not run `ft serve`:
the profile sets `ENTRY=pair`
and `rdna3/serve.sh` starts the model's own server, a layer split with one process a card -- where its experts live,
the measured rates and the sizing keys are in [ernie55.md](ernie55.md).

## File format

```bash
GPUS=2                  # how many cards the automatic choice picks (--gpus picks them yourself)
VRAM_GIB="24 20"        # minimum VRAM per rank, used for the automatic choice
TESTED=0                # derived, not measured: serve.sh says so at start (default 1)
CTX=262144              # context length of one request (--ctx overrides); passed as --max-seq-len-override
KV_TOKENS=1050000       # the K/V pool all requests share, --kv-reserve-tokens (default: CTX, never less)
MEMORY=110g             # container RAM limit (--memory overrides)
EXL3_RATIO=0.78         # serve.sh's --memory-ratio for an EXL3 checkpoint on two cards (default 0.77)
FREETOKEN_...=...       # any other KEY=value line becomes an environment variable of the container
FT_ARGS="..."           # flags passed to `ft serve` (its --tp-size must match GPUS)
```

A comment may follow a value on the same line. Copy a file to make your own profile; it shows up in
`rdna3/serve.sh --list`.

## `xtx-xt`: two cards, tensor parallel

| Setting | Value | Why |
|---|---|---|
| `--tp-size 2` | | every layer is split over both cards, which work at the same time |
| `FREETOKEN_TP_SPLIT` | `0.55` | the XTX (rank 0) takes 55 % of the split work: it has more VRAM and ~14 % more compute. Measured optimum; 57.5 % and 60 % overload it during prefill |
| `FREETOKEN_TP_ALLOW_IMBALANCE` | `1` | plan memory on the smaller card (upstream refuses ranks whose free memory differs by more than 2 GiB) |
| `FREETOKEN_INT8_DENSE` | `1` | dense layers in int8 (weights only, routers stay bf16): +28 % decode, frees ~2.4 GiB per card for the expert cache; lossy, agent-validated |
| `FREETOKEN_HOST_ALLREDUCE` | `1` | small all-reduces through shared host memory instead of RCCL's proxies (no GPU peer-to-peer here): +2.5-4.8 % decode, bit-exact |
| `FREETOKEN_DMA_ALLREDUCE` | `1` | a prefill's all-reduces of 20 MiB or more through shared host memory too, moved by the copy engines instead of RCCL's kernels: ~1.5x faster alone, no CU held meanwhile, bit-exact ([options.md](options.md#two-or-more-gpus)) |
| `FREETOKEN_NVFP4_PREFILL_TUNED` / `_DECODE_TUNED` | `1` | expert GEMM tiles swept on these cards for this model (the decode ones for this split's shapes): one prefill MoE block of 1600-2560 tokens 2.8-3.0x faster than the tiles before, long prompts -11 % on an earlier build, the down decode GEMV x1.06-1.19 in the kernel sweep, bit-exact against the default tiles |
| `FREETOKEN_NVFP4_PREFILL_BLOCK` | `8192` | the NVFP4 prefill MoE 8192 tokens at a time instead of 4096: cold reads +7.9 % (arms alternated, an earlier build), the same bits; 16384 left the XT 0.65 GiB of VRAM at the peak of a 255k-token read ([options.md](options.md)) |
| `FREETOKEN_HOST_KV` | `1` | conversations evicted from the GPUs go to RAM (9.5 GiB locked) and come back in ~2 s; exact |
| `FREETOKEN_MTP` / `FREETOKEN_SPEC_VERIFY_M` | `1` / `4` | the checkpoint's MTP head drafts up to 3 tokens a step for a request decoding alone (up to four at once, 2 rows each past two: `FREETOKEN_SPEC_BS_MAX=4`, `FREETOKEN_SPEC_BS_DEEP=2`): +55 % decode at `rdna3/serve.sh`'s sampling (+14-19 % on one card), greedy answers unchanged; `rdna3/serve.sh --no-mtp` turns it off ([limits.md](limits.md#speculative-decoding-mtp)) |
| `FREETOKEN_SPARSE_LOGITS` / `FREETOKEN_LMHEAD_SPLIT` | `1` / `1` | a decode step's sampling needs each row's top-k only: the cards exchange their k largest logits instead of the whole vocabulary's, the draw runs in one kernel, and the LM head's rows follow the 0.55 split; the same greedy and sampled answers. One request: EXL3 3.05 bpw greedy +1.6 %, at T 0.6 +4.9 %; NVFP4 +2.6 % and +3.2 % (one run each, with the same build's flat graph positions and skipped PLE hashing; `xtx-xt-4x262k`: [options.md](options.md)) |
| `--moe-strategy offload --moe-cache-auto` | | experts live in RAM; every byte of VRAM left after the dense weights and the KV is an expert cache (8.1k of the 24,576 experts, on each card; 11.3k with EXL3 3.05 bpw) |
| `--expert-load parallel` | | reads the expert files into RAM with parallel readers; `auto` (the engine's default) does the same but falls back to a slower serial read when free RAM is short: use `auto` on a machine with little RAM to spare |
| `--quant-backend moe.nvfp4=triton` | | the Triton NVFP4 expert kernels (the other backends need NVIDIA hardware) |
| `--ple-backend disk` | | the 51 GB n-gram embedding tables are read from the checkpoint files on demand |
| `--max-running-requests 4 --cuda-graph-max-bs 4` | | up to 4 requests decoded together (1 / 2 / 3 / 4 greedy answers sent at once finish in 3.6 / 5.9 / 8.4-8.6 / 10.1 s) |
| `--default-temperature 0.6` | | added by `rdna3/serve.sh` to every profile: requests that send no temperature get 0.6 instead of the checkpoint's 1.0 (`-- --default-temperature T` changes it) |
| `--max-prefill-length 16384` | | 16k-token prompt chunks: each chunk streams every expert once (chunks of up to 1280 tokens, 2400 with NVFP4 experts, read only their routed experts through the cache), so bigger chunks read long prompts faster (an 8.4k prompt in 4.3 s instead of 5.5 s with 4k chunks, in the A/B that chose them) |
| `--memory-ratio 0.80` | | VRAM budget; 0.80 leaves the headroom 16k chunks need on the 20 GB card |
| `--moe-prefill-hit-d2d` | | in a chunk that streams whole layers (over 1280 tokens, 2400 with NVFP4 experts), experts already cached on the GPU are copied on the GPU instead of crossing PCIe again |
| `--disable-pynccl` | | ROCm uses RCCL through torch.distributed |
| `--tool-call-parser qwen3_coder --reasoning-parser qwen3` | | tool calls and thinking in the model's format |
| context | 262,144 | Qwen3.8-Flash-Next's native maximum (Qwen4-35B-A3B reads 1,048,576 positions: [qwen4-35b.md](qwen4-35b.md#contexts-and-conversations-at-once)); a longer prompt is refused (`context_length_exceeded`). A 259,728-token prompt reads in 121.9 / 116.7 s (NVFP4 / EXL3 3.05 bpw) and is answered at 75.8 / 71.3 tok/s. The K/V of the last 12k tokens (250,000 -> 262,144) costs 134-152 expert slots per card (1.5-1.9 %) and 0.2-1.7 % of agent-turn decode, the same answers: `--ctx 250000` takes them back if you never need the full context |

With several requests, each one's decode is computed row by row as if it were alone; prompts prefilled in the same
batch can differ at rounding level. The 4-request setting, the tuned decode tiles and the RAM tier are checked for
exactness, not on the agentic benchmark ([benchmarks.md](benchmarks.md#precision)).

RAM: 85 GiB while serving, all of it locked (~63 GiB of experts, 9.5 GiB for the RAM tier, 2.2 GiB for the GatedDeltaNet states of the cached conversations, 1.2 GiB for the input embedding and the PLE row cache, the rest the two processes); 63 GiB with the EXL3 3.05 bpw checkpoint.

With an EXL3 checkpoint
([how-it-works.md](how-it-works.md#exl3-checkpoints)) the same profile applies: the
experts go through the EXL3 kernels (the start log says `MoE experts: exl3 via triton`), so `--quant-backend
moe.nvfp4=triton` and the `FREETOKEN_NVFP4_*_TUNED` tiles do nothing; the split rounds to whole 128-wide blocks (384 /
256, i.e. 60 / 40, which NVFP4 avoids; the EXL3 numbers are measured at it); the n-gram tables take 33 GB (3.05 bpw)
instead of 51. On two cards `serve.sh` lowers `--memory-ratio` to 0.77 (a profile's `EXL3_RATIO` replaces it:
0.78 in `xtx-xt-4x262k`): the card holding the
384-wide slice bounds the expert cache, and at 0.80 the 7900 XTX peaked 200 MiB under full VRAM
([journey.md](journey.md#16-exl3-checkpoints-2026-10-04)); `-- --memory-ratio X` overrides it.

## `xtx-xt-4x262k` and `xtx-xt-1m`: the K/V in host RAM

The `xtx-xt` settings with the attention K/V in pinned host RAM instead of VRAM, so the pool of tokens the requests
share is no longer bounded by VRAM. What differs:

| Setting | `xtx-xt-4x262k` | `xtx-xt-1m` | Why |
|---|---|---|---|
| `CTX` | 262,144 | 1,000,000 | the longest request |
| `KV_TOKENS` | 1,050,000 | unset (= `CTX`) | the pool every request shares: four full contexts (and the decode's spare page per request), or one of 1M |
| `FREETOKEN_QSA_KV_HOST` | `1` | `1` | the K/V in RAM, 14,144 bytes per token on each card (6.9 GiB per 262k conversation on two cards) |
| `FREETOKEN_ROPE_MAX_POSITION` | unset | `1048576` | positions past the 262,144 the model was trained on (the same rope below them) |
| `FREETOKEN_HOST_KV` | `0` | `0` | no RAM tier: the pool already lives in RAM |
| `FREETOKEN_NVFP4_PREFILL_BLOCK` | `8192` | unset (4096) | as in `xtx-xt`; `xtx-xt-1m` keeps the default |
| `MEMORY` | `104g` | `104g` | the container's RAM limit (`110g` in `xtx-xt`) |
| `FREETOKEN_GDN_SNAP_HOST` | `1` | `1` | as in `xtx-xt`: the GatedDeltaNet states no request is running on live in mapped RAM (2.2 GiB), their VRAM holds experts (NVFP4, 3 contexts: 10,052 slots instead of 9,246, +3.5 % for one request, +7.6 % for three; EXL3 3.05 bpw, 4 contexts: 12,806 instead of 11,647, +2.2 % and +5.7 %; `xtx-xt-1m`, EXL3 3.05 bpw: 12,533 instead of 11,373, +2.5 %; [journey.md](journey.md#51-the-gateddeltanet-states-the-saved-ones-in-ram-and-which-one-the-cache-gives-up-2026-11-12)) |
| `--memory-ratio` | 0.81 | 0.80 | `xtx-xt-4x262k` gives the expert cache the VRAM a verify step's rollback states no longer take (NVFP4, 3 contexts: 9,246 slots instead of 9,077, +1.2 % for one request, +2.8 % for three, lower VRAM peaks than at 0.80 before; [journey.md](journey.md#50-pytorch-215-tried-a-decode-step-at-three-requests-the-vram-beside-the-expert-cache-2026-11-11)) |
| `EXL3_RATIO` | 0.78 | unset (0.77) | the same for an EXL3 checkpoint, whose ratio `serve.sh` sets (3.05 bpw, 4 contexts: 11,647 slots instead of 11,437, +1.3 % for one request, +1.9 % for four, lower VRAM peaks) |

Measured with EXL3 3.05 bpw (~82 GiB of RAM locked by `xtx-xt-4x262k`, 81.7 measured, and ~80 GiB by `xtx-xt-1m` by
`rdna3/serve.sh --check`'s count; 77 and 75 GiB measured on earlier builds), and NVFP4 on
`xtx-xt-4x262k` with three contexts: four do not fit with NVFP4 on 128 GB, so start it with `rdna3/serve.sh
xtx-xt-4x262k --model DIR -- --kv-reserve-tokens 787500` (three conversations, 97 GiB locked after the start), or
`525000` (two) to keep room. Adding `--max-running-requests 3 --cuda-graph-max-bs 3` sizes the graphs and the states a
verify step keeps for three requests too (on an earlier build, where it also saved state slots, one request +0.9 %,
three together +2.4 to +2.9 %, the same answers; not measured since those slots moved to RAM); a fourth request at once
then waits for a place. A request alone decoded a few percent slower than on `xtx-xt` on an earlier build, before
the decode cache (the kernels read the K/V across PCIe), and reads prompts a little faster (more expert slots). How
they work and what they cost: [long-context.md](long-context.md); what each model holds with them and their
measurements: [Qwen4-35B-A3B](qwen4-35b.md#contexts-and-conversations-at-once),
[Qwen3.8-Flash-Next](qwen3.8-flash-next.md#contexts-and-conversations-at-once); how to count your RAM:
[limits.md](limits.md#how-much-ram-do-i-need).

## `xtx` and `xt`: one card

Same settings minus the two-card ones (split, imbalance, host all-reduce, 4 requests and the verify of several at once,
the 8192-token prefill blocks). `FREETOKEN_NVFP4_DECODE_TUNED`
stays set but its table has no one-card shapes: it only logs a note. The MTP head gains less on one card (+14-19 %, +13-20 % greedy: its
verify steps mostly stay at 2 rows, the extra rows' missing experts crossing PCIe). Plus:

| Setting | Value | Why |
|---|---|---|
| `--tp-size 1` | | one card |
| `--max-running-requests 1` | | the GDN state of 4 requests would take ~2 GiB more at TP=1 (estimated) |
| `--max-prefill-length 8192` | | with 16k chunks a single card runs out of working memory: a 60k-token prompt took 166 s and decode fell to 1.9 tok/s |
| `FREETOKEN_HOST_KV_TOKENS` / `_SNAPSHOTS` | `131072` / `16` | the RAM tier sized to the context (~5 GiB locked, estimated) |
| `FREETOKEN_GDN_SNAP_HOST` | `1` | as on two cards: the saved GatedDeltaNet states in mapped RAM (7 of 110 MiB, 0.8 GiB), their VRAM as expert slots (NVFP4: `xtx` 4,228 instead of 3,937, +4.1 % greedy and +5.0 % at T 0.6; `xt` 2,992 instead of 2,701, +6.3 % and +7.1 %) |
| context | 131,072 | the faster setting, not a limit: `--ctx 262144` serves the full context on either card, its K/V taking VRAM from the expert cache (decode 18-28 % slower with Qwen3.8-Flash-Next, 5-9 % with Qwen4-35B-A3B: [benchmarks.md](benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)) |

RAM: ~74 GiB while serving, locked (73 measured on each card with an earlier build, plus 1.2 GiB, and 0.8 for the GatedDeltaNet states; EXL3 3.05 bpw: ~53 GiB).

The cards are picked by VRAM: `xt` takes the smallest card with at least 20 GiB, `xtx` the smallest with 24 GiB, so a
machine with both keeps the other card free. The one-card profiles were measured for speed, not run on the agentic
benchmark.

## The untested profiles

Derived from the measured profiles and from the memory plans the engine logged on the tested cards; `serve.sh` prints
a note when you start one (`TESTED=0` in the file).

- **`xtx-xtx`**: `xtx-xt` with an even split, the NVFP4 prefill MoE 4096 tokens at a time and drafts verified for one
  request at a time (`FREETOKEN_NVFP4_PREFILL_BLOCK`, `FREETOKEN_SPEC_BS_MAX` unset: untested on these pairs). Both cards plan on 24 GB instead of the XT's 20 GB, each holding half of
  every expert: more cached experts than `xtx-xt`'s 8.1k (not measured with NVFP4), so decode at least as fast as `xtx-xt`. The tuned NVFP4
  decode tiles are keyed to the 0.55 split, so the even split's decode shapes use default tiles. An EXL3 checkpoint
  cannot take the even split (its expert slices must be whole 128-wide blocks, five in all): `serve.sh` adds
  `FREETOKEN_TP_SPLIT=0.6` for it, here and in `xt-xt` (3 blocks on rank 0, 2 on rank 1), and
  `FREETOKEN_TP_SPLIT_DENSE=0.4`, which puts the larger part of the other layers on rank 1: the expert cache is planned
  on rank 0's memory, and rank 1 keeps VRAM the cache cannot use. Reported from two RX 7900 XTX on Gen4 x8 links with EXL3 3.05
  bpw: 11,106 expert slots, decode 101.7 tok/s (median of 7 runs of `quick_bench.py`), an 8.3k-token cold read in
  2.57-2.67 s; `FREETOKEN_TP_SPLIT_DENSE=0.4` gave +7 % decode against the `0.6` alone ([options.md](options.md), with
  `FREETOKEN_ATTN_RANK`, which measured slower there).
- **`xt-xt`**: `xtx-xt` with an even split, 4096-token prefill blocks and drafts for one request at a time (as
  `xtx-xtx`). Each XT holds half of every expert instead of 45 %: slightly fewer cached
  experts (~6.5k, estimate), and each XT does 50 % of the split work: expect decode a little below `xtx-xt`.
- **`gre`**: `xt` on 16 GB. From the XT's plan (int8 dense weights 5.7 GiB, KV 3.1 GiB at 131k tokens, 20 % headroom)
  a 16 GB card keeps only ~3-4 GiB for the expert cache (4-7 % of the experts cached, most expert reads cross PCIe),
  with 576 GB/s of VRAM bandwidth instead of 800: ~20 tok/s at best. It starts at 65,536 tokens of context with 4k
  prefill chunks; raise `CTX` only after checking the free memory printed at start-up.

## Adapting a profile to other cards (untested)

Nothing below has been measured; treat it as a starting point and check with the benchmarks in
[testing.md](testing.md).

- **Two identical cards**: use `xtx-xtx` or `xt-xt` (`xtx-xt` without `FREETOKEN_TP_SPLIT`, `FREETOKEN_NVFP4_PREFILL_BLOCK` and
  `FREETOKEN_SPEC_BS_MAX`); for another identical pair
  copy one and set `VRAM_GIB`. `FREETOKEN_TP_ALLOW_IMBALANCE=1` is harmless there and needed when one card drives a
  display or runs other work (upstream refuses a free-memory difference above 2 GiB).
- **Another unequal pair**: set `FREETOKEN_TP_SPLIT` to about rank 0's share of the total VRAM, then try +/-2.5 %;
  `FREETOKEN_TP_SPLIT=11:9` style weights also work (an EXL3 checkpoint moves in steps of 128 of the 640-wide
  intermediate, 20 %). The tuned NVFP4 decode tiles are keyed to this model's shapes at a 0.55 split: other splits
  fall back to the default tiles (a log line names each untuned shape once).
- **Smaller RDNA3 cards**: the RX 7900 GRE (16 GB) uses this gfx1100 image: start from `gre`. The RX 7800 XT (16 GB,
  gfx1101) needs its own image (`--build-arg GPU_ARCH=gfx1101`) and can start from `gre`; the 7700 XT (12 GB,
  gfx1101) and 7600 (8 GB, gfx1102) have less VRAM than any profile plans for. None of them is tested.
- **Less RAM**: `FREETOKEN_HOST_KV=0` saves the RAM tier (9.5 GiB on two cards, ~5 GiB on one; evicted conversations
  are re-read instead). In NVFP4 the experts themselves cannot go below ~63 GiB; the EXL3 3 bpw
  checkpoint needs 42.6 GiB, and `rdna3/serve.sh <profile> --model DIR --low-ram` sets a 64 GB machine up for it
  without editing a file (that variable, `--expert-load serial` and the container's limit):
  [limits.md](limits.md#can-it-run-with-64-gb-of-ram).

What each setting costs in RAM and VRAM is summed up in
[options.md](options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram). Every environment variable in these files is explained in [options.md](options.md); the `ft serve` flags in the tables
above and in upstream's [CLI reference](../cli.md).
