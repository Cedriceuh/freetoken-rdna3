# Changelog

## Unreleased

What each change measured, and how it was found: [docs/rdna3/journey.md](docs/rdna3/journey.md); every switch:
[docs/rdna3/options.md](docs/rdna3/options.md) and
[docs/rdna3/options-internals.md](docs/rdna3/options-internals.md).

### New

- A start needs only the model: `rdna3/serve.sh --model DIR` finds the cards, and `--agents N --ctx C` give N concurrent
  requests C tokens each, the K/V going to host RAM past 262,144 tokens in all. The fifteen profiles are four settings
  files (one card or two, the Qwen models or Mistral 5 Nano); their names still work and give the same command
  ([profiles.md](docs/rdna3/profiles.md)).
- `rdna3/ui.py`: a local web page (Python alone) that checks the machine, shows the RAM and the VRAM a setup takes before
  it starts, starts it with `serve.sh` and follows the server.
- `rdna3/serve.sh --max-ram GIB`: the most RAM the server may take, less to keep room for other programs, more on a
  machine kept for it. `--check` lists how many requests fit, by context.
- Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B, text and images), on two cards or on one, with five profiles
  of its own, its MTP draft head on: 133-148 tok/s decode and 6,250-7,570 tok/s of prompt from 8k to 259k tokens on the
  XTX + XT, 52 GiB of RAM; four conversations of 262k in 61 GiB; up to 1M tokens. Agentic benchmark: 18 of 29 in one run
  ([mistral5-nano.md](docs/rdna3/mistral5-nano.md)). `rdna3/serve.sh --check` suggests its profiles; `--vision` serves its image encoder (+3 GiB of RAM).
- Qwen4-35B-A3B answers sooner and writes faster than the release before: four conversations of 262k on two cards, new prompts' first
  token 20-43 % sooner, one request 264 -> 283 tok/s, four together 569 -> 651; the RX 7900 XTX alone 151 -> 198 tok/s, its prompts under 400 tokens 5-9 % slower. Its n-gram table goes to
  RAM where 30 GiB stay free beside it (+19 GiB, `FREETOKEN_PLE_RAM`)
  ([journey.md](docs/rdna3/journey.md#71-one-cards-decode-short-prompts-and-two-ways-a-server-could-stop-2026-12-29)).
- Two causes of a server that stops answering are fixed: memory used before the card could see it while a model loads
  (`FREETOKEN_PLAIN_START`), and a completion signal used twice in the copies between two cards.
- Qwen4-35B-A3B NVFP4 with `--vision` reads a prompt's pictures together, on both cards: 16 pictures of 300x300 give a first token
  in 0.22 s instead of 0.75, 8 of 1280x720 in 0.99 instead of 1.86, four requests of 16 small ones 79 pictures a second instead of 21;
  +1.6 GiB of RAM on two cards. `serve.sh` sets `FREETOKEN_VIT_GROUP`, `FREETOKEN_VIT_WMMA` and `FREETOKEN_VIT_SPLIT`
  ([journey.md](docs/rdna3/journey.md#73-qwen4-35b-a3bs-pictures-together-and-on-both-cards-2026-12-29-and-30)).
- The decider-4b decision server reads waiting requests together and their pictures in groups, the vision tower in VRAM, on gfx11's
  matrix cores: 54 -> 149 pictures a second on the XTX + XT around 300x300, 10 -> 15 at 1280x720. `--memory-ratio` and
  `--max-running-req` give way to `--kv-tokens` and `--max-batch`; `--image-max-tokens` shrinks large pictures; a file that is not a
  picture gets HTTP 400
  ([journey.md](docs/rdna3/journey.md#72-decider-4b-images-in-groups-waiting-requests-in-one-prompt-pass-2026-12-29-and-30)).
- The decision server's RAM no longer grows with the requests until its container's limit stops it. Its `/v1/stats` counts pictures,
  failures, requests in flight and time, and the Monitor page of `rdna3/ui.py` follows the decision servers of every card.
- Two decision servers share their requests (`--peer URL`): 145 -> 150 pictures a second for a client that sends to both in turn. The
  embeddings of the last pictures stay in VRAM (`--keep-images`, 1 GiB): a picture sent again skips the vision tower. The scores are
  computed in fp32.
- Qwen4-35B-A3B reads new prompts 8 to 17 % sooner on two cards, 9 to 14 % on one from 4,000 tokens on, with the same VRAM
  (`FREETOKEN_HC_SHARE`, `FREETOKEN_HC_PROMPT`, `FREETOKEN_GDN_WMMA`)
  ([journey.md](docs/rdna3/journey.md#74-qwen4-35b-a3bs-prompts-half-the-work-on-each-card-2026-12-30)).
- Qwen4-35B-A3B on one card: new prompts of up to 1,100 tokens give their first token 14 to 30 % sooner, longer ones 1 to 9 %, and it writes 4 to 5 % faster
  between them (`MEMORY_RATIO` 0.87, `FREETOKEN_PREFILL_CACHED_MAX`, `FREETOKEN_PROMPT_PLAN`). Two servers of one card each share their requests
  (`--peer URL`): 3.3 -> 4.1 requests a second with a picture, 3.7 -> 4.9 without, eight in flight
  ([journey.md](docs/rdna3/journey.md#75-prompts-on-one-card-two-servers-that-share-requests-mistral-5-nanos-prompts-2026-12-30-and-31)).
- Mistral 5 Nano: an agent's turn no longer waits longer as the conversation grows, 1.17 -> 0.54 s at 253k tokens on two cards (its text was encoded whole
  every turn). New prompts give their first token 11 to 22 % sooner up to 2,800 tokens on two cards, 7 to 22 % up to 5,500 on one
  (`FREETOKEN_MISTRAL_PROMPT_EARLY`). One card reads long prompts in chunks of 16,384 tokens instead of 8,192, each token taking half the VRAM: 26,500 tokens in
  4.7 s instead of 6.3 on an RX 7900 XTX, 5.4 instead of 6.8 on an XT (`FREETOKEN_MISTRAL_EXPERT_PART_MIB`, `FREETOKEN_GDP_PIECE`).
- Mistral 5 Nano on two cards: new prompts of 700 to 6,000 tokens give their first token 5 to 27 % sooner (3,700 tokens 0.88 -> 0.64 s), an agent's turn of ~1,000
  tokens 0.50 -> 0.43 s: the missing experts come through a copy engine at the speed of the bus (`FREETOKEN_PREFILL_ENGINE_ROWS`)
  ([journey.md](docs/rdna3/journey.md#79-mistral-5-nanos-prompts-at-the-speed-of-the-bus-2027-01-02)).
- Qwen3.8-Flash-Next EXL3 on one card writes 4 to 13 % faster on the RX 7900 XTX, 1 to 9 % on the XT: the plan of the expert cache read the free VRAM 1.2 GiB short, just after the
  start had given it back
  ([journey.md](docs/rdna3/journey.md#76-a-bench-that-taught-the-model-to-stop-and-12-gib-the-plan-did-not-see-2026-12-31)).
- `rdna3/bench/depth_sweep.py` leaves its cut answers out of the conversation: the model copied them and stopped after a few words, which falsified the writing speeds.
  The published figures are taken again.
- When another program takes a card's VRAM, prompts wait up to 60 s for it instead of being refused (`FREETOKEN_PREFILL_VRAM_WAIT_S`).
- A start no longer takes twice as long on a host short of free memory (`FREETOKEN_MLOCK_EARLY`, on): the expert
  banks and the device-mapped host blocks are locked as they are filled instead of once the model is loaded, so the
  kernel's compaction no longer moves pages the driver has mapped while the rest loads. Qwen3.8-Flash-Next NVFP4 with a
  full page cache: 116-129 s instead of 214-298 s (three starts of five)
  ([troubleshooting.md](docs/rdna3/troubleshooting.md#the-server-takes-minutes-to-start)).
- A prompt no longer ends the server when a card is short of VRAM (`FREETOKEN_PREFILL_VRAM_GUARD`, on): the
  allocator's cap follows what other programs hold on the card, prefill chunks shrink to what fits (16,384 tokens down
  to 256), and with nothing left the request gets HTTP 503 `insufficient_vram` (a streamed one: an `error` event of that code) while the server lives
  on. The cache
  plan counts a desktop's graphics buffers (`FREETOKEN_VRAM_PLAN_DRIVER`, on), which HIP's free memory leaves out: on
  the card that drives the display they were given to expert slots and missed by the first long prompt. With room, the
  same answers and speeds
  ([options-internals.md](docs/rdna3/options-internals.md#vram-a-prompt-may-take)).
- `FREETOKEN_THINK_LOOP=N` (off by default; `chat_template_kwargs.thinking_loop` for one request), Qwen4-35B-A3B: a
  thought that writes the same line N times is cut and the model goes on to its answer or tool call in the same
  response. A turn whose thought looped in 5 of 12 replays: none of 12 with 6
  ([qwen4-35b.md](docs/rdna3/qwen4-35b.md#thoughts-that-never-end-tool-calls-that-repeat)).
- Qwen4-35B-A3B's long thoughts looked into: the review itself written inside the thought, not a loop, and the same
  with the Q8_0 GGUF, `reasoning_effort` `low` or temperature 1.0. A client that lets a response run to 65,536 tokens
  instead of 32,768 loses fewer of them (six of nine thoughts that pass 32,768 end by themselves); a whole review is
  no shorter for it
  ([qwen4-35b.md](docs/rdna3/qwen4-35b.md#thoughts-that-never-end-tool-calls-that-repeat)).
- Qwen4-35B-A3B NVFP4 measured against the Q8_0 GGUF over 458,044 positions: on the model's own turns the same first
  choice 97.1 % of the time, where NVFP4 on two cards and on one agree 98.0 %
  ([qwen4-35b.md](docs/rdna3/qwen4-35b.md#precision-against-the-q8_0-file)).
- `rdna3/tools/ram-locked.sh`: the RAM a running server locks, counted on its container alone; the docs' RAM figures
  are taken with it, one way ([limits.md](docs/rdna3/limits.md#how-the-ram-figures-are-taken)).
- `rdna3/serve.sh --check` names the ERNIE 5.5 Flash Preview profiles the machine's cards can run; `--list` shows them
  as measured.

- An EXL3 checkpoint of Qwen3.8-Flash-Next (`turboderp/Qwen3.8-Flash-Next-exl3`, 3.05 bpw), nothing to switch
  on: the routed experts stay in EXL3 behind Triton kernels for gfx1100, the other linears are decoded to bf16 at load.
  Agentic benchmark: 13 of 29 in one run (NVFP4: 12 and 18).
- Speculative decoding with the checkpoint's MTP head, on in the profiles except `gre` (`rdna3/serve.sh --no-mtp` turns
  it off): an adaptive 2-4 rows per step, greedy answers identical to plain decode, exact speculative sampling with the
  drafts drawn under each request's sampling. One request on `xtx-xt` +35 % decode; in `xtx-xt`, `xtx-xt-1m` and
  `xtx-xt-4x262k` up to four requests at once verify drafts, 2 rows each past two.
- Long contexts with the attention K/V in host RAM (`FREETOKEN_QSA_KV_HOST`): `xtx-xt-4x262k` holds four conversations
  of 262,144 tokens at once, `xtx-xt-1m` one of up to 1M tokens (the rope extended past 262,144 with
  `FREETOKEN_ROPE_MAX_POSITION`). EXL3 3.05 bpw: four cold 256k-token prompts read in 445 s, then 29.6-31.6 tok/s each
  decoding together; a 988k-token prompt read in 9.3 min, decoded at 84.7 tok/s.
- `rdna3/serve.sh --hybrid` (off by default): the CPU computes part of each decode step's expert misses from RAM
  (upstream's `--moe-strategy hybrid`, made to run on ROCm, on two cards and with EXL3 experts). NVFP4 decode on `xtx`
  42.7 -> 62.3 tok/s, on `xt` 34.6 -> 52.1.
- Image input, off by default (`rdna3/serve.sh --vision`): the vision tower whole on rank 0, its embeddings broadcast,
  images scaled down to 1024 tokens; text answers identical.
- `rdna3/serve.sh --check`: what the machine has, which profile fits and what fits in its RAM, changing nothing;
  `rdna3/download.sh` for the three checkpoints; `--default-temperature` (`serve.sh` passes 0.6); the README and
  getting-started rewritten as a path for newcomers.
- `rdna3/bench/depth_sweep.py`, `rdna3/bench/vision_tower_bench.py`, `rdna3/tests/shape_check.py --vision`, the
  banner's source (`docs/rdna3/assets/social-preview.html`).
- `FREETOKEN_DECODE_INTERLEAVE_LONG` (off by default): with `FREETOKEN_DECODE_INTERLEAVE=N`, the requests decoding get N
  steps only after a chunk that leaves prompt to read, so they keep moving through a long read while agent turns read in
  one chunk are unchanged. EXL3 3.05 bpw, a 130k-token cold read beside a decoding request: 8 steps a chunk cost the
  read 2.7 % and cut the decoding request's longest stop from 38 s to 4.9 s.

- `FREETOKEN_TP_SPLIT_DENSE` (off by default): shares of their own for the GatedDeltaNet heads, the shared expert and
  the LM head. An EXL3 checkpoint on two identical cards splits its experts 3 + 2 blocks and leaves VRAM unused on
  rank 1: `0.4` moves the other layers there, reported from two RX 7900 XTX: 10,332 expert slots instead of 9,190,
  decode +7 % (on the XTX + XT, where the smaller card gets the work, +5.5 % slots and decode ~6 % slower).
- `FREETOKEN_ATTN_RANK` (off by default): one rank holds the attention whole (weights, heads, K/V), the others none.
  For an EXL3 checkpoint on two identical cards it takes the K/V off the rank that bounds the expert cache: +13 %
  expert slots planned for a pair of XTX (each role measured on the XTX of the XTX + XT). Reported from two RX 7900 XTX: the slots gained,
  but cold reads 11 % slower and decode no faster; slower on the XTX + XT too.

### Faster, the sums in another order

- Qwen4-35B-A3B NVFP4 on an XTX + XT: 244-274 tok/s of decode and 7,240-9,020 tok/s of prompt from 11k to 250k tokens,
  agent turns in 0.20-0.25 s; on the same questions the build before decodes at 172-197 tok/s where this one gives
  245-270. With `--agents 6`, 600 tokens each on hard prompts: one
  request 233 -> 316 tok/s, four together 383 -> 610, six 422 -> 751. Decode steps and prompts run in fused kernels
  written for gfx11, the int8 projections and the experts on the GPU's matrix cores (`FREETOKEN_INT8_WMMA`,
  `_NVFP4_GROUPED`, `_MOE_FRONT`, `_HC_CHAIN`, `_GDN_STEP`, `_QSA_NATIVE`, `_NVFP4_PROMPT`:
  [options.md](docs/rdna3/options.md)), up to 5 drafts a request instead of 3. Every value asked back from long texts was
  right on both builds; a greedy text written with drafts can now change from one run to the next
  ([journey.md](docs/rdna3/journey.md)).
- The same model on one card (XTX): a prompt's new block read at 5,100 -> 6,450 tok/s at 40k tokens, twelve sampled answers
  145 -> 158 tok/s in the median, four requests together 289 -> 355 tok/s.

### Faster, the same bits

- Servers start in less than half the time: Qwen3.8-Flash-Next NVFP4 in 44-50 s instead of 110-121, Mistral 5 Nano in 29-35 s instead of 110-113,
  Qwen4-35B-A3B in 26 s instead of 62-68, EXL3 3.05 bpw in 40-41 s instead of 127 (31 instead of 99 on one card). The experts are read once for both cards
  (`FREETOKEN_SHARED_EXPERT_READ`), from the command's first second when it has run before (`FREETOKEN_EARLY_READ`), and fill the banks while the dense weights
  load (`FREETOKEN_EARLY_EXPERTS`, `FREETOKEN_PACK_THREADS`, `FREETOKEN_WARM_DENSE`, `FREETOKEN_DENSE_READ`); the ranks start with the server
  (`FREETOKEN_EARLY_WORKERS`); the memory the cards read uses 2 MiB pages (`FREETOKEN_HUGE_PAGES`)
  ([journey.md](docs/rdna3/journey.md#78-a-start-from-its-first-second-and-two-cards-on-one-copy-engine-2027-01-02)).
- A rebuilt image no longer compiles every GPU kernel again: the images on one ROCm base share their kernel cache, and only the kernels whose sources changed are
  built, together (`FREETOKEN_BUILD_AHEAD`: Qwen4-35B-A3B with all of them to build starts in 45 s instead of 149).
- The first prompt after a start: ~6,500 tokens in 1.3 s instead of 1.9-2.1 on Mistral 5 Nano, 2.6 instead of 3.1 on Qwen3.8-Flash-Next NVFP4, 0.9 instead of 1.05 on
  Qwen4-35B-A3B (`FREETOKEN_FIRST_USE`).

- A Triton launch costs 9.5 us of host time instead of 14.5; the small all-reduces between two cards go through host
  memory in parts, the second card reading the first while the last is still written.

- Qwen3.8-Flash-Next NVFP4 starts in 92-99 s instead of 115-116 s (`xtx-xt-4x262k`): the expert banks' pages are
  asked from the kernel ahead of the load by four threads (`FREETOKEN_BANK_PREFAULT`) and the reader's buffers are
  used again from shard to shard (`FREETOKEN_SHARD_BUF_REUSE`). The load was waiting on first writes to fresh pages,
  not on the disk. Same bytes in the banks, same answers
  ([journey.md](docs/rdna3/journey.md#59-the-expert-load-waited-on-fresh-pages-not-on-the-disk-2026-12-12)).
- Qwen4-35B-A3B starts in 62-63 s instead of 69-71 s with four 262k contexts, 67 s instead of 71 s with six: of the
  shards that hold experts only the experts' bytes are read (`FREETOKEN_SHARD_READ_EXTENTS`: 18.1 GB instead of
  24.8 GB a rank), and each expert's gate and up halves are packed straight into the banks instead of through a
  joined copy. The EXL3 3.05 bpw profile with four contexts starts in 88-89 s instead of 97-118 s, the NVFP4 one
  with two in 96 s instead of 124 s. Same tensors, same answers, the same RAM during the load.
- The depth sweeps, the cold reads and the banner are measured again on this build (the nine rows of the banner and
  the `--no-mtp` rows of [benchmarks.md](docs/rdna3/benchmarks.md#summary)).
- One card serves the full 262,144 tokens with `--ctx 262144`: measured on `xtx` and `xt` with the three checkpoints
  (Qwen4-35B-A3B 4-5 % slower in decode than at the profiles' 131,072, Qwen3.8-Flash-Next 13-25 %); the pages gave
  131,072 as a limit. The pages were read against the code and the profiles, and about forty statements corrected
  ([benchmarks.md](docs/rdna3/benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144),
  [journey.md](docs/rdna3/journey.md)).
- The MTP head's drafts score the Latin-script tokens only (`FREETOKEN_DRAFT_VOCAB=latin`, in the measured two-card
  profiles): 143,589 of 248,320, 99.998-100 % of the tokens of the measured English, code and French answers; the
  verify step keeps the whole head. `xtx-xt-4x262k`, one request: EXL3 3.05 bpw +1.7 % greedy, +1.3 % at T 0.6,
  French +1.6 %; NVFP4 +0.8 to +1.2 %; the same answers, greedy and sampled.
- EXL3's `mul1` codebook (the decode GEMVs, ALU-bound on its trellis): a weight's affine map as one packed fp16 fma
  on the byte sum's fp16 bits, the same value for each of the 65,536 states, one instruction fewer a weight
  (`FREETOKEN_EXL3_FAST_MUL1`), and a trellis window's shift in one instruction (`FREETOKEN_EXL3_ALIGNBIT`).
  `xtx-xt-4x262k`, EXL3 3.05 bpw: +0.5 to +0.7 % at one, two and four requests, then +0.2 to +0.4 %; cold reads of
  112k-159k tokens 0.6 % shorter; one card +0.3 %; the same answers.
- Agent turns: a prompt of up to 1280 tokens on a cached conversation reads its routed experts through the expert
  cache, the next layer's predicted and copied ahead; the tokenizer reuses the previous prompt's tokens; with the K/V
  in RAM a prefill copies only the K/V rows it selects; the host no longer syncs at every layer, Triton launches take a
  shorter path. EXL3 3.05 bpw `xtx-xt-4x262k`: 130-340-token turns at 25k 0.86-0.89 -> 0.40-0.48 s to the first token,
  then 500-750-token turns at 45k 0.51 -> 0.43 s.
- Cold reads: the PLE rows read on a thread by rank 0 only, over four io_uring rings, with a RAM cache; the all-reduces
  of each prefill block overlapping the next block; the QSA indexer scoring 16 rows a program; the GatedDeltaNet conv
  token-major; NVFP4 prefill blocks of 8192 tokens on two cards; tail tiles for long expert blocks. EXL3 3.05 bpw
  `xtx-xt-4x262k`: a 164k-token prompt 66.8-67.0 -> 49.5-49.9 s in one of these steps.
- Decode: the MoE epilogue and the hyper-connection norms fused, fewer copies, activations inside their GEMVs, the
  verify step's glue in kernels, the PLE rows waited for inside the captured step (`FREETOKEN_PLE_SYNC`), the input
  embedding in RAM (its VRAM to the expert cache). One of these steps: EXL3 3.05 bpw `xtx-xt-4x262k` 85.5 -> 93.9 tok/s at
  one request (sampled).
- Decode on two cards: each rank's largest logits all-gathered instead of the whole vocabulary's, put back in
  `torch.topk`'s order; a verify step's and a draft's sampling in one kernel each, with the torch ops' bits; the LM
  head's rows split like the experts (`FREETOKEN_SPARSE_LOGITS`, `FREETOKEN_LMHEAD_SPLIT`, on in the measured two-card
  profiles); the graphs' positions in one flat buffer, no GPU hashing for the disk PLE store. `xtx-xt-4x262k`, one request: EXL3 3.05 bpw 94.1 -> 95.1 tok/s greedy, 95.2 -> 99.8 at T 0.6; NVFP4
  94.8 -> 96.5 and 94.0 -> 99.3; the same greedy and sampled answers.
- The MoE router's top-k picks each expert in one reduction instead of three (`FREETOKEN_ROUTER_KEYS`, on by default
  on ROCm): the same experts and weights, 10-15 -> 5-7 µs a call in serving; `xtx-xt-4x262k` EXL3 3.05 bpw 94.5 -> 95.6
  tok/s at one request (greedy), 101.4 -> 102.7 at T 0.6, +1.0 % at four; the same greedy and sampled answers.
- The host all-reduce loads four of the peer's chunks a thread before summing, in 16-byte loads
  (`FREETOKEN_HOST_ALLREDUCE_AHEAD`): 20 KB messages 10.0 -> 8.5 µs, 80 KB 23.8 -> 19.5, the same sums; +0.2-0.5 % in
  decode.
- A verify step no longer copies the GatedDeltaNet states of the requests that kept every row
  (`FREETOKEN_SPEC_ROLLBACK_SKIP`): +0.5 % at one request, +0.6 % at four (greedy), the same answers.
- The four above together, against the previous build (`xtx-xt-4x262k`, EXL3 3.05 bpw, two rounds): 94.7 -> 97.8 tok/s
  greedy at one request, 96.3 -> 103.1 at T 0.6; four requests +3.4 % greedy, +1.9 % at T 0.6; the same answers.
- Decode on two cards: the next step's PLE rows read from the NVMe while the GPU drafts
  (`FREETOKEN_PLE_DRAFT_READS`); v stored from the qkv projection's rows (no copy); two launches fewer per QSA layer
  (`FREETOKEN_QSA_FUSED_WRITES`, `FREETOKEN_QSA_FUSED_GATE`); the EXL3 decode rotation and mid step at 2 warps, the
  rotation five blocks a program (`FREETOKEN_EXL3_VEC_WARPS`, `FREETOKEN_EXL3_ROTATE_BLOCKS`); the router's bf16 GEMV
  one weight-tile load for a verify step's rows (`FREETOKEN_GEMV_SHARED_TILES`); the SiLU inside NVFP4's gate | up
  GEMV and the shared expert's at 3-4 rows (`FREETOKEN_NVFP4_ACT_IN_GEMV`, `FREETOKEN_INT8_ACT_PAIR4`); EXL3's decode
  GEMV decoding an expert's trellis once for the routes of a step that share it (`FREETOKEN_EXL3_SHARED_ROUTES`); the
  expert GEMVs reading the experts the cache is filling straight from host memory, the transfer overlapping the
  cached experts' work (`FREETOKEN_MOE_MISS_READS`, with the banks registered coarse-grained: `FREETOKEN_BANK_COARSE`);
  the sampling parameters copied only when they change. `xtx-xt-4x262k` against the previous build (two runs against
  one): EXL3 3.05 bpw 98.2 -> 104.6 tok/s greedy at one request, 103.6 -> 112.0 at T 0.6, four requests 44.9 -> 51.0
  each (greedy) and 43.6 -> 50.6 (T 0.6); NVFP4 98.2 -> 103.2, 101.0 -> 107.0, 37.6 -> 40.5 and 36.5 -> 39.4; the same
  greedy and sampled answers; agent turns and EXL3's cold reads unchanged, NVFP4's cold reads 0.8 % longer (the
  coarse-grained banks).
- Decode, fewer launches a step: the step's inputs staged in one buffer and written into the graph by one copy and one
  kernel (`FREETOKEN_STEP_INPUTS`); the expert cache's admission and its small copies in one launch
  (`FREETOKEN_MOE_ENSURE_COPY`); the attention's q / k norms and rope in one (`FREETOKEN_QK_NORM_ROPE`); the router GEMV
  with the shared expert's gate | up, the shared down projection with the router's top-k, one launch each
  (`FREETOKEN_ROUTER_SHARED`). `xtx-xt-4x262k` against the previous build (two runs against one): EXL3 3.05 bpw 104.9 ->
  109.8 tok/s greedy at one request, 112.0 -> 116.4 at T 0.6, two requests 76.6 -> 78.7, four 51.4 -> 52.7; NVFP4 103.0
  -> 107.5, 106.8 -> 110.8, two requests unchanged, four 40.5 -> 40.7; one card (`xtx`, EXL3 3.05 bpw) 61.6 -> 63.3
  and 62.4 -> 64.1; the same greedy and sampled answers.
- Lower prefill VRAM peaks (in-place hyper-connections, blocked GatedDeltaNet prefill), and kernels that spilled
  registers on RDNA3 run more warps (prompt reading +2.6 to +3.5 %).
- The GatedDeltaNet states no request is running on (the prefix cache's snapshots, the slots a prefill
  writes its chunk-boundary state into) live in RAM the GPUs map instead of VRAM (`FREETOKEN_GDN_SNAP_HOST`, on in
  the profiles; 2.2 GiB more RAM locked on two cards, 0.8 on one): on two cards 1.2 GiB of the 7900 XTX and 0.9 of
  the XT for the expert cache. One card, NVFP4: `xtx` +4.1 % (T 0.6 +5.0 %), `xt` +6.3 % (+7.1 %).
  `xtx-xt-4x262k`, NVFP4 with 3 contexts: 10,052 expert slots instead of 9,246, one request +3.5 %, three
  conversations together +7.6 % each, the answer after a 255k-token read +5.5 %; EXL3 3.05 bpw: +2.2 % and +5.7 %
  (four); `xtx-xt`, NVFP4: +5.6 % and +11.5 % (three); cold reads unchanged; the same answers.

### Changed

- `rdna3/bench/depth_sweep.py` measures decode on answers the model composes (new code, an opinion on what it read, prose;
  temperature 0.6) over real files, instead of a description of random word lists that it mostly copied: with draft tokens the
  copied text decoded up to twice as fast as ordinary answers. Every figure of the banner, the README and the depth tables is
  taken again with it, lower for the Qwen models ([benchmarks.md](docs/rdna3/benchmarks.md#how-the-numbers-are-taken)).

- The two-card profiles keep the model's whole 262,144-token context.
- The image: ROCm 10.2, PyTorch 2.15 and its Triton 3.9 (kernels rewritten without block pointers, which 3.9 removed; a
  fix of Triton 3.8's `tl.histogram` range in `moe_align`): the speeds of ROCm 10.1, and greedy answers that differ from its; EXL3 dense weights rebuilt in fp64 at load, the same weights on ROCm 10.0 and 10.1.
- Upstream FreeToken merged up to `ee9789f`, `9b68e00` and `cc56b6b`, the authors' commits kept: its NVFP4 decode
  kernel (5 of 15 greedy answers changed, all still right), fp32 NVFP4 global scales and its rewritten Triton NVFP4
  prefill GEMM, with this tree's tiles swept again (NVFP4 answers differ from the build before, EXL3 ones do not; NVFP4
  cold reads -12 %); `--hf-overrides`, `--api-key`, presence / frequency penalties; GGUF experts through upstream's
  kernels; a system message in the middle of an Anthropic `/v1/messages` conversation stays in place.
- Upstream FreeToken 0.2.1 merged (`ba31db2`), the authors' commits kept: among others GGUF checkpoints of DeepSeek-V4
  and of Qwen3-VL (text), image input from an mmproj file for Qwen, Gemma-4, glm5-next and DeepSeek-V4 GGUFs,
  `/v1/cache/flush` (one GPU), `--embed-weights host`, the hybrid mode's locked-layer fetch, HIP's memops for the PLE
  wait-sync. On the two-card profiles the same answers and speeds as before; the EXL3 checkpoints still load their
  tensors kept beside the index (n-gram hash constants, MTP mixer, vision patch), which upstream's loader now skips; a
  decode step's PLE fill runs on a thread started before the launch (`FREETOKEN_PLE_FILL_THREAD`), so a graph larger
  than the hardware queue no longer hangs behind its wait.
- Upstream FreeToken merged up to `e5856ac`, the authors' commits kept: among others speculative decoding with the
  checkpoint's MTP layer (`--speculative-algorithm mtp`, one GPU: Qwen3.5 / 3.6 and Qwen3.8-Flash-Next; exclusive with
  this repository's MTP decoding, which the profiles keep), per-request timings in the API answers
  (`--enable-timings-report`), `continuous_usage_stats`, Qwen tool calls recovered after an unclosed think, image input
  for Qwen3-VL, MiniMax-M3 and Muse Glimmer GGUFs, gpt-oss GGUF checkpoints. On `xtx-xt-4x262k` the same answers as
  before (one request, greedy and T 0.6, both checkpoints; a 255k-token read and the turn after it) and the same speeds;
  a verify step's kept tokens now stream in one piece, and the decode log line shows the drafts' acceptance
  (`accept len`).
- Upstream FreeToken merged up to `c84946b`, the authors' commits kept: among others quantized K/V rows
  (`--kv-cache-dtype`, one GPU; refused for Qwen3.8-Flash-Next here, whose kernels keep compute-dtype K/V), DFlash 2
  drafts (`--speculative-algorithm dflash`, untested on RDNA3), `--online-quant df11`, Gemma-4 E2B / E4B, DeepSeek-V4.1
  GGUFs, timings on every streamed chunk, the `developer` role rendered as `system`. The CPU expert executor groups a
  step's routes by expert itself (`FREETOKEN_CPU_MOE_GROUP=0` turns that off). On `xtx-xt-4x262k` the same greedy
  answers as before with both checkpoints (twelve short ones, a 255k-token read and the turn after it) at the same
  speeds; `--hybrid` on `xtx` at the same speed.
- Upstream FreeToken 0.2.3 merged up to `173469a`, the authors' commits kept: among others Inkling 2 mini, MXFP8
  expert kernels, DSpark drafts and `ft bench serve` (all untested on RDNA3), generations ended when the backend worker
  dies, the unsupported Anthropic tool type named in the 400. The hybrid ensure kernel keeps this tree's route loops
  (upstream's new form compares `tl.histogram` counts, which Triton 3.8 folds to false on ROCm). The same greedy
  answers as before at the same speeds: Qwen3.8-Flash-Next on `xtx-xt-4x262k` with both checkpoints (twelve short
  ones, a 220k-token read and the turn after it), ERNIE 5.5 Flash on `ernie55-q3km-2x262k` (twelve short ones).
- Upstream FreeToken 0.2.5 merged up to `7406070`, the authors' commits kept: among others tensor parallelism for its
  GQA models, RCCL (PR #135), kernels compiled at run time, a chat encoder and tool-call / reasoning parsers for Qwen4,
  DFlash 2 drafts for Qwen4-35B-A3B (untested on RDNA3), `ft launch pi`. On Qwen4, `reasoning_effort` `none` or `off`
  now turns thinking off, `ultra` means `xhigh`, and an unknown value is refused with HTTP 400 (all four gave `high`).
  Qwen4-35B-A3B on `xtx-xt-4x262k` gives the same greedy answers as before at the same speeds (twelve short ones, a
  255k-token read and the turn after it, NVFP4); its Q8_0 GGUF the same twelve short ones. Qwen3.8-Flash-Next EXL3
  3.05 bpw and Mistral 5 Nano on two cards and decider-4b: the same answers at the same speeds too.
- Opt-in, not bit-exact: `FREETOKEN_INT8_TP_TILES`. Measured and left off: `FREETOKEN_MOE_COPY_OVERLAP` (33 % slower).

### Fixed

- Requests that part from a common start (several answers from one point, sub-agents on one system prompt) read it again: the prefix cache gave up first the very state they resume from, and kept none at the point where
  they part (`FREETOKEN_GDN_FORK_TOKENS`). Qwen4-35B-A3B on two cards: the third answer from one point of a 204k-token
  conversation starts after 0.12 s instead of 23, a sub-agent on a shared 9k system prompt after 0.12 s instead of 1.0
  ([journey.md](docs/rdna3/journey.md)).
- A rare GPU page fault at the first long prompt of a start, which hung or ended the server: PyTorch's expandable
  segments hand out memory before the driver has written its pages, behind the experts' copies. The start now maps the
  first memory of every stream and the scratch of the largest prompt chunk while the card is idle
  ([journey.md](docs/rdna3/journey.md)).
- Mistral 5 Nano: a server that stopped in the middle of a decode step, on an illegal instruction in the driver's log.
  The sparse attention kernels over fp8 K/V spilled registers to scratch memory; none does now
  (`tests/kernels/test_qsa_no_spill.py`). On one card prompts use the HIP attention too
  ([options.md](docs/rdna3/options.md), `FREETOKEN_QSA_NO_SPILL`).
- A non-streamed request whose client closed the connection was read and answered to the end (a 150k-token prompt:
  a minute of both cards for nobody). The generation is now cancelled and the request aborted in the engine, as for a
  streamed one; `request.is_disconnected()` could not see it behind the server's HTTP middleware.
- The parallel expert reader waited for ever on its queue when the loader stopped on an error, which hid the error.
- The fp32 sampler's `softmax` on more than 2^22 rows was refused by HIP when its first call was that large (`invalid
  argument`; `tests/spec/test_rejection.py` on the 7900 XT). Such a batch now runs in slices of 2^22 rows.
- The server's line for a thought cut by `FREETOKEN_THINK_BUDGET` or `FREETOKEN_THINK_LOOP` (`Thinking budget: request
  N cut after M thinking tokens`) never reached the log.
- A Qwen4-35B-A3B GGUF was tokenized with GPT-2's split (its pre-tokenizer name `qwen4` was unknown): 17 % more
  tokens on a Python file than the release's tokenizer gives, a blank line two tokens. It is now encoded token for
  token as `tokenizer-compat/` does.
- Requests under a presence or frequency penalty decoded at 60 % of the speed on the two-card profiles (Qwen4-35B-A3B
  `xtx-xt-4x262k`, one request: 139-143 tok/s for 230-250): each verify step read its draft ids on the host and
  gathered the whole logits. Now 239 tok/s, the same answers (`FREETOKEN_SPARSE_PENALTIES`,
  [options-internals.md](docs/rdna3/options-internals.md)).
- Qwen4-35B-A3B: a control string written in a message, a file an agent read or a tool result (`</think>`,
  `<tool_call>`, `<|im_end|>`...) was encoded as the control token, and the model read the conversation without it
  or cut there; one the model wrote in a tool call's argument cut the call (arguments no longer JSON, the next request
  refused). The conversation is now encoded as the release's own encoder does, message text apart from the control
  tokens, and an answer's control tokens are told from spelled-out ones (`FREETOKEN_QWEN4_SEGMENTS`,
  [options-internals.md](docs/rdna3/options-internals.md#qwen4-35b-a3b-specifics)).
- `FREETOKEN_INT8_DENSE=1`: after the VRAM compaction every tensor is read back against its host copy, copied again
  if it differs, and must then read back right twice a second apart (the load stops otherwise); the PLE n-gram hash constants are checked before the row store
  is built. On two RX 7900 XTX the constants were reported as uninitialized memory after the compaction: a rank died
  on a division by zero at the first decode step, or read wrong n-gram rows without an error (not reproduced on the
  XTX + XT). There, a wait of 0.5 s after the release of VRAM left no tensor wrong: once the read-back finds a
  difference the engine waits a second after each later release of cached VRAM (`FREETOKEN_VRAM_RELEASE_SETTLE` sets
  the wait from the start, or `0`).
- `rdna3/serve.sh`: the automatic GPU choice leaves an integrated GPU out (it reports more memory than a 24 GB card
  and became rank 0); an EXL3 checkpoint on an even-split profile (`xtx-xtx`, `xt-xt`) gets `FREETOKEN_TP_SPLIT=0.6`
  with `FREETOKEN_TP_SPLIT_DENSE=0.4`,
  instead of a server that refuses to start.
- A conversation that waited while another took many turns was read again from its first token: the prefix cache
  gave up its GatedDeltaNet snapshots least recently used first, and the turn ends the busy conversation left behind
  were always newer. It now gives up first the snapshots that cost little to do without
  (`FREETOKEN_GDN_EVICT_CHEAP_TOKENS`): a 60k-token conversation waiting through 60 turns of another answers after
  0.18 s instead of 14.1 s.
- A server stopped during a long streamed answer waited for it to end (uvicorn's graceful stop has no limit by
  default): a 6,000-token answer kept it 54 s, past a service manager's stop timeout, whose kill then left the
  container stopping and made the next start fail on its name. It now cancels its open streams after
  `FREETOKEN_STOP_GRACE_S` (5 s) and stops in 16-19 s. `tests/server/test_sigterm_exit.py` reproduces it.
- A server whose backend died (a start out of memory, a killed rank) left ~5 multiprocessing semaphores in the host's
  `/dev/shm` each time (`docker run --ipc=host`): its exit now releases them as a stop does
  (`tests/server/test_backend_death_exit.py`).
- Two requests verifying drafts: the MTP head's chained guesses of every request but the first wrote their K/V at
  another request's page-table row (the per-request row index, a strided view of the scheduler's row mapping, was read
  as contiguous), so their next guesses read whatever K/V the head had left at those positions, and the other
  request's head K/V was overwritten. The answers were unchanged (the verification is exact).
  `tests/kernels/test_decode_glue.py` reproduces it. Measured after the fix, NVFP4's two sampled requests keep fewer
  drafts and decode ~2 % slower than with the old addressing (open: [journey.md](docs/rdna3/journey.md) section 39).
- The GPU checks and the CPU suite pass on ROCm: the chunked-prefill comparisons ran the toy layer's projections through
  `F.linear`, whose sums change with the row count on ROCm; the block top-k case with ties relied on `torch.topk`'s
  order of equal values, which is unspecified; three sizing tests named the CUDA-only flashinfer attention backend.
- Long decode pauses (5-22 s, once 140 s): the kernel's memory compaction moved host memory the GPU driver maps. The
  engine locks its memory (`FREETOKEN_MLOCK`) and the host needs `vm.compact_unevictable_allowed=0`; the first request
  after an idle pause waits for the VRAM clock unless the `COMPUTE` power profile is set.
- A rank killed by the host's OOM killer no longer leaves a half server: the API server exits with code 1, and
  `serve.sh` starts the container with `--oom-score-adj -999`.
- GPU page faults and a hung collective with a card within tens of MiB of full: the torch allocator is capped 512 MiB
  short of the card on ROCm (`FREETOKEN_VRAM_MARGIN_MIB`).
- Out-of-memory retries of every prefill chunk past ~26k of context: expandable segments in the allocator.
- One card without the MTP head: the PLE rows are filled before each launch (NVFP4 `xtx --no-mtp` 26.6 -> 38.3 tok/s).
- Each stop of a server left 5 multiprocessing semaphores in `/dev/shm` (the host's, under `docker run --ipc=host`):
  uvicorn re-raises the SIGTERM it stopped on, and a process dying of it runs no exit handler. The API server now
  reaps its workers and lets multiprocessing clean up before it dies of the signal.
- The JIT modules were rebuilt at every start (first request ~10 s, now 1.3-1.9 s); the batched-DMA probe raced its own
  fill; a rank held an all-reduce until the watchdog stopped the server (seen with a profiler slowing the host),
  with a dispatch of the EXL3 prefill's mid kernel at the head of its stopped queue, likely waiting for its 2.7 KB of
  scratch per lane (not proven; the kernel now needs 572 B); the CUDA-graph captures could free the verify step's rollback buffers when a capture with
  more requests followed one with fewer; a race in the disk PLE staging (upstream's fix); the TP>1 check of the vision
  tower never fired.

## 0.1.0 (2026-09-29)

First public release, on top of FreeToken `0d652e7` (the engine reports version 0.1.3).

- Qwen3.8-Flash-Next NVFP4 on RX 7900 XTX / XT: tensor parallelism over two unequal cards (uneven split, memory planned
  on the smaller card), int8 dense layers, RDNA3 GEMVs, host-memory all-reduce, tuned NVFP4 expert tiles, 16k prefill
  chunks with blocked PLE / MoE, expert reuse in prefill on ROCm.
- Up to 4 concurrent requests with batch-invariant decode kernels; conversations evicted from the GPUs kept in RAM.
- Exact sampling on ROCm: top-k-first for small `top_k`, a sorted threshold otherwise; rank 0's tokens broadcast.
- Profiles `xtx-xt`, `xtx`, `xt` (measured) and `xtx-xtx`, `xt-xt`, `gre` (untested) for Qwen3.8-Flash-Next;
  `rdna3/serve.sh` launcher; `rdna3/bench/quick_bench.py`.
