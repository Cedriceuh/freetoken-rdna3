# Long contexts: the K/V in host RAM

Two independent things decide how much context a server holds:

1. **Where the attention K/V lives** sets how many tokens all the requests hold together. In VRAM (`xtx-xt`) the pool
   is 262,144 tokens, shared by every request running. In pinned host RAM (`FREETOKEN_QSA_KV_HOST=1`) it is as large
   as your RAM allows.
2. **How far the positions go** sets how long one request can be: a longer prompt is refused. Qwen4-35B-A3B is trained
   to 1,048,576 positions and needs nothing more. Qwen3.8-Flash-Next is trained to 262,144;
   `FREETOKEN_ROPE_MAX_POSITION=1048576` (profile `xtx-xt-1m`) extends its rope table to 1,048,576 positions, the same
   table below 262,144, so shorter contexts are unchanged.

| Profile | K/V | Pool, all requests together | One request, up to | Positions |
|---|---|---:|---:|---|
| `xtx`, `xt` | VRAM | 131,072, or `--ctx` | 131,072, or `--ctx` up to 262,144 | native |
| `xtx-xt` | VRAM | 262,144 | 262,144 | native |
| `xtx-xt-4x262k` | host RAM | 1,050,000 (4 x 262,144 and a spare page each), or what `--agents` sizes | 262,144, or `--ctx` up to the model's positions | native |
| `xtx-xt-1m` | host RAM | 1,000,000 | 1,000,000 | extended to 1,048,576 (Qwen3.8-Flash-Next) |

This page is the mechanism. What each model holds, in how much RAM, and what was measured:
[Qwen4-35B-A3B](qwen4-35b.md#contexts-and-conversations-at-once),
[Qwen3.8-Flash-Next](qwen3.8-flash-next.md#contexts-and-conversations-at-once),
[Mistral 5 Nano](mistral5-nano.md#contexts-prefix-cache-and-memory) (its own `mistral5-nano-xtx-xt-4x262k` and
`-1m` profiles); ERNIE 5.5 Flash Preview is a server of its own ([ernie55.md](ernie55.md#contexts-and-conversations-at-once)).

## How many conversations, at which context

Three numbers describe a server with the K/V in RAM, and `rdna3/serve.sh` sets them together:

| | Set by | What it bounds |
|---|---|---|
| the context of one conversation | `--ctx C` | a longer prompt is refused |
| the pool | `--agents N`: N x (C + a spare page of 356 tokens) | the tokens all the conversations being read or answered hold together; this is what takes RAM |
| the requests run together | `--agents N` past the profile's 4 | one more request waits for its turn |

```bash
rdna3/serve.sh --check --model DIR                                  # what this machine's RAM holds, by context
rdna3/serve.sh xtx-xt-4x262k --model DIR --agents 2                 # two conversations of 262,144 tokens
rdna3/serve.sh xtx-xt-4x262k --model DIR --agents 6 --ctx 500000    # six of 500,000 (a model trained that far)
rdna3/serve.sh --check --model DIR xtx-xt-4x262k --agents 6 --ctx 500000   # does that one fit here?
```

- **RAM** is the server without a pool plus the pool: bytes per token and card x cards x pool tokens (14,144 bytes
  for Qwen3.8-Flash-Next, 11,267 for Qwen4-35B-A3B). The start prints the pool and the RAM it locks, and warns when
  that leaves too little for the rest of the machine. A pool larger than the conversations really use still costs its RAM,
  and some VRAM (Qwen4-35B-A3B on the XTX after the start: 17.5 GiB with a 1.6M-token pool, 20.0 GiB with 3.0M).
- **A context past 262,144 tokens** needs a checkpoint trained that far: Qwen4-35B-A3B reads 1,048,576 positions and
  `--check` lists what fits at 262,144, 500,000 and 1,000,000 tokens
  ([measured](qwen4-35b.md#contexts-and-conversations-at-once)). With Qwen3.8-Flash-Next `--agents` refuses it: one longer
  conversation is `xtx-xt-1m`.
- **More than four requests together**: with Qwen3.8-Flash-Next each one decodes without drafts while five or six
  decode at once (the MTP head verifies up to four, `FREETOKEN_SPEC_BS_MAX`); with Qwen4-35B-A3B `rdna3/serve.sh`
  raises that to N and every request keeps its drafts. Six is the most run here.
- **Your client** takes the same context (`--ctx`) as its window, and can run N agents at once.

`--agents N` is `-- --kv-reserve-tokens` of N x (C + 356) and, past four, `--max-running-requests N
--cuda-graph-max-bs N`; the profile's own pool is `--agents 4`.

`rdna3/serve.sh` passes a profile's `CTX` as the cap of one request (`--max-seq-len-override`) and its `KV_TOKENS` as the
pool (`--kv-reserve-tokens`; `CTX` when unset). A request is admitted when the pool can take its prompt plus its
`max_tokens`, which the server lowers to what is left under the cap, so no request reserves more than its
context and N of them fit a pool sized for N. On `xtx-xt` the pool is one context, and the conversations that leave it
go to the RAM tier.

## What it costs

- **RAM.** The pool is locked: its tokens x the model's bytes per token and card x the cards. A conversation of
  262,144 tokens on two cards is 6.9 GiB with Qwen3.8-Flash-Next and 5.5 GiB with Qwen4-35B-A3B; `rdna3/serve.sh
  --check --model DIR` counts it for your machine ([limits.md](limits.md#how-much-ram-do-i-need)).
- **The RAM tier is off** (`FREETOKEN_HOST_KV=0`): the pool already lives in RAM.
- **Speed.** A request alone decodes a few percent slower than with the K/V in VRAM (the kernels read the K/V across
  PCIe) and reads prompts a little faster (the VRAM the K/V no longer takes goes to the expert cache):
  [measured with Qwen3.8-Flash-Next](qwen3.8-flash-next.md#the-kv-in-ram-against-the-kv-in-vram).
- **Prefill goes first.** While a long prompt is read, the other requests barely decode: a 498k-token request decoded
  at 6.3 tok/s while a 237k-token one was read. That is upstream's scheduling, the same on every profile.
  `FREETOKEN_DECODE_INTERLEAVE=8` with `FREETOKEN_DECODE_INTERLEAVE_LONG=1` gives the decoding requests eight steps
  after each 16k-token chunk of a long read, at ~3 % of the read's speed, without touching agent turns
  ([options.md](options.md#scheduling)).

## How the K/V lives in RAM

- **The slab** is pinned, device-mapped host memory handed to torch as a GPU tensor (`kernel/host_mapped.py`). Each
  verify row of a decode step selects ~2051 tokens; together a step's rows select ~3,900 distinct tokens a layer at
  170k (one request, 3.4 rows a step), read at 18-24 GB/s across PCIe: ~160 µs a call, 2.35 ms of a 28 ms step at
  192k. On ROCm the slab is allocated non-coherent, so the GPU's L2 can keep the lines the rows share. The index tiers
  stay in VRAM. Over these rows the decode attention runs one pipeline stage instead of two
  (`FREETOKEN_QSA_DECODE_HOST_STAGES`).
- **A decode keeps the rows it read in VRAM** (`FREETOKEN_QSA_DECODE_CACHE`): most tokens a step selects were
  selected at the steps before, so each layer keeps the K/V rows of the tokens selected lately (32-65k tokens a layer
  by the pool's size, ~52k with `--kv-reserve-tokens 787500`, in the prefill staging buffer below, which a decode does
  not use) and only the others cross PCIe: ~340 a call instead of ~3,900 at 170k. The same values, the same answers.
  At 192k the step's sparse attention takes ~0.9 ms instead of 2.35 (the copy included); decode +5.5 % (NVFP4) and
  +6 % (EXL3), the next turn +4.3-4.4 %, two agents at 113k +5.7 % / +7 %. After a 255k read, with the indexer's
  top-k at 16 warps: +6.9 % (NVFP4) and +7.0 % (EXL3) mid-answer, the next turn +4.8 % (NVFP4).
- **A decode step's indexer** scores its verify rows together, each tile of compressed keys read once for them
  (`FREETOKEN_QSA_SCORE_DECODE_ROWS`; ~-21-25 % a call at 255k), its top-k runs at 32 warps, and the program that
  emits a row's top-k blocks also expands them into the row's tokens (`FREETOKEN_QSA_TOPK_EXPAND`).
- **What a step costs near the window** (one request, after a 255k read, traced): ~21.0 ms (NVFP4, 1,019 kernels; EXL3
  3.05: ~21.0 ms, 1,163 kernels), of which the context's kernels (the attention, its rows' copy, the indexer's scoring
  and top-k) ~1.7-1.8 ms; a step after a 1k-token document takes ~23.3 ms there (NVFP4), as it verifies more rows (4
  against mostly 3 near the window).
- **A prefill** first copies to a VRAM buffer the K/V rows its tokens select, one layer at a time
  (`FREETOKEN_QSA_STAGE_SELECTED`, 28 GB/s), instead of reading each row across PCIe.
- **The answers are bit-identical** to the K/V in VRAM (the same text at 29k and 118k).
- **At 1M tokens** the indexer's page table is 250,000 block columns wide; its top-k reduces it in levels (53 / 64 /
  96 us a layer for 1 / 4 / 8 rows at 988k, on the 7900 XT).

How it was built, what was tried and dropped, and a decode step of `xtx-xt-4x262k` traced kernel by kernel:
[journey.md](journey.md#22-four-conversations-of-262k-or-one-of-1m-the-kv-in-host-ram-2026-10-10) and
[journey.md](journey.md#25-a-decode-step-kernel-by-kernel-2026-10-11-and-12).
