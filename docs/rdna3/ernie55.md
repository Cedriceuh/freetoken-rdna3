# ERNIE 5.5 Flash Preview: 280B on two cards, split by layers

ERNIE 5.5 Flash Preview (`Xylolabs/ERNIE-5.5-Flash-Preview-GGUF`, Q3_K_M, Apache-2.0) is a 280B-parameter mixture of
experts, 14B active: 43 layers, 512 sigmoid-routed experts with 10 picked per token plus one shared, a 2048-wide latent
MoE, four residual streams (mHC), hybrid compressed attention on 37 layers and MLA-DSA on 6, a MultiMax head, and a
1,048,576-token trained context. The Q3_K_M checkpoint is 129 GiB, 119.4 GiB of it experts, so the experts are shared
between the cards and system RAM.

This family is served by a **model-specific server**, not by `ft serve`: `rdna3/profiles/ernie55-q3km.env` sets
`ENTRY=pair`, and `rdna3/serve.sh` starts `python3 -m freetoken.models.ernie55.pair_server`. The engine's multi-GPU is
tensor-parallel; this server is a **layer split** instead: one copy of each layer's weights, layers 0-21 on the first
card and 22-42 plus the head on the second, a process a card, a 32 KB handoff a step.

## Where the experts live

- **In VRAM, for good**: each card seats its most-routed experts (the profile's `SLOTS` minus 400 a card: 1,550 and
  2,100), chosen by a routing profile shipped with the package. Those are not kept in RAM.
- **In RAM**: every other expert of the card's layers (~99 GiB), copied once at the load. The file's pages are then
  released: **the drive is not read after the load**.
- **The other 400 slots a card** are a pool. A prefill streams the experts a chunk routes to through it; a decode step
  promotes into it an expert that keeps being asked for (by decayed use count, with a margin), and computes every other
  route that is not on the card with a **CPU pool**, straight from RAM.

## Running it

```bash
rdna3/serve.sh ernie55-q3km --model /path/to/ERNIE-5.5-Flash-Preview-Q3_K_M          # 2 requests x 32,768 tokens
rdna3/serve.sh ernie55-q3km-1x262k --model /path/to/ERNIE-5.5-Flash-Preview-Q3_K_M   # 1 request x 262,144
rdna3/serve.sh ernie55-q3km-2x262k --model /path/to/ERNIE-5.5-Flash-Preview-Q3_K_M   # 2 requests x 262,144, 115 GiB
rdna3/serve.sh ernie55-q3km-3x262k --model /path/to/ERNIE-5.5-Flash-Preview-Q3_K_M   # 3 requests x 262,144, 115 GiB
# the expert tier's counters per request: -- --stats; a request that names no temperature: -- --default-temperature 0.6
```

The server speaks the same HTTP surface as the engine's: `/health` (`"status": "loading"` while the model builds,
`"ok"` after), `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/tokenize`, SSE streaming, and what a
monitor reads: `/v1/stats`, `/v1/requests` (the finished requests, paged from a cursor) and the engine's
`Prefill batch` / `Decode batch` log lines.
`temperature: 0` is greedy; any other temperature samples with top-k then top-p. Two requests are served at once,
each on its own cache and capture set. A streamed request whose client goes away ends at its next token and frees
its slot.

**Chat and tools.** `/v1/chat/completions` renders the release's own chat template (thinking off), with the
request's `tools` in it, and answers in the chat shape: a `message` (or `delta` chunks when streamed, with the usage
in a last chunk when `stream_options.include_usage` asks for it). The model writes its calls as
`<ernie:tool_call>` blocks; the server returns them as `tool_calls` with JSON arguments typed by the tool's schema
(`finish_reason: "tool_calls"`), and reads a client's earlier calls back into the model's own form, so the next turn
continues the tokens the slot already holds. `max_tokens` is cut to what the context still holds instead of being
refused: an agent asks for its whole output limit at every turn.

**A conversation's next turn prefills only what is new.** Each session slot remembers the tokens its caches hold. A
request whose prompt continues all of them (the previous prompt, then the previous answer sent back token for token)
resumes at their end. One that departs from them earlier -- an answer re-tokenized differently, an edited last message,
another question on the same document -- resumes at the last snapshot of the caches taken before the change: a slot
keeps six, at the ends of the prefill chunks, closer together towards the prompt's end
([`FREETOKEN_ERNIE_SNAPSHOTS`](options.md)), so a change near the end reads at most a chunk again (a 34k-token
prompt whose final question changes: 5.3 s instead of 71 s). A prompt no slot holds takes the slot used the longest
ago and prefills from the start; with [`FREETOKEN_ERNIE_PARK_TOKENS`](options.md) (set by `ernie55-q3km-3x262k`) the
conversation that was there waits in host RAM and comes back in under a second at its next turn instead of being
read again (186 s for 97k tokens). `usage.prompt_tokens_details.cached_tokens` reports what was reused. Two conversations
of ~1.3k new tokens a turn, alternating up to 14.6k tokens each: 4.4-5.1 s of prefill a turn where a full prefill of
the conversation is 4-24 s; a prefill chunk costs ~2 s of expert copies whatever its length (the experts that serve
few of its rows are computed by the CPU pool instead, [`FREETOKEN_ERNIE_PREFILL_CPU_ROWS`](options.md)), which is
that turn's floor. Without parking, when every slot is held by a live conversation one more request takes the oldest
one's place, and that conversation prefills once from the start when it comes back.

## Measured on the reference machine (RX 7900 XTX + RX 7900 XT, 125 GiB of RAM)

| what | value |
|---|---|
| prefill | a 29k-token prompt in **47.4 s (612 tok/s)** (58 s for the first request after an image's first boot, which compiles kernels), a 3.9k-token one in **8.4 s**; the next turn of a conversation a slot holds prefills its new tokens only: **4.4-5.1 s** for 1.3k of them, **0.2 s** for none |
| decode, one request | **38-45 ms a token (22-26 tok/s)** on new text; **25-31 ms (32-40 tok/s)** on an answer that repeats text the context holds (code copied from the prompt, a list in a fixed shape): card 0 then starts the next token on a guess ([`FREETOKEN_ERNIE_SPECULATE`](options.md)). How much an answer repeats varies from run to run, and so does this gain |
| decode, two requests | **48-51 ms a token each (36-38 tok/s together)** |
| drive | read at the load (~95 s to `/health`; ~170 s the first time an image runs, while its kernels compile), then **0.0-0.2 GiB** over the requests above |
| VRAM | 19.4 GiB of the 20 GB card, 23.5 of the 24 GB one, with two requests' caches and a 4,096-token prefill chunk in flight |
| host RAM | ~105 GiB in the container (cap 110), ~99 of it experts |
| context | `ernie55-q3km`: 2 requests x 32,768 (measured at 40,960). `ernie55-q3km-1x262k`: 1 x 262,144 -- a 198k-token prompt prefills in 514 s (386 tok/s), decode 50.9 ms a token, 109.1 GiB of the 110 GiB cap. `ernie55-q3km-2x262k`: 2 x 262,144 under a **115 GiB** cap -- prompts of 97k and 108k tokens prefill in 194 and 216 s (~500 tok/s), decode 50 ms a token alone and 59 ms each together, 110.2 GiB. `ernie55-q3km-3x262k`: 3 x 262,144 under the same 115 GiB cap -- three prompts of 260,4xx tokens sent at once (the whole context) each answer with the 11 facts planted along them. They are read one after the other, the first in 402 s (648 tok/s); an answer decodes while the next prompt is read (~257 ms a token then), so the three 420-token answers are complete after 510, 952 and 1,307 s; decode 83 ms a token each for the three at once (12.0 tok/s each, 36 together), 56 ms for one; a follow-up turn on each starts in 2 to 3 s; 113.4 GiB at the most, the host keeping 7 GiB available, and 1.1 GiB of the 24 GB card left to a desktop. Three agent conversations growing from 60k, 90k and 120k tokens over 14 turns: a turn of ~2k new tokens starts in 8.2 s (median) |

A decode token is ~22 ms on the first card and ~20 ms on the second. About half of it is the weights' own read
(10.3 GiB a token: the Q8_0 projections, ten experts a layer, the fp32 routers); the rest is the layers' ~40 small
kernels each and the CPU pool, which computes the routes whose expert is not on the card (about a quarter of them)
at ~0.1 ms a route while the card runs its own. A layer is one captured graph with no host step inside: the router
remaps its ids through a slot table on the card, and kernels ring the CPU pool and wait for it. While a request
decodes, each process keeps its card at its working clocks through the other card's turn.

A one-row step is bound by the weight bytes it reads (~300 MB a layer), so the file's Q8_0 projections and the head
stay at the file's size on the cards (int8 values + fp16 scales) and one row reads them with a single GEMV launch; a
prefill chunk rebuilds the bf16 matrix and runs the same GEMM as before.

## What is exact, and what is not

- **The forward follows the release's configuration**, including the per-head query norm of the compressed-attention
  layers (`qk_norm_type: per_head`). There are no golden dumps of the reference implementation; the checks are a CPU
  reference of the same formulas and the model's own next-token prediction of real text (mean NLL 1.09 on a 3.8k-token
  source file, 73 % top-1).
- **A request's text depends on what is resident.** A route computed by the CPU pool and the same route on the card
  differ by about 2 % of the largest output (different activation quantization in the two kernels), so two runs of one
  prompt can diverge after a few dozen tokens, and a request served beside another is not guaranteed its solo text.
- **A prefill is not reproducible bit for bit at this chunk size.** The engine's batched expert kernel returns a few
  percent of a 4,096-row chunk's rows one bf16 step apart from one call to the next (it is exact at 1,024 rows), and
  this model's routing turns such a step into different logits: two prefills of the same 3,300 tokens agree on 95 %
  of their next-token choices, with the same mean NLL. A resumed conversation is inside that same spread.
- **The checkpoint's precision** is Q3_K_M (vendor: held-out KL 0.0648, top-1 91.1 %). Nothing here re-quantizes it.

## Limits

- **`TESTED=0`**: no agentic benchmark pass has run on this family.
- **RAM is the budget.** With this checkpoint the machine has ~4 GiB to spare at 32,768 tokens. A longer context
  takes VRAM from the expert slots, and each slot fewer is 5.7 MiB more RAM: a session at 262,144 tokens is 1.1 GiB
  of caches and ~0.17 GiB of captured graphs a card. One such session leaves ~1 GiB under the 110 GiB cap; two and
  three need the cap at 115 GiB, which leaves a 125 GiB machine 6-7 GiB with nothing else running (three peak at
  113.4 GiB). Without [`FREETOKEN_ERNIE_DSA_SCORE_KERNEL=1`](options.md), which `ernie55-q3km-3x262k` sets, the
  first long prompt a server reads also grows each process by ~7 MiB per 1,000 tokens (1.8 GiB a process at 261k),
  once -- later prompts and sessions add nothing. A smaller expert quantization is what would make more room.
- **A long prompt is read slower than a short one**: a chunk's time grows with what is already read, most of it the
  sparse attention's scoring of every earlier token. 4,096 tokens take ~6 s on an empty context and ~26 s after
  261k (a 261k-token prompt at 262 tok/s); with the scoring kernel, 383 tok/s.
- **Prompts are read one at a time.** Long prompts sent together are read one after the other; the requests that
  already decode keep a share of the cards meanwhile ([`FREETOKEN_ERNIE_DECODE_SHARE`](options.md)).
- **A single request uses the cards in turn** (layer 21 feeds layer 22); a second request fills the gap.

## Knobs

`rdna3/serve.sh ernie55-q3km --model DIR` takes the usual launcher flags; the profile's own keys size the server:

| key | what it does |
|---|---|
| `SLOTS` | expert slots a card, `first,second` (1950,2500). Fewer slots is more RAM; more does not fit the VRAM. |
| `CHUNK` | prefill chunk in tokens (4,096, a multiple of 128). A chunk is a pass over the layers' expert sets, so a larger one copies fewer experts (a 34k prompt, every missing expert copied: 434 tok/s at 2,048, 567 at 4,096) and takes ~0.9 GiB of VRAM a card. |
| `FREETOKEN_ERNIE_SCRATCH`, `FREETOKEN_ERNIE_ATTN_ROWS`, `FREETOKEN_ERNIE_DSA_SCORE_KERNEL` | set by `ernie55-q3km-3x262k` (`400,250`, 2048, 1): a smaller streaming pool on the second card and a prefill chunk's attention in two passes, which leave their VRAM to expert slots, and the scoring kernel that reads a long prompt ~1.5x faster ([options.md](options.md#ernie-55-flash-entrypair)). |
| `FREETOKEN_ERNIE_RESEAT`, `FREETOKEN_ERNIE_PARK_TOKENS` | set by `ernie55-q3km-3x262k` (1, 262144): the VRAM seats follow what the requests decode, so fewer routes are left to the CPU pool as a session goes on; and a conversation that loses its slot waits in host RAM, up to that many tokens in all ([options.md](options.md#ernie-55-flash-entrypair)). |
| `FREETOKEN_ERNIE_LANES` | set by `ernie55-q3km-3x262k` (2): with three requests decoding, a step of one runs on the card while another's waits for its CPU routes; 15 to 16 tok/s each instead of 12.5 to 13.3 ([options.md](options.md#ernie-55-flash-entrypair)) |
| `FREETOKEN_ERNIE_BANK_PIN`, `FREETOKEN_ERNIE_PREFETCH`, `FREETOKEN_ERNIE_PIN_RESEAT_MIB`, `FREETOKEN_ERNIE_PREFILL_CPU_ROWS`, `FREETOKEN_ERNIE_SPILL_ROUTES`, `FREETOKEN_ERNIE_SHARED_HAND` | set by `ernie55-q3km-3x262k` (1, 1, 512, 10, 2000, 1): a prompt's read. The experts in RAM are read by the cards where they are and a layer's are copied while its attention runs; a chunk's few-row and excess experts go to the CPU pool; a chunk crosses to the second card's process in shared memory. A 260k-token prompt at 648 tok/s against 394 ([options.md](options.md#ernie-55-flash-entrypair)). |
| `GPU_ORDER` | which card is which (`0,1`): the second process carries the head, so it wants the larger card. |
| `-- --stats` | per request, each half's tier counters (hits, copies, CPU routes, VRAM). |
| `-- --phases` | per step, the CUDA-event phase split (replays, selects, head). |

The environment switches are in [options.md](options.md#ernie-55-flash-entrypair).
