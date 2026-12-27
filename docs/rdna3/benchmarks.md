# Benchmarks

Everything here was measured on one machine: RX 7900 XTX 24 GB + RX 7900 XT 20 GB (gfx1100, PCIe 4.0 x16 each, no GPU
peer-to-peer), Threadripper 3970X, 128 GB DDR4-3200, Qwen3.8-Flash-Next NVFP4 (RadixArk checkpoint; the
EXL3 checkpoints in [their depth sweep](#depth-sweep-exl3-checkpoints) and
[how-it-works.md](how-it-works.md#exl3-checkpoints)).

The summary and the three depth sweeps are the numbers re-measured at each release
([maintaining.md](maintaining.md#releasing)), except the summary's "Decode, one request" column, which comes from an
earlier build (its two-card rows from before the GatedDeltaNet states moved to RAM,
[journey.md](journey.md#51-the-gateddeltanet-states-the-saved-ones-in-ram-and-which-one-the-cache-gives-up-2026-11-12)).
The sections after them come from earlier builds than the summary and give orders of magnitude; a section that mixes
the two says so.

## How the numbers are taken

- **Servers**: one server per row, started by `rdna3/serve.sh`, each setup as shipped, by its [name](profiles.md#names)
  (`xtx-xt`: the two cards, `xtx` and `xt`: one card; MTP head on), and NVFP4 again
  with `--no-mtp`, with the host settings of
  [troubleshooting.md](troubleshooting.md#long-pauses-in-the-middle-of-a-run). The first server of each checkpoint and
  card count runs a second time once the image's kernel cache is warm, and that run is the one shown: in the first, the
  kernels compile during the depth sweep's first pass (NVFP4 `xtx-xt`: the agent turn at 16k took 3.50 s on the first
  server, 0.62 s on the second).
- **Decode, one request**: tokens/s of 512-token answers after the first token, thinking off: the median of 12 answers
  (6 prompts x 2: English and French prose, code, a recipe) at the sampling of a request that sets none (the
  checkpoint's top-k / top-p, temperature 0.6 from `rdna3/serve.sh`), and 3 greedy answers.
- **Cold prefill (PP)**: an 8.3k-token prompt with nothing cached, time to first token (`rdna3/bench/quick_bench.py`).
- **Depth sweep** (`rdna3/bench/depth_sweep.py`): one conversation grown in steps up to the profile's maximum context.
  The first step is a cold ~8.8k-token read; each later step adds a 6-52k-token block the cache has not seen, like a
  large tool result (ten steps to 260k on two cards, seven to 124k on one). At each step: **TG** = greedy decode over
  256 tokens, **PP** = speed of reading that block, **agent turn** = time to the first token of a following ~1k-token
  turn. Median of two passes, each with its own text. With the MTP head, TG follows how many of its guesses the text
  lets it keep (1.6-3.5 tokens per step): the spread between steps is the text, not noise.

## Summary

| Profile | Decode, one request: sampled / greedy | TG, 9k to max depth | Cold 8.3k prompt (PP) | PP of a new block | Agent turn, 9k -> max | Max depth |
|---|---:|---:|---:|---:|---:|---:|
| `xtx-xt` | 122.1 / 112-119 tok/s | 115-142 tok/s | 2.29 s, ~3640 tok/s | 3160-4030 tok/s | 0.55 -> 0.61 s | 260k |
| `xtx-xt --no-mtp` | 78.7 / 79-80 tok/s | 74-81 tok/s | 2.27 s, ~3670 tok/s | 3090-4090 tok/s | 0.53 -> 0.67 s | 260k |
| `xtx` | 54.9 / 52-56 tok/s | 46-55 tok/s | 3.48 s, ~2400 tok/s | 2350-2900 tok/s | 1.22 -> 1.27 s | 124k |
| `xtx --no-mtp` | 46.0 / 45-48 tok/s | 38-46 tok/s | 3.39 s, ~2460 tok/s | 2410-2890 tok/s | 1.20 -> 1.29 s | 124k |
| `xt` | 42.9 / 41-45 tok/s | 37-43 tok/s | 3.79 s, ~2200 tok/s | 2180-2630 tok/s | 1.33 -> 1.39 s | 124k |
| `xt --no-mtp` | 37.7 / 36-40 tok/s | 32-38 tok/s | 3.74 s, ~2230 tok/s | 2220-2630 tok/s | 1.34 -> 1.42 s | 124k |
| `xtx-xt`, EXL3 3.05 bpw | 134.9 / 120-131 tok/s | 135-172 tok/s | 2.28 s, ~3660 tok/s | 3490-3770 tok/s | 0.45 -> 0.46 s | 260k |
| `xtx`, EXL3 3.05 bpw | 68.9 / 70-71 tok/s | 68-75 tok/s | 3.53 s, ~2360 tok/s | 2380-2680 tok/s | 0.79 -> 0.91 s | 124k |
| `xt`, EXL3 3.05 bpw | 54.1 / 54-57 tok/s | 54-60 tok/s | 3.89 s, ~2140 tok/s | 2160-2420 tok/s | 0.90 -> 1.03 s | 124k |

The EXL3 rows ([how-it-works.md](how-it-works.md#exl3-checkpoints)) were measured the same way, one server per row
started by `rdna3/serve.sh` (on two cards it lowers `--memory-ratio` to 0.77 for EXL3), MTP head on, the same
scripts: the 12 sampled and 3 greedy answers, `quick_bench.py` for the cold read, the depth sweep. The checkpoints
answer differently, so the MTP head keeps a different share of its guesses: read the decode columns across checkpoints
as an order of magnitude. The `xtx --no-mtp` decode answers come from a second server: the first decoded them at
29.8-32.9 tok/s for four minutes, then at the expected speed (43.5 tok/s in `quick_bench.py` right after, its sweep as
above); the second gave 46.0 and 47.1 in two passes from its start (not explained; seen once before on `xt --no-mtp`).

With the head, one request decodes 55 % faster on two cards at the sampling above and 14-19 % faster on one card (the
decode column's earlier build); greedy along the sweep, +55 to +83 % on two cards and +13 to +20 % on one. Reading a
block takes from 2 % less to 6 % longer. With more
requests decoding than `FREETOKEN_SPEC_BS_MAX` (4 in `xtx-xt` and its K/V-in-RAM variants, 1 in the other profiles), the
head only writes its KV: see the tables further down.

Without the head, decode loses 9 % from 9k to 260k on two cards and 13-15 % from 9k to 124k on one card (with it, the
text of each step decides how many drafts are kept). Where the one-card drop comes from (`xtx`, one pass with
`FT_STATS_EVERY=64 FT_MOE_STATS=1`, on an earlier build): the decode step takes ~27 ms of GPU time at 9-16k and ~33 ms
from 25k to 124k, flat beyond 25k, while the expert cache misses ~2.2 then 3.0-3.6 of the 10 experts a layer reads: the
longer context spreads the routing over more experts (the misses do not fall during an answer, so it is not the prefill
evicting the cache), and attention itself adds little.

## Depth sweep, `xtx-xt`

| Depth | TG with the head / without | PP new, with / without | Agent turn, with / without |
|---:|---:|---:|---:|
| 8.8k | 127.1 / 80.5 | 3762 / 3764 | 0.55 / 0.53 s |
| 16.0k | 142.0 / 78.3 | 3156 / 3090 | 0.61 / 0.61 s |
| 25.0k | 135.0 / 74.0 | 3583 / 3610 | 0.59 / 0.63 s |
| 40.0k | 125.8 / 74.1 | 3864 / 4092 | 0.65 / 0.61 s |
| 60.0k | 139.0 / 75.9 | 3735 / 3883 | 0.59 / 0.62 s |
| 86.9k | 125.2 / 75.7 | 4030 / 4087 | 0.59 / 0.60 s |
| 122.9k | 135.3 / 75.1 | 3964 / 4080 | 0.60 / 0.62 s |
| 164.9k | 115.1 / 74.2 | 3838 / 4015 | 0.60 / 0.63 s |
| 206.9k | 116.7 / 73.8 | 3806 / 3862 | 0.62 / 0.61 s |
| 259.8k | 132.0 / 73.5 | 3739 / 3855 | 0.61 / 0.67 s |

Each sweep ran after three `quick_bench.py` runs on the same server. The ~1k-token agent turn takes
0.55-0.65 s at every depth: such a turn reads only its routed experts through the expert cache and reuses the previous
prompt's tokens ([how-it-works.md](how-it-works.md#short-chunks-agent-turns)).

## Depth sweep, one card

| Depth | `xtx` TG with / without the head | `xtx` PP new | `xtx` turn | `xt` TG with / without | `xt` PP new | `xt` turn |
|---:|---:|---:|---:|---:|---:|---:|
| 8.8k | 54.7 / 46.1 | 2396 / 2438 | 1.22 / 1.20 s | 43.0 / 37.5 | 2203 / 2231 | 1.33 / 1.34 s |
| 16.0k | 52.6 / 43.8 | 2644 / 2658 | 1.28 / 1.26 s | 41.4 / 36.0 | 2510 / 2511 | 1.39 / 1.38 s |
| 25.0k | 50.1 / 42.9 | 2900 / 2893 | 1.26 / 1.28 s | 39.8 / 35.3 | 2625 / 2625 | 1.37 / 1.42 s |
| 40.0k | 48.6 / 40.8 | 2700 / 2748 | 1.26 / 1.27 s | 39.0 / 33.9 | 2504 / 2541 | 1.38 / 1.43 s |
| 60.0k | 46.5 / 39.9 | 2353 / 2407 | 1.24 / 1.27 s | 37.4 / 32.7 | 2177 / 2219 | 1.36 / 1.37 s |
| 86.9k | 45.7 / 38.4 | 2613 / 2686 | 1.18 / 1.22 s | 36.7 / 31.7 | 2386 / 2448 | 1.30 / 1.32 s |
| 123.9k | 46.5 / 39.4 | 2524 / 2593 | 1.27 / 1.29 s | 37.4 / 32.6 | 2319 / 2376 | 1.39 / 1.42 s |

PP is the same with and without the head within 5 %; one card reads 8k-token chunks (16k on two). Without the head
the servers fill the PLE rows before each launch (`FREETOKEN_PLE_SYNC` in [options-internals.md](options-internals.md#qwen38-flash-next-specifics)).

## Depth sweep, EXL3 checkpoints

Median of two passes, MTP head on:

| Depth | `xtx-xt` 3.05 bpw TG / PP new / turn |
|---:|---:|
| 8.8k | 135.2 / 3689 / 0.45 s |
| 16.0k | 155.2 / 3525 / 0.46 s |
| 25.0k | 164.0 / 3574 / 0.46 s |
| 40.0k | 154.6 / 3774 / 0.45 s |
| 60.0k | 172.4 / 3684 / 0.46 s |
| 86.9k | 150.7 / 3749 / 0.45 s |
| 122.9k | 167.7 / 3689 / 0.46 s |
| 164.9k | 145.8 / 3631 / 0.46 s |
| 206.9k | 146.6 / 3581 / 0.46 s |
| 259.8k | 161.0 / 3485 / 0.46 s |

| Depth | `xtx` 3.05 bpw | `xt` 3.05 bpw |
|---:|---:|---:|
| 8.8k | 75.2 / 2419 / 0.79 s | 60.1 / 2189 / 0.90 s |
| 16.0k | 74.4 / 2605 / 0.83 s | 60.0 / 2339 / 0.95 s |
| 25.0k | 73.7 / 2678 / 0.87 s | 59.7 / 2417 / 0.99 s |
| 40.0k | 70.1 / 2616 / 0.88 s | 56.2 / 2350 / 1.00 s |
| 60.0k | 70.8 / 2466 / 0.90 s | 56.7 / 2235 / 1.02 s |
| 86.9k | 70.1 / 2376 / 0.89 s | 55.9 / 2155 / 1.01 s |
| 123.9k | 68.0 / 2509 / 0.91 s | 53.8 / 2269 / 1.03 s |

Each cell: TG (tok/s) / PP of the new block (tok/s) / agent turn. On two cards the agent turns take 0.45-0.46 s at 3.05
bpw against 0.55-0.65 s with NVFP4: such a turn copies the routed experts the cache lacks
([how-it-works.md](how-it-works.md#short-chunks-agent-turns)), and a 3.05 bpw expert weighs 1.86 MB against 2.76 MB (not
measured apart).

## One card with the full 262,144 tokens (`--ctx 262144`)

The one-card profiles start with 131,072 tokens of context because a longer context's K/V takes VRAM from the expert
cache, which slows decode down; it is not a limit. `rdna3/serve.sh --model DIR --gpus 1 --ctx 262144` serves
the full 262,144 tokens with each of the three checkpoints. One server per row, MTP head on, one pass of the depth
sweep to 260k once the kernels are compiled; RAM locked is the profile's, the K/V being in VRAM:

| Checkpoint, profile | TG, 9k to 260k | TG at the default context, 9k to 124k | PP of a new block | Agent turn | VRAM peak |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B NVFP4, `xtx` | 145-170 tok/s | 156-179 tok/s | 4490-5360 tok/s | 0.28-0.33 s | 21.8 of 24.0 GiB |
| Qwen4-35B-A3B NVFP4, `xt` | 125-144 tok/s | 138-157 tok/s | 4070-4870 tok/s | 0.34-0.40 s | 17.8 of 20.0 GiB |
| Qwen3.8-Flash-Next NVFP4, `xtx` | 34-43 tok/s | 46-55 tok/s | 2320-2900 tok/s | 1.29-1.68 s | 22.0 of 24.0 GiB |
| Qwen3.8-Flash-Next NVFP4, `xt` | 27-31 tok/s | 37-43 tok/s | 2170-2660 tok/s | 1.38-1.52 s | 18.2 of 20.0 GiB |
| Qwen3.8-Flash-Next EXL3 3.05 bpw, `xtx` | 56-62 tok/s | 68-75 tok/s | 2330-2660 tok/s | 0.93-1.06 s | 21.3 of 24.0 GiB |
| Qwen3.8-Flash-Next EXL3 3.05 bpw, `xt` | 42-45 tok/s | 54-60 tok/s | 2150-2440 tok/s | 1.02-1.15 s | 17.6 of 20.0 GiB |

- The full context costs Qwen4-35B-A3B 5-9 % of its decode speed and Qwen3.8-Flash-Next 18-28 %; reading a prompt
  keeps its speed. No error in the servers' logs.
- The RAM tier keeps the size the profile gives it (`FREETOKEN_HOST_KV_TOKENS=131072`).
- One start out of nine (EXL3 on `xtx`, the first with this context) stopped answering at its first agent turn,
  one thread of the server busy and nothing in its log; the same command then ran twice without it, once with
  an empty kernel cache. Not explained.

## Agent turns on real code (`xtx-xt`)

Conversations built from this repository's own source and docs (77-113k tokens), then 8 turns each: a ~2k-token tool
result and a ~250-token answer, temperature 0.6 (what the reference machine's agent client sends). An earlier build,
when `xtx-xt` verified drafts for at most two requests (`FREETOKEN_SPEC_BS_MAX=2`; now 4):

| Per request | With the head | Without |
|---|---:|---:|
| One conversation: decode | 71.1 tok/s | 55.8 tok/s |
| One conversation: time to the first token of a turn | 1.75 s | 1.73 s |
| Two conversations at once (sub-agents), `FREETOKEN_SPEC_BS_MAX=1`: decode | 31.1 tok/s | 33.2 tok/s |
| Same, `FREETOKEN_SPEC_BS_MAX=2`: decode | 33.6-34.4 tok/s | |
| Two conversations at once: time to the first token | 1.96 s | 1.95 s |

Two requests share each decode step. With `FREETOKEN_SPEC_BS_MAX=1` the head then only writes its KV, so each gets
~31-33 tok/s at ~100k of context, with or without it; with `2` it keeps verifying drafts for both. On the reference
machine's own launcher settings (image input on): 36.4 against 31.6 tok/s each, and with thinking on 38.8
against 34.2 on the turns the two decode together; two conversations of 115k and 121k tokens decoded together with no
out-of-memory retry.

## Several requests and agents at once (`xtx-xt`)

| Workload | Result |
|---|---|
| Decode, 1 / 2 / 3 / 4 requests at once, greedy 512-token answers, counted while every request decodes (median of two passes) | with the head 72.3 / 81.9 / 82.2 / 89.2 tok/s in total (72.3 / 40.9 / 27.4 / 22.3 per request); without it 59.5 / 79.2 / 85.6 / 92.3 (59.5 / 39.6 / 28.6 / 23.1) |
| 1 / 2 / 3 / 4 requests at once, greedy answers of 93-200 tokens, time from the send to the last token (two rounds) | with the head 3.6 / 5.9 / 8.4-8.6 / 10.1 s; without it 4.1-4.2 / 5.9-6.0 / 8.2-8.3 / 9.8 s |
| 5 requests with different sampling settings (greedy, T=1, top-p only, top-k 1000 + top-p decoding together; top-k 20 + top-p queued behind them), 256-token answers | ~27-28 tok/s for each of the 4 decoding together |

In `xtx-xt` and its K/V-in-RAM variants three and four requests verify too, 2 rows each (`FREETOKEN_SPEC_BS_MAX=4`,
`FREETOKEN_SPEC_BS_DEEP=2`), against the setting before (`2` / `2`: 3-4 requests run one row each). On `xtx-xt-4x262k`, greedy 768-token
answers unless noted, tok/s per request, two runs each, a 300k-token pool, the MTP head drafting under each request's
sampling:

| Requests | NVFP4 before -> now | EXL3 3.05 bpw before -> now |
|---|---:|---:|
| 3 at once | 38.4 -> 40.8-40.9 | 44.4 -> 48.3 |
| 4 started 1.5 s apart | 34.2-34.3 -> 35.3-35.4 | 41.0-41.9 -> 43.6-43.7 |
| 4 at once (512 tokens) | 31.3-32.8 -> 33.8-33.9 | 38.3 -> 40.2-40.3 |
| 4 started apart, T 0.6 | 32.4-33.3 -> 32.0-33.5 | 40.5-41.2 -> 41.8-42.0 |
| 1 (four 768-token answers in turn) | 95.9-96.0 -> 95.8-96.0 | 97.0 -> 96.9-97.1 |

With 2 to 4 rows each at four requests (NVFP4, every step at that count): 35.2 tok/s at 2 rows, 31.7 at 3, 30.4 at 4,
31.3 with one row.

With `FREETOKEN_SPEC_BS_MAX=1` (an earlier setting of `xtx-xt`; the untested `xtx-xtx` and `xt-xt` keep it), only a
request decoding alone verifies drafts: with two or more, steps run one row per request and the head only writes its KV,
an eager pass that cost 3-4 % at 3-4 requests on `xtx-xt` (an earlier build); a lone request finishes 13 % sooner.

A request's decode is computed the same way alone or batched (per-row kernels); prompts prefilled in the same batch can
differ at rounding level, as they already do with prefix caching.

## Speculative decoding (MTP head)

`FREETOKEN_MTP=1 FREETOKEN_SPEC_VERIFY_M=4` (adaptive depth), each profile without the head against the same plus the
head (one server per configuration; the odd half of the 120-item set). Greedy answers identical with and without the
head on every profile (5 chat prompts, the 60 items, the 108k-token turns, the functional checks). The
[summary](#summary) and the depth sweeps give one request's decode with and without the head; by kind of work:

| One request, decode tok/s (or time) | `xtx-xt` | `xtx` (2 rows) | `xt` (2 rows) |
|---|---:|---:|---:|
| 3 chat prompts x 2, median | 57.7 -> 74.8 | 38.0 -> 40.3 | 31.2 -> 32.7 |
| 3 agent turns on a 3.5k-token prompt | 51.5 / 58.9 / 54.3 -> 71.8 / 65.4 / 66.5 | 34.9 / 38.5 / 32.4 -> 37.6 / 40.3 / 34.7 | 28.8 / 30.7 / 27.4 -> 29.8 / 31.7 / 28.5 |
| 108k-token prompt, then a follow-up turn | 56.4 / 55.4 -> 71.0 / 76.2 | 35.1 / 35.1 -> 38.0 / 39.0 | 29.1 / 28.8 -> 31.5 / 31.7 |
| Time to the first token of that prompt | 56.8 -> 59.2 s | 78.7 -> 82.4 s | 84.5 -> 88.4 s |
| One 1500-token answer | 59.8 -> 73.9 | - | - |
| 60 code / math items (time) | 296 -> 215 s | 516 -> 473 s | 613 -> 563 s |

On `xtx-xt` a request keeps 1.9-3.9 tokens per step (512-step averages). The one-card columns ran at 2 rows, their
answers identical to plain decode (-: not measured at 2 rows), except their times to the first token, which come from
the run with the two-card step costs below.

On one card the extra rows cost more: its expert cache holds ~2.3k (XT) or ~3.5k (XTX) of the 24.6k experts against
~7k per card on `xtx-xt`, and a 4-row step on the XT misses 8-10 experts per layer against 2-3 in plain decode (all
copied over PCIe): 93-98 ms against ~31. With the two-card step costs (mostly 4 rows) the head made one card slower
(chat prompts: `xtx` 38.0 -> 34.6 tok/s, `xt` 31.2 -> 27.6; the other figures of that run in
[journey.md](journey.md#15-speculative-decoding-with-the-mtp-head-2026-10-01)). At 2 rows (53 ms) the head pays; the
one-card step costs make the adaptive depth keep to 2 rows (`xt`: chat 32.6 / 29.8 / 36.3 tok/s against 30.9 / 28.9 /
32.2 without the head).

Step costs (`xtx-xt`, NVFP4, `FREETOKEN_SPEC_TIMING=64` over decode, concurrency and prompt-reading runs, contexts up
to ~41k tokens; GPU ms per step, phases summed):

| Requests x rows | 1 x 2 | 1 x 3 | 1 x 4 | 2 x 2 | 2 x 3 | 2 x 4 | 3 x 1 | 4 x 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Step (forward + verify + head + draft chain) | 25.3 | 28.8 | 36.4 | 39.7 | 53.1 | 65.0 | 36.3 | 44.5 |
| Of which the forward | 21.4 | 25.2 | 31.7 | 35.5 | 48.6 | 59.1 | 35.6 | 43.9 |
| Steps measured | 1640 | 1745 | 1434 | 25 | 68 | 272 | 1022 | 1022 |

These runs used `FREETOKEN_SPEC_BS_MAX=2`: with three or four requests a step ran one row each and the head only wrote
its KV (now 2 rows each in `xtx-xt` and its K/V-in-RAM variants, [above](#several-requests-and-agents-at-once-xtx-xt)).

## Precision

- **Scored benchmark** (671 items: HumanEval 164, MBPP 257, GSM8K 250; greedy, thinking off): the community ROCm port
  (bf16) 636, the ROCm port this build started from (bf16) 632, the int8-dense builds 635. Two bf16 builds already
  differ by 4 items: no measurable loss.
- **Agentic benchmark** (the author's, private: a coding agent in OpenCode fixing 29 bugs planted in a ~50k-line
  codebase, long sessions, single runs): builds with the int8 attention KV cache fixed 8-9 bugs, builds with the bf16 KV
  12-14. The int8 KV is out of every profile ([options.md](options.md)).
- **What the agentic benchmark covered**: the two-card builds that scored 12-13 had the uneven split, int8 dense layers,
  one MoE all-reduce per block, the split-K GEMVs, the top-k-first sampler, 16k chunks with blocked PLE, expert reuse in
  prefill, the host-memory all-reduce and the tuned prefill tiles (swept again since, on upstream's rewritten prefill
  GEMM, whose NVFP4 answers differ). Added after the last scored build, and checked for exactness instead: the tuned
  decode tiles, up to 4 concurrent requests (a request's decode is identical alone or batched; prompts prefilled
  together, or a prompt read again on its cached prefix, can differ at rounding level), the RAM tier, the sampler
  rework for requests without a small `top_k`, rank
  0's token broadcast, the MTP head's drafts drawn under each request's sampling (exact speculative sampling) and three
  or four requests verifying 2 rows each on `xtx-xt-4x262k` (greedy answers unchanged). The one-card profiles were not
  run on it. A build on ROCm 10 with the MTP head (`xtx-xt`) scored 12 and 18 in two runs; the same build with the EXL3 3.05 bpw
  checkpoint ([how-it-works.md](how-it-works.md#exl3-checkpoints)) scored 13 in one run.
- **Exactness checks**: a fixed set of 120 greedy prompts (not published) gave identical answers for the host-memory
  all-reduce, the tuned NVFP4 tiles (prefill and decode), expert reuse in prefill, a single request on the 4-request
  build, and the review-fix branch against the swept one. Kernel checks prove the blocked prefill MoE and batched decode
  rows identical (`moe_block_check.py`, `int8_rows_check.py`); four conversations pushed out to the RAM tier and brought
  back give the same greedy answers (and `host_kv_check.py` checks the copies).

## Images (`--vision`, `xtx-xt`)

Measured with `rdna3/serve.sh --vision`, images capped at 1024 tokens unless stated otherwise.

**Text with the vision build.** Four sessions ran interleaved (text-only, vision, text-only, vision), each with three
`quick_bench.py` runs; the ranges below span both sessions of each mode:

| | text-only | `--vision` |
|---|---:|---:|
| decode, 512 tokens | 53.1-55.1 tok/s | 53.3-54.3 tok/s |
| cold read, 8.3k tokens | 4.28-4.40 s | 4.37-4.40 s |
| agent turn, ~1.5k new tokens | 1.27-1.29 s | 1.27-1.28 s |
| expert cache (both ranks take the smaller plan) | 7,228 | 7,217 |
| greedy answers, 34 prompts of 20 to 20k tokens (thinking off) | reference | identical in every session |

With the tower on both ranks (a first version), rank 1 planned 351 fewer experts (6,877): rank 1 never encodes, so
it holds no tower.

**Depth, two cards.** The depth sweep of this page ran four times, interleaved (text-only, vision, text-only,
vision). Each ran on a fresh server, with the same unseen text for the two modes of a pass and greedy 256-token
answers (`ignore_eos`). The depths land a little below the sweeps above:

| Depth | TG text (2 passes) | TG `--vision` | PP new, text / vision | Agent turn, text / vision |
|---:|---:|---:|---:|---:|
| 9.2k | 55.3 / 55.4 | 54.5 / 54.0 | 1496 / 1505 | 1.27 / 1.27 s |
| 16.6k | 55.3 / 56.5 | 55.8 / 56.2 | 1840 / 1838 | 1.28 / 1.28 s |
| 35.9k | 54.9 / 55.7 | 55.4 / 55.4 | 1902 / 1890 | 1.33 / 1.33 s |
| 73.9k | 55.3 / 56.1 | 52.5 / 55.3 | 1942 / 1944 | 1.44 / 1.44 s |
| 103.2k | 56.5 / 56.2 | 56.0 / 55.0 | 1878 / 1876 | 1.51 / 1.53 s |
| 139.1k | 54.5 / 55.5 | 56.7 / 53.2 | 1811 / 1806 | 1.66 / 1.67 s |
| 166.3k | 56.1 / 56.1 | 56.4 / 54.6 | 1751 / 1756 | 1.74 / 1.72 s |
| 202.9k | 55.4 / 55.3 | 55.1 / 55.1 | 1727 / 1731 | 1.88 / 1.85 s |
| 232.3k | 56.5 / 57.0 | 54.5 / 56.1 | 1676 / 1676 | 1.94 / 1.93 s |
| 253.5k | 54.7 / 55.2 | 54.5 / 54.3 | 1617 / 1606 | 1.98 / 2.00 s |

At the full depth (255.6k tokens), vision was asked about a screenshot at the end of the conversation. It read the
id in both passes (first token in 2.5 s).

**Depth, one card** (`xtx` and `xt`, two passes of each mode, same method, to 124k):

| Depth | `xtx` TG text | `xtx` TG vision | `xtx` PP text / vision | `xt` TG text | `xt` TG vision | `xt` PP text / vision |
|---:|---:|---:|---:|---:|---:|---:|
| 8.7k | 35.3 / 35.4 | 34.2 / 34.7 | 731 / 939 | 28.1 / 29.0 | 27.9 / 27.9 | 860 / 879 |
| 16.4k | 43.9 / 35.6 | 34.3 / 34.3 | 1417 / 1412 | 34.2 / 28.1 | 27.5 / 28.0 | 1258 / 1264 |
| 32.8k | 35.2 / 34.3 | 34.8 / 34.6 | 1468 / 1468 | 27.7 / 28.2 | 33.5 / 27.2 | 1340 / 1344 |
| 66.1k | 34.8 / 34.7 | 34.0 / 34.2 | 1452 / 1456 | 28.5 / 37.4 | 27.4 / 28.0 | 1328 / 1328 |
| 97.7k | 35.1 / 37.7 | 40.3 / 43.9 | 1397 / 1408 | 28.7 / 36.8 | 33.9 / 27.3 | 1274 / 1277 |
| 123.2k | 35.3 / 38.7 | 34.9 / 41.8 | 1374 / 1378 | 28.9 / 37.3 | 36.0 / 29.0 | 1248 / 1254 |


On one card the tower sits on the only rank, and the expert cache shrinks by ~165 experts: `xtx` 3,653 -> 3,487
(-4.5 %), `xt` 2,420 -> 2,255 (-6.8 %). That is 436 MiB. Measured with the tower alone, the streamed weights and
their staging take 130 MiB, and the first encode takes ~170 MiB more outside PyTorch's allocator (94 MiB of it for
the patch embedding's Conv3d, in MIOpen). Decode loses ~1.5-2 % outside the steps where both modes jump (35-44 tok/s on
the XTX, 33-37 on the XT, depending on the generated text): `xtx` ~35.2 -> ~34.5 tok/s, `xt` ~28.4 -> ~27.8 tok/s.
Prompt reading is unchanged, and the agent turn is 0-1.5 % longer. The screenshot at 125.3k was read in all four vision
passes (first token in 3.2-3.3 s).

**The tower alone** (`rdna3/bench/vision_tower_bench.py`; one card, weights streamed from RAM, seeded random pixels):

| image tokens | pixels | XTX | XT | peak VRAM beyond the weights |
|---:|---:|---:|---:|---:|
| 256 | 0.3 MP | 33 ms | 33 ms | 25 MiB |
| 1024 | 1.0 MP | 91 ms | 107 ms | 97 MiB |
| 2048 | 2.1 MP | 268 ms | 307 ms | 142 MiB |
| 4096 | 4.2 MP | 871 ms | 1012 ms | 253 MiB |
| 8192 | 8.4 MP | 3.2 s | 3.8 s | 371 MiB |
| 16384 | 16.8 MP | 12.1 s | 15.0 s | 742 MiB |

- **Attention memory is linear.** PyTorch's attention runs its AOTriton kernel (`attn_fwd`) on gfx1100, so memory
  grows linearly with the image; nothing ran out of memory up to 16384 tokens.
- **Weight placement.** Streaming the weights from RAM leaves 294 MiB of them in VRAM; keeping them all resident
  (`--mm-encoder-weights gpu`) takes 1034 MiB and gains nothing (106 against 107 ms at 1024 tokens on the XT).
- **Both cards agree.** The XTX and the XT gave bit-identical embeddings at nine sizes from 64 to 8192 tokens.

**Requests** (thinking off, 16 to 120 output tokens):

- **Small print.** A 1920x1080 screenshot of 30 lines of 16-pixel text becomes 1055 prompt tokens at the 1024 cap. 3
  ids of 3 were read, in 1.6 s; at a 2048 cap it was 2087 tokens, 1.9 s, same answers.
- **Concurrent requests.** Four sampled image requests at once were all correct, with 0 rank disagreements under
  `FREETOKEN_TP_SYNC_TOKENS=check`.
- **Repeated image and follow-up turn.** The same image twice in one prompt was answered correctly. A follow-up turn
  reused the cached image prefix (2048 cached tokens, 52 new).
- **Latency.** The first image request after a start took 3.7 s; later ones took 1.8-2.0 s for a 1034-token prompt.
  The first request of any kind after a start takes 1.3-1.9 s, the JIT modules being kept in the kernel-cache volume.

## Memory while serving (`xtx-xt`)

| | Used (MTP head on) |
|---|---|
| XTX VRAM | ~21.3 GiB of 24.0 while decoding (the desktop's share included), up to ~23.7 GiB while a 16k-token chunk is read deep in the context |
| XT VRAM | ~18.0 GiB of 20.0 while decoding, up to ~19.9 GiB while a 16k-token chunk is read deep in the context |
| Host RAM | 82 GiB resident over the two processes, all of it locked (`FREETOKEN_MLOCK`): ~63 GiB of experts (each rank pins its own share of every expert), the RAM tier (4.6 + 4.9 GiB with the snapshots), the rest the processes |

VRAM is the driver's count (`mem_info_vram_used`) sampled twice a second over a depth sweep to 248k: the ~2 GiB left
free per card while decoding is the prefill's working memory, which a deep 16k-token chunk uses almost entirely (56 MiB
left on the XT). Host RAM is what the server's container locks after its start
([how it is counted](limits.md#how-the-ram-figures-are-taken)).

**Every profile and checkpoint** (one server each, `rdna3/serve.sh`): RAM is what the server locks after its start, to the
whole GiB ([how it is counted](limits.md#how-the-ram-figures-are-taken)), and the expert cache the planned size, of 24,576 experts (the same on both cards:
each rank plans on its own free memory, then both take the smaller plan), both from the servers of the summary above
(`xtx-xt` at 262,144 tokens of context; the `xtx-xt` figures of NVFP4 and EXL3 3.05 bpw are the current build's); VRAM, from an earlier build, is the highest `mem_info_vram_used` sampled every
50 ms over an agent-like first turn (a title request decoding while a ~21k-token prompt is read), the decode answers,
`quick_bench.py` and the depth sweep, the desktop's share included.

| | NVFP4 | EXL3 3.05 bpw |
|---|---:|---:|
| RAM locked, `xtx-xt` / `xtx` / `xt` | 85 / 74 / 74 GiB | 63 / 53 / 53 GiB |
| Expert cache, `xtx-xt` / `xtx` / `xt` | 8,114 / 4,003 / 2,774 | 11,261 / 5,567 / 3,732 |
| VRAM peak, `xtx-xt` (XTX / XT of 24,560 / 20,464 MiB) | 23,524 / 20,291 MiB | 24,284 / 19,228 MiB |
| VRAM peak, `xtx` / `xt` | 23,506 / 19,367 MiB | 22,943 / 19,072 MiB |

No GPU queue was stopped by a full VRAM in those VRAM runs.

How to reproduce or check a change: [testing.md](testing.md).
