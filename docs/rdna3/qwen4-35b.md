# Qwen4-35B-A3B: the 35B model of the same family

Qwen4-35B-A3B ([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)) is a
35B-parameter mixture of experts with about 3B active per token. It has the architecture of Qwen3.8-Flash-Next at a
smaller size: 40 layers (30 GatedDeltaNet, 10 sparse attention), 256 experts per layer with 8 picked per token, four
residual streams, the n-gram embedding tables read from disk, an MTP draft head and a vision tower. The checkpoint is
47 GB on disk. The same `ft serve`, the same settings files and the same options serve it.

Everything on this page was measured on an RX 7900 XTX + RX 7900 XT machine, MTP head on. The tables call the
setups by their [names](profiles.md#names): `xtx-xt` is the two cards with the K/V in VRAM, `xtx-xt-4x262k` the two
with the K/V in host RAM (`--agents 4`), `xtx` and `xt` one card. `--hybrid` and `--low-ram` have not been run with this
model.

## Running it

```bash
rdna3/download.sh qwen4-35b                                             # 47 GB into ~/models/Qwen4-35B-A3B-NVFP4
rdna3/serve.sh --check --model ~/models/Qwen4-35B-A3B-NVFP4             # what fits in your RAM
rdna3/serve.sh --model ~/models/Qwen4-35B-A3B-NVFP4                     # two cards: up to four requests sharing 262,144 tokens
rdna3/serve.sh --model ~/models/Qwen4-35B-A3B-NVFP4 --agents 4          # four concurrent requests of 262,144 tokens each
rdna3/serve.sh --model ~/models/Qwen4-35B-A3B-NVFP4 --agents 4 --vision # the same, with image input
rdna3/serve.sh --model ~/models/Qwen4-35B-A3B-NVFP4 --agents 3 --ctx 1000000    # three of 1M
rdna3/serve.sh --model ~/models/Qwen4-35B-A3B-NVFP4 --gpus 1 --ctx 262144       # one card of two, the full 262,144
```

The API reports the model as `qwen4-35b-a3b` (`--served-name` changes it). Tool calls and thinking use the parsers of
Qwen3.8-Flash-Next (`qwen3_coder`, `qwen3`), picked automatically; `reasoning_effort` (`low`, `high`, `xhigh`) and
`chat_template_kwargs: {"enable_thinking": false}` work as the checkpoint's chat template defines them. A request
whose `chat_template_kwargs` already names a thinking setting (`enable_thinking`, as some clients always send) is
rendered with those alone: its effort then goes inside them, `"reasoning_effort": "low"` beside `enable_thinking`.
An effort of `none` or `off` turns thinking off, `ultra` means `xhigh`, and any other value is refused with HTTP 400.

## Contexts and concurrent requests

The model is trained to 1,048,576 positions, so `--ctx` goes past 262,144 with nothing else changed, and `--agents N`
gives N requests that context each
([how the context, the pool and the requests fit together](long-context.md#how-many-requests-at-which-context)).
On the 128 GB reference machine; RAM is what the server locks after its start, without `--vision` (+3 GiB on two cards, +2 on one):

| Cards | Options | Holds | RAM locked |
|---|---|---|---:|
| one XTX or XT | | 1 request of 131,072 tokens | 26 GiB |
| one XTX or XT | `--ctx 262144` | 1 request of 262,144 tokens, decode 4-5 % slower ([measured](benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)) | 26 GiB |
| XTX + XT | | 4 requests sharing 262,144 tokens | 32 GiB |
| XTX + XT | `--agents 4` | 4 requests of 262,144 each | 47 GiB |
| XTX + XT | `--agents 6` | 6 requests of 262,144 each | 58 GiB |
| XTX + XT | `--agents 6 --ctx 500000` | 6 requests of 500,000 each | 88 GiB |
| XTX + XT | `--agents 3 --ctx 1000000` | 3 requests of 1,000,000 each | 88 GiB |
| XTX + XT | `--ctx 1000000` | 1 request of 1,000,000, or several sharing them | 47 GiB |

`rdna3/serve.sh --check --model DIR` lists how many requests of 262,144, 500,000 and 1,000,000 tokens your
machine's RAM holds; room for 262,144 tokens costs 5.5 GiB, one of 1,000,000 21 GiB. Six is the most run
together, and the two 88 GiB rows leave a 128 GB machine little room (below).

Where 30 GiB stay free beside it, the server also loads the model's n-gram table into RAM, in the seconds after its start:
+19 GiB (`FREETOKEN_PLE_RAM`, [options.md](options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram)). New prompts of
13-20k tokens are then read 11 % faster. Its log says `PLE table in RAM`, or that the table stays on disk; `FREETOKEN_PLE_RAM=0` in
the [profile](profiles.md) keeps it there.

Measured on an earlier build (the runs of several conversations with `--vision`), each conversation grown by blocks of
this repository's source and documentation, with a value planted in each block and asked back at every step:

| `xtx-xt-4x262k` with | RAM locked | VRAM peak, XTX / XT | Run | Result |
|---|---:|---:|---|---|
| `--ctx 1000000` (a pool of 1,050,000) | 46.9 GiB | 17.4 / 13.9 GiB | one conversation to 983,685 tokens | 7 of 7 values; blocks read at 6,144 tok/s at the start, 4,035 at the end |
| `--agents 6` | 60-62 GiB | 19.0 / 14.7 GiB | six conversations at once to 230k-251k | 12 of 12 values |
| `--agents 6 --ctx 500000` | 90-91 GiB | 21.2 / 17.0 GiB (six short requests) | six requests of 3k tokens at once; six conversations at once to ~250k on a pool of 3,150,000 | all answered; 12 of 12 values |
| `--agents 3 --ctx 1000000` | 93 GiB with a pool of 3,150,000 | 21.7 GiB on the XTX | three conversations at once to 976k-993k, three times | 7 of 7 values in each |

- With 90 GiB and more locked, the 126 GiB machine keeps 18-19 GiB available and the XTX 2-3 GiB of VRAM: little room
  for a desktop and other programs.
- While several conversations are being read, the others barely decode (0.7-10 tok/s) and a turn can wait 19-37 s for
  its first token; alone, a turn on a cached conversation starts in 0.2-0.3 s at any of these depths.
- Two runs out of about ten ended with a GPU fault on the XTX at the moment every request started decoding together on
  a server just started (once with three 1M conversations, once with six requests); the server had to be started
  again. The same runs passed every other time and the cause is not known.

## Speeds

One request alone, MTP head on, a conversation grown from ~10k tokens ([method](benchmarks.md#how-the-numbers-are-taken),
[every step](#depth-sweep-two-cards-and-one)):

| Cards | Options | Up to | Decode | Reading a new block | Agent turn |
|---|---|---:|---:|---:|---:|
| XTX + XT |  | 250k | 244-274 tok/s | 7240-9020 tok/s | 0.20-0.25 s |
| XTX |  | 120k | 144-152 tok/s | 5770-6490 tok/s | 0.26-0.30 s |
| XTX | `--ctx 262144` | 250k | 137-148 tok/s | 4500-6310 tok/s | 0.32-0.35 s |
| XT |  | 120k | 128-135 tok/s | 5440-5840 tok/s | 0.33-0.36 s |
| XT | `--ctx 262144` | 250k | 124-130 tok/s | 5030-5790 tok/s | 0.40-0.42 s |

On two cards a prompt of 238,160 tokens the cache does not hold is read in 28.6 s.

Four conversations of 223k to 240k tokens started at the same moment (917k tokens in all, real text, `--vision` on):
all four were read within 147 s, the twelve values asked for at different depths of the four prompts were all
returned exactly, the following turns started in 0.2-2.1 s and wrote 88-98 tok/s each while the other conversations
were still being read or answered (an earlier build). No error in the server's log.

Decode is greedy unless said. On two cards a greedy text written with drafts can change from one run to the next: past
four rows a step's sums are taken in another order, and how many rows a step has follows the drafts kept
(`FREETOKEN_SPEC_VERIFY_M=1`, no drafts, repeats its text). Read in one batch with other new prompts, a prompt's values
round differently (a relative difference of a few 1e-3 after the first layer, as a noise of 5e-4 on the embeddings
gives) and a greedy text can branch after a few tokens.

### Several requests at once

`xtx-xt-4x262k --agents 6`, temperature 0.6, 600 tokens each on eight prompts chosen hard to predict (code, proofs,
prose), requests sent together:

| Requests at once | Each | Together |
|---:|---:|---:|
| 1 | 309-316 tok/s | 309-316 tok/s |
| 2 | 188-191 | 376-383 |
| 3 | 164-166 | 491-497 |
| 4 | 150-153 | 600-610 |
| 6 | 125-126 | 751-755 |

(Medians of three rounds, two servers; one request alone goes from 222 to 347 tok/s with its prompt.)

With this checkpoint `rdna3/serve.sh` lets every running request verify drafts at full depth and picks each step's rows
from the step times measured here (`FREETOKEN_SPEC_STEP_COSTS`, `FREETOKEN_INT8_ROWS_MAX=16`:
[options-internals.md](options-internals.md)): a step of this model costs ~6 ms plus ~1 ms a row.

Six tool-using agents at once (an earlier build; thinking on, temperature 0.6, up to 60 turns each, conversations grown
to 59k-149k tokens): all six ended, no repeated tool call, no error; a turn's first token came after 0.48 s (median; 0.97 s for one
turn in ten), turns of 200 tokens or more wrote 74 tok/s each (median). Eight agents on the same six conversations'
server: all eight ended; a turn then waits for a free slot (first token 2.4 s median, 4.4 s for one in ten, 20 s at
worst) and no conversation is read again from its start.

While one conversation reads a long prompt the others keep writing, eight steps after each chunk of the read
(`FREETOKEN_DECODE_INTERLEAVE`, [options.md](options.md)): three requests writing beside a cold read of 99k tokens
went silent for 2.0 s at most, and the read went at 8,150 tok/s instead of 8,530.

A turn's first token on one conversation of 109k tokens, by what the turn adds (a tool result): 150-180 tokens
0.12-0.13 s, 330-410 0.13-0.16 s, 1,200-1,420 0.25-0.27 s, 2,870-4,500 0.49-0.72 s, 8,230-11,350 1.14-1.45 s.

## Thoughts that never end, tool calls that repeat

Seen with an orchestrator and five sub-agents reviewing code (thinking on, temperature 0.6, 32,768 tokens a response at
most):

- **A thought that fills the response.** Some turns think until the token limit and return nothing. One such turn (a
  118k-token conversation) sent again 12 times: 3 reached the limit, 25,079 tokens in the median. At the model card's
  thinking settings (temperature 1.0, `top_p` 0.95, `top_k` 20): none of 12, 6,862 tokens in the median; 1.0 instead
  of 0.6 writes 202 tok/s instead of 207 on one request and the same 89 tok/s each on six. With
  `FREETOKEN_THINK_BUDGET=8192` ([options.md](options.md#sampling)) at 0.6: all 12 end with a tool call or an answer,
  8,283 tokens in the median, 7 of them cut at the budget; three other turns that had reached the limit, six replays
  each: 18 of 18 end so. A budget of 4,096 or 16,384 does the same on the first turn (4,168 and 16,455 tokens in the
  median). The whole review (three rounds, about ten sub-agents) given 1,500 s:

  | Setting | Ended | In |
  |---|---:|---|
  | temperature 0.6, no budget | 1 of 4 | 793 s; the others in their first or second round, one in the repeated call below |
  | temperature 1.0, no budget | 0 of 1 | second round; thoughts up to 96k characters |
  | 0.6, budget 8,192 | 1 of 2 | 764 s; the other in its second round |
  | 0.6, budget 4,096 | 2 of 2 | 1,216 s and 1,446 s |

  A cut thought often goes on in the next turn: with 4,096 two sub-agents took 53 thoughts each, restarting the same
  analysis after a tool call. The budget bounds what one response can waste, not how long an agent works.

  `presence_penalty` 1.0 is no cure. Four such turns sent again 12 times each, six at once, at 0.6, without and with
  it (median thinking tokens; replays that reached the limit): 25,079 -> 5,637 (3 -> 0); 17,950 -> 14,816 (the thought
  looping on one line in 5 -> 3 replays); 25,601 -> 16,121 (3 -> 0); and one turn it makes worse, 87 -> 8,722
  (0 -> 1). It costs no speed (239 tok/s on one request, 80 each on six). `frequency_penalty` 0.5 shortens the
  thoughts and breaks their sentences: not usable.

  Some of these thoughts are a literal loop, one line written again 21 to 146 times.
  `FREETOKEN_THINK_LOOP=N` ([options.md](options.md#sampling)) cuts a thought at the N-th copy of a line: the looping
  turn above with 6, 12 replays: none loops, all 12 end with a tool call, 3 were cut (one on a line of a list it was
  going through, not a loop: thoughts that do not loop repeat a line up to 7 times, so 10 is the safer value). It does
  not shorten the thoughts that wander without repeating (15,458 tokens in the median). The whole review three times
  with 10: two ended (1,259 s and 1,109 s), one was in its third round at 1,500 s; 2 of 508 responses were cut, both
  went on to a tool call, and 5 reached the token limit, none of them on a repeated line. Off by default.

  What the long thoughts are: the work itself. Asked to find bugs in code it has already read, the model reviews it
  inside the thought, one function after the other (91-100 % of the lines unique), then calls its tools. A thought is
  short (under ~2,000 tokens) or long (over ~10,000) with little in between, so count the long ones, not a median.
  Long in 77 of 114 replays of the four turns above; the Q8_0 GGUF: 37 of 60; `reasoning_effort` `low`: 31 of 48;
  temperature 1.0 on the whole review: 22 responses of 342 at 8,000 tokens or more against 43 of 509 at 0.6. None of
  these is a cure.

  What the response limit does to them: the four turns sent 12 times each with 65,536 tokens a response instead of
  32,768. Nine of the 48 thoughts pass 32,768; six of them end by themselves, at 33,186 to 43,487 tokens, with their
  tool calls, and three fill the 65,536. The whole
  review twice with 65,536: both ended (in ~1,200 s and ~1,490 s); of 355 responses five pass 32,768, four of them
  end by themselves (32,817 to 52,543 tokens) and one fills the 65,536. Twice with 32,768 on the same build: both
  ended too (~1,260 s and ~950 s), two of 296 responses lost to the limit. So a client that lets a response run to
  65,536 tokens (OpenCode: the model's `limit.output`) loses fewer thoughts to the limit, and the review is no
  shorter for it.
- **The same tool call again and again.** A sub-agent that had closed every thought empty since its first turn (35 of
  40 replays of that first turn do) sent the same `grep` 681 times, one a response, each answered "No matches found".
  Sampling does not break it: a request taken deep in the loop gives the same call 20 times out of 20 at temperature
  0.6, at 1.0 and with `presence_penalty` 1.0. A refusal does: with the last result replaced by "this exact call was
  already made, it cannot give new information", 0 of 20 repeat it and 16 of 20 start thinking and conclude. The
  refusal has to come early, from the agent harness (the third identical call with the same result): after three
  refusals in a row 16 of 20 repeat the call again. With such a guard in the harness, a run above had four calls
  refused in two sub-agents (one sent its call three more times before moving on); both went on to their reports.

## Depth sweep, two cards and one

One conversation grown to the setup's maximum context, as in [benchmarks.md](benchmarks.md#how-the-numbers-are-taken)
(`rdna3/bench/depth_sweep.py`, medians of two passes): TG is decode over answers the model composes, at temperature
0.6, PP the speed of reading the new block, the turn the time to the first token of a following ~1k-token turn.

| Depth | `xtx-xt` TG | PP new | turn | `xtx` TG | PP new | turn | `xt` TG | PP new | turn |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11k | 267.1 | 9020 | 0.23 s | 150.2 | 5770 | 0.29 s | 133.4 | 5680 | 0.35 s |
| 16k | 274.3 | 8010 | 0.20 s | 151.3 | 6010 | 0.26 s | 134.9 | 5470 | 0.33 s |
| 25k | 253.4 | 8610 | 0.20 s | 144.3 | 6490 | 0.28 s | 129.4 | 5840 | 0.33 s |
| 38k | 256.4 | 8320 | 0.22 s | 152.4 | 6070 | 0.29 s | 128.0 | 5490 | 0.34 s |
| 58k | 272.9 | 8070 | 0.22 s | 150.8 | 6180 | 0.30 s | 133.9 | 5570 | 0.34 s |
| 85k | 261.6 | 8020 | 0.22 s | 147.1 | 6160 | 0.28 s | 128.3 | 5540 | 0.34 s |
| 119k | 262.9 | 7430 | 0.23 s | 149.6 | 6080 | 0.30 s | 130.4 | 5440 | 0.36 s |
| 170k | 244.1 | 7990 | 0.24 s | | |  | | |  |
| 212k | 248.9 | 7750 | 0.23 s | | |  | | |  |
| 250k | 244.1 | 7240 | 0.25 s | | |  | | |  |

TG and PP in tok/s. Decode hardly slows down with depth on any of the three. On two cards it follows the kind of text:
345 tok/s in the median for new code, 252 for an opinion on the files, 218 for prose (162 / 148 / 139 on the XTX, 144 /
129 / 123 on the XT); a text the model copies goes faster still, up to ~500. Two cards write 1.7 times as fast as the XTX
alone: a step takes less time (every expert is in VRAM, where the XTX alone holds 74 % of them), and keeps more guesses
(both draft up to 5 tokens a step, as many as their own step times make worth it).

`rdna3/bench/quick_bench.py` (three runs each: 512 tokens on a short prompt, a cold 8.35k-token read, an agent turn) gave
238-241 tok/s, 0.92-0.93 s and 0.17 s on `xtx-xt`; 143-150 tok/s, 1.32-1.62 s and 0.22 s on `xtx`; 129-132 tok/s,
1.43-1.44 s and 0.27 s on `xt`. No error in the servers' logs.

## Memory

| | VRAM, XTX (24 GiB) | VRAM, XT (20 GiB) | RAM locked |
|---|---:|---:|---:|
| after the start, `xtx-xt-4x262k` | 17.1 GiB | 13.9 GiB | 46.7 GiB |
| after a 240k-token conversation, `xtx-xt-4x262k` | 17.4 GiB | 14.2 GiB | |
| after the start, `--agents 6` | 18.2 GiB | 15.0 GiB | 58.5 GiB |
| after the start, `xtx-xt` (K/V in VRAM) | 21.6 GiB | 18.3 GiB | 32.0 GiB |
| after a depth sweep to 260k, `xtx-xt` | 21.8 GiB | 18.5 GiB | |
| after the start, `xtx` | 21.4 GiB | | 25.1 GiB |
| after a depth sweep to 124k, `xtx` | 21.7 GiB | | |
| after the start, `xt` | | 18.0 GiB | 25.1 GiB |
| after a depth sweep to 124k, `xt` | | 18.4 GiB | |

The XTX's figures include the 0.8-0.9 GiB the desktop of the machine takes on it. `--vision` adds 3 GiB of RAM and
0.4 GiB on each card, 2 GiB of RAM on one card alone.

On two cards every expert of the model stays in VRAM (the expert cache holds all 10,240 of them), so a decode step
waits for none.
The K/V of this model takes 11,267 bytes per token and card: a 262,144-token conversation costs 5.5 GiB of RAM with
the K/V in host RAM, and `rdna3/serve.sh --check --model DIR` computes what your machine holds from these figures.
With `xtx-xt-4x262k` the XTX keeps about 6.5 GiB free beside that desktop.

## What the checkpoint needs from the engine

- **Tokenizer.** The release keeps a tokenizer class of its own at the root (remote code) and a conventional copy with
  the Jinja chat template in `tokenizer-compat/`. The server loads that copy when the root has no `tokenizer.json`
  (`freetoken.utils.hf.tokenizer_file`); the draft vocabulary reads the same file.
- **Message text is never a control token.** The release's encoder keeps the text of a conversation apart from the
  protocol's control tokens; the template's flat string cannot. The server encodes the conversation as that encoder
  does, so a `</think>` or an `<|im_end|>` in a file an agent reads stays text, and reads an answer's control tokens
  by their ids, so an argument that names them comes back whole
  ([`FREETOKEN_QWEN4_SEGMENTS`](options-internals.md#qwen4-35b-a3b-specifics)).
- **The GGUF files' pre-tokenizer.** The GGUF conversions name their pre-tokenizer `qwen4`. It is read as the
  release's: its split pattern, whole-word merges ignored. (Unknown names fall back to GPT-2's split, under which a
  file encoded 17 % more tokens than the release's tokenizer does: 3,221 instead of 2,754 for 12,000 characters of
  Python, a blank line two tokens instead of one.) Checked token for token against `tokenizer-compat/`
  (`tests/models/test_gguf_qwen4_tokenizer.py`).
- **Architecture name.** `Qwen4MoeForConditionalGeneration` is registered on the Qwen3.8-Flash-Next model class.
- **Residual streams of 2,048.** The combine of the four streams done inside the host-memory all-reduce
  (`FREETOKEN_HOST_AR_HC_COMBINE`) accepted widths above 2,048 only; it now takes this model's. With it on and off the
  model wrote the same text, character for character, on six prompts of about 500 tokens.

## The DFlash2 draft model: slower than the MTP head here

`RadixArk/Qwen4-35B-A3B-Dflash2` (five layers, 0.4B parameters, a block of 8 tokens a pass) is a causal DFlash 2 draft,
a variant `--speculative-algorithm dflash` refuses. Tried with an experimental change that is not in the tree (a block
row attending only the rows before it), on one RX 7900 XTX, since that draft path runs on one card only. Eight greedy
600-token answers with thinking off (code in three languages, French and English prose, JSON, a proof), the second of
two rounds:

| `xtx` | tok/s over the eight answers | each answer | tokens kept a step |
|---|---:|---:|---:|
| no drafts (`--no-mtp`) | 102.1 | 101.8-102.4 | 1 |
| MTP head (the profile) | 154.2 | 135-162 | 1.7-2.0 |
| DFlash2 draft | 100.5 | 72-190 | 1.9-2.8 |

The draft keeps a little more than the MTP head but its step is about twice as long (8 rows verified through the
per-layer loop, ~22 ms against ~12 ms), so it only wins where the text is very predictable (the proof: 190 tok/s).
Its card reports 4.3-5.8 tokens a step on math and code benchmarks with thinking on; whether the gap comes from the
text or from the experimental change was not settled, and its answers were not the same text as the two other rows'.

## Precision against the Q8_0 file

The reference is the Q8_0 GGUF (`unsloth/Qwen4-35B-A3B-GGUF`, served on both cards with
[`FREETOKEN_GGUF_DENSE_BF16`](options.md)). Both read the same 458,044 tokens (eleven files of this repository as raw text, six requests of agent sessions of
12k to 118k tokens) and each position's 40 most likely next tokens are compared (`FREETOKEN_DUMP_PROMPT_TOPK`). The
floor is the NVFP4 checkpoint against itself, on two cards and on one: the same weights, sums in another order.

| Positions | | NVFP4 vs Q8_0: same first choice | KL | floor: same first choice | KL |
|---|---:|---:|---:|---:|---:|
| the model's own turns (thoughts, answers, tool calls) | 101,202 | 97.1 % | 0.013 | 98.0 % | 0.006 |
| ... where the first choice is given 0.9 or more | 74,282 | 99.99 % | | 100.00 % | |
| files as raw text | 35,007 | 92.7 % | 0.034 | 94.8 % | 0.016 |
| user messages | 3,019 | 86.8 % | 0.102 | 91.9 % | 0.064 |
| tool results | 259,281 | 80.2 % | 0.533 | 83.1 % | 0.429 |
| system prompt (the tool definitions) | 59,535 | 67.7 % | 0.454 | 71.5 % | 0.353 |

On what the model writes, NVFP4 picks Q8_0's token 97.1 % of the time where two runs of NVFP4 itself agree 98.0 %,
and the distance to Q8_0 is about twice the floor everywhere. The low figures are positions the model only reads, and
they are low in the floor too: the text of the tool definitions is 10 to 25 times more sensitive to rounding than
Python or prose at equal confidence, with Q8_0 as with NVFP4 (the same block read under a 0.55 and a 0.50 split of the
two cards: KL 0.334 with NVFP4, 0.339 with Q8_0; Python 0.009 and 0.011).

What amplifies the rounding is the routing of the experts. The router is nearly flat over its first choices and its
bf16 logits are coarse: the eighth and the ninth expert are exactly tied at 28-55 % of a layer's positions, so a 2 %
difference in a layer's input sends a third of the positions to another set of eight experts, and the difference
grows from layer to layer. A one-card server made to route like the two-card one agrees with it on the first choice
at 95.3 % of the tool definitions' positions (KL 0.018) instead of 58.5 % (0.90), and at 98-99 % of Python, prose and
a tool result (KL 0.004-0.005 instead of 0.025-0.031). It is the model's router, not a kernel: nothing to switch.
The turns the model writes after such text are not sensitive in this way (the first row of the table).

## Not measured

- Any agentic benchmark.
- The quality of answers under a thinking budget: a problem that needs a longer thought is answered from a cut one.
- The quality of its answers past 262,144 tokens beyond the retrieval of planted values.
