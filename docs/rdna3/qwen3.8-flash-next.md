# Qwen3.8-Flash-Next: the model this build is tuned for

Qwen3.8-Flash-Next is a 125B-parameter mixture of experts with about 6B active per token, trained to 262,144 positions.
Two checkpoints of it are served: [NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) (135 GB on disk)
and [EXL3 3.05 bpw](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) (85 GB), the same model in less RAM, and
faster. Every profile was written for it, and [benchmarks.md](benchmarks.md) is its full set of measurements; this
page says what it runs on and where each figure is.

## Running it

```bash
rdna3/download.sh nvfp4                                                  # or: rdna3/download.sh exl3-3.05
rdna3/serve.sh --check --model ~/models/Qwen3.8-Flash-Next-NVFP4         # what fits in your RAM
rdna3/serve.sh xtx-xt --model ~/models/Qwen3.8-Flash-Next-NVFP4          # two cards; xtx or xt for one
rdna3/serve.sh xtx-xt-4x262k --model ~/models/Qwen3.8-Flash-Next-exl3-3.05bpw      # four conversations of 262,144
rdna3/serve.sh xtx-xt-4x262k --model ~/models/Qwen3.8-Flash-Next-NVFP4 --agents 3  # three with NVFP4
rdna3/serve.sh xtx-xt-1m --model ~/models/Qwen3.8-Flash-Next-exl3-3.05bpw          # one conversation of up to 1M
```

The API reports the model as `qwen3.8-flash-next`. Every step: [getting-started.md](getting-started.md).

## Contexts and conversations at once

On the 128 GB reference machine (RX 7900 XTX + RX 7900 XT); RAM is what the server locks after its start.

| Cards | Start with | Holds | NVFP4 | EXL3 3.05 bpw |
|---|---|---|---:|---:|
| one XTX or XT | `xtx` / `xt` | 1 conversation of 131,072 tokens | 74 GiB | 53 GiB |
| one XTX or XT | `xtx --ctx 262144` / `xt --ctx 262144` | 1 conversation of 262,144 tokens, decode 18-27 % slower ([measured](benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)) | 74 GiB | 53 GiB |
| XTX + XT | `xtx-xt` | 4 requests sharing 262,144 tokens | 85 GiB | 63 GiB |
| XTX + XT | `xtx-xt-4x262k --agents 2` | 2 conversations of 262,144 each | ~90 GiB | |
| XTX + XT | `xtx-xt-4x262k --agents 3` | 3 conversations of 262,144 each | 97 GiB, with little else running | |
| XTX + XT | `xtx-xt-4x262k` | 4 conversations of 262,144 each | does not fit 128 GB (~104 GiB) | 82 GiB |
| XTX + XT | `xtx-xt-1m` | 1 conversation of up to 1,000,000 | not tried | ~80 GiB |
| XTX + XT, 64 GB of RAM | `xtx-xt --low-ram` | 4 requests sharing 262,144 tokens | no | 52 GiB, on a machine kept for the server |

- A conversation of 262,144 tokens kept in RAM costs 6.9 GiB on two cards (14,144 bytes per token and card);
  `rdna3/serve.sh --check --model DIR` counts what your machine holds, and how `--agents` sizes the pool is in
  [long-context.md](long-context.md#how-many-conversations-at-which-context).
- Past 262,144 tokens the model runs beyond the positions it was trained on (`xtx-xt-1m` extends its rope table):
  see [Quality](#quality-past-262144-tokens). `--agents` with a longer `--ctx` is refused for this model.
- Neither K/V-in-RAM profile is agent-validated with this model. How to count RAM, and 64 GB:
  [limits.md](limits.md#how-much-ram-do-i-need).

## Speeds

One request alone, MTP head on, a conversation grown from 9k tokens to the profile's context
([method and every table](benchmarks.md#summary)):

| | Decode | Reading a new block | Agent turn |
|---|---:|---:|---:|
| `xtx-xt`, NVFP4 | 115-142 tok/s | 3160-4030 tok/s | 0.55-0.65 s |
| `xtx-xt`, EXL3 3.05 bpw | 135-172 tok/s | 3490-3770 tok/s | 0.45-0.46 s |
| `xtx`, NVFP4 | 46-55 tok/s | 2350-2900 tok/s | 1.18-1.28 s |
| `xtx`, EXL3 3.05 bpw | 68-75 tok/s | 2380-2680 tok/s | 0.79-0.91 s |
| `xt`, NVFP4 | 37-43 tok/s | 2180-2630 tok/s | 1.30-1.39 s |
| `xt`, EXL3 3.05 bpw | 54-60 tok/s | 2160-2420 tok/s | 0.90-1.03 s |

Several requests at once, the MTP head, precision and images: [benchmarks.md](benchmarks.md).

## Four conversations of 262,144 tokens (`xtx-xt-4x262k`)

Four conversations on distinct Python stdlib contexts (no shared prefix, planted values to retrieve), EXL3 3.05 bpw,
an earlier build on which three and four requests did not verify drafts yet:

| Step | Result |
|---|---|
| 4 cold prompts of 255.7-257.9k tokens sent together | read one after another: 1,027,138 tokens in 463 s (2218 tok/s), every answer right |
| 4 next turns together (257-260k, ~800 new tokens each) | first token after 3.0-4.2 s, decode 29.4-30.1 tok/s each |
| 2 next turns together (259-261k) | first token 1.8-2.9 s, decode 57.2 and 60.6 tok/s |
| 1 next turn alone (261k) | first token 1.8 s, decode 91.3 tok/s (94.1 on `xtx-xt` at 237k, K/V in VRAM) |
| 4 turns together to the cap | each conversation ends at exactly 262,144 tokens (1,048,576 in the pool at once), no error |
| 1 more turn | refused at once: `prompt is too long: 262188 tokens > 262144 maximum` (`context_length_exceeded`) |
| Peaks | 7900 XTX 23.24 of 23.98 GiB, 7900 XT 17.10 of 19.98 GiB; 77.1 GiB of RAM locked, 31.9 GiB left available |

The same four on a later build (one pass): the same scores, the cold reads in 445 s, 29.6-31.6 tok/s each decoding
together, 95.1 alone at 259k. Three and four requests now verify drafts, 2 rows each: +6-9 % at three, +3-6 % at four
greedy, -0.3 to +2.5 % at T 0.6 (a 300k-token pool, 768-token answers:
[benchmarks.md](benchmarks.md#several-requests-and-agents-at-once-xtx-xt)).

One request, EXL3 3.05 bpw (`rdna3/bench/depth_sweep.py`, greedy, one pass): decode 107-110 tok/s at 25-60k tokens and 101 at 248k;
reading a new block 2340-2430 tok/s at 25-60k and 2020 at 248k. An agent turn of 142-360 tokens takes 0.46-0.59 s to
its first token at 224k. NVFP4 with three contexts: 130-340-token turns at 25k 0.58-0.70 s, a 259,728-token prompt
read in 120 s. `--hybrid` brings no clear gain here: the same sweep -8 % at 8.8k, +3 % at 60k and 123k, within 2 %
elsewhere; four agents at ~257k 28.6-30.3 tok/s each against 28.2-30.2 without it ([cpu-experts.md](cpu-experts.md)).

## One conversation of up to 1M tokens (`xtx-xt-1m`)

EXL3 3.05 bpw, cold reads of stdlib code with nothing shared, then a 700-token greedy answer:

| Context | Prompt reading | Decode | `xtx-xt` (K/V in VRAM, 250k context) |
|---|---:|---:|---|
| 118k | 2376 tok/s | 84.2 tok/s | 2185 / 90.6 tok/s |
| 237k | - | 88.5 tok/s | 2128 / 94.1 tok/s |
| 498k | 2014 tok/s | 93.0 tok/s | - |
| 988k | 1780 tok/s (9.3 min) | 84.7 tok/s | - |

The rows come from successive builds: the 498k and 988k ones have both decode fixes of
[journey.md](journey.md#22-four-conversations-of-262k-or-one-of-1m-the-kv-in-host-ram-2026-10-10) (the non-coherent host
memory and the indexer's split top-k), the 118k and 237k decode only the first, the 118k read neither. The 7900 XTX
peaked at 23.20 of 23.98 GiB (sysfs, desktop included) during a 1M read.

An agent conversation on a 498k-token context: first turn 245 s, the next two 4.2 and 2.3 s to the first token (the
prefix is reused). The pool is shared: up to four requests run at once, together within 1M tokens.

### Quality past 262,144 tokens

- **Retrieval** (Python stdlib files with their default values replaced by random ones, so that memory cannot answer,
  plus notes inserted between files; one request asking every question): 100 % from 29k to 988k tokens.
- **A harder set at 988k** (30 code questions, 6 notes, 3 two-hop notes that point to another): 32 of 36. The three
  two-hop questions fail, the answer quoting the pointer note. With the indexer's budget doubled to 4096 (a config
  edit) the same four miss (read at 1551 tok/s, decode 75.5): the sparse attention's selection is not the cause.
- **Next-token loss** on a 988k-token text (this repository's code and docs): 0.46-0.79 nats per token at every depth,
  with no rise past 262k.

## The K/V in RAM against the K/V in VRAM

On an earlier build, before the decode cache, a request alone decoded a few percent slower than with the K/V in VRAM:
at 118k, EXL3 3.05 bpw, 90.6 tok/s in VRAM, 86.6 on the host with a 262k page table, 84.2 with the 1M one (the kernels
read the K/V across PCIe, and the wider table costs a few percent more); not measured again. It reads prompts a little
faster: the VRAM the K/V no longer takes goes to the expert cache (~11.3k experts per card instead of 9.8k on `xtx-xt`,
earlier builds). With NVFP4 and four conversations, benchmark tools running beside the server, the machine ran out of
memory: three is the most on 128 GB.

## Memory

RAM by profile is in the table [above](#contexts-and-conversations-at-once); where it goes and how the figures are
taken: [limits.md](limits.md#how-much-ram-do-i-need). VRAM while serving and the expert cache of each profile:
[benchmarks.md](benchmarks.md#memory-while-serving-xtx-xt).

## Limits

- On the agentic benchmark (29 planted bugs to fix in long agent sessions, an earlier build) it fixed 12 and 18 with
  NVFP4 (two runs) and 13 with EXL3 3.05 bpw (one run): too few runs to rank the two.
- The K/V-in-RAM profiles were measured mostly with EXL3 3.05 bpw, on earlier builds than the summary of
  [benchmarks.md](benchmarks.md); `xtx-xt-1m` is untested with NVFP4.
- More: [limits.md](limits.md).
