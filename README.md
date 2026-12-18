# freetoken-rdna3

![freetoken-rdna3: Qwen3.8-Flash-Next (NVFP4, EXL3 3.05 bpw) and Qwen4-35B-A3B (NVFP4) on RX 7900 XTX / XT](docs/rdna3/assets/social-preview.png)

**Run big Mixture-of-Experts models on your own PC with one or two AMD Radeon RX 7900 XTX / XT cards.** You get a local server with an OpenAI- and Anthropic-compatible API: chat apps, coding agents
(OpenCode, Claude Code) and your own scripts use it like a cloud API, with 262k tokens of context per conversation (up
to 1M, and several conversations at once: [by model](#contexts-and-conversations-at-once)), while the model runs on
your hardware.

It is a tuned build of the [FreeToken](https://github.com/FlashML-org/FreeToken) MoE engine for RDNA3 (ROCm). These
models are larger than the cards' VRAM: the experts live in system RAM and the GPUs keep the most used ones; two
unequal cards share the work.

## Models

| Model | Size | Checkpoint | Download | In short |
|---|---|---|---:|---|
| Qwen4-35B-A3B | 35B parameters, ~3B used per token | [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 47 GB | the lightest and the fastest; its speed and memory are measured, the quality of its answers is not |
| Qwen3.8-Flash-Next | 125B parameters, ~6B used per token | [NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | 135 GB | the model this build is tuned for |
| | | [EXL3 3.05 bpw](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) | 85 GB | the same model in less RAM, and faster |
| Mistral 5 Nano | 95B parameters, ~7B used per token | [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 59 GiB | the 95B MoE from Mistral; two cards, 262k with CUDA-graph decode; speed and memory measured |

ERNIE 5.5 Flash Preview (280B parameters, 14B used per token) also has a server and profiles of its own
([ernie55.md](docs/rdna3/ernie55.md)); it needs both cards and nearly all of a 128 GB machine.

A checkpoint is one compressed version of a model's weights; "bpw" is bits per weight
([glossary](docs/rdna3/README.md#terms-used-in-these-pages)). On the maintainers' agentic benchmark (29 planted bugs to
fix in long agent sessions, an earlier build), Qwen3.8-Flash-Next fixed 12 and 18 with NVFP4 (two runs) and 13 with
EXL3 3.05 bpw (one run): too few runs to rank the two. The other models were not run on it.

## What you get on your cards

Find your cards, then compare the models. Every speed below is for **one request running alone**, on a conversation
that grows from 9k tokens to the full context ([method](docs/rdna3/benchmarks.md#how-the-numbers-are-taken)); requests
running together share the cards, and each one is slower.

- **RAM locked**: what the server takes of your system RAM for as long as it runs, whatever the number of requests.
- **Writing**: the speed of the answer (decode).
- **Reading**: the speed at which a new part of the prompt is processed.
- **Agent turn**: the wait before the first token when ~1k tokens (a tool result) are added to a conversation.

**RX 7900 XTX + RX 7900 XT** (profile `xtx-xt`: up to 4 requests at once, sharing 262k tokens of context)

| Model | RAM locked | Writing | Reading | Agent turn |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 32 GiB | 181-281 tok/s | 6000-7000 tok/s | 0.20-0.24 s |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | 63 GiB | 135-172 tok/s | 3490-3770 tok/s | 0.45-0.46 s |
| Qwen3.8-Flash-Next, NVFP4 | 85 GiB | 115-142 tok/s | 3160-4030 tok/s | 0.55-0.65 s |
| Mistral 5 Nano, MXFP4 experts | 51 GiB | 18.0-18.3 tok/s | 1300-1400 tok/s | 1.2-3.0 s |

The Mistral 5 Nano row is its own two-card profile `mistral5-nano-xtx-xt` (4 requests sharing one 262k-token pool):
the decode figure is a 512-token answer (greedy 128-token prompts 18.45 tok/s), the read is a cold 8.3k-token prompt
with the slot cache (5.9-6.3 s), and the full 9k-to-context sweep is not measured for this model yet; details in
[mistral5-nano](docs/rdna3/mistral5-nano.md). ERNIE 5.5 Flash Preview keeps its own profiles and page
([ernie55](docs/rdna3/ernie55.md)): 22-26 tok/s writing and 612 tok/s reading in 105 GiB on its `ernie55-q3km`
profile.

**One RX 7900 XTX** (profile `xtx`: 1 request, 131k tokens of context; 262k with `--ctx 262144`, at a lower decode speed)

| Model | RAM locked | Writing | Reading | Agent turn |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 26 GiB | 156-179 tok/s | 4800-5200 tok/s | 0.26-0.28 s |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | 53 GiB | 68-75 tok/s | 2380-2680 tok/s | 0.79-0.91 s |
| Qwen3.8-Flash-Next, NVFP4 | 74 GiB | 46-55 tok/s | 2350-2900 tok/s | 1.18-1.28 s |

**One RX 7900 XT** (profile `xt`: 1 request, 131k tokens of context; 262k with `--ctx 262144`, at a lower decode speed)

| Model | RAM locked | Writing | Reading | Agent turn |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 26 GiB | 138-157 tok/s | 4400-4700 tok/s | 0.31-0.34 s |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | 53 GiB | 54-60 tok/s | 2160-2420 tok/s | 0.90-1.03 s |
| Qwen3.8-Flash-Next, NVFP4 | 74 GiB | 37-43 tok/s | 2180-2630 tok/s | 1.30-1.39 s |

Every measurement, by model: [Qwen4-35B-A3B](docs/rdna3/qwen4-35b.md), [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md) ([benchmarks](docs/rdna3/benchmarks.md)), [Mistral 5 Nano](docs/rdna3/mistral5-nano.md); ERNIE 5.5 Flash Preview is in [ernie55.md](docs/rdna3/ernie55.md).

## How much RAM

The server keeps its RAM for as long as it runs, and the system and your programs need ~30 GiB beside it (25 at the
least). For the profiles `xtx-xt`, `xtx` and `xt`, whatever the number of requests (several conversations of 262k
tokens each: [by model](#contexts-and-conversations-at-once)):

| | With 64 GB of RAM | With 128 GB of RAM |
|---|---|---|
| Qwen4-35B-A3B, NVFP4 | yes on one card (26 GiB); on two cards with little else running (32 GiB) | yes |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | with `--low-ram`, on a machine kept for the server: 52 GiB locked on two cards, 47 on one | yes (63 GiB on two cards, 53 on one) |
| Qwen3.8-Flash-Next, NVFP4 | no | yes (85 GiB on two cards, 74 on one) |
| Mistral 5 Nano, MXFP4 experts | no | yes (51 GiB on two cards) |

ERNIE 5.5 Flash Preview (280B, Q3_K_M GGUF) is a separate server and profiles needing 105 to 113 GiB on a 128 GB
machine ([ernie55](docs/rdna3/ernie55.md)).

The 64 GB column is what `rdna3/serve.sh --check` counts for such a machine; `--low-ram` was measured under a 56 GiB
limit on the 128 GB reference machine. No 64 GB machine was tried
([64 GB](docs/rdna3/limits.md#can-it-run-with-64-gb-of-ram), [how to count](docs/rdna3/limits.md#how-much-ram-do-i-need)).

## What else you need

| | |
|---|---|
| GPUs | one or two RX 7900 XTX (24 GB) / RX 7900 XT (20 GB); other cards: [which GPUs](docs/rdna3/limits.md#which-gpus) |
| Disk | the model (47 to 139 GB, [above](#models)) and ~27 GB for the image (~29 GB more while it builds) |
| System | Linux x86_64 with the in-kernel `amdgpu` driver, and Docker. ROCm, PyTorch and the rest come inside the image |

`rdna3/serve.sh --check` looks at your machine, says what is missing, which profile fits your GPUs and what fits in your
RAM. It changes nothing.

## Quick start

```bash
git clone https://github.com/Cedriceuh/freetoken-rdna3 && cd freetoken-rdna3
rdna3/serve.sh --check                                   # what this machine has, which profile fits (no image yet: expected)
docker build -f Dockerfile.rdna3 -t freetoken-rdna3:latest .    # once; pulls a 25 GB ROCm base image
rdna3/download.sh qwen4-35b                              # 47 GB into ~/models: Qwen4-35B-A3B, the smallest model
rdna3/serve.sh xtx-xt --model ~/models/Qwen4-35B-A3B-NVFP4      # use the profile --check suggests
```

For Qwen3.8-Flash-Next: `rdna3/download.sh nvfp4` or `rdna3/download.sh exl3-3.05`, then `--model` with the directory
the download prints (its NVFP4 checkpoint loads in ~1.5 minutes on the reference machine). For Mistral 5 Nano:
`rdna3/download.sh mistral5-nano` (59 GiB into `~/models/NemoChonk-Nano-95B-A7B-Preview`), then
`rdna3/serve.sh mistral5-nano-xtx-xt --model ~/models/NemoChonk-Nano-95B-A7B-Preview` (two cards, 262k, 51 GiB RAM).
The first start of a new image also compiles GPU kernels for a few minutes. The server is ready when `curl -s http://127.0.0.1:1919/health` answers `"ok"`. Then, from another terminal:

```bash
curl -s http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello! Who are you?"}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Every step explained, with client set-ups and running it as a service:
[docs/rdna3/getting-started.md](docs/rdna3/getting-started.md).

## What you can do with it

- **Chat** from any app that speaks the OpenAI API: base URL `http://127.0.0.1:1919/v1`, model `qwen4-35b-a3b` or
  `qwen3.8-flash-next` (the server answers whatever name a request carries), any API key.
- **Run coding agents**: OpenCode through the OpenAI API (the client every agent measurement here used), or a client
  of the Anthropic API such as Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:1919`; not measured here). Tool calls
  and thinking are supported. On two cards four requests run at once (six with `xtx-xt-4x262k --agents 6`), so sub-agents work
  in parallel. Set-ups:
  [connect a client](docs/rdna3/getting-started.md#7-connect-a-client).
- **Work on long inputs**: 262,144 tokens per conversation on two cards; on one card 131,072 by default and 262,144
  with `--ctx 262144`, which trades decode speed for it
  ([measured](docs/rdna3/benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)). With the attention K/V moved
  to RAM, several such conversations are held at once, and one can reach 1M tokens
  ([by model](#contexts-and-conversations-at-once)).
- **Switch between conversations**: one pushed off the GPUs is kept in system RAM and resumes in ~2 s instead of being
  read again.
- **Send images** with `rdna3/serve.sh ... --vision` ([images](docs/rdna3/limits.md#images-vision)).
- **Script it** with any OpenAI or Anthropic SDK, or serve your network (`--host 0.0.0.0`, add an API key:
  [security](docs/rdna3/limits.md#anything-else-to-know)).

## Which profile?

A profile holds every setting for one set of cards; `rdna3/serve.sh <profile>` picks the cards by itself and
`rdna3/serve.sh --check` names the one for your machine.

| Your cards | Profile | Context | Requests at once | Status |
|---|---|---:|---:|---|
| RX 7900 XTX + RX 7900 XT | `xtx-xt` | 262k, shared by the requests | 4 | measured |
| one RX 7900 XTX | `xtx` | 131k (262k with `--ctx 262144`) | 1 | measured |
| one RX 7900 XT | `xt` | 131k (262k with `--ctx 262144`) | 1 | measured |
| two RX 7900 XTX | `xtx-xtx` | 262k | 4 | untested |
| two RX 7900 XT | `xt-xt` | 262k | 4 | untested |
| one RX 7900 GRE | `gre` | 65k | 1 | untested |

Mistral 5 Nano has its own two-card profiles: `mistral5-nano-xtx-xt` (262k, decode graphs, 51 GiB locked),
`mistral5-nano-xtx-xt-4x262k` (four 262k conversations in RAM, 67 GiB after `/health`) and
`mistral5-nano-xtx-xt-1m` (native 1,048,576-token context in RAM, 70 GiB after `/health`; details in
[mistral5-nano.md](docs/rdna3/mistral5-nano.md)).

An untested profile is derived from the measured ones, and the script says so when you start one. If you measure one,
please open an issue with your numbers. Details and other cards: [profiles](docs/rdna3/profiles.md).

## Contexts and conversations at once

On `xtx-xt` the four requests share one context of 262k tokens. For each request to get a full context, the XTX + XT
pair keeps the conversations' attention data in system RAM instead of VRAM (profile `xtx-xt-4x262k`), at the price of
RAM: `--agents N` says how many conversations, `--ctx C` how long each can be, and
`rdna3/serve.sh --check --model DIR` lists what your RAM holds. On the 128 GB reference machine:

| Model | One card | Two cards, `xtx-xt` | Two cards, conversations in RAM | Longest conversation |
|---|---|---|---|---|
| [Qwen4-35B-A3B](docs/rdna3/qwen4-35b.md#contexts-and-conversations-at-once), NVFP4 | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 4 of 262k in 47 GiB, 6 of 262k in 58 GiB, 6 of 500k or 3 of 1M in 88 GiB | 1M, as trained |
| [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md#contexts-and-conversations-at-once), EXL3 3.05 bpw | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 4 of 262k in 82 GiB | 1M with `xtx-xt-1m` (~80 GiB), past the 262k it was trained to |
| [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md#contexts-and-conversations-at-once), NVFP4 | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 3 of 262k in 97 GiB (four do not fit 128 GB) | 262k |
| [Mistral 5 Nano](docs/rdna3/mistral5-nano.md#contexts-prefix-cache-and-memory), MXFP4 experts | no | 4 sharing 262k | 4 of 262k in 67 GiB (`mistral5-nano-xtx-xt-4x262k`) | 1M native, with `mistral5-nano-xtx-xt-1m` (~70 GiB) |

With four agents at 257-260k tokens each, Qwen3.8-Flash-Next EXL3 3.05 bpw writes 29.6-31.6 tok/s for each of them
(an earlier build); with four conversations of 223-240k tokens, Qwen4-35B-A3B writes 88-98 tok/s for each. How the
conversations live in RAM: [long context](docs/rdna3/long-context.md).

## Options and what they cost

The figures above are for a profile started as it is. These options of `rdna3/serve.sh` change them:

| Option | Use it when | System RAM | VRAM | Speed |
|---|---|---|---|---|
| `--vision` | you send images | +2 GiB | 0.4 GiB of the first card | unchanged on two cards, writing 1.5-2 % slower on one |
| `--low-ram` | you have 64 GB of RAM and run Qwen3.8-Flash-Next EXL3 3.05 bpw | -11 GiB | unchanged | unchanged, but going back to a conversation that left the cards means reading it again (31-56 s for 116k-205k tokens, instead of 0.3 s) |
| `--hybrid` | you have one card and run Qwen3.8-Flash-Next NVFP4 | unchanged | unchanged | writing +46 % on an XTX, +51 % on an XT; every CPU core is busy meanwhile, and the same prompt may not give the same answer twice |
| `--no-mtp` | you want to turn off the draft head, which is on by default and only makes writing faster | -1 to -2 GiB | unchanged | writing falls from 122 to 79 tok/s on two cards, from 55 to 46 on an XTX |

Measured with: `--vision`, Qwen4-35B-A3B for the memory and Qwen3.8-Flash-Next for the speed; `--low-ram`, on two
cards; `--hybrid`, an earlier build; `--no-mtp`, Qwen3.8-Flash-Next NVFP4. Every setting, including what the profiles already set for you:
[options](docs/rdna3/options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram).

## Documentation

| I want to | Read |
|---|---|
| install it and connect my tools | [getting started](docs/rdna3/getting-started.md) |
| fix something that goes wrong | [troubleshooting](docs/rdna3/troubleshooting.md) |
| know if my RAM, GPUs or model will work | [limits and FAQ](docs/rdna3/limits.md) |
| run one model: how to start it, its contexts, speeds, memory and limits | [Qwen4-35B-A3B](docs/rdna3/qwen4-35b.md), [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md), [Mistral 5 Nano](docs/rdna3/mistral5-nano.md) (ERNIE 5.5 Flash Preview's own server: [ernie55](docs/rdna3/ernie55.md)) |
| know what an option costs in RAM and VRAM | [options at a glance](docs/rdna3/options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram) |
| change or adapt a profile | [profiles](docs/rdna3/profiles.md), [options](docs/rdna3/options.md) (the settings you or a profile choose; the switches on by default: [internals](docs/rdna3/options-internals.md)) |
| know how several long conversations are kept in RAM (`--agents`, `--ctx`) | [long context](docs/rdna3/long-context.md) |
| use the CPU for part of the experts (`--hybrid`) | [CPU experts](docs/rdna3/cpu-experts.md) |
| see every measurement | [benchmarks](docs/rdna3/benchmarks.md) |
| understand the engine | [how it works](docs/rdna3/how-it-works.md), [decisions](docs/rdna3/decisions.md), [the journey](docs/rdna3/journey.md) (what was tried, kept and dropped) |
| contribute | [CONTRIBUTING](CONTRIBUTING.md), [testing](docs/rdna3/testing.md), [maintaining](docs/rdna3/maintaining.md) |

For LLM agents: [`llms.txt`](llms.txt) indexes everything, [`AGENTS.md`](AGENTS.md) explains how to work on the code.

## Status

Tested on one machine: RX 7900 XTX + RX 7900 XT (gfx1100), Threadripper 3970X, 128 GB DDR4, ROCm 10.1 in the
container. Other RDNA3 cards, RDNA4, more than two GPUs and NVIDIA are untested ([limits](docs/rdna3/limits.md)).
Reports from other setups are very welcome.

## Credits and license

A modified version of [FreeToken](https://github.com/FlashML-org/FreeToken) (Apache License 2.0), with ROCm work from
the FreeToken community. What changed from upstream and who wrote what: [NOTICE](NOTICE),
[docs/rdna3/changes-from-upstream.md](docs/rdna3/changes-from-upstream.md), [docs/rdna3/credits.md](docs/rdna3/credits.md).
Upstream's own README: [docs/FREETOKEN_UPSTREAM_README.md](docs/FREETOKEN_UPSTREAM_README.md).

What in this repository is this build's and what is upstream's: `rdna3/`, `Dockerfile.rdna3` and `docs/rdna3/` are this
build's and are all you need to run it; `install.sh`, `scripts/`, `setup.py` and `docs/*.md` come from upstream and
target NVIDIA / CUDA installs: do not use them to install this build.
