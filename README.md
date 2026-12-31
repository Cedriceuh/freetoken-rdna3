# freetoken-rdna3

![freetoken-rdna3: Qwen4-35B-A3B, Mistral 5 Nano and Qwen3.8-Flash-Next on RX 7900 XTX / XT](docs/rdna3/assets/social-preview.png)

**Run big Mixture-of-Experts models on your own PC with one or two AMD Radeon RX 7900 XTX / XT cards.** You get a local server with an OpenAI- and Anthropic-compatible API: chat apps, coding agents
(OpenCode, Claude Code) and your own scripts use it like a cloud API, with 262k tokens of context per request (up
to 1M, and several requests at once: [by model](#contexts-and-concurrent-requests)), while the model runs on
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
| Mistral 5 Nano | 95B parameters, ~7B used per token | [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 63 GB | a 95B model on two cards or on one, up to 1M tokens of context |

A checkpoint is one compressed version of a model's weights; "bpw" is bits per weight
([glossary](docs/rdna3/README.md#terms-used-in-these-pages)). On the maintainers' agentic benchmark (29 planted bugs to
fix in long agent sessions, an earlier build), Qwen3.8-Flash-Next fixed 12 and 18 with NVFP4 (two runs) and 13 with
EXL3 3.05 bpw (one run), and Mistral 5 Nano fixed 18 (one run): too few runs to rank them. Qwen4-35B-A3B was not run
on it.

## What you get on your cards

Find your cards, then compare the models. Every speed below is for **one request running alone**, on a conversation
that grows from ~10k tokens to the full context ([method](docs/rdna3/benchmarks.md#how-the-numbers-are-taken)); requests
running together share the cards, and each one is slower.

- **RAM locked**: what the server takes of your system RAM for as long as it runs, whatever the number of requests.
- **Writing**: the speed of the answer (decode), on text the model composes; text it copies, such as a file it rewrites,
  goes faster.
- **Reading**: the speed at which a new part of the prompt is processed.
- **Agent turn**: the wait before the first token when ~1k tokens (a tool result) are added to a conversation.

**RX 7900 XTX + RX 7900 XT** (up to 4 requests at once, sharing 262k tokens of context)

| Model | RAM locked | Writing | Reading | Agent turn |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 32 GiB | 276-334 tok/s | 10080-12280 tok/s | 0.12-0.18 s |
| Mistral 5 Nano, MXFP4 experts | 52 GiB | 137-144 tok/s | 6050-7380 tok/s | 0.47-0.57 s |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | 63 GiB | 114-133 tok/s | 3510-3830 tok/s | 0.53-0.62 s |
| Qwen3.8-Flash-Next, NVFP4 | 85 GiB | 109-121 tok/s | 3320-4150 tok/s | 0.80-0.92 s |

**One RX 7900 XTX** (1 request, 131k tokens of context; 262k with `--ctx 262144`, at a lower decode speed)

| Model | RAM locked | Writing | Reading | Agent turn |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 26 GiB | 204-245 tok/s | 7560-8310 tok/s | 0.18-0.22 s |
| Mistral 5 Nano, MXFP4 experts | 49 GiB | 79-85 tok/s | 4320-5060 tok/s | 1.05-1.13 s |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | 53 GiB | 67-70 tok/s | 2390-2770 tok/s | 1.12-1.18 s |
| Qwen3.8-Flash-Next, NVFP4 | 74 GiB | 52-56 tok/s | 2240-2780 tok/s | 1.68-1.84 s |

**One RX 7900 XT** (1 request, 131k tokens of context; 262k with `--ctx 262144`, at a lower decode speed)

| Model | RAM locked | Writing | Reading | Agent turn |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 26 GiB | 168-185 tok/s | 6300-7190 tok/s | 0.25-0.29 s |
| Mistral 5 Nano, MXFP4 experts | 49 GiB | 65-71 tok/s | 3990-4340 tok/s | 1.17-1.22 s |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | 53 GiB | 56-60 tok/s | 2180-2490 tok/s | 1.20-1.28 s |
| Qwen3.8-Flash-Next, NVFP4 | 74 GiB | 44-46 tok/s | 2040-2440 tok/s | 1.76-1.94 s |

Every measurement, by model: [Qwen4-35B-A3B](docs/rdna3/qwen4-35b.md), [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md) ([benchmarks](docs/rdna3/benchmarks.md)), [Mistral 5 Nano](docs/rdna3/mistral5-nano.md).

## How much RAM

The server keeps its RAM for as long as it runs, and the system and your programs need ~30 GiB beside it (25 at the
least). With the default context (several requests of 262k tokens each take more:
[by model](#contexts-and-concurrent-requests)):

| | With 64 GB of RAM | With 128 GB of RAM |
|---|---|---|
| Qwen4-35B-A3B, NVFP4 | yes on one card (26 GiB); on two cards with little else running (32 GiB) | yes |
| Qwen3.8-Flash-Next, EXL3 3.05 bpw | with `--low-ram`, on a machine kept for the server: 52 GiB locked on two cards, 47 on one | yes (63 GiB on two cards, 53 on one) |
| Qwen3.8-Flash-Next, NVFP4 | no | yes (85 GiB on two cards, 74 on one) |
| Mistral 5 Nano, MXFP4 experts | no | yes (52 GiB on two cards, 49 on one) |

The 64 GB column is what `rdna3/serve.sh --check` counts for such a machine; `--low-ram` was measured under a 56 GiB
limit on the 128 GB reference machine. No 64 GB machine was tried
([64 GB](docs/rdna3/limits.md#can-it-run-with-64-gb-of-ram), [how to count](docs/rdna3/limits.md#how-much-ram-do-i-need)).

## What else you need

| | |
|---|---|
| GPUs | one or two RX 7900 XTX (24 GB) / RX 7900 XT (20 GB); other cards: [which GPUs](docs/rdna3/limits.md#which-gpus) |
| Disk | the model (47 to 139 GB, [above](#models)) and ~27 GB for the image (~29 GB more while it builds) |
| System | Linux x86_64 with the in-kernel `amdgpu` driver, and Docker. ROCm, PyTorch and the rest come inside the image |

`rdna3/serve.sh --check` looks at your machine, says what is missing and what fits in your RAM. It changes nothing.

## Quick start

```bash
git clone https://github.com/Cedriceuh/freetoken-rdna3 && cd freetoken-rdna3
rdna3/serve.sh --check                                   # what this machine has, what fits (no image yet: expected)
docker build -f Dockerfile.rdna3 -t freetoken-rdna3:latest .    # once; pulls a 25 GB ROCm base image
rdna3/download.sh qwen4-35b                              # 47 GB into ~/models: Qwen4-35B-A3B, the smallest model
rdna3/serve.sh --model ~/models/Qwen4-35B-A3B-NVFP4      # on the two largest cards, or the only one
```

For Qwen3.8-Flash-Next: `rdna3/download.sh nvfp4` or `rdna3/download.sh exl3-3.05`, then `--model` with the directory
the download prints (its NVFP4 checkpoint loads in ~1.5 minutes on the reference machine). For Mistral 5 Nano:
`rdna3/download.sh mistral5-nano` (63 GB into `~/models/NemoChonk-Nano-95B-A7B-Preview`), the same way.
The first start of a new image also compiles GPU kernels for a few minutes. The server is ready when `curl -s http://127.0.0.1:1919/health` answers `"ok"`. Then, from another terminal:

```bash
curl -s http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello! Who are you?"}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

**The same on a web page**: `rdna3/ui.py` opens a local page (Python alone, nothing to install) that checks the machine,
lets you choose the model, the cards, the context and the number of concurrent requests with the RAM and VRAM they
take, starts the server and shows it running.

Every step explained, with client set-ups and running it as a service:
[docs/rdna3/getting-started.md](docs/rdna3/getting-started.md).

## What you can do with it

- **Chat** from any app that speaks the OpenAI API: base URL `http://127.0.0.1:1919/v1`, model `qwen4-35b-a3b` or
  `qwen3.8-flash-next` (the server answers whatever name a request carries), any API key.
- **Run coding agents**: OpenCode through the OpenAI API (the client every agent measurement here used), or a client
  of the Anthropic API such as Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:1919`; not measured here). Tool calls
  and thinking are supported. On two cards four requests run at once, more with `--agents N`, so sub-agents work in parallel. Set-ups:
  [connect a client](docs/rdna3/getting-started.md#7-connect-a-client).
- **Work on long inputs**: 262,144 tokens per request on two cards; on one card 131,072 by default and 262,144
  with `--ctx 262144`, which trades decode speed for it
  ([measured](docs/rdna3/benchmarks.md#one-card-with-the-full-262144-tokens---ctx-262144)). `--agents N`
  gives N requests a full context each, and `--ctx` goes up to 1M tokens
  ([by model](#contexts-and-concurrent-requests)).
- **Switch between conversations**: one pushed off the GPUs is kept in system RAM and resumes in ~2 s instead of being
  read again.
- **Send images** with `rdna3/serve.sh ... --vision` ([images](docs/rdna3/limits.md#images-vision)).
- **Script it** with any OpenAI or Anthropic SDK, or serve your network (`--host 0.0.0.0`, add an API key:
  [security](docs/rdna3/limits.md#anything-else-to-know)).

## Contexts and concurrent requests

`rdna3/serve.sh --model DIR` picks the cards and their settings by itself. Three options change what the server holds:

| Option | Default on two cards | Default on one card |
|---|---|---|
| `--gpus`: which cards | the two largest | the only one (`--gpus 1` to use one of two) |
| `--ctx`: the longest context of a request | 262,144 tokens | 131,072 tokens |
| `--agents`: requests at once, each with a full context | four sharing one context | one |

A conversation nobody is writing in costs nothing here: what counts is how many requests are read or answered at the same
time. Past 262,144 tokens in all, the attention data moves from VRAM to system RAM, at the price of RAM;
`rdna3/serve.sh --check --model DIR` lists what yours holds. On the 128 GB reference machine:

| Model | One card | Two cards | Two cards, `--agents` | Longest context |
|---|---|---|---|---|
| [Qwen4-35B-A3B](docs/rdna3/qwen4-35b.md#contexts-and-concurrent-requests), NVFP4 | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 4 of 262k in 47 GiB, 6 of 262k in 58 GiB, 6 of 500k or 3 of 1M in 88 GiB | 1M, as trained |
| [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md#contexts-and-concurrent-requests), EXL3 3.05 bpw | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 4 of 262k in 82 GiB | 1M (~80 GiB), past the 262k it was trained to |
| [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md#contexts-and-concurrent-requests), NVFP4 | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 3 of 262k in 97 GiB (four do not fit 128 GB) | 262k measured |
| [Mistral 5 Nano](docs/rdna3/mistral5-nano.md#contexts-prefix-cache-and-memory), MXFP4 experts | 1 of 131k, or of 262k with `--ctx 262144` | 4 sharing 262k | 4 of 262k in 61 GiB | 1M, as trained (61 GiB) |

With four agents at 257-260k tokens each, Qwen3.8-Flash-Next EXL3 3.05 bpw writes 29.6-31.6 tok/s for each of them
and, with four conversations of 223-240k tokens, Qwen4-35B-A3B 88-98 (both on earlier builds). How it works:
[long context](docs/rdna3/long-context.md).

The settings were measured on an RX 7900 XTX, an RX 7900 XT and the two together. Two identical cards or a 16 GB card
start with estimated ones, and the script says so. If you run such cards, please open an issue with your numbers. Every
setting, other cards, and names for fixed setups: [profiles](docs/rdna3/profiles.md).

## Options and what they cost

The figures above are for a server started without other options. These options of `rdna3/serve.sh` change them:

| Option | Use it when | System RAM | VRAM | Speed |
|---|---|---|---|---|
| `--vision` | you send images | +2 to +3 GiB | 0.4 GiB of the first card, of both with Qwen4-35B-A3B | unchanged on two cards, writing 1.5-2 % slower on one |
| `--low-ram` | you have 64 GB of RAM and run Qwen3.8-Flash-Next EXL3 3.05 bpw | -11 GiB | unchanged | unchanged, but going back to a conversation that left the cards means reading it again (31-56 s for 116k-205k tokens, instead of 0.3 s) |
| `--hybrid` | you have one card and run Qwen3.8-Flash-Next NVFP4 | unchanged | unchanged | writing +46 % on an XTX, +51 % on an XT; every CPU core is busy meanwhile, and the same prompt may not give the same answer twice |
| `--no-mtp` | you want to turn off the draft head, which is on by default and only makes writing faster | -1 to -2 GiB | unchanged | writing falls from 100-124 to 73-81 tok/s on two cards, from 50-56 to 42-50 on an XTX |

Measured with: `--vision`, Qwen4-35B-A3B for the memory and Qwen3.8-Flash-Next for the speed; `--low-ram`, on two
cards; `--hybrid` and `--no-mtp`, earlier builds and Qwen3.8-Flash-Next NVFP4. Every setting, including the ones already chosen for you:
[options](docs/rdna3/options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram).

## Documentation

| I want to | Read |
|---|---|
| install it and connect my tools | [getting started](docs/rdna3/getting-started.md) |
| fix something that goes wrong | [troubleshooting](docs/rdna3/troubleshooting.md) |
| know if my RAM, GPUs or model will work | [limits and FAQ](docs/rdna3/limits.md) |
| run one model: how to start it, its contexts, speeds, memory and limits | [Qwen4-35B-A3B](docs/rdna3/qwen4-35b.md), [Qwen3.8-Flash-Next](docs/rdna3/qwen3.8-flash-next.md), [Mistral 5 Nano](docs/rdna3/mistral5-nano.md) |
| know what an option costs in RAM and VRAM | [options at a glance](docs/rdna3/options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram) |
| see the settings a start gets, or adapt them to other cards | [profiles](docs/rdna3/profiles.md), [options](docs/rdna3/options.md) (the settings you or a profile choose; the switches on by default: [internals](docs/rdna3/options-internals.md)) |
| run several long requests at once (`--agents`, `--ctx`) | [long context](docs/rdna3/long-context.md) |
| use the CPU for part of the experts (`--hybrid`) | [CPU experts](docs/rdna3/cpu-experts.md) |
| see every measurement | [benchmarks](docs/rdna3/benchmarks.md) |
| understand the engine | [how it works](docs/rdna3/how-it-works.md), [decisions](docs/rdna3/decisions.md), [the journey](docs/rdna3/journey.md) (what was tried, kept and dropped) |
| contribute | [CONTRIBUTING](CONTRIBUTING.md), [testing](docs/rdna3/testing.md), [maintaining](docs/rdna3/maintaining.md) |

For LLM agents: [`llms.txt`](llms.txt) indexes everything, [`AGENTS.md`](AGENTS.md) explains how to work on the code.

## Status

Tested on one machine: RX 7900 XTX + RX 7900 XT (gfx1100), Threadripper 3970X, 128 GB DDR4, ROCm 10.2 in the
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
