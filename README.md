# freetoken-rdna3

![freetoken-rdna3: Qwen3.8-Flash-Next (NVFP4, EXL3 3.05 bpw) and Qwen4-35B-A3B (NVFP4) on RX 7900 XTX / XT](docs/rdna3/assets/social-preview.png)

**Run big Mixture-of-Experts models, from 35B to 280B parameters, on your own PC with one or two AMD Radeon RX 7900
XTX / XT cards.** You get a local server with an OpenAI- and Anthropic-compatible API: chat apps, coding agents
(OpenCode, Claude Code) and your own scripts use it like a cloud API, with 262k tokens of context per conversation (up
to 1M with `xtx-xt-1m`), while the model runs on your hardware.

It is a tuned build of the [FreeToken](https://github.com/FlashML-org/FreeToken) MoE engine for RDNA3 (ROCm). These
models are larger than the cards' VRAM: the experts live in system RAM and the GPUs keep the most used ones; two
unequal cards share the work.

## Which model?

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next | ERNIE 5.5 Flash Preview |
|---|---|---|---|
| Size | 35B parameters, ~3B active per token | 125B, ~6B active | 280B, 14B active |
| Checkpoint, download | NVFP4, 47 GB | NVFP4, 135 GB; EXL3 3.05 bpw, 85 GB; EXL3 4.05 bpw, 108 GB ([which one](#which-checkpoint)) | Q3_K_M GGUF, 129 GiB |
| Cards | two, or one | two, or one | RX 7900 XTX + RX 7900 XT |
| RAM the server locks | 32 GiB on two cards, 26 on one | 63 to 85 GiB on two cards, 53 to 74 on one | 105 to 113 GiB |
| Decode, one request on two cards | 171-197 tok/s | 107-133 tok/s (NVFP4), 134-168 (EXL3 3.05 bpw) | 22-26 tok/s |
| Reading a prompt on two cards | 6100-6900 tok/s | 3100-4020 tok/s | 612 tok/s |
| Context | 262k; four conversations of 262k at once in 47 GiB of RAM | 262k; four of 262k at once, or one of 1M (EXL3 3.05 bpw) | 32k for two requests, up to 262k for three |
| How far it was taken | runs on the profiles as they are, nothing tuned for it; speed and memory measured, precision not | the model this build is tuned for; scored on the maintainers' agentic benchmark | its own server and profiles (`ernie55-q3km*`), a layer split instead of tensor parallelism |
| Read | [qwen4-35b](docs/rdna3/qwen4-35b.md) | this page, [benchmarks](docs/rdna3/benchmarks.md) | [ernie55](docs/rdna3/ernie55.md) |

The rest of this page gives Qwen3.8-Flash-Next's figures unless it names another model.

## What you need

| | |
|---|---|
| GPUs | one or two RX 7900 XTX (24 GB) / RX 7900 XT (20 GB); other cards: [which GPUs](docs/rdna3/limits.md#which-gpus) |
| RAM | 128 GB recommended for Qwen3.8-Flash-Next and ERNIE 5.5 Flash: the server locks its RAM ([by model](#which-model), [by option](#options-and-what-they-cost)), more with conversations kept in RAM, and the system and your programs need ~30 GiB beside it ([how to count](docs/rdna3/limits.md#how-much-ram-do-i-need)). Qwen4-35B-A3B locks 32 GiB on two cards and 26 on one: by `--check`'s count it fits a 64 GB machine with little else running (not run on a real one) |
| RAM, 64 GB, Qwen3.8-Flash-Next | an EXL3 3.05 bpw checkpoint with `rdna3/serve.sh <profile> --model DIR --low-ram`, on a machine kept for the server: ~52 GiB locked on two cards, the same speeds and answers, but a conversation pushed off the GPUs is read again when it comes back ([64 GB](docs/rdna3/limits.md#can-it-run-with-64-gb-of-ram); measured under a 56 GiB container limit, not on a real 64 GB machine) |
| Disk | 47 to 135 GB for the model, ~27 GB for the image (~29 GB more while it builds) |
| System | Linux x86_64 with the in-kernel `amdgpu` driver, and Docker. ROCm, PyTorch and the rest come inside the image |

`rdna3/serve.sh --check` looks at your machine, says what is missing, which profile fits your GPUs and what fits in your
RAM. It changes nothing.

## Quick start

```bash
git clone https://github.com/Cedriceuh/freetoken-rdna3 && cd freetoken-rdna3
rdna3/serve.sh --check                                   # what this machine has, which profile fits (no image yet: expected)
docker build -f Dockerfile.rdna3 -t freetoken-rdna3:latest .    # once; pulls a 25 GB ROCm base image
rdna3/download.sh qwen4-35b                              # 47 GB into ~/models, the smallest model (the others: below)
rdna3/serve.sh xtx-xt --model ~/models/Qwen4-35B-A3B-NVFP4      # use the profile --check suggests
```

For Qwen3.8-Flash-Next, `rdna3/download.sh nvfp4` (or `exl3-3.05`, `exl3-4.05`: [which checkpoint](#which-checkpoint))
and `--model ~/models/Qwen3.8-Flash-Next-NVFP4`; its NVFP4 checkpoint loads in ~2.5 minutes on the reference machine.
The first start of a new image also compiles GPU kernels for a few minutes. The server is
ready when `curl -s http://127.0.0.1:1919/health` answers `"ok"`. Then, from another terminal:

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
  and thinking are supported. On two cards up to four
  requests run at once, so sub-agents work in parallel. Set-ups:
  [connect a client](docs/rdna3/getting-started.md#7-connect-a-client).
- **Work on long inputs**: 262,144 tokens per conversation on two cards, 131,072 on one. With the attention K/V moved
  to RAM, `xtx-xt-4x262k` holds four such conversations at once (three with NVFP4 on 128 GB) and `xtx-xt-1m` one of up to 1M
  tokens; each 262k
  conversation then takes 6.9 GiB of RAM ([long context](docs/rdna3/long-context.md), `rdna3/serve.sh --check`).
- **Switch between conversations**: one pushed off the GPUs is kept in system RAM and resumes in ~2 s instead of being
  read again.
- **Send images** with `rdna3/serve.sh ... --vision` ([images](docs/rdna3/limits.md#images-vision)).
- **Script it** with any OpenAI or Anthropic SDK, or serve your network (`--host 0.0.0.0`, add an API key:
  [security](docs/rdna3/limits.md#anything-else-to-know)).

## Which profile?

A profile holds every setting for one GPU setup; `rdna3/serve.sh <profile>` picks the cards by itself.

| Your GPUs | Profile | Context | Requests at once | Status |
|---|---|---:|---:|---|
| RX 7900 XTX + RX 7900 XT | `xtx-xt` | 262k, shared by the requests | 4 | measured |
| the same, several agents with long conversations (K/V in RAM) | `xtx-xt-4x262k` | 262k each | up to 4, as your RAM allows | measured |
| the same, one conversation past 262k (K/V in RAM) | `xtx-xt-1m` | 1M | 4, sharing 1M | measured with EXL3 3.05 bpw |
| two RX 7900 XTX | `xtx-xtx` | 262k | 4 | untested; EXL3 needs `FREETOKEN_TP_SPLIT=0.6` |
| two RX 7900 XT | `xt-xt` | 262k | 4 | untested; EXL3 needs `FREETOKEN_TP_SPLIT=0.6` |
| one RX 7900 XTX | `xtx` | 131k | 1 | measured |
| one RX 7900 XT | `xt` | 131k | 1 | measured |
| one RX 7900 GRE | `gre` | 65k | 1 | untested |

"Measured" is with Qwen3.8-Flash-Next; Qwen4-35B-A3B was measured on `xtx-xt`, `xtx-xt-4x262k`, `xtx` and `xt`. ERNIE
5.5 Flash Preview has four profiles of its own on the XTX + XT pair, from `ernie55-q3km` (two requests of 32k) to
`ernie55-q3km-3x262k` (three of 262k): [ernie55](docs/rdna3/ernie55.md). Untested profiles are derived from the measured ones; the script says so when you start one. Measured one? Please open
an issue with your numbers. Details and adapting a profile to other cards: [profiles](docs/rdna3/profiles.md).

## Which checkpoint?

Qwen3.8-Flash-Next comes as three checkpoints (Qwen4-35B-A3B and ERNIE 5.5 Flash Preview as one each:
[which model](#which-model)). All three run on `xtx-xt`, `xtx` and `xt` with nothing to change: download one and point `--model` at its directory.
`xtx-xt-1m` is measured with EXL3 3.05 bpw only, `xtx-xt-4x262k` with EXL3 3.05 bpw (four conversations) and NVFP4
(three) ([profiles](docs/rdna3/profiles.md#xtx-xt-4x262k-and-xtx-xt-1m-the-kv-in-host-ram)). "bpw" is bits per weight;
the other terms: [glossary](docs/rdna3/README.md#terms-used-in-these-pages).

| | NVFP4 | EXL3 3.05 bpw | EXL3 4.05 bpw |
|---|---:|---:|---:|
| `rdna3/download.sh` | `nvfp4` | `exl3-3.05` | `exl3-4.05` |
| Hugging Face | [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) | [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) |
| Download | 135 GB | 85 GB | 108 GB |
| RAM locked: two cards; one card | ~85 GiB; ~74 GiB | ~63 GiB; ~53 GiB | ~77 GiB; ~67 GiB |

EXL3 3.05 bpw is the smallest and decodes the fastest on every measured profile ([speed](#speed)): its experts are smaller, so more of
them stay in VRAM (the checkpoints also differ in how many of the MTP head's drafts are kept). On the
maintainers' agentic benchmark (29 planted bugs to fix in long agent sessions, on an earlier build) NVFP4 fixed 12 and
18 in two runs, EXL3 3.05 bpw 13 and 4.05 bpw 12 in one run each: too few runs to rank them.

## Options and what they cost

Each option moves memory between the cards and the system RAM. The ones you set on the command line:

| `rdna3/serve.sh <profile> ...` | What it does | System RAM | VRAM |
|---|---|---|---|
| `--vision` | accepts images | the vision tower's weights (856 MiB; Qwen4-35B-A3B: +2.1 GiB measured) | ~0.3-0.4 GiB on the first card |
| `--no-mtp` | no draft head: a request alone decodes slower (the head gives +35 % on two cards) | ~1 GiB less | the head's share of the expert cache goes back to the model |
| `--hybrid` | the CPU computes part of the experts: up to +51 % decode on one card with NVFP4, every core busy | none | none |
| `--low-ram` | Qwen3.8-Flash-Next EXL3 3.05 bpw on a 64 GB machine | 9 GiB less | unchanged |
| a profile with the K/V in RAM (`xtx-xt-4x262k`, `xtx-xt-1m`) | four conversations of 262k at once, or one of 1M | 6.9 GiB per 262k conversation (Qwen4-35B-A3B: 5.5) | the K/V's room goes to the expert cache |
| `--ctx N` | a shorter context | less on `xtx-xt-1m` only | where the K/V is in VRAM, its room goes to the expert cache |

Free VRAM is never left empty: it caches experts, which is where decode speed comes from. The whole table, with what
the profiles already set for you and the settings that are off by default:
[options at a glance](docs/rdna3/options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram).

## Speed

Qwen3.8-Flash-Next (Qwen4-35B-A3B: 171-197 tok/s on two cards, 149-156 on an XTX, 131-139 on an XT, the same from 9k
to the full context: [qwen4-35b](docs/rdna3/qwen4-35b.md#depth-sweep-two-cards-and-one)). One request, greedy, the model's MTP draft head on (as the profiles ship): one conversation grown from 9k tokens to the
profile's maximum context with blocks the server has never seen, like large tool results
([method](docs/rdna3/benchmarks.md#how-the-numbers-are-taken)).

| Decode (TG) | NVFP4 | EXL3 3.05 bpw | EXL3 4.05 bpw |
|---|---:|---:|---:|
| `xtx-xt`: RX 7900 XTX + XT, 9k to 260k tokens | 107-133 tok/s | 134-168 tok/s | 118-128 tok/s |
| `xtx`: one RX 7900 XTX, 9k to 124k tokens | 45-54 tok/s | 67-74 tok/s | 46-59 tok/s |
| `xt`: one RX 7900 XT, 9k to 124k tokens | 36-42 tok/s | 52-58 tok/s | 36-45 tok/s |

| Reading a new 6-52k-token block (PP); agent turn, time to first token | NVFP4 | EXL3 3.05 bpw | EXL3 4.05 bpw |
|---|---:|---:|---:|
| `xtx-xt`, 9k to 260k tokens | 3100-4020 tok/s; 0.56-0.65 s | 3480-3770 tok/s; 0.44-0.46 s | 3190-3740 tok/s; 0.57-0.69 s |
| `xtx`, 9k to 124k tokens | 2360-2890 tok/s; 1.18-1.28 s | 2380-2670 tok/s; 0.79-0.91 s | 2260-2690 tok/s; 1.14-1.26 s |
| `xt`, 9k to 124k tokens | 2170-2620 tok/s; 1.31-1.40 s | 2150-2400 tok/s; 0.91-1.04 s | 2050-2410 tok/s; 1.27-1.38 s |

An "agent turn" is ~1k new tokens (a tool result) added to a conversation the server already holds. Requests running at
once share the GPUs: on `xtx-xt-4x262k`, four agents at 257-260k tokens decode at 29.6-31.6 tok/s each, one alone at
95.1 (EXL3 3.05 bpw, one pass on an earlier build than the tables above). All the numbers:
[benchmarks](docs/rdna3/benchmarks.md).

## Documentation

| I want to | Read |
|---|---|
| install it and connect my tools | [getting started](docs/rdna3/getting-started.md) |
| fix something that goes wrong | [troubleshooting](docs/rdna3/troubleshooting.md) |
| know if my RAM, GPUs or model will work | [limits and FAQ](docs/rdna3/limits.md) |
| run Qwen4-35B-A3B or ERNIE 5.5 Flash Preview | [qwen4-35b](docs/rdna3/qwen4-35b.md), [ernie55](docs/rdna3/ernie55.md) |
| know what an option costs in RAM and VRAM | [options at a glance](docs/rdna3/options.md#at-a-glance-what-each-choice-costs-in-ram-and-vram) |
| change or adapt a profile | [profiles](docs/rdna3/profiles.md), [options](docs/rdna3/options.md) (the settings you or a profile choose; the switches on by default: [internals](docs/rdna3/options-internals.md)) |
| serve very long contexts | [long context](docs/rdna3/long-context.md) |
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
