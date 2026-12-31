# Mistral 5 Nano: 95B MoE on one or two cards

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, model type `mistral_large5`) is a 95B-parameter mixture of
experts with about 7B active per token. The checkpoint is 59 GiB on disk: BF16 dense weights and MXFP4 routed experts.
`ft serve` and `rdna3/serve.sh` run it like the other models, on one card or on two.

It reads text, and images with `--vision` ([below](#images---vision-off-by-default)); it writes text.

## Running it

```bash
rdna3/download.sh mistral5-nano                     # 59 GiB into ~/models/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh --check --model ~/models/NemoChonk-Nano-95B-A7B-Preview      # what fits in your RAM
rdna3/serve.sh --model ~/models/NemoChonk-Nano-95B-A7B-Preview              # two cards or one
rdna3/serve.sh --model ~/models/NemoChonk-Nano-95B-A7B-Preview --agents 4   # four concurrent requests of 262,144 each
```

| Cards | Options | Context | Requests at once | RAM locked |
|---|---|---:|---:|---:|
| RX 7900 XTX + XT | | 262,144, shared by the requests | 4 | 52 GiB |
| RX 7900 XTX + XT | `--agents 4` | 262,144 each | 4 | 61 GiB |
| RX 7900 XTX + XT | `--ctx 1048576` | 1,048,576, shared by the requests | 4 | 61 GiB |
| one RX 7900 XTX or XT | | 131,072 (262,144 with `--ctx 262144`) | 1 | 49 GiB |

The attention's K/V is in VRAM up to 262,144 tokens in all, in RAM past that. The server reports the model name
`mistral5-nano` (`--served-name` changes it). `reasoning_effort` is `low`, `high` or `max` (`high` unless a request sets
it); the model always thinks before it answers. Tool calls work through the OpenAI and Anthropic APIs.
`--no-mtp` turns the draft head off. `--vision` adds 3 GiB of RAM to each row.

## Speeds

One request at a time, on a conversation that grows to the full context
([method](benchmarks.md#how-the-numbers-are-taken); this model's thoughts are counted with its answers). "Reading" is a
new part of the prompt, "agent turn" the wait before the first token when ~1k tokens are added.

**RX 7900 XTX + RX 7900 XT**

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 8k | 142 tok/s | 7,300 tok/s | 0.49 s |
| 16k | 144 tok/s | 7,110 tok/s | 0.50 s |
| 25k | 144 tok/s | 7,380 tok/s | 0.51 s |
| 42k | 144 tok/s | 7,010 tok/s | 0.47 s |
| 58k | 144 tok/s | 6,820 tok/s | 0.50 s |
| 85k | 144 tok/s | 7,200 tok/s | 0.50 s |
| 122k | 141 tok/s | 7,040 tok/s | 0.51 s |
| 163k | 139 tok/s | 6,690 tok/s | 0.52 s |
| 209k | 137 tok/s | 6,640 tok/s | 0.57 s |
| 250k | 137 tok/s | 6,050 tok/s | 0.52 s |

**One RX 7900 XTX**

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 8k | 85 tok/s | 4,460 tok/s | 1.12 s |
| 16k | 82 tok/s | 4,320 tok/s | 1.08 s |
| 25k | 82 tok/s | 4,790 tok/s | 1.13 s |
| 42k | 79 tok/s | 4,960 tok/s | 1.07 s |
| 58k | 82 tok/s | 4,790 tok/s | 1.05 s |
| 85k | 84 tok/s | 4,940 tok/s | 1.08 s |
| 122k | 82 tok/s | 5,060 tok/s | 1.07 s |

**One RX 7900 XT**

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 8k | 71 tok/s | 4,120 tok/s | 1.22 s |
| 16k | 67 tok/s | 3,990 tok/s | 1.20 s |
| 25k | 69 tok/s | 4,340 tok/s | 1.22 s |
| 42k | 67 tok/s | 4,250 tok/s | 1.17 s |
| 58k | 68 tok/s | 4,100 tok/s | 1.17 s |
| 85k | 65 tok/s | 4,200 tok/s | 1.18 s |
| 122k | 65 tok/s | 4,270 tok/s | 1.19 s |

Medians of two passes at temperature 0.6 on answers the model composes, the draft head on.

Eight unrelated prompts, 256 tokens written for each (mean, range):

| | temperature 0 |
|---|---:|
| XTX + XT | 142 tok/s (130-154) |
| XTX + XT, `--agents 4` | 140 tok/s (127-154) |
| XTX | 81 tok/s (75-90) |
| XT | 68 tok/s (63-75) |

With `--ctx 262144`, one card goes on to the full 262,144 tokens.

Several at once with `--agents 4`: two conversations write at 88 tok/s each (177 in all), four at 61
each (243), four with ~12k tokens of context each at 57 (228).

### At 1M tokens

With `--ctx 1048576`, a prompt of 901,038 tokens is read in 197 s (4,572 tok/s). The model then gave back a code
planted in it, wrote at 116-132 tok/s and answered a follow-up in 3.1 s. Prompts of 173-185k tokens are read at 7,433 tok/s.

## Precision

Nothing here is bit-exact with the checkpoint's own precision:

- **The experts** stay in the checkpoint's MXFP4; the router and the LM head keep their BF16 weights.
- **The dense layers** run in int8 rows with one scale each (`FREETOKEN_INT8_DENSE`): rms error of a weight row 0.9 %.
- **The K/V** is stored in fp8, in the reference's own row format (`--kv-cache-dtype fp8_ds_mla`). On real weights, the
  continuation's NLL is 1.038 with it and 1.050 in BF16, the first choice the same at every position.
- **The kernels** add in another order than the reference (`FREETOKEN_MISTRAL_FUSED`).
- **The draft head** does not change the distribution of the answers, but a greedy answer may differ from plain decode.

The server passes 25 checks of 25 on every setup measured above (arithmetic, facts, codes planted at 6k and 30k tokens,
code, tool calls). On the maintainers' agentic benchmark (29 planted bugs), the XTX + XT with `--agents 4` fixed 18 (one run).

## Images (`--vision`, off by default)

```bash
rdna3/serve.sh --model ~/models/NemoChonk-Nano-95B-A7B-Preview --vision
```

Images go in the user's messages and in tool results, several in a message if needed. Checked through the OpenAI API; the
Anthropic one was not tried with images.

- **Size.** One token covers 28x28 pixels, plus one token a row. The encoder takes 1540 pixels a side at most, so a larger image
  is scaled down to that: a 1920x1080 screenshot takes 1,736 tokens. `-- --image-max-tokens N` lowers the limit (3,025 by
  default, the encoder's own) for shorter prompts, at the price of small print.
- **Small print.** On screenshots of 16-pixel text full of random 6-character ids, 82 ids of 90 were read right at the full
  size and 50 of 90 at a limit of 1,024 tokens. Words, counts and shapes were read right; check an id or a hash read
  from a picture.
- **The same input as the reference.** Tokens and pixels are those of mistral-common 2.0.0rc1 on 28 conversations, bit for bit. In
  fp32 the encoder agrees with transformers' Pixtral code to 5e-6; served in BF16, it is 2-6 % off its fp32 output on
  pictures, as that code is in BF16 (2-8 %).
- **Where it runs.** The encoder (30 ViT blocks, ~1.7 B parameters) is on rank 0 only, its weights in RAM and streamed two
  blocks at a time: 448 MiB of VRAM, 3 GiB of RAM. `FREETOKEN_INT8_DENSE` leaves it in BF16.
- **Text does not change.** The same greedy answers with and without `--vision` on two cards.

| Text on a server started with | `--vision` | without |
|---|---:|---:|
| XTX + XT, writing, short context | 124-128 tok/s | 126 tok/s |
| XTX + XT, writing at 107k tokens | 121-122 tok/s | 120-125 tok/s |
| XTX, writing, short context | 73-76 tok/s | 73-78 tok/s |
| XTX, writing at 107k tokens | 70-72 tok/s | 73 tok/s |
| XTX, reading 107k tokens | 4,660 tok/s | 4,660 tok/s |
| experts in VRAM, XTX + XT / XTX | 7,494 / 3,630 | 7,502 / 3,726 |

Time to encode one image, the encoder alone on a card (`rdna3/bench/vision_tower_bench.py`), the same bits on both cards:

| Image tokens | XTX | XT | Peak VRAM beyond the weights |
|---:|---:|---:|---:|
| 256 | 0.12 s | 0.12 s | 42 MiB |
| 1,024 | 0.29 s | 0.33 s | 168 MiB |
| 1,705 (a 1920x1080 screenshot) | 0.66 s | 0.70 s | 226 MiB |
| 2,048 | 1.00 s | 0.93 s | 272 MiB |
| 3,025 (1540x1540) | 2.4 s | 1.7 s | 402 MiB |

Checked on the XTX + XT (also with `--agents 4`), the XTX and the XT. With `--vision` the cards peaked at 23,125 MiB (XTX, desktop
included) and 18,934 (XT) together, 22,998 for the XTX alone and 19,331 for the XT alone. `--ctx 1048576` was not tried with images.

## Contexts, prefix cache and memory

The experts (46 GiB) live in pinned RAM; the VRAM left by the dense weights, the K/V and the draft head caches the most
used ones. With 260k tokens of context the cards peaked at 22.5 GiB of 24 (the XTX, which also drives a desktop) and
18.8 of 20 (the XT).

The prefix cache keeps snapshots of the recurrent state every 64 tokens, so a follow-up reads only what is new.

## The model in this build

- 40 decoder blocks: 32 GDP (Gated DeltaProduct) linear-attention blocks and 8 SDSA sparse-attention blocks (the 2,048
  best keys, chosen by an FP8 indexer; one K/V head of 256 dims, no positional encoding). 28 of them have a mixture of
  experts with a wide-residual shortcut, 4 a dense FFN and 8 no FFN.
- The wide residual is 3 streams, mixed in fp32. Hidden size 3,072, MoE latent size 768, 512 routed experts a layer with
  the 10 best per token, intermediate size 4,096 (2,240 / 1,856 over the two cards with `FREETOKEN_TP_SPLIT=0.55`).
- Vocabulary 262,144, untied. The Tekken v15 tokenizer and chat template are in the tree (`tokenizer/tekken.py`,
  `tokenizer/mistral_chat.py`: no `mistral-common`), with the `mistral` reasoning and tool-call parsers.
- An MTP draft head of one block, with its own 512 experts kept in VRAM. It drafts two tokens a step while one request
  writes (`FREETOKEN_SPEC_BS_MAX`); several requests decode without it.

A decode step is bound by the number of kernel launches on RDNA3, so the fused kernels do the work of ~5,800 small ones
in a few hundred. A prompt is bound by the dense products and by PCIe, which brings the experts missing from VRAM. How the
kernels came to be: [journey.md](journey.md#63-mistral-5-nano-a-decode-step-made-of-launches-2026-12-26). Every setting:
[options.md](options.md#mistral-5-nano-specifics).

## Tests and checks

- `tests/kernels/test_mistral5_fused.py`, `test_mistral5_decode_kernels.py`, `test_mistral5_prompt_kernels.py`: the fused
  kernels against the separate ops or exact math, the verify step against single steps.
- `tests/kernels/test_qsa_no_spill.py`: the attention kernels use no scratch memory.
- `tests/kernels/test_dma_allreduce_two_ranks.py`: the exchanges between the two cards, bit for bit.
- `tests/kernels/test_sdsa.py`, `test_gdp.py`, `test_mistral_mxfp4.py`, `test_mistral_prefill_slots.py`,
  `tests/moe/test_mistral_fp4_cpu.py`: each block's kernels against the CPU reference, on both cards.
- `tests/models/test_mistral5_nano*.py`: configuration, checkpoint mapping, the model, its draft head and its vision encoder on tiny
  checkpoints, the resizing of images.
- `rdna3/tests/` (`model_check.py`, `model_tp2_check.py`, `model_reference_check.py`, `mtp_check.py`, `sdsa_check.py`,
  `gdp_snapshot_check.py`, `tokenizer_check.py`): the same on the real checkpoint.
