# Mistral 5 Nano: 95B MoE on one or two cards

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, model type `mistral_large5`) is a 95B-parameter mixture of
experts with about 7B active per token. The checkpoint is 59 GiB on disk: BF16 dense weights and MXFP4 routed experts.
`ft serve` and `rdna3/serve.sh` run it like the other models, on one card or on two.

It reads and writes **text only** here: the checkpoint also has a vision encoder, which this build does not serve.

## Running it

```bash
rdna3/download.sh mistral5-nano                     # 59 GiB into ~/models/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh --check --model ~/models/NemoChonk-Nano-95B-A7B-Preview      # what fits in your RAM
rdna3/serve.sh --model ~/models/NemoChonk-Nano-95B-A7B-Preview              # two cards or one
rdna3/serve.sh --model ~/models/NemoChonk-Nano-95B-A7B-Preview --agents 4   # four concurrent requests of 262,144 each
```

| Cards | Options | Context | Requests at once | RAM locked |
|---|---|---:|---:|---:|
| RX 7900 XTX + XT | | 262,144, shared by the requests | 4 | 54 GiB |
| RX 7900 XTX + XT | `--agents 4` | 262,144 each | 4 | 63 GiB |
| RX 7900 XTX + XT | `--ctx 1048576` | 1,048,576, shared by the requests | 4 | 63 GiB |
| one RX 7900 XTX or XT | | 131,072 (262,144 with `--ctx 262144`) | 1 | 52 GiB |

The attention's K/V is in VRAM up to 262,144 tokens in all, in RAM past that. The server reports the model name
`mistral5-nano` (`--served-name` changes it). `reasoning_effort` is `low`, `high` or `max` (`high` unless a request sets
it); the model always thinks before it answers. Tool calls work through the OpenAI and Anthropic APIs.
`--no-mtp` turns the draft head off.

## Speeds

One request at a time, on a conversation that grows to the full context
([method](benchmarks.md#how-the-numbers-are-taken); this model's thoughts are counted with its answers). "Reading" is a
new part of the prompt, "agent turn" the wait before the first token when ~1k tokens are added.

**RX 7900 XTX + RX 7900 XT**

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 10k | 148 tok/s | 8,010 tok/s | 0.59 s |
| 16k | 146 tok/s | 6,690 tok/s | 0.58 s |
| 25k | 146 tok/s | 6,940 tok/s | 0.59 s |
| 38k | 143 tok/s | 6,610 tok/s | 0.64 s |
| 59k | 147 tok/s | 6,810 tok/s | 0.71 s |
| 85k | 139 tok/s | 6,930 tok/s | 0.77 s |
| 121k | 136 tok/s | 6,600 tok/s | 0.89 s |
| 168k | 138 tok/s | 6,540 tok/s | 0.99 s |
| 206k | 130 tok/s | 6,070 tok/s | 1.04 s |
| 253k | 135 tok/s | 5,780 tok/s | 1.15 s |

**One RX 7900 XTX**

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 10k | 83 tok/s | 3,300 tok/s | 1.36 s |
| 16k | 80 tok/s | 4,020 tok/s | 1.31 s |
| 25k | 84 tok/s | 4,390 tok/s | 1.31 s |
| 38k | 82 tok/s | 3,570 tok/s | 1.36 s |
| 59k | 83 tok/s | 4,040 tok/s | 1.46 s |
| 85k | 84 tok/s | 4,210 tok/s | 1.49 s |
| 122k | 80 tok/s | 4,380 tok/s | 1.64 s |

**One RX 7900 XT**

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 10k | 69 tok/s | 3,050 tok/s | 1.52 s |
| 16k | 71 tok/s | 3,730 tok/s | 1.42 s |
| 25k | 70 tok/s | 4,050 tok/s | 1.44 s |
| 38k | 70 tok/s | 3,240 tok/s | 1.48 s |
| 59k | 69 tok/s | 3,580 tok/s | 1.58 s |
| 85k | 70 tok/s | 3,720 tok/s | 1.70 s |
| 122k | 69 tok/s | 3,830 tok/s | 1.78 s |

Medians of two passes at temperature 0.6 on answers the model composes, the draft head on.

Eight unrelated prompts, 256 tokens written for each (mean, range):

| | temperature 0 |
|---|---:|
| XTX + XT | 142 tok/s (130-154) |
| XTX + XT, `--agents 4` | 140 tok/s (127-154) |
| XTX | 81 tok/s (75-90) |
| XT | 68 tok/s (63-75) |

With `--ctx 262144`, one card goes on to 260k tokens (one pass, greedy, on a text easier for the drafts than the tables'). The XTX then writes at 83-92 tok/s, reads at 3,000-4,130
and answers an agent turn in 0.78-1.69 s; the XT writes at 68-75 tok/s, reads at 3,180-3,800 and takes 0.87-1.78 s.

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
- `tests/models/test_mistral5_nano*.py`: configuration, checkpoint mapping, the model and its draft head on tiny checkpoints.
- `rdna3/tests/` (`model_check.py`, `model_tp2_check.py`, `model_reference_check.py`, `mtp_check.py`, `sdsa_check.py`,
  `gdp_snapshot_check.py`, `tokenizer_check.py`): the same on the real checkpoint.
