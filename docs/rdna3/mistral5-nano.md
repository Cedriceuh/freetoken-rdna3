# Mistral 5 Nano: 95B MoE on one or two cards

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, model type `mistral_large5`) is a 95B-parameter mixture of
experts with about 7B active per token. The checkpoint is 59 GiB on disk: BF16 dense weights and MXFP4 routed experts.
`ft serve` and `rdna3/serve.sh` run it like the other models, from profiles of its own, on one card or on two.

It reads and writes **text only** here: the checkpoint also has a vision encoder, which this build does not serve.

## Running it

```bash
rdna3/download.sh mistral5-nano                     # 59 GiB into ~/models/NemoChonk-Nano-95B-A7B-Preview
rdna3/serve.sh --check --model ~/models/NemoChonk-Nano-95B-A7B-Preview               # the profile for your cards
rdna3/serve.sh mistral5-nano-xtx-xt --model ~/models/NemoChonk-Nano-95B-A7B-Preview
```

| Profile | Cards | Context | Requests at once | RAM locked |
|---|---|---:|---:|---:|
| `mistral5-nano-xtx-xt` | RX 7900 XTX + XT | 262,144, shared by the requests | 4 | 54 GiB |
| `mistral5-nano-xtx-xt-4x262k` | RX 7900 XTX + XT | 262,144 each | 4 (`--agents N`: another count) | 63 GiB |
| `mistral5-nano-xtx-xt-1m` | RX 7900 XTX + XT | 1,048,576, shared by the requests | 4 | 63 GiB |
| `mistral5-nano-xtx` | RX 7900 XTX | 131,072 (262,144 with `--ctx 262144`) | 1 | 52 GiB |
| `mistral5-nano-xt` | RX 7900 XT | 131,072 (262,144 with `--ctx 262144`) | 1 | 52 GiB |

The `-4x262k` and `-1m` profiles keep the attention's K/V in RAM, the others in VRAM. The server reports the model name
`mistral5-nano` (`--served-name` changes it). `reasoning_effort` is `low`, `high` or `max` (`high` unless a request sets
it); the model always thinks before it answers. Tool calls work through the OpenAI and Anthropic APIs.
`--no-mtp` turns the draft head off.

## Speeds

One request at a time, on a conversation that grows to the full context
([method](benchmarks.md#how-the-numbers-are-taken); this model's thoughts are counted with its answers). "Reading" is a
new part of the prompt, "agent turn" the wait before the first token when ~1k tokens are added.

**RX 7900 XTX + RX 7900 XT**, `mistral5-nano-xtx-xt`

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 9k | 144 tok/s | 8,220 tok/s | 0.31 s |
| 16k | 148 tok/s | 6,620 tok/s | 0.34 s |
| 25k | 145 tok/s | 7,250 tok/s | 0.37 s |
| 40k | 147 tok/s | 6,990 tok/s | 0.43 s |
| 60k | 150 tok/s | 7,250 tok/s | 0.50 s |
| 87k | 143 tok/s | 6,980 tok/s | 0.63 s |
| 123k | 141 tok/s | 7,140 tok/s | 0.73 s |
| 165k | 143 tok/s | 6,370 tok/s | 0.91 s |
| 207k | 142 tok/s | 6,160 tok/s | 1.07 s |
| 260k | 138 tok/s | 5,870 tok/s | 1.26 s |

**One RX 7900 XTX**, `mistral5-nano-xtx`

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 9k | 88 tok/s | 3,640 tok/s | 0.76 s |
| 16k | 86 tok/s | 3,800 tok/s | 0.80 s |
| 25k | 90 tok/s | 3,890 tok/s | 0.84 s |
| 40k | 91 tok/s | 4,160 tok/s | 0.86 s |
| 60k | 92 tok/s | 3,780 tok/s | 0.96 s |
| 87k | 92 tok/s | 4,120 tok/s | 1.04 s |
| 124k | 92 tok/s | 4,090 tok/s | 1.17 s |

**One RX 7900 XT**, `mistral5-nano-xt`

| Context | Writing | Reading | Agent turn |
|---:|---:|---:|---:|
| 9k | 74 tok/s | 3,380 tok/s | 0.84 s |
| 16k | 75 tok/s | 3,550 tok/s | 0.87 s |
| 25k | 73 tok/s | 3,580 tok/s | 0.95 s |
| 40k | 81 tok/s | 3,830 tok/s | 0.96 s |
| 60k | 76 tok/s | 3,430 tok/s | 1.05 s |
| 87k | 75 tok/s | 3,620 tok/s | 1.15 s |
| 124k | 78 tok/s | 3,600 tok/s | 1.28 s |

Medians of two passes at temperature 0, the draft head on.

Eight unrelated prompts, 256 tokens written for each (mean, range):

| | temperature 0 |
|---|---:|
| `mistral5-nano-xtx-xt` | 142 tok/s (130-154) |
| `mistral5-nano-xtx-xt-4x262k` | 140 tok/s (127-154) |
| `mistral5-nano-xtx` | 81 tok/s (75-90) |
| `mistral5-nano-xt` | 68 tok/s (63-75) |

With `--ctx 262144`, one card goes on to 260k tokens (one pass). The XTX then writes at 83-92 tok/s, reads at 3,000-4,130
and answers an agent turn in 0.78-1.69 s; the XT writes at 68-75 tok/s, reads at 3,180-3,800 and takes 0.87-1.78 s.

Several at once on `mistral5-nano-xtx-xt-4x262k`: two conversations write at 88 tok/s each (177 in all), four at 61
each (243), four with ~12k tokens of context each at 57 (228).

### At 1M tokens

On `mistral5-nano-xtx-xt-1m`, a prompt of 901,038 tokens is read in 197 s (4,572 tok/s). The model then gave back a code
planted in it, wrote at 116-132 tok/s and answered a follow-up in 3.1 s. Prompts of 173-185k tokens are read at 7,433 tok/s.

## Precision

Nothing here is bit-exact with the checkpoint's own precision:

- **The experts** stay in the checkpoint's MXFP4; the router and the LM head keep their BF16 weights.
- **The dense layers** run in int8 rows with one scale each (`FREETOKEN_INT8_DENSE`): rms error of a weight row 0.9 %.
- **The K/V** is stored in fp8, in the reference's own row format (`--kv-cache-dtype fp8_ds_mla`). On real weights, the
  continuation's NLL is 1.038 with it and 1.050 in BF16, the first choice the same at every position.
- **The kernels** add in another order than the reference (`FREETOKEN_MISTRAL_FUSED`).
- **The draft head** does not change the distribution of the answers, but a greedy answer may differ from plain decode.

The server passes 25 checks of 25 on every profile measured above (arithmetic, facts, codes planted at 6k and 30k tokens,
code, tool calls). On the maintainers' agentic benchmark (29 planted bugs), `mistral5-nano-xtx-xt-4x262k` fixed 18 (one run).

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
