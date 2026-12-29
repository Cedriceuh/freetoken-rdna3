# Credits

- **FreeToken** by FlashML ([FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken), Apache License 2.0):
  the engine this repository modifies (expert offload, radix and hybrid caches, FTW format, APIs, the Qwen3.8-Flash-Next
  model code, the exact sampling kernels whose barrier-free draw this build uses on ROCm).
- **zihaomu**: FreeToken's ROCm support pull requests
  [#133](https://github.com/FlashML-org/FreeToken/pull/133), [#134](https://github.com/FlashML-org/FreeToken/pull/134)
  and [#135](https://github.com/FlashML-org/FreeToken/pull/135) (HIP-portable JIT kernels, CUDA-only backends gated
  off, RCCL for tensor parallelism), included as they were proposed.
- **lukascechovic** ([lukascechovic/FreeToken](https://github.com/lukascechovic/FreeToken), branch `rocm-gfx1201`, a
  community ROCm port of FreeToken): the LDS budget clamp for RDNA's 64 KiB, the TP>1 relay
  handshake, the GDN boundary carry across prefill chunks, the first qwen4_exp tensor-parallel port that this one was
  rewritten from, and the `Dockerfile.gfx1201` (in that port) that `Dockerfile.rdna3` derives from.
- **flash-linear-attention**, vendored under `python/freetoken/kernel/fla` as upstream does.
- **Qwen3.8-Flash-Next** and **Qwen4-35B-A3B** by the Qwen team and their NVFP4 checkpoints by RadixArk; their licenses
  apply to the weights.
- **Mistral 5 Nano** (NemoChonk) by Mistral AI and NVIDIA; the weights are under the Mistral 5 Ecosystem Open-Weight
  License. This build's port is written from Mistral's reference implementation, a vLLM fork
  ([mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview), Apache License 2.0,
  copyright contributors to the vLLM project): the block layout, the wide residual, the GDP recurrence, the sparse
  attention with its FP8 indexer and K/V rows, the MXFP4 rounding, the draft head, the Tekken v15 chat template and its
  parsers. The CPU reference (`models/mistral5_nano/reference.py`) follows its code closely; the RDNA3 kernels are ours. The images'
  resizing and their place in the prompt are written to give what mistral-common 2.0.0rc1 (Apache License 2.0) gives, bit for bit.
- **NInferno** ([Brontir/NInferno](https://github.com/Brontir/NInferno), Apache License 2.0): the idea of working on Mistral
  5 Nano's routed experts beside the mixer, from the description of its pull request #1609 by MichaelDementii. Here the
  experts are routed before the mixer and the missing ones cross PCIe during it; no NInferno code is used.
- **Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata)), **strata-nano**
  ([jordan01236/strata-nano](https://github.com/jordan01236/strata-nano)) and **chonk.cpp**
  ([V3sr/chonk.cpp](https://github.com/V3sr/chonk.cpp)), all under the MIT License: their published notes and speeds on
  Mistral 5 Nano showed how far behind this build was, which started the work on its kernels. Solutions they describe
  and that this build also has, in code of its own written after reading those notes: a decode step in fused kernels, the
  GDP recurrence of a prompt taken several tokens at a time (Strata), the experts copied while the GPU computes, two
  drafts a step from the MTP head. No code of theirs is used, and their sources were not consulted.
- **Carnelian** ([android-imdad/Carnelian](https://github.com/android-imdad/Carnelian), a fork of Strata, MIT License,
  copyright Niko1221 and contributors): its sources and notes on Qwen4-35B-A3B were read before this build's fused decode was
  written. From there: the idea of running a wide decode step's dense layers on the matrix cores, whole blocks in one launch,
  and more drafts a step. The kernels here are written for this engine's formats and its two cards; none of its code is used.
- **llama.cpp** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT License): the GGUF format and its
  quantized rows, and the ERNIE 5.5 architecture as its pull request #31925 implements it, which the port here follows.
- **ERNIE 5.5 Flash Preview** by Baidu (part of its tokenizer's constants, Apache License 2.0) and its Q3_K_M GGUF by
  Xylolabs.
- **exllamav3** by turboderp ([turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), MIT License): the
  EXL3 format and its checkpoints (e.g. turboderp/Qwen3.8-Flash-Next-exl3). The reference codec and the RDNA3 kernels
  here are written from its format description and CUDA sources (bit layout, codebooks, tile order, n-gram rings); no
  exllamav3 code runs in this build.

Original to this repository: the uneven tensor-parallel split and unequal-card planning, weight-only int8 dense layers
and their GEMVs, the split-K bf16 GEMVs, the host-memory all-reduce, the top-k-first sampler and the sorted-threshold
sampling path for ROCm, rank-0 token broadcast, the tuned NVFP4 tiles, the blocked PLE and prefill MoE paths, expert
reuse in prefill on ROCm, batch-invariant multi-request decoding, the RAM tier for conversations, the MTP-head speculative decoding for
Qwen3.8-Flash-Next, the attention K/V in host RAM for long contexts, short prefills through the expert cache with the
next layer's experts predicted, the tokenizer's prompt prefix cache, the EXL3 reader and its RDNA3 kernels, Mistral 5 Nano's
fused decode and prompt kernels, its experts brought in by the copy engines and the exchanges between two cards during a
prompt, the profiles and tooling, and the measurements in these docs.
