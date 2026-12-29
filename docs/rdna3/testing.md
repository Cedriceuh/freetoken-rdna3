# Testing and measuring

How changes to this build were checked, and how to check yours. Run GPU checks on a card that does **not** drive
your monitor when you experiment: a hard kernel fault resets the card, and the desktop with it.

## Report numbers for your setup

With a server running:

```bash
python3 rdna3/bench/quick_bench.py --label "2x RX 7900 XT"
```

About a minute; it measures decode speed, a cold ~8.3k-token read, an agent turn on the cached conversation and a
tool call, on text the server has never seen, and prints a Markdown table for an issue. For comparison, the XTX + XT with
the NVFP4 checkpoint, on an earlier build than the [benchmarks.md](benchmarks.md#summary) summary, gave 70.7 and 73.5 tok/s with the MTP head in two runs (a sampled answer, so it varies),
3.86-3.88 s for the cold read and 0.86-0.88 s for the agent turn, tool call parsed. On a fresh image the first run can
be slower (one-time kernel preparation): run it twice.

## Measuring a server's RAM

`rdna3/tools/ram-locked.sh [CONTAINER] [--samples N] [--every SECONDS]` prints what a running server's container
locks (and, for comparison, its anonymous and shared memory, its page cache and the machine's `Mlocked` count). The
docs' RAM figures are its `locked` column read once `/health` answers `ok` and before the first request, rounded to
the whole GiB; a documented figure changes only when a new reading differs by more than 1 GiB
([limits.md](limits.md#how-the-ram-figures-are-taken)).

## CPU test suite

```bash
docker run --rm -w /opt/FreeToken --entrypoint python3 freetoken-rdna3:latest -m pytest -q -p no:cacheprovider tests
```

Five to six minutes (310 and 330 s on the reference machine with `--cpus 8`), no GPU needed, on the tree the image was
built from: over 2,400 tests pass, none fails (the GPU tests skip). The whole suite in one process peaks above 12 GB
of RAM: under a container memory limit, run it one `tests/` subdirectory at a time.

To test source changes without rebuilding, mount your tree instead (`-v "$PWD":/src:ro -w /src -e
PYTHONPATH=/src/python`); `test_cpu_moe_situ.py::test_cpu_extension_supports_situ` then fails, because the
compiled CPU extension lives in the image's tree, not in yours; or build the extensions in your tree first (`python3
setup.py build_ext --inplace` in the container, your tree mounted at `/opt/FreeToken`).

`tests/rdna3/test_serve_sh.py` runs `rdna3/serve.sh` on a fake machine: a KFD topology of an RX 7900 XTX + XT and a
meminfo (`SERVE_SH_KFD_NODES`, `SERVE_SH_MEMINFO`), with `docker` and `getent` stubs first on the `PATH`; it needs
neither Docker nor a GPU and also runs on the host (`python3 -m pytest --noconftest tests/rdna3`). `test_ui.py`, beside
it, runs `rdna3/ui.py` on the same machine: the page's figures and commands are checked against `serve.sh`'s.

## GPU checks (`rdna3/tests/`)

Each is a standalone script run inside the image with one or two GPUs, e.g.

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --ipc=host \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -e HIP_VISIBLE_DEVICES=0 -e PYTHONPATH=/src/python -v "$PWD":/src:ro \
  --entrypoint python3 freetoken-rdna3:latest /src/rdna3/tests/int8_gemv_check.py
```

| Script | Checks |
|---|---|
| `batch_memcpy_check.py` | the ROCm batched copy used by `--moe-prefill-hit-d2d` |
| `gemv_check.py` | the bf16 split-K GEMVs against `F.linear`, eager and under CUDA-graph capture |
| `int8_gemv_check.py` | the int8 GEMV against a dequantized reference, eager and in a graph |
| `int8_rows_check.py` | several rows at once give each row exactly what a batch of one gives, for every tuned shape |
| `exl3_check.py` | the EXL3 tile dequant bit-exact with the torch reference (K = 1-8, three codebooks), the split-K GEMV, the n-gram row decode |
| `exl3_moe_check.py` | the EXL3 routed-expert path (rotations + products) against a dense reference: decode, prefill, a 384 / 256 two-rank split, prefill token blocks bit-identical to one pass, a CUDA-graph replay; its torch reference decodes on the CPU with as many threads as the container's `--cpus` quota (with torch's default oversubscribing it, a CPU decode of the same tiles came out different now and then) |
| `moe_block_check.py` | the token-blocked NVFP4 prefill MoE returns exactly what the one-shot call returns |
| `host_allreduce_check.py` (2 GPUs: `HIP_VISIBLE_DEVICES=0,1`) | the host-memory all-reduce against RCCL |
| `dma_allreduce_check.py` (2 GPUs: `HIP_VISIBLE_DEVICES=0,1`) | the copy-engine all-reduce of large messages against RCCL (bits, two in flight, timings, beside GEMMs) |
| `host_kv_check.py` | the RAM-tier copies (device -> RAM -> device) are exact |
| `vram_release_check.py` | copies into VRAM allocated right after a release hold (one GPU, torch only: fill, release, allocate again, copy, read back twice); `--wait 0.5` waits after the release. `--engine` runs the engine's own int8 conversion and compaction on a model of plain linears, without a server, and counts the tensors its read-back finds different (`--pinned-gib`, `--mlock`: pinned and locked host memory beside it). Both pass on the XTX and the XT; for a machine that shows the compaction's `tensors differ from their host copy` warning ([troubleshooting.md](troubleshooting.md)) |
| `qsa_kv_int8_check.py` | the int8 attention KV (off, not recommended) against bf16 and an fp32 reference |
| `run_sampling_tests.sh <module>` + `sampling_test.py` | sampling kernels in four modes, each killed after 90 s (hang detector). Runs on the host and starts its own containers (image: `FREETOKEN_IMAGE`, default `freetoken-rdna3:latest`) |
| `shape_check.py` (CPU) | the loader's per-rank tensors match the buffers the model declares, per TP rank; `--vision` includes the vision tower; needs the checkpoint mounted at `/models/m` (`-v <model dir>:/models/m:ro`) |

## Micro-benchmarks (`rdna3/bench/`)

| Script | Measures |
|---|---|
| `sampling_topp_bench.py` | the ROCm sorted-threshold sampler against float64 and upstream's kernels (kept sets, seeded draws, distribution, speed) |
| `sampling_topk_bench.py` | the top-k-first sampler against the full-vocabulary path |
| `nvfp4_decode_sweep.py`, `nvfp4_prefill_sweep.py` | tile sweeps of the NVFP4 expert GEMMs (how the tuned tables were made) |
| `exl3_gemv_bench.py`, `exl3_moe_bench.py` | the EXL3 decode GEMV tile sweep against the NVFP4 GEMV, and the 48-layer decode MoE step of both formats |
| `dense_gemv_bench.py` | decode dense projections, bf16 vs int8 |
| `router_topk_bench.py` | the MoE router softmax + top-k |
| `qsa_topk_bench.py` | the QSA indexer's block top-k on the profiles' page tables (262k and 1M contexts), against `torch.topk` |
| `allreduce_bench.py` | tiny all-reduce latency between two GPUs (`torchrun --nproc-per-node 2`) |
| `vision_tower_bench.py` | the vision tower alone (the Qwen models' or Mistral 5 Nano's) on one card: encode time, peak VRAM and attention kernel per image size; `--save` writes the embeddings to compare two cards bit for bit |

Microbenchmarks only locate a cost: the weights stay hot in the 80-96 MB Infinity Cache and the kernel mix is not a
real step's. Decide on the whole model.

A `rocprofv3 --kernel-trace` of graph-replayed decode can lose records: in one trace (ROCm 10.1, four requests) 37 %
of the dispatches were missing, in whole chunks of 256, 321 or 720 (`Dispatch_Id` jumps), which looked like
milliseconds of idle GPU. Count gaps only between consecutive `Dispatch_Id`s.

## Before trusting a change: the procedure used here

1. **Bit-exactness**: a fixed set of greedy prompts (thinking off; 120 here, not published: any set of your own, the
   same on both builds) on the old and the new build must give identical answers. A change that is not bit-exact
   must also pass step 5.
2. **Speed**: decode and 8.4k-prefill windows, sessions interleaved (A B A B); a difference counts only beyond the
   spread between sessions. Never build images or run anything else on the machine meanwhile.
3. **Depth**: the growing-conversation sweep to the setup's maximum context ([benchmarks.md](benchmarks.md)).
4. **Several requests and sampling**: four concurrent agents with sampling, one request per sampler path (greedy,
   top-p only, large and small top-k) alone and batched, with `FREETOKEN_TP_SYNC_TOKENS=check` (no disagreement lines
   expected), and a smoke test with a tool call. Answers under load are no bit-exactness test: four agents at
   temperature 0 on one build gave the same answers on only 4 and 11 of 44 turns from one run to the next (which
   requests share a batch and where a prompt is chunked follow arrival times). Under load, check a
   new path from inside instead (what it reads against the old path's bytes), and expect an agentic score to move
   between two runs of one build (6 of 29 tasks measured with sampling).
5. **Anything not bit-exact**: a scored benchmark to reject it early, then an agentic, multi-turn benchmark to accept
   it (the one used here is private; a long agent workload of your own, run on both builds). Short tests (scored
   items, needles, probes) missed a change that cost a third of the agentic score.
