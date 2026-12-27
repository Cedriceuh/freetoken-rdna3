# Instructions for AI coding agents

This repository is freetoken-rdna3: upstream FreeToken plus RDNA3 (ROCm) work. Start with [llms.txt](llms.txt), which
indexes the documentation; [docs/rdna3/how-it-works.md](docs/rdna3/how-it-works.md) and
[docs/rdna3/decisions.md](docs/rdna3/decisions.md) explain what was changed and why, and
[docs/rdna3/journey.md](docs/rdna3/journey.md) lists what was already tried and dropped: read it before proposing an
optimization.

## Rules

- **Precision before speed.** A change is either bit-exact (identical greedy answers to the previous build on the same
  prompts) or validated on an agentic, multi-turn benchmark (the maintainers' is private: describe the workload you
  ran). Short tests (scored items, needles, probes) may reject a
  change, never accept it alone ([testing.md](docs/rdna3/testing.md)).
- **Everything new is an environment variable, off by default** unless it is bit-exact or agent-validated, so
  upstream's behavior stays one setting away.
  Document it with its measured effect: in [docs/rdna3/options.md](docs/rdna3/options.md) when a user or a profile
  sets it (and in its table of RAM and VRAM costs when it moves memory), in
  [docs/rdna3/options-internals.md](docs/rdna3/options-internals.md) when it is a switch that is on by default.
- **Docs describe the current build, undated.** No dates, image ids or "measured on ... with the image of ..." in the
  docs: state what a feature does, when to use it and its measured effect, replace a number when it is re-measured,
  and say "earlier build" when a number that helps decide was not re-measured. History (what was tried, older numbers,
  dates) goes to [journey.md](docs/rdna3/journey.md), the only dated page; [CHANGELOG.md](CHANGELOG.md) dates its
  releases only. Commit ids stay where a maintainer needs them (upstream bases and authors, the line counts of
  [changes-from-upstream.md](docs/rdna3/changes-from-upstream.md)).
- **RAM figures are taken one way.** What the server's container locks after its start, before any request, to the
  whole GiB (`rdna3/tools/ram-locked.sh`); a documented figure is replaced only when a new reading differs from it by
  more than 1 GiB ([limits.md](docs/rdna3/limits.md#how-the-ram-figures-are-taken)).
- **Report only what was run.** Never state a test or benchmark result that was not produced on real hardware in this
  session; say "untested" otherwise, as the settings marked `TESTED=0` do.
- **Do not push, open pull requests or issues, or publish anything on the user's behalf.** The human owns every line
  and must be able to explain it.
- **No AI attribution lines** in commits (`Co-authored-by`, `Assisted-by`): the user is the author.

## Repository layout

```
python/freetoken/      the engine (upstream layout: server/, scheduler/, kvcache/, moe/, models/, kernel/, layers/, engine/)
  distributed/split.py        uneven tensor-parallel split
  kernel/host_allreduce.py    host-memory all-reduce
  kernel/triton/              RDNA3 GEMVs, top-k-first sampler, sampling (ROCm sorted threshold)
  kvcache/host_kv_pool.py     conversations kept in RAM (with kvcache/hybrid_radix_cache.py)
  models/qwen4_exp/           Qwen3.8-Flash-Next and Qwen4-35B-A3B, tensor-parallel port
  models/mistral5_nano/       Mistral 5 Nano (its fused kernels: kernel/triton/mistral5_fused.py, mistral5_prefill.py, kernel/mistral5_*.py)
  models/ernie55/             ERNIE 5.5 Flash Preview and its own server (a layer split, one process a card)
tests/                 CPU tests, mirroring python/freetoken/
rdna3/                 serve.sh and the settings it picks (profiles/), ui.py (the same choices on a local page), GPU checks (tests/), micro-benchmarks (bench/), tools/
docs/rdna3/            this repository's documentation; docs/*.md is upstream's
Dockerfile.rdna3       the ROCm image
```

## Development

Everything runs in the image (ROCm 10.1, PyTorch 2.14, Triton 3.8). The command below tests the tree the image was built
from; to test your working tree without rebuilding, mount it as [testing.md](docs/rdna3/testing.md#cpu-test-suite)
shows:

```bash
docker build -f Dockerfile.rdna3 -t freetoken-rdna3:latest .
docker run --rm -w /opt/FreeToken --entrypoint python3 freetoken-rdna3:latest \
  -m pytest -q -p no:cacheprovider tests          # CPU suite, 5-6 min, no failure (testing.md)
```

GPU checks and benchmarks: [docs/rdna3/testing.md](docs/rdna3/testing.md). A bug fix comes with a test that fails
before and passes after; a performance change comes with interleaved A/B numbers on the whole model. After editing the
docs, regenerate `llms-full.txt` with `rdna3/tools/make-llms-full.sh`.

## Code comments and commits

Comments explain a non-obvious "why", in one or two lines, in ASCII (`-`, `->`). Commits follow Conventional Commits,
imperative and lowercase (`fix(kvcache): size the host tier in pages, not bytes`), with a body only when the why is not
in the diff. Commit only when the user asks.
