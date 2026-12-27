# rdna3/

| Path | What |
|---|---|
| `serve.sh` | the launcher: `rdna3/serve.sh --model DIR`; `--check` looks at the machine and says what fits ([getting started](../docs/rdna3/getting-started.md)) |
| `download.sh` | downloads a checkpoint with the image's Hugging Face CLI: `rdna3/download.sh nvfp4\|exl3-3.05\|qwen4-35b\|mistral5-nano\|OWNER/NAME [DIR]` |
| `ui.py`, `ui/` | the same choices on a local web page, with a monitor (Python alone, `127.0.0.1:7900`) |
| `profiles/` | the settings `serve.sh` picks from: one file per model family and number of cards ([profiles](../docs/rdna3/profiles.md)) |
| `tests/` | GPU checks of the kernels this build adds ([testing](../docs/rdna3/testing.md)) |
| `bench/` | micro-benchmarks, tile sweeps, and `quick_bench.py` for a running server |
| `tools/` | `ram-locked.sh` (the RAM a running server locks, counted on its container), `upstream-status.sh` (sync helper), `privacy_scan.sh` (release check), `make-llms-full.sh`, `check_doc_links.py` (links, anchors, llms-full.txt up to date; run by CI) |
