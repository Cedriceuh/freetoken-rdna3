#!/usr/bin/env python3
"""Assemble a Mapika decider-4b (v3) split checkpoint into one FreeToken Qwen3_5ForConditionalGeneration folder.

The release stores a text-only Qwen3_5ForCausalLM config/weights at the root and the Qwen VL tower
in vision/ (config + visual.safetensors). FreeToken loads standard image-text checkpoints, so this
creates a target folder with the vision/config.json as config.json, the tokenizer/processor files,
decider_config.json, and symlinks to the two safetensors shards (no weight copy).

    python3 rdna3/tools/merge-decider-checkpoint.py \\
        /models/Mapika/decider-4b /models/Mapika/decider-4b-freetoken

Serve the result with:
    python3 -m freetoken.models.qwen3_5_moe.decision_server --model /models/Mapika/decider-4b-freetoken
"""

from __future__ import annotations

import argparse
import json
import os
import shutil


def merge(src: str, dst: str) -> None:
    src = os.path.abspath(src)
    dst = os.path.abspath(dst)
    vision = os.path.join(src, "vision")
    needed = [
        os.path.join(src, "model.safetensors"),
        os.path.join(vision, "visual.safetensors"),
        os.path.join(vision, "config.json"),
        os.path.join(vision, "processor_config.json"),
        os.path.join(src, "tokenizer.json"),
        os.path.join(src, "tokenizer_config.json"),
    ]
    missing = [p for p in needed if not os.path.isfile(p)]
    if missing:
        raise SystemExit("missing source files: " + ", ".join(missing))
    os.makedirs(dst, exist_ok=True)
    copies = [
        (os.path.join(vision, "config.json"), "config.json"),
        (os.path.join(vision, "processor_config.json"), "processor_config.json"),
        (os.path.join(src, "tokenizer.json"), "tokenizer.json"),
        (os.path.join(src, "tokenizer_config.json"), "tokenizer_config.json"),
    ]
    for name in ("chat_template.jinja", "decider_config.json"):
        path = os.path.join(src, name)
        if not os.path.isfile(path):
            path = os.path.join(vision, name)
        if os.path.isfile(path):
            copies.append((path, name))
    for source, name in copies:
        shutil.copyfile(source, os.path.join(dst, name))
    links = [
        (os.path.join(src, "model.safetensors"), "model.safetensors"),
        (os.path.join(vision, "visual.safetensors"), "visual.safetensors"),
    ]
    for source, name in links:
        target = os.path.join(dst, name)
        if os.path.lexists(target):
            os.unlink(target)
        os.symlink(os.path.relpath(source, dst), target)
    cfg = json.load(open(os.path.join(dst, "config.json"), encoding="utf-8"))
    if cfg.get("architectures", [None])[0] != "Qwen3_5ForConditionalGeneration":
        raise SystemExit("vision/config.json is not a Qwen3_5ForConditionalGeneration config")
    if not os.path.isfile(os.path.join(dst, "decider_config.json")):
        print("warning: no decider_config.json copied; the server will use temperature 1.0", flush=True)
    print(f"merged checkpoint ready: {dst}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("target")
    args = ap.parse_args()
    merge(args.source, args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
