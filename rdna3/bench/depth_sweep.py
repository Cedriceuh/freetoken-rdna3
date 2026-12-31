#!/usr/bin/env python3
"""Decode and prompt reading as a conversation grows to the profile's maximum context (docs/rdna3/benchmarks.md).

    python3 rdna3/bench/depth_sweep.py [--url http://127.0.0.1:1919] [--model qwen3.8-flash-next] [--max 259000]
                                       [--passes 2] [--label xtx-xt]

Standard library only. One conversation per pass: a cold ~9k-token read, then blocks the server has never seen (like
large tool results) until the depth reaches --max (ten steps to 259k, seven to 124k). The blocks are this repository's own
source and documentation. At each step:
  PP          speed of reading that block: its new tokens / time to the first token
  TG          decode tokens/s after the first token over three answers of up to 300 tokens the model has to compose (new
              code, an opinion on what it read, prose), at temperature 0.6; no request comes twice in a pass. None asks to
              copy or list the text: with draft tokens, text the model copies decodes up to twice as fast and says nothing
              about ordinary use. Each request starts from the same conversation and its answer stays out of it: a model
              that finds answers cut at 300 tokens in its history soon stops its own after a few words
  agent turn  time to the first token of a following ~1k-token turn on the now-cached conversation
Prints a Markdown table: the median of the passes (TG: of their answers). Run it alone on the server, a first time with
--max 25000 --passes 1 if its kernels are not compiled yet. --max must stay ~3k below the server's context (the step's
answers and agent turn come on top): 259000 for 262k, 124000 for 131k.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SENTENCE = 120  # tokens: room for "one short sentence" to end by itself
TARGETS = (9_000, 16_000, 25_000, 40_000, 60_000, 87_000, 123_000, 165_000, 207_000, 250_000)
CODE = (
    "a Python rate limiter shared by several processes through a file, with its error handling",
    "a C++ lock-free ring buffer for one producer and one consumer, with comments on the memory ordering",
    "a Rust parser for arithmetic expressions with precedence and useful error messages",
    "a TypeScript undo and redo history for a text editor that merges quick keystrokes",
    "a Go worker pool with cancellation, retries and a limit on the total time",
    "a SQL schema and the queries for a library that lends books, with late fees",
    "a Python script that finds duplicate photos in a folder by their content",
    "a Java cache with a size limit and an expiry per entry, safe for several threads",
    "a shell script that backs up a PostgreSQL database and keeps the last seven copies",
    "a C program that prints the longest increasing subsequence of the numbers it reads")
OPINION = (
    "which design decision in the files you disagree with most, and argue both sides",
    "what could go wrong at night in production with this code, and how you would notice",
    "what you would test first in this code, and why the other tests can wait",
    "which part a new colleague would misunderstand, and how you would explain it to them",
    "how you would split this code into two packages, and what would get harder",
    "which of its assumptions about the hardware will age badly",
    "how you would make the slowest part you can see faster, and how you would prove it",
    "what the documentation leaves out that a user needs",
    "what a security reviewer would ask about this code",
    "what you would delete from it, and what that would cost")
PROSE = (
    "the opening of a short story about a lighthouse keeper who finds a letter addressed to them",
    "en francais, une explication sans liste du bleu du ciel et du rouge des couchers de soleil",
    "a letter to a landlord about a heating that fails every winter, firm but polite",
    "a dialogue between two chess players who both think they are losing",
    "en francais, le recit d'un marche un matin de pluie",
    "an explanation of compound interest for a teenager, with one worked example",
    "a speech for the retirement of a teacher who hated speeches",
    "en francais, un argumentaire pour garder ouverte une petite bibliotheque",
    "a description of a storm seen from a train, in the present tense",
    "a review of an imaginary restaurant that serves only soup")


def tasks(step: int, seed: int) -> list[str]:
    """Three requests no other step of the pass makes; another pass asks them at other depths."""
    i = step + 5 * seed
    return [f"Write {CODE[i % 10]}. It is not in the files above. Code only.",
            f"In your own words and without quoting the files, tell me {OPINION[(i + 3) % 10]}.",
            f"Leave the files aside and write {PROSE[(i + 6) % 10]}."]


class Corpus:
    """This repository's source and documentation, cut in pieces that never repeat within a pass."""

    def __init__(self, seed: int):
        files = sorted(ROOT.glob("python/freetoken/**/*.py")) + sorted(ROOT.glob("docs/**/*.md"))
        random.Random(seed).shuffle(files)
        self.text = f"[pass {seed}, {time.time():.0f}]\n" + "\n".join(
            f"=== {p.relative_to(ROOT)} ===\n{p.read_text(errors='replace')}" for p in files)
        self.at, self.per_token = 0, 3.0  # characters a token, corrected by the server's counts

    def take(self, tokens: int) -> str:
        piece = self.text[self.at:self.at + int(tokens * self.per_token)]
        self.at += len(piece)
        if self.at >= len(self.text):
            raise RuntimeError("the repository holds too little text for this depth")
        return piece


def chat(url: str, model: str, messages: list, max_tokens: int, temperature: float = 0.0) -> tuple[float, float, int, int, str]:
    """(time to first token, decode tok/s after it, prompt tokens, completion tokens, text) of one request."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0, stamps, pieces, usage = time.time(), [], [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("error"):  # e.g. the prompt is longer than the server's context
                raise RuntimeError(f"server error: {ev['error'].get('message', ev['error'])}")
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")  # Mistral 5 Nano always thinks first
                if piece:
                    stamps.append(time.time())
                    pieces.append(delta.get("content") or "")  # a thought is timed, not sent back as an answer
    if not stamps:
        raise RuntimeError("the server streamed no text")
    n = int(usage.get("completion_tokens", len(stamps)))
    text = "".join(pieces) if n < max_tokens else ""  # a cut answer does not go back into the conversation
    tg = (n - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else float("nan")
    return stamps[0] - t0, tg, int(usage.get("prompt_tokens", 0)), n, text


def one_pass(url: str, model: str, targets: list[int], seed: int) -> list[dict]:
    corpus, messages, depth, rows = Corpus(seed), [], 0, []
    for target in targets:
        block = corpus.take(max(5_000, target - depth))  # a smaller block times the turn, not the reading
        messages.append({"role": "user", "content": f"Part {len(rows) + 1} of the files:\n\n{block}\n\n"
                                                    "In one short sentence, what is this part about?"})
        ttft, _, prompt, n, answer = chat(url, model, messages, SENTENCE)
        new = prompt - depth
        corpus.per_token = 0.97 * len(block) / new  # a little short: the last step must fit
        messages.append({"role": "assistant", "content": answer or "Noted."})
        tgs = []
        for task in tasks(len(rows), seed):
            _, tg, _, n, _ = chat(url, model, messages + [{"role": "user", "content": task}], 300, 0.6)
            tgs.append(tg if n >= 50 else float("nan"))  # a few tokens give no speed
        messages.append({"role": "user", "content": corpus.take(1000) + "\n\nIn one short sentence, what is this?"})
        turn, _, prompt2, n2, answer2 = chat(url, model, messages, SENTENCE)
        messages.append({"role": "assistant", "content": answer2 or "Noted."})
        depth = prompt2 + (n2 if answer2 else 0)
        rows.append({"depth": prompt, "tgs": tgs, "pp": new / ttft if new >= 4_000 else float("nan"), "new": new, "turn": turn})
        print(f"  depth {prompt / 1000:6.1f}k  TG {' / '.join(f'{t:.1f}' for t in tgs)} tok/s  PP {new / ttft:6.0f} tok/s "
              f"({new} new)  agent turn {turn:.2f} s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:1919")
    ap.add_argument("--model", default="qwen3.8-flash-next")
    ap.add_argument("--max", type=int, default=259_000, help="deepest step, in tokens (124000 for one card)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    targets = [t for t in TARGETS if t < a.max * 0.9] + [a.max]  # the last step reaches --max
    passes = []
    for p in range(a.passes):
        print(f"pass {p + 1}/{a.passes}", flush=True)
        passes.append(one_pass(a.url, a.model, targets, seed=p))
    print(f"\n{a.label + ': ' if a.label else ''}median of {a.passes} pass(es)\n")
    print("| Depth | TG (tok/s) | PP of the new block (tok/s) | Agent turn (s) |\n|---:|---:|---:|---:|")
    for i in range(len(targets)):
        known = lambda values: statistics.median([v for v in values if v == v] or [float("nan")])  # v != v: too short to time
        col = lambda k: known(p[i][k] for p in passes)
        tg = known(t for p in passes for t in p[i]["tgs"])
        print(f"| {col('depth') / 1000:.1f}k | {tg:.1f} | {col('pp'):.0f} | {col('turn'):.2f} |")


if __name__ == "__main__":
    main()
