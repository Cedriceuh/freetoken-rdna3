"""Standalone /v1/systemone decision server for Qwen3.5 decision checkpoints (Mapika decider-4b).

Run inside the freetoken-rdna3 image after merging the text and vision checkpoint (see
rdna3/tools/merge-decider-checkpoint.py):

    python3 -m freetoken.models.qwen3_5_moe.decision_server \
        --model /models/Mapika/decider-4b-freetoken --port 1920 --served-name decider-4b

The checkpoint is a plain Qwen3_5ForConditionalGeneration (text + Qwen VL tower) that must be read as a
decision model: all questions of a request are packed into one prompt with an answer slot "Answer k: ("
per question, and the option-letter logits at those slots are softmaxed with the checkpoint's
decider_config.json temperatures. One prompt is one prefill; no text is generated.

Prompt layout and answer readout follow Mapika/decider's plain state-first layout (choice, noul, score;
up to 10 options per question). Images are top-level data URLs / HTTP URLs (up to 16); they are prepended
to the prompt and the state is prefixed with "image 1 image 2 ...", matching decider's Qwen3.5 reader.

One HTTP request is one prefill; concurrent requests are served one at a time.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch

from freetoken.core import SamplingParams
from freetoken.llm import LLM
from freetoken.utils import cached_load_hf_config, load_tokenizer

LETTERS = "ABCDEFGHIJ"
MAX_OPTIONS = len(LETTERS)
MAX_IMAGES = 16
HEALTH_PATH = "/health"


def _txt(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def render_state(state: Any) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False)


def render_question(spec: dict) -> dict:
    qtype = spec.get("type", "choice")
    crit = spec.get("criteria", spec.get("options"))
    raw = spec.get("instructions", spec.get("question", ""))
    if qtype in ("noul", "bool") and raw in (None, ""):
        ins = "Which answer fits the context?"
    else:
        ins = _txt(raw) if raw is not None else ""
    if not ins:
        raise ValueError("question without instructions")
    if qtype == "choice":
        if isinstance(crit, (list, tuple)):
            crit = {str(c): None for c in crit}
        if not isinstance(crit, dict) or not 2 <= len(crit) <= MAX_OPTIONS:
            raise ValueError(f"choice criteria: a map of 2..{MAX_OPTIONS} options")
        names = list(crit)
        opts = [n if crit[n] in (None, "") else f"{n}: {_txt(crit[n])}" for n in names]
    elif qtype in ("noul", "bool"):
        if crit is not None and not isinstance(crit, dict):
            raise ValueError("noul criteria: a map of optional true/false descriptions")
        names = [False, True]
        c = crit or {}
        f, tr = c.get("false", c.get(False)), c.get("true", c.get(True))
        opts = ["no" if f in (None, "") else f"no: {_txt(f)}", "yes" if tr in (None, "") else f"yes: {_txt(tr)}"]
        qtype = "noul"
    elif qtype == "score":
        if isinstance(crit, dict):
            crit = [crit[k] for k in sorted(crit, key=float)]
        if not isinstance(crit, (list, tuple)) or not 2 <= len(crit) <= MAX_OPTIONS:
            raise ValueError(f"score criteria: an ordered list of 2..{MAX_OPTIONS} levels")
        names = list(range(len(crit)))
        opts = [f"{i}: {_txt(c)}" for i, c in enumerate(crit)]
    else:
        raise ValueError(f"unknown question type {qtype!r}")
    return {"type": qtype, "question": ins, "options": opts, "names": names}


def build_text_ids(tok, state_text: str, rendered: list[dict]) -> tuple[list[int], list[int]]:
    """Plain decider state-first layout: Context, then one question block + answer slot per question."""
    ids = tok.encode("Context:\n" + state_text, add_special_tokens=False)
    multi = len(rendered) > 1
    slots = []
    for k, r in enumerate(rendered):
        head = f"\n\nQuestion{' ' + str(k + 1) if multi else ''}: {r['question']}\nOptions:"
        lines = "".join(f"\n({LETTERS[j]}) {o}" for j, o in enumerate(r["options"]))
        tail = f"\nAnswer{' ' + str(k + 1) if multi else ''}: ("
        ids.extend(tok.encode(head + lines + tail, add_special_tokens=False))
        slots.append(len(ids) - 1)
    return ids, slots


class DecisionEngine:
    def __init__(self, model_path: str, *, device: int | None = None, max_images: int = MAX_IMAGES,
                 max_extend_tokens: int = 8192, memory_ratio: float = 0.5, max_running_req: int = 2,
                 attention_backend: str | None = None) -> None:
        if device is not None and "HIP_VISIBLE_DEVICES" not in os.environ:
            os.environ["HIP_VISIBLE_DEVICES"] = str(device)
        self.model_path = model_path
        self.tok = load_tokenizer(model_path)
        cfg_path = os.path.join(model_path, "decider_config.json")
        self.cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.isfile(cfg_path) else {}
        if self.cfg.get("layout", "plain") != "plain":
            raise ValueError("decision_server currently serves the plain decider layout only")
        self.temp = float(self.cfg.get("temperature", 1.0))
        self.temp_by_type = self.cfg.get("temperature_by_type") or {}
        self.max_images = max_images
        self.hf_config = cached_load_hf_config(model_path)
        self.image_token_id = int(getattr(self.hf_config, "image_token_id", 0))
        self.vision_start_id = int(getattr(self.hf_config, "vision_start_token_id", 0))
        self.vision_end_id = int(getattr(self.hf_config, "vision_end_token_id", 0))
        if not (self.image_token_id and self.vision_start_id and self.vision_end_id):
            raise ValueError("the checkpoint config has no vision token ids")
        self.letter_ids = []
        for letter in LETTERS:
            ids = self.tok.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"letter {letter!r} is not a single token: {ids}")
            self.letter_ids.append(ids[0])
        t0 = time.time()
        llm_kwargs = dict(dtype=torch.bfloat16, max_extend_tokens=max_extend_tokens,
                          memory_ratio=memory_ratio, max_running_req=max_running_req, cache_type="naive")
        if attention_backend and attention_backend != "auto":
            llm_kwargs["attention_backend"] = attention_backend
        # no prefix reuse: a cached answer slot would skip the logits this server must read
        self.llm = LLM(model_path, **llm_kwargs)
        print(f"[decision] model loaded in {time.time() - t0:.1f}s", flush=True)
        self.engine = self.llm.engine
        self._slots: list[int] = []
        self._captured: list[torch.Tensor] = []
        self._run_lock = threading.Lock()
        original_forward_batch = self.engine.forward_batch

        def forward_batch(batch, args):
            owns_slots = False
            if batch.is_prefill and self._slots:
                offset = 0
                for req in batch.padded_reqs:
                    if req.uid == 0:
                        lo, hi = req.cached_len, req.device_len
                        flat_slots = [offset + (slot - lo) for slot in self._slots if lo <= slot < hi]
                        if flat_slots:
                            batch.decision_slots = flat_slots
                            owns_slots = True
                        break
                    offset += getattr(req, "extend_len", 0)
            out = original_forward_batch(batch, args)
            if owns_slots:
                logits = getattr(batch, "decision_logits", None)
                if logits is not None:
                    self._captured.append(logits.detach().float().cpu())
            return out

        self.engine.forward_batch = forward_batch
        self.requests = 0
        self.mm = self.llm._mm_processor
        if self.mm is None:
            raise ValueError("the checkpoint has no multimodal processor")

    def _decode_image(self, item: Any) -> bytes:
        if not isinstance(item, str):
            raise ValueError("each image must be a data URL or HTTP URL string")
        if item.startswith("data:"):
            head, _, payload = item.partition(",")
            if ";base64" not in head:
                raise ValueError("data URL images must be base64 encoded")
            return base64.b64decode(payload)
        if item.startswith(("http://", "https://")):
            req = urllib.request.Request(item, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        return base64.b64decode(item)

    def _prepare(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        state = payload.get("state")
        if state is not None and not isinstance(state, (str, dict, list)):
            raise ValueError('"state" must be text, an object or an array')
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise ValueError('"questions" must be a non-empty object')
        image_items = payload.get("images") or payload.get("files") or []
        if not isinstance(image_items, list):
            raise ValueError('"images" must be an array')
        if len(image_items) > self.max_images:
            raise ValueError(f"this model supports at most {self.max_images} images")
        state_text = render_state(state)
        if image_items:
            refs = "the image" if len(image_items) == 1 else " ".join(f"image {i + 1}" for i in range(len(image_items)))
            state_text = refs + ". " + state_text
        rendered = []
        for qid, spec in questions.items():
            if not isinstance(spec, dict):
                raise ValueError(f"questions.{qid}: must be an object")
            rendered.append(render_question(spec))
        text_ids, text_slots = build_text_ids(self.tok, state_text, rendered)
        image_bytes = [self._decode_image(item) for item in image_items]
        if image_bytes:
            prefix_ids = []
            for _ in image_bytes:
                prefix_ids += [self.vision_start_id, self.image_token_id, self.vision_end_id]
            prompt_ids = prefix_ids + text_ids
            mm_result = self.mm.apply(torch.tensor(prompt_ids, dtype=torch.int32), image_bytes)
            total_prefix = len(mm_result.input_ids) - len(text_ids)
            slots = [total_prefix + s for s in text_slots]
            input_tokens = int(mm_result.input_ids.numel())
        else:
            prompt_ids = text_ids
            mm_result = None
            slots = list(text_slots)
            input_tokens = len(text_ids)
        return {
            "questions": questions, "rendered": rendered, "prompt_ids": prompt_ids, "slots": slots,
            "image_bytes": image_bytes, "mm_result": mm_result, "input_tokens": input_tokens,
        }

    @torch.inference_mode()
    def _infer(self, job: dict) -> dict:
        with torch.cuda.stream(self.llm.stream):
            self.llm.generate([job["prompt_ids"]], SamplingParams(temperature=0.0, max_tokens=1),
                              images=[job["image_bytes"] or None], mm_results=[job["mm_result"]])
        if not self._captured:
            raise RuntimeError("no decision logits captured")
        logits = torch.cat(self._captured, dim=0)
        if logits.shape[0] != len(job["slots"]):
            raise RuntimeError(f"captured {logits.shape[0]} slot rows for {len(job['slots'])} questions")
        return self._answers(job, logits)

    def _answers(self, job: dict, logits: torch.Tensor) -> dict:
        answers = {}
        for k, (qid, _spec) in enumerate(job["questions"].items()):
            r = job["rendered"][k]
            qtype = r["type"]
            n = len(r["names"])
            t = float(self.temp_by_type.get(qtype, self.temp))
            vals = logits[k, torch.tensor(self.letter_ids[:n], dtype=torch.long)] / max(t, 1e-6)
            p = torch.softmax(vals, dim=-1).tolist()
            if qtype == "choice":
                names = r["names"]
                best = max(range(n), key=p.__getitem__)
                conf = 1.0 if n <= 1 else max(0.0, min(1.0, (n * max(p) - 1.0) / (n - 1)))
                answers[qid] = {"type": "choice", "choice": names[best], "confidence": round(conf, 4),
                                "probabilities": {str(name): v for name, v in zip(names, p)}}
            elif qtype == "noul":
                answers[qid] = {"type": "noul", "noul": p[1]}
            else:
                score = sum(i * pi for i, pi in enumerate(p))
                answers[qid] = {"type": "score", "score": score,
                                "legend": {str(i): o for i, o in enumerate(r["options"])},
                                "probabilities": {str(i): v for i, v in enumerate(p)}}
        return {"answers": answers, "usage": {"input_tokens": job["input_tokens"], "output_tokens": 0}}

    def run(self, payload: dict) -> dict:
        job = self._prepare(payload)
        with self._run_lock:
            self.requests += 1
            self._slots = job["slots"]
            self._captured = []
            try:
                return self._infer(job)
            finally:
                self._slots = []
                self._captured = []


def make_handler(engine: DecisionEngine, served_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == HEALTH_PATH:
                self._send({"status": "ok", "model": served_name, "requests": engine.requests})
            elif self.path == "/v1/models":
                self._send({"object": "list", "data": [{"id": served_name, "object": "model"}]})
            elif self.path == "/v1/stats":
                self._send({"requests": engine.requests})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/systemone", "/systemone"):
                self._send({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                result = engine.run(payload)
                result["model"] = served_name
                self._send(result)
            except (ValueError, KeyError) as exc:
                self._send({"error": str(exc)}, 400)
            except Exception as exc:  # keep the server alive on unexpected errors
                import traceback
                traceback.print_exc()
                self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def log_message(self, fmt, *args) -> None:
            if os.environ.get("FREETOKEN_DECISION_ACCESS_LOG"):
                super().log_message(fmt, *args)

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1920)
    ap.add_argument("--served-name", default="decider-4b")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES)
    ap.add_argument("--max-extend-tokens", type=int, default=8192)
    ap.add_argument("--memory-ratio", type=float, default=0.5)
    ap.add_argument("--max-running-req", type=int, default=2)
    ap.add_argument("--attention-backend", default=None)
    args = ap.parse_args(argv)

    engine = DecisionEngine(args.model, device=args.device, max_images=args.max_images,
                            max_extend_tokens=args.max_extend_tokens, memory_ratio=args.memory_ratio,
                            max_running_req=args.max_running_req, attention_backend=args.attention_backend)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.served_name))
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
