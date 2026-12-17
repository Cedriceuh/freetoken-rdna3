"""Standalone HTTP server for LiquidAI d1-2B (/v1/systemone decision API) on FreeToken RDNA3.

Run inside the freetoken-rdna3 image:
  python3 -m freetoken.models.lfm3.d1_server --model /models/d1-2B-Q8_0.gguf \
      --mmproj /models/mmproj-d1-2B-F16.gguf --port 1919 --served-name d1-2b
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

import torch

from freetoken.models.gguf.reader import load_gguf_metadata
from freetoken.models.gguf.tokenizer import load_gguf_tokenizer
from freetoken.models.lfm3.model import Lfm3TextModel
from freetoken.models.lfm3.prompt import D1PromptBuilder, SET_SIZE
from freetoken.models.lfm3.vision import Lfm3VisionTower, preprocess_image_u8

MAX_IMAGES = 16


class D1Engine:
    def __init__(self, model_path: str, mmproj_path: str, device: torch.device) -> None:
        self.device = device
        self.model_path = model_path
        self.meta = load_gguf_metadata(model_path)
        self.tok = load_gguf_tokenizer(model_path)
        self.model = Lfm3TextModel(model_path, device, self.meta)
        self.tower = Lfm3VisionTower(mmproj_path, device, dtype=torch.float16)
        self.builder = D1PromptBuilder(self.tok, self.meta)
        self.requests = 0
        self.gpu_lock = threading.Lock()

    def _decode_image(self, item) -> bytes:
        if not isinstance(item, str):
            raise ValueError("each image must be a data URL or HTTP URL string")
        if item.startswith("data:"):
            head, _, payload = item.partition(",")
            if ";base64" not in head:
                raise ValueError("data URL images must be base64 encoded")
            return base64.b64decode(payload)
        req = urllib.request.Request(item, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()

    @torch.inference_mode()
    def run(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        state = payload.get("state")
        if state is None or not isinstance(state, str):
            if state is not None and not isinstance(state, (dict, list)):
                raise ValueError('"state" must be text, an object or an array')
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise ValueError('"questions" must be a non-empty object')
        for qid, q in questions.items():
            if q.get("type", "choice") != "choice":
                raise ValueError(f"questions.{qid}: unsupported question type {q.get('type')!r}")
        image_items = payload.get("images") or payload.get("files") or []
        if not isinstance(image_items, list):
            raise ValueError('"images" must be an array')
        if len(image_items) > MAX_IMAGES:
            raise ValueError(f"this model supports at most {MAX_IMAGES} images")
        if state is None:
            state = ""

        t0 = time.time()
        tower = self.tower
        pre_images = []
        for item in image_items:
            data = self._decode_image(item)
            img, _th, _tw = preprocess_image_u8(data, tower.min_pixels, tower.max_pixels)
            pre_images.append(img)
        t_pre = time.time() - t0

        with self.gpu_lock:
            self.requests += 1
            t1 = time.time()
            if pre_images:
                image_embs = tower.encode_batch(pre_images)
                counts = [e.shape[0] for e in image_embs]
            else:
                image_embs, counts = [], []
            t_vision = time.time() - t1

            items = list(questions.items())
            answers = {}
            input_tokens = 0
            t_text = 0.0
            for offset in range(0, len(items), SET_SIZE):
                chunk = dict(items[offset:offset + SET_SIZE])
                tokens, scopes, positions, _groups, options_by_q, spans = self.builder.build(state, chunk, counts)
                input_tokens += len(tokens)
                t2 = time.time()
                hidden = self.model.forward_hidden(
                    tokens, scopes, [(spans[i][0], image_embs[i]) for i in range(len(image_embs))]
                )
                logits = self.model.logits_at(hidden, positions)
                answers.update(self.builder.answer(chunk, logits.cpu().numpy(), options_by_q))
                t_text += time.time() - t2
            t_total = time.time() - t0
        return {
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            "timings": {
                "preprocess_s": round(t_pre, 4),
                "vision_s": round(t_vision, 4),
                "text_s": round(t_text, 4),
                "total_s": round(t_total, 4),
            },
        }


def make_handler(engine: D1Engine, served_name: str):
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
            if self.path == "/health":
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
                self._send({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def log_message(self, fmt, *args) -> None:
            if os.environ.get("FREETOKEN_LFM3_ACCESS_LOG"):
                super().log_message(fmt, *args)

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1919)
    ap.add_argument("--served-name", default="d1-2b")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args(argv)

    mmproj = args.mmproj
    if not mmproj:
        mmproj = os.path.join(os.path.dirname(args.model), "mmproj-d1-2B-F16.gguf")
    if not os.path.exists(mmproj):
        raise SystemExit(f"mmproj not found: {mmproj}")

    torch.cuda.set_device(torch.device("cuda", args.device))
    device = torch.device("cuda", args.device)
    t0 = time.time()
    engine = D1Engine(args.model, mmproj, device)
    print(f"loaded d1 model in {time.time() - t0:.1f}s", flush=True)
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
