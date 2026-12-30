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

Requests that wait while the card works are read together, one prefill for all of them, and their images go through the
vision tower in groups: keep several requests in flight per card (4 are enough, 8 or 12 gave 2 % more at most).
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from PIL import UnidentifiedImageError

from freetoken.core import SamplingParams
from freetoken.llm import LLM
from freetoken.mm.config import MultimodalConfig
from freetoken.models.qwen3_vl import vision
from freetoken.utils import cached_load_hf_config, load_tokenizer

LETTERS = "ABCDEFGHIJ"
MAX_OPTIONS = len(LETTERS)
MAX_IMAGES = 16
HEALTH_PATH = "/health"
FROM_PEER = "X-FreeToken-Peer"  # a request another decision server sent on: answered here, whatever the load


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


def _bound_heap() -> None:
    """glibc gives threads heaps of their own, up to 8 a CPU thread, and keeps in each what was freed there: with a thread a
    connection, buffers of every picture's size piled up in 512 of them until the container's limit killed the server."""
    if "MALLOC_ARENA_MAX" not in os.environ:
        libc = ctypes.CDLL(None)
        libc.mallopt(-8, 4)  # M_ARENA_MAX
        libc.mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD: a buffer of 1 MiB or more goes back to the system when it is freed


def _use_matrix_kernels() -> None:
    """This server only reads prompts: the kernels for whole prompts on gfx11's matrix cores are on unless their variable says 0."""
    from freetoken.kernel import gdn_delta, prompt_attention
    from freetoken.layers.linear_attn import gdn

    for variable, owner, name in (("FREETOKEN_VIT_WMMA", vision.Qwen3VLVisionModel, "matrix_cores"), ("FREETOKEN_GDN_PROMPT", gdn, "_GDN_PROMPT"),
                                  ("FREETOKEN_GDN_WMMA", gdn_delta, "ENABLED"), ("FREETOKEN_PROMPT_ATTN_WMMA", prompt_attention, "ENABLED")):
        if variable not in os.environ:
            assert hasattr(owner, name), f"{variable}: {owner.__name__} has no {name}"
            setattr(owner, name, True)


class DecisionEngine:
    def __init__(self, model_path: str, *, device: int | None = None, max_images: int = MAX_IMAGES,
                 max_extend_tokens: int = 16384, kv_tokens: int = 65536, max_batch: int = 8, batch_tokens: int = 8192,
                 vision_group: int = 10240, image_max_tokens: int | None = None,
                 attention_backend: str | None = None, keep_mib: int = 1024) -> None:
        """``max_batch`` requests and ``batch_tokens`` prompt tokens at most are read together (a longer request alone);
        ``vision_group``: patches a pass of the vision tower; ``keep_mib``: VRAM for the embeddings of the last pictures."""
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
        _use_matrix_kernels()
        self.max_batch, self.batch_tokens, self.kv_tokens = max_batch, batch_tokens, kv_tokens
        # nothing is decoded: no graphs. The tower's weights and the embeddings stay in VRAM
        llm_kwargs = dict(dtype=torch.bfloat16, max_extend_tokens=max_extend_tokens, num_token_override=kv_tokens,
                          max_running_req=max_batch, cache_type="naive", cuda_graph_max_bs=0,
                          mm=MultimodalConfig(encoder_weights="gpu", embed_cache_device="cuda", embed_keep_bytes=keep_mib << 20,
                                              image_max_tokens=image_max_tokens))
        if attention_backend and attention_backend != "auto":
            llm_kwargs["attention_backend"] = attention_backend
        # no prefix reuse: a cached answer slot would skip the logits this server must read
        self.llm = LLM(model_path, **llm_kwargs)
        print(f"[decision] model loaded in {time.time() - t0:.1f}s", flush=True)
        self.engine = self.llm.engine
        self._slots: list[list[int]] = []  # per request of the running batch, by its uid
        self._captured: list[tuple[list[int], torch.Tensor]] = []  # per forward: each row's request, the rows
        self._live: dict[int, Any] = {}  # uid -> the last Req seen in a forward
        original_forward_batch = self.engine.forward_batch

        def forward_batch(batch, args):
            owners: list[int] = []
            if batch.is_prefill and self._slots:
                rows, offset = [], 0
                for req in batch.padded_reqs:
                    self._live[req.uid] = req
                    lo, hi = req.cached_len, req.device_len
                    mine = [offset + slot - lo for slot in self._slots[req.uid] if lo <= slot < hi]
                    rows += mine
                    owners += [req.uid] * len(mine)
                    offset += hi - lo
                if rows:
                    batch.decision_slots, batch.decision_tokens = rows, self._letters
            out = original_forward_batch(batch, args)
            if owners:
                self._captured.append((owners, batch.decision_logits.float()))
            return out

        self.engine.forward_batch = forward_batch
        self._letters = torch.tensor(self.letter_ids, device=self.engine.device)
        self._tally = threading.Lock()
        self.requests = self.batches = self.images = self.failed = self.active = 0
        self.seconds = 0.0  # from a request's arrival to its answer, all requests added
        self.peer: Peer | None = None
        self.mm = self.llm._mm_processor
        if self.mm is None:
            raise ValueError("the checkpoint has no multimodal processor")
        self.engine.model.visual.group_patches = vision_group
        self.mm.workers = 1
        self._queue: queue.SimpleQueue[dict] = queue.SimpleQueue()
        self._held: dict | None = None  # taken from the queue, too long for the batch before
        threading.Thread(target=self._serve, name="decision-batches", daemon=True).start()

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
            try:
                mm_result = self.mm.apply(torch.tensor(prompt_ids, dtype=torch.int32), image_bytes)
            except UnidentifiedImageError as exc:
                raise ValueError(f"not a picture this server reads: {exc}") from exc
            total_prefix = len(mm_result.input_ids) - len(text_ids)
            slots = [total_prefix + s for s in text_slots]
            input_tokens = int(mm_result.input_ids.numel())
        else:
            prompt_ids = text_ids
            mm_result = None
            slots = list(text_slots)
            input_tokens = len(text_ids)
        if input_tokens >= self.kv_tokens:
            raise ValueError(f"the request takes {input_tokens} tokens, this server holds {self.kv_tokens - 1} (--kv-tokens)")
        return {
            "payload": payload, "questions": questions, "rendered": rendered, "prompt_ids": prompt_ids, "slots": slots,
            "image_bytes": image_bytes, "mm_result": mm_result, "input_tokens": input_tokens,
        }

    @torch.inference_mode()
    def _infer(self, jobs: list[dict]) -> list[dict]:
        """One prefill over the jobs (more when they pass the chunk size); each job's answers."""
        self._slots = [job["slots"] for job in jobs]
        self._captured, self._live = [], {}
        try:
            with torch.cuda.stream(self.llm.stream):
                self.llm.generate([job["prompt_ids"] for job in jobs], SamplingParams(temperature=0.0, max_tokens=1),
                                  images=[job["image_bytes"] or None for job in jobs],
                                  mm_results=[job["mm_result"] for job in jobs])
            rows: list[list[torch.Tensor]] = [[] for _ in jobs]
            for owners, logits in self._captured:
                for uid, row in zip(owners, logits.cpu()):
                    rows[uid].append(row)
            for job, mine in zip(jobs, rows):
                if len(mine) != len(job["slots"]):
                    raise RuntimeError(f"captured {len(mine)} slot rows for {len(job['slots'])} questions")
            return [self._answers(job, torch.stack(mine)) for job, mine in zip(jobs, rows)]
        except Exception:
            self._drop_requests()
            raise
        finally:
            self._slots, self._captured, self._live = [], [], {}

    def _drop_requests(self) -> None:
        """After a failed batch: its requests give their pages and slots back, so the next one finds the server empty."""
        torch.cuda.synchronize()
        pending = self.llm.prefill_manager.pending_list
        held = {p.uid: p.chunked_req for p in pending if p.chunked_req is not None}
        pending.clear()
        for uid, req in {**held, **self._live}.items():
            self.llm.decode_manager.remove_req(req)
            if req.table_idx != -1:
                self.llm._free_req_resources(req)
            if req.mm_items:
                self.engine.encoder_cache.release(uid, [item.hash for item in req.mm_items])
        torch.cuda.empty_cache()

    def _take(self) -> list[dict]:
        """The oldest waiting job and those behind it that fit in its batch; waits for the first only."""
        jobs = [self._held if self._held is not None else self._queue.get()]
        self._held = None
        tokens = jobs[0]["input_tokens"]
        while len(jobs) < self.max_batch:
            try:
                job = self._queue.get_nowait()
            except queue.Empty:
                break
            tokens += job["input_tokens"]
            if tokens > self.batch_tokens:
                self._held = job
                break
            jobs.append(job)
        return jobs

    def _serve(self) -> None:
        while True:
            jobs = self._take()
            self.batches += 1
            try:
                results: list = self._infer(jobs)
            except Exception as exc:
                results = [exc]
                if len(jobs) > 1:  # one request must not fail the others
                    results = []
                    for job in jobs:
                        try:  # prepared again: the engine let go of the pixels of the images it encoded
                            results += self._infer([self._prepare(job["payload"])])
                        except Exception as own:
                            results.append(own)
            for job, result in zip(jobs, results):
                job["reply"].put(result)

    def _answers(self, job: dict, logits: torch.Tensor) -> dict:
        """``logits``: [questions, letters]."""
        answers = {}
        for k, (qid, _spec) in enumerate(job["questions"].items()):
            r = job["rendered"][k]
            qtype = r["type"]
            n = len(r["names"])
            t = float(self.temp_by_type.get(qtype, self.temp))
            vals = logits[k, :n] / max(t, 1e-6)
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
        began, job, result = time.monotonic(), None, None
        torch.set_num_threads(1)  # of this thread: PyTorch would start one a CPU thread under every connection
        with self._tally:
            self.active += 1
        try:
            job = self._prepare(payload)
            job["reply"] = queue.SimpleQueue()
            self._queue.put(job)
            result = job["reply"].get()
        finally:
            with self._tally:
                self.active -= 1
                if result is not None:  # a refused request (HTTP 400) is not counted
                    failed = isinstance(result, Exception)
                    self.requests += 1
                    self.failed += failed
                    self.images += 0 if failed else len(job["image_bytes"])
                    self.seconds += time.monotonic() - began
        if isinstance(result, Exception):
            raise RuntimeError(f"{type(result).__name__}: {result}") from result
        return result

    def stats(self) -> dict:
        """Counts since the start: a reader takes the difference between two looks (rdna3/ui.py)."""
        with self._tally:
            return {"requests": self.requests, "batches": self.batches, "images": self.images, "failed": self.failed,
                    "active": self.active, "seconds": round(self.seconds, 3), "reused": self.engine.encoder_cache.reused,
                    "sent": self.peer.sent if self.peer else 0}


class Peer:
    """The decision server of another card. A client that sends to each server in turn fills the slower one's queue while the faster
    one waits: a request goes on to the server with the fewest."""

    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.sent = self._there = 0
        self._asleep = 0.0  # it did not answer: not asked again before this time
        self._lock = threading.Lock()

    def answer(self, body: bytes, here: int) -> tuple[int, bytes] | None:
        """(status, body) from the peer; None when it has ``here`` requests or more, or does not answer: this server takes the request."""
        with self._lock:
            if time.monotonic() < self._asleep:
                return None
            try:
                with urllib.request.urlopen(self.url + "/v1/stats", timeout=1) as r:
                    there = max(json.load(r)["active"], self._there)
            except (OSError, ValueError, KeyError):
                self._asleep = time.monotonic() + 10
                return None
            if there >= here:
                return None
            self._there += 1
        try:
            req = urllib.request.Request(self.url + "/v1/systemone", body, {"Content-Type": "application/json", FROM_PEER: "1"})
            with urllib.request.urlopen(req, timeout=600) as r:
                reply = r.status, r.read()
            self.sent += 1
            return reply
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except OSError:
            return None
        finally:
            with self._lock:
                self._there -= 1


def make_handler(engine: DecisionEngine, served_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, payload: dict | bytes, status: int = 200) -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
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
                self._send(engine.stats())
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/systemone", "/systemone"):
                self._send({"error": "not found"}, 404)
                return
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if engine.peer and engine.active > 1 and not self.headers.get(FROM_PEER):
                    reply = engine.peer.answer(body, engine.active)
                    if reply is not None:
                        self._send(reply[1], reply[0])
                        return
                result = engine.run(json.loads(body))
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
    ap.add_argument("--max-batch", type=int, default=8, help="requests read together at most")
    ap.add_argument("--batch-tokens", type=int, default=8192, help="prompt tokens read together at most; a longer request goes alone")
    ap.add_argument("--vision-group", type=int, default=10240, help="image patches a pass of the vision tower takes")
    ap.add_argument("--image-max-tokens", type=int, default=None,
                    help="shrink larger images to this many tokens (32x32 pixels each); changes the answers about them")
    ap.add_argument("--max-extend-tokens", type=int, default=16384, help="tokens of one forward; a longer prompt takes several")
    ap.add_argument("--kv-tokens", type=int, default=65536, help="K/V room: the longest request, and the most a batch holds")
    ap.add_argument("--keep-images", type=int, default=1024, metavar="MIB",
                    help="VRAM for the embeddings of the last pictures: one sent again skips the vision tower (300x300: 0.4 MiB); 0: none kept")
    ap.add_argument("--peer", default=None, metavar="URL", help="the decision server of another card, which takes requests when it has fewer than this one")
    ap.add_argument("--attention-backend", default=None)
    args = ap.parse_args(argv)

    _bound_heap()
    engine = DecisionEngine(args.model, device=args.device, max_images=args.max_images,
                            max_extend_tokens=args.max_extend_tokens, kv_tokens=args.kv_tokens, max_batch=args.max_batch,
                            batch_tokens=args.batch_tokens, vision_group=args.vision_group,
                            image_max_tokens=args.image_max_tokens, attention_backend=args.attention_backend, keep_mib=args.keep_images)
    engine.peer = Peer(args.peer) if args.peer else None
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
