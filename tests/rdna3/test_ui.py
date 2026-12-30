"""rdna3/ui.py on a fake machine: a stub docker whose "container" is a small HTTP server answering like the engine.

Nothing here touches Docker or a GPU. The page's program, serve.sh and quick_bench.py are the real ones.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

DOCKER = r'''#!/usr/bin/env python3
import json, os, signal, socket, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
state, a = os.environ["FAKE_DOCKER"] + "/server.json", sys.argv[1:]
now = json.load(open(state)) if os.path.exists(state) else None
every = now if isinstance(now, list) else [now] if now else []  # a list: the test's own containers
if a[0] == "info":
    print('["name=seccomp,profile=builtin"]' if "Security" in " ".join(a) else "")
elif a[0] == "image":
    print("sha256:0123456789abcdef")
elif a[0] == "ps":
    if "ancestor" not in " ".join(a): print("\n".join(c["Id"] for c in every))
elif a[0] == "inspect":
    if "--format" in a: print("/" + now["Name"] + " /dev/kfd " if now else "")
    else: print(json.dumps(every))
elif a[0] == "logs":
    path = os.environ["FAKE_DOCKER"] + "/engine.log"
    with open(path) as f:
        while os.path.exists(state) or f.tell() < os.path.getsize(path):
            line = f.readline()
            if line: print(line, end="", flush=True)
            else: time.sleep(.05)
elif a[0] == "stop":
    os.kill(now["State"]["Pid"], signal.SIGTERM)
    while os.path.exists(state): time.sleep(.05)
elif a[0] == "run" and "serve" in a:
    if os.environ.get("FAKE_FAIL"):
        print("RuntimeError: no usable GPU"); sys.exit(1)
    port, ready = int(a[a.index("--port") + 1]), time.time() + float(os.environ.get("FAKE_LOAD", 1))
    model, rows, active = a[a.index("--served-model-name") + 1], [], []
    read, write = float(os.environ.get("FAKE_READ", 1e9)), float(os.environ.get("FAKE_WRITE", 1000))  # tokens a second
    open(os.environ["FAKE_DOCKER"] + "/engine.log", "w").close()
    def log(tokens, cached):
        t = time.time()
        with open(os.environ["FAKE_DOCKER"] + "/engine.log", "a") as f:
            f.write("%s.%09dZ [x|core|rank=0] INFO Prefill batch, #new-seq: 1, #new-token: %d, #cached-token: %d, #queue-req: 0\n" % (time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)), t % 1 * 1e9, tokens, cached))
    wrote = {}
    with open(state, "w") as f:
        json.dump({"Id": "c0ffee%d" % os.getpid(), "Name": "/" + a[a.index("--name") + 1], "Args": a[a.index("serve"):], "Argv": a,
                   "State": {"Pid": os.getpid()}, "Config": {"Env": [a[i + 1] for i, x in enumerate(a) if x == "-e"]},
                   "Mounts": [dict(zip(("Source", "Destination"), a[i + 1].split(":"))) for i, x in enumerate(a) if x == "-v" and a[i + 1].startswith("/")], "HostConfig": {"Devices": [{"PathOnHost": "/dev/kfd"}]}}, f)
    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def send(self, doc):
            b = json.dumps(doc).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            left = ready - time.time()
            if self.path == "/health":
                self.send({"status": "loading", "phase": "experts", "model": model, "progress": {"done_bytes": int(4e10 - left * 1e9), "total_bytes": int(4e10)}} if left > 0
                          else {"status": "ok", "model": model, "instance_id": "i1"})
            elif self.path == "/v1/stats":
                self.send({"model": {"id": model, "ctx": 262144}, "gpus": [], "throughput": {"decode_tps": 90.0 * len(active)}, "requests": {"active": len(active), "completed": len(rows),
                           "completion_tokens_total": int(sum(min(n, max(0, time.time() - t) * write) for t, n in list(wrote.values()))),
                           "running": [{"age_ms": int(1000 * (time.time() - t)), "ttft_ms": 60, "prompt_tokens": 900, "cached_tokens": 0, "completion_tokens": 9} for t in active]}})
            else:
                since = int(self.path.split("since=")[1]) if "since=" in self.path else 0
                self.send({"entries": rows[since:], "next_cursor": len(rows)})
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); t = time.time(); active.append(t)
            n, prompt = q["max_tokens"], sum(len(m["content"]) for m in q["messages"]) // 4
            if q.get("stream"):
                self.send_response(200); self.end_headers(); time.sleep(.06)
                left = prompt - prompt // 2
                while left > 0:
                    chunk = min(8192, left); time.sleep(chunk / read); log(chunk, prompt // 2 if left == prompt - prompt // 2 else 0); left -= chunk
                first = time.time(); wrote[t] = (first, n)
                for d in ({"choices": [{"delta": {"content": "a"}}]}, None, {"choices": [{"delta": {"content": "b"}}], "usage": {"completion_tokens": n, "prompt_tokens": prompt}}):
                    if d is None: time.sleep(n / write)
                    else: self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
            else:
                self.send({"usage": {"completion_tokens": 5}, "choices": [{"message": {"tool_calls": [{}]}}]})
            active.remove(t); took = time.time() - t
            rows.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "path": "/v1/chat/completions", "duration_ms": int(1000 * took), "ttft_ms": int(1000 * (first - t)) if q.get("stream") else None,
                         "prompt_tokens": prompt, "cached_tokens": prompt // 2, "completion_tokens": n, "stream": bool(q.get("stream")), "error": None})
    def end(*x):
        os.remove(state); os._exit(0)
    signal.signal(signal.SIGTERM, end)
    store = socket.create_server(("", port + 1))  # the engine's process group: all interfaces, the port after the API's
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tensor_file(path: Path, tensors: dict[str, int]) -> None:
    head, at = {}, 0
    for name, size in tensors.items():
        head[name] = {"dtype": "U8", "shape": [size], "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\1" * at)


def fake_machine(tmp: Path, ram_gib: float = 125.7) -> dict:
    """The environment of a machine with an RX 7900 XTX, an RX 7900 XT and the folder tmp/models."""
    (tmp / "bin").mkdir(parents=True)
    (tmp / "bin" / "docker").write_text(DOCKER)
    (tmp / "bin" / "getent").write_text("#!/bin/sh\necho \"$2:x:44:\"\n")
    for f in (tmp / "bin").iterdir():
        f.chmod(0o755)
    for i, (simd, gib) in enumerate(((0, 0), (168, 20), (192, 24))):
        d = tmp / "kfd" / str(i)
        (d / "mem_banks" / "0").mkdir(parents=True)
        (d / "properties").write_text("simd_count %d\nlocation_id %d\ndomain 0\ngfx_target_version 110000\n" % (simd, (0xF0 + i) << 8))
        (d / "mem_banks" / "0" / "properties").write_text("size_in_bytes %d\n" % (gib * GIB))
    kib = int(ram_gib * (1 << 20))
    (tmp / "meminfo").write_text("MemTotal: %d kB\nMemAvailable: %d kB\n" % (kib, kib - (10 << 20)))
    nv, exl3 = {"quant_algo": "NVFP4"}, {"quant_method": "exl3"}
    for name, cfg, files in (
        ("Qwen4-35B-A3B-NVFP4", {"model_type": "qwen4_moe", "quantization_config": nv}, ("model.safetensors",)),
        ("my-finetune", {"model_type": "qwen4_moe", "quantization_config": nv}, ("model.safetensors",)),
        ("Flash NVFP4", {"model_type": "qwen4_exp", "quantization_config": nv}, ("model.safetensors",)),
        ("Flash-exl3", {"model_type": "qwen4_exp", "quantization_config": {**exl3, "bits": 3.05}}, ("model.safetensors",)),
        ("small-exl3", {"model_type": "qwen4_moe", "quantization_config": {**exl3, "bits": 5.13}}, ("model.safetensors",)),
        ("half", {"model_type": "qwen4_moe", "quantization_config": nv}, ()),
        ("a-draft", {"architectures": ["DFlash2DraftModel"]}, ("model.safetensors",)),
        ("other", {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}, ("model.safetensors",)),
    ):
        d = tmp / "models" / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg))
        for f in files:
            tensor_file(d / f, {"model.layers.0.mlp.experts.0.w": 6000, "model.norm": 2000})
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SERVE_SH_", "XDG_", "FAKE_"))}
    env.update(PATH="%s:%s" % (tmp / "bin", env["PATH"]), FAKE_DOCKER=str(tmp), HOME=str(tmp / "home"), SERVE_SH_MEMINFO=str(tmp / "meminfo"),
               SERVE_SH_KFD_NODES=str(tmp / "kfd"), SERVE_SH_KFD_DEV=str(tmp / "meminfo"), PYTHONDONTWRITEBYTECODE="1")
    (tmp / "home").mkdir()
    return env


class Page:
    def __init__(self, tmp: Path, **more: str) -> None:
        self.tmp, self.port = tmp, free_port()
        self.env = {**fake_machine(tmp), **more}
        self.run()

    def run(self) -> None:
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "rdna3" / "ui.py"), "--no-open", "--port", str(self.port), "--models", str(self.tmp / "models")],
                                     env=self.env, stdout=subprocess.DEVNULL)
        self.until(lambda: self.get("live"), 20)

    def ask(self, path: str, body=None, headers=None):
        """(status, answer)"""
        req = urllib.request.Request("http://127.0.0.1:%d/api/%s" % (self.port, path), data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
        except OSError:
            return 0, None

    def get(self, path: str):
        return self.ask(path)[1]

    @staticmethod
    def until(fn, seconds: float = 30):
        end = time.time() + seconds
        while time.time() < end:
            v = fn()
            if v:
                return v
            time.sleep(0.1)
        raise AssertionError("not reached in %s s" % seconds)

    def close(self) -> None:
        self.proc.terminate()
        self.proc.wait(10)
        f = self.tmp / "server.json"
        if f.exists():
            os.kill(json.loads(f.read_text())["State"]["Pid"], 15)


def test_monitor_says_what_is_loaded_and_how_fast(tmp_path):
    p = Page(tmp_path / "m", FAKE_READ="20000", FAKE_WRITE="500")
    try:
        port = free_port()
        a = ["--model", str(p.tmp / "models" / "my-finetune"), "--agents", "3", "--vision", "--no-mtp", "--host", "0.0.0.0", "--port", str(port)]
        assert p.ask("start", {"argv": a, "label": "x", "agents": 3})[0] == 200
        now = p.until(lambda: (d := p.get("live"))["status"] == "ok" and d["loaded"])
        assert (now["path"], now["title"]) == (str(p.tmp / "models" / "my-finetune"), "Qwen4-35B-A3B NVFP4")
        assert (now["ctx"], now["pool"], now["gpus"], now["images"], now["mtp"], now["cpu"]) == (262144, 3 * 262500, 2, True, False, False)
        assert now["host"] == "0.0.0.0"
        body = {"stream": True, "max_tokens": 400, "messages": [{"role": "user", "content": "abcd" * 20000}]}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read(1)  # writing begins
            p.get("live")
            r.read()
        live = p.until(lambda: (d := p.get("live"))["wrote"][-1][1] == 400 and d)
        assert [n for _, n in live["reads"]] == [8192, 1808] and live["wrote"][0][1] < 400
        assert all(abs(t - time.time()) < 30 for t, _ in live["reads"])
        # another page of the same program gets the same history; the engine's log is followed once
        assert p.get("live")["reads"] == live["reads"]
    finally:
        p.close()


def test_monitor_follows_decision_servers_together(tmp_path):
    """One a card, started elsewhere: they only count (models/qwen3_5_moe/decision_server.py), and have no /v1/requests."""
    counts = [{"requests": 10, "batches": 5, "images": 100, "failed": 0, "active": 2, "seconds": 4.0}, {"requests": 7, "batches": 7}]

    def server(doc):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                known = {"/health": {"status": "ok", "model": "decider-4b"}, "/v1/stats": doc}.get(self.path)
                body = json.dumps(known or {"error": "not found"}).encode()
                self.send_response(200 if known else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        s = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s

    servers = [server(c) for c in counts]
    ports = [s.server_address[1] for s in servers]
    p = Page(tmp_path / "m")
    try:
        (p.tmp / "server.json").write_text(json.dumps([
            {"Id": "dec%d" % i, "Name": "/decider-%d" % i, "Args": ["--model", "/models/decider", "--port", str(port)], "State": {"Pid": os.getpid()},
             "Config": {"Env": ["HIP_VISIBLE_DEVICES=%d" % (1 - i)]}, "HostConfig": {"Devices": [{"PathOnHost": "/dev/kfd"}]}} for i, port in enumerate(ports)]))
        live = p.until(lambda: (d := p.get("live?port=%d" % ports[0])).get("decisions") and len(d["decisions"]) == 2 and d)
        assert live["status"] == "ok" and "stats" not in live
        both = {d["port"]: d for d in live["decisions"]}
        assert [both[port]["cards"] for port in ports] == [[1], [0]] and [both[port]["container"] for port in ports] == ["decider-0", "decider-1"]
        assert both[ports[0]]["seen"][-1][1:] == [10, 5, 100, 4.0]
        assert both[ports[1]]["seen"][-1][1:] == [7, 7, None, None]  # an earlier server: requests and batches alone
        counts[0].update(requests=14, images=148)
        seen = p.until(lambda: (r := next(d for d in p.get("live?port=%d" % ports[0])["decisions"] if d["port"] == ports[0])["seen"])[-1][1] == 14 and r)
        assert seen[0][1] == 10 and seen[-1][3] == 148
        counts[0].update(requests=1, images=8)  # started again: its counts begin again
        assert p.until(lambda: (r := next(d for d in p.get("live?port=%d" % ports[0])["decisions"] if d["port"] == ports[0])["seen"])[-1][1] == 1 and r)[0][1] == 1
    finally:
        (p.tmp / "server.json").unlink(missing_ok=True)
        p.close()
        for s in servers:
            s.shutdown()


@pytest.fixture
def page(tmp_path):
    p = Page(tmp_path / "m")
    yield p
    p.close()


def argv(page, model="Qwen4-35B-A3B-NVFP4", port=None, *more):
    return ["--model", str(page.tmp / "models" / model), *more, "--port", str(port or free_port())]


def test_models_are_recognized_by_their_content(page):
    doc = page.get("setup")
    here = {m["folder"]: m for m in doc["models"] if "get" not in m}
    assert set(here) == {"Qwen4-35B-A3B-NVFP4", "my-finetune", "Flash NVFP4", "Flash-exl3", "small-exl3"}
    assert here["my-finetune"]["ram"] == here["Qwen4-35B-A3B-NVFP4"]["ram"]  # a fine-tune: the original's figures
    assert here["small-exl3"]["estimated"] and here["small-exl3"]["like"] == "nvfp4-35b"
    assert "get" in next(m for m in doc["models"] if m["kind"] == "mistral5-nano")  # absent: offered as a download
    why = {m["name"]: m["why"] for m in doc["others"]}
    assert "not finished" in why["half"] and "draft" in why["a-draft"].lower() and "LlamaForCausalLM" in why["other"]
    assert [c["name"] for c in doc["cards"]] == ["RX 7900 XTX", "RX 7900 XT"]


def test_the_page_s_figures_are_serve_sh_s(page):
    doc = page.get("setup")
    m = next(m for m in doc["models"] if m["folder"] == "Qwen4-35B-A3B-NVFP4")
    fixed, per_token = m["ram"]["2"]["pool"]
    out = subprocess.run(["bash", str(ROOT / "rdna3" / "serve.sh"), "--agents", "6", "--dry-run", "--model", m["path"]],
                         env=page.env, capture_output=True, text=True).stderr
    # five states a request, twenty of them counted in fixed
    assert "~%.0f GiB of RAM locked" % (fixed + (30 - 20) * m["state"] + per_token * 6 * 262500) in out
    # the settings of each card and of the two: context, requests at once, split of the two
    one, two = doc["settings"]["nvfp4-35b"]["1"], doc["settings"]["nvfp4-35b"]["1,0"]
    assert set(doc["settings"]["nvfp4-35b"]) == {"0", "1", "1,0"} and one["mtp"] and two["mtp"]
    assert (one["ctx"], one["requests"], two["ctx"], two["requests"], two["split"]) == (131072, 1, 262144, 4, 0.55)


def test_start_measure_stop(page):
    port = free_port()
    code, _ = page.ask("start", {"argv": argv(page, "Qwen4-35B-A3B-NVFP4", port, "--agents", "2", "--max-ram", "64"),
                                 "label": "two", "agents": 2})
    assert code == 200
    page.until(lambda: page.get("live")["status"] == "loading")
    assert page.ask("stop", {})[0] == 409  # a server killed while it loads can hold VRAM until a reboot
    live = page.until(lambda: (d := page.get("live"))["status"] == "ok" and d)
    assert live["ours"] and live["port"] == port
    run = json.loads((page.tmp / "server.json").read_text())["Argv"]
    assert run[run.index("--memory") + 1] == "64g" and run[-1 - run[::-1].index("--expert-load") + 1] == "serial"
    assert page.ask("start", {"argv": argv(page)})[0] == 409  # one server at a time
    assert page.ask("measure", {})[0] == 200
    page.until(lambda: page.get("live")["measuring"] is None, 60)
    m = page.get("setup")["measures"]
    assert len(m) == 1 and m[0]["write"] > 0 and m[0]["read"] > 0 and m[0]["turn"] > 0 and m[0]["together"]["n"] == 2
    page.proc.terminate()  # the server outlives the page, and the next page knows it as its own
    page.proc.wait(10)
    page.run()
    assert page.get("live")["ours"]
    assert page.ask("stop", {})[0] == 200
    page.until(lambda: page.get("live")["status"] == "off")
    assert not (page.tmp / "server.json").exists()


def test_a_failed_start_shows_its_last_lines(tmp_path):
    p = Page(tmp_path / "m", FAKE_FAIL="1")
    try:
        assert p.ask("start", {"argv": argv(p)})[0] == 200
        live = p.until(lambda: (d := p.get("live"))["status"] == "failed" and d)
        assert any("no usable GPU" in line for line in live["log"])
    finally:
        p.close()


@pytest.mark.parametrize("bad", [
    ["xtx-xt", "--model", "MODEL"], ["--model", "/etc"], ["--agents", "2"], ["--model", "MODEL", "--image", "evil"], ["--model", "MODEL", "--agents", "0"],
    ["--model", "MODEL", "--port", "80; id"], ["--model", "MODEL", "--", "--trust-remote-code"], ["../x", "--model", "MODEL"], "--model", []])
def test_only_the_page_s_own_commands_run(page, bad):
    model = str(page.tmp / "models" / "Qwen4-35B-A3B-NVFP4")
    page.get("setup")
    assert page.ask("start", {"argv": [model if a == "MODEL" else a for a in bad] if isinstance(bad, list) else bad})[0] == 409
    assert page.get("live")["status"] == "off"


def test_the_two_ports_of_a_server_are_checked(page):
    page.get("setup")
    code, doc = page.ask("start", {"argv": argv(page, port=page.port - 1)})  # its second port would be the page's
    assert code == 409 and str(page.port) in doc["error"]
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        assert page.ask("start", {"argv": argv(page, port=other.getsockname()[1] - 1)})[0] == 409


def test_the_page_s_port_is_not_one_of_the_default_server_s():
    text = (ROOT / "rdna3" / "ui.py").read_text()
    port = int(re.search(r"^PORT = (\d+)", text, re.M)[1])
    assert port not in (1919, 1920)


def test_a_taken_port_is_said(page):
    ui = [sys.executable, str(ROOT / "rdna3" / "ui.py"), "--no-open", "--port"]
    again = subprocess.run([*ui, str(page.port)], env=page.env, capture_output=True, text=True, timeout=30)
    assert again.returncode == 0 and "already open" in again.stdout
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        taken = subprocess.run([*ui, str(other.getsockname()[1])], env=page.env, capture_output=True, text=True, timeout=30)
    assert taken.returncode != 0 and "not started" in taken.stderr


def test_a_link_from_another_site_opens_the_page(page):
    req = urllib.request.Request("http://127.0.0.1:%d/" % page.port, headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200 and b"<title>freetoken-rdna3</title>" in r.read()


def test_other_sites_are_refused(page):
    for headers in ({"Host": "evil.example:%d" % page.port}, {"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Content-Type": "text/plain"}):
        assert page.ask("dir", {"dir": "/"}, headers)[0] == 403
    assert page.ask("setup", None, {"Host": "evil.example"})[0] == 403


def test_the_page_asks_nothing_from_outside():
    html = (ROOT / "rdna3" / "ui" / "index.html").read_text()
    assert not re.findall(r"(?:src|href)=[\"']?(?:https?:)?//", html) and "@import" not in html
