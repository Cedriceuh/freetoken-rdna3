#!/usr/bin/env python3
"""One local page to check the machine, choose a setup, start the server and watch it.

    rdna3/ui.py [--port 7900] [--models DIR ...] [--no-open]

Python's standard library only: nothing to install. The page is served to this computer alone (127.0.0.1); from another
one, use a tunnel: ssh -L 7900:127.0.0.1:7900 HOST. serve.sh stays the only place that computes RAM and builds the
docker command, download.sh the only one that fetches a checkpoint: the page runs them and shows the command it runs.
A server started here keeps running when this program ends.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from math import prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE, DOWNLOAD = str(HERE / "serve.sh"), str(HERE / "download.sh")
HOME = Path.home()
CONF = Path(os.environ.get("XDG_CONFIG_HOME") or HOME / ".config") / "freetoken-rdna3" / "ui.json"
LOGS = Path(os.environ.get("XDG_STATE_HOME") or HOME / ".local" / "state") / "freetoken-rdna3"
NAME, IMAGE = "freetoken-rdna3", "freetoken-rdna3:latest"  # serve.sh's container and image
PORT = 7900  # the page's; not next to serve.sh's 1919: a server also opens the port after its own (args.py: distributed_addr)
GIB = 1 << 30
SPAN = 300  # seconds of speed the Monitor page draws

# What serve.sh --ckpt-kind answers -> how the page names it. "like": the kind whose K/V size and settings it shares
KINDS = {
    "nvfp4-35b": ("Qwen4-35B-A3B", "NVFP4"),
    "mistral5-nano": ("Mistral 5 Nano", "MXFP4 experts"),
    "exl3-3.05": ("Qwen3.8-Flash-Next", "EXL3 3.05 bpw"),
    "nvfp4": ("Qwen3.8-Flash-Next", "NVFP4"),
}


class Refused(Exception):
    """A request the page cannot carry out; the message is shown to the user."""


def sh(*argv: str, stdin: str | None = None, timeout: float = 60) -> str:
    try:
        return subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def read(path, default=""):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return default


def number(path) -> int | None:
    try:
        return int(read(path).split()[0])
    except (IndexError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------- what is remembered

class Conf:
    """~/.config/freetoken-rdna3/ui.json: the folders to look in, this machine's measurements, the server started."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        try:
            self.d = json.loads(read(CONF, "{}"))
        except ValueError:
            self.d = {}
        for key, empty in (("dirs", []), ("measures", []), ("cores", {}), ("server", {})):
            if not isinstance(self.d.get(key), type(empty)):
                self.d[key] = empty

    def save(self) -> None:
        with self.lock:
            CONF.parent.mkdir(parents=True, exist_ok=True)
            tmp = CONF.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d, indent=1))
            tmp.replace(CONF)


conf = Conf()


# ---------------------------------------------------------------------------------------------- models on disk

def safetensors_sizes(path: Path) -> tuple[dict[str, int], int, set[str]]:
    """(bytes of each tensor, size the whole file must have, the tensors in 16-bit floats), from its header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 200_000_000:
            raise ValueError("not a safetensors header")
        head = json.loads(f.read(n))
    ends = {k: v["data_offsets"] for k, v in head.items() if k != "__metadata__"}
    return {k: b - a for k, (a, b) in ends.items()}, 8 + n + max((b for _, b in ends.values()), default=0), \
        {k for k in ends if head[k]["dtype"] in ("BF16", "F16")}


def on_cards(sizes: dict[str, int], wide: set[str]) -> dict:
    """What the cards always hold, in GiB: every layer but the experts, the vision tower, the per-layer embeddings (read
    from disk) and the input embedding (in RAM, unless the output uses it too), 16-bit floats as int8, as serve.sh
    has them loaded. And the number of layers with experts."""
    away = r"exps|\.experts|mtp|nextn|visual|vision|patch_merge|mm_proj|\bple\b|per_layer_token"
    if any(re.search(r"lm_head|^output\.", k) for k in sizes):
        away += "|embed_tokens|tok_embeddings|token_embd"
    return {"dense": round(sum(n / (2 if k in wide else 1) for k, n in sizes.items() if not re.search(away, k)) / GIB, 2),
            "layers": len({re.split(r"\.experts|\.ffn_\w*exps", k)[0] for k in sizes if re.search(r"\.experts|exps", k) and "mtp" not in k})}


# ggml type -> (bytes of a block, values in it)
GGML = {0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32), 8: (34, 32), 10: (84, 256),
        11: (110, 256), 12: (144, 256), 13: (176, 256), 14: (210, 256), 15: (292, 256), 16: (66, 256), 17: (74, 256),
        18: (104, 256), 19: (50, 256), 20: (18, 32), 21: (110, 256), 22: (82, 256), 23: (136, 256), 24: (1, 1), 25: (2, 1), 26: (4, 1), 27: (8, 1),
        28: (8, 1), 29: (56, 256), 30: (2, 1)}
GGUF_VALUES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_header(path: Path, arch_only: bool = False) -> tuple[dict, dict[str, int], int]:
    """(metadata without its arrays, bytes of each tensor, size the whole file must have). arch_only: stops at the
    architecture, one of the first keys; the tokenizer's lists after it take a second to walk through."""
    with open(path, "rb") as f:
        def get(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def text():
            return f.read(get("Q")[0]).decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return text()
            if t != 9:
                return get(GGUF_VALUES[t])[0]
            kind, n = get("IQ")
            if kind in GGUF_VALUES:
                f.seek(struct.calcsize("<" + GGUF_VALUES[kind]) * n, 1)
            else:
                for _ in range(n):
                    value(kind)
            return None

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        get("I")
        tensors, keys = get("QQ")
        meta = {}
        for _ in range(keys):
            k = text()
            meta[k] = value(get("I")[0])
            if arch_only and k == "general.architecture":
                return meta, {}, 0
        sizes, end = {}, 0
        for _ in range(tensors):
            name = text()
            dims = get("%dQ" % get("I")[0])
            kind, off = get("IQ")
            block, values = GGML[kind]
            sizes[name] = prod(dims) * block // values
            end = max(end, off + sizes[name])
        align = int(meta.get("general.alignment") or 32)
        return meta, sizes, (f.tell() + align - 1) // align * align + end


def short_of(f: Path, full: int) -> bool:
    """True if the file is not all there: too short, or mostly holes (a download that reserved its size first)."""
    s = f.stat()
    return s.st_size < full or s.st_blocks * 512 < full / 2


def tilde(path) -> str:
    p = str(path)
    return "~" + p[len(str(HOME)):] if p == str(HOME) or p.startswith(str(HOME) + "/") else p


def classify(cfg: dict, kind: str) -> dict:
    """A checkpoint's config.json and serve.sh's reading of it -> name, quant, like, estimated; or why it cannot start."""
    arch = (cfg.get("architectures") or ["?"])[0]
    if kind in KINDS:
        name, quant = KINDS[kind]
        return {"family": name, "quant": quant, "kind": kind, "like": kind, "estimated": False}
    if "Draft" in arch:
        return {"why": "A draft that speeds up another model, not a model on its own."}
    if kind.startswith("exl3-") and str(cfg.get("model_type", "")).startswith("qwen4"):
        small = cfg.get("model_type") == "qwen4_moe"
        return {"family": KINDS["nvfp4-35b" if small else "nvfp4"][0], "quant": "EXL3 %s bpw" % kind[5:], "kind": kind,
                "like": "nvfp4-35b" if small else "exl3-3.05", "estimated": True}
    return stranger(arch, arch in engine_families())


def stranger(arch: str, known: bool) -> dict:
    if known:
        return {"why": "The engine can load this family (%s), but there are no settings for it here yet." % arch, "known": True}
    return {"why": "The engine does not know this kind of model (%s)." % arch}


def engine_families() -> set[str]:
    """The architectures of the engine's registry and its GGUF ones, read from its source."""
    src = HERE.parent / "python" / "freetoken" / "models"
    return set(re.findall(r'^    "(\w+)": ModelSpec', read(src / "register.py"), re.M)) \
        | set(re.findall(r'^    "([\w.-]+)": "\w+GGUF\w+"', read(src / "gguf" / "config.py"), re.M))


def look_safetensors(d: Path, kind: str) -> dict:
    try:
        cfg = json.loads(read(d / "config.json", "") or read(d / "params.json", "{}"))
    except ValueError:
        return {"why": "Its config.json cannot be read."}
    m = classify(cfg, kind)
    if "why" in m:
        return m
    files = sorted(d.glob("*.safetensors"))
    for index in d.glob("*.safetensors.index.json"):
        try:
            wanted = set(json.loads(read(index))["weight_map"].values())
        except (ValueError, KeyError, AttributeError):
            continue
        if any(not (d / f).is_file() for f in wanted):
            return {"why": "The download is not finished: weight files are missing."}
    if not files:
        return {"why": "The download is not finished: weight files are missing."}
    if any(not str(f.resolve()).startswith(str(d.resolve()) + "/") for f in files):
        return {"why": "Its files are links to another folder, which the container cannot follow. Use a folder that holds them."}
    experts, draft, every, floats = 0, False, {}, set()
    try:
        for f in files:
            sizes, full, wide = safetensors_sizes(f)
            every.update(sizes)
            floats |= wide
            if short_of(f, full):
                return {"why": "The download is not finished: %s is cut short." % f.name}
            draft = draft or any("mtp" in k for k in sizes)
            experts += sum(n for k, n in sizes.items() if ".experts" in k)
    except (OSError, ValueError, KeyError, struct.error):
        return {"why": "A weight file cannot be read: %s." % f.name}
    reads = (cfg.get("text_config") or cfg).get("max_position_embeddings")
    return {**m, "experts": round(experts / GIB, 2), "draft": draft, "reads": reads if isinstance(reads, int) else 0,
            **on_cards(every, floats)}


KEPT: dict = {}  # (files, sizes, times) -> what they hold: headers are read once


def kept(fn, files: list[Path], *args) -> dict:
    try:
        key = (fn.__name__, *((str(f), f.stat().st_size, f.stat().st_mtime_ns, f.stat().st_blocks) for f in files))
    except OSError:
        return fn(*args)
    if key not in KEPT:
        KEPT[key] = fn(*args)
    return KEPT[key]


def look_gguf(first: Path, parts: list[Path]) -> dict:
    count = re.search(r"-of-0*(\d+)\.gguf$", first.name)
    if count and len(parts) != int(count[1]):
        return {"why": "The download is not finished: %d of its %s files are here." % (len(parts), count[1])}
    try:
        arch = str(gguf_header(first, True)[0].get("general.architecture"))
        if arch.startswith("ernie"):
            return {"why": "Runs with a server of its own, from a terminal: docs/rdna3/ernie55.md."}
        # serve.sh knows this GGUF by its file name
        if arch != "qwen4exp" or not first.name.startswith("Qwen4-35B-A3B"):
            return stranger(arch, arch in engine_families())
        experts, draft, reads, every = 0, False, 0, {}
        for f in parts:
            meta, sizes, full = gguf_header(f)
            every.update(sizes)
            reads = reads or int(meta.get(arch + ".context_length") or 0)
            if short_of(f, full):
                return {"why": "The download is not finished: %s is cut short." % f.name}
            experts += sum(n for k, n in sizes.items() if "_exps" in k)
            draft = draft or any(".nextn." in k or k.startswith("mtp.") for k in sizes)
    except (OSError, ValueError, KeyError, struct.error):
        return {"why": "Its header cannot be read."}
    quant = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", first.name)[len("Qwen4-35B-A3B"):].strip("-_.") or "GGUF"
    return {"family": "Qwen4-35B-A3B", "quant": "GGUF " + quant, "kind": "gguf", "like": "nvfp4-35b", "estimated": True,
            "experts": round(experts / GIB, 2), "draft": draft, "reads": reads, **on_cards(every, set())}


def folders(root: Path, depth: int = 4):
    """The folders under root that hold a checkpoint or GGUF files."""
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return
    names = {e.name for e in entries}
    if names & {"config.json", "params.json"} or any(n.endswith(".gguf") for n in names):
        yield root
        if names & {"config.json", "params.json"}:
            return
    if depth:
        for e in entries:
            if e.is_dir() and not e.name.startswith("."):
                yield from folders(e, depth - 1)


def scan(dirs: list[str]) -> tuple[list[dict], list[dict]]:
    """(models that can start, the others with the reason)."""
    found, seen = [], set()
    for root in dirs:
        for d in folders(Path(root).expanduser()):
            if d.resolve() not in seen:
                seen.add(d.resolve())
                found.append(d)
    good, bad = [], []

    def add(path: Path, files: list[Path], m: dict, label: str) -> None:
        if "why" in m:
            bad.append({"path": tilde(path), "name": label, "why": m["why"], "known": m.get("known", False)})
            return
        gb = sum(f.stat().st_size for f in files if f.is_file()) / 1e9
        good.append({**m, "path": str(path), "show": tilde(path), "folder": label, "gb": round(gb)})

    plain = [d for d in found if (d / "config.json").is_file() or (d / "params.json").is_file()]
    kinds = sh("bash", SERVE, "--ckpt-kind", *map(str, plain)).split("\n") if plain else []
    for d, kind in zip(plain, kinds):
        files = sorted(f for f in d.iterdir() if f.is_file())
        add(d, files, kept(look_safetensors, files, d, kind), d.name)
    for d in found:
        groups: dict[str, list[Path]] = {}
        for f in sorted(d.glob("*.gguf")):
            if not f.name.lower().startswith("mmproj"):
                groups.setdefault(re.sub(r"-\d+-of-\d+\.gguf$", ".gguf", f.name), []).append(f)
        for name, parts in groups.items():
            add(parts[0], parts, kept(look_gguf, parts, parts[0], parts), name)
    return good, sorted(bad, key=lambda m: (not m["known"], m["name"].lower()))


def ram_plan(models: list[dict]) -> dict:
    """Adds to each model what serve.sh says it locks, by number of cards: with the conversations in RAM (a part and
    so much a token; "card": the GiB of VRAM a token of it still takes on each card), with them in VRAM, and with
    --low-ram; "state": the GiB of one of the states each request adds. Returns the machine's limits."""
    rows, at = [], []
    for m in models:
        m["ram"] = {}
        for g in (1, 2):
            core = conf.d["cores"].get("%s|%d" % (m.get("path"), g))
            tail = "" if not m["estimated"] else " core=%s" % core if core else " experts=%s" % m["experts"]
            for what, pool, tier in (("pool", 1 << 20, "0"), ("tier", 0, "262144" if g == 2 else "131072"), ("low", 0, "low")):
                rows.append("%d %s %d %s%s" % (g, m["like"], pool, tier, tail))
                at.append((m, g, what))
    out = sh("bash", SERVE, "--ram-plan", stdin="\n".join(rows) + "\n").splitlines()
    total, growth, keep, keep_min, low_cap = map(float, out[0].split()[1:])
    for (m, g, what), line in zip(at, out[1:]):
        try:
            locked, base, state = map(float, line.split()[:3])
            m["vision"], card, m["state"] = map(float, line.split()[4:7])
        except (ValueError, IndexError):
            continue
        m["ram"].setdefault(g, {})[what] = [base, state / (1 << 20) if what == "pool" else state]
        if what == "pool":
            m["ram"][g]["card"] = card / (1 << 20)
    return {"total": total, "growth": growth, "keep": keep, "keep_min": keep_min, "low_cap": low_cap}


def settings(models: list[dict], found: list[dict]) -> dict:
    """What serve.sh uses for each kind of model on each card and each two of them, the larger one first: {kind: {"1,0": ...}}."""
    asks = [(kind, some) for kind in {m["like"] for m in models} for n in (1, 2) for some in combinations(found, n)]
    lines = sh("bash", SERVE, "--settings", stdin="".join("%s %s\n" % (kind, " ".join(str(c["gib"]) for c in some)) for kind, some in asks)).splitlines()
    out: dict = {}
    for (kind, some), line in zip(asks, lines):
        ctx, requests, split, ratio, tier, mtp = line.split()
        out.setdefault(kind, {})[",".join(str(c["hip"]) for c in some)] = {
            "ctx": int(ctx), "requests": int(requests), "split": float(split), "ratio": float(ratio), "tier": int(tier), "mtp": mtp == "1"}
    return out


def known_downloads() -> list[dict]:
    """The checkpoints download.sh knows by name, from its header."""
    return [{"alias": a, "repo": repo, "gb": int(gb), "dir": d} for a, repo, gb, d in
            re.findall(r"^#   (\S+)\s+(\S+/[^\s,]+).*?(\d+) GB\s+(~/\S+)", read(DOWNLOAD), re.M)]


# ---------------------------------------------------------------------------------------------- the machine

def containers() -> list[dict]:
    """The running containers that hold the GPUs."""
    ids = sh("docker", "ps", "-q", timeout=10).split()
    if not ids:
        return []
    try:
        docs = json.loads(sh("docker", "inspect", *ids, timeout=10) or "[]")
    except ValueError:
        return []
    out = []
    for c in docs:
        if not any(d.get("PathOnHost") == "/dev/kfd" for d in c["HostConfig"].get("Devices") or []):
            continue
        args = c.get("Args") or []
        port = args[args.index("--port") + 1] if "--port" in args[:-1] else None
        out.append({"id": c["Id"], "name": c["Name"].lstrip("/"), "pid": c["State"]["Pid"],
                    "port": int(port) if port and port.isdigit() else None, "loaded": loaded(c, args)})
    return out


def loaded(c: dict, args: list[str]) -> dict | None:
    """The model a container serves and its settings, from its command: also for a server started elsewhere."""
    def value(flag: str) -> str:
        return args[len(args) - 1 - args[::-1].index(flag) + 1] if flag in args[:-1] else ""  # the last one counts

    def number(flag: str) -> int:
        return int(value(flag)) if value(flag).isdigit() else 0

    path = value("--model")
    if not path:
        return None
    for m in c.get("Mounts") or []:
        inside = str(m.get("Destination", "")).rstrip("/")
        if inside and (path == inside or path.startswith(inside + "/")):
            path = str(m.get("Source", "")) + path[len(inside):]
            break
    env = (c.get("Config") or {}).get("Env") or []
    return {"path": path, "show": tilde(Path(path)), "ctx": number("--max-seq-len-override"), "pool": number("--kv-reserve-tokens"),
            "running": number("--max-running-requests"), "host": value("--host") or "127.0.0.1", "gpus": number("--tp-size") or 1, "images": "--text-model-only" not in args,
            "cards": [int(x) for e in env if e.startswith("HIP_VISIBLE_DEVICES=") for x in e.split("=")[1].split(",") if x.isdigit()],
            "mtp": "FREETOKEN_MTP=1" in env or "--speculative-algorithm" in args, "cpu": value("--moe-strategy") in ("hybrid", "cpu")}


def lan_ip() -> str | None:
    """This computer's address on its network: the one it would send from. Nothing is sent, a UDP connect only picks the route."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # an address kept for documentation
            ip = s.getsockname()[0]
        except OSError:
            return None
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


class Cached:
    """A slow answer kept for some seconds; one thread at a time computes it."""

    def __init__(self, fn, ttl: float) -> None:
        self.fn, self.ttl, self.at, self.value, self.lock = fn, ttl, 0.0, None, threading.Lock()

    def __call__(self, fresh: bool = False):
        with self.lock:
            if fresh or not self.at or time.monotonic() - self.at > self.ttl:
                self.value, self.at = self.fn(), time.monotonic()
            return self.value


class Reads:
    """The prompt chunks a server reads, from the lines its container logs: [time, tokens]. The engine's own prefill_tps
    counts a whole prompt, cached part included, the moment it is accepted: it is not a speed."""

    LINE = re.compile(r"(\d{4}-\d\d-\d\dT[\d:]+\.\d{1,6})\d*Z .*Prefill batch, .*?#new-token: (\d+)")

    def __init__(self) -> None:
        self.id: str | None = None
        self.proc: subprocess.Popen | None = None
        self.rows: deque = deque(maxlen=4000)
        self.again = 0.0
        atexit.register(self.close)

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def of(self, container: str) -> list:
        if container != self.id or (self.proc is None or self.proc.poll() is not None) and time.monotonic() > self.again:
            self.close()
            self.id, self.rows, self.again = container, deque(maxlen=4000), time.monotonic() + 10
            try:
                self.proc = subprocess.Popen(["docker", "logs", "--follow", "--timestamps", "--since", "%ds" % (SPAN + 60), container],
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors="replace")
            except OSError:
                self.proc = None
                return []
            threading.Thread(target=self.follow, args=(self.proc, self.rows), daemon=True).start()
        since = time.time() - SPAN - 60
        return [r for r in list(self.rows) if r[0] > since]

    def follow(self, proc: subprocess.Popen, rows: deque) -> None:
        for line in proc.stdout:
            m = self.LINE.match(line)
            if m and int(m[2]):
                rows.append([datetime.fromisoformat(m[1] + "+00:00").timestamp(), int(m[2])])


def check() -> list[dict]:
    """serve.sh --check as sections of rows; what the Tune and Monitor pages show better is left out."""
    sections, keep = [], True
    for line in sh("bash", SERVE, "--check", timeout=120).splitlines():
        m = re.match(r"  (ok|warn|FAIL)\s+(.*)", line)
        if line and not line.startswith(" "):
            keep = not line.startswith(("Next", "Fix"))
            if keep:
                sections.append({"title": line.split(":")[0].split(".")[0], "rows": []})
        elif m and keep and sections:
            sections[-1]["rows"].append({"s": m[1].lower(), "text": m[2], "more": []})
        elif line.strip() and keep and sections:
            rows, text = sections[-1]["rows"], line.strip()
            if sections[-1]["title"] == "GPUs" and text.startswith("HIP"):
                rows.append({"s": "ok", "text": re.sub(r"\s{2,}", "  ", text), "more": []})
            elif rows and re.match(r"(docker|echo|printf|sudo|rdna3/)", text):
                rows[-1]["more"].append(text)
    for s in sections:
        s["rows"] = [r for r in s["rows"] if not re.search(r"container with the GPUs|already in use|^the server takes", r["text"])]
        if s["title"] == "RAM":  # what fits is the Tune page's answer
            s["rows"] = [r for r in s["rows"] if r["text"].startswith("only ")]
    return [s for s in sections if s["rows"]]


machine_check = Cached(check, 300)
gpu_holders = Cached(containers, 4)


def cards() -> list[dict]:
    out = []
    for line in sh("bash", SERVE, "--pick-gpus").splitlines():
        hip, vram, pci, name = line.split(" ", 3)
        out.append({"hip": int(hip), "gib": round(int(vram) / GIB, 1), "pci": pci, "name": re.sub(r" gfx\w+$", "", name)})
    return sorted(out, key=lambda c: (-c["gib"], c["hip"]))


card_list = Cached(cards, 600)


def sensors() -> list[dict]:
    out = []
    for c in card_list():
        dev = Path("/sys/bus/pci/devices") / c["pci"]
        hw = next(iter(sorted((dev / "hwmon").glob("hwmon*"))), None) if (dev / "hwmon").is_dir() else None
        temps = {read(t).strip(): (number(str(t).replace("_label", "_input")) or 0) / 1000 for t in hw.glob("temp*_label")} if hw else {}
        watts = hw and (number(hw / "power1_average") or number(hw / "power1_input"))
        out.append({"name": c["name"], "hip": c["hip"], "busy": number(dev / "gpu_busy_percent"),
                    "used": (number(dev / "mem_info_vram_used") or 0) / GIB, "total": (number(dev / "mem_info_vram_total") or 0) / GIB,
                    "junction": temps.get("junction"), "memory": temps.get("mem"), "watts": watts and watts / 1e6})
    return out


def locked_gib(pid: int | None) -> float | None:
    """What the container's memory group cannot give back (rdna3/tools/ram-locked.sh's figure)."""
    m = pid and re.search(r"^0::(\S+)", read("/proc/%d/cgroup" % pid), re.M)
    v = m and re.search(r"^unevictable (\d+)", read("/sys/fs/cgroup%s/memory.stat" % m[1]), re.M)
    return round(int(v[1]) / GIB, 1) if v else None


def setup(fresh: bool = False) -> dict:
    dirs = ["~/models", *conf.d["dirs"]]
    good, bad = scan(dirs)
    here = {m["path"] for m in good}
    for k in known_downloads():
        path = str(Path(k["dir"]).expanduser())
        kind = {"qwen4-35b": "nvfp4-35b"}.get(k["alias"], k["alias"])
        if kind in KINDS and path not in here and not any(m["kind"] == kind for m in good):
            name, quant = KINDS[kind]
            good.append({"family": name, "quant": quant, "kind": kind, "like": kind, "estimated": False, "path": path,
                         "show": k["dir"], "folder": Path(path).name, "gb": k["gb"], "get": k["alias"], "experts": 0})
    good += [m for m in jobs.offers.values() if m["path"] not in here]
    order = list(KINDS)
    good.sort(key=lambda m: (order.index(m["like"]), m["estimated"], m["folder"]))
    limits = ram_plan(good)
    found = card_list(fresh)
    jobs.models = {m["path"]: m for m in good if "get" not in m}
    return {"models": good, "others": bad, "dirs": dirs, "limits": limits, "settings": settings(good, found),
            "image": IMAGE if sh("docker", "image", "inspect", "-f", "x", IMAGE, timeout=15).strip() else "",
            "cards": found, "measures": conf.d["measures"]}


# ---------------------------------------------------------------------------------------------- the running server

def fetch(port: int, path: str, timeout: float = 3):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=timeout) as r:
        return json.loads(r.read())


def tail(path: Path, lines: int = 12) -> list[str]:
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", read(path)[-20000:]).replace("\r", "\n")
    return [x[:400] for x in text.split("\n") if x.strip()][-lines:]


# serve.sh's options the page may use, and the values they take
ALLOWED = {"--ctx": r"\d{4,7}", "--agents": r"[1-9]\d{0,2}", "--gpus": r"\d{1,2}(,\d{1,2})?", "--port": r"\d{4,5}", "--host": r"0\.0\.0\.0",
           "--max-ram": r"\d{1,4}", "--vision": None, "--no-mtp": None, "--hybrid": None, "--low-ram": None}


def answers(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


class Jobs:
    page_port = PORT

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.models: dict[str, dict] = {}
        self.offers: dict[str, dict] = {}  # Hugging Face models the user had checked
        self.proc: subprocess.Popen | None = None
        self.stopping = False
        self.dl: dict | None = None
        self.measuring: dict | None = None
        self.requests: dict[str, dict] = {}
        self.counts: dict[tuple, deque] = {}
        self.reads = Reads()

    # ---- start and stop
    def validate(self, argv: list) -> None:
        if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
            raise Refused("Nothing to start.")
        i, model = 0, None
        while i < len(argv):
            a = argv[i]
            if a == "--":
                if len(argv) != i + 3 or argv[i + 1] != "--default-temperature" or not re.fullmatch(r"\d(\.\d{1,2})?", argv[i + 2]):
                    raise Refused("Only the default temperature can follow --.")
                break
            value = argv[i + 1] if i + 1 < len(argv) else ""
            if a == "--model":
                model, i = value, i + 2
            elif a not in ALLOWED:
                raise Refused("The page does not use %s." % a)
            elif ALLOWED[a] is None:
                i += 1
            elif re.fullmatch(ALLOWED[a], value):
                i += 2
            else:
                raise Refused("%s does not take %r." % (a, value))
        if model not in self.models:
            setup()  # this program was restarted under an open page
        if model not in self.models:
            raise Refused("This model is not in the list any more: look in its folder again.")

    def start(self, body: dict) -> dict:
        argv = body.get("argv")
        with self.lock:
            self.validate(argv)
            port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 1919
            if self.proc and self.proc.poll() is None:
                raise Refused("A server is already starting or running.")
            busy = gpu_holders(fresh=True)
            if busy:
                raise Refused("The container %s holds the cards. Stop it where it was started." % busy[0]["name"])
            for p in (port, port + 1):  # the engine's own coordination takes the next one
                if p == self.page_port or answers(p):
                    raise Refused("Port %d is already in use%s." % (p, "" if p == port else ", and the server needs the port after its own too"))
            LOGS.mkdir(parents=True, exist_ok=True)
            with open(LOGS / "server.log", "wb") as log:
                # its own session: the server outlives this program and its terminal
                self.proc = subprocess.Popen(["bash", SERVE, *argv], stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
            self.stopping = False
            conf.d["server"] = {"port": port, "argv": argv, "label": str(body.get("label", ""))[:200], "agents": int(body.get("agents") or 1),
                                "ram": body.get("ram") if isinstance(body.get("ram"), dict) else None, "id": None}
            conf.save()
        return {"port": port}

    def ours(self, holders: list[dict]) -> dict | None:
        """The container of the server this page started, whichever run of this program did."""
        s = conf.d["server"]
        for c in holders:
            if s.get("id") == c["id"]:
                return c
            if s and not s.get("id") and c["name"] == NAME and self.proc and self.proc.poll() is None:
                s["id"] = c["id"]
                conf.save()
                return c
        return None

    def stop(self) -> dict:
        c = self.ours(gpu_holders(fresh=True))
        if not c:
            raise Refused("This page did not start the running server: stop it where it was started.")
        try:
            status = fetch(conf.d["server"]["port"], "/health").get("status")
        except (OSError, ValueError):
            status = "loading"
        if status not in ("ok", "error"):
            raise Refused("The model is still loading: a server killed now can hold VRAM until a reboot.")
        self.stopping = True
        threading.Thread(target=lambda: (sh("docker", "stop", "-t", "60", c["id"], timeout=120), gpu_holders(fresh=True)), daemon=True).start()
        return {}

    # ---- what the Monitor page shows
    def live(self, port: int | None) -> dict:
        holders = gpu_holders()
        ours, s = self.ours(holders), conf.d["server"]
        starting = self.proc is not None and self.proc.poll() is None
        if port is None:
            port = s["port"] if ours or starting else next((c["port"] for c in holders if c["port"]), None)
        mine = bool((ours or starting) and port == s.get("port"))
        at = ours if mine else next((c for c in holders if c["port"] == port), None)
        doc = {"port": port, "ours": mine, "container": at and at["name"], "status": "off", "cards": sensors(),
               "holder": holders[0]["name"] if holders else None, "locked": locked_gib(at["pid"]) if at else None,
               "stopping": self.stopping and mine, "download": self.download_state(), "measuring": self.measuring,
               "label": s.get("label") if mine else None, "agents": s.get("agents") if mine else None, "loaded": None, "lan": lan_ip()}
        if at and at.get("loaded"):
            m = self.models.get(at["loaded"]["path"])
            doc["loaded"] = {**at["loaded"], "title": "%s %s" % (m["family"], m["quant"]) if m else Path(at["loaded"]["path"]).name}
        health = None
        if port:
            try:
                health = fetch(port, "/health")
            except urllib.error.HTTPError:
                health = None
            except (OSError, ValueError):
                health = None
        if isinstance(health, dict) and health.get("status") in ("ok", "loading", "error"):
            doc.update(status=health["status"], model=health.get("model"), message=health.get("message"),
                       phase=health.get("phase"), progress=health.get("progress"))
            if health["status"] == "ok":
                self.watch(port, health, doc)
                doc["reads"] = self.reads.of(at["id"]) if at and "stats" in doc else None
                if mine and at and s.get("ram"):
                    self.learn_ram(s, doc)
        elif starting:
            doc["status"] = "starting"
        elif self.proc is not None and not self.stopping and self.proc.returncode and port in (None, s.get("port")):
            doc.update(status="failed", code=self.proc.returncode, port=s.get("port"))
        if doc["status"] in ("starting", "loading", "failed", "error") and (mine or doc["status"] == "failed"):
            doc["log"] = tail(LOGS / "server.log", 14 if doc["status"] in ("failed", "error") else 3)
        return doc

    def watch(self, port: int, health: dict, doc: dict) -> None:
        try:
            stats = fetch(port, "/v1/stats")
            if isinstance(stats.get("requests"), int):
                return self.watch_decisions(port, stats, doc)
            key = str(health.get("instance_id"))
            seen = self.requests.setdefault(key, {"next": 0, "rows": deque(maxlen=300), "wrote": deque(maxlen=1200)})
            new = fetch(port, "/v1/requests?limit=512&since=%d" % seen["next"])
        except (OSError, ValueError):
            return
        with self.lock:
            if new["next_cursor"] > seen["next"]:
                seen["rows"].extend(new["entries"])
                seen["next"] = new["next_cursor"]
            now, total = time.time(), stats["requests"].get("completion_tokens_total")
            if total is not None and (not seen["wrote"] or now - seen["wrote"][-1][0] > .5):  # several pages may ask
                seen["wrote"].append([round(now, 3), total])
        doc.update(stats=stats, requests=list(seen["rows"]), now=now, wrote=[r for r in seen["wrote"] if r[0] > now - SPAN - 10])

    def watch_decisions(self, port: int, stats: dict, doc: dict) -> None:
        """A decision server (models/qwen3_5_moe/decision_server.py) only counts, and takes one card: those on the other cards
        are shown with it."""
        at, rows, locked = {c["port"]: c for c in gpu_holders() if c["port"]}, [], []
        for p in sorted({port, *at}):
            try:
                n = stats if p == port else fetch(p, "/v1/stats", timeout=1)
            except (OSError, ValueError):
                continue
            if not isinstance(n.get("requests"), int):
                continue
            c, now = at.get(p), time.time()
            look = [round(now, 3), n["requests"], n.get("batches"), n.get("images"), n.get("seconds")]
            with self.lock:
                seen = self.counts.setdefault((p, c and c["id"]), deque(maxlen=1200))
                if seen and look[1] < seen[-1][1]:
                    seen.clear()  # another server took the port
                if not seen or now - seen[-1][0] > .5:  # several pages may ask
                    seen.append(look)
                rows.append({"port": p, "container": c and c["name"], "cards": c["loaded"]["cards"] if c and c["loaded"] else [], "stats": n,
                             "seen": [r for r in seen if r[0] > now - SPAN - 10]})
            locked.append(locked_gib(c["pid"]) if c else None)
        doc.update(decisions=rows, now=time.time(), locked=round(sum(x for x in locked if x), 1) or None)

    def learn_ram(self, s: dict, doc: dict) -> None:
        """An estimated model's real RAM, read once after its start, before its first request."""
        r, s["ram"] = s["ram"], None
        try:
            if doc["locked"] and not doc["stats"]["requests"]["completed"]:
                row = "%d %s %d %s core=0 requests=%d\n" % (int(r["gpus"]), r["like"] if r["like"] in KINDS else "x", int(r["pool"]),
                                                            "low" if r["tier"] == "low" else int(r["tier"]), int(r["requests"]))
                rest = float(sh("bash", SERVE, "--ram-plan", stdin=row).splitlines()[1].split()[0])
                path = s["argv"][s["argv"].index("--model") + 1]
                conf.d["cores"]["%s|%d" % (path, int(r["gpus"]))] = round(doc["locked"] - rest, 1)
        except (KeyError, ValueError, IndexError, TypeError):
            pass
        conf.save()

    # ---- measure
    def measure(self) -> dict:
        with self.lock:
            s = conf.d["server"]
            if self.measuring and not self.measuring.get("error"):
                raise Refused("A measurement is already running.")
            if not self.ours(gpu_holders()):
                raise Refused("Only a server started from this page can be measured: its settings are known.")
            if fetch(s["port"], "/v1/stats")["requests"]["active"]:
                raise Refused("The server is answering requests: measure it when it is idle.")
            self.measuring = {"step": "One request alone"}
        threading.Thread(target=self._measure, args=(dict(s),), daemon=True).start()
        return {}

    def _measure(self, s: dict) -> None:
        url, n = "http://127.0.0.1:%d" % s["port"], min(s["agents"], 16)
        try:
            model = fetch(s["port"], "/health")["model"]
            out = subprocess.run([sys.executable, str(HERE / "bench" / "quick_bench.py"), "--url", url, "--model", model],
                                 capture_output=True, text=True, timeout=1800)
            row = {k.strip(): v.strip() for k, v in re.findall(r"^\| ([^|]+)\| ([^|]+)\|$", out.stdout, re.M)}
            pick = lambda key, pat: next((float(m[1]) for k, v in row.items() if k.startswith(key) and (m := re.search(pat, v))), None)
            res = {"argv": s["argv"], "label": s["label"], "write": pick("decode", r"([\d.]+) tok/s"),
                   "read": pick("cold read", r"\((\d+) tok/s"), "turn": pick("agent turn", r"([\d.]+) s"), "agents": n}
            if not res["write"]:
                raise ValueError((out.stderr or "no figure").strip().splitlines()[-1])
            if n > 1:
                self.measuring = {"step": "%d requests at once" % n}
                res["together"] = together(url, model, n)
            conf.d["measures"] = [m for m in conf.d["measures"] if m.get("argv") != s["argv"]] + [res]
            conf.save()
            self.measuring = None
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
            self.measuring = {"error": "The measurement stopped: %s" % str(e)[:200]}

    # ---- downloads
    def check_hf(self, text: str) -> dict:
        m = re.fullmatch(r"(?:https://huggingface\.co/)?([\w.-]+/[\w.-]+?)(?:/tree/([\w.-]+))?/?(?:@([\w.-]+))?", text.strip())
        if not m:
            raise Refused("Write it as owner/name, as on the model page.")
        repo, rev = m[1], m[2] or m[3] or "main"

        def get(url):
            req = urllib.request.Request("https://huggingface.co/" + url, headers={"User-Agent": "python-urllib"})
            if os.environ.get("HF_TOKEN"):
                req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read()

        try:
            info = json.loads(get("api/models/%s/revision/%s?blobs=true" % (repo, rev)))
            files = {f["rfilename"]: f.get("size") or 0 for f in info.get("siblings", [])}
            with tempfile.TemporaryDirectory() as t:
                for f in ("config.json", "params.json"):
                    if f in files:
                        (Path(t) / f).write_bytes(get("%s/resolve/%s/%s" % (repo, rev, f)))
                if "consolidated.safetensors.index.json" in files:
                    (Path(t) / "consolidated.safetensors.index.json").write_text("{}")
                kind = sh("bash", SERVE, "--ckpt-kind", t).strip()
                cfg = json.loads(read(Path(t) / "config.json", "{}"))
        except urllib.error.HTTPError as e:
            raise Refused("Hugging Face has no such public model." if e.code in (401, 403, 404) else "Hugging Face answered %d." % e.code) from e
        except (OSError, ValueError) as e:
            raise Refused("Hugging Face cannot be reached: %s" % e) from e
        if not files.keys() & {"config.json", "params.json"} and any(f.endswith(".gguf") for f in files):
            raise Refused("This page holds several GGUF versions. Download the one you want, then add its folder above.")
        m = classify(cfg, kind)
        if "why" in m:
            raise Refused(m["why"] + " Nothing was downloaded.")
        if m["estimated"]:
            raise Refused("Recognized as %s %s, but its RAM is only known once it is on disk: download it, then add its folder above." % (m["family"], m["quant"]))
        size = sum(files.values())
        name = repo.split("/")[1] + ("" if rev == "main" else "-" + rev)
        path = HOME / "models" / name
        offer = {**m, "path": str(path), "show": tilde(path), "folder": name, "gb": round(size / 1e9), "bytes": size, "experts": 0,
                 "get": repo + ("" if rev == "main" else "@" + rev)}
        self.offers[str(path)] = offer
        return {"path": str(path), "text": "Recognized as %s %s, %d GB." % (m["family"], m["quant"], offer["gb"])}

    def download(self, path: str) -> dict:
        with self.lock:
            if self.dl and self.dl["proc"].poll() is None:
                raise Refused("A download is already running.")
            offer = self.offers.get(path)
            if not offer:
                offer = next(({"get": k["alias"], "bytes": k["gb"] * 10**9} for k in known_downloads() if str(Path(k["dir"]).expanduser()) == path), None)
            if not offer:
                raise Refused("Unknown download.")
            there = Path(path)
            while not there.exists():
                there = there.parent
            free, have = shutil.disk_usage(there).free, used(path)
            if free + have < offer["bytes"] + 10**9:
                raise Refused("Not enough room on that disk: %d GB needed, %d GB free." % (offer["bytes"] / 1e9, (free + have) / 1e9))
            LOGS.mkdir(parents=True, exist_ok=True)
            with open(LOGS / "download.log", "wb") as log:
                proc = subprocess.Popen(["bash", DOWNLOAD, offer["get"], path], stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
            self.dl = {"path": path, "bytes": offer["bytes"], "proc": proc}
        return {}

    def cancel_download(self) -> dict:
        if self.dl and self.dl["proc"].poll() is None:
            os.killpg(self.dl["proc"].pid, signal.SIGTERM)
        return {}

    def download_state(self) -> dict | None:
        if not self.dl:
            return None
        code = self.dl["proc"].poll()
        doc = {"path": self.dl["path"], "done": code is not None, "share": min(1, used(self.dl["path"]) / max(1, self.dl["bytes"]))}
        if code and code > 0:
            doc["error"] = (tail(LOGS / "download.log", 1) or ["The download stopped."])[0]
        return doc


def used(path: str) -> int:
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                n += os.stat(os.path.join(root, f)).st_blocks * 512
            except OSError:
                pass
    return n


def together(url: str, model: str, n: int) -> dict:
    """n requests writing at once: tokens a second for each and in total, over the time all of them write."""
    sys.path.insert(0, str(HERE / "bench"))
    from quick_bench import post
    got: list = [None] * n

    def one(i: int) -> None:
        t0 = time.time()
        first, last, tokens, _ = post(url, {"model": model, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}, "messages": [
            {"role": "user", "content": "[run %d-%d] Write a long, detailed technical story about database migration number %d." % (time.time_ns(), i, i + 1)}]}, True)
        if first and last and last > first:
            got[i] = (t0 + first, t0 + last, tokens - 1)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = [g for g in got if g]
    if len(rows) < n:
        raise ValueError("a request got no answer")
    each = [tokens / (b - a) for a, b, tokens in rows]
    return {"n": n, "each": round(sum(each) / n, 1), "total": round(sum(r[2] for r in rows) / (max(r[1] for r in rows) - min(r[0] for r in rows)), 1)}


jobs = Jobs()


# ---------------------------------------------------------------------------------------------- HTTP

def add_dir(body: dict) -> dict:
    text = str(body.get("dir", "")).strip()
    p = Path(text).expanduser()
    if not text or not p.is_absolute():
        raise Refused("Write the whole path, such as /data/models or ~/models.")
    if not p.is_dir():
        raise Refused("There is no such folder.")
    good, bad = scan([str(p)])
    if not good and not bad:
        raise Refused("No model in this folder, nor four levels below it.")
    show = tilde(p)
    if show not in ["~/models", *conf.d["dirs"]]:
        conf.d["dirs"].append(show)
        conf.save()
    return {"good": len(good), "bad": len(bad)}


def drop_dir(body: dict) -> dict:
    conf.d["dirs"] = [d for d in conf.d["dirs"] if d != body.get("dir")]
    conf.save()
    return {}


def drop_measure(body: dict) -> dict:
    conf.d["measures"] = [m for m in conf.d["measures"] if m.get("argv") != body.get("argv")]
    conf.save()
    return {}


GETS = {
    "/api/setup": lambda q: setup("fresh" in q),
    "/api/check": lambda q: machine_check("fresh" in q),
    "/api/live": lambda q: jobs.live(int(q["port"][0]) if q.get("port", ["x"])[0].isdigit() else None),
}
POSTS = {
    "/api/start": jobs.start, "/api/stop": lambda b: jobs.stop(), "/api/measure": lambda b: jobs.measure(),
    "/api/dir": add_dir, "/api/dir/drop": drop_dir, "/api/measure/drop": drop_measure,
    "/api/hf": lambda b: jobs.check_hf(str(b.get("id", ""))), "/api/download": lambda b: jobs.download(str(b.get("path", ""))),
    "/api/download/cancel": lambda b: jobs.cancel_download(),
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:
        pass

    def local(self) -> bool:
        """This page starts containers: only a page this program served may ask. A site opened in the same browser is
        told apart by its Host (a name that resolves to 127.0.0.1) or its Origin."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host.rsplit(":", 1)[0] in ("127.0.0.1", "localhost") and origin in (None, "http://" + host) \
            and self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")

    def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        for k, v in (("Content-Type", kind + "; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
                     ("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def answer(self, fn, arg) -> None:
        try:
            self.reply(200, json.dumps(fn(arg)).encode())
        except Refused as e:
            self.reply(409, json.dumps({"error": str(e)}).encode())
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # shown on the page, which goes on
            self.reply(500, json.dumps({"error": "%s: %s" % (type(e).__name__, e)}).encode())

    def do_GET(self) -> None:
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/":  # it holds nothing of this machine: a link to it may be followed from anywhere
            self.reply(200, (HERE / "ui" / "index.html").read_bytes(), "text/html")
        elif not self.local():
            self.reply(403, b"{}")
        elif url.path in GETS:
            self.answer(GETS[url.path], urllib.parse.parse_qs(url.query, keep_blank_values=True))
        else:
            self.reply(404, b"{}")

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, 1 << 16))
        if not self.local() or not self.headers.get("Content-Type", "").startswith("application/json"):
            self.reply(403, b"{}")
        elif self.path not in POSTS:
            self.reply(404, b"{}")
        else:
            try:
                doc = json.loads(body or b"{}")
            except ValueError:
                doc = None
            self.answer(POSTS[self.path], doc) if isinstance(doc, dict) else self.reply(400, b"{}")


def show(url: str) -> None:
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        webbrowser.open(url)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=PORT, help="port of the page (default %d)" % PORT)
    ap.add_argument("--models", action="append", default=[], metavar="DIR", help="a folder to look for models in, besides ~/models (remembered)")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args()
    for d in a.models:
        try:
            add_dir({"dir": os.path.abspath(os.path.expanduser(d))})
        except Refused as e:
            sys.exit("--models %s: %s" % (d, e))
    url = "http://127.0.0.1:%d" % a.port
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError as e:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                ours = b"<title>freetoken-rdna3</title>" in r.read(4096)
        except (OSError, ValueError):
            ours = False
        if not ours:
            sys.exit("The page is not started: port %d: %s. Another program uses it: pick another one with --port." % (a.port, e.strerror))
        print("The page is already open at %s" % url)
        if not a.no_open:
            show(url)
        return
    jobs.page_port = a.port
    httpd.daemon_threads = True
    threading.Thread(target=machine_check, daemon=True).start()
    print("The page is at %s (Ctrl+C ends it; a server it started keeps running)" % url, flush=True)
    if not a.no_open:
        show(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    if jobs.proc and jobs.proc.poll() is None:
        print("The server keeps running. To stop it once its model is loaded: docker stop %s" % NAME)


if __name__ == "__main__":
    main()
