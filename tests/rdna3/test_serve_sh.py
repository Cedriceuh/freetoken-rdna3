"""rdna3/serve.sh on a fake machine: a KFD topology (RX 7900 XTX + XT), a meminfo and docker / getent stubs.

Nothing here touches Docker or a GPU; the RAM arithmetic and the commands serve.sh suggests or prints are checked.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVE = ROOT / "rdna3" / "serve.sh"
GIB = 1 << 30

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

DOCKER_STUB = r"""#!/usr/bin/env bash
# fake docker: the STUB_* variables say what this machine has
case "$1" in
  info)
    [ -z "${STUB_NO_DAEMON:-}" ] || exit 1
    [[ "$*" == *SecurityOptions* ]] && echo "${STUB_SECURITY:-[\"name=seccomp,profile=builtin\"]}"
    exit 0 ;;
  image)
    [ -n "${STUB_IMAGE_ID:-}" ] || exit 1
    [[ "$*" == *kernel-cache* ]] && { echo "${STUB_KERNELS:-<no value>}"; exit 0; }
    echo "$STUB_IMAGE_ID"; exit 0 ;;
  run)
    [ -n "${STUB_IMAGE_ID:-}" ] || exit 125   # the real one would try to pull the tag
    [[ "$*" == *PROVENANCE* ]] && { printf '%s' "${STUB_PROV:-}"; exit 0; }
    exit 0 ;;                                  # grep -q --default-temperature: found
  ps)
    [[ "$*" == *ancestor=* ]] && exit 0         # the running server is of an older image than the tag
    [ -z "${STUB_RUNNING:-}" ] || printf 'c0ffee\nbadf00d\n'
    exit 0 ;;
  inspect)                                     # the server with the GPUs, and a container without them
    echo "/${STUB_RUNNING} /dev/kfd /dev/dri "; echo "/webapp "; exit 0 ;;
esac
exit 0
"""

GETENT_STUB = r"""#!/usr/bin/env bash
case "$1 $2" in
  "group video") echo "video:x:44:" ;;
  "group render") echo "render:x:992:" ;;
  *) exit 2 ;;
esac
"""


def _gpu_node(nodes: Path, i: int, simd: int, vram: int, bus: int, gfx: int = 110000) -> None:
    d = nodes / str(i)
    (d / "mem_banks" / "0").mkdir(parents=True)
    (d / "properties").write_text(
        f"simd_count {simd}\nlocation_id {bus << 8}\ndomain 0\ngfx_target_version {gfx}\n")
    (d / "mem_banks" / "0" / "properties").write_text(f"size_in_bytes {vram}\n")


# igpu: an integrated GPU, a few compute units of another architecture reporting a share of the RAM as its memory
CARDS = {"xt": (168, 20 * GIB), "xtx": (192, 24 * GIB), "igpu": (4, 62 * GIB)}
GFX = {"igpu": 100306}


@pytest.fixture
def machine(tmp_path):
    """Returns run(args, ram_gib, cards, serve, **stub_env) -> combined output of serve.sh on the fake machine."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", DOCKER_STUB), ("getent", GETENT_STUB)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    model = tmp_path / "Qwen3.8 NVFP4"  # a space in the path on purpose
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type": "qwen4_exp", "quantization_config": {"quant_algo": "NVFP4"}}')
    (model / "model.safetensors.index.json").write_text("{}")  # a finished download, as --check sees one
    meminfo = tmp_path / "meminfo"

    def run(args, ram_gib=125.7, cards=("xt", "xtx"), serve=SERVE, used_gib=10, **stub):
        nodes = tmp_path / ("kfd-" + "-".join(cards))
        if not nodes.exists():
            (nodes / "0").mkdir(parents=True)
            (nodes / "0" / "properties").write_text("simd_count 0\n")  # the CPU node
            for i, c in enumerate(cards, 1):  # buses no real device uses
                _gpu_node(nodes, i, *CARDS[c], 0xF0 + i, GFX.get(c, 110000))
        kib = int(ram_gib * (1 << 20))
        meminfo.write_text(f"MemTotal: {kib} kB\nMemAvailable: {kib - used_gib * (1 << 20)} kB\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("STUB_")}
        env.update(PATH=f"{bin_dir}:{env['PATH']}", SERVE_SH_MEMINFO=str(meminfo), SERVE_SH_KFD_NODES=str(nodes),
                   SERVE_SH_KFD_DEV=str(meminfo))  # the compute driver's device node: any file that exists
        env.update({f"STUB_{k.upper()}": v for k, v in stub.items()})
        args = [str(model) if a == "MODEL" else a for a in args]
        r = subprocess.run(["bash", str(serve), *args], env=env, capture_output=True, text=True, timeout=120)
        return r.stdout + r.stderr

    return run


@pytest.mark.parametrize("ram", [125.7, 133.2, 140.0, 160.3])
def test_offered_setups_are_judged_the_same(machine, ram):
    # what --check offers without a condition must not turn "tight" or "over" when asked for, nor one request more fit
    def verdict(n, ctx):
        out = machine(["--check", "--model", "MODEL", "--agents", str(n), "--ctx", ctx], ram_gib=ram)
        return re.search(r"^  (ok|warn|FAIL) +NVFP4, %d x %s tokens" % (n, ctx), out, re.M)[1]

    offers = re.findall(r"^ +(\d+) tokens: (\d+) \(~", machine(["--check", "--model", "MODEL"], ram_gib=ram), re.M)
    assert offers
    for ctx, n in offers:
        assert verdict(int(n), ctx) == "ok" and verdict(int(n) + 1, ctx) != "ok"


def test_one_card_when_the_ram_holds_no_more(machine):
    # NVFP4 locks ~85 GiB on two cards and ~75 on one: at 105 GiB of RAM the larger card alone is suggested
    out = machine(["--check", "--model", "MODEL"], ram_gib=105, image_id=IMG)
    assert "on two cards: locks ~85 GiB, more than this machine can hold; one card takes less" in out, out
    assert "one request of 131072 tokens on one card, K/V in VRAM: locks ~75 GiB: fits with little else" in out, out
    assert re.search(r"^Next: rdna3/serve.sh --model \S.* --gpus 1$", out, re.M), out
    # the cards chosen by hand are not changed
    assert "one card takes less" not in machine(["--check", "--model", "MODEL", "--gpus", "1,0"], ram_gib=105, image_id=IMG)


def test_no_name_is_needed(machine):
    def cmd(args, **more):
        out = machine([*args, "--model", "MODEL", "--dry-run"], image_id=IMG, **more)
        return next(line for line in out.splitlines() if " ft serve " in line), out

    # the two largest cards, larger one first; the same server as by its name
    assert cmd([])[0] == cmd(["xtx-xt"])[0]
    # one of them, or the only one there
    assert cmd(["--gpus", "1"])[0] == cmd(["xtx", "--gpus", "1"])[0]
    assert cmd([], cards=("xtx",))[0] == cmd(["xtx"], cards=("xtx",))[0]
    # identical cards: an even split, and said not to be measured
    even, out = cmd([], cards=("xt", "xt"))
    assert even == cmd(["xt-xt"], cards=("xt", "xt"))[0] and "FREETOKEN_TP_SPLIT" not in even, even
    assert "UNTESTED on these cards" in out and "UNTESTED" not in cmd([])[1], out
    out = machine(["--model", "MODEL", "--gpus", "5", "--dry-run"], image_id=IMG)
    assert "no GPU 5 here" in out and "docker run" not in out, out
    out = machine(["nonsense", "--model", "MODEL", "--dry-run"], image_id=IMG)
    assert "no setup named 'nonsense'" in out and "docker run" not in out, out
    assert "usage: " in machine(["xtx-xt"], image_id=IMG)


def test_every_name_has_its_settings(machine):
    # a line of names.txt: the name, a file of rdna3/profiles, the cards, then KEY=value
    folder = ROOT / "rdna3" / "profiles"
    rows = [line.split() for line in (folder / "names.txt").read_text().splitlines() if line and line[0] != "#"]
    listed = machine(["--list"])
    for name, file, cards, *sets in rows:
        assert (folder / (file + ".env")).is_file() and all(re.fullmatch(r"[A-Z0-9_]+=\S*", s) for s in sets), name
        assert re.search(r"^%s +%s " % (name, re.escape(cards.replace(",", " + "))), listed, re.M), listed
    # every section is made of words serve.sh knows
    words = set(re.findall(r"^\[(.*)\]$", "\n".join(f.read_text() for f in folder.glob("*.env")), re.M))
    assert {w for s in words for w in s.split()} <= {"even", "uneven", "16gib", "several", "ram", "35b"}, words


def test_running_server_of_an_older_image_is_seen(machine):
    out = machine(["--check"], image_id="sha256:" + "1" * 64, running="llm-freetoken")
    assert "a container with the GPUs is running (llm-freetoken)" in out, out  # webapp has no GPU


def test_start_note_checks_the_pool_asked_for(machine):
    # 3 x 262k with NVFP4 on 125.7 GiB is "tight": the note must suggest the check of that pool, not the name's 4
    out = machine(["xtx-xt-4x262k", "--model", "MODEL", "--dry-run", "--", "--kv-reserve-tokens", "787500"],
                  image_id="sha256:" + "1" * 64)
    note = next(line for line in out.splitlines() if line.startswith("note: this server will lock"))
    assert "--check --model " in note and "Qwen3.8\\ NVFP4 xtx-xt-4x262k -- --kv-reserve-tokens 787500" in note, note


def test_dry_run_prints_the_rootless_command(machine):
    out = machine(["xtx-xt", "--model", "MODEL", "--dry-run"], image_id="sha256:" + "1" * 64,
                  security='["name=seccomp,profile=builtin","name=rootless"]')
    assert "ft serve" in out and "--oom-score-adj" not in out, out
    out = machine(["xtx-xt", "--model", "MODEL", "--dry-run"], image_id="sha256:" + "1" * 64)
    assert "--oom-score-adj -999" in out, out


def test_dry_run_without_an_image_keeps_the_temperature(machine):
    out = machine(["xtx-xt", "--model", "MODEL", "--dry-run"])
    assert "--default-temperature 0.6" in out and "predates" not in out, out


def test_the_long_context_pair_profiles_size_the_server(machine):
    """ERNIE 5.5 Flash at 262,144 tokens: one session, or two or three under a 115 GiB cap (each slot given to the
    caches is 5.7 MiB of experts more in RAM); a launcher's `-- --default-temperature` reaches the pair server."""
    one = machine(["ernie55-q3km-1x262k", "--model", "MODEL", "--dry-run"], image_id="sha256:" + "2" * 64)
    assert "--ctx 262144" in one and "--parallel 1" in one and "--slots 1780,2330" in one and "--memory 110g" in one, one
    two = machine(["ernie55-q3km-2x262k", "--model", "MODEL", "--dry-run", "--", "--default-temperature", "0.6"],
                  image_id="sha256:" + "2" * 64)
    assert "--ctx 262144" in two and "--parallel 2" in two and "--slots 1600,2150" in two and "--memory 115g" in two, two
    assert "--parallel 2 --default-temperature 0.6" in two, two
    three = machine(["ernie55-q3km-3x262k", "--model", "MODEL", "--dry-run"], image_id="sha256:" + "2" * 64)
    assert "--ctx 262144" in three and "--parallel 3" in three and "--slots 1600,1930" in three, three
    assert "--memory 115g" in three, three
    assert "FREETOKEN_ERNIE_SCRATCH=400,250" in three and "FREETOKEN_ERNIE_ATTN_ROWS=2048" in three, \
        "the third session fits on a smaller pool on the second card and a bounded attention transient"
    assert "FREETOKEN_ERNIE_BANK_PIN=1" in three and "FREETOKEN_ERNIE_PREFETCH=1" in three, \
        "a prompt's read: the RAM experts read where they are, a layer's copied while its attention runs"
    assert "FREETOKEN_ERNIE_PIN_RESEAT_MIB=512" in three and "FREETOKEN_ERNIE_SHARED_HAND=1" in three, three
    assert "FREETOKEN_ERNIE_PREFILL_CPU_ROWS=10" in three and "FREETOKEN_ERNIE_SPILL_ROUTES=2000" in three, three
    assert "FREETOKEN_ERNIE_BANK_PIN" not in two and "FREETOKEN_ERNIE_SHARED_HAND" not in two, two
    assert "FREETOKEN_ERNIE_DSA_SCORE_KERNEL=1" in three, "the long prompts' scoring kernel"
    assert "FREETOKEN_ERNIE_RESEAT=1" in three and "FREETOKEN_ERNIE_RESEAT" not in two, "the seats that follow the decode"
    assert "FREETOKEN_ERNIE_PARK_TOKENS=262144" in three, "a conversation that loses its slot waits in RAM"
    assert "FREETOKEN_ERNIE_LANES=2" in three, "three requests' decode steps share a card"
    assert "FREETOKEN_ERNIE_SCRATCH" not in two and "FREETOKEN_ERNIE_ATTN_ROWS" not in two, two


def test_the_pair_entry_runs_the_family_server(machine):
    """ERNIE 5.5 Flash: the engine's multi-GPU is TP-only and the fitting layout is a layer split, so its profile starts
    the package's own server (`ENTRY=pair`) with its own sizing keys instead of `ft serve`."""
    out = machine(["ernie55-q3km", "--model", "MODEL", "--dry-run"], image_id="sha256:" + "2" * 64)
    assert "-m freetoken.models.ernie55.pair_server" in out, out
    assert "--slots 1950,2500" in out and "--ctx 32768" in out and "--chunk 4096" in out, out
    assert "FREETOKEN_ERNIE_RESIDENT=1" in out, "the profile's own keys reach the container: no expert is read from the drive after the load"
    assert "--parallel 2" in out, out
    assert "picked" not in out and "GPUs: 0,1 (order pinned by the profile's GPU_ORDER)" in out, out
    assert "HIP_VISIBLE_DEVICES=0,1" in out, "GPU_ORDER pins the order: the follower carries the 3.07 GiB head"
    assert "ft serve" not in out and "--default-temperature" not in out, "the engine's flags do not reach this server"
    assert "--entrypoint python3" in out, "the image's command is `ft`; this entrypoint replaces it"


def test_a_pinned_order_still_yields_to_gpus(machine):
    out = machine(["ernie55-q3km", "--model", "MODEL", "--gpus", "1,0", "--dry-run"], image_id="sha256:" + "2" * 64)
    assert "HIP_VISIBLE_DEVICES=1,0" in out and "pinned by the profile" not in out, out


def test_mistral_consolidated_checkpoint_is_recognized(machine, tmp_path):
    """Mistral 5 Nano ships params.json + consolidated index (no config.json): its settings are its own, with or without
    a name."""
    model = tmp_path / "mistral"
    model.mkdir()
    (model / "params.json").write_text('{"hybrid_layer_pattern": "M-M", "layer_naming_convention": "megatron"}')
    (model / "consolidated.safetensors.index.json").write_text(
        '{"weight_map": {"tok_embeddings.weight": "consolidated-00001-of-00001.safetensors"}}')
    weights = model / "consolidated-00001-of-00001.safetensors"
    weights.write_bytes(b"")
    m = ["--model", str(model)]
    out = machine(["--check", *m], image_id=IMG)
    assert "Mistral 5 Nano checkpoint (consolidated params.json)" in out and "RAM use is not known" not in out, out
    assert "Mistral 5 Nano, up to 4 requests sharing 262144 tokens on two cards, K/V in VRAM: locks ~52 GiB" in out, out
    assert "Next: rdna3/serve.sh --model" in out, out
    out = machine(["--check", *m, "mistral5-nano-xtx-xt-1m"], image_id=IMG)
    assert "sharing 1048576 tokens on two cards, K/V in RAM: locks ~61 GiB" in out, out
    assert "Next: rdna3/serve.sh --model" in out and "mistral5-nano-xtx-xt-1m\n" in out, out
    for card in ("xtx", "xt"):
        out = machine(["--check", *m], cards=(card,), image_id=IMG)
        assert "Mistral 5 Nano, one request of 131072 tokens on one card, K/V in VRAM: locks ~49 GiB" in out, out
    weights.unlink()
    out = machine(["--check", *m], image_id=IMG)
    assert "Mistral 5 Nano checkpoint" in out and "download not finished (1 weight files missing)" in out, out
    out = machine([*m, "--dry-run"], image_id=IMG)
    assert "--served-model-name mistral5-nano " in out and "--cuda-graph-max-bs 4 " in out, out
    assert "FREETOKEN_TP_SPLIT=0.55" in out and "FREETOKEN_HOST_ALLREDUCE=1" in out, out
    assert "FREETOKEN_HOST_KV=0" in out and "--expert-load parallel" in out, out
    assert "--speculative-algorithm mtp --speculative-num-steps 2 " in out, out
    out = machine([*m, "--no-mtp", "--dry-run"], image_id=IMG)
    assert "--speculative" not in out and "--memory-ratio 0.81" in out, out
    assert "--text-model-only" in out, out
    out = machine([*m, "--vision", "--dry-run"], image_id=IMG)
    assert "--image-max-tokens 3025" in out and "--text-model-only" not in out, out
    out = machine(["--check", *m, "--vision"], image_id=IMG)
    assert "K/V in VRAM: locks ~55 GiB" in out, out
    # one long context, or several: the K/V in RAM
    for args, sizes in ((["mistral5-nano-xtx-xt-1m"], "1048576 --kv-reserve-tokens 1048576"), (["--ctx", "1048576"], "1048576 --kv-reserve-tokens 1048576"),
                        (["mistral5-nano-xtx-xt-4x262k"], "262144 --kv-reserve-tokens 1050000"), (["--agents", "4"], "262144 --kv-reserve-tokens 1050000")):
        out = machine([*args, *m, "--dry-run"], image_id=IMG)
        assert "--max-seq-len-override " + sizes in out and "FREETOKEN_SDSA_KV_HOST=1" in out, out
        assert "--max-running-requests 4 " in out and "--served-model-name mistral5-nano " in out, out


def _exl3(tmp_path, bits):
    d = tmp_path / f"exl3-{bits}"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(
        '{"model_type": "qwen4_exp", "quantization_config": {"quant_method": "exl3", "bits": %s}}' % bits)
    (d / "model.safetensors.index.json").write_text("{}")  # a finished download, as --check sees one
    return str(d)


def test_check_offers_low_ram_on_64_gb(machine, tmp_path):
    # 62.7 GiB (a 64 GB machine): EXL3 3.05 bpw with its RAM tier leaves no room for a desktop's programs, without
    # it the server fits a machine kept for it: --check says so and its command carries --low-ram
    model, img = _exl3(tmp_path, 3.05), "sha256:" + "1" * 64
    out = machine(["--check", "--model", model], ram_gib=62.7, image_id=img)
    assert "EXL3 3.05 bpw, up to 4 requests sharing 262144 tokens on two cards, K/V in VRAM: locks ~63 GiB, more than this machine can hold" in out, out
    assert "with --low-ram (no RAM tier, the experts loaded one file at a time): ~52 GiB" in out, out
    nxt = next(line for line in out.splitlines() if line.startswith("Next: "))
    assert nxt.startswith("Next: rdna3/serve.sh --model ") and nxt.endswith(" --low-ram"), nxt
    again = machine(["--check", "--low-ram", "--model", model], ram_gib=62.7, image_id=img)
    assert "K/V in VRAM, --low-ram: locks ~52 GiB: fits a machine that runs little else" in again, again
    assert " --low-ram" in next(line for line in again.splitlines() if line.startswith("Next: ")), again
    # one card: ~47 GiB
    one = machine(["--check", "--model", model], ram_gib=62.7, cards=("xtx",), image_id=img)
    assert "with --low-ram (no RAM tier, the experts loaded one file at a time): ~47 GiB" in one, one
    # NVFP4's experts alone outgrow the machine: no --low-ram command, the EXL3 checkpoint named instead
    out = machine(["--check", "--model", "MODEL"], ram_gib=62.7, image_id=img)
    assert re.search(r"FAIL  NVFP4, .* on two cards, K/V in VRAM: locks ~85 GiB", out), out
    assert "an EXL3 3.05 bpw checkpoint fits this machine with --low-ram (~52 GiB locked)" in out, out
    assert not any(line.startswith("Next: ") and "--low-ram" in line for line in out.splitlines()), out
    # an EXL3 checkpoint of another size has no measured figures: said, and no RAM verdict for it
    out = machine(["--check", "--model", _exl3(tmp_path, 5.0)], ram_gib=62.7, image_id=img)
    assert "only 3.05 bpw is measured here" in out and "with --low-ram (no RAM tier" not in out, out
    assert "EXL3 5.0 bpw, up to" not in out, out
    # the container's limit (whole GiB, the machine's RAM minus 6) must hold the ~52 GiB locked plus 3 of growth
    out = machine(["--check", "--model", model], ram_gib=61.0, image_id=img)
    assert "with --low-ram (no RAM tier" in out, out
    out = machine(["--check", "--model", model], ram_gib=60.9, image_id=img)
    assert "FAIL  EXL3 3.05 bpw, up to 4 requests" in out and "--low-ram" not in out, out
    # the reference machine is told nothing about it
    out = machine(["--check", "--model", model], image_id=img)
    assert "--low-ram" not in out, out


def test_low_ram_sets_the_server_up(machine, tmp_path):
    model, img = _exl3(tmp_path, 3.05), "sha256:" + "1" * 64

    def cmd(out):
        return next(line for line in out.splitlines() if " ft serve " in line)

    out = machine(["xtx-xt", "--model", model, "--low-ram", "--dry-run"], ram_gib=62.7, image_id=img)
    c = cmd(out)
    assert " --memory 56g " in c and "FREETOKEN_HOST_KV=0" in c and "FREETOKEN_HOST_KV=1" not in c, c
    assert "FREETOKEN_GDN_SNAP_HOST" not in c, c   # the cached GatedDeltaNet states stay in VRAM: 2.2 GiB of RAM
    assert re.findall(r"--expert-load (\S+)", c) == ["serial"], c
    assert "note: --low-ram: this server will lock ~52 GiB of this 62.7 GiB machine (container limit 56g)" in out, out
    assert "warning:" not in out, out
    # without the option the same start warns, and the profile's settings stay
    out = machine(["xtx-xt", "--model", model, "--dry-run"], ram_gib=62.7, image_id=img)
    assert "warning: this server will lock ~63 GiB" in out and "FREETOKEN_HOST_KV=1" in cmd(out), out
    assert "FREETOKEN_GDN_SNAP_HOST=1" in cmd(out), out
    assert re.findall(r"--expert-load (\S+)", cmd(out)) == ["parallel"], out
    # --memory wins; a larger machine keeps the profile's limit; one card
    out = machine(["xtx-xt", "--model", model, "--low-ram", "--memory", "60g", "--dry-run"], ram_gib=62.7, image_id=img)
    assert " --memory 60g " in cmd(out), out
    out = machine(["xtx-xt", "--model", model, "--low-ram", "--dry-run"], image_id=img)
    assert " --memory 110g " in cmd(out) and "FREETOKEN_HOST_KV=0" in cmd(out), out
    out = machine(["xtx", "--model", model, "--low-ram", "--dry-run"], ram_gib=62.7, image_id=img, cards=("xtx",))
    assert " --memory 56g " in cmd(out) and "will lock ~47 GiB" in out, out
    # the profiles with the K/V in RAM have no RAM tier to drop
    out = machine(["xtx-xt-4x262k", "--model", model, "--low-ram", "--dry-run"], ram_gib=62.7, image_id=img)
    assert "--low-ram keeps the K/V in VRAM" in out and " ft serve " not in out, out


@pytest.fixture
def repo(tmp_path):
    """A clean git repository holding a copy of rdna3/serve.sh and its profiles: (serve.sh, HEAD, HEAD's tree)."""
    if shutil.which("git") is None:
        pytest.skip("needs git")
    r = tmp_path / "repo"
    shutil.copytree(ROOT / "rdna3" / "profiles", r / "rdna3" / "profiles")
    shutil.copy(SERVE, r / "rdna3" / "serve.sh")
    git = lambda *a: subprocess.run(["git", "-C", str(r), *a], capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t")
    return r / "rdna3" / "serve.sh", git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")


IMG = "sha256:" + "1" * 64


def test_check_runs_outside_a_git_checkout(machine, tmp_path):
    # the files of a downloaded archive: no commit to compare the image with, the check goes on to the end
    r = tmp_path / "archive"
    shutil.copytree(ROOT / "rdna3" / "profiles", r / "rdna3" / "profiles")
    shutil.copy(SERVE, r / "rdna3" / "serve.sh")
    out = machine(["--check", "--model", "MODEL"], serve=r / "rdna3" / "serve.sh", image_id=IMG,
                  prov=f"commit {'1' * 40}\n")
    assert "ok    image freetoken-rdna3:latest" in out and "RAM: 125.7 GiB" in out and "Model: " in out, out


def test_image_of_a_clean_head_is_ok(machine, repo):
    serve, head, tree = repo
    out = machine(["--check"], serve=serve, image_id=IMG, prov=f"commit {head}\ntree   {tree}\n")
    assert f"built from this checkout's commit ({head[:7]})" in out and "local changes" not in out, out


def test_image_with_files_not_in_a_clean_head_is_flagged(machine, repo):
    serve, head, _ = repo
    out = machine(["--check"], serve=serve, image_id=IMG, prov=f"commit {head}\ntree   {'0' * 40}\n")
    assert "with changes not in it: rebuild" in out, out


def test_dirty_checkout_built_from_its_head_is_not_told_to_rebuild(machine, repo):
    # an image built from these very local changes records another tree than HEAD's: only the note
    serve, head, _ = repo
    (serve.parent / "profiles" / "one-card.env").write_text("# a local change\n", encoding="utf-8")
    out = machine(["--check"], serve=serve, image_id=IMG, prov=f"commit {head}\ntree   {'0' * 40}\n")
    assert "the checkout has local changes" in out and "rebuild" not in out, out


def test_provenance_without_a_tree_compares_the_commit(machine, repo):
    serve, head, _ = repo
    out = machine(["--check"], serve=serve, image_id=IMG, prov=f"commit {'1' * 40}\n")
    assert f"was built from commit 1111111, this checkout is at {head[:7]}" in out, out


def test_exl3_ratio_follows_the_profile(machine, tmp_path):
    # an EXL3 checkpoint on two cards gets serve.sh's own --memory-ratio after the profile's: 0.77 unless
    # the settings have an EXL3_RATIO (K/V in RAM: 0.78); a heavier checkpoint than the measured one, 0.76 whatever it says
    def last_ratio(profile, bits=None):
        model = "MODEL"
        if bits is not None:
            d = tmp_path / f"exl3-{bits}"
            d.mkdir(exist_ok=True)
            (d / "config.json").write_text(
                '{"model_type": "qwen4_exp", "quantization_config": {"quant_method": "exl3", "bits": %s}}' % bits)
            model = str(d)
        out = machine([profile, "--model", model, "--dry-run"], image_id="sha256:" + "1" * 64)
        cmd = next(line for line in out.splitlines() if " ft serve " in line)
        return re.findall(r"--memory-ratio (\S+)", cmd)[-1]

    assert last_ratio("xtx-xt", 3.05) == "0.77" and last_ratio("xtx-xt-4x262k", 3.05) == "0.78"
    assert last_ratio("xtx-xt", 5.0) == "0.76" and last_ratio("xtx-xt-4x262k", 5.0) == "0.76"
    assert last_ratio("xtx-xt") == "0.80" and last_ratio("xtx-xt-4x262k") == "0.81"  # NVFP4: the profiles' own


def test_gguf_file_as_model(machine, tmp_path):
    # --model FILE.gguf: its folder is mounted, the file named to ft serve, the dense tensors loaded in bf16, and on
    # two cards the expert cache leaves room on the cards (the Q8_0 experts do not all fit as the NVFP4 ones do)
    gguf = tmp_path / "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    gguf.write_bytes(b"GGUF")
    out = machine(["xtx-xt-4x262k", "--model", str(gguf), "--dry-run"], image_id="sha256:" + "1" * 64)
    cmd = next(line for line in out.splitlines() if " ft serve " in line)
    assert f"-v {tmp_path}:/models/m:ro" in cmd and f"--model /models/m/{gguf.name} " in cmd, cmd
    assert "-e FREETOKEN_GGUF_DENSE_BF16=1" in cmd and "--served-model-name qwen4-35b-a3b" in cmd, cmd
    assert re.findall(r"--memory-ratio (\S+)", cmd)[-1] == "0.68", cmd
    out = machine(["xtx", "--model", str(gguf), "--dry-run"], image_id="sha256:" + "1" * 64)
    cmd = next(line for line in out.splitlines() if " ft serve " in line)
    assert re.findall(r"--memory-ratio (\S+)", cmd)[-1] == "0.80", cmd
    # --check: the second file of the split is missing, then there
    out = machine(["--check", "--model", str(gguf)], image_id="sha256:" + "1" * 64)
    assert "GGUF checkpoint: 1 of its 2 files missing" in out and "no config.json" not in out, out
    (tmp_path / "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf").write_bytes(b"GGUF")
    out = machine(["--check", "--model", str(gguf)], image_id="sha256:" + "1" * 64)
    assert "ok    Qwen4-35B-A3B GGUF checkpoint, 2 file(s)" in out, out


def test_an_integrated_gpu_is_not_picked(machine):
    # it reports more memory than a 24 GB card: sorted on memory alone it became rank 0
    out = machine(["xtx-xtx", "--model", "MODEL", "--dry-run"], cards=("igpu", "xtx", "xtx"))
    assert "HIP_VISIBLE_DEVICES=1,2" in out and "left out of the automatic choice" in out, out
    out = machine(["xtx", "--model", "MODEL", "--dry-run"], cards=("igpu", "xtx"))
    assert "HIP_VISIBLE_DEVICES=1 " in out, out
    out = machine(["--check", "--model", "MODEL"], cards=("igpu", "xtx"))
    assert "the server takes HIP 1\n" in out, out
    out = machine(["xtx-xt", "--model", "MODEL", "--dry-run"])  # no such GPU: nothing left out, nothing said
    assert "left out" not in out, out


def test_exl3_on_an_even_split_profile_gets_a_split(machine, tmp_path):
    # 640 intermediate rows are five 128-wide blocks: the server refuses the even split of identical cards
    model = tmp_path / "exl3"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type": "qwen4_exp", "quantization_config": {"quant_method": "exl3", "bits": 3.05}}')
    out = machine(["xtx-xtx", "--model", str(model), "--dry-run"], cards=("xtx", "xtx"))
    assert "-e FREETOKEN_TP_SPLIT=0.6 -e FREETOKEN_TP_SPLIT_DENSE=0.4 " in out, out
    out = machine(["xtx-xt", "--model", str(model), "--dry-run"])
    assert "FREETOKEN_TP_SPLIT=0.55" in out and "FREETOKEN_TP_SPLIT=0.6" not in out and "TP_SPLIT_DENSE" not in out, out
    out = machine(["xtx-xtx", "--model", "MODEL", "--dry-run"], cards=("xtx", "xtx"))  # NVFP4 halves its 16-row blocks
    assert "FREETOKEN_TP_SPLIT" not in out, out


def test_qwen4_35b_checkpoint_has_its_own_ram_figures(machine, tmp_path):
    # measured on two cards: 32.3 GiB locked on xtx-xt, 47.0 with the 1,050,048-token K/V pool in RAM; the
    # Qwen3.8-Flash-Next figures (104 GiB for that pool) would call it too much for a 125.7 GiB machine
    model = tmp_path / "Qwen4-35B-A3B-NVFP4"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type": "qwen4_moe", "quantization_config": {"quant_algo": "NVFP4"}}')
    out = machine(["--check", "--model", str(model)])
    assert "Qwen4-35B-A3B NVFP4 checkpoint" in out and "untested here" not in out, out
    assert "Qwen4-35B-A3B NVFP4, up to 4 requests sharing 262144 tokens on two cards, K/V in VRAM: locks ~32 GiB" in out, out
    out = machine(["--check", "--model", str(model), "--agents", "4"])
    assert "4 x 262144 tokens on two cards, K/V in RAM: locks ~47 GiB" in out, out
    # --vision: a tower on each card (50.1 GiB measured), its pictures in groups on the matrix cores; other models as before
    out = machine(["--check", "--model", str(model), "--agents", "4", "--vision"])
    assert "4 x 262144 tokens on two cards, K/V in RAM: locks ~50 GiB" in out, out
    img, on = "sha256:" + "1" * 64, "-e FREETOKEN_VIT_GROUP=10240 -e FREETOKEN_VIT_WMMA=1"
    out = machine(["--model", str(model), "--agents", "4", "--vision", "--dry-run"], image_id=img)
    assert on + " -e FREETOKEN_VIT_SPLIT=1" in out, out
    out = machine(["--model", str(model), "--vision", "--dry-run"], cards=("xtx",), image_id=img)
    assert on in out and "FREETOKEN_VIT_SPLIT" not in out, out
    for args in ([str(model)], ["MODEL", "--vision"]):
        assert "FREETOKEN_VIT_" not in machine(["--dry-run", "--model", *args], image_id=img)
    out = machine(["--check", "--model", str(model)], cards=("xtx",))
    assert "Qwen4-35B-A3B NVFP4, one request of 131072 tokens on one card, K/V in VRAM: locks ~26 GiB" in out, out
    out = machine(["xtx-xt-4x262k", "--model", str(model), "--dry-run"], image_id="sha256:" + "1" * 64)
    assert "--served-model-name qwen4-35b-a3b " in out and "more than this" not in out, out
    out = machine(["xtx-xt-4x262k", "--model", str(model), "--served-name", "mine", "--dry-run"], image_id="sha256:" + "1" * 64)
    assert "--served-model-name mine " in out, out
    out = machine(["xtx-xt-4x262k", "--model", "MODEL", "--dry-run"], image_id="sha256:" + "1" * 64)
    assert "--served-model-name qwen3.8-flash-next " in out, out


def test_agents_size_the_pool(machine, tmp_path):
    # --agents N: N requests of --ctx tokens in the shared pool (the context and a spare page each), N of them run at
    # once past four, and --check counts what this machine's RAM holds
    model = tmp_path / "Qwen4-35B-A3B-NVFP4"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type": "qwen4_moe", "quantization_config": {"quant_algo": "NVFP4"}}')
    (model / "model.safetensors.index.json").write_text("{}")
    m = ["--model", str(model)]
    six = [*m, "--agents", "6", "--ctx", "500000"]
    for name in ([], ["xtx-xt-4x262k"]):
        out = machine([*name, *six, "--dry-run"], image_id=IMG)
        assert "note: 6 x 500000 tokens on two cards, K/V in RAM, ~89 GiB of RAM locked" in out, out
        assert "--max-seq-len-override 500000 --kv-reserve-tokens 3002136 " in out, out
        assert "--max-running-requests 6 " in out and "--cuda-graph-max-bs 6 " in out and "--max-running-requests 4" not in out, out
    out = machine([*m, "--agents", "2", "--ctx", "262144", "--dry-run"], image_id=IMG)
    assert "--kv-reserve-tokens 525000 " in out and "--max-running-requests 4 " in out, out
    # many short requests: as many as asked for, each with its states in RAM (five of 0.06 GiB), and a container limit
    # that follows
    out = machine([*m, "--agents", "40", "--ctx", "65536", "--dry-run"], image_id=IMG)
    assert "--max-running-requests 40 " in out and "note: 40 x 65536 tokens on two cards, K/V in RAM, ~91 GiB" in out, out
    out = machine(["--model", "MODEL", "--agents", "4", "--dry-run"], ram_gib=250, image_id=IMG)
    assert "~104 GiB of RAM locked" in out and "--memory 107g" in out, out
    out = machine(["--check", *m])
    assert re.search(r"262144 tokens: 11 \(~88 GiB\), 12 with little else running \(~94 GiB\)\n\s+500000 tokens: 6 \(~89 GiB\)\n\s+1000000 tokens: 3 \(~88 GiB\)", out), out
    out = machine(["--check", *m], ram_gib=62.5)
    assert re.search(r"262144 tokens: none, 1 with little else running \(~32 GiB\)\n\s+500000 tokens: none", out), out
    # a pool this machine cannot hold: the warning names the check of that very server, which offers what fits
    out = machine([*six, "--dry-run"], ram_gib=96, image_id=IMG)
    assert "more than this 96.0 GiB machine can hold" in out and "--ctx 500000 --agents 6'" in out, out
    out = machine(["--check", *six], ram_gib=96, image_id=IMG)
    assert "6 x 500000 tokens on two cards, K/V in RAM: locks ~89 GiB, more than this machine can hold" in out, out
    assert re.search(r"^Next: rdna3/serve.sh --model \S+ --ctx 500000 --agents 4$", out, re.M), out
    # the pool given twice, a context past what the engine numbers
    out = machine([*m, "--agents", "3", "--dry-run", "--", "--kv-reserve-tokens", "500000"], image_id=IMG)
    assert "--agents sizes the K/V pool" in out and "docker run" not in out, out
    out = machine([*m, "--agents", "2", "--ctx", "2000000", "--dry-run"], image_id=IMG)
    assert "1,048,576 positions at most" in out and "docker run" not in out, out
    out = machine(["ernie55-q3km-2x262k", *m, "--agents", "3", "--dry-run"], image_id=IMG)
    assert "runs a server of its own" in out and "docker run" not in out, out


def test_check_says_when_other_programs_take_more_than_their_share(machine):
    # the verdicts leave 25 GiB to the other programs: nothing to say up to there
    assert "free right now" not in machine(["--check"], used_gib=25)
    out = machine(["--check"], used_gib=30)
    assert "only 95 GiB of RAM free right now, your other programs use 30: close some before" in out, out


def test_the_context_goes_to_ram_past_what_the_cards_keep(machine, tmp_path):
    # up to 262,144 tokens in all stay in VRAM, whatever the number of requests; more goes to host RAM, on any cards
    model = tmp_path / "Qwen4-35B-A3B-NVFP4"
    model.mkdir()
    cfg = '{"model_type": "%s", "text_config": {"max_position_embeddings": %d}, "quantization_config": {"quant_algo": "NVFP4"}}'
    (model / "config.json").write_text(cfg % ("qwen4_moe", 1048576))
    m = ["--model", str(model)]
    out = machine([*m, "--gpus", "1", "--agents", "2", "--ctx", "65536", "--dry-run"], image_id=IMG)
    assert "KV_HOST=1" not in out and "-e FREETOKEN_HOST_KV=1" in out and "--kv-reserve-tokens 131784 " in out, out
    assert "--max-running-requests 4 " in out and "-e FREETOKEN_SPEC_BS_MAX=4" in out, out  # drafts for all of them
    out = machine([*m, "--ctx", "500000", "--dry-run"], image_id=IMG)  # one context the requests share
    assert "-e FREETOKEN_QSA_KV_HOST=1" in out and "--kv-reserve-tokens 500000 " in out, out
    # a machine kept for the server: the container may take more than the usual limit
    out = machine([*m, "--agents", "8", "--ctx", "500000", "--max-ram", "119", "--dry-run"], image_id=IMG)
    assert "--memory 119g" in out, out
    one = [*m, "--gpus", "1", "--ctx", "1000000", "--agents", "1"]
    out = machine([*one, "--dry-run"], image_id=IMG)
    assert "-e FREETOKEN_QSA_KV_HOST=1" in out and "-e FREETOKEN_HOST_KV=0" in out and "FREETOKEN_HOST_KV_TOKENS" not in out, out
    # one card holds both K/V heads: 19.8 GiB, 0.8 of states and 22,534 bytes a token
    assert "1 x 1000000 tokens on one card, K/V in RAM, ~42 GiB of RAM locked" in out and "FREETOKEN_ROPE_MAX_POSITION" not in out, out
    out = machine(["--check", *one], ram_gib=64, image_id=IMG)
    assert "1 x 1000000 tokens on one card, K/V in RAM: locks ~42 GiB, more than this machine can hold" in out, out
    # past the positions a checkpoint declares its rope table is extended, and said
    (model / "config.json").write_text(cfg % ("qwen4_exp", 262144))
    out = machine([*m, "--agents", "2", "--ctx", "500000", "--dry-run"], image_id=IMG)
    assert "past the 262144 positions this checkpoint declares" in out and "-e FREETOKEN_ROPE_MAX_POSITION=1048576" in out, out
    assert "FREETOKEN_ROPE_MAX_POSITION" not in machine([*m, "--agents", "2", "--dry-run"], image_id=IMG)


def test_images_on_the_same_base_share_their_compiled_kernels(machine):
    def volume(**stub):
        out = machine(["xtx-xt", "--model", "MODEL", "--dry-run"], image_id=IMG, **stub)
        return re.search(r"freetoken-rdna3-kcache-(\S+?):/root/.cache/freetoken-rdna3", out)[1]

    assert volume(kernels="rocm10.2-fe66c7b7b2d7") == "rocm10.2-fe66c7b7b2d7"
    assert volume() == IMG.removeprefix("sha256:")[:12]  # an image without the label
    # the label names the base image: kernels compiled by one ROCm are not handed to another
    dockerfile = (ROOT / "Dockerfile.rdna3").read_text()
    base = re.search(r"^FROM \S+@sha256:([0-9a-f]{12})", dockerfile, re.M)[1]
    assert re.search(r'^LABEL freetoken.kernel-cache="(\S+)"$', dockerfile, re.M)[1].endswith("-" + base)
