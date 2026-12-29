"""The first pages of a side stream are mapped before the copies start (utils.prime_streams). A page used too early kills the
process, so each case runs in one of its own."""
import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PROGRAM = """
import threading, time, torch
from freetoken.utils import prime_streams, release_cached_vram, side_stream
d = torch.device("cuda"); torch.zeros(8, device=d)
host = torch.empty(256 << 20, dtype=torch.uint8).pin_memory(); vram = torch.empty(256 << 20, dtype=torch.uint8, device=d)
def copies(stop):
    s = torch.cuda.Stream()
    while not stop.is_set():
        with torch.cuda.stream(s):
            for _ in range(4): vram.copy_(host, non_blocking=True)
        s.synchronize()
streams = [side_stream() for _ in range(32)]
prime_streams()
for turn in range(3):
    stop = threading.Event(); t = threading.Thread(target=copies, args=(stop,)); t.start(); time.sleep(.3)
    kept = []
    for s in streams:
        with torch.cuda.stream(s):
            x = torch.empty(14848, dtype=torch.uint8, device=d); x.fill_(7); kept.append(x)
    for s in streams: s.synchronize()
    stop.set(); t.join()  # the comparisons below take memory on a stream nobody primed
    assert all(bool((x == 7).all()) for x in kept)
    kept.clear(); del x
    release_cached_vram()  # gives the pages back: they are mapped again before the next turn
print("ok")
"""


# the prompts' stream: its scratch mapped at the start, then taken piece by piece on an idle queue
SCRATCH = PROGRAM.split("streams = [")[0] + """
from freetoken.utils import map_ahead
main = side_stream(); map_ahead(main, 1 << 30)
stop = threading.Event(); t = threading.Thread(target=copies, args=(stop,)); t.start(); time.sleep(.3)
kept = []
for size in [1 << 20] * 60 + [24 << 20] * 40:
    with torch.cuda.stream(main):
        x = torch.empty(size, dtype=torch.uint8, device=d); x.fill_(7); kept.append(x)
    main.synchronize()
stop.set(); t.join()
assert all(bool((x == 7).all()) for x in kept)
print("ok")
"""


# a server's start: nothing is mapped ahead, so its segments are plain ones
START = SCRATCH.replace("import map_ahead\nmain = side_stream(); map_ahead(main, 1 << 30)", """import plain_segments
assert plain_segments(True)
main = torch.cuda.Stream()""").replace('print("ok")', """
del kept, x; torch.cuda.synchronize(); torch.cuda.empty_cache()
assert plain_segments(False)
block = torch.zeros(64 << 20, device=d)
assert any(s["is_expandable"] for s in torch.cuda.memory_snapshot()) and not bool(block.any())
print("ok")""")


@pytest.mark.parametrize("program", [PROGRAM, SCRATCH, START], ids=["side streams", "prompt scratch", "start"])
def test_first_writes_beside_copies(program):
    env = {**os.environ, "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    for _ in range(3):
        r = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "ok" in r.stdout, (r.stdout + r.stderr)[-1500:]
