"""drop_gguf_pages: the pages read through a GGUF mapping leave the process, and the data reads back the same."""

import numpy as np

from freetoken.models.gguf import reader as gguf_reader


class _Reader:
    def __init__(self, path):
        self.data = np.memmap(path, mode="r")


def _resident_kb(path: str) -> int:
    total, inside = 0, False
    with open("/proc/self/smaps") as f:
        for line in f:
            if line[0].isdigit() or line[0] in "abcdef":
                inside = line.rstrip().endswith(path)
            elif inside and line.startswith("Rss:"):
                total += int(line.split()[1])
    return total


def test_drop_gguf_pages(tmp_path, monkeypatch):
    path = str(tmp_path / "blob.gguf")
    payload = np.arange(8 << 20, dtype=np.uint8)
    payload.tofile(path)
    reader = _Reader(path)
    monkeypatch.setattr(gguf_reader, "_READERS", [reader])
    assert int(reader.data.sum()) == int(payload.sum())
    assert _resident_kb(path) >= 8 << 10
    assert gguf_reader.drop_gguf_pages() == 1
    assert _resident_kb(path) < 1 << 10
    assert np.array_equal(reader.data[:4096], payload[:4096])
