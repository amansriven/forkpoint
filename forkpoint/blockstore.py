"""Cache blocks on disk, so a restart loads a session's cache instead of recomputing it.

Each full block is one file, named by a hash chain: the hash of the previous
block's name and this block's tokens, starting from everything else the bytes
depend on (model, revision, dtype, device, kernel sizes, library versions).
Equal names mean equal bytes, so forks that share a prefix share its files,
and blocks from another setup are never picked up.

Saved blocks are a convenience, never the truth. The files aren't synced: a
crash can leave one missing, short or damaged. Each carries a checksum over
its name and contents that is checked on every load; a file that fails is
deleted and its block is recomputed from the token log.

Writing happens on a thread of its own. The engine hands over a copy of the
block's bytes and goes on. If the writer is behind, `has_room` says so, and the
engine keeps the block for a later step instead of waiting.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import queue
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

MAGIC = b"FPBLK001"
_HEAD = struct.Struct("<8s32s32sQ")  # magic, name, checksum, payload length


def machine() -> dict:
    """What besides the model decides a kernel's exact bits."""
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, check=True).stdout.strip()
    return {"torch": torch.__version__, "os": platform.platform(), "cpu": cpu,
            "threads": torch.get_num_threads()}


def root_name(identity: dict) -> bytes:
    """The start of every hash chain for this setup."""
    return hashlib.blake2b(json.dumps(identity, sort_keys=True).encode(), digest_size=32).digest()


def next_name(prev: bytes, tokens: list[int]) -> bytes:
    return hashlib.blake2b(prev + struct.pack(f"<{len(tokens)}I", *tokens), digest_size=32).digest()


def _checksum(name: bytes, data) -> bytes:
    h = hashlib.sha256(name)
    h.update(data)
    return h.digest()


class BlockStore:
    def __init__(self, path: Path, identity: dict, max_bytes: int = 32 << 30,
                 queue_bytes: int = 256 << 20, write_rate: float = 400e6) -> None:
        self.path = Path(path)
        self.root = root_name(identity)
        self.max_bytes, self.queue_bytes, self.write_rate = max_bytes, queue_bytes, write_rate
        self.path.mkdir(parents=True, exist_ok=True)
        # name -> file size, oldest first; 0 while still queued.
        self._files: OrderedDict[bytes, int] = OrderedDict()
        self._lock = threading.Lock()  # guards _files, _bytes and _queued
        self._bytes = self._queued = 0
        self.written = self.loaded = self.rejected = self.write_errors = 0
        found = []
        for f in self.path.iterdir():
            if f.suffix == ".tmp":  # a write a crash cut short
                f.unlink()
            elif f.suffix == ".kv":
                st = f.stat()
                found.append((st.st_mtime_ns, bytes.fromhex(f.stem), st.st_size))
        for _, name, size in sorted(found):
            self._files[name] = size
            self._bytes += size
        self._jobs: queue.Queue = queue.Queue()
        self._readers = ThreadPoolExecutor(4, thread_name_prefix="forkpoint-read")
        self._writer = threading.Thread(target=self._write_loop, name="forkpoint-blocks", daemon=True)
        self._writer.start()

    def _file(self, name: bytes) -> Path:
        return self.path / f"{name.hex()}.kv"

    def __contains__(self, name: bytes) -> bool:
        return name in self._files

    def has_room(self) -> bool:
        return self._queued < self.queue_bytes

    def save(self, name: bytes, data) -> None:
        """Queue a block's bytes for writing."""
        with self._lock:
            if name in self._files:
                return
            self._files[name] = 0
            self._queued += len(data)
        self._jobs.put((name, data))

    def load(self, names: list[bytes]) -> list[bytearray | None]:
        """Each block's bytes, or None if it is missing or fails its checksum."""
        return list(self._readers.map(self._load, names))

    def _load(self, name: bytes) -> bytearray | None:
        try:
            with open(self._file(name), "rb") as f:
                raw = bytearray(os.fstat(f.fileno()).st_size)
                f.readinto(raw)
        except OSError:  # still queued, or gone; if gone, forget it so it is saved again
            with self._lock:
                if self._files.get(name):
                    self._bytes -= self._files.pop(name)
            return None
        data = self._check(name, raw)
        with self._lock:
            if data is None:
                self.rejected += 1
                self._bytes -= self._files.pop(name, 0)
            else:
                self.loaded += 1
                if name in self._files:
                    self._files.move_to_end(name)
        if data is None:  # so that it is written again once recomputed
            self._file(name).unlink(missing_ok=True)
        return data

    def _check(self, name: bytes, raw: bytearray) -> bytearray | None:
        """The payload, if the file is whole and is the block it claims to be."""
        if len(raw) < _HEAD.size:
            return None
        magic, found, check, n = _HEAD.unpack_from(raw)
        data = memoryview(raw)[_HEAD.size:]
        if magic != MAGIC or found != name or n != len(data) or _checksum(name, data) != check:
            return None
        return data

    def _write_loop(self) -> None:
        while (job := self._jobs.get()) is not None:
            name, data = job
            began = time.monotonic()
            size = 0
            try:
                size = self._write(name, data)
            except OSError:  # a full disk, say: the block just isn't saved
                self.write_errors += 1
                self._file(name).with_suffix(".tmp").unlink(missing_ok=True)
            with self._lock:
                self._queued -= len(data)
                if size:
                    self._files[name] = size
                    self._bytes += size
                    self.written += 1
                else:
                    self._files.pop(name, None)
            self._evict()
            # Writing flat out makes the token log's syncs wait for the drive.
            time.sleep(max(0.0, len(data) / self.write_rate - (time.monotonic() - began)))

    def _write(self, name: bytes, data) -> int:
        """Written aside and renamed, so a killed server leaves no partial block."""
        path = self._file(name)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(_HEAD.pack(MAGIC, name, _checksum(name, data), len(data)))
            f.write(data)
        os.replace(tmp, path)
        return _HEAD.size + len(data)

    def _evict(self) -> None:
        """Over the size limit, delete the blocks unused for longest."""
        while self._bytes > self.max_bytes:
            with self._lock:
                name = next((n for n, size in self._files.items() if size), None)
                if name is None:
                    return
                self._bytes -= self._files.pop(name)
            self._file(name).unlink(missing_ok=True)

    def stats(self) -> dict:
        return {"files": len(self._files), "bytes": self._bytes, "queued_bytes": self._queued,
                "written": self.written, "loaded": self.loaded, "rejected": self.rejected,
                "write_errors": self.write_errors}

    def close(self) -> None:
        """Write out what is queued, then stop."""
        self._jobs.put(None)
        self._writer.join()
        self._readers.shutdown()
