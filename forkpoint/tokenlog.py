"""The token log: one append-only file that is the truth about every session.

The engine thread adds records (a session created, forked, appended to or
deleted, and each step's new tokens) and commits them together: one write and
one sync per step, however many sessions got a token. Nothing is sent to a
client until the commit that holds it has returned.

File layout: a header, then frames, one per commit.

    header   magic, length, blake2b of the JSON, JSON (salt, and what the log belongs to)
    frame    magic, payload length, checksum, payload
    payload  records: type, length of the JSON, number of token ids, JSON, ids

A frame is applied whole or not at all, so a crash can't half-apply a step.
The checksum is keyed with the file's random salt and covers the frame's
offset and length, so text inside a prompt can't pass for a frame.

Only the last frame can be torn by a crash, because the next one isn't written
until the sync before it has returned. So on opening:

- a bad frame with nothing valid after it is a torn tail: nobody was told
  about it, and it is cut off;
- a bad frame with a valid one after it means the disk damaged tokens that
  clients have seen. Cutting there would lose them silently, so opening fails.

Reading changes nothing, and cutting the tail is one truncate, so a crash
during recovery leaves a file that recovers to the same state.

If a write or a sync ever fails, the log refuses all further commits: after a
failed sync the operating system may have dropped the data, and trying again
can report success for bytes that never reached the disk.
"""

from __future__ import annotations

import array
import fcntl
import hashlib
import json
import os
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

HEADER_MAGIC = b"FPTLOG01"
FRAME_MAGIC = b"\xf5FP\xfa"
_FRAME = struct.Struct("<4sI16s")   # magic, payload length, checksum
_RECORD = struct.Struct("<cII")     # type, JSON bytes, token ids

CREATE, FORK, APPEND, DELETE, TOKENS = b"C", b"F", b"A", b"D", b"T"


class LogCorrupt(RuntimeError):
    """The log is damaged somewhere a crash can't explain."""


class LogFailed(RuntimeError):
    """A write or sync failed; nothing more can be acknowledged until a restart."""


class Record(NamedTuple):
    type: bytes
    meta: dict
    ids: list[int]


def full_sync(fd: int) -> None:
    """Return once the data is on stable storage.

    On macOS os.fsync only hands the data to the drive, which may keep it in a
    volatile cache; F_FULLFSYNC also makes the drive write that cache out.
    Elsewhere fsync already does both."""
    if sys.platform == "darwin":
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    else:
        os.fsync(fd)


SYNCS: dict[str, Callable[[int], None]] = {"full": full_sync, "fsync": os.fsync}


def sync_dir(path: Path, sync: Callable[[int], None] = full_sync) -> None:
    """Make a file's creation or rename in this directory durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        sync(fd)
    finally:
        os.close(fd)


def _pack_ids(ids: list[int]) -> bytes:
    a = array.array("I", ids)
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


def _unpack_ids(data: bytes) -> list[int]:
    a = array.array("I")
    a.frombytes(data)
    if sys.byteorder == "big":
        a.byteswap()
    return a.tolist()


def _checksum(salt: bytes, offset: int, payload: bytes) -> bytes:
    h = hashlib.blake2b(struct.pack("<QI", offset, len(payload)), digest_size=16, key=salt)
    h.update(payload)
    return h.digest()


def _header(belongs_to: dict) -> bytes:
    body = json.dumps({"salt": os.urandom(16).hex(), "belongs_to": belongs_to}).encode()
    return HEADER_MAGIC + struct.pack("<I", len(body)) + \
        hashlib.blake2b(body, digest_size=16).digest() + body


def _read_header(data: bytes) -> tuple[bytes, dict, int]:
    """(salt, belongs_to, offset of the first frame)."""
    if data[:8] != HEADER_MAGIC or len(data) < 28:
        raise LogCorrupt("not a forkpoint token log")
    end = 28 + struct.unpack_from("<I", data, 8)[0]
    body = data[28:end]
    if hashlib.blake2b(body, digest_size=16).digest() != data[12:28]:
        raise LogCorrupt("the token log's header is damaged")
    head = json.loads(body)
    return bytes.fromhex(head["salt"]), head["belongs_to"], end


def _frame_at(data: bytes, pos: int, salt: bytes) -> bytes | None:
    """The payload of the frame at pos, or None if there is no whole, valid one."""
    if pos + _FRAME.size > len(data):
        return None
    magic, n, check = _FRAME.unpack_from(data, pos)
    start = pos + _FRAME.size
    if magic != FRAME_MAGIC or start + n > len(data):
        return None
    payload = data[start: start + n]
    return payload if _checksum(salt, pos, payload) == check else None


def _records(payload: bytes):
    pos = 0
    while pos < len(payload):
        kind, nj, ni = _RECORD.unpack_from(payload, pos)
        pos += _RECORD.size
        meta = json.loads(payload[pos: pos + nj])
        pos += nj
        yield Record(kind, meta, _unpack_ids(payload[pos: pos + 4 * ni]))
        pos += 4 * ni


def read_log(path: Path) -> tuple[bytes, dict, list[Record], int]:
    """(salt, belongs_to, every committed record, where the valid log ends).
    Changes nothing. Raises LogCorrupt if damage lies before a valid frame."""
    data = Path(path).read_bytes()
    salt, belongs_to, pos = _read_header(data)
    records: list[Record] = []
    while (payload := _frame_at(data, pos, salt)) is not None:
        records.extend(_records(payload))
        pos += _FRAME.size + len(payload)
    later = data.find(FRAME_MAGIC, pos + 1)
    while later >= 0:
        if _frame_at(data, later, salt) is not None:
            raise LogCorrupt(
                f"{path}: the frame at byte {pos} is damaged, but a valid one follows at {later}. "
                "A crash can't cause that, and cutting the log there would lose acknowledged "
                "tokens. Restore the file from a backup.")
        later = data.find(FRAME_MAGIC, later + 1)
    return salt, belongs_to, records, pos


class TokenLog:
    """The open log. One thread adds and commits."""

    def __init__(self, path: Path, belongs_to: dict, sync: str = "full", lock=None) -> None:
        """lock: an open, locked file to close with the log."""
        self.path = Path(path)
        self._sync = SYNCS[sync]
        if not self.path.exists():
            # Written aside and renamed, so the log is never seen without its header.
            tmp = self.path.with_suffix(".new")
            with open(tmp, "wb") as f:
                f.write(_header(belongs_to))
                f.flush()
                self._sync(f.fileno())
            os.replace(tmp, self.path)
            sync_dir(self.path.parent, self._sync)
        self._salt, found, self.recovered, self._end = read_log(self.path)
        if found != belongs_to:
            raise ValueError(f"{self.path} belongs to {found}, not {belongs_to}. Its sessions "
                             "wouldn't continue exactly; use another --data-dir or the same settings.")
        self._fd = os.open(self.path, os.O_RDWR)
        self.torn_bytes = os.fstat(self._fd).st_size - self._end
        if self.torn_bytes:
            os.ftruncate(self._fd, self._end)
        # Also when nothing was torn: a frame written just before a crash may be
        # readable but not yet on the disk, and clients are about to see it.
        self._sync(self._fd)
        self._pending = bytearray()
        self._lock = lock
        self.failed: Exception | None = None
        self.commits = 0

    def add(self, kind: bytes, meta: dict, ids: list[int] = ()) -> None:
        """Queue a record for the next commit."""
        body = json.dumps(meta, separators=(",", ":")).encode()
        self._pending += _RECORD.pack(kind, len(body), len(ids)) + body + _pack_ids(ids)

    def commit(self) -> None:
        """Write and sync everything added since the last commit, as one frame."""
        if self.failed is not None:
            raise LogFailed(f"the token log failed earlier: {self.failed}")
        if not self._pending:
            return
        payload = bytes(self._pending)
        frame = _FRAME.pack(FRAME_MAGIC, len(payload),
                            _checksum(self._salt, self._end, payload)) + payload
        try:
            self._write(frame)
            self._sync(self._fd)
        except Exception as exc:
            self.failed = exc
            raise LogFailed(f"writing the token log failed: {exc}") from exc
        self._end += len(frame)
        self._pending.clear()
        self.commits += 1

    def _write(self, frame: bytes) -> None:
        view, pos = memoryview(frame), self._end
        while view:
            n = os.pwrite(self._fd, view, pos)
            view, pos = view[n:], pos + n

    def close(self) -> None:
        os.close(self._fd)
        if self._lock is not None:
            self._lock.close()
