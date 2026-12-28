"""The real server, plus ways to die at a chosen moment. Run by crash_harness.py.

FORKPOINT_CRASH is JSON:

- `durable`: a file kept (through a shared mapping, which outlives a SIGKILL)
  at how many bytes of the token log have been synced. The harness uses it to
  play a power cut: everything past that point may be lost or scrambled.
- `at`, `nth`, `frac`: kill the process at the nth time it gets to a point,
  with frac (0 to 1) placing the kill inside it.
- `bug`: a planted bug the harness must catch.
"""

import json
import mmap
import os
import signal
import struct
import threading
import time

from forkpoint import blockstore, server, tokenlog

plan = json.loads(os.environ["FORKPOINT_CRASH"])
at, frac = plan.get("at"), plan.get("frac", 0.0)
left = plan.get("nth", 1)


def die():
    os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(60)  # the signal may take a moment


def reached(point: str) -> bool:
    global left
    if point != at:
        return False
    left -= 1
    return left == 0


def die_soon():
    def later():
        time.sleep(frac * 0.005)
        die()

    threading.Thread(target=later, daemon=True).start()


with open(plan["durable"], "r+b") as f:
    durable = mmap.mmap(f.fileno(), 8)

log_init, log_write, log_commit = (
    tokenlog.TokenLog.__init__, tokenlog.TokenLog._write, tokenlog.TokenLog.commit)
block_write, publish, truncate = (
    blockstore.BlockStore._write, server.EngineThread._publish, os.ftruncate)


def patched_init(self, *a, **kw):
    log_init(self, *a, **kw)
    durable[:] = struct.pack("<Q", self._end)
    sync = self._sync

    def patched_sync(fd):
        if reached("sync"):
            die_soon()
        sync(fd)

    self._sync = patched_sync


def patched_log_write(self, frame):
    if reached("log-write"):
        os.pwrite(self._fd, frame[: int(frac * len(frame))], self._end)
        die()
    log_write(self, frame)


def patched_commit(self):
    log_commit(self)
    durable[:] = struct.pack("<Q", self._end)


def patched_block_write(self, name, data):
    if reached("block-write"):
        tmp = self._file(name).with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(bytes(data)[: int(frac * len(data))])
        die()
    return block_write(self, name, data)


def patched_publish(self):
    if plan.get("bug") == "send-before-sync":
        self._flush()
    said = bool(self._outbox)
    publish(self)
    if said and reached("sent"):
        die_soon()


def patched_truncate(fd, size):
    if at == "recovery" and frac < 0.5:
        die()
    truncate(fd, size)
    if at == "recovery":
        die()


tokenlog.TokenLog.__init__ = patched_init
tokenlog.TokenLog._write = patched_log_write
tokenlog.TokenLog.commit = patched_commit
tokenlog.os.ftruncate = patched_truncate
blockstore.BlockStore._write = patched_block_write
server.EngineThread._publish = patched_publish
if plan.get("bug") == "skip-checksum":
    blockstore._checksum = lambda name, data: bytes(32)

if __name__ == "__main__":
    server.main(server.arguments().parse_args())
