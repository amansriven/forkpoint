"""Kill the server over and over and check that nothing a client was told is lost.

    uv run python tests/crash_harness.py --kills 1000 --shards 4 --device mps --dtype bfloat16

Each shard runs the real server as a subprocess on one data directory, with a
client thread per session: creating, streaming, appending, forking (also from
sessions that are still generating) and deleting over HTTP. The server is
SIGKILLed at a random moment, or at a chosen one: half way through a log
write, during a sync, just after tokens went out, half way through a block
file, while starting up, while cutting a torn log. Then it is restarted on the
same directory and every session picks up where its log ends.

A SIGKILL alone can't show that syncs matter, because what a killed process
wrote stays in the page cache. So after half of the kills the harness plays a
power cut: it cuts, zeroes or scrambles the log past the last completed sync.
It also damages saved cache blocks, which are never synced.

The sessions follow scripts, and an engine that was never killed runs the same
scripts first. After every kill:

- the log, read directly, and then the restarted server, hold every token any
  client received, in order, and each session is a prefix of its reference: no
  half-applied append, no token that differs;
- the bytes of the log up to its last completed sync are what they were;
- reading the log twice gives the same sessions, and a session whose deletion
  was acknowledged stays gone;
- every token streamed afterwards has the reference's logits, bit for bit
  (by digest), so a damaged cache block that was used would show.
"""

from __future__ import annotations

import argparse
import collections
import http.client
import json
import os
import random
import signal
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from forkpoint.scheduler import Engine, SamplingParams
from forkpoint.server import recover
from forkpoint.tokenlog import read_log

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
POINTS = ["random"] * 6 + ["startup"] * 2 + ["sync"] * 4 + ["log-write"] * 3 + ["sent"] * 3 + \
    ["block-write"] * 3 + ["recovery"]


class Lost(AssertionError):
    """The server broke a promise."""


def check(ok: bool, message: str) -> None:
    if not ok:
        raise Lost(message)


@dataclass
class Script:
    """What one session does, and what it must look like at every point."""
    settings: dict
    prompt: list[int]                  # a branch has its parent's first `at` tokens here
    ops: list                          # ("generate", n) or ("append", ids)
    parent: int | None = None
    ref: list[int] = field(default_factory=list)
    digests: dict[int, str] = field(default_factory=dict)  # position -> digest
    ends: list[int] = field(default_factory=list)          # length after each op


def make_scripts(model, seed: int, roots: int = 10, branches: int = 6) -> list[Script]:
    """Random scripts, and their results in an engine that is never killed."""
    rng = random.Random(seed)

    def tokens(n):
        return [rng.randrange(150_000) for _ in range(n)]

    def settings():
        return {"seed": rng.randrange(1000), "temperature": rng.choice([0.0, 0.8]),
                "top_k": rng.choice([0, 50]), "top_p": rng.choice([1.0, 0.9])}

    def ops():
        return [("generate", rng.randint(8, 40)), ("append", tokens(rng.randint(1, 30))),
                ("generate", rng.randint(8, 40))]

    def play(scripts):
        e = Engine(model, num_blocks=1200, record_digests=True)
        for s in scripts:
            s.ref = list(s.prompt)
        for step in range(3):
            reqs = []
            for i, s in enumerate(scripts):
                kind, arg = s.ops[step]
                if kind == "append":
                    s.ref += arg
                else:
                    reqs.append((s, e.add(s.ref, SamplingParams(max_new_tokens=arg, **s.settings),
                                          cache_key=i)))
            e.run()
            for s, r in reqs:
                s.digests.update(enumerate(r.digests, len(s.ref)))
                s.ref += r.output
            for s in scripts:
                s.ends.append(len(s.ref))

    first = [Script(settings(), tokens(rng.randint(3, 120)), ops()) for _ in range(roots)]
    play(first)
    second = []
    for _ in range(branches):
        p = rng.randrange(roots)
        at = rng.randint(1, len(first[p].ref))
        second.append(Script(settings(), first[p].ref[:at], ops(), parent=p))
    play(second)
    return first + second


@dataclass
class Client:
    """One session as its client knows it."""
    script: Script
    sid: str | None = None
    have: int = 0         # tokens the server has said are in the log
    deleting: bool = False
    deleted: bool = False

    @property
    def done(self) -> bool:
        return self.sid is not None and self.have == len(self.script.ref)


class Shard:
    def __init__(self, path: Path, scripts: list[Script], seed: int, port: int, server_args: list[str],
                 bug: str | None = None) -> None:
        self.path, self.scripts, self.rng = Path(path), scripts, random.Random(seed)
        self.port, self.server_args, self.bug = port, server_args, bug
        self.path.mkdir(parents=True, exist_ok=True)
        self.data, self.durable = self.path / "data", self.path / "durable"
        self.durable.write_bytes(bytes(8))
        self.count = collections.Counter()
        self.startup: list[float] = []
        self.known: dict[str, Client] = {}      # every session a client knows of
        self.unanswered = 0                     # creates and forks sent and not answered
        self.synced = b""                       # the log up to its last completed sync
        self.errors: list[BaseException] = []
        self.lock = threading.Lock()
        self.new_round()

    def new_round(self) -> None:
        self.clients = [Client(s) for s in self.scripts]

    # The clients.

    def request(self, method: str, path: str, body: dict | None = None, ok=(200,)):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read()
        finally:
            conn.close()
        check(r.status in ok, f"{method} {path}: {r.status} {data[:300]!r}")
        return r.status, json.loads(data)

    def start_session(self, c: Client) -> bool:
        s = c.script
        if s.parent is None:
            path, body = "/sessions", {"prompt_ids": s.prompt, **s.settings}
        else:
            parent = self.clients[s.parent]
            if parent.sid is None or parent.have < len(s.prompt):
                return False  # not there yet
            path, body = f"/sessions/{parent.sid}/fork", {"at": len(s.prompt), **s.settings}
        with self.lock:
            self.unanswered += 1
        _, r = self.request("POST", path, body)
        with self.lock:
            self.unanswered -= 1
            c.sid, c.have = r["id"], len(s.prompt)
            self.known[c.sid] = c
        self.count["sessions"] += 1
        return True

    def generate(self, c: Client, n: int) -> None:
        s = c.script
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request("POST", f"/sessions/{c.sid}/generate",
                         json.dumps({"max_new_tokens": n, "stop_ids": []}),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            check(r.status == 200, f"generate: {r.status}")
            event = None
            while True:
                line = r.readline()
                if not line.endswith(b"\n"):
                    raise ConnectionError("cut off")
                line = line.rstrip()
                if line.startswith(b"event: "):
                    event = line[7:]
                elif line.startswith(b"data: "):
                    data = json.loads(line[6:])
                    if event == b"done":
                        return
                    check(event is None, f"error event: {data}")
                    check(c.have < len(s.ref) and data["token"] == s.ref[c.have],
                          f"{c.sid}: token {c.have} differs from the reference")
                    check(data["digest"] == s.digests[c.have],
                          f"{c.sid}: the logits for token {c.have} differ from the reference")
                    c.have += 1
                    self.count["tokens"] += 1
        finally:
            conn.close()

    def drive(self, c: Client, stop: threading.Event) -> None:
        """Carry a session on until its script ends or the server dies."""
        try:
            while not stop.is_set() and not c.deleted:
                if c.sid is None:
                    if not self.start_session(c):
                        time.sleep(0.02)
                elif c.done:
                    waiting = any(b.sid is None and b.script.parent is not None
                                  and self.clients[b.script.parent] is c for b in self.clients)
                    if c.script.settings["seed"] % 2 or waiting:
                        return
                    c.deleting = True
                    self.request("DELETE", f"/sessions/{c.sid}")
                    c.deleted = True
                    self.count["deletes"] += 1
                else:
                    step = next(i for i, end in enumerate(c.script.ends) if c.have < end)
                    kind, arg = c.script.ops[step]
                    if kind == "append":
                        self.request("POST", f"/sessions/{c.sid}/append", {"ids": arg})
                        c.have += len(arg)
                    else:
                        self.generate(c, c.script.ends[step] - c.have)
        except (OSError, http.client.HTTPException):
            pass  # the server died
        except BaseException as exc:
            self.errors.append(exc)

    # The checks.

    def verify(self, sid: str, c: Client, tokens: list[int] | None, where: str) -> None:
        if tokens is None:
            check(c.deleting, f"{where}: session {sid} is gone; a client had {c.have} tokens of it")
            return
        check(not c.deleted, f"{where}: session {sid} is back after its deletion was acknowledged")
        check(len(tokens) >= c.have, f"{where}: session {sid} has {len(tokens)} tokens; "
              f"a client received {c.have}")
        ref, ends = c.script.ref, [len(c.script.prompt), *c.script.ends]
        check(tokens == ref[: len(tokens)], f"{where}: session {sid} differs from its reference")
        for i, (kind, _) in enumerate(c.script.ops):
            check(kind != "append" or not ends[i] < len(tokens) < ends[i + 1],
                  f"{where}: session {sid} has part of an append")

    def check_log(self) -> dict[str, list[int]]:
        path = self.data / "tokens.log"
        if not path.exists():
            check(not self.known and not self.synced, "the token log is gone")
            return {}
        # Also covers sessions whose creation was never answered: once synced
        # they stay. One that wasn't synced may be there now and gone after a
        # power cut, if no server lived long enough in between to sync it.
        data, size = path.read_bytes(), path.stat().st_size
        check(data.startswith(self.synced), "bytes of the log that were synced have changed")
        self.synced = data[: struct.unpack("<Q", self.durable.read_bytes())[0]]
        got = {i: s.tokens for i, s in recover(read_log(path)[2]).items()}
        check(got == {i: s.tokens for i, s in recover(read_log(path)[2]).items()} and
              path.stat().st_size == size, "reading the log twice gave different sessions")
        for sid, c in self.known.items():
            self.verify(sid, c, got.get(sid), "log")
        extra = set(got) - set(self.known)
        check(len(extra) <= self.unanswered, f"{len(extra)} sessions no client knows of, "
              f"but only {self.unanswered} requests for one went unanswered")
        return got

    def check_server(self, logged: dict[str, list[int]]) -> None:
        """What the server says is what the log says. Then each client goes on from there."""
        _, stats = self.request("GET", "/stats")
        check(stats["sessions"] == len(logged), "the server has other sessions than the log")
        for c in self.clients:
            if c.sid is None:
                continue
            status, r = self.request("GET", f"/sessions/{c.sid}", ok=(200, 404))
            tokens = r["tokens"] if status == 200 else None
            check(tokens == logged.get(c.sid), f"session {c.sid}: the server differs from its log")
            c.deleted = tokens is None
            c.have = len(tokens) if tokens is not None else c.have
            c.deleting = c.deleted

    # The crashes.

    def power_cut(self) -> None:
        """Whatever wasn't synced can be lost, zeroed or scrambled."""
        path, rng = self.data / "tokens.log", self.rng
        if not path.exists():
            return
        synced, size = struct.unpack("<Q", self.durable.read_bytes())[0], path.stat().st_size
        check(size >= synced, f"the log shrank to {size} bytes; {synced} were synced")
        if not synced:
            return  # killed before the first log was ready
        data = path.read_bytes()
        keep = rng.randint(synced, size)
        tail = rng.choice([b"", bytes(size - keep), rng.randbytes(size - keep),
                           rng.randbytes(rng.randint(1, 300))])
        path.write_bytes(data[:keep] + tail)
        self.count["power cuts"] += 1
        self.count["power cuts that lost unsynced bytes"] += keep < size

    def damage_blocks(self) -> None:
        rng, files = self.rng, sorted((self.data / "blocks").glob("*.kv"))
        for f in rng.sample(files, min(len(files), 3)):
            with open(f, "r+b") as fh:
                size = f.stat().st_size
                if rng.random() < 0.25:
                    fh.truncate(rng.randrange(size))
                else:
                    fh.seek(rng.randrange(size // 2))
                    fh.write(rng.choice([bytes, rng.randbytes])(rng.choice([4096, 65536])))
            self.count["blocks damaged"] += 1

    def life(self, logged: dict[str, list[int]]) -> None:
        """Start the server, let the clients at it, kill it."""
        rng = self.rng
        point = rng.choice(POINTS)
        plan = {"durable": str(self.durable), "at": point, "nth": rng.randint(1, 12),
                "frac": rng.random(), "bug": self.bug}
        with open(self.path / "server.log", "ab") as out:
            began = time.monotonic()
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("crash_server.py")), "--data-dir",
                 str(self.data), "--port", str(self.port), "--digests",
                 "--num-blocks", str(rng.choice([100, 600])),  # the smaller one evicts and preempts
                 *self.server_args],
                env={**os.environ, "FORKPOINT_CRASH": json.dumps(plan), "HF_HUB_OFFLINE": "1"},
                stdout=out, stderr=out)
        stop, threads = threading.Event(), []
        try:
            usual = sorted(self.startup)[len(self.startup) // 2] if self.startup else 3.0
            limit = began + rng.uniform(0, usual) if point == "startup" else began + 120
            while proc.poll() is None and time.monotonic() < limit:
                try:
                    self.request("GET", "/stats")
                    break
                except (OSError, http.client.HTTPException):
                    time.sleep(0.02)
            else:
                if proc.poll() is None:
                    check(point == "startup", "the server didn't start within 120 s")
                self.count["killed before ready"] += 1
                return
            self.startup.append(time.monotonic() - began)
            try:
                self.check_server(logged)
            except (OSError, http.client.HTTPException):
                return  # killed already; the log is checked again before the next start
            threads = [threading.Thread(target=self.drive, args=(c, stop)) for c in self.clients]
            for t in threads:
                t.start()
            limit = time.monotonic() + (rng.uniform(0, 2.5) if point == "random" else 4)
            while proc.poll() is None and time.monotonic() < limit and not self.errors:
                time.sleep(0.005)
                if all(c.deleted or c.done for c in self.clients):
                    time.sleep(0.05)
                    break
            if proc.poll() is None and self.stats_wanted():
                self.add_stats()
        finally:
            if proc.poll() is None:
                proc.kill()
                self.count["killed from outside"] += 1
            else:
                self.count[f"killed at: {point}"] += 1
            code = proc.wait()
            stop.set()
            for t in threads:  # they read whatever was sent before the end
                t.join()
            check(code == -signal.SIGKILL, f"the server exited by itself ({code}); see {self.path}/server.log")

    def stats_wanted(self) -> bool:
        return self.rng.random() < 0.5

    def add_stats(self) -> None:
        try:
            _, s = self.request("GET", "/stats")
        except (OSError, http.client.HTTPException):
            return
        self.count["seen: tokens restored from blocks"] += s["tokens_restored"]
        self.count["seen: damaged blocks rejected"] += s["block_store"]["rejected"]
        self.count["seen: blocks written"] += s["block_store"]["written"]

    def run(self, kills: int, progress=None) -> None:
        logged: dict[str, list[int]] = {}
        for i in range(kills):
            self.life(logged)
            self.count["kills"] += 1
            if self.errors:
                raise self.errors[0]
            if self.rng.random() < 0.5:
                self.power_cut()
            if self.rng.random() < 0.4:
                self.damage_blocks()
            logged = self.check_log()
            if all(c.deleted or c.done for c in self.clients):
                self.count["rounds finished"] += 1
                self.new_round()
                if self.rng.random() < 0.7:  # so that later rounds compute and write blocks too
                    for f in (self.data / "blocks").glob("*"):
                        f.unlink()
            if progress:
                progress(i + 1)


def run_shards(path: Path, model, kills: int, shards: int = 1, seed: int = 0, bug: str | None = None,
               server_args: list[str] = (), port: int = 21000, verbose: bool = False):
    """Returns the counts and the server's start times. Raises Lost if a check fails."""
    scripts = [make_scripts(model, seed + i) for i in range(shards)]
    runs = [Shard(Path(path) / f"shard{i}", scripts[i], seed + i, port + i, list(server_args), bug)
            for i in range(shards)]
    failures: list[BaseException] = []

    def go(i: int) -> None:
        def progress(n):
            if failures:
                raise RuntimeError("another shard failed")
            if verbose and n % 10 == 0:
                print(f"shard {i}: {n} kills", flush=True)

        try:
            runs[i].run(kills // shards + (i < kills % shards), progress)
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(shards)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total = sum((r.count for r in runs), collections.Counter())
    if failures:
        failures[0].add_note(f"after {total['kills']} kills, seed {seed}, files in {path}")
        raise failures[0]
    return total, sorted(t for r in runs for t in r.startup)


def main() -> None:
    import torch
    from huggingface_hub import snapshot_download

    from forkpoint.model import Qwen3

    ap = argparse.ArgumentParser()
    ap.add_argument("--kills", type=int, default=20)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--port", type=int, default=21000)
    ap.add_argument("--bug", choices=["send-before-sync", "skip-checksum"])
    args = ap.parse_args()
    model = Qwen3.from_pretrained(snapshot_download(MODEL, revision=REVISION),
                                  dtype=getattr(torch, args.dtype), device=args.device)
    began = time.monotonic()
    total, startup = run_shards(args.dir, model, args.kills, args.shards, args.seed, args.bug,
                                ["--device", args.device, "--dtype", args.dtype], args.port, verbose=True)
    for k, v in sorted(total.items()):
        print(f"{k:45s} {v}")
    print(f"start to ready: median {startup[len(startup) // 2]:.2f} s, max {startup[-1]:.2f} s")
    print(f"{(time.monotonic() - began) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
