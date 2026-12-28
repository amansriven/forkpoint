"""Week 4: a session survives anything that happens to the server.

The exit test kills a real server over and over (tests/crash_harness.py): 20
kills by default. FORKPOINT_KILLS=1000 runs the plan's 1,000, split over
FORKPOINT_SHARDS servers (default 4 from 200 kills up); on a Mac's GPU
(FORKPOINT_TEST_DEVICE=mps FORKPOINT_TEST_DTYPE=bfloat16) that takes minutes.
The same harness must fail on a server that sends tokens before the sync, and
on one that doesn't check its saved blocks.
"""

import errno
import json
import os
import threading
import time
from pathlib import Path

import crash_harness
import pytest
import torch
from fastapi.testclient import TestClient

from forkpoint.model import Qwen3
from forkpoint.scheduler import Engine
from forkpoint.server import make_app, open_data_dir

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
DEVICE = os.environ.get("FORKPOINT_TEST_DEVICE", "cpu")
DTYPE = os.environ.get("FORKPOINT_TEST_DTYPE", "float32")
SETTINGS = {"model": MODEL, "revision": REVISION, "dtype": DTYPE, "device": DEVICE}
SAMPLED = {"temperature": 0.8, "top_p": 0.9, "top_k": 50, "seed": 42}


@pytest.fixture(scope="module")
def parts():
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    path = Path(snapshot_download(MODEL, revision=REVISION))
    model = Qwen3.from_pretrained(path, dtype=getattr(torch, DTYPE), device=DEVICE)
    template = json.loads((path / "tokenizer_config.json").read_text())["chat_template"]
    return model, Tokenizer.from_file(str(path / "tokenizer.json")), template


@pytest.fixture
def serve(parts):
    """serve(data_dir) gives a client of a new server on that directory."""
    model, tok, template = parts

    def start(data_dir=None):
        engine = Engine(model, num_blocks=400, record_digests=True)
        log = open_data_dir(data_dir, engine, SETTINGS) if data_dir is not None else None
        client = TestClient(make_app(engine, tok, {151645, 151643}, template, log=log))
        client.engine, client.log = engine, log
        return client

    return start


def new_session(client, **body):
    r = client.post("/sessions", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def stream(client, sid, n, seen=None):
    """[(token, digest)] of a generate call; seen gets each as it arrives."""
    got = seen if seen is not None else []
    with client.stream("POST", f"/sessions/{sid}/generate",
                       json={"max_new_tokens": n, "stop_ids": []}) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: "):
                data = json.loads(line[6:])
                assert "error" not in data, data
                if "token" in data:
                    got.append((data["token"], data["digest"]))
    return got


def test_sessions_survive_a_restart(serve, tmp_path):
    """Everything about every session is back, and each goes on as if nothing
    had happened, with only its unsaved tokens run again."""
    ids = list(range(1000, 1100))
    with serve(tmp_path) as c:
        a = new_session(c, prompt_ids=ids, **SAMPLED)
        stream(c, a, 9)
        b = c.post(f"/sessions/{a}/fork", json={"at": 105, "seed": 7}).json()["id"]
        c.post(f"/sessions/{b}/append", json={"ids": [5, 6, 7]})
        stream(c, b, 4)
        gone = new_session(c, prompt="Hello")
        c.delete(f"/sessions/{gone}")
        chat = c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5}).json()
        chat = chat["forkpoint"]["sessions"][0]
        before = {s: c.get(f"/sessions/{s}").json() for s in (a, b, chat)}
    with serve(tmp_path) as c:
        for s, was in before.items():
            now = c.get(f"/sessions/{s}").json()
            assert {**now, "num_cached": 0} == {**was, "num_cached": 0}
        assert c.get(f"/sessions/{gone}").status_code == 404
        assert c.get("/stats").json()["sessions"] == 3
        after = {s: stream(c, s, 6) for s in before}
        st = c.get("/stats").json()
        assert st["tokens_restored"] >= 96 + 96
        assert st["tokens_run"] <= sum(len(w["tokens"]) for w in before.values()) - 192 + 3 * 5
    # The same logs in a server that was never stopped, saving nothing.
    with serve() as c:
        for s, was in before.items():
            settings = {**SAMPLED, "seed": 7 if s == b else 42} if s != chat else \
                {"temperature": 1.0, "seed": 0}
            assert stream(c, new_session(c, prompt_ids=was["tokens"], **settings), 6) == after[s]


def test_nothing_is_said_before_the_sync(serve, tmp_path):
    """With a sync stuck, its step's tokens stay in the server, and so does the
    answer to anything else that would tell a client of them."""
    with serve(tmp_path) as c:
        sid = new_session(c, prompt="Hello there", **SAMPLED)
        gate, stuck, sync = threading.Event(), threading.Event(), c.log._sync
        gate.set()
        calls = []

        def slow(fd):
            calls.append(1)
            if len(calls) == 3:
                gate.clear()
                stuck.set()
            assert gate.wait(60)
            sync(fd)

        c.log._sync = slow
        seen, shown = [], []
        t = threading.Thread(target=stream, args=(c, sid, 6, seen))
        t.start()
        assert stuck.wait(60)
        g = threading.Thread(target=lambda: shown.append(c.get(f"/sessions/{sid}").json()))
        g.start()
        time.sleep(0.5)
        during, shown_during = c.log.commits, list(shown)
        gate.set()
        t.join()
        g.join()
        assert during == 1 + 2 and shown_during == []  # the create and two tokens
        assert len(seen) == 6
        assert len(calls) == 6  # one sync a step


def test_one_sync_covers_every_session_in_a_step(serve, tmp_path):
    with serve(tmp_path) as c:
        sids = [new_session(c, prompt_ids=[i + 1, i + 2], seed=i) for i in range(8)]
        commits, steps = c.log.commits, c.engine.steps
        threads = [threading.Thread(target=stream, args=(c, s, 10)) for s in sids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert c.log.commits - commits <= c.engine.steps - steps < 80


def test_a_failing_log_stops_the_answers(serve, tmp_path):
    """Once a sync fails nothing more is acknowledged, and a restart has
    everything that was."""
    with serve(tmp_path) as c:
        sid = new_session(c, prompt="Hello there", **SAMPLED)
        seen = stream(c, sid, 5)

        def broken(fd):
            raise OSError(errno.EIO, "I/O error")

        sync, c.log._sync = c.log._sync, broken
        more = []
        with pytest.raises(AssertionError, match="I/O error"):
            stream(c, sid, 5, more)
        assert more == []
        c.log._sync = sync  # too late: the log stays closed
        assert c.post("/sessions", json={"prompt": "x"}).status_code == 503
        assert c.get(f"/sessions/{sid}").status_code == 503
    with serve(tmp_path) as c:
        shown = c.get(f"/sessions/{sid}").json()
        # The failed step's token may or may not have reached the disk.
        assert shown["tokens"][shown["prompt_len"]:][:5] == [t for t, _ in seen]
        assert len(shown["tokens"]) - shown["prompt_len"] in (5, 6)


def test_one_server_per_directory(serve, tmp_path, parts):
    with serve(tmp_path), pytest.raises(RuntimeError, match="another server"):
        open_data_dir(tmp_path, Engine(parts[0], num_blocks=8), SETTINGS)
    with pytest.raises(ValueError, match="belongs to"):
        open_data_dir(tmp_path, Engine(parts[0], num_blocks=8), {**SETTINGS, "dtype": "other"})


def test_bad_token_ids_never_reach_the_log(serve, tmp_path):
    with serve(tmp_path) as c:
        for bad in (-1, 2**32, 10**6):
            assert c.post("/sessions", json={"prompt_ids": [1, bad]}).status_code == 422
        sid = new_session(c, prompt="Hi")
        assert c.post(f"/sessions/{sid}/append", json={"ids": [-1]}).status_code == 422
        assert len(stream(c, sid, 2)) == 2


def kill(parts, path, kills, shards=1, **kw):
    return crash_harness.run_shards(path, parts[0], kills, shards,
                                    server_args=["--device", DEVICE, "--dtype", DTYPE], **kw)


def test_kills_lose_nothing(parts, tmp_path):
    kills = int(os.environ.get("FORKPOINT_KILLS", "20"))
    shards = int(os.environ.get("FORKPOINT_SHARDS", "4" if kills >= 200 else "1"))
    count, startup = kill(parts, tmp_path, kills, shards)
    assert count["kills"] == kills
    print("\n" + "\n".join(f"{k}: {v}" for k, v in sorted(count.items())))
    print(f"start to ready: median {startup[len(startup) // 2]:.2f} s")


def test_harness_catches_tokens_sent_before_the_sync(parts, tmp_path):
    with pytest.raises(crash_harness.Lost, match="a client received"):
        kill(parts, tmp_path, 60, seed=5, port=21010, bug="send-before-sync")


def test_harness_catches_unchecked_blocks(parts, tmp_path):
    with pytest.raises(crash_harness.Lost, match="from the reference|differs from its reference"):
        kill(parts, tmp_path, 60, seed=5, port=21020, bug="skip-checksum")
