"""The HTTP API: streamed tokens are the engine's tokens, a session continued in
two calls equals one longer call, and concurrent sessions don't disturb each other."""

import json
import threading
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from forkpoint.model import Qwen3
from forkpoint.scheduler import Engine, SamplingParams
from forkpoint.server import make_app

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
SAMPLED = {"temperature": 0.8, "top_p": 0.9, "top_k": 50, "seed": 42}


@pytest.fixture(scope="module")
def parts():
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    path = Path(snapshot_download(MODEL, revision=REVISION))
    model = Qwen3.from_pretrained(path, dtype=torch.float32)
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


@pytest.fixture(scope="module")
def client(parts):
    model, tok = parts
    app = make_app(Engine(model, num_blocks=400), tok, stop_ids={151645, 151643})
    with TestClient(app) as c:
        yield c


def stream(client, sid, **body):
    tokens, text, done = [], "", None
    with client.stream("POST", f"/sessions/{sid}/generate", json=body) as r:
        assert r.status_code == 200
        event = "message"
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "done":
                    done = data
                    text += data["text"]
                elif event == "error":
                    raise AssertionError(data)
                else:
                    tokens.append(data["token"])
                    text += data["text"]
                event = "message"
    return tokens, text, done


def direct(model, prompt_ids, n, **settings):
    e = Engine(model, num_blocks=400)
    r = e.add(prompt_ids, SamplingParams(max_new_tokens=n, **settings))
    e.run()
    return r.output


def new_session(client, **body):
    r = client.post("/sessions", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_streamed_tokens_are_the_engines(client, parts):
    model, tok = parts
    sid = new_session(client, prompt="The three primary colors are", **SAMPLED)
    tokens, text, done = stream(client, sid, max_new_tokens=12, stop_ids=[])
    prompt_ids = tok.encode("The three primary colors are", add_special_tokens=False).ids
    assert tokens == direct(model, prompt_ids, 12, **SAMPLED)
    assert done["finish_reason"] == "length" and done["num_tokens"] == len(prompt_ids) + 12
    assert text == tok.decode(tokens, skip_special_tokens=False)
    shown = client.get(f"/sessions/{sid}").json()
    assert shown["tokens"] == prompt_ids + tokens and shown["generated_text"] == text


def test_two_calls_equal_one(client):
    a = new_session(client, prompt_ids=[785, 3974, 13876, 38835, 34208], **SAMPLED)
    b = new_session(client, prompt_ids=[785, 3974, 13876, 38835, 34208], **SAMPLED)
    first, _, _ = stream(client, a, max_new_tokens=7, stop_ids=[])
    second, _, _ = stream(client, a, max_new_tokens=9, stop_ids=[])
    whole, _, _ = stream(client, b, max_new_tokens=16, stop_ids=[])
    assert first + second == whole


def test_concurrent_sessions(client, parts):
    model, tok = parts
    prompts = ["Once upon a time", "def fibonacci(n):", "The capital of France is", "1, 2, 3, 4,"]
    sids = [new_session(client, prompt=p, seed=i, temperature=0.7) for i, p in enumerate(prompts)]
    results = {}

    def go(i):
        results[i] = stream(client, sids[i], max_new_tokens=10, stop_ids=[])[0]

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, p in enumerate(prompts):
        ids = tok.encode(p, add_special_tokens=False).ids
        assert results[i] == direct(model, ids, 10, seed=i, temperature=0.7), p


def test_stops_at_end_of_turn(client):
    sid = new_session(client, prompt="<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    tokens, _, done = stream(client, sid, max_new_tokens=64)
    assert done["finish_reason"] == "stop" and tokens[-1] in (151645, 151643)


def test_errors(client):
    assert client.post("/sessions/nope/generate", json={}).status_code == 404
    assert client.get("/sessions/nope").status_code == 404
    assert client.post("/sessions", json={}).status_code == 422
    assert client.post("/sessions", json={"prompt": "x", "prompt_ids": [1]}).status_code == 422
    assert client.post("/sessions", json={"prompt": "x", "temperature": -1}).status_code == 422
    sid = new_session(client, prompt="Count to a thousand:")
    assert client.post(f"/sessions/{sid}/generate", json={"max_new_tokens": 0}).status_code == 422


def test_one_generate_at_a_time_per_session(client):
    sid = new_session(client, prompt="Write a long story about a lighthouse keeper.")
    started, results = threading.Event(), {}

    def first():
        with client.stream("POST", f"/sessions/{sid}/generate",
                           json={"max_new_tokens": 40, "stop_ids": []}) as r:
            for line in r.iter_lines():
                if line.startswith("data: "):
                    started.set()
            results["first"] = r.status_code

    t = threading.Thread(target=first)
    t.start()
    assert started.wait(60)
    second = client.post(f"/sessions/{sid}/generate", json={"max_new_tokens": 1})
    t.join()
    assert second.status_code == 409 and results["first"] == 200
    # Once the first call is done, the session is free again.
    assert stream(client, sid, max_new_tokens=1, stop_ids=[])[2]["finish_reason"] == "length"


def stats(client):
    return client.get("/stats").json()


def test_second_call_runs_only_new_tokens(client):
    sid = new_session(client, prompt_ids=list(range(1000, 1300)), **SAMPLED)
    stream(client, sid, max_new_tokens=5, stop_ids=[])
    assert client.get(f"/sessions/{sid}").json()["num_cached"] == 304
    before = stats(client)["tokens_run"]
    stream(client, sid, max_new_tokens=5, stop_ids=[])
    # The last token of the first call, then 4 of this call's own: none of the 304 cached.
    assert stats(client)["tokens_run"] - before == 5


def test_fork_change_a_tool_result_and_continue(client):
    """The Ledger flow: fork a run before a tool result, put in a different
    one, continue. The branch equals a fresh session with the same log, and
    the original run is untouched."""
    prompt = "<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n"
    a = new_session(client, prompt=prompt, **SAMPLED)
    twin = new_session(client, prompt=prompt, **SAMPLED)
    stream(client, a, max_new_tokens=6, stop_ids=[])
    at = len(client.get(f"/sessions/{a}").json()["tokens"]) - 2  # mid-block, before the end

    r = client.post(f"/sessions/{a}/fork", json={"at": at})
    assert r.status_code == 200, r.text
    b, cached = r.json()["id"], r.json()["num_cached"]
    assert r.json()["num_tokens"] == at and cached == at
    tool = "<tool_response>\nParis: 31°C and sunny\n</tool_response>\n"
    assert client.post(f"/sessions/{b}/append", json={"text": tool}).status_code == 200
    log = client.get(f"/sessions/{b}").json()["tokens"]

    before = stats(client)["tokens_run"]
    branch, _, _ = stream(client, b, max_new_tokens=8, stop_ids=[])
    tool_len = len(log) - at
    assert stats(client)["tokens_run"] - before == tool_len + 7  # no shared context recomputed

    ref = new_session(client, prompt_ids=log, **SAMPLED)
    assert branch == stream(client, ref, max_new_tokens=8, stop_ids=[])[0]
    # The original continues as if it had never been forked.
    stream(client, twin, max_new_tokens=6, stop_ids=[])
    assert stream(client, a, max_new_tokens=6, stop_ids=[])[0] == \
        stream(client, twin, max_new_tokens=6, stop_ids=[])[0]


def test_fork_with_new_settings(client):
    a = new_session(client, prompt="Name a color:", **SAMPLED)
    b = client.post(f"/sessions/{a}/fork", json={"seed": 7}).json()["id"]
    ref = new_session(client, prompt="Name a color:", **{**SAMPLED, "seed": 7})
    assert stream(client, b, max_new_tokens=6, stop_ids=[])[0] == \
        stream(client, ref, max_new_tokens=6, stop_ids=[])[0]


def test_delete_frees_the_cache(client):
    sid = new_session(client, prompt_ids=list(range(2000, 2200)))
    stream(client, sid, max_new_tokens=2, stop_ids=[])
    used = stats(client)["blocks_used"]
    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert stats(client)["blocks_used"] == used - 13  # 201 cached tokens in 16-token blocks
    assert client.get(f"/sessions/{sid}").status_code == 404


def test_fork_and_append_errors(client):
    sid = new_session(client, prompt="Hello")
    n = len(client.get(f"/sessions/{sid}").json()["tokens"])
    assert client.post("/sessions/nope/fork", json={}).status_code == 404
    assert client.post(f"/sessions/{sid}/fork", json={"at": n + 1}).status_code == 422
    assert client.post(f"/sessions/{sid}/fork", json={"at": 0}).status_code == 422
    assert client.post(f"/sessions/{sid}/append", json={}).status_code == 422
    assert client.post(f"/sessions/{sid}/append", json={"text": "a", "ids": [1]}).status_code == 422
    assert client.post("/sessions/nope/append", json={"ids": [1]}).status_code == 404


@pytest.fixture
def small(parts):
    """A server with room for one running and two waiting generations."""
    model, tok = parts
    engine = Engine(model, num_blocks=200, max_seqs=1)
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    with TestClient(make_app(engine, tok, {151645, 151643}, template, max_queue=2)) as c:
        yield c


def chat(client, **body):
    return client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2, **body})


def test_a_full_queue_refuses_at_once(small):
    """Past the limit: a 503 that starts nothing and leaves the session usable.
    Accepted requests are unaffected, and their places come back."""
    sids = [new_session(small, prompt_ids=[i + 1, i + 2], seed=i) for i in range(4)]
    results = {}

    def go(i):
        results[i] = stream(small, sids[i], max_new_tokens=25, stop_ids=[])[0]

    threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    while stats(small)["generations_open"] < 3:
        pass
    r = small.post(f"/sessions/{sids[3]}/generate", json={"max_new_tokens": 1})
    c = chat(small)
    still = stats(small)
    for t in threads:
        t.join()
    assert r.status_code == c.status_code == 503 and r.headers["retry-after"] == "1"
    assert still["generations_open"] == 3 and still["sessions"] == 4  # chat created none
    assert all(len(results[i]) == 25 for i in range(3))
    assert not small.get(f"/sessions/{sids[3]}").json()["busy"]
    assert len(stream(small, sids[3], max_new_tokens=2, stop_ids=[])[0]) == 2
    assert stats(small)["generations_open"] == 0


def test_places_come_back_however_a_generation_ends(small):
    # n choices are admitted together or not at all.
    assert chat(small, n=4).status_code == 503 and stats(small)["sessions"] == 0
    assert chat(small, n=3).status_code == 200
    assert chat(small, stop=["a", "e", "i", "o", " "], max_tokens=30).status_code == 200  # cancelled early
    # A generation that fails: its session needs more blocks than the pool has.
    sid = new_session(small, prompt_ids=list(range(200 * 16 + 1)))
    with pytest.raises(AssertionError, match="error"):
        stream(small, sid, max_new_tokens=1)
    assert stats(small)["generations_open"] == 0
    assert chat(small, n=3).status_code == 200
