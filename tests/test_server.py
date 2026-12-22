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
