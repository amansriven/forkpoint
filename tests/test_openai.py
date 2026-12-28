"""The OpenAI-compatible endpoint: prompts rendered as transformers renders
them, completions that reuse another session's cache equal to fresh ones, and
a changed tool result reusing everything before the change."""

import json

import pytest
from fastapi.testclient import TestClient

from forkpoint.openai_api import ChatTemplate, split_reply
from forkpoint.scheduler import Engine, SamplingParams
from forkpoint.server import load, make_app

MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CONVERSATIONS = [
    [{"role": "user", "content": "Hi there"}],
    [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Name a prime."},
     {"role": "assistant", "content": "<think>\nsmall one\n</think>\n\n7"},
     {"role": "user", "content": [{"type": "text", "text": "Another"}, {"type": "text", "text": "?"}]}],
    [{"role": "user", "content": "Weather in Paris?"},
     {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
         "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "{\"temp_c\": 31}"},
     {"role": "tool", "tool_call_id": "c2", "content": "ünïcode ok"}],
]


@pytest.fixture(scope="module")
def parts():
    engine, tok, stop_ids, template = load(MODEL, REVISION, "cpu", "float32", 600)
    return engine, tok, stop_ids, template


@pytest.fixture(scope="module")
def client(parts):
    engine, tok, stop_ids, template = parts
    with TestClient(make_app(engine, tok, stop_ids, template, model_name="qwen")) as c:
        yield c


def chat(client, **body):
    r = client.post("/v1/chat/completions", json={"model": "qwen", **body})
    assert r.status_code == 200, r.text
    return r.json()


def fresh(parts, prompt_ids, n, **settings):
    """The same prompt in an engine of its own, nothing cached."""
    engine, _, stop_ids, _ = parts
    e = Engine(engine.runner.model, num_blocks=200)
    r = e.add(prompt_ids, SamplingParams(max_new_tokens=n, stop_ids=frozenset(stop_ids), **settings))
    e.run()
    return r.output


def log_of(client, sid):
    return client.get(f"/sessions/{sid}").json()


@pytest.mark.parametrize("i", range(len(CONVERSATIONS)))
@pytest.mark.parametrize("thinking", [True, False])
def test_template_matches_transformers(parts, i, thinking):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(snapshot_download(MODEL, revision=REVISION))
    tools = TOOLS if i == 2 else None
    msgs = CONVERSATIONS[i]
    hf_msgs = [{**m, "content": "".join(p["text"] for p in m["content"])}
               if isinstance(m["content"], list) else m for m in msgs]
    want = hf.apply_chat_template(hf_msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                  enable_thinking=thinking)
    got = ChatTemplate(parts[3]).render(msgs, tools, enable_thinking=thinking)
    assert got == want


def test_completion_is_exact_and_reuses_the_prompt(client, parts):
    body = dict(messages=[{"role": "user", "content": "Give me one word for happy."}],
                temperature=0.8, top_p=0.95, seed=5, max_tokens=12, **NO_THINK)
    first = chat(client, **body)
    second = chat(client, **body)
    assert first["choices"][0]["message"] == second["choices"][0]["message"]
    s1, s2 = (log_of(client, r["choices"][0]["forkpoint_session"]) for r in (first, second))
    prompt_len = s1["prompt_len"]
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] == prompt_len - 1
    assert s1["tokens"] == s2["tokens"]
    got = s2["tokens"][prompt_len:]
    assert got == fresh(parts, s2["tokens"][:prompt_len], 12, temperature=0.8, top_p=0.95, seed=5)


def test_changed_tool_result_reuses_everything_before_it(client, parts):
    """Ledger's fork: the same run, one tool result edited, the next call live."""
    _, tok, _, _ = parts
    def msgs(result):
        return [{"role": "system", "content": "You are a refund agent. " * 40},
                {"role": "user", "content": "Refund order 1042 if it was never delivered."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "lookup_order", "arguments": "{\"order\": 1042}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": result}]
    body = dict(temperature=0.7, seed=1, max_tokens=16, **NO_THINK)
    original = chat(client, messages=msgs("{\"status\": \"delivered\"}"), **body)
    edited = chat(client, messages=msgs("{\"status\": \"lost in transit\"}"), **body)
    o, e = (log_of(client, r["choices"][0]["forkpoint_session"]) for r in (original, edited))
    shared = 0
    while o["tokens"][shared] == e["tokens"][shared]:
        shared += 1
    assert shared > 300  # the long system prompt and the call itself
    assert edited["usage"]["prompt_tokens_details"]["cached_tokens"] == shared
    p = e["prompt_len"]
    assert e["tokens"][p:] == fresh(parts, e["tokens"][:p], 16, temperature=0.7, seed=1)


def test_stop_strings(client):
    body = dict(messages=[{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
                temperature=0, max_tokens=60, **NO_THINK)
    full = chat(client, **body)["choices"][0]["message"]["content"]
    assert "5" in full
    cut = chat(client, stop=["5"], **body)
    assert cut["choices"][0]["message"]["content"] == full[: full.index("5")]
    assert cut["choices"][0]["finish_reason"] == "stop"
    sid = cut["choices"][0]["forkpoint_session"]
    assert not log_of(client, sid)["busy"]


def test_stream_equals_non_stream(client):
    body = dict(messages=[{"role": "user", "content": "Write a haiku about forks."}],
                temperature=0.9, seed=3, max_tokens=24, **NO_THINK)
    plain = chat(client, **body)["choices"][0]
    whole = plain["message"]["content"]
    text, reason = "", None
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            choice = json.loads(line[6:])["choices"][0]
            text += choice["delta"].get("content", "")
            reason = choice["finish_reason"] or reason
    assert text == whole and reason == plain["finish_reason"]


def test_n_choices_use_consecutive_seeds(client, parts):
    body = dict(messages=[{"role": "user", "content": "Pick a random animal."}],
                temperature=1.0, seed=10, max_tokens=8, **NO_THINK)
    r = chat(client, n=3, **body)
    assert len(r["choices"]) == 3
    for i, c in enumerate(r["choices"]):
        single = chat(client, **{**body, "seed": 10 + i})["choices"][0]["message"]
        assert c["message"] == single


def test_models_and_errors(client):
    assert client.get("/v1/models").json()["data"][0]["id"] == "qwen"
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 422
    assert client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "x"}], "stream": True, "n": 2}).status_code == 422


def test_split_reply():
    text = '<think>\nhm\n</think>\n\nSure.\n<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>'
    reasoning, content, calls = split_reply(text, want_tools=True)
    assert reasoning == "hm" and content == "Sure."
    assert calls[0]["function"] == {"name": "f", "arguments": '{"a": 1}'}
    assert split_reply("<tool_call>\nnot json\n</tool_call>", True)[2] == []
    assert split_reply("plain", True) == (None, "plain", [])
