"""Fork a failed agent run with Ledger on forkpoint: change one tool result, compare outcomes.

    uv run --group ledger python examples/ledger_fork.py                    # CPU
    uv run --group ledger python examples/ledger_fork.py --device mps --dtype bfloat16
    uv run --group ledger python examples/ledger_fork.py --url http://127.0.0.1:8000/v1

A refund agent (LangGraph, recorded by Ledger) looks an order up, asks the
model whether to refund, and acts. The recorded run fails: the carrier's
record wrongly says the parcel was delivered, so the agent denies a customer
whose parcel was lost. Ledger forks the run at that tool call with the
corrected record; everything before it replays from the log and the model
call after it runs live on forkpoint.

What forkpoint adds:

- The fork's model call reuses the cache of the recorded call up to the
  changed tool result, so the long policy prompt isn't recomputed
  (`cached_tokens` below).
- Generation is exact. A fork that changes nothing and reruns the model live
  gets the recorded completion back, token for token, so any difference in a
  real fork comes from the edit, not from sampling noise.

Without --url it starts forkpoint in this process (Qwen3-0.6B).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import tempfile
import threading
import time
from typing import Any, TypedDict

POLICY = """You are the refunds agent for a small online shop. Decide refund requests using the carrier's record only.

- carrier_status "lost", "damaged" or "not delivered": the customer gets a full refund. Answer REFUND.
- carrier_status "delivered": the parcel arrived, so there is no refund. Answer DENY.

Reply with REFUND or DENY on the first line, then one sentence explaining why."""

FIELDS = ("order", "total_usd", "age_days", "carrier_status", "carrier_note")
ORDERS = {"A-1042": {"order": "A-1042", "total_usd": 38.50, "age_days": 12,
                     "carrier_status": "delivered", "carrier_note": "left at front door"}}


class State(TypedDict, total=False):
    order_id: str
    complaint: str
    record: dict
    decision: str
    reason: str
    cached_tokens: int
    action: str


def build(ledger, llm, model: str):
    from langgraph.graph import END, START, StateGraph

    @ledger.tool(name="lookup_order")
    def lookup_order(order_id: str) -> dict:
        return dict(ORDERS[order_id])

    def lookup(state: State) -> State:
        return {"record": lookup_order(state["order_id"])}

    def decide(state: State) -> State:
        # The fields in a fixed order: Ledger replays a tool's dict result with
        # its keys sorted, so serializing the dict as-is would make a replayed
        # prompt differ from the live one by key order alone.
        resp = llm.chat.completions.create(
            model=model, temperature=0.7, seed=7, max_tokens=40,
            messages=[{"role": "system", "content": POLICY},
                      {"role": "user", "content": state["complaint"]},
                      {"role": "assistant", "content": "", "tool_calls": [{
                          "id": "call_1", "type": "function", "function": {
                              "name": "lookup_order",
                              "arguments": f'{{"order_id": "{state["order_id"]}"}}'}}]},
                      {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({k: state["record"][k] for k in FIELDS})}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        text = (resp.choices[0].message.content or "").strip()
        m = re.match(r"\W*(REFUND|DENY)\W*(.*)", text, re.S | re.I)
        decision, reason = (m.group(1).upper(), " ".join(m.group(2).split())) if m else ("?", text)
        details = getattr(resp.usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        return {"decision": decision, "reason": reason, "cached_tokens": cached}

    def act(state: State) -> State:
        return {"action": "refunded" if state["decision"] == "REFUND" else "denied"}

    g = StateGraph(State)
    for name, fn in (("lookup", lookup), ("decide", decide), ("act", act)):
        g.add_node(name, fn)
    g.add_edge(START, "lookup")
    g.add_edge("lookup", "decide")
    g.add_edge("decide", "act")
    g.add_edge("act", END)
    return ledger.instrument(g.compile())


def start_server(device: str, dtype: str) -> str:
    import uvicorn

    from forkpoint.server import load, make_app

    engine, tok, stop_ids, template = load("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
                                           device, dtype, num_blocks=1024)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(make_app(engine, tok, stop_ids, template, model_name="qwen3"),
                                           host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}/v1"


def show(title: str, out: dict[str, Any]) -> None:
    print(f"\n{title}")
    print(f"  carrier status : {out['record']['carrier_status']}")
    print(f"  model said     : {out['decision']}: {out['reason']}")
    print(f"  action         : {out['action']}   (prompt tokens reused from cache: {out['cached_tokens']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", help="a running forkpoint's /v1 URL; default: start one here")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()

    os.environ.setdefault("LEDGER_DB", os.path.join(tempfile.mkdtemp(prefix="ledger-demo-"), "runs.db"))
    import ledger
    from openai import OpenAI

    url = args.url or start_server(args.device, args.dtype)
    llm = ledger.wrap(OpenAI(base_url=url, api_key="unused", max_retries=0))
    graph = build(ledger, llm, model="qwen3")
    inputs = {"order_id": "A-1042",
              "complaint": "My order A-1042 never arrived. I've checked with my neighbours. Please refund me."}

    with ledger.record() as run:
        original = graph.invoke(inputs)
    show(f"Recorded run {run.run_id} (fails: the parcel was really lost)", original)

    steps = ledger.steps(run.run_id)
    tool_step = next(s for s in steps if s.kind == "tool_call" and s.label == "lookup_order")
    llm_step = next(s for s in steps if s.kind == "llm_call")

    # 1. Change nothing, rerun the model live: forkpoint gives the recorded completion back.
    with ledger.fork(run.run_id, at=llm_step.key):
        rerun = graph.invoke(inputs)
    same = (rerun["decision"], rerun["reason"]) == (original["decision"], original["reason"])
    print(f"\nLive rerun of the model call, nothing changed: {'identical' if same else 'DIFFERENT'} "
          f"to the recording (prompt tokens reused: {rerun['cached_tokens']})")

    # 2. The counterfactual: the carrier's record corrected, everything else the same.
    corrected = {**ORDERS["A-1042"], "carrier_status": "lost", "carrier_note": "scan missing since depot"}
    with ledger.fork(run.run_id, at=tool_step.key, edit=corrected):
        forked = graph.invoke(inputs)
    show("Fork with one tool result changed", forked)

    if forked["action"] != original["action"]:
        print(f"\nOutcome: {original['action']} -> {forked['action']}. The fork changed only the tool "
              f"result, and generation is exact, so the tool result is what changed the outcome.")
    else:
        print(f"\nOutcome: {original['action']} both times: the corrected record didn't change the decision.")
    return 0 if same and forked["action"] != original["action"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
