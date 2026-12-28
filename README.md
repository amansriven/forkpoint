# forkpoint

An LLM inference server where every generation is a saved session. Go back to any token, fork it, change one thing and keep generating. Sessions survive a crash.

It's built for debugging agents: take a failed run, fork it at the step that went wrong, change a tool result and compare the two outcomes.

> **Status: pre-alpha.** The engine, the session API, forking and crash durability work on Qwen3-0.6B, on a CPU or a Mac's GPU. Exact replay at scale and CUDA kernels come next: see [plan.md](plan.md). The go/no-go test of stock vLLM that started it is in [weekend/](weekend/README.md).

## Quickstart

```sh
uv run python -m forkpoint.server --device mps --dtype bfloat16 --data-dir data   # default: CPU, float32
```

```sh
curl -s localhost:8000/sessions --json '{"prompt": "The three primary colors are", "seed": 1, "temperature": 0.8}'
curl -sN localhost:8000/sessions/SESSION/generate --json '{"max_new_tokens": 20}'
curl -s localhost:8000/sessions/SESSION/fork --json '{"at": 9}'          # a branch sharing the first 9 tokens
```

Any OpenAI client works too, at `http://localhost:8000/v1`.

With `--data-dir`, stop the server however you like, start it again on the same directory, and every session is there to continue. Without it, sessions live in memory only.

## Debugging an agent run with Ledger

[Ledger](https://github.com/amansriven/Ledger) records LangGraph agent runs and forks them. Pointed at forkpoint, a fork's model calls reuse the recorded run's cache, and they are exact, so a fork that changes one tool result differs from the original only because of that change.

```sh
uv run --group ledger python examples/ledger_fork.py
```

```
Recorded run ... (fails: the parcel was really lost)
  carrier status : delivered
  model said     : DENY: The parcel arrived and there is no refund.

Live rerun of the model call, nothing changed: identical to the recording (prompt tokens reused: 210)

Fork with one tool result changed
  carrier status : lost
  model said     : REFUND: The order A-1042 was lost due to a scan missing during the depot process. ...
  action         : refunded   (prompt tokens reused from cache: 188)
```

## What it guarantees

- **Cheap forks.** Forking a 32,000-token session reprocesses none of the shared context. Branches share cache blocks and copy a block only when they first write to it.
- **Exact replay.** A fork with nothing changed produces the same tokens as the original, even under load.
- **Durability** (with `--data-dir`). Every token is on disk before the client sees it. Killing the server, or cutting its power, loses no tokens it has already sent. On macOS that takes `F_FULLFSYNC`, about 4 ms per step; `--sync fsync` is faster but survives only a killed process, not a power cut.
- **No leaks from discarded branches.** A fork never sees text from a branch that was rewound.

## API

| Call | What it does |
|---|---|
| `POST /sessions` | Start a session with a prompt, seed and sampling settings |
| `POST /sessions/{id}/generate` | Continue it, streaming tokens as server-sent events |
| `POST /sessions/{id}/fork` | Branch at a token, sharing the cache before it; optionally new sampling settings |
| `POST /sessions/{id}/append` | Add text to the log without generating, such as a changed tool result |
| `GET /sessions/{id}` | Its token log, text, and how much of it is cached |
| `DELETE /sessions/{id}` | Forget it and free its cache |
| `POST /v1/chat/completions` | OpenAI-compatible; reuses the cache of the session sharing the longest prefix |
| `POST /sessions/{id}/replay` | Planned: regenerate from a token and report the first mismatch |
| `GET /sessions/{id}/tree` | Planned: list its branches and where each one split |

When the engine is full and `--max-queue` generations (128 by default) are already waiting, `generate` and `chat/completions` answer 503 with `Retry-After`, and nothing is started. `GET /stats` shows how many are open.

## Out of scope

Multiple GPUs, quantization, speculative decoding, swapping to CPU memory, a web interface, and any model family other than Qwen3.

## Roadmap

1. Weekend test: measure where stock vLLM falls short on exactness and resume time
2. Core engine: paged KV cache, continuous batching, streaming API
3. Copy-on-write forking
4. Durability: token log and checkpointed cache blocks
5. Exact replay: batch-invariant kernels and position-seeded sampling
6. Benchmarks against vLLM and SGLang, reproducible with one command

## License

MIT. See [LICENSE](LICENSE).
