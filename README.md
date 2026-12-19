# forkpoint

An LLM inference server where every generation is a saved session. Go back to any token, fork it, change one thing and keep generating. Sessions survive a crash.

It's built for debugging agents: take a failed run, fork it at the step that went wrong, change a tool result and compare the two outcomes.

> **Status: pre-alpha.** Nothing is built yet. The first step is a go/no-go test of stock vLLM: see [plan.md](plan.md) and [weekend/](weekend/README.md).

## What it guarantees

- **Cheap forks.** Forking a 32,000-token session reprocesses none of the shared context. Branches share cache blocks and copy a block only when they first write to it.
- **Exact replay.** A fork with nothing changed produces the same tokens as the original, even under load.
- **Durability.** Every token is on disk before the client sees it. Killing the server loses no tokens it has already sent.
- **No leaks from discarded branches.** A fork never sees text from a branch that was rewound.

## API (planned)

| Call | What it does |
|---|---|
| `POST /sessions` | Start a session with a prompt, seed and sampling settings |
| `POST /sessions/{id}/generate` | Continue it and stream tokens |
| `POST /sessions/{id}/fork` | Branch at a token, with optional replacement text |
| `POST /sessions/{id}/replay` | Regenerate from a token and report the first mismatch |
| `GET /sessions/{id}/tree` | List its branches and where each one split |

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
