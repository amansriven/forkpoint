"""Settings shared by every weekend-test script.

Everything that could change a token is fixed here, so two runs differ only in
the setting the run is meant to vary.
"""

import hashlib
import json
import os
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FORKPOINT_DATA", HERE / "data"))
RESULTS = Path(os.environ.get("FORKPOINT_RESULTS", HERE / "results"))

MODEL = os.environ.get("FORKPOINT_MODEL", "Qwen/Qwen3-8B")

# Replay runs (A to D)
NUM_PROMPTS = 200
SHARED_PREFIX_TOKENS = 1500  # every prompt starts with this, so run D gets cache hits
MAX_USER_TOKENS = 2000
MAX_NEW_TOKENS = 512
REPLAY_MAX_MODEL_LEN = 4096
SEED_BASE = 1000  # prompt i is sampled with seed SEED_BASE + i

# Qwen3's recommended settings for non-thinking mode
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)

# Resume run (E)
LONG_CONTEXT_TOKENS = 32000
RESUME_MAX_MODEL_LEN = 32768

BLOCK_SIZE = 16


def sampling_params(i: int, max_tokens: int = MAX_NEW_TOKENS):
    from vllm import SamplingParams

    return SamplingParams(**SAMPLING, max_tokens=max_tokens, seed=SEED_BASE + i)


def load_prompts() -> list[dict]:
    path = DATA / "prompts.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run weekend/make_prompts.py first")
    with path.open() as f:
        return [json.loads(line) for line in f]


def load_long_context() -> list[int]:
    path = DATA / "long_context.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run weekend/make_prompts.py first")
    return json.loads(path.read_text())["prompt_token_ids"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment() -> dict:
    """Versions and hardware, saved next to every result."""
    env = {"python": platform.python_version(), "host": platform.node()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    try:
        import vllm

        env["vllm"] = vllm.__version__
    except ImportError:
        pass
    try:
        import lmcache

        env["lmcache"] = getattr(lmcache, "__version__", "unknown")
    except ImportError:
        pass
    for name in ("prompts.jsonl", "long_context.json"):
        p = DATA / name
        if p.exists():
            env[f"sha256_{name}"] = sha256(p)
    return env


def read_metrics(llm) -> dict:
    """Counters from LLM.get_metrics(), keyed by name. Needs disable_log_stats=False."""
    out = {}
    try:
        from vllm.v1.metrics.reader import Counter, Gauge

        for m in llm.get_metrics():
            if isinstance(m, (Counter, Gauge)):
                out[m.name] = out.get(m.name, 0) + m.value
    except Exception as e:  # the metrics API moves between versions; don't lose a run over it
        out["_error"] = repr(e)
    return out


def metric(metrics: dict, *needles: str):
    """Sum of every counter whose name contains all the needles, or None."""
    hits = [v for k, v in metrics.items() if all(n in k for n in needles)]
    return sum(hits) if hits else None


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
