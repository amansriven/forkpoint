"""Qwen3 in plain PyTorch: the model the engine runs.

Written from the model's definition, not by wrapping HuggingFace, so the engine
owns every operation that can change a token. Parameter names match the
checkpoint's, so weights load straight from its safetensors files.

For now each sequence keeps its own contiguous KV cache (ContiguousKV). The
block allocator replaces that in the next step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_json(cls, path: Path) -> Qwen3Config:
        raw = json.loads(Path(path).read_text())
        if raw.get("model_type") != "qwen3":
            raise ValueError(f"not a Qwen3 checkpoint: model_type={raw.get('model_type')!r}")
        # Leave out what this implementation doesn't do, rather than run it wrong.
        rope = raw.get("rope_scaling") or {}
        if rope and rope.get("rope_type", rope.get("type")) not in (None, "default"):
            raise ValueError(f"rope scaling {rope} is not supported")
        if raw.get("use_sliding_window"):
            raise ValueError("sliding-window attention is not supported")
        if raw.get("attention_bias"):
            raise ValueError("attention bias is not supported")
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError(f"activation {raw['hidden_act']!r} is not supported")
        theta = raw.get("rope_theta", (raw.get("rope_parameters") or {}).get("rope_theta"))
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"],
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=float(theta),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize in float32, then scale in the model's dtype, as the
        # reference does: the order of the casts changes bf16 results.
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """cos and sin for each position, shape [T, head_dim], computed in float32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32,
                                             device=positions.device) / head_dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [heads, T, head_dim]; cos, sin: [T, head_dim]."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class ContiguousKV:
    """One sequence's KV cache: per layer, keys and values of shape [kv_heads, S, head_dim]."""

    def __init__(self, num_layers: int) -> None:
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[1]

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = torch.cat((self.k[layer], k), dim=1)
            self.v[layer] = torch.cat((self.v[layer], v), dim=1)
        return self.k[layer], self.v[layer]


class Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config, layer: int) -> None:
        super().__init__()
        self.layer = layer
        self.heads, self.kv_heads, self.head_dim = (
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        self.q_proj = nn.Linear(cfg.hidden_size, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, cfg.hidden_size, bias=False)
        # Qwen3 normalizes each head's query and key before RoPE.
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                kv: ContiguousKV) -> torch.Tensor:
        """x: [T, hidden], the newest T tokens of one sequence."""
        t = x.shape[0]
        q = self.q_norm(self.q_proj(x).view(t, self.heads, self.head_dim)).transpose(0, 1)
        k = self.k_norm(self.k_proj(x).view(t, self.kv_heads, self.head_dim)).transpose(0, 1)
        v = self.v_proj(x).view(t, self.kv_heads, self.head_dim).transpose(0, 1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k, v = kv.append(self.layer, k, v)  # now [kv_heads, S, head_dim], S = past + t

        groups = self.heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=0)
        v = v.repeat_interleave(groups, dim=0)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim ** -0.5  # [heads, t, S]
        s = k.shape[1]
        # Query i sits at position s - t + i and may see keys up to there.
        future = torch.ones(t, s, dtype=torch.bool, device=x.device).triu(s - t + 1)
        scores = scores.masked_fill(future, float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v).transpose(0, 1).reshape(t, self.heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config, layer: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, kv):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def new_kv(self) -> ContiguousKV:
        return ContiguousKV(self.cfg.num_hidden_layers)

    @torch.inference_mode()
    def forward(self, token_ids: torch.Tensor, kv: ContiguousKV,
                last_only: bool = True) -> torch.Tensor:
        """Run the newest tokens of one sequence, appending them to kv.

        token_ids: [T]. Returns logits in float32, [vocab] for the last token
        if last_only, else [T, vocab].
        """
        start = kv.length
        positions = torch.arange(start, start + token_ids.shape[0], device=token_ids.device)
        x = self.model.embed_tokens(token_ids)
        cos, sin = rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin, kv)
        x = self.model.norm(x[-1:] if last_only else x)
        logits = self.lm_head(x).float()
        return logits[0] if last_only else logits

    @classmethod
    def from_pretrained(cls, path: str | Path, dtype: torch.dtype = torch.bfloat16,
                        device: str | torch.device = "cpu") -> Qwen3:
        """Load from a checkpoint folder (config.json plus *.safetensors)."""
        from safetensors.torch import load_file

        path = Path(path)
        cfg = Qwen3Config.from_json(path / "config.json")
        with torch.device("meta"):
            model = cls(cfg)
        state = {}
        for f in sorted(path.glob("*.safetensors")):
            state.update(load_file(f, device=str(device)))
        if "lm_head.weight" not in state:
            if not cfg.tie_word_embeddings:
                raise ValueError("checkpoint has no lm_head.weight and doesn't tie embeddings")
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        state = {k: v.to(dtype) for k, v in state.items()}
        # strict: a missing or misnamed tensor is a bug, not something to fill with zeros
        model.load_state_dict(state, strict=True, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        return model.eval()


def greedy(model: Qwen3, prompt: list[int], max_new_tokens: int,
           stop_ids: set[int] = frozenset(), device: str | torch.device = "cpu") -> list[int]:
    """Greedy decoding of one sequence: the prompt in one pass, then one token at a time.

    Returns the new tokens, including the stop token if one was produced.
    """
    kv = model.new_kv()
    logits = model(torch.tensor(prompt, device=device), kv)
    out: list[int] = []
    for _ in range(max_new_tokens):
        tok = int(logits.argmax())
        out.append(tok)
        if tok in stop_ids:
            break
        logits = model(torch.tensor([tok], device=device), kv)
    return out
