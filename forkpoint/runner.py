"""Run the model on a batch of sessions, with output that doesn't depend on the batch.

Each session in the batch contributes some new tokens: a whole prompt, a chunk
of one, or one token while decoding. The rule that makes a session's numbers
independent of everything else in the batch is that **no kernel's shape
depends on the batch**:

- Token-wise work (norms, projections, the MLP, the output head) runs on tiles
  of exactly `rows` tokens, padded with dummy rows. A token's row goes through
  the same kernel on the same shape whether it shares the tile with 31 other
  sessions' tokens or with padding. Every inner dimension (1,024, 128, 3,072)
  is a multiple of the SIMD width, so a row's position in the tile doesn't
  change how it is computed either.
- Attention is computed per query over that query's own keys, in tiles of
  `key_tile` keys (attention runs on tiles of `attn_rows` queries), always in the same order, with an online softmax kept in
  float32. Keys past the query's position are masked to exactly zero weight,
  so a query's result depends only on its position and its keys: not on how
  its prompt was chunked, what else is in the batch, or whether its cache was
  recomputed after preemption.
- Rotary embeddings come from a table built once, not from cos/sin evaluated
  on tensors whose length depends on the batch.

The price is padding: a lone decoding session still runs 32-row tiles. That is
what buys "solo output equals batched output", bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from forkpoint.kv import BlockTable, KVPool
from forkpoint.model import Qwen3, apply_rope


@dataclass
class Work:
    """One session's share of a forward pass."""
    table: BlockTable
    tokens: list[int]   # new tokens, at positions table.num_tokens onward
    want_logits: bool   # return logits for the last of them


class Runner:
    def __init__(self, model: Qwen3, pool: KVPool, rows: int = 32, key_tile: int = 128,
                 attn_rows: int = 8, max_positions: int = 40960) -> None:
        cfg = model.cfg
        if cfg.hidden_size % 16 or cfg.head_dim % 16 or cfg.intermediate_size % 16:
            raise ValueError("model dimensions must be multiples of 16 for row-invariant kernels")
        if rows % attn_rows:
            raise ValueError("rows must be a multiple of attn_rows")
        self.model, self.pool, self.rows, self.key_tile = model, pool, rows, key_tile
        self.attn_rows = attn_rows
        self.device = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype
        # Rotary table, computed once in float32, then cast like the reference does.
        d = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        freqs = torch.arange(max_positions, dtype=torch.float32)[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos = emb.cos().to(self.dtype).to(self.device)
        self.sin = emb.sin().to(self.dtype).to(self.device)

    def _tiles(self, n: int):
        for s in range(0, n, self.rows):
            yield slice(s, s + self.rows)

    @torch.inference_mode()
    def forward(self, batch: list[Work]) -> list[torch.Tensor | None]:
        """Run every session's new tokens, write their keys and values to the
        pool, and return float32 logits [vocab] for the sessions that want them.

        Grows each session's table; the caller must make sure the pool has room
        (BlockTable.blocks_needed), or OutOfBlocks is raised part way."""
        m, cfg, dev = self.model, self.model.cfg, self.device
        bs = self.pool.block_size
        tok, pos, seq = [], [], []
        for i, w in enumerate(batch):
            start = w.table.num_tokens
            w.table.grow(len(w.tokens), self.pool)
            tok += w.tokens
            pos += range(start, start + len(w.tokens))
            seq += [i] * len(w.tokens)
        n = len(tok)
        if n == 0:
            return [None] * len(batch)
        padded = -(-n // self.rows) * self.rows
        pad = padded - n
        # Dummy rows: token 0 at position 0 of the first session. Their keys and
        # values are never written, and their outputs are dropped.
        tok_t = torch.tensor(tok + [0] * pad, device=dev)
        pos_t = torch.tensor(pos + [0] * pad, device=dev)
        seq_t = torch.tensor(seq + [0] * pad, device=dev)
        real_pos = torch.tensor(pos, device=dev)
        # Block tables, one row per session, padded with block 0 (never read:
        # reads are clamped to positions the session holds).
        width = max(len(w.table.blocks) for w in batch)
        tables = torch.zeros(len(batch), width, dtype=torch.long, device=dev)
        for i, w in enumerate(batch):
            tables[i, : len(w.table.blocks)] = torch.tensor(w.table.blocks, device=dev)
        real_seq = torch.tensor(seq, device=dev)
        w_slot = tables[real_seq, real_pos // bs] * bs + real_pos % bs
        row_tables = tables[seq_t]  # [padded, width]

        cos, sin = self.cos[pos_t], self.sin[pos_t]
        x = m.model.embed_tokens(tok_t)
        hq, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

        for li, layer in enumerate(m.model.layers):
            att = layer.self_attn
            q = torch.empty(padded, hq, d, dtype=self.dtype, device=dev)
            k = torch.empty(padded, hkv, d, dtype=self.dtype, device=dev)
            v = torch.empty(padded, hkv, d, dtype=self.dtype, device=dev)
            for t in self._tiles(padded):
                h = layer.input_layernorm(x[t])
                qt = att.q_norm(att.q_proj(h).view(self.rows, hq, d)).transpose(0, 1)
                kt = att.k_norm(att.k_proj(h).view(self.rows, hkv, d)).transpose(0, 1)
                q[t] = apply_rope(qt, cos[t], sin[t]).transpose(0, 1)
                k[t] = apply_rope(kt, cos[t], sin[t]).transpose(0, 1)
                v[t] = att.v_proj(h).view(self.rows, hkv, d)
            self.pool.k[li][:, w_slot] = k[:n].transpose(0, 1)
            self.pool.v[li][:, w_slot] = v[:n].transpose(0, 1)

            # Attention tiles are smaller, still fixed: a tile of nothing but
            # padding is skipped, since its output is dropped anyway.
            out = torch.zeros(padded, hq * d, dtype=self.dtype, device=dev)
            for s in range(0, n, self.attn_rows):
                t = slice(s, s + self.attn_rows)
                out[t] = self._attention(li, q[t], pos_t[t], row_tables[t])
            for t in self._tiles(padded):
                xt = x[t] + att.o_proj(out[t])
                x[t] = xt + layer.mlp(layer.post_attention_layernorm(xt))

        # Output head, only for the last token of each session that wants logits.
        want = [i for i, w in enumerate(batch) if w.want_logits]
        results: list[torch.Tensor | None] = [None] * len(batch)
        if want:
            ends, total = [], 0
            for w in batch:
                total += len(w.tokens)
                ends.append(total - 1)
            rows_idx = [ends[i] for i in want]
            rows_idx += [rows_idx[0]] * (-len(rows_idx) % self.rows)
            h = x[torch.tensor(rows_idx, device=dev)]
            for j, t in enumerate(self._tiles(len(rows_idx))):
                logits = m.lm_head(m.model.norm(h[t])).float()
                for r in range(self.rows):
                    idx = j * self.rows + r
                    if idx < len(want):
                        results[want[idx]] = logits[r].clone()
        return results

    def _attention(self, layer: int, q: torch.Tensor, pos: torch.Tensor,
                   tables: torch.Tensor) -> torch.Tensor:
        """One tile of queries, each over its own session's keys 0..pos.

        q: [rows, heads, head_dim]; pos: [rows]; tables: [rows, width].
        Returns [rows, heads * head_dim]."""
        cfg = self.model.cfg
        rows, hq, d = q.shape
        hkv = cfg.num_key_value_heads
        groups = hq // hkv
        bs, tk, dev = self.pool.block_size, self.key_tile, q.device
        scale = d ** -0.5
        kp, vp = self.pool.k[layer], self.pool.v[layer]
        # Batch dimensions are (kv head, query row) throughout, so the gathered
        # keys and values feed the matrix multiplies without being copied.
        qg = q.view(rows, hkv, groups, d).transpose(0, 1)      # [kv_heads, rows, groups, d]
        m_run = torch.full((hkv, rows, groups), float("-inf"), device=dev)
        l_run = torch.zeros(hkv, rows, groups, device=dev)
        acc = torch.zeros(hkv, rows, groups, d, device=dev)
        offsets = torch.arange(tk, device=dev)
        n_tiles = int(pos.max()) // tk + 1
        for j in range(n_tiles):
            kpos = j * tk + offsets[None, :]                    # [rows, tk]
            valid = kpos <= pos[:, None]
            kpos_c = torch.minimum(kpos, pos[:, None])          # stay inside the session
            slot = (tables.gather(1, kpos_c // bs) * bs + kpos_c % bs).reshape(-1)
            kt = kp[:, slot].view(hkv, rows, tk, d)
            vt = vp[:, slot].view(hkv, rows, tk, d)
            s = (torch.matmul(qg, kt.transpose(-1, -2)) * scale).float()  # [kv_heads, rows, groups, tk]
            s = s.masked_fill(~valid[None, :, None, :], float("-inf"))
            m_new = torch.maximum(m_run, s.amax(-1))
            p = torch.exp(s - m_new[..., None])
            alpha = torch.exp(m_run - m_new)
            l_new = l_run * alpha + p.sum(-1)
            acc_new = acc * alpha[..., None] + torch.matmul(p, vt.float())
            # A tile wholly past a query's position leaves its state exactly as it was.
            live = (j * tk <= pos)[None, :, None]
            m_run = torch.where(live, m_new, m_run)
            l_run = torch.where(live, l_new, l_run)
            acc = torch.where(live[..., None], acc_new, acc)
        out = (acc / l_run[..., None]).to(q.dtype).transpose(0, 1)  # [rows, kv_heads, groups, d]
        return out.reshape(rows, hq * d)


def check_room(pool: KVPool, batch: list[Work]) -> bool:
    """Whether the pool can hold every session's new tokens."""
    return sum(w.table.blocks_needed(len(w.tokens)) for w in batch) <= pool.allocator.num_free
