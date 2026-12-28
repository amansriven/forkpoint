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
- Attention runs in float32 over tiles of `key_tile` keys, always in the
  same order, with an online softmax. Every matrix multiply in it reduces
  over a fixed length (head_dim for scores, key_tile for values), and in
  float32 a row's result doesn't depend on how many rows or batches the
  multiply has (checked on the CPU and on Apple GPUs, from 2 rows up; each
  query brings at least 2, one per query head sharing a key head). So a
  session's queries are processed together, sharing each key tile, and
  sessions with similar query counts are stacked in the batch dimension. Keys
  past a query's position get exactly zero weight, and a tile wholly past it
  leaves its state untouched, so a query's result depends only on its
  position and its keys: not on how its prompt was chunked, what else is in
  the batch, or whether its cache was recomputed after preemption.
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
                 max_positions: int = 40960) -> None:
        cfg = model.cfg
        if cfg.hidden_size % 16 or cfg.head_dim % 16 or cfg.intermediate_size % 16:
            raise ValueError("model dimensions must be multiples of 16 for row-invariant kernels")
        if cfg.num_attention_heads // cfg.num_key_value_heads < 2:
            raise ValueError("attention needs at least 2 query heads per key head (2-row multiplies)")
        if key_tile & (key_tile - 1):
            raise ValueError("key_tile must be a power of two")
        self.model, self.pool, self.rows, self.key_tile = model, pool, rows, key_tile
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
        real_pos = torch.tensor(pos, device=dev)
        # Block tables, one row per session, padded with block 0 (never read:
        # reads are clamped to positions the session holds).
        width = max(len(w.table.blocks) for w in batch)
        tables = torch.zeros(len(batch), width, dtype=torch.long, device=dev)
        for i, w in enumerate(batch):
            tables[i, : len(w.table.blocks)] = torch.tensor(w.table.blocks, device=dev)
        real_seq = torch.tensor(seq, device=dev)
        w_slot = tables[real_seq, real_pos // bs] * bs + real_pos % bs
        # Each session's rows: (first row, row count, first position, index).
        segments, row = [], 0
        for i, w in enumerate(batch):
            if w.tokens:
                segments.append((row, len(w.tokens), w.table.num_tokens - len(w.tokens), i))
                row += len(w.tokens)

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

            out = torch.zeros(padded, hq * d, dtype=self.dtype, device=dev)
            self._attention(li, q, segments, tables, out)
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

    def _attention(self, layer: int, q: torch.Tensor, segments: list, tables: torch.Tensor,
                   out: torch.Tensor) -> None:
        """Each session's new queries over its keys 0..position, written to out.

        q: [rows, heads, head_dim]; segments: (first row, count, first position,
        table index) per session; out: [rows, heads * head_dim]."""
        # Group sessions by query count, rounded up to a power of two, so a
        # decoding session isn't padded to a prefill's size.
        buckets: dict[int, list] = {}
        for seg in segments:
            buckets.setdefault(1 << (seg[1] - 1).bit_length(), []).append(seg)
        for size, segs in buckets.items():
            self._attend_group(layer, q, segs, size, tables, out)

    def _attend_group(self, layer: int, q: torch.Tensor, segs: list, size: int,
                      tables: torch.Tensor, out: torch.Tensor) -> None:
        cfg = self.model.cfg
        hq, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        g = hq // hkv
        bs, tk, dev = self.pool.block_size, self.key_tile, q.device
        scale = d ** -0.5
        kp, vp = self.pool.k[layer], self.pool.v[layer]
        S, M = len(segs), size * g  # sessions; rows per (session, kv head): query x group

        # Queries as [session, kv head, query*group, d], padded with copies of
        # each session's last query (finite, sorted by position, and dropped).
        qs = torch.empty(S, hkv, M, d, dtype=torch.float32, device=dev)
        rowpos = torch.empty(S, M, dtype=torch.long, device=dev)
        last = []
        for b, (r0, cnt, p0, _) in enumerate(segs):
            idx = torch.arange(size, device=dev).clamp(max=cnt - 1)
            qq = q[r0 + idx].view(size, hkv, g, d).permute(1, 0, 2, 3).reshape(hkv, M, d)
            qs[b] = qq.float()
            rowpos[b] = (p0 + idx).repeat_interleave(g)
            last.append(p0 + cnt - 1)
        last_t = torch.tensor(last, device=dev)
        table_rows = tables[torch.tensor([seg[3] for seg in segs], device=dev)]

        m_run = torch.full((S, hkv, M), float("-inf"), device=dev)
        l_run = torch.zeros(S, hkv, M, device=dev)
        acc = torch.zeros(S, hkv, M, d, device=dev)
        offsets = torch.arange(tk, device=dev)
        for j in range(max(last) // tk + 1):
            # Rows before r: queries whose position is before this tile. With one
            # session they are a prefix (rows are sorted by position) and are
            # skipped; otherwise the mask below leaves them unchanged.
            r = max(0, j * tk - segs[0][2]) * g if S == 1 else 0
            kpos = j * tk + offsets                                   # [tk]
            kc = torch.minimum(kpos[None, :], last_t[:, None])        # [S, tk], inside each session
            slot = (table_rows.gather(1, kc // bs) * bs + kc % bs).reshape(-1)
            # Keys already transposed and contiguous: on Apple GPUs a multiply by
            # a transposed view gives rows that change with the batch.
            kT = kp[:, slot].view(hkv, S, tk, d).permute(1, 0, 3, 2).float().contiguous()  # [S, hkv, d, tk]
            vt = vp[:, slot].view(hkv, S, tk, d).transpose(0, 1).float()
            rp = rowpos[:, None, r:]                                  # [S, 1, rows]
            sc = torch.matmul(qs[:, :, r:], kT) * scale                 # [S, hkv, rows, tk]
            sc = sc.masked_fill(kpos[None, None, None, :] > rp[..., None], float("-inf"))
            m_old, l_old, a_old = m_run[:, :, r:], l_run[:, :, r:], acc[:, :, r:]
            m_new = torch.maximum(m_old, sc.amax(-1))
            p = torch.exp(sc - m_new[..., None])
            alpha = torch.exp(m_old - m_new)
            l_new = l_old * alpha + _pairwise_sum(p)
            a_new = a_old * alpha[..., None] + torch.matmul(p, vt)
            live = j * tk <= rp                                       # [S, 1, rows]
            m_run[:, :, r:] = torch.where(live, m_new, m_old)
            l_run[:, :, r:] = torch.where(live, l_new, l_old)
            acc[:, :, r:] = torch.where(live[..., None], a_new, a_old)

        res = (acc / l_run[..., None]).to(out.dtype)                 # [S, hkv, M, d]
        for b, (r0, cnt, _, _) in enumerate(segs):
            o = res[b].view(hkv, size, g, d)[:, :cnt].permute(1, 0, 2, 3)  # [cnt, hkv, g, d]
            out[r0: r0 + cnt] = o.reshape(cnt, hq * d)


def _pairwise_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum over the last dimension (a power of two) by halving: elementwise adds
    in a fixed order. torch.sum's order can change with the tensor's size."""
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def check_room(pool: KVPool, batch: list[Work]) -> bool:
    """Whether the pool can hold every session's new tokens."""
    return sum(w.table.blocks_needed(len(w.tokens)) for w in batch) <= pool.allocator.num_free
