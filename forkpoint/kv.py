"""KV cache memory: a pool of fixed-size blocks, shared between sessions.

- BlockAllocator hands out block ids and counts references to each block, so
  sessions can share blocks (a fork shares its parent's) and a block is freed
  only when its last user lets go.
- BlockTable is one session's list of blocks and how many tokens they hold.
- KVPool holds the keys and values themselves, for every layer.
- PagedKV joins a table to the pool, and is what the model reads and writes.

A shared block is never written. A session that must write into one (only its
last, partly filled block can be in that state) first copies it to a block of
its own: copy on write.

ContiguousKV, one growing tensor per layer, is kept as the simple reference
that PagedKV is tested against.
"""

from __future__ import annotations

import torch


class OutOfBlocks(RuntimeError):
    """The pool has too few free blocks. Nothing was changed."""


class BlockAllocator:
    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.refcount = [0] * num_blocks
        # Pop from the end, so blocks are handed out lowest id first.
        self._free = list(range(num_blocks - 1, -1, -1))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks(f"all {self.num_blocks} blocks are in use")
        block = self._free.pop()
        self.refcount[block] = 1
        return block

    def incref(self, block: int) -> None:
        if self.refcount[block] <= 0:
            raise ValueError(f"block {block} is free; it can't gain a reference")
        self.refcount[block] += 1

    def decref(self, block: int) -> None:
        if self.refcount[block] <= 0:
            raise ValueError(f"block {block} is already free")
        self.refcount[block] -= 1
        if self.refcount[block] == 0:
            self._free.append(block)

    def check(self, tables: list[BlockTable]) -> None:
        """Assert the books balance: every reference is held by a live table."""
        held = [0] * self.num_blocks
        for t in tables:
            for b in t.blocks:
                held[b] += 1
        assert held == self.refcount, "reference counts don't match the live tables"
        free = set(self._free)
        assert len(free) == len(self._free), "a block is on the free list twice"
        assert free == {b for b, n in enumerate(self.refcount) if n == 0}, \
            "free list doesn't match the blocks with no references"


class BlockTable:
    """One session's blocks, in order, and how many tokens they hold."""

    def __init__(self, allocator: BlockAllocator, block_size: int) -> None:
        self.allocator = allocator
        self.block_size = block_size
        self.blocks: list[int] = []
        self.num_tokens = 0

    def blocks_needed(self, extra_tokens: int) -> int:
        """New blocks that growing by extra_tokens takes, counting a copy on write."""
        have = len(self.blocks)
        need = -(-(self.num_tokens + extra_tokens) // self.block_size) - have
        cow = 1 if extra_tokens and self._last_is_shared_and_partial() else 0
        return max(need, 0) + cow

    def _last_is_shared_and_partial(self) -> bool:
        return (self.num_tokens % self.block_size != 0
                and self.allocator.refcount[self.blocks[-1]] > 1)

    def grow(self, extra_tokens: int, pool: KVPool | None = None) -> None:
        """Make room for extra_tokens more tokens. All or nothing: if the pool is
        too full, raises OutOfBlocks and leaves the table as it was."""
        if extra_tokens <= 0:
            return
        need = self.blocks_needed(extra_tokens)
        if need > self.allocator.num_free:
            raise OutOfBlocks(f"need {need} blocks, {self.allocator.num_free} free")
        if self._last_is_shared_and_partial():
            if pool is None:
                raise ValueError("copy on write needs the pool")
            old = self.blocks[-1]
            new = self.allocator.allocate()
            pool.copy_block(old, new)
            self.allocator.decref(old)
            self.blocks[-1] = new
        while len(self.blocks) * self.block_size < self.num_tokens + extra_tokens:
            self.blocks.append(self.allocator.allocate())
        self.num_tokens += extra_tokens

    def fork(self, num_tokens: int | None = None) -> BlockTable:
        """A new table sharing this one's first num_tokens tokens (default: all).

        The fork shares whole blocks; neither table writes to a shared block
        without copying it first. Tokens past num_tokens in a shared last
        block stay in memory, but the fork never reads past its own length.
        """
        n = self.num_tokens if num_tokens is None else num_tokens
        if not 0 <= n <= self.num_tokens:
            raise ValueError(f"can't fork at token {n} of {self.num_tokens}")
        child = BlockTable(self.allocator, self.block_size)
        child.blocks = self.blocks[: -(-n // self.block_size)]
        for b in child.blocks:
            self.allocator.incref(b)
        child.num_tokens = n
        return child

    def truncate(self, num_tokens: int) -> None:
        """Keep only the first num_tokens tokens, letting go of blocks past them.

        A kept, now partly filled last block is still written only through
        grow, which copies it first if another table shares it.
        """
        if not 0 <= num_tokens <= self.num_tokens:
            raise ValueError(f"can't truncate to {num_tokens} of {self.num_tokens} tokens")
        keep = -(-num_tokens // self.block_size)
        for b in self.blocks[keep:]:
            self.allocator.decref(b)
        self.blocks = self.blocks[:keep]
        self.num_tokens = num_tokens

    def free(self) -> None:
        for b in self.blocks:
            self.allocator.decref(b)
        self.blocks, self.num_tokens = [], 0


class KVPool:
    """Keys and values for every block: per layer, [kv_heads, num_blocks * block_size, head_dim].

    Token slots are numbered block * block_size + offset. Heads come first, so
    gathering any set of slots gives [kv_heads, ..., head_dim], the layout
    attention multiplies by without copying.
    """

    def __init__(self, num_layers: int, num_blocks: int, block_size: int, kv_heads: int,
                 head_dim: int, dtype: torch.dtype, device: str | torch.device = "cpu") -> None:
        shape = (kv_heads, num_blocks * block_size, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)

    @classmethod
    def for_model(cls, model, num_blocks: int, block_size: int = 16) -> KVPool:
        cfg, w = model.cfg, model.lm_head.weight
        return cls(cfg.num_hidden_layers, num_blocks, block_size, cfg.num_key_value_heads,
                   cfg.head_dim, w.dtype, w.device)

    def new_table(self) -> BlockTable:
        return BlockTable(self.allocator, self.block_size)

    def block_slots(self, block: int) -> slice:
        return slice(block * self.block_size, (block + 1) * self.block_size)

    def copy_block(self, src: int, dst: int) -> None:
        s, d = self.block_slots(src), self.block_slots(dst)
        for layer in range(len(self.k)):
            self.k[layer][:, d] = self.k[layer][:, s]
            self.v[layer][:, d] = self.v[layer][:, s]


class PagedKV:
    """A session's view of the pool, in the interface the model uses."""

    def __init__(self, pool: KVPool, table: BlockTable | None = None) -> None:
        self.pool = pool
        self.table = table if table is not None else pool.new_table()
        self._start = 0
        self._count = 0

    @property
    def length(self) -> int:
        return self.table.num_tokens

    def prepare(self, num_new: int) -> None:
        """Called once per forward pass, before any layer writes."""
        self._start = self.table.num_tokens
        self.table.grow(num_new, self.pool)
        self._count = num_new
        bs = self.pool.block_size
        blocks = torch.tensor(self.table.blocks, dtype=torch.long)
        everything = (blocks[:, None] * bs + torch.arange(bs)).reshape(-1)[: self.table.num_tokens]
        dev = self.pool.k[0].device
        self._read_slots = everything.to(dev)
        self._write_slots = self._read_slots[self._start:]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """Write the new tokens' k, v ([kv_heads, t, head_dim]) and return all of
        this session's keys and values, [kv_heads, S, head_dim]."""
        kp, vp = self.pool.k[layer], self.pool.v[layer]
        kp[:, self._write_slots] = k
        vp[:, self._write_slots] = v
        return kp[:, self._read_slots], vp[:, self._read_slots]

    def fork(self, num_tokens: int | None = None) -> PagedKV:
        return PagedKV(self.pool, self.table.fork(num_tokens))

    def free(self) -> None:
        self.table.free()


class ContiguousKV:
    """One sequence's cache as one growing tensor per layer: the reference for PagedKV."""

    def __init__(self, num_layers: int) -> None:
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def prepare(self, num_new: int) -> None:
        self._length += num_new

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = torch.cat((self.k[layer], k), dim=1)
            self.v[layer] = torch.cat((self.v[layer], v), dim=1)
        return self.k[layer], self.v[layer]
