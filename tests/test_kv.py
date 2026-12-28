"""The block allocator and block tables, without a model."""

import pytest
import torch

from forkpoint.kv import BlockAllocator, KVPool, OutOfBlocks


def pool(num_blocks=8, block_size=4):
    # 2 layers, 1 kv head, head_dim 2: enough to check what's stored where
    return KVPool(2, num_blocks, block_size, 1, 2, torch.float32)


def test_allocate_until_empty_then_free():
    a = BlockAllocator(3)
    got = [a.allocate() for _ in range(3)]
    assert got == [0, 1, 2] and a.num_free == 0
    with pytest.raises(OutOfBlocks):
        a.allocate()
    a.decref(1)
    assert a.allocate() == 1


def test_refcount_errors():
    a = BlockAllocator(2)
    b = a.allocate()
    a.incref(b)
    a.decref(b)
    a.decref(b)
    with pytest.raises(ValueError):
        a.decref(b)  # double free
    with pytest.raises(ValueError):
        a.incref(b)  # reviving a free block


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 8, 9, 31, 32])
def test_grow_takes_ceil_blocks(n):
    p = pool(num_blocks=8)
    t = p.new_table()
    for _ in range(n):
        t.grow(1, p)
    assert len(t.blocks) == -(-n // 4) and t.num_tokens == n
    p.allocator.check([t])
    blocks = len(t.blocks)
    t.free()
    t.grow(n, p)  # all at once takes the same
    assert len(t.blocks) == blocks
    p.allocator.check([t])


def test_grow_is_all_or_nothing():
    p = pool(num_blocks=2)
    t = p.new_table()
    t.grow(5, p)  # 2 blocks
    with pytest.raises(OutOfBlocks):
        t.grow(4, p)  # would need a third
    assert t.num_tokens == 5 and len(t.blocks) == 2
    t.grow(3, p)  # fills block 2 exactly: no new block
    assert t.num_tokens == 8
    p.allocator.check([t])


def test_fork_shares_blocks():
    p = pool()
    parent = p.new_table()
    parent.grow(10, p)  # blocks 0, 1, 2 (last holds 2 tokens)
    child = parent.fork(6)  # blocks 0, 1 (last holds 2 of 4)
    assert child.blocks == parent.blocks[:2] and child.num_tokens == 6
    assert [p.allocator.refcount[b] for b in parent.blocks] == [2, 2, 1]
    p.allocator.check([parent, child])
    whole = parent.fork()
    assert whole.blocks == parent.blocks and whole.num_tokens == 10
    p.allocator.check([parent, child, whole])
    with pytest.raises(ValueError):
        parent.fork(11)


def test_copy_on_write_keeps_the_other_side_intact():
    p = pool()
    parent = p.new_table()
    parent.grow(6, p)  # blocks 0 (full), 1 (2 of 4)
    for layer in range(2):
        p.k[layer][:, p.block_slots(parent.blocks[1])] = 7.0
    child = parent.fork(6)
    shared = parent.blocks[1]
    child.grow(1, p)  # writes into the shared partial block: must copy it
    assert child.blocks[0] == parent.blocks[0]  # full block still shared
    assert child.blocks[1] != shared and parent.blocks[1] == shared
    assert p.allocator.refcount[shared] == 1
    assert all(bool((p.k[layer][:, p.block_slots(child.blocks[1])] == 7.0).all())
               for layer in range(2))
    p.allocator.check([parent, child])


def test_fork_at_block_boundary_needs_no_copy():
    p = pool()
    parent = p.new_table()
    parent.grow(8, p)
    child = parent.fork(4)
    child.grow(1, p)
    assert child.blocks[0] == parent.blocks[0] and len(child.blocks) == 2
    assert child.blocks[1] not in parent.blocks
    p.allocator.check([parent, child])


def test_copy_on_write_counts_toward_the_limit():
    p = pool(num_blocks=2)
    parent = p.new_table()
    parent.grow(2, p)  # 1 block, partial
    child = parent.fork()
    assert child.blocks_needed(1) == 1  # the copy
    child.grow(1, p)
    other = parent.fork()
    with pytest.raises(OutOfBlocks):
        other.grow(1, p)  # no block left for its copy
    assert other.num_tokens == 2  # unchanged by the failed grow
    p.allocator.check([parent, child, other])


def test_free_returns_only_unshared_blocks():
    p = pool()
    parent = p.new_table()
    parent.grow(12, p)
    child = parent.fork(8)
    parent.free()
    assert p.allocator.num_free == 8 - 2  # child still holds two blocks
    p.allocator.check([child])
    child.free()
    assert p.allocator.num_free == 8
    p.allocator.check([])
