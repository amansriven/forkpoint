"""The token log's file format: whatever a crash leaves at the end is dropped
whole, damage anywhere else is refused, and recovery can itself be cut short."""

import errno
import os

import pytest

from forkpoint import tokenlog
from forkpoint.server import recover
from forkpoint.tokenlog import LogCorrupt, LogFailed, TokenLog, read_log

ID = {"model": "m", "dtype": "float32"}
SETTINGS = {"seed": 1, "temperature": 0.5, "top_k": 0, "top_p": 1.0}


def write_some(path, sync="fsync"):
    """A log with one commit of each kind; returns the offset where each ends."""
    log = TokenLog(path, ID, sync)
    ends = [log._end]
    commits = [
        [(tokenlog.CREATE, {"id": "a", "settings": SETTINGS}, [5, 6, 7])],
        [(tokenlog.CREATE, {"id": "b", "settings": SETTINGS}, [2**32 - 1])],
        [(tokenlog.TOKENS, {"ids": ["a", "b"]}, [10, 20])],
        [(tokenlog.FORK, {"id": "c", "parent": "a", "at": 2, "prompt_len": 2, "settings": SETTINGS}, [])],
        [(tokenlog.APPEND, {"id": "a"}, [8, 9]), (tokenlog.TOKENS, {"ids": ["c"]}, [30])],
        [(tokenlog.DELETE, {"id": "b"}, [])],
    ]
    for records in commits:
        for r in records:
            log.add(*r)
        log.commit()
        ends.append(log._end)
    log.close()
    return ends


def tokens(path):
    return {s.id: s.tokens for s in recover(read_log(path)[2]).values()}


STATES = [
    {},
    {"a": [5, 6, 7]},
    {"a": [5, 6, 7], "b": [2**32 - 1]},
    {"a": [5, 6, 7, 10], "b": [2**32 - 1, 20]},
    {"a": [5, 6, 7, 10], "b": [2**32 - 1, 20], "c": [5, 6]},
    {"a": [5, 6, 7, 10, 8, 9], "b": [2**32 - 1, 20], "c": [5, 6, 30]},
    {"a": [5, 6, 7, 10, 8, 9], "c": [5, 6, 30]},
]


@pytest.mark.parametrize("sync", ["full", "fsync"])
def test_round_trip(tmp_path, sync):
    write_some(tmp_path / "log", sync)
    assert tokens(tmp_path / "log") == STATES[-1]
    c = recover(read_log(tmp_path / "log")[2])["c"]
    assert c.prompt_len == 2 and c.settings.model_dump() == SETTINGS


def test_cut_at_every_byte(tmp_path):
    """Wherever a crash cuts the file, recovery gives the state after some
    whole number of commits, and the log goes on from there."""
    path = tmp_path / "log"
    ends = write_some(path)
    data = path.read_bytes()
    for cut in range(ends[0], len(data) + 1):
        path.write_bytes(data[:cut])
        whole = sum(e <= cut for e in ends) - 1
        assert tokens(path) == STATES[whole], cut
        log = TokenLog(path, ID, "fsync")
        assert log.torn_bytes == cut - ends[whole]
        log.add(tokenlog.CREATE, {"id": "new", "settings": SETTINGS}, [1])
        log.commit()
        log.close()
        assert tokens(path) == {**STATES[whole], "new": [1]}


def test_bad_tail_is_dropped(tmp_path):
    """After a power cut the last frame can have the right length and the wrong
    bytes: zeros, or some sectors written and others not."""
    path = tmp_path / "log"
    ends = write_some(path)
    data = path.read_bytes()
    for at in range(ends[-2], ends[-1]):
        path.write_bytes(data[:at] + bytes([data[at] ^ 0x40]) + data[at + 1:])
        assert tokens(path) == STATES[-2], at
        path.write_bytes(data[:at] + bytes(ends[-1] - at + 4096))
        assert tokens(path) in STATES[-2:], at  # the byte itself may have been zero


def test_damage_before_valid_frames_is_refused(tmp_path):
    """Cutting the log there would silently lose acknowledged tokens."""
    path = tmp_path / "log"
    ends = write_some(path)
    data = path.read_bytes()
    for at in range(0, ends[-2]):
        path.write_bytes(data[:at] + bytes([data[at] ^ 0x40]) + data[at + 1:])
        with pytest.raises(LogCorrupt):
            read_log(path)
        with pytest.raises(LogCorrupt):
            TokenLog(path, ID, "fsync")
        assert len(path.read_bytes()) == len(data)  # and the file is left alone


def test_text_that_looks_like_a_frame(tmp_path):
    """A prompt holding another log's bytes, torn, isn't taken for a valid frame."""
    write_some(tmp_path / "other")
    raw = (tmp_path / "other").read_bytes()
    ids = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw) - 3, 4)]
    log = TokenLog(tmp_path / "log", ID, "fsync")
    log.add(tokenlog.CREATE, {"id": "x", "settings": SETTINGS}, ids)
    log.commit()
    assert tokens(tmp_path / "log") == {"x": ids}
    os.ftruncate(log._fd, log._end - 1)
    assert tokens(tmp_path / "log") == {}


def test_recovery_cut_short(tmp_path, monkeypatch):
    """A crash at any step of opening leaves a file that opens to the same state."""
    path = tmp_path / "log"
    ends = write_some(path)
    data = path.read_bytes()[:-3]

    class Crash(BaseException):
        pass

    def crash(*a):
        raise Crash

    for name in ("ftruncate", "fstat", "open"):
        path.write_bytes(data)
        with monkeypatch.context() as m:
            m.setattr(tokenlog.os, name, crash)
            with pytest.raises(Crash):
                TokenLog(path, ID, "fsync")
        assert tokens(path) == STATES[-2]
    with monkeypatch.context() as m:  # after the truncate, before its sync
        m.setitem(tokenlog.SYNCS, "fsync", crash)
        with pytest.raises(Crash):
            TokenLog(path, ID, "fsync")
    assert path.stat().st_size == ends[-2] and tokens(path) == STATES[-2]
    # A brand new log, cut short before its rename: it starts over.
    with monkeypatch.context() as m:
        m.setattr(tokenlog.os, "replace", crash)
        with pytest.raises(Crash):
            TokenLog(tmp_path / "fresh", ID, "fsync")
    assert not (tmp_path / "fresh").exists()
    TokenLog(tmp_path / "fresh", ID, "fsync").close()


def test_a_failed_sync_is_final(tmp_path, monkeypatch):
    fail = []

    def sync(fd):
        if fail:
            raise OSError(errno.EIO, "I/O error")

    monkeypatch.setitem(tokenlog.SYNCS, "fsync", sync)
    log = TokenLog(tmp_path / "log", ID, "fsync")
    log.add(tokenlog.CREATE, {"id": "a", "settings": SETTINGS}, [1])
    fail.append(1)
    with pytest.raises(LogFailed):
        log.commit()
    fail.clear()  # the next sync would claim success; the data may be gone
    with pytest.raises(LogFailed):
        log.commit()


def test_a_log_belongs_to_one_model(tmp_path):
    write_some(tmp_path / "log")
    with pytest.raises(ValueError, match="belongs to"):
        TokenLog(tmp_path / "log", {**ID, "dtype": "bfloat16"}, "fsync")


def test_one_commit_is_one_sync(tmp_path, monkeypatch):
    syncs = []
    monkeypatch.setitem(tokenlog.SYNCS, "fsync", syncs.append)
    log = TokenLog(tmp_path / "log", ID, "fsync")
    syncs.clear()
    for sid in range(32):
        log.add(tokenlog.APPEND, {"id": sid}, [1, 2])
    log.commit()
    log.commit()  # nothing new: no sync
    assert len(syncs) == 1 and log.commits == 1
