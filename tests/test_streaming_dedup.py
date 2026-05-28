"""Streaming delta/dedup + finalize logic, against the FakeEngine (no GPU)."""

import numpy as np
from tests.conftest import FakeEngine

from nemotron_asr_server.streaming import StreamingSession, text_delta


def test_text_delta_appends():
    assert text_delta("hello", "hello world") == " world"


def test_text_delta_identical_is_empty():
    assert text_delta("hello", "hello") == ""


def test_text_delta_correction_emits_changed_tail():
    # hypothesis revised "color" -> "colour": common prefix "colo", tail "ur"
    assert text_delta("color", "colour") == "ur"


def test_text_delta_from_empty():
    assert text_delta("", "hi") == "hi"


def test_feed_emits_incremental_deltas_without_duplication():
    eng = FakeEngine(script=["one", "two", "three"], samples_per_chunk=100)
    session = StreamingSession(eng)

    deltas = []
    for _ in range(3):
        for upd in session.feed(np.ones(100, dtype=np.float32)):
            deltas.append(upd.delta)
            # cumulative text always extends what we emitted before
            assert upd.text.endswith(upd.delta)

    # Concatenated deltas reconstruct the full transcript exactly once.
    assert "".join(deltas).strip() == "one two three"


def test_partial_chunk_is_buffered_until_full():
    eng = FakeEngine(samples_per_chunk=100)
    session = StreamingSession(eng)
    assert session.feed(np.ones(40, dtype=np.float32)) == []  # not enough for a step
    updates = session.feed(np.ones(80, dtype=np.float32))     # now 120 >= 100
    assert len(updates) == 1


def test_finalize_marks_final_and_flushes_remaining():
    eng = FakeEngine(script=["alpha", "beta", "gamma"], samples_per_chunk=100)
    session = StreamingSession(eng)
    session.feed(np.ones(100, dtype=np.float32))  # emits "alpha"
    final = session.finalize()
    assert final.is_final is True
    assert final.text == "alpha beta gamma"


def test_two_sessions_interleave_without_crosstalk():
    # Distinct scripts; feed both sessions in an interleaved order and confirm each
    # produces only its own transcript (independent per-stream state).
    eng_a = FakeEngine(script=["alpha", "alpha2", "alpha3"], samples_per_chunk=100)
    eng_b = FakeEngine(script=["beta", "beta2", "beta3"], samples_per_chunk=100)
    a = StreamingSession(eng_a)
    b = StreamingSession(eng_b)
    block = np.ones(100, dtype=np.float32)
    for _ in range(3):
        a.feed(block)
        b.feed(block)
    fa = a.finalize()
    fb = b.finalize()
    assert fa.text == "alpha alpha2 alpha3"
    assert fb.text == "beta beta2 beta3"


def test_feed_after_finalize_raises():
    import pytest

    eng = FakeEngine(samples_per_chunk=100)
    session = StreamingSession(eng)
    session.finalize()
    with pytest.raises(RuntimeError):
        session.feed(np.ones(100, dtype=np.float32))
