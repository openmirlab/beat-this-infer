"""`BeatThisTracker` lifecycle contract (fake model layer, no real checkpoints).

Mirrors `rosvot-infer/tests/test_session_contract.py`'s shape: a call-counting
double stands in for `Audio2Beats` (the model-construction path `load()`
uses), proving `load()` is idempotent while ready and that two sequential
`infer()` calls reuse the same underlying model instance rather than
reloading it. `close()` is asserted idempotent and terminal, a failed
`load()` leaves `status == "failed"`, and `infer()`/`infer_file()` before
`load()` raise.
"""

import pytest

import beat_this_infer.inference as inference
from beat_this_infer.session import BeatThisTracker


class _FakeAudio2Beats:
    """Records construction kwargs and call count; `__call__` returns a fixed result."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.call_count = 0
        _FakeAudio2Beats.instances.append(self)

    def __call__(self, signal, sr):
        self.call_count += 1
        return ([0.5, 1.0], [0.5])


@pytest.fixture(autouse=True)
def _reset_fake_instances():
    _FakeAudio2Beats.instances = []
    yield
    _FakeAudio2Beats.instances = []


def test_infer_before_load_raises(monkeypatch):
    monkeypatch.setattr(inference, "Audio2Beats", _FakeAudio2Beats)
    tracker = BeatThisTracker(checkpoint="dummy", device="cpu")
    assert tracker.status == "new"
    with pytest.raises(RuntimeError, match="ready"):
        tracker.infer([0.0], 22050)
    with pytest.raises(RuntimeError, match="ready"):
        tracker.infer_file("nonexistent.wav")


def test_load_is_idempotent_and_two_infers_do_not_reload(monkeypatch):
    monkeypatch.setattr(inference, "Audio2Beats", _FakeAudio2Beats)
    tracker = BeatThisTracker(checkpoint="dummy", device="cpu")

    assert tracker.load() is tracker
    assert tracker.status == "ready"
    assert tracker.load() is tracker  # idempotent: reuses, does not rebuild
    assert len(_FakeAudio2Beats.instances) == 1

    tracker.infer([0.0, 0.1], 22050)
    tracker.infer([0.2, 0.3], 22050)

    # two sequential infer() calls must NOT have reloaded the model
    assert len(_FakeAudio2Beats.instances) == 1
    assert _FakeAudio2Beats.instances[0].call_count == 2


def test_release_then_reload_rebuilds(monkeypatch):
    monkeypatch.setattr(inference, "Audio2Beats", _FakeAudio2Beats)
    tracker = BeatThisTracker(checkpoint="dummy", device="cpu")
    tracker.load()
    assert len(_FakeAudio2Beats.instances) == 1

    tracker.release()
    assert tracker.status == "released"

    tracker.load()
    assert tracker.status == "ready"
    assert len(_FakeAudio2Beats.instances) == 2  # released -> reload rebuilds


def test_close_is_idempotent_and_terminal(monkeypatch):
    monkeypatch.setattr(inference, "Audio2Beats", _FakeAudio2Beats)
    tracker = BeatThisTracker(checkpoint="dummy", device="cpu")
    tracker.load()

    tracker.close()
    assert tracker.status == "closed"
    tracker.close()  # idempotent
    assert tracker.status == "closed"

    with pytest.raises(RuntimeError, match="closed"):
        tracker.load()
    with pytest.raises(RuntimeError, match="ready"):
        tracker.infer([0.0], 22050)


def test_context_manager_loads_and_closes(monkeypatch):
    monkeypatch.setattr(inference, "Audio2Beats", _FakeAudio2Beats)
    with BeatThisTracker(checkpoint="dummy", device="cpu") as tracker:
        assert tracker.status == "ready"
        tracker.infer([0.0], 22050)
    assert tracker.status == "closed"


def test_failed_load_leaves_status_failed(monkeypatch):
    def _raise(**kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(inference, "Audio2Beats", _raise)
    tracker = BeatThisTracker(checkpoint="dummy", device="cpu")

    with pytest.raises(ValueError, match="boom"):
        tracker.load()
    assert tracker.status == "failed"

    with pytest.raises(RuntimeError, match="ready"):
        tracker.infer([0.0], 22050)


def test_cache_info_reports_status_and_checkpoint_shortname():
    tracker = BeatThisTracker(checkpoint="final0", device="cpu")
    info = tracker.cache_info()
    assert info["status"] == "new"
    assert info["model_loaded"] is False
    assert info["checkpoint"] == "final0"
    assert len(info["checkpoint_sha256"]) == 64
    assert info["checkpoint_path"].endswith("final0.ckpt")
