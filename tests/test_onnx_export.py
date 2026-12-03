"""Repository-only ONNX parity and publication-failure regression checks.

The real-profile tests are opt-in (weights marker); ordinary tests exercise the
transaction and gates without checkpoints. ONNX packages remain an optional extra.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "beat_this_export_onnx", ROOT / "tools/export_onnx.py"
)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def test_failed_second_profile_publishes_no_partial_directory(tmp_path, monkeypatch):
    target = tmp_path / "new-export"
    monkeypatch.setattr(exporter, "fixture_spectrograms", lambda _: [])

    def export_profile(name, staging, _fixtures):
        (staging / f"beat_this_{name}.onnx").write_bytes(b"unverified graph")
        if name == "final0":
            raise exporter.VerificationError("deliberately failed final0 parity")
        return {"profile": name}

    monkeypatch.setattr(exporter, "export_one", export_profile)
    with pytest.raises(exporter.VerificationError, match="final0 parity"):
        exporter.export_models(target, ["small0", "final0"])
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_existing_output_is_preserved_without_exporting(tmp_path, monkeypatch):
    target = tmp_path / "previous-export"
    target.mkdir()
    original = target / "beat_this_small0.onnx"
    original.write_bytes(b"already accepted original")
    monkeypatch.setattr(
        exporter, "fixture_spectrograms", lambda _: pytest.fail("old export must be immutable")
    )
    with pytest.raises(FileExistsError, match="refusing to replace"):
        exporter.export_models(target, ["small0"])
    assert original.read_bytes() == b"already accepted original"
    assert list(target.iterdir()) == [original]


def test_peak_time_change_fails_even_when_logits_are_within_tolerance():
    beat = torch.tensor([[-1.0, -1.0, 0.00005, -0.00005, -1.0, -1.0, -1.0, -1.0]])
    downbeat = torch.full_like(beat, -2)
    shifted = beat.numpy().copy()
    shifted[0, 2], shifted[0, 3] = -0.00005, 0.00005
    assert np.abs(beat.numpy() - shifted).max() < exporter.MAX_LOGIT_DIFFERENCE
    with pytest.raises(exporter.VerificationError, match="peak-picked times differ"):
        exporter.compare_outputs((beat, downbeat), [shifted, downbeat.numpy()], (1, 8, 128))


def test_wrong_logits_fail_before_publication():
    beat = torch.tensor([[-1.0, 2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]])
    downbeat = torch.full_like(beat, -2)
    with pytest.raises(exporter.VerificationError, match="max logit difference"):
        exporter.compare_outputs(
            (beat, downbeat), [beat.numpy() + 0.1, downbeat.numpy()], (1, 8, 128)
        )


def test_empty_beats_are_not_parity_evidence():
    beat = torch.full((1, 20), -3.0)
    with pytest.raises(exporter.VerificationError, match="nonempty beat"):
        exporter.compare_outputs((beat, beat), [beat.numpy(), beat.numpy()], (1, 20, 128))


def test_export_shape_rewrite_is_local_and_arithmetic_preserving():
    from beat_this_infer.model.beat_tracker import BeatThis, PartialFTTransformer

    reference = BeatThis(transformer_dim=32, head_dim=8, stem_dim=8, n_layers=1).eval()
    import copy

    converted = copy.deepcopy(reference)
    original_method = PartialFTTransformer.forward
    modules = exporter.prepare_export_copy(converted)
    assert len(modules) == 3
    assert PartialFTTransformer.forward is original_method
    assert all(
        module.forward.__func__ is original_method
        for module in reference.modules()
        if isinstance(module, PartialFTTransformer)
    )
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.no_grad():
            spect = torch.randn(2, 100, 128, generator=torch.Generator().manual_seed(44))
            expected, actual = reference(spect), converted(spect)
        for name in ("beat", "downbeat"):
            assert torch.equal(expected[name], actual[name])
    finally:
        torch.set_num_threads(old_threads)


def test_onnx_dependencies_are_not_runtime_dependencies():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert not any(
        dep.lower().startswith(("onnx", "onnxruntime")) for dep in project["dependencies"]
    )


@pytest.fixture(scope="module")
def real_exports(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    target = tmp_path_factory.mktemp("onnx") / "verified"
    report = exporter.export_models(target, ["small0", "final0"], threads=2)
    return target, report


@pytest.mark.weights
@pytest.mark.parametrize("name", ["small0", "final0"])
def test_onnx_matches_fresh_unpatched_pytorch_at_different_lengths(name, real_exports):
    import onnxruntime as ort

    from beat_this_infer.download import ensure_checkpoint
    from beat_this_infer.inference import load_model
    from beat_this_infer.model.postprocessor import Postprocessor

    directory, report = real_exports
    model = load_model(str(ensure_checkpoint(name)), "cpu")  # fresh, never export-patched
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(directory / f"beat_this_{name}.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    picker = Postprocessor(type="minimal", fps=50)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        for _, spect in exporter.fixture_spectrograms(exporter.DEFAULT_FIXTURE):
            with torch.no_grad():
                ref = model(spect)
            got = session.run(None, {"spect": spect.numpy()})
            assert [out.name for out in session.get_outputs()] == ["beat", "downbeat"]
            for expected, actual in zip([ref["beat"], ref["downbeat"]], got):
                assert actual.shape == tuple(spect.shape[:2])
                assert actual.dtype == np.float32 and np.isfinite(actual).all()
                assert np.max(np.abs(expected.numpy() - actual)) <= 1e-3
            expected_times = picker(ref["beat"], ref["downbeat"])
            actual_times = picker(*(torch.from_numpy(a) for a in got))
            for expected, actual in zip(expected_times, actual_times):
                for a, b in zip(expected, actual):
                    np.testing.assert_array_equal(a, b)
            assert all(len(times) for times in expected_times[0])
    finally:
        torch.set_num_threads(old_threads)
    persisted = json.loads((directory / "verification.json").read_text())
    assert persisted == report
