"""Export verified Beat This! browser graphs without altering the PyTorch pipeline.

Owns the repository-only export transaction and parity gate. Reads: the package's
checkpoint resolver/loader, log-mel frontend and minimal postprocessor; optional
onnx/onnxruntime tool dependencies. Runtime package modules are never patched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from types import MethodType

import numpy as np
import soundfile as sf
import torch
from einops import rearrange

from beat_this_infer.checkpoints import checkpoint_artifact
from beat_this_infer.download import ensure_checkpoint, verify_checksum
from beat_this_infer.inference import load_model
from beat_this_infer.model.beat_tracker import PartialFTTransformer
from beat_this_infer.model.postprocessor import Postprocessor
from beat_this_infer.preprocessing import LogMelSpect

UPSTREAM_REVISION = "b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c"
MAX_LOGIT_DIFFERENCE = 1e-3
OPSET = 17
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "beat_this_real" / "groove.wav"


class VerificationError(RuntimeError):
    """The exported graph does not preserve the reference's public contract."""


class Logits(torch.nn.Module):
    """Expose beat and downbeat tensors in the stable browser output order."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, spect: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(spect)
        return outputs["beat"], outputs["downbeat"]


def _dynamic_partial_forward(self, x):
    """Verbatim PartialFTTransformer.forward except traceable batch-size access."""
    b = x.shape[0]
    # frequency directed partial transformer
    x = rearrange(x, "b c f t -> (b t) f c")
    x = x + self.attnF(x)
    x = x + self.ffF(x)
    # time directed partial transformer
    x = rearrange(x, "(b t) f c ->(b f) t c", b=b)
    x = x + self.attnT(x)
    x = x + self.ffT(x)
    x = rearrange(x, "(b f) t c -> b c f t", b=b)
    return x


def prepare_export_copy(model: torch.nn.Module) -> list[str]:
    """Bind a shape-only rewrite on this instance; never mutate the module class."""
    rewritten = []
    for name, module in model.named_modules():
        if isinstance(module, PartialFTTransformer):
            module.forward = MethodType(_dynamic_partial_forward, module)
            rewritten.append(name)
    return rewritten


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_spectrograms(audio_path: Path) -> list[tuple[str, torch.Tensor]]:
    """Reuse the generated groove at two lengths and with a dynamic batch of two."""
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    if sample_rate != 22050 or audio.ndim != 1 or len(audio) < 22050 * 6:
        raise ValueError("verification audio must be mono 22050 Hz and at least six seconds")
    if not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("verification audio must contain finite, nonzero samples")
    frontend = LogMelSpect(device="cpu")
    with torch.no_grad():
        full = frontend(torch.from_numpy(audio)).unsqueeze(0)
        short = frontend(torch.from_numpy(audio[: 22050 * 6])).unsqueeze(0)
    return [
        ("full_groove", full),
        ("six_second_groove", short),
        ("two_grooves", torch.cat([short, short], dim=0)),
    ]


def compare_outputs(
    expected: tuple[torch.Tensor, torch.Tensor],
    actual: list[np.ndarray],
    shape: tuple[int, ...],
) -> dict:
    """Gate logits AND minimal beat/downbeat times using the unchanged decoder."""
    if len(actual) != 2:
        raise VerificationError("expected beat then downbeat outputs")
    worst = 0.0
    for name, reference, converted in zip(("beat", "downbeat"), expected, actual):
        ref = reference.detach().cpu().numpy()
        if converted.shape != shape[:2] or ref.shape != shape[:2]:
            raise VerificationError(f"{name}: output shape does not match batch/frame input")
        if converted.dtype != np.float32 or not np.isfinite(converted).all():
            raise VerificationError(f"{name}: output must be finite float32")
        difference = float(np.max(np.abs(ref - converted)))
        if not np.isfinite(difference) or difference > MAX_LOGIT_DIFFERENCE:
            raise VerificationError(
                f"{name}: max logit difference {difference} exceeds {MAX_LOGIT_DIFFERENCE}"
            )
        worst = max(worst, difference)
    picker = Postprocessor(type="minimal", fps=50)
    reference_times = picker(*expected)
    converted_times = picker(*(torch.from_numpy(a) for a in actual))
    for label, reference, converted in zip(
        ("beats", "downbeats"), reference_times, converted_times
    ):
        for ref, got in zip(reference, converted):
            if not np.array_equal(ref, got):
                raise VerificationError(f"{label}: peak-picked times differ")
    counts = [len(times) for times in reference_times[0]]
    if not all(counts):
        raise VerificationError("each verification fixture must produce nonempty beat times")
    return {
        "max_abs_logit_difference": worst,
        "beat_counts": counts,
        "downbeat_counts": [len(times) for times in reference_times[1]],
        "beat_times_identical": True,
        "downbeat_times_identical": True,
    }


def verify_graph(
    path: Path, reference: Logits, fixtures: list[tuple[str, torch.Tensor]]
) -> list[dict]:
    import onnx
    import onnxruntime as ort

    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    if graph.opset_import[0].version != OPSET:
        raise VerificationError("graph must use opset 17")
    inputs = graph.graph.input
    if len(inputs) != 1 or inputs[0].name != "spect":
        raise VerificationError("graph must expose the spect input")
    dims = inputs[0].type.tensor_type.shape.dim
    if len(dims) != 3 or not dims[0].dim_param or not dims[1].dim_param or dims[2].dim_value != 128:
        raise VerificationError("spect must have dynamic batch/frames and 128 mel bins")
    if [output.name for output in graph.graph.output] != ["beat", "downbeat"]:
        raise VerificationError("graph outputs must be beat then downbeat")
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    measurements = []
    for name, spect in fixtures:
        with torch.no_grad():
            expected = reference(spect)
        start = time.perf_counter()
        actual = session.run(None, {"spect": spect.numpy()})
        seconds = time.perf_counter() - start
        result = compare_outputs(expected, actual, tuple(spect.shape))
        measurements.append(
            {
                "fixture": name,
                "input_shape": list(spect.shape),
                "spect_sha256": hashlib.sha256(spect.numpy().tobytes()).hexdigest(),
                "onnx_seconds": seconds,
                **result,
            }
        )
    return measurements


def export_one(name: str, staging: Path, fixtures: list[tuple[str, torch.Tensor]]) -> dict:
    import onnx
    import onnxruntime

    artifact = checkpoint_artifact(name)
    checkpoint = ensure_checkpoint(name)
    # Even the explicit environment override must match this named profile.
    verify_checksum(checkpoint, artifact["sha256"], f"export checkpoint {name!r}")
    export_model = Logits(load_model(str(checkpoint), "cpu")).eval()
    rewritten = prepare_export_copy(export_model)
    reference = Logits(load_model(str(checkpoint), "cpu")).eval()
    path = staging / f"beat_this_{name}.onnx"
    generator = torch.Generator().manual_seed(20261203)
    example = torch.randn(1, 1500, 128, generator=generator)
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            (example,),
            str(path),
            input_names=["spect"],
            output_names=["beat", "downbeat"],
            dynamic_axes={
                "spect": {0: "batch", 1: "time"},
                "beat": {0: "batch", 1: "time"},
                "downbeat": {0: "batch", 1: "time"},
            },
            opset_version=OPSET,
            dynamo=False,
        )
    # A multi-file graph needs a bundle publication protocol; fail closed here.
    if (
        set(staging.iterdir())
        - {path}
        - {staging / "beat_this_small0.onnx", staging / "beat_this_final0.onnx"}
    ):
        raise VerificationError("unexpected export sidecars; refusing partial publication")
    comparisons = verify_graph(path, reference, fixtures)
    return {
        "profile": name,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "checkpoint": artifact,
        "checkpoint_sha256": sha256(checkpoint),
        "comparisons": comparisons,
        "op_rewrites": [
            {
                "modules": rewritten,
                "change": "PartialFTTransformer.forward: b=len(x) -> b=x.shape[0]",
                "reason": "Legacy tracing freezes len(x); tensor shape access preserves dynamic batch without changing arithmetic.",
            }
        ],
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
    }


def export_models(
    output_dir: Path, names: list[str], audio_path: Path = DEFAULT_FIXTURE, threads: int = 2
) -> dict:
    """Publish a new directory atomically only after every profile passes.

    Existing output directories are immutable: choose a new path for a new export.
    A failed export leaves no accepted output directory and never replaces old data.
    """
    if (
        not names
        or len(set(names)) != len(names)
        or any(n not in {"small0", "final0"} for n in names)
    ):
        raise ValueError("select small0 and/or final0 exactly once")
    if threads < 1:
        raise ValueError("threads must be positive")
    output_dir = Path(output_dir).absolute()
    if output_dir.exists():
        raise FileExistsError(f"refusing to replace existing export directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        fixtures = fixture_spectrograms(audio_path)
        with tempfile.TemporaryDirectory(
            prefix=f".{output_dir.name}-", dir=output_dir.parent
        ) as tmp:
            staging = Path(tmp)
            results = [export_one(name, staging, fixtures) for name in names]
            revision = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
                ).strip()
            )
            report = {
                "upstream": "https://github.com/CPJKU/beat_this",
                "upstream_revision": UPSTREAM_REVISION,
                "infer_revision": revision,
                "infer_worktree_dirty": dirty,
                "python": platform.python_version(),
                "threads": threads,
                "dependencies": {
                    name: version(name)
                    for name in (
                        "numpy",
                        "torchaudio",
                        "einops",
                        "rotary-embedding-torch",
                        "soundfile",
                    )
                },
                "max_abs_logit_difference_limit": MAX_LOGIT_DIFFERENCE,
                "opset": OPSET,
                "dynamo": False,
                "input": {"name": "spect", "dtype": "float32", "shape": ["batch", "frames", 128]},
                "outputs": ["beat", "downbeat"],
                "frontend": "consumer-owned LogMelSpect, mono22050Hz, hop441, n_fft1024,128Slaney bins, magnitude, log1p(1000*x)",
                "peak_picking": "unchanged Postprocessor(type='minimal', fps=50)",
                "fixture_audio_sha256": sha256(audio_path),
                "models": results,
            }
            (staging / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
            os.rename(staging, output_dir)
            return report
    finally:
        torch.set_num_threads(previous_threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("names", nargs="*", default=["small0", "final0"])
    parser.add_argument("--audio", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    report = export_models(args.output_dir, args.names, args.audio, args.threads)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
