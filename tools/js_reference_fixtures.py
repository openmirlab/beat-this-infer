"""Write local PCM/reference data for end-to-end JS parity without export rewrites.

Reads the committed original generated groove and separately loaded native models.
Writes only the requested JSON outside the source tree; no runtime dependency.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from beat_this_infer.download import ensure_checkpoint
from beat_this_infer.inference import Audio2Frames
from beat_this_infer.model.postprocessor import Postprocessor

ROOT = Path(__file__).resolve().parents[1]


def write_dbn_fixture(output, cases, environment):
    """Retain only short logit/reference arrays, never PCM, for offline JS tests."""
    fixture = {
        "source": "fresh unpatched Audio2Frames + Postprocessor(type='dbn') through native bar_tracking",
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "native_source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                ROOT / "src/beat_this_infer/inference.py",
                ROOT / "src/beat_this_infer/model/postprocessor.py",
                *sorted((ROOT / "src/beat_this_infer/bar_tracking").glob("*.py")),
            ]
        },
        "fixture": "tests/fixtures/beat_this_real/groove.wav; original generated MIT fixture; tiled to 6/12/36 seconds",
        "regenerate": "uv run --project . python tools/js_reference_fixtures.py /tmp/beat-fixtures.json --dbn-fixture js/tests/fixtures/beat-this-native-dbn.json",
        "environment": environment,
        "cases": [
            {
                "name": case["name"], "profile": profile, "input_sha256": case["input_sha256"],
                "beat": result["beatLogits"], "downbeat": result["downbeatLogits"],
                "beats": result["dbn"]["beats"], "downbeats": result["dbn"]["downbeats"],
            }
            for case in cases if case["samples"] <= 36 * 22050
            for profile, result in case["models"].items()
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--long-seconds", type=int, help="also verify a longer repeated groove (e.g. 300)")
    parser.add_argument("--dbn-fixture", type=Path, help="also retain short logits/native DBN times without PCM")
    args = parser.parse_args()
    if args.long_seconds is not None and args.long_seconds <= 0:
        parser.error("--long-seconds must be positive")
    torch.set_num_threads(2)
    original, rate = sf.read(ROOT / "tests/fixtures/beat_this_real/groove.wav", dtype="float32")
    assert rate == 22050 and original.ndim == 1
    cases = []
    for seconds in dict.fromkeys((6, 12, 36, *((args.long_seconds,) if args.long_seconds else ()))):
        audio = np.tile(original, 1 + (rate * seconds) // len(original))[: rate * seconds].copy()
        cases.append(
            {
                "name": f"groove-{seconds}s",
                "samples": len(audio),
                "audio": base64.b64encode(audio.astype("<f4").tobytes()).decode(),
                "input_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
                "models": {},
            }
        )
    picker = Postprocessor(type="minimal", fps=50)
    dbn = Postprocessor(type="dbn", fps=50)
    for profile in ("small0", "final0"):
        pipeline = Audio2Frames(str(ensure_checkpoint(profile)), device="cpu", float16=False)
        for case in cases:
            audio = np.frombuffer(base64.b64decode(case["audio"]), dtype="<f4").copy()
            # Native frontend, original model, native split/keep_first aggregation.
            with torch.inference_mode():
                beat, downbeat = pipeline(audio, rate)
                beats, downbeats = picker(beat.unsqueeze(0), downbeat.unsqueeze(0))
                dbn_beats, dbn_downbeats = dbn(beat.unsqueeze(0), downbeat.unsqueeze(0))
            case["models"][profile] = {
                "beatLogits": beat.numpy().tolist(),
                "downbeatLogits": downbeat.numpy().tolist(),
                "beats": beats[0].tolist(),
                "downbeats": downbeats[0].tolist(),
                "dbn": {"beats": dbn_beats[0].tolist(), "downbeats": dbn_downbeats[0].tolist()},
            }
            assert len(beats[0]) > 0
        del pipeline
    environment = {"torch": torch.__version__, "numpy": np.__version__, "device": "cpu", "threads": 2}
    if args.dbn_fixture:
        write_dbn_fixture(args.dbn_fixture, cases, environment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "sampleRate": rate,
                "reference": "fresh unpatched Audio2Frames + native minimal and bar_tracking DBN",
                "environment": environment,
                "cases": cases,
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    print(f"Wrote {len(cases)} PCM cases with both native profiles to {args.output}")


if __name__ == "__main__":
    main()
