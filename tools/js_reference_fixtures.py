"""Write local PCM/reference data for end-to-end JS parity without export rewrites.

Reads the committed original generated groove and separately loaded native models.
Writes only the requested JSON outside the source tree; no runtime dependency.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from beat_this_infer.download import ensure_checkpoint
from beat_this_infer.inference import Audio2Frames
from beat_this_infer.model.postprocessor import Postprocessor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    original, rate = sf.read(ROOT / "tests/fixtures/beat_this_real/groove.wav", dtype="float32")
    assert rate == 22050 and original.ndim == 1
    cases = []
    for seconds in (6, 12, 36):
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
    for profile in ("small0", "final0"):
        pipeline = Audio2Frames(str(ensure_checkpoint(profile)), device="cpu", float16=False)
        for case in cases:
            audio = np.frombuffer(base64.b64decode(case["audio"]), dtype="<f4").copy()
            # Native frontend, original model, native split/keep_first aggregation.
            with torch.inference_mode():
                beat, downbeat = pipeline(audio, rate)
                beats, downbeats = picker(beat.unsqueeze(0), downbeat.unsqueeze(0))
            case["models"][profile] = {
                "beatLogits": beat.numpy().tolist(),
                "downbeatLogits": downbeat.numpy().tolist(),
                "beats": beats[0].tolist(),
                "downbeats": downbeats[0].tolist(),
            }
            assert len(beats[0]) > 0
        del pipeline
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"sampleRate": rate, "reference": "fresh unpatched Audio2Frames + native minimal picker", "cases": cases},
            separators=(",", ":"),
        )
        + "\n"
    )
    print(f"Wrote {len(cases)} PCM cases with both native profiles to {args.output}")


if __name__ == "__main__":
    main()
