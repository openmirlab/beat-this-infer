# Beat This! browser JavaScript entry

This directory is a native ES module: no build step and no published npm package.
It owns the 22050 Hz PCM-to-log-mel frontend, chunking, verified ONNX loading and
minimal peak picking. The host owns file decoding, downmixing, resampling and its
ONNX Runtime installation. Python's native DBN default remains unchanged; this
entry does **not** implement DBN and can produce different bar/downbeat positions.

## Install from source

```sh
git clone https://github.com/openmirlab/beat-this-infer.git
# For a reproducible application, check out your reviewed full source commit:
git -C beat-this-infer checkout <reviewed-full-source-commit>
mkdir -p public/vendor/beat-this
cp beat-this-infer/js/*.js beat-this-infer/js/*.d.ts \
  beat-this-infer/js/THIRD_PARTY_NOTICES.md public/vendor/beat-this/
```

Replace the commit placeholder with the source revision you reviewed. Copy the
whole set of `.js` files together: `index.js` imports its sibling modules. Retain
`THIRD_PARTY_NOTICES.md` and the repository MIT LICENSE with redistributed code.
The JS source is repository-only and is not installed by the Python wheel.

Install the caller's runtime (tested with `onnxruntime-web@1.23.2`):

```sh
npm install onnxruntime-web@1.23.2
mkdir -p public/vendor/ort
cp node_modules/onnxruntime-web/dist/ort.wasm.min.mjs public/vendor/ort/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.{mjs,wasm} public/vendor/ort/
```

Serve `public/` over HTTPS or localhost, with `.wasm` served as
`application/wasm`. Keep the runtime entry and its WASM assets from the same
version. A bundler may import `onnxruntime-web/wasm` instead; it must still serve
that version's WASM assets. No Python process is needed in the browser.

## Use

```js
import * as ort from '/vendor/ort/ort.wasm.min.mjs';
import { createBeatThis, MODELS, SAMPLE_RATE } from '/vendor/beat-this/index.js';

ort.env.wasm.wasmPaths = '/vendor/ort/';
ort.env.wasm.numThreads = 1; // Also works without cross-origin isolation.
const tracker = createBeatThis({ ort, model: 'small0' });

// Decode, downmix and resample upstream; preserve this buffer until analyze ends.
// pcm22050 is a nonempty Float32Array of finite mono samples at SAMPLE_RATE=22050.
async function analyzeTrack(pcm22050, signal) {
  const result = await tracker.analyze(pcm22050, {
    signal,
    onProgress: ({ stage, fraction }) => console.log(stage, fraction),
  });
  console.log(result.beats, result.downbeats); // Seconds, native minimal picker.
  console.log(result.beatLogits, result.downbeatLogits); // One value per 50 Hz frame.
  return result;
}

// Reuse tracker for subsequent tracks. When idle, release its ORT session:
await tracker.dispose();
// A later analyze call downloads/verifies and creates a fresh session.
console.log(MODELS.small0.url, MODELS.small0.sha256);
```

`final0` selects the larger profile. Defaults use the immutable Hugging Face
revision in `models.js`; every download is SHA-256 checked **before** session
creation. An alternate `modelUrl` requires an explicit `modelSha256`. There is
no option to disable verification. A host-owned `fetch` can supply caching,
authentication or a mirror; failed acquisition can be retried on the same tracker.
Web Crypto is required (HTTPS or localhost).

The injected ORT session consumes `spect: float32[1, frames, 128]` and returns
`beat`, then `downbeat`, each `float32[1, frames]`. This entry builds that frontend
from PCM using FFT1024, hop441, periodic Hann, centered reflect padding,
normalized magnitude, Slaney128 mel bands at 30–11000 Hz, and `log1p(1000*mel)`.
It uses 1500-frame chunks with six-frame borders and `keep_first` aggregation.
The minimal picker uses the upstream zero-logit threshold and peak rules.
Results retain native times, including a possible beat exactly at audio duration;
a UI may choose to filter those. No sample-rate parameter silently resamples PCM.

Calls on one tracker must be sequential: overlapping `analyze`/`dispose` reject.
Abort is checked before acquisition, between frontend batches/chunks and after
an in-flight ORT run (the ORT run itself cannot be interrupted). Input and output
tensors are disposed even when inference fails or is aborted. The session remains
reusable until disposed. Progress stages are `model`, `spectrogram`, `inference`;
`fraction` is stage-local in `[0,1]` and model download reports its start/end.

## Verification

```sh
node --test js/tests/*.test.js
```

The offline Node tests exercise the actual entry with injected fake sessions and
byte downloads: checksum rejection, retry, invalid input, lifecycle, abort and
tensor disposal. They also execute the real numeric frontend. Real-model browser
parity must separately compare short music and multi-chunk music against fresh
unpatched Python `Audio2Frames` and the native minimal picker for both profiles.
The repository tool `tools/js_reference_fixtures.py` prepares those references;
mock-session tests alone do not establish model parity. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for reference-code provenance.

Prepare the native references from a source checkout with its Python environment:

```sh
uv run --project . python tools/js_reference_fixtures.py /tmp/beat-fixtures.json
```

On 2026-12-04, an independent Chromium 150 consumer with ORT-web 1.23.2 WASM
compared complete PCM-to-result runs at 6, 12 and 36 seconds for both profiles.
Maximum logit error was `8.0108642578125e-5` (gate `1e-3`); all nonempty beat
and downbeat times matched the native minimal picker exactly. This is fixture
parity, not an accuracy guarantee for all recordings or a DBN comparison.
