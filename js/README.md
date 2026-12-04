# Beat This! browser JavaScript entry

This directory is a native ES module: no build step and no published npm package.
It owns the 22050 Hz PCM-to-log-mel frontend, chunking, verified ONNX loading and
minimal peak picking or native DBN decoding. The host owns file decoding,
downmixing, resampling and its ONNX Runtime installation. The JS default remains
**minimal** for compatibility; Python's native default remains **DBN**. Select
`postprocessing: 'dbn'` explicitly for the native beat/bar tracker.

## Install from source

```sh
git clone https://github.com/openmirlab/beat-this-infer.git
# Verified DBN-capable runtime source; record this revision with your vendored copy:
git -C beat-this-infer checkout dac486b75173538e9eca0f91f85e28abfeddf8ad
mkdir -p public/vendor/beat-this
cp beat-this-infer/js/*.js beat-this-infer/js/*.d.ts \
  beat-this-infer/js/THIRD_PARTY_NOTICES.md beat-this-infer/LICENSE public/vendor/beat-this/
```

The pin selects verified runtime source; later documentation-only commits need
not change your runtime pin. Copy the whole set of `.js` files together:
`index.js` imports its sibling modules. Retain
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
const tracker = createBeatThis({ ort, model: 'small0', postprocessing: 'minimal' });

// Decode, downmix and resample upstream; preserve this buffer until analyze ends.
// pcm22050 is a nonempty Float32Array of finite mono samples at SAMPLE_RATE=22050.
export async function analyzeTrack(pcm22050, signal) {
  const result = await tracker.analyze(pcm22050, {
    signal,
    postprocessing: 'dbn', // Per-call override; omitting it uses the tracker option.
    onProgress: ({ stage, fraction }) => console.log(stage, fraction),
  });
  console.log(result.beats, result.downbeats); // Seconds, selected postprocessor.
  console.log(result.beatLogits, result.downbeatLogits); // One value per 50 Hz frame.
  return result;
}

// Call analyzeTrack(pcm22050, signal) with real decoded music. When idle:
export async function disposeTracker() { await tracker.dispose(); }
// A later analyzeTrack call downloads/verifies and creates a fresh session.
console.log(MODELS.small0.url, MODELS.small0.sha256);
```

`final0` selects the larger profile. Defaults use the immutable Hugging Face
revision in `models.js`; every download is SHA-256 checked **before** session
creation. An alternate `modelUrl` requires an explicit `modelSha256`. There is
no option to disable verification. A host-owned `fetch` can supply caching,
authentication or a mirror; failed acquisition can be retried on the same tracker.
Web Crypto is required (HTTPS or localhost).

## Postprocessing

`postprocessing` accepts `'minimal' | 'dbn'` at construction and per analysis.
A per-call value wins for that call only. An omitted choice preserves the shipped
minimal behavior; no existing caller silently switches to DBN. Invalid values
reject before model acquisition or inference. The selection changes only `beats`
and `downbeats`; returned logits, model downloads and tensor contracts are unchanged.

The DBN is a pure-JS port of the native probabilistic beat/bar tracker, with no
extra dependency, WASM module or DOM usage; it runs in a Worker. It uses bars of
3 or 4 beats, 55–215 BPM, 50 fps, transition lambda 100, observation lambda 16,
threshold 0.05, correction enabled and the same tempo grid selected with 60 tempi.
The native float64 sigmoid/epsilon/beat-minus-downbeat steps are preserved.
It can stabilize bars and fill missing beats; it does not guarantee musical
accuracy. As in madmom, a sparse 100 BPM pulse can be read as 200 BPM.

The standalone `dbn.js` module has declarations in `dbn.d.ts` for comparing
finite, equal-length 50 Hz logit arrays. Its source and license are documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); no madmom models are used.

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
Abort is also checked immediately before and after postprocessing. DBN decoding
is synchronous: a cancellation message on the same Worker waits until it finishes;
it cannot interrupt the Viterbi computation. Run analysis in a Worker to keep the
main UI responsive.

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
DBN tests include deterministic pulses, tempo drift, missed beats, silence/noise
invariants and two exact madmom logit/time goldens. Entry tests verify the default,
both override directions, invalid-option refusal and unchanged logits. Native
Python DBN and real-model browser comparisons remain separate numerical gates.

Run the following verification commands from the repository root, not `js/`.
Prepare native references with the source checkout's Python environment:

```sh
uv run --project . python tools/js_reference_fixtures.py /tmp/beat-fixtures.json
# Regenerate the compact native DBN fixture and add a five-minute browser case:
uv run --project . python tools/js_reference_fixtures.py /tmp/beat-fixtures.json \
  --long-seconds 300 --dbn-fixture js/tests/fixtures/beat-this-native-dbn.json
```

On 2026-12-04, an independent Chromium 150 consumer with ORT-web 1.23.2 WASM
compared complete PCM-to-result runs at 6, 12 and 36 seconds for both profiles.
Maximum logit error was `8.0108642578125e-5` (gate `1e-3`); all nonempty beat
and downbeat times matched the native minimal picker exactly. This is fixture
parity, not an accuracy guarantee for all recordings or a DBN comparison.

The subsequent DBN verification on 2026-12-04 passed 27 offline JS tests,
including both exact madmom goldens and six fresh native Python DBN comparisons.
Chromium 150 / ORT-web 1.23.2 WASM also matched native DBN beat/downbeat times
exactly on complete PCM-to-result runs at 6/12/36/**300** seconds for both
small0 and final0 (eight cases, maximum timing difference **0 ms**). Switching
postprocessors preserved the logits. Maximum browser/PyTorch logit error across
all eight cases was `8.726119995117188e-5`, below `1e-3`.

Five warm DBN-only runs on each five-minute input (15,001 frames) had median
times **380.0 ms** (small0) and **354.6 ms** (final0) on an Intel i5-13600K,
Chromium 150, WASM inference with one thread. Trial ranges were 353.0–540.1 ms
and 348.6–386.4 ms. These timings exclude download, frontend and inference;
they are local fixture measurements, not a device-independent speed promise.
An actual module Worker also passed complete small0 inference and native DBN
comparison on the six-second input with the same ORT version and WASM backend.
