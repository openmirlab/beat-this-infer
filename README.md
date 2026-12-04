# beat-this-infer

**Inference-only beat/downbeat tracker with a native (non-madmom) DBN postprocessor**

[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2+](https://img.shields.io/badge/PyTorch-2+-ee4c2c.svg)](https://pytorch.org/)

## Why This Exists

[Beat This!](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter, and
Widmer, ISMIR 2024) is a transformer that predicts frame-level beat and
downbeat probabilities directly from audio, with no recurrent or
convolutional tempo model needed to get accurate results. The paper's title
is a pun on its headline finding: the model is accurate enough that it beats
the traditional DBN (dynamic Bayesian network) postprocessing step most beat
trackers rely on -- upstream's own default postprocessor is therefore a
simple "minimal" peak-picker, with the DBN available only as an opt-in
(`dbn=True`) that imports the real `madmom` package.

`beat-this-infer` reprovides the inference path as a modern,
`uv`/hatchling-managed package -- and flips that one default. Measured
during development, the "minimal" peak-picker over-triggers downbeats
on selected clips (40 downbeats detected for 80 actual beats on a 64s track;
10 downbeats for 12 beats on a 6s clip). Routing those same activations through
the DBN gives steadier bars. The Python entry therefore defaults to `dbn=True`.
These observations support
that default, not a guarantee of correct bars on every recording. The browser
entry offers the same DBN while retaining its shipped minimal default for
compatibility; see [Browser JavaScript](#browser-javascript).

Python 3.10 installs `tomli` for the checkpoint catalog's TOML parser;
Python 3.11+ uses the standard-library `tomllib`.

## Acknowledgments

- **[CPJKU/beat_this](https://github.com/CPJKU/beat_this)** by Francesco
  Foscarin, Jan Schlüter, and Gerhard Widmer -- the model architecture,
  training code, and pretrained weights this package wraps.
- Böck, S., Krebs, F., and Widmer, G., "Joint Beat and Downbeat Tracking
  with Recurrent Neural Networks," ISMIR 2016 -- the bar-tracking DBN this
  package's `bar_tracking` subpackage reimplements without madmom.

## Citation

For the Beat This! model, cite the [original paper](https://github.com/CPJKU/beat_this#citation)
using the authors' BibTeX:

```bibtex
@inproceedings{foscarin2024beatthis,
    author = {Francesco Foscarin and Jan Schl{\"u}ter and Gerhard Widmer},
    title = {Beat this! Accurate beat tracking without {DBN} postprocessing},
    year = 2024,
    month = nov,
    booktitle = {Proceedings of the 25th International Society for Music Information Retrieval Conference (ISMIR)},
    address = {San Francisco, CA, United States},
}
```

## Features

- Beat and downbeat inference from an audio file or buffer with the original Beat This! model.
- Native NumPy DBN by default in Python; browser JS offers minimal (default) or DBN.
- Source-installed browser ESM with verified Hugging Face ONNX downloads, no wrapper npm package.
- Reusable `BeatThisTracker` lifecycle and verified, cached author checkpoints.

## Scope

**In scope**

- Loading a pretrained Beat This! checkpoint and running beat/downbeat
  tracking on an audio buffer or file
- A native, numpy-only DBN as the Python default, with minimal still selectable
- Browser inference from canonical mono 22050 Hz PCM, with caller-owned ONNX Runtime
  and either minimal or DBN postprocessing
- Explicit `BeatThisTracker` lifecycle and upstream-compatible inference classes
- Checkpoint download and caching, sha256-verified

**Out of scope, forever**

- Training or fine-tuning -- that lives upstream only, in `CPJKU/beat_this`
- Changing model architecture or pretrained weights -- this package
  preserves the original research unmodified
- Bundling checkpoints in git

## Install

This repository is public; the package is not on PyPI. Install it from
source in a Python 3.10+ environment:

```bash
git clone https://github.com/openmirlab/beat-this-infer.git
cd beat-this-infer
python -m pip install .
```

For browser JS instead, follow the separate
[source-copy installation](js/README.md#install-from-source); it needs no Python.


## Quick Start

```python
from beat_this_infer import File2Beats

file2beats = File2Beats(checkpoint_path="final0", device="cpu", dbn=True)
beats, downbeats = file2beats("path/to/audio.wav")
print(f"{len(beats)} beats, {len(downbeats)} downbeats")
```

```python
from beat_this_infer import File2File

File2File()("path/to/audio.wav", "path/to/audio.beats")
```

`File2Beats`/`File2File`/`Audio2Beats`/`Audio2Frames`/`Spect2Frames` are
compatible classes. They load their model at construction and reuse it on
subsequent calls to that instance. `BeatThisTracker` adds explicit
`load()` / `release()` / `close()` and status/cache inspection; use it when
a long-lived process needs to manage model ownership and memory.

## Browser JavaScript

Use the repository's [native JavaScript entry](js/README.md) without publishing
or installing a Beat This! npm package: clone a reviewed source commit, copy
`js/` modules into your application, and inject your `onnxruntime-web` runtime.
`createBeatThis({ ort })` accepts mono 22050 Hz `Float32Array` PCM and returns
beat/downbeat times plus 50 Hz logits. It downloads SHA-256-verified ONNX from
[pinned openmirlab Hugging Face artifacts](https://huggingface.co/openmirlab/beat-this-onnx).
The JS path keeps the upstream **minimal** peak picker as its compatibility
default and also offers pure-JS native **DBN** beat/bar tracking. Choose
`createBeatThis({ ort, postprocessing: 'dbn' })`, or override it per call with
`tracker.analyze(pcm22050, { postprocessing: 'dbn' })`. Per-call selection wins;
logits are unchanged. Python retains its native DBN default. The browser host
owns decoding, downmixing and resampling.
See the linked guide for installation, WASM assets, lifecycle and cancellation.

## Native DBN bar-tracking, not a madmom dependency

Making the DBN the default meant this package could not add a runtime
dependency on the real `madmom` -- an old, hard-to-install Cython package
that most modern inference environments don't carry. Instead,
`beat_this_infer.bar_tracking` is a self-contained, **numpy-only** port of
madmom's bar-tracking DBN (Böck et al.), verified bit-identical to
`madmom-infer`'s own numpy reimplementation. It even avoids `scipy.sparse`
for its transition-matrix construction (see
`bar_tracking/hmm.py::TransitionModel.make_sparse`'s hand-rolled CSR
builder, pinned against real scipy in `tests/test_make_sparse.py`, which
stays a dev-only dependency). `import beat_this_infer` never pulls in
`madmom` or `scipy` -- see `tests/test_import.py`.

### Explicit lifecycle

```python
from beat_this_infer import BeatThisTracker

with BeatThisTracker(checkpoint="final0", device="auto") as tracker:
    beats, downbeats = tracker.infer_file("path/to/audio.wav")
```

Same `load()/infer()/release()/close()/status/cache_info()` + context-manager
surface as
[`rosvot-infer`](https://github.com/openmirlab/rosvot-infer)'s
`RosvotTranscriptionSession`, so any serving layer that has to load lazily
and hand memory back on demand can drive it without reaching inside. `infer()`/
`infer_file()` return `(beats, downbeats)`, each an array of times in
seconds. Select the postprocessor at construction with
`BeatThisTracker(dbn=False)` for minimal; `infer()` and `infer_file()` do not
offer the JS entry's per-call postprocessing override.

## Device support

`BeatThisTracker(device=...)` accepts `None`/`"auto"` (CUDA if available, else CPU), `"cpu"`,
`"cuda"`, or `"cuda:N"`; a malformed or explicitly requested but
unavailable device raises immediately (`RuntimeError`/`ValueError`) rather
than silently falling back or failing deep inside the first forward pass --
see `src/beat_this_infer/devices.py`. `"mps"` is rejected outright with a
`ValueError` -- Apple MLX/MPS backends are permanently out of scope for
this project (org canon art. 4b). The test suite (offline, no checkpoint)
exercises this resolution logic on CPU; CUDA wiring is code-complete but
not exercised in this environment. The compatible `File2Beats` / `Audio2Frames`
classes take an explicit Torch device such as `"cpu"` or `"cuda:0"`; use the
tracker for `"auto"` selection.

## Checkpoints

Checkpoints are fetched from upstream's own Nextcloud share (see upstream's
README "Available models" section) and never bundled with this package.
Every download, and every cache hit, is sha256-verified against a pinned
hash (`checkpoints.py`/`download.py` share one resolver for "where is
checkpoint X" -- `cache_info()` and the loader never diverge on this).

```python
from beat_this_infer import ensure_checkpoint

path = ensure_checkpoint("final0")  # downloads + verifies if not cached
```

Cached at `~/.cache/beat-this-infer/` by default -- override with a
constructor `cache_dir=` argument or `$BEAT_THIS_INFER_CACHE`;
`$BEAT_THIS_INFER_WEIGHTS` points at a literal checkpoint file and bypasses
shortname resolution, the cache directory, and the network entirely.
All upstream checkpoint shortnames recorded in
`src/beat_this_infer/config/checkpoints.toml` have a real, verified sha256
and byte size -- each downloaded directly and hashed, then cross-checked
against the `oc-checksum: SHA1:...` header Nextcloud's own server reports
for that file (JKU Nextcloud is upstream's sole official distribution
point, so this is the only independent corroboration available; see NOTICE
for the full rationale). `download.py` refuses to fetch a checkpoint whose
sha256 is not recorded here.

## Architecture (module layout)

```
src/beat_this_infer/
  __init__.py           -- Public API exports
  session.py             -- BeatThisTracker (explicit lifecycle)
  inference.py            -- Spect2Frames/Audio2Frames/Audio2Beats/File2Beats/File2File
  preprocessing.py         -- Audio loading, log-mel spectrogram
  devices.py                -- device string resolution (cpu/cuda/cuda:N/auto)
  checkpoints.py              -- checkpoint metadata + cache-path resolver (config/checkpoints.toml)
  download.py                  -- sha256-verified checkpoint downloader
  utils.py                      -- beat numbering, .beats TSV I/O, state-dict key rewriting
  model/
    beat_tracker.py               -- BeatThis (the roformer-based tracker model)
    roformer.py                    -- rotary-position-embedding transformer blocks
    postprocessor.py                -- Postprocessor: "minimal" peak-picker + DBN decoding
  bar_tracking/
    tracker.py                      -- BarTracker / DBNDownBeatTrackingProcessor
    state_space.py                   -- beat/bar state spaces, transition/observation models
    hmm.py                            -- sparse-transition Viterbi HMM core
  config/
    checkpoints.toml                  -- artifact URLs/hashes
```

## What this project will NEVER bundle

Original Python checkpoints are downloaded from the authors' Nextcloud host to a
verified local cache. Separately hosted derived ONNX artifacts live under
[openmirlab/beat-this-onnx](https://huggingface.co/openmirlab/beat-this-onnx); the JS
entry pins their revisions and SHA256 hashes. Neither checkpoint nor ONNX binaries
are bundled in the JS source or Python distribution. Training, fine-tuning and
evaluation datasets stay outside this inference package.

## Development

```bash
uv sync --extra dev
uv run pytest -q          # offline; excludes network/weights/golden by default
uv run ruff check .
uv build
```

The committed real-checkpoint golden uses a generated 12-second groove, the
official `final0` checkpoint, and framewise/beat references captured from
upstream. CI runs it on CPU and SHA-verifies the checkpoint on every cache hit;
the checkpoint itself is never committed. Run it locally with:

```bash
uv run pytest -q -m golden -o addopts=''
```

The first run downloads the official checkpoint unless it is already in the
cache or supplied through `$BEAT_THIS_INFER_WEIGHTS`. Beat/downbeat times are
compared on every runner; exact frame logits are checked only on the recorded
Torch/CPU profile. See [fixture provenance](tests/fixtures/beat_this_real/README.md)
for capture sources and the regeneration command.

### Verified browser ONNX export

The repository-only exporter produces opset-17 FP32 graphs for `small0` and
`final0`. ONNX dependencies are optional tooling, never Python runtime dependencies:

```bash
uv sync --extra dev --extra onnx
uv run python tools/export_onnx.py /tmp/beat-this-onnx-release small0 final0
uv run pytest tests/test_onnx_export.py -q -m weights -o addopts=''
```

Choose a new output directory for each export; existing directories are immutable.
Both profiles and `verification.json` appear together only after all checks pass.
Failures remove staging output, preserving any earlier accepted export. Checkpoints
come from the package's SHA-256-pinned resolver; even explicit checkpoint overrides
must match the selected profile's hash.

The input is `spect`, float32 `[batch, frames, 128]`, with dynamic batch/frame
counts. Outputs are `beat`, then `downbeat`, each float32 `[batch, frames]`
**logits**. The log-mel frontend remains outside the graph: mono 22050 Hz,
1024-point FFT, hop 441 (50 frames/s), 128 Slaney mel bins from 30 to 11000 Hz,
magnitude normalized by frame length, then `log1p(1000 * mel)`; see the unchanged
`LogMelSpect` implementation. Output logits are not calibrated probabilities.

Each graph is compared against a separately loaded, unpatched PyTorch model on
the generated groove, its six-second crop and a two-item batch. Maximum absolute
logit difference must be at most `1e-3`; beat **and downbeat** times from the same
unchanged `Postprocessor(type="minimal", fps=50)` must be identical and beats
must be nonempty. The ordinary package's DBN default is unchanged.

The only export-copy rewrite is `PartialFTTransformer.forward`'s `b = len(x)`
to `b = x.shape[0]`: legacy tracing otherwise freezes batch size despite the
dynamic-axis annotation. No arithmetic or global class is modified; the fresh
reference keeps its original method. This and tool versions may change ONNX bytes
from older conversions. The receipt records exact hashes, source/checkpoint
revisions, shape/decoder contract and measured comparisons; it is not a new
model-quality benchmark. The published browser artifacts are already available
in [openmirlab/beat-this-onnx](https://huggingface.co/openmirlab/beat-this-onnx);
[`js/models.js`](js/models.js) owns their immutable URLs and checksums.

Package version is single-sourced in `src/beat_this_infer/__about__.py` --
don't hand-edit a version literal in `pyproject.toml` or `__init__.py`
directly. See [CLAUDE.md](CLAUDE.md) for the full test-layer breakdown and
the two facts (bar-tracking bit-identity, DBN input formula) a future agent
must not re-derive.

## License

MIT License -- see [LICENSE](LICENSE) for details. See [NOTICE](NOTICE) for
the full vendoring breakdown, checkpoint provenance and sha256 table, and
third-party dependency list.
The JavaScript DBN includes madmom's BSD source-code notice; retain
[js/THIRD_PARTY_NOTICES.md](js/THIRD_PARTY_NOTICES.md) with redistributed JS.

## Support

For issues and questions:

- **GitHub Issues**: [github.com/openmirlab/beat-this-infer/issues](https://github.com/openmirlab/beat-this-infer/issues)
