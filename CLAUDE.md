# beat-this-infer -- CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository. Follows
the organization constitution in the selected workspace's installed
`openmirlab-dev` maintainer method. The retired sibling orchestration repository
is not required.

**Distribution:** this repository is public and the package is not on
PyPI; README.md documents installation from its public source checkout.

## What this is

`beat_this_infer` is an inference-only wrapper around
[CPJKU/beat_this](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter,
Widmer, ISMIR 2024) for beat/downbeat tracking. Public surface:
`BeatThisTracker` (`session.py`, explicit lifecycle) and upstream's original
compatible `Audio2Beats`/`File2Beats`/`Spect2Frames`/`File2File` classes
(`inference.py`). See README.md for the full API, install, and scope.
The checkpoint catalog imports `tomllib` on Python 3.11+ and the declared
`tomli` runtime fallback on Python 3.10.

## Two facts a future agent must not re-derive

1. **`bar_tracking/` is verified bit-identical to `madmom-infer`.** It is a
   frozen, numpy-only port of madmom's bar-tracking DBN (Böck et al.) --
   `hmm.py` (sparse-transition Viterbi core), `state_space.py` (beat/bar
   state spaces and transition/observation models), `tracker.py`
   (`BarTracker`, aliased as `DBNDownBeatTrackingProcessor`). Only import
   lines differ from `madmom-infer`. **Do not "improve" or refactor this
   logic** -- if a change here seems necessary, re-verify bit-identity
   against `madmom-infer` before and after.
2. **The DBN input formula (`Postprocessor._postp_dbn_item` in
   `model/postprocessor.py`) is load-bearing and exact:**
   ```python
   prob = sigmoid(logits.double())
   eps = 1e-5
   prob = prob * (1 - eps) + eps / 2          # applied to beat_prob and downbeat_prob separately
   combined_act = np.vstack((
       np.maximum(beat_prob - downbeat_prob, eps / 2),
       downbeat_prob,
   )).T
   ```
   Do not simplify or re-derive this -- it is preserved exactly from
   upstream and the whole DBN path depends on it. `tests/test_postprocessor.py`
   pins it on the array, not by reading the source.

## The default flip: DBN, not "minimal"

Unlike upstream (`dbn=False` by default), both `Audio2Beats` and
`BeatThisTracker` default to `dbn=True` here -- routing activations through
the native `bar_tracking` DBN instead of the "minimal" peak-picker. This is
the package's whole reason to exist: measured during development, "minimal"
over-triggers downbeats badly (40 downbeats for 80 beats on a 64s track).
`dbn=False` still selects "minimal", unchanged from upstream.

## Testing

```bash
uv sync --extra dev
uv run pytest -q          # offline; excludes network/weights/golden by default
uv run ruff check .
```

- **Always-run** (no checkpoint, no network): `test_import.py` (subprocess-
  isolated madmom/scipy absence check), `test_make_sparse.py` (numpy CSR
  builder vs real scipy -- scipy is dev-only), `test_bar_tracking.py`
  (synthetic activations through `BarTracker`), `test_session_contract.py`
  (`BeatThisTracker` lifecycle with a call-counting model double),
  `test_postprocessor.py` (the DBN input formula above, checked on the
  array), `test_checkpoints.py` (every catalog artifact has a real,
  64-lowercase-hex sha256 or an explicit `integrity = "unavailable"`
  marker; `ChecksumMismatchError` behavior, including on a corrupted cache
  hit).
- **Real golden in CI** (`@pytest.mark.golden`, separate 3.13 job):
  `test_golden.py` runs `final0` over the committed generated groove and
  compares every beat/downbeat output to the pinned upstream capture.
  Frame logits are bit-exact only on the recorded Torch/CPU profile and
  explicitly skip elsewhere. Run locally with
  `uv run pytest -q -m golden -o addopts=''`; the first run downloads and
  verifies official weights unless they are already cached. The capture
  script imports the pinned upstream, not this package.
- **Opt-in** (`@pytest.mark.network`): `test_checkpoints.py`'s liveness
  check -- HEADs every catalog artifact's real Nextcloud `source` URL.

## Packaging

Build backend: hatchling. Version is single-sourced in
`src/beat_this_infer/__about__.py` -- don't hand-edit a version literal in
`pyproject.toml` or `__init__.py` directly. Weights are never bundled or
git-tracked; `src/beat_this_infer/config/checkpoints.toml` is the single
source of truth for the checkpoint sha256/size table (NOTICE points at it
rather than duplicating it) -- see README's "Checkpoints" section for the
cache/override contract.


## Verified ONNX artifact tooling

`tools/export_onnx.py` owns repository-only conversion and verification. Install
`--extra onnx --extra dev`, then run the documented export and
`uv run pytest tests/test_onnx_export.py -q -m weights -o addopts=''`.
Keep ONNX/ONNX Runtime out of core dependencies and do not ship export fixtures or
model binaries inside the runtime wheel. The export transaction publishes a new
output directory only after both requested profiles pass; never bypass the
unpatched-reference logit and nonempty peak-time gates.

The only local export rewrite replaces `PartialFTTransformer.forward`'s
`b = len(x)` with `b = x.shape[0]` on export instances, preserving dynamic batch
under legacy tracing. Do not patch the class or runtime model source; a separately
loaded unpatched model is the reference. The fixture comparisons preserve beat
and downbeat times from the unchanged minimal picker at 50 fps. They do not
change this package's DBN default or replace its independent DBN golden tests.
Graph contract, output order and deployment-relevant frontend parameters are in
README.md. Publication requires the verified hashes, provenance, MIT license,
citation and upstream training-data note; producing files is not publication.


## Repository-only JavaScript entry

`js/index.js` is native browser ESM, with declarations in `js/index.d.ts`.
It owns the complete mono-22050-Hz PCM frontend, chunking, minimal picker and DBN;
hosts decode/downmix/resample and inject ONNX Runtime. No npm publication, build
step, production dependency or Python-wheel JS bundling is required. Follow
`js/README.md` for source-copy installation and ORT/WASM asset setup.

Keep `js/models.js` pinned to immutable Hugging Face revisions and SHA-256 hashes.
Verify downloaded bytes before creating a session; alternate URLs need explicit
hashes. Preserve input/output names, six-frame borders and `keep_first`, and
retain native times without consumer-specific clamping. JS defaults to minimal
for compatibility; Python defaults to DBN. `postprocessing: 'minimal' | 'dbn'`
is selected at construction with a per-call override. Validate the choice before
model work and preserve logits regardless of the selected postprocessor.

`js/dbn.js` faithfully ports audiorective's DBN at
`f7f160c7e6f459564b00b67c32288a891e6c4ed3`, with the shared 50 Hz owner in
`js/mel.js`; do not alter native Python `bar_tracking/`. Preserve its float64
input formula, half-even rounding, state ordering and compressed back-pointers.
Keep the exact madmom goldens and deterministic synthetic regressions. For a DBN
change, additionally compare the same logits against native Python DBN, then
complete PCM-to-result browser output and long-input timing. No general music
accuracy claim follows from fixture parity. The synchronous Viterbi cannot be
interrupted mid-computation; check cancellation before and after it.

Run `node --test js/tests/*.test.js` for lifecycle, integrity and cancellation.
Real-model browser verification additionally needs fresh unpatched Python PCM
references for both profiles on short music and music longer than 30 seconds;
`tools/js_reference_fixtures.py` prepares these. Keep all generated PCM/model
binaries out of Git. Numeric source provenance and MIT notices belong with
copied modules in `js/THIRD_PARTY_NOTICES.md`. The pinned madmom LICENSE contains
the BSD two-clause code notice, despite the source port's old BSD-3 label; retain
the verified notice verbatim. No madmom model/data files are used or distributed.

Regenerate the committed short native DBN logit/time regression fixture with:
`uv run --project . python tools/js_reference_fixtures.py /tmp/beat-fixtures.json --dbn-fixture js/tests/fixtures/beat-this-native-dbn.json`.
Add `--long-seconds 300` for the measured long browser case. Keep PCM JSON outside
Git; the compact regression fixture retains logits, times and provenance only.

The compatible classes load at construction and reuse that model; they are not
stateless per-call loaders. `BeatThisTracker` owns the explicit lifecycle and
auto-device resolution. Its DBN choice is a constructor option; JS additionally
supports per-call overrides. Keep these distinctions explicit in both READMEs.
