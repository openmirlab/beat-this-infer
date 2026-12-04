# Changelog

All notable changes to beat-this-infer will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation
- Clarify Python/browser installation, model acquisition, lifecycle and tested source pins in the current README guides.
- Document public GitHub source access after the repository visibility change; PyPI distribution remains unavailable.
- Put features and scope before installation, with the DBN implementation detail after the quick start.
- Put original research credit before usage details and document the
  current source installation.

### Added

- Optional pure-JS native DBN postprocessing for the browser entry, selected by
  `postprocessing: 'dbn'` at construction or per call (the per-call choice wins).
  The JS default remains `minimal` for compatibility; Python still defaults to
  DBN. Logits and hosted ONNX files are unchanged. Include exact madmom goldens,
  synthetic/entry regressions, declarations and the verified madmom BSD notice.
- Repository-only native JavaScript browser entry with an injected ONNX Runtime,
  pinned SHA-256-verified Hugging Face models, PCM frontend, chunk aggregation,
  minimal peak picking and explicit cancellation/disposal. Source-copy installation
  needs no package publication or build step; Python's DBN default is unchanged.
- Repository-only verified ONNX exporters for `small0` and `final0`, with optional
  tooling dependencies, fresh unpatched-PyTorch comparisons, dynamic batch/frame
  checks and identical nonempty minimal beat/downbeat times. Failed verification
  never publishes a partial export directory. The sole export-copy shape rewrite
  preserves batch size under legacy tracing; runtime inference and DBN are unchanged.
- Committed a real `final0` checkpoint regression fixture captured from the
  pinned upstream implementation on a generated drum/bass groove. The CI
  golden job SHA-verifies official weights, compares minimal and DBN
  beat/downbeat outputs, and guards bit-exact frame logits by the recorded
  Torch/CPU environment. The checkpoint remains outside git and wheels.

### Removed
- MPS device support (org decision 2026-09-14). `device="mps"` now raises
  `ValueError` unconditionally -- Apple MLX/MPS backends are permanently
  out of scope for this project (org canon art. 4b) -- rather than
  resolving when `torch.backends.mps.is_available()` is true. This is a
  breaking change relative to the `0.1.0` release, which documented and
  supported `device="mps"`; `beat-this-infer` has never been published to
  PyPI, so no released artifact on PyPI is affected.

### Fixed
- Declared the `tomli` runtime dependency for Python 3.10. The checkpoint
  catalog already fell back from `tomllib` to `tomli`, but installation did
  not provide the fallback, so importing the package failed on 3.10.
- Closed the checkpoint-catalog integrity gap flagged by the org phonon-readiness
  audit: all 39 previously-unhashed checkpoint shortnames in
  `src/beat_this_infer/config/checkpoints.toml` (the audit's brief said 22; the
  catalog actually had 39 -- `final1`, `final2`, `small1`, `small2`,
  `single_final0/1/2`, `fold0`-`fold7`, `hung0/1/2`,
  `single_notempoaug0/1/2`, `single_nosumhead0/1/2`, `single_nomaskaug0/1/2`,
  `single_nopartialt0/1/2`, `single_noshifttol0/1/2`, `single_nopitchaug0/1/2`,
  `single_noshifttolnoweights0/1/2`) now have a real sha256 and byte size,
  bringing the total to 41 of 41 verified. Each was downloaded directly from
  upstream's Nextcloud share, sha256-hashed over the actual bytes, and
  cross-checked against the `oc-checksum: SHA1:...` header Nextcloud's own
  server reports for that file -- a second, host-asserted source confirming
  the downloaded bytes match what the host believes it served. All 39 SHA1
  cross-checks matched; no mismatches were found. JKU Nextcloud is upstream's
  sole official distribution point, so no second independent host mirror
  exists to check against -- documented as such rather than treated as a gap.
- Added `tests/test_checkpoints.py`: every catalog artifact must have a real
  64-lowercase-hex sha256 (or an explicit `integrity = "unavailable"` marker,
  the contract's escape hatch for a genuinely unreachable checkpoint --
  unused this pass, all 39 were reachable), `ChecksumMismatchError` on a bad
  hash, a test proving a corrupted cache hit is re-verified and redownloaded
  rather than trusted (confirming `download.py`'s existing behavior, not new
  code), and an opt-in `@pytest.mark.network` liveness check against every
  artifact's real source URL.

## [0.1.0] - 2026-09-10

### Verified against upstream

Both halves of this fork were compared directly against their reference implementations,
not merely reasoned about:

- **Model path** -- `File2Beats(dbn=False)` from this package versus the pristine
  `CPJKU/beat_this` checkout at `b95c8ab`, same checkpoint file, same device, four audio
  files (13 s, 64 s, 4 min, and a percussion-free vocal stem): **every beat and downbeat
  timestamp identical**, the two JSON dumps byte-for-byte the same size. Each implementation
  was also run twice to confirm the GPU path is deterministic, so "identical" is a real
  result rather than a coincidence.
- **Bar tracking** -- `bar_tracking`'s DBN versus **real madmom 0.17.dev0** (the same
  reference build `madmom-infer`'s own cross-BLAS proofs use), fed identical activations
  built the way upstream's `_postp_dbn_item` builds them: **identical output, same md5**.

### Fixed
- Declared `soundfile` as a runtime dependency. Upstream leaves decoding to `torchaudio`
  with `madmom` as a third fallback; this package drops the madmom branch, and modern
  `torchaudio` delegates decoding to TorchCodec rather than shipping a backend -- so with
  upstream's dependency set alone, `load_audio` raised `RuntimeError: Could not load audio`
  on *every* file. The unit suite did not catch it because no test decoded audio;
  `tests/test_audio_decoding.py` now does, on a signal it synthesises itself.

### Added
- Initial inference-only fork of [CPJKU/beat_this](https://github.com/CPJKU/beat_this)
  (commit `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`, MIT): `BeatThisTracker`, an
  explicit `load()/infer()/release()/close()` lifecycle facade, plus upstream's
  original stateless `Audio2Beats`/`File2Beats`/`Spect2Frames` classes.
- `beat_this_infer.bar_tracking`: a self-contained, numpy-only port of madmom's
  bar-tracking DBN (verified bit-identical to `madmom-infer`), replacing
  upstream's `from madmom.features.downbeats import
  DBNDownBeatTrackingProcessor` import. This is the package's whole reason to
  exist -- it lets the DBN postprocessor run with **no runtime dependency on
  the real madmom or scipy**.
- **DBN is now the default postprocessor** (`dbn=True`), unlike upstream's
  `dbn=False` default (the "minimal" peak-picker). Measured during
  development: the minimal postprocessor over-triggers downbeats badly (40
  downbeats for 80 beats on a 64s track; 10 downbeats for 12 beats on a 6s
  clip), while the DBN produces a clean, correct bar structure on the same
  activations. `dbn=False` still selects the minimal postprocessor.
- Per-checkpoint-shortname sha256 verification on every download and every
  cache hit (`checkpoints.py`/`download.py`), cache directory overridable via
  `cache_dir=` or `$BEAT_THIS_INFER_CACHE`, literal-file override via
  `$BEAT_THIS_INFER_WEIGHTS`. Two checkpoints (`final0`, the default, and
  `small0`) have real, verified sha256 values; the remaining upstream
  shortnames are recorded with real source URLs but an intentionally empty
  sha256 until each is fetched and hashed the same way -- `download.py`
  refuses to fetch an unverifiable checkpoint.
- Explicit `device="auto"` resolution (cuda-if-available-else-cpu); an
  explicit but unsatisfiable device request (`device="cuda"` on a CPU-only
  box) raises immediately instead of silently downgrading or failing deep
  inside the first forward pass.
- Test suite: `test_import.py` (subprocess-isolated madmom/scipy absence
  check), `test_make_sparse.py` (the numpy CSR builder in `bar_tracking/hmm.py`
  vs real `scipy.sparse.csr_matrix` on randomised duplicate-heavy inputs --
  scipy is dev-only), `test_bar_tracking.py` (synthetic 4/4 activations
  through `BarTracker`), `test_session_contract.py` (`BeatThisTracker`
  lifecycle, including a call-counting double proving two sequential
  `infer()` calls do not reload the model), `test_postprocessor.py` (the DBN
  input `combined_act` formula, checked on the array), and an opt-in
  `test_golden.py` (env-var-gated real-checkpoint regression, skipped by
  default).
- `NOTICE`, `LICENSE` (dual-copyright MIT: upstream CPJKU + this repackaging),
  `CLAUDE.md`, `.gitignore`, `.github/workflows/test.yml`.

### Changed
- `Postprocessor`'s DBN path (`postp_dbn`/`_postp_dbn_item`) is unchanged from
  upstream except the import substitution above -- the `combined_act`
  construction and DBN hyperparameters (`beats_per_bar=[3,4], min_bpm=55.0,
  max_bpm=215.0, fps=50, transition_lambda=100`) are preserved exactly.
- `preprocessing.py::load_audio`'s third fallback branch (`import madmom`)
  removed -- dead weight referencing a package this repo deliberately never
  installs; the torchaudio and soundfile fallbacks are unaffected.

### Out of scope, forever
- Training or fine-tuning -- that lives upstream only, in `CPJKU/beat_this`.
- Changing model architecture or pretrained weights.
- Bundling checkpoints in git.
