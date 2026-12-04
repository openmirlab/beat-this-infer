# Real-checkpoint Beat This! golden

This fixture uses the official `final0.ckpt` (SHA-256 in `metadata.json`) and a
12-second, 120-BPM drum/bass groove synthesized by `tools/capture_real_golden.py`.
The WAV is generated in this repository; no third-party recording is copied.
The 601 framewise beat/downbeat logits and minimal beat/downbeat times in
`upstream_reference.npz` were recorded from the unmodified
`CPJKU/beat_this@b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c` implementation
**before** the regression test was added. `dbn_reference.npz` applies
`openmirlab/madmom-infer@269e948`'s DBN to those upstream logits using Beat
This!'s original activation formula and parameters. The DBN port's own
madmom parity tests are a separate part of that evidence chain. For this
straightforward groove, DBN and minimal output the same discrete beat times;
the dedicated DBN tests remain necessary to distinguish their algorithms.

Regenerate with read-only clones at the recorded revisions and a verified
official checkpoint:

```bash
uv run python tools/capture_real_golden.py \
  --upstream /path/to/beat_this \
  --madmom-infer /path/to/madmom-infer \
  --checkpoint /path/to/final0.ckpt
```

The capture script imports the upstream packages, never `beat_this_infer`.
`metadata.json` records source/checkpoint/input provenance and the CPU float
profile. The test requires exact logits only under that profile; discrete
beat/downbeat times are compared on every runner that has the checkpoint.
The checkpoint stays in the runtime cache and is never committed or bundled.


## Browser reference reuse

`tools/js_reference_fixtures.py` reuses this generated groove, tiled/truncated to
6/12/36 seconds, with an optional longer case. It loads the native Python model
and postprocessors freshly; it does not alter these original upstream goldens.

From the repository root:

```bash
uv run --project . python tools/js_reference_fixtures.py /tmp/beat-fixtures.json \
  --long-seconds 300 --dbn-fixture js/tests/fixtures/beat-this-native-dbn.json
```

The temporary JSON contains PCM and belongs outside Git. The compact JS fixture
contains only native logits/times, environment and source hashes. The separate
`js/tests/fixtures/beat-this-dbn-madmom.json` preserves the rounded real-model
logits and original madmom goldens supplied by audiorective; see
[JS verification](../../../js/README.md#verification) for the distinct checks.
