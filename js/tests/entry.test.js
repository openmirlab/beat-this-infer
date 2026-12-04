import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createBeatThis, MODELS, SAMPLE_RATE } from '../index.js';
import { dbnBeatsFromLogits } from '../dbn.js';
import { beatsFromLogits } from '../peaks.js';

const bytes = new Uint8Array([1, 2, 3]);
const sha = createHash('sha256').update(bytes).digest('hex');
const pcm = () => new Float32Array(22050);
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return {promise, resolve}; };
function harness(overrides = {}) {
  const state = {fetches: 0, creates: 0, releases: 0, disposed: 0, runs: 0};
  const ort = {
    Tensor: class { constructor(type, data, dims) { Object.assign(this, {type, data, dims}); } dispose() { state.disposed++; } },
    InferenceSession: { async create(data, options) {
      state.creates++;
      assert.deepEqual(data, bytes);
      assert.deepEqual(options.executionProviders, ['wasm']);
      return {inputNames: ['spect'], outputNames: ['beat', 'downbeat'],
        async run({spect}) {
          state.runs++;
          await overrides.run?.();
          const rows = spect.dims[1];
          const tensor = () => ({data: new Float32Array(rows).fill(-2), dims: [1, rows], dispose() {state.disposed++;}});
          const beat = tensor(), downbeat = tensor();
          beat.data[30] = downbeat.data[30] = 2;
          return {beat, downbeat};
        }, async release() {state.releases++; await overrides.release?.();}};
    }},
  };
  const send = async (...args) => {state.fetches++; return overrides.fetch ? overrides.fetch(...args) : new Response(bytes);};
  return {state, ort, create: (extra = {}) => createBeatThis({ort, modelUrl: 'https://example.test/model', modelSha256: sha, fetch: send, ...extra})};
}

test('lazy acquisition, session reuse, real frontend and tensor cleanup, then reload', async () => {
  const h = harness(); const tracker = h.create();
  assert.equal(h.state.fetches, 0);
  const result = await tracker.analyze(pcm());
  assert.equal(SAMPLE_RATE, 22050); assert.equal(result.durationSeconds, 1);
  assert.equal(result.fps, 50); assert.equal(result.beatLogits.length, 51);
  assert.deepEqual(result.beats, [0.48]); assert.deepEqual(result.downbeats, [0.48]);
  await tracker.analyze(pcm());
  assert.equal(h.state.creates, 1); assert.equal(h.state.disposed, 6);
  await tracker.dispose(); await tracker.analyze(pcm());
  assert.equal(h.state.releases, 1); assert.equal(h.state.creates, 2);
  await tracker.dispose();
});

test('invalid PCM never fetches; custom URL cannot bypass verification', async () => {
  const h = harness(); const tracker = h.create();
  for (const input of [[], new Float32Array(), new Float32Array([NaN]), new Float32Array([Infinity])])
    await assert.rejects(tracker.analyze(input), /Float32Array|finite/);
  assert.equal(h.state.fetches, 0);
  assert.throws(() => h.create({modelSha256: undefined}), /explicit/);
  assert.throws(() => h.create({modelSha256: 'bad'}), /SHA-256/);
  assert.throws(() => h.create({model: 'unknown'}), /small0 or final0/);
});

test('corruption is rejected before session creation and subsequent retry works', async () => {
  let corrupt = true;
  const h = harness({fetch: () => new Response(corrupt ? new Uint8Array([0]) : bytes)});
  const tracker = h.create();
  await assert.rejects(tracker.analyze(pcm()), /SHA-256 mismatch/);
  assert.equal(h.state.creates, 0);
  corrupt = false; await tracker.analyze(pcm());
  assert.equal(h.state.fetches, 2); assert.equal(h.state.creates, 1);
});

test('HTTP and failed session loads can retry', async () => {
  let fail = true;
  const h = harness({fetch: () => fail ? new Response(null, {status: 503}) : new Response(bytes)});
  const original = h.ort.InferenceSession.create;
  const tracker = h.create();
  await assert.rejects(tracker.analyze(pcm()), /503/);
  fail = false; h.ort.InferenceSession.create = async () => {throw new Error('create failed');};
  await assert.rejects(tracker.analyze(pcm()), /create failed/);
  h.ort.InferenceSession.create = original;
  await tracker.analyze(pcm()); assert.equal(h.state.fetches, 3);
});

test('overlapping analysis/disposal rejects, abort after ORT frees tensors', async () => {
  const entered = deferred(), finish = deferred();
  const controller = new AbortController();
  const h = harness({run: async () => {entered.resolve(); await finish.promise;}});
  const tracker = h.create();
  const pending = tracker.analyze(pcm(), {signal: controller.signal});
  await entered.promise;
  await assert.rejects(tracker.analyze(pcm()), /busy/);
  await assert.rejects(tracker.dispose(), /busy/);
  controller.abort(); finish.resolve();
  await assert.rejects(pending, {name: 'AbortError'});
  assert.equal(h.state.disposed, 3);
  await tracker.dispose();
});

test('abort before load and during frontend prevents inference', async () => {
  const h = harness(); const tracker = h.create(); const controller = new AbortController();
  controller.abort();
  await assert.rejects(tracker.analyze(pcm(), {signal: controller.signal}), {name: 'AbortError'});
  assert.equal(h.state.fetches, 0);
  const second = new AbortController();
  await assert.rejects(tracker.analyze(pcm(), {signal: second.signal,
    onProgress: ({stage}) => {if (stage === 'spectrogram') second.abort();}}), {name: 'AbortError'});
  assert.equal(h.state.runs, 0); await tracker.dispose();
});

test('disposal itself blocks analysis until release completes', async () => {
  const gate = deferred(); const h = harness({release: () => gate.promise}); const tracker = h.create();
  await tracker.analyze(pcm()); const pending = tracker.dispose();
  await assert.rejects(tracker.analyze(pcm()), /busy/);
  gate.resolve(); await pending;
});

test('pinned metadata is immutable and each profile resolves to the named immutable file', () => {
  for (const model of Object.values(MODELS)) {
    assert.match(model.url, new RegExp(`/resolve/${model.revision}/${model.file}$`));
    assert.match(model.sha256, /^[a-f0-9]{64}$/); assert.ok(Object.isFrozen(model));
  }
  assert.ok(Object.isFrozen(MODELS));
});

test('unexpected session names release the failed session before retry', async () => {
  const h = harness(); const original = h.ort.InferenceSession.create;
  h.ort.InferenceSession.create = async (...args) => {
    const session = await original(...args); session.outputNames.reverse(); return session;
  };
  const tracker = h.create();
  await assert.rejects(tracker.analyze(pcm()), /tensor names/);
  assert.equal(h.state.releases, 1);
  h.ort.InferenceSession.create = original;
  await tracker.analyze(pcm()); assert.equal(h.state.creates, 2);
});

test('abort during session creation releases it and permits a fresh load', async () => {
  const h = harness(); const original = h.ort.InferenceSession.create;
  const controller = new AbortController();
  h.ort.InferenceSession.create = async (...args) => {
    const session = await original(...args); controller.abort(); return session;
  };
  const tracker = h.create();
  await assert.rejects(tracker.analyze(pcm(), {signal: controller.signal}), {name: 'AbortError'});
  assert.equal(h.state.releases, 1);
  h.ort.InferenceSession.create = original;
  await tracker.analyze(pcm()); assert.equal(h.state.creates, 2);
});

test('invalid output tensors and rejected runs still release owned tensors', async () => {
  const h = harness(); const original = h.ort.InferenceSession.create;
  h.ort.InferenceSession.create = async (...args) => {
    const session = await original(...args), run = session.run;
    session.run = async (...feeds) => {
      const result = await run(...feeds); result.beat.data[0] = NaN; return result;
    };
    return session;
  };
  await assert.rejects(h.create().analyze(pcm()), /Non-finite/);
  assert.equal(h.state.disposed, 3);
  const failing = harness({run: () => {throw new Error('run failed');}});
  await assert.rejects(failing.create().analyze(pcm()), /run failed/);
  assert.equal(failing.state.disposed, 1);
});

test('postprocessor defaults to minimal; construction and per-call DBN selection preserve logits', async () => {
  const h = harness(); const original = h.ort.InferenceSession.create;
  h.ort.InferenceSession.create = async (...args) => {
    const session = await original(...args), run = session.run;
    session.run = async (...feeds) => {
      const out = await run(...feeds);
      out.beat.data.fill(-8); out.downbeat.data.fill(-8);
      for (let frame = 16, k = 0; frame < out.beat.data.length - 6; frame += 25, k++) {
        out.beat.data[frame] = 8;
        out.downbeat.data[frame] = k % 4 === 0 ? 8 : 0.2;
      }
      return out;
    };
    return session;
  };
  const audio = new Float32Array(22050 * 12);
  const minimal = h.create(); const dbn = h.create({postprocessing: 'dbn'});
  const baseline = await minimal.analyze(audio);
  const expectedMinimal = beatsFromLogits(baseline.beatLogits, baseline.downbeatLogits);
  const expectedDbn = dbnBeatsFromLogits(baseline.beatLogits, baseline.downbeatLogits);
  assert.notDeepEqual(expectedMinimal.downbeats, expectedDbn.downbeats);
  const cases = [
    [baseline, expectedMinimal],
    [await dbn.analyze(audio), expectedDbn],
    [await minimal.analyze(audio, {postprocessing: 'dbn'}), expectedDbn],
    [await dbn.analyze(audio, {postprocessing: 'minimal'}), expectedMinimal],
    [await minimal.analyze(audio), expectedMinimal],
    [await dbn.analyze(audio), expectedDbn],
  ];
  for (const [result, expected] of cases) {
    assert.deepEqual(result.beats, expected.beats);
    assert.deepEqual(result.downbeats, expected.downbeats);
    assert.deepEqual(result.beatLogits, baseline.beatLogits);
    assert.deepEqual(result.downbeatLogits, baseline.downbeatLogits);
  }
  assert.equal(h.state.creates, 2);
  await minimal.dispose(); await dbn.dispose();
});

test('invalid postprocessing rejects before download or inference and does not poison the tracker', async () => {
  const h = harness();
  for (const postprocessing of ['peaks', 'unknown', null, 0])
    assert.throws(() => h.create({postprocessing}), /postprocessing/);
  const tracker = h.create();
  for (const postprocessing of ['peaks', 'unknown', null, 0])
    await assert.rejects(tracker.analyze(pcm(), {postprocessing}), /postprocessing/);
  assert.equal(h.state.fetches, 0); assert.equal(h.state.runs, 0);
  await tracker.analyze(pcm());
  const runs = h.state.runs;
  await assert.rejects(tracker.analyze(pcm(), {postprocessing: 'bad'}), /postprocessing/);
  assert.equal(h.state.runs, runs);
  await tracker.analyze(pcm(), {postprocessing: 'dbn'});
  assert.equal(h.state.creates, 1);
  await tracker.dispose();
});
