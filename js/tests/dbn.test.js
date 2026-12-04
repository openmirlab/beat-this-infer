/** Exact madmom goldens and deterministic pulse/noise regressions from audiorective f7f160c. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dbnBeatsFromLogits } from '../dbn.js';
import { beatsFromLogits } from '../peaks.js';

const madmom = JSON.parse(readFileSync(new URL('./fixtures/beat-this-dbn-madmom.json', import.meta.url), 'utf8'));
const FPS = 50;
function spikes(frames, beatFrames, downFrames) {
  const beat = new Float32Array(frames).fill(-8);
  const downbeat = new Float32Array(frames).fill(-8);
  for (const f of beatFrames) if (f >= 0 && f < frames) beat[f] = 8;
  for (const f of downFrames) if (f >= 0 && f < frames) downbeat[f] = 8;
  return { beat, downbeat };
}
function pulse(gaps, start, perBar) {
  const beats = [], downs = [];
  let t = start;
  gaps.forEach((gap, k) => {
    beats.push(Math.round(t));
    if (k % perBar === 0) downs.push(Math.round(t));
    t += gap;
  });
  return { beats, downs, end: Math.round(t) };
}
const worst = (found, truth) => found.reduce((w, t) =>
  Math.max(w, Math.min(...truth.map((u) => Math.abs(t - u) * FPS))), 0);

test('DBN: clean 120 BPM 4/4 pulse has every beat and every fourth downbeat exactly', () => {
  const { beats, downs, end } = pulse(Array(80).fill(25), 10, 4);
  const { beat, downbeat } = spikes(end + 10, beats, downs);
  const result = dbnBeatsFromLogits(beat, downbeat);
  assert.deepEqual(result.beats.map(t => Math.round(t * FPS)), beats);
  assert.deepEqual(result.downbeats.map(t => Math.round(t * FPS)), downs);
});

test('DBN: 3/4 pulse at 36 frames per beat has bars of three', () => {
  const { beats, downs, end } = pulse(Array(60).fill(36), 12, 3);
  const { beat, downbeat } = spikes(end + 10, beats, downs);
  const result = dbnBeatsFromLogits(beat, downbeat);
  assert.equal(result.beats.length, beats.length);
  assert.deepEqual(result.downbeats.map(t => Math.round(t * FPS)), downs);
});

test('DBN: follows a 100 to 140 BPM tempo ramp', () => {
  const gaps = Array.from({ length: 90 }, (_, k) => 30 - (9 * k) / 89);
  const { beats, downs, end } = pulse(gaps, 10, 4);
  const { beat, downbeat } = spikes(end + 10, beats, downs);
  const result = dbnBeatsFromLogits(beat, downbeat);
  assert.equal(result.beats.length, beats.length);
  assert.ok(worst(result.beats, beats.map(f => f / FPS)) <= 1);
  assert.equal(result.downbeats.length, downs.length);
});

test('DBN: fills three missed beats where minimal leaves holes', () => {
  const { beats, downs, end } = pulse(Array(60).fill(25), 10, 4);
  const missing = new Set([beats[20], beats[21], beats[22]]);
  const { beat, downbeat } = spikes(end + 10,
    beats.filter(f => !missing.has(f)), downs.filter(f => !missing.has(f)));
  const result = dbnBeatsFromLogits(beat, downbeat);
  assert.equal(beatsFromLogits(beat, downbeat).beats.length, beats.length - 3);
  assert.equal(result.beats.length, beats.length);
  assert.ok(worst(result.beats, beats.map(f => f / FPS)) <= 1);
});

test('DBN: below-threshold silence and empty input return empty times', () => {
  assert.deepEqual(dbnBeatsFromLogits(new Float32Array(1000).fill(-8), new Float32Array(1000).fill(-8)), { beats: [], downbeats: [] });
  assert.deepEqual(dbnBeatsFromLogits(new Float32Array(), new Float32Array()), { beats: [], downbeats: [] });
});

test('DBN: deterministic noise has finite increasing times and downbeats contained in beats', () => {
  let state = 5;
  const noise = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state / 4294967296) * 16 - 10;
  };
  const beat = Float32Array.from({ length: 3000 }, noise);
  const downbeat = Float32Array.from({ length: 3000 }, noise);
  const { beats, downbeats } = dbnBeatsFromLogits(beat, downbeat);
  assert.ok(beats.length > 0);
  assert.ok(beats.every((t, i) => Number.isFinite(t) && (i === 0 || t > beats[i - 1])));
  assert.ok(downbeats.every((t, i) => Number.isFinite(t) && (i === 0 || t > downbeats[i - 1]) && beats.includes(t)));
});

for (const c of madmom.cases) test(`DBN: exact madmom golden ${c.name}`, () => {
  const result = dbnBeatsFromLogits(c.beat, c.downbeat);
  assert.deepEqual(result.beats, c.beats);
  assert.deepEqual(result.downbeats, c.downbeats);
});
