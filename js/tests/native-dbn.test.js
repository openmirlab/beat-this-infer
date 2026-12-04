/** Native Python bar_tracking comparison on fresh short real-model logits.
 * Reads: compact source-generated fixture (no PCM), the actual JS DBN entry. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dbnBeatsFromLogits } from '../dbn.js';
const fixture=JSON.parse(readFileSync(new URL('./fixtures/beat-this-native-dbn.json',import.meta.url)));
for (const c of fixture.cases) {
  test(`exact native Python DBN: ${c.profile}/${c.name}`, () => {
    const got=dbnBeatsFromLogits(c.beat,c.downbeat);
    assert.ok(c.beats.length>0, 'nonempty native beats required');
    assert.ok(c.downbeats.length>0, 'nonempty native downbeats required');
    assert.deepEqual(got,{beats:c.beats,downbeats:c.downbeats});
  });
}
