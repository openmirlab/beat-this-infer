/** Optional declaration smoke check with the caller's actual onnxruntime-web. */
import * as ort from 'onnxruntime-web/wasm';
import { createBeatThis, type BeatThisResult } from '../index.js';
const tracker = createBeatThis({ ort, model: 'final0', postprocessing: 'dbn' });
const result: Promise<BeatThisResult> = tracker.analyze(new Float32Array(22050), { postprocessing: 'minimal' });
void result;
void tracker.dispose();
