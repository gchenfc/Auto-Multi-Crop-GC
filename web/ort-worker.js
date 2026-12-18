/* eslint-disable no-restricted-globals */
/**
 * Web Worker for EfficientNetV2 ONNX orientation classification (0, 90, 180, 270 CW)
 * using onnxruntime-web (WebGPU with WASM fallback) and browser Cache API persistence.
 */

const ORT_VERSION = '1.20.1';
const ORT_SCRIPT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.min.js`;
const ORT_WASM_PATH = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const MODEL_URL = 'https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/resolve/main/orientation_model_v2_0.9882.onnx';
const CACHE_NAME = 'auto-multi-crop-models-v1';

const CLASS_TO_ANGLE = [0, 90, 180, 270];
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let sessionPromise = null;
let activeProvider = 'wasm';

async function fetchModelWithCache(onProgress) {
  let cache = null;
  try {
    if (typeof caches !== 'undefined') {
      cache = await caches.open(CACHE_NAME);
      const cachedResp = await cache.match(MODEL_URL);
      if (cachedResp) {
        onProgress({ stage: 'cache', loaded: 1, total: 1 });
        return await cachedResp.arrayBuffer();
      }
    }
  } catch (_) {
    // Ignore Cache API errors (e.g., private browsing) and fall back to network fetch
  }

  const response = await fetch(MODEL_URL);
  if (!response.ok) {
    throw new Error(`Failed to download ONNX model: HTTP ${response.status}`);
  }

  const contentLength = Number(response.headers.get('content-length') || 0);
  if (!response.body) {
    const buf = await response.arrayBuffer();
    return buf;
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress({ stage: 'download', loaded, total: contentLength });
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if (cache) {
    try {
      const cacheResp = new Response(merged.buffer.slice(0), {
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(merged.byteLength)
        }
      });
      await cache.put(MODEL_URL, cacheResp);
    } catch (_) {
      // Cache quota exceeded or unavailable; non-fatal
    }
  }

  return merged.buffer;
}

async function ensureSession() {
  if (sessionPromise) return sessionPromise;

  sessionPromise = (async () => {
    self.importScripts(ORT_SCRIPT_URL);
    const ort = self.ort;
    ort.env.wasm.wasmPaths = ORT_WASM_PATH;
    ort.env.wasm.numThreads = 1; // Works without COOP/COEP SharedArrayBuffer headers

    const modelBuffer = await fetchModelWithCache((progress) => {
      self.postMessage({ type: 'modelProgress', ...progress });
    });

    self.postMessage({ type: 'modelProgress', stage: 'initializing', loaded: 1, total: 1 });

    // Try WebGPU first if available, then fall back to WASM
    if (typeof navigator !== 'undefined' && navigator.gpu) {
      try {
        const session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['webgpu', 'wasm']
        });
        activeProvider = 'webgpu';
        return { ort, session, provider: activeProvider };
      } catch (_) {
        // Fall through to WASM
      }
    }

    const session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ['wasm']
    });
    activeProvider = 'wasm';
    return { ort, session, provider: activeProvider };
  })();

  return sessionPromise;
}

function preprocessBitmap(imageBitmap) {
  const size = 224;
  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imageBitmap, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  const area = size * size;
  const tensorData = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;

    tensorData[i] = (r - MEAN[0]) / STD[0];
    tensorData[area + i] = (g - MEAN[1]) / STD[1];
    tensorData[2 * area + i] = (b - MEAN[2]) / STD[2];
  }

  return tensorData;
}

async function classifyOrientation(imageBitmap) {
  try {
    const { ort, session, provider } = await ensureSession();
    const inputData = preprocessBitmap(imageBitmap);
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);

    const outputs = await session.run({ [inputName]: tensor });
    const logits = outputs[outputName].data;

    let maxLogit = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }

    let sumExp = 0;
    const probs = new Float32Array(logits.length);
    for (let i = 0; i < logits.length; i++) {
      probs[i] = Math.exp(logits[i] - maxLogit);
      sumExp += probs[i];
    }

    let bestIdx = 0;
    let bestProb = -1;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i] / sumExp;
      if (p > bestProb) {
        bestProb = p;
        bestIdx = i;
      }
    }

    return {
      angle: CLASS_TO_ANGLE[bestIdx] ?? 0,
      confidence: bestProb,
      provider
    };
  } finally {
    imageBitmap.close();
  }
}

self.onmessage = async (e) => {
  const { id, action, payload } = e.data;
  try {
    if (action === 'init') {
      const { provider } = await ensureSession();
      self.postMessage({ id, ok: true, result: { provider } });
    } else if (action === 'classify') {
      const result = await classifyOrientation(payload.bitmap);
      self.postMessage({ id, ok: true, result });
    } else {
      throw new Error(`Unknown ort-worker action: ${action}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
