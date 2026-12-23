// Runs the trained U-Nets off the main thread so the page stays responsive.
import * as ort from "./ort/ort.wasm.min.mjs";
import { SIZE, preprocess } from "./imaging.js";

ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers that threads need

const sessions = {};

async function download(dataset, { url, bytes }) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Model download failed (HTTP ${response.status})`);
  const data = new Uint8Array(bytes);
  const reader = response.body.getReader();
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > bytes) throw new Error("Model file has an unexpected size");
    data.set(value, received);
    received += value.length;
    postMessage({ type: "progress", dataset, received, total: bytes });
  }
  if (received !== bytes) throw new Error("Model download was incomplete");
  return data;
}

function getSession(dataset, model) {
  sessions[dataset] ??= download(dataset, model)
    .then((data) => {
      postMessage({ type: "progress", dataset, received: 1, total: 1 });
      return ort.InferenceSession.create(data, { executionProviders: ["wasm"] });
    })
    .catch((error) => {
      delete sessions[dataset]; // allow a retry
      throw error;
    });
  return sessions[dataset];
}

onmessage = async ({ data: { id, dataset, model, rgba, width, height } }) => {
  try {
    const session = await getSession(dataset, model);
    const input = new ort.Tensor("float32", preprocess(rgba, width, height), [1, SIZE, SIZE, 3]);
    const start = performance.now();
    const output = await session.run({ [session.inputNames[0]]: input });
    const prob = Float32Array.from(output[session.outputNames[0]].data);
    postMessage({ type: "result", id, prob, ms: performance.now() - start }, [prob.buffer]);
  } catch (error) {
    postMessage({ type: "error", id, message: String(error?.message ?? error) });
  }
};
