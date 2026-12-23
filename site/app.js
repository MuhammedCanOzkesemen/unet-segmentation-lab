import { SIZE, resizeNearest, score, threshold } from "./imaging.js";

const $ = (id) => document.getElementById(id);
const site = await (await fetch("data.json", { cache: "no-cache" })).json();
const COLOURS = { ok: [0, 184, 148], fp: [244, 114, 48], fn: [37, 125, 224] };
const MAX_SIDE = 4096; // larger uploads are reduced first (mobile canvas limits)
const state = { dataset: "penn_fudan", request: 0, current: null };

// ---------------------------------------------------------------- helpers
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

function stats(target, values) {
  target.replaceChildren(...values.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value))));
}

async function readPixels(blob) {
  const options = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
  const bitmap = await createImageBitmap(blob, options).catch(() => createImageBitmap(blob));
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = el("canvas", { width: Math.max(1, Math.round(bitmap.width * scale)), height: Math.max(1, Math.round(bitmap.height * scale)) });
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  return { canvas, data, width: canvas.width, height: canvas.height };
}

async function fetchBlob(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}`);
  return response.blob();
}

// ---------------------------------------------------------------- inference
const pending = new Map();
let worker;
function startWorker() {
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      if (data.dataset !== state.dataset) return;
      const share = data.received / data.total;
      $("progress").hidden = share >= 1;
      $("progress").value = share;
      setStatus(share < 1 ? `Downloading the model: ${Math.round(share * 100)}%` : "Running the model…");
      return;
    }
    const waiter = pending.get(data.id);
    pending.delete(data.id);
    if (data.type === "result") waiter?.resolve(data);
    else waiter?.reject(new Error(data.message));
  };
  worker.onerror = (event) => {
    for (const waiter of pending.values()) waiter.reject(new Error(event.message || "The model could not start"));
    pending.clear();
    startWorker();
  };
}
startWorker();

function infer(id, dataset, image) {
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    const rgba = image.data.slice();
    worker.postMessage({ id, dataset, model: site[dataset].model, rgba, width: image.width, height: image.height }, [rgba.buffer]);
  });
}

async function run(loadImage, sample = null) {
  const id = ++state.request, dataset = state.dataset;
  document.body.dataset.state = "busy";
  $("panels").classList.add("busy");
  $("progress").hidden = true;
  setStatus("Running the model…");
  for (const button of $("samples").children) button.setAttribute("aria-pressed", String(button.dataset.name === sample?.name));
  try {
    const image = await loadImage();
    const truth = sample && await readPixels(await fetchBlob(sample.mask));
    if (id !== state.request) return;
    const { prob, ms } = await infer(id, dataset, image);
    if (id !== state.request) return; // a newer request replaced this one
    state.current = { image, prob, sample, truth: truth && {
      width: truth.width, height: truth.height,
      mask: Uint8Array.from({ length: truth.width * truth.height }, (_, i) => (truth.data[i * 4] > 127 ? 1 : 0)) } };
    draw();
    setStatus(`Done in ${(ms / 1000).toFixed(1)} s on this device.`);
    document.body.dataset.state = "done";
  } catch (error) {
    if (id !== state.request) return;
    state.current = null;
    clearOutput();
    setStatus(error.name === "InvalidStateError" || error.name === "EncodingError"
      ? "This file could not be read as an image. Try another PNG or JPEG." : `Something went wrong: ${error.message}`, true);
    document.body.dataset.state = "error";
  } finally {
    if (id === state.request) {
      $("panels").classList.remove("busy");
      $("progress").hidden = true;
    }
  }
}

// ---------------------------------------------------------------- drawing
function clearOutput() {
  $("panels").replaceChildren();
  $("live").replaceChildren();
  $("live-note").textContent = "";
  $("key").hidden = true;
}

function panel(title, width, height, paint) {
  const canvas = el("canvas", { width, height });
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", title);
  paint(canvas.getContext("2d"));
  return el("figure", {}, canvas, el("figcaption", {}, title));
}

function draw() {
  const { image, prob, truth, sample } = state.current;
  const cut = Number($("threshold").value);
  const scale = Math.min(1, 640 / Math.max(image.width, image.height));
  const w = Math.max(1, Math.round(image.width * scale)), h = Math.max(1, Math.round(image.height * scale));
  const small = threshold(prob, cut);
  const mask = resizeNearest(small, SIZE, SIZE, w, h);
  const shown = truth && resizeNearest(truth.mask, truth.width, truth.height, w, h);

  const photo = (context) => {
    context.imageSmoothingQuality = "high";
    context.drawImage(image.canvas, 0, 0, w, h);
  };
  const binary = (values) => (context) => {
    const pixels = context.createImageData(w, h);
    values.forEach((v, i) => pixels.data.set([v * 255, v * 255, v * 255, 255], i * 4));
    context.putImageData(pixels, 0, 0);
  };
  const tint = (colourOf) => (context) => {
    photo(context);
    const pixels = context.getImageData(0, 0, w, h);
    for (let i = 0; i < w * h; i++) {
      const colour = colourOf(i);
      if (colour) for (let c = 0; c < 3; c++) pixels.data[i * 4 + c] = 0.45 * pixels.data[i * 4 + c] + 0.55 * colour[c];
    }
    context.putImageData(pixels, 0, 0);
  };

  const panels = [panel("Original image", w, h, photo)];
  if (truth) panels.push(panel("Ground-truth mask", w, h, binary(shown)));
  panels.push(panel("Predicted mask", w, h, binary(mask)), panel("Overlay", w, h, tint((i) => mask[i] && COLOURS.ok)));
  if (truth) {
    panels.push(panel("Error map", w, h, tint((i) =>
      shown[i] ? (mask[i] ? COLOURS.ok : COLOURS.fn) : mask[i] && COLOURS.fp)));
  }
  $("panels").replaceChildren(...panels);
  $("key").hidden = !truth;

  if (truth) {
    const s = score(resizeNearest(truth.mask, truth.width, truth.height, SIZE, SIZE), small);
    stats($("live"), [["Dice", s.dice.toFixed(3)], ["IoU", s.iou.toFixed(3)], ["Pixel accuracy", s.accuracy.toFixed(3)]]);
    Object.assign($("live").dataset, { dice: s.dice, iou: s.iou, sample: sample.name });
    $("live-note").textContent = `Test image ${sample.name}, scored just now from the prediction above.`;
  } else {
    const share = small.reduce((a, b) => a + b, 0) / small.length;
    stats($("live"), [[`Area predicted as ${site[state.dataset].target}`, `${(share * 100).toFixed(1)}%`]]);
    delete $("live").dataset.sample;
    $("live-note").textContent = "Dice and IoU need a ground-truth mask, so they are shown for the test images only.";
  }
}

// ---------------------------------------------------------------- results
const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function lineChart(title, history, key, best) {
  const W = 500, H = 260, L = 46, R = 12, T = 12, B = 38;
  const series = [["Training", history[key], "var(--train)"], ["Validation", history[`val_${key}`], "var(--val)"]];
  const all = series.flatMap((s) => s[1]), n = history[key].length;
  const step = [0.01, 0.02, 0.05, 0.1, 0.2].find((s) => (Math.max(...all) - Math.min(...all)) / s <= 6) ?? 0.5;
  const low = Math.floor(Math.min(...all) / step) * step, high = Math.ceil(Math.max(...all) / step) * step;
  const x = (e) => L + ((e - 1) / Math.max(1, n - 1)) * (W - L - R), y = (v) => T + ((high - v) / (high - low)) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title} per epoch, training and validation` });
  for (let v = low; v <= high + 1e-9; v += step) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "#e6e6e6" }),
      svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
  }
  for (let e = 5; e <= n; e += 5) root.append(svg("text", { x: x(e), y: H - 20, "text-anchor": "middle" }, e));
  root.append(svg("text", { x: (L + W - R) / 2, y: H - 3, "text-anchor": "middle" }, "Epoch"),
    svg("line", { x1: x(best), x2: x(best), y1: T, y2: H - B, stroke: "#777", "stroke-dasharray": "2 3" }));
  for (const [, values, colour] of series) {
    root.append(svg("polyline", { points: values.map((v, i) => `${x(i + 1)},${y(v)}`).join(" "), fill: "none",
      style: `stroke:${colour}`, "stroke-width": 2, "stroke-linejoin": "round" }));
  }
  const cursor = svg("line", { y1: T, y2: H - B, stroke: "#191919", visibility: "hidden" });
  root.append(cursor);
  const legend = el("div", { className: "legend" });
  const show = (epoch) => legend.replaceChildren(el("span", {}, epoch ? `Epoch ${epoch}` : `Saved at epoch ${best}`),
    ...series.map(([name, values, colour]) => {
      const line = el("i");
      line.style.background = colour;
      return el("span", {}, line, epoch ? `${name} ${values[epoch - 1].toFixed(3)}` : name);
    }));
  show();
  root.addEventListener("pointermove", (event) => {
    const box = root.getBoundingClientRect(), px = ((event.clientX - box.left) / box.width) * W;
    const epoch = Math.max(1, Math.min(n, Math.round(1 + ((px - L) / (W - L - R)) * (n - 1))));
    cursor.setAttribute("x1", x(epoch)), cursor.setAttribute("x2", x(epoch)), cursor.setAttribute("visibility", "visible");
    show(epoch);
  });
  root.addEventListener("pointerleave", () => { cursor.setAttribute("visibility", "hidden"); show(); });
  return el("div", { className: "chart" }, el("h3", {}, title), legend, root);
}

function table(head, rows) {
  return el("div", { className: "table", tabIndex: 0 }, el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", {}, h)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, c)))))));
}

function figure(name, caption, maxWidth) {
  const img = el("img", { src: `results/${state.dataset}/${name}.png`, alt: caption, loading: "lazy" });
  img.style.maxWidth = maxWidth;
  return el("figure", {}, img, el("figcaption", {}, caption));
}

function showResults() {
  const d = site[state.dataset], chosen = d.variants[d.deployed], t = chosen.test, f = (v) => v.toFixed(3);
  const summary = el("dl", { className: "stats" });
  stats(summary, [["Dice", f(t.dice_mean)], ["IoU", f(t.iou_mean)], ["Pixel accuracy", f(t.pixel_accuracy)], ["Loss (BCE)", f(t.loss)]]);
  const discussion = el("div", { className: "prose" });
  discussion.innerHTML = d.discussion_html; // built from our own Markdown file
  $("results").replaceChildren(
    el("p", { className: "note" }, `Mean scores over ${t.images} ${d.title} test images the model never saw, at threshold 0.5. For comparison, predicting `
      + `only background would score ${f(d.trivial_test.all_background_accuracy)} pixel accuracy, and predicting only ${d.target} would score ${f(d.trivial_test.all_foreground_dice)} Dice.`),
    summary,
    el("div", { className: "charts" }, lineChart("Loss", chosen.history, "loss", chosen.best_epoch),
      lineChart("Pixel accuracy", chosen.history, "accuracy", chosen.best_epoch)),
    el("h3", {}, "Configurations"),
    table(["Configuration", "Validation Dice", "Test Dice", "Test IoU", "Test accuracy", "Test loss"],
      Object.entries(d.variants).map(([k, v]) => [
        (k === "baseline" ? "Handout" : "Handout + augmentation") + (k === d.deployed ? " (used here)" : ""),
        f(v.val.dice_mean), f(v.test.dice_mean), f(v.test.iou_mean), f(v.test.pixel_accuracy), f(v.test.loss)])),
    el("p", { className: "note" }, Object.keys(d.variants).length > 1
      ? "The model used here was chosen by validation Dice, not by test results."
      : "Only the handout configuration was completed for this dataset."),
    el("h3", {}, "Test predictions"),
    figure("test_predictions", "Eight test images evenly spaced from the lowest to the highest Dice.", "700px"),
    el("h3", {}, "Where it fails"),
    figure("worst_cases", "The five lowest-scoring test images.", "100%"),
    el("h3", {}, "Pixel confusion matrix"),
    figure("confusion_matrix", "Test pixels as a share of each true class.", "420px"),
    el("details", {}, el("summary", {}, `Scores for all ${d.per_image.length} test images`),
      table(["Image", "Dice", "IoU"], d.per_image.map((r) => [r.image, f(r.dice), f(r.iou)]))),
    el("h3", {}, "Training examples"),
    figure("dataset_samples", `Images and binary masks. White (1) is ${d.target}, black (0) is background.`, "100%"),
    discussion);
}

// ---------------------------------------------------------------- page
const runSample = (sample) => run(async () => readPixels(await fetchBlob(sample.image)), sample);

function selectDataset(dataset) {
  state.dataset = dataset;
  state.current = null;
  clearOutput();
  $("file").value = "";
  $("medical").hidden = dataset !== "liver";
  $("samples").replaceChildren(...site[dataset].samples.map((sample) => {
    const button = el("button", { type: "button", title: sample.name, onclick: () => runSample(sample) },
      el("img", { src: sample.image, alt: `Test image ${sample.name}` }));
    button.dataset.name = sample.name;
    return button;
  }));
  showResults();
  runSample(site[dataset].samples[0]);
}

for (const [key, d] of Object.entries(site)) {
  $("models").append(el("label", {}, el("input", { type: "radio", name: "model", value: key,
    checked: key === state.dataset, onchange: () => selectDataset(key) }), d.title));
}
$("threshold").oninput = () => {
  $("threshold-value").value = Number($("threshold").value).toFixed(2);
  if (state.current) draw();
};
const upload = (file) => file && run(() => readPixels(file));
$("file").onchange = (event) => { upload(event.target.files[0]); event.target.value = ""; };
$("drop").ondragover = (event) => { event.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (event) => { event.preventDefault(); $("drop").classList.remove("over"); upload(event.dataTransfer.files[0]); };
selectDataset(state.dataset);
