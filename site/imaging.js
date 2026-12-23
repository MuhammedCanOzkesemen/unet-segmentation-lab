// Image preprocessing and scoring. The bilinear resize is a port of Pillow's
// 8-bit algorithm, because the models were trained on images resized by Pillow.
export const SIZE = 128;
const PRECISION = 22;

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = filterScale;
  const out = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const min = Math.max(0, Math.trunc(center - support + 0.5));
    const max = Math.min(inSize, Math.trunc(center + support + 0.5));
    const weights = [];
    let total = 0;
    for (let x = min; x < max; x++) {
      const w = Math.max(0, 1 - Math.abs((x + 0.5 - center) / filterScale));
      weights.push(w);
      total += w;
    }
    out.push({ min, weights: weights.map((w) => Math.trunc(0.5 + (w / total) * 2 ** PRECISION)) });
  }
  return out;
}

const HALF = 2 ** (PRECISION - 1);
const toByte = (sum) => Math.max(0, Math.min(255, Math.floor(sum / 2 ** PRECISION)));

/** Resize RGBA bytes to RGB bytes, horizontally then vertically, as Pillow does. */
export function resizeBilinear(rgba, width, height, outW = SIZE, outH = SIZE) {
  const horizontal = coefficients(width, outW);
  const vertical = coefficients(height, outH);
  const mid = new Uint8Array(outW * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < outW; x++) {
      const { min, weights } = horizontal[x];
      for (let c = 0; c < 3; c++) {
        let sum = HALF;
        for (let k = 0; k < weights.length; k++) sum += rgba[(y * width + min + k) * 4 + c] * weights[k];
        mid[(y * outW + x) * 3 + c] = toByte(sum);
      }
    }
  }
  const out = new Uint8Array(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    const { min, weights } = vertical[y];
    for (let i = 0; i < outW * 3; i++) {
      let sum = HALF;
      for (let k = 0; k < weights.length; k++) sum += mid[(min + k) * outW * 3 + i] * weights[k];
      out[y * outW * 3 + i] = toByte(sum);
    }
  }
  return out;
}

/** RGBA image -> Float32 tensor data, 128x128x3 in [0, 1]. */
export function preprocess(rgba, width, height) {
  return Float32Array.from(resizeBilinear(rgba, width, height), (v) => v / 255);
}

/** Nearest-neighbour mask resize. */
export function resizeNearest(mask, width, height, outW, outH) {
  const out = new Uint8Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) * height) / outH));
    for (let x = 0; x < outW; x++) {
      out[y * outW + x] = mask[sy * width + Math.min(width - 1, Math.floor(((x + 0.5) * width) / outW))];
    }
  }
  return out;
}

export const threshold = (prob, t) => Uint8Array.from(prob, (p) => (p >= t ? 1 : 0));

/** Dice, IoU and pixel accuracy, as defined in section 9 of the handout. */
export function score(truth, pred, eps = 1e-7) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < truth.length; i++) {
    if (truth[i] && pred[i]) tp++;
    else if (pred[i]) fp++;
    else if (truth[i]) fn++;
  }
  return {
    dice: (2 * tp + eps) / (2 * tp + fp + fn + eps),
    iou: (tp + eps) / (tp + fp + fn + eps),
    accuracy: (truth.length - fp - fn) / truth.length,
  };
}
