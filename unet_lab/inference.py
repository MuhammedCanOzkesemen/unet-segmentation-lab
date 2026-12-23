"""CPU inference with ONNX Runtime, plus the overlay images used by the app and report."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import IMG_SIZE, THRESHOLD
from .data import preprocess_image, resize_mask

# Validated colour-blind-safe trio
CORRECT, FALSE_POSITIVE, MISSED = (0, 184, 148), (244, 114, 48), (37, 125, 224)


class Segmenter:
    def __init__(self, model_path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2  # small free-tier CPUs
        self.session = ort.InferenceSession(str(Path(model_path)), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image: Image.Image) -> np.ndarray:
        """Foreground probability map, shape (128, 128), values in [0, 1]."""
        batch = preprocess_image(image)[None]
        return self.session.run(None, {self.input_name: batch})[0][0, ..., 0]


def probability_to_mask(prob, size, threshold=THRESHOLD):
    """Threshold at 128x128, then nearest-neighbour resize to size = (width, height)."""
    return resize_mask((prob >= threshold).astype(np.uint8), size)


def _blend(image, regions, alpha):
    out = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    for region, colour in regions:
        out[region] = (1 - alpha) * out[region] + alpha * np.array(colour, dtype=np.float32)
    return out.round().astype(np.uint8)


def overlay(image, mask, colour=CORRECT, alpha=0.5):
    return _blend(image, [(mask > 0, colour)], alpha)


def error_map(image, truth, mask, alpha=0.6):
    """Green = correct foreground, orange = false positive, blue = missed."""
    t, p = truth > 0, mask > 0
    return _blend(image, [(t & p, CORRECT), (~t & p, FALSE_POSITIVE), (t & ~p, MISSED)], alpha)


def display_size(image, longest=512):
    """Size used to draw results without changing the aspect ratio."""
    scale = min(1.0, longest / max(image.size))
    return max(1, round(image.width * scale)), max(1, round(image.height * scale))


__all__ = ["Segmenter", "probability_to_mask", "overlay", "error_map", "display_size", "IMG_SIZE"]
