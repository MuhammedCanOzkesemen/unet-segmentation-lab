"""Segmentation metrics (section 9 of the handout)."""
import numpy as np

from .config import THRESHOLD


def calculate_dice_iou(y_true, y_pred, threshold=THRESHOLD, eps=1e-7):
    """Dice and IoU of one mask pair, exactly as given in the handout."""
    y_true = (y_true > 0.5).astype(np.float32)
    y_pred = (y_pred >= threshold).astype(np.float32)
    intersection = np.sum(y_true * y_pred)
    total = np.sum(y_true) + np.sum(y_pred)
    union = np.sum(np.maximum(y_true, y_pred))
    return float((2.0 * intersection + eps) / (total + eps)), float((intersection + eps) / (union + eps))


def confusion(y_true, y_pred, threshold=THRESHOLD):
    """Pixel counts over a whole set."""
    t, p = np.asarray(y_true) > 0.5, np.asarray(y_pred) >= threshold
    return {"tp": int((t & p).sum()), "fp": int((~t & p).sum()),
            "fn": int((t & ~p).sum()), "tn": int((~t & ~p).sum())}


def binary_crossentropy(y_true, y_pred, eps=1e-7):
    p = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1 - eps)
    t = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def summarise(y_true, y_pred, threshold=THRESHOLD):
    """Mean per-image and pooled scores for a set of masks."""
    per_image = np.array([calculate_dice_iou(t, p, threshold) for t, p in zip(y_true, y_pred)])
    c = confusion(y_true, y_pred, threshold)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {
        "images": len(per_image),
        "dice_mean": float(per_image[:, 0].mean()), "dice_std": float(per_image[:, 0].std()),
        "iou_mean": float(per_image[:, 1].mean()), "iou_std": float(per_image[:, 1].std()),
        "dice_pooled": 2 * tp / max(2 * tp + fp + fn, 1), "iou_pooled": tp / max(tp + fp + fn, 1),
        "pixel_accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "confusion": c,
    }
