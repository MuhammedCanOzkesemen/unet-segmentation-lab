"""Turn training runs into metrics, figures, sample images and deployable models.

    python -m unet_lab.report --data-dir data --runs-dir runs

Everything is computed from the saved model probabilities; TensorFlow is not needed.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from . import data
from .config import DATASETS, ROOT, THRESHOLD
from .inference import CORRECT, FALSE_POSITIVE, MISSED, error_map
from .metrics import binary_crossentropy, calculate_dice_iou, summarise

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
VARIANTS = ("baseline", "augmented")
N_SAMPLES = 8
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.dpi": 130})


def scores(y, p, threshold=THRESHOLD):
    return {"threshold": float(threshold), "loss": binary_crossentropy(y, p), **summarise(y, p, threshold)}


def tune_threshold(y, p):
    """Threshold with the best mean Dice on validation data only."""
    grid = np.round(np.arange(0.2, 0.81, 0.05), 2)
    return float(max(grid, key=lambda t: summarise(y, p, t)["dice_mean"]))


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def show(ax, image, title=None, mask=False):
    ax.imshow(image, **({"cmap": "gray", "vmin": 0, "vmax": 1, "interpolation": "nearest"} if mask else {}))
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def plot_pairs(x, y, pairs, target, path):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.1), layout="constrained")
    for k in range(5):
        show(axes[0, k], x[k], pairs[k].key)
        show(axes[1, k], y[k, ..., 0], f"{y[k].mean():.0%} {target}", mask=True)
    axes[0, 0].set_ylabel("Image")
    axes[1, 0].set_ylabel("Mask (white = 1)")
    save(fig, path)


def plot_history(history, best_epoch, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, key, title in ((axes[0], "loss", "Binary cross-entropy loss"), (axes[1], "accuracy", "Pixel accuracy")):
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], color=BLUE, lw=2, label="Training")
        ax.plot(epochs, history["val_" + key], color=ORANGE, lw=2, label="Validation")
        ax.axvline(best_epoch, color=MUTED, lw=1, ls=":", label=f"Saved weights (epoch {best_epoch})")
        ax.set_title(title, loc="left"), ax.set_xlabel("Epoch")
        ax.grid(axis="y", color=GRID), ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    save(fig, path)


def plot_predictions(x, y, p, pairs, order, target, path):
    fig, axes = plt.subplots(len(order), 3, figsize=(7.4, 2.5 * len(order)), layout="constrained")
    for row, i in zip(axes, order):
        dice, iou = calculate_dice_iou(y[i], p[i])
        show(row[0], x[i])
        row[0].set_ylabel(pairs[i].key, fontsize=8)
        show(row[1], y[i, ..., 0], mask=True)
        show(row[2], (p[i, ..., 0] >= THRESHOLD).astype(float), mask=True)
        row[2].set_xlabel(f"Dice {dice:.3f}   IoU {iou:.3f}")
    for ax, t in zip(axes[0], ("Original image", f"Ground truth ({target})", "U-Net prediction")):
        ax.set_title(t, fontsize=10)
    save(fig, path)


def plot_errors(x, y, p, pairs, order, path):
    fig, axes = plt.subplots(1, len(order), figsize=(2.7 * len(order), 3.3), layout="constrained")
    for ax, i in zip(axes, order):
        im = Image.fromarray((x[i] * 255).round().astype(np.uint8))
        show(ax, error_map(im, y[i, ..., 0], p[i, ..., 0] >= THRESHOLD),
             f"{pairs[i].key}\nDice {calculate_dice_iou(y[i], p[i])[0]:.3f}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in (CORRECT, FALSE_POSITIVE, MISSED)]
    fig.legend(handles, ["Correct", "False positive", "Missed"], loc="outside lower center", ncols=3, frameon=False)
    save(fig, path)


def plot_confusion(c, target, path):
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
    share = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.9), layout="constrained")
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (r, k), v in np.ndenumerate(share):
        ax.text(k, r, f"{v:.1%}\n{int(m[r, k]):,} px", ha="center", va="center", color="white" if v > 0.5 else INK)
    names = ["background", target]
    ax.set_xticks([0, 1], names), ax.set_yticks([0, 1], names, rotation=90, va="center")
    ax.set_xlabel("Predicted"), ax.set_ylabel("True")
    ax.spines[:].set_visible(False), ax.tick_params(length=0)
    save(fig, path)


def write_samples(pairs, order, folder):
    """Original test images and full-resolution ground truth, spread from worst to best Dice."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for i in order:
        pair, name = pairs[i], pairs[i].key.replace("/", "_")
        shutil.copyfile(pair.image, folder / f"{name}{pair.image.suffix}")
        Image.fromarray(data.load_mask(pair) * 255).save(folder / f"{name}_mask.png", optimize=True)


def build(dataset, data_dir, runs_dir, root=ROOT):
    target = DATASETS[dataset]["target"]
    out = root / "results" / dataset
    out.mkdir(parents=True, exist_ok=True)
    pairs, _ = data.find_pairs(dataset, Path(data_dir))
    split = data.load_split(dataset, pairs)
    arrays = {k: data.load_arrays(v) for k, v in split.items()}
    y_val, y_test = arrays["val"][1], arrays["test"][1]

    report, probs = {"dataset": dataset, "variants": {}}, {}
    for variant in VARIANTS:
        run = Path(runs_dir) / f"{dataset}_{variant}"
        if not (run / "run.json").exists():
            continue
        z = np.load(run / "predictions.npz")
        val, test = (z[k].astype(np.float32) for k in ("val", "test"))
        tuned = tune_threshold(y_val, val)
        history = json.loads((run / "history.json").read_text())
        probs[variant] = test
        report["variants"][variant] = {
            "run": json.loads((run / "run.json").read_text()), "history": history,
            "val": scores(y_val, val), "test": scores(y_test, test),
            "test_tuned_threshold": scores(y_test, test, tuned)}

    # The deployed model is chosen on validation Dice; the test set plays no part.
    best = max(report["variants"], key=lambda v: report["variants"][v]["val"]["dice_mean"])
    report["deployed"] = best
    # Reference points any useful model must beat
    report["trivial_test"] = {
        "all_background_accuracy": float(1 - y_test.mean()),
        "all_foreground_dice": summarise(y_test, np.ones_like(y_test))["dice_mean"]}
    x, p, items = arrays["test"][0], probs[best], split["test"]
    rows = [(q.key, q.group, *calculate_dice_iou(t, r)) for q, t, r in zip(items, y_test, p)]
    with open(out / "per_image.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("image", "group", "dice", "iou"), *rows])
    report["test_by_group"] = {
        g: {"images": sum(r[1] == g for r in rows),
            "dice_mean": float(np.mean([r[2] for r in rows if r[1] == g])),
            "iou_mean": float(np.mean([r[3] for r in rows if r[1] == g]))} for g in sorted({r[1] for r in rows})}

    ranked = np.argsort([r[2] for r in rows])
    order = [int(ranked[k]) for k in np.linspace(0, len(ranked) - 1, N_SAMPLES).round().astype(int)]
    v = report["variants"][best]
    plot_pairs(*arrays["train"], split["train"], target, out / "dataset_samples.png")
    plot_history(v["history"], v["run"]["best_epoch"], out / "training_curves.png")
    plot_predictions(x, y_test, p, items, order, target, out / "test_predictions.png")
    plot_errors(x, y_test, p, items, [int(i) for i in ranked[:5]], out / "worst_cases.png")
    plot_confusion(v["test"]["confusion"], target, out / "confusion_matrix.png")
    (out / "metrics.json").write_text(json.dumps(report, indent=1), newline="\n")
    write_samples(items, order, root / "samples" / dataset)
    onnx = Path(runs_dir) / f"{dataset}_{best}" / "unet.onnx"
    if onnx.exists():
        (root / "models").mkdir(exist_ok=True)
        shutil.copyfile(onnx, root / "models" / f"{dataset}.onnx")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--dataset", choices=DATASETS, nargs="*", default=list(DATASETS))
    a = ap.parse_args()
    for name in a.dataset:
        r = build(name, a.data_dir, a.runs_dir)
        for variant, v in r["variants"].items():
            t = v["test"]
            print(f"{name:11s}{variant:10s} val Dice {v['val']['dice_mean']:.4f} | test Dice {t['dice_mean']:.4f} "
                  f"IoU {t['iou_mean']:.4f} acc {t['pixel_accuracy']:.4f} loss {t['loss']:.4f}"
                  f"{'  <- deployed' if variant == r['deployed'] else ''}")
