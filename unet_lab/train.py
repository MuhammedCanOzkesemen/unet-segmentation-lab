"""Train one U-Net and save the model, history and raw val/test probabilities.

    python -m unet_lab.train --dataset penn_fudan --variant baseline
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data
from .config import DATASETS, EPOCHS, SEED
from .model import build_unet, compile_unet


def augment(image, mask):
    """Random flip, shift/zoom and brightness/contrast. The mask uses nearest-neighbour."""
    if tf.random.uniform([]) < 0.5:
        image, mask = tf.image.flip_left_right(image), tf.image.flip_left_right(mask)
    size = tf.cast(tf.shape(image)[0], tf.float32)
    scale = tf.random.uniform([2], 0.85, 1.15)
    shift = tf.random.uniform([2], -0.1, 0.1) * size + (1 - scale) * size / 2
    matrix = tf.stack([scale[0], 0.0, shift[0], 0.0, scale[1], shift[1], 0.0, 0.0])[None]

    def warp(t, method):
        return tf.raw_ops.ImageProjectiveTransformV3(
            images=t[None], transforms=matrix, output_shape=tf.shape(t)[:2],
            fill_value=0.0, interpolation=method, fill_mode="CONSTANT")[0]

    image, mask = warp(image, "BILINEAR"), warp(mask, "NEAREST")
    image = tf.image.random_contrast(tf.image.random_brightness(image, 0.1), 0.85, 1.15)
    return tf.clip_by_value(image, 0.0, 1.0), mask


def make_dataset(x, y, batch_size, training=False, augmented=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True)
    if augmented:
        ds = ds.map(augment)
    return ds.batch(batch_size)


def export_onnx(model, path):
    """Write an ONNX copy for light CPU inference; return the max output difference."""
    import onnxruntime as ort
    import tf2onnx

    signature = [tf.TensorSpec([None, *model.input_shape[1:]], tf.float32, name="image")]
    fn = tf.function(lambda image: model(image, training=False), input_signature=signature)
    tf2onnx.convert.from_function(fn, input_signature=signature, opset=17, output_path=str(path))
    probe = np.random.default_rng(0).random((2, *model.input_shape[1:]), dtype=np.float32)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = session.run(None, {session.get_inputs()[0].name: probe})[0]
    difference = float(np.abs(out - model.predict(probe, verbose=0)).max())
    if difference > 1e-3:
        raise RuntimeError(f"ONNX output differs from Keras by {difference}")
    return difference


def train(dataset, variant="baseline", epochs=EPOCHS, data_dir="data", out_dir=None, onnx=True):
    """variant 'baseline' is the handout configuration; 'augmented' adds augmentation only."""
    tf.keras.utils.set_random_seed(SEED)
    out = Path(out_dir or f"runs/{dataset}_{variant}")
    out.mkdir(parents=True, exist_ok=True)

    data.download(dataset, Path(data_dir))
    pairs, missing = data.find_pairs(dataset, Path(data_dir))
    stats = data.validate(dataset, pairs)
    split = data.load_split(dataset, pairs)
    arrays = {name: data.load_arrays(items) for name, items in split.items()}
    batch = DATASETS[dataset]["batch_size"]
    print(dataset, variant, stats, {k: len(v) for k, v in split.items()}, "unannotated:", missing)

    model = compile_unet(build_unet())
    # Keep the weights of the epoch with the lowest validation loss.
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(out / "best.weights.h5"), monitor="val_loss", save_best_only=True, save_weights_only=True)
    start = time.time()
    history = model.fit(
        make_dataset(*arrays["train"], batch, training=True, augmented=variant == "augmented"),
        validation_data=make_dataset(*arrays["val"], batch),
        epochs=epochs, callbacks=[checkpoint], verbose=2)
    seconds = time.time() - start

    model.load_weights(str(out / "best.weights.h5"))
    (out / "best.weights.h5").unlink()
    probs = {n: model.predict(arrays[n][0], batch_size=8, verbose=0) for n in ("val", "test")}
    np.savez_compressed(out / "predictions.npz", **{n: p.astype(np.float16) for n, p in probs.items()})
    (out / "history.json").write_text(json.dumps(history.history, indent=1))

    # Re-save without optimizer state, then prove the file loads and predicts the same.
    keras_path = out / "unet.keras"
    clean = build_unet()
    clean.set_weights(model.get_weights())
    clean.save(keras_path)
    reloaded = tf.keras.models.load_model(keras_path, compile=False)
    np.testing.assert_allclose(reloaded.predict(arrays["test"][0][:4], verbose=0), probs["test"][:4], atol=1e-5)

    info = {
        "dataset": dataset, "variant": variant, "epochs": epochs, "batch_size": batch, "seed": SEED,
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "parameters": model.count_params(), "train_seconds": round(seconds),
        "tensorflow": tf.__version__, "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "split_sizes": {k: len(v) for k, v in split.items()}, "excluded_unannotated": missing, **stats,
    }
    if onnx:
        info["onnx_max_abs_difference"] = export_onnx(reloaded, out / "unet.onnx")
    (out / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--variant", choices=["baseline", "augmented"], default="baseline")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir")
    a = ap.parse_args()
    train(a.dataset, a.variant, a.epochs, a.data_dir, a.out_dir)
