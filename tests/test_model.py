import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")


def test_unet_matches_the_handout():
    from unet_lab.model import build_unet
    model = build_unet()
    assert model.input_shape == (None, 128, 128, 3) and model.output_shape == (None, 128, 128, 1)
    kinds = [type(layer).__name__ for layer in model.layers]
    assert kinds.count("Conv2D") == 19 and kinds.count("MaxPooling2D") == 4
    assert kinds.count("Conv2DTranspose") == kinds.count("Concatenate") == 4
    out = model.predict(np.zeros((1, 128, 128, 3), np.float32), verbose=0)
    assert 0 <= out.min() <= out.max() <= 1


def test_augmentation_keeps_masks_binary():
    from unet_lab.train import augment
    rng = np.random.default_rng(0)
    image = tf.constant(rng.random((128, 128, 3)), tf.float32)
    mask = tf.constant(rng.integers(0, 2, (128, 128, 1)), tf.float32)
    for _ in range(10):
        x, y = augment(image, mask)
        assert x.shape == (128, 128, 3) and set(np.unique(y)) <= {0.0, 1.0}
        assert 0 <= float(tf.reduce_min(x)) and float(tf.reduce_max(x)) <= 1
