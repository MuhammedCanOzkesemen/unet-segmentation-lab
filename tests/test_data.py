import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unet_lab import data
from unet_lab.config import DATASETS, ROOT

DATA_DIR = Path(os.environ.get("UNET_DATA_DIR", ROOT / "data"))


def test_polygon_to_mask_fills_the_right_pixels():
    mask = data.polygon_to_mask([[2, 1], [6, 1], [6, 4], [2, 4]], (10, 8))
    assert mask.shape == (8, 10)
    assert mask[1:5, 2:7].all() and mask.sum() == 20


def test_polygon_needs_three_points():
    with pytest.raises(ValueError):
        data.polygon_to_mask([[0, 0], [1, 1]], (4, 4))


def test_instance_ids_merge_into_one_class(tmp_path):
    Image.new("RGB", (4, 2)).save(tmp_path / "a.png")
    Image.fromarray(np.array([[0, 1, 2, 3], [0, 0, 0, 7]], np.uint8)).save(tmp_path / "a_mask.png")
    mask = data.load_mask(data.Pair("a", "A", tmp_path / "a.png", tmp_path / "a_mask.png"))
    assert mask.tolist() == [[0, 1, 1, 1], [0, 0, 0, 1]]


def test_preprocess_and_mask_resize():
    x = data.preprocess_image(Image.fromarray(np.random.default_rng(0).integers(0, 256, (90, 200), np.uint8)))
    assert x.shape == (128, 128, 3) and x.dtype == np.float32 and 0 <= x.min() <= x.max() <= 1
    m = data.resize_mask(np.random.default_rng(0).integers(0, 2, (300, 77)))
    assert m.shape == (128, 128) and set(np.unique(m)) == {0, 1}


def test_near_duplicates_never_cross_partitions(tmp_path):
    rng, pairs = np.random.default_rng(3), []
    for i in range(20):
        base = rng.integers(0, 200, (32, 32), np.uint8)
        for j in range(2):  # an almost identical twin of every image
            path = tmp_path / f"{i}_{j}.png"
            Image.fromarray(base + rng.integers(0, 4, base.shape, np.uint8)).save(path)
            pairs.append(data.Pair(f"{i}_{j}", "A", path, path))
    split = data.make_split(pairs)
    home = {k: name for name, keys in split.items() for k in keys}
    assert len(home) == 40 and all(home[f"{i}_0"] == home[f"{i}_1"] for i in range(20))


@pytest.mark.parametrize("dataset", DATASETS)
def test_committed_split(dataset):
    split = json.loads((ROOT / "splits" / f"{dataset}.json").read_text())
    keys = [k for part in split.values() for k in part]
    total = DATASETS[dataset]["expected_pairs"]
    assert len(keys) == len(set(keys)) == total
    for name, share in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(len(split[name]) / total - share) < 0.01


@pytest.mark.parametrize("dataset", DATASETS)
def test_real_dataset(dataset):
    """Full check of every pair and of the committed split; runs when data/ is present."""
    if not (DATA_DIR / dataset).exists():
        pytest.skip("dataset not downloaded")
    pairs, _ = data.find_pairs(dataset, DATA_DIR)
    data.validate(dataset, pairs)
    split = json.loads((ROOT / "splits" / f"{dataset}.json").read_text())
    home = {k: name for name, keys in split.items() for k in keys}
    for group in data.near_duplicate_groups(pairs):
        assert len({home[pairs[i].key] for i in group}) == 1
