"""Download, validate, pair, split and preprocess both datasets (no TensorFlow needed)."""
from __future__ import annotations

import json
import re
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import DATASETS, IMG_SIZE, ROOT, SEED, SPLIT_FRACTIONS

# Two images whose 32x32 thumbnails correlate above this are treated as views of
# the same scan/scene and are never separated across partitions.
NEAR_DUPLICATE_CORR = 0.95


@dataclass(frozen=True)
class Pair:
    key: str           # e.g. "FudanPed00001" or "Benign/18"
    group: str         # stratification label
    image: Path
    annotation: Path


# ---------------------------------------------------------------- download
def download(dataset: str, data_dir: Path) -> Path:
    """Download and extract a dataset once; return its folder."""
    target = Path(data_dir) / dataset
    if target.exists() and any(target.iterdir()):
        return target
    target.mkdir(parents=True, exist_ok=True)
    archive = Path(data_dir) / f"{dataset}.zip"
    request = urllib.request.Request(DATASETS[dataset]["url"], headers={"User-Agent": "python"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as src, open(archive, "wb") as dst:
                shutil.copyfileobj(src, dst)
            break
        except OSError:  # includes timeouts; the dataset hosts are sometimes slow
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    archive.unlink()
    return target


# ---------------------------------------------------------------- pairing
def _natural(text: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def find_pairs(dataset: str, data_dir: Path) -> tuple[list[Pair], list[str]]:
    """Pair images with annotations by filename. Returns (pairs, images without annotation)."""
    base = Path(data_dir) / dataset
    pairs, missing = [], []
    if dataset == "penn_fudan":
        for image in base.rglob("PNGImages/*.png"):
            mask = image.parent.parent / "PedMasks" / f"{image.stem}_mask.png"
            if mask.exists():
                pairs.append(Pair(image.stem, re.match(r"[A-Za-z]+", image.stem)[0], image, mask))
            else:
                missing.append(image.stem)
    elif dataset == "liver":
        for image in base.rglob("image/*.jpg"):
            category = image.parent.parent.name
            polygon = image.parent.parent / "segmentation" / "liver" / f"{image.stem}.json"
            key = f"{category}/{image.stem}"
            if polygon.exists():
                pairs.append(Pair(key, category, image, polygon))
            else:
                missing.append(key)
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return sorted(pairs, key=lambda p: _natural(p.key)), sorted(missing, key=_natural)


# ---------------------------------------------------------------- masks
def polygon_to_mask(points, size: tuple[int, int]) -> np.ndarray:
    """Rasterise one [[x, y], ...] polygon to a {0,1} uint8 mask. size = (width, height)."""
    if len(points) < 3:
        raise ValueError("a polygon needs at least three points")
    canvas = Image.new("L", size, 0)
    ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in points], fill=1, outline=1)
    return np.asarray(canvas, dtype=np.uint8)


def load_mask(pair: Pair) -> np.ndarray:
    """Full-resolution binary mask. Every non-zero instance id becomes 1."""
    if pair.annotation.suffix == ".json":
        with Image.open(pair.image) as im:
            size = im.size
        return polygon_to_mask(json.loads(pair.annotation.read_text()), size)
    with Image.open(pair.annotation) as m:
        return (np.asarray(m) > 0).astype(np.uint8)


# ---------------------------------------------------------------- preprocessing
def preprocess_image(image: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """RGB, bilinear resize, scale to [0, 1]. Shared by training and the web app."""
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def resize_mask(mask: np.ndarray, size: tuple[int, int] = (IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    """Nearest-neighbour resize, so no intermediate label values appear. size = (width, height)."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(size, Image.Resampling.NEAREST))


def load_arrays(pairs: list[Pair]) -> tuple[np.ndarray, np.ndarray]:
    """Return images (N,128,128,3) in [0,1] and masks (N,128,128,1) in {0,1}, both float32."""
    x, y = [], []
    for pair in pairs:
        with Image.open(pair.image) as im:
            x.append(preprocess_image(im))
        y.append(resize_mask(load_mask(pair)))
    return np.stack(x), np.stack(y).astype(np.float32)[..., None]


# ---------------------------------------------------------------- splitting
def near_duplicate_groups(pairs: list[Pair], threshold: float = NEAR_DUPLICATE_CORR) -> list[list[int]]:
    """Connected components of images with near-identical thumbnails."""
    feats = []
    for pair in pairs:
        with Image.open(pair.image) as im:
            a = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float64)
        a = a - a.mean()
        feats.append((a / (np.linalg.norm(a) + 1e-9)).ravel())
    feats = np.stack(feats)
    parent = list(range(len(pairs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in np.argwhere(np.triu(feats @ feats.T, 1) > threshold):
        parent[root(int(i))] = root(int(j))
    groups: dict[int, list[int]] = {}
    for i in range(len(pairs)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def make_split(pairs: list[Pair], seed: int = SEED) -> dict[str, list[str]]:
    """70/15/15 split, stratified by group label, keeping near-duplicates together."""
    rng = np.random.default_rng(seed)
    names = list(SPLIT_FRACTIONS)
    split: dict[str, list[str]] = {n: [] for n in names}
    clusters = near_duplicate_groups(pairs)
    for label in sorted({p.group for p in pairs}):
        # a cluster belongs to the stratum of its first member
        members = [c for c in clusters if pairs[c[0]].group == label]
        rng.shuffle(members)
        members.sort(key=len, reverse=True)  # place big clusters first (stable, still random)
        total = sum(len(c) for c in members)
        counts = dict.fromkeys(names, 0)
        for cluster in members:
            # give the cluster to the partition furthest below its quota
            dest = max(names, key=lambda n: SPLIT_FRACTIONS[n] * total - counts[n])
            counts[dest] += len(cluster)
            split[dest] += [pairs[i].key for i in cluster]
    return {n: sorted(v, key=_natural) for n, v in split.items()}


def load_split(dataset: str, pairs: list[Pair]) -> dict[str, list[Pair]]:
    """Use the committed split file so every run evaluates on the same test images."""
    path = ROOT / "splits" / f"{dataset}.json"
    if path.exists():
        keys = json.loads(path.read_text())
    else:
        keys = make_split(pairs)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(keys, indent=1))
    by_key = {p.key: p for p in pairs}
    return {name: [by_key[k] for k in ks] for name, ks in keys.items()}


def validate(dataset: str, pairs: list[Pair]) -> dict:
    """Raise if anything about the pairs is wrong; return summary statistics."""
    expected = DATASETS[dataset]["expected_pairs"]
    if len(pairs) != expected:
        raise ValueError(f"{dataset}: expected {expected} pairs, found {len(pairs)}")
    foreground = []
    for pair in pairs:
        mask = load_mask(pair)
        with Image.open(pair.image) as im:
            if mask.shape != (im.height, im.width):
                raise ValueError(f"{pair.key}: image and mask sizes differ")
        if not set(np.unique(mask)) <= {0, 1} or not mask.any():
            raise ValueError(f"{pair.key}: mask is empty or not binary")
        foreground.append(float(mask.mean()))
    return {"pairs": len(pairs), "mean_foreground_fraction": float(np.mean(foreground))}
