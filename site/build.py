"""Assemble the static site into _site/.   python site/build.py

Copies the page, trained models, samples and results, and downloads a pinned,
checksum-verified ONNX Runtime Web so the site has no third-party runtime requests.
"""
import base64
import csv
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from unet_lab.config import DATASETS  # noqa: E402

OUT = ROOT / "_site"
ORT_URL = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"
ORT_SHA512 = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
ORT_FILES = ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")
FIGURES = ("test_predictions", "worst_cases", "confusion_matrix", "dataset_samples")


def fetch_runtime(folder):
    cache = ROOT / "data" / "onnxruntime-web.tgz"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(ORT_URL, timeout=120) as r:
            cache.write_bytes(r.read())
    blob = cache.read_bytes()
    if base64.b64encode(hashlib.sha512(blob).digest()).decode() != ORT_SHA512:
        cache.unlink()
        raise RuntimeError("onnxruntime-web checksum mismatch")
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for name in ORT_FILES:
            (folder / name).write_bytes(tar.extractfile(f"package/dist/{name}").read())


def dataset_entry(name):
    results = ROOT / "results" / name
    report = json.loads((results / "metrics.json").read_text())
    with open(results / "per_image.csv") as f:
        scores = [{"image": r["image"], "dice": float(r["dice"]), "iou": float(r["iou"])} for r in csv.DictReader(f)]
    dice = {r["image"].replace("/", "_"): r["dice"] for r in scores}
    samples = []
    for mask in (ROOT / "samples" / name).glob("*_mask.png"):
        key = mask.name.removesuffix("_mask.png")
        image = next(p for p in mask.parent.glob(f"{key}.*"))
        samples.append({"name": key, "image": f"samples/{name}/{image.name}", "mask": f"samples/{name}/{mask.name}"})
    model = (ROOT / "models" / f"{name}.onnx").read_bytes()
    # The hash in the URL keeps browsers from mixing an old model with new results.
    return {
        "title": DATASETS[name]["title"], "target": DATASETS[name]["target"], "deployed": report["deployed"],
        "model": {"url": f"models/{name}.onnx?v={hashlib.sha256(model).hexdigest()[:12]}", "bytes": len(model)},
        "samples": sorted(samples, key=lambda s: -dice[s["name"]]), "per_image": scores,
        "trivial_test": report["trivial_test"],
        "variants": {k: {"val": v["val"], "test": v["test"], "history": v["history"],
                         "best_epoch": v["run"]["best_epoch"]} for k, v in report["variants"].items()},
        "discussion_html": markdown.markdown((results / "discussion.md").read_text(encoding="utf-8")),
    }


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    for name in ("index.html", "style.css", "app.js", "imaging.js", "worker.js"):
        shutil.copy(ROOT / "site" / name, OUT / name)
    fetch_runtime(OUT / "ort")
    shutil.copytree(ROOT / "samples", OUT / "samples")
    (OUT / "models").mkdir()
    for name in DATASETS:
        shutil.copy(ROOT / "models" / f"{name}.onnx", OUT / "models")
        (OUT / "results" / name).mkdir(parents=True)
        for figure in FIGURES:
            shutil.copy(ROOT / "results" / name / f"{figure}.png", OUT / "results" / name)
    (OUT / "data.json").write_text(json.dumps({n: dataset_entry(n) for n in DATASETS}))
    print(f"built {OUT} ({sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
