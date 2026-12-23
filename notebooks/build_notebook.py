"""Generate Lab4_UNet_Colab.ipynb (kept as a script so the notebook is easy to review)."""
from pathlib import Path

import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
M("""# Lab 4: U-Net binary semantic segmentation

Two U-Nets with the handout architecture, trained separately on:

1. **Penn-Fudan Pedestrian** (street photos with instance masks)
2. **Annotated Ultrasound Liver Images** (polygon outlines of the liver)

**To run in Colab:** choose *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*. No Kaggle account is needed.
Set `RETRAIN = False` to skip training and analyse the results stored in the repository.

The saved outputs below were produced with `RETRAIN = False`, from the models trained by this same code in GitHub Actions."""),
M("## 1. Setup"),
C("""import os, sys, subprocess
from pathlib import Path

REPO = "https://github.com/MuhammedCanOzkesemen/unet-segmentation-lab.git"
if "google.colab" in sys.modules:
    if not Path("unet-segmentation-lab").exists():
        subprocess.run(["git", "clone", "-q", REPO], check=True)
    os.chdir("unet-segmentation-lab")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
elif Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

RETRAIN = os.environ.get("RETRAIN", "1") == "1"
EPOCHS = int(os.environ.get("EPOCHS", "30"))   # handout: 20-30

import inspect, json
import numpy as np, pandas as pd, tensorflow as tf
from IPython.display import Image as Picture, Markdown, display
from unet_lab import data, model, metrics, report, train
from unet_lab.config import DATASETS, ROOT
print("TensorFlow", tf.__version__, "| GPU:", bool(tf.config.list_physical_devices("GPU")))"""),
M("""## 2. Download, pair and validate

* Penn-Fudan masks store `0` for background and `1, 2, 3...` for each pedestrian. Every non-zero value becomes `1`.
* Each liver annotation is a list of `[x, y]` polygon vertices, filled to make a mask. Three malignant images have no liver polygon and are excluded.
* Pairs are matched by filename and every pair is checked for equal size, binary values and a non-empty mask."""),
C("""pairs, splits = {}, {}
for name in DATASETS:
    data.download(name, Path("data"))
    pairs[name], missing = data.find_pairs(name, Path("data"))
    print(name, data.validate(name, pairs[name]), "| without annotation:", missing)

from PIL import Image
example = pairs["penn_fudan"][0]
print("Raw values in", example.annotation.name, "->", np.unique(np.asarray(Image.open(example.annotation))),
      "| after conversion ->", np.unique(data.load_mask(example)))"""),
M("""## 3. Leakage-safe 70/15/15 split

The split is made at image level. The liver set also contains near-identical frames of the same scan, so images whose
thumbnails correlate above 0.95 are kept in the same partition."""),
C("""for name in DATASETS:
    splits[name] = data.load_split(name, pairs[name])
    keys = {part: {p.key for p in items} for part, items in splits[name].items()}
    assert not (keys["train"] & keys["test"] or keys["train"] & keys["val"] or keys["val"] & keys["test"])
    groups = data.near_duplicate_groups(pairs[name])
    print(name, {k: len(v) for k, v in keys.items()}, "| near-duplicate groups:", sum(len(g) > 1 for g in groups))"""),
M("## 4. Five image-mask pairs per dataset\nImages are resized to 128x128 with bilinear interpolation, masks with nearest-neighbour."),
C("""arrays = {n: {k: data.load_arrays(v) for k, v in splits[n].items()} for n in DATASETS}
for name in DATASETS:
    x, y = arrays[name]["train"]
    print(name, x.shape, y.shape, "image range", (x.min(), x.max()), "mask values", np.unique(y))
    report.plot_pairs(x, y, splits[name]["train"], DATASETS[name]["target"], f"/tmp/{name}_pairs.png")
    display(Picture(f"/tmp/{name}_pairs.png"))"""),
M("## 5. The U-Net\nThe architecture from section 5 of the handout."),
C("""print(inspect.getsource(model))
unet = model.compile_unet(model.build_unet())
unet.summary()"""),
M("""## 6. Training

Adam, learning rate 0.001, binary cross-entropy, 30 epochs. The weights with the lowest validation loss are kept.
`baseline` is the handout configuration. `augmented` changes one thing: random flips, shifts, zoom and brightness on the training images."""),
C("""if RETRAIN:
    for name in DATASETS:
        for variant in report.VARIANTS:
            train.train(name, variant, epochs=EPOCHS, data_dir="data", onnx=False)
    reports = {n: report.build(n, "data", "runs", root=Path("runs/report")) for n in DATASETS}
    results = Path("runs/report/results")
else:
    reports = {n: json.loads((ROOT / "results" / n / "metrics.json").read_text()) for n in DATASETS}
    results = ROOT / "results"
for name in DATASETS:
    display(Markdown(f"### {DATASETS[name]['title']}"), Picture(str(results / name / "training_curves.png")))
    v = reports[name]["variants"][reports[name]["deployed"]]
    display(pd.DataFrame(v["history"]).rename_axis("epoch").rename(lambda i: i + 1).round(4))"""),
M("## 7. Test results\nThe better configuration is chosen on validation Dice. The metric code is the handout's `calculate_dice_iou`."),
C("""print(inspect.getsource(metrics.calculate_dice_iou))
rows = []
for name, r in reports.items():
    for variant, v in r["variants"].items():
        for label in ("test", "test_tuned_threshold"):
            t = v[label]
            rows.append({"dataset": name, "variant": variant, "selected": variant == r["deployed"],
                         "threshold": t["threshold"], "Dice": t["dice_mean"], "IoU": t["iou_mean"],
                         "pixel accuracy": t["pixel_accuracy"], "loss": t["loss"]})
display(pd.DataFrame(rows).round(4))"""),
M("## 8. Test predictions\nEight test images per dataset, evenly spaced from the lowest to the highest Dice, then the five worst cases and the pixel confusion matrix."),
C("""for name in DATASETS:
    display(Markdown(f"### {DATASETS[name]['title']}"))
    for figure in ("test_predictions", "worst_cases", "confusion_matrix"):
        display(Picture(str(results / name / f"{figure}.png")))"""),
M("## 9. Discussion\nWritten for the results stored in the repository. A retrained model will differ slightly."),
C("""for name in DATASETS:
    display(Markdown((ROOT / "results" / name / "discussion.md").read_text()))"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
for i, cell in enumerate(nb.cells):
    cell["id"] = f"cell-{i:02d}"
nbf.write(nb, Path(__file__).with_name("Lab4_UNet_Colab.ipynb"))
