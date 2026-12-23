# U-Net binary segmentation: pedestrians and liver ultrasound

Lab 4, U-Net Architecture and Keras Implementation. The compact U-Net from the handout (32-64-128-256-512 filters,
7,760,097 parameters) is trained separately on two datasets and served on one web page. Both
models run live in the visitor's browser with ONNX Runtime Web.

**Live app:** <https://muhammedcanozkesemen.github.io/unet-segmentation-lab/>
**Notebook:** [open in Colab](https://colab.research.google.com/github/MuhammedCanOzkesemen/unet-segmentation-lab/blob/main/notebooks/Lab4_UNet_Colab.ipynb)
**Trained Keras models:** [release v1.0](https://github.com/MuhammedCanOzkesemen/unet-segmentation-lab/releases/tag/v1.0)

## Results

Scores on held-out test images, threshold 0.5. Dice and IoU are means over images.

| Dataset | Configuration | Validation Dice | Test Dice | Test IoU | Pixel accuracy | Loss |
|---|---|---|---|---|---|---|
| **Pedestrian** | **Handout (deployed)** | **0.787** | **0.739** | **0.605** | **0.912** | **0.239** |
| Pedestrian | Handout + augmentation | 0.758 | 0.773 | 0.645 | 0.915 | 0.196 |
| Liver | Handout | 0.876 | 0.879 | 0.795 | 0.957 | 0.109 |
| **Liver** | **Handout + augmentation (deployed)** | **0.877** | **0.888** | **0.808** | **0.959** | **0.102** |

Each deployed model is the one with the higher **validation** Dice; test scores played no part in the choice. The
augmented configuration only adds random flips, shifts, zoom and brightness changes to the training images. Predicting
only background would already score about 0.83 (pedestrian) and 0.81 (liver) pixel accuracy, so Dice and IoU are the
numbers to read.

| Pedestrian | Liver |
|---|---|
| ![Pedestrian training curves](results/penn_fudan/training_curves.png) | ![Liver training curves](results/liver/training_curves.png) |
| ![Pedestrian worst cases](results/penn_fudan/worst_cases.png) | ![Liver worst cases](results/liver/worst_cases.png) |

Side-by-side test predictions: [pedestrian](results/penn_fudan/test_predictions.png), [liver](results/liver/test_predictions.png).
Discussion, limitations and improvements: [pedestrian](results/penn_fudan/discussion.md), [liver](results/liver/discussion.md).

## Method

| Step | Choice |
|---|---|
| Pedestrian masks | Every non-zero instance id becomes 1 |
| Liver masks | Polygon vertices from the JSON files, filled |
| Resize | 128×128; bilinear for images, nearest-neighbour for masks |
| Scaling | Images to [0, 1], masks stay 0 or 1 |
| Split | 70/15/15 at image level: 119/26/25 pedestrian, 513/110/109 liver |
| Training | Adam, learning rate 0.001, binary cross-entropy, 30 epochs, batch 4 (pedestrian) or 8 (liver) |
| Saved weights | Epoch with the lowest validation loss |

**Leakage.** The liver dataset contains near-identical frames of the same scan. Images whose thumbnails correlate above
0.95 are always placed in the same partition. The dataset has no patient ids, so different views of one patient could
still be split. The exact partitions are in [`splits/`](splits).

**Excluded images.** Malignant 229, 306 and 374 have no liver polygon, which leaves 732 of 735 liver images.

## Run the site locally

```bash
pip install markdown
python site/build.py
python -m http.server 8000 --directory _site
```

Every push to `main` rebuilds the site, tests live inference in Chromium, Firefox and WebKit (desktop and mobile sizes),
and deploys it to GitHub Pages. The browser code repeats Pillow's resize exactly, and the test compares its Dice and IoU
with the recorded scores. A Streamlit version is also included: `pip install -r requirements.txt`, then
`streamlit run streamlit_app.py`.

## Reproduce the training

Use the Colab notebook (*Runtime > Run all*), or on Linux with Python 3.12:

```bash
pip install -r requirements-train.txt
python -m unet_lab.train --dataset penn_fudan      # repeat both with --variant augmented
python -m unet_lab.train --dataset liver
python -m unet_lab.report                          # metrics, figures, samples, deployable models
python -m pytest
```

The published models were trained on GitHub Actions CPU runners with the
[Train U-Net workflow](.github/workflows/train.yml). Datasets download automatically and need no account.
Scores can change slightly on other hardware.

## Layout

| Path | Contents |
|---|---|
| `site/` | Web app (static, in-browser inference) and its build script |
| `streamlit_app.py` | Optional local Streamlit version |
| `unet_lab/` | Data pipeline, model, training, metrics, inference, report |
| `notebooks/` | Colab notebook and the script that generates it |
| `models/` | Deployed ONNX models (31 MB each) |
| `results/` | Metrics, figures and discussion per dataset |
| `samples/` | Test images and ground-truth masks used in the app |
| `tests/` | Data, metric, model and app tests |

## Data and references

- Penn-Fudan Pedestrian dataset: <https://www.cis.upenn.edu/~jshi/ped_html/>
- Xu Y. et al. (2022). *Annotated Ultrasound Liver images*. Zenodo, CC BY 4.0. <https://doi.org/10.5281/zenodo.7272660>
  ([Kaggle copy](https://www.kaggle.com/datasets/orvile/annotated-ultrasound-liver-images-dataset))
- Ronneberger O., Fischer P., Brox T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
  <https://doi.org/10.1007/978-3-319-24574-4_28>

The liver model is coursework and must not be used for medical decisions.
