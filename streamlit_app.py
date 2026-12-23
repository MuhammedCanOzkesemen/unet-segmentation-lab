"""Streamlit demo for the U-Net segmentation lab."""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from unet_lab.config import DATASETS, ROOT, THRESHOLD
from unet_lab.data import resize_mask
from unet_lab.inference import Segmenter, display_size, error_map, overlay, probability_to_mask
from unet_lab.metrics import calculate_dice_iou

Image.MAX_IMAGE_PIXELS = 40_000_000
VARIANT_NAMES = {"baseline": "Handout configuration", "augmented": "With augmentation"}

st.set_page_config(page_title="U-Net Segmentation Lab", page_icon=":material/image_search:", layout="wide")


@st.cache_resource
def get_segmenter(dataset):
    return Segmenter(ROOT / "models" / f"{dataset}.onnx")


@st.cache_data
def get_report(dataset):
    return json.loads((ROOT / "results" / dataset / "metrics.json").read_text())


@st.cache_data
def get_per_image(dataset):
    return pd.read_csv(ROOT / "results" / dataset / "per_image.csv")


def sample_files(dataset):
    """Sample name -> (image path, mask path), hardest first as ranked by the report."""
    folder = ROOT / "samples" / dataset
    found = {}
    for mask in folder.glob("*_mask.png"):
        name = mask.name.removesuffix("_mask.png")
        found[name] = (next(p for p in folder.glob(f"{name}.*")), mask)
    dice = get_per_image(dataset).assign(name=lambda d: d.image.str.replace("/", "_")).set_index("name").dice
    return dict(sorted(found.items(), key=lambda kv: -dice[kv[0]]))


def show_prediction(dataset, image, truth, threshold):
    """Run the model and draw every visual result. truth is a full-size {0,1} mask or None."""
    prob = get_segmenter(dataset).predict(image)
    size = display_size(image)
    shown = image.resize(size, Image.Resampling.BILINEAR)
    mask = probability_to_mask(prob, size, threshold)

    panels = [("Original image", np.asarray(shown)), ("Predicted mask", mask * 255), ("Overlay", overlay(shown, mask))]
    if truth is not None:
        truth_shown = resize_mask(truth, size)
        panels.insert(1, ("Ground-truth mask", truth_shown * 255))
        panels.append(("Error map", error_map(shown, truth_shown, mask)))
    for start in range(0, len(panels), 3):
        for column, (title, picture) in zip(st.columns(3), panels[start:start + 3]):
            column.image(picture, caption=title, width="stretch")

    target = DATASETS[dataset]["target"]
    if truth is None:
        st.metric(f"Area predicted as {target}", f"{(prob >= threshold).mean():.1%}")
        st.caption("Dice and IoU need a ground-truth mask, so they are only shown for the test samples.")
        return
    # Scored at the model's 128x128 resolution, the same way as the reported test results
    small_truth = resize_mask(truth)
    dice, iou = calculate_dice_iou(small_truth, prob, threshold)
    accuracy = ((prob >= threshold) == (small_truth > 0)).mean()
    for column, (label, value) in zip(st.columns(4), (("Dice", dice), ("IoU", iou), ("Pixel accuracy", accuracy))):
        column.metric(label, f"{value:.3f}")
    st.caption("Error map: :green[**green**] = correct, :orange[**orange**] = false positive, :blue[**blue**] = missed.")


def try_model(dataset):
    left, right = st.columns([2, 1])
    source = left.segmented_control("Image source", ["Test samples", "Upload an image"], default="Test samples",
                                    key=f"source_{dataset}")
    threshold = right.slider("Decision threshold", 0.1, 0.9, THRESHOLD, 0.05, key=f"threshold_{dataset}",
                             help="Pixels with a probability at or above this value become foreground.")
    if source == "Upload an image":
        upload = st.file_uploader("PNG or JPEG, up to 10 MB", type=["png", "jpg", "jpeg"], key=f"upload_{dataset}")
        if upload is None:
            st.info(f"Upload an image to segment the {DATASETS[dataset]['target']}.")
            return
        try:
            image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            st.error("This file could not be read as an image. Try another PNG or JPEG.")
            return
        show_prediction(dataset, image, None, threshold)
        return

    samples = sample_files(dataset)
    name = st.selectbox("Sample from the held-out test set", list(samples), key=f"sample_{dataset}",
                        format_func=lambda n: n.replace("_", " "))
    image_path, mask_path = samples[name]
    truth = (np.asarray(Image.open(mask_path)) > 0).astype(np.uint8)
    show_prediction(dataset, Image.open(image_path).convert("RGB"), truth, threshold)
    st.caption("Samples run from the model's best test result to its worst, so failures are included.")


def history_chart(history, metric, title):
    frame = pd.DataFrame({"Epoch": range(1, len(history[metric]) + 1), "Training": history[metric],
                          "Validation": history[f"val_{metric}"]}).melt("Epoch", var_name="Set", value_name=title)
    return alt.Chart(frame, title=title).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=20)).encode(
        x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y(f"{title}:Q", title=None, scale=alt.Scale(zero=False)),
        color=alt.Color("Set:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Training", "Validation"], range=["#257de0", "#f47230"])),
        tooltip=["Epoch", "Set", alt.Tooltip(f"{title}:Q", format=".4f")])


def show_results(dataset):
    report, folder = get_report(dataset), ROOT / "results" / dataset
    deployed = report["variants"][report["deployed"]]
    test, run = deployed["test"], deployed["run"]
    st.subheader(f"Test set: {test['images']} images the model never saw")
    values = (("Dice", test["dice_mean"]), ("IoU", test["iou_mean"]),
              ("Pixel accuracy", test["pixel_accuracy"]), ("Loss (BCE)", test["loss"]))
    for column, (label, value) in zip(st.columns(4), values):
        column.metric(label, f"{value:.3f}")
    st.caption(f"Dice and IoU are means over images at threshold {THRESHOLD}. For comparison, predicting only "
               f"background would score {report['trivial_test']['all_background_accuracy']:.3f} pixel accuracy, and "
               f"predicting only {DATASETS[dataset]['target']} would score "
               f"{report['trivial_test']['all_foreground_dice']:.3f} Dice.")

    st.subheader("Training")
    a, b = st.columns(2)
    a.altair_chart(history_chart(deployed["history"], "loss", "Loss"), width="stretch")
    b.altair_chart(history_chart(deployed["history"], "accuracy", "Pixel accuracy"), width="stretch")
    st.caption(f"{run['epochs']} epochs, batch size {run['batch_size']}, Adam, learning rate 0.001. "
               f"The saved weights are from epoch {run['best_epoch']}, the lowest validation loss.")

    st.subheader("Configurations compared")
    st.dataframe(pd.DataFrame([
        {"Configuration": VARIANT_NAMES[k] + (" (deployed)" if k == report["deployed"] else ""),
         "Validation Dice": v["val"]["dice_mean"], "Test Dice": v["test"]["dice_mean"],
         "Test IoU": v["test"]["iou_mean"], "Test pixel accuracy": v["test"]["pixel_accuracy"],
         "Test loss": v["test"]["loss"]} for k, v in report["variants"].items()]).round(4),
        hide_index=True, width="stretch")
    st.caption("The deployed model was chosen by validation Dice, not by test results." if len(report["variants"]) > 1
               else "Only the handout configuration was completed for this dataset.")

    st.subheader("Test predictions")
    st.image(str(folder / "test_predictions.png"), width=760,
             caption="Eight test images evenly spaced from the lowest to the highest Dice.")
    st.subheader("Where it fails")
    st.image(str(folder / "worst_cases.png"), caption="The five lowest-scoring test images.")
    a, b = st.columns([2, 3])
    a.image(str(folder / "confusion_matrix.png"), caption="Test pixels, as a share of each true class.")
    b.dataframe(get_per_image(dataset).round(4), hide_index=True, width="stretch", height=380)
    st.subheader("Training examples")
    st.image(str(folder / "dataset_samples.png"), caption="Images with binary masks: 1 (white) is the target, 0 is background.")
    st.markdown((folder / "discussion.md").read_text(encoding="utf-8"))


st.title("U-Net segmentation lab")
dataset = st.sidebar.radio("Model", list(DATASETS), format_func=lambda d: DATASETS[d]["title"])
st.sidebar.caption("Two compact U-Nets (7.8 million parameters, 128×128 input) trained separately, one per dataset.")
if dataset == "liver":
    st.sidebar.warning("Coursework only. Not for medical use.")
st.sidebar.markdown("[Source code](https://github.com/MuhammedCanOzkesemen/unet-segmentation-lab)")

tab_try, tab_results = st.tabs(["Try the model", "Results"])
with tab_try:
    try_model(dataset)
with tab_results:
    show_results(dataset)
