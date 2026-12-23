"""End-to-end checks on the deployed models, samples and Streamlit pages."""
import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from unet_lab.config import DATASETS, ROOT
from unet_lab.data import resize_mask
from unet_lab.inference import Segmenter
from unet_lab.metrics import calculate_dice_iou


@pytest.mark.parametrize("dataset", DATASETS)
def test_samples_reproduce_the_reported_scores(dataset):
    """Deployed model + app preprocessing must give the Dice recorded at training time."""
    model = Segmenter(ROOT / "models" / f"{dataset}.onnx")
    table = pd.read_csv(ROOT / "results" / dataset / "per_image.csv")
    reported = {r.image.replace("/", "_"): r for r in table.itertuples()}
    test_keys = {k.replace("/", "_") for k in json.loads((ROOT / "splits" / f"{dataset}.json").read_text())["test"]}
    masks = list((ROOT / "samples" / dataset).glob("*_mask.png"))
    assert len(masks) >= 5
    for path in masks:
        name = path.name.removesuffix("_mask.png")
        assert name in test_keys
        raw = np.asarray(Image.open(path))
        assert set(np.unique(raw)) == {0, 255}
        prob = model.predict(Image.open(next(path.parent.glob(f"{name}.*"))))
        assert prob.shape == (128, 128) and 0 <= prob.min() <= prob.max() <= 1
        dice, iou = calculate_dice_iou(resize_mask(raw > 0), prob)
        assert dice == pytest.approx(reported[name].dice, abs=2e-3)
        assert iou == pytest.approx(reported[name].iou, abs=2e-3)


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA", "P"])
def test_any_image_mode_and_shape(mode):
    model = Segmenter(ROOT / "models" / "liver.onnx")
    assert model.predict(Image.new(mode, (37, 501))).shape == (128, 128)


def open_app(dataset):
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(dataset).run()
    assert not app.exception
    return app


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_sample_renders(dataset):
    app = open_app(dataset)
    picker = app.selectbox(key=f"sample_{dataset}")
    for option in list(picker.options):
        app.selectbox(key=f"sample_{dataset}").select(option.replace(" ", "_") if "_" in option else option)
        app.run()
        assert not app.exception
    assert app.metric[0].label == "Dice"


@pytest.mark.parametrize("dataset", DATASETS)
def test_upload(dataset):
    app = open_app(dataset)
    app.segmented_control(key=f"source_{dataset}").set_value("Upload an image").run()
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "gray").save(buffer, "PNG")
    app.file_uploader(key=f"upload_{dataset}").upload("a.png", buffer.getvalue(), "image/png").run()
    assert not app.exception and app.metric[0].label.startswith("Area")
    app.file_uploader(key=f"upload_{dataset}").upload("bad.png", b"not an image", "image/png").run()
    assert not app.exception and len(app.error) == 1
