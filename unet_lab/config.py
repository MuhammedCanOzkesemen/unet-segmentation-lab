"""Shared settings. Values follow section 8 of the lab handout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_SIZE = 128
SEED = 42
THRESHOLD = 0.5
LEARNING_RATE = 1e-3
EPOCHS = 30
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

DATASETS = {
    "penn_fudan": {
        "title": "Penn-Fudan Pedestrian",
        "target": "pedestrian",
        "url": "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
        "batch_size": 4,  # small dataset: more weight updates per epoch
        "expected_pairs": 170,
    },
    "liver": {
        "title": "Liver Ultrasound",
        "target": "liver",
        "url": "https://www.kaggle.com/api/v1/datasets/download/"
               "orvile/annotated-ultrasound-liver-images-dataset",
        "batch_size": 8,
        "expected_pairs": 732,  # 735 images, 3 have no liver annotation
    },
}
