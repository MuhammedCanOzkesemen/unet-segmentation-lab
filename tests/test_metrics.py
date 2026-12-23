import numpy as np
import pytest

from unet_lab.metrics import binary_crossentropy, calculate_dice_iou, summarise

TRUE = np.array([[1, 1, 0, 0]], float)


def test_known_values():
    dice, iou = calculate_dice_iou(TRUE, np.array([[0.9, 0.2, 0.7, 0.1]]))  # TP=FP=FN=TN=1
    assert dice == pytest.approx(0.5) and iou == pytest.approx(1 / 3)


def test_perfect_empty_and_disjoint():
    assert calculate_dice_iou(TRUE, TRUE) == pytest.approx((1, 1))
    assert calculate_dice_iou(TRUE * 0, TRUE * 0) == pytest.approx((1, 1))
    assert calculate_dice_iou(TRUE, 1 - TRUE) == pytest.approx((0, 0), abs=1e-6)


def test_threshold_is_inclusive():
    assert calculate_dice_iou(np.ones((1, 1)), np.full((1, 1), 0.5))[0] == pytest.approx(1)


def test_summary_and_loss():
    s = summarise(TRUE[None], np.array([[[0.9, 0.2, 0.7, 0.1]]]))
    assert s["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert s["pixel_accuracy"] == s["dice_pooled"] == 0.5
    assert binary_crossentropy(TRUE, np.full_like(TRUE, 0.5)) == pytest.approx(np.log(2))
