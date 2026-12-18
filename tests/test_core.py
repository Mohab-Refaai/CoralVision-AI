"""Unit tests for metrics, losses, U-Net shapes and synchronized augmentation (synthetic tensors only)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.metrics import (batch_confusions, check_dice_iou_identity, confusion,
                                    metrics_from_confusion)
from src.models.unet import UNet, count_parameters
from src.training.losses import BCEDiceLoss, MaskedBCEWithLogits, SoftDiceLoss
from src.utils import load_config


def test_confusion_and_metrics_by_hand() -> None:
    pred = np.array([[1, 1, 0, 0], [1, 0, 0, 1]])
    tgt = np.array([[1, 0, 0, 255], [1, 1, 0, 255]])
    c = confusion(pred, tgt)
    assert c.as_dict() == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}  # ignore pixels excluded
    m = metrics_from_confusion(c)
    assert m["iou"] == pytest.approx(2 / 4)
    assert m["dice"] == pytest.approx(4 / 6)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert check_dice_iou_identity(m)


def test_empty_convention() -> None:
    m = metrics_from_confusion(confusion(np.zeros((2, 2)), np.zeros((2, 2))))
    assert m["iou"] == 1 and m["dice"] == 1 and m["accuracy"] == 1


def test_batch_confusions_matches_numpy() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 1, 8, 16, generator=g)
    tgt = torch.randint(0, 2, (3, 8, 16), generator=g)
    tgt[:, 0, :] = 255
    for i, c in enumerate(batch_confusions(logits, tgt)):
        ref = confusion((torch.sigmoid(logits[i, 0]) >= 0.5).numpy().astype(np.uint8), tgt[i].numpy())
        assert c == ref


def test_losses_ignore_pixels() -> None:
    logits = torch.zeros(1, 1, 2, 2)
    t = torch.tensor([[[1, 0], [255, 255]]])
    bce = MaskedBCEWithLogits()(logits, t)
    assert bce.item() == pytest.approx(np.log(2), rel=1e-5)
    # changing logits on ignored pixels must not change any loss
    l2 = logits.clone()
    l2[0, 0, 1, :] = 50.0
    for fn in (MaskedBCEWithLogits(), SoftDiceLoss(), BCEDiceLoss()):
        assert fn(logits, t).item() == pytest.approx(fn(l2, t).item(), abs=1e-6)


def test_dice_loss_perfect_prediction() -> None:
    t = torch.tensor([[[1, 0], [1, 0]]])
    logits = torch.where(t == 1, 30.0, -30.0).unsqueeze(1).float()
    assert SoftDiceLoss(smooth=0.0)(logits, t).item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("hw", [(256, 512), (64, 128)])
def test_unet_shapes(hw: tuple[int, int]) -> None:
    m = UNet(3, 32, 4).eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 3, *hw))
    assert y.shape == (2, 1, *hw)


def test_unet_param_count_and_bad_size() -> None:
    m = UNet(3, 32, 4)
    assert count_parameters(m) == 7_763_041
    with pytest.raises(ValueError):
        m(torch.zeros(1, 3, 100, 100))


def test_augmentation_keeps_image_and_mask_aligned() -> None:
    """A mask equal to a binarised channel of the image must stay equal after geometric augs."""
    from src.data.dataset import build_train_transform

    cfg = load_config()
    cfg["augment"].update(rotate_p=0.0, brightness_contrast_p=0.0)
    cfg["augment"]["color_jitter"]["p"] = 0.0
    tf = build_train_transform(cfg)
    tf.set_random_seed(0)
    rng = np.random.default_rng(0)
    blocks = (rng.random((16, 32)) > 0.5).astype(np.uint8)
    mask = np.kron(blocks, np.ones((32, 32), np.uint8))          # 512x1024
    img = np.repeat((mask * 255)[..., None], 3, axis=2)
    for _ in range(40):
        out = tf(image=img, mask=mask)
        assert out["image"].shape[:2] == out["mask"].shape == (256, 512)
        import cv2

        m = out["mask"]
        k = np.ones((5, 5), np.uint8)
        edge = cv2.dilate(m, k) != cv2.erode(m, k)      # 2-px band where bilinear vs nearest may differ
        edge[[0, -1], :] = True                         # outermost crop row/col: border sampling differs
        edge[:, [0, -1]] = True
        disagree = (out["image"][..., 0] > 127) != (m == 1)
        assert disagree[~edge].mean() < 1e-3          # away from edges image and mask must agree
        assert set(np.unique(out["mask"])) <= {0, 1}


def test_rotation_fills_mask_with_ignore() -> None:
    from src.data.dataset import build_train_transform

    cfg = load_config()
    cfg["augment"].update(rotate_p=1.0, rotate_limit=[15, 15])
    out = build_train_transform(cfg)(image=np.zeros((512, 1024, 3), np.uint8), mask=np.zeros((512, 1024), np.uint8))
    assert (out["mask"] == 255).any() and set(np.unique(out["mask"])) <= {0, 255}


def test_resnet34_unet_shapes_and_factory() -> None:
    from src.models.resnet_unet import ResNet34UNet
    from src.models.unet import build_model

    m = ResNet34UNet(pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(1, 3, 256, 512)).shape == (1, 1, 256, 512)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 3, 240, 512))
    cfg = load_config()
    cfg["model"]["arch"] = "resnet34_unet"
    assert count_parameters(build_model(cfg, pretrained=False)) == count_parameters(m) == 24_349_441
    cfg["model"]["arch"] = "segformer"
    with pytest.raises(ValueError):
        build_model(cfg)
