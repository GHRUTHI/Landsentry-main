"""Unit tests for the v2 data/metric/loss code.  Run: python -m pytest tests/test_v2_pipeline.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_v2 import build_inputs, compute_stats  # noqa: E402
from utils.metrics_v2 import best_threshold, counts, object_metrics, scores  # noqa: E402
from utils.raster_io import IGNORE_INDEX, rasterize_polygons, tile_array  # noqa: E402


def test_rasterize_square_and_hole():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
    hole = np.array([[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]], float)
    m = rasterize_polygons([[sq, hole]], x0=0, y0=10, px=1, py=1, h=10, w=10)
    assert m.sum() == 100 - 4


def test_tile_array_no_overlap_and_ignore_padding():
    img = np.ones((2, 100, 70), np.float32)
    msk = np.zeros((100, 70), np.uint8)
    ims, mks, org = tile_array(img, msk, 64, min_valid=0.0)
    assert ims.shape[1:] == (2, 64, 64)
    assert len(set(org)) == len(org) == 4                    # 2 x 2 windows, stride = patch
    assert (mks[-1] == IGNORE_INDEX).any()                   # padded edge is ignored


def test_build_inputs_by_name_and_ndvi():
    names = ["pre_B2", "pre_B3", "pre_B4", "pre_B8", "post_B2", "post_B3", "post_B4", "post_B8", "slope"]
    x = np.zeros((1, 9, 4, 4), np.float32)
    x[:, 2] = 0.1; x[:, 3] = 0.3        # pre: red 0.1, nir 0.3 -> NDVI 0.5
    x[:, 6] = 0.2; x[:, 7] = 0.2        # post: NDVI 0
    x[:, 8] = 30.0
    pre, post, lab = build_inputs(x, names, use_ndvi=True)
    assert lab == ["B2", "B3", "B4", "B8", "NDVI", "slope"]
    assert np.allclose(pre[0, 4], 0.5, atol=1e-4) and np.allclose(post[0, 4], 0.0, atol=1e-4)
    assert np.allclose(pre[0, 5], 30.0) and np.allclose(post[0, 5], 30.0)  # static layer on both
    s = compute_stats(pre, post, np.zeros((1, 4, 4), np.uint8))
    assert len(s["mean"]) == 6


def test_metrics_ignore_and_threshold():
    m = np.zeros((2, 8, 8), np.uint8); m[:, 2:4, 2:4] = 1; m[0, 0] = IGNORE_INDEX
    p = (m == 1).astype(float) * 0.8; p[0, 0] = 1.0             # ignored pixels never count
    assert scores(*counts(p, m, 0.5))["f1"] == 1.0
    assert best_threshold(p, m) <= 0.8
    om = object_metrics(p, m, 0.5)
    assert om["objects"] == 2 and om["detection_rate"] == 1.0 and om["false_alarm_objects_per_km2"] == 0


def test_losses_ignore_pixels():
    torch = pytest.importorskip("torch")
    from models.losses import MaskedBCEDiceLoss, NNPULoss
    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    t = torch.zeros(1, 1, 4, 4); t[..., :2, :2] = 1
    v = torch.ones(1, 1, 4, 4); v[..., 3, 3] = 0
    for loss in (MaskedBCEDiceLoss(), NNPULoss(prior=0.3)):
        out = loss(logits, t, v)
        out.backward()
        assert torch.isfinite(out)
        assert logits.grad[..., 3, 3].abs().item() == 0          # ignored pixel gets no gradient
        logits.grad = None


def test_models_forward_shapes():
    torch = pytest.importorskip("torch")
    from models.siamese_cnn import SiameseChangeDetector
    from models.transformer_cd import TransformerChangeDetector
    a, b = torch.randn(2, 5, 64, 64), torch.randn(2, 5, 64, 64)
    for m in (SiameseChangeDetector(5), TransformerChangeDetector(5)):
        assert m(a, b).shape == (2, 1, 64, 64)
