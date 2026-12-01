"""End-to-end checks on synthetic data. No dataset or pretrained weights needed."""
import numpy as np
import pytest
import torch
from PIL import Image

from vshift.data import GRID_H, GRID_W
from vshift.features import extract_features, load_features, save_features
from vshift.head import evaluate, pick_threshold, predict, train_head


def planted_features(n=40, dim=32, seed=0):
    """Random features where one coordinate carries the label, plus a few ignored patches."""
    g = torch.Generator().manual_seed(seed)
    labels = (torch.rand(n, GRID_H, GRID_W, generator=g) < 0.15).to(torch.int8)
    labels[:, 0, :3] = -1
    feats = torch.randn(n, GRID_H, GRID_W, dim, generator=g)
    feats[..., 0] += 3.0 * (labels == 1)
    return feats.half(), labels


def test_head_learns_planted_signal_and_generalises():
    # Sized like the real data (a few hundred images). The planted signal is one coordinate
    # shifted by 3 standard deviations, so AP tops out around 0.93 rather than 1.0.
    tr_f, tr_l = planted_features(n=300, seed=0)
    va_f, va_l = planted_features(n=80, seed=1)
    head = train_head(tr_f, tr_l, epochs=30, device="cpu")
    thr = pick_threshold(predict(head, tr_f), tr_l)
    m = evaluate(predict(head, va_f), va_l, thr)
    assert m["ap"] > 0.85 and m["f1"] > 0.75


def test_ignored_patches_are_excluded_from_metrics():
    f, l = planted_features()
    head = train_head(f, l, epochs=3, device="cpu")
    m = evaluate(predict(head, f), l, 0.5)
    assert m["n_patches"] == int((l >= 0).sum())


def test_feature_cache_round_trip(tmp_path):
    f, l = planted_features(n=4)
    save_features(tmp_path / "x.pt", f, l, {"a": 1})
    f2, l2, meta = load_features(tmp_path / "x.pt")
    assert torch.equal(f, f2) and torch.equal(l, l2) and meta == {"a": 1}


def test_extraction_shapes_with_tiny_random_dinov2(tmp_path):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Dinov2Config(hidden_size=48, num_hidden_layers=2, num_attention_heads=2,
                                    intermediate_size=96, patch_size=14, image_size=224)
    model = transformers.Dinov2Model(cfg).eval()

    items = []
    for i in range(3):
        path = tmp_path / f"{i}.jpg"
        Image.fromarray(np.random.randint(0, 255, (900, 1600, 3), dtype=np.uint8)).save(path)
        items.append({"image_path": str(path), "width": 1600, "height": 900,
                      "boxes": np.array([[400, 300, 800, 600]], dtype=np.float32)})

    feats, labels = extract_features(items, model, batch_size=2, num_workers=0, device="cpu")
    assert feats.shape == (3, GRID_H, GRID_W, 48) and feats.dtype == torch.float16
    assert labels.shape == (3, GRID_H, GRID_W)
    assert int((labels == 1).sum()) > 0
