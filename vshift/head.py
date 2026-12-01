"""Light head on frozen patch features, plus patch-level metrics."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve


class Head(nn.Module):
    """Standardises features with training statistics, then a linear or one-hidden-layer MLP."""

    def __init__(self, dim, hidden=0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.net = nn.Linear(dim, 1) if hidden == 0 else nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x.float() - self.mean) / self.std).squeeze(-1)


def train_head(feats, labels, epochs=30, lr=1e-3, weight_decay=1e-4, hidden=0,
               batch_size=8, device=None, seed=0):
    """Fit the head on (N, H, W, D) features and (N, H, W) labels. Labels of -1 are ignored."""
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    feats, labels = feats.to(device), labels.to(device)

    head = Head(feats.shape[-1], hidden).to(device)
    flat = feats.reshape(-1, feats.shape[-1]).float()
    head.mean.copy_(flat.mean(0))
    head.std.copy_(flat.std(0).clamp_min(1e-6))

    valid = labels >= 0
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    n = feats.shape[0]
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = head(feats[idx])
            v = valid[idx]
            loss = F.binary_cross_entropy_with_logits(
                logits[v], labels[idx][v].float(), pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:3d}  loss {total / n:.4f}")
    return head.eval().cpu()


@torch.inference_mode()
def predict(head, feats, batch_size=64):
    """Vehicle probabilities (N, H, W)."""
    out = [torch.sigmoid(head(feats[i:i + batch_size])) for i in range(0, feats.shape[0], batch_size)]
    return torch.cat(out)


def pick_threshold(probs, labels):
    """Probability threshold that maximises patch F1. Choose it on training data only."""
    keep = labels >= 0
    p, r, t = precision_recall_curve((labels[keep] == 1).numpy(), probs[keep].numpy())
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def evaluate(probs, labels, threshold):
    keep = labels >= 0
    y = (labels[keep] == 1).numpy()
    s = probs[keep].numpy()
    pred = s >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    return {
        "ap": float(average_precision_score(y, s)) if y.any() else float("nan"),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "threshold": float(threshold),
        "n_patches": int(keep.sum()),
        "n_vehicle_patches": int(y.sum()),
    }
