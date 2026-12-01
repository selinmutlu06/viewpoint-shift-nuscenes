"""Frozen DINOv2 patch features, cached to disk."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .data import GRID_H, GRID_W, PatchDataset


def load_backbone(name="facebook/dinov2-small"):
    from transformers import AutoModel
    return AutoModel.from_pretrained(name).eval()


@torch.inference_mode()
def extract_features(items, model, batch_size=16, num_workers=2, device=None, shift=None):
    """Patch features (N, GRID_H, GRID_W, D) in fp16 and labels (N, GRID_H, GRID_W).

    shift is passed to PatchDataset, so images and labels can be rendered from a rotated camera.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device).eval()
    loader = DataLoader(PatchDataset(items, shift=shift), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    feats, labels = [], []
    n_patches = GRID_H * GRID_W
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            tokens = model(pixel_values=x).last_hidden_state
        # Layout is [CLS, (register tokens), patch tokens], so the patches are the last n_patches.
        patches = tokens[:, -n_patches:, :]
        if tokens.shape[1] < n_patches + 1:
            raise ValueError(f"Expected at least {n_patches + 1} tokens, got {tokens.shape[1]}")
        feats.append(patches.reshape(-1, GRID_H, GRID_W, patches.shape[-1]).half().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def save_features(path, feats, labels, meta=None):
    torch.save({"feats": feats, "labels": labels, "meta": meta or {}}, path)


def load_features(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["feats"], blob["labels"], blob["meta"]
