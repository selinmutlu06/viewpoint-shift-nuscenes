"""nuScenes loading and patch-level vehicle labels.

Every image is resized to IMG_W x IMG_H, which is an exact multiple of the
DINOv2 patch size, so one backbone patch corresponds to one cell of a
GRID_H x GRID_W label grid.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PATCH = 14
IMG_W, IMG_H = 476, 266
GRID_W, GRID_H = IMG_W // PATCH, IMG_H // PATCH  # 34 x 19

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

EXCLUDED_CATEGORIES = ("vehicle.bicycle", "vehicle.motorcycle")

# A patch is a vehicle patch when at least POS_FRAC of it is covered by a vehicle
# box, a background patch when at most NEG_FRAC is covered, and ignored otherwise.
POS_FRAC = 0.5
NEG_FRAC = 0.05


def is_vehicle(category_name: str) -> bool:
    return category_name.startswith("vehicle.") and category_name not in EXCLUDED_CATEGORIES


def project_box(corners, K, width, height, min_depth=0.1):
    """2D box (x0, y0, x1, y1) in pixels from 3x8 camera-frame box corners.

    Returns None when any corner is closer than min_depth to the camera plane
    (the projection is unreliable) or when the clipped box is empty.
    """
    corners = np.asarray(corners, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if corners[2].min() < min_depth:
        return None
    uvw = K @ corners
    uv = uvw[:2] / uvw[2]
    x0, y0 = uv.min(axis=1)
    x1, y1 = uv.max(axis=1)
    x0, x1 = np.clip([x0, x1], 0, width)
    y0, y1 = np.clip([y0, y1], 0, height)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def boxes_to_grid(boxes, width, height) -> torch.Tensor:
    """Patch labels from 2D boxes given in original-image pixels.

    Returns an int8 tensor of shape (GRID_H, GRID_W) with 1 for vehicle,
    0 for background and -1 for patches that are only partly covered.
    """
    mask = torch.zeros(IMG_H, IMG_W)
    sx, sy = IMG_W / width, IMG_H / height
    for x0, y0, x1, y1 in np.asarray(boxes).reshape(-1, 4):
        xa, xb = int(np.floor(x0 * sx)), int(np.ceil(x1 * sx))
        ya, yb = int(np.floor(y0 * sy)), int(np.ceil(y1 * sy))
        mask[max(ya, 0):min(yb, IMG_H), max(xa, 0):min(xb, IMG_W)] = 1.0
    coverage = F.adaptive_avg_pool2d(mask[None, None], (GRID_H, GRID_W))[0, 0]
    grid = torch.full((GRID_H, GRID_W), -1, dtype=torch.int8)
    grid[coverage >= POS_FRAC] = 1
    grid[coverage <= NEG_FRAC] = 0
    return grid


def build_index(dataroot, split="mini_train", version="v1.0-mini",
                cameras=("CAM_FRONT",), min_visibility=2):
    """List of dicts with image path and 2D vehicle boxes for one split.

    min_visibility uses the nuScenes visibility bins (1 = 0-40% visible,
    2 = 40-60%, 3 = 60-80%, 4 = 80-100%). The default drops vehicles that are
    mostly hidden, since they would be labelled as vehicles without being
    visible in the image.
    """
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
    scene_names = set(create_splits_scenes()[split])
    scene_name = {s["token"]: s["name"] for s in nusc.scene}

    items, skipped = [], 0
    for sample in nusc.sample:
        if scene_name[sample["scene_token"]] not in scene_names:
            continue
        for cam in cameras:
            token = sample["data"][cam]
            path, boxes, K = nusc.get_sample_data(token, box_vis_level=BoxVisibility.ANY)
            record = nusc.get("sample_data", token)
            width, height = record["width"], record["height"]
            xyxy = []
            for box in boxes:
                if not is_vehicle(box.name):
                    continue
                if int(nusc.get("sample_annotation", box.token)["visibility_token"]) < min_visibility:
                    continue
                b = project_box(box.corners(), K, width, height)
                if b is None:
                    skipped += 1
                    continue
                xyxy.append(b)
            items.append({
                "sample_token": sample["token"],
                "camera": cam,
                "image_path": path,
                "width": width,
                "height": height,
                "boxes": np.array(xyxy, dtype=np.float32).reshape(-1, 4),
            })
    print(f"{split}: {len(items)} images, {sum(len(i['boxes']) for i in items)} vehicle boxes, "
          f"{skipped} boxes skipped (corner behind camera or empty after clipping)")
    return items


class PatchDataset(torch.utils.data.Dataset):
    """Yields a normalised image tensor (3, IMG_H, IMG_W) and its patch label grid."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        img = Image.open(item["image_path"]).convert("RGB").resize((IMG_W, IMG_H), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = boxes_to_grid(item["boxes"], item["width"], item["height"])
        return x, y
