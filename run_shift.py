"""Measure how the trained head holds up when the camera is rotated, and try one fix.

    python run_shift.py --dataroot /path/to/nuscenes
    python run_shift.py --dataroot /path/to/nuscenes --augment

Needs the cached features and outputs/head.pt from run_extract.py and run_train.py.
The baseline head and its threshold are never refit. With --augment, a second head is trained on the
original training features plus features from randomly rotated training images, and both heads are
scored on the same rotated validation images.
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from run_extract import cache_path
from vshift.data import RandomShift, build_index
from vshift.features import extract_features, load_backbone, load_features
from vshift.head import Head, evaluate, pick_threshold, predict, train_head

SENTINEL = "GRIDS_B64:"


def name(cfg):
    return f"pitch{cfg[0]:+g}_yaw{cfg[1]:+g}"


def cell_codes(probs, labels, thr):
    """Per patch: 0 true negative, 1 true positive, 2 false positive, 3 false negative, 4 ignored."""
    pred = probs >= thr
    codes = np.zeros(labels.shape, dtype=np.int8)
    codes[(labels == 1) & pred] = 1
    codes[(labels == 0) & pred] = 2
    codes[(labels == 1) & ~pred] = 3
    codes[labels < 0] = 4
    return codes


def load_head(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    head = Head(ckpt["dim"], ckpt["hidden"])
    head.load_state_dict(ckpt["state_dict"])
    return head.eval(), ckpt["threshold"], ckpt["hidden"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--features", default="features")
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--cameras", nargs="+", default=["CAM_FRONT"])
    ap.add_argument("--pitches", nargs="+", type=float, default=[-8, -4, 4, 8])
    ap.add_argument("--yaws", nargs="+", type=float, default=[-12, -6, 6, 12])
    ap.add_argument("--augment", action="store_true", help="also train and score the augmented head")
    ap.add_argument("--copies", type=int, default=2, help="rotated copies of each training image")
    ap.add_argument("--max-pitch", type=float, default=8.0)
    ap.add_argument("--max-yaw", type=float, default=12.0)
    ap.add_argument("--viz", nargs=2, type=float, default=[8, 0], metavar=("PITCH", "YAW"),
                    help="shift shown in the saved patch grids")
    ap.add_argument("--viz-images", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    out = Path(args.out)
    cams = tuple(args.cameras)
    base_head, base_thr, hidden = load_head(out / "head.pt")
    model = load_backbone(args.model)
    val_items = build_index(args.dataroot, "mini_val", args.version, cams)

    configs = [(0.0, 0.0)] + [(p, 0.0) for p in args.pitches] + [(0.0, y) for y in args.yaws]
    viz_cfg = (args.viz[0], args.viz[1])
    if viz_cfg not in configs:
        configs.append(viz_cfg)

    val = {}
    for cfg in configs:
        feats, labels = extract_features(val_items, model, batch_size=args.batch_size,
                                         shift=None if cfg == (0.0, 0.0) else cfg)
        val[cfg] = (feats, labels)
        print("extracted val", name(cfg), flush=True)

    heads = {"baseline": (base_head, base_thr)}
    if args.augment:
        tr_feats, tr_labels, _ = load_features(cache_path(args.features, args.model, args.cameras, "mini_train"))
        tr_items = build_index(args.dataroot, "mini_train", args.version, cams)
        all_f, all_l = [tr_feats], [tr_labels]
        for c in range(args.copies):
            f, l = extract_features(tr_items, model, batch_size=args.batch_size,
                                    shift=RandomShift(args.max_pitch, args.max_yaw, seed=c + 1))
            all_f.append(f)
            all_l.append(l)
            print("extracted rotated train copy", c + 1, flush=True)
        aug_f, aug_l = torch.cat(all_f), torch.cat(all_l)
        aug_head = train_head(aug_f, aug_l, epochs=args.epochs, lr=args.lr, hidden=hidden)
        aug_thr = pick_threshold(predict(aug_head, aug_f), aug_l)  # chosen on training data only
        heads["augmented"] = (aug_head, aug_thr)

    results = {k: {} for k in heads}
    probs = {k: {} for k in heads}
    for k, (head, thr) in heads.items():
        for cfg in configs:
            feats, labels = val[cfg]
            p = predict(head, feats)
            probs[k][cfg] = p
            results[k][name(cfg)] = evaluate(p, labels, thr)

    out.mkdir(parents=True, exist_ok=True)
    (out / "shift.json").write_text(json.dumps({"config": vars(args), "results": results}, indent=2))

    print(f"\n{'shift':18s}" + "".join(f"{k + ' AP':>14s}{k + ' F1':>14s}" for k in heads))
    for cfg in configs:
        row = f"{name(cfg):18s}"
        for k in heads:
            m = results[k][name(cfg)]
            row += f"{m['ap']:14.3f}{m['f1']:14.3f}"
        print(row)

    # Patch grids for a few validation images, for run_visualize.py.
    base_labels = val[(0.0, 0.0)][1]
    counts = (base_labels == 1).flatten(1).sum(1).numpy()
    order = [i for i in np.argsort(-counts) if counts[i] >= 10]
    picks = [order[int(q * (len(order) - 1))] for q in np.linspace(0.05, 0.6, args.viz_images)] if order else []
    cols = [("Original view", "baseline", (0.0, 0.0)), ("Shifted view", "baseline", viz_cfg)]
    if args.augment:
        cols.append(("Shifted view, trained with shifts", "augmented", viz_cfg))
    rows = []
    for i in picks:
        cells = {}
        for title, key, cfg in cols:
            thr = heads[key][1]
            cells[title] = "".join(map(str, cell_codes(probs[key][cfg][i].numpy(), val[cfg][1][i].numpy(), thr).flatten()))
        rows.append({"image_index": int(i), "vehicle_patches": int(counts[i]), "cells": cells})
    grids = {"shape": list(base_labels.shape[1:]), "shift": list(viz_cfg), "columns": [c[0] for c in cols], "rows": rows}
    (out / "grids.json").write_text(json.dumps(grids))
    print("\n" + SENTINEL + base64.b64encode(zlib.compress(json.dumps(grids).encode())).decode())


if __name__ == "__main__":
    main()
