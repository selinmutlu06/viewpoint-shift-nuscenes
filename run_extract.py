"""Extract and cache frozen DINOv2 patch features for nuScenes mini splits.

    python run_extract.py --dataroot /path/to/nuscenes
"""
import argparse
from pathlib import Path

from vshift.data import build_index
from vshift.features import extract_features, load_backbone, save_features


def cache_path(out_dir, model_name, cameras, split):
    return Path(out_dir) / f"{model_name.split('/')[-1]}__{'-'.join(cameras)}__{split}.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--splits", nargs="+", default=["mini_train", "mini_val"])
    ap.add_argument("--cameras", nargs="+", default=["CAM_FRONT"])
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--out", default="features")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model = load_backbone(args.model)
    for split in args.splits:
        items = build_index(args.dataroot, split, args.version, tuple(args.cameras))
        feats, labels = extract_features(items, model, batch_size=args.batch_size)
        path = cache_path(args.out, args.model, args.cameras, split)
        save_features(path, feats, labels, {"model": args.model, "cameras": args.cameras, "split": split})
        print(f"saved {path}  feats {tuple(feats.shape)}  "
              f"vehicle patches {int((labels == 1).sum())} / {labels.numel()}")


if __name__ == "__main__":
    main()
