"""Train the patch head on cached features and report train and validation metrics.

    python run_train.py
"""
import argparse
import json
from pathlib import Path

import torch

from run_extract import cache_path
from vshift.features import load_features
from vshift.head import evaluate, pick_threshold, predict, train_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--cameras", nargs="+", default=["CAM_FRONT"])
    ap.add_argument("--hidden", type=int, default=0, help="0 for a linear head")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    tr_feats, tr_labels, _ = load_features(cache_path(args.features, args.model, args.cameras, "mini_train"))
    va_feats, va_labels, _ = load_features(cache_path(args.features, args.model, args.cameras, "mini_val"))

    head = train_head(tr_feats, tr_labels, epochs=args.epochs, lr=args.lr, hidden=args.hidden)

    tr_probs, va_probs = predict(head, tr_feats), predict(head, va_feats)
    threshold = pick_threshold(tr_probs, tr_labels)  # fixed on train, reused on every later eval
    metrics = {
        "train": evaluate(tr_probs, tr_labels, threshold),
        "val": evaluate(va_probs, va_labels, threshold),
        "config": vars(args),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "dim": tr_feats.shape[-1],
                "hidden": args.hidden, "threshold": threshold}, out / "head.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for split in ("train", "val"):
        m = metrics[split]
        print(f"{split:5s}  AP {m['ap']:.3f}  F1 {m['f1']:.3f}  IoU {m['iou']:.3f}  "
              f"P {m['precision']:.3f}  R {m['recall']:.3f}")


if __name__ == "__main__":
    main()
