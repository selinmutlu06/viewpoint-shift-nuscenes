"""Draw the patch-level predictions saved by run_shift.py.

    python run_visualize.py --grids outputs/grids.json --out outputs/patches.png

Each cell is one 14 x 14 pixel patch of the validation image. The figure uses patch labels and
predictions only, so it contains no nuScenes imagery.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# 0 background, 1 hit, 2 false alarm, 3 miss, 4 ignored
COLORS = ["#f4f1ea", "#2a9d8f", "#e9a23b", "#c0392b", "#cfcfcf"]
LABELS = ["background", "vehicle found", "false alarm", "vehicle missed", "ignored"]


def draw(grids, out):
    h, w = grids["shape"]
    rows, cols = grids["rows"], grids["columns"]
    cmap = ListedColormap(COLORS)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.9 * len(cols), 2.5 * len(rows) + 0.9), squeeze=False)
    for r, row in enumerate(rows):
        for c, title in enumerate(cols):
            ax = axes[r][c]
            codes = np.array([int(ch) for ch in row["cells"][title]]).reshape(h, w)
            ax.imshow(codes, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
            ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.4)
            ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10)
            found = int((codes == 1).sum())
            vehicle = int(((codes == 1) | (codes == 3)).sum())
            ax.set_xlabel(f"{found} of {vehicle} vehicle patches found", fontsize=8)
    pitch, yaw = grids["shift"]
    fig.suptitle(f"Frozen DINOv2 patch predictions on nuScenes mini validation, camera shifted by "
                 f"pitch {pitch:+g}° yaw {yaw:+g}°", fontsize=10.5)
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(COLORS, LABELS)],
               loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="outputs/grids.json")
    ap.add_argument("--out", default="outputs/patches.png")
    args = ap.parse_args()
    draw(json.loads(Path(args.grids).read_text()), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
