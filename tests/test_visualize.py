import numpy as np

from run_visualize import draw
from run_shift import cell_codes


def test_cell_codes():
    labels = np.array([[1, 1, 0, 0, -1]])
    probs = np.array([[0.9, 0.1, 0.9, 0.1, 0.9]])
    assert cell_codes(probs, labels, 0.5).tolist() == [[1, 3, 2, 0, 4]]


def test_draw_writes_png(tmp_path):
    cells = "".join(str(i % 5) for i in range(19 * 34))
    grids = {"shape": [19, 34], "shift": [8, 0], "columns": ["A", "B"],
             "rows": [{"image_index": 0, "vehicle_patches": 5, "cells": {"A": cells, "B": cells}}]}
    out = tmp_path / "p.png"
    draw(grids, out)
    assert out.stat().st_size > 1000
