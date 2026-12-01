import numpy as np

from vshift.data import GRID_H, GRID_W, IMG_H, IMG_W, PATCH, boxes_to_grid, project_box

W, H = 1600, 900
K = np.array([[1260.0, 0, 800.0], [0, 1260.0, 450.0], [0, 0, 1]])


def box_corners(center, size):
    """3x8 corners of an axis-aligned box in camera coordinates (x right, y down, z forward)."""
    cx, cy, cz = center
    sx, sy, sz = (s / 2 for s in size)
    return np.array([[cx + dx * sx, cy + dy * sy, cz + dz * sz]
                     for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)]).T


def test_project_box_matches_pinhole_model():
    corners = box_corners((2.0, 0.5, 20.0), (2.0, 1.6, 4.0))
    b = project_box(corners, K, W, H)
    # The box spans depth 18 to 22. Its left edge (x = 1) is smallest on the far face,
    # its right edge (x = 3) is largest on the near face, and vertically the near face wins.
    assert np.isclose(b[0], 800 + 1260 * 1.0 / 22.0, atol=0.5)
    assert np.isclose(b[2], 800 + 1260 * 3.0 / 18.0, atol=0.5)
    assert np.isclose(b[1], 450 + 1260 * (0.5 - 0.8) / 18.0, atol=0.5)
    assert np.isclose(b[3], 450 + 1260 * (0.5 + 0.8) / 18.0, atol=0.5)


def test_project_box_rejects_box_behind_camera_plane():
    assert project_box(box_corners((0, 0, 1.0), (2.0, 1.6, 4.0)), K, W, H) is None


def test_project_box_clips_to_image():
    b = project_box(box_corners((-6.0, 0.0, 8.0), (4.0, 1.6, 2.0)), K, W, H)
    assert b[0] == 0 and 0 < b[2] < W


def test_grid_shape_and_multiples_of_patch_size():
    assert IMG_W % PATCH == 0 and IMG_H % PATCH == 0
    assert boxes_to_grid(np.zeros((0, 4)), W, H).shape == (GRID_H, GRID_W)


def test_empty_image_is_all_background():
    assert (boxes_to_grid(np.zeros((0, 4)), W, H) == 0).all()


def test_box_covering_whole_patches_is_positive_with_ignore_border():
    # Exactly patches 10..14 horizontally and 5..8 vertically in the resized frame.
    x0, x1 = 10 * PATCH * W / IMG_W, 15 * PATCH * W / IMG_W
    y0, y1 = 5 * PATCH * H / IMG_H, 9 * PATCH * H / IMG_H
    grid = boxes_to_grid(np.array([[x0, y0, x1, y1]]), W, H)
    assert (grid[5:9, 10:15] == 1).all()
    assert (grid[:4, :] == 0).all() and (grid[:, :9] == 0).all()
    assert int((grid == 1).sum()) == 4 * 5


def test_half_covered_patch_is_ignored_when_below_threshold():
    # Cover 30% of one patch only: neither positive nor background.
    x0 = 3 * PATCH * W / IMG_W
    x1 = x0 + 0.3 * PATCH * W / IMG_W
    y0, y1 = 2 * PATCH * H / IMG_H, 3 * PATCH * H / IMG_H
    grid = boxes_to_grid(np.array([[x0, y0, x1, y1]]), W, H)
    assert grid[2, 3] == -1
