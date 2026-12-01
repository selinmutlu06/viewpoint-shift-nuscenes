"""Camera rotation: the warped image and the recomputed labels must move together."""
import numpy as np
from PIL import Image

from vshift.data import (IMG_H, IMG_W, RandomShift, PatchDataset, boxes_to_grid, rotation,
                         shift_boxes, warp_image)

K = np.array([[1260.0, 0, 800.0], [0, 1260.0, 450.0], [0, 0, 1]])
W, H = 1600, 900


def cube(center, size=1.0):
    """3x8 corners of an axis-aligned cube in the camera frame."""
    cx, cy, cz = center
    d = size / 2
    return np.array([[cx + sx * d, cy + sy * d, cz + sz * d]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]).T


def box_center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def bright_centroid(img):
    a = np.asarray(img).astype(float).sum(axis=2)
    ys, xs = np.nonzero(a > 600)
    return np.array([xs.mean(), ys.mean()])


def test_identity_rotation_changes_nothing():
    c = cube((2.0, 0.5, 20.0))
    before = shift_boxes(c[None], K, np.eye(3), W, H)
    after = shift_boxes(c[None], K, rotation(0, 0), W, H)
    assert np.allclose(before, after)


def test_pitch_up_moves_scene_down_and_yaw_right_moves_scene_left():
    c = cube((0.0, 0.0, 20.0))
    base = box_center(shift_boxes(c[None], K, np.eye(3), W, H)[0])
    down = box_center(shift_boxes(c[None], K, rotation(pitch_deg=5), W, H)[0])
    left = box_center(shift_boxes(c[None], K, rotation(yaw_deg=5), W, H)[0])
    assert down[1] > base[1] and abs(down[0] - base[0]) < 1
    assert left[0] < base[0] and abs(left[1] - base[1]) < 1
    assert abs((down[1] - base[1]) - 1260 * np.tan(np.radians(5))) < 2  # f * tan(theta)


def test_warped_image_and_labels_agree():
    """Paint a bright block where a cube projects, warp the image, and compare with the rotated box."""
    c = cube((0.0, 0.0, 20.0), size=2.0)
    box = shift_boxes(c[None], K, np.eye(3), W, H)[0]
    sx, sy = IMG_W / W, IMG_H / H
    img = Image.new("RGB", (IMG_W, IMG_H), (0, 0, 0))
    x0, y0, x1, y1 = box * np.array([sx, sy, sx, sy])
    img.paste((255, 255, 255), (int(x0), int(y0), int(x1), int(y1)))
    for pitch, yaw in [(8, 0), (-8, 0), (0, 10), (0, -10), (6, -8)]:
        R = rotation(pitch, yaw)
        warped = warp_image(img, K, R, W, H)
        expected = box_center(shift_boxes(c[None], K, R, W, H)[0]) * np.array([sx, sy])
        got = bright_centroid(warped)
        assert np.abs(got - expected).max() < 2.0, (pitch, yaw, got, expected)


def test_random_shift_is_deterministic_and_bounded():
    rs = RandomShift(max_pitch=8, max_yaw=12, seed=3)
    assert rs(5) == rs(5) and rs(5) != rs(6)
    vals = np.array([rs(i) for i in range(200)])
    assert np.abs(vals[:, 0]).max() <= 8 and np.abs(vals[:, 1]).max() <= 12


def test_dataset_shift_matches_box_shift(tmp_path):
    path = tmp_path / "img.png"
    Image.new("RGB", (W, H), (50, 60, 70)).save(path)
    c = cube((2.0, 0.5, 20.0), size=2.0)
    base_box = shift_boxes(c[None], K, np.eye(3), W, H)
    item = {"image_path": str(path), "width": W, "height": H, "boxes": base_box,
            "corners": c[None], "K": K}
    plain = PatchDataset([item])[0][1]
    assert (plain == boxes_to_grid(base_box, W, H)).all()
    _, shifted = PatchDataset([item], shift=(0, 10))[0]
    expect = boxes_to_grid(shift_boxes(c[None], K, rotation(0, 10), W, H), W, H)
    assert (shifted == expect).all() and not (shifted == plain).all()
