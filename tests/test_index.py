"""build_index glue logic against a stand-in for the nuScenes API (real devkit Box class)."""
import numpy as np
import pytest

pytest.importorskip("nuscenes")
from nuscenes.utils.data_classes import Box  # noqa: E402
from pyquaternion import Quaternion  # noqa: E402

from vshift.data import build_index  # noqa: E402

K = np.array([[1260.0, 0, 800.0], [0, 1260.0, 450.0], [0, 0, 1]])


def make_box(name, token, center=(2.0, 0.5, 20.0)):
    return Box(center, [2.0, 4.0, 1.6], Quaternion(), name=name, token=token)


class FakeNuScenes:
    visibility = {"car_ok": "4", "car_hidden": "1", "ped": "4", "bike": "4", "truck_ok": "3", "car_behind": "4"}

    def __init__(self, version, dataroot, verbose):
        self.scene = [{"token": "s_train", "name": "scene-0061"}, {"token": "s_val", "name": "scene-0103"}]
        self.sample = [
            {"token": "smp_train", "scene_token": "s_train", "data": {"CAM_FRONT": "sd_train"}},
            {"token": "smp_val", "scene_token": "s_val", "data": {"CAM_FRONT": "sd_val"}},
        ]

    def get_sample_data(self, token, box_vis_level=None):
        boxes = [
            make_box("vehicle.car", "car_ok"),
            make_box("vehicle.car", "car_hidden", (-3.0, 0.5, 25.0)),
            make_box("human.pedestrian.adult", "ped", (0.0, 0.5, 12.0)),
            make_box("vehicle.bicycle", "bike", (4.0, 0.5, 15.0)),
            make_box("vehicle.truck", "truck_ok", (-2.0, 0.5, 30.0)),
            make_box("vehicle.car", "car_behind", (0.0, 0.5, 0.5)),
        ]
        return f"/fake/{token}.jpg", boxes, K

    def get(self, table, token):
        if table == "sample_data":
            return {"width": 1600, "height": 900}
        return {"visibility_token": self.visibility[token]}


def test_build_index_filters_split_category_visibility_and_depth(monkeypatch):
    monkeypatch.setattr("nuscenes.nuscenes.NuScenes", FakeNuScenes)
    train = build_index("/fake", "mini_train")
    val = build_index("/fake", "mini_val")

    assert [i["sample_token"] for i in train] == ["smp_train"]
    assert [i["sample_token"] for i in val] == ["smp_val"]
    item = train[0]
    # Kept: car_ok and truck_ok. Dropped: hidden car (visibility 1), pedestrian, bicycle,
    # and the car whose near face is behind the depth cutoff.
    assert item["boxes"].shape == (2, 4)
    assert item["width"] == 1600 and item["height"] == 900
    assert item["corners"].shape == (2, 3, 8) and item["K"].shape == (3, 3)
    assert (item["boxes"][:, 2] > item["boxes"][:, 0]).all()
