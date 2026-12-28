import numpy as np
import pytest

from src.distance import box_distance, box_iou, drop_duplicates, lidar_box_distance


def test_distance_ignores_background_at_box_edges():
    depth = np.full((100, 100), 60.0)   # background
    depth[30:70, 30:70] = 12.0          # car
    assert box_distance(depth, (20, 20, 80, 80)) == 12.0


def test_distance_without_valid_depth_is_none():
    assert box_distance(np.zeros((10, 10)), (0, 0, 9, 9)) is None


def test_distance_box_partly_outside_image():
    assert box_distance(np.full((50, 50), 7.0), (-20, -20, 30, 30)) == 7.0


def test_lidar_distance_uses_only_the_middle_of_the_box():
    uv = np.array([[50, 50]] * 5 + [[22, 22]] * 20, float)  # 5 on the car, 20 near a corner
    z = np.array([12.0] * 5 + [60.0] * 20)
    assert lidar_box_distance(uv, z, (20, 20, 80, 80)) == (12.0, 5, 0.0)


def test_lidar_distance_needs_enough_points():
    uv, z = np.full((4, 2), 50.0), np.full(4, 12.0)
    assert lidar_box_distance(uv, z, (20, 20, 80, 80)) == (None, 4, None)


def test_lidar_spread_shows_mixed_surfaces():
    uv, z = np.full((10, 2), 50.0), np.array([12.0] * 6 + [40.0] * 4)
    median, _, spread = lidar_box_distance(uv, z, (20, 20, 80, 80))
    assert median == 12.0
    assert spread == 28.0


def test_iou_by_hand():
    # Overlap 5 x 10 = 50, union 100 + 100 - 50 = 150
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def test_duplicates_keep_the_more_confident_box():
    boxes = [(0, 0, 100, 100), (1, 1, 100, 100), (200, 0, 300, 100)]
    assert drop_duplicates(boxes, [0.4, 0.9, 0.5]) == [1, 2]
    assert drop_duplicates([], []) == []
