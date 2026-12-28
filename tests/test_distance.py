import numpy as np

from src.distance import box_distance


def test_distance_ignores_background_at_box_edges():
    depth = np.full((100, 100), 60.0)   # background
    depth[30:70, 30:70] = 12.0          # car
    assert box_distance(depth, (20, 20, 80, 80)) == 12.0


def test_distance_without_valid_depth_is_none():
    assert box_distance(np.zeros((10, 10)), (0, 0, 9, 9)) is None


def test_distance_box_partly_outside_image():
    assert box_distance(np.full((50, 50), 7.0), (-20, -20, 30, 30)) == 7.0
