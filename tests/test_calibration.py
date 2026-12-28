import numpy as np
import pytest

from src.calibration import CameraProjection, read_calib_file

# LiDAR (x forward, y left, z up) -> camera (x right, y down, z forward)
AXES = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
P = [[700, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]]
IMAGE = (375, 1242)


def test_hand_calculated_point():
    # LiDAR sits 0.3 m behind the camera, so the point is 10.3 - 0.3 = 10 m ahead.
    # 2 m left  -> u = 600 - 700 * 2 / 10 = 460
    # 1 m below -> v = 180 + 700 * 1 / 10 = 250
    projection = CameraProjection(P, np.eye(3), AXES, [0, 0, -0.3])
    uv, z = projection.project(np.array([[10.3, 2.0, -1.0, 0.5]]), IMAGE)
    np.testing.assert_allclose(uv, [[460, 250]])
    np.testing.assert_allclose(z, [10])


def test_points_behind_or_outside_are_dropped():
    projection = CameraProjection(P, np.eye(3), AXES, [0, 0, 0])
    points = np.array([[-10.0, 0, 0], [10.0, 50, 0], [20.0, 0, 0]])  # behind, far left, ahead
    uv, z = projection.project(points, IMAGE)
    np.testing.assert_allclose(z, [20])
    np.testing.assert_allclose(uv, [[600, 180]])


def test_rectification_is_applied_after_the_axis_change():
    # A 90 degree turn about the camera's z axis sends camera (x, y) to (-y, x).
    turn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    projection = CameraProjection(P, turn, AXES, [0, 0, 0])
    uv, _ = projection.project(np.array([[10.0, -2.0, 0.0]]), IMAGE)  # camera (2, 0, 10)
    np.testing.assert_allclose(uv, [[600, 180 + 700 * 2 / 10]])


def test_lateral_undoes_the_projection():
    projection = CameraProjection(P, np.eye(3), AXES, [0, 0, 0])
    uv, z = projection.project(np.array([[10.0, 2.0, 0.0]]), IMAGE)
    assert projection.lateral(uv[0, 0], z[0]) == pytest.approx(-2.0)  # left is negative


def test_calib_file_skips_text_lines(tmp_path):
    (tmp_path / "calib.txt").write_text("calib_time: 15-Mar-2012 11:37:16\nT: 1.0 -2.5e-01 3\n")
    values = read_calib_file(tmp_path / "calib.txt")
    assert list(values) == ["T"]
    np.testing.assert_allclose(values["T"], [1, -0.25, 3])
