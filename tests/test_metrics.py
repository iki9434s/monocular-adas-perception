import numpy as np
import pandas as pd
import pytest

from src.metrics import error_by_range, errors, fit_scale


def test_scale_is_recovered_despite_outliers():
    camera = np.array([10.0, 20, 30, 40, 50])
    lidar = camera * 1.2
    lidar[0] = 90  # LiDAR hit the background
    assert fit_scale(camera, lidar) == pytest.approx(1.2)


def test_errors_by_hand():
    result = errors([11, 18, 40], [10, 20, 40])  # differences +1, -2, 0
    assert result["abs_m"] == 1
    assert result["rel"] == pytest.approx(0.1)
    assert result["bias"] == 0


def test_ranges_use_lidar_distance_and_count_tracks():
    table = pd.DataFrame({
        "drive": ["a", "a", "b", "b"], "id": [1, 1, 1, 2],
        "camera_m": [19.0, 21.0, 19.0, 50.0], "lidar_m": [10.0, 20.0, 19.9, 40.0],
    })
    result = error_by_range(table)
    assert result["samples"].tolist() == [2, 1, 1, 4]
    assert result["tracks"].tolist() == [2, 1, 1, 3]  # id 1 in drives a and b are different cars
    assert error_by_range(table, scale=0.8).loc["40+ m", "abs_m"] == pytest.approx(0)


def test_empty_range_has_no_error():
    table = pd.DataFrame({"drive": ["a"], "id": [1], "camera_m": [9.0], "lidar_m": [10.0]})
    assert np.isnan(error_by_range(table).loc["40+ m", "abs_m"])
