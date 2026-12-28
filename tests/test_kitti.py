import cv2
import numpy as np
import pytest

from src.kitti import KittiDrive


def test_lidar_is_matched_by_name(tmp_path):
    (tmp_path / "image_02/data").mkdir(parents=True)
    (tmp_path / "velodyne_points/data").mkdir(parents=True)
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"image_02/data/{i:010d}.png"), np.zeros((4, 4, 3), np.uint8))
    scan = np.arange(8, dtype=np.float32).reshape(2, 4)
    scan.tofile(tmp_path / "velodyne_points/data/0000000001.bin")  # frame 0 missing

    drive = KittiDrive(tmp_path)
    assert len(drive) == 2
    assert drive.lidar(0) is None
    np.testing.assert_array_equal(drive.lidar(1), scan)


def test_wrong_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="_sync"):
        KittiDrive(tmp_path)
