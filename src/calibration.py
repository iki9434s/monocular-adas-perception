"""KITTI calibration: project LiDAR points into the left colour camera."""
from pathlib import Path

import numpy as np


def read_calib_file(path):
    """Parse 'KEY: numbers' lines into {key: 1-D array}. Skips text such as dates."""
    values = {}
    for line in Path(path).read_text().splitlines():
        key, _, text = line.partition(":")
        try:
            values[key.strip()] = np.array([float(v) for v in text.split()])
        except ValueError:
            continue
    return values


class CameraProjection:
    """Holds the 3 x 4 matrix that takes LiDAR points to image pixels."""

    def __init__(self, p_rect, r_rect, r_velo, t_velo):
        self.p_rect = np.asarray(p_rect, float).reshape(3, 4)

        r_rect_4x4 = np.eye(4)
        r_rect_4x4[:3, :3] = np.asarray(r_rect, float).reshape(3, 3)

        velo_to_cam = np.eye(4)
        velo_to_cam[:3, :3] = np.asarray(r_velo, float).reshape(3, 3)
        velo_to_cam[:3, 3] = t_velo

        # Read right to left: LiDAR axes -> camera axes -> rectified -> pixels.
        self.matrix = self.p_rect @ r_rect_4x4 @ velo_to_cam

    @classmethod
    def from_kitti(cls, date_dir):
        """date_dir is the folder that holds the calib_*.txt files."""
        cam = read_calib_file(Path(date_dir) / "calib_cam_to_cam.txt")
        velo = read_calib_file(Path(date_dir) / "calib_velo_to_cam.txt")
        return cls(cam["P_rect_02"], cam["R_rect_00"], velo["R"], velo["T"])

    def project(self, points, image_shape):
        """LiDAR points (N, 3 or more) -> pixels (M, 2) and forward distance (M,).

        Keeps only points in front of the camera and inside the image.
        """
        height, width = image_shape[:2]
        homogeneous = np.column_stack([points[:, :3], np.ones(len(points))])
        projected = homogeneous @ self.matrix.T
        # P_rect ends in the row [0, 0, 1, ~0], so the third value is camera z.
        projected = projected[projected[:, 2] > 0]
        z = projected[:, 2]
        uv = projected[:, :2] / z[:, None]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        return uv[inside], z[inside]

    def lateral(self, u, z):
        """Sideways position in metres (right is positive) of pixel column u at depth z."""
        return (u - self.p_rect[0, 2]) * z / self.p_rect[0, 0]
