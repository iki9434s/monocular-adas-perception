"""Read one KITTI Raw "synced+rectified" drive from disk."""
from pathlib import Path

import cv2
import numpy as np


class KittiDrive:
    """Frame i of the camera matches the LiDAR scan with the same file name."""

    def __init__(self, drive_dir):
        self.dir = Path(drive_dir)
        self.image_paths = sorted((self.dir / "image_02" / "data").glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(
                f"No images in {self.dir / 'image_02' / 'data'}. "
                "--drive must point to the folder that ends in '_sync'."
            )

    def __len__(self):
        return len(self.image_paths)

    def image(self, i):
        """Left colour camera image, (H, W, 3), BGR."""
        img = cv2.imread(str(self.image_paths[i]))
        if img is None:
            raise OSError(f"Could not read {self.image_paths[i]}")
        return img

    def frame_number(self, i):
        """Number in the file name, which can differ from the position i."""
        return int(self.image_paths[i].stem)

    def times(self):
        """Capture time of every frame, in seconds since the first one."""
        lines = (self.dir / "image_02" / "timestamps.txt").read_text().split("\n")
        stamps = np.array([line.strip() for line in lines if line.strip()], dtype="datetime64[ns]")
        seconds = (stamps - stamps[0]) / np.timedelta64(1, "s")
        return np.array([seconds[self.frame_number(i)] for i in range(len(self))])

    def lidar(self, i):
        """LiDAR scan, (N, 4): x forward, y left, z up (metres), reflectance.

        Matched by file name, not position: a few KITTI scans are missing.
        Returns None if this frame has no scan.
        """
        name = self.image_paths[i].stem + ".bin"
        path = self.dir / "velodyne_points" / "data" / name
        if not path.exists():
            return None
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)
