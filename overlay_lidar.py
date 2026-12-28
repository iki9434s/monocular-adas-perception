"""Draw LiDAR points on camera frames, coloured by distance, to check the calibration.

python overlay_lidar.py --drive data/2011_09_26/2011_09_26_drive_0005_sync --frames 0 75 145
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.calibration import CameraProjection
from src.kitti import KittiDrive

MAX_COLOUR_M = 50


def draw_points(image, uv, z):
    """Near = red, far = blue."""
    near = 1 - np.clip(z / MAX_COLOUR_M, 0, 1)
    colours = cv2.applyColorMap((near * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)
    view = image.copy()
    for i in np.argsort(-z):  # far first, so near points stay visible
        centre = (int(uv[i, 0]), int(uv[i, 1]))
        cv2.circle(view, centre, 1, colours[i, 0].tolist(), -1)
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True, help="folder ending in _sync")
    parser.add_argument("--frames", type=int, nargs="+", default=[0])
    parser.add_argument("--out", default="outputs/lidar_overlay.png")
    args = parser.parse_args()

    drive = KittiDrive(args.drive)
    projection = CameraProjection.from_kitti(drive.dir.parent)

    views = []
    for i in args.frames:
        scan = drive.lidar(i)
        if scan is None:
            print(f"Frame {i}: no LiDAR scan, skipped")
            continue
        image = drive.image(i)
        uv, z = projection.project(scan, image.shape)
        print(f"Frame {i}: {len(z)} of {len(scan)} points land in the image, {z.min():.1f}-{z.max():.1f} m")
        views.append(draw_points(image, uv, z))
    if not views:
        raise SystemExit("None of these frames has a LiDAR scan")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, np.vstack(views))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
