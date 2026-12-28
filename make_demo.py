"""Demo video: camera view with distance and TTC, and a bird's-eye view with LiDAR.

Run track_objects.py first. No GPU needed here.
python make_demo.py --drive data/2011_09_26/2011_09_26_drive_0009_sync --tracks outputs/tracks_0009.csv
"""
import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image

from src.birdseye import BirdsEye, put_text
from src.calibration import CameraProjection
from src.kitti import KittiDrive
from src.ttc import filter_track

NORMAL, WARNING = (237, 140, 51), (60, 60, 240)  # BGR blue and red
SHOW_TTC, WARN_TTC = 10.0, 3.0  # seconds
KITTI_FPS = 10
GIF_FRAMES = 80


def add_filter(table, scale):
    """Filtered camera distance and TTC for every track."""
    parts = []
    for _, track in table.groupby("id"):
        track = track.sort_values("time")
        distance, _, ttc = filter_track(track["time"].to_numpy(), track["camera_m"].to_numpy() * scale)
        parts.append(track.assign(distance=distance, ttc=ttc))
    return pd.concat(parts).dropna(subset=["distance"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True, help="folder ending in _sync")
    parser.add_argument("--tracks", required=True, help="CSV from track_objects.py")
    parser.add_argument("--scale", type=float, default=1.0, help="depth scale from evaluate.py")
    parser.add_argument("--out", default="outputs/demo.mp4")
    parser.add_argument("--gif", help="also save a short, small GIF here")
    parser.add_argument("--gif-start", type=int, default=0, help="first GIF frame")
    args = parser.parse_args()

    drive = KittiDrive(args.drive)
    projection = CameraProjection.from_kitti(drive.dir.parent)
    frames = dict(list(add_filter(pd.read_csv(args.tracks), args.scale).groupby("frame")))
    height, width = drive.image(0).shape[:2]
    birdseye = BirdsEye(width, 345)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # H.264, because browsers can't play the MPEG-4 files that OpenCV writes.
    writer = imageio_ffmpeg.write_frames(args.out, (width, height + 345), fps=KITTI_FPS, pix_fmt_in="bgr24",
                                         codec="libx264", output_params=["-crf", "28"], macro_block_size=2)
    writer.send(None)
    gif = []

    for i in range(len(drive)):
        view, objects = drive.image(i), []
        rows = frames.get(i)
        for row in [] if rows is None else rows.sort_values("distance", ascending=False).itertuples():
            centre = (row.x1 + row.x2) / 2
            lateral = projection.lateral(centre, row.distance)
            warn = row.ttc < WARN_TTC and birdseye.in_path(lateral)  # NaN compares as False
            colour = WARNING if warn else NORMAL
            lidar = None if np.isnan(row.lidar_m) else row.lidar_m
            objects.append((row.distance, lateral, lidar, projection.lateral(centre, lidar or 0), colour))

            x1, y1, x2, y2 = (int(v) for v in (row.x1, row.y1, row.x2, row.y2))
            cv2.rectangle(view, (x1, y1), (x2, y2), colour, 2)
            label = f"{row.distance:.0f} m"
            if row.ttc <= SHOW_TTC:
                label += f", {row.ttc:.1f} s"
            put_text(view, label, (x1, max(y1 - 6, 14)), (255, 255, 255))
        below = birdseye.draw(objects)
        put_text(below, "Labels: camera distance, TTC.  Below, seen from above: filled = camera, ring = LiDAR.  "
                        f"Red: in path, TTC under {WARN_TTC:.0f} s", (10, 20), (255, 255, 255))
        canvas = np.vstack([view, below])
        writer.send(canvas.tobytes())
        if args.gif and args.gif_start <= i < args.gif_start + GIF_FRAMES and i % 2 == 0:
            small = cv2.resize(canvas, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
            gif.append(Image.fromarray(small[:, :, ::-1]).quantize(64))
    writer.close()
    if gif:
        Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        gif[0].save(args.gif, save_all=True, append_images=gif[1:], duration=200, loop=0)
    print(f"Saved {args.out}: {len(drive) / KITTI_FPS:.0f} s")


if __name__ == "__main__":
    main()
