"""Detect road users, estimate their distance, save a video.

python detect_distance.py --drive data/2011_09_26/2011_09_26_drive_0005_sync
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.distance import box_distance
from src.kitti import KittiDrive

# COCO class ids: person, bicycle, car, motorcycle, bus, truck
ROAD_USERS = [0, 1, 2, 3, 5, 7]
MAX_DEPTH_M = 80
KITTI_FPS = 10


def colour_depth(depth):
    """Near = bright, far = dark."""
    near = 1 - np.clip(depth / MAX_DEPTH_M, 0, 1)
    return cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True, help="folder ending in _sync")
    parser.add_argument("--out", default="outputs/detect_distance.mp4")
    parser.add_argument("--limit", type=int, help="only the first N frames")
    args = parser.parse_args()

    drive = KittiDrive(args.drive)
    n = min(len(drive), args.limit or len(drive))
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"{n} frames, running on {'GPU' if device == 0 else 'CPU (slow)'}")

    scan = drive.lidar(0)
    print("LiDAR, first frame:", "missing" if scan is None else f"{len(scan)} points")

    detector = YOLO("yolo26n.pt")
    depth_model = YOLO("yolo26n-depth.pt")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = None
    seconds = []

    for i in range(n):
        frame = drive.image(i)

        start = time.perf_counter()
        boxes = detector(frame, classes=ROAD_USERS, device=device, verbose=False)[0].boxes
        depth = depth_model(frame, device=device, verbose=False)[0].depth.data
        depth = depth.squeeze().float().cpu().numpy()
        seconds.append(time.perf_counter() - start)

        view = frame.copy()
        for box, cls in zip(boxes.xyxy.tolist(), boxes.cls.tolist()):
            metres = box_distance(depth, box)
            label = detector.names[int(cls)]
            if metres is not None:
                label += f" {metres:.1f} m"
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(view, label, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)

        canvas = np.vstack([view, colour_depth(depth)])
        if writer is None:
            h, w = canvas.shape[:2]
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), KITTI_FPS, (w, h))
            if not writer.isOpened():
                raise OSError(f"Could not open {args.out} for writing")
        writer.write(canvas)

    writer.release()
    # The first frames include model warm-up, so leave them out of the speed.
    timed = seconds[5:] or seconds
    print(f"Speed: {1 / np.mean(timed):.1f} FPS (both models)")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
