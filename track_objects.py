"""Track road users and save camera and LiDAR distance for each one, per frame.

python track_objects.py --drive data/2011_09_26/2011_09_26_drive_0005_sync
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO

from src.calibration import CameraProjection
from src.distance import box_distance, drop_duplicates, lidar_box_distance
from src.kitti import KittiDrive

# COCO class ids: person, bicycle, car, motorcycle, bus, truck
ROAD_USERS = [0, 1, 2, 3, 5, 7]
# KITTI images are 1242 px wide. The default of 640 would shrink distant cars to a few pixels.
DETECT_SIZE = 1248


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True, help="folder ending in _sync")
    parser.add_argument("--out", help="default: outputs/tracks_<drive>.csv")
    args = parser.parse_args()

    drive = KittiDrive(args.drive)
    projection = CameraProjection.from_kitti(drive.dir.parent)
    times = drive.times()
    device = 0 if torch.cuda.is_available() else "cpu"
    detector = YOLO("yolo26n.pt")
    depth_model = YOLO("yolo26n-depth.pt")

    rows = []
    for i in range(len(drive)):
        frame = drive.image(i)
        boxes = detector.track(frame, persist=True, tracker="bytetrack.yaml", classes=ROAD_USERS,
                               imgsz=DETECT_SIZE, device=device, verbose=False)[0].boxes
        if boxes.id is None:
            continue
        depth = depth_model(frame, device=device, verbose=False)[0].depth.data
        depth = depth.squeeze().float().cpu().numpy()
        scan = drive.lidar(i)
        if scan is not None:
            uv, z = projection.project(scan, frame.shape)

        xyxy, scores = boxes.xyxy.tolist(), boxes.conf.tolist()
        for k in drop_duplicates(xyxy, scores):
            box = xyxy[k]
            lidar_m, points, spread = (None, 0, None) if scan is None else lidar_box_distance(uv, z, box)
            rows.append({
                "frame": i, "time": times[i], "id": int(boxes.id[k]),
                "class": detector.names[int(boxes.cls[k])], "score": scores[k],
                "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                "camera_m": box_distance(depth, box), "lidar_m": lidar_m,
                "lidar_points": points, "lidar_spread": spread,
            })

    table = pd.DataFrame(rows)
    out = Path(args.out or f"outputs/tracks_{drive.dir.name.split('_drive_')[-1].split('_')[0]}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"{out}: {len(drive)} frames, {table['id'].nunique()} tracks, {len(table)} boxes, "
          f"{table['lidar_m'].notna().sum()} with a LiDAR distance")


if __name__ == "__main__":
    main()
