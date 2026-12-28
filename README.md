# Monocular ADAS Perception

Estimates how far away road users are from a single camera, and checks the result against LiDAR.

**Status:** in progress. Detection and raw camera distance work. The distances have not been checked against LiDAR yet.

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python check_setup.py
```

## Data

From [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) (free account needed), download a City drive as "synced+rectified data" and its "calibration". Extract both into `data/`:

```
data/2011_09_26/
  calib_cam_to_cam.txt
  calib_velo_to_cam.txt
  2011_09_26_drive_0005_sync/
    image_02/data/*.png
    velodyne_points/data/*.bin
```

## Run

```powershell
.\.venv\Scripts\python detect_distance.py --drive data/2011_09_26/2011_09_26_drive_0005_sync
.\.venv\Scripts\python -m pytest
```

## Plan

- [x] Detection and camera distance
- [ ] LiDAR points projected onto the image
- [ ] Tracking, and camera vs LiDAR distance per object
- [ ] Calibration and error by distance range
- [ ] Kalman filter and time-to-collision
- [ ] Bird's-eye view, ONNX comparison, demo video

## Credits

Data: KITTI Vision Benchmark Suite (Geiger et al., 2013). Models: Ultralytics YOLO26 (AGPL-3.0).
