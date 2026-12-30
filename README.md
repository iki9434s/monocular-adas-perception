# Monocular ADAS Perception

[![tests](https://github.com/smitsidapara/monocular-adas-perception/actions/workflows/tests.yml/badge.svg)](https://github.com/smitsidapara/monocular-adas-perception/actions/workflows/tests.yml)

How accurately can a single camera judge the distance to road users? This project detects and tracks them, estimates distance and time-to-collision (TTC) from the camera alone, and checks both against LiDAR on real KITTI drives.

![Demo: camera view with distance and TTC, and a bird's-eye view comparing camera and LiDAR](docs/demo.gif)

[Full 45 s demo video](docs/demo.mp4). Labels show the camera's distance and TTC. In the view from above, filled dots are the camera and rings are LiDAR.

## Results

- **Raw camera distance is off by 13.8%** (median) on three test drives, and it mostly reads too far.
- **A scale fitted on one drive did not transfer.** It made the error slightly worse: 15.8%. The best scale varies between drives, from 0.77 to 0.92.
- **TTC does not depend on that scale**, because it cancels out in distance / speed. Median TTC error against LiDAR is 0.49 s.

### Distance error by range

Scale fitted on drive 0011 (0.768), tested on drives 0005, 0009 and 0015. This split was fixed before looking at any results. Values are the median absolute error, with the median relative error in brackets.

| LiDAR distance | Samples | Tracks | Error, raw | Error, calibrated | Bias, raw | Bias, calibrated |
|---|---|---|---|---|---|---|
| 0-20 m | 2190 | 162 | 1.35 m (12.6%) | 1.67 m (15.8%) | +10.8% | -14.9% |
| 20-40 m | 1955 | 162 | 4.07 m (15.0%) | 4.23 m (15.4%) | +11.8% | -14.1% |
| 40+ m | 491 | 79 | 7.68 m (15.3%) | 8.56 m (16.9%) | +9.7% | -15.8% |
| All | 4636 | 235 | 2.55 m (13.8%) | 2.82 m (15.8%) | +11.2% | -14.6% |

Samples from one track are not independent, so the number of tracks is the better guide to how much evidence there is.

![Camera against LiDAR distance for each drive](docs/camera_vs_lidar.png)

### Does fitting on more drives help?

This check was added after seeing that drive 0011 differs from the others. Each drive is tested with a scale fitted on the other three.

| Test drive | Its own best scale | Scale from the other drives | Relative error, raw | Relative error, calibrated |
|---|---|---|---|---|
| 0011 | 0.768 | 0.900 | 30.6% | 18.0% |
| 0005 | 0.920 | 0.878 | 13.5% | 11.2% |
| 0009 | 0.901 | 0.857 | 12.8% | 8.6% |
| 0015 | 0.872 | 0.887 | 17.7% | 10.7% |

It helps on all four drives. One scene is not enough to calibrate a monocular depth model, but several are clearly better than none. Four drives from one day and one camera are still a small sample.

### Time-to-collision

The same Kalman filter runs on the camera and on the LiDAR distances of each track. Here TTC is the time until the object is level with the camera, so parked cars at the roadside count too.

| Check against LiDAR, raw camera distance | Result |
|---|---|
| Samples with LiDAR TTC up to 10 s | 3127 from 178 tracks |
| Camera also gives a TTC | 81.4% |
| Median absolute TTC error | 0.49 s |
| Median relative TTC error | 24.8% |
| Camera TTC up to 10 s, but LiDAR sees no closing | 8.0% of 2712 |

A missed TTC in almost one of five cases and 8% false ones are far from what a braking function would need.

### Speed

RTX 3050 laptop GPU (4 GB), median of 100 frames after warm-up, including pre- and postprocessing. The ranges cover two runs.

| Model | PyTorch | ONNX Runtime (CUDA) |
|---|---|---|
| Detection, YOLO26n, 1248 x 384 | 18.2-19.1 ms | 12.9-13.2 ms |
| Depth, YOLO26n-depth, 768 x 768 | 22.0-24.2 ms | 18.2-19.5 ms |

Both versions gave the same number of boxes in every frame, and depth differed by at most 0.012% (frame median).

## How it works

1. **Detect and track:** YOLO26n with ByteTrack. If one vehicle is boxed as two classes, only the more confident box is kept.
2. **Camera distance:** YOLO26n-depth gives metres along the camera's forward axis. The median over the middle of the box avoids background at the edges.
3. **LiDAR distance:** the scan is projected into the image with KITTI's calibration. The same region and the same median are used, with at least 5 points.
4. **Calibration:** one factor, the median of LiDAR / camera.
5. **TTC:** a constant-velocity Kalman filter per track, with real time steps. TTC is given only if the object is clearly closing in: faster than 1 m/s, and by more than two standard deviations.

![LiDAR points projected into the camera image](docs/lidar_overlay.png)

## Limitations

- **The depth model may have seen KITTI.** Its documentation does not name the datasets in its training mix, so the errors could be higher on truly new data.
- **The LiDAR reference is not perfect.** If a road sign stands in front of a car, LiDAR measures the sign. These cases are included in the errors.
- **Wrong detections are included too.** In drive 0011, a billboard was detected as a bus: LiDAR measured the board at 18 m, and the camera read about 55 m from the picture on it. Removing it changes the fitted scale only from 0.768 to 0.773.
- **Distant objects are under-represented.** Small, far boxes often have fewer than 5 LiDAR points and are skipped.
- **The path check in the demo assumes a straight road.**

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python check_setup.py
```

From [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php), download drives 0005, 0009, 0011 and 0015 of 2011_09_26 as "synced+rectified data", and the "calibration" of that date. Extract everything into `data/`:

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
$kitti = "data/2011_09_26/2011_09_26_drive"

# Quick look: detection and raw distance on one drive
.\.venv\Scripts\python detect_distance.py --drive ${kitti}_0005_sync

# Check the calibration by eye
.\.venv\Scripts\python overlay_lidar.py --drive ${kitti}_0005_sync --frames 5 145

# Results
foreach ($d in "0005", "0009", "0011", "0015") { .\.venv\Scripts\python track_objects.py --drive "${kitti}_${d}_sync" }
.\.venv\Scripts\python evaluate.py --fit outputs/tracks_0011.csv --test outputs/tracks_0005.csv outputs/tracks_0009.csv outputs/tracks_0015.csv

# Demo and speed
.\.venv\Scripts\python make_demo.py --drive ${kitti}_0009_sync --tracks outputs/tracks_0009.csv
.\.venv\Scripts\python benchmark_onnx.py --drive ${kitti}_0005_sync

# Tests, which don't need KITTI or a GPU
.\.venv\Scripts\python -m pytest
```

## Related projects

- [lidar-object-detection](https://github.com/smitsidapara/lidar-object-detection): finds objects in LiDAR scans with C++17 and ROS 2
- [aeb-test-bench](https://github.com/smitsidapara/aeb-test-bench): tests emergency braking with the measured camera errors
- [drive-video-search](https://github.com/smitsidapara/drive-video-search): finds moments in driving video by text, distance and time-to-collision

## Credits

Data, including the images shown here: [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) (Geiger et al., 2013), CC BY-NC-SA 3.0. Models: [Ultralytics YOLO26](https://docs.ultralytics.com/) (AGPL-3.0).

## License

The code is under [AGPL-3.0](LICENSE). KITTI data and the images made from it stay under the KITTI license above.
