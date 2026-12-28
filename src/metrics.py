"""Depth scale calibration and distance error by range."""
import numpy as np
import pandas as pd

RANGES = {"0-20 m": (0, 20), "20-40 m": (20, 40), "40+ m": (40, np.inf)}


def fit_scale(camera, lidar):
    """One factor s so that s * camera matches LiDAR.

    The median of the ratios is used instead of least squares, so a few boxes
    where LiDAR hit the background cannot pull the scale away.
    """
    return float(np.median(np.asarray(lidar) / np.asarray(camera)))


def errors(camera, lidar):
    """Median absolute (m), median relative, and signed median relative error."""
    camera, lidar = np.asarray(camera), np.asarray(lidar)
    difference = camera - lidar
    return {
        "abs_m": float(np.median(np.abs(difference))),
        "rel": float(np.median(np.abs(difference) / lidar)),
        "bias": float(np.median(difference / lidar)),
    }


def error_by_range(table, scale=1.0):
    """Errors per LiDAR distance range. `table` needs drive, id, camera_m, lidar_m.

    Consecutive frames of one car are not independent, so the number of
    different tracks is reported next to the number of samples.
    """
    rows = []
    for name, (low, high) in {**RANGES, "All": (0, np.inf)}.items():
        part = table[(table["lidar_m"] >= low) & (table["lidar_m"] < high)]
        row = {"range": name, "samples": len(part), "tracks": len(part[["drive", "id"]].drop_duplicates())}
        if len(part):
            row.update(errors(part["camera_m"] * scale, part["lidar_m"]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("range")
