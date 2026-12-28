"""Turn a depth map or LiDAR points plus a bounding box into one distance."""
import numpy as np


def central_region(box, shrink=0.5):
    """The middle `shrink` fraction of a box, as (x1, y1, x2, y2).

    Box edges usually contain road or background, so they are left out.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w, half_h = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
    return cx - half_w, cy - half_h, cx + half_w, cy + half_h


def box_distance(depth, box, shrink=0.5):
    """Median depth (m) in the central part of a box, or None without valid depth."""
    h, w = depth.shape
    x1, y1, x2, y2 = central_region(box, shrink)
    left, right = max(int(x1), 0), min(int(x2) + 1, w)
    top, bottom = max(int(y1), 0), min(int(y2) + 1, h)
    patch = depth[top:bottom, left:right]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else None


def lidar_box_distance(uv, z, box, shrink=0.5, min_points=5):
    """Same central region as the camera, but from projected LiDAR points.

    Returns (median distance, number of points, spread). Spread is the
    interquartile range: a large value means the points hit several surfaces.
    Distance and spread are None if there are too few points.
    """
    x1, y1, x2, y2 = central_region(box, shrink)
    inside = (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
    hits = z[inside]
    if len(hits) < min_points:
        return None, len(hits), None
    q1, median, q3 = np.percentile(hits, [25, 50, 75])
    return float(median), len(hits), float(q3 - q1)


def drop_duplicates(boxes, scores, max_iou=0.8):
    """Indices to keep when one object was detected as two classes.

    The detector can box a van as both 'car' and 'truck'. Of any two boxes that
    overlap almost completely, only the more confident one is kept.
    """
    boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
    keep = []
    for i in np.argsort(-scores):
        if all(box_iou(boxes[i], boxes[j]) <= max_iou for j in keep):
            keep.append(int(i))
    return sorted(keep)


def box_iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)
