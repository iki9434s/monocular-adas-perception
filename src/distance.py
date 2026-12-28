"""Turn a depth map and a bounding box into one distance."""
import numpy as np


def box_distance(depth, box, shrink=0.5):
    """Median depth (m) in the central part of a box.

    Box edges usually contain road or background, so only the middle
    `shrink` fraction of the width and height is used.
    Returns None if there is no valid depth there.
    """
    h, w = depth.shape
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w, half_h = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
    left, right = max(int(cx - half_w), 0), min(int(cx + half_w) + 1, w)
    top, bottom = max(int(cy - half_h), 0), min(int(cy + half_h) + 1, h)
    patch = depth[top:bottom, left:right]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else None
