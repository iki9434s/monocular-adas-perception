"""Compare camera distance and TTC with LiDAR, before and after scale calibration.

python evaluate.py --fit outputs/tracks_0011.csv --test outputs/tracks_0005.csv outputs/tracks_0009.csv outputs/tracks_0015.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import error_by_range, errors, fit_scale
from src.ttc import filter_track

# LiDAR is far less noisy than the camera, so its filter trusts each measurement more.
LIDAR_NOISE = {"relative_noise": 0.02, "min_noise": 0.1}
MAX_TTC = 10  # seconds; longer times are not relevant for a warning


def load(path):
    table = pd.read_csv(path)
    table["drive"] = Path(path).stem.split("_")[-1]
    return table


def with_lidar(table):
    return table.dropna(subset=["camera_m", "lidar_m"])


def before_after(table, scale):
    """One markdown table with raw and calibrated error per range."""
    raw, fixed = error_by_range(table), error_by_range(table, scale)
    lines = ["| LiDAR distance | Samples | Tracks | Error, raw | Error, calibrated | Bias, raw | Bias, calibrated |",
             "|---|---|---|---|---|---|---|"]
    for name in raw.index:
        a, b = raw.loc[name], fixed.loc[name]
        lines.append(f"| {name} | {a.samples:.0f} | {a.tracks:.0f} | {a.abs_m:.2f} m ({a.rel:.1%}) | "
                     f"{b.abs_m:.2f} m ({b.rel:.1%}) | {a.bias:+.1%} | {b.bias:+.1%} |")
    return "\n".join(lines)


def leave_one_out(tables):
    """Fit the scale on all drives but one, test on that one."""
    lines = ["| Test drive | Its own best scale | Scale from the other drives | Relative error, raw | Relative error, calibrated |",
             "|---|---|---|---|---|"]
    for drive, test in tables.items():
        rest = pd.concat([t for d, t in tables.items() if d != drive])
        scale = fit_scale(rest["camera_m"], rest["lidar_m"])
        raw = errors(test["camera_m"], test["lidar_m"])["rel"]
        fixed = errors(test["camera_m"] * scale, test["lidar_m"])["rel"]
        own = fit_scale(test["camera_m"], test["lidar_m"])
        lines.append(f"| {drive} | {own:.3f} | {scale:.3f} | {raw:.1%} | {fixed:.1%} |")
    return "\n".join(lines)


def ttc_pairs(table, scale):
    """Run the same filter on camera and LiDAR distances of every track."""
    parts = []
    for _, track in table.groupby(["drive", "id"]):
        track = track.sort_values("time")
        times = track["time"].to_numpy()
        _, cam_speed, cam_ttc = filter_track(times, track["camera_m"].to_numpy() * scale)
        _, ref_speed, ref_ttc = filter_track(times, track["lidar_m"].to_numpy(), **LIDAR_NOISE)
        part = track[["drive", "id", "frame", "lidar_m"]].assign(
            cam_speed=cam_speed, cam_ttc=cam_ttc, ref_speed=ref_speed, ref_ttc=ref_ttc)
        parts.append(part[track["lidar_m"].notna()])
    return pd.concat(parts)


def ttc_summary(pairs):
    due = pairs[pairs["ref_ttc"] <= MAX_TTC]
    both = due.dropna(subset=["cam_ttc"])
    gap = (both["cam_ttc"] - both["ref_ttc"]).abs()
    claimed = pairs[pairs["cam_ttc"] <= MAX_TTC]
    return "\n".join([
        "| TTC check against LiDAR | Result |", "|---|---|",
        f"| Samples with LiDAR TTC up to {MAX_TTC} s | {len(due)} from {due.groupby(['drive', 'id']).ngroups} tracks |",
        f"| Camera also gives a TTC | {len(both) / len(due):.1%} |",
        f"| Median absolute TTC error | {gap.median():.2f} s |",
        f"| Median relative TTC error | {(gap / both['ref_ttc']).median():.1%} |",
        f"| Camera TTC up to {MAX_TTC} s, but LiDAR sees no closing | {claimed['ref_ttc'].isna().mean():.1%} of {len(claimed)} |",
    ])


def plot(tables, path):
    """Camera against LiDAR distance, one panel per drive."""
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, len(tables), figsize=(3.1 * len(tables), 3.7), sharex=True, sharey=True)
    for ax, (drive, table) in zip(axes, tables.items()):
        slope = 1 / fit_scale(table["camera_m"], table["lidar_m"])
        ax.scatter(table["lidar_m"], table["camera_m"], s=6, color="#257de0", alpha=0.25, linewidths=0)
        ax.plot([0, 80], [0, 80], color=muted, lw=1.2, label="Perfect agreement")
        ax.plot([0, 80], [0, 80 * slope], color="#f47230", lw=2, label="This drive's best fit")
        ax.set_title(f"Drive {drive}\ncamera reads {slope - 1:+.0%}", fontsize=10, color=ink, loc="left")
        ax.set(xlim=(0, 80), ylim=(0, 100), xlabel="LiDAR distance (m)")
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
        ax.xaxis.label.set_color(muted)
    axes[0].set_ylabel("Camera distance, raw (m)", color=muted)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True, help="CSV from track_objects.py")
    parser.add_argument("--test", required=True, nargs="+", help="CSVs of other drives")
    parser.add_argument("--out", default="outputs/results.md")
    parser.add_argument("--plot", default="docs/camera_vs_lidar.png")
    args = parser.parse_args()

    fit, tests = load(args.fit), [load(p) for p in args.test]
    if fit["drive"].iloc[0] in [t["drive"].iloc[0] for t in tests]:
        raise SystemExit("The fit drive must not be a test drive")
    test = pd.concat(tests)
    scale = fit_scale(with_lidar(fit)["camera_m"], with_lidar(fit)["lidar_m"])
    tables = {t["drive"].iloc[0]: with_lidar(t) for t in [fit, *tests]}

    report = "\n\n".join([
        f"Scale fitted on drive {fit['drive'].iloc[0]}: {scale:.3f}. Tested on {', '.join(list(tables)[1:])}.",
        "Error is the median absolute error, with the median relative error in brackets.",
        before_after(with_lidar(test), scale),
        "Leave one drive out:", leave_one_out(tables),
        "TTC, raw camera distance:", ttc_summary(ttc_pairs(test, 1.0)),
        "TTC, calibrated camera distance:", ttc_summary(ttc_pairs(test, scale)),
    ])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n", encoding="utf-8")
    print(report)
    plot(tables, args.plot)


if __name__ == "__main__":
    main()
