"""Compare PyTorch and ONNX Runtime speed, and check that both give the same depth.

python benchmark_onnx.py --drive data/2011_09_26/2011_09_26_drive_0005_sync
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch  # imported before onnxruntime, so its CUDA libraries are already loaded
import onnxruntime
from ultralytics import YOLO

from src.kitti import KittiDrive

WARM_UP = 10
MODELS = {"detect":("yolo26n", (384, 1248)), "depth": ("yolo26n-depth", (768, 768))}


def run(model, frames, size):
    """Milliseconds per frame, including pre- and postprocessing, and all results."""
    results, times = [], []
    for frame in frames:
        start = time.perf_counter()
        result = model(frame, imgsz=size, device=0, verbose=False)[0]
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        results.append(result)
    return np.array(times[WARM_UP:]), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True, help="folder ending in _sync")
    parser.add_argument("--frames", type=int, default=100, help="timed frames")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This comparison needs the GPU")

    # Record the providers each session really uses: ONNX Runtime can fall back to the CPU.
    used = []
    original = onnxruntime.InferenceSession.__init__

    def recording(session, *a, **k):
        original(session, *a, **k)
        used.append(session.get_providers())
    onnxruntime.InferenceSession.__init__ = recording

    drive = KittiDrive(args.drive)
    frames = [drive.image(i) for i in range(min(len(drive), args.frames + WARM_UP))]
    for task, (stem, size) in MODELS.items():
        if not Path(f"{stem}.onnx").exists():
            YOLO(f"{stem}.pt").export(format="onnx", imgsz=size, device=0)
        used.clear()
        torch_ms, torch_out = run(YOLO(f"{stem}.pt"), frames, size)
        onnx_ms, onnx_out = run(YOLO(f"{stem}.onnx", task=task), frames, size)
        if not used or used[-1][0] != "CUDAExecutionProvider":
            raise SystemExit(f"ONNX Runtime did not use the GPU: {used}")
        print(f"{task}: PyTorch {np.median(torch_ms):.1f} ms, ONNX {np.median(onnx_ms):.1f} ms "
              f"(median of {len(torch_ms)} frames), providers {used[-1]}")
        if task == "depth":
            gap = [float(((a.depth.data - b.depth.data).abs() / a.depth.data).median())
                   for a, b in zip(torch_out[::10], onnx_out[::10])]
            print(f"  depth difference between the two: {max(gap):.3%} (worst frame median)")
        else:
            same = np.mean([len(a.boxes) == len(b.boxes) for a, b in zip(torch_out, onnx_out)])
            print(f"  frames with the same number of boxes: {same:.0%}")


if __name__ == "__main__":
    main()
