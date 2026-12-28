"""Run this first: is PyTorch installed, and can it use the GPU?"""
import torch

print("PyTorch:", torch.__version__)
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}, {gpu.total_memory / 1024**3:.1f} GB  -> ready")
else:
    print("No GPU found. Reinstall PyTorch with the CUDA command in the README,")
    print("and update your NVIDIA driver if it still fails.")
