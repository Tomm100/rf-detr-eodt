# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""Print the PyTorch, CUDA and cuDNN that a job really uses, at the start of the benchmark jobs.

``torch.version.cuda`` is the CUDA that PyTorch was built for; the libraries actually loaded can come from the wheels
(``nvidia-*``) or from the system (``LD_LIBRARY_PATH``). After a convolution and a matrix product on the GPU this
script prints the cuDNN version that PyTorch loaded and, on Linux, the files of the CUDA libraries in the process::

    python scripts/eodt/cuda_env.py
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812

LIBRARIES = ("libcudart", "libcudnn.so", "libcudnn_", "libcublas", "libnvrtc", "libnvJitLink")


def main() -> None:
    """Run a convolution and a matrix product on the GPU, then print versions and loaded CUDA libraries."""
    image = torch.randn(1, 3, 64, 64, device="cuda")
    F.conv2d(image, torch.randn(8, 3, 3, 3, device="cuda"))  # loads cuDNN
    image.flatten(1) @ image.flatten(1).T  # loads cuBLAS
    torch.cuda.synchronize()
    try:
        triton = version("triton")
    except PackageNotFoundError:
        triton = "not installed"
    cudnn = torch.backends.cudnn.version()
    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, cuDNN loaded {cudnn}")
    print(f"triton {triton}, GPU {torch.cuda.get_device_name()}")
    maps = Path("/proc/self/maps")
    if maps.exists():  # Linux: the shared libraries mapped into this process
        paths = {line.split()[-1] for line in maps.read_text().splitlines() if any(name in line for name in LIBRARIES)}
        print("CUDA libraries loaded:\n  " + "\n  ".join(sorted(paths)))


if __name__ == "__main__":
    main()
