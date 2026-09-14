"""Shared device-string resolution -- same contract as the other `*-infer` packages.

Original (MIT), copied in shape from `rosvot-infer/src/rosvot_infer/devices.py`.
Upstream's `Spect2Frames.__init__` just does `torch.device(device)` with a
`"cpu"` default and no "auto" concept and no validation, so an explicit but
unavailable device (`device="cuda"` on a CPU-only box) silently produces a
`torch.device` that later fails deep inside the first forward pass. This
module gives `"auto"`/`None` a real cuda-if-available-else-cpu meaning and
makes an explicit, unsatisfiable request raise immediately instead.

Reads: torch.
"""

from __future__ import annotations

import torch


def resolve_device(device):
    """Turn None or the "auto" sentinel into a concrete torch.device.

    None or ``"auto"`` select CUDA if available, else CPU. Explicit choices
    must be available ``cpu``, ``cuda``, or ``cuda:N`` devices; none are
    silently downgraded. ``"mps"`` is rejected outright -- Apple MLX/MPS
    backends are permanently out of scope for this project (org canon art.
    4b) -- regardless of actual MPS availability.
    """
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        device = str(device)
    if device == "cpu":
        return torch.device("cpu")
    if not isinstance(device, str):
        raise ValueError("device must be None, 'auto', 'cpu', 'cuda', or 'cuda:N'")
    if device == "mps" or device.startswith("mps:"):
        raise ValueError(
            "Device 'mps' is not supported by beat-this-infer. Apple "
            "MLX/MPS backends are permanently out of scope for this "
            "project (org canon art. 4b). Supported devices: 'auto', "
            "'cpu', 'cuda', or 'cuda:N'."
        )
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is not available")
        return torch.device("cuda")
    if not device.startswith("cuda:"):
        raise ValueError("device must be None, 'auto', 'cpu', 'cuda', or 'cuda:N'")
    index_text = device[5:]
    if not index_text.isdigit():
        raise ValueError("CUDA device index must be a non-negative integer")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is not available")
    if int(index_text) >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device index {index_text} is not available")
    return torch.device(device)


__all__ = ["resolve_device"]
