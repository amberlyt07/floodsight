"""Resolve the "auto" device setting to whatever this machine actually has."""
from __future__ import annotations

import torch


def resolve_device(device_cfg: str) -> str:
    if device_cfg != "auto":
        return device_cfg
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"
