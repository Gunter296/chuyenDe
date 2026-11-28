"""Kiểm tra môi trường: device, GPU, RAM (Spec §12.3)."""

from __future__ import annotations

import logging
import os
import platform
from typing import Any

import psutil
import torch

logger = logging.getLogger(__name__)

_GB = 1024**3  # byte -> GB


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Chọn device tính toán.

    Args:
        prefer_gpu: Ưu tiên CUDA nếu có.

    Returns:
        `cuda` nếu có và được yêu cầu; ngược lại `cpu` (log WARNING nếu phải fallback).
    """
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu:
        logger.warning("Không nhận CUDA (driver cũ hoặc không có GPU): chạy trên CPU, sẽ chậm.")
    return torch.device("cpu")


def env_report() -> dict[str, Any]:
    """Tạo báo cáo môi trường.

    Returns:
        dict gồm `python, torch, cuda_available, cuda_version, gpu_name`, RAM (GB) và `cpu_count`.
    """
    cuda = torch.cuda.is_available()
    mem = psutil.virtual_memory()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "ram_total_gb": round(mem.total / _GB, 2),
        "ram_free_gb": round(mem.available / _GB, 2),
        "cpu_count": os.cpu_count(),
    }
