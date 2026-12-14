"""Mémoire du processus et du cache CUDA en Mo, pour les journaux de gat_train et gat_eval.

Sur le Jetson, CPU et GPU partagent ~7,5 Go : la mémoire résidente du processus comprend la mémoire CUDA.
"""
from __future__ import annotations

import resource
from pathlib import Path

import torch

_STATUS = Path("/proc/self/status")


def rss_mb() -> int:
    """Mémoire résidente du processus (Mo, /proc sous Linux, CUDA comprise sur le Jetson) ; ailleurs, son pic."""
    if _STATUS.exists():
        for line in _STATUS.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)  # octets sous macOS


def reserved_mb(device: torch.device) -> int:
    """Mémoire CUDA gardée par le cache de PyTorch (prise sur la RAM partagée du Jetson ; 0 hors CUDA)."""
    return int(torch.cuda.memory_reserved(device) / 2 ** 20) if device.type == "cuda" else 0
