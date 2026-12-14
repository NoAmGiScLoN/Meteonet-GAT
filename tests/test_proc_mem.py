"""Mesures de mémoire du processus et du cache CUDA, partagées par l'entraînement et l'évaluation."""
import pytest
import torch

import proc_mem
from proc_mem import reserved_mb, rss_mb


@pytest.mark.unit
def test_rss_is_positive_and_nothing_is_reserved_on_cpu():
    assert rss_mb() > 0 and reserved_mb(torch.device("cpu")) == 0


@pytest.mark.unit
def test_rss_reads_the_current_value_from_proc_on_linux(tmp_path, monkeypatch):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmPeak:\t9999 kB\nVmRSS:\t   2048 kB\n")
    monkeypatch.setattr(proc_mem, "_STATUS", status)
    assert rss_mb() == 2


@pytest.mark.unit
def test_reserved_memory_comes_from_the_cuda_cache(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 3 * 2 ** 20)
    assert reserved_mb(torch.device("cuda")) == 3
