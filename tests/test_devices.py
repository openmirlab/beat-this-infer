"""Tests for beat_this_infer.devices.resolve_device.

Covers the "auto"/None cuda-else-cpu resolution, explicit cpu/cuda/cuda:N
handling, and the permanent mps rejection (org canon art. 4b): device="mps"
must raise ValueError unconditionally, never depending on
torch.backends.mps.is_available(), and "auto" must never resolve to mps
even when mps looks available and cuda does not.

Reads: beat_this_infer.devices.
"""

from __future__ import annotations

import pytest
import torch

from beat_this_infer.devices import resolve_device


def test_resolve_device_none_defaults_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device(None) == torch.device("cpu")


def test_resolve_device_auto_defaults_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_cuda_raises_when_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        resolve_device("cuda")


def test_resolve_device_cuda_index_requires_digits(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="index"):
        resolve_device("cuda:bad")


def test_resolve_device_rejects_unknown_string():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_resolve_device_rejects_mps_outright(monkeypatch):
    """device="mps" must raise ValueError even when MPS is actually
    available -- the check happens before any torch.backends.mps access.
    """
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="mps"):
        resolve_device("mps")


def test_resolve_device_rejects_mps_when_unavailable_too(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="mps"):
        resolve_device("mps")


def test_resolve_device_auto_never_resolves_to_mps_even_if_available(monkeypatch):
    """"auto" must never select mps, even when torch.backends.mps.is_available()
    would return True. The auto-detect path only ever considers CUDA-or-CPU.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_device("auto") == torch.device("cpu")


def test_resolve_device_none_never_resolves_to_mps_even_if_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_device(None) == torch.device("cpu")
