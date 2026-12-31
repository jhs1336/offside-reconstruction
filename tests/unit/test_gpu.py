"""Sharing the GPU: how exact its arithmetic is while bodies are made."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from backend.api import bodies
from backend.api.gpu import exact_products


@pytest.fixture
def rounded():
    """As importing rfdetr leaves PyTorch."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    yield
    torch.set_float32_matmul_precision(before)


def test_bodies_are_made_in_full_precision_on_an_nvidia_card(rounded, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    made_in = bodies._on_gpu(None, SimpleNamespace(lock=nullcontext()), torch.get_float32_matmul_precision)
    assert made_in == "highest"
    assert torch.get_float32_matmul_precision() == "high"  # and the rest is as it was


def test_it_is_put_back_after_a_failure(rounded, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError), exact_products():
        raise RuntimeError
    assert torch.get_float32_matmul_precision() == "high"


def test_other_devices_are_left_alone(rounded, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with exact_products():
        assert torch.get_float32_matmul_precision() == "high"
