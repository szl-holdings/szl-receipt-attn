# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""The tiled backend must preserve SDPA's batch, head, length and width semantics."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))
from szl_receipt_attn import ReceiptChain, receipt_attn  # noqa: E402


def _inputs(q, k, v):
    gen = torch.Generator().manual_seed(712)
    return [torch.randn(*shape, generator=gen) for shape in (q, k, v)]


def _record_launch(monkeypatch):
    calls = []
    module = ModuleType("szl_receipt_attn._triton")

    def tiled(q, k, v, **kwargs):
        calls.append(tuple(q.shape))
        return torch.zeros_like(q)

    module.triton_attn = tiled
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


@pytest.mark.parametrize(
    "q,k,v",
    [
        ((2, 1, 3, 16), (1, 2, 5, 16), (1, 2, 5, 16)),
        ((1, 3, 3, 16), (3, 1, 5, 16), (1, 3, 5, 16)),
        ((1, 3, 3, 16), (1, 3, 5, 16), (3, 1, 5, 16)),
        ((1, 1, 3, 16), (1, 1, 5, 16), (1, 1, 5, 8)),
        ((1, 1, 3, 16), (1, 1, 0, 16), (1, 1, 0, 16)),
        ((1, 1, 0, 16), (1, 1, 5, 16), (1, 1, 5, 16)),
        ((2, 3, 16), (2, 5, 16), (2, 5, 16)),
    ],
)
def test_non_tiled_layout_uses_reference(monkeypatch, q, k, v):
    calls = _record_launch(monkeypatch)
    args = _inputs(q, k, v)
    expected = F.scaled_dot_product_attention(*args, scale=0.25)
    chain = ReceiptChain()
    got = receipt_attn(*args, prefer="triton", scale=0.25, chain=chain)
    assert not calls
    torch.testing.assert_close(got, expected)
    assert torch.isfinite(got).all()
    assert chain._rows[0]["path"] == "torch_reference"
    assert chain.verify() == (True, 1, -1)


@pytest.mark.parametrize(
    "q,k,v",
    [
        ((2, 3, 3, 16), (3, 2, 5, 16), (3, 2, 5, 16)),
        ((1, 1, 3, 16), (1, 1, 6, 16), (1, 1, 3, 32)),
        ((1, 1, 3, 16), (1, 2, 5, 8), (1, 1, 5, 16)),
    ],
)
def test_invalid_layout_refuses_without_receipt(monkeypatch, q, k, v):
    calls = _record_launch(monkeypatch)
    args = _inputs(q, k, v)
    chain = ReceiptChain()
    with pytest.raises(RuntimeError):
        F.scaled_dot_product_attention(*args)
    with pytest.raises(RuntimeError):
        receipt_attn(*args, prefer="triton", chain=chain)
    assert not calls and len(chain) == 0


def test_dtype_mismatch_is_not_tiled(monkeypatch):
    calls = _record_launch(monkeypatch)
    args = _inputs((1, 1, 3, 16), (1, 1, 5, 16), (1, 1, 5, 16))
    args[1] = args[1].double()
    with pytest.raises(RuntimeError):
        receipt_attn(*args, prefer="triton")
    assert not calls


def test_valid_cross_attention_is_still_eligible(monkeypatch):
    calls = _record_launch(monkeypatch)
    args = _inputs((2, 1, 3, 16), (2, 1, 5, 16), (2, 1, 5, 16))
    chain = ReceiptChain()
    receipt_attn(*args, prefer="triton", chain=chain)
    assert calls == [(2, 1, 3, 16)]
    assert chain._rows[0]["path"] == "triton"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for automatic selection")
def test_auto_cuda_broadcast_preserves_all_heads():
    args = [x.cuda() for x in _inputs((2, 1, 3, 16), (1, 2, 5, 16), (1, 2, 5, 16))]
    chain = ReceiptChain()
    y = receipt_attn(*args, prefer="auto", chain=chain)
    assert chain._rows[0]["path"] == "torch_reference"
    torch.testing.assert_close(y, F.scaled_dot_product_attention(*args))


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="optional CPU interpreter")
def test_interpreter_uses_real_tile_only_for_supported_layout():
    pytest.importorskip("triton")
    args = _inputs((2, 1, 3, 16), (1, 2, 5, 16), (1, 2, 5, 16))
    chain = ReceiptChain()
    y = receipt_attn(*args, prefer="triton", chain=chain)
    torch.testing.assert_close(y, F.scaled_dot_product_attention(*args))
    assert chain._rows[-1]["path"] == "torch_reference"
    args = _inputs((2, 1, 3, 16), (2, 1, 5, 16), (2, 1, 5, 16))
    y = receipt_attn(*args, prefer="triton", chain=chain)
    torch.testing.assert_close(y, F.scaled_dot_product_attention(*args), atol=1e-5, rtol=1e-5)
    assert chain._rows[-1]["path"] == "triton"


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="optional CPU interpreter")
def test_private_tile_rejects_semantically_different_flattened_axes():
    pytest.importorskip("triton")
    from szl_receipt_attn._triton import triton_attn

    args = _inputs((2, 1, 3, 16), (1, 2, 5, 16), (1, 2, 5, 16))
    with pytest.raises(ValueError, match="layout"):
        triton_attn(*args, causal=False)
