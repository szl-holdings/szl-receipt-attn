# SPDX-License-Identifier: Apache-2.0
"""Smoke hook for hf-kernel-publish (szl-receipt-attn).

`smoke(kernel)` receives the module that the `kernels` loader imported, from a local
build (check-local) or from the Hub (verify). Raise, or return False, to fail the run.
CPU-only, deterministic and fast: the torch-reference path against torch SDPA, plus one
receipt on a chain that must verify. The result's repr is written to the receipt.
"""
from __future__ import annotations


def _masked_dispatch_check(kernel, torch):
    # A successful unmasked backend would return 4.0 for either input.
    # A CPU fallback may return the right numbers despite invalid dispatch,
    # so check the recorded path as well as the tensor and receipt identity.
    q = torch.zeros(1, 1, 2, 16)
    v = torch.empty_like(q)
    v[..., 0, :] = 1
    v[..., 1, :] = 7
    keep = torch.tensor([[True, False], [True, False]])
    bias = torch.tensor([[0.0, float("-inf")], [0.0, float("-inf")]])
    for mask in (keep, bias):
        identities = []
        for selected, value in ((mask, 1.0), (mask.flip(-1), 7.0)):
            chain = kernel.ReceiptChain()
            got = kernel.receipt_attn(q, q, v, prefer="triton", attn_mask=selected, chain=chain)
            torch.testing.assert_close(got, torch.full_like(q, value), rtol=0, atol=1e-6)
            if chain.verify() != (True, 1, -1):
                raise AssertionError("masked call must append exactly one valid receipt")
            row = chain._rows[0]
            if row["path"] != "torch_reference":
                raise AssertionError("masked call did not select the reference backend directly")
            identities.append(row["mask"])
        if identities[0] == identities[1]:
            raise AssertionError("different mask positions received the same identity")


def _layout_and_gradient_check(kernel, torch, F):
    # Equal batch*head products can hide different broadcast axes.
    gen = torch.Generator().manual_seed(318)
    q = torch.randn(2, 1, 3, 16, generator=gen)
    k = torch.randn(1, 2, 5, 16, generator=gen)
    v = torch.randn(1, 2, 5, 16, generator=gen)
    chain = kernel.ReceiptChain()
    y = kernel.receipt_attn(q, k, v, prefer="triton", chain=chain)
    torch.testing.assert_close(y, F.scaled_dot_product_attention(q, k, v))
    # Exercise training separately using a compatible layout and nonuniform weights.
    with torch.enable_grad():
        q = q[:1]
        k = k[:, :1]
        v = v[:, :1].requires_grad_()
        got = kernel.receipt_attn(q, k, v, prefer="triton", chain=chain)
        expected = F.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(torch.autograd.grad(got.sum(), v)[0],
                                   torch.autograd.grad(expected.sum(), v)[0])
    if chain.verify() != (True, 2, -1):
        raise AssertionError("layout and gradient probes must emit two valid receipts")
    if [row["path"] for row in chain._rows] != ["torch_reference"] * 2:
        raise AssertionError("broadcast and gradient calls must select the reference directly")


def smoke(kernel):
    import torch
    import torch.nn.functional as F

    check = kernel.selfcheck()
    if check.get("ok") is not True:
        raise AssertionError(f"selfcheck() did not pass: {check}")

    _masked_dispatch_check(kernel, torch)
    _layout_and_gradient_check(kernel, torch, F)
    gen = torch.Generator().manual_seed(20261013)
    q, k, v = (torch.randn(1, 2, 16, 32, generator=gen) for _ in range(3))
    chain = kernel.ReceiptChain()
    y = kernel.receipt_attn(q, k, v, causal=True, chain=chain)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
    err = float((y - ref).abs().max().item())
    if not (err <= 1e-5):
        raise AssertionError(f"receipt_attn differs from SDPA on CPU: max abs {err}")
    ok, depth, brk = chain.verify()
    if not (ok and depth == 1):
        raise AssertionError(f"receipt chain did not verify: ok={ok} depth={depth} break={brk}")
    return {"selfcheck_ok": True, "max_abs_vs_sdpa": err, "chain_depth": depth, "path": "torch_reference",
            "layout_and_gradient_reference": True, "masked_reference_dispatch": True, "topology_bound": True}
