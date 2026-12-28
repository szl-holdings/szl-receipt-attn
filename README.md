# szl-receipt-attn
<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

Canonical GitHub source for `SZLHOLDINGS/szl-receipt-attn`.

Original Triton tiled fused attention (FlashAttention silhouette, not a copy).
Each call can emit a SHA3-256 receipt onto an optional chain.
`ReceiptChain.emit` snapshots nested payload values when recording a receipt;
later changes to the caller's dictionaries or lists do not rewrite earlier receipts.

Doctrine v11 LOCKED. Λ = Conjecture 1 (advisory; uniqueness OPEN).  
Original SZL construction in the fused-attention category. Inspired by Dao et al. FA1/FA2/FA3. **NOT** a rehost of Dao-AILab flash-attention, kernels-community/flash-attn2/3/4, hopper/, cute/, or any `.cu`.

GitHub bytes are the artifact. The Hub is the publish target, written only by this
repository's [`hf-kernel-publish`](.github/workflows/hf-kernel-publish.yml) workflow.

## Scope and data boundary

Whether the repository is non-clinical is UNKNOWN. Policies for patient data, PHI, clinical records, and synthetic-only inputs are not stated and are UNKNOWN. The repository is governed as Hugging Face Kernel Hub source only, with no PyPI release route.

## Distribution and release boundary

This repository is governed as **Hugging Face Kernel Hub source only**. The
organization PyPI release-path manifest classifies `szl-receipt-attn` as
`never`: the current Python wheel layout is not a qualified public
package. The `Private :: Do Not Upload` marker and the read-only
`verify-hf-only-distribution.yml` gate enforce that distinction. There is
no PyPI Trusted Publisher workflow, OIDC publication credential, or
PyPI release route from this repository. The existing reviewed
`hf-kernel-publish.yml` flow remains the sole governed Kernel Hub
publication path; this source change does not dispatch that flow.

A future PyPI distribution requires an explicit owner decision to
reclassify the project, qualified nonempty wheel/source metadata,
separate versioned package tests, and a reviewed canonical Trusted
Publishing workflow. A green source test does not authorize a release or
establish live Hub revision parity.

## Load

## What this is NOT

- It is not a rehost of Dao-AILab flash-attention, kernels-community/flash-attn2/3/4, `hopper/`, `cute/`, or any `.cu`.
- Its current Python wheel layout is not a qualified public package; its PyPI release-path classification is `never`.
- It has no PyPI Trusted Publisher workflow, OIDC publication credential, or PyPI release route.
- A green source test does not authorize a release or establish live Hub revision parity.
- GitHub source commits and model-repo commits are not kernel revisions.
- The model-type repository `SZLHOLDINGS/szl-receipt-attn` is only a pointer.

```python
# pip install "kernels>=0.17.2" torch
from kernels import get_kernel

attn = get_kernel("SZLHOLDINGS/szl-receipt-attn", version=1, trust_remote_code=True)
```

`version=1` resolves the `v1` branch of the Kernel Hub repo
[`kernels/SZLHOLDINGS/szl-receipt-attn`](https://huggingface.co/kernels/SZLHOLDINGS/szl-receipt-attn).
`hf-kernel-publish` builds it from `torch-ext/szl_receipt_attn` at one commit of this
repository, publishes it, and then loads it through `get_kernel` in a fresh environment;
the run fails if the served bytes differ from GitHub. `SZL_KERNEL_SOURCE.json` on the Hub
names that commit. The model-type repo `SZLHOLDINGS/szl-receipt-attn` is only a pointer.

`trust_remote_code=True` permits execution of the kernel repository's Python; the
narrowest form is `trust_remote_code=["SZLHOLDINGS/szl-receipt-attn"]`. For production,
pin the `v1` branch's current kernel-repo commit with `revision=<commit>`: the
[kernel card](CARD.md) shows how. GitHub source commits and model-repo commits are not
kernel revisions. Publication details are in [hf/README.md](hf/README.md).

## Source-only development

Review [`torch-ext/szl_receipt_attn/`](https://github.com/szl-holdings/szl-receipt-attn/tree/010519f0c26906be3ecf07bd91c969e2295eb5d4/torch-ext/szl_receipt_attn)
at the GitHub commit you intend to run, separately from any Hub release.
With the source's dependencies already available, run from the reviewed checkout root:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("torch-ext").resolve()))
import szl_receipt_attn as local_kernel
```

This selects local Python source rather than calling the Hub loader. Importing local
source also executes Python. This documentation check does not run that import,
install dependencies, qualify a runtime or establish a Hub publication.

Local API example:

```python
import torch
from szl_receipt_attn import receipt_attn, ReceiptChain, selfcheck

q = k = v = torch.randn(1, 2, 16, 32)
chain = ReceiptChain()
y = receipt_attn(q, k, v, causal=True, chain=chain)
print(chain.verify(), selfcheck())
```

`selfcheck()` never fabricates a pass. It runs a small CPU torch-reference check.

<!-- SZL-KERNEL-STATUS:import-LIVE:START -->
## Status

> **STATUS: import-LIVE** on CPU (`torch_reference` / Kernel Hub `get_kernel`). GPU/Triton timing is **UNAVAILABLE**.

| Thing | Label | Method / N / date / what-NOT |
|---|---|---|
| CPU import / `selfcheck` | **import-LIVE** | Local source-tree import + `selfcheck` ok on 2026-11-04 (HQ; torch 2.14.1; CUDA false). `path=torch_reference`, `chain_ok=true`, `max_abs_vs_sdpa=0.0`. What-NOT: no tokens/s; no joules; not a Hub immutable-pin qualification. |
| Triton / CUDA timing | **UNAVAILABLE** | Triton path exists in source for CUDA inputs without `attn_mask` and head dim ≤ 32, but no cubin and no timed GPU run. CI has no GPU. |

<!-- SZL-KERNEL-STATUS:import-LIVE:END -->

## Paths (honesty)

| `path` | When |
|---|---|
| `triton` | Successful tile launch for a compatible layout, selected automatically on CUDA or explicitly requested |
| `torch_reference` | Explicit Torch, CPU auto mode, masks, gradients, or incompatible tiled layouts |
| `torch_reference_fallback` | Triton was selected and raised |

The tiled path requires nonempty rank-four tensors on one device with a common
float16, bfloat16 or float32 dtype. Batch and head counts must match separately.
All feature widths must match and be at most 32. Keys and values must share a
sequence length. Queries may have a different length. A mask or a reverse-mode
gradient requirement selects Torch directly, even with `prefer="triton"`.

Torch handles broadcasting and different value widths. Invalid inputs rejected
by Torch produce no receipt. A successful receipt identifies the actual path.
Interpreter tests exercise tile logic on CPU. CUDA qualification requires a
separate run on a GPU.

No speedup claims. No fabricated CUDA benches in this repo.

## Correctness band (documented, not a bench)

fp32 vs `torch.nn.functional.scaled_dot_product_attention`: **atol=1e-5, rtol=1e-5**.

## Tests

- kernel-builder: `nix run .#testshell-torch-ext-local` (sets `LOCAL_KERNELS`; `get_kernel` must hard-fail if that env is ignored)
- source tree (labeled, not a Hub load): `SZL_SOURCE_TREE_TESTS=1 PYTHONPATH=torch-ext python -m pytest tests/ -q`

## License

Apache-2.0. Copyright 2026 SZL Holdings. Owner: Stephen P. Lutar Jr. / SZL Holdings. Homepage: https://a-11-oy.com

Estate on Hugging Face: models, datasets and Spaces are published under the [SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS) org.
