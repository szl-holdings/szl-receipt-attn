# TLX Port Plan for szl-receipt-attn — 2026-12-09 Estate Frontier Labor

- Provenance: owner directive 'do all your recommendations... make it do manual labour we orchestrate'.
- Manual labor: Kimi K3.1 Pro (kimi-k3.1-pro:cloud) on the device ollama rail 127.0.0.1:11434, work order nonce SZL-KIMI-LABOR1209-TLX7 (echoed EXACT). Orchestration, review, and publication by the Vibe orchestrator seat.
- Doctrine: MODEL OUTPUT IS ADVISORY LABOR, NON-GATING. This is a study plan, NOT an implementation claim; no kernel code was changed. Fail-closed, no fabricated claims, never print secrets, zero-spend, zero-stomp (additive file only).
- Scope: FA4/TLX absorption, seven-step port plan, receipt integration, B200 benchmark protocol.
- Receipt home: SZLHOLDINGS/salad-flagship54-v1/receipts/2026-12-09-frontier-labor/

---

SZL-KIMI-LABOR1209-TLX7

1. **Seven-step port plan**
   1. **Freeze contracts.** Pin the current attention API, supported dtypes/layouts, masking, varlen semantics, accumulation order, deterministic-mode behavior, and UnifiedReceiptChain implementation. Golden-test canonical serialization, SHA3-256 vectors, chaining, and failure behavior before kernel work.
   2. **Build correctness infrastructure.** Add an independent attention oracle and cases for empty/short sequences, tile tails, extreme logits, causal masks, jagged batches, backward gradients, repeat-run determinism, and malformed metadata. Unsupported configurations must fail closed.
   3. **Port a minimal TLX forward kernel.** Preserve tiled online-softmax structure with explicit Q/K/V tiles, accumulators, layouts, synchronization, and boundary handling. Start single-CTA and nonpersistent; keep math, scheduling, and receipt adapters separate.
   4. **Add asynchronous execution.** Introduce multi-stage K/V loading, explicit barrier phases, MMA/softmax overlap, and bounded output stores. Validate numerics and determinism after every pipeline change.
   5. **Add Blackwell scheduling.** Introduce a persistent tile scheduler, deterministic jagged work descriptors, then capability-gated 2-CTA cooperative MMA. Retain a certified single-CTA path only where it preserves semantics; otherwise reject unsupported cases.
   6. **Port backward separately.** Reuse validated forward statistics, schedule jagged dQ/dK/dV work by actual cost, and use fixed-order or two-stage reductions where atomics would make gradients nondeterministic.
   7. **Harden and gate release.** Fuse only measured wins, fuzz shapes and failures, run receipt goldens, benchmark all ablations, and document tile invariants and configuration choices. Reject compiler/configuration combinations that cannot be certified.

2. **Techniques to absorb**
   - **FA4-style async pipelining, expressed in TLX:** overlap asynchronous K/V movement, cooperative MMA, softmax correction, and stores. This attacks memory/MMA serialization without importing CuTeâs implementation complexity. Stage count must be bounded by shared-memory, tensor-memory, and register pressure.
   - **TLX 2-CTA cooperative MMA:** use paired CTAs for larger effective tiles and reduced duplicated operand movement. Apply only after proving pair barriers, tail handling, accumulator ownership, and deterministic backward reductions; it is unlikely to help every small or irregular shape.
   - **Persistent tile scheduler:** keep a fixed set of CTAs/clusters resident and iterate over tile descriptors. This amortizes launch/setup costs and gives explicit control over occupancy and work distribution. Prefer deterministic assignments; any dynamic queue must not introduce output races.
   - **Jagged varlen scheduling:** derive work from `cu_seqlens` and valid Q/KV tiles, not padded batch dimensions. Precompute canonical descriptors, account for causal triangular cost, handle empty sequences and tails, and balance backward work separately. This is the main expected lever for many-short/mixed-length workloads.
   - **FA4âs determinism discipline:** fixed reduction order, explicit synchronization, and no uncontrolled floating-point atomics. Absorb the discipline, not the estimated 10K-line software structure.
   - **Readability gate:** named layout/tile helpers, one scheduling module, narrow architecture-specific backend code, and no opaque metaprogramming. Line count is not an optimization target.

3. **Receipt integration points**
   - **Pre-op validation:** before launch, validate shapes, dtypes, strides, sequence offsets, masks, scale, and capability selection. Feed the existing canonical op representation into UnifiedReceiptChain; do not create a TLX-specific receipt schema.
   - **Logical-op boundary:** one receipt per logical attention operationânot per CTA, tile, pipeline stage, or internal subkernel. Physical scheduling must not affect op identity or chain order.
   - **Launch/completion boundary:** associate the existing receipt context with the invocation. Append only after kernel completion, status checks, and the existing canonical output commitment procedure.
   - **Chain serialization:** append in the established logical operation order, never GPU completion order. Concurrent streams may require buffering completions; they must not reorder the chain.
   - **Release gate:** verify the receipt and preceding chain before exposing output. Launch errors, invalid metadata, digest mismatch, hashing failure, or chain failure produce no success receipt and no output release.
   - **Algorithm isolation:** reuse the existing SHA3-256 code, domain separation, field order, encoding, and previous-receipt linkage. Do not substitute tile hashes, device fingerprints, timings, CTA IDs, or autotune choices.
   - **Invariance tests:** receipt-algorithm goldens must remain byte-identical. End-to-end receipts must also match whenever canonical committed bytes are unchanged. If raw output bytes are committed and kernel numerics differ, receipt equality fails by design; do not conceal this by changing canonicalization.

4. **Honest risks and unknowns**
   - TLX compiler/API maturity, B200 2-CTA coverage, and generated-code correctness may vary by pinned revision.
   - Deeper pipelining and cooperative MMA can exhaust shared memory, tensor memory, or registers and reduce occupancy.
   - Persistent scheduling helps launch overhead but can worsen tail imbalance; jagged metadata can dominate many tiny sequences.
   - Deterministic backward reductions may surrender much of the projected jagged-speed gain.
   - Output commitment, host synchronization, and serialized SHA3 chaining may dominate small-op latency. Acceleration is permissible only with bit-identical verified behavior.
   - âReceipts unchangedâ is ambiguous unless the estate specifies whether it means algorithm/schema preservation or byte-identical end-to-end receipts. The latter requires identical committed output bytes.
   - The supplied FA4 utilization and TLX speedups are workload-specific claims, not guaranteed port results; the utilization denominator also needs definition.
   - Feature coverageâdropout, GQA/MQA, masking variants, head dimensions, and nonstandard stridesâmust be explicitly certified or rejected.

5. **Benchmark protocol versus FA4 on B200**
   - **Pin the stack:** same B200 SKU, host, power/clock settings, CUDA/driver, PyTorch, compiler, FA4 commit, TLX/Triton commit, build flags, layouts, and deterministic settings. Publish all commits and generated configurations.
   - **Use common semantics:** identical inputs, masks, scale, dtypes, memory formats, gradients, and valid-token counts. Predeclare numerical tolerances against a higher-precision reference; require bitwise repeatability within each deterministic implementation.
   - **Cover fixed and jagged shapes:** dense short/medium/long sequences; many-short, mixed, and few-long distributions at equal total valid tokens; empty sequences and non-tile-aligned tails; forward, backward, and combined timings. Test only commonly supported feature intersections.
   - **Measure cleanly:** compile and autotune outside measured regions, warm up, synchronize correctly, use device events plus wall-clock end-to-end timing, and report median, p95, variance, per-shape results, and geometric means. No shape cherry-picking.
   - **Report meaningful metrics:** latency, valid-token TFLOP/s, bandwidth where relevant, memory footprint, and speedup. Define utilization explicitly against a stated peak; count only valid attention FLOPs.
   - **Separate receipt accounting:** report kernel-only diagnostics and mandatory receipt-enabled end-to-end latency. Compare the latter against FA4 wrapped in the same UnifiedReceiptChain path. Receipt-disabled results are diagnostic only, never a release configuration.
   - **Run ablations:** minimal TLX â async pipeline â persistent scheduler â jagged scheduler â 2-CTA MMA, with forward and backward measured independently.
   - **Acceptance gate:** zero correctness or receipt failures, deterministic replays, unchanged receipt goldens, fail-closed fault injection, and reproducible performance. Treat the supplied 71%, +13% forward, and +50% backward figures as hypotheses to reproduceânot promised outcomes.

