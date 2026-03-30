#!/usr/bin/env python3
"""Unit tests for the TurboQuant quantization implementation.

Tests validate:
1. MSE distortion bounds at each bit-width
2. Inner-product unbiasedness of TurboQuantProd
3. Cosine similarity preservation after quantize/dequantize
4. Attention weight fidelity under quantization

Run:
    python test_quantizer.py
"""

from __future__ import annotations

import math
import sys
import time

import torch
import torch.nn.functional as F

# Make imports work when running as a script from the src directory
# or from the project root.
if __name__ == "__main__":
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.codebook import get_codebook
from src.quantizer import TurboQuantMSE, TurboQuantProd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEVICE = "cpu"
DTYPE = torch.float32
DIM = 128
PASS_MARKER = "[PASS]"
FAIL_MARKER = "[FAIL]"

_results: list[tuple[str, bool]] = []


def report(name: str, passed: bool, detail: str = "") -> None:
    """Print a test result and accumulate for the final summary."""
    marker = PASS_MARKER if passed else FAIL_MARKER
    msg = f"  {marker} {name}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    _results.append((name, passed))


# ---------------------------------------------------------------------------
# Test 1: MSE distortion bound
# ---------------------------------------------------------------------------

def test_mse_distortion() -> None:
    """Verify that average relative MSE is within the analytical bound.

    The per-coordinate MSE for Lloyd-Max quantization of the spherical Beta
    distribution at *b* bits satisfies:

        MSE / E[z^2] <= sqrt(3*pi)/2 * (1/4)^b      (asymptotic upper bound)

    We test at a 2x margin to account for finite-sample variance.
    """
    print("\n--- Test 1: MSE distortion bound ---")
    torch.manual_seed(42)
    n_vectors = 1000

    for bits in (1, 2, 3, 4):
        quantizer = TurboQuantMSE(dim=DIM, bits=bits, seed=0, device=DEVICE, dtype=DTYPE)

        x = torch.randn(n_vectors, DIM, device=DEVICE, dtype=DTYPE)
        q = quantizer.quantize(x)
        x_hat = quantizer.dequantize(q)

        # Relative MSE: E[||x - x_hat||^2] / E[||x||^2]
        mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
        energy = (x ** 2).sum(dim=-1).mean().item()
        rel_mse = mse / energy

        # Analytical bound (with 2x margin)
        bound = math.sqrt(3.0 * math.pi) / 2.0 * (0.25 ** bits)
        margin = 2.0
        passed = rel_mse <= bound * margin

        report(
            f"{bits}-bit MSE",
            passed,
            f"rel_MSE={rel_mse:.6f}, bound*2={bound * margin:.6f}",
        )


# ---------------------------------------------------------------------------
# Test 2: Inner-product unbiasedness
# ---------------------------------------------------------------------------

def test_inner_product_unbiasedness() -> None:
    """Verify E[<q, x_tilde>] ~= <q, x> for TurboQuantProd.

    For a fixed (q, x) pair the QJL estimator is unbiased over randomness
    in the projection matrix S.  We average over many independent S draws
    (i.e. different quantizer seeds) and check that the mean estimate
    is within 5% of the true inner product.
    """
    print("\n--- Test 2: Inner-product unbiasedness ---")
    torch.manual_seed(123)

    n_seeds = 200  # average over this many independent S matrices

    for bits in (2, 3, 4):
        # Fixed query and key
        q_vec = torch.randn(1, DIM, device=DEVICE, dtype=DTYPE)
        x_vec = torch.randn(1, DIM, device=DEVICE, dtype=DTYPE)
        true_ip = (q_vec * x_vec).sum().item()

        estimates = []
        for seed in range(n_seeds):
            quantizer = TurboQuantProd(
                dim=DIM, bits=bits, seed=seed, device=DEVICE, dtype=DTYPE,
            )
            qx = quantizer.quantize(x_vec)
            x_tilde = quantizer.dequantize(qx)
            est = (q_vec * x_tilde).sum().item()
            estimates.append(est)

        mean_est = sum(estimates) / len(estimates)
        if abs(true_ip) < 1e-6:
            rel_err = abs(mean_est - true_ip)
        else:
            rel_err = abs(mean_est - true_ip) / abs(true_ip)

        passed = rel_err < 0.05
        report(
            f"{bits}-bit IP unbiasedness",
            passed,
            f"true={true_ip:.4f}, E[est]={mean_est:.4f}, rel_err={rel_err:.4f}",
        )


# ---------------------------------------------------------------------------
# Test 3: Cosine similarity after quantize / dequantize
# ---------------------------------------------------------------------------

def test_cosine_similarity() -> None:
    """Quantize-then-dequantize random vectors and check cosine similarity.

    Expected: > 0.95 at 3-bit, > 0.98 at 4-bit.
    """
    print("\n--- Test 3: Cosine similarity ---")
    torch.manual_seed(999)
    n_vectors = 1000

    thresholds = {1: 0.50, 2: 0.85, 3: 0.95, 4: 0.98}

    for bits in (1, 2, 3, 4):
        quantizer = TurboQuantMSE(dim=DIM, bits=bits, seed=0, device=DEVICE, dtype=DTYPE)

        x = torch.randn(n_vectors, DIM, device=DEVICE, dtype=DTYPE)
        q = quantizer.quantize(x)
        x_hat = quantizer.dequantize(q)

        cos_sim = F.cosine_similarity(x, x_hat, dim=-1).mean().item()
        threshold = thresholds[bits]
        passed = cos_sim > threshold

        report(
            f"{bits}-bit cosine sim",
            passed,
            f"mean_cos={cos_sim:.6f}, threshold={threshold}",
        )


# ---------------------------------------------------------------------------
# Test 4: Attention weight fidelity
# ---------------------------------------------------------------------------

def test_attention_fidelity() -> None:
    """Compare full-precision vs quantized attention weights.

    Generate Q (32, 128) and K (256, 128), compute softmax attention in
    full precision and with quantized K, and measure cosine similarity
    between the two sets of attention weights.
    """
    print("\n--- Test 4: Attention weight fidelity ---")
    torch.manual_seed(2024)

    seq_q, seq_k = 32, 256
    scale = 1.0 / math.sqrt(DIM)

    Q = torch.randn(seq_q, DIM, device=DEVICE, dtype=DTYPE)
    K = torch.randn(seq_k, DIM, device=DEVICE, dtype=DTYPE)

    # Full-precision attention
    true_logits = Q @ K.T * scale  # (seq_q, seq_k)
    true_attn = F.softmax(true_logits, dim=-1)

    for bits in (3, 4):
        quantizer = TurboQuantMSE(dim=DIM, bits=bits, seed=0, device=DEVICE, dtype=DTYPE)

        q_k = quantizer.quantize(K)
        K_hat = quantizer.dequantize(q_k)

        quant_logits = Q @ K_hat.T * scale
        quant_attn = F.softmax(quant_logits, dim=-1)

        # Per-query cosine similarity between attention weight vectors
        cos_sim = F.cosine_similarity(true_attn, quant_attn, dim=-1).mean().item()

        threshold = 0.99 if bits == 4 else 0.95
        passed = cos_sim > threshold

        report(
            f"{bits}-bit MSE attention fidelity",
            passed,
            f"mean_cos={cos_sim:.6f}, threshold={threshold}",
        )

    # Also test TurboQuantProd (asymmetric)
    # Note: b-bit Prod uses (b-1)-bit MSE + 1-bit QJL, so its fidelity
    # is slightly lower than b-bit MSE.  Thresholds are adjusted accordingly.
    for bits in (3, 4):
        quantizer = TurboQuantProd(dim=DIM, bits=bits, seed=0, device=DEVICE, dtype=DTYPE)

        # Quantize each key token
        quantized_keys = []
        for i in range(seq_k):
            qk = quantizer.quantize(K[i : i + 1])  # (1, dim)
            quantized_keys.append(qk)

        # Dequantize all keys
        K_hat = torch.cat([quantizer.dequantize(qk) for qk in quantized_keys], dim=0)

        quant_logits = Q @ K_hat.T * scale
        quant_attn = F.softmax(quant_logits, dim=-1)

        cos_sim = F.cosine_similarity(true_attn, quant_attn, dim=-1).mean().item()

        # Prod at b bits uses (b-1)-bit MSE internally, so expect slightly
        # lower fidelity than pure b-bit MSE.
        threshold = 0.98 if bits == 4 else 0.90
        passed = cos_sim > threshold

        report(
            f"{bits}-bit Prod attention fidelity",
            passed,
            f"mean_cos={cos_sim:.6f}, threshold={threshold}",
        )


# ---------------------------------------------------------------------------
# Test 5 (bonus): Codebook sanity checks
# ---------------------------------------------------------------------------

def test_codebook_sanity() -> None:
    """Verify known analytical codebook values for d=128."""
    print("\n--- Test 5: Codebook sanity ---")

    # 1-bit: centroids should be approximately +/- sqrt(2/(pi*d))
    centroids_1, _ = get_codebook(DIM, 1, device=DEVICE, dtype=DTYPE)
    expected_1 = math.sqrt(2.0 / (math.pi * DIM))
    c1 = centroids_1.abs().mean().item()
    passed = abs(c1 - expected_1) / expected_1 < 0.05
    report(
        "1-bit centroid value",
        passed,
        f"|centroid|={c1:.6f}, expected={expected_1:.6f}",
    )

    # 2-bit: centroids should be approximately +/- {0.453, 1.51} / sqrt(d)
    # Sorted: [-outer, -inner, +inner, +outer]
    centroids_2, _ = get_codebook(DIM, 2, device=DEVICE, dtype=DTYPE)
    c2_sorted = centroids_2.sort().values
    inner_expected = 0.453 / math.sqrt(DIM)
    outer_expected = 1.510 / math.sqrt(DIM)

    inner_actual = c2_sorted[2].item()   # third element = positive inner
    outer_actual = c2_sorted[3].item()   # fourth element = positive outer

    inner_ok = abs(inner_actual - inner_expected) / inner_expected < 0.10
    outer_ok = abs(outer_actual - outer_expected) / outer_expected < 0.10
    passed = inner_ok and outer_ok
    report(
        "2-bit centroid values",
        passed,
        f"inner={inner_actual:.6f} (exp {inner_expected:.6f}), "
        f"outer={outer_actual:.6f} (exp {outer_expected:.6f})",
    )


# ---------------------------------------------------------------------------
# Test 6: Rotation matrix orthogonality
# ---------------------------------------------------------------------------

def test_rotation_orthogonality() -> None:
    """Verify that the rotation matrix is orthogonal: Pi @ Pi^T = I."""
    print("\n--- Test 6: Rotation matrix orthogonality ---")
    from src.rotation import generate_rotation_matrix

    Pi = generate_rotation_matrix(DIM, seed=0, device=DEVICE, dtype=torch.float64)
    product = Pi @ Pi.T
    identity = torch.eye(DIM, dtype=torch.float64, device=DEVICE)
    error = (product - identity).abs().max().item()
    passed = error < 1e-10
    report("Pi @ Pi^T = I", passed, f"max_error={error:.2e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("TurboQuant Quantizer -- Unit Tests")
    print("=" * 60)
    print(f"Device: {DEVICE} | Dtype: {DTYPE} | Dim: {DIM}")

    t0 = time.time()

    test_codebook_sanity()
    test_rotation_orthogonality()
    test_mse_distortion()
    test_cosine_similarity()
    test_inner_product_unbiasedness()
    test_attention_fidelity()

    elapsed = time.time() - t0

    # Summary
    n_pass = sum(1 for _, p in _results if p)
    n_total = len(_results)
    print("\n" + "=" * 60)
    print(f"Results: {n_pass}/{n_total} passed  ({elapsed:.1f}s)")
    if n_pass == n_total:
        print("All tests passed.")
    else:
        print("FAILURES:")
        for name, passed in _results:
            if not passed:
                print(f"  - {name}")
    print("=" * 60)

    sys.exit(0 if n_pass == n_total else 1)


if __name__ == "__main__":
    main()
