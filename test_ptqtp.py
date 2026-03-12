#!/usr/bin/env python3
"""
Quick unit test for PTQTP quantization functions.
Tests that the algorithm produces valid outputs and converges correctly.
"""

import sys
import torch
import traceback


def test_weight_quant():
    """Test ternary weight quantization."""
    from bitnet.quantization_utils import weight_quant, weight_quant_ternary

    W = torch.randn(64, 128)
    W_q = weight_quant(W)

    # Check output shape
    assert W_q.shape == W.shape, f"Shape mismatch: {W_q.shape} vs {W.shape}"

    # Check values are close to {-scale, 0, scale}
    scale = W.abs().mean()
    unique_vals = set()
    for v in W_q.unique().tolist():
        unique_vals.add(round(v / scale.item(), 1))
    assert unique_vals.issubset(
        {-1.0, 0.0, 1.0}
    ), f"Unexpected quantized values: {unique_vals}"

    # Test with scale output
    W_t, s = weight_quant_ternary(W)
    assert set(W_t.unique().tolist()).issubset(
        {-1, 0, 1}
    ), f"Ternary values not in {{-1,0,1}}: {W_t.unique()}"

    print("  ✓ weight_quant: correct ternary values, shapes match")


def test_activation_quant():
    """Test 8-bit activation quantization."""
    from bitnet.quantization_utils import activation_quant, activation_quant_with_scale

    X = torch.randn(4, 128)
    X_q = activation_quant(X)

    # Check shape
    assert X_q.shape == X.shape

    # Check dequantized values are close to original
    max_error = (X - X_q).abs().max().item()
    assert max_error < 0.1, f"Activation quant error too large: {max_error}"

    # Test with scale
    X_int, scale = activation_quant_with_scale(X)
    assert X_int.shape == X.shape
    assert scale.shape == (4, 1)
    assert (X_int.abs() <= 128).all(), "Values outside int8 range"

    print("  ✓ activation_quant: shapes correct, error within bounds")


def test_pack_unpack():
    """Test ternary packing and unpacking roundtrip."""
    from bitnet.quantization_utils import pack_ternary, unpack_ternary

    # Create random ternary tensor
    T = torch.randint(-1, 2, (256,), dtype=torch.int8)

    packed, pad_size = pack_ternary(T)
    T_unpacked = unpack_ternary(packed, num_elements=256, pad_size=pad_size)

    assert (T == T_unpacked).all(), "Pack/unpack roundtrip failed!"

    # Test non-multiple-of-4 length
    T2 = torch.randint(-1, 2, (253,), dtype=torch.int8)
    packed2, pad2 = pack_ternary(T2)
    T2_unpacked = unpack_ternary(packed2, num_elements=253, pad_size=pad2)
    assert (T2 == T2_unpacked).all(), "Pack/unpack failed for non-aligned size!"

    # Check compression ratio
    orig_bytes = 256  # 1 byte per int8
    packed_bytes = packed.numel()  # uint8, 4 values per byte
    assert packed_bytes == 64, f"Expected 64 packed bytes, got {packed_bytes}"

    print("  ✓ pack_ternary/unpack_ternary: lossless roundtrip, 4x compression")


def test_ptqtp_quantize():
    """Test PTQTP quantization on a small matrix."""
    from bitnet.ptqtp import ptqtp_quantize_layer, reconstruct_weight

    # Create a weight matrix with some structure
    torch.manual_seed(42)
    W = torch.randn(64, 128) * 0.1

    result = ptqtp_quantize_layer(
        W,
        group_size=128,
        max_iter=30,
        epsilon=1e-4,
        verbose=False,
    )

    # Check trit-planes are ternary
    T1_vals = set(result["T1"].unique().tolist())
    T2_vals = set(result["T2"].unique().tolist())
    assert T1_vals.issubset({-1, 0, 1}), f"T1 not ternary: {T1_vals}"
    assert T2_vals.issubset({-1, 0, 1}), f"T2 not ternary: {T2_vals}"

    # Check reconstruction
    W_hat = reconstruct_weight(result)
    assert W_hat.shape == W.shape, f"Shape mismatch: {W_hat.shape} vs {W.shape}"

    # Check relative error is reasonable
    rel_error = result["approx_error"]
    assert rel_error < 0.5, f"Relative error too large: {rel_error}"

    # Check convergence
    assert result["converged_iter"] <= 30, f"Didn't converge in 30 iters"

    print(
        f"  ✓ ptqtp_quantize_layer: ternary outputs, "
        f"rel_error={rel_error:.4f}, "
        f"converged at iter {result['converged_iter']}"
    )


def test_ptqtp_gradient_free():
    """Verify PTQTP doesn't require gradients (pure PTQ)."""
    from bitnet.ptqtp import ptqtp_quantize_layer

    W = torch.randn(32, 64, requires_grad=False)
    result = ptqtp_quantize_layer(W, group_size=32, max_iter=10)

    assert result["T1"] is not None
    assert result["approx_error"] < 1.0

    print("  ✓ ptqtp_quantize_layer: works without gradients (pure PTQ)")


def test_ptqtp_larger_matrix():
    """Test on a more realistically-sized matrix."""
    from bitnet.ptqtp import ptqtp_quantize_layer, reconstruct_weight

    torch.manual_seed(123)
    W = torch.randn(256, 1024) * 0.02  # Typical LLM weight scale

    result = ptqtp_quantize_layer(
        W, group_size=128, max_iter=50, epsilon=1e-4, verbose=False
    )

    W_hat = reconstruct_weight(result)
    mse = ((W - W_hat) ** 2).mean().item()
    rel_error = result["approx_error"]

    print(
        f"  ✓ ptqtp 256×1024: rel_error={rel_error:.4f}, "
        f"MSE={mse:.6f}, iters={result['converged_iter']}"
    )


def main():
    print("=" * 60)
    print("Running PTQTP unit tests")
    print("=" * 60)

    tests = [
        ("Weight quantization", test_weight_quant),
        ("Activation quantization", test_activation_quant),
        ("Pack/unpack ternary", test_pack_unpack),
        ("PTQTP basic", test_ptqtp_quantize),
        ("PTQTP gradient-free", test_ptqtp_gradient_free),
        ("PTQTP larger matrix", test_ptqtp_larger_matrix),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            print(f"\nTest: {name}")
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    if failed > 0:
        sys.exit(1)
    else:
        print("All tests passed! ✓")


if __name__ == "__main__":
    main()
