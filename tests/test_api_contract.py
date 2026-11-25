"""API contract tests — behaviours the docstrings promise.

These run on CPU (no CUDA needed) and lock down the interface compatibility
with ``torch.fft`` that earlier versions violated:

  * real input is accepted (promoted to complex64 with zero imaginary part);
  * ``[..., 2]`` real tensors stay interleaved-complex;
  * ``precision="fp8"`` returns complex64, supports batch/dim/n and rejects
    non power-of-two sizes with a clear message.
"""

import math
import warnings

import pytest
import torch

import lowp_fft


def _sqnr(sig: torch.Tensor, ref: torch.Tensor) -> float:
    """SQNR (dB) of ``sig`` against FP64 ``ref``."""
    sig = sig.to(torch.complex128)
    num = (ref.abs() ** 2).sum()
    den = ((sig - ref).abs() ** 2).sum()
    return float(10 * torch.log10(num / den))


@pytest.fixture(autouse=True)
def _silence_fallback_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


# ── input normalisation ──────────────────────────────────────────────

class TestInputHandling:
    def test_real_input_matches_torch_fft(self):
        x = torch.randn(4, 64)
        y = lowp_fft.fft(x)
        assert y.dtype == torch.complex64
        assert torch.allclose(y, torch.fft.fft(x), atol=1e-5)

    def test_real_input_ifft(self):
        x = torch.randn(64)
        y = lowp_fft.ifft(x)
        assert torch.allclose(y, torch.fft.ifft(x), atol=1e-5)

    def test_interleaved_pair_still_means_complex(self):
        z = torch.randn(4, 64, 2)
        zc = torch.view_as_complex(z)
        assert torch.allclose(lowp_fft.fft(z), torch.fft.fft(zc), atol=1e-5)

    def test_complex_input_untouched_dtype(self):
        x = torch.randn(8, dtype=torch.complex64)
        assert lowp_fft.fft(x).dtype == torch.complex64

    def test_real_input_grad_propagates(self):
        x = torch.randn(16, requires_grad=True)
        lowp_fft.fft(x).abs().sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_single_element(self):
        x = torch.randn(1, dtype=torch.complex64)
        assert torch.allclose(lowp_fft.fft(x), x.to(torch.complex64))


# ── fp8: dtype / shapes / arguments ──────────────────────────────────

class TestFP8Contract:
    def test_returns_complex64(self):
        y = lowp_fft.fft(torch.randn(64, dtype=torch.complex64), precision="fp8")
        assert y.dtype == torch.complex64
        assert y.shape == (64,)

    def test_batch_shape_preserved(self):
        x = torch.randn(3, 64, dtype=torch.complex64)
        y = lowp_fft.fft(x, precision="fp8")
        assert y.shape == x.shape
        assert y.dtype == torch.complex64

    def test_batch_rows_match_single_rows(self):
        x = torch.randn(3, 64, dtype=torch.complex64)
        y = lowp_fft.fft(x, precision="fp8")
        for i in range(x.shape[0]):
            assert torch.allclose(y[i], lowp_fft.fft(x[i], precision="fp8"))

    def test_dim_argument(self):
        x = torch.randn(64, 3, dtype=torch.complex64)
        y = lowp_fft.fft(x, dim=0, precision="fp8")
        assert y.shape == x.shape
        assert _sqnr(y, torch.fft.fft(x.to(torch.complex128), dim=0)) > 15

    def test_n_padding(self):
        x = torch.randn(48, dtype=torch.complex64)
        y = lowp_fft.fft(x, n=128, precision="fp8")
        assert y.shape == (128,)
        assert _sqnr(y, torch.fft.fft(x.to(torch.complex128), n=128)) > 15

    def test_n_truncation(self):
        x = torch.randn(64, dtype=torch.complex64)
        y = lowp_fft.fft(x, n=32, precision="fp8")
        assert y.shape == (32,)
        assert _sqnr(y, torch.fft.fft(x.to(torch.complex128), n=32)) > 15

    def test_non_power_of_two_raises(self):
        with pytest.raises(ValueError, match="power-of-two"):
            lowp_fft.fft(torch.randn(48, dtype=torch.complex64), precision="fp8")

    def test_invalid_norm_raises(self):
        with pytest.raises(ValueError, match="norm="):
            lowp_fft.fft(torch.randn(64, dtype=torch.complex64),
                         norm="bogus", precision="fp8")

    @pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
    def test_ifft_inverts_fft(self, norm):
        x = torch.randn(2, 64, dtype=torch.complex64)
        y = lowp_fft.fft(x, norm=norm, precision="fp8")
        back = lowp_fft.ifft(y, norm=norm, precision="fp8")
        assert back.shape == x.shape
        assert _sqnr(back, x.to(torch.complex128)) > 10

    @pytest.mark.parametrize("norm", ["ortho", "forward"])
    def test_norm_scaling_matches_backward(self, norm):
        """ortho/forward must be plain rescalings of the backward result.

        This checks the normalisation plumbing rather than the algorithm's
        intrinsic energy behaviour (BFP adds quantisation noise on top).
        """
        x = torch.randn(2, 64, dtype=torch.complex64)
        n = x.shape[-1]
        y_b = lowp_fft.fft(x, norm="backward", precision="fp8")
        y_n = lowp_fft.fft(x, norm=norm, precision="fp8")
        scale = (n ** 0.5) if norm == "ortho" else float(n)
        assert torch.allclose(y_n, y_b / scale, rtol=1e-5, atol=1e-6)

    def test_accuracy_floor(self):
        """BFP FP8 keeps ~21 dB SQNR; require a conservative floor."""
        x = torch.randn(1024, dtype=torch.complex64)
        ref = torch.fft.fft(x.to(torch.complex128))
        assert _sqnr(lowp_fft.fft(x, precision="fp8"), ref) > 18

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="Unknown precision"):
            lowp_fft.fft(torch.randn(8, dtype=torch.complex64), precision="int4")
        with pytest.raises(ValueError):
            lowp_fft.ifft(torch.randn(8, dtype=torch.complex64), precision="int4")


# ── fp32 parity with torch.fft ───────────────────────────────────────

class TestFP32Parity:
    @pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
    @pytest.mark.parametrize("n", [None, 32, 128])
    def test_matches_torch(self, norm, n):
        x = torch.randn(64, dtype=torch.complex64)
        assert torch.allclose(
            lowp_fft.fft(x, n=n, norm=norm),
            torch.fft.fft(x, n=n, norm=norm),
            atol=1e-6,
        )
        assert torch.allclose(
            lowp_fft.ifft(x, n=n, norm=norm),
            torch.fft.ifft(x, n=n, norm=norm),
            atol=1e-6,
        )

    def test_dim(self):
        x = torch.randn(8, 16, dtype=torch.complex64)
        assert torch.allclose(lowp_fft.fft(x, dim=0), torch.fft.fft(x, dim=0))


# ── fp16 on CPU (no cuFFT extension, upstream torch.fft rejects complex32) ──

class TestFP16FallbackOnCPU:
    """torch.fft raises on complex32 CPU tensors; the fallback must emulate
    FP16 by computing in complex64 and rounding the result back to complex32.
    """

    def test_returns_complex32(self):
        x = torch.randn(64, dtype=torch.complex64)
        y = lowp_fft.fft(x, precision="fp16")
        assert y.dtype == torch.complex32
        assert y.device.type == "cpu"

    def test_ifft_returns_complex32(self):
        x = torch.randn(64, dtype=torch.complex64)
        y = lowp_fft.ifft(x, precision="fp16")
        assert y.dtype == torch.complex32

    def test_accuracy_is_fp16_level(self):
        x = torch.randn(4, 64, dtype=torch.complex64)
        y = lowp_fft.fft(x, precision="fp16").to(torch.complex64)
        ref = torch.fft.fft(x)
        rel = float((y - ref).abs().max() / ref.abs().max())
        assert rel < 5e-3, f"fp16 fallback relative error too large: {rel}"

    def test_roundtrip(self):
        x = torch.randn(2, 64, dtype=torch.complex64)
        y = lowp_fft.fft(x, precision="fp16")
        back = lowp_fft.ifft(y, precision="fp16").to(torch.complex64)
        assert float((back - x).abs().max()) < 5e-3

    def test_norm_scaling(self):
        x = torch.randn(64, dtype=torch.complex64)
        y_b = lowp_fft.fft(x, norm="backward", precision="fp16").to(torch.complex64)
        y_o = lowp_fft.fft(x, norm="ortho", precision="fp16").to(torch.complex64)
        assert torch.allclose(y_o, y_b / (64 ** 0.5), rtol=1e-2, atol=1e-3)

