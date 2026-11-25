"""Tests for the Phase 5 native CPU FFT kernel (FP16 storage + FP32 compute).

Skipped automatically when the extension is missing or the CPU lacks AVX2
(the scalar build still works, it is just slower).
"""

import warnings

import pytest
import torch

import lowp_fft
from lowp_fft import cpu as cpu_backend

pytestmark = pytest.mark.skipif(
    not cpu_backend.available(), reason="native CPU FFT kernel unavailable"
)


def _sqnr(sig: torch.Tensor, ref: torch.Tensor) -> float:
    sig = sig.to(torch.complex128)
    num = (ref.abs() ** 2).sum()
    den = ((sig - ref).abs() ** 2).sum()
    return float(10 * torch.log10(num / den))


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


@pytest.mark.parametrize("n", [2, 4, 8, 16, 64, 256, 1024, 4096])
def test_forward_float32_matches_torch(n):
    torch.manual_seed(0)
    x = torch.randn(n, dtype=torch.complex64)
    y = cpu_backend.fft_lastdim(x, n=None, dim=-1, inverse=False)
    ref = torch.fft.fft(x)
    rel = float((y - ref).abs().max() / ref.abs().max())
    assert rel < 1e-5, f"N={n} relative error {rel}"


def test_forward_half_storage_sqnr():
    torch.manual_seed(0)
    x = torch.randn(1024, dtype=torch.complex64)
    y = cpu_backend.fft_lastdim(x.to(torch.complex32), n=None, dim=-1, inverse=False)
    assert y.dtype == torch.complex32
    ref = torch.fft.fft(x.to(torch.complex128))
    assert _sqnr(y, ref) > 65.0  # FP32 accumulation keeps ~70 dB


def test_inverse_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(4, 256, dtype=torch.complex64)
    y = cpu_backend.fft_lastdim(x, n=None, dim=-1, inverse=False)
    back = cpu_backend.fft_lastdim(y, n=None, dim=-1, inverse=True) / 256
    assert float((back - x).abs().max()) < 1e-4


def test_batch_shape():
    torch.manual_seed(0)
    x = torch.randn(3, 2, 128, dtype=torch.complex64)
    y = cpu_backend.fft_lastdim(x, n=None, dim=-1, inverse=False)
    assert y.shape == x.shape
    for i in range(3):
        for j in range(2):
            single = cpu_backend.fft_lastdim(x[i, j], n=None, dim=-1, inverse=False)
            assert torch.allclose(y[i, j], single, atol=1e-6)


def test_dim_argument():
    torch.manual_seed(0)
    x = torch.randn(64, 4, dtype=torch.complex64)
    y = cpu_backend.fft_lastdim(x, n=None, dim=0, inverse=False)
    assert y.shape == x.shape
    assert torch.allclose(y, torch.fft.fft(x, dim=0), atol=1e-5)


def test_padding_and_truncation():
    torch.manual_seed(0)
    x = torch.randn(48, dtype=torch.complex64)
    padded = cpu_backend.fft_lastdim(x, n=128, dim=-1, inverse=False)
    assert padded.shape == (128,)
    assert torch.allclose(padded, torch.fft.fft(x, n=128), atol=1e-5)

    truncated = cpu_backend.fft_lastdim(x, n=32, dim=-1, inverse=False)
    assert truncated.shape == (32,)
    assert torch.allclose(truncated, torch.fft.fft(x, n=32), atol=1e-5)


def test_non_power_of_two_returns_none():
    x = torch.randn(48, dtype=torch.complex64)
    assert cpu_backend.fft_lastdim(x, n=None, dim=-1, inverse=False) is None


# ── through the public API ───────────────────────────────────────────

def test_api_fp16_on_cpu_uses_native_path():
    torch.manual_seed(0)
    x = torch.randn(2, 64, dtype=torch.complex64)
    y = lowp_fft.fft(x, precision="fp16")
    assert y.dtype == torch.complex32
    assert y.device.type == "cpu"
    ref = torch.fft.fft(x.to(torch.complex128))
    assert _sqnr(y, ref) > 65.0


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_api_norm_modes(norm):
    torch.manual_seed(0)
    x = torch.randn(64, dtype=torch.complex64)
    y = lowp_fft.fft(x, norm=norm, precision="fp16").to(torch.complex64)
    ref = torch.fft.fft(x, norm=norm)
    rel = float((y - ref).abs().max() / ref.abs().max())
    assert rel < 5e-3


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_api_ifft_roundtrip(norm):
    torch.manual_seed(0)
    x = torch.randn(2, 64, dtype=torch.complex64)
    y = lowp_fft.fft(x, norm=norm, precision="fp16")
    back = lowp_fft.ifft(y, norm=norm, precision="fp16").to(torch.complex64)
    assert float((back - x).abs().max()) < 5e-3


def test_api_dim_and_n():
    torch.manual_seed(0)
    x = torch.randn(32, 4, dtype=torch.complex64)
    y = lowp_fft.fft(x, dim=0, precision="fp16")
    assert y.shape == x.shape
    ref = torch.fft.fft(x.to(torch.complex128), dim=0)
    assert _sqnr(y, ref) > 60.0

    z = lowp_fft.fft(x, n=64, dim=0, precision="fp16")
    assert z.shape == (64, 4)


def test_api_non_power_of_two_falls_back():
    torch.manual_seed(0)
    x = torch.randn(48, dtype=torch.complex64)
    with pytest.warns(UserWarning, match="power of two"):
        y = lowp_fft.fft(x, precision="fp16")
    assert y.dtype == torch.complex32
    ref = torch.fft.fft(x)
    rel = float((y.to(torch.complex64) - ref).abs().max() / ref.abs().max())
    assert rel < 5e-3


def test_api_real_input():
    torch.manual_seed(0)
    x = torch.randn(64)
    y = lowp_fft.fft(x, precision="fp16")
    assert y.dtype == torch.complex32
