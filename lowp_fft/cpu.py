"""CPU FFT backend (Phase 5).

Design: **FP16 storage + FP32 compute** — the transform always runs in
float32; FP16 only changes how the data is stored, so ``complex32`` tensors
are transformed exactly and the result is rounded back to half precision.

The native kernel (``lowp_fft._cpu_fft``) is optional: if it was not built,
or the build enabled AVX2 but the current CPU lacks it, :func:`available`
returns False and callers fall back to ``torch.fft``.
"""

import math

import torch

_EXT = None
try:  # pragma: no cover - exercised only when the extension is present
    from lowp_fft import _cpu_fft as _EXT
except Exception:  # pragma: no cover
    _EXT = None

_SUPPORTED = (torch.complex64, torch.complex32)


def _runtime_has_avx2() -> bool:
    try:
        return torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512")
    except Exception:
        return False


def available() -> bool:
    """True when the native CPU kernel can safely be used."""
    if _EXT is None:
        return False
    try:
        width = int(_EXT.simd_width())
    except Exception:
        return False
    # Built with AVX2 but running on an older CPU: never call into it.
    if width >= 8 and not _runtime_has_avx2():
        return False
    return True


def simd_width() -> int:
    """8 = AVX2 build, 1 = scalar build, 0 = extension missing."""
    if _EXT is None:
        return 0
    try:
        return int(_EXT.simd_width())
    except Exception:
        return 0


def _fit_length(y: torch.Tensor, n: int) -> torch.Tensor:
    """Pad with zeros or truncate the last axis to length ``n``."""
    cur = y.shape[-1]
    if cur == n:
        return y
    if cur > n:
        return y[..., :n]
    pad = torch.zeros((*y.shape[:-1], n - cur), dtype=y.dtype)
    return torch.cat([y, pad], dim=-1)


def fft_lastdim(x: torch.Tensor, n=None, dim: int = -1, inverse: bool = False):
    """Batched 1-D FFT along ``dim`` on CPU, in place semantics on a copy.

    Returns a tensor of the same dtype as ``x`` (complex64 or complex32) whose
    forward transform is unnormalised (like cuFFT). Returns ``None`` when the
    request is not supported, so the caller can fall back.
    """
    if not available() or x.device.type != "cpu" or x.dtype not in _SUPPORTED:
        return None

    n_fft = int(n) if n is not None else int(x.size(dim))
    if n_fft < 1 or (n_fft & (n_fft - 1)):
        return None

    y = _fit_length(x.movedim(dim, -1).contiguous(), n_fft)
    batch = y.numel() // n_fft
    if batch == 0:
        return None

    out = y.clone()
    if out.dtype == torch.complex32:
        _EXT.fft_c2c_f16(out.data_ptr(), n_fft, batch, bool(inverse))
    else:
        _EXT.fft_c2c_f32(out.data_ptr(), n_fft, batch, bool(inverse))
    return out.movedim(-1, dim)


def apply_norm(result: torch.Tensor, nd: float, norm: str, direction: str):
    """Apply torch.fft's normalisation convention to an unnormalised result.

    ``complex32`` division is not implemented on CPU, so scaling is done in
    ``complex64`` and rounded back afterwards.
    """
    nd = float(max(1.0, nd))
    scale = 1.0
    if direction == "forward":
        if norm == "ortho":
            scale = 1.0 / math.sqrt(nd)
        elif norm == "forward":
            scale = 1.0 / nd
    else:
        if norm == "backward":
            scale = 1.0 / nd
        elif norm == "ortho":
            scale = 1.0 / math.sqrt(nd)

    if scale == 1.0:
        return result
    if result.dtype == torch.complex32:
        return (result.to(torch.complex64) * scale).to(torch.complex32)
    return result * scale
