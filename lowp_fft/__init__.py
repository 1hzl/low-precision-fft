"""Low-precision FFT for PyTorch.

Provides a unified API for FP32, FP16, BF16 and FP8 FFT/IFFT.
FP16/BF16 use a custom cuFFT Xt extension for native half-precision execution
when available; FP8 uses a block floating-point (BFP) prototype; everything
falls back to ``torch.fft`` with a warning when the fast path is unavailable.
"""

import math
import os
import sys
import warnings
import torch
from typing import Optional

# Ensure CUDA DLLs are findable on Windows
_cuda_dll_dir = os.path.join(
    os.environ.get("CUDA_PATH", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3"),
    "bin/x64",
)
if os.path.isdir(_cuda_dll_dir) and sys.platform == "win32":
    os.add_dll_directory(_cuda_dll_dir)

# Try loading the custom cuFFT FP16 extension
_cufft_ext = None
try:
    import lowp_fft._cufft_ext as _cufft_ext  # noqa: F811
except ImportError:
    pass


_NORM_MODES = ("backward", "ortho", "forward")


def _maybe_complex(tensor: torch.Tensor) -> torch.Tensor:
    """Normalise input to a complex tensor.

    - complex input is returned unchanged;
    - real input whose last dim is 2 is interpreted as interleaved
      (real, imag) pairs, matching the ``[..., 2]`` convention;
    - any other real input is promoted to ``complex64``, mirroring
      ``torch.fft`` (a real signal has zero imaginary part).
    """
    if tensor.is_complex():
        return tensor
    if tensor.dim() > 0 and tensor.size(-1) == 2:
        return torch.view_as_complex(tensor)
    return tensor.to(torch.complex64)


def _fp16_fft_impl(
    input_complex: torch.Tensor,
    n: Optional[int],
    dim: int,
    norm: str,
    direction: str,
) -> torch.Tensor:
    """Shared FP16 FFT/IFFT implementation used by fft() and ifft().

    Uses cuFFT Xt extension for native FP16 when available (n=None, dim=-1),
    with torch.fft fallback otherwise.
    """
    if input_complex.dtype == torch.complex32:
        input_half = input_complex
    else:
        input_half = input_complex.to(torch.complex32)

    fast_path = (
        _cufft_ext is not None
        and input_half.is_cuda
        and n is None
        and dim == -1
    )

    if fast_path and norm in ("backward", "ortho", "forward"):
        contig = input_half.contiguous()
        if torch.is_grad_enabled():
            from lowp_fft._autograd import FFTFP16, IFFTFP16  # noqa: E402
            cls = FFTFP16 if direction == "forward" else IFFTFP16
            result = cls.apply(contig)
        else:
            fn = _cufft_ext.fft_fp16_forward if direction == "forward" else _cufft_ext.ifft_fp16_forward
            result = fn(contig)

        n_dim = float(input_half.size(dim))
        if direction == "inverse":
            # cuFFT Xt returns unnormalised IFFT; match torch "backward" /N default
            result = result / n_dim
            if norm == "ortho":
                result = result * math.sqrt(max(1, n_dim))
            elif norm == "forward":
                result = result * n_dim
        else:
            # cuFFT Xt returns unnormalised FFT; match torch norm conventions
            if norm == "ortho":
                result = result / math.sqrt(max(1, n_dim))
            elif norm == "forward":
                result = result / n_dim
        return result

    else:
        reasons = []
        if _cufft_ext is None:
            reasons.append("cuFFT FP16 extension not loaded")
        if not input_half.is_cuda:
            reasons.append("input is not CUDA")
        if n is not None:
            reasons.append(f"n={n} (only n=None supported)")
        if dim != -1:
            reasons.append(f"dim={dim} (only dim=-1 supported)")
        if not reasons:
            reasons.append(f"norm='{norm}' not in valid fast-path modes "
                           "(backward, ortho, forward)")
        warnings.warn(
            f"cuFFT FP16 fast path unavailable ({'; '.join(reasons)}); "
            f"falling back to torch.fft. Use n=None, dim=-1, CUDA tensor "
            f"for native FP16 acceleration.",
            UserWarning,
        )

    # Fallback: compute in complex64, then quantise the result to complex32.
    # Upstream torch.fft rejects complex32 on CPU ("MKL FFT doesn't support
    # tensors of type: Half"), so passing input_half straight through raises.
    out = (
        torch.fft.fft(input_half.to(torch.complex64), n=n, dim=dim, norm=norm)
        if direction == "forward"
        else torch.fft.ifft(input_half.to(torch.complex64), n=n, dim=dim, norm=norm)
    )
    return out.to(torch.complex32)


def _supports_bf16_cufft() -> bool:
    """Return True if GPU compute capability >= 8.0 (Ampere+)."""
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def _bf16_fft_impl(
    input_complex: torch.Tensor,
    n: Optional[int],
    dim: int,
    norm: str,
    direction: str,
) -> torch.Tensor:
    """Shared BF16 FFT/IFFT implementation used by fft() and ifft().

    Uses cuFFT Xt extension for native BF16 when available (n=None, dim=-1),
    with FP32 torch.fft fallback otherwise.

    Input: complex64 tensor [..., N]. Output: complex64 (BF16 precision).
    The extension works with bfloat16 real-interleaved [..., N, 2] internally.
    """
    if input_complex.dtype not in (torch.complex64, torch.complex128):
        input_complex = input_complex.to(torch.complex64)

    fast_path = (
        _cufft_ext is not None
        and hasattr(_cufft_ext, 'fft_bf16_forward')
        and input_complex.is_cuda
        and n is None
        and dim == -1
        and _supports_bf16_cufft()
    )

    if fast_path and norm in ("backward", "ortho", "forward"):
        real_view = torch.view_as_real(input_complex)
        input_bf16 = real_view.contiguous().to(torch.bfloat16)

        if torch.is_grad_enabled():
            from lowp_fft._autograd import FFTBF16, IFFTBF16  # noqa: E402
            cls = FFTBF16 if direction == "forward" else IFFTBF16
            result_bf16 = cls.apply(input_bf16)
        else:
            fn = _cufft_ext.fft_bf16_forward if direction == "forward" else _cufft_ext.ifft_bf16_forward
            result_bf16 = fn(input_bf16)

        result_float = result_bf16.to(torch.float32)
        result = torch.view_as_complex(result_float)

        n_dim = float(input_complex.size(dim))
        if direction == "inverse":
            result = result / n_dim
            if norm == "ortho":
                result = result * math.sqrt(max(1, n_dim))
            elif norm == "forward":
                result = result * n_dim
        else:
            if norm == "ortho":
                result = result / math.sqrt(max(1, n_dim))
            elif norm == "forward":
                result = result / n_dim
        return result

    else:
        reasons = []
        if _cufft_ext is None:
            reasons.append("cuFFT extension not loaded")
        elif not hasattr(_cufft_ext, 'fft_bf16_forward'):
            reasons.append("BF16 extension not built (rebuild with updated sources)")
        if not input_complex.is_cuda:
            reasons.append("input is not CUDA")
        if n is not None:
            reasons.append(f"n={n} (only n=None supported)")
        if dim != -1:
            reasons.append(f"dim={dim} (only dim=-1 supported)")
        if input_complex.is_cuda and not _supports_bf16_cufft():
            major, _ = torch.cuda.get_device_capability()
            reasons.append(
                f"GPU sm_{major}0 does not support BF16 cuFFT "
                f"(requires Ampere sm_80+)"
            )
        if not reasons:
            reasons.append(f"norm='{norm}' not in valid fast-path modes "
                           "(backward, ortho, forward)")
        warnings.warn(
            f"cuFFT BF16 fast path unavailable ({'; '.join(reasons)}); "
            f"falling back to torch.fft FP32 compute + BF16 truncate.",
            UserWarning,
        )

    # Fallback: FP32 compute + BF16 truncate
    try:
        input_fp32 = input_complex.to(torch.complex64)
        result = torch.fft.fft(input_fp32, n=n, dim=dim, norm=norm) if direction == "forward" else torch.fft.ifft(input_fp32, n=n, dim=dim, norm=norm)
        real_view = torch.view_as_real(result)
        bf16_trunc = real_view.to(torch.bfloat16).to(torch.float32)
        return torch.view_as_complex(bf16_trunc)
    except (TypeError, RuntimeError, ValueError) as e:
        raise RuntimeError(
            f"BF16 {'FFT' if direction == 'forward' else 'IFFT'} not supported on this platform. "
            f"Requires SM_80+ GPU with CUDA 11+. Original error: {e}"
        )


def _fp8_fft_impl(
    input_complex: torch.Tensor,
    n: Optional[int],
    dim: int,
    norm: str,
    direction: str,
) -> torch.Tensor:
    """Shared FP8 (BFP) FFT/IFFT implementation used by fft() and ifft().

    Runs the pure-NumPy block floating-point prototype
    (:class:`lowp_fft.bfp_fft.BFPFFT`) on the CPU, then moves the result back
    to the input device.

    Contract
    --------
    - Supports arbitrary batch shapes, any ``dim`` and ``n`` (pad/truncate),
      because the transform is applied row by row along the last axis.
    - The FFT length must be a power of two (radix-2 BFP).
    - Output dtype is ``complex64``: PyTorch has no complex-FP8 dtype, and
      ``complex64`` matches the BF16 path. The *values* carry FP8 E4M3
      precision (~21 dB SQNR), the container is full precision.
    """
    import numpy as np

    from lowp_fft.bfp_fft import BFPFFT

    if norm not in _NORM_MODES:
        raise ValueError(
            f"norm='{norm}' is not valid; choose one of {_NORM_MODES}"
        )

    n_fft = int(n) if n is not None else int(input_complex.size(dim))
    if n_fft <= 0:
        raise ValueError(f"FFT size must be positive, got {n_fft}")
    if n_fft & (n_fft - 1):
        raise ValueError(
            f"precision='fp8' (block floating-point, radix-2) requires a "
            f"power-of-two FFT length, got n={n_fft}. "
            f"Use precision='fp16' or 'bf16' for other sizes."
        )

    device = input_complex.device
    x = input_complex.movedim(dim, -1).contiguous()
    arr = np.asarray(x.detach().cpu().numpy(), dtype=np.complex128)

    if arr.shape[-1] > n_fft:
        arr = arr[..., :n_fft]
    elif arr.shape[-1] < n_fft:
        pad = [(0, 0)] * (arr.ndim - 1) + [(0, n_fft - arr.shape[-1])]
        arr = np.pad(arr, pad)

    batch_shape = arr.shape[:-1]
    flat = arr.reshape(-1, n_fft)
    bfp = BFPFFT(n_fft)
    fn = bfp.forward if direction == "forward" else bfp.inverse
    out = np.empty_like(flat)
    for row in range(flat.shape[0]):
        out[row] = fn(flat[row])

    result = torch.from_numpy(out.reshape(*batch_shape, n_fft))
    result = result.to(torch.complex64).to(device).movedim(-1, dim)

    # BFP forward is unnormalised, BFP inverse already divides by N.
    scale = float(n_fft)
    if direction == "forward":
        if norm == "ortho":
            result = result / math.sqrt(scale)
        elif norm == "forward":
            result = result / scale
    else:
        if norm == "ortho":
            result = result * math.sqrt(scale)
        elif norm == "forward":
            result = result * scale
    return result


def fft(
    input: torch.Tensor,
    n: Optional[int] = None,
    dim: int = -1,
    norm: str = "backward",
    *,
    precision: Optional[str] = None,
) -> torch.Tensor:
    """1D FFT with optional low-precision execution.

    Precision modes:
        - ``"fp32"`` (default): Standard torch.fft.fft in complex64.
        - ``"fp16"``: cuFFT Xt API via CUDA C++ extension (complex32 in,
          complex32 out).
        - ``"bf16"``: cuFFT BF16 via CUDA C++ extension. Requires Ampere+
          (sm_80+); Volta and CPU fall back to FP32 compute + BF16 truncate.
          Returns complex64.
        - ``"fp8"``: Custom Block Floating-Point (BFP) FFT (FP8 E4M3,
          ~21 dB SQNR). Runs the NumPy prototype on the CPU; supports batch
          shapes, ``n`` and ``dim``, but the FFT length must be a power of
          two. Returns complex64 (PyTorch has no complex-FP8 dtype).

    Args:
        input: Input tensor. Complex tensors are used as-is; a real tensor
            with last dim == 2 is read as interleaved (real, imag) pairs;
            any other real tensor is promoted to complex64 (zero imaginary
            part), matching ``torch.fft``.
        n: FFT size (pads with zeros / truncates if != input size along dim).
        dim: Dimension along which to compute FFT.
        norm: Normalization mode ("forward", "backward", "ortho").
        precision: "fp32", "fp16", "bf16", or "fp8". None means "fp32".

    Returns:
        Complex tensor: complex32 for FP16, complex64 otherwise.
    """
    input_complex = _maybe_complex(input)

    if precision is None or precision == "fp32":
        if input_complex.dtype not in (torch.complex64, torch.complex128):
            input_complex = input_complex.to(torch.complex64)
        return torch.fft.fft(input_complex, n=n, dim=dim, norm=norm)

    if precision == "fp16":
        return _fp16_fft_impl(input_complex, n, dim, norm, "forward")

    if precision == "bf16":
        return _bf16_fft_impl(input_complex, n, dim, norm, "forward")

    if precision == "fp8":
        return _fp8_fft_impl(input_complex, n, dim, norm, "forward")

    raise ValueError(
        f"Unknown precision '{precision}'. Choose 'fp32', 'fp16', 'bf16', or 'fp8'."
    )


def ifft(
    input: torch.Tensor,
    n: Optional[int] = None,
    dim: int = -1,
    norm: str = "backward",
    *,
    precision: Optional[str] = None,
) -> torch.Tensor:
    """1D inverse FFT. See :func:`fft` for parameter details."""
    input_complex = _maybe_complex(input)

    if precision is None or precision == "fp32":
        if input_complex.dtype not in (torch.complex64, torch.complex128):
            input_complex = input_complex.to(torch.complex64)
        return torch.fft.ifft(input_complex, n=n, dim=dim, norm=norm)

    if precision == "fp16":
        return _fp16_fft_impl(input_complex, n, dim, norm, "inverse")

    if precision == "bf16":
        return _bf16_fft_impl(input_complex, n, dim, norm, "inverse")

    if precision == "fp8":
        return _fp8_fft_impl(input_complex, n, dim, norm, "inverse")

    raise ValueError(f"Unknown precision '{precision}'.")


__all__ = ["fft", "ifft"]
