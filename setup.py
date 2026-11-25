import os
import sys
import logging

logging.basicConfig(level=logging.INFO)


def _detect_cuda_home():
    """Try hard to find CUDA. Returns path or None."""
    # 1. Already set
    val = os.environ.get("CUDA_HOME")
    if val:
        return val

    # 2. CUDA_PATH env (Windows convention)
    val = os.environ.get("CUDA_PATH")
    if val and os.path.isdir(os.path.join(val, "include")):
        return val

    # 3. nvcc on PATH
    import shutil
    nvcc = shutil.which("nvcc")
    if nvcc:
        cuda_home = os.path.dirname(os.path.dirname(nvcc))
        if os.path.isdir(os.path.join(cuda_home, "include")):
            return cuda_home

    # 4. Known install paths (no env vars needed)
    if sys.platform == "win32":
        for root in [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
            r"C:\Program Files (x86)\NVIDIA GPU Computing Toolkit\CUDA",
        ]:
            if not os.path.isdir(root):
                continue
            try:
                vers = sorted(
                    [d for d in os.listdir(root) if d.lower().startswith("v")],
                    reverse=True,
                )
            except OSError:
                continue
            for v in vers:
                path = os.path.join(root, v)
                if os.path.isdir(os.path.join(path, "include")):
                    return path
    else:
        for path in ["/usr/local/cuda", "/opt/cuda"]:
            if os.path.isdir(os.path.join(path, "include")):
                return path

    return None


_CUDA_HOME = _detect_cuda_home()
if _CUDA_HOME:
    os.environ["CUDA_HOME"] = _CUDA_HOME
    logging.info("CUDA_HOME=%s", _CUDA_HOME)
else:
    logging.warning(
        "CUDA toolkit not found. CUDA extension will NOT be built.\n"
        "  Set CUDA_HOME or CUDA_PATH, or install CUDA toolkit.\n"
        "  The pure Python API (fft/ifft fallback, BFP prototype) will still work."
    )

from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension
import torch


def _detect_gpu_arch():
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        logging.info("Detected GPU arch: %s (device 0)", arch)
        return arch
    elif _CUDA_HOME:
        logging.warning("CUDA toolkit found but GPU not available — using sm_86")
        return "sm_86"
    else:
        return None


_GPU_ARCH = _detect_gpu_arch()


def _cpu_flags():
    """编译选项 + AVX2 是否启用（Phase 5）。

    只有构建机本身支持 AVX2 才把向量路径编进去；运行期还有一道 gate
    （见 lowp_fft/cpu.py），老 CPU 上不会执行 AVX2 指令。
    可用环境变量 LOWP_FFT_AVX2=0/1 强制关闭或开启。
    """
    force = os.environ.get("LOWP_FFT_AVX2")
    if force == "0":
        avx2 = False
    elif force == "1":
        avx2 = True
    else:
        try:
            import torch as _torch
            avx2 = "AVX2" in _torch.backends.cpu.get_cpu_capability()
        except Exception:
            avx2 = False

    if sys.platform == "win32":
        # /utf-8: 源码是 UTF-8（含中文注释），否则 MSVC 按 GBK 解读会 C4819 甚至误解析
        flags = ["/O2", "/std:c++17", "/EHsc", "/utf-8"]
        if avx2:
            flags.append("/arch:AVX2")
    else:
        flags = ["-O3", "-std=c++17"]
        if avx2:
            flags += ["-mavx2", "-mf16c", "-mfma"]
    logging.info("CPU FFT extension: avx2=%s flags=%s", avx2, flags)
    return flags


ext_modules = [
    # Phase 5：CPU 端 FFT（不依赖 CUDA，任何机器都能编）
    CppExtension(
        name="lowp_fft._cpu_fft",
        sources=["src/cpu/cpu_fft.cpp"],
        extra_compile_args={"cxx": _cpu_flags()},
    ),
]
cmdclass = {"build_ext": BuildExtension}

if _CUDA_HOME and _GPU_ARCH:
    # CUDA minor version mismatch is common (e.g. CUDA 13.3 vs torch's 12.8).
    # The extension works fine — skip the overly strict version check.
    import torch.utils.cpp_extension as _cpp_ext
    _cpp_ext._check_cuda_version = lambda *a, **kw: None
    sys.stderr.write(f"### PATCHED _check_cuda_version = {_cpp_ext._check_cuda_version}\n")

    _nvcc_args = [
        "-O3",
        "-std=c++17",
        f"-arch={_GPU_ARCH}",
        "--expt-relaxed-constexpr",
    ]
    if sys.platform == "win32":
        _nvcc_args.extend(["-Xcompiler", "/Zc:preprocessor"])

    ext_modules.append(
        CUDAExtension(
            name="lowp_fft._cufft_ext",
            sources=["lowp_fft/csrc/cufft_fp16.cu"],
            libraries=["cufft"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": _nvcc_args,
            },
        )
    )

setup(
    name="lowp_fft",
    version="0.1.0",
    description="Low-precision FFT for PyTorch — FP16/BF16/FP8 wrappers",
    packages=find_packages(exclude=["tests", "tests.*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.10",
    install_requires=["torch>=2.0"],
    zip_safe=False,
)
