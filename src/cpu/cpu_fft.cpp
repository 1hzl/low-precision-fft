// cpu_fft.cpp — CPU 版低精度 FFT 内核（Phase 5 第一版）
//
// 设计（见 docs/cpu-simd-fft-survey.md 的 D1–D4）：
//   * 计算始终在 float32；FP16 只作为存储格式（"FP16 storage + FP32 compute"）。
//   * 迭代 radix-2 DIT + 显式 bit-reversal；交错复数布局（re,im,re,im...）。
//   * AVX2 路径一次处理 4 个复数（8 个 float），用 moveldup/movehdup/fmaddsub
//     完成复数乘法，无需 shuffle 数据布局。
//   * 未编译 AVX2 时自动退回标量实现（PROJECT-RULES 要求有 fallback）。
//
// 暴露给 Python 的接口只收裸指针，不依赖 ATen / NumPy，避免 ABI 与头文件开销：
//   fft_c2c_f32(ptr, n, batch, inverse)   原地变换 float32 交错复数
//   fft_c2c_f16(ptr, n, batch, inverse)   原地变换 float16 交错复数
//   simd_width()                          8=AVX2 构建，1=标量
//
// 变换不做归一化（与 PFFFT/cuFFT 一致），缩放由 Python 侧按 norm 处理。

#include <pybind11/pybind11.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace py = pybind11;

namespace {

constexpr int kMaxBatch = 1 << 20;

// ── 旋转因子缓存（按 n 缓存，跨调用复用） ───────────────────────────
using Twiddle = std::shared_ptr<const std::vector<float>>;

Twiddle get_twiddles(int n) {
    static std::mutex mtx;
    static std::unordered_map<int, Twiddle> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;

    auto table = std::make_shared<std::vector<float>>(size_t(2) * (n / 2));
    for (int k = 0; k < n / 2; ++k) {
        const double a = -2.0 * M_PI * k / n;
        (*table)[2 * k + 0] = static_cast<float>(std::cos(a));
        (*table)[2 * k + 1] = static_cast<float>(std::sin(a));
    }
    cache.emplace(n, table);
    return table;
}

// ── 位反转置换 ───────────────────────────────────────────────────────
void bit_reverse(float* x, int n) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(x[2 * i], x[2 * j]);
            std::swap(x[2 * i + 1], x[2 * j + 1]);
        }
    }
}

// ── 标量蝶形（step < 4 的阶段，以及无 AVX2 时的全部阶段） ───────────
void stage_scalar(float* x, int n, int step, int stride, const float* tw,
                  float sign) {
    const int jump = step << 1;
    for (int g = 0; g < n; g += jump) {
        for (int k = 0; k < step; ++k) {
            const int i = g + k;
            const int j = i + step;
            const float* w = tw + 2 * k * stride;
            const float wr = w[0];
            const float wi = w[1] * sign;
            const float br = x[2 * j], bi = x[2 * j + 1];
            const float tr = wr * br - wi * bi;
            const float ti = wr * bi + wi * br;
            const float ar = x[2 * i], ai = x[2 * i + 1];
            x[2 * i] = ar + tr;
            x[2 * i + 1] = ai + ti;
            x[2 * j] = ar - tr;
            x[2 * j + 1] = ai - ti;
        }
    }
}

#if defined(__AVX2__)
// 4 个复数一组的蝶形：w * b，然后 a±t
void stage_avx2(float* x, int n, int step, int stride, const float* tw,
                float sign) {
    const int jump = step << 1;
    for (int g = 0; g < n; g += jump) {
        int k = 0;
        for (; k + 4 <= step; k += 4) {
            // 旋转因子不是连续的（步长 stride），先装进栈上缓冲再向量加载
            alignas(32) float wb[8];
            const float* w0 = tw + 2 * (k + 0) * stride;
            const float* w1 = tw + 2 * (k + 1) * stride;
            const float* w2 = tw + 2 * (k + 2) * stride;
            const float* w3 = tw + 2 * (k + 3) * stride;
            wb[0] = w0[0]; wb[1] = w0[1] * sign;
            wb[2] = w1[0]; wb[3] = w1[1] * sign;
            wb[4] = w2[0]; wb[5] = w2[1] * sign;
            wb[6] = w3[0]; wb[7] = w3[1] * sign;

            const int i = g + k;
            const int j = i + step;
            __m256 a = _mm256_loadu_ps(x + 2 * i);
            __m256 b = _mm256_loadu_ps(x + 2 * j);
            __m256 w = _mm256_load_ps(wb);
            __m256 wr = _mm256_moveldup_ps(w);  // (wr,wr,wr,wr,...)
            __m256 wi = _mm256_movehdup_ps(w);  // (wi,wi,wi,wi,...)
            __m256 bs = _mm256_shuffle_ps(b, b, _MM_SHUFFLE(2, 3, 0, 1));
            // even: wr*re - wi*im, odd: wr*im + wi*re
            __m256 t = _mm256_fmaddsub_ps(wr, b, _mm256_mul_ps(wi, bs));
            _mm256_storeu_ps(x + 2 * i, _mm256_add_ps(a, t));
            _mm256_storeu_ps(x + 2 * j, _mm256_sub_ps(a, t));
        }
        // 尾部不足 4 个复数，走标量
        for (; k < step; ++k) {
            const int i = g + k;
            const int j = i + step;
            const float* w = tw + 2 * k * stride;
            const float wr = w[0];
            const float wi = w[1] * sign;
            const float br = x[2 * j], bi = x[2 * j + 1];
            const float tr = wr * br - wi * bi;
            const float ti = wr * bi + wi * br;
            const float ar = x[2 * i], ai = x[2 * i + 1];
            x[2 * i] = ar + tr;
            x[2 * i + 1] = ai + ti;
            x[2 * j] = ar - tr;
            x[2 * j + 1] = ai - ti;
        }
    }
}
#endif

// ── float32 原地 FFT（单行） ────────────────────────────────────────
void fft_row_f32(float* x, int n, bool inverse) {
    if (n <= 1) return;
    const Twiddle tw = get_twiddles(n);
    const float* t = tw->data();
    // 表里存的是前向因子 exp(-2πik/n)；逆变换把虚部取反即可（共轭）。
    const float sign = inverse ? -1.0f : 1.0f;

    bit_reverse(x, n);

    for (int step = 1; step < n; step <<= 1) {
        const int stride = n / (step << 1);
#if defined(__AVX2__)
        if (step >= 4)
            stage_avx2(x, n, step, stride, t, sign);
        else
            stage_scalar(x, n, step, stride, t, sign);
#else
        stage_scalar(x, n, step, stride, t, sign);
#endif
    }
}

// ── FP16 存储的展开 / 压缩 ──────────────────────────────────────────
inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // subnormal
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);  // inf / nan
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t float_to_half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp >= 31) return uint16_t(sign | 0x7C00u);   // overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);          // underflow -> 0
        mant |= 0x800000u;
        const int shift = 14 - exp;                    // 14..24
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) ++m;           // round half up
        return uint16_t(sign | m);
    }
    uint32_t m = mant >> 13;
    if (mant & 0x1000u) ++m;                           // round half up
    return uint16_t(sign | (uint32_t(exp) << 10) | m);
}

void expand_half(const uint16_t* src, float* dst, int64_t count) {
    int64_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= count; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < count; ++i) dst[i] = half_to_float(src[i]);
}

void compress_half(const float* src, uint16_t* dst, int64_t count) {
    int64_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= count; i += 8) {
        const __m256 f = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < count; ++i) dst[i] = float_to_half(src[i]);
}

// ── 批量入口 ────────────────────────────────────────────────────────
void check_args(int64_t n, int64_t batch) {
    if (n < 1) throw std::invalid_argument("n must be >= 1");
    if (n & (n - 1)) throw std::invalid_argument("n must be a power of two");
    if (batch < 1 || batch > kMaxBatch)
        throw std::invalid_argument("batch out of range");
}

void fft_c2c_f32(uintptr_t ptr, int64_t n, int64_t batch, bool inverse) {
    check_args(n, batch);
    float* base = reinterpret_cast<float*>(ptr);
    if (base == nullptr) throw std::invalid_argument("null pointer");
    for (int64_t b = 0; b < batch; ++b)
        fft_row_f32(base + b * 2 * n, static_cast<int>(n), inverse);
}

void fft_c2c_f16(uintptr_t ptr, int64_t n, int64_t batch, bool inverse) {
    check_args(n, batch);
    uint16_t* base = reinterpret_cast<uint16_t*>(ptr);
    if (base == nullptr) throw std::invalid_argument("null pointer");

    const int64_t count = 2 * n;
    std::vector<float> scratch(static_cast<size_t>(count));
    for (int64_t b = 0; b < batch; ++b) {
        uint16_t* row = base + b * count;
        expand_half(row, scratch.data(), count);
        fft_row_f32(scratch.data(), static_cast<int>(n), inverse);
        compress_half(scratch.data(), row, count);
    }
}

}  // namespace

namespace {

int simd_width_impl() {
#if defined(__AVX2__)
    return 8;
#else
    return 1;
#endif
}

}  // namespace

PYBIND11_MODULE(_cpu_fft, m) {
    m.doc() = "CPU FFT kernels (Phase 5): FP32 compute, FP16 storage";
    m.def("fft_c2c_f32", &fft_c2c_f32, py::arg("ptr"), py::arg("n"),
          py::arg("batch"), py::arg("inverse"),
          "In-place batched 1D C2C FFT on float32 interleaved complex data");
    m.def("fft_c2c_f16", &fft_c2c_f16, py::arg("ptr"), py::arg("n"),
          py::arg("batch"), py::arg("inverse"),
          "In-place batched 1D C2C FFT on float16 interleaved complex data");
    m.def("simd_width", &simd_width_impl);
}
