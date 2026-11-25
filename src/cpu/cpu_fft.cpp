// cpu_fft.cpp — CPU 版低精度 FFT 内核（Phase 5）
//
// 设计（见 docs/cpu-simd-fft-survey.md 的 D1–D4）：
//   * 计算始终在 float32；FP16 只作为存储格式（"FP16 storage + FP32 compute"）。
//   * 迭代 radix-2 DIT + 显式 bit-reversal；交错复数布局（re,im,re,im...）。
//   * AVX2 路径一次处理 4 个复数（8 个 float），用 moveldup/movehdup/fmaddsub
//     完成复数乘法，无需 shuffle 数据布局；旋转因子按 stage 连续存放，可直接向量加载。
//   * 旋转因子按 n 缓存（plan），每级一段连续的 exp(-2πik/(2·step))。
//   * batch 维用 std::thread 并行；未编译 AVX2 时退化为标量实现。
//
// 暴露给 Python 的接口只收裸指针，不依赖 ATen / NumPy：
//   fft_c2c_f32(ptr, n, batch, inverse)
//   fft_c2c_f16(ptr, n, batch, inverse)
//   simd_width() / num_threads()
//
// 变换不做归一化（与 PFFFT/cuFFT 一致），缩放由 Python 侧按 norm 处理。

#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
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

constexpr int64_t kMaxBatch = int64_t(1) << 24;
constexpr int kMaxThreads = 32;

// ── 每个 n 一份 plan：每级一段连续的旋转因子 ────────────────────────
struct Plan {
    int n = 0;
    // stage_tw[s] 指向 step = 2^s 这级的 2*step 个 float（re,im,re,im...）
    std::vector<float> stage_tw;
    std::vector<size_t> offset;  // offset[s] = 该级在 stage_tw 中的起始下标
};

std::shared_ptr<const Plan> make_plan(int n) {
    auto plan = std::make_shared<Plan>();
    plan->n = n;
    plan->offset.push_back(0);
    size_t cursor = 0;
    for (int step = 1; step < n; step <<= 1) {
        const double base = -M_PI / step;  // -2π/(2·step)
        for (int k = 0; k < step; ++k) {
            const double a = base * k;
            plan->stage_tw.push_back(static_cast<float>(std::cos(a)));
            plan->stage_tw.push_back(static_cast<float>(std::sin(a)));
        }
        cursor += static_cast<size_t>(2) * step;
        plan->offset.push_back(cursor);
    }
    return plan;
}

std::shared_ptr<const Plan> get_plan(int n) {
    static std::mutex mtx;
    static std::unordered_map<int, std::shared_ptr<const Plan>> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    auto plan = make_plan(n);
    cache.emplace(n, plan);
    return plan;
}

// ── 位反转置换 ───────────────────────────────────────────────────────
inline void bit_reverse(float* x, int n) {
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

inline void butterfly(float* x, int i, int j, float wr, float wi) {
    const float br = x[2 * j], bi = x[2 * j + 1];
    const float tr = wr * br - wi * bi;
    const float ti = wr * bi + wi * br;
    const float ar = x[2 * i], ai = x[2 * i + 1];
    x[2 * i] = ar + tr;
    x[2 * i + 1] = ai + ti;
    x[2 * j] = ar - tr;
    x[2 * j + 1] = ai - ti;
}

void stage_scalar(float* x, int n, int step, const float* tw, float sign) {
    const int jump = step << 1;
    for (int g = 0; g < n; g += jump) {
        for (int k = 0; k < step; ++k) {
            butterfly(x, g + k, g + k + step, tw[2 * k], tw[2 * k + 1] * sign);
        }
    }
}

#if defined(__AVX2__)
void stage_avx2(float* x, int n, int step, const float* tw, float sign) {
    const int jump = step << 1;
    const __m256 vsign = _mm256_set1_ps(sign);
    for (int g = 0; g < n; g += jump) {
        int k = 0;
        for (; k + 4 <= step; k += 4) {
            const int i = g + k;
            const int j = i + step;
            __m256 a = _mm256_loadu_ps(x + 2 * i);
            __m256 b = _mm256_loadu_ps(x + 2 * j);
            __m256 w = _mm256_loadu_ps(tw + 2 * k);          // 连续，无需 gather
            __m256 wr = _mm256_moveldup_ps(w);
            __m256 wi = _mm256_mul_ps(_mm256_movehdup_ps(w), vsign);
            __m256 bs = _mm256_shuffle_ps(b, b, _MM_SHUFFLE(2, 3, 0, 1));
            // even: wr*re - wi*im, odd: wr*im + wi*re
            __m256 t = _mm256_fmaddsub_ps(wr, b, _mm256_mul_ps(wi, bs));
            _mm256_storeu_ps(x + 2 * i, _mm256_add_ps(a, t));
            _mm256_storeu_ps(x + 2 * j, _mm256_sub_ps(a, t));
        }
        for (; k < step; ++k) {
            butterfly(x, g + k, g + k + step, tw[2 * k], tw[2 * k + 1] * sign);
        }
    }
}
#endif

void fft_row(float* x, int n, const Plan& plan, bool inverse) {
    if (n <= 1) return;
    bit_reverse(x, n);
    const float sign = inverse ? -1.0f : 1.0f;
    int s = 0;
    for (int step = 1; step < n; step <<= 1, ++s) {
        const float* tw = plan.stage_tw.data() + plan.offset[s];
#if defined(__AVX2__)
        if (step >= 4)
            stage_avx2(x, n, step, tw, sign);
        else
            stage_scalar(x, n, step, tw, sign);
#else
        stage_scalar(x, n, step, tw, sign);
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
    return uint16_t(sign | (exp << 10) | m);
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

// ── 批量执行 ────────────────────────────────────────────────────────
void check_args(int64_t n, int64_t batch) {
    if (n < 1) throw std::invalid_argument("n must be >= 1");
    if (n & (n - 1)) throw std::invalid_argument("n must be a power of two");
    if (batch < 1 || batch > kMaxBatch)
        throw std::invalid_argument("batch out of range");
}

// 线程数默认 1：每次调用都新建 std::thread 的开销（~15us/线程）远大于单行 FFT
// 本身，batch=8 时反而慢一个数量级。设 LOWP_FFT_THREADS=N 可开启（等持久线程池
// 做好后再默认打开，见 ISSUES N8）。
int configured_threads() {
    static const int v = [] {
        const char* s = std::getenv("LOWP_FFT_THREADS");
        int t = s ? std::atoi(s) : 1;
        if (t < 1) t = 1;
        if (t > kMaxThreads) t = kMaxThreads;
        return t;
    }();
    return v;
}

inline int thread_count(int64_t batch) {
    return int(std::min<int64_t>(batch, configured_threads()));
}

void run_parallel(int64_t batch, int nthreads, const std::function<void(int64_t, int64_t)>& fn) {
    if (nthreads <= 1) {
        fn(0, batch);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(size_t(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            const int64_t per = batch / nthreads;
            const int64_t begin = per * t;
            const int64_t end = (t == nthreads - 1) ? batch : begin + per;
            fn(begin, end);
        });
    }
    for (auto& th : pool) th.join();
}

void fft_c2c_f32(uintptr_t ptr, int64_t n, int64_t batch, bool inverse) {
    check_args(n, batch);
    float* base = reinterpret_cast<float*>(ptr);
    if (base == nullptr) throw std::invalid_argument("null pointer");

    const auto plan = get_plan(int(n));
    const int nn = int(n);
    py::gil_scoped_release release;  // 计算期间不持有 GIL（线程池需要）

    run_parallel(batch, thread_count(batch), [&](int64_t begin, int64_t end) {
        for (int64_t b = begin; b < end; ++b)
            fft_row(base + b * 2 * nn, nn, *plan, inverse);
    });
}

void fft_c2c_f16(uintptr_t ptr, int64_t n, int64_t batch, bool inverse) {
    check_args(n, batch);
    uint16_t* base = reinterpret_cast<uint16_t*>(ptr);
    if (base == nullptr) throw std::invalid_argument("null pointer");

    const auto plan = get_plan(int(n));
    const int nn = int(n);
    const int64_t count = 2 * n;
    py::gil_scoped_release release;

    run_parallel(batch, thread_count(batch), [&](int64_t begin, int64_t end) {
        std::vector<float> scratch(static_cast<size_t>(count));
        for (int64_t b = begin; b < end; ++b) {
            uint16_t* row = base + b * count;
            expand_half(row, scratch.data(), count);
            fft_row(scratch.data(), nn, *plan, inverse);
            compress_half(scratch.data(), row, count);
        }
    });
}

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
    m.def("num_threads", []() {
        unsigned hw = std::thread::hardware_concurrency();
        return int(hw == 0 ? 1 : std::min<unsigned>(hw, unsigned(kMaxThreads)));
    });
}
