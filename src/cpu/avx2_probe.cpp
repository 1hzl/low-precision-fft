#include <immintrin.h>
#include <cstdio>

int main() {
#if defined(__AVX2__)
    const int avx2 = 1;
#else
    const int avx2 = 0;
#endif
#if defined(__F16C__)
    const int f16c = 1;
#else
    const int f16c = 0;
#endif
#if defined(__FMA__)
    const int fma = 1;
#else
    const int fma = 0;
#endif
    printf("built with: avx2=%d f16c=%d fma=%d\n", avx2, f16c, fma);

    __m128i h = _mm_setr_epi16(0x3C00, 0xC000, 0x7BFF, 0x0001, 0x3555, 0xBC00, 0x0000, 0x7C00);
    __m256 f = _mm256_cvtph_ps(h);
    float out[8];
    _mm256_storeu_ps(out, f);
    printf("half->float:");
    for (int i = 0; i < 8; i++) printf(" %.6g", out[i]);
    printf("\n");

    __m128i back = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
    unsigned short hb[8];
    _mm_storeu_si128((__m128i*)hb, back);
    printf("float->half:");
    for (int i = 0; i < 8; i++) printf(" 0x%04X", hb[i]);
    printf("\n");

    __m256 a = _mm256_set1_ps(3.0f), b = _mm256_set1_ps(5.0f), c = _mm256_set1_ps(7.0f);
    float r[8];
    _mm256_storeu_ps(r, _mm256_fmadd_ps(a, b, c));
    printf("fma(3*5+7) = %.1f\n", r[0]);
    return 0;
}
