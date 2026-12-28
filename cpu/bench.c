/* cpubench: the same few loops, built for x86-64 and for arm64 from this one
 * file, to see what running translated x86-64 code costs on a machine.
 *
 * Usage: cpubench
 * One line per loop: "bench cpu <loop> (<architecture>): <ms>, check <value>".
 * The check values are the same on every machine and architecture, except
 * the float ones, which may differ in their last digits.
 * Plain C, no assembly; the AVX2 loop exists only in the x86-64 build.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#define ARCH "x86_64"
#elif defined(__aarch64__)
#define ARCH "arm64"
#else
#define ARCH "other"
#endif

#define ROUNDS 3

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

/* Read at the start of each loop: 0, but the compiler cannot know it, so it can
 * neither work a loop out ahead of time nor move it out of the timing. */
static volatile uint64_t unknown_zero;

static uint64_t next(uint64_t *x) {
    *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17;
    return *x;
}

/* Integer work that stays in registers. */
static uint64_t loop_integers(void) {
    uint64_t x = 88172645463325252ull ^ unknown_zero, sum = 0;
    for (uint32_t i = 0; i < 200000000u; i++) sum += next(&x) >> 3;
    return sum;
}

/* Branches a predictor cannot learn, and calls through a pointer. */
static int by_value(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}
static uint32_t *numbers;
static uint64_t loop_sort(void) {
    const size_t n = 2000000;
    uint64_t x = 1234567;
    for (size_t i = 0; i < n; i++) numbers[i] = (uint32_t)next(&x);
    qsort(numbers, n, sizeof *numbers, by_value);
    return (uint64_t)numbers[n / 2] + numbers[n / 3];
}

/* Memory: a walk no cache can follow, then plain copies. */
static uint32_t *links;
#define LINKS (16u << 20) /* 64 MiB of 4-byte links */
/* The table through a pointer the compiler must read each time: it then cannot
 * take the walk for something it may work out once (one compiler did, and the
 * walk took no time). */
static uint32_t *volatile links_seen;
__attribute__((noinline)) static uint64_t loop_walk(void) {
    const uint32_t *table = links_seen;
    uint32_t at = (uint32_t)unknown_zero;
    for (uint32_t i = 0; i < 8000000u; i++) at = table[at];
    return at;
}
static uint8_t *from, *to;
#define COPY (64u << 20)
static uint64_t loop_copy(void) {
    for (int i = 0; i < 16; i++) { memcpy(to, from, COPY); from[i * 4096] ^= 1; }
    return to[12345] + to[COPY - 1];
}

/* Floats, as the compiler writes them for this architecture. */
static float *left, *right;
#define FLOATS (4u << 20)
static uint64_t loop_floats(void) {
    double sum = 0;
    for (int pass = 0; pass < 12; pass++)
        for (uint32_t i = 0; i < FLOATS; i++) sum += sqrt((double)left[i] * right[i] + 1.0);
    return (uint64_t)sum;
}

#if defined(__x86_64__)
/* The same products with AVX2 and FMA, as a game built for them has. */
__attribute__((target("avx2,fma"))) static uint64_t loop_avx2(void) {
    __m256 sum = _mm256_setzero_ps();
    for (int pass = 0; pass < 48; pass++)
        for (uint32_t i = 0; i < FLOATS; i += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(left + i), _mm256_loadu_ps(right + i), sum);
    float parts[8];
    _mm256_storeu_ps(parts, sum);
    double total = 0;
    for (int i = 0; i < 8; i++) total += parts[i];
    return (uint64_t)total;
}
static int has_avx2_fma(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !((c >> 12) & 1) || !((c >> 28) & 1)) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b >> 5) & 1;
}
#endif

static void timed(const char *name, uint64_t (*loop)(void)) {
    double best = 0;
    uint64_t check = 0;
    for (int r = 0; r < ROUNDS; r++) {
        double t = now_ms();
        check = loop();
        t = now_ms() - t;
        if (r == 0 || t < best) best = t;
    }
    printf("bench cpu %s (%s): %.1f ms, check %llu\n", name, ARCH, best, (unsigned long long)check);
    fflush(stdout);
}

int main(void) {
    numbers = malloc(2000000 * sizeof *numbers);
    links = malloc((size_t)LINKS * sizeof *links);
    from = malloc(COPY); to = malloc(COPY);
    left = malloc(FLOATS * sizeof *left); right = malloc(FLOATS * sizeof *right);
    if (!numbers || !links || !from || !to || !left || !right) { printf("bench cpu: SKIP no memory\n"); return 0; }
    /* One cycle through every link, in an order with no pattern. */
    uint64_t x = 42;
    for (uint32_t i = 0; i < LINKS; i++) links[i] = i;
    for (uint32_t i = LINKS - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(next(&x) % i), swap = links[i];
        links[i] = links[j]; links[j] = swap;
    }
    memset(from, 7, COPY); memset(to, 0, COPY);
    for (uint32_t i = 0; i < FLOATS; i++) { left[i] = (float)(i % 1000) * 0.001f; right[i] = (float)(i % 777) * 0.002f; }

    links_seen = links;
    timed("integers", loop_integers);
    timed("sort", loop_sort);
    timed("memory_walk", loop_walk);
    timed("memory_copy", loop_copy);
    timed("floats", loop_floats);
#if defined(__x86_64__)
    /* A translator may run these instructions without saying so in cpuid: then
     * run them anyway, unless BENCH_AVX=0 (an illegal instruction ends the program
     * here, after every other line). */
    const char *asked = getenv("BENCH_AVX");
    if (has_avx2_fma() || (asked && asked[0] == '1')) timed(has_avx2_fma() ? "avx2_fma" : "avx2_fma_not_announced", loop_avx2);
    else printf("bench cpu avx2_fma (%s): SKIP not offered (BENCH_AVX=1 runs it anyway)\n", ARCH);
#endif
    return 0;
}
