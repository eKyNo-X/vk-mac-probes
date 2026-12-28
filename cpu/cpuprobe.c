/* cpuprobe: what an x86-64 process can rely on, natively or under a
 * translator such as Rosetta 2.
 *
 *   id       processor, page sizes, CPUID
 *   avx      AVX2, FMA, BMI, F16C... run and checked
 *   amd      instructions only some AMD processors have: do they run, and if
 *            not, can a SIGILL handler do their work and resume
 *   fault    stores that hit a write-protected page: plain, AVX, masked,
 *            half-float, string. Can the handler unprotect and resume
 *   protect  what protecting memory costs, and at which grain
 *   code     instructions rewritten after they ran: in place, after a change of
 *            protection, and from the handler of the fault they made. A runtime
 *            that patches foreign code while it runs needs all three
 *
 * Usage: cpuprobe [group...]   (no argument: every group)
 * One line per case: "CASE group.name: OK|WRONG|INFO|SKIP details", or
 * "-> HANG" / "-> CRASH" when the case did not come back.
 * Portable POSIX; the same file builds on Linux and macOS.
 */
#include "common.h"

#include <cpuid.h>
#include <sys/utsname.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if !defined(__x86_64__)
#error "cpuprobe is an x86-64 program: build it with -arch x86_64 on a Mac"
#endif

#define PAGE 16384u /* the page of Apple processors; a multiple of the 4096 of the others */

/* The rest of the program is built for a plain x86-64, so that it starts
 * anywhere; only the functions that try newer instructions are built for them. */
#define NEWER __attribute__((target("avx2,fma,bmi,bmi2,f16c,lzcnt,popcnt,movbe"), noinline))

/* ---- id ---- */

static void group_id(void) {
    struct utsname u;
    if (uname(&u) == 0) printf("id system: %s %s %s\n", u.sysname, u.release, u.machine);
#if defined(__APPLE__)
    int translated = -1;
    size_t size = sizeof translated;
    if (sysctlbyname("sysctl.proc_translated", &translated, &size, NULL, 0) != 0) translated = -1;
    printf("id translated: %d\n", translated);
    char brand[128] = "";
    size = sizeof brand;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &size, NULL, 0) == 0) printf("id sysctl_brand: %s\n", brand);
#endif
    unsigned a, b, c, d, top, ext;
    __cpuid(0, top, b, c, d);
    char vendor[13];
    memcpy(vendor, &b, 4); memcpy(vendor + 4, &d, 4); memcpy(vendor + 8, &c, 4); vendor[12] = 0;
    printf("id cpuid_vendor: %s\n", vendor);
    __cpuid(0x80000000u, ext, b, c, d);
    if (ext >= 0x80000004u) {
        unsigned r[12];
        for (unsigned i = 0; i < 3; i++) __cpuid(0x80000002u + i, r[i * 4], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3]);
        char name[49];
        memcpy(name, r, 48); name[48] = 0;
        printf("id cpuid_brand: %s\n", name);
    }
    __cpuid(1, a, b, c, d);
    printf("id cpuid_1: eax %08x ebx %08x ecx %08x edx %08x\n", a, b, c, d);
    printf("id   sse4.2 %u popcnt %u movbe %u aes %u xsave %u osxsave %u avx %u f16c %u fma %u\n",
        (c >> 20) & 1, (c >> 23) & 1, (c >> 22) & 1, (c >> 25) & 1, (c >> 26) & 1, (c >> 27) & 1, (c >> 28) & 1, (c >> 29) & 1, (c >> 12) & 1);
    if ((c >> 27) & 1) {
        unsigned lo, hi;
        __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0u));
        printf("id xcr0: %08x%08x\n", hi, lo);
    }
    if (top >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        printf("id cpuid_7: eax %08x ebx %08x ecx %08x edx %08x\n", a, b, c, d);
        printf("id   fsgsbase %u bmi1 %u avx2 %u bmi2 %u erms %u avx512f %u clflushopt %u clwb %u sha %u\n",
            b & 1, (b >> 3) & 1, (b >> 5) & 1, (b >> 8) & 1, (b >> 9) & 1, (b >> 16) & 1, (b >> 23) & 1, (b >> 24) & 1, (b >> 29) & 1);
    }
    if (ext >= 0x80000001u) {
        __cpuid(0x80000001u, a, b, c, d);
        printf("id cpuid_80000001: ecx %08x edx %08x\n", c, d);
        printf("id   lzcnt %u sse4a %u prefetchw %u monitorx %u\n", (c >> 5) & 1, (c >> 6) & 1, (c >> 8) & 1, (c >> 29) & 1);
    }
    if (ext >= 0x80000008u) {
        __cpuid(0x80000008u, a, b, c, d);
        printf("id cpuid_80000008: ebx %08x\n", b);
        printf("id   clzero %u rdpru %u\n", b & 1, (b >> 4) & 1);
    }
    printf("id getpagesize: %d\n", getpagesize());
    printf("id sysconf_pagesize: %ld\n", sysconf(_SC_PAGESIZE));
    printf("id processors_online: %ld\n", sysconf(_SC_NPROCESSORS_ONLN));
    uintptr_t low = 0;
    for (int i = 0; i < 8; i++) low |= (uintptr_t)mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    printf("id mmap_4k_low_bits: 0x%lx (0 = every address was a multiple of 16384)\n", (unsigned long)(low & (PAGE - 1)));
}

/* ---- avx: instructions the program needs, run and checked ---- */

static sigjmp_buf escape;
static void jump_out(int sig, siginfo_t *si, void *ctx) { (void)si; (void)ctx; siglongjmp(escape, sig); }

NEWER static int t_avx2(void) {
    uint32_t a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, b[8] = { 10, 20, 30, 40, 50, 60, 70, 80 }, r[8] = { 0 };
    __asm__ volatile("vmovdqu (%0), %%ymm0\n vpaddd (%1), %%ymm0, %%ymm0\n vmovdqu %%ymm0, (%2)\n vzeroupper" : : "r"(a), "r"(b), "r"(r) : "xmm0", "memory");
    for (int i = 0; i < 8; i++) if (r[i] != a[i] + b[i]) return 0;
    return 1;
}
NEWER static int t_gather(void) {
    uint32_t table[16], index[8] = { 15, 3, 9, 0, 7, 12, 1, 5 }, r[8] = { 0 };
    for (uint32_t i = 0; i < 16; i++) table[i] = i * 1000 + 7;
    __asm__ volatile("vpcmpeqd %%ymm2, %%ymm2, %%ymm2\n vmovdqu (%1), %%ymm1\n vpgatherdd %%ymm2, (%0,%%ymm1,4), %%ymm0\n vmovdqu %%ymm0, (%2)\n vzeroupper"
        : : "r"(table), "r"(index), "r"(r) : "xmm0", "xmm1", "xmm2", "memory");
    for (int i = 0; i < 8; i++) if (r[i] != table[index[i]]) return 0;
    return 1;
}
NEWER static int t_fma(void) {
    double acc = 2.0, x = 3.0, y = 4.0, r = 0.0;
    __asm__ volatile("vmovsd (%0), %%xmm0\n vmovsd (%1), %%xmm1\n vfmadd231sd (%2), %%xmm1, %%xmm0\n vmovsd %%xmm0, (%3)" : : "r"(&acc), "r"(&x), "r"(&y), "r"(&r) : "xmm0", "xmm1", "memory");
    return r == 14.0;
}
NEWER static int t_f16c(void) {
    float in[4] = { 1.5f, -2.0f, 0.25f, 65504.0f }, out[4] = { 0 };
    uint16_t half[8] = { 0 };
    __asm__ volatile("vmovups (%0), %%xmm0\n vcvtps2ph $0, %%xmm0, %%xmm1\n vmovdqu %%xmm1, (%1)\n vcvtph2ps %%xmm1, %%xmm0\n vmovups %%xmm0, (%2)" : : "r"(in), "r"(half), "r"(out) : "xmm0", "xmm1", "memory");
    return half[0] == 0x3e00 && half[1] == 0xc000 && half[2] == 0x3400 && half[3] == 0x7bff && memcmp(in, out, sizeof in) == 0;
}
NEWER static int t_bmi2(void) {
    uint64_t r = 0, e = 0;
    __asm__ volatile("pdepq %2, %1, %0" : "=&r"(r) : "r"((uint64_t)0xf), "r"((uint64_t)0xf0f0));
    __asm__ volatile("pextq %2, %1, %0" : "=&r"(e) : "r"((uint64_t)0xabcd), "r"((uint64_t)0xf0f0));
    return r == 0xf0 && e == 0xac;
}
NEWER static int t_bmi1(void) {
    uint64_t r = 0, z = 0;
    __asm__ volatile("andnq %2, %1, %0" : "=&r"(r) : "r"((uint64_t)0xff00), "r"((uint64_t)0xffff));
    __asm__ volatile("tzcntq %1, %0" : "=&r"(z) : "r"((uint64_t)0x100));
    return r == 0xff && z == 8;
}
NEWER static int t_lzcnt(void) {
    uint64_t r = 0;
    __asm__ volatile("lzcntq %1, %0" : "=&r"(r) : "r"((uint64_t)1));
    return r == 63; /* a processor without it runs bsr and answers 0 */
}
NEWER static int t_popcnt(void) {
    uint64_t r = 0;
    __asm__ volatile("popcntq %1, %0" : "=&r"(r) : "r"((uint64_t)0xf00f00f));
    return r == 12;
}
NEWER static int t_movbe(void) {
    uint32_t in = 0x11223344, r = 0;
    __asm__ volatile("movbel (%1), %0" : "=&r"(r) : "r"(&in) : "memory");
    return r == 0x44332211;
}
static int t_avx512(void) {
    __asm__ volatile(".byte 0x62, 0xf1, 0x7d, 0x48, 0xfe, 0xc0" : : : "xmm0"); /* vpaddd zmm0, zmm0, zmm0 */
    return 1;
}

static void check(const char *name, int (*fn)(void), int needed) {
    printf("CASE avx.%s: ", name);
    fflush(stdout);
    int sig = sigsetjmp(escape, 1);
    if (sig == 0) {
        int ok = fn();
        printf("%s\n", ok ? "OK runs, result right" : "WRONG runs, result wrong");
    } else if (sig == SIGILL) {
        printf("%s\n", needed ? "WRONG illegal instruction" : "INFO illegal instruction (not needed)");
    } else {
        printf("WRONG signal %d\n", sig);
    }
}

static void group_avx(void) {
    on_signal(SIGILL, jump_out);
    on_signal(SIGSEGV, jump_out);
    on_signal(SIGBUS, jump_out);
    check("avx2", t_avx2, 1);
    check("gather", t_gather, 1);
    check("fma", t_fma, 1);
    check("f16c", t_f16c, 1);
    check("bmi1", t_bmi1, 1);
    check("bmi2", t_bmi2, 1);
    check("lzcnt", t_lzcnt, 1);
    check("popcnt", t_popcnt, 1);
    check("movbe", t_movbe, 1);
    check("avx512f", t_avx512, 0);
}

/* ---- amd: run, or be emulated from a SIGILL handler ---- */

enum emulation { EMU_SKIP, EMU_CLZERO, EMU_RDPRU, EMU_XMM0 };
static struct { const uint8_t *bytes; unsigned len; enum emulation how; volatile int hits; int address_given; } ill;
static const uint8_t handler_pattern[16] = { 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12 };

static void ill_handler(int sig, siginfo_t *si, void *ctx) {
    (void)sig;
    ucontext_t *uc = ctx;
    const uint8_t *rip = (const uint8_t *)(uintptr_t)CTX_RIP(uc);
    if (memcmp(rip, ill.bytes, ill.len) != 0) {
        static const char msg[] = "WRONG SIGILL, but the saved instruction pointer is not at the instruction\n";
        if (write(1, msg, sizeof msg - 1)) {}
        _exit(0);
    }
    ill.hits++;
    ill.address_given = si->si_addr == (void *)rip;
    switch (ill.how) {
    case EMU_CLZERO: memset((void *)(uintptr_t)(CTX_RAX(uc) & ~63ull), 0, 64); break;
    case EMU_RDPRU: CTX_RAX(uc) = 0x1234; CTX_RDX(uc) = 0x5678; break;
    case EMU_XMM0: memcpy(CTX_XMM0(uc), handler_pattern, 16); break;
    case EMU_SKIP: break;
    }
    CTX_RIP(uc) += ill.len;
}

static void expect_ill(const uint8_t *bytes, unsigned len, enum emulation how) {
    ill.bytes = bytes; ill.len = len; ill.how = how; ill.hits = 0;
    on_signal(SIGILL, ill_handler);
}

/* native_ok / emulated_ok: was the result the one the instruction, or the handler, must give. */
static void amd_report(int native_ok, int emulated_ok) {
    if (ill.hits == 0) printf("%s runs natively, result %s", native_ok ? "OK" : "WRONG", native_ok ? "right" : "wrong");
    else printf("%s SIGILL caught %d time(s), handler did the work and execution resumed, result %s%s", emulated_ok ? "OK" : "WRONG", ill.hits,
        emulated_ok ? "right" : "wrong", ill.address_given ? "" : " (si_addr is not the instruction)");
}

static void amd_clzero(void) {
    static uint8_t line[192] __attribute__((aligned(64)));
    static const uint8_t code[] = { 0x0f, 0x01, 0xfc };
    memset(line, 0x77, sizeof line);
    expect_ill(code, sizeof code, EMU_CLZERO);
    __asm__ volatile(".byte 0x0f, 0x01, 0xfc" : : "a"(line + 70) : "memory");
    int ok = line[63] == 0x77 && line[128] == 0x77;
    for (int i = 64; i < 128; i++) ok &= line[i] == 0;
    amd_report(ok, ok);
}
static void amd_rdpru(void) {
    static const uint8_t code[] = { 0x0f, 0x01, 0xfd };
    uint32_t lo = 0, hi = 0;
    expect_ill(code, sizeof code, EMU_RDPRU);
    __asm__ volatile(".byte 0x0f, 0x01, 0xfd" : "=a"(lo), "=d"(hi) : "c"(1u));
    amd_report(1, lo == 0x1234 && hi == 0x5678);
}
static void amd_monitorx(void) {
    static const uint8_t code[] = { 0x0f, 0x01, 0xfa };
    static uint64_t watched;
    expect_ill(code, sizeof code, EMU_SKIP);
    __asm__ volatile(".byte 0x0f, 0x01, 0xfa" : : "a"(&watched), "c"(0u), "d"(0u));
    amd_report(1, 1);
}
static void amd_mwaitx(void) {
    static const uint8_t code[] = { 0x0f, 0x01, 0xfb };
    expect_ill(code, sizeof code, EMU_SKIP);
    /* ecx bit 1: stop waiting after ebx ticks of the time-stamp counter. */
    __asm__ volatile(".byte 0x0f, 0x01, 0xfb" : : "a"(0xf0u), "c"(2u), "b"(100000u));
    amd_report(1, 1);
}
static void amd_clwb(void) {
    static const uint8_t code[] = { 0x66, 0x0f, 0xae, 0x30 };
    static uint8_t line[64];
    expect_ill(code, sizeof code, EMU_SKIP);
    __asm__ volatile(".byte 0x66, 0x0f, 0xae, 0x30" : : "a"(line) : "memory");
    amd_report(1, 1);
}
static void amd_movntsd(void) {
    static const uint8_t code[] = { 0xf2, 0x0f, 0x2b, 0x00 };
    double value = 6.5, stored = 0.0;
    expect_ill(code, sizeof code, EMU_SKIP);
    __asm__ volatile("movsd (%1), %%xmm0\n .byte 0xf2, 0x0f, 0x2b, 0x00\n sfence" : : "a"(&stored), "r"(&value) : "xmm0", "memory");
    amd_report(stored == 6.5, 1);
}
/* extrq and insertq read and write xmm0; the handler must be able to write it too. */
static void xmm_case(const uint8_t *code, unsigned len, const uint64_t *first, const uint64_t *second, uint64_t native_low, void (*run)(const uint64_t *, const uint64_t *, uint64_t *)) {
    uint64_t out[2] = { 0, 0 };
    expect_ill(code, len, EMU_XMM0);
    run(first, second, out);
    amd_report(out[0] == native_low, memcmp(out, handler_pattern, 16) == 0);
}
#define XMM_RUN(name, ...) \
    static void name(const uint64_t *first, const uint64_t *second, uint64_t *out) { \
        __asm__ volatile("movdqu (%0), %%xmm0\n movdqu (%1), %%xmm1\n .byte " #__VA_ARGS__ "\n movdqu %%xmm0, (%2)" : : "r"(first), "r"(second), "r"(out) : "xmm0", "xmm1", "memory"); \
    }
XMM_RUN(run_extrq_reg, 0x66, 0x0f, 0x79, 0xc1)
XMM_RUN(run_extrq_imm, 0x66, 0x0f, 0x78, 0xc0, 0x08, 0x08)
XMM_RUN(run_insertq_reg, 0xf2, 0x0f, 0x79, 0xc1)
XMM_RUN(run_insertq_imm, 0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x08)

static const uint64_t value_a[2] = { 0x1122334455667788ull, 0 };
static const uint64_t field_8_at_8[2] = { 8 | (8 << 8), 0 };         /* extrq: length and index in the low word */
static const uint64_t zero[2] = { 0, 0 };
static const uint64_t insert_ab[2] = { 0xab, 8 | (8 << 8) };         /* insertq: value low, length and index high */

static void amd_extrq_reg(void) { static const uint8_t c[] = { 0x66, 0x0f, 0x79, 0xc1 }; xmm_case(c, sizeof c, value_a, field_8_at_8, 0x77, run_extrq_reg); }
static void amd_extrq_imm(void) { static const uint8_t c[] = { 0x66, 0x0f, 0x78, 0xc0, 0x08, 0x08 }; xmm_case(c, sizeof c, value_a, zero, 0x77, run_extrq_imm); }
static void amd_insertq_reg(void) { static const uint8_t c[] = { 0xf2, 0x0f, 0x79, 0xc1 }; xmm_case(c, sizeof c, zero, insert_ab, 0xab00, run_insertq_reg); }
static void amd_insertq_imm(void) { static const uint8_t c[] = { 0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x08 }; xmm_case(c, sizeof c, zero, insert_ab, 0xab00, run_insertq_imm); }

/* What one instruction caught and done by the handler costs: a runtime that meets
 * thousands of them a second must know. Skipped where the instruction runs natively. */
static void amd_caught_cost(void) {
    static const uint8_t code[] = { 0x0f, 0x01, 0xfd };
    const int rounds = 2000;
    uint32_t lo = 0, hi = 0;
    expect_ill(code, sizeof code, EMU_RDPRU);
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) __asm__ volatile(".byte 0x0f, 0x01, 0xfd" : "=a"(lo), "=d"(hi) : "c"(1u));
    t = now_ns() - t;
    if (ill.hits == 0) printf("INFO the instruction runs natively here: %llu ns each, no handler", (unsigned long long)(t / rounds));
    else printf("INFO %llu ns for one instruction caught, done by the handler and resumed (%d of %d caught)", (unsigned long long)(t / rounds), ill.hits, rounds);
}

static void group_amd(void) {
    run_case("amd", "caught_cost", amd_caught_cost);
    run_case("amd", "clzero", amd_clzero);
    run_case("amd", "rdpru", amd_rdpru);
    run_case("amd", "monitorx", amd_monitorx);
    run_case("amd", "mwaitx", amd_mwaitx);
    run_case("amd", "clwb", amd_clwb);
    run_case("amd", "movntsd", amd_movntsd);
    run_case("amd", "extrq_register", amd_extrq_reg);
    run_case("amd", "extrq_immediate", amd_extrq_imm);
    run_case("amd", "insertq_register", amd_insertq_reg);
    run_case("amd", "insertq_immediate", amd_insertq_imm);
}

/* ---- fault: a store meets a write-protected page ---- */

static struct { uint8_t *page; volatile int hits; long first_offset; } guard;

static void guard_handler(int sig, siginfo_t *si, void *ctx) {
    (void)sig; (void)ctx;
    if (guard.hits++ == 0) guard.first_offset = (long)((uint8_t *)si->si_addr - guard.page);
    if (guard.hits > 64) {
        static const char msg[] = "WRONG more than 64 faults for one store\n";
        if (write(1, msg, sizeof msg - 1)) {}
        _exit(0);
    }
    mprotect(guard.page, PAGE, PROT_READ | PROT_WRITE);
}

/* Three pages filled with 0xaa; the third is protected (read-only, or no access
 * for the cases that read). Returns its start. */
static uint8_t *armed_boundary_as(int protection) {
    uint8_t *raw = mmap(NULL, 5 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *base = (uint8_t *)(((uintptr_t)raw + PAGE - 1) & ~(uintptr_t)(PAGE - 1));
    memset(base, 0xaa, 3 * PAGE);
    guard.page = base + 2 * PAGE;
    guard.hits = 0;
    on_signal(SIGSEGV, guard_handler);
    on_signal(SIGBUS, guard_handler);
    mprotect(guard.page, PAGE, protection);
    return guard.page;
}
static uint8_t *armed_boundary(void) { return armed_boundary_as(PROT_READ); }
/* The same with the protected part starting 4 KiB inside a 16 KiB page: on a
 * system of 16 KiB pages, a boundary only the translator keeps. */
static uint8_t *armed_boundary_4k(void) {
    uint8_t *page = armed_boundary();
    mprotect(page, PAGE, PROT_READ | PROT_WRITE);
    guard.page = page - PAGE + 4096;
    mprotect(guard.page, 4096, PROT_READ);
    return guard.page;
}

static void fault_report(const uint8_t *dst, const uint8_t *want, size_t len, int faults_expected) {
    int ok = memcmp(dst, want, len) == 0 && dst[-1] == 0xaa && dst[len] == 0xaa;
    if (faults_expected == 0) ok &= guard.hits == 0;
    else ok &= guard.hits > 0;
    printf("%s %d fault(s)", ok ? "OK" : "WRONG", guard.hits);
    if (guard.hits) printf(", first at byte %ld of the protected page, resumed", guard.first_offset);
    printf(", data %s", memcmp(dst, want, len) == 0 ? "right" : "wrong");
}

static const uint32_t lanes[8] = { 0x01010101, 0x02020202, 0x03030303, 0x04040404, 0x05050505, 0x06060606, 0x07070707, 0x08080808 };
static const uint32_t mask_all[8] = { ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u };
static const uint32_t mask_first_half[8] = { ~0u, ~0u, ~0u, ~0u, 0, 0, 0, 0 };
static const uint32_t mask_second_half[8] = { 0, 0, 0, 0, ~0u, ~0u, ~0u, ~0u };

#define MASKED_STORE(name, insn) \
    NEWER static void name(uint8_t *dst, const uint32_t *mask) { \
        __asm__ volatile("vmovdqu (%0), %%ymm0\n vmovdqu (%1), %%ymm1\n " insn " %%ymm0, %%ymm1, (%2)\n vzeroupper" : : "r"(lanes), "r"(mask), "r"(dst) : "xmm0", "xmm1", "memory"); \
    }
MASKED_STORE(store_vpmaskmovd, "vpmaskmovd")
MASKED_STORE(store_vpmaskmovq, "vpmaskmovq")
MASKED_STORE(store_vmaskmovps, "vmaskmovps")
MASKED_STORE(store_vmaskmovpd, "vmaskmovpd")

static void masked_case(void (*store)(uint8_t *, const uint32_t *), const uint32_t *mask, long offset, int faults_expected) {
    uint8_t *dst = armed_boundary() + offset, want[32];
    for (int i = 0; i < 8; i++) {
        if (mask[i]) memcpy(want + i * 4, &lanes[i], 4);
        else memset(want + i * 4, 0xaa, 4);
    }
    store(dst, mask);
    fault_report(dst, want, 32, faults_expected);
}

static void fault_scalar_inside(void) {
    uint8_t *dst = armed_boundary() + 64;
    uint32_t v = 0x01020304;
    *(volatile uint32_t *)dst = v;
    fault_report(dst, (const uint8_t *)&v, 4, 1);
}
NEWER static void fault_avx_straddle(void) {
    uint8_t *dst = armed_boundary() - 16;
    __asm__ volatile("vmovdqu (%0), %%ymm0\n vmovdqu %%ymm0, (%1)\n vzeroupper" : : "r"(lanes), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)lanes, 32, 1);
}
NEWER static void fault_avx_inside(void) {
    uint8_t *dst = armed_boundary() + 64;
    __asm__ volatile("vmovdqu (%0), %%ymm0\n vmovdqu %%ymm0, (%1)\n vzeroupper" : : "r"(lanes), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)lanes, 32, 1);
}
NEWER static void fault_avx_aligned_inside(void) {
    uint8_t *dst = armed_boundary() + 64;
    __asm__ volatile("vmovdqu (%0), %%ymm0\n vmovdqa %%ymm0, (%1)\n vzeroupper" : : "r"(lanes), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)lanes, 32, 1);
}
NEWER static void fault_avx_straddle_4k(void) {
    uint8_t *dst = armed_boundary_4k() - 16;
    __asm__ volatile("vmovdqu (%0), %%ymm0\n vmovdqu %%ymm0, (%1)\n vzeroupper" : : "r"(lanes), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)lanes, 32, 1);
}
static void fault_sse_straddle(void) {
    uint8_t *dst = armed_boundary() - 8;
    __asm__ volatile("movdqu (%0), %%xmm0\n movdqu %%xmm0, (%1)" : : "r"(lanes), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)lanes, 16, 1);
}
static void fault_sse_inside(void) {
    uint8_t *dst = armed_boundary() + 64;
    __asm__ volatile("movdqu (%0), %%xmm0\n movdqu %%xmm0, (%1)" : : "r"(lanes), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)lanes, 16, 1);
}
/* A read that meets a page with no access: the handler opens it, the read runs again. */
NEWER static void fault_avx_load_straddle(void) {
    uint8_t *src = armed_boundary_as(PROT_NONE) - 16, got[32];
    __asm__ volatile("vmovdqu (%0), %%ymm0\n vmovdqu %%ymm0, (%1)\n vzeroupper" : : "r"(src), "r"(got) : "xmm0", "memory");
    int ok = guard.hits > 0;
    for (int i = 0; i < 32; i++) ok &= got[i] == 0xaa;
    printf("%s %d fault(s), first at byte %ld of the protected page, resumed, data %s", ok ? "OK" : "WRONG", guard.hits, guard.first_offset, ok ? "right" : "wrong");
}
static void fault_rep_stosb_straddle(void) {
    uint8_t want[128], *dst = armed_boundary() - 64;
    memset(want, 0x5c, sizeof want);
    void *d = dst;
    size_t n = sizeof want;
    __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(0x5c) : "memory");
    fault_report(dst, want, sizeof want, 1);
}
/* The C library's own copy, as a program that knows nothing of all this writes. */
static void fault_memcpy_straddle(void) {
    static uint8_t src[4096];
    for (int i = 0; i < 4096; i++) src[i] = (uint8_t)(i * 7 + 1);
    uint8_t *dst = armed_boundary() - 2048;
    void *(*volatile copy)(void *, const void *, size_t) = memcpy;
    copy(dst, src, sizeof src);
    fault_report(dst, src, sizeof src, 1);
}

static void fault_scalar_lanes_straddle(void) {
    uint8_t *dst = armed_boundary() - 16;
    for (int i = 0; i < 8; i++) *(volatile uint32_t *)(dst + i * 4) = lanes[i];
    fault_report(dst, (const uint8_t *)lanes, 32, 1);
}
static void fault_maskd_inside(void) { masked_case(store_vpmaskmovd, mask_all, 64, 1); }
static void fault_maskd_straddle(void) { masked_case(store_vpmaskmovd, mask_all, -16, 1); }
static void fault_maskd_straddle_masked_off(void) { masked_case(store_vpmaskmovd, mask_first_half, -16, 0); }
static void fault_maskd_straddle_only_protected(void) { masked_case(store_vpmaskmovd, mask_second_half, -16, 1); }
static void fault_maskq_straddle(void) { masked_case(store_vpmaskmovq, mask_all, -16, 1); }
static void fault_maskps_straddle(void) { masked_case(store_vmaskmovps, mask_all, -16, 1); }
static void fault_maskpd_straddle(void) { masked_case(store_vmaskmovpd, mask_all, -16, 1); }

NEWER static void half_case(long offset) {
    static const float in[8] = { 1.5f, -2.0f, 0.25f, 65504.0f, 1.0f, 2.0f, 4.0f, 8.0f };
    static const uint16_t want[8] = { 0x3e00, 0xc000, 0x3400, 0x7bff, 0x3c00, 0x4000, 0x4400, 0x4800 };
    uint8_t *dst = armed_boundary() + offset;
    __asm__ volatile("vmovups (%0), %%ymm0\n vcvtps2ph $0, %%ymm0, (%1)\n vzeroupper" : : "r"(in), "r"(dst) : "xmm0", "memory");
    fault_report(dst, (const uint8_t *)want, 16, 1);
}
static void fault_half_inside(void) { half_case(64); }
static void fault_half_straddle(void) { half_case(-8); }

static void fault_rep_movsb_straddle(void) {
    uint8_t src[128], *dst = armed_boundary() - 64;
    for (int i = 0; i < 128; i++) src[i] = (uint8_t)(i + 1);
    void *d = dst, *s = src;
    size_t n = sizeof src;
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
    fault_report(dst, src, sizeof src, 1);
}

static void group_fault(void) {
    run_case("fault", "scalar_inside", fault_scalar_inside);
    run_case("fault", "scalar_lanes_straddle", fault_scalar_lanes_straddle);
    run_case("fault", "avx_store_straddle", fault_avx_straddle);
    run_case("fault", "avx_store_inside", fault_avx_inside);
    run_case("fault", "avx_aligned_store_inside", fault_avx_aligned_inside);
    run_case("fault", "avx_store_straddle_4k_boundary", fault_avx_straddle_4k);
    run_case("fault", "avx_load_straddle", fault_avx_load_straddle);
    run_case("fault", "sse_store_straddle", fault_sse_straddle);
    run_case("fault", "sse_store_inside", fault_sse_inside);
    run_case("fault", "rep_stosb_straddle", fault_rep_stosb_straddle);
    run_case("fault", "memcpy_straddle", fault_memcpy_straddle);
    run_case("fault", "rep_movsb_straddle", fault_rep_movsb_straddle);
    run_case("fault", "half_float_inside", fault_half_inside);
    run_case("fault", "half_float_straddle", fault_half_straddle);
    run_case("fault", "vpmaskmovd_inside", fault_maskd_inside);
    run_case("fault", "vpmaskmovd_straddle_masked_off", fault_maskd_straddle_masked_off);
    run_case("fault", "vpmaskmovd_straddle_only_protected", fault_maskd_straddle_only_protected);
    run_case("fault", "vpmaskmovd_straddle", fault_maskd_straddle);
    run_case("fault", "vpmaskmovq_straddle", fault_maskq_straddle);
    run_case("fault", "vmaskmovps_straddle", fault_maskps_straddle);
    run_case("fault", "vmaskmovpd_straddle", fault_maskpd_straddle);
}

/* ---- protect: cost and grain of page protection ---- */

static uint8_t *aligned_map(size_t bytes) {
    uint8_t *raw = mmap(NULL, bytes + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) { printf("SKIP mmap failed"); fflush(stdout); _exit(0); }
    return (uint8_t *)(((uintptr_t)raw + PAGE - 1) & ~(uintptr_t)(PAGE - 1));
}

static void protect_pair_16k(void) {
    uint8_t *p = aligned_map(PAGE);
    p[0] = 1;
    const int rounds = 20000;
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) {
        mprotect(p, PAGE, PROT_READ);
        mprotect(p, PAGE, PROT_READ | PROT_WRITE);
    }
    printf("INFO %llu ns to protect then unprotect 16 KiB", (unsigned long long)((now_ns() - t) / rounds));
}
static void protect_pair_64m(void) {
    const size_t bytes = 64u << 20;
    uint8_t *p = aligned_map(bytes);
    for (size_t i = 0; i < bytes; i += 4096) p[i] = 1;
    const int rounds = 20;
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) {
        mprotect(p, bytes, PROT_READ);
        mprotect(p, bytes, PROT_READ | PROT_WRITE);
    }
    printf("INFO %llu us to protect then unprotect 64 MiB of touched memory", (unsigned long long)((now_ns() - t) / rounds / 1000));
}
static void protect_fault_round_trip(void) {
    uint8_t *p = aligned_map(PAGE);
    p[0] = 1;
    guard.page = p;
    on_signal(SIGSEGV, guard_handler);
    on_signal(SIGBUS, guard_handler);
    const int rounds = 2000;
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) {
        guard.hits = 0;
        mprotect(p, PAGE, PROT_READ);
        *(volatile uint8_t *)(p + 100) = (uint8_t)i;
        if (guard.hits != 1) { printf("WRONG %d faults for one write", guard.hits); return; }
    }
    printf("INFO %llu ns per write caught: protect, fault, handler unprotects, resume", (unsigned long long)((now_ns() - t) / rounds));
}
/* Protect one 4 KiB piece and see which pieces around it refuse a write. */
static void protect_grain(void) {
    uint8_t *p = aligned_map(4 * PAGE);
    memset(p, 0, 4 * PAGE);
    volatile int rc = mprotect(p + PAGE + 4096, 4096, PROT_READ);
    printf("INFO protecting 4 KiB at +4096 of a 16 KiB page returned %d", rc);
    if (rc != 0) { printf(" (errno %d)", errno); return; }
    on_signal(SIGSEGV, jump_out);
    on_signal(SIGBUS, jump_out);
    printf("; writes refused at");
    volatile int refused = 0;
    for (volatile long off = -4096; off <= (long)PAGE; off += 4096) {
        if (sigsetjmp(escape, 1) == 0) *(volatile uint8_t *)(p + PAGE + off) = 1;
        else { printf(" %+ld", off); refused++; }
    }
    printf(refused == 1 ? " (grain 4 KiB)" : refused == 4 ? " (grain 16 KiB)" : " (unexpected)");
}

static void group_protect(void) {
    run_case("protect", "grain", protect_grain);
    run_case("protect", "pair_16k", protect_pair_16k);
    run_case("protect", "pair_64m", protect_pair_64m);
    run_case("protect", "fault_round_trip", protect_fault_round_trip);
}

/* ---- code: instructions rewritten after they ran ---- */

/* A page that may be written and run, holding `mov eax, value; ret`. */
static uint8_t *code_page(int protection) {
    uint8_t *page = mmap(NULL, PAGE, protection, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) { printf("SKIP no page with this protection (errno %d)", errno); fflush(stdout); _exit(0); }
    return page;
}
static const uint8_t returns_one[6] = { 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3 };
static int call_it(const uint8_t *code) {
    int (*volatile fn)(void) = (int (*)(void))(uintptr_t)code;
    return fn();
}
static void code_rewrite_in_place(void) {
    uint8_t *page = code_page(PROT_READ | PROT_WRITE | PROT_EXEC);
    memcpy(page, returns_one, sizeof returns_one);
    int first = call_it(page), again = call_it(page);
    page[1] = 2;
    int second = call_it(page);
    page[1] = 3;
    int third = call_it(page);
    printf("%s a function in a page both writable and runnable: returned %d, %d; after its value was rewritten to 2, %d; to 3, %d",
        first == 1 && again == 1 && second == 2 && third == 3 ? "OK" : "WRONG", first, again, second, third);
}
static void code_rewrite_after_protect(void) {
    uint8_t *page = code_page(PROT_READ | PROT_WRITE);
    memcpy(page, returns_one, sizeof returns_one);
    int made = mprotect(page, PAGE, PROT_READ | PROT_EXEC);
    int first = call_it(page);
    int opened = mprotect(page, PAGE, PROT_READ | PROT_WRITE);
    page[1] = 2;
    int closed = mprotect(page, PAGE, PROT_READ | PROT_EXEC);
    int second = call_it(page);
    printf("%s a function written, then made runnable (mprotect %d): returned %d; made writable (%d), rewritten to 2, made runnable again (%d): returned %d",
        made == 0 && first == 1 && opened == 0 && closed == 0 && second == 2 ? "OK" : "WRONG", made, first, opened, closed, second);
}
/* `ud2; mov eax, 5; ret`: the handler of the fault turns the ud2 into a two-byte
 * nop and returns to the same place, as a runtime does that patches an
 * instruction where it faults. */
static struct { uint8_t *at; volatile int hits; } patch;
static void patch_handler(int sig, siginfo_t *si, void *ctx) {
    (void)sig; (void)si; (void)ctx;
    if (patch.hits++ > 8) {
        static const char msg[] = "WRONG the instruction faults again and again after it was rewritten\n";
        if (write(1, msg, sizeof msg - 1)) {}
        _exit(0);
    }
    patch.at[0] = 0x66; patch.at[1] = 0x90;
}
static void code_rewrite_at_fault(void) {
    static const uint8_t code[8] = { 0x0f, 0x0b, 0xb8, 0x05, 0x00, 0x00, 0x00, 0xc3 };
    uint8_t *page = code_page(PROT_READ | PROT_WRITE | PROT_EXEC);
    memcpy(page + 64, code, sizeof code);
    patch.at = page + 64;
    on_signal(SIGILL, patch_handler);
    int first = call_it(page + 64);
    int hits_first = patch.hits;
    int second = call_it(page + 64);
    printf("%s an instruction rewritten by the handler of its own fault: returned %d after %d fault(s); called again: %d, %d fault(s) in all",
        first == 5 && hits_first == 1 && second == 5 && patch.hits == 1 ? "OK" : "WRONG", first, hits_first, second, patch.hits);
}

static void group_code(void) {
    run_case("code", "rewrite_in_place", code_rewrite_in_place);
    run_case("code", "rewrite_after_protect", code_rewrite_after_protect);
    run_case("code", "rewrite_at_fault", code_rewrite_at_fault);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    static const struct { const char *name; void (*run)(void); } groups[] = {
        { "id", group_id }, { "avx", group_avx }, { "amd", group_amd }, { "fault", group_fault }, { "protect", group_protect }, { "code", group_code } };
    for (size_t g = 0; g < sizeof groups / sizeof groups[0]; g++) {
        int wanted = argc < 2;
        for (int i = 1; i < argc; i++) wanted |= strcmp(argv[i], groups[g].name) == 0;
        if (wanted) groups[g].run();
    }
    return 0;
}
