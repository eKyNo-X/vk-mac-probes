/* macprobe: the parts of the processor and memory probes that only exist on
 * macOS, for an x86-64 process (so under Rosetta 2 on an Apple processor).
 *
 *   gs    where the gs base points, whether a per-thread value of the system's
 *         can be read straight through it, whether a program may move the base
 *         and put it back, and what that costs
 *   mem   Mach memory: page sizes, two addresses for the same pages, views of
 *         a memory object at chosen addresses, and at which grain
 *
 * Usage: macprobe [group...]   (no argument: every group)
 * Output as cpuprobe. On another system it prints one SKIP line.
 *
 * NOTE: written on Linux. Until the first build on a Mac, expect compile
 * errors here; cpuprobe does not depend on this file.
 */
#include "common.h"

#if !defined(__APPLE__) || !defined(__x86_64__)

int main(void) {
    printf("CASE mac.all: SKIP only for x86-64 on macOS\n");
    return 0;
}

#else

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>

#define PAGE 16384u

/* ---- gs ---- */

static inline uint64_t gs_read(uint64_t offset) {
    uint64_t v;
    __asm__ volatile("movq %%gs:(%1), %0" : "=r"(v) : "r"(offset));
    return v;
}

/* The machine-dependent call the system's own thread library uses to set
 * the gs base (number 3 of class 3). */
static inline void gs_set(uint64_t base) {
    uint64_t number = 0x3000003;
    __asm__ volatile("syscall" : "+a"(number), "+D"(base) : : "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "memory", "cc");
}

/* The base is not given by any call: look inside the thread structure for the
 * place whose first words are what gs: reads. Returns 0 when not found. */
static uint64_t find_gs_base(long *offset) {
    uint64_t seen[12];
    for (int i = 0; i < 12; i++) seen[i] = gs_read((uint64_t)i * 8);
    uintptr_t self = (uintptr_t)pthread_self();
    for (long off = 0; off < 2048; off += 8)
        if (memcmp((const void *)(self + off), seen, sizeof seen) == 0) { *offset = off; return self + off; }
    return 0;
}

static void gs_where(void) {
    long offset = -1;
    uint64_t base = find_gs_base(&offset);
    printf("%s gs:[0] %s pthread_self(); base %s", base ? "OK" : "WRONG", gs_read(0) == (uint64_t)(uintptr_t)pthread_self() ? "is" : "is not",
        base ? "found" : "not found in the first 2048 bytes of the thread structure");
    if (base) printf(" at pthread_self() + 0x%lx", offset);
}

static void *thread_where(void *out) {
    long offset = -1;
    find_gs_base(&offset);
    *(long *)out = offset;
    return NULL;
}
static void gs_where_thread(void) {
    long offset = -1;
    pthread_t t;
    if (pthread_create(&t, NULL, thread_where, &offset) != 0) { printf("SKIP no thread"); return; }
    pthread_join(t, NULL);
    printf("%s on a second thread the base is at pthread_self() + 0x%lx", offset >= 0 ? "OK" : "WRONG", offset);
}

static sigjmp_buf escape;
static void jump_out(int sig, siginfo_t *si, void *ctx) { (void)si; (void)ctx; siglongjmp(escape, sig); }

static void gs_rdgsbase(void) {
    long offset = -1;
    uint64_t base = find_gs_base(&offset), read = 0;
    on_signal(SIGILL, jump_out);
    if (sigsetjmp(escape, 1) != 0) { printf("INFO rdgsbase is an illegal instruction here"); return; }
    __asm__ volatile(".byte 0xf3, 0x48, 0x0f, 0xae, 0xc8" : "=a"(read)); /* rdgsbase rax */
    printf("%s rdgsbase runs and %s the base found by search", read == base ? "OK" : "INFO", read == base ? "gives" : "does not give");
}

static uint64_t *own_block(void) {
    uint64_t *block = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    block[6] = 0x1122334455667788ull; /* gs:[0x30] */
    return block;
}

static void gs_swap(void) {
    long offset = -1;
    uint64_t base = find_gs_base(&offset);
    if (!base) { printf("SKIP base not found"); return; }
    pthread_key_t key;
    pthread_key_create(&key, NULL);
    pthread_setspecific(key, (void *)0x5a5a);
    uint64_t *block = own_block();
    /* Nothing of the C library may run between the two calls. */
    gs_set((uint64_t)(uintptr_t)block);
    uint64_t seen = gs_read(0x30);
    gs_set(base);
    int ours = seen == block[6];
    int restored = pthread_getspecific(key) == (void *)0x5a5a && gs_read(0) == (uint64_t)(uintptr_t)pthread_self();
    printf("%s our block was %s through gs:, the system's base was %s", ours && restored ? "OK" : "WRONG", ours ? "read" : "not read", restored ? "restored" : "not restored");
}

static void gs_swap_cost(void) {
    long offset = -1;
    uint64_t base = find_gs_base(&offset);
    if (!base) { printf("SKIP base not found"); return; }
    uint64_t *block = own_block(), sum = 0;
    const int rounds = 200000;
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) {
        gs_set((uint64_t)(uintptr_t)block);
        sum += gs_read(0x30);
        gs_set(base);
    }
    t = now_ns() - t;
    printf("%s %llu ns for one swap there and back (system call)", sum == (uint64_t)rounds * block[6] ? "INFO" : "WRONG", (unsigned long long)(t / rounds));
}

static void gs_wrgsbase(void) {
    long offset = -1;
    uint64_t base = find_gs_base(&offset);
    if (!base) { printf("SKIP base not found"); return; }
    uint64_t *block = own_block(), sum = 0;
    on_signal(SIGILL, jump_out);
    if (sigsetjmp(escape, 1) != 0) { printf("INFO wrgsbase is an illegal instruction here"); return; }
    const int rounds = 200000;
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) {
        __asm__ volatile(".byte 0xf3, 0x48, 0x0f, 0xae, 0xd8" : : "a"((uint64_t)(uintptr_t)block)); /* wrgsbase rax */
        sum += gs_read(0x30);
        __asm__ volatile(".byte 0xf3, 0x48, 0x0f, 0xae, 0xd8" : : "a"(base));
    }
    t = now_ns() - t;
    int ok = sum == (uint64_t)rounds * block[6] && gs_read(0) == (uint64_t)(uintptr_t)pthread_self();
    printf("%s wrgsbase runs, %llu ns for one swap there and back, values %s", ok ? "OK" : "WRONG", (unsigned long long)(t / rounds), ok ? "right" : "wrong");
}

/* A per-thread value of the system's, read straight through gs: the slot of
 * key k is at gs:[k * 8]. If this holds, a program can keep a pointer of its
 * own per thread and reach it in one instruction, with no change of the base. */
static pthread_key_t slot_key;
static void *slot_thread(void *out) {
    pthread_setspecific(slot_key, (void *)0x7777);
    *(uint64_t *)out = gs_read((uint64_t)slot_key * 8);
    return NULL;
}
static void gs_slot(void) {
    if (pthread_key_create(&slot_key, NULL) != 0) { printf("SKIP no key"); return; }
    pthread_setspecific(slot_key, (void *)0x5a5a);
    uint64_t here = gs_read((uint64_t)slot_key * 8), there = 0;
    pthread_t t;
    if (pthread_create(&t, NULL, slot_thread, &there) != 0) { printf("SKIP no thread"); return; }
    pthread_join(t, NULL);
    int ok = here == 0x5a5a && there == 0x7777 && gs_read((uint64_t)slot_key * 8) == 0x5a5a;
    const int rounds = 100000000;
    uint64_t sum = 0, t0 = now_ns();
    for (int i = 0; i < rounds; i++) sum += gs_read((uint64_t)slot_key * 8);
    t0 = now_ns() - t0;
    printf("%s key %lu read through gs: this thread saw its own value %s, a second thread its own %s; %.2f ns a read%s",
        ok ? "OK" : "WRONG", (unsigned long)slot_key, here == 0x5a5a ? "yes" : "no", there == 0x7777 ? "yes" : "no",
        (double)t0 / rounds, sum == (uint64_t)rounds * 0x5a5a ? "" : " (sum wrong)");
}

static void group_gs(void) {
    run_case("gs", "where", gs_where);
    run_case("gs", "where_second_thread", gs_where_thread);
    run_case("gs", "slot", gs_slot);
    run_case("gs", "rdgsbase", gs_rdgsbase);
    run_case("gs", "swap", gs_swap);
    run_case("gs", "swap_cost", gs_swap_cost);
    run_case("gs", "wrgsbase", gs_wrgsbase);
}

/* ---- mem ---- */

static void mem_page_sizes(void) {
    vm_size_t host = 0;
    host_page_size(mach_host_self(), &host);
    printf("INFO getpagesize %d, vm_page_size %lu, host_page_size %lu", getpagesize(), (unsigned long)vm_page_size, (unsigned long)host);
}

/* Two addresses for the same pages; protect one, write through the other. */
static void mem_alias(void) {
    mach_vm_address_t first = 0, second = 0;
    kern_return_t kr = mach_vm_allocate(mach_task_self(), &first, 4 * PAGE, VM_FLAGS_ANYWHERE);
    if (kr != KERN_SUCCESS) { printf("WRONG mach_vm_allocate returned %d", kr); return; }
    vm_prot_t cur = 0, max = 0;
    kr = mach_vm_remap(mach_task_self(), &second, 4 * PAGE, 0, VM_FLAGS_ANYWHERE, mach_task_self(), first, FALSE, &cur, &max, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS) { printf("WRONG mach_vm_remap returned %d", kr); return; }
    volatile uint32_t *a = (volatile uint32_t *)(uintptr_t)first, *b = (volatile uint32_t *)(uintptr_t)second;
    a[5] = 0x1234;
    int shared = b[5] == 0x1234;
    int rc = mprotect((void *)(uintptr_t)second, 4 * PAGE, PROT_READ);
    a[6] = 0x5678; /* the first address stays writable */
    int still = b[6] == 0x5678;
    volatile int refused = 0;
    on_signal(SIGSEGV, jump_out);
    on_signal(SIGBUS, jump_out);
    if (sigsetjmp(escape, 1) == 0) b[7] = 1;
    else refused = 1;
    printf("%s shared %d; with the second address read-only (mprotect %d): write through the first seen %d, write through the second refused %d",
        shared && still && refused ? "OK" : "WRONG", shared, rc, still, refused);
}

/* Views of one memory object, as a host maps a guest's physical pages. */
static void mem_views(void) {
    memory_object_size_t size = 16 * PAGE;
    mach_port_t entry = MACH_PORT_NULL;
    kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &size, 0, MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
    if (kr != KERN_SUCCESS) { printf("WRONG mach_make_memory_entry_64 returned %d", kr); return; }
    mach_vm_address_t range = 0;
    kr = mach_vm_allocate(mach_task_self(), &range, 64 * PAGE, VM_FLAGS_ANYWHERE);
    if (kr != KERN_SUCCESS) { printf("WRONG reserving a range returned %d", kr); return; }
    const vm_prot_t rw = VM_PROT_READ | VM_PROT_WRITE;
    mach_vm_address_t at = range + 4 * PAGE, again = range + 12 * PAGE, off4k = range + 20 * PAGE + 4096, entry4k = range + 28 * PAGE;
    kern_return_t k1 = mach_vm_map(mach_task_self(), &at, 4 * PAGE, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, 0, FALSE, rw, rw, VM_INHERIT_NONE);
    kern_return_t k2 = mach_vm_map(mach_task_self(), &again, 4 * PAGE, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, 0, FALSE, rw, rw, VM_INHERIT_NONE);
    int shared = 0;
    if (k1 == KERN_SUCCESS && k2 == KERN_SUCCESS) {
        *(volatile uint32_t *)(uintptr_t)at = 0xbeef;
        shared = *(volatile uint32_t *)(uintptr_t)again == 0xbeef;
    }
    /* A view at an address that is a multiple of 4 KiB only, then a view of the object from a 4 KiB offset. */
    kern_return_t k3 = mach_vm_map(mach_task_self(), &off4k, 4 * PAGE, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, 0, FALSE, rw, rw, VM_INHERIT_NONE);
    kern_return_t k4 = mach_vm_map(mach_task_self(), &entry4k, 4 * PAGE, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, 4096, FALSE, rw, rw, VM_INHERIT_NONE);
    printf("%s two views at chosen addresses: %d and %d, same pages %d; view at an address 4 KiB off: %d (landed at +%llu); view from a 4 KiB offset of the object: %d",
        k1 == KERN_SUCCESS && k2 == KERN_SUCCESS && shared ? "OK" : "WRONG", k1, k2, shared, k3,
        (unsigned long long)(off4k - (range + 20 * PAGE)), k4);
}

static void mem_view_cost(void) {
    memory_object_size_t size = 16 * PAGE;
    mach_port_t entry = MACH_PORT_NULL;
    if (mach_make_memory_entry_64(mach_task_self(), &size, 0, MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL) != KERN_SUCCESS) { printf("SKIP no memory entry"); return; }
    mach_vm_address_t range = 0;
    if (mach_vm_allocate(mach_task_self(), &range, 64 * PAGE, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) { printf("SKIP no range"); return; }
    const vm_prot_t rw = VM_PROT_READ | VM_PROT_WRITE;
    const int rounds = 5000;
    int failed = 0;
    uint64_t t = now_ns();
    for (int i = 0; i < rounds; i++) {
        mach_vm_address_t at = range + (mach_vm_address_t)(i & 7) * 4 * PAGE;
        failed += mach_vm_map(mach_task_self(), &at, 4 * PAGE, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, (memory_object_offset_t)(i & 3) * 4 * PAGE, FALSE, rw, rw, VM_INHERIT_NONE) != KERN_SUCCESS;
    }
    t = now_ns() - t;
    printf("%s %llu ns to place one 64 KiB view over another (%d failed)", failed ? "WRONG" : "INFO", (unsigned long long)(t / rounds), failed);
}

static void group_mem(void) {
    run_case("mem", "page_sizes", mem_page_sizes);
    run_case("mem", "alias", mem_alias);
    run_case("mem", "views", mem_views);
    run_case("mem", "view_cost", mem_view_cost);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    static const struct { const char *name; void (*run)(void); } groups[] = { { "gs", group_gs }, { "mem", group_mem } };
    for (size_t g = 0; g < sizeof groups / sizeof groups[0]; g++) {
        int wanted = argc < 2;
        for (int i = 1; i < argc; i++) wanted |= strcmp(argv[i], groups[g].name) == 0;
        if (wanted) groups[g].run();
    }
    return 0;
}

#endif
