/* macsys: the system services a runtime for foreign x86-64 code stands on,
 * as macOS gives them to an x86-64 process (so under Rosetta 2 on an Apple
 * processor). One case each; cpuprobe and macprobe cover the processor, the
 * gs base and Mach memory.
 *
 *   wait     sleeping on a word until another thread changes it, with a time limit
 *   thread   a thread's number and stack, the list of threads, stopping one and
 *            reading its registers, signalling one
 *   event    waking a waiting thread through a kernel queue
 *   region   asking what is mapped at an address, and what a walk of the whole map costs
 *   address  where the program itself was loaded, and which address ranges above
 *            4 GiB are free (run.sh also builds this file linked elsewhere)
 *   signal   a signal and a page fault taken while the gs base is the program's own:
 *            which base the handler sees, and which base is live after it returns
 *   saved    what a handler is told of each kind of fault (signal, trap number, error
 *            code, address), where the saved state lies, and whether registers it
 *            changes there are the live ones afterwards, 256-bit ones included
 *
 * Usage: macsys [group...]   (no argument: every group)
 * Output as cpuprobe. On another system it prints one SKIP line.
 *
 * NOTE: written on Linux. Until the first build on a Mac, expect compile
 * errors here; nothing else depends on this file.
 */
#include "common.h"

#if !defined(__APPLE__) || !defined(__x86_64__)

int main(void) {
    printf("CASE sys.all: SKIP only for x86-64 on macOS\n");
    return 0;
}

#else

#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/thread_status.h>
#include <pthread.h>
#include <sys/event.h>

#define PAGE 16384u

/* ---- wait ---- */

/* What the system's own locks sleep on. Not in the public headers; the C++
 * and Rust standard libraries declare them the same way. */
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
#define UL_COMPARE_AND_WAIT 1

static volatile uint32_t word;
static volatile uint64_t woken_at;

static void *waker(void *unused) {
    (void)unused;
    usleep(20000);
    word = 1;
    woken_at = now_ns();
    __ulock_wake(UL_COMPARE_AND_WAIT, (void *)&word, 0);
    return NULL;
}

static void wait_woken(void) {
    pthread_t t;
    word = 0;
    if (pthread_create(&t, NULL, waker, NULL) != 0) { printf("SKIP no thread"); return; }
    int rc = 0;
    while (word == 0) rc = __ulock_wait(UL_COMPARE_AND_WAIT, (void *)&word, 0, 2000000);
    uint64_t back = now_ns();
    pthread_join(t, NULL);
    printf("%s woken %llu us after the other thread's call (last return %d)", word == 1 && back - woken_at < 1000000000ull ? "OK" : "WRONG",
        (unsigned long long)((back - woken_at) / 1000), rc);
}

static void wait_timed_out(void) {
    word = 0;
    uint64_t t = now_ns();
    int rc = __ulock_wait(UL_COMPARE_AND_WAIT, (void *)&word, 0, 50000);
    int err = errno;
    uint64_t ms = (now_ns() - t) / 1000000;
    printf("%s a wait of 50 ms nobody ends came back after %llu ms (returned %d, errno %d)", ms >= 45 && ms < 500 ? "OK" : "WRONG", (unsigned long long)ms, rc, err);
}

static void wait_public(void) {
    printf("INFO os_sync_wait_on_address_with_timeout is %s in this system", dlsym(RTLD_DEFAULT, "os_sync_wait_on_address_with_timeout") ? "present" : "absent");
}

static void group_wait(void) {
    run_case("wait", "woken", wait_woken);
    run_case("wait", "timed_out", wait_timed_out);
    run_case("wait", "public_call", wait_public);
}

/* ---- thread ---- */

static void thread_identity(void) {
    uint64_t number = 0;
    int rc = pthread_threadid_np(pthread_self(), &number);
    void *top = pthread_get_stackaddr_np(pthread_self());
    size_t size = pthread_get_stacksize_np(pthread_self());
    int inside = (uintptr_t)&number < (uintptr_t)top && (uintptr_t)&number >= (uintptr_t)top - size;
    printf("%s thread number call returned %d; stack of %zu KiB, a local variable lies %s it", rc == 0 && inside ? "OK" : "WRONG", rc, size >> 10, inside ? "inside" : "outside");
}

static volatile uint64_t spins;
static volatile int stop_spinning;
static void *spinner(void *unused) {
    (void)unused;
    while (!stop_spinning) spins++;
    return NULL;
}

static void thread_list_and_stop(void) {
    pthread_t t;
    if (pthread_create(&t, NULL, spinner, NULL) != 0) { printf("SKIP no thread"); return; }
    usleep(10000);
    thread_act_array_t list = NULL;
    mach_msg_type_number_t count = 0;
    kern_return_t listed = task_threads(mach_task_self(), &list, &count);
    mach_port_t port = pthread_mach_thread_np(t);
    kern_return_t stopped = thread_suspend(port);
    uint64_t a = spins;
    usleep(20000);
    uint64_t b = spins;
    x86_thread_state64_t state;
    mach_msg_type_number_t words = x86_THREAD_STATE64_COUNT;
    memset(&state, 0, sizeof state);
    kern_return_t read = thread_get_state(port, x86_THREAD_STATE64, (thread_state_t)&state, &words);
    kern_return_t resumed = thread_resume(port);
    usleep(20000);
    uint64_t c = spins;
    stop_spinning = 1;
    pthread_join(t, NULL);
    int ok = listed == KERN_SUCCESS && count >= 2 && stopped == KERN_SUCCESS && a == b && read == KERN_SUCCESS && state.__rip != 0 && resumed == KERN_SUCCESS && c > b;
    printf("%s %u threads listed (%d); stopping one returned %d and it %s; its registers read %d (rip %s); resumed %d and it %s",
        ok ? "OK" : "WRONG", count, listed, stopped, a == b ? "stood still" : "kept running", read, state.__rip ? "given" : "zero", resumed, c > b ? "ran on" : "did not run on");
}

static volatile int signalled_on_other;
static pthread_t signalled_thread;
static void note_signal(int sig, siginfo_t *si, void *ctx) {
    (void)sig; (void)si; (void)ctx;
    signalled_on_other = pthread_equal(pthread_self(), signalled_thread) ? 1 : -1;
}
static void thread_signal(void) {
    on_signal(SIGUSR1, note_signal);
    if (pthread_create(&signalled_thread, NULL, spinner, NULL) != 0) { printf("SKIP no thread"); return; }
    usleep(10000);
    int rc = pthread_kill(signalled_thread, SIGUSR1);
    for (int i = 0; i < 200 && !signalled_on_other; i++) usleep(1000);
    stop_spinning = 1;
    pthread_join(signalled_thread, NULL);
    printf("%s a signal sent to one thread (returned %d) ran its handler %s", rc == 0 && signalled_on_other == 1 ? "OK" : "WRONG", rc,
        signalled_on_other == 1 ? "on that thread" : signalled_on_other == -1 ? "on another thread" : "nowhere");
}

static void group_thread(void) {
    run_case("thread", "identity", thread_identity);
    run_case("thread", "list_and_stop", thread_list_and_stop);
    run_case("thread", "signal_one", thread_signal);
}

/* ---- event ---- */

static int queue;
static void *trigger(void *unused) {
    (void)unused;
    usleep(20000);
    struct kevent fire;
    EV_SET(&fire, 1, EVFILT_USER, 0, NOTE_TRIGGER, 0, NULL);
    woken_at = now_ns();
    kevent(queue, &fire, 1, NULL, 0, NULL);
    return NULL;
}

static void event_user(void) {
    queue = kqueue();
    struct kevent add, got;
    EV_SET(&add, 1, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, NULL);
    int added = kevent(queue, &add, 1, NULL, 0, NULL);
    pthread_t t;
    if (queue < 0 || added != 0 || pthread_create(&t, NULL, trigger, NULL) != 0) { printf("WRONG no queue (%d), no event (%d) or no thread", queue, added); return; }
    struct timespec limit = { 2, 0 };
    int n = kevent(queue, NULL, 0, &got, 1, &limit);
    uint64_t back = now_ns();
    pthread_join(t, NULL);
    printf("%s a thread waiting on a kernel queue was woken %llu us after the other thread's call (%d event)", n == 1 ? "OK" : "WRONG",
        (unsigned long long)((back - woken_at) / 1000), n);
}

static void group_event(void) {
    run_case("event", "queue", event_user);
}

/* ---- region ---- */

static void region_query(void) {
    uint8_t *ours = mmap(NULL, 3 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(ours + PAGE, PAGE, PROT_READ);
    mach_vm_address_t at = (mach_vm_address_t)(uintptr_t)(ours + PAGE);
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    memset(&info, 0, sizeof info);
    kern_return_t kr = mach_vm_region(mach_task_self(), &at, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &count, &object);
    int exact = at == (mach_vm_address_t)(uintptr_t)(ours + PAGE) && size == PAGE && info.protection == VM_PROT_READ;
    printf("%s asked about a read-only page between two writable ones: returned %d, a region of %llu bytes starting %lld bytes from it, protection %d",
        kr == KERN_SUCCESS && exact ? "OK" : "INFO", kr, (unsigned long long)size, (long long)(at - (mach_vm_address_t)(uintptr_t)(ours + PAGE)), info.protection);
}

static void region_walk(void) {
    uint64_t t = now_ns();
    mach_vm_address_t at = 0;
    unsigned regions = 0;
    for (; regions < 1000000; regions++) {
        mach_vm_size_t size = 0;
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object = MACH_PORT_NULL;
        if (mach_vm_region(mach_task_self(), &at, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &count, &object) != KERN_SUCCESS) break;
        at += size;
    }
    t = now_ns() - t;
    printf("INFO %u regions in the whole map, %llu ns to ask about each", regions, (unsigned long long)(regions ? t / regions : 0));
}

static void group_region(void) {
    run_case("region", "query", region_query);
    run_case("region", "walk", region_walk);
}

/* ---- address ---- */

/* One character for each GiB from 4 GiB to 68 GiB: '#' where something is
 * mapped, '.' where nothing is. Read from the map itself, nothing is reserved. */
#define GIB (1ull << 30)
#define SWEEP_FROM 4u
#define SWEEP_COUNT 64u

static void address_self(void) {
    printf("INFO this program is loaded at %p (slide 0x%lx)", (const void *)_dyld_get_image_header(0), (unsigned long)_dyld_get_image_vmaddr_slide(0));
}

static void address_sweep(void) {
    char map[SWEEP_COUNT + 1];
    memset(map, '.', SWEEP_COUNT);
    map[SWEEP_COUNT] = 0;
    mach_vm_address_t at = SWEEP_FROM * GIB, end = (SWEEP_FROM + SWEEP_COUNT) * GIB, first = 0;
    unsigned regions = 0;
    while (at < end) {
        mach_vm_size_t size = 0;
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object = MACH_PORT_NULL;
        if (mach_vm_region(mach_task_self(), &at, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &count, &object) != KERN_SUCCESS || at >= end) break;
        if (!first) first = at;
        for (mach_vm_address_t g = at / GIB; g <= (at + size - 1) / GIB && g < SWEEP_FROM + SWEEP_COUNT; g++) map[g - SWEEP_FROM] = '#';
        at += size;
        regions++;
    }
    printf("INFO each GiB from %u GiB up, mapped or free: %s (%u regions, the lowest at 0x%llx)", SWEEP_FROM, map, regions, (unsigned long long)first);
}

/* The largest block that can be reserved at a fixed address in the swept range, halving from 32 GiB. */
static void address_reserve(void) {
    printf("INFO largest fixed reservation, by start:");
    for (unsigned g = SWEEP_FROM; g < SWEEP_FROM + 16; g += 2) {
        mach_vm_size_t got = 0;
        for (mach_vm_size_t bytes = 32 * GIB; bytes >= GIB / 4; bytes /= 2) {
            mach_vm_address_t at = g * GIB;
            if (mach_vm_allocate(mach_task_self(), &at, bytes, VM_FLAGS_FIXED) == KERN_SUCCESS) {
                mach_vm_deallocate(mach_task_self(), at, bytes);
                got = bytes;
                break;
            }
        }
        printf(" %u GiB: %llu MiB;", g, (unsigned long long)(got >> 20));
    }
}

static void group_address(void) {
    run_case("address", "self", address_self);
    run_case("address", "sweep", address_sweep);
    run_case("address", "reserve", address_reserve);
}

/* ---- signal: taken while the gs base is the program's own ---- */

static inline uint64_t gs_read(uint64_t offset) {
    uint64_t v;
    __asm__ volatile("movq %%gs:(%1), %0" : "=r"(v) : "r"(offset));
    return v;
}
static inline void gs_set(uint64_t base) {
    uint64_t number = 0x3000003;
    __asm__ volatile("syscall" : "+a"(number), "+D"(base) : : "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "memory", "cc");
}
/* kill(pid, signal) with no library code in between: the C library must not run while gs is ours. */
static inline void raw_kill(uint64_t pid, uint64_t sig) {
    uint64_t number = 0x2000025, posix = 1;
    __asm__ volatile("syscall" : "+a"(number), "+D"(pid), "+S"(sig), "+d"(posix) : : "rcx", "r8", "r9", "r10", "r11", "memory", "cc");
}
static uint64_t find_gs_base(void) {
    uint64_t seen[12];
    for (int i = 0; i < 12; i++) seen[i] = gs_read((uint64_t)i * 8);
    uintptr_t self = (uintptr_t)pthread_self();
    for (long off = 0; off < 2048; off += 8)
        if (memcmp((const void *)(self + off), seen, sizeof seen) == 0) return self + off;
    return 0;
}

#define MARK 0x1122334455667788ull
static uint64_t system_base, *own;
static volatile uint64_t seen_first;
static volatile int handled, put_ours_back;
static uint8_t *guarded;

/* The first instruction reads through gs; only then is the system's base
 * put back so that the rest may call the C library. */
static void swapped_handler(int sig, siginfo_t *si, void *ctx) {
    (void)si; (void)ctx;
    uint64_t first = gs_read(0x30);
    gs_set(system_base);
    seen_first = first;
    handled++;
    if (sig != SIGUSR1 && guarded) mprotect(guarded, PAGE, PROT_READ | PROT_WRITE);
    if (put_ours_back) gs_set((uint64_t)(uintptr_t)own);
}

static int ready(void) {
    system_base = find_gs_base();
    if (!system_base) { printf("SKIP the system's gs base was not found"); return 0; }
    own = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    own[6] = MARK; /* gs:[0x30] */
    return 1;
}

static void tell(const char *what, uint64_t after) {
    printf("%s %s taken with our gs base: the handler ran %d time(s) and first saw %s; after it returned the live base was %s",
        handled == 1 ? "OK" : "WRONG", what, handled,
        seen_first == MARK ? "our base" : "another base (the system's, or one of the translator's)",
        after == MARK ? "ours" : "not ours");
}

static void signal_case(int back) {
    if (!ready()) return;
    put_ours_back = back;
    on_signal(SIGUSR1, swapped_handler);
    uint64_t pid = (uint64_t)getpid();
    gs_set((uint64_t)(uintptr_t)own);
    raw_kill(pid, SIGUSR1);
    for (volatile uint32_t spin = 0; spin < 200000000u && !handled; spin++) {}
    uint64_t after = gs_read(0x30);
    gs_set(system_base);
    tell(back ? "a signal, handler putting our base back," : "a signal, handler leaving the system's base,", after);
}
/* The control: the same call path with the system's base all along. If this
 * one fails, the cases below say nothing about the base. */
static void plain_handler(int sig, siginfo_t *si, void *ctx) { (void)sig; (void)si; (void)ctx; handled++; }
static void signal_control(void) {
    on_signal(SIGUSR1, plain_handler);
    raw_kill((uint64_t)getpid(), SIGUSR1);
    for (volatile uint32_t spin = 0; spin < 200000000u && !handled; spin++) {}
    printf("%s control, the system's gs base all along: the handler ran %d time(s)", handled == 1 ? "OK" : "WRONG", handled);
}
static void signal_putting_back(void) { signal_case(1); }
static void signal_leaving(void) { signal_case(0); }

static void signal_fault(void) {
    if (!ready()) return;
    put_ours_back = 1;
    uint8_t *raw = mmap(NULL, 3 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    guarded = (uint8_t *)(((uintptr_t)raw + PAGE - 1) & ~(uintptr_t)(PAGE - 1));
    mprotect(guarded, PAGE, PROT_READ);
    on_signal(SIGSEGV, swapped_handler);
    on_signal(SIGBUS, swapped_handler);
    gs_set((uint64_t)(uintptr_t)own);
    *(volatile uint8_t *)(guarded + 100) = 7;
    uint64_t after = gs_read(0x30);
    gs_set(system_base);
    tell(guarded[100] == 7 ? "a page fault, repaired and resumed," : "a page fault, NOT resumed rightly,", after);
}

static void group_signal(void) {
    run_case("signal", "control", signal_control);
    run_case("signal", "with_our_gs_putting_back", signal_putting_back);
    run_case("signal", "with_our_gs_leaving", signal_leaving);
    run_case("signal", "fault_with_our_gs", signal_fault);
}

/* ---- saved: what a handler is told of a fault, and what it may change ---- */

/* A runtime turns faults into the foreign code's own exceptions: its handler
 * reads which fault it was from the saved state (the processor's trap number
 * and error code, not only the signal), lays the exception out on the
 * thread's stack, and changes the saved registers so that the thread goes on
 * somewhere else when the handler returns. Each case below makes one fault,
 * says what the handler was told, and whether the changed registers (the
 * instruction pointer, the stack pointer, an argument, one flag) were the
 * live ones afterwards. */

#define ARGUMENT 0x5152535455565758ull
#define OWN_STACK 65536u

static struct {
    volatile int count, sig, code, mcsize, carry_set, on_own, own_known, local_on_own;
    volatile uint64_t addr, trap, err, rip, uc, mc, local, flags_before, stack_low, stack_high;
} told;
static uint8_t *own_stack;                 /* where the handler sends the stack pointer */
static void (*volatile go_to)(void);       /* where it sends the instruction pointer */
static const char *volatile what, *volatile intel;
static volatile uint64_t fault_at;         /* the address the case faults on, 0 if it has none */
static stack_t signal_stack;               /* the signal stack of saved.on_signal_stack */

uint8_t saved_ymm_seen[32] __attribute__((used));
__attribute__((used, noreturn)) void saved_landed(uint64_t argument, uint64_t flags);
void saved_entry(void), saved_ymm_entry(void), saved_int3(void), saved_ud2(void);
__asm__(
    ".text\n"
    ".globl _saved_int3\n_saved_int3:\n  int3\n  ret\n"
    ".globl _saved_ud2\n_saved_ud2:\n  ud2\n  ret\n"
    /* The flags as the thread has them on arrival, before anything changes them. */
    ".globl _saved_entry\n_saved_entry:\n  pushfq\n  popq %rsi\n  jmp _saved_landed\n"
    ".globl _saved_ymm_entry\n_saved_ymm_entry:\n  vmovdqu %ymm0, _saved_ymm_seen(%rip)\n  jmp _saved_entry\n");

static void saved_handler(int sig, siginfo_t *si, void *ctx) {
    ucontext_t *uc = ctx;
    int local = 0;
    if (told.count++ > 0) _exit(3);        /* the fault came back: the changed instruction pointer was not taken */
    told.sig = sig; told.code = si->si_code; told.addr = (uint64_t)(uintptr_t)si->si_addr;
    told.trap = uc->uc_mcontext->__es.__trapno; told.err = uc->uc_mcontext->__es.__err;
    told.rip = uc->uc_mcontext->__ss.__rip; told.mcsize = (int)uc->uc_mcsize;
    told.uc = (uint64_t)(uintptr_t)uc; told.mc = (uint64_t)(uintptr_t)uc->uc_mcontext; told.local = (uint64_t)(uintptr_t)&local;
    told.stack_high = (uint64_t)(uintptr_t)pthread_get_stackaddr_np(pthread_self());
    told.stack_low = told.stack_high - pthread_get_stacksize_np(pthread_self());
    if (signal_stack.ss_size) {
        stack_t now;
        memset(&now, 0, sizeof now);
        told.own_known = sigaltstack(NULL, &now) == 0 && now.ss_sp == signal_stack.ss_sp && now.ss_size == signal_stack.ss_size;
        told.on_own = (now.ss_flags & SS_ONSTACK) != 0;
        told.local_on_own = (uintptr_t)&local - (uintptr_t)signal_stack.ss_sp < signal_stack.ss_size;
    }
    told.flags_before = uc->uc_mcontext->__ss.__rflags;
    told.carry_set = !(told.flags_before & 1);
    uc->uc_mcontext->__ss.__rflags = (told.flags_before & ~1ull) | (uint64_t)told.carry_set;
    uc->uc_mcontext->__ss.__rip = (uint64_t)(uintptr_t)go_to;
    uc->uc_mcontext->__ss.__rsp = (uint64_t)(uintptr_t)(own_stack + OWN_STACK - 64) - 8;
    uc->uc_mcontext->__ss.__rdi = ARGUMENT;
}

void saved_landed(uint64_t argument, uint64_t flags) {
    int local = 0;
    int stack_ok = (uintptr_t)&local - (uintptr_t)own_stack < OWN_STACK;
    int ok = argument == ARGUMENT && stack_ok && (int)(flags & 1) == told.carry_set;
/* Where an address lies: the thread's own stack, the signal stack, or neither. */
#define PLACE(a) ((a) >= told.stack_low && (a) < told.stack_high ? "the thread's stack" : \
    signal_stack.ss_size && (a) - (uint64_t)(uintptr_t)signal_stack.ss_sp < signal_stack.ss_size ? "the signal stack" : "NEITHER stack")
    printf("%s %s: the handler was told signal %d, code %d, trap %llu, error code 0x%llx", ok ? "OK" : "WRONG", what,
        told.sig, told.code, (unsigned long long)told.trap, (unsigned long long)told.err);
    if (fault_at) printf(", %s", told.addr == fault_at ? "the address that faulted" : "ANOTHER address than the one that faulted");
    if (fault_at && told.rip == fault_at) printf(" (it is the instruction's own)");
    if (what[0] == 'i' || what[0] == 'u') /* int3, undefined instruction */
        printf(", instruction pointer %lld byte(s) after the instruction's start", (long long)(told.rip - (uint64_t)(uintptr_t)(what[0] == 'i' ? saved_int3 : saved_ud2)));
    printf(" (an Intel Mac: %s). Saved state: %d bytes, %lld bytes %s the context. The context lies in %s, the saved state in %s, the handler runs in %s.",
        intel, told.mcsize, (long long)(told.mc < told.uc ? told.uc - told.mc : told.mc - told.uc), told.mc < told.uc ? "below" : "above",
        PLACE(told.uc), PLACE(told.mc), PLACE(told.local));
    if (signal_stack.ss_size)
        printf(" Signal stack: the system %s it when asked from the handler, says the thread %s on it, and the handler's frame %s in it.",
            told.own_known ? "names" : "DOES NOT name", told.on_own ? "is" : "IS NOT", told.local_on_own ? "is" : "IS NOT");
    printf(" After the handler returned: the argument register %s, the stack pointer %s, the carry flag %s.",
        argument == ARGUMENT ? "as set" : "NOT as set", stack_ok ? "as set" : "NOT as set", (int)(flags & 1) == told.carry_set ? "as set" : "NOT as set");
    if (go_to == saved_ymm_entry) {
        int upper = 1;
        for (int i = 16; i < 32; i++) upper &= saved_ymm_seen[i] == (uint8_t)(0xA0 + i);
        printf(" Upper half of ymm0: %s; after the handler returned, %s.",
            told.own_known < 0 ? "NOT passed to the handler (the plain saved state)" : told.own_known ? "passed to the handler as the program had it" : "passed to the handler, but NOT as the program had it",
            upper ? "as the handler set it" : "NOT as the handler set it");
    }
    printf("\n");
    fflush(stdout);
    _exit(0);
}

static void saved_arm(const char *name, const char *on_intel, uint64_t at) {
    what = name; intel = on_intel; fault_at = at;
    if (!go_to) go_to = saved_entry;
    own_stack = mmap(NULL, OWN_STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = saved_handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    static const int all[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP };
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) sigaction(all[i], &sa, NULL);
}
static void saved_not_reached(void) { printf("WRONG %s: no fault, the instruction ran", what); }

static void saved_read_unmapped(void) {
    uint8_t *page = mmap(NULL, PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    saved_arm("a read of unmapped memory", "SIGSEGV, trap 14, error code without bit 1", (uint64_t)(uintptr_t)page + 0x123);
    /* Unmapped last, with nothing mapped after it: a later mapping could take its place. */
    munmap(page, PAGE);
    (void)*(volatile uint8_t *)(page + 0x123);
    saved_not_reached();
}
static void saved_write_readonly(void) {
    uint8_t *page = mmap(NULL, PAGE, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    saved_arm("a write to a read-only page", "SIGBUS, trap 14, error code with bit 1", (uint64_t)(uintptr_t)page + 0x123);
    *(volatile uint8_t *)(page + 0x123) = 1;
    saved_not_reached();
}
static void saved_fetch(void) {
    uint8_t *page = mmap(NULL, PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    page[0] = 0xC3; /* ret */
    saved_arm("a call into a page that may not run", "SIGBUS, trap 14, error code with bit 4", (uint64_t)(uintptr_t)page);
    ((void (*)(void))(uintptr_t)page)();
    saved_not_reached();
}
static void saved_bad_address(void) {
    saved_arm("a read of an address no pointer can hold", "SIGSEGV, code 0, trap 13", 0);
    (void)*(volatile uint8_t *)(uintptr_t)0x0000900000000000ull;
    saved_not_reached();
}
static void saved_undefined(void) {
    saved_arm("undefined instruction", "SIGILL, trap 6, 0 bytes after", 0);
    saved_ud2();
    saved_not_reached();
}
static void saved_breakpoint(void) {
    saved_arm("int3", "SIGTRAP, trap 3, 1 byte after", 0);
    saved_int3();
    saved_not_reached();
}
static void saved_divide(void) {
    volatile int zero = 0, one = 1;
    saved_arm("a division by zero", "SIGFPE, code 7, trap 0", 0);
    one = one / zero;
    saved_not_reached();
}
static void saved_on_signal_stack(void) {
    signal_stack.ss_sp = mmap(NULL, OWN_STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    signal_stack.ss_size = OWN_STACK;
    sigaltstack(&signal_stack, NULL);
    saved_write_readonly();
}
/* The upper halves of the 256-bit registers are not in the plain saved
 * state: are they passed, and is a changed one live after the handler? */
static void saved_ymm_handler(int sig, siginfo_t *si, void *ctx) {
    ucontext_t *uc = ctx;
    if ((size_t)uc->uc_mcsize >= sizeof(struct __darwin_mcontext_avx64)) {
        struct __darwin_mcontext_avx64 *wide = (struct __darwin_mcontext_avx64 *)uc->uc_mcontext;
        uint8_t *upper = (uint8_t *)&wide->__fs.__fpu_ymmh0;
        told.own_known = 1;
        for (int i = 0; i < 16; i++) told.own_known &= upper[i] == (uint8_t)(0x50 + i);
        for (int i = 0; i < 16; i++) upper[i] = (uint8_t)(0xA0 + 16 + i);
    } else {
        told.own_known = -1;
    }
    saved_handler(sig, si, ctx);
}
static void saved_ymm(void) {
    /* Not asked of cpuid: a translator may run these instructions without saying so. */
    static uint8_t pattern[32];
    for (int i = 0; i < 32; i++) pattern[i] = (uint8_t)(0x40 + i);
    uint8_t *page = mmap(NULL, PAGE, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    go_to = saved_ymm_entry;
    saved_arm("a fault with a 256-bit register in use", "SIGBUS, trap 14, 1032 bytes of saved state or more", (uint64_t)(uintptr_t)page);
    struct sigaction sa;
    sigaction(SIGBUS, NULL, &sa);
    sa.sa_sigaction = saved_ymm_handler;
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    /* The register is loaded and the fault made with no compiled code in between. */
    __asm__ volatile("vmovdqu (%0), %%ymm0\n  movb $1, (%1)" : : "r"(pattern), "r"(page) : "xmm0", "memory");
    saved_not_reached();
}
/* What a runtime runs to put a thread's whole state back: the processor's
 * own save and restore of it. A crash here is an instruction the translator lacks. */
static sigjmp_buf state_escape;
static void state_jump(int sig, siginfo_t *si, void *ctx) { (void)si; (void)ctx; siglongjmp(state_escape, sig); }
static void saved_xsave(void) {
    /* Each instruction by itself, whatever cpuid says: an illegal one is said, and the next tried. */
    on_signal(SIGILL, state_jump);
    on_signal(SIGSEGV, state_jump);
    on_signal(SIGBUS, state_jump);
    uint8_t *image = mmap(NULL, PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    volatile uint32_t low = 0, high = 0;
    volatile int ran = 0, all = 0;
    printf("INFO cpuid says avx %d;", __builtin_cpu_supports("avx") ? 1 : 0);
#define STEP(name, ...) do { \
        all++; \
        int sig = sigsetjmp(state_escape, 1); \
        if (sig == 0) { __VA_ARGS__; ran++; printf(" %s ran;", name); } \
        else printf(" %s: signal %d;", name, sig); \
    } while (0)
    STEP("xgetbv", { uint32_t a = 0, d = 0; __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0)); low = a; high = d; });
    STEP("fxsave64", __asm__ volatile("fxsave64 (%0)" : : "r"(image) : "memory"));
    STEP("fxrstor64", __asm__ volatile("fxrstor64 (%0)" : : "r"(image) : "memory"));
    STEP("xsave64", __asm__ volatile("xsave64 (%0)" : : "r"(image + 4096), "a"(7u), "d"(0u) : "memory"));
    STEP("xrstor64", __asm__ volatile("xrstor64 (%0)" : : "r"(image + 4096), "a"(7u), "d"(0u) : "memory"));
#undef STEP
    uint64_t header;
    memcpy(&header, image + 4096 + 512, 8);
    printf(" %d of %d ran; enabled state 0x%llx, the saved image says 0x%llx is in it", (int)ran, (int)all,
        (unsigned long long)(((uint64_t)high << 32) | low), (unsigned long long)header);
}

static void group_saved(void) {
    run_case("saved", "read_unmapped", saved_read_unmapped);
    run_case("saved", "write_readonly", saved_write_readonly);
    run_case("saved", "fetch", saved_fetch);
    run_case("saved", "bad_address", saved_bad_address);
    run_case("saved", "undefined", saved_undefined);
    run_case("saved", "breakpoint", saved_breakpoint);
    run_case("saved", "divide", saved_divide);
    run_case("saved", "on_signal_stack", saved_on_signal_stack);
    run_case("saved", "ymm", saved_ymm);
    run_case("saved", "xsave", saved_xsave);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    static const struct { const char *name; void (*run)(void); } groups[] = {
        { "wait", group_wait }, { "thread", group_thread }, { "event", group_event }, { "region", group_region },
        { "address", group_address }, { "signal", group_signal }, { "saved", group_saved } };
    for (size_t g = 0; g < sizeof groups / sizeof groups[0]; g++) {
        int wanted = argc < 2;
        for (int i = 1; i < argc; i++) wanted |= strcmp(argv[i], groups[g].name) == 0;
        if (wanted) groups[g].run();
    }
    return 0;
}

#endif
