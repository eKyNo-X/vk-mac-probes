/* Shared by the processor probes: one process per case, so that a case that
 * crashes or hangs costs only itself, and the saved registers of a signal. */
#ifndef PROBE_COMMON_H
#define PROBE_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/ucontext.h>
#define CTX_RIP(uc) ((uc)->uc_mcontext->__ss.__rip)
#define CTX_RAX(uc) ((uc)->uc_mcontext->__ss.__rax)
#define CTX_RDX(uc) ((uc)->uc_mcontext->__ss.__rdx)
#define CTX_XMM0(uc) ((uint8_t *)&(uc)->uc_mcontext->__fs.__fpu_xmm0)
#else
#include <ucontext.h>
#define CTX_RIP(uc) ((uc)->uc_mcontext.gregs[REG_RIP])
#define CTX_RAX(uc) ((uc)->uc_mcontext.gregs[REG_RAX])
#define CTX_RDX(uc) ((uc)->uc_mcontext.gregs[REG_RDX])
#define CTX_XMM0(uc) ((uint8_t *)&(uc)->uc_mcontext.fpregs->_xmm[0])
#endif

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#ifndef CASE_SECONDS
#define CASE_SECONDS 15
#endif

/* Runs `fn` in a child. The child prints the rest of the line; if it dies
 * first, the parent says how. */
__attribute__((unused)) static void run_case(const char *group, const char *name, void (*fn)(void)) {
    printf("CASE %s.%s: ", group, name);
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { printf("SKIP cannot fork\n"); return; }
    if (pid == 0) {
        alarm(CASE_SECONDS);
        fn();
        printf("\n");
        fflush(stdout);
        _exit(0);
    }
    /* The child stops itself with alarm(); should that not be enough, the parent kills it. */
    int status = 0, killed = 0;
    for (int tenths = 0;; tenths++) {
        pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno != EINTR) break;
        if (tenths == (CASE_SECONDS + 3) * 10) { kill(pid, SIGKILL); killed = 1; }
        struct timespec nap = { 0, 100000000 };
        nanosleep(&nap, NULL);
    }
    if (WIFSIGNALED(status)) {
        if (WTERMSIG(status) == SIGALRM || killed) printf(" -> HANG (stopped after %d s)\n", CASE_SECONDS);
        else printf(" -> CRASH (signal %d)\n", WTERMSIG(status));
    } else if (WEXITSTATUS(status) != 0) {
        printf(" -> EXIT %d\n", WEXITSTATUS(status));
    }
    fflush(stdout);
}

__attribute__((unused)) static inline uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

__attribute__((unused)) static inline void on_signal(int sig, void (*handler)(int, siginfo_t *, void *)) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(sig, &sa, NULL);
}

#endif
