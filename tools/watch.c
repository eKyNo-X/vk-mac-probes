/* watch: runs a command and stops it after a number of seconds.
 *
 *   watch <seconds> <command> [arguments...]
 *
 * The command's output passes through. One line is added at the end:
 *   "WATCH exit N", "WATCH CRASH signal N" or "WATCH HANG stopped after N s".
 * macOS has no `timeout` command; this is the part of it the probes need.
 */
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: watch <seconds> <command> [arguments...]\n");
        return 2;
    }
    int seconds = atoi(argv[1]);
    fflush(stdout);
    pid_t child = fork();
    if (child < 0) { perror("fork"); return 2; }
    if (child == 0) {
        setpgid(0, 0); /* its own group, so that what it starts stops with it */
        execvp(argv[2], argv + 2);
        fprintf(stderr, "cannot run %s\n", argv[2]);
        _exit(127);
    }
    setpgid(child, child);
    int status = 0, hung = 0;
    for (int tenths = 0;; tenths++) {
        pid_t done = waitpid(child, &status, WNOHANG);
        if (done == child) break;
        if (done < 0 && errno != EINTR) { perror("waitpid"); return 2; }
        if (tenths >= seconds * 10) {
            hung = 1;
            kill(-child, SIGKILL);
            kill(child, SIGKILL);
            while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
            break;
        }
        struct timespec nap = { 0, 100000000 };
        nanosleep(&nap, NULL);
    }
    if (hung) printf("WATCH HANG stopped after %d s\n", seconds);
    else if (WIFSIGNALED(status)) printf("WATCH CRASH signal %d\n", WTERMSIG(status));
    else printf("WATCH exit %d\n", WEXITSTATUS(status));
    return hung ? 124 : WIFSIGNALED(status) ? 125 : WEXITSTATUS(status);
}
