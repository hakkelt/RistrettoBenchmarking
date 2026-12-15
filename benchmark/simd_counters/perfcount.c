/*
 * perfcount: count hardware events over a command and every thread and process it starts.
 *
 *   perfcount -o OUT [-e EV1,EV2,...] -- command [args...]
 *
 * The events (libpfm4 names; the default list is DEFAULT_EVENTS) are opened on the child before
 * it execs, with inherit set, so threads and child processes created later are counted too, and
 * enable_on_exec, so the launcher's own fork is not. Only user-space counts are taken
 * (exclude_kernel, exclude_hv), which perf_event_paranoid = 2 allows for one's own processes.
 *
 * Every SIGUSR1 the launcher receives appends one line to OUT with the current totals; the command
 * marks a region by signalling the launcher, whose pid it finds in PERFCOUNT_PID and whose output
 * in PERFCOUNT_OUT, before and after it, and waits for the line to appear (see Counters.jl). A last line is
 * appended when the command exits. Each line is
 *
 *   <seq> <event>=<value>:<time_enabled>:<time_running> ...
 *
 * time_running < time_enabled means the kernel multiplexed the event and the value is a sample.
 *
 * Build: gcc -O2 -o perfcount perfcount.c -I$PAPI/include -L$PAPI/lib64 -lpfm -Wl,-rpath,$PAPI/lib64
 */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <perfmon/pfmlib_perf_event.h>

#define MAXEV 16
static const char *DEFAULT_EVENTS =
    "RETIRED_SSE_AVX_FLOPS:ANY,RETIRED_MMX_FP_INSTRUCTIONS:SSE_INSTR,"
    "perf::INSTRUCTIONS,perf::CYCLES";

static int nev = 0;
static int fds[MAXEV];
static char *names[MAXEV];
static FILE *out;
static long seq = 0;
static volatile sig_atomic_t pending = 0;

static void on_usr1(int sig) { (void)sig; pending++; }

static void snapshot(void) {
    fprintf(out, "%ld", seq++);
    for (int i = 0; i < nev; i++) {
        uint64_t v[3] = {0, 0, 0};
        if (read(fds[i], v, sizeof v) != (ssize_t)sizeof v) { v[0] = v[1] = v[2] = 0; }
        fprintf(out, " %s=%llu:%llu:%llu", names[i], (unsigned long long)v[0],
                (unsigned long long)v[1], (unsigned long long)v[2]);
    }
    fputc('\n', out);
    fflush(out);
}

int main(int argc, char **argv) {
    const char *outpath = NULL, *events = DEFAULT_EVENTS;
    int a = 1;
    for (; a < argc; a++) {
        if (!strcmp(argv[a], "--")) { a++; break; }
        if (!strcmp(argv[a], "-o") && a + 1 < argc) outpath = argv[++a];
        else if (!strcmp(argv[a], "-e") && a + 1 < argc) events = argv[++a];
        else { fprintf(stderr, "perfcount: unknown argument %s\n", argv[a]); return 2; }
    }
    if (!outpath || a >= argc) {
        fprintf(stderr, "usage: perfcount -o OUT [-e EV,...] -- command [args...]\n");
        return 2;
    }
    out = fopen(outpath, "a");
    if (!out) { perror("perfcount: open output"); return 2; }
    if (pfm_initialize() != PFM_SUCCESS) { fprintf(stderr, "perfcount: pfm_initialize failed\n"); return 2; }

    /* The child waits on this pipe until its counters are open. */
    int go[2];
    if (pipe(go)) { perror("perfcount: pipe"); return 2; }
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr1;
    sigaction(SIGUSR1, &sa, NULL);

    /* The command finds the launcher and its output through these, to mark regions. */
    char pidbuf[32];
    snprintf(pidbuf, sizeof pidbuf, "%ld", (long)getpid());
    setenv("PERFCOUNT_PID", pidbuf, 1);
    setenv("PERFCOUNT_OUT", outpath, 1);

    pid_t child = fork();
    if (child < 0) { perror("perfcount: fork"); return 2; }
    if (child == 0) {
        char c;
        close(go[1]);
        if (read(go[0], &c, 1) != 1) _exit(127);
        close(go[0]);
        execvp(argv[a], argv + a);
        perror("perfcount: exec");
        _exit(127);
    }
    close(go[0]);

    char *list = strdup(events);
    for (char *tok = strtok(list, ","); tok && nev < MAXEV; tok = strtok(NULL, ",")) {
        struct perf_event_attr attr;
        memset(&attr, 0, sizeof attr);
        pfm_perf_encode_arg_t arg;
        memset(&arg, 0, sizeof arg);
        arg.attr = &attr;
        arg.size = sizeof arg;
        int r = pfm_get_os_event_encoding(tok, PFM_PLM3, PFM_OS_PERF_EVENT, &arg);
        if (r != PFM_SUCCESS) {
            fprintf(stderr, "perfcount: cannot encode %s: %s\n", tok, pfm_strerror(r));
            kill(child, SIGKILL);
            return 2;
        }
        attr.size = sizeof attr;
        attr.disabled = 1;
        attr.enable_on_exec = 1;
        attr.inherit = 1;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        int fd = (int)syscall(__NR_perf_event_open, &attr, child, -1, -1, 0);
        if (fd < 0) {
            fprintf(stderr, "perfcount: perf_event_open %s (type %u config 0x%llx): %s\n", tok,
                    attr.type, (unsigned long long)attr.config, strerror(errno));
            kill(child, SIGKILL);
            return 2;
        }
        fprintf(stderr, "perfcount: %s = type %u config 0x%llx\n", tok, attr.type,
                (unsigned long long)attr.config);
        fds[nev] = fd;
        names[nev] = strdup(tok);
        nev++;
    }
    if (write(go[1], "g", 1) != 1) { perror("perfcount: start child"); return 2; }
    close(go[1]);

    int status = 0;
    for (;;) {
        pid_t w = waitpid(child, &status, 0);
        while (pending > 0) { pending--; snapshot(); }
        if (w == child) break;
        if (w < 0 && errno != EINTR) { perror("perfcount: waitpid"); return 2; }
    }
    snapshot();
    fclose(out);
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}
