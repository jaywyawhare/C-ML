#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include "core/config.h"
#include "test_harness.h"

/**
 * Check cml_temp_dir() in a fresh child process with TMPDIR set.
 * @param value (const char*) - TMPDIR, unset when NULL
 * @param want (const char*) - expected directory
 * @return (int)
 */
static int temp_dir_case(const char* value, const char* want) {
    pid_t pid = fork();
    if (pid < 0)
        return 0;
    if (pid == 0) {
        if (value)
            setenv("TMPDIR", value, 1);
        else
            unsetenv("TMPDIR");
        _exit(strcmp(cml_temp_dir(), want) == 0 ? 0 : 1);
    }
    int status = 0;
    return waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/** Unset or empty TMPDIR falls back to /tmp. */
static int test_fallback(void) { return temp_dir_case(NULL, "/tmp") && temp_dir_case("", "/tmp"); }

/** TMPDIR is used as is, minus trailing slashes; the root stays "/". */
static int test_tmpdir_trailing_slash(void) {
    return temp_dir_case("/some/dir", "/some/dir") && temp_dir_case("/some/dir///", "/some/dir") &&
           temp_dir_case("/", "/");
}

/** A TMPDIR too long for the internal buffer is ignored instead of truncated. */
static int test_tmpdir_too_long(void) {
    char longdir[400];
    memset(longdir, 'a', sizeof(longdir) - 1);
    longdir[0]                   = '/';
    longdir[sizeof(longdir) - 1] = '\0';
    return temp_dir_case(longdir, "/tmp");
}

/** test_tmp_path gives a stable, writable path inside a per-process directory under cml_temp_dir().
 */
static int test_tmp_path_is_private(void) {
    const char* p   = test_tmp_path("probe.bin");
    const char* tmp = cml_temp_dir();
    size_t n        = strlen(tmp);
    int ok          = p == test_tmp_path("probe.bin") && strncmp(p, tmp, n) == 0 && p[n] == '/' &&
             strstr(p, "/cml_test_") && strcmp(p + strlen(p) - 10, "/probe.bin") == 0;
    FILE* f = fopen(p, "wb");
    ok      = ok && f != NULL;
    if (f)
        fclose(f);
    remove(p);
    return ok;
}

int main(void) {
    printf("=== cml_temp_dir ===\n");
    TEST(fallback);
    TEST(tmpdir_trailing_slash);
    TEST(tmpdir_too_long);
    TEST(tmp_path_is_private);
    return TEST_SUMMARY();
}
