#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <sys/wait.h>

#include "ops/ir/process_replay.h"
#include "test_harness.h"

static char g_tmpdir[768];

static void make_tmpdir(const char* suffix) {
    snprintf(g_tmpdir, sizeof(g_tmpdir), "%s/cml_pr_test_%s_XXXXXX", test_tmp_dir(), suffix);
    if (!mkdtemp(g_tmpdir)) {
        fprintf(stderr, "Failed to create temp dir\n");
        exit(1);
    }
}

static void rmdir_recursive(const char* path) {
    DIR* d = opendir(path);
    if (!d)
        return;

    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
            continue;
        char full[4224];
        snprintf(full, sizeof(full), "%s/%s", path, ent->d_name);
        struct stat st;
        if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
            rmdir_recursive(full);
        } else {
            unlink(full);
        }
    }
    closedir(d);
    rmdir(path);
}

static int count_kernel_files(const char* dir) {
    DIR* d = opendir(dir);
    if (!d)
        return 0;

    int count = 0;
    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        size_t len = strlen(ent->d_name);
        if (len > 7 && strcmp(ent->d_name + len - 7, ".kernel") == 0)
            count++;
    }
    closedir(d);
    return count;
}

static int test_record_and_count(void) {
    make_tmpdir("rec");
    cml_process_replay_enable(g_tmpdir);

    cml_process_replay_record("matmul_f32", "kernel void matmul() {}", 23);
    cml_process_replay_record("relu_f32", "kernel void relu() {}", 22);
    cml_process_replay_record("add_f32", "kernel void add() {}", 21);

    cml_process_replay_disable();

    int n = count_kernel_files(g_tmpdir);
    rmdir_recursive(g_tmpdir);
    return n == 3;
}

static int test_same_kernel_same_file(void) {
    make_tmpdir("dup");
    cml_process_replay_enable(g_tmpdir);

    cml_process_replay_record("relu_v1", "kernel void relu() {}", 22);
    cml_process_replay_record("relu_v1", "kernel void relu() {}", 22);

    cml_process_replay_disable();

    int n = count_kernel_files(g_tmpdir);
    rmdir_recursive(g_tmpdir);
    return n == 1;
}

static void record_kernels(const char* dir, const char* k1, const char* k2) {
    cml_process_replay_enable(dir);
    cml_process_replay_record("k1", k1, 8);
    if (k2)
        cml_process_replay_record("k2", k2, 8);
    cml_process_replay_disable();
}

/**
 * Compare a run of kernels k1 and k2 (NULL to omit) against reference sources.
 * @param tag (const char*) - names the temp directories
 * @param ref2 (const char*) - k2 in the reference run, whose k1 is "source_a"
 * @param k1 (const char*)
 * @param k2 (const char*)
 * @return (int) mismatches, or -1 on failure
 */
static int replay_mismatches(const char* tag, const char* ref2, const char* k1, const char* k2) {
    char dir_a[768], dir_b[768];
    snprintf(dir_a, sizeof(dir_a), "%s/cml_pr_%s_a_XXXXXX", test_tmp_dir(), tag);
    snprintf(dir_b, sizeof(dir_b), "%s/cml_pr_%s_b_XXXXXX", test_tmp_dir(), tag);
    if (!mkdtemp(dir_a) || !mkdtemp(dir_b))
        return -1;

    record_kernels(dir_a, "source_a", ref2);
    record_kernels(dir_b, k1, k2);
    int result = cml_process_replay_compare(dir_b, dir_a);

    rmdir_recursive(dir_a);
    rmdir_recursive(dir_b);
    return result;
}

static int test_compare_match(void) {
    return replay_mismatches("cmp", "source_b", "source_a", "source_b") == 0;
}

static int test_compare_mismatch(void) {
    int result = replay_mismatches("mis", NULL, "source_X", NULL);
    if (result != 1)
        printf("(mismatches=%d, want exactly 1 changed kernel) ", result);
    return result == 1;
}

static int test_compare_missing_output(void) {
    return replay_mismatches("mso", "source_b", "source_a", NULL) > 0;
}

static int test_enable_disable(void) {
    make_tmpdir("endis");
    cml_process_replay_enable(g_tmpdir);
    cml_process_replay_record("k1", "aaa", 3);
    cml_process_replay_disable();
    cml_process_replay_record("k2", "bbb", 3);

    int n = count_kernel_files(g_tmpdir);
    rmdir_recursive(g_tmpdir);
    return n == 1;
}

/**
 * Without PROCESS_REPLAY_DIR, records go to cml_process_replay under the temp directory.
 * @return (int)
 */
static int test_env_default_dir_under_temp_dir(void) {
    pid_t pid = fork();
    if (pid < 0)
        return 0;
    if (pid == 0) {
        setenv("PROCESS_REPLAY", "1", 1);
        unsetenv("PROCESS_REPLAY_DIR");
        char name[64], dir[1024], path[1152];
        snprintf(name, sizeof(name), "cml_pr_env_%ld", (long)getpid());
        snprintf(dir, sizeof(dir), "%s/cml_process_replay", cml_temp_dir());
        snprintf(path, sizeof(path), "%s/%s.kernel", dir, name);
        cml_process_replay_record(name, "src", 3);
        cml_process_replay_disable();
        int ok = access(path, F_OK) == 0;
        remove(path);
        rmdir(dir);
        _exit(ok ? 0 : 1);
    }
    int status = 0;
    return waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main(void) {
    printf("=== Process Replay Tests ===\n");

    TEST(env_default_dir_under_temp_dir);
    TEST(record_and_count);
    TEST(same_kernel_same_file);
    TEST(compare_match);
    TEST(compare_mismatch);
    TEST(compare_missing_output);
    TEST(enable_disable);

    return TEST_SUMMARY();
}
