/**
 * Test counters and reporting macros shared by the test programs.
 */
#ifndef CML_TEST_HARNESS_H
#define CML_TEST_HARNESS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <dirent.h>
#endif

const char* cml_temp_dir(void);

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST_CASE(name)                                                                            \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-55s ", #name);                                                                 \
        fflush(stdout);                    \
        if (test_##name()) {                                                                       \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else {                                                                                   \
            printf("[FAIL]\n");                                                                    \
        }                                                                                          \
    } while (0)

#define TEST(name) TEST_CASE(name)

#define CHECK(name, cond)                                                                          \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-55s ", name);                                                                  \
        if (cond) {                                                                                \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else {                                                                                   \
            printf("[FAIL]\n");                                                                    \
        }                                                                                          \
    } while (0)

/** Storage for this process's private scratch directory path (empty until first use). */
static inline char* test_tmp_dir_buf(void) {
    static char dir[512];
    return dir;
}

/** atexit hook: delete the entries the tests left in the scratch directory, then the directory. */
static inline void test_tmp_dir_remove(void) {
    const char* dir = test_tmp_dir_buf();
#ifdef _WIN32
    _rmdir(dir);
#else
    DIR* d = opendir(dir);
    if (d) {
        char path[1024];
        for (struct dirent* e; (e = readdir(d)) != NULL;) {
            if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
                snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
                remove(path);
            }
        }
        closedir(d);
    }
    remove(dir);
#endif
}

/**
 * Return a scratch directory private to this process under cml_temp_dir() (honours TMPDIR), created
 * on first use; at exit its files (and empty subdirectories) and the directory itself are removed.
 */
static inline const char* test_tmp_dir(void) {
    char* dir = test_tmp_dir_buf();
    if (dir[0])
        return dir;
#ifdef _WIN32
    snprintf(dir, 512, "%s/cml_test_%d", cml_temp_dir(), _getpid());
    int ok = _mkdir(dir) == 0;
#else
    snprintf(dir, 512, "%s/cml_test_XXXXXX", cml_temp_dir());
    int ok = mkdtemp(dir) != NULL;
#endif
    if (!ok) {
        fprintf(stderr, "test_tmp_dir: cannot create %s\n", dir);
        abort();
    }
    atexit(test_tmp_dir_remove);
    return dir;
}

/**
 * Return "<test_tmp_dir()>/<name>": a temp path no other process can collide with. The same name
 * always yields the same pointer; a name ending in XXXXXX stays a valid mkdtemp/mkstemp template.
 */
static inline const char* test_tmp_path(const char* name) {
    static struct {
        char name[128];
        char path[640];
    } cache[128];
    static int count = 0;
    for (int i = 0; i < count; i++)
        if (strcmp(cache[i].name, name) == 0)
            return cache[i].path;
    if (count == (int)(sizeof(cache) / sizeof(cache[0])) || strlen(name) >= sizeof(cache[0].name)) {
        fprintf(stderr, "test_tmp_path: too many or too long names (%s)\n", name);
        abort();
    }
    snprintf(cache[count].name, sizeof(cache[count].name), "%s", name);
    snprintf(cache[count].path, sizeof(cache[count].path), "%s/%s", test_tmp_dir(), name);
    return cache[count++].path;
}

#define TEST_SUMMARY()                                                                             \
    (printf("\nResults: %d/%d passed\n", tests_passed, tests_run),                                 \
     tests_passed == tests_run ? 0 : 1)

#endif
