#include "ops/ir/process_replay.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include "core/serialization.h"
#include "core/config.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>
#include <stdbool.h>
#ifdef _WIN32
#include <direct.h>
#define mkdir(path, mode) _mkdir(path)
#endif
#include <stdint.h>
#include <ctype.h>
#include "alloc/cml_allocator.h"

#define HEADER_MAGIC "CMLPR001"
#define KERNEL_FILE_EXT ".kernel"

static pthread_mutex_t g_replay_lock = PTHREAD_MUTEX_INITIALIZER;
static bool g_replay_enabled         = false;
static char g_output_dir[4096];

/**
 * Create the directory if it does not already exist.
 * @param path (const char*)
 * @return (void)
 */
static void ensure_dir(const char* path) {
    struct stat st;
    if (stat(path, &st) != 0) {
        mkdir(path, 0700);
    }
}

/**
 * Enable kernel-source recording into `output_dir` (created if needed).
 * @param output_dir (const char*)
 * @return (void)
 */
void cml_process_replay_enable(const char* output_dir) {
    pthread_mutex_lock(&g_replay_lock);

    if (!output_dir || output_dir[0] == '\0') {
        pthread_mutex_unlock(&g_replay_lock);
        return;
    }

    snprintf(g_output_dir, sizeof(g_output_dir), "%s", output_dir);
    ensure_dir(g_output_dir);
    g_replay_enabled = true;

    LOG_INFO("Process replay recording to %s", g_output_dir);
    pthread_mutex_unlock(&g_replay_lock);
}

/**
 * Disable kernel-source recording.
 * @return (void)
 */
void cml_process_replay_disable(void) {
    pthread_mutex_lock(&g_replay_lock);
    g_replay_enabled = false;
    pthread_mutex_unlock(&g_replay_lock);
}

/**
 * One-time lazy init: enable replay from PROCESS_REPLAY[_DIR] env vars.
 * @return (void)
 */
static void check_env_init_once(void) {
    const char* env = getenv("PROCESS_REPLAY");
    if (!env || env[0] == '\0')
        return;

    const char* dir = getenv("PROCESS_REPLAY_DIR");
    static char fallback[512];
    if (!dir || dir[0] == '\0') {
        snprintf(fallback, sizeof(fallback), "%s/cml_process_replay", cml_temp_dir());
        dir = fallback;
    }

    cml_process_replay_enable(dir);
}

/**
 * Run the env-var check exactly once, safely across threads.
 * @return (void)
 */
static void check_env_init(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, check_env_init_once);
}

/**
 * Write a kernel's source (with a metadata header) to a file keyed by its source hash.
 * @param kernel_name (const char*)
 * @param source (const char*)
 * @param source_len (size_t)
 * @return (void)
 */
void cml_process_replay_record(const char* kernel_name, const char* source, size_t source_len) {
    check_env_init();
    if (!source && source_len > 0)
        return;

    pthread_mutex_lock(&g_replay_lock);
    if (!g_replay_enabled) {
        pthread_mutex_unlock(&g_replay_lock);
        return;
    }

    char name[128];
    size_t n = 0;
    for (const char* p = kernel_name ? kernel_name : "unknown"; *p && n + 1 < sizeof(name); p++)
        name[n++] = (isalnum((unsigned char)*p) || *p == '_' || *p == '-') ? *p : '_';
    name[n] = '\0';

    char path[4224];
    int plen = snprintf(path, sizeof(path), "%s/%s%s", g_output_dir, name, KERNEL_FILE_EXT);
    if (plen < 0 || (size_t)plen >= sizeof(path)) {
        LOG_WARNING("Process replay: output path too long for %s", name);
        pthread_mutex_unlock(&g_replay_lock);
        return;
    }

    FILE* f = cml_atomic_open(path);
    if (!f) {
        LOG_WARNING("Process replay: failed to write %s", path);
        pthread_mutex_unlock(&g_replay_lock);
        return;
    }

    time_t now = time(NULL);
    fprintf(f, "%s\n", HEADER_MAGIC);
    fprintf(f, "name: %s\n", kernel_name ? kernel_name : "unknown");
    fprintf(f, "timestamp: %ld\n", (long)now);
    fprintf(f, "source_len: %zu\n", source_len);
    fprintf(f, "---\n");
    bool wrote = fwrite(source, 1, source_len, f) == source_len;
    if (cml_atomic_commit(f, path, wrote) == 0)
        LOG_DEBUG("Process replay: recorded %s -> %s", name, path);
    else
        LOG_WARNING("Process replay: failed to write %s", path);
    pthread_mutex_unlock(&g_replay_lock);
}

/**
 * Read a recorded kernel file and return just the source body past the header (caller frees).
 * @param path (const char*)
 * @param out_source (char**)
 * @param out_len (size_t*)
 * @return (int)
 */
static int read_kernel_file(const char* path, char** out_source, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return -1;

    fseek(f, 0, SEEK_END);
    long total = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (total <= 0) {
        fclose(f);
        return -1;
    }

    char* buf = cml_malloc((size_t)total + 1);
    if (!buf) {
        fclose(f);
        return -1;
    }

    size_t read = fread(buf, 1, (size_t)total, f);
    fclose(f);
    buf[read] = '\0';

    char* sep = strstr(buf, "---\n");
    if (!sep) {
        cml_free(buf);
        return -1;
    }

    char* body      = sep + 4;
    size_t body_len = read - (size_t)(body - buf);

    *out_source = cml_malloc(body_len + 1);
    if (!*out_source) {
        cml_free(buf);
        return -1;
    }
    memcpy(*out_source, body, body_len);
    (*out_source)[body_len] = '\0';
    *out_len                = body_len;

    cml_free(buf);
    return 0;
}

/**
 * Compare kernels recorded under the same name in two directories; returns the number of
 * changed, missing and new kernels (or -1 on error), for detecting codegen regressions.
 * @param output_dir (const char*)
 * @param baseline_dir (const char*)
 * @return (int)
 */
int cml_process_replay_compare(const char* output_dir, const char* baseline_dir) {
    if (!output_dir || !baseline_dir)
        return -1;

    DIR* dir = opendir(baseline_dir);
    if (!dir) {
        LOG_ERROR("Process replay: cannot open baseline dir %s", baseline_dir);
        return -1;
    }

    int mismatches = 0;
    int compared   = 0;
    struct dirent* ent;

    while ((ent = readdir(dir)) != NULL) {
        size_t namelen = strlen(ent->d_name);
        size_t extlen  = strlen(KERNEL_FILE_EXT);
        if (namelen <= extlen)
            continue;
        if (strcmp(ent->d_name + namelen - extlen, KERNEL_FILE_EXT) != 0)
            continue;

        char baseline_path[4224];
        char output_path[4224];
        snprintf(baseline_path, sizeof(baseline_path), "%s/%s", baseline_dir, ent->d_name);
        snprintf(output_path, sizeof(output_path), "%s/%s", output_dir, ent->d_name);

        char* baseline_src  = NULL;
        char* output_src    = NULL;
        size_t baseline_len = 0;
        size_t output_len   = 0;

        if (read_kernel_file(baseline_path, &baseline_src, &baseline_len) != 0) {
            LOG_WARNING("Process replay: cannot read baseline %s", baseline_path);
            continue;
        }

        if (read_kernel_file(output_path, &output_src, &output_len) != 0) {
            LOG_ERROR("Process replay: missing output for %s", ent->d_name);
            cml_free(baseline_src);
            mismatches++;
            continue;
        }

        compared++;

        if (baseline_len != output_len || memcmp(baseline_src, output_src, baseline_len) != 0) {
            LOG_ERROR("Process replay: MISMATCH in %s", ent->d_name);
            mismatches++;
        }

        cml_free(baseline_src);
        cml_free(output_src);
    }

    closedir(dir);

    dir = opendir(output_dir);
    while (dir && (ent = readdir(dir)) != NULL) {
        size_t namelen = strlen(ent->d_name);
        size_t extlen  = strlen(KERNEL_FILE_EXT);
        if (namelen <= extlen || strcmp(ent->d_name + namelen - extlen, KERNEL_FILE_EXT) != 0)
            continue;
        char baseline_path[4224];
        snprintf(baseline_path, sizeof(baseline_path), "%s/%s", baseline_dir, ent->d_name);
        struct stat st;
        if (stat(baseline_path, &st) != 0) {
            LOG_ERROR("Process replay: new kernel %s not in baseline", ent->d_name);
            mismatches++;
        }
    }
    if (dir)
        closedir(dir);

    if (mismatches == 0) {
        LOG_INFO("Process replay: %d kernels compared, all match", compared);
    } else {
        LOG_ERROR("Process replay: %d/%d kernels mismatched", mismatches, compared);
    }

    return mismatches;
}
