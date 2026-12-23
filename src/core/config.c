#include "core/config.h"
#include "core/logging.h"
#include "core/threefry.h"
#include "backend/device.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#else
#include <unistd.h>
#endif

static DeviceType g_default_device    = DEVICE_CPU;
static DType g_default_dtype          = DTYPE_FLOAT32;
static uint64_t g_rng_seed            = 0;
static bool g_rng_seeded              = false;
static pthread_mutex_t g_config_mutex = PTHREAD_MUTEX_INITIALIZER;

/**
 * Set the global default device for new tensors and propagate it to the backend.
 * @param device (DeviceType)
 * @return (void)
 */
void cml_set_default_device(DeviceType device) {
    pthread_mutex_lock(&g_config_mutex);
    g_default_device = device;
    pthread_mutex_unlock(&g_config_mutex);
    device_set_default(device);
}

/**
 * Return the current global default device.
 * @return (DeviceType)
 */
DeviceType cml_get_default_device(void) {
    pthread_mutex_lock(&g_config_mutex);
    DeviceType d = g_default_device;
    pthread_mutex_unlock(&g_config_mutex);
    return d;
}

/**
 * Set the global default dtype for new tensors.
 * @param dtype (DType)
 * @return (void)
 */
void cml_set_default_dtype(DType dtype) {
    pthread_mutex_lock(&g_config_mutex);
    g_default_dtype = dtype;
    pthread_mutex_unlock(&g_config_mutex);
}

/**
 * Return the current global default dtype.
 * @return (DType)
 */
DType cml_get_default_dtype(void) {
    pthread_mutex_lock(&g_config_mutex);
    DType d = g_default_dtype;
    pthread_mutex_unlock(&g_config_mutex);
    return d;
}

/**
 * Seed all RNGs (libc rand, threefry global) for reproducible runs.
 * @param seed (uint64_t)
 * @return (void)
 */
void cml_seed(uint64_t seed) {
    pthread_mutex_lock(&g_config_mutex);
    g_rng_seed   = seed;
    g_rng_seeded = true;
    srand((unsigned int)seed);
    pthread_mutex_unlock(&g_config_mutex);
    cml_rng_set_global_seed(seed);
}

/**
 * Return the active seed, deriving one from the clock on first use if unseeded.
 * @return (uint64_t)
 */
uint64_t cml_random_seed(void) {
    pthread_mutex_lock(&g_config_mutex);
    if (!g_rng_seeded) {
        g_rng_seed   = (uint64_t)time(NULL) ^ (uint64_t)clock();
        g_rng_seeded = true;
        srand((unsigned int)g_rng_seed);
    }
    uint64_t s = g_rng_seed;
    pthread_mutex_unlock(&g_config_mutex);
    return s;
}

static char g_temp_dir[256];
static pthread_once_t g_temp_dir_once = PTHREAD_ONCE_INIT;

/**
 * Resolve the temp directory once from TMPDIR (then TMP/TEMP on Windows), else /tmp.
 * @return (void)
 */
static void temp_dir_init(void) {
    const char* names[] = {
        "TMPDIR",
#ifdef _WIN32
        "TMP",
        "TEMP",
#endif
    };
    const char* dir = NULL;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]) && !dir; i++) {
        const char* v = getenv(names[i]);
        if (v && v[0] && strlen(v) < sizeof(g_temp_dir))
            dir = v;
    }
    snprintf(g_temp_dir, sizeof(g_temp_dir), "%s", dir ? dir : "/tmp");
    size_t n = strlen(g_temp_dir);
    while (n > 1 && (g_temp_dir[n - 1] == '/' || g_temp_dir[n - 1] == '\\'))
        g_temp_dir[--n] = '\0';
}

/**
 * Return the temporary directory: $TMPDIR (TMP or TEMP on Windows), else /tmp; no trailing slash.
 * @return (const char*)
 */
const char* cml_temp_dir(void) {
    pthread_once(&g_temp_dir_once, temp_dir_init);
    return g_temp_dir;
}

/**
 * Create a private directory named after prefix under the temporary directory.
 * @param out (char*) - receives the path
 * @param size (size_t)
 * @param prefix (const char*)
 * @return (bool)
 */
bool cml_make_temp_dir(char* out, size_t size, const char* prefix) {
    int n = snprintf(out, size, "%s/%s_XXXXXX", cml_temp_dir(), prefix);
    if (n < 0 || (size_t)n >= size)
        return false;
#ifdef _WIN32
    return _mktemp_s(out, (size_t)n + 1) == 0 && _mkdir(out) == 0;
#else
    return mkdtemp(out) != NULL;
#endif
}
