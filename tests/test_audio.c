#include <math.h>
#include <stdio.h>
#include <signal.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include "core/audio_io.h"
#include "core/image_io.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static const unsigned char WAV_REF[] = {
    82, 73, 70, 70, 40,  0,  0, 0, 87, 65, 86, 69, 102, 109, 116, 32, 16, 0, 0, 0, 1, 0,  1, 0,
    64, 31, 0,  0,  128, 62, 0, 0, 2,  0,  16, 0,  100, 97,  116, 97, 4,  0, 0, 0, 0, 64, 0, 192};

static int test_load_python_ref(void) {
    FILE* f = fopen(test_tmp_path("cml_test_ref.wav"), "wb");
    if (!f)
        return 0;
    fwrite(WAV_REF, 1, sizeof WAV_REF, f);
    fclose(f);
    int frames = 0, ch = 0, rate = 0;
    float* s = cml_wav_load(test_tmp_path("cml_test_ref.wav"), &frames, &ch, &rate);
    int ok   = s && frames == 2 && ch == 1 && rate == 8000 && fabsf(s[0] - 0.5f) < 1e-4f &&
             fabsf(s[1] + 0.5f) < 1e-4f;
    cml_free(s);
    return ok;
}

static int test_round_trip(void) {
    float samples[] = {0.25f, -0.75f, 1.0f, -1.0f};
    int ok          = cml_wav_save(test_tmp_path("cml_test_rt.wav"), samples, 2, 2, 44100) == 0;
    int frames = 0, ch = 0, rate = 0;
    float* s = cml_wav_load(test_tmp_path("cml_test_rt.wav"), &frames, &ch, &rate);
    ok &= s && frames == 2 && ch == 2 && rate == 44100;
    for (int i = 0; ok && i < 4; i++)
        ok &= fabsf(s[i] - samples[i]) < 1e-4f;
    cml_free(s);
    return ok;
}

static int test_rejects_bad(void) {
    int frames = 0, ch = 0, rate = 0;
    return cml_wav_load(test_tmp_path("does_not_exist_xyz.wav"), &frames, &ch, &rate) == NULL;
}

/**
 * A write cut short by a file-size limit is reported and leaves the previous file intact.
 * @return (int)
 */
static int test_short_write_keeps_old_file(void) {
#ifdef _WIN32
    return 1;
#else
    static float big[3 * 64 * 64];
    float small[] = {0.5f, -0.5f};
    char wav[512], bmp[512];
    snprintf(wav, sizeof(wav), "%s", test_tmp_path("cml_short.wav"));
    snprintf(bmp, sizeof(bmp), "%s", test_tmp_path("cml_short.bmp"));
    remove(bmp);
    int ok = cml_wav_save(wav, small, 2, 1, 8000) == 0;
    struct rlimit old, cut;
    getrlimit(RLIMIT_FSIZE, &old);
    cut          = old;
    cut.rlim_cur = 100;
    signal(SIGXFSZ, SIG_IGN);
    setrlimit(RLIMIT_FSIZE, &cut);
    int wav_rc = cml_wav_save(wav, big, 64 * 64, 1, 8000);
    int bmp_rc = cml_image_save_bmp(bmp, big, 64, 64, 3);
    setrlimit(RLIMIT_FSIZE, &old);
    int frames = 0, ch = 0, rate = 0;
    float* s = cml_wav_load(wav, &frames, &ch, &rate);
    FILE* f  = fopen(bmp, "rb");
    ok       = ok && wav_rc != 0 && bmp_rc != 0 && s && frames == 2 && !f;
    if (f)
        fclose(f);
    cml_free(s);
    remove(wav);
    return ok;
#endif
}

int main(void) {
    printf("=== WAV audio I/O ===\n");
    TEST(load_python_ref);
    TEST(round_trip);
    TEST(rejects_bad);
    TEST(short_write_keeps_old_file);
    return TEST_SUMMARY();
}
