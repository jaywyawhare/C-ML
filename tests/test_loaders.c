#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "cml.h"
#include "datasets/loaders.h"
#include "test_harness.h"

static void mkdirs(const char* path) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", path);
    if (system(cmd) != 0) {
    }
}

static void write_ppm(const char* path, int w, int h, unsigned char r, unsigned char g,
                      unsigned char b) {
    FILE* f = fopen(path, "wb");
    if (!f)
        return;
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; i++) {
        fputc(r, f);
        fputc(g, f);
        fputc(b, f);
    }
    fclose(f);
}

static char tmpdir[512];

static void setup_image_dir(void) {
    snprintf(tmpdir, sizeof(tmpdir), "%s", test_tmp_path("cml_test_loaders"));
    char cls0[576], cls1[576];
    snprintf(cls0, sizeof(cls0), "%s/images/cat", tmpdir);
    snprintf(cls1, sizeof(cls1), "%s/images/dog", tmpdir);
    mkdirs(cls0);
    mkdirs(cls1);

    char path[768];
    snprintf(path, sizeof(path), "%s/img0.ppm", cls0);
    write_ppm(path, 8, 8, 255, 0, 0);
    snprintf(path, sizeof(path), "%s/img1.ppm", cls0);
    write_ppm(path, 8, 8, 200, 0, 0);
    snprintf(path, sizeof(path), "%s/img0.ppm", cls1);
    write_ppm(path, 8, 8, 0, 0, 255);
}

static void setup_squad_file(void) {
    char path[768];
    snprintf(path, sizeof(path), "%s/squad.json", tmpdir);
    mkdirs(tmpdir);
    FILE* f = fopen(path, "w");
    if (!f)
        return;
    fprintf(f, "{\n"
               "  \"data\": [{\n"
               "    \"title\": \"Test\",\n"
               "    \"paragraphs\": [{\n"
               "      \"context\": \"The quick brown fox jumps over the lazy dog.\",\n"
               "      \"qas\": [{\n"
               "        \"question\": \"What color is the fox?\",\n"
               "        \"id\": \"q1\",\n"
               "        \"answers\": [{\n"
               "          \"text\": \"brown\",\n"
               "          \"answer_start\": 10\n"
               "        }]\n"
               "      }]\n"
               "    }]\n"
               "  }]\n"
               "}\n");
    fclose(f);
}

static void setup_librispeech_dir(void) {
    char dir[576];
    snprintf(dir, sizeof(dir), "%s/audio/1-2", tmpdir);
    mkdirs(dir);

    char path[768];
    snprintf(path, sizeof(path), "%s/1-2-0001.flac", dir);
    FILE* f = fopen(path, "w");
    if (f) {
        fprintf(f, "fake_audio");
        fclose(f);
    }

    snprintf(path, sizeof(path), "%s/1-2.trans.txt", dir);
    f = fopen(path, "w");
    if (f) {
        fprintf(f, "1-2-0001 HELLO WORLD\n");
        fclose(f);
    }
}

static void cleanup(void) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", tmpdir);
    if (system(cmd) != 0) {
    }
}

static int test_imagenet_open(void) {
    char dir[576];
    snprintf(dir, sizeof(dir), "%s/images", tmpdir);

    CMLImageNetLoader* loader = cml_imagenet_open(dir, 16);
    if (!loader)
        return 0;
    if (loader->num_samples != 3) {
        cml_imagenet_free(loader);
        return 0;
    }
    if (loader->num_classes != 2) {
        cml_imagenet_free(loader);
        return 0;
    }
    if (loader->image_size != 16) {
        cml_imagenet_free(loader);
        return 0;
    }
    cml_imagenet_free(loader);
    return 1;
}

static int test_imagenet_load_batch(void) {
    char dir[576];
    snprintf(dir, sizeof(dir), "%s/images", tmpdir);

    CMLImageNetLoader* loader = cml_imagenet_open(dir, 4);
    if (!loader)
        return 0;

    Dataset* ds = cml_imagenet_load_batch(loader, 0, 2);
    if (!ds) {
        cml_imagenet_free(loader);
        return 0;
    }
    if (ds->num_samples != 2) {
        dataset_free(ds);
        cml_imagenet_free(loader);
        return 0;
    }
    if (ds->input_size != 3 * 4 * 4) {
        dataset_free(ds);
        cml_imagenet_free(loader);
        return 0;
    }

    dataset_free(ds);
    cml_imagenet_free(loader);
    return 1;
}

static int test_load_image_folder(void) {
    char dir[576];
    snprintf(dir, sizeof(dir), "%s/images", tmpdir);

    Dataset* ds = cml_load_image_folder(dir, 4);
    if (!ds)
        return 0;
    if (ds->num_samples != 3) {
        dataset_free(ds);
        return 0;
    }
    dataset_free(ds);
    return 1;
}

static int test_squad_open(void) {
    char path[768];
    snprintf(path, sizeof(path), "%s/squad.json", tmpdir);

    CMLSQuADLoader* loader = cml_squad_open(path);
    if (!loader)
        return 0;
    if (loader->num_samples != 1) {
        cml_squad_free(loader);
        return 0;
    }
    if (strcmp(loader->questions[0], "What color is the fox?") != 0) {
        cml_squad_free(loader);
        return 0;
    }
    if (strcmp(loader->answers[0], "brown") != 0) {
        cml_squad_free(loader);
        return 0;
    }
    if (loader->answer_starts[0] != 10) {
        cml_squad_free(loader);
        return 0;
    }
    cml_squad_free(loader);
    return 1;
}

static int test_librispeech_open(void) {
    char dir[576];
    snprintf(dir, sizeof(dir), "%s/audio", tmpdir);

    CMLLibriSpeechLoader* loader = cml_librispeech_open(dir);
    if (!loader)
        return 0;
    if (loader->num_samples != 1) {
        cml_librispeech_free(loader);
        return 0;
    }
    if (strcmp(loader->transcripts[0], "HELLO WORLD") != 0) {
        cml_librispeech_free(loader);
        return 0;
    }
    if (loader->sample_rate != 16000) {
        cml_librispeech_free(loader);
        return 0;
    }
    cml_librispeech_free(loader);
    return 1;
}

/**
 * SQuAD strings are JSON-decoded (escapes, \uXXXX), unanswerable questions get "", keys inside
 * strings are not mistaken for structure, and malformed JSON is rejected.
 * @return (int)
 */
static int test_squad_escapes_and_malformed(void) {
    char path[768];
    snprintf(path, sizeof(path), "%s/squad_esc.json", tmpdir);
    FILE* f = fopen(path, "w");
    if (!f)
        return 0;
    fprintf(f,
            "{\"version\": \"\\\"data\\\"\", \"data\": [{\"paragraphs\": [{\"qas\": [{"
            "\"question\": \"Who said \\\"caf\\u00e9\\\"?\", \"answers\": [{\"answer_start\": 4, "
            "\"text\": \"Bob\\n\"}]}, {\"question\": \"none?\", \"answers\": []}], "
            "\"context\": \"Ask Bob\\n about \\\"qas\\\"\"}]}]}");
    fclose(f);
    CMLSQuADLoader* loader = cml_squad_open(path);
    int ok                 = loader && loader->num_samples == 2 &&
             strcmp(loader->questions[0], "Who said \"caf\xC3\xA9\"?") == 0 &&
             strcmp(loader->answers[0], "Bob\n") == 0 && loader->answer_starts[0] == 4 &&
             strcmp(loader->contexts[0], "Ask Bob\n about \"qas\"") == 0 &&
             strcmp(loader->answers[1], "") == 0 && loader->answer_starts[1] == 0;
    cml_squad_free(loader);

    f = fopen(path, "w");
    if (!f)
        return 0;
    fprintf(f, "{\"data\": [{\"paragraphs\": [{\"context\": \"c\", \"qas\": [{\"question\": \"q\"");
    fclose(f);
    ok = ok && cml_squad_open(path) == NULL;
    remove(path);
    return ok;
}

static int test_imagenet_null_safety(void) {
    if (cml_imagenet_open(NULL, 224) != NULL)
        return 0;
    if (cml_imagenet_load_batch(NULL, 0, 1) != NULL)
        return 0;
    cml_imagenet_free(NULL);
    return 1;
}

static int test_squad_null_safety(void) {
    if (cml_squad_open(NULL) != NULL)
        return 0;
    if (cml_squad_open("/nonexistent/path.json") != NULL)
        return 0;
    cml_squad_free(NULL);
    return 1;
}

int main(void) {
    printf("=== Dataset Loader Tests ===\n");

    setup_image_dir();
    setup_squad_file();
    setup_librispeech_dir();

    TEST(imagenet_open);
    TEST(imagenet_load_batch);
    TEST(load_image_folder);
    TEST(squad_open);
    TEST(squad_escapes_and_malformed);
    TEST(librispeech_open);
    TEST(imagenet_null_safety);
    TEST(squad_null_safety);

    cleanup();

    return TEST_SUMMARY();
}
