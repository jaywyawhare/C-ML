#define _POSIX_C_SOURCE 200809L
#include "datasets/loaders.h"
#include "core/logging.h"
#include "core/image_io.h"
#include "core/serialization.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <dirent.h>
#include <sys/stat.h>
#include <ctype.h>
#include <strings.h>
#include "alloc/cml_allocator.h"

/**
 * strndup backed by cml_malloc so the result can be freed with cml_free.
 * @param s (const char*)
 * @param n (size_t)
 * @return (char*)
 */
static char* cml_strndup_(const char* s, size_t n) {
    char* r = (char*)cml_malloc(n + 1);
    if (r) {
        memcpy(r, s, n);
        r[n] = '\0';
    }
    return r;
}

/**
 * Return non-zero if the filename has an image extension this module can decode
 * (case-insensitive ppm/pgm/bmp/png).
 * @param name (const char*)
 * @return (int)
 */
static int is_image_file(const char* name) {
    const char* ext = strrchr(name, '.');
    if (!ext)
        return 0;
    ext++;
    return (strcasecmp(ext, "ppm") == 0 || strcasecmp(ext, "pgm") == 0 ||
            strcasecmp(ext, "bmp") == 0 || strcasecmp(ext, "png") == 0);
}

/**
 * Return non-zero if the filename has a recognized audio extension (case-insensitive
 * flac/wav).
 * @param name (const char*)
 * @return (int)
 */
static int is_audio_file(const char* name) {
    const char* ext = strrchr(name, '.');
    if (!ext)
        return 0;
    ext++;
    return (strcasecmp(ext, "flac") == 0 || strcasecmp(ext, "wav") == 0);
}

/**
 * qsort comparator giving lexicographic order over an array of C strings.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int cmp_str(const void* a, const void* b) {
    return strcmp(*(const char**)a, *(const char**)b);
}

/**
 * Count entries in a directory, skipping dotfiles and any name rejected by the
 * optional filter. Returns 0 if the directory cannot be opened.
 * @param path (const char*)
 * @param filter (int (*)(const char*))
 * @return (int)
 */
static int count_dir_entries(const char* path, int (*filter)(const char*)) {
    DIR* d = opendir(path);
    if (!d)
        return 0;
    int count = 0;
    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        if (filter && !filter(ent->d_name))
            continue;
        count++;
    }
    closedir(d);
    return count;
}

/**
 * Return non-zero if the path exists and is a directory.
 * @param path (const char*)
 * @return (int)
 */
static int is_directory(const char* path) {
    struct stat st;
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

/**
 * Return a sorted cml_malloc array of subdirectory names (no dotfiles); NULL on allocation failure.
 * @param path (const char*)
 * @param count (int*)
 * @return (char**)
 */
static char** list_subdirs(const char* path, int* count) {
    DIR* d = opendir(path);
    if (!d) {
        *count = 0;
        return NULL;
    }

    int cap     = 64;
    char** dirs = cml_malloc(cap * sizeof(char*));
    *count      = 0;
    if (!dirs) {
        closedir(d);
        return NULL;
    }

    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", path, ent->d_name);
        if (!is_directory(full))
            continue;
        if (*count >= cap) {
            cap *= 2;
            char** tmp = cml_realloc(dirs, cap * sizeof(char*));
            if (!tmp) {
                for (int i = 0; i < *count; i++)
                    cml_free(dirs[i]);
                cml_free(dirs);
                closedir(d);
                *count = 0;
                return NULL;
            }
            dirs = tmp;
        }
        dirs[(*count)++] = cml_strdup(ent->d_name);
    }
    closedir(d);
    qsort(dirs, *count, sizeof(char*), cmp_str);
    return dirs;
}

/**
 * Return a sorted cml_malloc array of regular file paths in a directory that pass filter.
 * @param path (const char*)
 * @param filter (int (*)(const char*))
 * @param count (int*)
 * @return (char**)
 */
static char** list_files_in_dir(const char* path, int (*filter)(const char*), int* count) {
    DIR* d = opendir(path);
    if (!d) {
        *count = 0;
        return NULL;
    }

    int cap      = 256;
    char** files = cml_malloc(cap * sizeof(char*));
    *count       = 0;
    if (!files) {
        closedir(d);
        return NULL;
    }

    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        if (filter && !filter(ent->d_name))
            continue;
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", path, ent->d_name);
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode))
            continue;
        if (*count >= cap) {
            cap *= 2;
            char** tmp = cml_realloc(files, cap * sizeof(char*));
            if (!tmp) {
                for (int i = 0; i < *count; i++)
                    cml_free(files[i]);
                cml_free(files);
                closedir(d);
                *count = 0;
                return NULL;
            }
            files = tmp;
        }
        files[(*count)++] = cml_strdup(full);
    }
    closedir(d);
    qsort(files, *count, sizeof(char*), cmp_str);
    return files;
}

/**
 * Read one PNM header integer, skipping whitespace and # comments and consuming the single
 * whitespace byte that ends it; false on malformed input.
 * @param f (FILE*)
 * @param out (int*)
 * @return (bool)
 */
static bool pnm_int(FILE* f, int* out) {
    int c = fgetc(f);
    for (;;) {
        if (c == '#')
            while (c != '\n' && c != EOF)
                c = fgetc(f);
        else if (c != EOF && isspace(c))
            c = fgetc(f);
        else
            break;
    }
    if (c < '0' || c > '9')
        return false;
    long v = 0;
    while (c >= '0' && c <= '9') {
        v = v * 10 + (c - '0');
        if (v > INT_MAX)
            return false;
        c = fgetc(f);
    }
    if (c == EOF || !isspace(c))
        return false;
    *out = (int)v;
    return true;
}

/**
 * Load an 8-bit binary PPM (P6) or PGM (P5) as an HWC float buffer in [0,1]; NULL on bad input.
 * @param path (const char*)
 * @param width (int*)
 * @param height (int*)
 * @param channels (int*)
 * @return (float*)
 */
static float* load_pnm_image(const char* path, int* width, int* height, int* channels) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;
    int m0 = fgetc(f), m1 = fgetc(f);
    int ch = (m0 == 'P' && m1 == '6') ? 3 : (m0 == 'P' && m1 == '5') ? 1 : 0;
    int w = 0, h = 0, maxval = 0;
    size_t count = 0;
    if (!ch || !pnm_int(f, &w) || !pnm_int(f, &h) || !pnm_int(f, &maxval) || w <= 0 || h <= 0 ||
        maxval <= 0 || maxval > 255 || __builtin_mul_overflow((size_t)w, (size_t)h, &count) ||
        __builtin_mul_overflow(count, (size_t)ch, &count) || !cml_stream_has_bytes(f, count)) {
        fclose(f);
        return NULL;
    }
    unsigned char* raw = cml_malloc(count);
    float* out         = cml_malloc(count * sizeof(float));
    if (!raw || !out || fread(raw, 1, count, f) != count) {
        cml_free(raw);
        cml_free(out);
        fclose(f);
        return NULL;
    }
    fclose(f);
    for (size_t i = 0; i < count; i++)
        out[i] = raw[i] / (float)maxval;
    cml_free(raw);
    *width    = w;
    *height   = h;
    *channels = ch;
    return out;
}

/**
 * Decode a PPM/PGM/PNG/BMP image to size x size x 3 floats in [0,1]: gray is replicated, alpha
 * dropped and the image bilinearly resized. NULL when the file cannot be decoded.
 * @param path (const char*)
 * @param size (int)
 * @return (float*)
 */
static float* load_image_rgb(const char* path, int size) {
    const char* ext = strrchr(path, '.');
    int w = 0, h = 0, ch = 0;
    float* px = NULL;
    if (ext && strcasecmp(ext, ".png") == 0)
        px = cml_image_load_png(path, &w, &h, &ch);
    else if (ext && strcasecmp(ext, ".bmp") == 0)
        px = cml_image_load_bmp(path, &w, &h, &ch);
    else
        px = load_pnm_image(path, &w, &h, &ch);
    if (!px || ch < 1 || ch > 4) {
        cml_free(px);
        return NULL;
    }
    size_t n   = (size_t)w * (size_t)h;
    float* rgb = cml_malloc(n * 3 * sizeof(float));
    if (rgb)
        for (size_t i = 0; i < n; i++)
            for (int c = 0; c < 3; c++)
                rgb[i * 3 + c] = px[i * ch + (ch >= 3 ? c : 0)];
    cml_free(px);
    if (!rgb || (w == size && h == size))
        return rgb;
    float* out = cml_image_resize_bilinear(rgb, w, h, 3, size, size);
    cml_free(rgb);
    return out;
}

/**
 * Open an ImageNet-style class-per-subdirectory folder; NULL if no images are found.
 * @param dir_path (const char*)
 * @param image_size (int)
 * @return (CMLImageNetLoader*)
 */
CMLImageNetLoader* cml_imagenet_open(const char* dir_path, int image_size) {
    if (!dir_path)
        return NULL;

    int num_classes   = 0;
    char** class_dirs = list_subdirs(dir_path, &num_classes);
    if (num_classes == 0) {
        LOG_ERROR("[loaders] No class subdirectories found in %s", dir_path);
        return NULL;
    }

    int total = 0;
    for (int c = 0; c < num_classes; c++) {
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", dir_path, class_dirs[c]);
        total += count_dir_entries(full, is_image_file);
    }

    if (total == 0) {
        LOG_ERROR("[loaders] No image files found in %s", dir_path);
        for (int i = 0; i < num_classes; i++)
            cml_free(class_dirs[i]);
        cml_free(class_dirs);
        return NULL;
    }

    CMLImageNetLoader* loader = cml_calloc(1, sizeof(CMLImageNetLoader));
    if (!loader) {
        for (int i = 0; i < num_classes; i++)
            cml_free(class_dirs[i]);
        cml_free(class_dirs);
        return NULL;
    }
    loader->image_paths = cml_malloc(total * sizeof(char*));
    loader->labels      = cml_malloc(total * sizeof(int));
    if (!loader->image_paths || !loader->labels) {
        cml_free(loader->image_paths);
        cml_free(loader->labels);
        cml_free(loader);
        for (int i = 0; i < num_classes; i++)
            cml_free(class_dirs[i]);
        cml_free(class_dirs);
        return NULL;
    }
    loader->num_classes = num_classes;
    loader->image_size  = image_size > 0 ? image_size : 224;
    loader->num_samples = 0;

    for (int c = 0; c < num_classes; c++) {
        char class_path[2048];
        snprintf(class_path, sizeof(class_path), "%s/%s", dir_path, class_dirs[c]);

        int nfiles   = 0;
        char** files = list_files_in_dir(class_path, is_image_file, &nfiles);
        for (int j = 0; j < nfiles; j++) {
            if (loader->num_samples >= total) {
                cml_free(files[j]);
                continue;
            }
            int idx                  = loader->num_samples++;
            loader->image_paths[idx] = files[j];
            loader->labels[idx]      = c;
        }
        cml_free(files);
    }

    LOG_INFO("[loaders] ImageNet: %d samples, %d classes from %s", loader->num_samples, num_classes,
             dir_path);

    for (int i = 0; i < num_classes; i++)
        cml_free(class_dirs[i]);
    cml_free(class_dirs);
    return loader;
}

/**
 * Decode up to batch_size images starting at offset into a new Dataset; NULL if any image
 * cannot be decoded.
 * @param loader (CMLImageNetLoader*)
 * @param offset (int)
 * @param batch_size (int)
 * @return (Dataset*)
 */
Dataset* cml_imagenet_load_batch(CMLImageNetLoader* loader, int offset, int batch_size) {
    if (!loader || offset < 0 || offset >= loader->num_samples || batch_size <= 0)
        return NULL;

    int actual_size = batch_size;
    if (offset + actual_size > loader->num_samples)
        actual_size = loader->num_samples - offset;

    int img_size = loader->image_size;
    int channels = 3;
    int feat     = channels * img_size * img_size;

    float* X = cml_calloc((size_t)actual_size * feat, sizeof(float));
    float* y = cml_malloc((size_t)actual_size * sizeof(float));
    if (!X || !y) {
        cml_free(X);
        cml_free(y);
        return NULL;
    }

    for (int i = 0; i < actual_size; i++) {
        int idx       = offset + i;
        float* pixels = load_image_rgb(loader->image_paths[idx], img_size);
        if (!pixels) {
            LOG_ERROR("[loaders] Cannot decode image %s", loader->image_paths[idx]);
            cml_free(X);
            cml_free(y);
            return NULL;
        }
        memcpy(X + (size_t)i * feat, pixels, (size_t)feat * sizeof(float));
        cml_free(pixels);
        y[i] = (float)loader->labels[idx];
    }

    Dataset* ds = dataset_from_arrays(X, y, actual_size, feat, 1);
    if (ds) {
        ds->name        = "imagenet_batch";
        ds->num_classes = loader->num_classes;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Free an ImageNet loader and all of its owned path strings and arrays.
 * @param loader (CMLImageNetLoader*)
 * @return (void)
 */
void cml_imagenet_free(CMLImageNetLoader* loader) {
    if (!loader)
        return;
    for (int i = 0; i < loader->num_samples; i++)
        cml_free(loader->image_paths[i]);
    cml_free(loader->image_paths);
    cml_free(loader->labels);
    cml_free(loader);
}

/**
 * Recursively collect audio files and their transcripts into the growable arrays.
 * @param dir (const char*)
 * @param paths (char***)
 * @param transcripts (char***)
 * @param count (int*)
 * @param cap (int*)
 * @return (void)
 */
static void collect_audio_recursive(const char* dir, char*** paths, char*** transcripts, int* count,
                                    int* cap) {
    DIR* d = opendir(dir);
    if (!d)
        return;

    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", dir, ent->d_name);

        struct stat st;
        if (stat(full, &st) != 0)
            continue;

        if (S_ISDIR(st.st_mode)) {
            collect_audio_recursive(full, paths, transcripts, count, cap);
            continue;
        }

        if (!is_audio_file(ent->d_name))
            continue;

        if (*count >= *cap) {
            *cap *= 2;
            char** tmp_p = cml_realloc(*paths, *cap * sizeof(char*));
            if (tmp_p)
                *paths = tmp_p;
            char** tmp_t = cml_realloc(*transcripts, *cap * sizeof(char*));
            if (tmp_t)
                *transcripts = tmp_t;
            if (!tmp_p || !tmp_t) {
                closedir(d);
                return;
            }
        }

        (*paths)[*count] = cml_strdup(full);

        char txt_path[2048];
        snprintf(txt_path, sizeof(txt_path), "%s", full);
        char* ext = strrchr(txt_path, '.');
        if (ext) {
            size_t off = (size_t)(ext - txt_path);
            if (off + 5 <= sizeof(txt_path))
                memcpy(ext, ".txt", 5);
        }

        char* transcript = NULL;
        FILE* tf         = fopen(txt_path, "r");
        if (!tf) {
            char* last_slash = strrchr(txt_path, '/');
            if (last_slash) {
                char parent_dir[2048];
                size_t plen = last_slash - txt_path;
                memcpy(parent_dir, txt_path, plen);
                parent_dir[plen] = '\0';

                char* dash = strrchr(ent->d_name, '-');
                if (dash) {
                    char trans_file[4096];
                    char base[256];
                    strncpy(base, ent->d_name, sizeof(base) - 1);
                    base[sizeof(base) - 1] = '\0';
                    char* bd               = strrchr(base, '-');
                    if (bd)
                        *bd = '\0';
                    snprintf(trans_file, sizeof(trans_file), "%s/%s.trans.txt", parent_dir, base);
                    tf = fopen(trans_file, "r");
                }
            }
        }

        if (tf) {
            char line[4096];
            char* file_id = strrchr(ent->d_name, '/');
            file_id       = file_id ? file_id + 1 : ent->d_name;
            char id_noext[256];
            strncpy(id_noext, file_id, sizeof(id_noext) - 1);
            id_noext[sizeof(id_noext) - 1] = '\0';
            char* id_dot                   = strrchr(id_noext, '.');
            if (id_dot)
                *id_dot = '\0';

            while (fgets(line, sizeof(line), tf)) {
                if (strncmp(line, id_noext, strlen(id_noext)) == 0) {
                    char* text = line + strlen(id_noext);
                    while (*text == ' ')
                        text++;
                    size_t tlen = strlen(text);
                    while (tlen > 0 && (text[tlen - 1] == '\n' || text[tlen - 1] == '\r'))
                        tlen--;
                    transcript = cml_strndup_(text, tlen);
                    break;
                }
            }
            fclose(tf);
        }

        (*transcripts)[*count] = transcript ? transcript : cml_strdup("");
        (*count)++;
    }
    closedir(d);
}

/**
 * Open a LibriSpeech-style directory of audio and transcripts; NULL if no audio is found.
 * @param dir_path (const char*)
 * @return (CMLLibriSpeechLoader*)
 */
CMLLibriSpeechLoader* cml_librispeech_open(const char* dir_path) {
    if (!dir_path)
        return NULL;

    int cap            = 1024;
    int count          = 0;
    char** paths       = cml_malloc(cap * sizeof(char*));
    char** transcripts = cml_malloc(cap * sizeof(char*));
    if (!paths || !transcripts) {
        cml_free(paths);
        cml_free(transcripts);
        return NULL;
    }

    collect_audio_recursive(dir_path, &paths, &transcripts, &count, &cap);

    if (count == 0) {
        LOG_ERROR("[loaders] No audio files found in %s", dir_path);
        cml_free(paths);
        cml_free(transcripts);
        return NULL;
    }

    CMLLibriSpeechLoader* loader = cml_calloc(1, sizeof(CMLLibriSpeechLoader));
    if (!loader) {
        for (int i = 0; i < count; i++) {
            cml_free(paths[i]);
            cml_free(transcripts[i]);
        }
        cml_free(paths);
        cml_free(transcripts);
        return NULL;
    }
    loader->audio_paths = paths;
    loader->transcripts = transcripts;
    loader->num_samples = count;
    loader->sample_rate = 16000;

    LOG_INFO("[loaders] LibriSpeech: %d samples from %s", count, dir_path);
    return loader;
}

/**
 * Free a LibriSpeech loader and all of its owned path and transcript strings.
 * @param loader (CMLLibriSpeechLoader*)
 * @return (void)
 */
void cml_librispeech_free(CMLLibriSpeechLoader* loader) {
    if (!loader)
        return;
    for (int i = 0; i < loader->num_samples; i++) {
        cml_free(loader->audio_paths[i]);
        cml_free(loader->transcripts[i]);
    }
    cml_free(loader->audio_paths);
    cml_free(loader->transcripts);
    cml_free(loader);
}

/**
 * Advance past JSON whitespace (space, tab, CR, LF) and return the new position.
 * @param p (char*)
 * @return (char*)
 */
static char* json_skip_ws(char* p) {
    while (*p && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t'))
        p++;
    return p;
}

/**
 * Parse a JSON string literal into *out without unescaping; return the position after it or NULL.
 * @param p (char*)
 * @param out (char**)
 * @return (char*)
 */
static char* json_parse_string(char* p, char** out) {
    p = json_skip_ws(p);
    if (*p != '"')
        return NULL;
    p++;
    char* start = p;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1])
            p++;
        p++;
    }
    if (*p != '"')
        return NULL;
    *out = cml_strndup_(start, (size_t)(p - start));
    return p + 1;
}

/**
 * Skip one JSON value (string, brace/bracket-balanced object or array, or a bare
 * literal) and return the position just past it, respecting quotes and escapes.
 * @param p (char*)
 * @return (char*)
 */
static char* json_skip_value(char* p) {
    p = json_skip_ws(p);
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1])
                p++;
            p++;
        }
        return *p == '"' ? p + 1 : p;
    }
    if (*p == '{') {
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '{')
                depth++;
            else if (*p == '}')
                depth--;
            else if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\' && p[1])
                        p++;
                    p++;
                }
            }
            if (*p)
                p++;
        }
        return p;
    }
    if (*p == '[') {
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '[')
                depth++;
            else if (*p == ']')
                depth--;
            else if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\' && p[1])
                        p++;
                    p++;
                }
            }
            if (*p)
                p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']')
        p++;
    return p;
}

/**
 * Skip whitespace and consume the expected character c, returning the position after
 * it, or NULL if the next non-space character does not match.
 * @param p (char*)
 * @param c (char)
 * @return (char*)
 */
static char* json_expect(char* p, char c) {
    p = json_skip_ws(p);
    return (*p == c) ? p + 1 : NULL;
}

/**
 * Parse a SQuAD JSON file into context/question/answer arrays; NULL if no QA pairs are found.
 * @param json_path (const char*)
 * @return (CMLSQuADLoader*)
 */
CMLSQuADLoader* cml_squad_open(const char* json_path) {
    if (!json_path)
        return NULL;

    char* buf = (char*)cml_read_file(json_path, SIZE_MAX, NULL);
    if (!buf) {
        LOG_ERROR("[loaders] Cannot read SQuAD file: %s", json_path);
        return NULL;
    }

    int cap            = 4096;
    int count          = 0;
    char** contexts    = cml_malloc(cap * sizeof(char*));
    char** questions   = cml_malloc(cap * sizeof(char*));
    char** answers     = cml_malloc(cap * sizeof(char*));
    int* answer_starts = cml_malloc(cap * sizeof(int));
    if (!contexts || !questions || !answers || !answer_starts)
        goto done;

    char* p = strstr(buf, "\"data\"");
    if (!p)
        goto done;
    p += 6;
    p = json_skip_ws(p);
    if (*p == ':')
        p++;
    p = json_expect(p, '[');
    if (!p)
        goto done;

    while (p && *p) {
        p = json_skip_ws(p);
        if (*p == ']')
            break;
        if (*p == ',')
            p++;
        p = json_skip_ws(p);
        if (*p != '{')
            break;
        p++;

        char* para_start = strstr(p, "\"paragraphs\"");
        if (!para_start) {
            p = json_skip_value(p - 1);
            continue;
        }
        p = para_start + 12;
        p = json_skip_ws(p);
        if (*p == ':')
            p++;
        p = json_expect(p, '[');
        if (!p)
            break;

        while (p && *p) {
            p = json_skip_ws(p);
            if (*p == ']') {
                p++;
                break;
            }
            if (*p == ',')
                p++;
            p = json_skip_ws(p);
            if (*p != '{')
                break;
            p++;

            char* context = NULL;
            char* ctx_pos = strstr(p, "\"context\"");
            if (ctx_pos) {
                char* cp = ctx_pos + 9;
                cp       = json_skip_ws(cp);
                if (*cp == ':')
                    cp++;
                cp = json_parse_string(cp, &context);
            }

            char* qas_pos = strstr(p, "\"qas\"");
            if (qas_pos && context) {
                char* qp = qas_pos + 5;
                qp       = json_skip_ws(qp);
                if (*qp == ':')
                    qp++;
                qp = json_expect(qp, '[');
                if (!qp) {
                    p = json_skip_value(p - 1);
                    continue;
                }

                while (qp && *qp) {
                    qp = json_skip_ws(qp);
                    if (*qp == ']') {
                        qp++;
                        break;
                    }
                    if (*qp == ',')
                        qp++;
                    qp = json_skip_ws(qp);
                    if (*qp != '{')
                        break;
                    qp++;

                    char* question = NULL;
                    char* answer   = NULL;
                    int ans_start  = 0;

                    char* q_pos = strstr(qp, "\"question\"");
                    if (q_pos) {
                        char* qq = q_pos + 10;
                        qq       = json_skip_ws(qq);
                        if (*qq == ':')
                            qq++;
                        json_parse_string(qq, &question);
                    }

                    char* ans_pos = strstr(qp, "\"answers\"");
                    if (ans_pos) {
                        char* ap = ans_pos + 9;
                        ap       = json_skip_ws(ap);
                        if (*ap == ':')
                            ap++;
                        ap = json_expect(ap, '[');
                        if (ap) {
                            ap = json_skip_ws(ap);
                            if (*ap == '{') {
                                ap++;
                                char* text_pos = strstr(ap, "\"text\"");
                                if (text_pos) {
                                    char* tp = text_pos + 6;
                                    tp       = json_skip_ws(tp);
                                    if (*tp == ':')
                                        tp++;
                                    json_parse_string(tp, &answer);
                                }
                                char* start_pos = strstr(ap, "\"answer_start\"");
                                if (start_pos) {
                                    char* sp = start_pos + 14;
                                    sp       = json_skip_ws(sp);
                                    if (*sp == ':')
                                        sp++;
                                    sp        = json_skip_ws(sp);
                                    ans_start = (int)strtol(sp, NULL, 10);
                                }
                            }
                        }
                    }

                    if (question && context) {
                        if (count >= cap) {
                            int ncap  = cap * 2;
                            char** nc = cml_realloc(contexts, ncap * sizeof(char*));
                            if (nc)
                                contexts = nc;
                            char** nq = cml_realloc(questions, ncap * sizeof(char*));
                            if (nq)
                                questions = nq;
                            char** na = cml_realloc(answers, ncap * sizeof(char*));
                            if (na)
                                answers = na;
                            int* ns = cml_realloc(answer_starts, ncap * sizeof(int));
                            if (ns)
                                answer_starts = ns;
                            if (!nc || !nq || !na || !ns) {
                                cml_free(question);
                                cml_free(answer);
                                cml_free(context);
                                goto done;
                            }
                            cap = ncap;
                        }
                        contexts[count]      = cml_strdup(context);
                        questions[count]     = question;
                        answers[count]       = answer ? answer : cml_strdup("");
                        answer_starts[count] = ans_start;
                        count++;
                    } else {
                        cml_free(question);
                        cml_free(answer);
                    }

                    int depth = 1;
                    while (*qp && depth > 0) {
                        if (*qp == '{')
                            depth++;
                        else if (*qp == '}')
                            depth--;
                        else if (*qp == '"') {
                            qp++;
                            while (*qp && *qp != '"') {
                                if (*qp == '\\' && qp[1])
                                    qp++;
                                qp++;
                            }
                        }
                        if (*qp)
                            qp++;
                    }
                }
            }
            cml_free(context);

            int depth = 1;
            while (*p && depth > 0) {
                if (*p == '{')
                    depth++;
                else if (*p == '}')
                    depth--;
                else if (*p == '"') {
                    p++;
                    while (*p && *p != '"') {
                        if (*p == '\\' && p[1])
                            p++;
                        p++;
                    }
                }
                if (*p)
                    p++;
            }
        }

        p = json_skip_ws(p);
        while (*p && *p != '}') {
            if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\' && p[1])
                        p++;
                    p++;
                }
                if (*p)
                    p++;
            } else
                p++;
        }
        if (*p == '}')
            p++;
    }

done:
    cml_free(buf);

    CMLSQuADLoader* loader = count > 0 ? cml_calloc(1, sizeof(CMLSQuADLoader)) : NULL;
    if (!loader) {
        if (count == 0)
            LOG_ERROR("[loaders] No QA pairs found in %s", json_path);
        for (int i = 0; i < count; i++) {
            cml_free(contexts[i]);
            cml_free(questions[i]);
            cml_free(answers[i]);
        }
        cml_free(contexts);
        cml_free(questions);
        cml_free(answers);
        cml_free(answer_starts);
        return NULL;
    }

    loader->contexts      = contexts;
    loader->questions     = questions;
    loader->answers       = answers;
    loader->answer_starts = answer_starts;
    loader->num_samples   = count;

    LOG_INFO("[loaders] SQuAD: %d QA pairs from %s", count, json_path);
    return loader;
}

/**
 * Free a SQuAD loader and all of its owned context/question/answer strings and
 * arrays.
 * @param loader (CMLSQuADLoader*)
 * @return (void)
 */
void cml_squad_free(CMLSQuADLoader* loader) {
    if (!loader)
        return;
    for (int i = 0; i < loader->num_samples; i++) {
        cml_free(loader->contexts[i]);
        cml_free(loader->questions[i]);
        cml_free(loader->answers[i]);
    }
    cml_free(loader->contexts);
    cml_free(loader->questions);
    cml_free(loader->answers);
    cml_free(loader->answer_starts);
    cml_free(loader);
}

typedef struct {
    int sizeof_hdr;
    char pad1[36];
    short dim[8];
    char pad2[14];
    short datatype;
    short bitpix;
    short slice_start;
    float pixdim[8];
    float vox_offset;
    float scl_slope;
    float scl_inter;
    char pad3[224];
    char magic[4];
} NIfTI1Header;

_Static_assert(sizeof(NIfTI1Header) == 348, "NIfTI-1 header is 348 bytes");

/**
 * Read a NIfTI-1 volume, scaled by scl_slope/scl_inter, with dims in C order (slowest first).
 * @param path (const char*)
 * @param dims_out (int*)
 * @param ndim_out (int*)
 * @return (float*)
 */
static float* nifti_read_volume(const char* path, int* dims_out, int* ndim_out) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;

    NIfTI1Header hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return NULL;
    }

    if (hdr.sizeof_hdr != 348) {
        fclose(f);
        return NULL;
    }

    int ndim = hdr.dim[0];
    if (ndim < 1 || ndim > 7) {
        fclose(f);
        return NULL;
    }

    size_t nvox = 1;
    for (int i = 1; i <= ndim; i++) {
        if (hdr.dim[i] <= 0 || nvox > SIZE_MAX / sizeof(float) / (size_t)hdr.dim[i]) {
            fclose(f);
            return NULL;
        }
        dims_out[ndim - i] = hdr.dim[i];
        nvox *= (size_t)hdr.dim[i];
    }
    *ndim_out = ndim;

    if (!(hdr.vox_offset >= 0.0f && hdr.vox_offset < 2147483647.0f)) {
        fclose(f);
        return NULL;
    }
    long offset = (long)hdr.vox_offset;
    if (offset < 348)
        offset = 348;
    if (fseek(f, offset, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }

    float* data = cml_malloc(nvox * sizeof(float));
    if (!data) {
        fclose(f);
        return NULL;
    }

    if (hdr.datatype == 16) {
        if (fread(data, sizeof(float), nvox, f) != nvox) {
            cml_free(data);
            fclose(f);
            return NULL;
        }
    } else if (hdr.datatype == 4) {
        short* raw = cml_malloc(nvox * sizeof(short));
        if (!raw || fread(raw, sizeof(short), nvox, f) != nvox) {
            cml_free(raw);
            cml_free(data);
            fclose(f);
            return NULL;
        }
        for (size_t i = 0; i < nvox; i++)
            data[i] = (float)raw[i];
        cml_free(raw);
    } else if (hdr.datatype == 2) {
        unsigned char* raw = cml_malloc(nvox);
        if (!raw || fread(raw, 1, nvox, f) != nvox) {
            cml_free(raw);
            cml_free(data);
            fclose(f);
            return NULL;
        }
        for (size_t i = 0; i < nvox; i++)
            data[i] = (float)raw[i];
        cml_free(raw);
    } else if (hdr.datatype == 8) {
        int* raw = cml_malloc(nvox * sizeof(int));
        if (!raw || fread(raw, sizeof(int), nvox, f) != nvox) {
            cml_free(raw);
            cml_free(data);
            fclose(f);
            return NULL;
        }
        for (size_t i = 0; i < nvox; i++)
            data[i] = (float)raw[i];
        cml_free(raw);
    } else {
        cml_free(data);
        fclose(f);
        return NULL;
    }

    fclose(f);
    if (hdr.scl_slope != 0.0f && isfinite(hdr.scl_slope) && isfinite(hdr.scl_inter) &&
        (hdr.scl_slope != 1.0f || hdr.scl_inter != 0.0f))
        for (size_t i = 0; i < nvox; i++)
            data[i] = data[i] * hdr.scl_slope + hdr.scl_inter;
    return data;
}

/**
 * Return non-zero if the name matches a KiTS19 case directory ("case_XXXXX", exactly
 * 10 characters).
 * @param name (const char*)
 * @return (int)
 */
static int is_kits19_case(const char* name) {
    return (strncmp(name, "case_", 5) == 0 && strlen(name) == 10);
}

/**
 * Open a KiTS19 dataset directory, collecting and sorting its case_* subdirectories.
 * Returns NULL if none are found; caller frees via cml_kits19_free.
 * @param data_dir (const char*)
 * @return (CMLKiTS19Loader*)
 */
CMLKiTS19Loader* cml_kits19_open(const char* data_dir) {
    if (!data_dir)
        return NULL;

    int cap = 256, count = 0;
    char** dirs = cml_malloc(cap * sizeof(char*));

    DIR* d = dirs ? opendir(data_dir) : NULL;
    if (!d) {
        cml_free(dirs);
        return NULL;
    }

    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        if (!is_kits19_case(ent->d_name))
            continue;
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", data_dir, ent->d_name);
        if (!is_directory(full))
            continue;
        if (count >= cap) {
            char** tmp = cml_realloc(dirs, cap * 2 * sizeof(char*));
            if (!tmp)
                break;
            dirs = tmp;
            cap *= 2;
        }
        dirs[count++] = cml_strdup(full);
    }
    closedir(d);

    if (count == 0) {
        LOG_ERROR("[loaders] No KiTS19 case directories found in %s", data_dir);
        cml_free(dirs);
        return NULL;
    }

    qsort(dirs, count, sizeof(char*), cmp_str);

    CMLKiTS19Loader* loader = cml_calloc(1, sizeof(CMLKiTS19Loader));
    loader->case_dirs       = dirs;
    loader->num_cases       = count;

    LOG_INFO("[loaders] KiTS19: %d cases from %s", count, data_dir);
    return loader;
}

/**
 * Free a KiTS19 loader and its owned case-directory path strings.
 * @param loader (CMLKiTS19Loader*)
 * @return (void)
 */
void cml_kits19_free(CMLKiTS19Loader* loader) {
    if (!loader)
        return;
    for (int i = 0; i < loader->num_cases; i++)
        cml_free(loader->case_dirs[i]);
    cml_free(loader->case_dirs);
    cml_free(loader);
}

/**
 * Load one KiTS19 case's volume and segmentation tensors; return 0 or -1.
 * @param loader (CMLKiTS19Loader*)
 * @param case_idx (int)
 * @param volume (Tensor**)
 * @param segmentation (Tensor**)
 * @return (int)
 */
int cml_kits19_load_case(CMLKiTS19Loader* loader, int case_idx, Tensor** volume,
                         Tensor** segmentation) {
    if (!loader || case_idx < 0 || case_idx >= loader->num_cases)
        return -1;
    if (!volume || !segmentation)
        return -1;

    char vol_path[2048], seg_path[2048];
    snprintf(vol_path, sizeof(vol_path), "%s/imaging.nii", loader->case_dirs[case_idx]);
    snprintf(seg_path, sizeof(seg_path), "%s/segmentation.nii", loader->case_dirs[case_idx]);

    int vol_dims[7], vol_ndim = 0;
    float* vol_data = nifti_read_volume(vol_path, vol_dims, &vol_ndim);
    if (!vol_data) {
        LOG_ERROR("[loaders] Failed to load volume: %s", vol_path);
        return -1;
    }

    int seg_dims[7], seg_ndim = 0;
    float* seg_data = nifti_read_volume(seg_path, seg_dims, &seg_ndim);
    if (!seg_data) {
        LOG_ERROR("[loaders] Failed to load segmentation: %s", seg_path);
        cml_free(vol_data);
        return -1;
    }

    *volume       = tensor_from_data(vol_data, vol_dims, vol_ndim, NULL);
    *segmentation = tensor_from_data(seg_data, seg_dims, seg_ndim, NULL);

    cml_free(vol_data);
    cml_free(seg_data);

    if (!*volume || !*segmentation)
        return -1;
    return 0;
}

/**
 * Return non-zero if the filename has a recognized text extension (case-insensitive
 * txt/text/article).
 * @param name (const char*)
 * @return (int)
 */
static int is_text_file(const char* name) {
    const char* ext = strrchr(name, '.');
    if (!ext)
        return 0;
    ext++;
    return (strcasecmp(ext, "txt") == 0 || strcasecmp(ext, "text") == 0 ||
            strcasecmp(ext, "article") == 0);
}

/**
 * Open an OpenImages dataset by indexing its image files; NULL if none are found.
 * @param images_dir (const char*)
 * @param annotations_csv (const char*)
 * @return (CMLOpenImagesLoader*)
 */
CMLOpenImagesLoader* cml_openimages_open(const char* images_dir, const char* annotations_csv) {
    if (!images_dir || !annotations_csv)
        return NULL;

    int count    = 0;
    char** files = list_files_in_dir(images_dir, is_image_file, &count);
    if (count == 0) {
        LOG_ERROR("[loaders] No images found in %s", images_dir);
        cml_free(files);
        return NULL;
    }

    char** ids = cml_malloc(count * sizeof(char*));
    for (int i = 0; i < count; i++) {
        const char* base = strrchr(files[i], '/');
        base             = base ? base + 1 : files[i];
        const char* dot  = strrchr(base, '.');
        if (dot) {
            size_t n = (size_t)(dot - base);
            ids[i]   = cml_malloc(n + 1);
            if (ids[i]) {
                memcpy(ids[i], base, n);
                ids[i][n] = '\0';
            }
        } else {
            ids[i] = cml_strdup(base);
        }
        cml_free(files[i]);
    }
    cml_free(files);

    CMLOpenImagesLoader* loader = cml_calloc(1, sizeof(CMLOpenImagesLoader));
    loader->image_ids           = ids;
    loader->num_images          = count;
    loader->images_dir          = cml_strdup(images_dir);
    loader->annotations_path    = cml_strdup(annotations_csv);

    LOG_INFO("[loaders] OpenImages: %d images from %s", count, images_dir);
    return loader;
}

/**
 * Free an OpenImages loader and its owned image IDs and path strings.
 * @param loader (CMLOpenImagesLoader*)
 * @return (void)
 */
void cml_openimages_free(CMLOpenImagesLoader* loader) {
    if (!loader)
        return;
    for (int i = 0; i < loader->num_images; i++)
        cml_free(loader->image_ids[i]);
    cml_free(loader->image_ids);
    cml_free(loader->images_dir);
    cml_free(loader->annotations_path);
    cml_free(loader);
}

/**
 * Open a Wikipedia dump directory by indexing its text files; NULL if none are found.
 * @param dump_dir (const char*)
 * @return (CMLWikipediaLoader*)
 */
CMLWikipediaLoader* cml_wikipedia_open(const char* dump_dir) {
    if (!dump_dir)
        return NULL;

    int count    = 0;
    char** files = list_files_in_dir(dump_dir, is_text_file, &count);
    if (count == 0) {
        LOG_ERROR("[loaders] No text files found in %s", dump_dir);
        cml_free(files);
        return NULL;
    }

    size_t total = 0;
    for (int i = 0; i < count; i++) {
        struct stat st;
        if (stat(files[i], &st) == 0)
            total += st.st_size;
    }

    CMLWikipediaLoader* loader = cml_calloc(1, sizeof(CMLWikipediaLoader));
    loader->article_paths      = files;
    loader->num_articles       = count;
    loader->total_bytes        = total;

    LOG_INFO("[loaders] Wikipedia: %d articles, %.1f MB from %s", count, total / (1024.0 * 1024.0),
             dump_dir);
    return loader;
}

/**
 * Free a Wikipedia loader and its owned article path strings.
 * @param loader (CMLWikipediaLoader*)
 * @return (void)
 */
void cml_wikipedia_free(CMLWikipediaLoader* loader) {
    if (!loader)
        return;
    for (int i = 0; i < loader->num_articles; i++)
        cml_free(loader->article_paths[i]);
    cml_free(loader->article_paths);
    cml_free(loader);
}

/**
 * Read up to buf_size-1 bytes of an article into buf; return 0 or -1.
 * @param loader (CMLWikipediaLoader*)
 * @param article_idx (int)
 * @param buf (char*)
 * @param buf_size (size_t)
 * @param bytes_read (size_t*)
 * @return (int)
 */
int cml_wikipedia_read_chunk(CMLWikipediaLoader* loader, int article_idx, char* buf,
                             size_t buf_size, size_t* bytes_read) {
    if (!loader || article_idx < 0 || article_idx >= loader->num_articles)
        return -1;
    if (!buf || buf_size == 0 || !bytes_read)
        return -1;

    FILE* f = fopen(loader->article_paths[article_idx], "r");
    if (!f)
        return -1;

    *bytes_read      = fread(buf, 1, buf_size - 1, f);
    buf[*bytes_read] = '\0';
    fclose(f);
    return 0;
}

/**
 * Convenience loader that opens an ImageNet-style folder and decodes every image into
 * a single Dataset. Returns NULL on failure; caller owns the Dataset.
 * @param dir_path (const char*)
 * @param image_size (int)
 * @return (Dataset*)
 */
Dataset* cml_load_image_folder(const char* dir_path, int image_size) {
    CMLImageNetLoader* loader = cml_imagenet_open(dir_path, image_size);
    if (!loader)
        return NULL;

    Dataset* ds = cml_imagenet_load_batch(loader, 0, loader->num_samples);
    cml_imagenet_free(loader);
    return ds;
}
