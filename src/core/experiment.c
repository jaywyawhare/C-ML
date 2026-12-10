#include "core/experiment.h"
#include "core/logging.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#ifndef _WIN32
#include <sys/utsname.h>
#endif
#include <unistd.h>
#include <pthread.h>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#define mkdir(path, mode) _mkdir(path)
#ifndef _SC_CLK_TCK
#define _SC_CLK_TCK 2
#endif
#define sysconf(x) 100L
#endif

struct CMLRun {
    char dir[1024];
    char id[128];
    FILE* events;
    FILE* console;
    pthread_mutex_t lock;
    char* config_pairs;
    size_t config_len, config_cap;
    char* summary_pairs;
    size_t summary_len, summary_cap;
    char* tags;
    size_t tags_len, tags_cap;
    char* notes;
    double last_wall;
    double last_cpu;
    double start_time;
    char project[256];
    char name[256];
    char sweep[128];
    char host[256];
    char os[256];
    char git[64];
    char cmd[512];
};

/**
 * Current wall-clock time in seconds (realtime clock), used for run timing.
 * @return (double)
 */
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/**
 * Create `path` and every missing parent directory (mkdir -p).
 * @param path (const char*)
 * @return (void)
 */
static void mkdirs(const char* path) {
    char tmp[1024];
    size_t n = strlen(path);
    if (n >= sizeof(tmp))
        return;
    memcpy(tmp, path, n + 1);
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

/**
 * Rewrite the run's meta.json with the given status, filling in end/duration
 * once the run is no longer "running".
 * @param run (CMLRun*)
 * @param status (const char*)
 * @return (void)
 */
static void write_meta(CMLRun* run, const char* status) {
    char path[1100];
    snprintf(path, sizeof(path), "%s/meta.json", run->dir);
    FILE* f = fopen(path, "wb");
    if (!f)
        return;
    double end = now_sec();
    int done   = !(strcmp(status, "running") == 0);
    fputs("{\n", f);
    fputs("  \"id\": ", f);
    cml_json_write_escaped(f, run->id);
    fputs(",\n", f);
    fputs("  \"project\": ", f);
    cml_json_write_escaped(f, run->project);
    fputs(",\n", f);
    fputs("  \"name\": ", f);
    cml_json_write_escaped(f, run->name);
    fputs(",\n", f);
    fputs("  \"sweep\": ", f);
    cml_json_write_escaped(f, run->sweep[0] ? run->sweep : NULL);
    fputs(",\n", f);
    fputs("  \"status\": ", f);
    cml_json_write_escaped(f, status);
    fputs(",\n", f);
    fputs("  \"host\": ", f);
    cml_json_write_escaped(f, run->host);
    fputs(",\n", f);
    fputs("  \"os\": ", f);
    cml_json_write_escaped(f, run->os);
    fputs(",\n", f);
    fputs("  \"git\": ", f);
    cml_json_write_escaped(f, run->git[0] ? run->git : NULL);
    fputs(",\n", f);
    fputs("  \"cmd\": ", f);
    cml_json_write_escaped(f, run->cmd[0] ? run->cmd : NULL);
    fputs(",\n", f);
    fputs("  \"notes\": ", f);
    cml_json_write_escaped(f, run->notes);
    fputs(",\n", f);
    fprintf(f, "  \"tags\": [%s],\n", run->tags ? run->tags : "");
    fprintf(f, "  \"start\": %.3f,\n", run->start_time);
    fprintf(f, "  \"end\": %.3f,\n", done ? end : 0.0);
    fprintf(f, "  \"duration\": %.3f,\n", done ? (end - run->start_time) : 0.0);
    fprintf(f, "  \"summary\": {%s},\n", run->summary_pairs ? run->summary_pairs : "");
    fprintf(f, "  \"config\": {%s}\n", run->config_pairs ? run->config_pairs : "");
    fputs("}\n", f);
    fclose(f);
}

/**
 * Append `frag` (already formatted) to a growing buffer.
 * @param buf (char**)
 * @param len (size_t*)
 * @param cap (size_t*)
 * @param frag (const char*)
 * @return (void)
 */
static void sappend(char** buf, size_t* len, size_t* cap, const char* frag) {
    size_t fl   = strlen(frag);
    size_t need = *len + fl + 1;
    if (need > *cap) {
        size_t c = *cap ? *cap : 256;
        while (c < need)
            c *= 2;
        char* np = realloc(*buf, c);
        if (!np)
            return;
        *buf = np;
        *cap = c;
        if (*len == 0)
            (*buf)[0] = '\0';
    }
    memcpy(*buf + *len, frag, fl + 1);
    *len += fl;
}

/**
 * Write `src` as a JSON string body (no quotes) into `out`, escaping and truncating to fit.
 * @param out (char*)
 * @param cap (size_t)
 * @param src (const char*)
 * @return (const char*)
 */
static const char* json_escape_into(char* out, size_t cap, const char* src) {
    size_t o = 0;
    for (const char* p = src; *p && o + 7 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') {
            out[o++] = '\\';
            out[o++] = (char)c;
        } else if (c < 0x20) {
            o += (size_t)snprintf(out + o, cap - o, "\\u%04x", c);
        } else {
            out[o++] = (char)c;
        }
    }
    out[o] = '\0';
    return out;
}

/**
 * Append a `"key":value_json` pair to the run's config JSON buffer.
 * @param run (CMLRun*)
 * @param key (const char*)
 * @param value_json (const char*)
 * @return (void)
 */
static void config_append(CMLRun* run, const char* key, const char* value_json) {
    if (!key || !value_json)
        return;
    char ekey[256];
    json_escape_into(ekey, sizeof(ekey), key);
    sappend(&run->config_pairs, &run->config_len, &run->config_cap, run->config_len > 0 ? "," : "");
    sappend(&run->config_pairs, &run->config_len, &run->config_cap, "\"");
    sappend(&run->config_pairs, &run->config_len, &run->config_cap, ekey);
    sappend(&run->config_pairs, &run->config_len, &run->config_cap, "\":");
    sappend(&run->config_pairs, &run->config_len, &run->config_cap, value_json);
}

/**
 * Read the current git commit (short) from .git; empty on failure.
 * @param out (char*)
 * @param n (size_t)
 * @return (void)
 */
static void read_git(char* out, size_t n) {
    out[0]  = '\0';
    FILE* h = fopen(".git/HEAD", "r");
    if (!h)
        return;
    char line[256];
    if (fgets(line, sizeof(line), h)) {
        char* nl = strchr(line, '\n');
        if (nl)
            *nl = '\0';
        if (strncmp(line, "ref: ", 5) == 0) {
            char path[320];
            snprintf(path, sizeof(path), ".git/%.250s", line + 5);
            FILE* rf = fopen(path, "r");
            if (rf) {
                if (fgets(out, (int)n, rf)) {
                    char* x = strchr(out, '\n');
                    if (x)
                        *x = '\0';
                }
                fclose(rf);
            }
        } else {
            snprintf(out, n, "%.*s", (int)n - 1, line);
        }
    }
    fclose(h);
    out[12] = '\0';
}

/**
 * Start an experiment run: create its directories, logs and metadata; NULL on failure.
 * @param project (const char*)
 * @param name (const char*)
 * @param config_json (const char*)
 * @return (CMLRun*)
 */
CMLRun* cml_exp_run_init(const char* project, const char* name, const char* config_json) {
    CMLRun* run = calloc(1, sizeof(CMLRun));
    if (!run)
        return NULL;
    pthread_mutex_init(&run->lock, NULL);

    static unsigned long counter = 0;
    unsigned long c              = __sync_fetch_and_add(&counter, 1);
    double t                     = now_sec();
    snprintf(run->id, sizeof(run->id), "%ld-%d-%lu", (long)t, (int)getpid(), c);

    snprintf(run->project, sizeof(run->project), "%s", project ? project : "default");
    snprintf(run->name, sizeof(run->name), "%s", name ? name : run->id);

    const char* root = getenv("CML_EXP_DIR");
    if (!root || !root[0])
        root = ".cml/experiments";
    snprintf(run->dir, sizeof(run->dir), "%s/runs/%s", root, run->id);
    mkdirs(run->dir);
    char media[1100];
    snprintf(media, sizeof(media), "%s/media", run->dir);
    mkdirs(media);

    char epath[1100];
    snprintf(epath, sizeof(epath), "%s/events.jsonl", run->dir);
    run->events = fopen(epath, "wb");
    char cpath[1100];
    snprintf(cpath, sizeof(cpath), "%s/console.log", run->dir);
    run->console = fopen(cpath, "wb");

#ifdef _WIN32
    {
        DWORD _sz = (DWORD)sizeof(run->host);
        if (!GetComputerNameA(run->host, &_sz))
            run->host[0] = '\0';
    }
#else
    if (gethostname(run->host, sizeof(run->host)) != 0)
        run->host[0] = '\0';
#endif
#ifdef _WIN32
    snprintf(run->os, sizeof(run->os), "Windows");
#else
    struct utsname un;
    if (uname(&un) == 0)
        snprintf(run->os, sizeof(run->os), "%s %s", un.sysname, un.release);
#endif
    read_git(run->git, sizeof(run->git));
    FILE* cl = fopen("/proc/self/cmdline", "rb");
    if (cl) {
        size_t n = fread(run->cmd, 1, sizeof(run->cmd) - 1, cl);
        for (size_t i = 0; i + 1 < n; i++)
            if (run->cmd[i] == '\0')
                run->cmd[i] = ' ';
        run->cmd[n] = '\0';
        fclose(cl);
    }

    if (config_json) {
        const char* s = config_json;
        while (*s == ' ' || *s == '{')
            s++;
        const char* e = s + strlen(s);
        while (e > s && (e[-1] == ' ' || e[-1] == '}' || e[-1] == '\n'))
            e--;
        if (e > s) {
            size_t len        = (size_t)(e - s);
            run->config_pairs = malloc(len + 1);
            if (run->config_pairs) {
                memcpy(run->config_pairs, s, len);
                run->config_pairs[len] = '\0';
                run->config_len        = len;
                run->config_cap        = len + 1;
            }
        }
    }

    run->last_wall  = t;
    run->last_cpu   = 0.0;
    run->start_time = t;
    write_meta(run, "running");
    return run;
}

/**
 * Associate the run with a sweep id and persist it to meta.json.
 * @param run (CMLRun*)
 * @param sweep_id (const char*)
 * @return (void)
 */
void cml_exp_set_sweep(CMLRun* run, const char* sweep_id) {
    if (!run || !sweep_id)
        return;
    pthread_mutex_lock(&run->lock);
    snprintf(run->sweep, sizeof(run->sweep), "%s", sweep_id);
    write_meta(run, "running");
    pthread_mutex_unlock(&run->lock);
}

/**
 * Set a config entry (value is raw JSON) and rewrite meta.json, under lock.
 * @param run (CMLRun*)
 * @param key (const char*)
 * @param value_json (const char*)
 * @return (void)
 */
void cml_exp_config_set(CMLRun* run, const char* key, const char* value_json) {
    if (!run)
        return;
    pthread_mutex_lock(&run->lock);
    config_append(run, key, value_json);
    write_meta(run, "running");
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append a scalar metric event (name, step, value) to the events log.
 * @param run (CMLRun*)
 * @param name (const char*)
 * @param step (long)
 * @param value (double)
 * @return (void)
 */
void cml_exp_log_scalar(CMLRun* run, const char* name, long step, double value) {
    if (!run || !run->events)
        return;
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"scalar\",\"name\":");
    cml_json_write_escaped(run->events, name);
    fprintf(run->events, ",\"step\":%ld,\"value\":%.9g,\"wall\":%.3f}\n", step, value, now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Bin `values` into `bins` buckets (clamped to [1,256]) and append the
 * histogram, with its min/max, to the events log.
 * @param run (CMLRun*)
 * @param name (const char*)
 * @param step (long)
 * @param values (const float*)
 * @param n (size_t)
 * @param bins (int)
 * @return (void)
 */
void cml_exp_log_histogram(CMLRun* run, const char* name, long step, const float* values, size_t n,
                           int bins) {
    if (!run || !run->events || !values || n == 0)
        return;
    if (bins < 1)
        bins = 30;
    if (bins > 256)
        bins = 256;
    float mn = values[0], mx = values[0];
    for (size_t i = 1; i < n; i++) {
        if (values[i] < mn)
            mn = values[i];
        if (values[i] > mx)
            mx = values[i];
    }
    double range = (double)mx - (double)mn;
    if (range <= 0)
        range = 1e-9;
    long* counts = calloc((size_t)bins, sizeof(long));
    if (!counts)
        return;
    for (size_t i = 0; i < n; i++) {
        double pos = ((double)values[i] - mn) / range * bins;
        int b      = pos >= 0 && pos < bins ? (int)pos : (pos >= bins ? bins - 1 : 0);
        counts[b]++;
    }
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"histogram\",\"name\":");
    cml_json_write_escaped(run->events, name);
    fprintf(run->events, ",\"step\":%ld,\"min\":%.6g,\"max\":%.6g,\"counts\":[", step, mn, mx);
    for (int b = 0; b < bins; b++)
        fprintf(run->events, "%s%ld", b ? "," : "", counts[b]);
    fprintf(run->events, "],\"wall\":%.3f}\n", now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
    free(counts);
}

/**
 * Sample process RSS and CPU% (the latter since the previous call) from /proc
 * and append a system-metrics event.
 * @param run (CMLRun*)
 * @param step (long)
 * @return (void)
 */
void cml_exp_log_system(CMLRun* run, long step) {
    if (!run || !run->events)
        return;
    double rss_mb = 0.0, cpu_pct = 0.0;
    FILE* st = fopen("/proc/self/status", "r");
    if (st) {
        char line[256];
        while (fgets(line, sizeof(line), st)) {
            long kb;
            if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) {
                rss_mb = kb / 1024.0;
                break;
            }
        }
        fclose(st);
    }
    FILE* stat = fopen("/proc/self/stat", "r");
    if (stat) {
        long utime = 0, stime = 0;
        char buf[1024];
        if (fgets(buf, sizeof(buf), stat)) {
            char* p = strrchr(buf, ')');
            if (p) {
                int f = 0;
                p += 2;
                for (char* tok = strtok(p, " "); tok; tok = strtok(NULL, " ")) {
                    f++;
                    if (f == 12)
                        utime = atol(tok);
                    else if (f == 13) {
                        stime = atol(tok);
                        break;
                    }
                }
            }
        }
        fclose(stat);
        double hz   = (double)sysconf(_SC_CLK_TCK);
        double cpu  = (utime + stime) / (hz > 0 ? hz : 100.0);
        double wall = now_sec();
        pthread_mutex_lock(&run->lock);
        double dw = wall - run->last_wall;
        if (dw > 1e-6)
            cpu_pct = (cpu - run->last_cpu) / dw * 100.0;
        run->last_wall = wall;
        run->last_cpu  = cpu;
        pthread_mutex_unlock(&run->lock);
    }
    pthread_mutex_lock(&run->lock);
    fprintf(run->events,
            "{\"t\":\"system\",\"step\":%ld,\"cpu_pct\":%.2f,\"rss_mb\":%.2f,\"wall\":%.3f}\n",
            step, cpu_pct, rss_mb, now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Write raw RGB pixels to a media file and append an image event referencing
 * it.
 * @param run (CMLRun*)
 * @param name (const char*)
 * @param step (long)
 * @param rgb (const unsigned char*)
 * @param width (int)
 * @param height (int)
 * @return (void)
 */
void cml_exp_log_image(CMLRun* run, const char* name, long step, const unsigned char* rgb,
                       int width, int height) {
    if (!run || !run->events || !rgb || !name || width <= 0 || height <= 0)
        return;
    char fname[256];
    snprintf(fname, sizeof(fname), "media/%.200s_%ld.rgb", name, step);
    char full[1282];
    snprintf(full, sizeof(full), "%.1000s/%.255s", run->dir, fname);
    FILE* img = fopen(full, "wb");
    if (img) {
        fwrite(rgb, 1, (size_t)width * (size_t)height * 3, img);
        fclose(img);
    }
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"image\",\"name\":");
    cml_json_write_escaped(run->events, name);
    fprintf(run->events, ",\"step\":%ld,\"w\":%d,\"h\":%d,\"path\":", step, width, height);
    cml_json_write_escaped(run->events, fname);
    fprintf(run->events, ",\"wall\":%.3f}\n", now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append a table event carrying a CSV payload to the events log.
 * @param run (CMLRun*)
 * @param name (const char*)
 * @param step (long)
 * @param csv (const char*)
 * @return (void)
 */
void cml_exp_log_table(CMLRun* run, const char* name, long step, const char* csv) {
    if (!run || !run->events || !csv)
        return;
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"table\",\"name\":");
    cml_json_write_escaped(run->events, name);
    fprintf(run->events, ",\"step\":%ld,\"csv\":", step);
    cml_json_write_escaped(run->events, csv);
    fprintf(run->events, ",\"wall\":%.3f}\n", now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append an artifact event, recording the referenced file's size and FNV-1a
 * content hash for provenance.
 * @param run (CMLRun*)
 * @param name (const char*)
 * @param type (const char*)
 * @param path (const char*)
 * @param aliases (const char*)
 * @return (void)
 */
void cml_exp_log_artifact(CMLRun* run, const char* name, const char* type, const char* path,
                          const char* aliases) {
    if (!run || !run->events)
        return;
    unsigned long long hash = 1469598103934665603ULL;
    long size               = 0;
    FILE* f                 = fopen(path ? path : "", "rb");
    if (f) {
        int ch;
        while ((ch = fgetc(f)) != EOF) {
            hash ^= (unsigned char)ch;
            hash *= 1099511628211ULL;
            size++;
        }
        fclose(f);
    }
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"artifact\",\"name\":");
    cml_json_write_escaped(run->events, name);
    fprintf(run->events, ",\"atype\":");
    cml_json_write_escaped(run->events, type);
    fprintf(run->events, ",\"path\":");
    cml_json_write_escaped(run->events, path);
    fprintf(run->events, ",\"aliases\":");
    cml_json_write_escaped(run->events, aliases);
    fprintf(run->events, ",\"size\":%ld,\"hash\":\"%016llx\",\"wall\":%.3f}\n", size, hash,
            now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append a tag to the run's tag array and persist it to meta.json.
 * @param run (CMLRun*)
 * @param tag (const char*)
 * @return (void)
 */
void cml_exp_add_tag(CMLRun* run, const char* tag) {
    if (!run || !tag)
        return;
    pthread_mutex_lock(&run->lock);
    char etag[128], frag[160];
    snprintf(frag, sizeof(frag), "%s\"%s\"", run->tags_len ? "," : "",
             json_escape_into(etag, sizeof(etag), tag));
    sappend(&run->tags, &run->tags_len, &run->tags_cap, frag);
    write_meta(run, "running");
    pthread_mutex_unlock(&run->lock);
}

/**
 * Replace the run's free-text notes and persist them to meta.json.
 * @param run (CMLRun*)
 * @param notes (const char*)
 * @return (void)
 */
void cml_exp_set_notes(CMLRun* run, const char* notes) {
    if (!run)
        return;
    pthread_mutex_lock(&run->lock);
    free(run->notes);
    run->notes = notes ? strdup(notes) : NULL;
    write_meta(run, "running");
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append a line to the run's console log.
 * @param run (CMLRun*)
 * @param line (const char*)
 * @return (void)
 */
void cml_exp_log_console(CMLRun* run, const char* line) {
    if (!run || !run->console || !line)
        return;
    pthread_mutex_lock(&run->lock);
    fprintf(run->console, "%s\n", line);
    fflush(run->console);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Set a scalar summary value shown in the run table (flushed by write_meta).
 * @param run (CMLRun*)
 * @param key (const char*)
 * @param value (double)
 * @return (void)
 */
void cml_exp_summary_set(CMLRun* run, const char* key, double value) {
    if (!run || !key)
        return;
    pthread_mutex_lock(&run->lock);
    char ekey[96], frag[160];
    snprintf(frag, sizeof(frag), "%s\"%s\":%.9g", run->summary_len ? "," : "",
             json_escape_into(ekey, sizeof(ekey), key), value);
    sappend(&run->summary_pairs, &run->summary_len, &run->summary_cap, frag);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append an alert event at the given level and echo it to the console log.
 * @param run (CMLRun*)
 * @param level (const char*)
 * @param message (const char*)
 * @return (void)
 */
void cml_exp_alert(CMLRun* run, const char* level, const char* message) {
    if (!run || !run->events)
        return;
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"alert\",\"level\":");
    cml_json_write_escaped(run->events, level ? level : "info");
    fprintf(run->events, ",\"message\":");
    cml_json_write_escaped(run->events, message);
    fprintf(run->events, ",\"wall\":%.3f}\n", now_sec());
    fflush(run->events);
    if (run->console) {
        fprintf(run->console, "[alert:%s] %s\n", level ? level : "info", message ? message : "");
        fflush(run->console);
    }
    pthread_mutex_unlock(&run->lock);
}

/**
 * Append a labelled (xs, ys) curve of `n` points to the events log.
 * @param run (CMLRun*)
 * @param name (const char*)
 * @param xlabel (const char*)
 * @param ylabel (const char*)
 * @param xs (const float*)
 * @param ys (const float*)
 * @param n (size_t)
 * @return (void)
 */
void cml_exp_log_curve(CMLRun* run, const char* name, const char* xlabel, const char* ylabel,
                       const float* xs, const float* ys, size_t n) {
    if (!run || !run->events || !xs || !ys || n == 0)
        return;
    pthread_mutex_lock(&run->lock);
    fprintf(run->events, "{\"t\":\"curve\",\"name\":");
    cml_json_write_escaped(run->events, name);
    fprintf(run->events, ",\"xlabel\":");
    cml_json_write_escaped(run->events, xlabel);
    fprintf(run->events, ",\"ylabel\":");
    cml_json_write_escaped(run->events, ylabel);
    fprintf(run->events, ",\"xs\":[");
    for (size_t i = 0; i < n; i++)
        fprintf(run->events, "%s%.5g", i ? "," : "", xs[i]);
    fprintf(run->events, "],\"ys\":[");
    for (size_t i = 0; i < n; i++)
        fprintf(run->events, "%s%.5g", i ? "," : "", ys[i]);
    fprintf(run->events, "],\"wall\":%.3f}\n", now_sec());
    fflush(run->events);
    pthread_mutex_unlock(&run->lock);
}

/**
 * Finalize the run: write terminal meta.json, close the logs, and free the
 * run and all its buffers.
 * @param run (CMLRun*)
 * @param status (const char*)
 * @return (void)
 */
void cml_exp_run_finish(CMLRun* run, const char* status) {
    if (!run)
        return;
    write_meta(run, status ? status : "finished");
    if (run->events) {
        fclose(run->events);
        run->events = NULL;
    }
    if (run->console) {
        fclose(run->console);
        run->console = NULL;
    }
    pthread_mutex_destroy(&run->lock);
    free(run->config_pairs);
    free(run->summary_pairs);
    free(run->tags);
    free(run->notes);
    free(run);
}

/**
 * The run's unique id, or an empty string when `run` is NULL.
 * @param run (const CMLRun*)
 * @return (const char*)
 */
const char* cml_exp_run_id(const CMLRun* run) { return run ? run->id : ""; }
