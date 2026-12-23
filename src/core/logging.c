#define _POSIX_C_SOURCE 200809L
#include "core/logging.h"
#include "core/error_stack.h"
#include "core/cml_flags.h"
#include <stdarg.h>
#include <stdbool.h>
#include <time.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

LogLevel g_log_level = LOG_LEVEL_ERROR;

/**
 * Set the minimum severity that cml_log_message will print to stderr.
 * @param level (LogLevel)
 * @return (void)
 */
void cml_set_log_level(LogLevel level) { g_log_level = level; }

/**
 * Format and emit a log record, also recording errors on the thread-local error stack.
 * @param level (LogLevel)
 * @param file (const char*)
 * @param line (int)
 * @param func (const char*)
 * @param format (const char*)
 * @param ... variadic arguments
 * @return (void)
 */
void cml_log_message(LogLevel level, const char* file, int line, const char* func,
                     const char* format, ...) {
    if (level < g_log_level && level != LOG_LEVEL_ERROR)
        return;

    char msg[512];
    va_list args;
    va_start(args, format);
    vsnprintf(msg, sizeof(msg), format, args);
    va_end(args);

    if (level == LOG_LEVEL_ERROR) {
        static __thread bool in_push = false;
        if (!in_push) {
            in_push = true;
            error_stack_push(CM_OPERATION_FAILED, msg, file, line, func);
            in_push = false;
        }
    }

    if (level < g_log_level) {
        return;
    }

    if ((unsigned)level > LOG_LEVEL_ERROR)
        level = LOG_LEVEL_ERROR;

    time_t now = time(NULL);
    struct tm tm_info;
    char time_str[20] = "";
    if (localtime_r(&now, &tm_info))
        strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S", &tm_info);

    const char* level_str[] = {"DEBUG", "INFO", "WARNING", "ERROR"};

    static const char* level_color[] = {"\033[90m", "\033[36m", "\033[33m", "\033[31m"};
    bool use_color = !cml_flag_enabled(CML_FLAG_NO_COLOR) && isatty(fileno(stderr));

    if (use_color) {
        fprintf(stderr, "%s [%s%s\033[0m] %s:%d %s(): %s\n", time_str, level_color[level],
                level_str[level], file, line, func, msg);
    } else {
        fprintf(stderr, "%s [%s] %s:%d %s(): %s\n", time_str, level_str[level], file, line, func,
                msg);
    }
}

/**
 * Write a JSON string literal (quoted, with control chars escaped), or `null` for NULL.
 * @param f (FILE*)
 * @param s (const char*)
 * @return (void)
 */
void cml_json_write_escaped(FILE* f, const char* s) {
    if (!s) {
        fputs("null", f);
        return;
    }
    fputc('"', f);
    for (const char* p = s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', f);
            fputc(*p, f);
        } else if ((unsigned char)*p < 0x20) {
            fprintf(f, "\\u%04x", (unsigned char)*p);
        } else {
            fputc(*p, f);
        }
    }
    fputc('"', f);
}
