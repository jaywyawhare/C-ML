#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cml.h"
#include "ops/ir/flamegraph.h"
#include "ops/ir/rewrite_trace.h"
#include "test_harness.h"

static const char* program_path(void);

/**
 * Run a probe in a fresh child process with the given environment settings.
 * @param viz (const char*) - "NAME=value" assignment, or NULL
 * @param no_export (const char*) - "NAME=value" assignment, or NULL
 * @param probe (const char*)
 * @return (int) - status from system()
 */
static int init_rc_with(const char* viz, const char* no_export, const char* probe) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "VIZ_LAUNCHED=1 %s %s %s %s", viz ? viz : "",
             no_export ? no_export : "", program_path(), probe);
    return system(cmd);
}

static const char* g_argv0 = NULL;
static const char* program_path(void) { return g_argv0; }

int main(int argc, char** argv) {
    g_argv0 = argv[0];

    if (argc > 1 && argv[1] && argv[1][0] == '-') {
        if (cml_init() != 0)
            return 3;
        if (strcmp(argv[1], "--probe-gates") == 0)
            return cml_viz_enabled() || cml_flame_enabled() || cml_rewrite_trace_enabled() ? 4 : 0;
        return 0;
    }

    unsetenv("VIZ");
    unsetenv("NO_EXPORT");

    printf("=== VIZ / NO_EXPORT mutual exclusion ===\n");

    CHECK("neither flag: init succeeds", init_rc_with(NULL, NULL, "--probe-init") == 0);
    CHECK("VIZ alone: init succeeds", init_rc_with("VIZ=1", NULL, "--probe-init") == 0);
    CHECK("NO_EXPORT alone: init succeeds", init_rc_with(NULL, "NO_EXPORT=1", "--probe-init") == 0);

    int both = init_rc_with("VIZ=1", "NO_EXPORT=1", "--probe-init");
    CHECK("VIZ + NO_EXPORT: init is rejected", both != 0);

    CHECK("VIZ=0 with NO_EXPORT: init succeeds",
          init_rc_with("VIZ=0", "NO_EXPORT=1", "--probe-init") == 0);

    CHECK("VIZ=false leaves every VIZ path off",
          init_rc_with("VIZ=false", NULL, "--probe-gates") == 0);
    CHECK("an empty VIZ leaves every VIZ path off",
          init_rc_with("VIZ=", NULL, "--probe-gates") == 0);
    CHECK("VIZ=0 leaves every VIZ path off", init_rc_with("VIZ=0", NULL, "--probe-gates") == 0);
    CHECK("VIZ=true turns the VIZ paths on", init_rc_with("VIZ=true", NULL, "--probe-gates") != 0);

    return TEST_SUMMARY();
}
