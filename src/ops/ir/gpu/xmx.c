#include "ops/ir/gpu/xmx.h"

#include <string.h>
#include <stdlib.h>

#ifdef __linux__
#include <dlfcn.h>
#endif

/**
 * Return the default Intel XMX/DPAS tiling parameters (depth, exec size, ops/channel).
 * @return (CMLXMXConfig)
 */
CMLXMXConfig cml_xmx_get_config(void) {
    CMLXMXConfig cfg;
    cfg.dpas_depth   = 8;
    cfg.exec_size    = 16;
    cfg.ops_per_chan = 8;
    return cfg;
}
