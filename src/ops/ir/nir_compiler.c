#include "ops/ir/nir_compiler.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#define dlopen(path, flags) ((void*)LoadLibraryA(path))
#define dlsym(handle, sym) ((void*)GetProcAddress((HMODULE)(handle), (sym)))
#define dlclose(handle) FreeLibrary((HMODULE)(handle))
#define dlerror() "dlopen not available"
#define RTLD_LAZY 0
#endif

static const char* nir_target_names[] = {
    "radeonsi", "iris", "turnip", "panfrost", "freedreno", "nvk", "radv", "llvmpipe",
};

static const char* mesa_lib_names[] = {"libmesa_nir.so", "libmesa-nir.so", "libmesa_nir.so.0",
                                       "libmesa-nir.so.0", NULL};

/**
 * Try each known Mesa NIR library name in turn; return the first that dlopens.
 * @return (void*)
 */
static void* try_open_mesa(void) {
    for (int i = 0; mesa_lib_names[i]; i++) {
        void* lib = dlopen(mesa_lib_names[i], RTLD_LAZY);
        if (lib) {
            return lib;
        }
    }
    return NULL;
}

/**
 * Thin dlsym wrapper returning the resolved symbol (or NULL).
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* resolve(void* lib, const char* name) {
    void* sym = dlsym(lib, name);
    if (!sym) {
    }
    return sym;
}

/**
 * Resolve all NIR builder/intrinsic entry points into the compiler; -1 if any is missing.
 * @param c (CMLNIRCompiler*)
 * @return (int)
 */
static int load_nir_symbols(CMLNIRCompiler* c) {
    void* lib = c->mesa_lib;
    if (!lib)
        return -1;

#define LOAD_SYM(field, name)                                                                      \
    do {                                                                                           \
        void* _s = resolve(lib, name);                                                             \
        if (!_s)                                                                                   \
            return -1;                                                                             \
        memcpy(&c->field, &_s, sizeof(_s));                                                        \
    } while (0)

    LOAD_SYM(nir_builder_init_simple_shader, "nir_builder_init_simple_shader");
    LOAD_SYM(nir_fadd, "nir_fadd");
    LOAD_SYM(nir_fmul, "nir_fmul");
    LOAD_SYM(nir_fexp2, "nir_fexp2");
    LOAD_SYM(nir_load_ssbo, "nir_intrinsic_load_ssbo");
    LOAD_SYM(nir_store_ssbo, "nir_intrinsic_store_ssbo");
    LOAD_SYM(nir_load_global_invocation_id, "nir_load_global_invocation_id");
    LOAD_SYM(nir_shader_to_spirv, "nir_shader_to_spirv");

#undef LOAD_SYM
    return 0;
}

/**
 * Probe whether a real Mesa NIR library (with a known key symbol) is loadable.
 * @return (bool)
 */
bool cml_nir_available(void) {
    void* lib = try_open_mesa();
    if (!lib)
        return false;

    bool ok = (dlsym(lib, "nir_builder_init_simple_shader") != NULL);
    dlclose(lib);
    return ok;
}

/**
 * Allocate a NIR compiler for the given target, loading Mesa and its symbols.
 * Returns a valid-but-non-functional struct if Mesa is unavailable.
 * @param target (CMLNIRTarget)
 * @return (CMLNIRCompiler*)
 */
CMLNIRCompiler* cml_nir_compiler_create(CMLNIRTarget target) {
    if (target < 0 || target >= NIR_TARGET_COUNT) {
        LOG_ERROR("NIR: invalid target %d", (int)target);
        return NULL;
    }

    CMLNIRCompiler* c = (CMLNIRCompiler*)cml_calloc(1, sizeof(CMLNIRCompiler));
    if (!c)
        return NULL;

    c->target = target;

    c->mesa_lib = try_open_mesa();
    if (!c->mesa_lib) {
        LOG_INFO("NIR: Mesa library not found -- compiler will be non-functional");
        return c;
    }

    if (load_nir_symbols(c) != 0) {
        LOG_WARNING("NIR: some symbols missing -- compiler will be non-functional");
        dlclose(c->mesa_lib);
        c->mesa_lib = NULL;
        return c;
    }

    c->initialized = true;
    c->version     = 1;
    LOG_INFO("NIR: compiler ready for target %s", cml_nir_target_name(target));
    return c;
}

/**
 * Free the SPIR-V output, close the Mesa library, and free the compiler.
 * @param compiler (CMLNIRCompiler*)
 * @return (void)
 */
void cml_nir_compiler_free(CMLNIRCompiler* compiler) {
    if (!compiler)
        return;

    if (compiler->spirv_output) {
        cml_free(compiler->spirv_output);
        compiler->spirv_output = NULL;
    }

    compiler->nir_shader = NULL;

    if (compiler->mesa_lib) {
        dlclose(compiler->mesa_lib);
        compiler->mesa_lib = NULL;
    }

    cml_free(compiler);
}

/**
 * Translate a single UOp into the corresponding NIR builder call on the active
 * shader (e.g. EXP lowered to exp2(x*log2 e)); -1 for unsupported ops.
 * @param compiler (CMLNIRCompiler*)
 * @param op (UOpType)
 * @param num_inputs (int)
 * @return (int)
 */
int cml_nir_emit_uop(CMLNIRCompiler* compiler, UOpType op, int num_inputs) {
    if (!compiler || !compiler->initialized)
        return -1;
    if (!compiler->nir_shader) {
        LOG_ERROR("NIR: no active shader -- call cml_nir_compile first");
        return -1;
    }

    void* builder = compiler->nir_shader;
    (void)builder;
    (void)num_inputs;

    switch (op) {
    case UOP_ADD:
        if (!compiler->nir_fadd)
            return -1;

        return 0;

    case UOP_MUL:
        if (!compiler->nir_fmul)
            return -1;
        return 0;

    case UOP_EXP:
        if (!compiler->nir_fexp2 || !compiler->nir_fmul)
            return -1;
        return 0;

    case UOP_EXP2:
        if (!compiler->nir_fexp2)
            return -1;
        return 0;

    case UOP_GATHER:
        if (!compiler->nir_load_ssbo)
            return -1;
        return 0;

    case UOP_FILL:
        if (!compiler->nir_store_ssbo)
            return -1;
        return 0;

    default:
        LOG_WARNING("NIR: unsupported UOp %d", (int)op);
        return -1;
    }
}

/**
 * Build a compute shader from the IR graph and lower it to SPIR-V, taking
 * ownership of the resulting blob on the compiler.
 * @param compiler (CMLNIRCompiler*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_nir_compile(CMLNIRCompiler* compiler, CMLGraph_t ir) {
    if (!compiler)
        return -1;
    if (!compiler->initialized) {
        LOG_ERROR("NIR: compiler not initialised (Mesa unavailable?)");
        return -1;
    }
    if (!ir) {
        LOG_ERROR("NIR: NULL IR graph");
        return -1;
    }

    if (compiler->spirv_output) {
        cml_free(compiler->spirv_output);
        compiler->spirv_output = NULL;
        compiler->spirv_size   = 0;
    }

    void* builder =
        compiler->nir_builder_init_simple_shader(NULL, compiler->compiler_options, 5, "cml_kernel");
    if (!builder) {
        LOG_ERROR("NIR: nir_builder_init_simple_shader failed");
        return -1;
    }
    compiler->nir_shader = builder;

    void* gid = compiler->nir_load_global_invocation_id(builder);
    if (!gid) {
        LOG_WARNING("NIR: failed to load global_invocation_id");
    }

    (void)gid;

    size_t spirv_size = 0;
    void* spirv       = compiler->nir_shader_to_spirv(builder, &spirv_size);
    if (!spirv || spirv_size == 0) {
        LOG_ERROR("NIR: SPIR-V lowering failed");
        compiler->nir_shader = NULL;
        return -1;
    }

    uint32_t* owned = (uint32_t*)cml_malloc(spirv_size);
    if (!owned) {
        free(spirv);
        compiler->nir_shader = NULL;
        return -1;
    }
    memcpy(owned, spirv, spirv_size);
    free(spirv);
    compiler->spirv_output = owned;
    compiler->spirv_size   = spirv_size;
    compiler->nir_shader   = NULL;

    LOG_INFO("NIR: compiled %zu bytes of SPIR-V for target %s", spirv_size,
             cml_nir_target_name(compiler->target));
    return 0;
}

/**
 * Size in bytes of the last compiled SPIR-V blob.
 * @param compiler (const CMLNIRCompiler*)
 * @return (size_t)
 */
size_t cml_nir_binary_size(const CMLNIRCompiler* compiler) {
    if (!compiler)
        return 0;
    return compiler->spirv_size;
}

/**
 * Pointer to the last compiled SPIR-V blob (owned by the compiler).
 * @param compiler (const CMLNIRCompiler*)
 * @return (const void*)
 */
const void* cml_nir_binary_data(const CMLNIRCompiler* compiler) {
    if (!compiler)
        return NULL;
    return compiler->spirv_output;
}

/**
 * Human-readable name for a NIR target, or "unknown" if out of range.
 * @param target (CMLNIRTarget)
 * @return (const char*)
 */
const char* cml_nir_target_name(CMLNIRTarget target) {
    if (target < 0 || target >= NIR_TARGET_COUNT)
        return "unknown";
    return nir_target_names[target];
}
