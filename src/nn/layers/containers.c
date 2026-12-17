#include "nn/layers/containers.h"
#include "nn.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * torch.nn.ModuleList has no forward; this returns the input unchanged (the user iterates).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* module_list_forward(Module* module, Tensor* input) {
    (void)module;
    return input;
}

/**
 * Free a ModuleList and every child module it owns.
 * @param module (Module*)
 * @return (void)
 */
static void module_list_free(Module* module) {
    ModuleList* list = (ModuleList*)module;
    if (!list)
        return;

    if (list->modules) {
        for (int i = 0; i < list->num_modules; i++) {
            if (list->modules[i]) {
                module_free(list->modules[i]);
            }
        }
        cml_free(list->modules);
    }

    cml_free(list);
}

/**
 * Construct an empty ModuleList (tracked for global cleanup). NULL on failure.
 * @return (ModuleList*)
 */
ModuleList* nn_module_list(void) {
    ModuleList* list = cml_malloc(sizeof(ModuleList));
    if (!list) {
        error_stack_push(CM_MEMORY_ALLOCATION_ERROR, "Failed to allocate memory for ModuleList",
                         __FILE__, __LINE__, __func__);
        return NULL;
    }

    if (module_init((Module*)list, "ModuleList", module_list_forward, module_list_free) != 0) {
        error_stack_push(CM_OPERATION_FAILED, "Failed to initialize ModuleList module", __FILE__,
                         __LINE__, __func__);
        cml_free(list);
        return NULL;
    }

    list->modules     = NULL;
    list->num_modules = 0;
    list->capacity    = 0;
    extern void cml_track_module(Module*);
    cml_track_module((Module*)list);

    return list;
}

/**
 * Re-export a child's state buffers on a container under "<prefix>.<module>.<buffer>".
 * @param container Module*
 * @param module Module*
 * @param prefix const char*
 * @return void
 */
static void container_adopt_buffers(Module* container, Module* module, const char* prefix) {
    for (int i = 0; i < module->num_buffers; i++) {
        if (!module->buffers[i])
            continue;
        char name[256];
        snprintf(name, sizeof(name), "%s.%s.%s", prefix, module->name,
                 (module->buffer_names && module->buffer_names[i]) ? module->buffer_names[i]
                                                                   : "buf");
        module_add_buffer(container, module->buffers[i], name);
    }
}

/**
 * Re-export `module`'s parameters on `list` under "<index>.<module>.<param>"
 * names, aliasing rather than copying the tensors.
 * @param list (ModuleList*)
 * @param module (Module*)
 * @param index (int)
 * @return (void)
 */
static void module_list_adopt_params(ModuleList* list, Module* module, int index) {
    module_add_child((Module*)list, module);
    Parameter** params = NULL;
    int num_params     = 0;
    if (module_collect_parameters(module, &params, &num_params, true) != 0)
        return;

    for (int i = 0; i < num_params; i++) {
        if (!params[i])
            continue;
        char param_name[256];
        snprintf(param_name, sizeof(param_name), "%d.%s.%s", index, module->name,
                 params[i]->name ? params[i]->name : "unnamed");
        Tensor* pt = params[i]->tensor;
        nn_tensor_param_alias(pt);
        if (module_add_parameter((Module*)list, pt, param_name, params[i]->requires_grad) != 0)
            pt->ref_count--;
    }

    if (params)
        cml_free(params);

    char prefix[32];
    snprintf(prefix, sizeof(prefix), "%d", index);
    container_adopt_buffers((Module*)list, module, prefix);
}

/**
 * Drop every parameter alias a container holds so it can re-adopt its children.
 * @param container Module*
 * @return void
 */
static void container_clear_params(Module* container) {
    for (int i = 0; i < container->num_parameters; i++) {
        Parameter* p = container->parameters[i];
        if (!p)
            continue;
        cml_free(p->name);
        tensor_free(p->tensor);
        cml_free(p);
        container->parameters[i] = NULL;
    }
    container->num_parameters = 0;
    for (int i = 0; i < container->num_buffers; i++)
        cml_free(container->buffer_names[i]);
    container->num_buffers  = 0;
    container->num_children = 0;
}

/**
 * Re-adopt all children of a ModuleList so parameter names match the current indices.
 * @param list ModuleList*
 * @return void
 */
static void module_list_rebuild_params(ModuleList* list) {
    container_clear_params((Module*)list);
    for (int i = 0; i < list->num_modules; i++)
        if (list->modules[i])
            module_list_adopt_params(list, list->modules[i], i);
}

/**
 * Append a module, taking ownership and adopting its parameters. Returns -1 on NULL args or
 * allocation failure.
 * @param list (ModuleList*)
 * @param module (Module*)
 * @return (int)
 */
int module_list_append(ModuleList* list, Module* module) {
    if (!list || !module)
        return -1;

    if (list->num_modules >= list->capacity) {
        int new_cap       = list->capacity == 0 ? 8 : list->capacity * 2;
        Module** new_mods = cml_realloc(list->modules, (size_t)new_cap * sizeof(Module*));
        if (!new_mods)
            return -1;
        list->modules  = new_mods;
        list->capacity = new_cap;
    }

    extern void cml_untrack_module(Module*);
    cml_untrack_module(module);

    list->modules[list->num_modules] = module;
    int module_index                 = list->num_modules;
    list->num_modules++;
    module_list_adopt_params(list, module, module_index);

    return 0;
}

/**
 * Insert a module at index, taking ownership and adopting its parameters. Returns -1 on NULL
 * args, out-of-range index, or allocation failure.
 * @param list (ModuleList*)
 * @param index (int)
 * @param module (Module*)
 * @return (int)
 */
int module_list_insert(ModuleList* list, int index, Module* module) {
    if (!list || !module || index < 0 || index > list->num_modules)
        return -1;

    if (list->num_modules >= list->capacity) {
        int new_cap       = list->capacity == 0 ? 8 : list->capacity * 2;
        Module** new_mods = cml_realloc(list->modules, (size_t)new_cap * sizeof(Module*));
        if (!new_mods)
            return -1;
        list->modules  = new_mods;
        list->capacity = new_cap;
    }

    extern void cml_untrack_module(Module*);
    cml_untrack_module(module);

    for (int i = list->num_modules; i > index; i--) {
        list->modules[i] = list->modules[i - 1];
    }
    list->modules[index] = module;
    list->num_modules++;
    module_list_rebuild_params(list);

    return 0;
}

/**
 * Module at index, or NULL if the list is NULL or the index is out of range.
 * @param list (ModuleList*)
 * @param index (int)
 * @return (Module*)
 */
Module* module_list_get(ModuleList* list, int index) {
    if (!list || index < 0 || index >= list->num_modules)
        return NULL;
    return list->modules[index];
}

/**
 * Remove the module at index without freeing it (caller takes ownership). Returns -1 on NULL
 * list or out-of-range index.
 * @param list (ModuleList*)
 * @param index (int)
 * @return (int)
 */
int module_list_remove(ModuleList* list, int index) {
    if (!list || index < 0 || index >= list->num_modules)
        return -1;

    for (int i = index; i < list->num_modules - 1; i++) {
        list->modules[i] = list->modules[i + 1];
    }
    list->num_modules--;
    module_list_rebuild_params(list);
    return 0;
}

/**
 * Number of modules in the list, or 0 if NULL.
 * @param list (ModuleList*)
 * @return (int)
 */
int module_list_length(ModuleList* list) { return list ? list->num_modules : 0; }

/**
 * torch.nn.ModuleDict has no forward; this returns the input unchanged (user looks up by key).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* module_dict_forward(Module* module, Tensor* input) {
    (void)module;
    return input;
}

/**
 * Free a ModuleDict, its key strings, and every child module it owns.
 * @param module (Module*)
 * @return (void)
 */
static void module_dict_free(Module* module) {
    ModuleDict* dict = (ModuleDict*)module;
    if (!dict)
        return;

    if (dict->entries) {
        for (int i = 0; i < dict->num_entries; i++) {
            cml_free(dict->entries[i].key);
            if (dict->entries[i].module) {
                module_free(dict->entries[i].module);
            }
        }
        cml_free(dict->entries);
    }

    cml_free(dict);
}

/**
 * Construct an empty ModuleDict (tracked for global cleanup). NULL on failure.
 * @return (ModuleDict*)
 */
ModuleDict* nn_module_dict(void) {
    ModuleDict* dict = cml_malloc(sizeof(ModuleDict));
    if (!dict) {
        error_stack_push(CM_MEMORY_ALLOCATION_ERROR, "Failed to allocate memory for ModuleDict",
                         __FILE__, __LINE__, __func__);
        return NULL;
    }

    if (module_init((Module*)dict, "ModuleDict", module_dict_forward, module_dict_free) != 0) {
        error_stack_push(CM_OPERATION_FAILED, "Failed to initialize ModuleDict module", __FILE__,
                         __LINE__, __func__);
        cml_free(dict);
        return NULL;
    }

    dict->entries     = NULL;
    dict->num_entries = 0;
    dict->capacity    = 0;
    extern void cml_track_module(Module*);
    cml_track_module((Module*)dict);

    return dict;
}

static void module_dict_adopt_params(ModuleDict* dict, const char* key, Module* module);
static void module_dict_rebuild_params(ModuleDict* dict);

/**
 * Add a module under key, taking ownership and adopting its parameters; an existing key is
 * replaced (old module freed). Returns -1 on NULL args or allocation failure.
 * @param dict (ModuleDict*)
 * @param key (const char*)
 * @param module (Module*)
 * @return (int)
 */
int module_dict_add(ModuleDict* dict, const char* key, Module* module) {
    if (!dict || !key || !module)
        return -1;

    extern void cml_untrack_module(Module*);
    cml_untrack_module(module);

    for (int i = 0; i < dict->num_entries; i++) {
        if (strcmp(dict->entries[i].key, key) == 0) {
            Module* old             = dict->entries[i].module;
            dict->entries[i].module = module;
            module_dict_rebuild_params(dict);
            module_free(old);
            return 0;
        }
    }
    if (dict->num_entries >= dict->capacity) {
        int new_cap = dict->capacity == 0 ? 8 : dict->capacity * 2;
        ModuleDictEntry* new_entries =
            cml_realloc(dict->entries, (size_t)new_cap * sizeof(ModuleDictEntry));
        if (!new_entries)
            return -1;
        dict->entries  = new_entries;
        dict->capacity = new_cap;
    }

    dict->entries[dict->num_entries].key    = cml_strdup(key);
    dict->entries[dict->num_entries].module = module;
    if (!dict->entries[dict->num_entries].key)
        return -1;
    dict->num_entries++;
    module_dict_adopt_params(dict, key, module);

    return 0;
}

/**
 * Re-export a ModuleDict child's parameters under "<key>.<module>.<param>", aliasing tensors.
 * @param dict ModuleDict*
 * @param key const char*
 * @param module Module*
 * @return void
 */
static void module_dict_adopt_params(ModuleDict* dict, const char* key, Module* module) {
    module_add_child((Module*)dict, module);
    Parameter** params = NULL;
    int num_params     = 0;
    if (module_collect_parameters(module, &params, &num_params, true) == 0) {
        for (int i = 0; i < num_params; i++) {
            if (params[i]) {
                char param_name[256];
                snprintf(param_name, sizeof(param_name), "%s.%s.%s", key, module->name,
                         params[i]->name ? params[i]->name : "unnamed");
                Tensor* pt = params[i]->tensor;
                nn_tensor_param_alias(pt);
                if (module_add_parameter((Module*)dict, pt, param_name, params[i]->requires_grad) !=
                    0)
                    pt->ref_count--;
            }
        }
        if (params)
            cml_free(params);
    }
    container_adopt_buffers((Module*)dict, module, key);
}

/**
 * Re-adopt all children of a ModuleDict after an entry was replaced or removed.
 * @param dict ModuleDict*
 * @return void
 */
static void module_dict_rebuild_params(ModuleDict* dict) {
    container_clear_params((Module*)dict);
    for (int i = 0; i < dict->num_entries; i++)
        if (dict->entries[i].module)
            module_dict_adopt_params(dict, dict->entries[i].key, dict->entries[i].module);
}

/**
 * Module stored under key, or NULL if absent or on NULL args.
 * @param dict (ModuleDict*)
 * @param key (const char*)
 * @return (Module*)
 */
Module* module_dict_get(ModuleDict* dict, const char* key) {
    if (!dict || !key)
        return NULL;
    for (int i = 0; i < dict->num_entries; i++) {
        if (strcmp(dict->entries[i].key, key) == 0) {
            return dict->entries[i].module;
        }
    }
    return NULL;
}

/**
 * Remove the entry for key, freeing the key string but not the module (caller takes ownership).
 * Returns -1 on NULL args or if the key is absent.
 * @param dict (ModuleDict*)
 * @param key (const char*)
 * @return (int)
 */
int module_dict_remove(ModuleDict* dict, const char* key) {
    if (!dict || !key)
        return -1;

    for (int i = 0; i < dict->num_entries; i++) {
        if (strcmp(dict->entries[i].key, key) == 0) {
            cml_free(dict->entries[i].key);
            for (int j = i; j < dict->num_entries - 1; j++) {
                dict->entries[j] = dict->entries[j + 1];
            }
            dict->num_entries--;
            module_dict_rebuild_params(dict);
            return 0;
        }
    }
    return -1;
}

/**
 * Number of entries in the dict, or 0 if NULL.
 * @param dict (ModuleDict*)
 * @return (int)
 */
int module_dict_size(ModuleDict* dict) { return dict ? dict->num_entries : 0; }

/**
 * Allocate and return an array of the dict's keys (borrowed pointers; caller frees the array),
 * writing the count to num_keys. NULL on NULL args, empty dict, or allocation failure.
 * @param dict (ModuleDict*)
 * @param num_keys (int*)
 * @return (const char**)
 */
const char** module_dict_keys(ModuleDict* dict, int* num_keys) {
    if (!dict || !num_keys)
        return NULL;
    *num_keys = dict->num_entries;
    if (dict->num_entries == 0)
        return NULL;

    const char** keys = cml_malloc((size_t)dict->num_entries * sizeof(const char*));
    if (!keys)
        return NULL;

    for (int i = 0; i < dict->num_entries; i++) {
        keys[i] = dict->entries[i].key;
    }
    return keys;
}
