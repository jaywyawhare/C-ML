#ifndef CML_TEST_MODULE_PARAMS_H
#define CML_TEST_MODULE_PARAMS_H

#include "cml.h"
#include "nn.h"

/**
 * Set every element of every parameter to v.
 * @param m (Module*)
 * @param v (float)
 * @return (void)
 */
static inline void set_all(Module* m, float v) {
    Parameter** p = NULL;
    int np        = 0;
    module_collect_parameters(m, &p, &np, true);
    for (int i = 0; i < np; i++) {
        float* d = (float*)tensor_data_ptr(p[i]->tensor);
        for (size_t j = 0; j < p[i]->tensor->numel; j++)
            d[j] = v;
    }
    cml_free(p);
}

/**
 * First element of the first parameter.
 * @param m (Module*)
 * @return (float)
 */
static inline float first_param(Module* m) {
    Parameter** p = NULL;
    int np        = 0;
    module_collect_parameters(m, &p, &np, true);
    float* d = (float*)tensor_data_ptr(p[0]->tensor);
    float v  = d ? d[0] : 0.0f;
    cml_free(p);
    return v;
}

#endif
