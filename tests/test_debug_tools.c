#include "cml.h"
#include "core/cml_flags.h"
#include "core/error_stack.h"
#include "test_require.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/** Build a lazy log() of a 4-element float tensor. @param first float @return Tensor* */
static Tensor* lazy_log(float first) {
    float data[4] = {first, 1.0f, 2.0f, 4.0f};
    int shape[1]  = {4};
    Tensor* x     = tensor_from_data(data, shape, 1, NULL);
    REQUIRE(x != NULL);
    Tensor* y = uop_log(x);
    REQUIRE(y != NULL);
    tensor_free(x);
    return y;
}

/**
 * CHECK_NAN fails realization on an op that produces NaN and reports it on the error stack.
 * @return (void)
 */
static void test_check_nan(void) {
    printf("  test_check_nan...");
    cml_reset_ir_context();
    Tensor* ok = lazy_log(1.0f);
    REQUIRE(tensor_ensure_executed(ok) == 0);

    cml_reset_ir_context();
    Tensor* plain = lazy_log(-1.0f);
    REQUIRE(tensor_ensure_executed(plain) == 0);
    REQUIRE(isnan(tensor_get_float(plain, 0)));

    cml_reset_ir_context();
    error_stack_clear();
    int prev  = cml_flag_push(CML_FLAG_CHECK_NAN, 1);
    Tensor* y = lazy_log(-1.0f);
    REQUIRE(tensor_ensure_executed(y) != 0);
    const char* msg = error_stack_get_last_message();
    REQUIRE(msg && strstr(msg, "CHECK_NAN") && strstr(msg, "element 0"));
    cml_flag_pop(CML_FLAG_CHECK_NAN, prev);
    cml_reset_ir_context();
    printf(" PASS\n");
}

/** tensor_print handles matrices with elision, scalars and integer dtypes. @return void */
static void test_tensor_print(void) {
    printf("  test_tensor_print...\n");
    float data[2 * 9];
    for (int i = 0; i < 18; i++)
        data[i] = (float)i * 0.5f;
    int shape[2] = {2, 9};
    Tensor* m    = tensor_from_data(data, shape, 2, NULL);
    REQUIRE(m != NULL);
    tensor_print(m);
    int32_t ints[3]  = {-1, 0, 7};
    int ishape[1]    = {3};
    TensorConfig cfg = {.dtype = DTYPE_INT32, .has_dtype = true};
    Tensor* iv       = tensor_from_data(ints, ishape, 1, &cfg);
    REQUIRE(iv != NULL);
    tensor_print(iv);
    tensor_print(NULL);
    tensor_free(m);
    tensor_free(iv);
    printf("  test_tensor_print PASS\n");
}

int main(void) {
    printf("Debug tooling tests\n");
    test_check_nan();
    test_tensor_print();
    printf("All debug tooling tests passed.\n");
    return 0;
}
