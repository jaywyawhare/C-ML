#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "test_require.h"
#include <stdint.h>

#include "core/onnx.h"

int main(void) {
    printf("ONNX Runtime Tests\n");

    printf("  test_onnx_load_invalid...");
    REQUIRE(cml_onnx_load(NULL) == NULL);
    REQUIRE(cml_onnx_load("/nonexistent/definitely_missing.onnx") == NULL);
    REQUIRE(cml_onnx_load_buffer(NULL, 0) == NULL);
    const uint8_t garbage[] = {0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33};
    REQUIRE(cml_onnx_load_buffer(garbage, sizeof(garbage)) == NULL);
    REQUIRE(cml_onnx_load_buffer(garbage, 1) == NULL);
    printf(" PASS\n");

    printf("  test_onnx_op_supported_true...");
    REQUIRE(cml_onnx_op_supported("Add") == true);
    REQUIRE(cml_onnx_op_supported("Relu") == true);
    REQUIRE(cml_onnx_op_supported("MatMul") == true);
    printf(" PASS\n");

    printf("  test_onnx_op_supported_false...");
    REQUIRE(cml_onnx_op_supported("FakeOp") == false);
    REQUIRE(cml_onnx_op_supported("") == false);
    REQUIRE(cml_onnx_op_supported("NonExistentOp123") == false);
    printf(" PASS\n");

    printf("  test_onnx_common_ops_supported...");
    REQUIRE(cml_onnx_op_supported("Sub") == true);
    REQUIRE(cml_onnx_op_supported("Mul") == true);
    REQUIRE(cml_onnx_op_supported("Div") == true);
    REQUIRE(cml_onnx_op_supported("Sigmoid") == true);
    REQUIRE(cml_onnx_op_supported("Tanh") == true);
    REQUIRE(cml_onnx_op_supported("Softmax") == true);
    REQUIRE(cml_onnx_op_supported("Conv") == true);
    REQUIRE(cml_onnx_op_supported("Reshape") == true);
    printf(" PASS\n");

    printf("  test_onnx_list_supported_ops...");
    const char** ops = NULL;
    int count        = 0;
    int ret          = cml_onnx_list_supported_ops(&ops, &count);
    REQUIRE(ret == 0);
    REQUIRE(count > 20);
    REQUIRE(ops != NULL);
    printf(" (count=%d) ", count);

    int found_add = 0, found_relu = 0, found_matmul = 0;
    for (int i = 0; i < count; i++) {
        REQUIRE(ops[i] != NULL);
        REQUIRE(strlen(ops[i]) > 0);
        if (strcmp(ops[i], "Add") == 0)
            found_add = 1;
        if (strcmp(ops[i], "Relu") == 0)
            found_relu = 1;
        if (strcmp(ops[i], "MatMul") == 0)
            found_matmul = 1;
    }
    REQUIRE(found_add == 1);
    REQUIRE(found_relu == 1);
    REQUIRE(found_matmul == 1);
    printf("PASS\n");

    printf("All ONNX runtime tests passed.\n");

    return 0;
}
