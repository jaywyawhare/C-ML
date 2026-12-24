# Graph Mode

C-ML is always lazy. Calling an op adds a node to a graph and returns straight away. The
graph runs when you read a result.

```c
Tensor* a = cml_zeros_2d(10, 20);
Tensor* b = cml_ones_2d(10, 20);
Tensor* c = tensor_add(a, b);          // nothing computed yet

float v = tensor_get_float(c, 0);      // runs the graph
```

`tensor_ensure_executed(c)`, `tensor_data_ptr(c)` and `cml_backward(loss, ...)` also run it.

The default graph is per thread and keeps growing in a loop, so reset it between steps. See
[IR Graph Management](ir_graph_management.md).

## Capturing a graph yourself

To inspect or optimize a graph, capture ops into one you own:

```c
float av[] = {1, 2, 3, 4}, bv[] = {5, 6, 7, 8};
int shape[] = {4};
Tensor* a = cml_tensor(av, shape, 1, NULL);
Tensor* b = cml_tensor(bv, shape, 1, NULL);

CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
cml_ir_enable_auto_capture(ir);
Tensor* c = tensor_mul(tensor_add(a, b), a);
cml_ir_disable_auto_capture();

char* text = cml_ir_to_string(ir);
printf("%s\n", text);
cml_free(text);

cml_ir_optimize(ir);                   // drop unused nodes, then fuse
if (cml_ir_execute(ir) == 0)
    printf("%g\n", tensor_get_float(c, 0));

cml_ir_free(ir);
```

Strings returned by the library must be freed with `cml_free`, not `free`.

You can also add nodes directly with `cml_ir_add_uop(ir, UOP_ADD, inputs, 2, NULL)`.
