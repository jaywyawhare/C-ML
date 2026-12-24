# IR Graph Management

Ops add nodes to a per-thread graph. In a loop that graph has to be cleared, and clearing it
frees tensors. This page covers when to do it and what survives.

## In a training loop

```c
for (int step = 0; step < steps; step++) {
    cml_optim_zero_grad(opt);
    Tensor* loss = cml_nn_mse_loss(cml_nn_module_forward(model, x), y);
    cml_backward(loss, NULL, false, false);
    cml_optim_step(opt);

    cml_autograd_step_end(loss);       // keeps loss readable, frees the graph
    printf("%f\n", tensor_get_float(loss, 0));
}
```

`cml_backward()` never resets the graph. `cml_train` resets it before every batch, so you only
need this in loops you write yourself.

| Function | Frees | Use |
|----------|-------|-----|
| `cml_autograd_step_end(keep)` | The graph, except `keep` | End of a training step |
| `cml_reset_ir_graph_only()` | The graph | Same, when there is nothing to keep |
| `cml_reset_ir_context()` | The graph and the plan and buffer caches | Between unrelated workloads |

Keeping the caches means the next step reuses its compiled plan instead of planning again.

A loop that never resets stays bounded only if you `tensor_free()` the results you are done
with. [Memory Management](memory_management.md#graph-ownership-and-loops-without-a-reset) has
the details.

## What survives a reset

Parameters and tensors in memory you own survive. A tensor computed through the graph does
not: its storage comes from the execution pool, and the reset takes that pool back. This also
applies to `tensor_zeros_2d` and similar, which are ops too.

```c
/* Wrong: data points into the pool */
Tensor* inputs = tensor_zeros_2d(n, dim);
float* data = (float*)tensor_data_ptr(inputs);

for (int step = 0; step < steps; step++) {
    memcpy(batch_data, data + offset, bytes);   /* reads freed memory from step 2 on */
    cml_reset_ir_context();
}
```

So:

1. Keep long-lived data in plain host memory and build tensors from it each step.
2. Read the values you need before the reset.
3. Free a step's tensors before the reset, not after.
4. Don't keep an `ir_context` or `ir_node` pointer across a reset.

```c
float* dataset = malloc((size_t)n * dim * sizeof(float));

for (int step = 0; step < steps; step++) {
    Tensor* batch = tensor_zeros_2d(batch_size, dim);
    memcpy(tensor_data_ptr(batch), dataset + offset, bytes);
    Tensor* out  = module_forward(model, batch);
    Tensor* loss = cml_nn_mse_loss(out, target);
    cml_backward(loss, NULL, false, false);
    cml_optim_step(opt);

    tensor_free(loss);
    tensor_free(out);
    tensor_free(batch);
    cml_reset_ir_context();
}
```

Getting this wrong usually crashes far from the cause, often inside a BLAS call.
AddressSanitizer can miss it, because the pool is still valid memory. Configure with
`-DCML_ALLOC_PASSTHROUGH=ON` so that it sees every allocation.

To hold a tensor from outside the C core, for example in a language binding, use
`tensor_pin()` and `tensor_release()`.

## Gradients

If you reset with `cml_ir_reset_global_context()` before the optimizer has run, compute the
gradients first:

```c
cml_ir_ensure_gradients_executed(cml_ir_get_or_create_context());
cml_ir_reset_global_context();
```

## Exporting the graph

`cml_ir_export_kernel_analysis(ir, optimized)` returns the kernels as JSON. Pass `true` to
leave out dead nodes. Free the string with `cml_free`.

```c
char* json = cml_ir_export_kernel_analysis(ir, true);
if (json)
    puts(json);
cml_free(json);
```

`VIZ=1` does this for you and shows the result in [Kernel Studio](kernel_studio.md).

## Common problems

| Symptom | Cause |
|---------|-------|
| Loss is garbage after a reset | Read it before, or use `cml_autograd_step_end(loss)` |
| Gradients are zero | The graph was reset before they were computed |
| "Cannot compute gradients for NULL tensor" | An input was freed by an earlier reset |
| Memory grows every epoch | The loop never resets the graph |
| Dashboard shows one flat point | Call `training_metrics_complete_epoch()` once per epoch |
