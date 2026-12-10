# Memory Management

C-ML provides a layered memory management system for tensor computation: a size-class allocator with per-thread caches, a TLSF allocator for O(1) allocation of large blocks, and safe allocation wrappers with debugging support.

## Architecture Overview

```
Application / Graph Execution
     |
     v
Executor buffer cache + execution-plan buffer lending
     |
     v
cml_malloc / cml_free (size-class bins, per-thread caches)
     |
     v
TLSF Allocator (general-purpose, O(1) alloc/free)
     |
     v
Safe wrappers / device-aware allocation
     |
     v
malloc / device_alloc (CPU, GPU, etc.)
```

**Header files:**
- `include/alloc/cml_allocator.h` - Size-class allocator (`cml_malloc` / `cml_free`)
- `include/alloc/tlsf_alloc.h` - TLSF allocator
- `include/alloc/memory_management.h` - Safe allocation helpers

**Source files:**
- `src/alloc/cml_allocator.c`
- `src/alloc/tlsf_alloc.c`
- `src/alloc/memory_management.c`

## TLSF Allocator (Two-Level Segregated Fit)

The TLSF allocator provides **O(1) time** allocation and deallocation with bounded fragmentation. It is suitable as a general-purpose allocator for tensor data and intermediate buffers.

### How It Works

TLSF uses a two-level bitmap index to locate free blocks:

- **First level (FL):** `floor(log2(size))` - groups blocks by power-of-two size ranges.
- **Second level (SL):** subdivides each FL range into 16 equal parts for finer granularity.
- Bitmaps at each level allow O(1) lookup of the best-fit free block using hardware bit-scan instructions (`__builtin_clz`, `__builtin_ctz`).

Memory layout within the pool:

```
[Block Header | User Data] [Block Header | User Data] ... [Sentinel Header]
```

Each block header stores a `prev_phys` pointer and a `size` field. The two least-significant bits of `size` encode flags: `FLAG_FREE` and `FLAG_PREVFREE`. Free blocks store `next_free` and `prev_free` pointers in the user data area, forming doubly-linked segregated free lists.

### Configuration Constants

| Constant | Value | Meaning |
|---|---|---|
| `TLSF_FL_INDEX_COUNT` | 32 | Number of first-level buckets |
| `TLSF_SL_INDEX_COUNT` | 16 | Subdivisions per first-level bucket |
| `TLSF_MIN_BLOCK_SIZE` | 16 | Minimum allocation size (bytes) |
| `TLSF_ALIGN` | 16 | Allocation alignment (bytes) |

### API

```c
CMLTLSFAllocator* cml_tlsf_create(size_t pool_size);
CMLTLSFAllocator* cml_tlsf_create_with_pool(void* pool, size_t pool_size);

// Destroy
void cml_tlsf_destroy(CMLTLSFAllocator* alloc);

void* cml_tlsf_alloc(CMLTLSFAllocator* alloc, size_t size);
void* cml_tlsf_alloc_aligned(CMLTLSFAllocator* alloc, size_t size, size_t alignment);
void cml_tlsf_free(CMLTLSFAllocator* alloc, void* ptr);  // O(1), coalesces adjacent free blocks

// Realloc (tries in-place expansion before falling back to alloc+copy+free)
void* cml_tlsf_realloc(CMLTLSFAllocator* alloc, void* ptr, size_t new_size);

// Query allocated size for a pointer
size_t cml_tlsf_alloc_size(CMLTLSFAllocator* alloc, void* ptr);

void cml_tlsf_stats(const CMLTLSFAllocator* alloc,
                     size_t* used, size_t* peak,
                     size_t* num_allocs, size_t* num_frees);

// Debug: verify allocator integrity (bitmap consistency, block chain)
bool cml_tlsf_check(const CMLTLSFAllocator* alloc);
```

### Usage Example

```c
CMLTLSFAllocator* alloc = cml_tlsf_create(64 * 1024 * 1024);
float* data = (float*)cml_tlsf_alloc(alloc, 1024 * sizeof(float));
float* aligned = (float*)cml_tlsf_alloc_aligned(alloc, 4096, 64);  // 64-byte alignment for SIMD

// Free
cml_tlsf_free(alloc, data);
cml_tlsf_free(alloc, aligned);

size_t used, peak;
cml_tlsf_stats(alloc, &used, &peak, NULL, NULL);

cml_tlsf_destroy(alloc);
```


## Safe Allocation Wrappers

The `memory_management.h` module provides safe wrappers around standard `malloc`, `calloc`, `realloc`, and `free` with error logging and debugging support. These are intended for **CPU-side struct allocations** (not tensor data).

```c
// Safe malloc with file/line tracking
void* cml_safe_malloc(size_t size, const char* file, int line);

// Safe calloc (zeroed memory)
void* cml_safe_calloc(size_t nmemb, size_t size, const char* file, int line);

// Safe realloc
void* cml_safe_realloc(void* ptr, size_t size, const char* file, int line);

// Safe free (sets pointer to NULL to prevent double-free)
void cml_safe_free(void** ptr);
```

### Device-Aware Allocation

For tensor data that may reside on GPU or other accelerator memory:

```c
void* cml_device_alloc(size_t size);
void cml_device_free(void* ptr, DeviceType device);
```

These delegate to the device abstraction layer (`device_alloc` / `device_free`) which routes to the appropriate backend (CPU `malloc`, CUDA `cuMemAlloc`, etc.).


## Tensor Reference Counting and External Ownership

Individual `Tensor` structs are managed by reference counting, independent of the
allocators above. A tensor carries two counters:

| Field | Meaning |
|---|---|
| `ref_count` | Internal graph/API references. `tensor_free()` decrements it and only proceeds once it reaches 0. |
| `external_refs` | References held **outside** the C core - e.g. a Python (or other language) wrapper that will free the tensor itself. |

### Why external references exist

C-ML executes lazily and rewrites/tears down the IR graph at run boundaries (and,
per step, inside `optimizer.step()`). A language binding, however, may still hold a
wrapper object pointing at a tensor that the graph teardown is about to free - which would leave the wrapper with a dangling pointer (use-after-free). The
`external_refs` counter closes that gap.

### API

```c
void tensor_pin(Tensor* t);      // ++external_refs: an external owner now holds t
void tensor_release(Tensor* t);  // --external_refs, then tensor_free(t)
```

### Detach-and-keep semantics

`tensor_free()` checks `external_refs` before releasing memory:

- If `external_refs == 0`, it frees normally (clears the IR-node back-pointer,
  forgets the tensor from the graph cache, releases data and metadata).
- If `external_refs > 0`, it **does not free**. Instead it *detaches* the tensor
  from the graph and keeps it alive: any borrowed execution-plan buffer is copied
  into an owned allocation (so the tensor is self-contained), and all links into
  the possibly-about-to-be-freed graph (`ir_node`, `ir_context`, saved IR state)
  are cleared. The tensor's `ref_count` stays at 0, so the owner's later
  `tensor_release()` performs the real free.

This makes a graph teardown safe even while an external owner holds the tensor:
the tensor is snapshotted out of the graph rather than pulled out from under the
owner.

### Usage from a language binding

```c
Tensor* t = /* some tensor returned by the C core */;
tensor_pin(t);          // wrapper takes ownership
// ... graph may reset/teardown any number of times; t stays valid ...
tensor_release(t);      // wrapper is done; frees t if nothing else references it
```

The Python bindings do exactly this: wrapping a C tensor pointer calls
`tensor_pin()`, and the wrapper's `__del__` calls `tensor_release()`. This is what
lets Python tensors survive the per-step graph reset that `optimizer.step()`
performs during training.

### Graph ownership and loops without a reset

An op's result is owned by the graph: it stays valid until `cml_reset_ir_context()`
or until the caller frees it with `tensor_free()`. Each consumer node also holds a
reference on each graph-produced input, so a caller may free a result before the
work that reads it has run.

After a top-level execute, executed nodes that no later work can read are
retired (a node goes once it was a candidate at two consecutive sweeps), so a loop
that never resets the graph keeps a bounded node list:

- Retiring a consumer hands its input references to a surviving reader of the same
  tensor, or drops them when nothing still reads it.
- Results the caller already freed are released once their last consumer
  retires.
- Intermediates built by lowering or by a non-retaining backward are never handed
  to a caller, so the graph frees them as soon as nothing reads them; a published
  gradient lives on through its parameter's reference.
- Results the caller never frees stay alive until the reset, by contract. A loop
  that runs indefinitely without resetting should `tensor_free()` what it builds.

A graph that will be re-run (`cml_ir_clear_executed`, static-graph training, traced
execution) is pinned with `cml_ir_set_retain_executed` and keeps every node.

## Choosing the Right Allocator

| Scenario | Recommended Allocator |
|---|---|
| General-purpose tensor allocation with minimal fragmentation | TLSF allocator |
| CPU-side struct/metadata allocation | Safe allocation wrappers |
| Device-specific memory (GPU VRAM, etc.) | `cml_device_alloc` / backend buffer system |
