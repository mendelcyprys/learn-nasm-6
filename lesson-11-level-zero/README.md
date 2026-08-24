# Lesson 11 — Level Zero

**Goal:** the layer between OpenCL's convenience and Lesson 10's ioctls.
Explicit control, no hidden decisions, and a much more pleasant place to
build real work than raw GEM.

## 1. What it is

Level Zero (`ze`) is Intel's low-level compute API, part of oneAPI. It sits
where CUDA's driver API sits relative to the runtime API — but lower, and
with no equivalent of CUDA's implicit context and stream conveniences.

Compared to OpenCL:

| | OpenCL | Level Zero |
|---|---|---|
| Memory | `cl_mem` objects, map/unmap | Real pointers (USM) |
| Command submission | Enqueue, immediate | **Command lists** — recorded, then executed |
| Synchronization | Events, in-order queues | Explicit fences, events, barriers |
| Kernel input | Source or binary | SPIR-V or native binary |
| Hidden behaviour | Some | Almost none |
| Multi-device | Awkward | First-class |

The headline difference is **command lists**. Instead of enqueuing
operations one at a time, you *record* a sequence and then submit it as a
unit, possibly many times. That amortizes submission overhead and gives the
driver the whole picture up front.

If you've used Vulkan, this is the same model. It's also close to what
you'd build yourself on top of Lesson 10's batch buffers — which is exactly
what it is.

## 2. Unified Shared Memory

Level Zero gives you pointers, not opaque handles:

```c
void *shared;
ze_device_mem_alloc_desc_t dev_desc = { .stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC };
ze_host_mem_alloc_desc_t host_desc  = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };

zeMemAllocShared(context, &dev_desc, &host_desc, size, 64, device, &shared);

/* just use it from the CPU */
float *f = shared;
f[0] = 1.0f;

/* and pass it straight to a kernel */
zeKernelSetArgumentValue(kernel, 0, sizeof(void *), &shared);
```

Three allocation kinds:

| Kind | Accessible from | Notes |
|---|---|---|
| `zeMemAllocHost` | CPU and GPU | Lives in host memory |
| `zeMemAllocDevice` | GPU only | Device-local; on an iGPU, still DRAM |
| `zeMemAllocShared` | CPU and GPU, migratable | The convenient default |

**On your integrated GPU the distinction largely collapses** — everything
is the same DRAM. `AllocShared` is essentially free and there's no
migration cost. On a discrete card these choices matter enormously.

That's worth noticing: you're working on hardware where the memory model is
unusually simple, and code that performs well here may not transfer to a
discrete GPU without thought.

## 3. Command lists

```c
ze_command_list_desc_t cl_desc = {
    .stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
    .commandQueueGroupOrdinal = compute_ordinal,
};
ze_command_list_handle_t cmdlist;
zeCommandListCreate(context, device, &cl_desc, &cmdlist);

/* record */
zeCommandListAppendMemoryCopy(cmdlist, dst, src, size, NULL, 0, NULL);
zeCommandListAppendBarrier(cmdlist, NULL, 0, NULL);
zeCommandListAppendLaunchKernel(cmdlist, kernel, &group_count, NULL, 0, NULL);
zeCommandListClose(cmdlist);

/* execute — possibly many times */
zeCommandQueueExecuteCommandLists(queue, 1, &cmdlist, fence);
zeCommandQueueSynchronize(queue, UINT64_MAX);
```

**Recording is separate from execution.** A command list you build once can
be executed repeatedly with no re-recording cost. For an iterative
algorithm running the same sequence thousands of times, that eliminates
nearly all host-side overhead.

There are also **immediate command lists**, which execute as you append —
closer to OpenCL's model, and lower latency for one-off work.

## 4. Loading kernels

Level Zero takes SPIR-V or native binaries — never source. So you compile
ahead of time, which you've been doing since Lesson 05.

```c
ze_module_desc_t mod_desc = {
    .stype        = ZE_STRUCTURE_TYPE_MODULE_DESC,
    .format       = ZE_MODULE_FORMAT_IL_SPIRV,
    .inputSize    = spirv_size,
    .pInputModule = spirv_data,
    .pBuildFlags  = "",
};
ze_module_handle_t module;
ze_module_build_log_handle_t build_log;
zeModuleCreate(context, device, &mod_desc, &module, &build_log);
```

Use `ZE_MODULE_FORMAT_NATIVE` to load a pre-compiled binary — including,
potentially, one containing machine code you modified in Lesson 09. That
makes Level Zero a plausible Route E for that lesson's problem, and often
an easier one than patching an OpenCL binary container.

**Always read the build log**, even on success:

```c
size_t log_size = 0;
zeModuleBuildLogGetString(build_log, &log_size, NULL);
char *log = malloc(log_size);
zeModuleBuildLogGetString(build_log, &log_size, log);
if (log_size > 1) fprintf(stderr, "build log:\n%s\n", log);
zeModuleBuildLogDestroy(build_log);
```

## 5. Explicit synchronization

Level Zero makes you say what depends on what. Nothing is implicit.

```c
ze_event_pool_desc_t pool_desc = {
    .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
    .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
    .count = 8,
};
zeEventPoolCreate(context, &pool_desc, 1, &device, &pool);

ze_event_desc_t ev_desc = {
    .stype  = ZE_STRUCTURE_TYPE_EVENT_DESC,
    .index  = 0,
    .signal = ZE_EVENT_SCOPE_FLAG_HOST,
    .wait   = ZE_EVENT_SCOPE_FLAG_HOST,
};
zeEventCreate(pool, &ev_desc, &event);

/* kernel A signals the event; kernel B waits on it */
zeCommandListAppendLaunchKernel(cmdlist, kernelA, &count, event, 0, NULL);
zeCommandListAppendLaunchKernel(cmdlist, kernelB, &count, NULL, 1, &event);
```

More verbose than OpenCL's in-order queue, and more powerful: you get a
dependency graph rather than a linear sequence, so independent work can
overlap.

Event pools also support **timestamps**, which give you kernel timing with
less overhead than OpenCL's profiling events.

## 6. Where it sits

```
your code
    │
    ├─ OpenCL        (Lessons 01–09)  — convenient, some hidden decisions
    ├─ Level Zero    (this lesson)     — explicit, still portable across Intel GPUs
    └─ i915 ioctls   (Lesson 10)       — total control, no portability, hard
```

Level Zero is where you'd actually build a demanding application. Lesson 10
is where you'd go to understand what Level Zero does, or to do something it
doesn't expose.

**Level Zero is implemented on top of the same ioctls you used in Lesson
10.** You can see this: `strace` a Level Zero program and watch the
`DRM_IOCTL_I915_*` calls go by. That's exercise 11.8, and it's the most
direct way to connect the two lessons.

## 7. SYCL, briefly

SYCL is the C++ layer above Level Zero — single-source, so kernels are
written as C++ lambdas in the same file as host code, and the compiler
splits them.

```cpp
queue q;
q.parallel_for(range<1>(n), [=](id<1> i) { dst[i] = src[i] * 2.0f; }).wait();
```

Much more pleasant to write, and it compiles down through SPIR-V to the
same machine code you've been reading. `icpx -fsycl` from oneAPI, or
open-source DPC++.

Worth knowing it exists. Not worth using in this course, because the point
here has been to see through the layers rather than add one.

## Exercises

**11.1 — Contract: a Level Zero harness.** Port your Lesson 02 harness:
driver/device discovery, context, command queue, module loading from
SPIR-V, kernel launch, timing. Run one of your existing kernels through it
and verify identical results.

**11.2 — USM comparison.** Allocate the same buffer with `AllocHost`,
`AllocDevice`, and `AllocShared`. Time a kernel using each, including any
transfers. On integrated graphics, report how much difference there
actually is — and predict what would change on a discrete GPU.

**11.3 — Command list reuse.** Record a command list containing ten kernel
launches. Execute it 1,000 times. Compare total time against enqueuing
10,000 kernels individually through OpenCL. Report the overhead saved.

**11.4 — Immediate vs recorded.** Compare an immediate command list against
a recorded one for a single small kernel. Which has lower latency? Explain.

**11.5 — Contract: a dependency graph.** Build four kernels where A and B
are independent, C depends on both, and D depends on C. Express it with
events. Verify correctness, then measure against a fully serialized
version. Does the runtime actually overlap A and B?

**11.6 — Timestamps.** Use timestamp events to measure kernel duration.
Compare against OpenCL's profiling events and against wall-clock. Report
all three for the same kernel and explain the differences.

**11.7 — Native binary.** Load a `ZE_MODULE_FORMAT_NATIVE` binary. Then try
loading a binary containing hand-modified machine code from Lesson 09.
Report whether this is an easier route than patching the OpenCL container.

**11.8 — Trace the ioctls.** `strace -e trace=ioctl` a Level Zero program.
Identify the `DRM_IOCTL_I915_*` calls and map them onto what you did by
hand in Lesson 10. Count how many ioctls a single kernel launch costs.

**11.9 — Three-layer comparison.** Run the same kernel through OpenCL,
Level Zero, and direct submission. Report kernel time (should be identical
— same machine code) and end-to-end time (should differ). Explain the gap.

**11.10 — SYCL, once.** Write one kernel in SYCL, compile it, and extract
the generated Xe assembly with the techniques from Lesson 05. Confirm it's
the same kind of code. Then decide for yourself which layer you'd use for
real work.
