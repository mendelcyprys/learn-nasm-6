# Lesson 02 — The Programming Model and Host API

**Goal:** understand the object model and the index space properly, so the
host code stops being boilerplate you copy.

## 1. The object graph

```
Platform  ──►  Device  ──►  Context  ──►  Command Queue
                              │              │
                              ├──► Buffer    └──► enqueue operations
                              └──► Program ──► Kernel
```

- **Platform** — an implementation. You have one: Intel's NEO.
- **Device** — the GPU. (Intel's CPU OpenCL runtime is a separate,
  optional package; if `clinfo` shows two devices, that's why.)
- **Context** — the ownership scope for buffers, programs, and queues.
- **Command queue** — where work is submitted. In-order by default;
  out-of-order optionally.
- **Program** — compiled code, from source or a binary.
- **Kernel** — one entry point in a program, plus its arguments.

Kernel arguments are **stateful**: `clSetKernelArg` mutates the kernel
object. That makes a `cl_kernel` non-reentrant — two threads setting args
on the same kernel object will corrupt each other. Clone the kernel per
thread if you need that.

## 2. The index space

`clEnqueueNDRangeKernel` launches a grid of work-items:

```c
size_t global[2] = { 1024, 1024 };     /* total work-items per dimension */
size_t local[2]  = { 16, 16 };          /* work-group size */
clEnqueueNDRangeKernel(q, kern, 2, NULL, global, local, 0, NULL, NULL);
```

That's 1,048,576 work-items in 4,096 work-groups of 256.

Inside the kernel:

```c
get_global_id(dim)     /* this work-item's index in the whole grid */
get_local_id(dim)      /* its index within its work-group */
get_group_id(dim)      /* which work-group */
get_global_size(dim)   /* total grid size */
get_local_size(dim)    /* work-group size */
get_num_groups(dim)
```

Three constraints worth knowing before you hit them:

**`global` must be a multiple of `local`** in OpenCL 1.x semantics. OpenCL
2.0+ allows remainder groups, but relying on it is fragile — round up and
bounds-check instead:

```c
__kernel void safe(__global float *dst, int n) {
    int i = get_global_id(0);
    if (i >= n) return;             /* the standard idiom */
    ...
}
```

**`local` has a maximum**, per device and per kernel. Query it — the
per-kernel limit is lower when the kernel uses many registers:

```c
size_t wgs;
clGetKernelWorkGroupInfo(kern, dev, CL_KERNEL_WORK_GROUP_SIZE,
                         sizeof wgs, &wgs, NULL);
```

**Passing `NULL` for `local`** lets the runtime choose. Convenient, and
usually decent, but it can't know your access pattern. Measure before
trusting it.

## 3. Work-group size matters

A work-group:

- runs entirely on **one subslice**, so its work-items can share local
  memory and synchronize;
- is divided into subgroups of 8/16/32, which are the actual SIMD units;
- occupies hardware threads — bigger groups mean fewer groups resident.

Rules of thumb for Xe-LP, all of which you should verify by measurement:

- Make it a **multiple of the subgroup size**, or you waste lanes.
- 64–256 is usually a good range.
- Too large limits how many groups fit per subslice, hurting latency
  hiding.
- Too small wastes the dispatch and leaves lanes idle.

## 4. Buffers, and the integrated-GPU advantage

```c
cl_mem buf = clCreateBuffer(ctx, flags, size, host_ptr, &err);
```

The flags that matter:

| Flag | Meaning |
|---|---|
| `CL_MEM_READ_ONLY` / `WRITE_ONLY` / `READ_WRITE` | From the *kernel's* perspective |
| `CL_MEM_COPY_HOST_PTR` | Copy the host data in now |
| `CL_MEM_USE_HOST_PTR` | Use the host allocation directly — **zero copy** |
| `CL_MEM_ALLOC_HOST_PTR` | Allocate host-accessible memory — **zero copy** |

**On your integrated GPU, this is a much bigger deal than on a discrete
card.** There's no PCIe bus and no separate VRAM: the GPU reads the same
DRAM the CPU does. With the right flags there is no transfer at all.

The reliable recipe on Intel:

```c
cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                            size, NULL, &err);
float *p = clEnqueueMapBuffer(q, buf, CL_TRUE, CL_MAP_WRITE,
                              0, size, 0, NULL, NULL, &err);
/* write directly into p — no staging buffer */
clEnqueueUnmapMemObject(q, buf, p, 0, NULL, NULL);
```

`ALLOC_HOST_PTR` lets the driver allocate memory that satisfies the GPU's
alignment requirements, so it can be shared without a copy.
`USE_HOST_PTR` on an arbitrary `malloc` pointer may force a copy if the
alignment is wrong — typically 4096-byte page alignment and 64-byte cache
line alignment. Use `posix_memalign` if you go that route.

Measuring the difference between copy and zero-copy is exercise 2.4, and
on this hardware the result is often dramatic.

## 5. Synchronization and events

The queue is in-order by default, so operations complete in submission
order. But **enqueue calls are asynchronous** — they return before the work
runs.

```c
cl_event ev;
clEnqueueNDRangeKernel(q, kern, 1, NULL, &global, &local, 0, NULL, &ev);
clWaitForEvents(1, &ev);                 /* block until done */
clFinish(q);                              /* or: wait for everything */
```

Events also give you timing, which is how you'll measure kernels for the
rest of the course:

```c
cl_command_queue_properties props[] = {
    CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
};
cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, props, &err);

/* ...after the event completes... */
cl_ulong t0, t1;
clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, NULL);
clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   sizeof t1, &t1, NULL);
printf("kernel: %.3f ms\n", (t1 - t0) / 1e6);
```

That measures **kernel execution only** — not enqueue overhead, not
transfers. Wall-clock around the whole operation measures something
different and usually more honest. Report both.

## 6. A reusable harness

You'll write dozens of kernels. Build this once:

```c
/* clutil.h */
typedef struct {
    cl_platform_id   plat;
    cl_device_id     dev;
    cl_context       ctx;
    cl_command_queue q;
} cl_env;

int  cl_init(cl_env *e);                     /* pick GPU, enable profiling */
void cl_teardown(cl_env *e);
cl_program cl_build(cl_env *e, const char *path, const char *options);
double cl_time_kernel(cl_env *e, cl_kernel k, int dims,
                      const size_t *global, const size_t *local, int reps);
void cl_check(cl_int err, const char *what);
```

Two things to build into it now:

**Always print the build log**, even on success — Intel's compiler emits
useful warnings you'll otherwise never see.

**Add a `-cl-std=CL3.0` and a `-cl-kernel-arg-info` build option** so you
can query argument names later.

## 7. Program binaries

Source compilation happens at runtime and is slow. You can cache:

```c
size_t bin_size;
clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof bin_size, &bin_size, NULL);
unsigned char *bin = malloc(bin_size);
clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof bin, &bin, NULL);
/* save bin to disk; later use clCreateProgramWithBinary */
```

That binary contains the **actual Xe machine code**. Lesson 05 pulls it
apart, and it's the artifact that makes Lessons 06–09 possible.

## Exercises

**2.1 — Contract: the harness.** Build `clutil.h`/`clutil.c` with the
functions above. Every later lesson uses it, so make it good. Include
device selection by name substring so you can force the GPU if a CPU
runtime is also installed.

**2.2 — Work-group size sweep.** For a simple elementwise kernel over 2²⁴
elements, time work-group sizes 1, 8, 16, 32, 64, 128, 256, 512, and
whatever the max is. Plot or tabulate. Where is the peak, and where does it
fall off? Compare against what `NULL` (runtime's choice) gives.

**2.3 — The per-kernel limit.** Write a kernel that uses many registers
(a long chain of live float variables). Query
`CL_KERNEL_WORK_GROUP_SIZE` for it and compare against the device maximum.
Explain the difference in terms of register pressure — Course 4's Lesson 10
and 11 are directly relevant.

**2.4 — Zero copy.** Time the same workload three ways: `COPY_HOST_PTR`
with explicit read/write, `ALLOC_HOST_PTR` with map/unmap, and
`USE_HOST_PTR` on a `posix_memalign`'d buffer. Report total wall time
including transfers. On integrated graphics the difference should be
large — quantify it.

**2.5 — Enqueue overhead.** Time an empty kernel (`__kernel void nop() {}`)
launched 10,000 times. Divide. That's your per-launch cost, and it's the
floor on how small a useful kernel can be. Compare against the event-based
kernel time for the same launches.

**2.6 — Contract: 2D indexing.**

> `void transpose(float *dst, const float *src, int w, int h)`
> Naive version, one work-item per element.

Get the 2D index space right. Verify against a CPU transpose. Keep it —
Lesson 03 makes it fast, and the naive version is the baseline.

**2.7 — Out-of-order queues.** Create a queue with
`CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE` and enqueue three independent
kernels. Use events to express the dependencies you actually need. Measure
against the in-order version. Does Intel's runtime exploit it?

**2.8 — Save a binary.** Extract a program binary and write it to disk.
Note its size. Run `file` and `xxd | head` on it. You're looking at
something you'll be dissecting in Lesson 05 — get familiar with what it
looks like now.
