# Lesson 01 — SIMD to SIMT

**Goal:** see that you already know the hard part. GPU programming is the
mask-and-blend model from Course 2, scaled up and given nicer syntax.

## 1. The same idea, relabelled

In Course 2 you wrote this:

```nasm
    vmovups ymm0, [rsi + rax*4]      ; load 8 floats
    vmulps  ymm0, ymm0, ymm1          ; multiply all 8
    vmovups [rdi + rax*4], ymm0        ; store 8
```

Eight lanes, one instruction, no per-lane branching. To do `if (a[i] > 0)`
you computed both sides and blended with a mask.

Here is the GPU equivalent:

```c
__kernel void scale(__global float *dst, __global const float *src, float k) {
    int i = get_global_id(0);
    dst[i] = src[i] * k;
}
```

It reads as scalar code — one element, no vectors. But the hardware runs it
**8, 16, or 32 lanes at a time**, in lockstep, on the same instruction
stream. The compiler vectorizes across your `get_global_id` index.

That's the entire difference between SIMD and SIMT: **SIMD makes you write
the vector; SIMT lets you write one lane and vectorizes for you.** The
hardware underneath is the same kind of machine.

| Course 2 (AVX) | GPU (SIMT) |
|---|---|
| Lane | Work-item |
| YMM register (8 floats) | Subgroup (8/16/32 work-items) |
| `vcmpps` producing a mask | Divergent `if`, handled by masks |
| `vblendvps` | The hardware doing it implicitly |
| `vmovmskps` + `test` + `jz` | Subgroup `any()` / `all()` |
| Loop over the array | NDRange, dispatched by the hardware |
| 16 YMM registers | 128 GRF registers per thread |
| 1 core running 1 stream | ~96 EUs × 7 threads, all running streams |

## 2. Divergence is still mask-and-blend

Write this:

```c
if (x > 0.0f) y = a; else y = b;
```

On a CPU with AVX you'd write compare, `andps`, `andnps`, `orps` by hand
(Course 2, Lesson 05). On the GPU you write the `if` — and the hardware
does exactly the same thing: **executes both sides with a lane mask**, so
lanes take the branch they didn't want and have their results discarded.

The cost is identical too. If half your subgroup takes each side, you pay
for both. **Divergence within a subgroup costs real time; divergence
between subgroups is free.** That's the single most important performance
fact in GPU programming, and it's Course 2's lesson restated.

The exception the GPU has that AVX doesn't: if *every* lane in the subgroup
agrees, the hardware can skip the untaken side entirely. Uniform branches
are cheap.

## 3. What's genuinely new

Three things don't have a Course 2 analogue:

**Massive thread-level parallelism.** ~96 EUs, 7 hardware threads each,
each thread running 8–32 lanes. That's thousands of work-items in flight.
Latency is hidden by switching threads rather than by out-of-order
execution — when one thread stalls on memory, another runs. There is no
speculation, no reordering, no branch predictor. The GPU hides latency by
having more work, not by being clever.

**A memory hierarchy you manage explicitly.** Local memory (a
software-managed scratchpad, shared within a work-group) has no CPU
equivalent — it's a cache you control. Lesson 03.

**Barriers and work-group cooperation.** Work-items in a group can
synchronize and share data. That's a programming model with no SIMD
analogue.

## 4. First kernel

`scale.cl`:

```c
__kernel void scale(__global float *dst,
                    __global const float *src,
                    const float k)
{
    int i = get_global_id(0);
    dst[i] = src[i] * k;
}
```

`main.c` — minimal OpenCL host code (Lesson 02 explains every call):

```c
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N (1 << 20)

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(*len + 1);
    if (fread(buf, 1, *len, f) != *len) { perror("read"); exit(1); }
    buf[*len] = 0;
    fclose(f);
    return buf;
}

#define CHECK(err, what) \
    do { if ((err) != CL_SUCCESS) { \
        fprintf(stderr, "%s failed: %d\n", what, (int)(err)); exit(1); } } while (0)

int main(void) {
    cl_int err;

    cl_platform_id plat;
    cl_uint nplat;
    err = clGetPlatformIDs(1, &plat, &nplat);
    CHECK(err, "clGetPlatformIDs");

    cl_device_id dev;
    err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    CHECK(err, "clGetDeviceIDs");

    char name[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
    cl_uint cus;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cus, &cus, NULL);
    printf("device: %s (%u compute units)\n", name, cus);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK(err, "clCreateContext");

    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err);
    CHECK(err, "clCreateCommandQueue");

    size_t srclen;
    char *src = read_file("scale.cl", &srclen);
    cl_program prog = clCreateProgramWithSource(ctx, 1,
                          (const char **)&src, &srclen, &err);
    CHECK(err, "clCreateProgramWithSource");

    err = clBuildProgram(prog, 1, &dev, "", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t loglen;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &loglen);
        char *log = malloc(loglen + 1);
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, loglen, log, NULL);
        log[loglen] = 0;
        fprintf(stderr, "build log:\n%s\n", log);
        exit(1);
    }

    cl_kernel kern = clCreateKernel(prog, "scale", &err);
    CHECK(err, "clCreateKernel");

    float *h_src = malloc(N * sizeof(float));
    float *h_dst = malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_src[i] = (float)i;

    cl_mem d_src = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  N * sizeof(float), h_src, &err);
    CHECK(err, "clCreateBuffer src");
    cl_mem d_dst = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY,
                                  N * sizeof(float), NULL, &err);
    CHECK(err, "clCreateBuffer dst");

    float k = 3.0f;
    clSetKernelArg(kern, 0, sizeof(cl_mem), &d_dst);
    clSetKernelArg(kern, 1, sizeof(cl_mem), &d_src);
    clSetKernelArg(kern, 2, sizeof(float),  &k);

    size_t global = N;
    err = clEnqueueNDRangeKernel(q, kern, 1, NULL, &global, NULL, 0, NULL, NULL);
    CHECK(err, "clEnqueueNDRangeKernel");

    err = clEnqueueReadBuffer(q, d_dst, CL_TRUE, 0,
                              N * sizeof(float), h_dst, 0, NULL, NULL);
    CHECK(err, "clEnqueueReadBuffer");

    /* verify against a CPU reference — always */
    int bad = 0;
    for (int i = 0; i < N; i++) {
        float want = h_src[i] * k;
        if (fabsf(h_dst[i] - want) > 1e-5f * fabsf(want)) {
            if (bad++ < 5)
                printf("MISMATCH at %d: got %g want %g\n", i, h_dst[i], want);
        }
    }
    printf(bad ? "%d mismatches\n" : "verified OK\n", bad);

    clReleaseMemObject(d_src); clReleaseMemObject(d_dst);
    clReleaseKernel(kern); clReleaseProgram(prog);
    clReleaseCommandQueue(q); clReleaseContext(ctx);
    free(h_src); free(h_dst); free(src);
    return bad != 0;
}
```

```sh
gcc -std=c11 -Wall -Wextra -O2 main.c -o scale -lOpenCL -lm
./scale
```

## 5. Watching it run

In another terminal:

```sh
sudo intel_gpu_top
```

Run a version with a large enough workload to be visible (increase `N` and
loop the kernel launch) and watch the Render/3D engine busy percentage
climb. That's your first direct observation of the GPU doing work.

## 6. Subgroups: where the SIMD analogy becomes literal

OpenCL exposes the subgroup — the set of work-items executing in lockstep,
which is exactly a SIMD register's worth of lanes:

```c
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

__kernel void subgroup_demo(__global int *out) {
    int gid = get_global_id(0);
    out[gid * 4 + 0] = get_sub_group_size();
    out[gid * 4 + 1] = get_sub_group_local_id();      /* lane index */
    out[gid * 4 + 2] = get_sub_group_id();
    out[gid * 4 + 3] = sub_group_reduce_add(gid);      /* horizontal sum! */
}
```

`sub_group_reduce_add` is Course 2's horizontal reduction from Lesson 07,
done for you in hardware. `sub_group_shuffle` is `vpermd`.
`sub_group_any`/`all` are `vmovmskps` plus a test.

The subgroup size is **not fixed** — the compiler picks 8, 16, or 32
depending on the kernel's register usage and your hints. Discovering what
it picked, and why, is exercise 1.5.

## Exercises

**1.1 — Device inventory.** Print every `CL_DEVICE_*` property you can:
compute units, max work-group size, local memory size, global memory,
supported subgroup sizes, preferred vector widths. Save the output — you'll
refer back to it constantly. Compare against `clinfo`.

**1.2 — The AVX comparison.** Write the same scaling operation three ways:
scalar C, AVX-512 intrinsics (or your Course 2 assembly), and this OpenCL
kernel. Time all three on N = 2²⁴. Report the results.

**Predict the ordering before you measure.** Then explain what you got —
this is a pure streaming operation, so read the honesty note in the course
README before being surprised.

**1.3 — Divergence cost.** Write a kernel with `if (get_global_id(0) % 2)`
doing expensive work in one branch. Compare against one where the condition
is `if (get_global_id(0) / 32)` — same amount of work, but uniform within
each subgroup. Measure both. Explain the difference in terms of lane
masking.

**1.4 — Contract: `vec_add`.**

> `void vec_add(float *dst, const float *a, const float *b, size_t n)`
> Host function that runs on the GPU and verifies against a CPU reference.

Handle `n` not being a multiple of the work-group size — the same tail
problem as Course 2 Lesson 06, with a different solution available
(`get_global_id` bounds checking).

**1.5 — Subgroup discovery.** Run the subgroup demo. What size did the
compiler choose? Then add
`__attribute__((intel_reqd_sub_group_size(8)))` and then 16 and 32 to the
kernel and confirm each takes effect. Note which sizes your device accepts.

**1.6 — Horizontal reduction, twice.** Sum an array of 64 floats using
`sub_group_reduce_add`, then again using your Course 2 shuffle-and-add tree
written out manually with `sub_group_shuffle`. Verify they agree. Count the
operations in each.

**1.7 — Write the translation table.** Take your Course 2 Lesson 05
branchless select (compare, and, andn, or) and write the OpenCL kernel that
compiles to the same thing. Keep both. In Lesson 05 you'll disassemble the
kernel and check whether it really did what you think.
