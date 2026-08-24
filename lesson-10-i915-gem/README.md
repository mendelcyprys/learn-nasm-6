# Lesson 10 — Direct Submission: `i915` GEM

**Goal:** run code on the GPU with no OpenCL, no Level Zero, and no
userspace runtime. Just ioctls on `/dev/dri/renderD128`.

This is the deepest layer available to you, and it has no CUDA equivalent.

## 1. What the runtime was doing

Every `clEnqueueNDRangeKernel` you've written became, eventually:

1. **Allocate buffer objects** for the kernel code, the arguments, and the
   data.
2. **Build a batch buffer** — a stream of GPU commands.
3. **Submit it** with an ioctl.
4. **Wait** on a fence.

That's all. The runtime is a large amount of code for building step 2
correctly, plus a compiler.

## 2. The device nodes

```sh
ls -l /dev/dri/
# card0        — the primary node: modesetting, needs privilege
# renderD128   — the render node: compute and rendering only
```

**Use the render node.** It's designed for exactly this: no display
control, no privileged operations, and access is granted by group
membership rather than being root.

```sh
groups | grep render || sudo usermod -aG render $USER
```

If you did the DRM/KMS work, `card0` is the node you used for modesetting.
`renderD128` is its compute-only sibling, and the split exists so that
containers and unprivileged processes can use the GPU without being able to
change what's on the screen.

## 3. Buffer objects

GEM (Graphics Execution Manager) is the memory abstraction:

```c
#include <xf86drm.h>
#include <drm/i915_drm.h>

static uint32_t gem_create(int fd, uint64_t size) {
    struct drm_i915_gem_create create = { .size = size };
    if (drmIoctl(fd, DRM_IOCTL_I915_GEM_CREATE, &create) != 0) {
        perror("GEM_CREATE");
        return 0;
    }
    return create.handle;
}

static void *gem_mmap(int fd, uint32_t handle, uint64_t size) {
    struct drm_i915_gem_mmap_offset arg = {
        .handle = handle,
        .flags  = I915_MMAP_OFFSET_WB,      /* write-back cached */
    };
    if (drmIoctl(fd, DRM_IOCTL_I915_GEM_MMAP_OFFSET, &arg) != 0) {
        perror("MMAP_OFFSET");
        return NULL;
    }
    return mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, arg.offset);
}
```

A **handle** is a per-file-descriptor reference to a buffer object. Mapping
gives you a pointer the CPU can use; the GPU accesses the same pages
through its own address translation.

On integrated graphics these really are the same physical pages — which is
why `CL_MEM_ALLOC_HOST_PTR` was zero-copy back in Lesson 02. Here you see
the mechanism.

**API churn warning:** `i915`'s mmap interface changed — older kernels used
`DRM_IOCTL_I915_GEM_MMAP_GTT`, newer ones use `GEM_MMAP_OFFSET` with flag
variants (`WB`, `WC`, `UC`). Check your kernel headers in
`/usr/include/drm/i915_drm.h` rather than trusting this. Same for the
domain and caching ioctls.

## 4. The batch buffer

A batch buffer holds GPU commands. For compute, the important one is
`MEDIA_STATE_FLUSH` / `GPGPU_WALKER` (or `COMPUTE_WALKER` on newer
hardware) — the command that dispatches a compute kernel across a thread
grid.

The general structure of a compute submission:

```
PIPELINE_SELECT (GPGPU)
STATE_BASE_ADDRESS          — where the kernel code and state live
MEDIA_VFE_STATE             — thread configuration, scratch space
MEDIA_INTERFACE_DESCRIPTOR_LOAD  — points at the kernel
GPGPU_WALKER                — the dispatch: grid dimensions, SIMD width
MEDIA_STATE_FLUSH
MI_BATCH_BUFFER_END
```

Each command is a header dword with an opcode and length, followed by
parameters. The formats are in the PRM's command reference volume.

**This is where you should read IGT rather than this lesson.**
`intel-gpu-tools` contains working, maintained examples of exactly this —
`lib/intel_batchbuffer.c`, `lib/gpgpu_fill.c`, and the tests under
`tests/i915/`. It's the best available documentation because it's code that
runs.

```sh
git clone https://gitlab.freedesktop.org/drm/igt-gpu-tools
# read lib/gpgpu_fill.c — a minimal compute dispatch
```

I'm not reproducing command encodings here. They're long, generation
-specific, and I would get details wrong.

## 5. Submission

```c
static int gem_execbuf(int fd, uint32_t batch_handle,
                       struct drm_i915_gem_exec_object2 *objects, int n_objects,
                       uint32_t batch_len)
{
    struct drm_i915_gem_execbuffer2 execbuf = {
        .buffers_ptr    = (uintptr_t)objects,
        .buffer_count   = n_objects,
        .batch_len      = batch_len,
        .flags          = I915_EXEC_RENDER,
    };
    return drmIoctl(fd, DRM_IOCTL_I915_GEM_EXECBUFFER2, &execbuf);
}
```

The object list tells the kernel every buffer this batch touches, so it can
make them resident and handle synchronization.

**Relocations** used to be how the kernel patched GPU addresses into your
batch buffer, since you didn't know where objects would be mapped. Modern
`i915` prefers **softpin** — you specify the GPU virtual address yourself
with `EXEC_OBJECT_PINNED`, and the kernel honours it. Simpler, faster, and
the relocation path is deprecated or absent on newer kernels.

Waiting:

```c
struct drm_i915_gem_wait wait = { .bo_handle = batch_handle, .timeout_ns = -1 };
drmIoctl(fd, DRM_IOCTL_I915_GEM_WAIT, &wait);
```

Or use `sync_file` fences via `I915_EXEC_FENCE_OUT` for something
composable with `poll()`.

## 6. Contexts

```c
struct drm_i915_gem_context_create ctx = {};
drmIoctl(fd, DRM_IOCTL_I915_GEM_CONTEXT_CREATE, &ctx);
```

A context holds GPU state — the address space, and per-context hardware
state. Multiple contexts let independent work coexist without interfering.

`i915` also exposes engine selection and scheduling priority through
context parameters, which is how a compositor gets its work prioritized
over a background compute job.

## 7. What to build

An honest scope for this lesson:

**Minimum viable:** open the render node, create a buffer, map it, write a
pattern, submit a batch containing only `MI_BATCH_BUFFER_END`, wait for it,
and confirm it completed. That proves your ioctl plumbing works without
needing any command encoding.

**Next:** a batch that uses `MI_STORE_DWORD_IMM` to write a known value
into a buffer. Confirm the CPU can read it back. Now the GPU has done
something you asked for.

**Then:** a full compute dispatch — kernel code from Lesson 09 in a buffer,
the state commands set up, `GPGPU_WALKER` issued. This is a substantial
piece of work and IGT's `gpgpu_fill` is your reference.

Take them in that order. Each step is verifiable on its own, which matters
because debugging a wrong batch buffer is unpleasant — the failure mode is
usually silence or a hang.

## 8. Debugging

```sh
sudo dmesg -w | grep -i i915
sudo intel_gpu_top
```

`i915` has error state capture — after a hang:

```sh
sudo cat /sys/class/drm/card0/error
```

That dumps the GPU state at the hang: registers, the batch buffer contents,
and which command was executing. It's verbose and genuinely useful.

IGT also ships `intel_error_decode`, which turns that dump into readable
command names.

## 9. Why bother

Three reasons, beyond the understanding.

**You control everything.** No runtime deciding your work-group size,
inserting synchronization, or allocating buffers its way.

**Latency.** The OpenCL enqueue path has overhead (you measured it in
Lesson 02 exercise 2.5). Direct submission can be much lower, which matters
for small, frequent dispatches.

**It demystifies the stack.** After this, "the GPU driver" stops being a
black box. The same is true of the DRM/KMS side if you've done that — this
is its compute counterpart.

## Exercises

**10.1 — Open and query.** Open `/dev/dri/renderD128`, query the device ID
with `DRM_IOCTL_I915_GETPARAM` (`I915_PARAM_CHIPSET_ID`), and confirm it
matches your `lspci` output. Also query `I915_PARAM_HAS_EXEC_SOFTPIN` and
whatever else your headers expose.

**10.2 — Contract: buffer round trip.**

> Create a GEM buffer, map it, write a pattern from the CPU, unmap, remap,
> and verify the pattern survived.

No GPU work involved — this is pure memory management, and it isolates that
half of the problem.

**10.3 — Empty batch.** Submit a batch containing only
`MI_BATCH_BUFFER_END`. Wait for completion. Confirm success. This is the
milestone that proves your submission plumbing works.

**10.4 — Contract: `MI_STORE_DWORD_IMM`.** Submit a batch that writes a
known dword into a buffer. Read it back from the CPU. You've now made the
GPU execute a command you encoded by hand.

**10.5 — Read IGT.** Work through `lib/gpgpu_fill.c` in
`igt-gpu-tools`. Write a commentary explaining each command in the batch
and what it configures. This is the highest-value reading in the lesson.

**10.6 — Contract: a compute dispatch.** Get a kernel from Lesson 09
running via direct submission. Verify the output matches the OpenCL
version. This is the lesson's hard exercise and may take a while.

**10.7 — Latency comparison.** Measure the round-trip time for a trivial
dispatch via OpenCL and via direct submission. Report both. Compare against
the enqueue overhead you measured in Lesson 02 exercise 2.5.

**10.8 — Softpin.** Use `EXEC_OBJECT_PINNED` to place buffers at addresses
you choose. Confirm the GPU sees them there. Note what this simplifies
compared to relocations.

**10.9 — Induce and read an error state.** Submit a deliberately malformed
batch (a bad command opcode). Observe the failure. Retrieve and decode the
error state. Have `dmesg` open, and know how you'll recover.

**10.10 — Fences.** Use `I915_EXEC_FENCE_OUT` to get a `sync_file` fd for a
submission, and `poll()` on it instead of the blocking wait. Then chain two
submissions with `FENCE_IN`/`FENCE_OUT` so the second waits on the first.
That's the mechanism every GPU pipeline is built from.
