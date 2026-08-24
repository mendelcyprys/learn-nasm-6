# Lesson 03 — The Memory Hierarchy

**Goal:** the four address spaces, why coalescing matters, and the one
thing a GPU has that a CPU doesn't — a scratchpad you control.

## 1. The address spaces

| Qualifier | Scope | Backed by | Notes |
|---|---|---|---|
| `__global` | All work-items | DRAM (shared with the CPU!) | Large, slow, cached |
| `__local` | One work-group | On-chip SLM | Small, fast, **software-managed** |
| `__private` | One work-item | GRF registers, spilling to scratch | Fastest; limited |
| `__constant` | All work-items, read-only | DRAM + constant cache | Good for broadcast data |

`__private` is the default for kernel locals. If a work-item uses too many,
they spill to scratch memory in DRAM — the same spilling problem as Course
4 Lesson 11, with a much steeper penalty. Watch for it in Lesson 05's
compiler output.

**`__local` is the interesting one.** It's a scratchpad: physically on-chip
alongside the EUs, with latency close to registers, and *you* decide what
lives in it. A CPU cache guesses; local memory does what you say. That's a
programming model with no CPU equivalent, and most GPU optimization is
about using it well.

Query the size:

```c
cl_ulong lmem;
clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lmem, &lmem, NULL);
```

Typically 64 KB per work-group on Xe. Using all of it means only one
work-group fits per subslice, which kills latency hiding — so there's a
tension between "use local memory" and "keep occupancy high."

## 2. Coalescing

The rule that dominates global memory performance:

**When the work-items of a subgroup access consecutive addresses, the
hardware merges them into one wide memory transaction. When they don't, it
issues many.**

Good — lane `i` reads element `i`:

```c
int i = get_global_id(0);
float x = src[i];                  /* consecutive across the subgroup */
```

Bad — strided:

```c
float x = src[i * 16];             /* 16 separate cache lines */
```

Also bad — array-of-structs:

```c
struct Point { float x, y, z; };
float x = points[i].x;             /* stride 12 bytes */
```

That last one is **Course 2's AoS vs SoA problem** (Lesson 11), and it has
the same fix: store `xs[]`, `ys[]`, `zs[]` separately. The reasoning is
identical — you want a vector load to grab one component across many
elements, not many components of one element.

The cache line is 64 bytes. A 16-lane subgroup reading consecutive floats
touches exactly one line. Reading with stride 16 touches sixteen.

## 3. Local memory: the tiled transpose

The canonical demonstration. Naive transpose:

```c
__kernel void transpose_naive(__global float *dst, __global const float *src,
                              int w, int h) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= w || y >= h) return;
    dst[x * h + y] = src[y * w + x];       /* read coalesced, write strided */
}
```

Reads are coalesced; writes are not. Half your memory traffic is
inefficient.

Tiled version, staging through local memory:

```c
#define TILE 16

__kernel void transpose_tiled(__global float *dst, __global const float *src,
                              int w, int h) {
    __local float tile[TILE][TILE + 1];        /* note the +1 */

    int gx = get_group_id(0) * TILE + get_local_id(0);
    int gy = get_group_id(1) * TILE + get_local_id(1);

    if (gx < w && gy < h)
        tile[get_local_id(1)][get_local_id(0)] = src[gy * w + gx];  /* coalesced */

    barrier(CLK_LOCAL_MEM_FENCE);

    int tx = get_group_id(1) * TILE + get_local_id(0);
    int ty = get_group_id(0) * TILE + get_local_id(1);

    if (tx < h && ty < w)
        dst[ty * h + tx] = tile[get_local_id(0)][get_local_id(1)];  /* coalesced */
}
```

Both the read and the write are now coalesced; the transposition happens
inside local memory, where strided access is cheap.

**The `TILE + 1` is not a typo.** Local memory is divided into banks, and
concurrent accesses to different addresses in the *same bank* serialize.
With a `[16][16]` array and 16 banks, column access `tile[i][k]` for
varying `i` hits the same bank every time — a 16-way conflict. Padding the
row to 17 shifts each row by one bank and eliminates it.

Measuring that one-element change is exercise 3.4, and it's usually worth
tens of percent.

## 4. Barriers

```c
barrier(CLK_LOCAL_MEM_FENCE);      /* all work-items in the group reach here */
barrier(CLK_GLOBAL_MEM_FENCE);
```

**Every work-item in the work-group must reach the same barrier.** A
barrier inside divergent control flow where some work-items don't arrive is
undefined behaviour — in practice, a hang or garbage.

```c
if (get_local_id(0) < 8)
    barrier(CLK_LOCAL_MEM_FENCE);   /* WRONG — not all work-items arrive */
```

There is **no barrier across work-groups**. Groups may run at different
times, in any order, and there may be more groups than fit at once — so
waiting for another group can deadlock. Cross-group synchronization means
ending the kernel and launching another.

Within a subgroup, work-items are already in lockstep, so
`sub_group_barrier` is cheaper than a full `barrier` — and on some
hardware free.

## 5. Atomics

```c
atomic_add(&counter, 1);                    /* global or local */
atomic_cmpxchg(&p, expected, desired);
atomic_max(&p, value);
```

Local atomics are much faster than global ones. The standard pattern for a
histogram or a reduction: accumulate into local memory with local atomics,
then have one work-item per group do a single global atomic at the end.

That's the same idea as Course 2's multiple accumulators (Lesson 07) —
reduce contention by keeping partial results private, then combine once.

Note this is where Course 2's Lesson 09 exercise 9.8 comes back: the
histogram that *doesn't* vectorize well on a CPU because multiple lanes
want the same counter. GPUs have the same problem, but they give you
atomics to handle it, which SSE doesn't.

## 6. Reduction

The GPU version of Course 2 Lesson 07:

```c
__kernel void reduce(__global const float *in, __global float *out, int n) {
    __local float scratch[256];
    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);

    /* grid-stride load: each work-item accumulates several elements */
    float sum = 0.0f;
    for (int i = gid; i < n; i += get_global_size(0))
        sum += in[i];
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    /* tree reduction in local memory */
    for (int s = lsz / 2; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) out[get_group_id(0)] = scratch[0];
}
```

Recognize the tree — it's the same halving structure as your AVX
horizontal sum, as the SWAR popcount from Course 3, and as carry-lookahead.
Same pattern, fourth appearance.

Two refinements worth knowing:

- Once `s` drops below the subgroup size, the barriers are unnecessary
  (lockstep execution), and you can switch to `sub_group_reduce_add`.
- The final combination across work-groups needs a second kernel launch,
  or a single global atomic per group.

## 7. Measure

```sh
sudo intel_gpu_top          # watch occupancy while kernels run
```

Bandwidth check — how close to peak are you?

```c
double gb = (bytes_read + bytes_written) / 1e9;
printf("%.1f GB/s\n", gb / (kernel_time_ns / 1e9));
```

**Your ceiling is DRAM bandwidth shared with the CPU**, typically in the
tens of GB/s for LPDDR4x on Tiger Lake. If a kernel hits ~80% of that, it's
memory-bound and no amount of arithmetic optimization will help. Knowing
which side of that line you're on is most of GPU performance work, and it's
Lesson 12's subject.

## Exercises

**3.1 — Coalescing sweep.** Write a kernel reading `src[i * stride]` for
stride 1, 2, 4, 8, 16, 32, 64. Measure effective bandwidth for each. Plot
it. Where does it fall off, and does the cliff match the 64-byte cache
line?

**3.2 — AoS vs SoA.** Store 2²² 3D points both ways. Write a kernel
computing each vector's length. Measure both. Report the ratio, and compare
against the equivalent CPU measurement from Course 2 exercise 11.7.

**3.3 — Contract: tiled transpose.** Implement it. Verify against the
naive version from Lesson 02 exercise 2.6. Measure both. Report the
speedup.

**3.4 — The padding.** Remove the `+ 1` from the tile declaration and
measure again. Report the difference. Then work out how many banks your
device has by finding the padding at which the conflict disappears.

**3.5 — Occupancy vs local memory.** Write a kernel that declares
increasing amounts of local memory (1 KB up to the maximum). Measure
throughput at each. Find where occupancy starts to hurt, and relate it to
the local memory size per subslice.

**3.6 — Contract: reduction.**

> `float gpu_sum(cl_env *e, cl_mem data, size_t n)`
> Two-stage: per-group reduction, then a final pass.

Verify against a CPU sum, and note the floating-point discrepancy — the
tree order differs, so the answers differ. Same phenomenon as Course 2
exercise 7.5.

**3.7 — Subgroup reduction.** Replace the last few tree steps (below
subgroup size) with `sub_group_reduce_add` and drop the barriers there.
Measure. Confirm correctness carefully — this is where an incorrect
assumption about lockstep bites.

**3.8 — Contract: histogram.** Count byte values in a large array using
local atomics plus one global atomic per group. Compare against a version
using global atomics throughout. Report the ratio, then compare against
your Course 2 CPU histogram and note that the GPU has a tool the CPU
lacked.

**3.9 — Find the bandwidth ceiling.** Write the simplest possible
streaming kernel (`dst[i] = src[i]`) over a very large buffer. Compute
achieved GB/s. Then run the same thing on the CPU with AVX-512. Report
both numbers. That pair is the honest baseline for everything in Lesson 12.
