# Lesson 04 — The Execution Hardware

**Goal:** what's physically there, how work maps onto it, and why latency
hiding replaces everything your CPU does with out-of-order execution.

**Verify the specifics against your device.** EU counts, thread counts, and
subslice organization vary by SKU, and the numbers below are the shape
rather than the authority. Exercise 4.1 has you measure them.

## 1. The hierarchy

```
GPU
 └── Slice
      └── Subslice  ×N
           ├── EU (Execution Unit)  ×~16
           │    └── ~7 hardware threads
           │         └── each thread executes SIMD8/16/32
           ├── Shared Local Memory (the __local scratchpad)
           ├── L1 / texture cache
           └── Sampler, dataport (memory access units)
```

A Tiger Lake GT2 Iris Xe has 80 or 96 EUs depending on SKU. `clinfo`
reports these as "compute units" — but note **OpenCL's "compute unit" maps
to a subslice on Intel, not an EU**, so the number you see is smaller than
the EU count. Check what your device reports and reconcile it.

## 2. Threads and lanes — two different kinds of parallelism

This is the distinction that confuses people coming from CPUs.

**Lanes (SIMD width).** One instruction operates on 8, 16, or 32 elements.
This is exactly your YMM/ZMM register from Course 2.

**Threads.** Each EU holds ~7 hardware thread contexts. They aren't
software threads — the register file is physically partitioned so all seven
are resident simultaneously, and switching between them costs **zero
cycles**. The EU picks a ready thread each cycle.

So total work-items in flight ≈ EUs × threads × SIMD width. For 96 EUs × 7
threads × 16 lanes, that's around 10,000.

## 3. Latency hiding, not latency avoidance

Your CPU handles a cache miss with out-of-order execution: keep issuing
independent instructions past the stall, speculate through branches, use a
several-hundred-entry reorder buffer.

**The GPU does none of that.** Execution is in-order. There's no
speculation, no register renaming, no branch predictor worth the name. A
memory access takes hundreds of cycles and the thread simply waits.

The GPU's answer is to have six other threads ready to run. When one
stalls, another issues. With enough threads resident, the EU never idles.

The consequence: **occupancy — how many threads are resident — is the
primary performance lever**, and it's determined by resource usage.

| Resource | Effect on occupancy |
|---|---|
| Registers per work-item | More registers → fewer threads fit → less latency hiding |
| Local memory per work-group | More SLM → fewer groups per subslice |
| Work-group size | Too large → granularity problems fitting groups |

This is a genuinely different optimization target from CPU work. On a CPU
you minimize instruction count and dependency chains. Here you often
*accept* more instructions to reduce register pressure, because occupancy
matters more.

## 4. SIMD width selection

The compiler chooses SIMD8, SIMD16, or SIMD32 per kernel:

| Width | Registers per work-item | Trade-off |
|---|---|---|
| SIMD8 | Most | Best for register-hungry kernels; least efficient dispatch |
| SIMD16 | Medium | Usually the sweet spot |
| SIMD32 | Fewest | Best throughput; only for simple kernels |

The register file per thread is fixed, so wider SIMD means each work-item
gets fewer registers. A kernel with many live variables will be compiled
SIMD8 or will spill.

Force it and observe:

```c
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void my_kernel(...) { ... }
```

You'll see which width the compiler picked in Lesson 05's output. Whether
you can *beat* its choice is exercise 4.4.

## 5. Divergence, precisely

Course 2's masking, in hardware. When a subgroup hits a branch where lanes
disagree:

1. The hardware sets an **execution mask** with the lanes taking the
   `then` path.
2. It executes the `then` block; masked-off lanes discard their results.
3. It inverts the mask and executes the `else` block.
4. It restores the mask.

Both sides execute. Cost = then + else, regardless of the split.

**But if all lanes agree, the hardware branches around the untaken side
entirely.** So:

```c
if (get_global_id(0) & 1)        /* diverges within every subgroup — expensive */
if (get_group_id(0) & 1)          /* uniform per group — free */
```

Making conditions uniform *within a subgroup* is the optimization, and it
often means reorganizing data so that similar work lands in the same
subgroup. Sorting by branch condition before processing is a real
technique.

The GPU has one thing AVX doesn't: **nested divergence needs a stack** of
masks, and hardware provides it. In Course 2 you'd have managed nesting
manually with more mask registers.

## 6. Subgroup operations

The GPU's equivalents of your shuffle and movmsk toolkit:

```c
sub_group_broadcast(x, lane)          /* like vpbroadcastd from a lane */
sub_group_shuffle(x, lane)            /* like vpermd */
sub_group_shuffle_up(x, delta)
sub_group_shuffle_down(x, delta)
sub_group_reduce_add(x)               /* horizontal sum, in hardware */
sub_group_reduce_min/max(x)
sub_group_scan_inclusive_add(x)       /* prefix sum — no AVX equivalent! */
sub_group_scan_exclusive_add(x)
sub_group_all(pred)                   /* like vmovmskps + cmp 0xFF */
sub_group_any(pred)                   /* like vmovmskps + test */
sub_group_ballot(pred)                /* literally vmovmskps */
```

These need no barriers — lockstep guarantees it — so they're much cheaper
than going through local memory. The prefix scan is the one with no cheap
AVX equivalent, and it enables stream compaction, sorting, and sparse
operations.

## 7. Measuring occupancy

```sh
sudo intel_gpu_top
```

Watch the Render/3D engine busy percentage. High busy with low throughput
means you're stalled on memory; low busy means you're not filling the
machine.

Deriving occupancy indirectly is more useful. Time a kernel while varying
one resource at a time — register pressure (add live variables), local
memory, work-group size — and watch where throughput falls off a cliff.
That cliff is where a resource limit reduced resident threads.

Intel's metrics library (`libmd`) exposes hardware counters, and the
`metrics_discovery` API gives EU active/stall/idle percentages. That's more
setup than this course needs, but it's the real tool if you go deeper.

## Exercises

**4.1 — Inventory your device.** Report: compute units (and whether those
are EUs or subslices), max work-group size, local memory size, supported
subgroup sizes, and max work-item dimensions. Reconcile the compute-unit
count with the EU count for your SKU. Write down what you concluded and how
you checked.

**4.2 — Latency hiding in action.** Write a kernel with a long dependent
chain of arithmetic (each operation needing the previous result). Run it
with a small grid — fewer work-items than EUs × threads — and then a large
grid. Measure throughput per work-item in both cases. The large grid should
be far more efficient per unit of hardware; explain why in terms of thread
residency.

**4.3 — Register pressure cliff.** Write a kernel with a tunable number of
live variables (a `#define` controlling an unrolled chain). Sweep it.
Measure throughput. Find the point where the compiler drops SIMD width or
starts spilling — Lesson 05 will let you confirm exactly what happened.

**4.4 — Beat the compiler's SIMD choice.** For a kernel where the compiler
picks SIMD8, force SIMD16 and SIMD32. Measure all three. Does the
compiler's choice win? If not, what did it optimize for that you're not
measuring?

**4.5 — Divergence cost curve.** Write a kernel where the fraction of
diverging lanes is a parameter: 0%, 12.5%, 25%, 50%, 100% of lanes taking
the expensive path. Measure. Plot cost against divergence fraction. Explain
the shape — is it linear, or a step function?

**4.6 — Uniform branches are free.** Take the 50%-divergent case and
restructure so the condition is uniform per subgroup (same total work,
different assignment of work to lanes). Measure the difference. This is the
single most valuable GPU optimization technique and it's worth feeling the
size of it.

**4.7 — Contract: subgroup prefix sum.**

> `void prefix_sum(float *dst, const float *src, size_t n)`
> Inclusive scan, using `sub_group_scan_inclusive_add` within subgroups
> and local memory to combine across a work-group.

Verify against a sequential CPU scan. Then write the same thing using only
`sub_group_shuffle_up` and manual accumulation, and confirm they agree.

**4.8 — Ballot and compaction.** Use `sub_group_ballot` plus `popcount` to
implement stream compaction: given an array and a predicate, produce a
dense array of the elements satisfying it. This is the operation that made
you write "SIMD can't do this well" in Course 2 exercise 9.8 — show what
changes when the hardware gives you a scan.

**4.9 — In-order execution.** Construct two kernels doing the same
arithmetic: one as a single dependent chain, one as four independent
chains. On a CPU (Course 2 Lesson 07) the independent version wins big
through out-of-order execution. Measure both on the GPU. Explain the result
in terms of what the GPU does instead.
