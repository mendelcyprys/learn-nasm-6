# Lesson 12 — Performance, and Where the GPU Loses

**Goal:** an honest account of when this GPU beats your AVX-512 CPU and
when it doesn't. On integrated graphics the answer is more interesting than
"the GPU is faster."

## 1. The roofline

Every kernel is limited by one of two things:

- **Memory bandwidth** — how fast you can move data.
- **Compute throughput** — how fast you can do arithmetic.

**Arithmetic intensity** decides which: FLOPs per byte of memory traffic.

```
     performance
        ▲
peak ───┤          ┌──────────────  compute-bound
        │        ╱
        │      ╱   ← memory-bound (slope = bandwidth)
        │    ╱
        └──╱─────────────────────────►  arithmetic intensity (FLOP/byte)
              ridge point
```

Below the ridge point you're bandwidth-limited and arithmetic optimizations
do nothing. Above it, the reverse. **Knowing which side you're on is most
of performance work**, and it's a five-minute measurement.

## 2. The thing that makes your hardware different

On a discrete GPU, the GPU has its own memory with its own bandwidth,
typically several times the CPU's, and the PCIe transfer is the cost you
manage.

**On integrated graphics, the CPU and GPU share the same DRAM and the same
bandwidth.** There's no transfer cost — and no bandwidth advantage either.

Consequences:

- **Zero-copy is real and cheap** (Lessons 02, 11). A genuine advantage.
- **Streaming kernels have no bandwidth advantage over the CPU.** For
  `dst[i] = src[i] * 2`, both processors draw from the same well, and the
  CPU is closer to it.
- **Running both at once contends.** GPU work can slow CPU work and vice
  versa, in a way that doesn't happen with a discrete card.
- **The GPU wins on arithmetic density**, where its throughput exceeds even
  AVX-512's, and on freeing the CPU for other work.

So the honest summary: **your GPU is a throughput coprocessor for
arithmetic-heavy work, not a memory-bandwidth accelerator.**

## 3. Measuring your machine's numbers

You need three constants before any analysis means anything.

**DRAM bandwidth.** Lesson 03 exercise 3.9 measured it from the GPU side.
Measure it from the CPU too:

```sh
# a simple streaming benchmark, or:
sudo apt install stream-benchmark   # or build STREAM from source
```

Report both. On a Tiger Lake laptop with LPDDR4x, expect tens of GB/s
total, shared.

**GPU peak FLOPs.** EUs × lanes-per-EU × 2 (FMA counts as two) × clock.
Measure it rather than computing it: a kernel doing many `mad` operations
on values held in registers, with almost no memory traffic.

**CPU peak FLOPs.** Cores × AVX-512 lanes × 2 × FMA units × clock. Your
Course 2 dot-product kernel, in a loop that fits in L1.

Now you can place any kernel on the roofline.

## 4. The comparison table

The deliverable for this lesson. For each workload, measure CPU (scalar),
CPU (AVX-512), and GPU:

| Workload | Arithmetic intensity | CPU scalar | CPU AVX-512 | GPU | Winner |
|---|---|---|---|---|---|
| `dst[i] = src[i] * 2` | 0.25 FLOP/byte | | | | |
| Dot product | 0.25 | | | | |
| SAXPY | 0.17 | | | | |
| 3×3 convolution | ~2 | | | | |
| Dense matmul (tiled) | high | | | | |
| Mandelbrot (no memory) | very high | | | | |
| Histogram | low + atomics | | | | |
| Prefix sum | low | | | | |

**Predict each row before measuring.** The predictions you get wrong are
where you learn something.

Expected shape: the CPU should win the first three outright, the GPU should
win the last-but-two decisively, and the middle should be close and
sensitive to implementation quality.

## 5. Tools

```sh
sudo intel_gpu_top
```

Shows per-engine busy percentages and, on many systems, frequency and power.
The Render/3D row is your compute engine.

```sh
sudo intel_gpu_frequency -g          # read current/min/max frequency
```

Frequency matters more than you'd expect on a laptop part: a
thermally-limited GPU may run well below its rated clock, and your
measurements will drift as the machine heats up. **Check frequency during
long benchmark runs** — a result that degrades over ten minutes is thermal,
not algorithmic.

For deeper metrics, Intel's `metrics_discovery` library exposes EU
active/stall/idle percentages, cache hit rates, and memory traffic. More
setup than this course requires, but it's the tool that turns "it's slow"
into "the EUs are stalled 70% of the time on memory."

## 6. The optimization checklist

Ordered by typical impact:

1. **Coalesce memory access.** (Lesson 03) Nothing else matters if you're
   reading strided.
2. **Choose the right data layout.** SoA over AoS. Same conclusion as
   Course 2 Lesson 11.
3. **Use local memory for reuse.** Only helps if data is actually reused —
   for a single pass over an array it's pure overhead.
4. **Make branches uniform within subgroups.** (Lesson 04)
5. **Tune work-group size.** Measure; don't guess.
6. **Watch occupancy.** Registers and local memory both limit it.
7. **Eliminate spilling.** (Lessons 05, 08) Check the assembly.
8. **Use block reads where provable.** (Lesson 08)
9. **Reduce host overhead.** Command list reuse, zero-copy buffers.
10. **Only then** consider hand-written assembly. (Lesson 09)

Note how far down assembly comes. That ordering is the same conclusion as
Course 2 Lesson 12 and Course 4 Lesson 12: the structural decisions
dominate, and instruction-level work is the last few percent.

## 7. When to use the GPU at all

Reasons that survive scrutiny on this hardware:

- **The work is arithmetically dense.** Above the ridge point.
- **You want the CPU free.** Offloading matters even at parity.
- **The problem is embarrassingly parallel and large enough** to amortize
  launch overhead.
- **You need the CPU's AVX-512 units for something else** — running both
  concurrently can beat either alone, if bandwidth allows.

Reasons that don't:

- "GPUs are faster." Not for streaming, not on integrated graphics.
- The problem is small. Launch overhead (Lesson 02 exercise 2.5) exceeds
  the work.
- The problem is branchy and irregular. Divergence eats the advantage.
- You need low latency for a single small operation.

## 8. Capstone

Pick a real problem with genuine arithmetic intensity — an N-body step, a
convolution, an iterative solver, a Mandelbrot render — and implement it:

1. Scalar C reference.
2. AVX-512, using Course 2's techniques.
3. OpenCL, naive.
4. OpenCL, optimized (local memory, coalescing, tuned work-group size).
5. Optionally, with hand-written assembly for the inner kernel.
6. Optionally, CPU and GPU running concurrently on halves of the problem.

Measure all of them. Place each on the roofline. Write up which
optimizations mattered and which didn't, and why.

That write-up is the course's real output — more than any single number.

## Exercises

**12.1 — Your machine's constants.** Measure DRAM bandwidth from CPU and
GPU, GPU peak FLOPs, and CPU peak FLOPs. Compute the ridge point for each
processor. Record all five numbers.

**12.2 — The comparison table.** Fill in section 4 completely. Predict
before measuring, and report where your predictions were wrong.

**12.3 — Find where the GPU loses.** Identify at least three workloads
where your AVX-512 CPU beats the GPU. Explain each in roofline terms. This
is the most valuable exercise in the lesson.

**12.4 — Find the crossover.** Take one workload and parameterize its
arithmetic intensity (e.g. do the FMA chain N times per loaded element).
Sweep N. Find the intensity at which the GPU overtakes the CPU. Compare
against your calculated ridge points.

**12.5 — Launch overhead floor.** Determine the smallest problem size for
which GPU offload is worthwhile, including transfer and launch costs.
Report it in elements. This number is the practical answer to "should I use
the GPU here?"

**12.6 — Contention.** Run a bandwidth-heavy CPU benchmark and a
bandwidth-heavy GPU kernel simultaneously. Measure both. Compare against
each running alone. Quantify the interference — this is the integrated-GPU
effect that doesn't exist on discrete hardware.

**12.7 — Thermal drift.** Run a sustained GPU benchmark for ten minutes,
recording throughput and frequency every ten seconds. Plot it. Report how
much your results would have varied depending on when you measured.

**12.8 — Concurrent execution.** Split a workload between CPU (AVX-512)
and GPU, tuning the split ratio. Find the ratio that minimizes total time.
Is the combined result better than either alone? Report the speedup over
the best single-processor version.

**12.9 — The checklist, applied.** Take a deliberately bad kernel (strided
access, AoS layout, divergent branches, wrong work-group size, spilling).
Apply the section 6 optimizations one at a time, measuring after each.
Report the contribution of each. Does the ordering match the checklist?

**12.10 — Capstone.** Do section 8.

---

## Where you've ended up

You can write GPU kernels, read the machine code they compile to, write
that machine code by hand, and submit work to the hardware through ioctls
with no runtime at all. You know where this GPU wins and where it loses,
with numbers from your own machine rather than from marketing.

The through-line from Course 2 is worth stating: **SIMT is SIMD with better
ergonomics and more of it.** Everything you learned about lanes, masks,
coalescing, data layout, and branchless selection transferred directly. The
new material was the memory hierarchy you manage explicitly, the thread-level
parallelism that replaces out-of-order execution, and a memory interface
built entirely from messages.

And the thing worth carrying: on this hardware, the honest answer to "should
this run on the GPU?" is often no. Being able to tell — with a roofline and
a measurement rather than an assumption — is more valuable than any
individual optimization in this course.
