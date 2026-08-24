# Lesson 05 — Compiling and Inspecting

**Goal:** the pivot lesson. Stop being an API user and start reading the
machine code. Everything from here down is territory where CUDA can't
follow.

## 1. The pipeline

```
OpenCL C  ──►  Clang/LLVM  ──►  SPIR-V  ──►  IGC  ──►  Xe machine code
   .cl          (frontend)      (portable IR)  (backend)      (GRF, send, ...)
```

**SPIR-V** is the portable intermediate — a binary IR, roughly LLVM IR with
graphics extensions. It's what you'd ship in a portable application.

**IGC** (Intel Graphics Compiler) is the backend: SPIR-V in, Xe ISA out.
It's open source, which is why every stage here is inspectable.

Compare against Course 4: SPIR-V is the guest ISA, IGC is your JIT, and the
Xe ISA is the host. Same shape, and the same questions apply — what did the
optimizer do, how many registers did it use, did it spill.

## 2. `ocloc`: offline compilation

The single most useful tool in this course.

```sh
# compile for Tiger Lake
ocloc compile -file kernel.cl -device tgllp

# produces:
#   kernel_Gen12LPlp.bin     — the device binary
#   kernel_Gen12LPlp.gen     — the raw machine code
#   kernel_Gen12LPlp.spv     — SPIR-V (with -spv_only)
```

The `-device` string matters: `tgllp` is Tiger Lake LP. List what your
`ocloc` supports:

```sh
ocloc compile --help
ls /usr/lib/x86_64-linux-gnu/intel-opencl/    # or wherever NEO installed
```

**Disassemble:**

```sh
ocloc disasm -file kernel_Gen12LPlp.bin -device tgllp
```

Useful build options:

```sh
ocloc compile -file k.cl -device tgllp -options "-cl-std=CL3.0"
ocloc compile -file k.cl -device tgllp -options "-cl-opt-disable"   # unoptimized
ocloc compile -file k.cl -device tgllp -internal_options "-dumpvisa"
```

`-cl-opt-disable` is genuinely useful for learning: compile the same kernel
optimized and unoptimized, and diff the assembly. The difference *is* the
optimizer's work, made visible — the same technique as reading
`gcc -O0` versus `-O3` output in Course 2 Lesson 12.

## 3. What to look for in the output

When you first see Xe assembly it's dense. Four things to extract before
worrying about individual instructions:

**SIMD width.** The dispatch header or the execution size on instructions
tells you whether the kernel is SIMD8, 16, or 32. This is the single most
consequential compiler decision (Lesson 04).

**Register usage.** How high do the `r` numbers go? There are 128 GRF
registers per thread. Approaching that limit means the compiler is
struggling; exceeding it means spilling.

**Spills.** Look for scratch space messages — stores and loads to a scratch
surface. **Any spilling in a hot kernel is a red flag** and usually means
reducing live variables or forcing a narrower SIMD width.

IGC can tell you directly:

```sh
ocloc compile -file k.cl -device tgllp -options "-cl-intel-print-stats"
```

Or via the runtime, in build options: `-cl-intel-greater-than-4GB-buffers-required`
and friends produce diagnostics. Explore what your version accepts.

**`send` instructions.** Every memory access is a `send` (Lesson 08).
Counting them tells you how many memory transactions your kernel really
issues, which is often more than you'd guess.

## 4. Reading a first kernel

Take the simplest possible kernel:

```c
__kernel void add(__global float *c, __global const float *a,
                  __global const float *b) {
    int i = get_global_id(0);
    c[i] = a[i] + b[i];
}
```

```sh
ocloc compile -file add.cl -device tgllp
ocloc disasm -file add_Gen12LPlp.bin -device tgllp | head -60
```

You should be able to identify, in order:

1. **Prologue** — `r0` holds the thread payload the hardware gave you:
   thread ID, group ID, and dispatch information. The kernel computes the
   global ID from it.
2. **Address computation** — the base pointers arrive as kernel arguments
   in a "cross-thread constant" region; the kernel adds the per-lane offset.
3. **Two `send` instructions** — the loads of `a[i]` and `b[i]`.
4. **An `add`** — the actual arithmetic, one instruction.
5. **One `send`** — the store to `c[i]`.
6. **`send` with EOT** — end-of-thread, which is how a GPU thread
   terminates.

Note the ratio: **one arithmetic instruction, four memory operations.** For
a streaming kernel that's inherent, and it's exactly why Lesson 03 said
this workload is bandwidth-bound.

## 5. `iga64`: the assembler

IGA (Intel Graphics Assembler) is what makes Lessons 06–09 possible. It
both assembles and disassembles Xe ISA in a readable text syntax.

```sh
iga64 -d -p=12p1 kernel.gen           # disassemble, platform Gen12p1
iga64 -a -p=12p1 kernel.asm -o kernel.gen    # assemble
```

The `-p` platform string for Tiger Lake is `12p1` (Gen12 point 1). Check
what your build accepts:

```sh
iga64 --help
iga64 -h platforms
```

If `iga64` isn't packaged on Debian, build it from
`intel/intel-graphics-compiler`:

```sh
git clone https://github.com/intel/intel-graphics-compiler
# IGA lives in visa/iga — see its README; a standalone IGA build is
# supported and much faster than building all of IGC
```

Check the repository's current build instructions rather than following
anything I write here — this is exactly the sort of detail that goes stale.

## 6. The round-trip, which is your verification loop

This is the discipline for the rest of the course:

```sh
# 1. write a kernel in OpenCL C
ocloc compile -file k.cl -device tgllp

# 2. disassemble what the compiler produced
iga64 -d -p=12p1 k_Gen12LPlp.gen > compiler.asm

# 3. edit it, or write your own
cp compiler.asm mine.asm && $EDITOR mine.asm

# 4. reassemble
iga64 -a -p=12p1 mine.asm -o mine.gen

# 5. disassemble again and diff against your source
iga64 -d -p=12p1 mine.gen > roundtrip.asm
diff mine.asm roundtrip.asm
```

**If step 5 doesn't round-trip cleanly, you've misunderstood the syntax.**
That loop is how you learn an ISA whose documentation is dense and whose
details I've warned you not to trust from this course alone.

## 7. SPIR-V

```sh
ocloc compile -file k.cl -device tgllp -spv_only
spirv-dis k_Gen12LPlp.spv          # if spirv-tools is installed
```

Worth looking at once. SPIR-V is where portability lives — you can generate
it from OpenCL C, SYCL, or your own compiler, and any conformant runtime
consumes it.

Feeding your own SPIR-V to the runtime is exercise 5.8, and it's the point
at which you could plug in a language frontend of your own design.

## Exercises

**5.1 — First disassembly.** Compile and disassemble the `add` kernel.
Identify each of the six sections from section 4. Annotate the listing by
hand.

**5.2 — Optimization diff.** Compile a moderately complex kernel with and
without `-cl-opt-disable`. Diff the assembly. Count instructions in each.
Identify three specific optimizations the compiler performed.

**5.3 — SIMD width in the output.** Compile the same kernel with forced
subgroup sizes 8, 16, and 32. Diff the three disassemblies. How does
register usage change? How does instruction count change? Relate it to
Lesson 04's trade-off table.

**5.4 — Find a spill.** Write a kernel with enough live variables to force
spilling (Lesson 04 exercise 4.3 found the cliff). Confirm in the assembly
that scratch messages appear. Then reduce pressure until they disappear,
and measure the throughput difference.

**5.5 — Contract: the round trip.** Take a compiled kernel, disassemble,
reassemble unchanged, and verify byte-identical output. Any mismatch means
IGA's disassembly and assembly disagree somewhere — investigate and report
what.

**5.6 — Verify your Lesson 01 translation.** In exercise 1.7 you wrote an
OpenCL kernel intended to compile to a branchless select. Disassemble it.
Did it? Find the `sel` or `cmp` + predicated instructions. If it instead
generated real branches, work out why and rewrite it.

**5.7 — Memory operation count.** For three kernels of varying complexity,
count the `send` instructions and compare against the number of array
accesses in the source. Do they match? If a kernel issues more sends than
you expected, find out what the extras are.

**5.8 — Your own SPIR-V.** Generate SPIR-V from OpenCL C, then load it with
`clCreateProgramWithIL` rather than from source. Confirm it runs. Then
modify the SPIR-V (change a constant, using `spirv-dis`/`spirv-as`) and
confirm the change takes effect. You've now bypassed the OpenCL frontend
entirely.

**5.9 — Compare against your JIT.** If you built the Course 4/5 JIT: IGC is
the same kind of program. Find its IR (VISA — Vector ISA, the intermediate
between SPIR-V and machine code) with `-dumpvisa` and compare the pipeline
structure against yours. What passes does it run that you didn't build?
