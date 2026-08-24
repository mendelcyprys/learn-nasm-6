# GPU Compute on Intel Xe-LP: From SIMD to the Metal

Twelve lessons taking you from the AVX-512 code you already write down to
hand-assembled GPU machine code submitted through kernel ioctls — on the
Tiger Lake Iris Xe iGPU in your Debian box.

## Why this hardware is the right hardware

This course would be much worse on NVIDIA, and the reason matters.

**Intel publishes the ISA.** The Programmer's Reference Manuals for Xe
graphics are public documents. NVIDIA's SASS is undocumented; with CUDA
you stop at PTX, a virtual ISA, and the real instruction encoding is a
black box.

**The stack is open.** The compiler (IGC), the assembler (IGA), the
runtime (NEO), and the kernel driver (`i915`) are all source-available. You
can read what happens between your kernel source and the wires.

**You can submit work directly.** `i915` exposes buffer objects and
command submission through documented ioctls. You can bypass OpenCL
entirely and hand the GPU a batch buffer you built yourself — which is
Lesson 10, and which has no CUDA equivalent.

**It's integrated.** The GPU shares DRAM with the CPU. That means zero-copy
buffers, no PCIe transfers, and — importantly — **shared memory
bandwidth**, which changes the performance calculus completely. See the
honesty note below.

## What this follows from

Course 1 (x86-64 assembly) and Course 2 (SIMD) are the real
prerequisites. The core idea of Course 2 — that you compute every lane and
select with masks, because there are no per-lane branches — is *the* GPU
programming model, taken to a much larger scale. Lesson 01 makes that
bridge explicit.

If you did Courses 3–5, Lesson 10 will feel familiar (ioctls, command
buffers, and a hardware interface you drive by hand), and Lesson 05's
"read what the compiler emitted" is the same skill you built there.

Some C. No graphics knowledge assumed.

## An honesty note about performance

Your GPU has 80–96 execution units and shares DRAM with a 4-core Tiger
Lake CPU that has AVX-512. For memory-bound work — which most real work is
— **the GPU will frequently lose to well-written AVX-512 code**, because
they draw from the same memory bandwidth and the CPU is closer to it.

The GPU wins on arithmetic-dense work with high reuse, and on problems
where you want the CPU free for something else. It loses on streaming a
big array once.

This course does not pretend otherwise. Lesson 12 measures the crossover
directly, and finding where your GPU *loses* is one of the exercises.

## A caution about ISA details

Lessons 06–09 cover the Xe-LP instruction set. The encoding, register
regioning, and message descriptor formats are documented in Intel's PRMs
and are the sort of detail that varies between generations and gets
revised.

**Treat every ISA claim in those lessons as a hypothesis to verify**, not
as authority. The verification loop is built into the exercises: write it,
assemble it with `iga64`, disassemble it back, and compare against what
the compiler produces for equivalent source. Where this course and your
hardware disagree, your hardware is right.

That's the same discipline that worked in the earlier courses, and it
matters more here because the documentation is denser and my confidence is
lower.

## Setup

```sh
sudo apt install build-essential clinfo \
     intel-opencl-icd ocl-icd-opencl-dev opencl-headers \
     libze-dev libze1 intel-level-zero-gpu \
     intel-gpu-tools \
     python3 git cmake
```

Verify the runtime sees the device:

```sh
clinfo | head -40
clinfo | grep -E 'Device Name|Max compute units|Max work group|Global memory size'
```

You should see the Iris Xe with its compute-unit count. If `clinfo` reports
no platforms, the usual cause is your user not being in the `render` group:

```sh
sudo usermod -aG render $USER      # then log out and back in
ls -l /dev/dri/
```

`ocloc` (the offline compiler) and `iga64` (the assembler) come with the
compute runtime and IGC. Check:

```sh
ocloc --help | head -5
iga64 --help | head -5
```

If `iga64` isn't packaged on Debian, build `intel-graphics-compiler` from
source — Lesson 05 covers it.

Monitoring, which works headless:

```sh
sudo intel_gpu_top
```

## Lessons

| # | Topic | You build |
|---|---|---|
| [01](lesson-01-simd-to-simt/) | SIMD → SIMT: the same idea, wider | First kernel, and the conceptual bridge |
| [02](lesson-02-opencl-model/) | The programming model and host API | A working host program with verification |
| [03](lesson-03-memory-hierarchy/) | Global, local, private; zero-copy on an iGPU | Tiled reduction, coalescing experiments |
| [04](lesson-04-execution-hardware/) | EUs, threads, subgroups, divergence | Occupancy and divergence measurements |
| [05](lesson-05-compiling-and-inspecting/) | `ocloc`, SPIR-V, IGC, reading Gen ISA | The pivot from API user to ISA reader |
| [06](lesson-06-xe-isa-registers/) | GRF, ARF, types, register regioning | Hand-assembled arithmetic with `iga64` |
| [07](lesson-07-xe-isa-control-flow/) | Predication, flags, SIMD control flow | Divergence implemented by hand |
| [08](lesson-08-xe-isa-send/) | `send` messages: all memory access | Hand-written loads and stores |
| [09](lesson-09-handwritten-kernels/) | Complete kernels in assembly | A kernel that beats the compiler (maybe) |
| [10](lesson-10-i915-gem/) | Buffer objects and `EXECBUFFER2` | Submitting a batch buffer with no runtime |
| [11](lesson-11-level-zero/) | The low-level API | Explicit control without the ioctl pain |
| [12](lesson-12-performance/) | Where the GPU wins and loses | Roofline, and an honest CPU-vs-GPU table |

## Conventions

- C11 host code, `gcc -std=c11 -Wall -Wextra -O2`.
- **Every kernel is verified against a CPU reference** before it's timed. A
  fast wrong answer is worthless, and GPU bugs are quiet.
- **Measure everything.** `intel_gpu_top` for occupancy, event profiling
  for kernel time, and a comparison table you extend each lesson.
- Where a lesson says "verify this against your hardware," do it. Especially
  in Lessons 06–09.
