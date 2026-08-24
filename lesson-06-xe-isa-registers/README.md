# Lesson 06 — The Xe ISA: Registers and Regioning

**Goal:** read and write Xe assembly. The register file, the type system,
and the regioning notation that makes this ISA unlike any CPU you've seen.

**Verify everything here.** ISA details vary by generation and my
confidence is lower than in the CPU courses. Every claim below should be
checked with the `iga64` round-trip from Lesson 05 and against the PRM.
Where this lesson and your hardware disagree, your hardware is right.

## 1. The register file

**GRF (General Register File)** — the working registers, `r0`–`r127` per
thread.

Each GRF register is **32 bytes** (256 bits). That's the same width as a
YMM register from Course 2, which is a useful anchor: one GRF register
holds 8 floats, or 16 shorts, or 32 bytes.

But the usage is different. In AVX, one YMM register holds all 8 lanes of
one variable. In Xe SIMD16, one *variable* across 16 lanes needs 16 × 4 = 64
bytes — **two GRF registers**. So a SIMD16 kernel's variables occupy
register pairs, and a SIMD32 kernel's occupy quads.

That's why SIMD width trades against register availability (Lesson 04): the
GRF is a fixed size, and wider SIMD means each variable costs more of it.

**`r0` is special** — the hardware writes the thread payload there on
dispatch: thread ID, group IDs, dispatch parameters, and the return
information the EOT message needs. Don't clobber it before you're done with
it.

**ARF (Architecture Register File)** — special-purpose:

| Register | Purpose |
|---|---|
| `null` | Discard destination |
| `a0` | Address registers, for indirect GRF access |
| `f0`, `f1` | Flag registers, for predication (Lesson 07) |
| `acc0`… | Accumulators, wider than GRF for MAC chains |
| `sr0` | State register |
| `cr0` | Control register (rounding mode, denormal handling) |
| `ip` | Instruction pointer |
| `sp` | Stack pointer (where a stack exists) |

`cr0` is the analogue of MXCSR from Course 2 Lesson 03 — it controls
rounding mode and denormal behaviour.

## 2. Types

Every operand carries a type suffix:

| Suffix | Meaning |
|---|---|
| `:f` | 32-bit float |
| `:df` | 64-bit double |
| `:hf` | 16-bit half float |
| `:d` / `:ud` | 32-bit signed / unsigned int |
| `:w` / `:uw` | 16-bit |
| `:b` / `:ub` | 8-bit |
| `:q` / `:uq` | 64-bit |

Note `:w` is 16 bits here, matching NASM's convention rather than GDB's
(Course 1 Lesson 02 flagged that clash — it comes back).

**Types can differ between operands**, and the hardware converts:

```
mov (8) r10.0<1>:f  r11.0<8;8,1>:d      // int to float, in the move
```

That's a free conversion, and it's used constantly.

## 3. Instruction format

```
[pred] opcode (exec_size|mask) dst  src0  src1  {options}
```

Concretely:

```
add (16|M0)  r10.0<1>:f   r11.0<1;1,0>:f   r12.0<1;1,0>:f
```

- `add` — opcode
- `(16|M0)` — **execution size 16**, mask offset M0
- `r10.0<1>:f` — destination: register 10, subregister 0, stride 1, float
- the two sources, similarly

**Execution size is per instruction**, not a mode. One instruction can be
SIMD1 (scalar) and the next SIMD16. That's genuinely different from AVX,
where the register you name determines the width. Here you say it
explicitly.

`M0`, `M8`, `M16`, `M24` select which portion of the execution mask
applies — relevant when a SIMD32 operation is split into two SIMD16 halves.

## 4. Regioning — the distinctive part

This is the feature with no CPU analogue, and the thing that makes Xe
assembly initially unreadable.

A source operand describes a **region**: a strided, structured view into
the register file.

```
r5.2<8;4,2>:f
 │ │  │ │ │
 │ │  │ │ └── horizontal stride: elements within a row
 │ │  │ └──── width: elements per row
 │ │  └────── vertical stride: distance between rows
 │ └───────── subregister (starting element)
 └─────────── register
```

The hardware walks it as: take `width` elements with `horizontal stride`
between them, then jump `vertical stride` and repeat, until you've gathered
`exec_size` elements.

Common patterns worth memorizing:

| Region | Meaning |
|---|---|
| `<1;1,0>` | **Scalar broadcast** — same element to every lane |
| `<8;8,1>` | Contiguous — elements 0,1,2,3,4,5,6,7 |
| `<16;16,1>` | Contiguous, 16 wide |
| `<8;4,2>` | Stride 2: elements 0,2,4,6, then jump 8, then 8,10,12,14 |
| `<0;1,0>` | Also a broadcast of element 0 |
| `<2;1,0>` | Every other element, broadcast within pairs |

The destination is simpler — just a stride:

```
r10.0<1>:f     // consecutive: lane i writes element i
r10.0<2>:f     // every other element
```

**Regioning is a free shuffle.** Course 2 spent a whole lesson (04) on
`pshufd`, `shufps`, `punpck*`, and `pshufb` because rearranging data needed
dedicated instructions. Here, many rearrangements are *encoded in the
operand* and cost nothing extra.

That's a real architectural advantage, and it's why Xe assembly has fewer
data-movement instructions than you'd expect from CPU SIMD experience.

## 5. Arithmetic

```
mov  (16|M0)  r10.0<1>:f   r11.0<8;8,1>:f
add  (16|M0)  r10.0<1>:f   r11.0<8;8,1>:f   r12.0<8;8,1>:f
mul  (16|M0)  r10.0<1>:f   r11.0<8;8,1>:f   r12.0<8;8,1>:f
mad  (16|M0)  r10.0<1>:f   r11.0<8;8,1>:f   r12.0<8;8,1>:f  r13.0<8;8,1>:f
```

`mad` is fused multiply-add — the same operation as Course 2's
`vfmadd231ps`, and with the same single-rounding property from Course 3
Lesson 06. Three sources, one instruction.

Also present: `sel` (select, the branchless conditional — Lesson 07),
`cmp`, `and`/`or`/`xor`/`not`, `shl`/`shr`/`asr`, `line` and `pln` (linear
interpolation, a graphics legacy), and `math` (a shared-function message
for transcendentals — `math` with a function code gives you reciprocal,
square root, log, exp, sin, cos, and `rsqrt`, the same approximate
reciprocal-square-root idea as Course 2 Lesson 03).

Immediates:

```
add (16|M0)  r10.0<1>:f   r11.0<8;8,1>:f   1.5:f
add (16|M0)  r10.0<1>:d   r11.0<8;8,1>:d   0x10:d
```

## 6. Your first hand-written fragment

Rather than writing a whole kernel from scratch — that's Lesson 09 —
**start by editing one the compiler produced.** Take the `add` kernel from
Lesson 05, disassemble it, and change the `add` to a `mul`.

```sh
ocloc compile -file add.cl -device tgllp
iga64 -d -p=12p1 add_Gen12LPlp.gen > mine.asm
# edit: change the add instruction to mul
iga64 -a -p=12p1 mine.asm -o mine.gen
iga64 -d -p=12p1 mine.gen | diff - mine.asm
```

Getting that reassembly to round-trip is the whole exercise. Running it is
Lesson 09's problem (you need to get the modified binary back into a form
the runtime accepts).

## 7. Reading practice

The most valuable thing you can do in this lesson is read a lot of compiler
output. Compile kernels you understand and work out how the assembly
implements them:

```c
__kernel void k1(__global float *o) { o[get_global_id(0)] = 1.0f; }
__kernel void k2(__global float *o, __global float *a) {
    int i = get_global_id(0); o[i] = a[i] * 2.0f + 1.0f;
}
__kernel void k3(__global float *o, __global float *a) {
    int i = get_global_id(0); o[i] = a[i] * a[i + 1];
}
```

`k2` should show you a `mad`. `k3` should show you regioning doing work —
`a[i]` and `a[i+1]` from one load, with two different regions over the same
register.

## Exercises

**6.1 — Region decoder.** For each of `<8;8,1>`, `<1;1,0>`, `<0;1,0>`,
`<8;4,2>`, `<4;4,1>`, `<16;8,2>`, write out which elements the hardware
gathers for execution size 8 and 16. Then verify by writing a small kernel
whose compiled output uses each, or by assembling instructions and
inspecting.

**6.2 — Broadcast.** Write an instruction adding a scalar to a vector using
`<1;1,0>` on one source. Assemble it. Confirm the round trip. Then find the
same pattern in compiler output for a kernel adding a uniform argument.

**6.3 — Register pairs at SIMD16.** Compile a kernel at forced SIMD8 and
SIMD16 and compare which registers hold the same variable. Confirm that
SIMD16 uses register pairs. Count total registers used in each.

**6.4 — Contract: the mul edit.** Do the section 6 round trip. Report any
syntax you had to fix to get it to reassemble — that's the part where
IGA's output and input dialects can differ.

**6.5 — Find the `mad`.** Compile `o[i] = a[i] * b[i] + c[i]`. Confirm the
compiler emits a single `mad`. Then compile with `-cl-mad-enable` off (or
use `-cl-opt-disable`) and confirm you get separate `mul` and `add`.
Compare the numerical results on inputs where the double rounding differs —
Course 2 exercise 10.2 is the same experiment.

**6.6 — Regioning instead of shuffles.** Compile a kernel accessing
`a[i]` and `a[i+1]`. Identify how the compiler used regioning to get both
from one load. Then write the AVX equivalent from Course 2 and count the
instructions each needs.

**6.7 — Types and conversion.** Write kernels converting between float,
half, int, and short. Find the `mov` instructions with differing source and
destination types. Confirm the conversion is free — no separate `cvt`
instruction, unlike x86.

**6.8 — Read `r0`.** Find where the compiler extracts the global ID from
the `r0` payload. Work out which subregisters hold what. Cross-reference
against the PRM's thread payload layout, and note where the documentation
and the generated code agree or don't.

**6.9 — The `math` shared function.** Compile a kernel using `native_rsqrt`
and one using `sqrt`. Compare. Identify the `math` message and its function
code. Measure the accuracy difference — this is Course 2 Lesson 03's
`rsqrtps` question on different hardware.
