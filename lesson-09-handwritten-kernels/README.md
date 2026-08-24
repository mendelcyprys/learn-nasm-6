# Lesson 09 — Hand-Written Kernels

**Goal:** get assembly you wrote running on the GPU, and find out whether
you can beat the compiler.

## 1. Safety first

A GPU hang is more disruptive than a segfault. On a headless box, a wedged
GPU may require a driver reset or a reboot, and if the display engine is
involved you may lose the console.

Precautions:

- **Never omit `{EOT}`.** A thread that doesn't terminate holds its
  resources forever.
- **Start with tiny grids.** One work-group of eight work-items. Scale up
  only after it works.
- **Have a way back in.** SSH from another machine, or `Alt+SysRq` keys
  enabled, before you start experimenting.
- **Check `dmesg` after every hang** — `i915` logs resets and GPU hangs
  with useful detail:

  ```sh
  sudo dmesg -w | grep -Ei 'i915|GPU HANG|reset'
  ```

- **Timeouts exist.** `i915` has a hangcheck that resets a stuck context
  rather than wedging the whole GPU, usually. Usually.

None of this is a reason not to proceed — just to proceed with a terminal
open on `dmesg`.

## 2. The realistic workflow

Writing a kernel from an empty file means hand-constructing the `r0`
payload handling, the argument loading, the descriptors, and the scoreboard
tokens. That's a lot to get right simultaneously.

**Edit compiler output instead.** The workflow:

```sh
# 1. write the kernel in OpenCL C, as close to your target as possible
ocloc compile -file base.cl -device tgllp

# 2. get the assembly
iga64 -d -p=12p1 base_Gen12LPlp.gen > mine.asm

# 3. edit — small changes at first
$EDITOR mine.asm

# 4. reassemble
iga64 -a -p=12p1 mine.asm -o mine.gen

# 5. verify the round trip before running anything
iga64 -d -p=12p1 mine.gen > check.asm
diff mine.asm check.asm
```

The compiler has already solved the parts that are tedious and
error-prone. You get to change the parts you care about.

## 3. Getting modified code to execute

This is the practical obstacle, and there are several routes. Which works
best depends on your NEO version, so try them in order.

**Route A: patch the binary and load it.** The `.bin` from `ocloc` is a
container (an ELF, or NEO's own format depending on version) with the
machine code in a section. Locate the code, replace it with your
reassembled bytes, and load it with `clCreateProgramWithBinary`.

Constraint: **your code must be the same length** unless you also fix up
the section headers and any embedded size fields. Padding with `nop`
instructions is the usual workaround.

Inspect the container first:

```sh
file base_Gen12LPlp.bin
readelf -a base_Gen12LPlp.bin 2>/dev/null || xxd base_Gen12LPlp.bin | head -40
```

**Route B: inline assembly in OpenCL C.** IGC supports an `asm` extension
in some versions:

```c
__kernel void k(__global int *o) {
    int i = get_global_id(0);
    int r;
    __asm__ volatile("mov (16|M0) %0<1>:d  %1<0;1,0>:d" : "=rw"(r) : "rw"(i));
    o[i] = r;
}
```

Support and syntax vary considerably by IGC version. Test whether yours
accepts it before building anything on it.

**Route C: VISA.** IGC's own intermediate (Vector ISA) sits between SPIR-V
and machine code. `ocloc` can dump it (`-dumpvisa`) and there's a path to
feed it back. Higher-level than raw ISA — it has virtual registers and lets
the register allocator run — which makes it much more forgiving. If Route A
proves painful, this is the pragmatic choice.

**Route D: raw submission.** Skip the runtime entirely and submit your
machine code as a batch buffer through `i915` ioctls. That's Lesson 10, and
it's the cleanest answer conceptually — you control the whole binary.

## 4. What to try changing

Ordered by increasing ambition:

**Swap an operation.** `add` → `mul`. Confirms your whole toolchain works
end to end.

**Change a constant.** Find an immediate and change it. Verify the result
changes as expected.

**Improve regioning.** Find a place where the compiler used an explicit
`mov` to rearrange data and see if a region on the consuming instruction
does it for free (Lesson 06).

**Remove redundancy.** Compilers sometimes emit a `mov` that's a pure copy
because of how their register allocator resolved things — Course 4 Lesson
10's two-address problem. If you find one whose source is dead afterwards,
delete it and renumber.

**Improve the memory pattern.** Turn scattered messages into a block
message (Lesson 08), if you can prove contiguity that the compiler
couldn't.

**Reduce register usage** to allow a wider SIMD or better occupancy. This
is where hand-written code most often wins, because you may know something
about value lifetimes that the compiler couldn't prove.

## 5. Can you beat the compiler?

Sometimes, and it's worth being honest about when.

**Where the compiler usually wins:** register allocation, instruction
scheduling, and scoreboard placement. It does these systematically and you
won't do better by hand on anything nontrivial. This is the same conclusion
as Course 2 Lesson 12 — read the output, don't replace it.

**Where you can win:**

- You know the data is aligned or contiguous and the compiler couldn't
  prove it. Block messages instead of scattered.
- You know a value's range and can use a narrower type.
- The compiler chose a SIMD width for a reason that doesn't match your
  workload.
- A specific instruction the compiler doesn't generate does exactly what
  you need.
- You can restructure to reduce register pressure in a way the source
  language couldn't express.

**Realistic expectation:** a few percent on most kernels, occasionally much
more on one with a specific structural problem. The exercise is worth doing
for the understanding regardless of the number.

## 6. Verification is not optional

GPU bugs are quiet. A kernel with a scoreboard error produces plausible
wrong numbers, intermittently, depending on timing.

For every hand-written kernel:

```c
/* run both, compare exactly where possible */
run_compiler_version(env, out_ref, in, n);
run_handwritten_version(env, out_mine, in, n);

for (size_t i = 0; i < n; i++)
    if (out_ref[i] != out_mine[i]) { report(i); break; }
```

And **run it many times.** A timing-dependent bug may pass ninety-nine
runs. If your kernel is deterministic, a hundred identical results is weak
but real evidence; one differing result is proof of a bug.

This is the same discipline as the differential harnesses in Courses 3–5,
and for the same reason.

## 7. A worked target

Take Lesson 07's `select_form` kernel — a ternary that compiles to `cmp` +
`sel`. Now hand-write the version that the *divergent* kernel should have
been:

```
// compiler emitted (roughly):
//   cmp with if/else/endif around two blocks
// you write:
//   cmp (16|M0) (gt)f0.0  null:f  rA<8;8,1>:f  0.0:f
//   mul (16|M0) rB<1>:f   rA<8;8,1>:f  2.0:f
//   add (16|M0) rC<1>:f   rA<8;8,1>:f  1.0:f
//   sel (16|M0) (f0.0) rD<1>:f  rB<8;8,1>:f  rC<8;8,1>:f
```

Both sides computed, one select — Course 2 Lesson 05's pattern, written by
hand on a GPU. Measure it against the branching version on data with
varying divergence.

## Exercises

**9.1 — End-to-end toolchain.** Get *any* modification running: change an
`add` to a `mul`, get it executing, verify the output changed. Document
which of Routes A–D worked on your system and what it took. This is the
lesson's real milestone.

**9.2 — Constant change.** Modify an immediate. Confirm the result. Trivial
once 9.1 works, and a good confidence check.

**9.3 — Contract: the branchless rewrite.** Do section 7. Verify against
the compiler version. Measure both at 0%, 50%, and 100% divergence. Report
where each wins.

**9.4 — Delete a redundant `mov`.** Find one in compiler output where the
source is dead afterwards. Remove it, adjust registers, verify, measure.
Report whether it made any measurable difference — often it won't, and
understanding why (the EU wasn't issue-limited) is the point.

**9.5 — Contract: force a block read.** Take a kernel the compiler compiled
with scattered messages, and rewrite the memory access by hand as a block
message. Verify correctness carefully — a wrong address here reads garbage
silently. Measure.

**9.6 — Register reduction.** Take a kernel the compiler compiled at
SIMD8 due to register pressure. Reduce register usage by hand (reuse
registers whose values are dead), and see whether you can get a working
SIMD16 version. Measure.

**9.7 — Break the scoreboard.** Deliberately introduce the dependency error
from Lesson 08 exercise 8.7. Run it with a tiny grid. Observe whether it
produces wrong results, hangs, or works by luck. Then fix it. Do this once,
carefully, with `dmesg` open — it teaches you what that failure looks like.

**9.8 — Determinism check.** Run a hand-written kernel 1,000 times and
verify identical results every time. Then do the same for the broken
version from 9.7 and count how often it happens to be right.

**9.9 — Honest assessment.** Pick your best hand-written kernel. Report the
speedup over the compiler's version. Then write a paragraph on whether the
effort was justified, and what you'd need to know to decide in advance.
This is Course 2 Lesson 12's question, asked about a different compiler.
