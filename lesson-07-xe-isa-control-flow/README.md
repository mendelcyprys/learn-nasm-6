# Lesson 07 — Predication and SIMD Control Flow

**Goal:** see divergence implemented, not described. This is Course 2
Lesson 05 with hardware assistance, and it's where the "GPU branches are
really masks" claim becomes concrete.

**Same caution as Lesson 06:** verify against your hardware and the PRM.

## 1. Flag registers

`f0` and `f1`, each holding a bit per lane. A comparison writes lanes'
results into a flag register rather than producing a value:

```
cmp (16|M0) (lt)f0.0   null:f   r10.0<8;8,1>:f   r11.0<8;8,1>:f
```

Read as: compare 16 lanes of `r10` against `r11` with the "less than"
condition, write the per-lane result into `f0.0`, and discard the numeric
result into `null`.

This is `vcmpps` from Course 2 — except AVX writes an all-ones/all-zeros
mask into a vector register, while Xe writes one bit per lane into a
dedicated flag register. AVX-512's `k` registers work the same way, so if
you did Course 2's Lesson 12 AVX-512 section, this is familiar.

Conditions: `eq`, `ne`, `lt`, `le`, `gt`, `ge`, plus `ze`/`nz` and the
unordered variants for NaN handling — the same IEEE 754 issue from Course 2
Lesson 03 and Course 3 Lesson 02.

## 2. Predication

Prefix an instruction with a flag and it executes only in lanes where the
flag is set:

```
cmp (16|M0) (lt)f0.0  null:f      r10.0<8;8,1>:f   r11.0<8;8,1>:f
(f0.0) add (16|M0)    r12.0<1>:f  r13.0<8;8,1>:f   1.0:f
```

Lanes where the comparison was true get the add; the others keep `r12`'s
old value. Negate with `(~f0.0)`.

That pair — compare into a flag, predicate the next instruction — is
exactly Course 2's `cmpltps` + `andps`/`andnps`/`orps` idiom, compressed
into the instruction encoding.

**Predication has the same safety rule as `cmov` (Course 1, Lesson 04).**
The instruction still issues; only the write-back is suppressed. So a
predicated load from a possibly-invalid address may still fault, depending
on the message type. Don't use predication to guard an unsafe access unless
you've verified the message honours the mask.

## 3. `sel`: branchless select

```
sel (16|M0) (ge)f0.0  r12.0<1>:f  r13.0<8;8,1>:f  r14.0<8;8,1>:f
```

One instruction: per lane, take `r13` if the condition holds, else `r14`.
That's `vblendvps`, and — unlike SSE's `blendvps` with its hardwired
`xmm0` (Course 2 Lesson 05) — the flag register is an explicit operand.

For simple ternaries the compiler will emit `sel` rather than any branching
structure at all. Confirming that is exercise 7.2.

## 4. Structured control flow

For larger divergent regions, Xe has structured control-flow instructions
that manage the execution mask and a mask stack in hardware:

```
if   (16|M0)  ... 
     <then block>
else (16|M0)
     <else block>
endif (16|M0)
```

```
while (16|M0) ...
      <body>
      break / cont
endwhile
```

Roughly what happens on `if`:

1. The current execution mask is pushed.
2. The mask is ANDed with the predicate.
3. If the result is all-zero, jump past the `then` block entirely.
4. At `else`, the mask is inverted (against the saved one) — again with a
   skip if all-zero.
5. `endif` pops the mask.

**Steps 3 and 4 are what makes uniform branches cheap.** If no lane takes a
path, the hardware skips it. That's the mechanism behind Lesson 04's claim
that divergence within a subgroup is expensive and uniformity is free —
now visible as an instruction-level check.

Nesting works because there's a hardware mask stack. In Course 2 you'd have
managed nested masks manually in vector registers, and it got unwieldy fast.

There are also unstructured branches — `jmpi`, `goto`, `join`, `brd`,
`brc` — used by the compiler for irreducible control flow that doesn't fit
the structured forms.

## 5. `EOT` and thread termination

A GPU thread doesn't `ret`. It sends an end-of-thread message:

```
send (1|M0) null r0.0 ... {EOT}
```

The `{EOT}` flag tells the hardware this thread is finished and its
resources can be reclaimed. Every kernel ends with one, and a kernel
missing it hangs the GPU — which on a headless box means a reset, and
possibly a reboot. Be careful in Lesson 09.

## 6. Reading divergence in real output

Compile these three and compare:

```c
/* uniform: the condition doesn't vary within a subgroup */
__kernel void uniform_branch(__global float *o, __global const float *a, int k) {
    int i = get_global_id(0);
    if (k > 0) o[i] = a[i] * 2.0f;
    else       o[i] = a[i] + 1.0f;
}

/* divergent: varies per lane */
__kernel void divergent_branch(__global float *o, __global const float *a) {
    int i = get_global_id(0);
    if (a[i] > 0.0f) o[i] = a[i] * 2.0f;
    else             o[i] = a[i] + 1.0f;
}

/* the same thing as a select */
__kernel void select_form(__global float *o, __global const float *a) {
    int i = get_global_id(0);
    o[i] = a[i] > 0.0f ? a[i] * 2.0f : a[i] + 1.0f;
}
```

Expect: the uniform version to use a real branch on a scalar condition; the
divergent one to use `if`/`else`/`endif` or predication; the select form to
compile to `cmp` + `sel` with no control flow at all.

If the compiler turns all three into the same thing, that's interesting and
worth investigating — it may have recognized the pattern.

## 7. Subgroup operations, in assembly

Lesson 04's subgroup functions have direct ISA support worth identifying:

- `sub_group_any` / `all` — a flag register test against zero or all-ones.
- `sub_group_ballot` — reading the flag register into a GRF value. This is
  `vmovmskps`, and here it's nearly free because the mask already lives in
  a dedicated register.
- `sub_group_shuffle` — often just regioning (Lesson 06), or indirect GRF
  addressing via `a0` when the index is dynamic.
- `sub_group_reduce_add` — a log-depth sequence of regioned adds. The same
  tree as Course 2 Lesson 07, and you should be able to spot the halving
  pattern in the disassembly.

## Exercises

**7.1 — Predication round trip.** Write a `cmp` + predicated `add` pair by
hand. Assemble and disassemble. Confirm the round trip. Then negate the
predicate and confirm the syntax.

**7.2 — Find the `sel`.** Compile the `select_form` kernel. Confirm it
produces `cmp` + `sel`. Compare the instruction count against the divergent
version. Report both.

**7.3 — Divergence in the disassembly.** Compile the three kernels from
section 6. Identify, in each, exactly how the condition is handled.
Annotate the listings. Which uses a scalar branch, which uses the mask
stack, which uses neither?

**7.4 — Cost measurement, connected to the assembly.** Time all three
kernels from Lesson 04 exercise 4.5 (divergence sweep) and correlate the
timings with what you see in the assembly. Does the instruction sequence
explain the measured cost curve?

**7.5 — Contract: hand-written select.** Take a compiler-generated kernel
using `if`/`else`/`endif` and rewrite it by hand to use `cmp` + `sel`.
Round-trip it through IGA. Compare instruction counts. (Running it is
Lesson 09.)

**7.6 — Nested divergence.** Write a kernel with two levels of nested
divergent `if`. Find the mask stack operations in the assembly. Then write
what the equivalent AVX-512 code would need with explicit `k` registers,
and compare the bookkeeping.

**7.7 — Uniform hoisting.** Write a kernel where a divergent condition is
*actually* uniform at runtime (the data happens to make all lanes agree).
Measure it against genuinely mixed data. The instruction sequence is
identical; only the runtime skipping differs. Quantify it.

**7.8 — NaN and comparison.** Write a kernel comparing values where one may
be NaN. Check which comparison condition the compiler emits and whether it
handles the unordered case. Compare against the `ucomisd`/PF discussion in
Course 2 Lesson 11 — same IEEE problem, different hardware.

**7.9 — Find the reduction tree.** Compile a kernel using
`sub_group_reduce_add` at SIMD16. In the disassembly, identify the four
halving steps and the regions each uses. Draw the tree. Compare against the
`movhlps`/`pshufd` sequence you wrote in Course 2 Lesson 07.
