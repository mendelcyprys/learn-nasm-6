# Lesson 08 — `send`: Everything Is a Message

**Goal:** understand the most alien part of the Xe ISA. There are no load
and store instructions. There is one instruction — `send` — that dispatches
a message to a shared function, and memory access is one thing messages can
ask for.

**Verify against the PRM.** Message descriptor encodings are the most
version-specific thing in this course, and the most likely place for this
lesson to be wrong.

## 1. The model

An EU is small and doesn't contain a memory pipeline, a texture filter, or
a transcendental unit. Those are **shared functions**, sitting outside the
EU and serving many of them.

To use one, the EU sends it a message: a descriptor saying which function
and what operation, plus a payload of GRF registers holding addresses or
data. The shared function processes it asynchronously and writes results
back into GRF registers.

```
send (16|M0)  dst_reg   src_reg   exdesc   desc
```

- `dst` — where results land
- `src` — the payload (addresses, and data for writes)
- `exdesc` — extended descriptor: **which shared function**
- `desc` — descriptor: **what operation**, message length, response length

The shared functions include the **dataport** (global and local memory),
the **sampler** (texture filtering, useful for interpolated reads), **math**
(transcendentals — Lesson 06), the **URB** (graphics pipeline plumbing, not
relevant to compute), the **message gateway** (thread-to-thread signalling),
and **thread spawner** (used by EOT).

## 2. Why this design

Three reasons worth understanding, because they explain a lot of GPU
performance behaviour:

**Area.** Duplicating a memory pipeline in each of 96 EUs would be
enormous. Sharing amortizes it.

**Asynchrony.** A `send` doesn't block. The thread continues until it
actually needs the result, and the scoreboard stalls it then. This is how
a machine with no out-of-order execution overlaps memory latency with
computation — the send is issued early and consumed late.

**Uniformity.** One instruction covers loads, stores, atomics, sampling,
and thread termination. The EU's decoder stays simple.

The cost is that memory operations are *verbose* — you build a payload of
addresses in registers before you can issue one — and that the descriptor
encoding is intricate.

## 3. Address payloads

A SIMD16 gather needs 16 addresses, one per lane. So the payload is a GRF
region holding those addresses, and the shared function returns 16 values.

```
// build addresses: base + lane_offset
mov  (16|M0)  r20.0<1>:ud    r5.0<8;8,1>:ud       // per-lane offsets
add  (16|M0)  r20.0<1>:ud    r20.0<8;8,1>:ud   r6.0<1;1,0>:ud   // + base

// send: gather 16 dwords from those addresses
send (16|M0)  r30:ud   r20:ud   0x0C   0x...      // exdesc, desc
```

**When all 16 addresses are consecutive**, the dataport recognizes it and
issues one wide transaction. When they're scattered, it issues many. That's
coalescing (Lesson 03), now visible as a property of what the shared
function does with your payload.

Message types you'll see in compiler output:

| Kind | Use |
|---|---|
| **Block read/write** | Contiguous data, one address for the whole subgroup. Fastest. |
| **Scattered read/write** | One address per lane. General, slower when uncoalesced. |
| **Byte scattered** | Sub-dword granularity. |
| **Atomic** | Read-modify-write at the dataport. |
| **SLM** | Same forms, targeting local memory instead of global. |

**Block messages are the ones to want.** If your access pattern lets the
compiler prove the whole subgroup reads a contiguous block, it emits a
block read — one message instead of sixteen addresses. Writing kernels so
this happens is a large part of optimization, and OpenCL exposes it
directly:

```c
uint8 data = intel_sub_group_block_read8((__global uint *)ptr);
```

That intrinsic maps to a block message. Confirming it does is exercise 8.4.

## 4. Descriptors

The descriptor packs message length (payload GRF count), response length,
the operation, and a **surface index** identifying which memory region
you're addressing — a binding-table entry, or a stateless mode where the
address is a raw pointer.

Modern compute mostly uses **stateless** access: full 64-bit addresses, no
binding table. Simpler, and required for pointer-rich code. Graphics uses
surfaces more.

I'm not going to give you descriptor bit layouts, because they're exactly
the thing that varies between generations and I'd likely get them wrong.
Get them from:

- The Xe PRM, volume on the message/dataport encoding.
- **IGA's disassembly of compiler output**, which decodes descriptors into
  readable form and is the most reliable source available to you.
- IGC's source, which constructs them.

The practical approach: find a compiler-generated `send` doing what you
want, and copy its descriptor. That's not a cop-out — it's how people
actually write Xe assembly.

## 5. Scoreboarding and dependencies

Because `send` is asynchronous, something must ensure you don't read the
destination before the data arrives.

On Xe (Gen12 onward), **software scoreboarding** is used: the compiler
inserts dependency information as instruction annotations, and the hardware
enforces the stalls. You'll see tokens in the disassembly — things like
`$0`, `$1`, with set and wait annotations.

This matters if you write assembly by hand: **you are responsible for the
dependency annotations.** Get them wrong and you read stale registers, and
the failure is timing-dependent and horrible to debug.

This is the strongest argument for the Lesson 09 approach of editing
compiler output rather than writing from scratch — the compiler has already
computed the scoreboard tokens, and small edits often preserve them.

Earlier generations used hardware scoreboarding with less software
involvement, so material written for Gen9 or Gen11 won't match what you
see. Another reason to read your own compiler's output rather than trusting
documentation aimed at a different generation.

## 6. Reading memory access in real output

```c
__kernel void copy(__global float *dst, __global const float *src) {
    int i = get_global_id(0);
    dst[i] = src[i];
}
```

Disassemble it. You should find:

1. Address computation from `r0`'s payload and the kernel arguments.
2. A `send` with a scattered or block read descriptor, destination holding
   the loaded values.
3. Scoreboard annotation on the consuming instruction.
4. A `send` with a write descriptor.
5. `send ... {EOT}`.

Then compile a deliberately uncoalesced version (`src[i * 16]`) and diff.
The message type or the address payload construction should change
visibly — that difference is the assembly-level view of Lesson 03's
coalescing measurements.

## 7. Local memory

SLM access uses dataport messages with a different surface. In OpenCL:

```c
__local float tile[256];
tile[get_local_id(0)] = value;
barrier(CLK_LOCAL_MEM_FENCE);
```

The barrier itself is a message — to the message gateway — that signals
thread arrival and waits for the group.

Bank conflicts (Lesson 03's `TILE + 1` padding) happen inside the SLM
subsystem, so they don't appear as extra instructions. **You cannot see a
bank conflict in the assembly.** It shows up only as time. That's worth
knowing: not every performance problem is visible in the instruction
stream, and this is a case where measurement is the only diagnostic.

## Exercises

**8.1 — Anatomy of a copy.** Disassemble the copy kernel. Annotate every
instruction. Identify the two sends, their descriptors, and the scoreboard
tokens.

**8.2 — Coalesced vs scattered in assembly.** Compile `dst[i] = src[i]`
and `dst[i] = src[i * 16]`. Diff the disassembly. Describe precisely what
changed. Then relate it to the bandwidth numbers you measured in Lesson 03
exercise 3.1.

**8.3 — Count the sends.** For five kernels of increasing complexity, count
sends and compare against the number of memory operations in the source.
Where they differ, explain why — spills, constant loads, and address
computation all add sends you didn't write.

**8.4 — Contract: block reads.** Rewrite a kernel to use
`intel_sub_group_block_read4` instead of ordinary indexing. Confirm in the
assembly that the message type changed. Measure both. Report the speedup
and whether the compiler had already been emitting block reads.

**8.5 — Find a spill.** Take the register-pressure kernel from Lesson 05
exercise 5.4. Identify the scratch-space sends. Count them. Compute how
much extra memory traffic the spilling causes per work-item.

**8.6 — Atomics.** Compile a kernel using `atomic_add` on global memory and
one using it on local memory. Compare the messages. Measure both, and
relate the difference to Lesson 03's histogram exercise.

**8.7 — Scoreboard tokens.** Take a compiler-generated kernel and
deliberately move a consuming instruction earlier, before its send's data
could have arrived, without updating the annotation. Round-trip it through
IGA. **Do not run it yet** — predict what would happen, then read Lesson
09's safety notes before trying.

**8.8 — The invisible bank conflict.** Take the tiled transpose from Lesson
03 with and without the `+1` padding. Diff the assembly. Confirm they are
essentially identical. Then show the timing difference. Write a short note
on what this implies for optimizing from disassembly alone.

**8.9 — Sampler as a load path.** Read a buffer through an `image2d_t` with
a sampler instead of as a plain buffer. Compare the messages and the
performance. The sampler has its own cache and does interpolation in
hardware — find a case where it wins.
