---
name: mem-trace
description: >
  Trace, symbolize, and analyze heap/mmap memory activity of any native
  program (e.g. Legion/Realm apps) using the LD_PRELOAD mem_trace interposer
  and the mem_trace_csv post-processor. Use when hunting memory leaks,
  growth, or oversized allocations, or when the user mentions mem_trace,
  mem_trace.so, mem_trace.csv, backtrace_*.raw, or maps_*.txt.
---

# mem_trace

`mem_trace` is an `LD_PRELOAD` shared library that interposes on the C
allocation functions (`malloc`, `calloc`, `realloc`, `memalign`,
`posix_memalign`, `valloc`, `aligned_alloc`, `reallocarray`, `pvalloc`, `free`,
and optionally `mmap`/`munmap`/`mremap`). For every allocation it records a
timestamped event plus a de-duplicated call-stack, and dumps a snapshot of the
process address map. `mem_trace_csv` then turns those raw binary logs into a
CSV of paired allocate/free lifetimes and (optionally) symbolizes each call
stack offline with `addr2line`.

The two-file split matters: **the runtime is deliberately dumb and fast** (it
only writes raw PCs + a `/proc/self/maps` snapshot), and **all symbolization
happens offline** so tracing overhead stays low and you can symbolize on a
different machine/build as long as you keep the binaries.

## Files in this directory

- `mem_trace.cc` — the interposer, built into `mem_trace.so`.
- `mem_trace.h` — `enum AllocKind` and the fixed `Alloc` event struct shared by
  both tools.
- `backtrace_record.h` — the fixed 512-byte `BacktraceRecord` (hash + up to 62
  PCs) written to the `.raw` file.
- `mem_trace_csv.cc` — the offline post-processor, built into `mem_trace_csv`.
- `Makefile` — builds both targets.
- `faults.{cc,h}` — separate fault-handling helper (not part of the trace flow).

## Build

```sh
make            # builds mem_trace.so and mem_trace_csv
```

The default `mem_trace.so` writes **binary** event logs (`.bin`) and does
**not** trace `mmap`. Two compile-time switches change that:

- `-DCSV` — make `mem_trace.so` write CSV events directly instead of `.bin`
  (skips the need for the binary→CSV conversion step, but you lose the
  allocate/free pairing that `mem_trace_csv` does).
- `-DTRACE_MMAP` — also interpose `mmap`/`munmap`/`mremap` (anonymous mappings
  only). Needed to catch large `mmap`-backed allocations (Realm instances,
  arena allocators, etc.).

To enable mmap tracing, build the `.so` manually (the Makefile rule is the
baseline to copy):

```sh
g++ -shared -fPIC -DTRACE_MMAP -o mem_trace.so mem_trace.cc -lpthread -ldl -rdynamic -O3
g++ -o mem_trace_csv mem_trace_csv.cc -O3
```

`-rdynamic` on the traced program (and here on the `.so`) improves symbol
quality. For best results the **traced binary should be built with `-g`** and
not stripped, so `addr2line` can recover file:line.

## Step 1 — Collect a trace

Run the target program with the library preloaded:

```sh
LD_PRELOAD=/abs/path/to/mem_trace.so ./your_program [args...]
```

This drops three files **in the current working directory**, named per node and
pid (`%s` = `uname` nodename, `%d` = pid):

- `mem_trace_<node>_<pid>.bin` — raw allocation/free events (or `.csv` if built
  with `-DCSV`).
- `backtrace_<node>_<pid>.raw` — unique call stacks, one 512-byte
  `BacktraceRecord` each, keyed by a stack `hash`.
- `maps_<node>_<pid>.txt` — a copy of `/proc/self/maps` captured at startup, so
  PCs can be mapped back to DSOs offline.

Notes and gotchas:
- Every event carries a `hash` linking it to its stack in the `.raw` file. Only
  the *first* occurrence of a given stack is written to `.raw` (dedup by hash).
- `SKIP_COUNT` in `mem_trace.cc` (default `0`) lets you skip the first N
  alloc/free calls before logging starts — bump it to ignore startup noise.
- Under MPI / multi-rank / multi-process runs you get one set of files **per
  pid**. Keep them together; you can feed multiple `.raw` files to the
  post-processor with repeated `-b`.
- Keep the exact program binary and shared libraries around — offline
  symbolization reads them via the paths recorded in `maps_*.txt`.

## Step 2 — Post-process to CSV (+ optional symbolization)

Convert the binary events into a lifetime CSV:

```sh
./mem_trace_csv -i mem_trace_<node>_<pid>.bin -o mem_trace.csv
```

To also symbolize the call stacks, pass the backtrace, maps, and a trace output
path. All three of `-b`, `-m`, `-t` must be present for symbolization to run:

```sh
./mem_trace_csv \
  -i mem_trace_<node>_<pid>.bin \
  -o mem_trace.csv \
  -b backtrace_<node>_<pid>.raw \
  -m maps_<node>_<pid>.txt \
  -t resolved_backtraces.txt \
  -v
```

Flags:
- `-i <events.bin>` — required input event log.
- `-o <output.csv>` — required lifetime CSV output.
- `-b <backtrace.raw>` — backtrace records; **may be repeated** to merge
  multiple ranks/pids.
- `-m <maps.txt>` — the address-map snapshot, for PC→DSO resolution.
- `-t <resolved.txt>` — where symbolized stacks are written.
- `-H <hash_file>` — only symbolize the stack hashes listed in this file (one
  decimal hash per line). Huge speed-up when you only care about a few leak
  sites (see the workflow below).
- `-v` — verbose; also warns about DANGLING POINTER frees (a free with no
  matching prior allocation).

Symbolization is two-phase and calls `addr2line` **once per DSO** over all its
unique addresses (with `-f -C -a -i`, so inlined frames expand into multiple
`file:line function` lines, innermost first). It handles PIE vs non-PIE (ET_EXEC)
binaries automatically.

## Understanding `mem_trace.csv`

Header: `start,stop,type,size,addr,hash`

- `start` — elapsed seconds (from program start) when the block was allocated.
- `stop` — elapsed seconds when it was freed, **or `nan` if it was never
  freed** → these `nan` rows are your **leaks / still-live allocations** at
  exit.
- `type` — the `AllocKind` integer of the *allocating* call:

  | value | kind |
  |-------|------|
  | 1 | malloc |
  | 2 | calloc |
  | 3 | realloc |
  | 4 | memalign |
  | 5 | posix_memalign |
  | 6 | valloc |
  | 7 | free |
  | 8 | mmap |
  | 9 | munmap |
  | 10 | aligned_alloc |
  | 11 | reallocarray |
  | 12 | pvalloc |
  | 13 | mremap |

  (In `mem_trace.csv` you mostly see the allocation kinds; `free`/`munmap`
  events are consumed to compute `stop` and don't appear as their own rows.)
- `size` — bytes requested (for `calloc`/`reallocarray`, `nmemb * size`).
- `addr` — the returned pointer.
- `hash` — key into the symbolized backtrace file; join on this to get the
  call stack that made the allocation.

Note: the *raw* per-event CSV emitted when `mem_trace.so` is built with
`-DCSV` has a different schema — `time,type,size,pointer,hash` — with one row
per event and no allocate/free pairing. The paired `start,stop,...` schema
above is what `mem_trace_csv` produces.

## `resolved_backtraces.txt` format

One block per unique stack:

```
hash: 12345678901234567890
  path/to/file.cc:123 SomeNamespace::some_function(args)
  path/to/other.cc:45 caller_function()
  ...

```

Match a CSV row's `hash` column to the `hash:` line here to see exactly where
that allocation came from. `??:0 ??` frames mean the PC couldn't be resolved
(missing symbols, stripped binary, or a `[heap]`/`[stack]`/anon mapping).

## Common analysis recipes

Find leaks (never-freed blocks), largest first:

```sh
awk -F, 'NR>1 && $2=="nan"' mem_trace.csv \
  | sort -t, -k4 -nr | head -20
```

Total bytes still live at exit:

```sh
awk -F, 'NR>1 && $2=="nan"{s+=$4} END{print s}' mem_trace.csv
```

Group leaked bytes by allocation site (`hash`) to find the worst offender:

```sh
awk -F, 'NR>1 && $2=="nan"{b[$6]+=$4; n[$6]++}
         END{for(h in b) print b[h], n[h], h}' mem_trace.csv \
  | sort -nr | head
```

Then symbolize only those top hashes cheaply:

```sh
awk -F, 'NR>1 && $2=="nan"{b[$6]+=$4} END{for(h in b) print b[h], h}' \
  mem_trace.csv | sort -nr | head | awk '{print $2}' > hot_hashes.txt

./mem_trace_csv -i mem_trace_<node>_<pid>.bin -o /dev/null \
  -b backtrace_<node>_<pid>.raw -m maps_<node>_<pid>.txt \
  -t hot_resolved.txt -H hot_hashes.txt
```

Look up one stack in the resolved file:

```sh
grep -A40 "^hash: <HASH>" resolved_backtraces.txt
```

## Practical tips

- Trace, symbolize, and analyze with binaries built from the **same** source;
  a mismatch gives wrong or `??` file:line.
- Tracing is global — it captures allocations from the whole process including
  runtime/libc. Use the `hash` grouping + `-H` filter to zero in on your code.
- The interposer is reentrancy-guarded (its own bookkeeping allocations are not
  traced), so you won't see recursive noise from the tracer itself.
- For very large runs, the `.bin` and `.raw` files can get big; the `.raw` is
  bounded by the number of *unique* stacks, not total events.
