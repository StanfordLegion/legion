#!/usr/bin/env python3
"""Join mem_trace_peak snapshots with symbolized backtraces.

  mem_trace_report.py peak.txt resolved.txt [-n frames] [-s snapshot_index]

Prints, for each top site in the chosen snapshot, its live bytes, live block
count, and a condensed call stack (allocator and std:: frames are dropped).
"""
import argparse
import re

SKIP = re.compile(r"mem_trace\.cc|malloc|operator new|__gnu_cxx|std::|"
                  r"new_allocator|alloc_traits|stl_|\?\?:0 \?\?|"
                  r"legion_malloc|LegionAllocator|AutoLock")


def parse_resolved(path):
    stacks, cur = {}, None
    with open(path) as f:
        for line in f:
            if line.startswith("hash: "):
                cur = int(line.split()[1])
                stacks[cur] = []
            elif cur is not None and line.strip():
                stacks[cur].append(line.strip())
    return stacks


def parse_peak(path):
    snaps, cur = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("snapshot"):
                parts = line.split()
                cur = (float(parts[1]), int(parts[2].split("=")[1]), [])
                snaps.append(cur)
            elif line.startswith("  ") and cur is not None:
                b, c, h = line.split()
                cur[2].append((int(b), int(c), int(h)))
    return snaps


def short(frame):
    # "file:line function(args)" -> "function @ file:line" with args trimmed
    m = re.match(r"(\S+) (.*)", frame)
    if not m:
        return frame
    loc, fn = m.groups()
    fn = re.sub(r"\(.*\)( const)?$", "", fn)
    loc = loc.split("/")[-1]
    return f"{fn} @ {loc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("peak")
    ap.add_argument("resolved")
    ap.add_argument("-n", type=int, default=6, help="frames per stack")
    ap.add_argument("-s", type=int, default=0, help="snapshot index")
    ap.add_argument("-k", type=int, default=25, help="sites to print")
    args = ap.parse_args()
    stacks = parse_resolved(args.resolved)
    snaps = parse_peak(args.peak)
    t, total, sites = snaps[args.s]
    print(f"snapshot t={t:.1f}s total live={total/1e9:.2f} GB")
    for b, c, h in sites[:args.k]:
        frames = [f for f in stacks.get(h, []) if not SKIP.search(f)]
        print(f"{b/1e9:8.3f} GB {c:9d} blocks  hash {h}")
        for f in frames[:args.n]:
            print("      " + short(f))


if __name__ == "__main__":
    main()
