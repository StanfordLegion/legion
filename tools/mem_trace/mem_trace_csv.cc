/* Copyright 2026 Stanford University, NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// g++ -o mem_trace_csv mem_trace_csv.cc -O3

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <unistd.h>

#include "mem_trace.h"
#include "backtrace_record.h"

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

typedef void *KEY;

struct MapEntry {
    uintptr_t start;
    uintptr_t end;
    uintptr_t file_offset;
    std::string path;
};

struct SymLine {
    std::string function;
    std::string file;
    int         lineno;
};

// An address can resolve to multiple (function, file:line) pairs when the
// underlying PC is inside code that was inlined; the chain is ordered
// innermost/most-specific frame first, enclosing (outer) frames after.
typedef std::vector<SymLine> SymLineChain;

// ---------------------------------------------------------------------------
// Maps file parsing
// ---------------------------------------------------------------------------

static std::vector<MapEntry> parse_maps(const char *maps_path)
{
    std::vector<MapEntry> entries;
    FILE *f = fopen(maps_path, "r");
    if (!f) {
        fprintf(stderr, "Warning: cannot open maps file %s\n", maps_path);
        return entries;
    }
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        uintptr_t start, end, offset;
        char perms[8], dev[16], path[1024];
        unsigned long inode;
        path[0] = '\0';
        int n = sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %7s %" SCNxPTR " %15s %lu %1023[^\n]",
                       &start, &end, perms, &offset, dev, &inode, path);
        if (n >= 4) {
            char *p = path;
            while (*p == ' ') p++;
            MapEntry e;
            e.start       = start;
            e.end         = end;
            e.file_offset = offset;
            e.path        = p;
            entries.push_back(e);
        }
    }
    fclose(f);
    return entries;
}

static const MapEntry *find_mapping(const std::vector<MapEntry> &maps, uintptr_t pc)
{
    for (const auto &e : maps)
        if (pc >= e.start && pc < e.end)
            return &e;
    return nullptr;
}

// ---------------------------------------------------------------------------
// Symbolization via addr2line
// ---------------------------------------------------------------------------

static uintptr_t elf_va(uintptr_t pc, const MapEntry &m)
{
    return pc - m.start + m.file_offset;
}

static bool is_pie(const std::string &path)
{
    static std::unordered_map<std::string, bool> cache;
    auto it = cache.find(path);
    if (it != cache.end())
        return it->second;

    bool result = true;
    FILE *f = fopen(path.c_str(), "rb");
    if (f) {
        if (fseek(f, 16, SEEK_SET) == 0) {
            uint16_t e_type = 0;
            if (fread(&e_type, sizeof(e_type), 1, f) == 1)
                result = (e_type != 2);  // ET_EXEC == 2 => non-PIE
        }
        fclose(f);
    }
    cache[path] = result;
    return result;
}

static uintptr_t addr2line_addr(uintptr_t pc, const MapEntry &m)
{
    if (!is_pie(m.path))
        return pc;
    return elf_va(pc, m);
}

// Reads one logical line from `pipe`, growing an std::string as needed so
// that arbitrarily long lines (e.g. deeply-templated demangled C++ names)
// are never silently truncated or split across two "lines". Strips the
// trailing '\n' if present. Returns false only when there is no more data
// at all (true EOF with nothing read).
static bool read_full_line(FILE *pipe, std::string &out)
{
    out.clear();
    char buf[4096];
    bool got_any = false;
    while (true) {
        if (!fgets(buf, sizeof(buf), pipe))
            return got_any;
        got_any = true;
        size_t len = strlen(buf);
        out.append(buf, len);
        if (len > 0 && buf[len - 1] == '\n') {
            out.pop_back();
            return true;
        }
        // No newline yet (either the 4096-byte chunk was full, or we hit
        // EOF without a trailing newline on the very last line) — loop to
        // pull in the rest of the line.
    }
}

// Runs `addr2line -e <binary> -f -C -a -i` over all of `addrs` (fed via a
// temp file on stdin) and parses the output into one SymLineChain per input
// address, in the same order as `addrs`. With `-a`, addr2line echoes each
// input address back as its own "0x..." marker line immediately before the
// function/file-line output for that address; with `-i` an address whose PC
// resolves through inlined calls produces MULTIPLE (function, file:line)
// pairs for that single address (innermost/most-specific frame first,
// enclosing frames after) but the "0x..." marker is only emitted once, right
// before the first pair. We resync on those marker lines rather than
// assuming a fixed 2-line stride per address, and use read_full_line() so no
// line — however long — is ever truncated or desynchronized.
static std::vector<SymLineChain> addr2line_batch(const std::string &binary,
                                                   const std::vector<uintptr_t> &addrs)
{
    std::vector<SymLineChain> results(addrs.size(),
                                       SymLineChain(1, SymLine{"??", "??", 0}));
    if (addrs.empty()) return results;

    char tmpname[] = "/tmp/mem_trace_addrs_XXXXXX";
    int tmpfd = mkstemp(tmpname);
    if (tmpfd < 0) return results;
    {
        FILE *tmp = fdopen(tmpfd, "w");
        for (uintptr_t a : addrs)
            fprintf(tmp, "0x%" PRIxPTR "\n", a);
        fclose(tmp);
    }

    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
             "addr2line -e '%s' -f -C -a -i < '%s' 2>/dev/null",
             binary.c_str(), tmpname);

    FILE *pipe = popen(cmd, "r");
    if (!pipe) { unlink(tmpname); return results; }

    // One-line lookahead buffer so we can peek at the next line to decide
    // whether we've reached the next address's marker line without
    // consuming it.
    std::string peeked;
    bool has_peeked = false;

    auto next_line = [&](std::string &out) -> bool {
        if (has_peeked) { out = peeked; has_peeked = false; return true; }
        return read_full_line(pipe, out);
    };
    auto peek_line = [&](std::string &out) -> bool {
        if (has_peeked) { out = peeked; return true; }
        if (read_full_line(pipe, peeked)) { has_peeked = true; out = peeked; return true; }
        return false;
    };
    auto is_addr_marker = [](const std::string &s) {
        return s.size() >= 2 && s[0] == '0' && s[1] == 'x';
    };

    size_t idx = 0;
    while (idx < addrs.size()) {
        std::string addr_line;
        if (!next_line(addr_line)) break;          // EOF, no more output at all
        if (!is_addr_marker(addr_line)) continue;   // unexpected/garbage line; resync

        SymLineChain chain;
        while (true) {
            std::string func_line;
            if (!next_line(func_line)) break;       // EOF mid-chain

            if (is_addr_marker(func_line)) {
                // This is actually the marker for the NEXT address; push it
                // back so the outer loop picks it up next iteration.
                has_peeked = true;
                peeked     = func_line;
                break;
            }

            std::string loc_line;
            if (!next_line(loc_line)) break;        // malformed/EOF; keep what we have

            SymLine s;
            s.function = func_line;
            size_t colon = loc_line.rfind(':');
            if (colon != std::string::npos) {
                s.file   = loc_line.substr(0, colon);
                s.lineno = atoi(loc_line.c_str() + colon + 1);
            } else {
                s.file   = loc_line;
                s.lineno = 0;
            }
            chain.push_back(s);

            // If the next line is the following address's marker (or EOF),
            // this address's inline chain is complete; otherwise loop for
            // the next (function, file:line) pair in the same chain.
            std::string peek_val;
            if (!peek_line(peek_val) || is_addr_marker(peek_val))
                break;
        }

        if (chain.empty())
            chain.push_back(SymLine{"??", "??", 0});

        results[idx++] = chain;
    }

    pclose(pipe);
    unlink(tmpname);
    return results;
}

// Two-phase symbolization:
//   Phase 1 — scan all records, collect unique adjusted PCs per DSO.
//   Phase 2 — run addr2line ONCE per DSO for all its unique addresses.
// Returns cache: path -> (adjusted_addr -> SymLineChain), where a
// SymLineChain holds one or more SymLines (innermost-first) for addresses
// that resolve through inlined call frames.
typedef std::unordered_map<std::string,
            std::unordered_map<uintptr_t, SymLineChain>> SymCache;

static SymCache build_sym_cache(
    const std::unordered_map<uintptr_t, BacktraceRecord> &bt_map,
    const std::vector<MapEntry> &maps)
{
    // Phase 1: collect unique adjusted addresses per DSO
    std::map<std::string, std::set<uintptr_t>> unique_addrs;
    for (const auto &kv : bt_map) {
        const BacktraceRecord &rec = kv.second;
        for (uint32_t i = 0; i < rec.depth; i++) {
            uintptr_t pc = rec.pcs[i];
            uintptr_t lookup_pc = (i > 0) ? pc - 1 : pc;
            const MapEntry *m = find_mapping(maps, lookup_pc);
            if (!m || m->path.empty() || m->path[0] == '[') continue;
            unique_addrs[m->path].insert(addr2line_addr(lookup_pc, *m));
        }
    }

    // Phase 2: one addr2line call per DSO
    SymCache cache;
    size_t dso_idx = 0, total = unique_addrs.size();
    for (auto &kv : unique_addrs) {
        const std::string &path = kv.first;
        std::vector<uintptr_t> addrs(kv.second.begin(), kv.second.end());
        fprintf(stderr, "  [%zu/%zu] addr2line %s (%zu addrs)\n",
                ++dso_idx, total, path.c_str(), addrs.size());
        std::vector<SymLineChain> syms = addr2line_batch(path, addrs);
        auto &dso_cache = cache[path];
        for (size_t j = 0; j < addrs.size(); j++)
            dso_cache[addrs[j]] = syms[j];
    }
    return cache;
}

static void symbolize_bt(const BacktraceRecord &rec,
                         const std::vector<MapEntry> &maps,
                         const SymCache &sym_cache,
                         FILE *out)
{
    fprintf(out, "hash: %" PRIuPTR "\n", rec.hash);
    for (uint32_t i = 0; i < rec.depth; i++) {
        uintptr_t pc = rec.pcs[i];
        uintptr_t lookup_pc = (i > 0) ? pc - 1 : pc;
        const MapEntry *m = find_mapping(maps, lookup_pc);
        if (!m || m->path.empty() || m->path[0] == '[') {
            fprintf(out, "  ??:0 ?? [0x%" PRIxPTR "]\n", pc);
            continue;
        }
        uintptr_t adj = addr2line_addr(lookup_pc, *m);
        auto it = sym_cache.find(m->path);
        if (it != sym_cache.end()) {
            auto sit = it->second.find(adj);
            if (sit != it->second.end()) {
                const SymLineChain &chain = sit->second;
                for (const SymLine &s : chain)
                    fprintf(out, "  %s:%d %s\n", s.file.c_str(), s.lineno, s.function.c_str());
                continue;
            }
        }
        fprintf(out, "  ??:0 ?? [0x%" PRIxPTR "]\n", pc);
    }
    fprintf(out, "\n");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s -i <events.bin> -o <output.csv>\n"
        "          [-b <backtrace.raw>]  (may be repeated)\n"
        "          [-m <maps.txt>]\n"
        "          [-t <resolved.txt>]\n"
        "          [-H <hash_file>]      (only symbolize these hashes; one per line)\n"
        "          [-v]\n",
        prog);
}

int main(int argc, char *argv[])
{
    if (argc < 4) { usage(argv[0]); return 1; }

    const char              *in_path   = nullptr;
    const char              *out_path  = nullptr;
    std::vector<const char*> bt_paths;
    const char              *maps_path  = nullptr;
    const char              *trace_path = nullptr;
    const char              *hash_file  = nullptr;
    int verbose = 0;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "-i") && i+1 < argc) in_path    = argv[++i];
        else if (!strcmp(argv[i], "-o") && i+1 < argc) out_path   = argv[++i];
        else if (!strcmp(argv[i], "-b") && i+1 < argc) bt_paths.push_back(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i+1 < argc) maps_path  = argv[++i];
        else if (!strcmp(argv[i], "-t") && i+1 < argc) trace_path = argv[++i];
        else if (!strcmp(argv[i], "-H") && i+1 < argc) hash_file  = argv[++i];
        else if (!strcmp(argv[i], "-v"))                verbose    = 1;
    }

    if (!in_path || !out_path) { usage(argv[0]); return 1; }

    static_assert(sizeof(size_t) == sizeof(uintptr_t),
                  "size_t and uintptr_t must be the same size");
    static_assert(sizeof(BacktraceRecord) == 512,
                  "BacktraceRecord must be exactly 512 bytes");

    // -----------------------------------------------------------------------
    // Step 1: Convert binary events to CSV (unchanged behaviour)
    // -----------------------------------------------------------------------
    FILE *fin  = fopen(in_path,  "rb");
    FILE *fout = fopen(out_path, "w");
    if (!fin)  { fprintf(stderr, "Cannot open input: %s\n",  in_path);  return 1; }
    if (!fout) { fprintf(stderr, "Cannot open output: %s\n", out_path); return 1; }

    fprintf(fout, "start,stop,type,size,addr,hash\n");

    std::map<KEY, Alloc> allocations;

    Alloc alloc;
    while (fread(&alloc, sizeof(alloc), 1, fin) == 1) {
        if (alloc.kind == AllocKind::FREE_KIND || alloc.kind == AllocKind::MUNMAP_KIND) {
            auto it = allocations.find(alloc.ptr);
            if (it == allocations.end()) {
                if (verbose)
                    fprintf(stderr, "DANGLING POINTER: %p\n", alloc.ptr);
            } else {
                Alloc &a = it->second;
                fprintf(fout, "%f,%f,%d,%zu,%p,%zu\n",
                        a.time, alloc.time, a.kind, a.size, a.ptr, a.hash);
                allocations.erase(it);
            }
        } else {
            allocations[alloc.ptr] = alloc;
        }
    }

    for (auto &kv : allocations) {
        const Alloc &a = kv.second;
        fprintf(fout, "%f,nan,%d,%zu,%p,%zu\n",
                a.time, a.kind, a.size, kv.first, a.hash);
    }

    fclose(fin);
    fclose(fout);

    // -----------------------------------------------------------------------
    // Step 2: Symbolize backtraces (only when -b, -m, and -t are all given)
    // -----------------------------------------------------------------------
    if (!bt_paths.empty() && maps_path && trace_path) {
        // Optional hash filter: only symbolize the listed hashes
        std::unordered_set<uintptr_t> hash_filter;
        bool use_filter = false;
        if (hash_file) {
            FILE *hf = fopen(hash_file, "r");
            if (!hf) {
                fprintf(stderr, "Cannot open hash file: %s\n", hash_file);
                return 1;
            }
            char line[64];
            while (fgets(line, sizeof(line), hf)) {
                uintptr_t h = (uintptr_t)strtoull(line, nullptr, 10);
                if (h) hash_filter.insert(h);
            }
            fclose(hf);
            use_filter = true;
            fprintf(stderr, "Hash filter loaded: %zu hashes\n", hash_filter.size());
        }

        std::unordered_map<uintptr_t, BacktraceRecord> bt_map;
        for (const char *bt_path : bt_paths) {
            FILE *bf = fopen(bt_path, "rb");
            if (!bf) {
                fprintf(stderr, "Warning: cannot open backtrace file %s\n", bt_path);
                continue;
            }
            BacktraceRecord rec;
            while (fread(&rec, sizeof(rec), 1, bf) == 1) {
                if (use_filter && !hash_filter.count(rec.hash)) continue;
                if (bt_map.find(rec.hash) == bt_map.end())
                    bt_map[rec.hash] = rec;
            }
            fclose(bf);
        }

        std::vector<MapEntry> maps = parse_maps(maps_path);

        fprintf(stderr, "Building symbol cache for %zu unique backtraces...\n",
                bt_map.size());
        SymCache sym_cache = build_sym_cache(bt_map, maps);
        fprintf(stderr, "Symbol cache built (%zu DSOs resolved).\n",
                sym_cache.size());

        FILE *tf = fopen(trace_path, "w");
        if (!tf) {
            fprintf(stderr, "Cannot open trace output: %s\n", trace_path);
            return 1;
        }
        for (auto &kv : bt_map)
            symbolize_bt(kv.second, maps, sym_cache, tf);
        fclose(tf);

        fprintf(stderr, "Symbolized %zu unique backtraces -> %s\n",
                bt_map.size(), trace_path);
    }

    return 0;
}
