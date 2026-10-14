// mem_trace_peak: replay a mem_trace .bin event log and report which
// allocation sites (backtrace hashes) hold the most live bytes, either at
// the moment of peak total live bytes or at user-specified times.
//
// Usage:
//   mem_trace_peak -i mem_trace_<node>_<pid>.bin [-T t1,t2,...] [-k top]
//                  [-H hot_hashes.txt] [-s timeline_step_seconds]
//
// Output (stdout):
//   timeline lines:  "timeline <t> <live_bytes>"
//   per snapshot:    "snapshot <t> total=<bytes>" followed by
//                    "  <live_bytes> <live_count> <hash>" for the top sites
// -H writes the union of the top hashes (one per line, decimal) so they can
// be symbolized with: mem_trace_csv -i empty.bin -o /dev/null -b ... -m ...
//                       -t resolved.txt -H hot_hashes.txt

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "mem_trace.h"

struct Live { size_t size; uintptr_t hash; };
struct Site { int64_t bytes = 0; int64_t count = 0; };

static bool is_free(AllocKind k)
{
  return k == AllocKind::FREE_KIND || k == AllocKind::MUNMAP_KIND;
}

static void snapshot(const std::unordered_map<uintptr_t, Site> &sites,
                     double t, int64_t total, int top,
                     std::set<uintptr_t> &hot)
{
  std::vector<std::pair<int64_t, uintptr_t>> order;
  order.reserve(sites.size());
  for (auto &kv : sites)
    if (kv.second.bytes > 0) order.emplace_back(kv.second.bytes, kv.first);
  std::sort(order.rbegin(), order.rend());
  printf("snapshot %.1f total=%lld\n", t, (long long)total);
  for (int i = 0; i < top && i < (int)order.size(); i++) {
    const Site &s = sites.at(order[i].second);
    printf("  %lld %lld %zu\n", (long long)s.bytes, (long long)s.count,
           (size_t)order[i].second);
    hot.insert(order[i].second);
  }
}

int main(int argc, char **argv)
{
  const char *in_path = nullptr, *hot_path = nullptr;
  std::vector<double> times;
  int top = 40;
  double step = 5.0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
    else if (!strcmp(argv[i], "-k") && i + 1 < argc) top = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-H") && i + 1 < argc) hot_path = argv[++i];
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) step = atof(argv[++i]);
    else if (!strcmp(argv[i], "-T") && i + 1 < argc) {
      char *p = argv[++i];
      while (*p) {
        char *end;
        times.push_back(strtod(p, &end));
        if (end == p) break;
        p = (*end == ',') ? end + 1 : end;
      }
    }
  }
  if (in_path == nullptr) {
    fprintf(stderr, "usage: %s -i trace.bin [-T t1,t2] [-k top] "
            "[-H hot.txt] [-s step]\n", argv[0]);
    return 1;
  }
  std::sort(times.begin(), times.end());

  // Pass 1: timeline and peak (unless explicit times were given).
  FILE *f = fopen(in_path, "rb");
  if (!f) { perror(in_path); return 1; }
  std::unordered_map<void *, Live> live;
  live.reserve(1 << 24);
  std::vector<Alloc> buf(1 << 16);
  int64_t total = 0, peak = 0;
  double peak_time = 0, next_tl = 0, last_t = 0;
  size_t n;
  while ((n = fread(buf.data(), sizeof(Alloc), buf.size(), f)) > 0) {
    for (size_t i = 0; i < n; i++) {
      const Alloc &a = buf[i];
      if (is_free(a.kind)) {
        auto it = live.find(a.ptr);
        if (it != live.end()) { total -= it->second.size; live.erase(it); }
      } else {
        auto it = live.find(a.ptr);
        if (it != live.end()) total -= it->second.size;  // missed free
        live[a.ptr] = Live{a.size, a.hash};
        total += a.size;
        if (total > peak) { peak = total; peak_time = a.time; }
      }
      last_t = a.time;
      if (a.time >= next_tl) {
        printf("timeline %.1f %lld\n", a.time, (long long)total);
        next_tl = a.time + step;
      }
    }
  }
  printf("timeline %.1f %lld\n", last_t, (long long)total);
  printf("peak %.1f %lld\n", peak_time, (long long)peak);
  if (times.empty()) times.push_back(peak_time);
  times.push_back(1e30);  // also report what is live at the end

  // Pass 2: replay and take snapshots.
  rewind(f);
  live.clear();
  std::unordered_map<uintptr_t, Site> sites;
  std::set<uintptr_t> hot;
  total = 0;
  size_t ti = 0;
  while (ti < times.size() &&
         (n = fread(buf.data(), sizeof(Alloc), buf.size(), f)) > 0) {
    for (size_t i = 0; i < n; i++) {
      const Alloc &a = buf[i];
      while (ti < times.size() && a.time > times[ti]) {
        snapshot(sites, times[ti], total, top, hot);
        ti++;
      }
      if (is_free(a.kind)) {
        auto it = live.find(a.ptr);
        if (it != live.end()) {
          Site &s = sites[it->second.hash];
          s.bytes -= it->second.size; s.count--;
          total -= it->second.size;
          live.erase(it);
        }
      } else {
        auto it = live.find(a.ptr);
        if (it != live.end()) {
          Site &s = sites[it->second.hash];
          s.bytes -= it->second.size; s.count--;
          total -= it->second.size;
        }
        live[a.ptr] = Live{a.size, a.hash};
        Site &s = sites[a.hash];
        s.bytes += a.size; s.count++;
        total += a.size;
      }
    }
  }
  for (; ti < times.size(); ti++)
    snapshot(sites, times[ti] > 1e29 ? last_t : times[ti], total, top, hot);
  fclose(f);

  if (hot_path) {
    FILE *h = fopen(hot_path, "w");
    for (uintptr_t x : hot) fprintf(h, "%zu\n", (size_t)x);
    fclose(h);
  }
  return 0;
}
