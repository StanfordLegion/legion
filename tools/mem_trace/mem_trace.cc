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

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/utsname.h>
#include <time.h>
#include <stdarg.h>
// This is a modifed version of the code originally from:
//
// http://stackoverflow.com/a/10008252/379568
//
// improved by:
//
// https://github.com/jtolio/malloc_instrumentation
//
// and then further updated for use here.
//
// This LD_PRELOAD library instruments malloc, calloc, realloc, memalign,
// valloc, posix_memalign, and free by outputting all calls to a logfile
// that can then be parsed by mem_trace_csv.
//
// Backtraces are written as fixed-size binary BacktraceRecord structs to a
// separate .raw file. A /proc/self/maps snapshot is written at startup so
// that addr2line can be applied offline.
//

// Build with:
// g++ -shared -fPIC -o mem_trace.so mem_trace.cc -lpthread -ldl -rdynamic -O3

// Use this to determine how many alloc/free calls you want to
// skip before logging is started
#define SKIP_COUNT 0

// Output file paths — %s = nodename, %d = pid
// The directory comes from MEM_TRACE_DIR (default ".").
#ifdef CSV
#define LOGFILE_FORMAT "%s/mem_trace_%s_%d.csv"
#else
#define LOGFILE_FORMAT "%s/mem_trace_%s_%d.bin"
#endif
#define BACKTRACE_FILE_FORMAT "%s/backtrace_%s_%d.raw"
#define MAPS_FILE_FORMAT      "%s/maps_%s_%d.txt"

// Environment:
//   MEM_TRACE_DIR         output directory (default ".")
//   MEM_TRACE_RANKS       comma-separated SLURM_PROCID values to trace, or
//                         "all"; if unset every process is traced
//   MEM_TRACE_UNBUFFERED  set to 1 to write events unbuffered (slow, but
//                         nothing is lost if the process is SIGKILLed)

#include <sys/mman.h>
#include <sys/syscall.h>
#include <execinfo.h>
#include <unordered_set>
#include "mem_trace.h"
#include "backtrace_record.h"

static void* (*real_malloc)(size_t size);
static void* (*real_calloc)(size_t nmemb, size_t size);
static void* (*real_realloc)(void *ptr, size_t size);
static void* (*real_memalign)(size_t blocksize, size_t bytes);
static void* (*real_valloc)(size_t size);
static int   (*real_posix_memalign)(void** memptr, size_t alignment,
                          size_t size);
static void  (*real_free)(void *ptr);
static void* (*real_aligned_alloc)(size_t alignment, size_t size);
static void* (*real_reallocarray)(void *ptr, size_t nmemb, size_t size);
static void* (*real_pvalloc)(size_t size);
#ifdef TRACE_MMAP
static void* (*real_mmap)(void*, size_t, int, int, int, off_t) = NULL;
static int   (*real_munmap)(void*, size_t) = NULL;
static void* (*real_mremap)(void*, size_t, size_t, int, ...) = NULL;
static void* (*temp_mremap)(void*, size_t, size_t, int, ...);
#endif
static void* (*temp_malloc)(size_t size);
static void* (*temp_calloc)(size_t nmemb, size_t size);
static void* (*temp_realloc)(void *ptr, size_t size);
static void* (*temp_memalign)(size_t blocksize, size_t bytes);
static void* (*temp_valloc)(size_t size);
static int   (*temp_posix_memalign)(void** memptr, size_t alignment,
                                     size_t size);
static void  (*temp_free)(void *ptr);
static void* (*temp_aligned_alloc)(size_t alignment, size_t size);
static void* (*temp_reallocarray)(void *ptr, size_t nmemb, size_t size);
static void* (*temp_pvalloc)(size_t size);

pthread_mutex_t init_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t internal_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutexattr_t internal_mutex_attr;
int initializing = 0;
int initialized = 0;
int internal = 0;

char tmpbuf[1024];
unsigned long tmppos = 0;
unsigned long tmpallocs = 0;

size_t alloc_count = 0;
size_t print_count = 0;
size_t free_count = 0;
FILE *outfile = NULL;
static int bt_fd = -1;
static std::unordered_set<uintptr_t> *seen_hashes = NULL;
static struct timespec start_time;
static volatile int tracing_disabled = 0;
static char out_dir[1024] = ".";
static char out_buffer[1 << 22];

static int rank_selected(void)
{
    const char *ranks = getenv("MEM_TRACE_RANKS");
    if (ranks == NULL || ranks[0] == '\0' || strcmp(ranks, "all") == 0)
        return 1;
    const char *me = getenv("SLURM_PROCID");
    if (me == NULL) me = getenv("PMI_RANK");
    if (me == NULL) return 0;
    long r = atol(me);
    const char *p = ranks;
    while (*p) {
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v == r) return 1;
        p = (*end == ',') ? end + 1 : end;
    }
    return 0;
}

static float elapsed_time()
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (float)(now.tv_sec  - start_time.tv_sec)
         + (float)(now.tv_nsec - start_time.tv_nsec) * 1e-9f;
}

void* dummy_malloc(size_t size) {
    if (tmppos + size >= sizeof(tmpbuf)) exit(1);
    void *retptr = tmpbuf + tmppos;
    tmppos += size;
    ++tmpallocs;
    return retptr;
}

void* dummy_calloc(size_t nmemb, size_t size) {
    void *ptr = dummy_malloc(nmemb * size);
    unsigned int i = 0;
    for (; i < nmemb * size; ++i)
        *((char*)(ptr + i)) = '\0';
    return ptr;
}

void dummy_free(void *ptr) {
}

static pthread_mutex_t b_lock = PTHREAD_MUTEX_INITIALIZER;

static uintptr_t record_backtrace(size_t size)
{
    if (!initialized) return 0;

    void *raw[BT_MAX_FRAMES + 2];
    int count = backtrace(raw, BT_MAX_FRAMES + 2);
    int skip = 2;
    if (count <= skip) return 0;
    void **pcs = raw + skip;
    int depth = count - skip;

    uintptr_t hash = 0;
    for (int i = 0; i < depth; i++)
        hash = (hash * 0x10021u) ^ (uintptr_t)pcs[i];

    pthread_mutex_lock(&b_lock);
    if (seen_hashes->find(hash) == seen_hashes->end()) {
        BacktraceRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.hash  = hash;
        rec.depth = (uint32_t)depth;
        memcpy(rec.pcs, pcs, (size_t)depth * sizeof(uintptr_t));
        write(bt_fd, &rec, sizeof(rec));
        seen_hashes->insert(hash);
    }
    pthread_mutex_unlock(&b_lock);
    return hash;
}

static void dump_maps(void)
{
    struct utsname uts;
    uname(&uts);
    char path[1024];
    snprintf(path, sizeof(path), MAPS_FILE_FORMAT, out_dir, uts.nodename, getpid());
    int src = open("/proc/self/maps", O_RDONLY);
    int dst = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (src >= 0 && dst >= 0) {
        char buf[4096];
        ssize_t n;
        while ((n = read(src, buf, sizeof(buf))) > 0)
            write(dst, buf, (size_t)n);
    }
    if (src >= 0) close(src);
    if (dst >= 0) close(dst);
}

int start_call() {
    if (tracing_disabled) return 1;
    pthread_mutex_lock(&init_mutex);
    if (!initializing) {
      clock_gettime(CLOCK_MONOTONIC, &start_time);
      initializing = 1;
      pthread_mutexattr_init(&internal_mutex_attr);
      pthread_mutexattr_settype(&internal_mutex_attr,
                                PTHREAD_MUTEX_RECURSIVE);
      pthread_mutex_init(&internal_mutex, &internal_mutex_attr);
      pthread_mutex_lock(&internal_mutex);
      pthread_mutex_unlock(&init_mutex);
      real_malloc         = dummy_malloc;
      real_calloc         = dummy_calloc;
      real_realloc        = NULL;
      real_free           = dummy_free;
      real_memalign       = NULL;
      real_valloc         = NULL;
      real_posix_memalign = NULL;

      temp_malloc         = (void* (*)(size_t))                    dlsym(RTLD_NEXT, "malloc");
      temp_calloc         = (void* (*)(size_t, size_t))            dlsym(RTLD_NEXT, "calloc");
      temp_realloc        = (void* (*)(void*, size_t))             dlsym(RTLD_NEXT, "realloc");
      temp_free           = (void  (*)(void*))                     dlsym(RTLD_NEXT, "free");
      temp_memalign       = (void* (*)(size_t, size_t))            dlsym(RTLD_NEXT, "memalign");
      temp_valloc         = (void* (*)(size_t))                    dlsym(RTLD_NEXT, "valloc");
      temp_posix_memalign = (int   (*)(void**, size_t, size_t))    dlsym(RTLD_NEXT, "posix_memalign");
      temp_aligned_alloc  = (void* (*)(size_t, size_t))            dlsym(RTLD_NEXT, "aligned_alloc");
      temp_reallocarray   = (void* (*)(void*, size_t, size_t))     dlsym(RTLD_NEXT, "reallocarray");
      temp_pvalloc        = (void* (*)(size_t))                    dlsym(RTLD_NEXT, "pvalloc");
#ifdef TRACE_MMAP
      real_mmap           = (void* (*)(void*, size_t, int, int, int, off_t)) dlsym(RTLD_NEXT, "mmap");
      real_munmap         = (int   (*)(void*, size_t))                       dlsym(RTLD_NEXT, "munmap");
      temp_mremap         = (void* (*)(void*, size_t, size_t, int, ...))     dlsym(RTLD_NEXT, "mremap");
#endif

      if (!rank_selected()) {
        real_malloc         = temp_malloc;
        real_calloc         = temp_calloc;
        real_realloc        = temp_realloc;
        real_free           = temp_free;
        real_memalign       = temp_memalign;
        real_valloc         = temp_valloc;
        real_posix_memalign = temp_posix_memalign;
        real_aligned_alloc  = temp_aligned_alloc;
        real_reallocarray   = temp_reallocarray;
        real_pvalloc        = temp_pvalloc;
#ifdef TRACE_MMAP
        real_mremap         = temp_mremap;
#endif
        tracing_disabled = 1;
        pthread_mutex_unlock(&internal_mutex);
        return 1;
      }
      const char *dir = getenv("MEM_TRACE_DIR");
      if (dir != NULL && dir[0] != '\0')
        snprintf(out_dir, sizeof(out_dir), "%s", dir);

      struct utsname buf;
      uname(&buf);
      char filename[2048];
      snprintf(filename, sizeof(filename), LOGFILE_FORMAT, out_dir, buf.nodename, getpid());
      #ifdef CSV
      outfile = fopen(filename, "w");
      #else
      outfile = fopen(filename, "wb");
      #endif
      const char *unbuf = getenv("MEM_TRACE_UNBUFFERED");
      if (unbuf != NULL && atoi(unbuf) != 0)
        setvbuf(outfile, NULL, _IONBF, 0);
      else
        setvbuf(outfile, out_buffer, _IOFBF, sizeof(out_buffer));

      if (!temp_malloc || !temp_calloc || !temp_realloc || !temp_memalign ||
          !temp_valloc || !temp_posix_memalign || !temp_free ||
          !temp_aligned_alloc || !temp_reallocarray || !temp_pvalloc
#ifdef TRACE_MMAP
          || !real_mmap || !real_munmap || !temp_mremap
#endif
          )
      {
        fprintf(stderr, "Error in `dlsym`: %s\n", dlerror());
        exit(1);
      }

      real_malloc         = temp_malloc;
      real_calloc         = temp_calloc;
      real_realloc        = temp_realloc;
      real_free           = temp_free;
      real_memalign       = temp_memalign;
      real_valloc         = temp_valloc;
      real_posix_memalign = temp_posix_memalign;
      real_aligned_alloc  = temp_aligned_alloc;
      real_reallocarray   = temp_reallocarray;
      real_pvalloc        = temp_pvalloc;
#ifdef TRACE_MMAP
      real_mremap         = temp_mremap;
#endif

      char bt_filename[2048];
      snprintf(bt_filename, sizeof(bt_filename), BACKTRACE_FILE_FORMAT, out_dir, buf.nodename, getpid());
      bt_fd = open(bt_filename, O_WRONLY | O_CREAT | O_TRUNC, 0644);
      seen_hashes = new std::unordered_set<uintptr_t>();
      dump_maps();

      #ifdef CSV
      fprintf(outfile, "time,type,size,pointer,hash\n");
      #endif

      initialized = 1;
    } else {
      pthread_mutex_unlock(&init_mutex);
      pthread_mutex_lock(&internal_mutex);
    }

    if (!initialized || internal) {
      pthread_mutex_unlock(&internal_mutex);
      return 1;
    }

    internal = 1;
    return 0;
}

void end_call() {
    internal = 0;
    pthread_mutex_unlock(&internal_mutex);
}

void* malloc(size_t size) {
    if (start_call()) return real_malloc(size);
    void *ptr = NULL;
    ptr = real_malloc(size);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(size);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::MALLOC_KIND, size, ptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::MALLOC_KIND, size, ptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return ptr;
}

void* calloc(size_t nmemb, size_t size) {
    if (start_call()) return real_calloc(nmemb, size);
    void *ptr = NULL;
    ptr = real_calloc(nmemb, size);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(nmemb * size);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::CALLOC_KIND, (nmemb * size), ptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::CALLOC_KIND, (nmemb * size), ptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return ptr;
}

void* realloc(void *optr, size_t size) {
    if (start_call()) return real_realloc(optr, size);
    void *ptr = NULL;
    ptr = real_realloc(optr, size);
    // Per POSIX/glibc: on failure (ptr == NULL) the original block at optr
    // is left completely untouched -- it is not freed or moved. Only log
    // the old-pointer close and new-pointer open events when the call
    // actually succeeded, otherwise we'd falsely mark a still-live block
    // as freed.
    if (ptr != NULL) {
      if (optr != NULL && __sync_fetch_and_add(&free_count,1) >= SKIP_COUNT) {
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::FREE_KIND, 0, optr, (uintptr_t)0);
        #else
        Alloc alloc(elapsed_time(), AllocKind::FREE_KIND, 0, optr, 0);
        fwrite(&alloc, 1, sizeof(alloc), outfile);
        #endif
      }
      if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
        uintptr_t hash = record_backtrace(size);
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::REALLOC_KIND, size, ptr, hash);
        #else
        Alloc alloc(elapsed_time(), AllocKind::REALLOC_KIND, size, ptr, hash);
        fwrite(&alloc, 1, sizeof(alloc), outfile);
        #endif
      }
    }
    end_call();
    return ptr;
}

void free(void *ptr) {
    if (start_call()) {
        real_free(ptr);
        return;
    }
    if (__sync_fetch_and_add(&free_count,1) >= SKIP_COUNT) {
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::FREE_KIND, 0, ptr, (uintptr_t)0);
      #else
      Alloc alloc(elapsed_time(), AllocKind::FREE_KIND, 0, ptr, 0);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    real_free(ptr);
    end_call();
    return;
}

extern "C" void* memalign(size_t blocksize, size_t bytes);

void* memalign(size_t blocksize, size_t bytes) {
    if (start_call()) return real_memalign(blocksize, bytes);

    void *ptr = NULL;
    ptr = real_memalign(blocksize, bytes);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(bytes);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::MEMALIGN_KIND, bytes, ptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::MEMALIGN_KIND, bytes, ptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return ptr;
}

int posix_memalign(void** memptr, size_t alignment, size_t size) {
    if (start_call()) return real_posix_memalign(memptr, alignment, size);

    int rv = 0;
    rv = real_posix_memalign(memptr, alignment, size);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(size);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::POSIXMEMALIGN_KIND, size, *memptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::POSIXMEMALIGN_KIND, size, *memptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return rv;
}

void* valloc(size_t size) {
    if (start_call()) return real_valloc(size);

    void *ptr = NULL;
    ptr = real_valloc(size);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(size);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::VALLOC_KIND, size, ptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::VALLOC_KIND, size, ptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return ptr;
}

extern "C" void* aligned_alloc(size_t alignement, size_t size);

void* aligned_alloc(size_t alignment, size_t size) {
    if (start_call()) return real_aligned_alloc(alignment, size);

    void *ptr = NULL;
    ptr = real_aligned_alloc(alignment, size);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(size);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::ALIGNED_ALLOC_KIND, size, ptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::ALIGNED_ALLOC_KIND, size, ptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return ptr;
}

void* reallocarray(void *ptr, size_t nmemb, size_t size) {
    if (start_call()) return real_reallocarray(ptr, nmemb, size);
    void *nptr = NULL;
    nptr = real_reallocarray(ptr, nmemb, size);
    // Same fix as realloc: on failure the original block is left untouched,
    // so only log the old-pointer close and new-pointer open events when
    // the call actually succeeded.
    if (nptr != NULL) {
      if (ptr != NULL && __sync_fetch_and_add(&free_count,1) >= SKIP_COUNT) {
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::FREE_KIND, 0, ptr, (uintptr_t)0);
        #else
        Alloc alloc(elapsed_time(), AllocKind::FREE_KIND, 0, ptr, 0);
        fwrite(&alloc, 1, sizeof(alloc), outfile);
        #endif
      }
      if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
        uintptr_t hash = record_backtrace(nmemb * size);
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::REALLOCARRAY_KIND, (nmemb * size), nptr, hash);
        #else
        Alloc alloc(elapsed_time(), AllocKind::REALLOCARRAY_KIND, (nmemb * size), nptr, hash);
        fwrite(&alloc, 1, sizeof(alloc), outfile);
        #endif
      }
    }
    end_call();
    return nptr;
}

extern "C" void* pvalloc(size_t size);

void* pvalloc(size_t size) {
    if (start_call()) return real_pvalloc(size);

    void *ptr = NULL;
    ptr = real_pvalloc(size);
    if (__sync_fetch_and_add(&alloc_count,1) >= SKIP_COUNT) {
      uintptr_t hash = record_backtrace(size);
      #ifdef CSV
      fprintf(outfile, "%f,%d,%zu,%p,%zd\n", elapsed_time(), AllocKind::PVALLOC_KIND, size, ptr, hash);
      #else
      Alloc alloc(elapsed_time(), AllocKind::PVALLOC_KIND, size, ptr, hash);
      fwrite(&alloc, 1, sizeof(alloc), outfile);
      #endif
    }
    end_call();
    return ptr;
}

#ifdef TRACE_MMAP
void* mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    // Pre-init fallback: real_mmap not yet resolved (happens during dlsym init).
    // Use the raw syscall to avoid a circular dependency.
    if (!real_mmap) {
        void *ret = (void *)syscall(SYS_mmap, addr, length, prot, flags, fd, offset);
        return (ret == (void *)-1) ? MAP_FAILED : ret;
    }
    if (start_call()) return real_mmap(addr, length, prot, flags, fd, offset);

    void *ptr = real_mmap(addr, length, prot, flags, fd, offset);

    // Only record anonymous mmaps; skip file-backed, device, etc.
    if (ptr != MAP_FAILED && (flags & MAP_ANONYMOUS)) {
        uintptr_t hash = record_backtrace(length);
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n",
                elapsed_time(), AllocKind::MMAP_KIND, length, ptr, hash);
        #else
        Alloc alloc(elapsed_time(), AllocKind::MMAP_KIND, length, ptr, hash);
        fwrite(&alloc, 1, sizeof(alloc), outfile);
        #endif
    }

    end_call();
    return ptr;
}

int munmap(void *addr, size_t length) {
    // Pre-init fallback
    if (!real_munmap) {
        return (int)syscall(SYS_munmap, addr, length);
    }
    if (start_call()) return real_munmap(addr, length);

    int rv = real_munmap(addr, length);

    // No backtrace for munmap — same design as free().
    // Store length as size so the post-processor can use it if needed,
    // but pairing is done by ptr lookup against the MMAP_KIND record.
    #ifdef CSV
    fprintf(outfile, "%f,%d,%zu,%p,%zd\n",
            elapsed_time(), AllocKind::MUNMAP_KIND, length, addr, (uintptr_t)0);
    #else
    Alloc alloc(elapsed_time(), AllocKind::MUNMAP_KIND, length, addr, 0);
    fwrite(&alloc, 1, sizeof(alloc), outfile);
    #endif

    end_call();
    return rv;
}

void* mremap(void *old_address, size_t old_size, size_t new_size, int flags, ...) {
    // Pre-init fallback: real_mremap not yet resolved (happens during dlsym
    // init). Use the raw syscall to avoid a circular dependency.
    if (!real_mremap) {
        void *ret;
        if (flags & MREMAP_FIXED) {
            va_list ap;
            va_start(ap, flags);
            void *new_address = va_arg(ap, void*);
            va_end(ap);
            ret = (void *)syscall(SYS_mremap, old_address, old_size, new_size,
                                   flags, new_address);
        } else {
            ret = (void *)syscall(SYS_mremap, old_address, old_size, new_size,
                                   flags);
        }
        return (ret == (void *)-1) ? MAP_FAILED : ret;
    }

    if (start_call()) {
        if (flags & MREMAP_FIXED) {
            va_list ap;
            va_start(ap, flags);
            void *new_address = va_arg(ap, void*);
            va_end(ap);
            return real_mremap(old_address, old_size, new_size, flags,
                                new_address);
        }
        return real_mremap(old_address, old_size, new_size, flags);
    }

    void *ret;
    if (flags & MREMAP_FIXED) {
        va_list ap;
        va_start(ap, flags);
        void *new_address = va_arg(ap, void*);
        va_end(ap);
        ret = real_mremap(old_address, old_size, new_size, flags,
                           new_address);
    } else {
        ret = real_mremap(old_address, old_size, new_size, flags);
    }

    // mremap fails by returning MAP_FAILED, never NULL. On failure the
    // original mapping at old_address is left completely valid/untouched,
    // so only log the close/open pair when the call actually succeeded.
    if (ret != MAP_FAILED) {
        // Close event for the old mapping — mirrors munmap/free logging.
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n",
                elapsed_time(), AllocKind::MUNMAP_KIND, 0, old_address, (uintptr_t)0);
        #else
        Alloc close_alloc(elapsed_time(), AllocKind::MUNMAP_KIND, 0, old_address, 0);
        fwrite(&close_alloc, 1, sizeof(close_alloc), outfile);
        #endif

        // Open event for the new mapping — mirrors mmap logging.
        uintptr_t hash = record_backtrace(new_size);
        #ifdef CSV
        fprintf(outfile, "%f,%d,%zu,%p,%zd\n",
                elapsed_time(), AllocKind::MREMAP_KIND, new_size, ret, hash);
        #else
        Alloc alloc(elapsed_time(), AllocKind::MREMAP_KIND, new_size, ret, hash);
        fwrite(&alloc, 1, sizeof(alloc), outfile);
        #endif
    }

    end_call();
    return ret;
}
#endif // TRACE_MMAP
