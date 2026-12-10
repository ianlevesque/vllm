// SPDX-License-Identifier: Apache-2.0
// Pre-fault unregistered pageable host pages on 64 KiB ARM64 UMA systems (GB10)
// before synchronous/asynchronous CUDA HtoD and DtoH copies so the GPU Copy
// Engine never spins on unmapped host page-table entries.

#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>

typedef cudaError_t (*cudaMemcpyAsync_fn)(
    void *, const void *, size_t, enum cudaMemcpyKind, cudaStream_t
);
typedef cudaError_t (*cudaMemcpy_fn)(
    void *, const void *, size_t, enum cudaMemcpyKind
);

static size_t g_page_size = 0;
static cudaMemcpyAsync_fn g_real_async = NULL;
static cudaMemcpy_fn g_real_sync = NULL;

__attribute__((constructor))
static void init_prefault64k(void) {
    long ps = sysconf(_SC_PAGESIZE);
    g_page_size = (ps > 0) ? (size_t)ps : 4096u;
    union {
        void *obj;
        cudaMemcpyAsync_fn fn;
    } u_async = {dlsym(RTLD_NEXT, "cudaMemcpyAsync")};
    union {
        void *obj;
        cudaMemcpy_fn fn;
    } u_sync = {dlsym(RTLD_NEXT, "cudaMemcpy")};
    g_real_async = u_async.fn;
    g_real_sync = u_sync.fn;
}

static int is_unregistered_host_ptr(const void *ptr) {
    if (ptr == NULL) {
        return 0;
    }
    struct cudaPointerAttributes attr;
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    return attr.type == cudaMemoryTypeUnregistered;
}

static void prefault_read_pages(const void *ptr, size_t count) {
    if (count == 0) {
        return;
    }
    uintptr_t start = (uintptr_t)ptr;
    uintptr_t end = start + count - 1u;
    uintptr_t mask = ~(uintptr_t)(g_page_size - 1u);
    uintptr_t first_pg = start & mask;
    uintptr_t last_pg = end & mask;
    unsigned char acc = 0;
    for (uintptr_t pg = first_pg;; pg += g_page_size) {
        uintptr_t touch = (pg < start) ? start : pg;
        acc ^= *(const volatile unsigned char *)touch;
        if (pg == last_pg) {
            break;
        }
    }
    (void)acc;
}

static void prefault_write_pages(void *ptr, size_t count) {
    if (count == 0) {
        return;
    }
    uintptr_t start = (uintptr_t)ptr;
    uintptr_t end = start + count - 1u;
    uintptr_t mask = ~(uintptr_t)(g_page_size - 1u);
    uintptr_t first_pg = start & mask;
    uintptr_t last_pg = end & mask;
    for (uintptr_t pg = first_pg;; pg += g_page_size) {
        uintptr_t touch = (pg < start) ? start : pg;
        (void)__atomic_fetch_or((unsigned char *)touch, 0u, __ATOMIC_RELAXED);
        if (pg == last_pg) {
            break;
        }
    }
}

static void maybe_prefault(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind
) {
    if (g_page_size != 65536u || count < 65536u) {
        return;
    }
    if (kind == cudaMemcpyDeviceToHost) {
        if (is_unregistered_host_ptr(dst)) {
            prefault_write_pages(dst, count);
        }
    } else if (kind == cudaMemcpyHostToDevice) {
        if (is_unregistered_host_ptr(src)) {
            prefault_read_pages(src, count);
        }
    } else if (kind == cudaMemcpyDefault) {
        int dst_unreg = is_unregistered_host_ptr(dst);
        int src_unreg = is_unregistered_host_ptr(src);
        if (dst_unreg && !src_unreg) {
            prefault_write_pages(dst, count);
        } else if (src_unreg && !dst_unreg) {
            prefault_read_pages(src, count);
        }
    }
}

cudaError_t cudaMemcpyAsync(
    void *dst,
    const void *src,
    size_t count,
    enum cudaMemcpyKind kind,
    cudaStream_t stream
) {
    if (!g_real_async) {
        init_prefault64k();
    }
    maybe_prefault(dst, src, count, kind);
    return g_real_async(dst, src, count, kind, stream);
}

cudaError_t cudaMemcpy(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind
) {
    if (!g_real_sync) {
        init_prefault64k();
    }
    maybe_prefault(dst, src, count, kind);
    return g_real_sync(dst, src, count, kind);
}
