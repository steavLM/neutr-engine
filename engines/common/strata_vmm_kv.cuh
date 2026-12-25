// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Wave V13.2: vAttention Hardware-MMU Paged KV Pool (CUDA VMM)
// =============================================================================
// Reserves contiguous virtual GPU address ranges [slots, layers, max_context]
// via CUDA Driver Virtual Memory Management (cuMemAddressReserve) at 0 B
// physical cost, then dynamically maps/unmaps 2 MiB physical chunks on demand
// as sequences grow and release.
//
// Properties:
//   * 0 kernel rewrites, 0 page-table indirections, 100% FlashAttention-2 /
//     QSA / FP8-KV / Split-K / MTP / CUDA Graph compatible (virtual base
//     pointers never move!).
//   * Loaded dynamically via dlopen("libcuda.so.1") (no -lcuda link flag).
//   * Hard physical memory cap (STRATA_VMM_KV_MAX_MIB, default 40 GiB =
//     ~2.93M pooled Qwen3.8-Flash-Next FP8 KV+QSA+MTP tokens across all slots).
//   * Warm handle cache (512 MiB default) + immediate cuMemRelease of excess
//     chunks back to OS so host/unified MemAvailable genuinely rebounds at idle.
// =============================================================================

#pragma once

#include "strata_gpu_compat.cuh"

#if defined(STRATA_GPU)

#ifdef STRATA_CUDA_ONLY
#include <cuda_runtime.h>
#endif
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata {

namespace vmm_detail {

#if defined(STRATA_HIP_AMD)

using CUresult = hipError_t;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUmemGenericAllocationHandle = hipMemGenericAllocationHandle_t;

static constexpr CUresult kCudaSuccess = hipSuccess;
static constexpr hipDeviceAttribute_t kAttrVmmSupported = hipDeviceAttributeVirtualMemoryManagementSupported;
static constexpr hipMemAllocationType kMemAllocTypePinned = hipMemAllocationTypePinned;
static constexpr hipMemLocationType kMemLocTypeDevice = hipMemLocationTypeDevice;
static constexpr hipMemAllocationGranularity_flags kMemGranMinimum = hipMemAllocationGranularityMinimum;
static constexpr hipMemAccessFlags kMemAccessReadWrite = hipMemAccessFlagsProtReadWrite;

using CUmemLocation = hipMemLocation;
using CUmemAllocationProp = hipMemAllocationProp;
using CUmemAccessDesc = hipMemAccessDesc;

struct DriverApi {
  bool load() { return true; }
  CUresult cuInit(unsigned int) { return hipSuccess; }
  CUresult cuDeviceGet(CUdevice* dev, int ordinal) { *dev = ordinal; return hipSuccess; }
  CUresult cuDeviceGetAttribute(int* val, int attr, CUdevice dev) {
    return hipDeviceGetAttribute(val, static_cast<hipDeviceAttribute_t>(attr), dev);
  }
  CUresult cuMemGetAllocationGranularity(size_t* gran, const CUmemAllocationProp* prop, int opt) {
    hipError_t rc = hipMemGetAllocationGranularity(gran, prop, static_cast<hipMemAllocationGranularity_flags>(opt));
    if (rc == hipSuccess && *gran > 0 && *gran < (2ULL << 20)) {
      // Round APU 4 KiB minimum granularity up to 2 MiB chunks to match CUDA VMM pool geometry
      const size_t g2m = 2ULL << 20;
      *gran = ((g2m + *gran - 1) / *gran) * (*gran);
    }
    return rc;
  }
  CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t align, CUdeviceptr addr, unsigned long long flags) {
    void* p = nullptr;
    hipError_t rc = hipMemAddressReserve(&p, size, align, reinterpret_cast<void*>(addr), flags);
    if (rc == hipSuccess) *ptr = reinterpret_cast<CUdeviceptr>(p);
    return rc;
  }
  CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    return hipMemAddressFree(reinterpret_cast<void*>(ptr), size);
  }
  CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t size, const CUmemAllocationProp* prop, unsigned long long flags) {
    return hipMemCreate(h, size, prop, flags);
  }
  CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
    return hipMemRelease(h);
  }
  CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle h, unsigned long long flags) {
    return hipMemMap(reinterpret_cast<void*>(ptr), size, offset, h, flags);
  }
  CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    return hipMemUnmap(reinterpret_cast<void*>(ptr), size);
  }
  CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    return hipMemSetAccess(reinterpret_cast<void*>(ptr), size, desc, count);
  }
};

#else

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUmemGenericAllocationHandle = uint64_t;

static constexpr CUresult kCudaSuccess = 0;
static constexpr int kAttrVmmSupported = 102;         // CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
static constexpr int kMemAllocTypePinned = 1;         // CU_MEM_ALLOCATION_TYPE_PINNED
static constexpr int kMemLocTypeDevice = 1;           // CU_MEM_LOCATION_TYPE_DEVICE
static constexpr int kMemGranMinimum = 1;             // CU_MEM_ALLOC_GRANULARITY_MINIMUM
static constexpr int kMemAccessReadWrite = 3;         // CU_MEM_ACCESS_FLAGS_PROT_READWRITE

struct CUmemLocation {
  int type;
  int id;
};

struct CUmemAllocationProp {
  int type;
  int requestedHandleTypes;
  CUmemLocation location;
  void* win32HandleMetaData;
  struct {
    unsigned char compressionType;
    unsigned char gpuDirectRDMACapable;
    unsigned short usage;
    unsigned char reserved[4];
  } allocFlags;
};

struct CUmemAccessDesc {
  CUmemLocation location;
  int flags;
};

struct DriverApi {
  void* lib = nullptr;
  CUresult (*cuInit)(unsigned int) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
  CUresult (*cuMemGetAllocationGranularity)(size_t*, const CUmemAllocationProp*, int) = nullptr;
  CUresult (*cuMemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
  CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemCreate)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult (*cuMemRelease)(CUmemGenericAllocationHandle) = nullptr;
  CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;

  bool loaded = false;

  bool load() {
    if (loaded) return true;
    lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
#define STRATA_LOAD_SYM(fn)                                                \
  do {                                                                     \
    fn = reinterpret_cast<decltype(fn)>(dlsym(lib, #fn));                  \
    if (!fn) {                                                             \
      dlclose(lib);                                                        \
      lib = nullptr;                                                       \
      return false;                                                        \
    }                                                                      \
  } while (0)
    STRATA_LOAD_SYM(cuInit);
    STRATA_LOAD_SYM(cuDeviceGet);
    STRATA_LOAD_SYM(cuDeviceGetAttribute);
    STRATA_LOAD_SYM(cuMemGetAllocationGranularity);
    STRATA_LOAD_SYM(cuMemAddressReserve);
    STRATA_LOAD_SYM(cuMemAddressFree);
    STRATA_LOAD_SYM(cuMemCreate);
    STRATA_LOAD_SYM(cuMemRelease);
    STRATA_LOAD_SYM(cuMemMap);
    STRATA_LOAD_SYM(cuMemUnmap);
    STRATA_LOAD_SYM(cuMemSetAccess);
#undef STRATA_LOAD_SYM
    loaded = true;
    return true;
  }
};

#endif  // STRATA_HIP_AMD

inline DriverApi& driver() {
  static DriverApi api;
  return api;
}

}  // namespace vmm_detail

struct StrataVmmChunkPool {
  bool ready = false;
  int device_id = 0;
  size_t gran = 0;  // Typically 2 MiB (2,097,152 B) on GB10 / workstation GPU
  vmm_detail::CUmemAllocationProp prop{};
  vmm_detail::CUmemAccessDesc access{};

  size_t max_chunks = 0;
  size_t warm_cache_chunks = 256;  // 512 MiB warm handle reuse cache; excess returns to OS
  size_t mapped_chunks = 0;
  size_t peak_mapped_chunks = 0;
  uint64_t total_maps = 0;
  uint64_t total_unmaps = 0;
  std::vector<vmm_detail::CUmemGenericAllocationHandle> free_handles;

  bool init(int dev_id, size_t max_bytes, size_t warm_cache_bytes = (512ULL << 20)) {
    destroy();
    auto& api = vmm_detail::driver();
    if (!api.load()) return false;
    // Ensure CUDA runtime primary context exists on dev_id
    cudaError_t ce = cudaSetDevice(dev_id);
    if (ce != cudaSuccess) return false;
    (void)cudaFree(nullptr);

    if (api.cuInit(0) != vmm_detail::kCudaSuccess) return false;
    vmm_detail::CUdevice cdev = 0;
    if (api.cuDeviceGet(&cdev, dev_id) != vmm_detail::kCudaSuccess) return false;
    int vmm_ok = 0;
    if (api.cuDeviceGetAttribute(&vmm_ok, vmm_detail::kAttrVmmSupported, cdev) != vmm_detail::kCudaSuccess || !vmm_ok) {
      return false;
    }

    memset(&prop, 0, sizeof(prop));
    prop.type = vmm_detail::kMemAllocTypePinned;
    prop.location.type = vmm_detail::kMemLocTypeDevice;
    prop.location.id = cdev;

    size_t g = 0;
    if (api.cuMemGetAllocationGranularity(&g, &prop, vmm_detail::kMemGranMinimum) != vmm_detail::kCudaSuccess || g == 0) {
      return false;
    }

    memset(&access, 0, sizeof(access));
    access.location.type = vmm_detail::kMemLocTypeDevice;
    access.location.id = cdev;
    access.flags = vmm_detail::kMemAccessReadWrite;

    device_id = dev_id;
    gran = g;
    max_chunks = std::max<size_t>(1, max_bytes / gran);
#ifdef STRATA_HIP_AMD
    // ROCm 7.x KFD/HIP Graph safety: recycling an unmapped hipMemGenericAllocationHandle_t onto a
    // different reserved VA causes stale HIP Graph AQL replays. Always release unmapped 2 MiB chunks
    // immediately back to unified OS RAM and allocate fresh handles on demand (also eliminates idle APU RAM hoarding!).
    (void)warm_cache_bytes;
    warm_cache_chunks = 0;
#else
    warm_cache_chunks = warm_cache_bytes / gran;
#endif
    mapped_chunks = 0;
    peak_mapped_chunks = 0;
    total_maps = 0;
    total_unmaps = 0;
    free_handles.clear();
    ready = true;
    return true;
  }

  bool alloc_chunk(vmm_detail::CUmemGenericAllocationHandle* out_h) {
    if (!ready || !out_h) return false;
    if (!free_handles.empty()) {
      *out_h = free_handles.back();
      free_handles.pop_back();
      ++mapped_chunks;
      if (mapped_chunks > peak_mapped_chunks) peak_mapped_chunks = mapped_chunks;
      return true;
    }
    if (mapped_chunks >= max_chunks) return false;
    vmm_detail::CUmemGenericAllocationHandle h = 0;
    if (vmm_detail::driver().cuMemCreate(&h, gran, &prop, 0) != vmm_detail::kCudaSuccess) {
      return false;
    }
    *out_h = h;
    ++mapped_chunks;
    if (mapped_chunks > peak_mapped_chunks) peak_mapped_chunks = mapped_chunks;
    return true;
  }

  void free_chunk(vmm_detail::CUmemGenericAllocationHandle h) {
    if (!ready || h == 0) return;
    if (mapped_chunks > 0) --mapped_chunks;
    if (free_handles.size() < warm_cache_chunks) {
      free_handles.push_back(h);
    } else {
      (void)vmm_detail::driver().cuMemRelease(h);
    }
  }

  void trim_free_cache() {
    if (!ready) return;
    auto& api = vmm_detail::driver();
    for (auto h : free_handles) {
      if (h != 0) (void)api.cuMemRelease(h);
    }
    free_handles.clear();
  }

  void set_limits(size_t max_bytes, size_t warm_cache_bytes) {
    if (!ready || gran == 0) return;
    max_chunks = std::max<size_t>(1, max_bytes / gran);
#ifdef STRATA_HIP_AMD
    (void)warm_cache_bytes;
    warm_cache_chunks = 0;
#else
    warm_cache_chunks = warm_cache_bytes / gran;
#endif
    auto& api = vmm_detail::driver();
    while (free_handles.size() > warm_cache_chunks ||
           (mapped_chunks + free_handles.size() > max_chunks && !free_handles.empty())) {
      auto h = free_handles.back();
      free_handles.pop_back();
      if (h != 0) (void)api.cuMemRelease(h);
    }
  }

  void destroy() {
    trim_free_cache();
    ready = false;
    gran = 0;
    mapped_chunks = 0;
    peak_mapped_chunks = 0;
    max_chunks = 0;
  }

  size_t mapped_bytes() const { return mapped_chunks * gran; }
  size_t cap_bytes() const { return max_chunks * gran; }
  size_t warm_cap_bytes() const { return warm_cache_chunks * gran; }
  size_t cached_free_bytes() const { return free_handles.size() * gran; }
  size_t peak_mapped_bytes() const { return peak_mapped_chunks * gran; }

  ~StrataVmmChunkPool() { destroy(); }
};

// Contiguous virtual address reservation for [n_slots, n_layers, layer_bytes]
// where layer_bytes is an exact multiple of pool->gran (2 MiB).
// Physical chunks are mapped/unmapped per-slot in lockstep across all n_layers.
struct StrataVmmSlotSet {
  StrataVmmChunkPool* pool = nullptr;
  vmm_detail::CUdeviceptr va_base = 0;
  size_t va_bytes = 0;
  int32_t n_slots = 0;
  int32_t n_layers = 0;
  size_t layer_bytes = 0;
  size_t pages_per_layer = 0;
  std::vector<size_t> mapped_pages;  // [n_slots]
  std::vector<vmm_detail::CUmemGenericAllocationHandle> handles;  // [n_slots * n_layers * pages_per_layer]

  bool active() const { return pool != nullptr && va_base != 0; }

  bool init(StrataVmmChunkPool* p, int32_t slots, int32_t layers, size_t bytes_per_layer) {
    destroy();
    if (!p || !p->ready || slots <= 0 || layers <= 0 || bytes_per_layer == 0) return false;
    if ((bytes_per_layer % p->gran) != 0) return false;

    const size_t ppl = bytes_per_layer / p->gran;
    const size_t total_va = static_cast<size_t>(slots) * static_cast<size_t>(layers) * bytes_per_layer;
    vmm_detail::CUdeviceptr va = 0;
    const auto rc = vmm_detail::driver().cuMemAddressReserve(&va, total_va, p->gran, 0, 0);
    if (rc != vmm_detail::kCudaSuccess || va == 0) return false;

    pool = p;
    va_base = va;
    va_bytes = total_va;
    n_slots = slots;
    n_layers = layers;
    layer_bytes = bytes_per_layer;
    pages_per_layer = ppl;
    mapped_pages.assign(static_cast<size_t>(slots), 0);
    handles.assign(static_cast<size_t>(slots) * static_cast<size_t>(layers) * ppl, 0);
    return true;
  }

  template <typename T>
  T* ptr() const {
    return reinterpret_cast<T*>(va_base);
  }

  bool has_mapped_pages(int32_t s) const {
    return active() && s >= 0 && s < n_slots && mapped_pages[static_cast<size_t>(s)] > 0;
  }

  size_t mapped_page_count(int32_t s) const {
    return (active() && s >= 0 && s < n_slots) ? mapped_pages[static_cast<size_t>(s)] : 0u;
  }

  bool ensure_slot_bytes(int32_t s, size_t need_bytes_per_layer, cudaStream_t zero_stream = nullptr) {
    if (!active() || s < 0 || s >= n_slots) return false;
    const size_t gran = pool->gran;
    const size_t want = std::min<size_t>(pages_per_layer, (need_bytes_per_layer + gran - 1) / gran);
    const size_t cur = mapped_pages[static_cast<size_t>(s)];
    if (want <= cur) return true;  // Fast path: already mapped (0 ns!)

    auto& api = vmm_detail::driver();
    struct MappedRec { size_t idx; vmm_detail::CUdeviceptr va; vmm_detail::CUmemGenericAllocationHandle h; };
    std::vector<MappedRec> newly;
    newly.reserve(static_cast<size_t>(n_layers) * (want - cur));

    bool ok = true;
    for (size_t p = cur; p < want && ok; ++p) {
      for (int32_t l = 0; l < n_layers; ++l) {
        const size_t slot_layer = static_cast<size_t>(s) * static_cast<size_t>(n_layers) + static_cast<size_t>(l);
        const size_t h_idx = slot_layer * pages_per_layer + p;
        const vmm_detail::CUdeviceptr va = va_base + (slot_layer * pages_per_layer + p) * gran;
        vmm_detail::CUmemGenericAllocationHandle h = 0;
        if (!pool->alloc_chunk(&h)) {
          ok = false;
          break;
        }
        if (api.cuMemMap(va, gran, 0, h, 0) != vmm_detail::kCudaSuccess) {
          pool->free_chunk(h);
          ok = false;
          break;
        }
        if (api.cuMemSetAccess(va, gran, &pool->access, 1) != vmm_detail::kCudaSuccess) {
          (void)api.cuMemUnmap(va, gran);
          pool->free_chunk(h);
          ok = false;
          break;
        }
        handles[h_idx] = h;
        newly.push_back(MappedRec{h_idx, va, h});
        ++pool->total_maps;
      }
    }

    if (!ok) {
      // Exact rollback so partial mappings never leak!
      for (auto it = newly.rbegin(); it != newly.rend(); ++it) {
        (void)api.cuMemUnmap(it->va, gran);
        pool->free_chunk(it->h);
        handles[it->idx] = 0;
        ++pool->total_unmaps;
      }
      return false;
    }

    // Zero-initialize every newly mapped 2 MiB chunk to prevent cross-request data leaks
    // or stale FP8 byte patterns being interpreted as float NaN/Inf in scale/QSA pages.
    for (const auto& rec : newly) {
      if (zero_stream) {
        (void)cudaMemsetAsync(reinterpret_cast<void*>(rec.va), 0, gran, zero_stream);
      } else {
        (void)cudaMemset(reinterpret_cast<void*>(rec.va), 0, gran);
      }
    }
#ifdef STRATA_HIP_AMD
    // ROCm KFD/HIP Graph coherency barrier on newly mapped chunks (0 ns on already-mapped fast path!):
    // ensures GPU page-table updates from hipMemMap/hipMemSetAccess and zero-fill complete before
    // any pre-instantiated HIP Graph AQL replay accesses the remapped virtual address range.
    if (!newly.empty()) {
      if (zero_stream) {
        (void)cudaStreamSynchronize(zero_stream);
      } else {
        (void)cudaDeviceSynchronize();
      }
    }
#endif

    mapped_pages[static_cast<size_t>(s)] = want;
    return true;
  }

  // Caller MUST synchronize GPU stream before releasing mapped pages!
  // When `keep_pages > 0`, pages [0..min(cur, keep_pages)-1] stay pinned at their EXACT same VA
  // (never unmapped or recycled to another VA -> 100% ROCm KFD/HIP Graph safe, 0 ns next-turn map!).
  void release_slot(int32_t s, size_t keep_pages = 0) {
    if (!active() || s < 0 || s >= n_slots) return;
    const size_t cur = mapped_pages[static_cast<size_t>(s)];
    if (cur <= keep_pages) return;
    auto& api = vmm_detail::driver();
    const size_t gran = pool->gran;
    for (int32_t l = 0; l < n_layers; ++l) {
      const size_t slot_layer = static_cast<size_t>(s) * static_cast<size_t>(n_layers) + static_cast<size_t>(l);
      for (size_t p = keep_pages; p < cur; ++p) {
        const size_t h_idx = slot_layer * pages_per_layer + p;
        const auto h = handles[h_idx];
        if (h != 0) {
          const vmm_detail::CUdeviceptr va = va_base + (slot_layer * pages_per_layer + p) * gran;
          (void)api.cuMemUnmap(va, gran);
          pool->free_chunk(h);
          handles[h_idx] = 0;
          ++pool->total_unmaps;
        }
      }
    }
    mapped_pages[static_cast<size_t>(s)] = keep_pages;
  }

  // Keep page 0 (Global NoPE Sink-32 tokens [0..31]) mapped at its exact virtual address
  // across turns (0 ns next-turn remap, zero VMM unmap/remap churn), releasing pages [1..cur-1].
  void release_slot_keep_sink(int32_t s) {
    release_slot(s, 1u);
  }

  void destroy() {
    if (!active()) {
      pool = nullptr;
      va_base = 0;
      va_bytes = 0;
      n_slots = 0;
      n_layers = 0;
      layer_bytes = 0;
      pages_per_layer = 0;
      mapped_pages.clear();
      handles.clear();
      return;
    }
    for (int32_t s = 0; s < n_slots; ++s) {
      release_slot(s);
    }
    (void)vmm_detail::driver().cuMemAddressFree(va_base, va_bytes);
    pool = nullptr;
    va_base = 0;
    va_bytes = 0;
    n_slots = 0;
    n_layers = 0;
    layer_bytes = 0;
    pages_per_layer = 0;
    mapped_pages.clear();
    handles.clear();
  }

  ~StrataVmmSlotSet() { destroy(); }
};

}  // namespace strata

#endif  // __CUDACC__
