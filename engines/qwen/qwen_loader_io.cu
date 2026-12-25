// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Standalone pure-host translation unit for NeuTR Strata Qwen 3.8 / Qwen 4.
// Owns PleIoRing (raw Linux io_uring O_DIRECT), PleNvmeReader, CountMinSketch4,
// LayerExpertCache (W-TinyLFU + SLRU), and SuffixNgramCache.
// Zero ggml_quant_kernels.cuh, neutr_splines.cuh, or CUDA device-code dependencies.

#include "qwen_flash_internal.cuh"

namespace strata {


bool PleIoRing::init() {
  void* bp = nullptr;
  if (posix_memalign(&bp, 4096, kMaxBatch * kSlotBufSz) != 0) return false;
  bounce = static_cast<uint8_t*>(bp);
#ifdef __linux__
  struct io_uring_params p;
  memset(&p, 0, sizeof(p));
  ring_fd = static_cast<int>(syscall(SYS_io_uring_setup, kQueueDepth, &p));
  if (ring_fd < 0) return true;
  sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
  cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  void* sqp = mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
  void* cqp = mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
  sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
  void* sqep = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
  if (sqp == MAP_FAILED || cqp == MAP_FAILED || sqep == MAP_FAILED) {
    if (sqp != MAP_FAILED) munmap(sqp, sq_ring_sz);
    if (cqp != MAP_FAILED) munmap(cqp, cq_ring_sz);
    if (sqep != MAP_FAILED) munmap(sqep, sqes_sz);
    close(ring_fd);
    ring_fd = -1;
    return true;
  }
  sq_ring = static_cast<uint8_t*>(sqp);
  cq_ring = static_cast<uint8_t*>(cqp);
  sqes_raw = sqep;
  sq_head = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.head);
  sq_tail = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.tail);
  sq_mask = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.ring_mask);
  sq_array = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.array);
  cq_head = reinterpret_cast<uint32_t*>(cq_ring + p.cq_off.head);
  cq_tail = reinterpret_cast<uint32_t*>(cq_ring + p.cq_off.tail);
  cq_mask = reinterpret_cast<uint32_t*>(cq_ring + p.cq_off.ring_mask);
  cqes_raw = cq_ring + p.cq_off.cqes;
#endif
  return true;
}

void PleIoRing::close_ring() {
#ifdef __linux__
  if (sqes_raw) { munmap(sqes_raw, sqes_sz); sqes_raw = nullptr; }
  if (cq_ring) { munmap(cq_ring, cq_ring_sz); cq_ring = nullptr; }
  if (sq_ring) { munmap(sq_ring, sq_ring_sz); sq_ring = nullptr; }
  if (ring_fd >= 0) { close(ring_fd); ring_fd = -1; }
#endif
  if (bounce) { free(bounce); bounce = nullptr; }
}

void PleNvmeReader::start_workers_and_keepalive() {
  if (!direct_ok || fd_direct < 0) return;
  if (!wp_started) {
    wp_stop = false;
    wp_gen = 0;
    wp_remaining = 0;
    for (int t = 1; t < kNumRings; ++t) {
      wp_threads[t - 1] = std::thread([this, t]() {
        uint64_t my_gen = 0;
        for (;;) {
          const MissItem* items = nullptr;
          int cnt = 0;
          {
            std::unique_lock<std::mutex> lk(wp_mu);
            wp_cv.wait(lk, [&]() { return wp_stop || wp_gen != my_gen; });
            if (wp_stop) return;
            my_gen = wp_gen;
            items = wp_ptrs[t];
            cnt = wp_cnts[t];
          }
          if (items && cnt > 0) {
            fetch_misses_on_ring(t, items, cnt, true);
          }
          {
            std::lock_guard<std::mutex> lk(wp_mu);
            if (--wp_remaining == 0) wp_done_cv.notify_one();
          }
        }
      });
    }
    wp_started = true;
  }
#ifdef __linux__
  if (!ka_started && posix_memalign(&ka_buf, 4096, 4096) == 0) {
    ka_stop = false;
    ka_armed = false;
    ka_thread = std::thread([this]() {
      const off_t probe_off = static_cast<off_t>(base_file_off & ~4095ULL);
      for (;;) {
        {
          std::unique_lock<std::mutex> lk(ka_mu);
          ka_cv.wait(lk, [&]() { return ka_stop || ka_armed; });
          if (ka_stop) return;
          // Wait 55 ms (< 100 ms NVMe APST threshold); wake immediately on disarm/stop
          ka_cv.wait_for(lk, std::chrono::milliseconds(55), [&]() { return ka_stop || !ka_armed; });
          if (ka_stop) return;
          if (!ka_armed) continue;
        }
        const ssize_t _nr = pread(fd_direct, ka_buf, 4096, probe_off);
        (void)_nr;
      }
    });
    ka_started = true;
  }
#endif
}

void PleNvmeReader::keepalive_arm() {
  if (!ka_started) return;
  {
    std::lock_guard<std::mutex> lk(ka_mu);
    ka_armed = true;
  }
  ka_cv.notify_one();
}

void PleNvmeReader::keepalive_disarm() {
  if (!ka_started) return;
  {
    std::lock_guard<std::mutex> lk(ka_mu);
    ka_armed = false;
  }
  ka_cv.notify_one();
}

bool PleNvmeReader::open_file(const char* path, uint64_t file_off, int32_t rb, int32_t qt, int32_t hd, size_t cache_mb) {
  close_all();
  if (!path || !path[0] || rb <= 0 || rb > 120) return false;
  fd_buf = open(path, O_RDONLY);
  if (fd_buf < 0) return false;
  direct_ok = false;
#if defined(__linux__) && defined(O_DIRECT)
  fd_direct = open(path, O_RDONLY | O_DIRECT);
  if (fd_direct >= 0) {
    void* probe = nullptr;
    if (posix_memalign(&probe, 4096, 4096) == 0) {
      ssize_t n = pread(fd_direct, probe, 4096, static_cast<off_t>(file_off & ~4095ULL));
      free(probe);
      if (n >= rb) direct_ok = true;
    }
    if (!direct_ok) { close(fd_direct); fd_direct = -1; }
  }
#endif
  base_file_off = file_off;
  row_bytes = rb;
  qtype = qt;
  head_dim = hd;

  if (cache_mb > 0) {
    size_t want_slots = (cache_mb * 1024ULL * 1024ULL) / sizeof(PleCacheSlot);
    size_t pow2 = 1024;
    while ((pow2 << 1) <= want_slots) pow2 <<= 1;
    void* cp = nullptr;
    if (posix_memalign(&cp, 4096, pow2 * sizeof(PleCacheSlot)) == 0) {
      memset(cp, 0, pow2 * sizeof(PleCacheSlot));
      cache = static_cast<PleCacheSlot*>(cp);
      cache_slots = pow2;
      cache_mask = static_cast<uint64_t>(pow2 - 1);
      cache_nbytes = pow2 * sizeof(PleCacheSlot);
      int bits = 0;
      for (size_t v = pow2; v > 1; v >>= 1) ++bits;
      cache_shift = 64 - bits;
    }
  }

  for (int i = 0; i < kNumRings; ++i) {
    if (!rings[i].init()) { close_all(); return false; }
  }
  start_workers_and_keepalive();
  active = true;
  return true;
}

void PleNvmeReader::close_all() {
  if (ka_started) {
    {
      std::lock_guard<std::mutex> lk(ka_mu);
      ka_stop = true;
      ka_armed = false;
    }
    ka_cv.notify_all();
    if (ka_thread.joinable()) ka_thread.join();
    ka_started = false;
  }
  if (ka_buf) { free(ka_buf); ka_buf = nullptr; }
  if (wp_started) {
    {
      std::lock_guard<std::mutex> lk(wp_mu);
      wp_stop = true;
    }
    wp_cv.notify_all();
    for (int t = 0; t < kNumRings - 1; ++t) {
      if (wp_threads[t].joinable()) wp_threads[t].join();
    }
    wp_started = false;
  }
  for (int i = 0; i < kNumRings; ++i) rings[i].close_ring();
  if (cache) { free(cache); cache = nullptr; }
  cache_slots = 0; cache_mask = 0; cache_nbytes = 0;
  if (fd_direct >= 0) { close(fd_direct); fd_direct = -1; }
  if (fd_buf >= 0) { close(fd_buf); fd_buf = -1; }
  active = false;
  direct_ok = false;
}

PleNvmeReader::~PleNvmeReader() { close_all(); }

void PleNvmeReader::fetch_misses_on_ring(int ring_idx, const MissItem* items, int count, bool update_cache) {
  PleIoRing& R = rings[ring_idx];
  const int use_fd = direct_ok ? fd_direct : fd_buf;
  const int rb = row_bytes;
  int off = 0;
  while (off < count) {
    const int batch = std::min<int>(static_cast<int>(PleIoRing::kMaxBatch), count - off);
#ifdef __linux__
    if (direct_ok && R.ring_fd >= 0) {
      auto* sqes = static_cast<struct io_uring_sqe*>(R.sqes_raw);
      auto* cqes = static_cast<struct io_uring_cqe*>(R.cqes_raw);
      uint32_t tail = *R.sq_tail;
      const uint32_t smask = *R.sq_mask;
      uint32_t in_off[PleIoRing::kMaxBatch];
      for (int i = 0; i < batch; ++i) {
        const uint64_t boff = base_file_off + items[off + i].row * static_cast<uint64_t>(rb);
        const uint64_t poff = boff & ~4095ULL;
        const uint32_t pin = static_cast<uint32_t>(boff & 4095ULL);
        const uint32_t rlen = (pin + static_cast<uint32_t>(rb) <= 4096u) ? 4096u : 8192u;
        in_off[i] = pin;
        const uint32_t idx = tail & smask;
        struct io_uring_sqe& sqe = sqes[idx];
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ;
        sqe.fd = use_fd;
        sqe.off = poff;
        sqe.addr = reinterpret_cast<uint64_t>(R.bounce + static_cast<size_t>(i) * PleIoRing::kSlotBufSz);
        sqe.len = rlen;
        sqe.user_data = static_cast<uint64_t>(i);
        R.sq_array[idx] = idx;
        ++tail;
      }
      std::atomic_thread_fence(std::memory_order_release);
      *R.sq_tail = tail;
      int done = 0;
      int to_submit = batch;
      while (done < batch) {
        long ret = syscall(SYS_io_uring_enter, R.ring_fd, to_submit, batch - done, IORING_ENTER_GETEVENTS, nullptr, 0);
        if (ret < 0 && errno == EINTR) continue;
        to_submit = 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        uint32_t ch = *R.cq_head;
        const uint32_t ct = *R.cq_tail;
        const uint32_t cmask = *R.cq_mask;
        while (ch != ct) {
          const struct io_uring_cqe& cqe = cqes[ch & cmask];
          const int i = static_cast<int>(cqe.user_data);
          const MissItem& it = items[off + i];
          const uint8_t* src_row = R.bounce + static_cast<size_t>(i) * PleIoRing::kSlotBufSz + in_off[i];
          if (cqe.res < static_cast<int32_t>(in_off[i] + rb)) {
            uint8_t tmp[128];
            const uint64_t boff = base_file_off + it.row * static_cast<uint64_t>(rb);
            { const ssize_t _nr = pread(fd_buf, tmp, static_cast<size_t>(rb), static_cast<off_t>(boff)); (void)_nr; }
            if (update_cache && cache) {
              memcpy(cache[it.slot].data, tmp, static_cast<size_t>(rb));
              cache[it.slot].key_p1 = it.row + 1;
            }
            if (it.dst) loader_cpu_dequant_row(qtype, tmp, it.dst, head_dim);
          } else {
            if (update_cache && cache) {
              memcpy(cache[it.slot].data, src_row, static_cast<size_t>(rb));
              cache[it.slot].key_p1 = it.row + 1;
            }
            if (it.dst) loader_cpu_dequant_row(qtype, src_row, it.dst, head_dim);
          }
          ++ch;
          ++done;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *R.cq_head = ch;
      }
      off += batch;
      continue;
    }
#endif
    uint8_t tmp[128];
    for (int i = 0; i < batch; ++i) {
      const MissItem& it = items[off + i];
      const uint64_t boff = base_file_off + it.row * static_cast<uint64_t>(rb);
      { const ssize_t _nr = pread(fd_buf, tmp, static_cast<size_t>(rb), static_cast<off_t>(boff)); (void)_nr; }
      if (update_cache && cache) {
        memcpy(cache[it.slot].data, tmp, static_cast<size_t>(rb));
        cache[it.slot].key_p1 = it.row + 1;
      }
      if (it.dst) loader_cpu_dequant_row(qtype, tmp, it.dst, head_dim);
    }
    off += batch;
  }
}

void PleNvmeReader::fetch_misses(const std::vector<MissItem>& misses) {
  const int n = static_cast<int>(misses.size());
  if (n == 0) return;
  if (n < 4 || !direct_ok) {
    cache_misses += static_cast<uint64_t>(n);
    fetch_misses_on_ring(0, misses.data(), n, true);
    return;
  }
  // Deduplicate identical rows, sort ascending by row (NVMe LBA order), and partition into
  // disjoint cache-slot buckets (slot & (kNumRings - 1)) -> 0 data races, full cache warmup!
  std::vector<int> order(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return misses[static_cast<size_t>(a)].row < misses[static_cast<size_t>(b)].row;
  });
  std::vector<MissItem> buckets[kNumRings];
  const bool use_par = (n >= 32 && wp_started);
  if (use_par) {
    for (int t = 0; t < kNumRings; ++t) buckets[t].reserve(static_cast<size_t>(n / kNumRings + 16));
  } else {
    buckets[0].reserve(static_cast<size_t>(n));
  }
  std::vector<std::pair<float*, float*>> dups;
  dups.reserve(static_cast<size_t>(n / 2));
  uint64_t unique_cnt = 0;
  for (int idx = 0; idx < n; ) {
    // Pick first non-null dst representative if any exists in the duplicate group
    int rep_pos = idx;
    if (misses[static_cast<size_t>(order[static_cast<size_t>(idx)])].dst == nullptr) {
      int k = idx + 1;
      while (k < n && misses[static_cast<size_t>(order[static_cast<size_t>(k)])].row ==
                      misses[static_cast<size_t>(order[static_cast<size_t>(idx)])].row) {
        if (misses[static_cast<size_t>(order[static_cast<size_t>(k)])].dst != nullptr) { rep_pos = k; break; }
        ++k;
      }
    }
    const MissItem& rep = misses[static_cast<size_t>(order[static_cast<size_t>(rep_pos)])];
    const int b = use_par
        ? (cache ? static_cast<int>(rep.slot & static_cast<size_t>(kNumRings - 1))
                 : static_cast<int>(unique_cnt & static_cast<uint64_t>(kNumRings - 1)))
        : 0;
    buckets[b].push_back(rep);
    ++unique_cnt;
    int j = idx;
    while (j < n && misses[static_cast<size_t>(order[static_cast<size_t>(j)])].row == rep.row) {
      if (j != rep_pos) {
        float* ddst = misses[static_cast<size_t>(order[static_cast<size_t>(j)])].dst;
        if (ddst && rep.dst) dups.emplace_back(ddst, rep.dst);
      }
      ++j;
    }
    idx = j;
  }
  cache_misses += unique_cnt;
  if (use_par) {
    {
      std::lock_guard<std::mutex> lk(wp_mu);
      for (int t = 1; t < kNumRings; ++t) {
        wp_ptrs[t] = buckets[t].empty() ? nullptr : buckets[t].data();
        wp_cnts[t] = static_cast<int>(buckets[t].size());
      }
      wp_remaining = kNumRings - 1;
      ++wp_gen;
    }
    wp_cv.notify_all();
    if (!buckets[0].empty()) {
      fetch_misses_on_ring(0, buckets[0].data(), static_cast<int>(buckets[0].size()), true);
    }
    {
      std::unique_lock<std::mutex> lk(wp_mu);
      wp_done_cv.wait(lk, [&]() { return wp_remaining == 0; });
    }
  } else if (!buckets[0].empty()) {
    fetch_misses_on_ring(0, buckets[0].data(), static_cast<int>(buckets[0].size()), true);
  }
  const size_t hd_bytes = static_cast<size_t>(head_dim) * sizeof(float);
  for (const auto& d : dups) {
    memcpy(d.first, d.second, hd_bytes);
  }
}

void CountMinSketch4::reset() {
  memset(tbl, 0, sizeof(tbl));
  accesses = 0;
}

uint8_t CountMinSketch4::increment(int32_t key) {
  uint8_t m = 15;
  const uint32_t uk = static_cast<uint32_t>(key);
  for (int r = 0; r < kRows; ++r) {
    uint8_t& c = tbl[r][hash_row(uk, r)];
    if (c < 15) ++c;
    if (c < m) m = c;
  }
  if (++accesses >= reset_window) {
    accesses = 0;
    for (int r = 0; r < kRows; ++r) {
      for (int i = 0; i < kWidth; ++i) tbl[r][i] >>= 1;
    }
  }
  return m;
}

void LayerExpertCache::init(int32_t ne, int32_t slots, int32_t pol, int64_t gb, int64_t ub, int64_t db,
          uint8_t* pool, const uint8_t* hg, const uint8_t* hu, const uint8_t* hd) {
  n_experts = ne;
  n_slots = slots;
  policy = pol;
  gate_exp_bytes = gb;
  up_exp_bytes = ub;
  down_exp_bytes = db;
  auto align256 = [](int64_t x) -> int64_t { return (x + 255) & ~int64_t(255); };
  aligned_gb = align256(gb);
  aligned_ub = align256(ub);
  slot_stride = aligned_gb + aligned_ub + align256(db);
  pool_base = pool;
  host_gate_base = hg;
  host_up_base = hu;
  host_down_base = hd;

  if (pol == 1 && slots > 16) {
    // Adaptive MoE W-TinyLFU: 75% Window-LRU (holds full active-prompt ~60-expert decode working set
    // with zero thrashing!) + 25% Main SLRU (globally hot experts protected by TinyLFU frequency filter!)
    win_cap = std::max(8, (slots * 3) / 4);
    const int32_t main_cap = slots - win_cap;
    const int32_t min_prob = std::min(main_cap, std::max(4, main_cap / 5));
    protected_cap = (main_cap > min_prob) ? (main_cap - min_prob) : 0;
  } else if (pol == 1) {
    win_cap = 0;
    const int32_t min_prob = std::min(slots, std::max(4, slots / 5));
    protected_cap = (slots > min_prob) ? (slots - min_prob) : 0;
  } else {
    win_cap = 0;
    protected_cap = 0;
  }

  slot_iters.resize(static_cast<size_t>(slots));
  slot_seg.assign(static_cast<size_t>(slots), 3);
  slot_gen.assign(static_cast<size_t>(slots), 0);
  slot_to_expert.assign(static_cast<size_t>(slots), -1);
  expert_to_slot.assign(static_cast<size_t>(ne), -1);
  reset();
}

void LayerExpertCache::reset() {
  free_slots.clear();
  win_slots.clear();
  prob_slots.clear();
  prot_slots.clear();
  cur_gen = 0;
  cms.reset();
  std::fill(slot_seg.begin(), slot_seg.end(), 3);
  std::fill(slot_gen.begin(), slot_gen.end(), 0);
  std::fill(slot_to_expert.begin(), slot_to_expert.end(), -1);
  std::fill(expert_to_slot.begin(), expert_to_slot.end(), -1);
  for (int32_t s = 0; s < n_slots; ++s) {
    free_slots.push_back(s);
    slot_iters[static_cast<size_t>(s)] = std::prev(free_slots.end());
  }
}

void LayerExpertCache::touch_hit(int32_t slot, int32_t eid) {
  slot_gen[static_cast<size_t>(slot)] = cur_gen;
  if (policy == 1) cms.increment(eid);
  const uint8_t seg = slot_seg[static_cast<size_t>(slot)];
  if (seg == 2) {
    win_slots.splice(win_slots.begin(), win_slots, slot_iters[static_cast<size_t>(slot)]);
  } else if (seg == 1) {
    prot_slots.splice(prot_slots.begin(), prot_slots, slot_iters[static_cast<size_t>(slot)]);
  } else if (policy == 1 && protected_cap > 0) {
    prob_slots.erase(slot_iters[static_cast<size_t>(slot)]);
    prot_slots.push_front(slot);
    slot_iters[static_cast<size_t>(slot)] = prot_slots.begin();
    slot_seg[static_cast<size_t>(slot)] = 1;
    if (static_cast<int32_t>(prot_slots.size()) > protected_cap) {
      const int32_t dem = prot_slots.back();
      prot_slots.pop_back();
      prob_slots.push_front(dem);
      slot_iters[static_cast<size_t>(dem)] = prob_slots.begin();
      slot_seg[static_cast<size_t>(dem)] = 0;
    }
  } else {
    prob_slots.splice(prob_slots.begin(), prob_slots, slot_iters[static_cast<size_t>(slot)]);
  }
}

int32_t LayerExpertCache::resolve_miss(int32_t eid, bool allow_bypass) {
  uint8_t cand_freq = 1;
  if (policy == 1) cand_freq = cms.increment(eid);

  // 1. Fast path: unallocated free slot available
  if (!free_slots.empty()) {
    const int32_t s = free_slots.front();
    free_slots.pop_front();
    if (win_cap > 0 && static_cast<int32_t>(win_slots.size()) < win_cap) {
      win_slots.push_front(s);
      slot_iters[static_cast<size_t>(s)] = win_slots.begin();
      slot_seg[static_cast<size_t>(s)] = 2;
    } else {
      prob_slots.push_front(s);
      slot_iters[static_cast<size_t>(s)] = prob_slots.begin();
      slot_seg[static_cast<size_t>(s)] = 0;
    }
    slot_to_expert[static_cast<size_t>(s)] = eid;
    expert_to_slot[static_cast<size_t>(eid)] = s;
    slot_gen[static_cast<size_t>(s)] = cur_gen;
    return s;
  }

  auto find_unpinned = [&](const std::list<int32_t>& lst) -> int32_t {
    for (auto it = lst.rbegin(); it != lst.rend(); ++it) {
      if (slot_gen[static_cast<size_t>(*it)] != cur_gen) return *it;
    }
    return -1;
  };

  int32_t m_vic = find_unpinned(prob_slots);
  uint8_t m_from_prot = 0;
  if (m_vic < 0) {
    m_vic = find_unpinned(prot_slots);
    m_from_prot = (m_vic >= 0) ? 1 : 0;
  }

  // 2. True W-TinyLFU (Window-LRU + Main SLRU): admit miss unconditionally into Window MRU,
  //    and let the evicted Window LRU candidate compete via TinyLFU against the Main SLRU victim!
  if (policy == 1 && win_cap > 0) {
    const int32_t w_vic = find_unpinned(win_slots);
    if (w_vic >= 0) {
      const int32_t w_exp = slot_to_expert[static_cast<size_t>(w_vic)];
      if (m_vic >= 0) {
        const int32_t m_exp = slot_to_expert[static_cast<size_t>(m_vic)];
        if (cms.estimate(w_exp) >= cms.estimate(m_exp)) {
          // Promote w_vic (keeps w_exp resident!) -> Main Probation MRU; evict m_exp; admit eid into Window MRU!
          win_slots.erase(slot_iters[static_cast<size_t>(w_vic)]);
          prob_slots.push_front(w_vic);
          slot_iters[static_cast<size_t>(w_vic)] = prob_slots.begin();
          slot_seg[static_cast<size_t>(w_vic)] = 0;

          if (m_exp >= 0) expert_to_slot[static_cast<size_t>(m_exp)] = -1;
          if (m_from_prot) prot_slots.erase(slot_iters[static_cast<size_t>(m_vic)]);
          else             prob_slots.erase(slot_iters[static_cast<size_t>(m_vic)]);
          win_slots.push_front(m_vic);
          slot_iters[static_cast<size_t>(m_vic)] = win_slots.begin();
          slot_seg[static_cast<size_t>(m_vic)] = 2;
          slot_to_expert[static_cast<size_t>(m_vic)] = eid;
          expert_to_slot[static_cast<size_t>(eid)] = m_vic;
          slot_gen[static_cast<size_t>(m_vic)] = cur_gen;
          return m_vic;
        }
      }
      // Window victim loses to hot Main victim -> evict w_exp in-place & admit eid into Window MRU!
      if (w_exp >= 0) expert_to_slot[static_cast<size_t>(w_exp)] = -1;
      win_slots.splice(win_slots.begin(), win_slots, slot_iters[static_cast<size_t>(w_vic)]);
      slot_to_expert[static_cast<size_t>(w_vic)] = eid;
      expert_to_slot[static_cast<size_t>(eid)] = w_vic;
      slot_gen[static_cast<size_t>(w_vic)] = cur_gen;
      return w_vic;
    }
    // All window slots pinned in current large batch -> fall through to Main victim with TinyLFU bypass guard
  }

  // 3. Fallback (classic LRU, tiny slots<=16 cache, or saturated window during large prefill chunk)
  if (m_vic < 0) return -1;
  const int32_t old_exp = slot_to_expert[static_cast<size_t>(m_vic)];
  if (policy == 1 && allow_bypass && old_exp >= 0 && cand_freq < cms.estimate(old_exp)) {
    return -1;
  }
  if (old_exp >= 0) expert_to_slot[static_cast<size_t>(old_exp)] = -1;
  if (m_from_prot) {
    prot_slots.erase(slot_iters[static_cast<size_t>(m_vic)]);
    prob_slots.push_front(m_vic);
    slot_iters[static_cast<size_t>(m_vic)] = prob_slots.begin();
    slot_seg[static_cast<size_t>(m_vic)] = 0;
  } else {
    prob_slots.splice(prob_slots.begin(), prob_slots, slot_iters[static_cast<size_t>(m_vic)]);
  }
  slot_to_expert[static_cast<size_t>(m_vic)] = eid;
  expert_to_slot[static_cast<size_t>(eid)] = m_vic;
  slot_gen[static_cast<size_t>(m_vic)] = cur_gen;
  return m_vic;
}

void SuffixNgramCache::clear_all() {
  ring_toks.clear();
  cur_toks.clear();
  map5.clear();
  map4.clear();
  map3.clear();
  start_map2.clear();
  cur_map2.clear();
}

void SuffixNgramCache::rebuild_ring_maps() {
  map5.clear();
  map4.clear();
  map3.clear();
  start_map2.clear();
  const int n = static_cast<int>(ring_toks.size());
  for (int p = 1; p + 1 < n; ++p) {
    if (ring_toks[p + 1] < 0 || ring_toks[p] < 0 || ring_toks[p - 1] < 0) continue;
    if (p == 1 || ring_toks[p - 2] < 0) {
      start_map2[hash2(ring_toks[p - 1], ring_toks[p])] = p;
    }
    if (p >= 2 && ring_toks[p - 2] >= 0) {
      map3[hash3(ring_toks[p - 2], ring_toks[p - 1], ring_toks[p])] = p;
      if (p >= 3 && ring_toks[p - 3] >= 0) {
        map4[hash4(ring_toks[p - 3], ring_toks[p - 2], ring_toks[p - 1], ring_toks[p])] = p;
        if (p >= 4 && ring_toks[p - 4] >= 0) {
          map5[hash5(ring_toks[p - 4], ring_toks[p - 3], ring_toks[p - 2], ring_toks[p - 1], ring_toks[p])] = p;
        }
      }
    }
  }
}

void SuffixNgramCache::begin_request() {
  cur_toks.clear();
  cur_map2.clear();
  if (!ring_toks.empty() && ring_toks.back() >= 0) {
    ring_toks.push_back(-1);
  }
  if (ring_toks.size() > kMaxRing) {
    const size_t drop = ring_toks.size() - (kMaxRing / 2);
    ring_toks.erase(ring_toks.begin(), ring_toks.begin() + static_cast<ptrdiff_t>(drop));
    rebuild_ring_maps();
  }
}

void SuffixNgramCache::push_token(int32_t tok) {
  if (tok < 0) return;
  // Index previous tail (which now has known continuation `tok`!) BEFORE appending `tok`
  const int rn = static_cast<int>(ring_toks.size());
  if (rn >= 2 && ring_toks[rn - 1] >= 0 && ring_toks[rn - 2] >= 0) {
    const int p = rn - 1;
    if (p == 1 || ring_toks[p - 2] < 0) {
      start_map2[hash2(ring_toks[p - 1], ring_toks[p])] = p;
    }
    if (p >= 2 && ring_toks[p - 2] >= 0) {
      map3[hash3(ring_toks[p - 2], ring_toks[p - 1], ring_toks[p])] = p;
      if (p >= 3 && ring_toks[p - 3] >= 0) {
        map4[hash4(ring_toks[p - 3], ring_toks[p - 2], ring_toks[p - 1], ring_toks[p])] = p;
        if (p >= 4 && ring_toks[p - 4] >= 0) {
          map5[hash5(ring_toks[p - 4], ring_toks[p - 3], ring_toks[p - 2], ring_toks[p - 1], ring_toks[p])] = p;
        }
      }
    }
  }
  ring_toks.push_back(tok);

  const int cn = static_cast<int>(cur_toks.size());
  if (cn >= 2) {
    cur_map2[hash2(cur_toks[cn - 2], cur_toks[cn - 1])] = cn - 1;
  }
  cur_toks.push_back(tok);
}

int32_t SuffixNgramCache::propose(int32_t max_k_strong, int32_t max_k_weak, bool allow_short_grams, int32_t* out_drafts) const {
  if (max_k_strong <= 0) return 0;
  const int cn = static_cast<int>(cur_toks.size());
  const int rn = static_cast<int>(ring_toks.size());

  // 0. Adaptive 5..16-gram session-wide lookup (high precision; scales K to 11/15 ONLY on >=7/>=10-tok exact matches!)
  if (cn >= 5 && rn >= 6) {
    const int32_t t0 = cur_toks[cn - 5], t1 = cur_toks[cn - 4], t2 = cur_toks[cn - 3],
                  t3 = cur_toks[cn - 2], t4 = cur_toks[cn - 1];
    auto it = map5.find(hash5(t0, t1, t2, t3, t4));
    if (it != map5.end()) {
      const int p = it->second;
      if (p >= 4 && p + 1 < rn &&
          ring_toks[p - 4] == t0 && ring_toks[p - 3] == t1 &&
          ring_toks[p - 2] == t2 && ring_toks[p - 1] == t3 && ring_toks[p] == t4) {
        // Extend backward up to 16 tokens to measure match confidence!
        int mlen = 5;
        while (mlen < 16 && p >= mlen && cn > mlen &&
               ring_toks[p - mlen] >= 0 && ring_toks[p - mlen] == cur_toks[cn - 1 - mlen]) {
          ++mlen;
        }
        // Adaptive cap: 5..6-gram -> K<=7; 7..9-gram -> K<=11; >=10-gram -> K<=15
        int32_t cap_k = (mlen >= 10) ? 15 : ((mlen >= 7) ? 11 : 7);
        if (cap_k > max_k_strong) cap_k = max_k_strong;
        int32_t k = 0;
        while (k < cap_k && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
          out_drafts[k++] = ring_toks[p + 1 + k];
        }
        // Graph-friendly bucketing above K=7: only capture M=12 (K=11) & M=16 (K=15)!
        if (k >= 15) k = 15;
        else if (k >= 11) k = 11;
        else if (k > 7) k = 7;
        if (k > 0) return k;
      }
    }
  }

  // 1. 4-gram session-wide lookup (used when MTP drafter is inactive or for short prompts len == 4)
  if ((allow_short_grams || cn == 4) && cn >= 4 && rn >= 5) {
    const int32_t t0 = cur_toks[cn - 4], t1 = cur_toks[cn - 3], t2 = cur_toks[cn - 2], t3 = cur_toks[cn - 1];
    auto it = map4.find(hash4(t0, t1, t2, t3));
    if (it != map4.end()) {
      const int p = it->second;
      if (p >= 3 && p + 1 < rn &&
          ring_toks[p - 3] == t0 && ring_toks[p - 2] == t1 &&
          ring_toks[p - 1] == t2 && ring_toks[p] == t3) {
        int32_t k = 0;
        while (k < max_k_strong && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
          out_drafts[k++] = ring_toks[p + 1 + k];
        }
        if (k > 0) return k;
      }
    }
  }

  // 2. 3-gram session-wide lookup (disabled when MTP drafter is active to avoid Pass-1 false positives)
  if (allow_short_grams && cn >= 3 && rn >= 4) {
    const int32_t t1 = cur_toks[cn - 3], t2 = cur_toks[cn - 2], t3 = cur_toks[cn - 1];
    auto it = map3.find(hash3(t1, t2, t3));
    if (it != map3.end()) {
      const int p = it->second;
      if (p >= 2 && p + 1 < rn &&
          ring_toks[p - 2] == t1 && ring_toks[p - 1] == t2 && ring_toks[p] == t3) {
        int32_t k = 0;
        while (k < max_k_strong && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
          out_drafts[k++] = ring_toks[p + 1 + k];
        }
        if (k > 0) return k;
      }
    }
  }

  // 3. Request-start 2-gram lookup (for repeated 1-token prompts like [9707] tg16->tg32->tg64)
  if (cn == 2 && rn >= 3) {
    const int32_t t2 = cur_toks[0], t3 = cur_toks[1];
    auto it = start_map2.find(hash2(t2, t3));
    if (it != start_map2.end()) {
      const int p = it->second;
      if (p >= 1 && p + 1 < rn && ring_toks[p - 1] == t2 && ring_toks[p] == t3) {
        int32_t k = 0;
        while (k < max_k_strong && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
          out_drafts[k++] = ring_toks[p + 1 + k];
        }
        if (k > 0) return k;
      }
    }
  }

  // 4. Current-request 2-gram lookup (local repetition / JSON / code loops)
  if (cn >= 3 && max_k_weak > 0) {
    const int32_t t2 = cur_toks[cn - 2], t3 = cur_toks[cn - 1];
    auto it = cur_map2.find(hash2(t2, t3));
    if (it != cur_map2.end()) {
      const int p = it->second;
      if (p >= 1 && p + 1 < cn && cur_toks[p - 1] == t2 && cur_toks[p] == t3) {
        int32_t k = 0;
        while (k < max_k_weak && p + 1 + k < cn) {
          out_drafts[k++] = cur_toks[p + 1 + k];
        }
        if (k > 0) return k;
      }
    }
  }
  return 0;
}

}  // namespace strata
