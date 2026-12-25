// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tp.cuh (inside namespace glimmer_tp).
// =============================================================================
// 7. Zero-Requantization Host NVFP4 Weight Slicing Helpers (0.0 Bit Error!)
// =============================================================================

// Slice rows [row_beg .. row_beg + row_cnt) of a row-major NVFP4 tensor [rows, K]
static inline glimmer_tc::HostNvfp4Segment slice_nvfp4_rows(
    const uint8_t* w_full, const uint8_t* sc_full,
    int32_t K, int32_t row_beg, int32_t row_cnt,
    float scale_2, float input_scale) {
  const size_t q_rb  = static_cast<size_t>(K >> 1);
  const size_t sc_rb = static_cast<size_t>(K >> 4);
  glimmer_tc::HostNvfp4Segment seg{};
  seg.weight       = w_full  + static_cast<size_t>(row_beg) * q_rb;
  seg.weight_scale = sc_full + static_cast<size_t>(row_beg) * sc_rb;
  seg.rows         = row_cnt;
  seg.scale_2      = scale_2;
  seg.input_scale  = input_scale;
  return seg;
}

// Slice columns [col_beg .. col_beg + col_cnt) of [N, K_full] (both col_beg & col_cnt % 16 == 0)
static inline void slice_nvfp4_cols(
    const uint8_t* w_full, const uint8_t* sc_full,
    int32_t N, int32_t K_full, int32_t col_beg, int32_t col_cnt,
    std::vector<uint8_t>& out_w, std::vector<uint8_t>& out_sc) {
  const size_t q_src_rb  = static_cast<size_t>(K_full >> 1);
  const size_t sc_src_rb = static_cast<size_t>(K_full >> 4);
  const size_t q_dst_rb  = static_cast<size_t>(col_cnt >> 1);
  const size_t sc_dst_rb = static_cast<size_t>(col_cnt >> 4);
  const size_t q_off     = static_cast<size_t>(col_beg >> 1);
  const size_t sc_off    = static_cast<size_t>(col_beg >> 4);

  out_w.resize(static_cast<size_t>(N) * q_dst_rb);
  out_sc.resize(static_cast<size_t>(N) * sc_dst_rb);
  for (int32_t r = 0; r < N; ++r) {
    std::memcpy(out_w.data()  + static_cast<size_t>(r) * q_dst_rb,
                w_full  + static_cast<size_t>(r) * q_src_rb  + q_off,  q_dst_rb);
    std::memcpy(out_sc.data() + static_cast<size_t>(r) * sc_dst_rb,
                sc_full + static_cast<size_t>(r) * sc_src_rb + sc_off, sc_dst_rb);
  }
}

// =============================================================================
// 8. Lock-Free Low-Latency Persistent Worker Pool (Ranks 1..W-1 pinned to GPUs)
// =============================================================================

struct GlimmerTpWorkerPool {
  int32_t tp_size = 1;
  int32_t dev_ids[kMaxTp]{};

  std::thread workers[kMaxTp];
  std::function<void(int32_t)> cur_fn;
  std::atomic<uint64_t> epoch{0};
  std::atomic<int32_t>  pending{0};
  std::atomic<int32_t>  sleeping{0};
  std::atomic<bool>     stop_flag{false};
  std::mutex            wake_mu;
  std::condition_variable wake_cv;
  bool                  started = false;

  void start(int32_t W, const int32_t* devs) {
    stop();
    tp_size = W;
    for (int32_t r = 0; r < W; ++r) dev_ids[r] = devs[r];
    stop_flag.store(false, std::memory_order_release);
    epoch.store(0, std::memory_order_release);
    pending.store(0, std::memory_order_release);
    sleeping.store(0, std::memory_order_release);

    for (int32_t r = 1; r < W; ++r) {
      workers[r] = std::thread([this, r]() {
        (void)cudaSetDevice(dev_ids[r]);
        uint64_t last_ep = 0;
        for (;;) {
          // Low-latency burst spin (~65536 iters ~= 2-3 ms) keeps workers hot across back-to-back steps!
          uint64_t ep = epoch.load(std::memory_order_acquire);
          int spin = 0;
          while (ep == last_ep && !stop_flag.load(std::memory_order_acquire) && spin < 65536) {
            ++spin;
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
            ep = epoch.load(std::memory_order_acquire);
          }
          if (ep == last_ep) {
            std::unique_lock<std::mutex> lk(wake_mu);
            sleeping.fetch_add(1, std::memory_order_seq_cst);
            wake_cv.wait(lk, [&]() {
              return stop_flag.load(std::memory_order_acquire) ||
                     epoch.load(std::memory_order_seq_cst) != last_ep;
            });
            sleeping.fetch_sub(1, std::memory_order_seq_cst);
            ep = epoch.load(std::memory_order_acquire);
          }
          if (stop_flag.load(std::memory_order_acquire)) break;
          if (ep != last_ep) {
            last_ep = ep;
            cur_fn(r);
            pending.fetch_sub(1, std::memory_order_release);
          }
        }
      });
    }
    started = true;
  }

  void stop() {
    if (!started) return;
    {
      std::lock_guard<std::mutex> lk(wake_mu);
      stop_flag.store(true, std::memory_order_seq_cst);
    }
    wake_cv.notify_all();
    for (int32_t r = 1; r < tp_size; ++r) {
      if (workers[r].joinable()) workers[r].join();
    }
    started = false;
  }

  // Dispatch `fn(rank)` across all ranks 0..W-1 in parallel (Rank 0 on caller thread!)
  template <typename Fn>
  void run_all(Fn&& fn) {
    if (tp_size <= 1) {
      fn(0);
      return;
    }
    cur_fn = std::forward<Fn>(fn);
    pending.store(tp_size - 1, std::memory_order_release);
    const uint64_t next_ep = epoch.load(std::memory_order_relaxed) + 1;
    epoch.store(next_ep, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(wake_mu);
      wake_cv.notify_all();
    }

    // Rank 0 runs directly on caller thread (zero thread-hop overhead!)
    (void)cudaSetDevice(dev_ids[0]);
    cur_fn(0);

    // Wait for ranks 1..W-1 to finish launching / executing
    while (pending.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
      __builtin_ia32_pause();
#elif defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#endif
    }
    (void)cudaSetDevice(dev_ids[0]);
  }

  ~GlimmerTpWorkerPool() { stop(); }
};

