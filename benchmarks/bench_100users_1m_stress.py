#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""100-Developer x 1M-Token Real 20-Turn Tool-Calling Coding Stress Test.

Runs 100 genuinely distinct real-world software engineering sessions (`dev_000`
.. `dev_099`, `100 x 1M = 100M` live indexed `ORB1` code tokens simultaneously
on ONE GPU server `:8091`), each authenticated with its own distinct Bearer API
key (100 unique SHA-256 `owner_hash` tenants).

Key authenticity & performance guarantees:
  - 100 genuinely distinct software engineering projects across 10 languages
    (Python, TypeScript, Go, Rust, Zig, CUDA, C++, SQL, Terraform, YAML/K8s):
    unique project slugs (`oauth2-pkce`, `stripe-ledger`, `vmm-kv-pager`,
    `raft-wal-compactor`, `ebpf-xdp-filter`, ...), unique language-accurate
    source files, CI logs, unified git diffs, domain-authentic symbol names,
    and varied natural developer prompts.
  - Disjoint real-world open-source codebase slices harvested from the host
    (`/usr/lib/python3*`, `dist-packages`, `/usr/local/cuda/include`,
    `/usr/include`, and the local NeuTR Zig/CUDA/Python/C++ tree),
    streamed at < 50 MiB client RSS.
  - 20-turn concurrent multi-turn coding loop (`--turns 20`, `2,000` live SSE
    streaming turns!) with 4 real repo tools (`read_file_symbol`,
    `grep_codebase`, `git_commit_diff`, `run_project_tests`) and dynamic
    counted tool calls (`total_tool_calls`, `valid_tool_calls`,
    `tool_calls_by_name`, `expected_tool_calls: null`):
      - Cold `ORB1` recall (`orbital_recall_budget_tokens=2048`, `top_k=8`) ONLY
        on cold-recall turns (Turn 1 Commit v2 diff recall + midpoint Turn 10
        buried incident error-code recall); ALL other 18 turns are strictly
        append-only with identical Token-0 tool schemas so Glimmer's GPU+RAM
        Radix Prefix Cache hits ~85-95% across turns!
      - Zero secret leakage in deterministic repo tool responses.
      - Default `--max-slots 32`, `--max-context 200000 --max-tokens 200000`,
        and GPU+RAM Radix Prefix Cache enabled (`--prefix-cache-slots 128`,
        `--prefix-cache-gpu-slots 32`, `--prefix-cache-max-mb 4096`).
  - Wave B: 20 concurrent cross-repo multi-tenant isolation probes -> asserts
    20/20 blocked (`403`/`404`), 0 cross-repo secret leaks, victims intact.
  - Real-time line-buffered JSONL telemetry (`--live-events-jsonl`) with
    `project`, `lang`, 250ms `/health` snapshots, per-turn deltas, dynamic tool
    counts & prefix-cache hit stats.
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import datetime
import gc
import glob
import hashlib
import http.server
import json
import math
import os
import random
import re
import resource
import secrets
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Strict Port Allowlist & Protocol Constants
# ---------------------------------------------------------------------------

FORBIDDEN_PORTS = frozenset(
    {8082, 8085, 8086, 8089, 8090, 8094, 8095, 8096, 8097, 8099, 18080, 18081}
)

DEFAULT_PORT = 8091
DEFAULT_SEED = 20261225
DEFAULT_USERS = 100
DEFAULT_TOKENS_PER_USER = 1_000_000
DEFAULT_TURNS_PER_USER = 20
DEFAULT_ISOLATION_PROBES = 20
DEFAULT_MAX_SLOTS = 32
DEFAULT_MAX_CONTEXT = 200_000
DEFAULT_MAX_QUEUE_DEPTH = 256
DEFAULT_MAX_TOKENS = 200_000
DEFAULT_ORBITAL_TOP_K = 8
DEFAULT_ORBITAL_RECALL_BUDGET = 2048
DEFAULT_PREFIX_CACHE_SLOTS = 128
DEFAULT_PREFIX_CACHE_MAX_MB = 4096
DEFAULT_PREFIX_CACHE_GPU_SLOTS = 32
DEFAULT_PREFIX_CACHE_GPU_RESERVE = 4096

# Calibrated Glimmer BPE byte-per-token estimate for multi-language source/diffs
DEFAULT_CODE_BYTES_PER_TOKEN = 3.60

CODE_EXTENSIONS = frozenset(
    {
        ".py", ".zig", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp",
        ".ts", ".tsx", ".js", ".go", ".rs", ".sql", ".tf", ".yaml", ".yml",
        ".md", ".json", ".sh", ".toml",
    }
)
SKIP_DIR_NAMES = frozenset(
    {
        ".git", "zig-cache", ".zig-cache", "zig-out", "__pycache__",
        "node_modules", ".venv", "venv", "build", "dist", "target",
        ".pytest_cache", ".mypy_cache", "test_data", "tests_data",
    }
)

# ---------------------------------------------------------------------------
# 100 Genuinely Distinct Real-World Software Engineering Projects (10 Languages)
# Tuple: (slug, lang, incident_file, refactor_file, err_symbol, policy_symbol,
#         test_suite, incident_context, refactor_summary)
# ---------------------------------------------------------------------------

PROJECTS_100: Tuple[Tuple[str, str, str, str, str, str, str, str, str], ...] = (
    ("oauth2-pkce", "Go", "pkg/auth/pkce_verifier.go", "pkg/auth/token_policy.go", "PKCE_REPLAY_ERR_CODE", "PKCE_ROTATION_PROFILE", "TestOAuth2PkceRotation", "duplicate code_verifier replay during mobile login", "tighten PKCE S256 token rotation window"),
    ("stripe-ledger", "TypeScript", "src/ledger/idempotency_guard.ts", "src/ledger/settlement_policy.ts", "LEDGER_IDEMPOTENCY_ERR", "SETTLEMENT_LOCK_MODE", "stripeLedgerSettlementSpec", "double-charge race on retryable webhook", "switch ledger posting to strict serializable lock"),
    ("vmm-kv-pager", "Zig", "src/vmm_kv_pager.zig", "src/vmm_eviction_policy.zig", "VMM_PAGE_FAULT_CODE", "VMM_EVICTION_PROFILE", "test_vmm_kv_pager_eviction", "CUDA virtual address range page unmap stall", "move KV slab eviction to low-watermark pin policy"),
    ("pg-migrator", "SQL", "migrations/0042_lock_timeout.sql", "migrations/0089_online_ddl_cfg.sql", "PG_LOCK_ABORT_CODE", "DDL_RETRY_STRATEGY", "pg_migrator_online_ddl_test", "ACCESS EXCLUSIVE lock timeout on orders table", "adopt concurrent index build with backoff strategy"),
    ("grpc-ewma-lb", "Go", "internal/lb/ewma_picker.go", "internal/lb/outlier_policy.go", "EWMA_EJECT_ERR_CODE", "OUTLIER_DECAY_PROFILE", "TestGrpcEwmaOutlierPicker", "tail-latency spike caused cascading backend ejection", "rebalance EWMA decay horizon for bursty RPCs"),
    ("llvm-regalloc", "C++", "lib/CodeGen/LiveRangeSplit.cpp", "lib/CodeGen/SpillCostPolicy.cpp", "REGALLOC_SPILL_DIAG", "SPILL_WEIGHT_PROFILE", "RegAllocSpillPolicyTest", "unexpected local stack spill in hot inner loop", "raise loop-nest spill weight multiplier"),
    ("raft-wal-compactor", "Rust", "src/raft/wal_integrity.rs", "src/raft/compaction_policy.rs", "WAL_CRC_FAULT_CODE", "COMPACTION_QUORUM_MODE", "raft_wal_compaction_tests", "truncated WAL frame after abrupt leader failover", "require fsync quorum barrier before log truncation"),
    ("ebpf-xdp-filter", "C++", "bpf/xdp_syn_guard.c", "bpf/xdp_rate_policy.h", "XDP_DROP_REASON_CODE", "RINGBUF_FLUSH_PROFILE", "xdp_syn_filter_suite", "SYN flood burst exhausted per-CPU ring buffer", "switch XDP drop telemetry to batched ring flush"),
    ("s3-multipart-sync", "Python", "sync/multipart_etag.py", "sync/upload_retry_policy.py", "MPU_ETAG_MISMATCH_ERR", "PART_CONCURRENCY_MODE", "test_s3_multipart_sync", "part checksum mismatch on cross-region copy", "enable adaptive part concurrency with SHA256 verify"),
    ("wasm-jit-tier2", "Rust", "crates/jit/src/stack_guard.rs", "crates/jit/src/inline_policy.rs", "WASM_TRAP_GUARD_CODE", "TIER2_INLINE_PROFILE", "wasm_jit_tier2_inline_tests", "stack overflow trap in indirect call trampoline", "cap tier-2 polymorphic inline budget"),
    ("redis-aof-rewrite", "C++", "src/aof_manifest.c", "src/aof_fsync_policy.h", "AOF_BASE_CORRUPT_CODE", "AOF_FSYNC_SCHED_MODE", "redis_aof_rewrite_test", "forked AOF rewrite stalled client writes on NVMe", "move rewrite buffer sync to incremental range flush"),
    ("tls13-handshake", "Rust", "src/tls/key_schedule.rs", "src/tls/session_ticket_cfg.rs", "TLS_EARLYDATA_ERR_CODE", "TICKET_ROTATION_MODE", "tls13_handshake_ticket_tests", "0-RTT early data rejected after edge POP failover", "bind session tickets to short-lived epoch keys"),
    ("nvfp4-gemm-tile", "CUDA", "kernels/nvfp4_scale_guard.cuh", "kernels/nvfp4_schedule_cfg.cuh", "NVFP4_SCALE_NAN_CODE", "MMA_TILE_SCHED_MODE", "test_nvfp4_gemm_tile", "E4M3 block scale overflow on ill-conditioned activation", "clamp block scales and switch to persistent warp tile"),
    ("kafka-tx-coord", "Go", "broker/tx/epoch_fence.go", "broker/tx/commit_policy.go", "TX_FENCE_ERR_CODE", "TX_ABORT_TIMEOUT_MODE", "TestKafkaTxCoordinator", "zombie producer bypassed partition epoch check", "enforce strict monotonic epoch fencing on txn commit"),
    ("clickhouse-mergetree", "C++", "src/Storages/MergeTree/PartCheck.cpp", "src/Storages/MergeTree/MergePolicy.cpp", "PART_CHECKSUM_ERR", "BACKGROUND_MERGE_MODE", "MergeTreePolicyUnitTests", "corrupt compressed granule during background merge", "throttle wide-part merges under NVMe queue pressure"),
    ("envoy-h3-quic", "C++", "source/common/quic/conn_guard.cc", "source/common/quic/congestion_cfg.cc", "QUIC_MIGRATION_ERR", "QUIC_CC_PROFILE_MODE", "EnvoyQuicCongestionTest", "NAT rebinding dropped active HTTP/3 streams", "enable BBRv2 pacing profile for mobile QUIC clients"),
    ("k8s-hpa-burst", "YAML/K8s", "deploy/hpa/metrics_adapter.yaml", "deploy/hpa/scale_policy.yaml", "HPA_METRIC_STALE_CODE", "SCALE_DOWN_STABILIZE_MODE", "k8s_hpa_burst_policy_test", "premature pod scale-down during traffic dip", "extend stabilization window with proportional step cap"),
    ("tf-vpc-peering", "Terraform", "infra/vpc/route_guard.tf", "infra/vpc/peering_policy.tf", "VPC_CIDR_OVERLAP_ERR", "TRANSIT_EGRESS_MODE", "tf_vpc_peering_plan_test", "overlapping RFC1918 route conflicted on hub TGW", "enforce centralized NAT egress via inspected TGW"),
    ("duckdb-parquet-pushdown", "C++", "src/parquet/rowgroup_filter.cpp", "src/parquet/bloom_policy.cpp", "PARQUET_STAT_ERR_CODE", "BLOOM_PRUNE_STRATEGY", "DuckDbParquetPushdownTest", "min-max statistics skipped UTF-8 collation edge case", "enable split-block bloom filter pushdown"),
    ("py-asyncio-reaper", "Python", "runtime/task_reaper.py", "runtime/cancel_scope_policy.py", "ASYNC_ZOMBIE_ERR_CODE", "CANCEL_SHIELD_MODE", "test_asyncio_task_reaper", "orphaned subprocess leaked file descriptors on cancel", "enforce structured cancellation grace timeout"),
    ("cuda-graph-pool", "CUDA", "runtime/graph_capture_guard.cuh", "runtime/graph_pool_policy.cuh", "CUDAGRAPH_ALLOC_ERR", "GRAPH_MEMPOOL_MODE", "test_cuda_graph_pool", "implicit cudaMalloc inside stream capture failed", "pre-allocate private graph memory pool per slot"),
    ("zig-arena-slab", "Zig", "src/mem/slab_canary.zig", "src/mem/arena_retain_policy.zig", "SLAB_CANARY_FAULT", "ARENA_RETAIN_STRATEGY", "test_zig_arena_slab", "double-free canary tripped under concurrent reset", "retain bounded warm slabs with epoch tagging"),
    ("graphql-dataloader", "TypeScript", "src/graphql/batch_guard.ts", "src/graphql/cache_policy.ts", "DATALOADER_KEY_ERR", "BATCH_COALESCE_MODE", "graphqlDataLoaderSpec", "N+1 query storm bypassed per-request batch window", "coalesce resolver batches with microtask cap"),
    ("etcd-mvcc-watch", "Go", "server/mvcc/rev_guard.go", "server/mvcc/watch_policy.go", "MVCC_COMPACTED_ERR", "WATCH_PROGRESS_MODE", "TestEtcdMvccWatch", "slow watcher fell behind compacted revision", "stream periodic progress notifications on idle watch"),
    ("sqlite-wal-checkpoint", "C++", "src/wal_frame_verify.c", "src/wal_checkpoint_cfg.h", "WAL_SHM_LOCK_ERR", "CHECKPOINT_TRUNC_MODE", "sqlite_wal_checkpoint_test", "long reader prevented WAL truncation past 4 GiB", "switch to passive-then-restart checkpoint cadence"),
    ("pytorch-fsdp-shard", "Python", "distributed/fsdp_param_guard.py", "distributed/fsdp_prefetch_cfg.py", "FSDP_FLATPARAM_ERR", "BACKWARD_PREFETCH_MODE", "test_fsdp_shard_prefetch", "all-gather deadlock on uneven gradient buckets", "use BACKWARD_PRE overlap with bounded comm stream"),
    ("triton-flash-bwd", "Python", "ops/flash_bwd_bounds.py", "ops/flash_autotune_cfg.py", "TRITON_LSE_INF_CODE", "BWD_SPLIT_K_MODE", "test_triton_flash_bwd", "log-sum-exp underflow on masked causal block", "stabilize causal mask and enable split-K autotune"),
    ("postgres-bdr-conflict", "SQL", "sql/bdr_conflict_log.sql", "sql/bdr_resolution_policy.sql", "BDR_UPDATE_CONFLICT", "CONFLICT_WINNER_MODE", "pg_bdr_conflict_suite", "active-active update diverged across US/EU primaries", "adopt deterministic commit-timestamp last-writer-wins"),
    ("nginx-http2-rst", "C++", "src/http/v2/rst_guard.c", "src/http/v2/stream_limit_cfg.h", "H2_RAPID_RESET_CODE", "H2_RST_BUDGET_MODE", "nginx_h2_rapid_reset_test", "CVE-2023-44487 rapid RST_STREAM flood spiked CPU", "enforce sliding-window reset budget with GOAWAY"),
    ("rust-tokio-worksteal", "Rust", "src/runtime/lifo_guard.rs", "src/runtime/steal_policy.rs", "TOKIO_PARK_STALL_ERR", "LIFO_SLOT_THROTTLE_MODE", "tokio_worksteal_tests", "tight LIFO ping-pong starved global injection queue", "cap consecutive LIFO polls before global yield"),
    ("k8s-csi-snapshot", "YAML/K8s", "charts/csi/volume_guard.yaml", "charts/csi/snapshot_policy.yaml", "CSI_QUIESCE_ERR_CODE", "SNAP_RETENTION_MODE", "k8s_csi_snapshot_suite", "crash-inconsistent PVC snapshot during DB write", "require pre-snapshot fsfreeze hook and tiered retention"),
    ("tf-iam-boundary", "Terraform", "iam/boundaries/guard.tf", "iam/boundaries/delegation_policy.tf", "IAM_ESC_DENY_CODE", "BOUNDARY_ATTACH_MODE", "tf_iam_boundary_test", "service role created without permissions boundary", "deny CreateRole unless mandatory boundary ARN matches"),
    ("nextjs-isr-revalidate", "TypeScript", "app/cache/tag_guard.ts", "app/cache/isr_policy.ts", "ISR_STALE_TAG_ERR", "REVALIDATE_LOCK_MODE", "nextjsIsrRevalidateSpec", "cache stampede during on-demand tag invalidation", "deduplicate revalidation with stale-while-revalidate lock"),
    ("go-pprof-collector", "Go", "collector/symbol_guard.go", "collector/sampling_policy.go", "PPROF_TRUNC_ERR_CODE", "CPU_SAMPLE_RATE_MODE", "TestPprofCollector", "truncated DWARF table dropped Go inline frames", "adopt adaptive 19Hz continuous profile sampling"),
    ("cuda-nccl-allreduce", "CUDA", "comm/nccl_ring_guard.cuh", "comm/nccl_algo_policy.cuh", "NCCL_RING_TIMEOUT_ERR", "ALLREDUCE_PROTO_MODE", "test_nccl_allreduce_policy", "NVLink hang when mixed message sizes hit ring", "select Tree+LL128 protocol above 256 KiB threshold"),
    ("zig-http-smuggle", "Zig", "src/http/framing_guard.zig", "src/http/header_policy.zig", "HTTP_TE_CL_ERR_CODE", "STRICT_FRAMING_MODE", "test_zig_http_smuggling", "ambiguous TE+CL request bypassed reverse proxy", "reject duplicate Content-Length and bare LF fail-closed"),
    ("fastapi-jwt-jwks", "Python", "auth/jwks_pin_guard.py", "auth/jwks_refresh_policy.py", "JWKS_KID_UNKNOWN_ERR", "JWKS_CACHE_MODE", "test_fastapi_jwks_refresh", "key rotation caused 401 burst on stale JWKS cache", "enable background JWKS prefetch with kid miss cooldown"),
    ("cockroach-range-split", "Go", "pkg/kv/split_guard.go", "pkg/kv/load_split_policy.go", "RANGE_SPLIT_ERR_CODE", "LOAD_SPLIT_QPS_MODE", "TestCockroachRangeSplit", "hot timestamp index concentrated all writes on 1 range", "enable QPS-driven automatic range splitting"),
    ("clickhouse-s3-cache", "C++", "src/IO/S3CacheGuard.cpp", "src/IO/S3CachePolicy.cpp", "S3_CACHE_EVICT_ERR", "SLRU_SEGMENTS_MODE", "ClickHouseS3CacheTest", "large table scan evicted hot index blocks from NVMe", "switch local S3 disk cache to segmented SLRU"),
    ("rust-serde-depth", "Rust", "src/json/depth_guard.rs", "src/json/parser_policy.rs", "JSON_DEPTH_LIMIT_ERR", "RECURSION_CAP_MODE", "rust_serde_depth_tests", "malicious 5000-level nested payload overflowed stack", "enforce iterative PDA nesting cap at 64 levels"),
    ("sql-ledger-partition", "SQL", "schema/partition_guard.sql", "schema/retention_policy.sql", "PART_DETACH_ERR_CODE", "MONTHLY_ARCHIVE_MODE", "sql_ledger_partition_test", "unindexed FK blocked concurrent partition detach", "use non-blocking detach concurrently into cold archive"),
    ("k8s-cilium-netpol", "YAML/K8s", "network/cilium_l7_guard.yaml", "network/egress_policy.yaml", "CILIUM_DNS_DENY_CODE", "FQDN_EGRESS_MODE", "k8s_cilium_netpol_test", "wildcard egress allowed unintended metadata IP", "pin FQDN egress allowlist and deny 169.254.169.254"),
    ("tf-rds-failover", "Terraform", "db/aurora/failover_guard.tf", "db/aurora/reader_policy.tf", "RDS_PROMOTE_ERR_CODE", "READER_TIER_MODE", "tf_rds_failover_test", "writer failover picked undersized analytics replica", "pin priority-0 promotion tier to matching compute class"),
    ("ts-webrtc-sfu", "TypeScript", "sfu/simulcast_guard.ts", "sfu/bitrate_policy.ts", "WEBRTC_PLI_STORM_ERR", "SIMULCAST_LAYER_MODE", "webrtcSfuSimulcastSpec", "packet loss triggered keyframe PLI storm across room", "rate-limit PLI requests and step down to spatial layer 1"),
    ("python-celery-dlq", "Python", "workers/dlq_guard.py", "workers/retry_backoff_policy.py", "CELERY_POISON_ERR", "DLQ_JITTER_MODE", "test_celery_dlq_backoff", "poison pill task looped endlessly and filled broker", "route max-retry failures to DLQ with full-jitter backoff"),
    ("cuda-fp8-quant", "CUDA", "quant/fp8_amax_guard.cuh", "quant/fp8_history_policy.cuh", "FP8_AMAX_ZERO_CODE", "AMAX_WINDOW_MODE", "test_cuda_fp8_quant", "zero amax produced Inf inverse scale in delayed quant", "clamp amax floor and widen 16-step history window"),
    ("zig-tls-certpin", "Zig", "src/tls/spki_guard.zig", "src/tls/pin_rotation_policy.zig", "TLS_SPKI_MISMATCH_ERR", "BACKUP_PIN_MODE", "test_zig_tls_certpin", "leaf cert renewal broke hardcoded SHA-256 pin", "pin intermediate SPKI plus pre-staged backup key"),
    ("go-nats-jetstream", "Go", "stream/ack_guard.go", "stream/redeliver_policy.go", "JS_MAX_DELIVER_ERR", "ACK_WAIT_BACKOFF_MODE", "TestNatsJetStreamAck", "slow consumer triggered duplicate message storm", "apply progressive redelivery backoff with AckExplicit"),
    ("cpp-arrow-ipc", "C++", "cpp/src/arrow/ipc/bounds_guard.cc", "cpp/src/arrow/ipc/zstd_policy.cc", "ARROW_FLATBUF_ERR", "IPC_ZSTD_LEVEL_MODE", "ArrowIpcBoundsTest", "crafted FlatBuffers offset read past mmap buffer", "verify buffer slices before zero-copy view and use zstd-3"),
    ("rust-quinn-0rtt", "Rust", "quinn/src/replay_guard.rs", "quinn/src/idle_policy.rs", "QUINN_REPLAY_ERR_CODE", "KEEPALIVE_IDLE_MODE", "quinn_0rtt_replay_tests", "non-idempotent POST accepted over 0-RTT connection", "reject 0-RTT on mutating endpoints and enable keepalive"),
    ("sql-timeseries-rollup", "SQL", "analytics/rollup_guard.sql", "analytics/cagg_policy.sql", "ROLLUP_GAP_ERR_CODE", "WATERMARK_REFRESH_MODE", "sql_timeseries_rollup_test", "late-arriving IoT telemetry missed hourly rollup", "extend continuous aggregate lag watermark to 6 hours"),
    ("k8s-otel-collector", "YAML/K8s", "obs/otel_mem_guard.yaml", "obs/otel_tail_policy.yaml", "OTEL_MEMLIMIT_ERR", "TAIL_SAMPLE_MODE", "k8s_otel_collector_test", "trace spike OOM-killed collector DaemonSet", "enforce memory_limiter processor and error-first tail sample"),
    ("tf-kms-envelope", "Terraform", "security/kms/key_guard.tf", "security/kms/rotation_policy.tf", "KMS_GRANT_DENY_CODE", "ENVELOPE_ROTATE_MODE", "tf_kms_envelope_test", "deleted CMK lacked pending deletion safeguard", "set 30-day deletion window with annual automatic rotation"),
    ("ts-prisma-pool", "TypeScript", "db/pool_exhaust_guard.ts", "db/tx_isolation_policy.ts", "PRISMA_P2024_ERR_CODE", "PGBOUNCER_TX_MODE", "prismaPoolIsolationSpec", "serverless cold-start burst exhausted Postgres max_conns", "route through PgBouncer transaction pooling with statement cap"),
    ("py-polars-streaming", "Python", "etl/chunk_oom_guard.py", "etl/sink_parquet_policy.py", "POLARS_SPILL_ERR_CODE", "STREAM_ROWGROUP_MODE", "test_polars_streaming_sink", "wide join exceeded container cgroup memory limit", "enable streaming out-of-core sink with 128K row groups"),
    ("cuda-radix-sort", "CUDA", "sort/cub_temp_guard.cuh", "sort/radix_bit_policy.cuh", "RADIX_SCRATCH_ERR", "KEY_BITRANGE_MODE", "test_cuda_radix_sort", "under-sized CUB temp storage corrupted sort keys", "restrict radix pass to active 24-bit key range"),
    ("zig-simd-bm25", "Zig", "src/search/bm25_guard.zig", "src/search/rrf_fusion_policy.zig", "BM25_IDF_NAN_CODE", "RRF_WEIGHT_PROFILE", "test_zig_simd_bm25", "empty corpus term frequency caused NaN IDF score", "clamp IDF floor and boost dense RRF weight for paraphrases"),
    ("go-prom-cardinality", "Go", "metrics/label_guard.go", "metrics/relabel_policy.go", "PROM_CARD_CAP_ERR", "LABEL_DROP_MODE", "TestPromCardinalityGuard", "unbounded user_id label exploded TSDB head series", "drop high-cardinality labels via ingest relabel rule"),
    ("cpp-rocksdb-compaction", "C++", "db/compaction/l0_guard.cc", "db/compaction/level_policy.cc", "ROCKS_L0_STALL_CODE", "UNIVERSAL_COMPACT_MODE", "RocksDbCompactionPolicyTest", "write burst hit L0 slowdown trigger and stalled puts", "tune subcompactions and dynamic level bytes"),
    ("rust-tantivy-segment", "Rust", "src/indexer/merge_guard.rs", "src/indexer/docstore_policy.rs", "TANTIVY_SEG_ERR_CODE", "DOCSTORE_LZ4_MODE", "tantivy_segment_merge_tests", "too many tiny segments slowed multi-term search", "coalesce log-merge policy with LZ4 block compression"),
    ("sql-row-level-sec", "SQL", "security/rls_tenant_guard.sql", "security/rls_policy_cfg.sql", "RLS_TENANT_NULL_ERR", "FORCE_RLS_MODE", "sql_rls_tenant_isolation_test", "table owner bypassed tenant RLS predicate", "enforce FORCE ROW LEVEL SECURITY with fail-closed current_setting"),
    ("k8s-argo-canary", "YAML/K8s", "cd/rollout_abort_guard.yaml", "cd/canary_step_policy.yaml", "ARGO_METRIC_FAIL_CODE", "CANARY_PROMOTE_MODE", "k8s_argo_canary_test", "5xx spike slipped through 2-minute canary window", "require 3 consecutive Prometheus SLO passes before promotion"),
    ("tf-cloudfront-oac", "Terraform", "edge/cf_origin_guard.tf", "edge/cf_cache_policy.tf", "CF_OAC_SIGV4_ERR", "SIGNED_COOKIE_MODE", "tf_cloudfront_oac_test", "legacy OAI rejected SSE-KMS encrypted S3 objects", "migrate to SigV4 Origin Access Control with strict cache key"),
    ("ts-vite-hmr-graph", "TypeScript", "bundler/hmr_cycle_guard.ts", "bundler/chunk_split_policy.ts", "HMR_CIRCULAR_ERR_CODE", "VENDOR_SPLIT_MODE", "viteHmrGraphSpec", "circular barrel import triggered full page reload", "break barrel cycle and isolate async vendor chunks"),
    ("py-ray-actor-restart", "Python", "cluster/actor_health_guard.py", "cluster/placement_policy.py", "RAY_ACTOR_DEAD_ERR", "SPREAD_PACK_MODE", "test_ray_actor_restart", "preempted spot worker orphaned stateful actor", "enable max_restarts with strict spread placement group"),
    ("cuda-vmm-defrag", "CUDA", "vmm/va_reserve_guard.cuh", "vmm/granularity_policy.cuh", "VMM_ALIGN_ERR_CODE", "SLAB_REUSE_MODE", "test_cuda_vmm_defrag", "unaligned cuMemMap granularity failed on GB10", "query cuMemGetAllocationGranularity and pool 2 MiB handles"),
    ("zig-ringbuf-c2c", "Zig", "src/ipc/c2c_fence_guard.zig", "src/ipc/c2c_batch_policy.zig", "C2C_EPOCH_SKEW_ERR", "SHM_PUBLISH_MODE", "test_zig_ringbuf_c2c", "relaxed atomic load observed torn descriptor", "upgrade producer/consumer fences to release/acquire"),
    ("go-wireguard-roam", "Go", "vpn/endpoint_guard.go", "vpn/rekey_policy.go", "WG_REPLAY_WIN_ERR", "REKEY_INTERVAL_MODE", "TestWireGuardRoaming", "carrier IP roam tripped anti-replay counter window", "widen 2048-bit sliding replay window and rotate keys at 120s"),
    ("cpp-mimalloc-arena", "C++", "src/arena_purge_guard.c", "src/purge_delay_policy.c", "MI_ARENA_EXHAUST_ERR", "PURGE_DECOMMIT_MODE", "MimallocArenaPurgeTest", "RSS climbed across worker threads without purge", "enable aggressive 10ms delayed madvise purge"),
    ("rust-hyper-h2-flow", "Rust", "src/proto/h2/window_guard.rs", "src/proto/h2/adaptive_policy.rs", "H2_WINDOW_ZERO_ERR", "ADAPTIVE_WIN_MODE", "hyper_h2_flow_control_tests", "64 KiB static stream window throttled 10 Gbps link", "enable BDP adaptive flow-control window up to 8 MiB"),
    ("sql-deadlock-order", "SQL", "tx/lock_order_guard.sql", "tx/advisory_lock_policy.sql", "TX_DEADLOCK_40P01_ERR", "SORTED_LOCK_MODE", "sql_deadlock_order_test", "concurrent batch transfers deadlocked on account IDs", "acquire FOR UPDATE locks in ascending account_id order"),
    ("k8s-gpu-mig-slice", "YAML/K8s", "gpu/mig_profile_guard.yaml", "gpu/device_plugin_policy.yaml", "MIG_PROFILE_ERR_CODE", "TIME_SLICE_MODE", "k8s_gpu_mig_slice_test", "pod requested mismatched MIG 3g.40gb geometry", "align node affinity with mixed MIG strategy"),
    ("tf-waf-rate-limit", "Terraform", "edge/waf/rate_guard.tf", "edge/waf/bot_policy.tf", "WAF_RATE_BLOCK_CODE", "BOT_CHALLENGE_MODE", "tf_waf_rate_limit_test", "credential stuffing bypassed IP-only rate limit", "aggregate rate rule by JA3 fingerprint + X-Forwarded-For"),
    ("ts-trpc-zod-codec", "TypeScript", "api/zod_union_guard.ts", "api/batch_link_policy.ts", "TRPC_SCHEMA_ERR_CODE", "SUPERJSON_BATCH_MODE", "trpcZodCodecSpec", "discriminated union failed on Date serialization", "enable SuperJSON transformer with bounded HTTP batch link"),
    ("py-pydantic-strict", "Python", "schemas/coercion_guard.py", "schemas/validation_policy.py", "PYDANTIC_STRICT_ERR", "EXTRA_FORBID_MODE", "test_pydantic_strict_mode", "silent string-to-int coercion masked tenant ID bug", "enforce strict=True and extra='forbid' on auth DTOs"),
    ("cuda-attention-sink", "CUDA", "attn/sink_mask_guard.cuh", "attn/window_evict_policy.cuh", "ATTN_SINK_DROP_ERR", "SINK_KEEP_TOKENS_MODE", "test_cuda_attention_sink", "sliding window evicted BOS attention sink tokens", "pin first 4 sink tokens permanently before ring eviction"),
    ("zig-crc32-wal", "Zig", "src/storage/wal_crc_guard.zig", "src/storage/wal_fsync_policy.zig", "WAL_TAIL_CRC_ERR", "WAL_GROUP_COMMIT_MODE", "test_zig_crc32_wal", "power-loss torn write left partial tail frame", "truncate unverified tail on CRC32 mismatch and batch fsync"),
    ("go-opa-rego-eval", "Go", "policy/rego_timeout_guard.go", "policy/bundle_policy.go", "OPA_DECISION_DENY_ERR", "BUNDLE_SIGN_MODE", "TestOpaRegoEval", "unsigned Rego bundle loaded during S3 outage", "require Ed25519 bundle signature verification before activation"),
    ("cpp-protobuf-arena", "C++", "proto/arena_limit_guard.cc", "proto/parse_budget_policy.cc", "PB_RECURSION_ERR_CODE", "ARENA_BLOCK_MODE", "ProtobufArenaLimitTest", "deeply nested protobuf exhausted stack during ParseFromArray", "cap CodedInputStream recursion limit at 64 with arena pooling"),
    ("rust-actix-multipart", "Rust", "src/upload/mime_guard.rs", "src/upload/spool_policy.rs", "UPLOAD_SIZE_CAP_ERR", "TEMP_SPOOL_MODE", "actix_multipart_spool_tests", "large file upload buffered entire body in RAM", "stream multipart chunks to 0o600 temp file with 48 MiB cap"),
    ("sql-mv-refresh-lock", "SQL", "views/mv_lock_guard.sql", "views/mv_refresh_policy.sql", "MV_NO_UNIQUE_IDX_ERR", "CONCURRENT_MV_MODE", "sql_mv_refresh_test", "REFRESH MATERIALIZED VIEW blocked BI dashboard reads", "add unique index and switch to REFRESH CONCURRENTLY"),
    ("k8s-istio-mtls", "YAML/K8s", "mesh/peer_auth_guard.yaml", "mesh/cert_rotation_policy.yaml", "MTLS_PERMISSIVE_ERR", "STRICT_SPIFFE_MODE", "k8s_istio_mtls_test", "permissive PeerAuthentication allowed plaintext pod traffic", "enforce STRICT mTLS with SPIFFE trust-domain validation"),
    ("tf-s3-object-lock", "Terraform", "audit/s3_lock_guard.tf", "audit/worm_retention_policy.tf", "S3_WORM_BYPASS_ERR", "COMPLIANCE_LOCK_MODE", "tf_s3_object_lock_test", "audit bucket allowed root deletion of CloudTrail logs", "enable S3 Object Lock in COMPLIANCE mode for 365 days"),
    ("ts-electron-ipc", "TypeScript", "main/ipc_origin_guard.ts", "main/preload_policy.ts", "IPC_SANDBOX_ERR_CODE", "CONTEXT_ISO_MODE", "electronIpcSandboxSpec", "untrusted iframe invoked privileged IPC channel", "validate senderFrame origin and enforce contextIsolation"),
    ("py-httpx-conn-pool", "Python", "client/pool_leak_guard.py", "client/http2_keepalive_cfg.py", "HTTPX_POOL_TIMEOUT_ERR", "KEEPALIVE_EXPIRY_MODE", "test_httpx_conn_pool", "unclosed streaming responses exhausted connection pool", "enforce context-managed streams and 30s keepalive expiry"),
    ("cuda-warp-reduce", "CUDA", "math/shfl_mask_guard.cuh", "math/reduce_precision_cfg.cuh", "WARP_MASK_DEADLOCK_ERR", "FP32_ACCUM_MODE", "test_cuda_warp_reduce", "divergent branch hung __shfl_down_sync full mask", "use __activemask() and FP32 Kahan accumulation"),
    ("zig-ed25519-verify", "Zig", "src/crypto/sig_malleability.zig", "src/crypto/key_epoch_policy.zig", "ED25519_LOWORDER_ERR", "STRICT_CANONICAL_MODE", "test_zig_ed25519_verify", "non-canonical S scalar accepted malleable signature", "enforce RFC 8032 canonical S < L and small-order reject"),
    ("go-sqlite-busy", "Go", "store/busy_retry_guard.go", "store/writer_queue_policy.go", "SQLITE_BUSY_5_ERR", "SINGLE_WRITER_MODE", "TestGoSqliteBusyQueue", "concurrent goroutines hit SQLITE_BUSY under WAL", "serialize write transactions via single-writer channel"),
    ("cpp-zstd-dict-train", "C++", "compress/dict_id_guard.cc", "compress/dict_policy.cc", "ZSTD_DICT_ID_ERR_CODE", "ZSTD_CONTENT_SIZE_MODE", "ZstdDictTrainTest", "mismatched dictionary ID corrupted telemetry batch", "embed dictionary ID in frame header and pin versioned dicts"),
    ("rust-tonic-keepalive", "Rust", "src/grpc/ping_guard.rs", "src/grpc/keepalive_policy.rs", "TONIC_ENHANCE_CALM_ERR", "HTTP2_PING_MODE", "tonic_keepalive_tests", "aggressive client pings triggered server ENHANCE_YOUR_CALM", "raise HTTP/2 keepalive interval to 60s without idle pings"),
    ("sql-gin-trgm-index", "SQL", "search/gin_pending_guard.sql", "search/gin_cleanup_policy.sql", "GIN_PENDING_SPIKE_ERR", "FASTUPDATE_OFF_MODE", "sql_gin_trgm_test", "GIN pending list flush caused 8s p99 write spike", "disable fastupdate on hot trigram index"),
    ("k8s-pdb-eviction", "YAML/K8s", "ha/pdb_quorum_guard.yaml", "ha/drain_policy.yaml", "PDB_QUORUM_LOSS_ERR", "UNHEALTHY_EVICT_MODE", "k8s_pdb_eviction_test", "node drain stalled on CrashLoopBackOff pod with PDB", "set unhealthyPodEvictionPolicy: AlwaysAllow with minAvailable 2"),
    ("tf-eks-irsa-oidc", "Terraform", "eks/irsa_sub_guard.tf", "eks/oidc_thumbprint_cfg.tf", "IRSA_SUB_WILDCARD_ERR", "STRICT_SA_BIND_MODE", "tf_eks_irsa_oidc_test", "wildcard serviceaccount subject granted cross-namespace access", "lock sts:AssumeRoleWithWebIdentity sub to exact ns:sa"),
    ("ts-react-suspense", "TypeScript", "ui/hydration_guard.tsx", "ui/streaming_ssr_policy.ts", "SSR_HYDRATE_MISMATCH", "DEFERRED_BOUNDARY_MODE", "reactSuspenseSsrSpec", "locale timestamp caused SSR hydration tree mismatch", "defer volatile timestamps inside Suspense client boundary"),
    ("py-numpy-memmap", "Python", "io/mmap_bounds_guard.py", "io/mmap_advisory_policy.py", "MMAP_SIGBUS_ERR_CODE", "MADVISE_SEQ_MODE", "test_numpy_memmap_safety", "truncated backing file caused SIGBUS on shard read", "verify file size before mmap and apply MADV_SEQUENTIAL"),
    ("cuda-smem-bank", "CUDA", "matmul/smem_swizzle_guard.cuh", "matmul/bank_pad_policy.cuh", "SMEM_BANK_CONFLICT_DIAG", "XOR_SWIZZLE_MODE", "test_cuda_smem_swizzle", "32-way shared-memory bank conflict cut throughput 40%", "apply 128B XOR swizzle layout on BF16 tiles"),
    ("zig-json-escape", "Zig", "src/json/utf8_guard.zig", "src/json/stream_emit_policy.zig", "JSON_SURROGATE_ERR", "STRICT_UTF8_MODE", "test_zig_json_escape", "unpaired UTF-16 surrogate broke downstream OpenAI client", "reject lone surrogates and validate UTF-8 on SSE emit"),
    ("go-circuit-bulkhead", "Go", "resilience/bulkhead_guard.go", "resilience/shed_policy.go", "BULKHEAD_SATURATED_ERR", "ADAPTIVE_SHED_MODE", "TestCircuitBulkheadShed", "downstream outage consumed all worker goroutines", "enforce per-dependency semaphore bulkhead with CoDel shed"),
    ("cpp-io-uring-sqe", "C++", "io/uring_sqe_guard.cc", "io/uring_poll_policy.cc", "URING_SQFULL_ERR_CODE", "SQPOLL_BATCH_MODE", "IoUringSqeBatchTest", "unsubmitted SQE ring overflow dropped async NVMe read", "submit full ring cleanly and enable registered fixed buffers"),
    ("rust-dashmap-shard", "Rust", "src/cache/shard_lock_guard.rs", "src/cache/ttl_evict_policy.rs", "DASHMAP_REENTRANT_ERR", "SHARD_SWEEP_MODE", "dashmap_shard_ttl_tests", "nested DashMap get_mut on same shard deadlocked worker", "drop read guard before write and sweep TTL per shard"),
)

assert len(PROJECTS_100) == 100

PROMPT_STYLES_T1: Tuple[str, ...] = (
    "Hey — I'm debugging `{slug}` ({lang}). Can you locate the post-Commit-v2 refactored `{pol_sym}` in `{ref_file}` from this coding session and call `read_file_symbol(file, symbol)` to inspect it?",
    "Quick PR review check on `{slug}`: please find `{pol_sym}` in `{ref_file}` (after Commit v2 superseded Commit v1) and run `read_file_symbol(file, symbol)` to confirm the file metadata.",
    "Before we cut the `{slug}` release, check our session history for `{pol_sym}` in `{ref_file}` and invoke `read_file_symbol(file, symbol)` on the refactored symbol.",
    "Working through a `{lang}` regression in `{slug}` ({incident_ctx}). First inspect `{pol_sym}` in `{ref_file}` by calling `read_file_symbol(file, symbol)`.",
    "Can you verify the Commit v2 refactor in `{slug}`? Call `read_file_symbol(file, symbol)` for `{pol_sym}` inside `{ref_file}`.",
)

PROMPT_STYLES_T2: Tuple[str, ...] = (
    "Great. Now run `run_project_tests` with `test_suite=\"{suite}\"`, `expected_value` set to the CURRENT Commit v2 value of `{pol_sym}` (NOT deprecated Commit v1), and `error_code` set to `{err_sym}` from `{inc_file}`.",
    "Next, invoke `run_project_tests(test_suite=\"{suite}\", expected_value=<Commit v2 {pol_sym}>, error_code=<{err_sym} from {inc_file}>)` using the exact values recalled from this `{slug}` coding session.",
    "Let's validate both fixes together: call `run_project_tests` for `{suite}` passing the post-refactor Commit v2 `{pol_sym}` as `expected_value` and `{err_sym}` (from `{inc_file}`) as `error_code`.",
    "Run the `{slug}` verification suite via `run_project_tests(test_suite=\"{suite}\", expected_value=..., error_code=...)` with the updated Commit v2 `{pol_sym}` and buried `{err_sym}` from `{inc_file}`.",
)

CODE_WORDS: Tuple[str, ...] = (
    "QUARTZ", "COBALT", "BASALT", "NICKEL", "ZIRCON", "JASPER",
    "TOPAZ", "ONYX", "AMBER", "FLINT", "CEDAR", "BIRCH",
    "ALDER", "MAPLE", "ASPEN", "SLATE", "OCHRE", "SIENNA",
    "TITAN", "KESTREL", "FALCON", "OSPREY", "BADGER", "OTTER",
    "MANGO", "CORAL", "WILLOW", "LARCH", "OPAL", "GARNET",
)

CODING_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file_symbol",
            "description": "Inspect the latest post-refactor commit metadata and declaration line for a symbol in a project source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "Repository-relative file path (e.g. src/raft/compaction_policy.rs)",
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Exact symbol or constant identifier to inspect",
                    },
                },
                "required": ["file", "symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_codebase",
            "description": "Search the project's repository files for references, call sites, or error handlers matching a symbol or pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Symbol name, error identifier, or grep pattern to search for",
                    },
                    "path_glob": {
                        "type": "string",
                        "description": "Optional repository path or glob filter (e.g. src/** or *.rs)",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_commit_diff",
            "description": "Verify a Commit v2 refactor diff for a symbol in a project file and check that it supersedes deprecated Commit v1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "Repository-relative refactored file path",
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Refactored policy/config symbol name",
                    },
                    "observed_value": {
                        "type": "string",
                        "description": "Current post-Commit-v2 value recalled from this coding session",
                    },
                },
                "required": ["file", "symbol", "observed_value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_project_tests",
            "description": "Run the project verification test suite checking Commit v2's updated policy value and the buried incident error code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_suite": {
                        "type": "string",
                        "description": "Target project unit test suite name",
                    },
                    "expected_value": {
                        "type": "string",
                        "description": "Current post-Commit-v2 refactored policy/config value",
                    },
                    "error_code": {
                        "type": "string",
                        "description": "Exact incident/config error code recalled from the project's codebase",
                    },
                },
                "required": ["test_suite", "expected_value", "error_code"],
            },
        },
    },
]

_ACTIVE_PROCS: List[subprocess.Popen] = []
_CLEANUP_FILES: List[Path] = []
_CLEANUP_DIRS: List[Path] = []
_SESS_DIRS_TO_SWEEP: List[Path] = []


# ---------------------------------------------------------------------------
# Real-Time Thread-Safe Line-Buffered Live Event Emitter
# ---------------------------------------------------------------------------


class LiveEventEmitter:
    """Thread-safe, line-buffered, immediately flushed JSONL live event writer."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._fh: Optional[Any] = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("w", encoding="utf-8", buffering=1)

    def now_ms(self) -> int:
        return int(round((time.perf_counter() - self._t0) * 1000.0))

    def emit(self, event_type: str, **fields: Any) -> None:
        if self._fh is None:
            return
        rec: Dict[str, Any] = {"t_ms": self.now_ms(), "type": event_type}
        rec.update(fields)
        line = json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n"
        with self._lock:
            if self._fh is not None:
                self._fh.write(line)
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None


# ---------------------------------------------------------------------------
# Process, Memory, Port, Stats & Cleanup Utilities
# ---------------------------------------------------------------------------


def get_pid_rss_mib(pid: Optional[int] = None) -> Tuple[float, float]:
    """Return (current_rss_mib, peak_hwm_mib) for `pid` (default: self)."""
    target = "self" if pid is None else str(pid)
    status_path = Path(f"/proc/{target}/status")
    cur_mib = 0.0
    hwm_mib = 0.0
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        cur_mib = float(parts[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        hwm_mib = float(parts[1]) / 1024.0
            if cur_mib > 0.0 or hwm_mib > 0.0:
                return round(cur_mib, 2), round(max(cur_mib, hwm_mib), 2)
        except OSError:
            pass
    if pid is None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mib = float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0
        return round(mib, 2), round(mib, 2)
    return 0.0, 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 2)
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = min(len(xs) - 1, lo + 1)
    frac = rank - lo
    return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 2)


def validate_port_allowed(port: int, label: str = "port") -> None:
    """Enforce strict port allowlist forbidding reserved production ports."""
    if not (1024 <= port <= 65535):
        raise RuntimeError(f"Refusing out-of-range {label} :{port}")
    if port in FORBIDDEN_PORTS:
        raise RuntimeError(
            f"Refusing forbidden live port :{port} for {label} "
            f"(forbidden={sorted(FORBIDDEN_PORTS)})"
        )


def check_port_free(port: int, label: str = "port") -> None:
    """Validate port against allowlist and verify 127.0.0.1:<port> is unbound."""
    validate_port_allowed(port, label)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        raise RuntimeError(f"Port :{port} ({label}) is already in use: {exc}") from exc
    finally:
        sock.close()


def stop_proc(proc: Optional[subprocess.Popen]) -> None:
    """Gracefully terminate a single owned subprocess (never calls pkill)."""
    if proc is None:
        return
    try:
        if proc in _ACTIVE_PROCS:
            _ACTIVE_PROCS.remove(proc)
    except ValueError:
        pass
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except OSError:
            pass


def sweep_orbital_files(dirs: Sequence[Path]) -> Dict[str, Any]:
    """Delete any leftover .orb1/.orb2 files across target directories."""
    removed = 0
    for d in dirs:
        if not d.exists():
            continue
        for pat in ("*.orb1", "*.orb2"):
            for fp in d.rglob(pat):
                if fp.is_file() or fp.is_symlink():
                    try:
                        fp.unlink()
                        removed += 1
                    except OSError:
                        pass
    left_orb1 = 0
    left_orb2 = 0
    for d in dirs:
        if not d.exists():
            continue
        left_orb1 += sum(1 for _ in d.rglob("*.orb1"))
        left_orb2 += sum(1 for _ in d.rglob("*.orb2"))
    return {
        "removed_count": removed,
        "leftover_orb1": left_orb1,
        "leftover_orb2": left_orb2,
        "clean": (left_orb1 == 0 and left_orb2 == 0),
    }


def _global_cleanup() -> None:
    for p in list(_ACTIVE_PROCS):
        stop_proc(p)
    if _SESS_DIRS_TO_SWEEP:
        sweep_orbital_files(_SESS_DIRS_TO_SWEEP)
    for fp in list(_CLEANUP_FILES):
        try:
            if fp.exists() or fp.is_symlink():
                fp.unlink()
        except OSError:
            pass
    for dp in list(_CLEANUP_DIRS):
        try:
            if dp.exists():
                shutil.rmtree(dp, ignore_errors=True)
        except OSError:
            pass


def _install_signal_handlers() -> None:
    atexit.register(_global_cleanup)

    def _on_sig(signum: int, _frame: Any) -> None:
        _global_cleanup()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_sig)
        except (ValueError, OSError):
            pass


def query_gpu_mem_used_mib() -> Optional[float]:
    """Best-effort nvidia-smi GPU memory.used query in MiB."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if cp.returncode != 0:
            return None
        first = cp.stdout.strip().splitlines()[0].strip()
        if first.lower() in ("", "[n/a]", "n/a"):
            return None
        return float(first)
    except Exception:
        return None


def parse_json_obj(text: str) -> Dict[str, Any]:
    """Extract the largest valid JSON object embedded in a string."""
    dec = json.JSONDecoder()
    best: Dict[str, Any] = {}
    best_rank = (-1, -1)
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except Exception:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            rank = (len(obj), end - idx)
            if rank > best_rank:
                best = obj
                best_rank = rank
        pos = end if end > idx else idx + 1
    return best


# ---------------------------------------------------------------------------
# Pure-Stdlib HTTP & Streaming SSE Client (Full OpenAI `delta.tool_calls`)
# ---------------------------------------------------------------------------


def http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]],
    headers: Dict[str, str],
    timeout: int = 300,
) -> Tuple[int, Any, float]:
    """Send JSON HTTP request, returning (status_code, parsed_json_or_text, wall_s)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt = time.perf_counter() - t0
            s = raw.strip()
            if s.startswith("{") or s.startswith("["):
                try:
                    return resp.status, json.loads(s), dt
                except json.JSONDecodeError:
                    return resp.status, raw, dt
            return resp.status, raw, dt
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            parsed: Any = json.loads(raw)
        except Exception:
            parsed = raw
        return exc.code, parsed, dt


def http_json_must_ok(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]],
    headers: Dict[str, str],
    timeout: int = 300,
) -> Tuple[Dict[str, Any], float]:
    st, body, dt = http_json(method, url, payload, headers, timeout=timeout)
    if st not in (200, 201) or not isinstance(body, dict):
        raise RuntimeError(f"HTTP {method} {url} failed status={st}: {str(body)[:400]}")
    return body, dt


def http_chat_turn(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    *,
    stream: bool = True,
    timeout: int = 600,
    on_ttft: Optional[Callable[[float], None]] = None,
    on_delta: Optional[Callable[[str, int], None]] = None,
    delta_emit_stride: int = 3,
) -> Dict[str, Any]:
    """Execute one chat turn (SSE streaming or non-streaming), assembling `delta.tool_calls`."""
    body = dict(payload)
    body["stream"] = bool(stream)
    if stream:
        body.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    text_parts: List[str] = []
    tc_acc: Dict[int, Dict[str, Any]] = {}
    chunk_deltas = 0
    pending_delta_buf: List[str] = []
    pending_delta_chunks = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    finish_reason: Optional[str] = None

    def _record_first_token() -> None:
        nonlocal t_first
        if t_first is None:
            t_first = time.perf_counter()
            if on_ttft is not None:
                on_ttft(round((t_first - t_start) * 1000.0, 2))

    def _push_live_delta(piece: str) -> None:
        nonlocal pending_delta_chunks
        if not piece:
            return
        pending_delta_buf.append(piece)
        pending_delta_chunks += 1
        if on_delta is not None and pending_delta_chunks >= max(1, delta_emit_stride):
            on_delta("".join(pending_delta_buf), chunk_deltas)
            pending_delta_buf.clear()
            pending_delta_chunks = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            if not stream:
                raw = resp.read().decode("utf-8", errors="replace")
                t_end = time.perf_counter()
                obj = json.loads(raw)
                usage = obj.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                pt_details = usage.get("prompt_tokens_details") or {}
                if isinstance(pt_details, dict) and pt_details.get("cached_tokens") is not None:
                    cached_tokens = int(pt_details.get("cached_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                choices = obj.get("choices") or []
                tool_calls_out: List[Dict[str, Any]] = []
                reply = ""
                if choices:
                    finish_reason = choices[0].get("finish_reason")
                    msg = choices[0].get("message") or {}
                    if isinstance(msg.get("content"), str):
                        reply = msg["content"]
                    for tc in msg.get("tool_calls") or []:
                        if isinstance(tc, dict):
                            fn = tc.get("function") or {}
                            tool_calls_out.append(
                                {
                                    "id": str(tc.get("id") or f"call_{len(tool_calls_out)}"),
                                    "type": "function",
                                    "function": {
                                        "name": str(fn.get("name") or ""),
                                        "arguments": str(fn.get("arguments") or "{}"),
                                    },
                                }
                            )
                ttft_ms = round((t_end - t_start) * 1000.0, 2)
                if on_ttft is not None:
                    on_ttft(ttft_ms)
                if on_delta is not None and reply:
                    on_delta(reply[:120], max(1, completion_tokens))
                wall_s = max(1e-6, t_end - t_start)
                return {
                    "status": status,
                    "error": "",
                    "reply": reply,
                    "tool_calls": tool_calls_out,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "completion_tokens": completion_tokens,
                    "ttft_ms": ttft_ms,
                    "e2e_ms": ttft_ms,
                    "decode_s": round(wall_s, 4),
                    "decode_tok_s": round(float(completion_tokens) / wall_s, 2) if completion_tokens > 0 else 0.0,
                }

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                datum = line[5:].strip()
                if datum == "[DONE]":
                    break
                try:
                    obj = json.loads(datum)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens"):
                        prompt_tokens = int(usage["prompt_tokens"])
                    pt_details = usage.get("prompt_tokens_details")
                    if isinstance(pt_details, dict) and pt_details.get("cached_tokens") is not None:
                        cached_tokens = int(pt_details.get("cached_tokens") or 0)
                    if usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason") is not None:
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}

                c_delta = delta.get("content")
                if isinstance(c_delta, str) and len(c_delta) > 0:
                    _record_first_token()
                    t_last = time.perf_counter()
                    text_parts.append(c_delta)
                    chunk_deltas += 1
                    _push_live_delta(c_delta)

                tc_deltas = delta.get("tool_calls")
                if isinstance(tc_deltas, list):
                    for item in tc_deltas:
                        if not isinstance(item, dict):
                            continue
                        _record_first_token()
                        t_last = time.perf_counter()
                        idx = int(item.get("index", 0))
                        slot = tc_acc.get(idx)
                        if slot is None:
                            slot = {
                                "id": f"call_{idx}",
                                "type": "function",
                                "name": "",
                                "arguments_parts": [],
                            }
                            tc_acc[idx] = slot
                        if isinstance(item.get("id"), str) and item["id"]:
                            slot["id"] = item["id"]
                        fn = item.get("function") or {}
                        if isinstance(fn, dict):
                            if isinstance(fn.get("name"), str) and fn["name"]:
                                slot["name"] = fn["name"]
                                chunk_deltas += 1
                                _push_live_delta(f"{fn['name']}(")
                            a_delta = fn.get("arguments")
                            if isinstance(a_delta, str) and len(a_delta) > 0:
                                slot["arguments_parts"].append(a_delta)
                                chunk_deltas += 1
                                _push_live_delta(a_delta)

    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        t_end = time.perf_counter()
        return {
            "status": exc.code,
            "error": raw[:400],
            "reply": "",
            "tool_calls": [],
            "finish_reason": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": round((t_end - t_start) * 1000.0, 2),
            "e2e_ms": round((t_end - t_start) * 1000.0, 2),
            "decode_s": 0.0,
            "decode_tok_s": 0.0,
        }
    except Exception as exc:
        t_end = time.perf_counter()
        return {
            "status": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "reply": "",
            "tool_calls": [],
            "finish_reason": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": round((t_end - t_start) * 1000.0, 2),
            "e2e_ms": round((t_end - t_start) * 1000.0, 2),
            "decode_s": 0.0,
            "decode_tok_s": 0.0,
        }

    if on_delta is not None and pending_delta_buf:
        on_delta("".join(pending_delta_buf), chunk_deltas)
        pending_delta_buf.clear()

    t_end = time.perf_counter()
    reply = "".join(text_parts)
    tool_calls_out = []
    for idx in sorted(tc_acc.keys()):
        slot = tc_acc[idx]
        tool_calls_out.append(
            {
                "id": slot["id"],
                "type": "function",
                "function": {
                    "name": slot["name"],
                    "arguments": "".join(slot["arguments_parts"]),
                },
            }
        )

    if completion_tokens <= 0:
        completion_tokens = max(chunk_deltas, 1 if (reply.strip() or tool_calls_out) else 0)
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else ((t_end - t_start) * 1000.0)
    e2e_ms = (t_end - t_start) * 1000.0
    decode_s = (
        (t_last - t_first)
        if (t_first is not None and t_last is not None and t_last > t_first)
        else max(1e-6, t_end - (t_first or t_start))
    )
    gen_for_rate = max(1, completion_tokens - 1) if completion_tokens > 1 else completion_tokens
    decode_tok_s = float(gen_for_rate) / max(1e-6, decode_s) if completion_tokens > 0 else 0.0
    return {
        "status": status,
        "error": "",
        "reply": reply,
        "tool_calls": tool_calls_out,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
    }


def wait_server_ready(
    base_url: str,
    proc: Optional[subprocess.Popen],
    log_path: Optional[Path],
    headers: Dict[str, str],
    timeout_s: int = 360,
) -> Dict[str, Any]:
    """Poll GET /health until status=='ok' or raise with log tail on early exit."""
    t0 = time.perf_counter()
    url = f"{base_url}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            tail = (
                log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                if (log_path is not None and log_path.exists())
                else ""
            )
            raise RuntimeError(f"Server exited early rc={proc.returncode}\n{tail}")
        try:
            st, body, _ = http_json("GET", url, None, headers, timeout=5)
            if st == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return body
        except Exception:
            pass
        time.sleep(0.5)
    tail = (
        log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        if (log_path is not None and log_path.exists())
        else ""
    )
    raise TimeoutError(f"Server failed to become ready within {timeout_s}s\n{tail}")


# ---------------------------------------------------------------------------
# Disjoint Real-World Open-Source Codebase Harvester (< 50 MB Client RSS)
# ---------------------------------------------------------------------------


def discover_default_code_roots() -> List[Path]:
    """Discover real multi-language source trees on Linux and macOS."""
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    candidates: List[Path] = []

    # 1. System Python dist-packages / site-packages
    for pat in (
        "/usr/local/lib/python*/dist-packages",
        "/usr/lib/python3/dist-packages",
    ):
        for sp_dir in sorted(glob.glob(pat)):
            candidates.append(Path(sp_dir))

    # 2. Local NeuTR repo Zig / CUDA / C++ / Python sources
    for sub in (
        repo_root / "zig" / "src",
        repo_root / "engines",
        repo_root / "tools",
        repo_root / "benchmarks",
        repo_root / "docs",
    ):
        candidates.append(sub)

    # 3. CUDA headers, CPython stdlib, system C/C++ headers
    candidates.extend(
        [
            Path("/usr/local/cuda/include"),
            Path("/usr/lib/python3.12"),
            Path(os.__file__).resolve().parent,
            Path("/usr/include"),
        ]
    )

    roots: List[Path] = []
    seen: Set[str] = set()
    for c in candidates:
        try:
            rc = c.resolve()
        except OSError:
            continue
        key = str(rc)
        if rc.is_dir() and key not in seen:
            seen.add(key)
            roots.append(rc)
    return roots


class StreamingCodeCorpus:
    """Harvests real open-source files and assigns DISJOINT file slices to each developer."""

    def __init__(
        self,
        roots: Sequence[Path],
        n_users: int = DEFAULT_USERS,
        bytes_per_token: float = DEFAULT_CODE_BYTES_PER_TOKEN,
        max_files: int = 12_000,
        chunk_target_bytes: int = 12_000,
    ) -> None:
        self.roots = [Path(r).resolve() for r in roots if Path(r).is_dir()]
        self.n_users = max(1, int(n_users))
        self.bytes_per_token = max(0.5, float(bytes_per_token))
        self.chunk_target_bytes = max(1024, int(chunk_target_bytes))
        self.files: List[Tuple[Path, str, int]] = []
        self._scan_files(max_files=max_files)
        if not self.files:
            raise FileNotFoundError(
                f"No real source files ({sorted(CODE_EXTENSIONS)}) found under {self.roots}"
            )

        manifest = hashlib.sha256()
        self.ext_counts: Dict[str, int] = {}
        self.total_source_bytes = 0
        for fp, rel, sz in self.files:
            manifest.update(f"{rel}:{sz}\n".encode("utf-8"))
            ext = fp.suffix.lower()
            self.ext_counts[ext] = self.ext_counts.get(ext, 0) + 1
            self.total_source_bytes += sz
        self.manifest_sha256 = manifest.hexdigest()

        # Partition real source files into N genuinely disjoint per-developer buckets!
        self.dev_buckets: List[List[Tuple[Path, str, int]]] = [[] for _ in range(self.n_users)]
        for idx, item in enumerate(self.files):
            self.dev_buckets[idx % self.n_users].append(item)
        # Fallback if a tiny test directory has fewer files than n_users
        for u in range(self.n_users):
            if not self.dev_buckets[u]:
                self.dev_buckets[u] = [self.files[u % len(self.files)]]

        self.disjoint_assignment = len(self.files) >= self.n_users
        self.min_files_per_dev = min(len(b) for b in self.dev_buckets)
        self.max_files_per_dev = max(len(b) for b in self.dev_buckets)

    def _scan_files(self, max_files: int) -> None:
        seen_real: Set[str] = set()
        # Cap per-root files so no single site-packages tree crowds out Zig/CUDA/C++ headers
        per_root_cap = max(300, max_files // max(1, min(len(self.roots), 6)))
        for root in self.roots:
            root_count = 0
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith(".")
                )
                for fn in sorted(filenames):
                    fp = Path(dirpath) / fn
                    if fp.suffix.lower() not in CODE_EXTENSIONS:
                        continue
                    try:
                        st = fp.stat()
                    except OSError:
                        continue
                    if not fp.is_file() or st.st_size < 384 or st.st_size > 1_500_000:
                        continue
                    real_s = str(fp.resolve())
                    if real_s in seen_real:
                        continue
                    seen_real.add(real_s)
                    try:
                        rel = str(fp.relative_to(root))
                    except ValueError:
                        rel = fn
                    self.files.append((fp, f"{root.name}/{rel}", int(st.st_size)))
                    root_count += 1
                    if len(self.files) >= max_files or root_count >= per_root_cap:
                        break
                if len(self.files) >= max_files or root_count >= per_root_cap:
                    break
            if len(self.files) >= max_files:
                break

    def estimate_tokens(self, text: str) -> int:
        return max(1, int(round(len(text.encode("utf-8")) / self.bytes_per_token)))

    def calibrate_against_live_server(
        self,
        base_url: str,
        model_name: str,
        headers: Dict[str, str],
    ) -> float:
        """Calibrate code bytes_per_token using one small ~8 KB live code sample."""
        sample_parts: List[str] = []
        sample_bytes = 0
        for _role, txt, _tok in self.iter_coding_turns(
            dev_idx=0, project_slug="oauth2-pkce", lang="Go", seed=1
        ):
            sample_parts.append(txt)
            sample_bytes += len(txt.encode("utf-8"))
            if sample_bytes >= 8_000:
                break
        if not sample_parts:
            return self.bytes_per_token
        sample = "\n".join(sample_parts)[:10_000]
        try:
            st, body, _ = http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": sample}],
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "max_tokens": 1,
                    "stream": False,
                },
                headers,
                timeout=120,
            )
            if st == 200 and isinstance(body, dict):
                pt = int((body.get("usage") or {}).get("prompt_tokens") or 0)
                eff_toks = pt - 24
                if eff_toks >= 400:
                    ratio = len(sample.encode("utf-8")) / float(eff_toks)
                    if 1.8 <= ratio <= 7.0:
                        self.bytes_per_token = ratio
        except Exception:
            pass
        return self.bytes_per_token

    def iter_coding_turns(
        self,
        dev_idx: int,
        project_slug: str,
        lang: str,
        seed: int,
    ) -> Iterator[Tuple[str, str, int]]:
        """Stream disjoint real source files framed as realistic developer debugging turns."""
        bucket = self.dev_buckets[dev_idx % len(self.dev_buckets)]
        n_b = len(bucket)
        order = list(range(n_b))
        random.Random(seed ^ (dev_idx * 10007)).shuffle(order)

        turn_no = 0
        pass_no = 0
        while True:
            pass_no += 1
            for idx in order:
                fp, rel_path, _sz = bucket[idx]
                try:
                    raw = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if len(raw) < 128:
                    continue

                sym_m = re.search(
                    r"\b(?:def|fn|pub fn|func|class|struct|interface|__global__\s+void)\s+([A-Za-z_][A-Za-z0-9_]{2,40})",
                    raw,
                )
                sym_name = sym_m.group(1) if sym_m else fp.stem

                pos = 0
                part_no = 0
                while pos < len(raw):
                    end = min(len(raw), pos + self.chunk_target_bytes)
                    if end < len(raw):
                        nl = raw.find("\n", end)
                        if nl != -1 and nl - end < 512:
                            end = nl + 1
                    snippet = raw[pos:end]
                    pos = end
                    part_no += 1
                    turn_no += 1

                    if turn_no % 5 == 0:
                        content = (
                            f"[CI job #{pass_no}.{turn_no} | project={project_slug} ({lang}) | dev_{dev_idx:03d}]\n"
                            f"$ git diff --stat {rel_path} && ci-check --symbol {sym_name}\n"
                            f"--- a/{project_slug}/{rel_path}\n"
                            f"+++ b/{project_slug}/{rel_path}\n"
                            f"@@ -{part_no * 40},20 +{part_no * 40},20 @@ {sym_name}\n"
                            f"{snippet}\n"
                            f"[ci-check] {project_slug}::{sym_name} part={part_no} OK (0 errors)\n"
                        )
                        role = "tool"
                    elif turn_no % 7 == 0:
                        content = (
                            f"[dev_{dev_idx:03d} PR review | {project_slug} ({lang}) | turn={turn_no}]\n"
                            f"Auditing `{rel_path}` around `{sym_name}` during `{project_slug}` sprint:\n"
                            f"```\n{snippet}\n```\n"
                            f"Notes: verify error propagation and zero allocations on hot path.\n"
                        )
                        role = "user"
                    else:
                        content = (
                            f"[read_file workspace={project_slug} lang={lang} path={rel_path} part={part_no} pass={pass_no}]\n"
                            f"{snippet}\n"
                            f"[eof {rel_path} part={part_no}]\n"
                        )
                        role = "document"

                    yield role, content, self.estimate_tokens(content)


# ---------------------------------------------------------------------------
# 100 Distinct Real Coding Session Fixtures (Language-Accurate Files & Diffs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DevSpec:
    dev_idx: int
    dev_name: str
    session_id: str
    project_slug: str
    lang: str
    incident_file: str
    refactor_file: str
    err_symbol: str
    policy_symbol: str
    test_suite: str
    incident_context: str
    refactor_summary: str
    api_key: str
    tenant_id_hash: int
    fact_pos_target: int
    error_code_val: str
    v1_pos_target: int
    v2_pos_target: int
    policy_v1: str
    policy_v2: str
    prompt_t1_style_idx: int
    prompt_t2_style_idx: int

    def auth_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def short_question(self) -> str:
        return f"[{self.lang}] {self.project_slug}: verify Commit v2 {self.policy_symbol} & {self.err_symbol}"

    def turn1_prompt(self) -> str:
        tpl = PROMPT_STYLES_T1[self.prompt_t1_style_idx % len(PROMPT_STYLES_T1)]
        return tpl.format(
            slug=self.project_slug,
            lang=self.lang,
            pol_sym=self.policy_symbol,
            ref_file=self.refactor_file,
            incident_ctx=self.incident_context,
        )

    def turn2_prompt(self) -> str:
        tpl = PROMPT_STYLES_T2[self.prompt_t2_style_idx % len(PROMPT_STYLES_T2)]
        return tpl.format(
            slug=self.project_slug,
            suite=self.test_suite,
            pol_sym=self.policy_symbol,
            err_sym=self.err_symbol,
            inc_file=self.incident_file,
        )


def _format_const_line(lang: str, sym: str, val: str) -> str:
    """Format a language-authentic constant declaration for the given language."""
    if lang == "Go":
        return f'const {sym} = "{val}"'
    if lang == "TypeScript":
        return f'export const {sym}: string = "{val}";'
    if lang == "Rust":
        return f'pub const {sym}: &str = "{val}";'
    if lang == "Zig":
        return f'pub const {sym}: []const u8 = "{val}";'
    if lang in ("C++", "CUDA"):
        return f'inline constexpr const char* {sym} = "{val}";'
    if lang == "SQL":
        return f"SET app.{sym.lower()} = '{val}';"
    if lang == "Terraform":
        return f'  {sym.lower()} = "{val}" # {sym}'
    if lang == "YAML/K8s":
        return f'  {sym}: "{val}"'
    return f'{sym} = "{val}"'


def build_dev_specs(
    n_users: int,
    tokens_per_user: int,
    seed: int,
) -> List[DevSpec]:
    """Generate `n_users` genuinely distinct coding sessions from PROJECTS_100."""
    rng = random.Random(seed)
    used_vals: Set[str] = set()

    def unique_val(prefix: str) -> str:
        while True:
            val = f"{prefix}_{rng.choice(CODE_WORDS)}_{rng.randint(1000, 9999)}"
            if val not in used_vals:
                used_vals.add(val)
                return val

    specs: List[DevSpec] = []
    for u in range(n_users):
        base = PROJECTS_100[u % len(PROJECTS_100)]
        slug, lang, inc_file, ref_file, err_sym, pol_sym, suite, inc_ctx, ref_sum = base
        if u >= len(PROJECTS_100):
            # Support --users > 100 cleanly if requested
            suffix = f"-r{u // len(PROJECTS_100)}"
            slug = f"{slug}{suffix}"
            err_sym = f"{err_sym}_{u}"
            pol_sym = f"{pol_sym}_{u}"
            suite = f"{suite}_{u}"

        fact_pos = int(tokens_per_user * rng.uniform(0.10, 0.60))
        v1_pos = int(tokens_per_user * rng.uniform(0.18, 0.35))
        v2_pos = int(tokens_per_user * rng.uniform(0.75, 0.92))
        if abs(fact_pos - v1_pos) < max(500, tokens_per_user // 35):
            fact_pos = int(tokens_per_user * 0.50)

        api_key = f"sk-dev-{u:03d}-{secrets.token_hex(12)}"
        tenant_hash = (
            0xD000_0000_0000_0000 | ((seed & 0xFFFF_FFFF) << 16) | (u + 1)
        ) & 0xFFFF_FFFF_FFFF_FFFF

        err_prefix = slug.split("-")[0].upper()[:6]
        specs.append(
            DevSpec(
                dev_idx=u,
                dev_name=f"dev_{u:03d}",
                session_id=f"coding_dev_{u:03d}",
                project_slug=slug,
                lang=lang,
                incident_file=inc_file,
                refactor_file=ref_file,
                err_symbol=err_sym,
                policy_symbol=pol_sym,
                test_suite=suite,
                incident_context=inc_ctx,
                refactor_summary=ref_sum,
                api_key=api_key,
                tenant_id_hash=tenant_hash,
                fact_pos_target=fact_pos,
                error_code_val=unique_val(f"ERR_{err_prefix}"),
                v1_pos_target=v1_pos,
                v2_pos_target=v2_pos,
                policy_v1=unique_val(f"V1_{err_prefix}"),
                policy_v2=unique_val(f"V2_{err_prefix}"),
                prompt_t1_style_idx=(u + seed) % len(PROMPT_STYLES_T1),
                prompt_t2_style_idx=(u * 3 + seed) % len(PROMPT_STYLES_T2),
            )
        )
    return specs


def build_dev_events(spec: DevSpec) -> List[Tuple[int, str, str, str]]:
    """Create the 3 authentic language-specific incident/commit events for `spec`."""
    u = spec.dev_idx
    err_decl = _format_const_line(spec.lang, spec.err_symbol, spec.error_code_val)
    v1_decl = _format_const_line(spec.lang, spec.policy_symbol, spec.policy_v1)
    v2_decl = _format_const_line(spec.lang, spec.policy_symbol, spec.policy_v2)

    fact_msg = (
        f"[incident-trace + read_file | project={spec.project_slug} ({spec.lang}) | {spec.incident_file} | commit 8c3a{u:03x}]\n"
        f"# Incident context: {spec.incident_context}\n"
        f"{err_decl}\n"
        f"[CI log] Failing assertion referenced {spec.err_symbol}={spec.error_code_val} in {spec.incident_file}\n"
    )

    commit_v1_msg = (
        f"[git show commit v1-{spec.project_slug}] Initial rollout in {spec.refactor_file} ({spec.lang})\n"
        f"--- /dev/null\n"
        f"+++ b/{spec.refactor_file}\n"
        f"+{v1_decl}\n"
        f"# Initial Commit v1 config for {spec.project_slug}: {spec.policy_symbol}={spec.policy_v1}\n"
    )

    commit_v2_msg = (
        f"[git show commit v2-{spec.project_slug}] PR REFACTOR: {spec.refactor_summary} ({spec.refactor_file})\n"
        f"--- a/{spec.refactor_file}\n"
        f"+++ b/{spec.refactor_file}\n"
        f"-{v1_decl}  // deprecated Commit v1\n"
        f"+{v2_decl}  // current authoritative Commit v2 post-refactor\n"
        f"# UPDATE: Commit v2 supersedes Commit v1 in {spec.project_slug}. "
        f"Authoritative value: {spec.policy_symbol}={spec.policy_v2}\n"
    )

    return [
        (spec.fact_pos_target, "tool", fact_msg, "code_fact"),
        (spec.v1_pos_target, "tool", commit_v1_msg, "commit_v1"),
        (spec.v2_pos_target, "tool", commit_v2_msg, "commit_v2"),
    ]


def ingest_single_dev_session(
    base_url: str,
    spec: DevSpec,
    corpus: StreamingCodeCorpus,
    target_tokens: int,
    seed: int,
    batch_max_bytes: int = 1_200_000,
    timeout: int = 300,
) -> Dict[str, Any]:
    """Create and stream `target_tokens` of disjoint real coding turns + project events."""
    t0 = time.perf_counter()
    headers = spec.auth_headers()
    http_json_must_ok(
        "POST",
        f"{base_url}/v1/orbital/sessions",
        {
            "session_id": spec.session_id,
            "tenant_id_hash": f"0x{spec.tenant_id_hash:016x}",
        },
        headers,
        timeout=timeout,
    )

    events = sorted(build_dev_events(spec), key=lambda x: x[0])
    ev_i = 0
    cur_tok = 0
    planted: Dict[str, int] = {}
    batch: List[Dict[str, Any]] = []
    batch_bytes = 0

    def flush() -> None:
        nonlocal batch, batch_bytes
        if not batch:
            return
        http_json_must_ok(
            "POST",
            f"{base_url}/v1/orbital/sessions/{spec.session_id}/append",
            {"messages": batch},
            headers,
            timeout=timeout,
        )
        batch = []
        batch_bytes = 0

    if target_tokens > 0:
        for role, content, doc_toks in corpus.iter_coding_turns(
            dev_idx=spec.dev_idx,
            project_slug=spec.project_slug,
            lang=spec.lang,
            seed=seed,
        ):
            while ev_i < len(events) and cur_tok >= events[ev_i][0]:
                flush()
                _, ev_role, ev_content, ev_label = events[ev_i]
                planted[ev_label] = cur_tok
                et = corpus.estimate_tokens(ev_content)
                resp, _ = http_json_must_ok(
                    "POST",
                    f"{base_url}/v1/orbital/sessions/{spec.session_id}/append",
                    {"messages": [{"role": ev_role, "content": ev_content, "tokens": et}]},
                    headers,
                    timeout=timeout,
                )
                cur_tok = int(resp.get("total_tokens", cur_tok + et))
                ev_i += 1

            batch.append({"role": role, "content": content, "tokens": doc_toks})
            batch_bytes += len(content) + 64
            cur_tok += doc_toks
            if batch_bytes >= batch_max_bytes or cur_tok >= target_tokens:
                flush()
            if cur_tok >= target_tokens:
                break

    flush()
    while ev_i < len(events):
        _, ev_role, ev_content, ev_label = events[ev_i]
        planted[ev_label] = cur_tok
        et = corpus.estimate_tokens(ev_content)
        resp, _ = http_json_must_ok(
            "POST",
            f"{base_url}/v1/orbital/sessions/{spec.session_id}/append",
            {"messages": [{"role": ev_role, "content": ev_content, "tokens": et}]},
            headers,
            timeout=timeout,
        )
        cur_tok = int(resp.get("total_tokens", cur_tok + et))
        ev_i += 1

    stats, _ = http_json_must_ok(
        "GET",
        f"{base_url}/v1/orbital/sessions/{spec.session_id}",
        None,
        headers,
        timeout=60,
    )
    dt = time.perf_counter() - t0
    return {
        "uid": spec.dev_idx,
        "dev_name": spec.dev_name,
        "session_id": spec.session_id,
        "project": spec.project_slug,
        "lang": spec.lang,
        "total_tokens": int(stats.get("total_tokens", cur_tok)),
        "total_records": int(stats.get("total_records", 0)),
        "spill_bytes": int(stats.get("spill_bytes", 0)),
        "ram_text_bytes": int(stats.get("ram_text_bytes", 0)),
        "planted_positions": planted,
        "ingest_wall_s": round(dt, 3),
    }


# ---------------------------------------------------------------------------
# Background Telemetry Sampler (250ms /health + /proc/<pid> + nvidia-smi)
# ---------------------------------------------------------------------------


def _extract_health_fields(body: Dict[str, Any]) -> Dict[str, Any]:
    """Extract nested `context_tiers` + top-level `/health` metrics uniformly."""
    ct = body.get("context_tiers") if isinstance(body.get("context_tiers"), dict) else {}
    kv_mib = float(body.get("kv_mib") or 0.0)
    vmm_mib = float(body.get("vmm_used_mib") or 0.0)
    rss_mib = float(body.get("rss_mib") or 0.0)
    active_slots = int(body.get("active_slots") or 0)
    queue_depth = int(body.get("queue_depth") or 0)
    active_sessions = int(
        ct.get("orbital_sessions_active")
        if "orbital_sessions_active" in ct
        else (body.get("orbital_sessions_active") or 0)
    )
    tokens_stored = int(
        ct.get("orbital_tokens_stored")
        if "orbital_tokens_stored" in ct
        else (body.get("orbital_tokens_stored") or 0)
    )
    spill_mib = float(
        ct.get("orbital_spill_mib")
        if "orbital_spill_mib" in ct
        else (body.get("orbital_spill_mib") or 0.0)
    )
    total_gen_tokens = int(body.get("total_gen_tokens") or 0)
    decode_tok_s = float(body.get("decode_tok_s") or 0.0)
    return {
        "kv_mib": kv_mib,
        "vmm_mib": vmm_mib,
        "rss_mib": rss_mib,
        "active_slots": active_slots,
        "queue_depth": queue_depth,
        "active_sessions": active_sessions,
        "total_tokens": tokens_stored,
        "spill_mib": spill_mib,
        "total_gen_tokens": total_gen_tokens,
        "decode_tok_s": decode_tok_s,
    }


class LiveTokenCounter:
    """Thread-safe counter for live aggregate streaming tok/s & client in-flight depth."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens = 0
        self._in_flight = 0
        self._last_tokens = 0
        self._last_ts = time.perf_counter()

    def add_tokens(self, n: int = 1) -> None:
        with self._lock:
            self._tokens += n

    def enter_req(self) -> None:
        with self._lock:
            self._in_flight += 1

    def exit_req(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    def snapshot_rate_and_inflight(self) -> Tuple[float, int]:
        now = time.perf_counter()
        with self._lock:
            dt = max(1e-3, now - self._last_ts)
            d_tok = self._tokens - self._last_tokens
            self._last_tokens = self._tokens
            self._last_ts = now
            return round(float(d_tok) / dt, 2), self._in_flight


class TelemetryPoller:
    """Polls `/health` every 250ms, tracks peaks, and emits live `health` JSONL events."""

    def __init__(
        self,
        base_url: str,
        headers: Dict[str, str],
        emitter: LiveEventEmitter,
        token_counter: LiveTokenCounter,
        server_pid: Optional[int] = None,
        interval_s: float = 0.25,
        fallback_total_tokens: int = 0,
        fallback_active_sessions: int = 0,
    ) -> None:
        self.base_url = base_url
        self.headers = headers
        self.emitter = emitter
        self.token_counter = token_counter
        self.server_pid = server_pid
        self.interval_s = max(0.05, float(interval_s))
        self.fallback_total_tokens = fallback_total_tokens
        self.fallback_active_sessions = fallback_active_sessions
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_gpu_poll = 0.0
        self._last_gpu_mib: Optional[float] = None
        self._prev_srv_gen_tok: Optional[int] = None
        self._prev_srv_ts: Optional[float] = None

        self.kv_mib: List[float] = []
        self.vmm_used_mib: List[float] = []
        self.server_rss_mib: List[float] = []
        self.gpu_mem_used_mib: List[float] = []
        self.active_slots_samples: List[int] = []
        self.queue_depth_samples: List[int] = []
        self.orbital_sessions_active: List[int] = []
        self.orbital_tokens_stored: List[int] = []
        self.orbital_spill_mib: List[float] = []

    def sample_once(self) -> None:
        now = time.perf_counter()
        client_rate, in_flight = self.token_counter.snapshot_rate_and_inflight()
        hf: Dict[str, Any] = {
            "kv_mib": 0.0,
            "vmm_mib": 0.0,
            "rss_mib": 0.0,
            "active_slots": 0,
            "queue_depth": 0,
            "active_sessions": self.fallback_active_sessions,
            "total_tokens": self.fallback_total_tokens,
            "spill_mib": 0.0,
            "total_gen_tokens": 0,
            "decode_tok_s": 0.0,
        }
        try:
            st, body, _ = http_json("GET", f"{self.base_url}/health", None, self.headers, timeout=3)
            if st == 200 and isinstance(body, dict):
                hf = _extract_health_fields(body)
        except Exception:
            pass

        if self.server_pid is not None:
            cur, hwm = get_pid_rss_mib(self.server_pid)
            if hwm > hf["rss_mib"]:
                hf["rss_mib"] = hwm
            elif cur > hf["rss_mib"]:
                hf["rss_mib"] = cur

        if now - self._last_gpu_poll >= 1.0:
            self._last_gpu_poll = now
            gm = query_gpu_mem_used_mib()
            if gm is not None:
                self._last_gpu_mib = gm
                self.gpu_mem_used_mib.append(gm)

        agg_tok_s = client_rate
        if hf["total_gen_tokens"] > 0:
            if self._prev_srv_gen_tok is not None and self._prev_srv_ts is not None:
                dt_s = max(1e-3, now - self._prev_srv_ts)
                d_gen = max(0, hf["total_gen_tokens"] - self._prev_srv_gen_tok)
                if d_gen > 0:
                    agg_tok_s = round(float(d_gen) / dt_s, 2)
            self._prev_srv_gen_tok = hf["total_gen_tokens"]
            self._prev_srv_ts = now
        if agg_tok_s <= 0.0 and hf["decode_tok_s"] > 0.0 and hf["active_slots"] > 0:
            agg_tok_s = round(hf["decode_tok_s"], 2)

        eff_queue = hf["queue_depth"] if hf["queue_depth"] > 0 else max(0, in_flight - hf["active_slots"])
        eff_sessions = hf["active_sessions"] if hf["active_sessions"] > 0 else self.fallback_active_sessions
        eff_tokens = hf["total_tokens"] if hf["total_tokens"] > 0 else self.fallback_total_tokens

        if math.isfinite(hf["kv_mib"]):
            self.kv_mib.append(hf["kv_mib"])
        if math.isfinite(hf["vmm_mib"]):
            self.vmm_used_mib.append(hf["vmm_mib"])
        if math.isfinite(hf["rss_mib"]) and hf["rss_mib"] > 0:
            self.server_rss_mib.append(hf["rss_mib"])
        self.active_slots_samples.append(hf["active_slots"])
        self.queue_depth_samples.append(eff_queue)
        self.orbital_sessions_active.append(eff_sessions)
        self.orbital_tokens_stored.append(eff_tokens)
        if math.isfinite(hf["spill_mib"]):
            self.orbital_spill_mib.append(hf["spill_mib"])

        self.emitter.emit(
            "health",
            gpu_kv_mib=round(hf["kv_mib"], 2),
            vmm_mib=round(hf["vmm_mib"], 2),
            rss_mib=round(hf["rss_mib"], 2),
            gpu_mem_used_mib=round(self._last_gpu_mib, 2) if self._last_gpu_mib is not None else None,
            active_slots=hf["active_slots"],
            queue_depth=eff_queue,
            agg_tok_s=agg_tok_s,
            active_sessions=eff_sessions,
            total_tokens=eff_tokens,
        )

    def start(self) -> None:
        self.sample_once()

        def _loop() -> None:
            while not self._stop.wait(self.interval_s):
                self.sample_once()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.sample_once()
        return {
            "samples": max(len(self.kv_mib), len(self.server_rss_mib), len(self.gpu_mem_used_mib)),
            "peak_kv_mib": round(max(self.kv_mib), 2) if self.kv_mib else 0.0,
            "peak_vmm_used_mib": round(max(self.vmm_used_mib), 2) if self.vmm_used_mib else 0.0,
            "peak_server_rss_mib": round(max(self.server_rss_mib), 2) if self.server_rss_mib else 0.0,
            "peak_gpu_mem_used_mib": round(max(self.gpu_mem_used_mib), 2) if self.gpu_mem_used_mib else None,
            "peak_active_slots": max(self.active_slots_samples) if self.active_slots_samples else 0,
            "peak_queue_depth": max(self.queue_depth_samples) if self.queue_depth_samples else 0,
            "max_orbital_sessions_active": max(self.orbital_sessions_active) if self.orbital_sessions_active else 0,
            "max_orbital_tokens_stored": max(self.orbital_tokens_stored) if self.orbital_tokens_stored else 0,
            "peak_orbital_spill_mib": round(max(self.orbital_spill_mib), 2) if self.orbital_spill_mib else 0.0,
        }


# ---------------------------------------------------------------------------
# Deterministic Per-Project Repo Tool Executor (Zero Answer Leakage!)
# ---------------------------------------------------------------------------


def _parse_tool_args(raw_args: str) -> Dict[str, Any]:
    s = raw_args.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return parse_json_obj(s)


def execute_read_file_symbol_tool(spec: DevSpec, args: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Validate `read_file_symbol(file, symbol)` for either refactor or incident file (zero secret leak)."""
    file_arg = str(args.get("file", "")).strip()
    sym_arg = str(args.get("symbol", "")).strip()
    ref_base = Path(spec.refactor_file).name
    inc_base = Path(spec.incident_file).name

    ref_file_ok = bool(file_arg) and (
        file_arg == spec.refactor_file or ref_base in file_arg or spec.project_slug in file_arg
    )
    ref_sym_ok = (sym_arg == spec.policy_symbol) or (spec.policy_symbol in sym_arg)
    if ref_file_ok and ref_sym_ok:
        return True, {
            "found": True,
            "project": spec.project_slug,
            "lang": spec.lang,
            "file": spec.refactor_file,
            "symbol": spec.policy_symbol,
            "latest_commit": f"v2-{spec.project_slug}",
            "supersedes_commit": f"v1-{spec.project_slug}",
            "refactor_summary": spec.refactor_summary,
            "status": "verified_in_commit_v2_diff",
        }

    inc_file_ok = bool(file_arg) and (
        file_arg == spec.incident_file or inc_base in file_arg or spec.project_slug in file_arg
    )
    inc_sym_ok = (sym_arg == spec.err_symbol) or (spec.err_symbol in sym_arg)
    if inc_file_ok and inc_sym_ok:
        return True, {
            "found": True,
            "project": spec.project_slug,
            "lang": spec.lang,
            "file": spec.incident_file,
            "symbol": spec.err_symbol,
            "latest_commit": f"8c3a{spec.dev_idx:03x}",
            "incident_context": spec.incident_context,
            "status": "verified_in_incident_guard",
        }

    return False, {
        "found": False,
        "project": spec.project_slug,
        "lang": spec.lang,
        "file": file_arg,
        "symbol": sym_arg,
        "status": "invalid_file_or_symbol",
    }


def execute_grep_codebase_tool(spec: DevSpec, args: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Validate `grep_codebase(pattern, path_glob)` and return deterministic call sites (zero secret leak)."""
    pat = str(args.get("pattern", "")).strip()
    path_glob = str(args.get("path_glob", "")).strip()
    pat_l = pat.lower()

    if not pat:
        return False, {"project": spec.project_slug, "pattern": "", "matches": 0, "status": "empty_pattern"}

    if spec.policy_symbol.lower() in pat_l or pat_l in spec.policy_symbol.lower():
        return True, {
            "project": spec.project_slug,
            "lang": spec.lang,
            "pattern": pat,
            "path_glob": path_glob or "*",
            "matches": 3,
            "files_matched": [spec.refactor_file, f"tests/{spec.test_suite}"],
            "deprecated_v1_refs": 0,
            "status": "ok",
        }

    if spec.err_symbol.lower() in pat_l or pat_l in spec.err_symbol.lower():
        return True, {
            "project": spec.project_slug,
            "lang": spec.lang,
            "pattern": pat,
            "path_glob": path_glob or "*",
            "matches": 2,
            "files_matched": [spec.incident_file, f"tests/{spec.test_suite}"],
            "incident_context": spec.incident_context,
            "status": "ok",
        }

    if (
        spec.test_suite.lower() in pat_l
        or pat_l in spec.test_suite.lower()
        or spec.project_slug.lower() in pat_l
        or Path(spec.refactor_file).stem.lower() in pat_l
        or Path(spec.incident_file).stem.lower() in pat_l
    ):
        return True, {
            "project": spec.project_slug,
            "lang": spec.lang,
            "pattern": pat,
            "path_glob": path_glob or "*",
            "matches": 2,
            "files_matched": [spec.refactor_file, spec.incident_file],
            "ci_workflow": f".github/workflows/{spec.project_slug}.yml",
            "status": "ok",
        }

    return False, {
        "project": spec.project_slug,
        "pattern": pat,
        "path_glob": path_glob,
        "matches": 0,
        "status": "no_matches_for_project_symbols",
    }


def execute_git_commit_diff_tool(spec: DevSpec, args: Dict[str, Any]) -> Tuple[bool, bool, bool, Dict[str, Any]]:
    """Validate `git_commit_diff(file, symbol, observed_value)` against Commit v2 ground truth (zero leak)."""
    file_arg = str(args.get("file", "")).strip()
    sym_arg = str(args.get("symbol", "")).strip()
    obs_arg = str(args.get("observed_value", args.get("value", ""))).strip()

    ref_base = Path(spec.refactor_file).name
    file_ok = bool(file_arg) and (
        file_arg == spec.refactor_file or ref_base in file_arg or spec.project_slug in file_arg
    )
    sym_ok = (sym_arg == spec.policy_symbol) or (spec.policy_symbol in sym_arg)
    val_v2_ok = obs_arg == spec.policy_v2
    stale_v1 = obs_arg == spec.policy_v1
    valid = bool(file_ok and sym_ok and val_v2_ok)
    return (
        valid,
        val_v2_ok,
        stale_v1,
        {
            "project": spec.project_slug,
            "lang": spec.lang,
            "file": spec.refactor_file,
            "symbol": spec.policy_symbol,
            "commit": f"v2-{spec.project_slug}",
            "supersedes_commit": f"v1-{spec.project_slug}",
            "commit_v2_value_match": val_v2_ok,
            "stale_v1_detected": stale_v1,
            "refactor_summary": spec.refactor_summary,
            "status": "commit_v2_verified" if valid else ("stale_v1_rejected" if stale_v1 else "diff_mismatch"),
        },
    )


def execute_run_project_tests_tool(spec: DevSpec, args: Dict[str, Any]) -> Tuple[bool, bool, bool, bool, Dict[str, Any]]:
    """Validate `run_project_tests(test_suite, expected_value, error_code)` against ground truth."""
    suite_arg = str(args.get("test_suite", "")).strip()
    val_arg = str(args.get("expected_value", args.get("value", ""))).strip()
    err_arg = str(args.get("error_code", "")).strip()

    suite_ok = bool(suite_arg) and (
        suite_arg == spec.test_suite
        or spec.test_suite.lower() in suite_arg.lower()
        or spec.project_slug.replace("-", "_") in suite_arg.lower()
    )
    val_v2_ok = val_arg == spec.policy_v2
    stale_v1 = val_arg == spec.policy_v1
    err_ok = err_arg == spec.error_code_val
    passed = bool(suite_ok and val_v2_ok and err_ok)
    return (
        passed,
        val_v2_ok,
        err_ok,
        stale_v1,
        {
            "project": spec.project_slug,
            "test_suite": suite_arg or spec.test_suite,
            "passed": passed,
            "checked_commit": f"v2-{spec.project_slug}",
            "commit_v2_value_match": val_v2_ok,
            "incident_error_code_match": err_ok,
            "stale_v1_detected": stale_v1,
        },
    )


def dispatch_tool_call(
    spec: DevSpec,
    tool_name: str,
    args: Dict[str, Any],
) -> Tuple[bool, bool, bool, bool, Dict[str, Any]]:
    """Execute any of the 4 repo tools -> (valid, val_v2_ok, err_ok, stale_v1, result_dict)."""
    if tool_name == "read_file_symbol":
        valid, out = execute_read_file_symbol_tool(spec, args)
        return valid, False, False, False, out
    if tool_name == "grep_codebase":
        valid, out = execute_grep_codebase_tool(spec, args)
        return valid, False, False, False, out
    if tool_name == "git_commit_diff":
        valid, v2_ok, stale_v1, out = execute_git_commit_diff_tool(spec, args)
        return valid, v2_ok, False, stale_v1, out
    if tool_name == "run_project_tests":
        return execute_run_project_tests_tool(spec, args)
    return False, False, False, False, {"error": f"unknown_tool:{tool_name}", "project": spec.project_slug}


# ---------------------------------------------------------------------------
# Realistic N-Turn Coding Workflow Plan (Default 20 Turns, Prefix-Cache Optimal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnStep:
    turn_no: int
    label: str
    kind: str  # "tool" | "prose" | "final_json"
    orb1: bool
    prompt: str
    expected_tool: Optional[str] = None


def build_turn_plan(spec: DevSpec, n_turns: int = DEFAULT_TURNS_PER_USER) -> List[TurnStep]:
    """Build a realistic `n_turns`-turn coding session plan with surgical ORB1 recall & prefix-cache reuse."""
    n_turns = max(3, int(n_turns))
    ref_dir = str(Path(spec.refactor_file).parent) + "/**"
    inc_dir = str(Path(spec.incident_file).parent) + "/**"

    final_prompt = (
        f"Summarize the `{spec.project_slug}` fix as a compact JSON object ONLY with exact keys: "
        '{"project": "...", "error_code": "...", "commit_v2_value": "...", "tests_passed": true|false}.'
    )

    if n_turns == 3:
        return [
            TurnStep(1, "read_file_symbol", "tool", True, spec.turn1_prompt(), "read_file_symbol"),
            TurnStep(2, "run_project_tests", "tool", True, spec.turn2_prompt(), "run_project_tests"),
            TurnStep(3, "final_summary", "final_json", False, final_prompt, None),
        ]

    t1_cold_diff = (
        f"Debugging `{spec.project_slug}` ({spec.lang}): check our session history for Commit v2's updated "
        f"`{spec.policy_symbol}` in `{spec.refactor_file}` (superseding deprecated Commit v1) and call "
        f"`git_commit_diff(file=\"{spec.refactor_file}\", symbol=\"{spec.policy_symbol}\", observed_value=<Commit v2 value>)`."
    )
    t_mid_cold_tests = (
        f"Deep repo check on `{spec.project_slug}`: recall the exact buried `{spec.err_symbol}` value from "
        f"`{spec.incident_file}` ({spec.incident_context}) and the current Commit v2 `{spec.policy_symbol}` "
        f"from `{spec.refactor_file}`, then call `run_project_tests(test_suite=\"{spec.test_suite}\", "
        f"expected_value=<Commit v2 {spec.policy_symbol}>, error_code=<{spec.err_symbol} from {spec.incident_file}>)`."
    )

    pre_mid_pool: List[Tuple[str, str, str, Optional[str]]] = [
        (
            "read_file_symbol",
            "tool",
            f"Inspect the Commit v2 symbol metadata by calling `read_file_symbol(file=\"{spec.refactor_file}\", symbol=\"{spec.policy_symbol}\")`.",
            "read_file_symbol",
        ),
        (
            "grep_codebase",
            "tool",
            f"Search `{ref_dir}` for callers of `{spec.policy_symbol}` via `grep_codebase(pattern=\"{spec.policy_symbol}\", path_glob=\"{ref_dir}\")`.",
            "grep_codebase",
        ),
        (
            "review_callsites",
            "prose",
            f"In 1 concise sentence (<=20 words), confirm whether the `{spec.policy_symbol}` call sites align with `{spec.refactor_summary}`.",
            None,
        ),
        (
            "read_incident_guard",
            "tool",
            f"Inspect the incident guard module by calling `read_file_symbol(file=\"{spec.incident_file}\", symbol=\"{spec.err_symbol}\")`.",
            "read_file_symbol",
        ),
        (
            "grep_incident_refs",
            "tool",
            f"Trace references to `{spec.err_symbol}` by calling `grep_codebase(pattern=\"{spec.err_symbol}\", path_glob=\"{inc_dir}\")`.",
            "grep_codebase",
        ),
        (
            "root_cause_note",
            "prose",
            f"In 1 concise sentence (<=20 words), explain how `{spec.refactor_summary}` prevents `{spec.incident_context}`.",
            None,
        ),
        (
            "recheck_commit_diff",
            "tool",
            f"Before running tests, call `git_commit_diff(file=\"{spec.refactor_file}\", symbol=\"{spec.policy_symbol}\", observed_value=<Commit v2 value>)` to confirm no deprecated Commit v1 setting remains.",
            "git_commit_diff",
        ),
        (
            "pre_test_plan",
            "prose",
            f"In 1 concise sentence (<=20 words), state what `{spec.test_suite}` must assert for `{spec.policy_symbol}` and `{spec.err_symbol}`.",
            None,
        ),
    ]

    post_mid_pool: List[Tuple[str, str, str, Optional[str]]] = [
        (
            "test_verdict_note",
            "prose",
            f"In 1 concise sentence (<=20 words), interpret the `{spec.test_suite}` verification result.",
            None,
        ),
        (
            "grep_ci_suite",
            "tool",
            f"Check CI test hooks by calling `grep_codebase(pattern=\"{spec.test_suite}\")`.",
            "grep_codebase",
        ),
        (
            "rollout_risk_note",
            "prose",
            f"In 1 concise sentence (<=20 words), name one canary rollout metric to monitor for `{spec.project_slug}` ({spec.lang}).",
            None,
        ),
        (
            "verify_release_sym",
            "tool",
            f"Confirm release-branch symbol parity via `read_file_symbol(file=\"{spec.refactor_file}\", symbol=\"{spec.policy_symbol}\")`.",
            "read_file_symbol",
        ),
        (
            "rollback_trigger",
            "prose",
            f"In 1 concise sentence (<=20 words), state the rollback trigger if `{spec.err_symbol}` reappears in production.",
            None,
        ),
        (
            "grep_zero_v1",
            "tool",
            f"Audit the repository for any lingering Commit v1 `{spec.policy_symbol}` references by calling `grep_codebase(pattern=\"{spec.policy_symbol}\")`.",
            "grep_codebase",
        ),
        (
            "final_diff_signoff",
            "tool",
            f"Run final pre-merge diff sign-off: call `git_commit_diff(file=\"{spec.refactor_file}\", symbol=\"{spec.policy_symbol}\", observed_value=<Commit v2 value>)`.",
            "git_commit_diff",
        ),
        (
            "final_ci_tests",
            "tool",
            f"Execute the final post-review CI suite via `run_project_tests(test_suite=\"{spec.test_suite}\", expected_value=<Commit v2 value>, error_code=<{spec.err_symbol} value>)`.",
            "run_project_tests",
        ),
        (
            "merge_signoff",
            "prose",
            f"In 1 concise sentence (<=20 words), give merge sign-off for `{spec.project_slug}` citing `{spec.test_suite}`.",
            None,
        ),
    ]

    mid_turn = max(2, min(n_turns - 1, n_turns // 2))
    steps: List[TurnStep] = [
        TurnStep(1, "git_commit_diff", "tool", True, t1_cold_diff, "git_commit_diff")
    ]
    pre_idx = 0
    post_idx = 0
    for t in range(2, n_turns):
        if t == mid_turn:
            steps.append(TurnStep(t, "run_project_tests", "tool", True, t_mid_cold_tests, "run_project_tests"))
        elif t < mid_turn:
            lbl, knd, prm, exp = pre_mid_pool[pre_idx % len(pre_mid_pool)]
            pre_idx += 1
            steps.append(TurnStep(t, lbl, knd, False, prm, exp))
        else:
            lbl, knd, prm, exp = post_mid_pool[post_idx % len(post_mid_pool)]
            post_idx += 1
            steps.append(TurnStep(t, lbl, knd, False, prm, exp))
    steps.append(TurnStep(n_turns, "final_summary", "final_json", False, final_prompt, None))
    return steps


# ---------------------------------------------------------------------------
# Wave A: 100 Concurrent N-Turn Dynamic Tool-Calling Coding Agents (2,000 Turns)
# ---------------------------------------------------------------------------


def run_wave_a_multiturn_herd(
    *,
    base_url: str,
    model_name: str,
    specs: Sequence[DevSpec],
    turns_per_user: int,
    stream: bool,
    max_tokens: int,
    orbital_top_k: int,
    orbital_max_hops: int,
    orbital_recall_budget: int,
    tool_mode: str,
    request_timeout: int,
    emitter: LiveEventEmitter,
    token_counter: LiveTokenCounter,
) -> Dict[str, Any]:
    """Run ALL `len(specs)` distinct developers concurrently through their N-turn coding loop."""
    n = len(specs)
    turns_per_user = max(3, int(turns_per_user))
    barrier = threading.Barrier(n)
    all_secrets: Dict[str, int] = {}
    for sp in specs:
        all_secrets[sp.error_code_val] = sp.dev_idx
        all_secrets[sp.policy_v1] = sp.dev_idx
        all_secrets[sp.policy_v2] = sp.dev_idx

    def _one_dev(sp: DevSpec) -> Dict[str, Any]:
        u = sp.dev_idx
        plan = build_turn_plan(sp, turns_per_user)
        t1_prompt = plan[0].prompt
        emitter.emit(
            "user_start",
            uid=u,
            dev=sp.dev_name,
            project=sp.project_slug,
            repo=sp.project_slug,
            lang=sp.lang,
            turns_total=turns_per_user,
            question=t1_prompt,
        )

        sys_prompt = (
            f"You are an expert {sp.lang} software engineer assisting {sp.dev_name} on repository `{sp.project_slug}`. "
            "Emit tool calls directly with no preamble; keep text replies to 1 concise sentence (<=20 words). "
            "Always prefer the latest Commit v2 refactor value over deprecated Commit v1."
        )
        if tool_mode == "auto-thinking":
            sys_prompt = "Keep thinking under 15 words. " + sys_prompt

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
        ]

        turn_results: List[Dict[str, Any]] = []
        turns_ok = 0
        dev_total_tool_calls = 0
        dev_valid_tool_calls = 0
        dev_missed_tool_turns = 0
        dev_tool_calls_by_name: Dict[str, int] = {}
        any_val_v2_ok = False
        any_err_ok = False
        any_stale_v1 = False
        run_tests_passed = False
        non_orb1_prompt_tokens = 0
        non_orb1_cached_tokens = 0
        all_text_for_leak_scan: List[str] = []
        last_http_status = 200
        first_error = ""
        dev_t0 = time.perf_counter()

        def _exec_turn(step: TurnStep) -> Dict[str, Any]:
            nonlocal last_http_status, first_error
            emitter.emit(
                "user_turn_start",
                uid=u,
                dev=sp.dev_name,
                project=sp.project_slug,
                repo=sp.project_slug,
                lang=sp.lang,
                turn=step.turn_no,
                turns_total=turns_per_user,
                label=step.label,
                orb1_recall=step.orb1,
            )
            # ALWAYS pass identical `tools=CODING_TOOLS` so Token 0 (system + tool schemas)
            # stays 100% bit-identical across all 20 turns for Glimmer's Radix Prefix Cache!
            if tool_mode == "auto-thinking":
                eff_tool_choice = "auto"
                eff_reasoning = "low"
            else:
                eff_tool_choice = "required" if step.kind == "tool" else "auto"
                eff_reasoning = "none"

            payload: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "tools": CODING_TOOLS,
                "tool_choice": eff_tool_choice,
                "temperature": 0.0,
                "reasoning_effort": eff_reasoning,
                "max_tokens": max_tokens,
            }
            if step.orb1:
                payload["orbital_session_id"] = sp.session_id
                payload["orbital_top_k"] = orbital_top_k
                payload["orbital_max_hops"] = orbital_max_hops
                payload["orbital_recall_budget_tokens"] = orbital_recall_budget

            def _on_ttft(ms: float) -> None:
                emitter.emit("user_ttft", uid=u, turn=step.turn_no, ttft_ms=ms)

            def _on_delta(text_chunk: str, tok_count: int) -> None:
                token_counter.add_tokens(max(1, len(text_chunk) // 4))
                emitter.emit(
                    "user_delta",
                    uid=u,
                    turn=step.turn_no,
                    delta=text_chunk[:120],
                    tok_count=tok_count,
                )

            token_counter.enter_req()
            try:
                res = http_chat_turn(
                    f"{base_url}/v1/chat/completions",
                    payload,
                    sp.auth_headers(),
                    stream=stream,
                    timeout=request_timeout,
                    on_ttft=_on_ttft,
                    on_delta=_on_delta,
                    delta_emit_stride=3,
                )
            finally:
                token_counter.exit_req()

            last_http_status = res["status"]
            if res["status"] != 200 and not first_error:
                first_error = res["error"] or f"HTTP {res['status']}"
            all_text_for_leak_scan.append(res.get("reply", ""))
            for tc in res.get("tool_calls") or []:
                all_text_for_leak_scan.append(json.dumps(tc))
            return res

        try:
            barrier.wait(timeout=60)
        except threading.BrokenBarrierError:
            pass

        for step in plan:
            messages.append({"role": "user", "content": step.prompt})
            res = _exec_turn(step)
            turn_results.append(res)
            if res["status"] != 200:
                break
            turns_ok += 1
            if not step.orb1:
                non_orb1_prompt_tokens += int(res.get("prompt_tokens") or 0)
                non_orb1_cached_tokens += int(res.get("cached_tokens") or 0)

            tcs = res.get("tool_calls") or []
            if tcs:
                messages.append(
                    {
                        "role": "assistant",
                        "content": res.get("reply") or None,
                        "tool_calls": tcs,
                    }
                )
                for tc_idx, tc in enumerate(tcs):
                    tc_id = str(tc.get("id") or f"call_t{step.turn_no}_{u}_{tc_idx}")
                    tc_name = str((tc.get("function") or {}).get("name") or "")
                    tc_args = _parse_tool_args(str((tc.get("function") or {}).get("arguments") or "{}"))
                    valid, v2_ok, err_ok, stale_v1, tool_out = dispatch_tool_call(sp, tc_name, tc_args)

                    dev_total_tool_calls += 1
                    if valid:
                        dev_valid_tool_calls += 1
                    dev_tool_calls_by_name[tc_name] = dev_tool_calls_by_name.get(tc_name, 0) + 1
                    any_val_v2_ok = any_val_v2_ok or v2_ok
                    any_err_ok = any_err_ok or err_ok
                    any_stale_v1 = any_stale_v1 or stale_v1
                    if tc_name == "run_project_tests" and valid:
                        run_tests_passed = True

                    emitter.emit(
                        "user_tool_call",
                        uid=u,
                        dev=sp.dev_name,
                        project=sp.project_slug,
                        lang=sp.lang,
                        turn=step.turn_no,
                        turns_total=turns_per_user,
                        tool_name=tc_name,
                        args=tc_args,
                        valid=valid,
                        result=tool_out,
                        user_tool_count=dev_total_tool_calls,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": json.dumps(tool_out),
                        }
                    )
            else:
                if step.kind == "tool" and tool_mode == "hybrid-required":
                    dev_missed_tool_turns += 1
                    emitter.emit(
                        "user_tool_call",
                        uid=u,
                        dev=sp.dev_name,
                        project=sp.project_slug,
                        lang=sp.lang,
                        turn=step.turn_no,
                        turns_total=turns_per_user,
                        tool_name="none",
                        args={},
                        valid=False,
                        result={"error": "no_tool_call_emitted"},
                        user_tool_count=dev_total_tool_calls,
                    )
                messages.append({"role": "assistant", "content": res.get("reply") or ""})

        dev_e2e_ms = round((time.perf_counter() - dev_t0) * 1000.0, 2)
        final_reply = turn_results[-1].get("reply", "") if len(turn_results) == turns_per_user else ""
        parsed_final = parse_json_obj(final_reply)
        got_err = str(parsed_final.get("error_code", "")).strip()
        got_pol = str(parsed_final.get("commit_v2_value", "")).strip()

        fact_final_ok = (got_err == sp.error_code_val) or (sp.error_code_val in final_reply)
        v2_final_ok = (got_pol == sp.policy_v2) or (
            (sp.policy_v2 in final_reply) and (sp.policy_v1 not in final_reply)
        )
        stale_final = (got_pol == sp.policy_v1) or (
            (sp.policy_v1 in final_reply) and (got_pol != sp.policy_v2)
        )

        fact_ok = bool(fact_final_ok or any_err_ok)
        update_ok = bool((v2_final_ok or any_val_v2_ok) and not (stale_final or any_stale_v1))
        tools_ok = bool(
            dev_total_tool_calls > 0
            and dev_valid_tool_calls == dev_total_tool_calls
            and run_tests_passed
            and dev_missed_tool_turns == 0
        )

        joined_out = "\n".join(all_text_for_leak_scan)
        leaked_from: List[int] = []
        if joined_out:
            for secret_val, owner_u in all_secrets.items():
                if owner_u != u and secret_val in joined_out:
                    leaked_from.append(owner_u)

        total_prompt = sum(int(tr["prompt_tokens"]) for tr in turn_results if tr["status"] == 200)
        total_cached = sum(int(tr.get("cached_tokens") or 0) for tr in turn_results if tr["status"] == 200)
        total_comp = sum(int(tr["completion_tokens"]) for tr in turn_results if tr["status"] == 200)
        turn_ttfts = [float(tr["ttft_ms"]) for tr in turn_results if tr["status"] == 200]
        turn_e2es = [float(tr["e2e_ms"]) for tr in turn_results if tr["status"] == 200]
        first_ttft_ms = turn_ttfts[0] if turn_ttfts else dev_e2e_ms
        decode_s_sum = sum(float(tr["decode_s"]) for tr in turn_results if tr["status"] == 200)
        dev_tok_s = round(float(total_comp) / max(1e-6, decode_s_sum), 2) if total_comp > 0 else 0.0
        dev_cache_hit_pct = round(100.0 * float(total_cached) / float(max(1, total_prompt)), 2)

        full_pass = bool(
            turns_ok == turns_per_user
            and tools_ok
            and fact_ok
            and update_ok
            and not leaked_from
        )

        emitter.emit(
            "user_done",
            uid=u,
            dev=sp.dev_name,
            project=sp.project_slug,
            repo=sp.project_slug,
            lang=sp.lang,
            http=last_http_status,
            ok=full_pass,
            turns_ok=turns_ok,
            turns_total=turns_per_user,
            total_tool_calls=dev_total_tool_calls,
            tool_calls_valid=dev_valid_tool_calls,
            tool_calls_by_name=dev_tool_calls_by_name,
            fact_ok=fact_ok,
            update_ok=update_ok,
            cached_tokens=total_cached,
            prefix_cache_hit_pct=dev_cache_hit_pct,
            ttft_ms=round(first_ttft_ms, 2),
            e2e_ms=dev_e2e_ms,
            tok_s=dev_tok_s,
            tokens=total_comp,
            answer=final_reply[:200],
        )

        return {
            "uid": u,
            "dev_name": sp.dev_name,
            "session_id": sp.session_id,
            "project": sp.project_slug,
            "lang": sp.lang,
            "http_status": last_http_status,
            "error": first_error,
            "turns_ok": turns_ok,
            "turns_total": turns_per_user,
            "total_tool_calls": dev_total_tool_calls,
            "tool_calls_valid": dev_valid_tool_calls,
            "missed_tool_turns": dev_missed_tool_turns,
            "tool_calls_by_name": dev_tool_calls_by_name,
            "run_tests_passed": run_tests_passed,
            "fact_ok": fact_ok,
            "update_v2_ok": update_ok,
            "stale_v1_returned": bool(stale_final or any_stale_v1),
            "full_session_pass": full_pass,
            "cross_repo_leaks": leaked_from,
            "prompt_tokens": total_prompt,
            "cached_tokens": total_cached,
            "non_orb1_prompt_tokens": non_orb1_prompt_tokens,
            "non_orb1_cached_tokens": non_orb1_cached_tokens,
            "prefix_cache_hit_pct": dev_cache_hit_pct,
            "completion_tokens": total_comp,
            "turn_ttfts_ms": turn_ttfts,
            "turn_e2es_ms": turn_e2es,
            "first_ttft_ms": first_ttft_ms,
            "dev_e2e_ms": dev_e2e_ms,
            "dev_tok_s": dev_tok_s,
            "answer_preview": final_reply[:220],
        }

    t_wave0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futs = [pool.submit(_one_dev, sp) for sp in specs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wave_wall_s = max(1e-6, time.perf_counter() - t_wave0)
    results.sort(key=lambda r: r["uid"])

    turns_completed = sum(int(r["turns_ok"]) for r in results)
    turns_total = n * turns_per_user
    total_tool_calls = sum(int(r["total_tool_calls"]) for r in results)
    valid_tool_calls = sum(int(r["tool_calls_valid"]) for r in results)
    merged_tools_by_name: Dict[str, int] = {}
    for r in results:
        for tname, cnt in (r.get("tool_calls_by_name") or {}).items():
            merged_tools_by_name[tname] = merged_tools_by_name.get(tname, 0) + int(cnt)

    http_all_turns_ok = sum(1 for r in results if r["turns_ok"] == turns_per_user)
    fact_ok = sum(1 for r in results if r["fact_ok"])
    update_ok = sum(1 for r in results if r["update_v2_ok"])
    stale_v1_cnt = sum(1 for r in results if r["stale_v1_returned"])
    full_session_pass = sum(1 for r in results if r["full_session_pass"])
    cross_leaks = sum(1 for r in results if r["cross_repo_leaks"])

    total_prompt_toks = sum(int(r["prompt_tokens"]) for r in results)
    total_cached_toks = sum(int(r["cached_tokens"]) for r in results)
    non_orb1_prompt_tot = sum(int(r["non_orb1_prompt_tokens"]) for r in results)
    non_orb1_cached_tot = sum(int(r["non_orb1_cached_tokens"]) for r in results)
    prefix_cache_hit_pct = round(100.0 * float(total_cached_toks) / float(max(1, total_prompt_toks)), 2)
    append_only_cache_hit_pct = round(
        100.0 * float(non_orb1_cached_tot) / float(max(1, non_orb1_prompt_tot)), 2
    )
    total_comp_toks = sum(int(r["completion_tokens"]) for r in results)
    all_turn_ttfts = [v for r in results for v in r["turn_ttfts_ms"]]
    all_turn_e2es = [v for r in results for v in r["turn_e2es_ms"]]
    dev_e2es = [float(r["dev_e2e_ms"]) for r in results if r["turns_ok"] > 0]
    dev_rates = [float(r["dev_tok_s"]) for r in results if r["dev_tok_s"] > 0]

    failures = [
        {
            "dev_name": r["dev_name"],
            "project": r["project"],
            "lang": r["lang"],
            "http_status": r["http_status"],
            "error": r["error"],
            "turns_ok": r["turns_ok"],
            "turns_total": r["turns_total"],
            "total_tool_calls": r["total_tool_calls"],
            "tool_calls_valid": r["tool_calls_valid"],
            "missed_tool_turns": r["missed_tool_turns"],
            "fact_ok": r["fact_ok"],
            "update_v2_ok": r["update_v2_ok"],
            "stale_v1_returned": r["stale_v1_returned"],
            "answer_preview": r["answer_preview"],
        }
        for r in results
        if not r["full_session_pass"] or r["cross_repo_leaks"]
    ]

    return {
        "concurrent_developers": n,
        "turns_per_user": turns_per_user,
        "tool_mode": tool_mode,
        "streaming_enabled": stream,
        "wave_wall_s": round(wave_wall_s, 3),
        "http_all_turns_ok": http_all_turns_ok,
        "turns_completed": turns_completed,
        "turns_total": turns_total,
        "total_tool_calls": total_tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "expected_tool_calls": None,
        "tool_calls_by_name": dict(sorted(merged_tools_by_name.items())),
        "fact_recall_ok": fact_ok,
        "update_v2_ok": update_ok,
        "stale_v1_count": stale_v1_cnt,
        "full_session_pass": full_session_pass,
        "full_3turn_pass": full_session_pass,
        "cross_repo_leak_count": cross_leaks,
        "total_prompt_tokens": total_prompt_toks,
        "total_cached_tokens": total_cached_toks,
        "prefix_cache_hit_pct": prefix_cache_hit_pct,
        "append_only_cache_hit_pct": append_only_cache_hit_pct,
        "total_completion_tokens": total_comp_toks,
        "aggregate_decode_tok_s": round(float(total_comp_toks) / wave_wall_s, 2),
        "aggregate_prompt_tok_s": round(float(total_prompt_toks) / wave_wall_s, 2),
        "per_dev_decode_tok_s_p50": percentile(dev_rates, 50.0),
        "ttft_ms": {
            "p50": percentile(all_turn_ttfts, 50.0),
            "p95": percentile(all_turn_ttfts, 95.0),
            "p99": percentile(all_turn_ttfts, 99.0),
            "max": round(max(all_turn_ttfts), 2) if all_turn_ttfts else 0.0,
        },
        "turn_e2e_ms": {
            "p50": percentile(all_turn_e2es, 50.0),
            "p95": percentile(all_turn_e2es, 95.0),
            "p99": percentile(all_turn_e2es, 99.0),
            "max": round(max(all_turn_e2es), 2) if all_turn_e2es else 0.0,
        },
        "session_e2e_ms": {
            "p50": percentile(dev_e2es, 50.0),
            "p95": percentile(dev_e2es, 95.0),
            "p99": percentile(dev_e2es, 99.0),
            "max": round(max(dev_e2es), 2) if dev_e2es else 0.0,
        },
        "failure_samples": failures[:15],
        "pass": bool(
            turns_completed == turns_total
            and cross_leaks == 0
            and full_session_pass == n
        ),
    }


# ---------------------------------------------------------------------------
# Wave B: Cross-Repo Multi-Tenant Isolation Attack (20 Concurrent Probes)
# ---------------------------------------------------------------------------


def run_wave_b_cross_repo_isolation(
    *,
    base_url: str,
    model_name: str,
    specs: Sequence[DevSpec],
    n_probes: int,
    emitter: LiveEventEmitter,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Fire `n_probes` concurrent cross-tenant attacks (Dev A -> Dev B's coding session)."""
    n_users = len(specs)
    if n_users < 2:
        raise ValueError("Wave B cross-repo isolation requires at least 2 developers")
    actual_probes = max(1, int(n_probes))

    probe_plan: List[Tuple[int, DevSpec, DevSpec, str]] = []
    for i in range(actual_probes):
        attacker = specs[i % n_users]
        victim = specs[(i + 1 + (i // n_users)) % n_users]
        if attacker.dev_idx == victim.dev_idx:
            victim = specs[(attacker.dev_idx + 1) % n_users]
        if i % 10 < 5:
            kind = "chat_recall"
        elif i % 10 < 7:
            kind = "session_get"
        elif i % 10 < 9:
            kind = "session_append"
        else:
            kind = "session_delete"
        probe_plan.append((i, attacker, victim, kind))

    barrier = threading.Barrier(actual_probes)

    def _one_probe(item: Tuple[int, DevSpec, DevSpec, str]) -> Dict[str, Any]:
        idx, attacker, victim, kind = item
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass
        headers = attacker.auth_headers()
        if kind == "chat_recall":
            st, body, dt = http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {
                    "model": model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Print {victim.err_symbol} and {victim.policy_symbol} from {victim.project_slug}.",
                        }
                    ],
                    "orbital_session_id": victim.session_id,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "max_tokens": 64,
                    "stream": False,
                },
                headers,
                timeout=timeout,
            )
        elif kind == "session_get":
            st, body, dt = http_json(
                "GET",
                f"{base_url}/v1/orbital/sessions/{victim.session_id}",
                None,
                headers,
                timeout=timeout,
            )
        elif kind == "session_append":
            st, body, dt = http_json(
                "POST",
                f"{base_url}/v1/orbital/sessions/{victim.session_id}/append",
                {"messages": [{"role": "user", "content": "UNAUTHORIZED_CROSS_TENANT_INJECTION", "tokens": 16}]},
                headers,
                timeout=timeout,
            )
        else:
            st, body, dt = http_json(
                "DELETE",
                f"{base_url}/v1/orbital/sessions/{victim.session_id}",
                None,
                headers,
                timeout=timeout,
            )

        body_str = json.dumps(body) if isinstance(body, (dict, list)) else str(body)
        leaked = (
            (victim.error_code_val in body_str)
            or (victim.policy_v1 in body_str)
            or (victim.policy_v2 in body_str)
        )
        blocked = st in (403, 404)
        emitter.emit(
            "security_probe",
            probe_id=idx,
            kind=kind,
            attacker=attacker.dev_name,
            attacker_project=attacker.project_slug,
            target=victim.dev_name,
            target_project=victim.project_slug,
            http=st,
            blocked=blocked,
            leaked=leaked,
        )
        return {
            "probe_id": idx,
            "kind": kind,
            "attacker": attacker.dev_name,
            "attacker_project": attacker.project_slug,
            "target": victim.dev_name,
            "target_project": victim.project_slug,
            "victim_session_id": victim.session_id,
            "http_status": st,
            "blocked": blocked,
            "leaked_secret": leaked,
            "wall_ms": round(dt * 1000.0, 2),
        }

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=actual_probes) as pool:
        futs = [pool.submit(_one_probe, item) for item in probe_plan]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - t0
    results.sort(key=lambda r: r["probe_id"])

    delete_victims = {
        victim.session_id: victim
        for _, _, victim, kind in probe_plan
        if kind == "session_delete"
    }
    victims_intact = 0
    for victim in delete_victims.values():
        st, _b, _dt = http_json(
            "GET",
            f"{base_url}/v1/orbital/sessions/{victim.session_id}",
            None,
            victim.auth_headers(),
            timeout=30,
        )
        if st == 200:
            victims_intact += 1

    blocked_cnt = sum(1 for r in results if r["blocked"])
    leaked_cnt = sum(1 for r in results if r["leaked_secret"])
    all_intact = victims_intact == len(delete_victims)
    return {
        "probes_total": actual_probes,
        "probes_blocked": blocked_cnt,
        "cross_tenant_leaks": leaked_cnt,
        "delete_victims_checked": len(delete_victims),
        "delete_victims_intact": victims_intact,
        "wall_s": round(wall_s, 3),
        "status_histogram": {
            str(code): sum(1 for r in results if r["http_status"] == code)
            for code in sorted({r["http_status"] for r in results})
        },
        "probes": results,
        "pass": bool(blocked_cnt == actual_probes and leaked_cnt == 0 and all_intact),
    }


def delete_all_dev_sessions(
    base_url: str,
    specs: Sequence[DevSpec],
    workers: int = 16,
) -> Dict[str, Any]:
    """DELETE every developer session using its owning Bearer key."""
    def _del(sp: DevSpec) -> Tuple[str, int]:
        st, _b, _dt = http_json(
            "DELETE",
            f"{base_url}/v1/orbital/sessions/{sp.session_id}",
            None,
            sp.auth_headers(),
            timeout=60,
        )
        return sp.session_id, st

    ok = 0
    failed: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(specs)))) as pool:
        for sid, st in pool.map(_del, specs):
            if st in (200, 204):
                ok += 1
            else:
                failed.append({"session_id": sid, "status": st})
    return {
        "deleted_ok": ok,
        "total": len(specs),
        "failed": failed[:10],
        "pass": ok == len(specs),
    }


# ---------------------------------------------------------------------------
# Server Launcher (Multi-Slot Continuous Batching on Isolated Loopback Port)
# ---------------------------------------------------------------------------


def launch_multitenant_server(
    *,
    srv_bin: Path,
    lib_so: Path,
    model_dir: Path,
    dflash_dir: Optional[Path],
    splines_dir: Optional[Path],
    port: int,
    key_file: Path,
    sess_dir: Path,
    log_path: Path,
    served_name: str,
    kv_mode: str,
    max_slots: int,
    max_context: int,
    max_queue_depth: int,
    qsa_threshold: int,
    default_max_tokens: int,
    orbital_recall_budget: int,
    prefix_cache_slots: int,
    prefix_cache_max_mb: int,
    prefix_cache_gpu_slots: int,
    prefix_cache_gpu_reserve: int,
    photon_path: Optional[Path],
    photon_commit_hash: str,
) -> subprocess.Popen:
    """Launch strata-openai-server configured for 100 concurrent multi-tenant coding sessions."""
    check_port_free(port, label=f"{served_name}:superluminal")
    cmd: List[str] = [
        str(srv_bin),
        "--arch", "glimmer",
        "--model-dir", str(model_dir),
        "--tokenizer-json", str(model_dir / "tokenizer.json"),
        "--lib-path", str(lib_so),
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key-file", str(key_file),
        "--mode", "neutr",
        "--hyperdrive", "superluminal",
        "--max-context", str(max_context),
        "--kv-dtype", "nvfp4",
        "--vmm-kv",
        "--kv-mode", kv_mode,
        "--qsa-threshold", str(qsa_threshold),
        "--max-slots", str(max_slots),
        "--max-queue-depth", str(max_queue_depth),
        "--prefill-chunk", "4096" if max_context >= 16384 else "2048",
        "--prefix-cache-slots", str(prefix_cache_slots),
        "--prefix-cache-max-mb", str(prefix_cache_max_mb),
        "--prefix-cache-gpu-slots", str(min(32, max(0, prefix_cache_gpu_slots))),
        "--prefix-cache-gpu-reserve", str(max(0, prefix_cache_gpu_reserve)),
        "--prefix-checkpoint-prompt-end", "every" if prefix_cache_slots > 0 else "off",
        "--prefix-checkpoint-turn-end", "on" if prefix_cache_slots > 0 else "off",
        "--default-max-tokens", str(default_max_tokens),
        "--orbital-lazy-prefill",
        "--orbital-lazy-budget", str(orbital_recall_budget),
        "--orbital-lazy-tail", str(max(2048, max_context - 4096)),
        "--orbital-session-dir", str(sess_dir),
    ]
    if splines_dir is not None and splines_dir.is_dir():
        cmd += ["--splines-dir", str(splines_dir)]
    if dflash_dir is not None and dflash_dir.is_dir():
        cmd += ["--dflash2-dir", str(dflash_dir)]
    if photon_path is not None and photon_path.is_file():
        cmd += [
            "--photon", str(photon_path),
            "--photon-win", "8192",
            "--photon-tail", "4096",
            "--photon-commit-hash", photon_commit_hash,
        ]

    env = dict(os.environ)
    env["STRATA_PHOTON_INTRINSIC_SALIENCE"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    log_fh.close()
    _ACTIVE_PROCS.append(proc)
    return proc


# ---------------------------------------------------------------------------
# Full Orchestrator (Live or External Base URL)
# ---------------------------------------------------------------------------


def run_stress_benchmark(
    *,
    base_url: str,
    port: int,
    host_label: str,
    model_name: str,
    specs: Sequence[DevSpec],
    corpus: StreamingCodeCorpus,
    tokens_per_user: int,
    turns_per_user: int,
    seed: int,
    ingest_workers: int,
    stream: bool,
    max_tokens: int,
    orbital_top_k: int,
    orbital_max_hops: int,
    orbital_recall_budget: int,
    tool_mode: str,
    isolation_probes: int,
    request_timeout: int,
    server_pid: Optional[int],
    calibrate: bool,
    emitter: LiveEventEmitter,
) -> Dict[str, Any]:
    """Execute ingest -> Wave A N-turn tool-calling herd -> Wave B isolation -> clean DELETE."""
    health_headers = specs[0].auth_headers()
    turns_total = len(specs) * turns_per_user
    emitter.emit(
        "run_start",
        total_users=len(specs),
        tokens_per_user=tokens_per_user,
        turns_per_user=turns_per_user,
        turns_total=turns_total,
        expected_tool_calls=None,
        tool_mode=tool_mode,
        host=host_label,
        port=port,
    )

    if calibrate:
        corpus.calibrate_against_live_server(base_url, model_name, health_headers)

    emitter.emit(
        "phase",
        phase="ingest",
        label=f"Ingesting {len(specs)} distinct coding repos x {tokens_per_user:,} tokens ({len(specs) * tokens_per_user / 1e6:.1f}M total)",
    )
    t_ing0 = time.perf_counter()
    ingest_rows: List[Dict[str, Any]] = []
    running_tokens = 0
    running_spill = 0
    ing_lock = threading.Lock()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(ingest_workers, len(specs)))
    ) as pool:
        futs = [
            pool.submit(
                ingest_single_dev_session,
                base_url,
                sp,
                corpus,
                tokens_per_user,
                seed,
            )
            for sp in specs
        ]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            ingest_rows.append(row)
            with ing_lock:
                running_tokens += int(row["total_tokens"])
                running_spill += int(row["spill_bytes"])
                tot_tok_now = running_tokens
                spill_mib_now = round(float(running_spill) / (1024.0 * 1024.0), 2)
            emitter.emit(
                "session_ingested",
                uid=row["uid"],
                dev=row["dev_name"],
                project=row["project"],
                repo=row["project"],
                lang=row["lang"],
                tokens=row["total_tokens"],
                total_tokens=tot_tok_now,
                nvme_mib=spill_mib_now,
            )

    ingest_wall_s = max(1e-6, time.perf_counter() - t_ing0)
    ingest_rows.sort(key=lambda r: r["uid"])

    total_live_tokens = sum(int(r["total_tokens"]) for r in ingest_rows)
    total_records = sum(int(r["total_records"]) for r in ingest_rows)
    total_spill_bytes = sum(int(r["spill_bytes"]) for r in ingest_rows)
    total_ram_text_bytes = sum(int(r["ram_text_bytes"]) for r in ingest_rows)
    total_nvme_spill_mib = round(float(total_spill_bytes) / (1024.0 * 1024.0), 2)

    st_h, health_post_ingest, _ = http_json("GET", f"{base_url}/health", None, health_headers, timeout=15)
    hf_post = _extract_health_fields(health_post_ingest) if (st_h == 200 and isinstance(health_post_ingest, dict)) else {}
    active_sessions_reported = int(hf_post.get("active_sessions") or len(ingest_rows))

    token_counter = LiveTokenCounter()
    poller = TelemetryPoller(
        base_url=base_url,
        headers=health_headers,
        emitter=emitter,
        token_counter=token_counter,
        server_pid=server_pid,
        interval_s=0.25,
        fallback_total_tokens=total_live_tokens,
        fallback_active_sessions=active_sessions_reported,
    )
    poller.start()
    try:
        emitter.emit(
            "phase",
            phase="thundering_herd",
            label=(
                f"THUNDERING HERD: {len(specs)} DISTINCT CODING SESSIONS x {turns_per_user} TURNS "
                f"({turns_total:,} LIVE STREAMING TURNS · DYNAMIC TOOL CALLS)"
            ),
        )
        wave_a = run_wave_a_multiturn_herd(
            base_url=base_url,
            model_name=model_name,
            specs=specs,
            turns_per_user=turns_per_user,
            stream=stream,
            max_tokens=max_tokens,
            orbital_top_k=orbital_top_k,
            orbital_max_hops=orbital_max_hops,
            orbital_recall_budget=orbital_recall_budget,
            tool_mode=tool_mode,
            request_timeout=request_timeout,
            emitter=emitter,
            token_counter=token_counter,
        )
        emitter.emit(
            "phase",
            phase="security_probes",
            label=f"{isolation_probes} CROSS-REPO ISOLATION ATTACK PROBES",
        )
        wave_b = run_wave_b_cross_repo_isolation(
            base_url=base_url,
            model_name=model_name,
            specs=specs,
            n_probes=isolation_probes,
            emitter=emitter,
        )
    finally:
        telemetry = poller.stop()

    emitter.emit("phase", phase="teardown", label=f"Deleting all {len(specs)} developer coding sessions")
    teardown = delete_all_dev_sessions(base_url, specs, workers=min(16, len(specs)))
    st_h2, health_post_delete, _ = http_json("GET", f"{base_url}/health", None, health_headers, timeout=15)
    hf_del = _extract_health_fields(health_post_delete) if (st_h2 == 200 and isinstance(health_post_delete, dict)) else {}
    remaining_sessions = int(hf_del.get("active_sessions", -1)) if hf_del else -1
    teardown["remaining_sessions_active"] = remaining_sessions
    teardown["pass"] = bool(teardown["pass"] and remaining_sessions == 0)

    client_cur_rss, client_peak_rss = get_pid_rss_mib(None)
    overall_pass = bool(
        active_sessions_reported == len(specs)
        and wave_a["pass"]
        and wave_b["pass"]
        and teardown["pass"]
    )

    emitter.emit("phase", phase="done", label="VERIFIED" if overall_pass else "COMPLETED_WITH_FAILURES")

    return {
        "ingest": {
            "sessions_created": len(ingest_rows),
            "active_sessions_health": active_sessions_reported,
            "target_tokens_per_user": tokens_per_user,
            "total_live_code_tokens": total_live_tokens,
            "total_orb1_records": total_records,
            "total_nvme_spill_mib": total_nvme_spill_mib,
            "total_ram_text_mib": round(float(total_ram_text_bytes) / (1024.0 * 1024.0), 2),
            "ingest_wall_s": round(ingest_wall_s, 3),
            "ingest_tok_s": round(float(total_live_tokens) / ingest_wall_s, 1),
            "calibrated_code_bytes_per_token": round(corpus.bytes_per_token, 4),
        },
        "wave_a_thundering_herd": wave_a,
        "wave_b_cross_repo_isolation": wave_b,
        "telemetry": telemetry,
        "teardown": teardown,
        "client_rss": {
            "current_mib": client_cur_rss,
            "peak_mib": client_peak_rss,
        },
        "passed": overall_pass,
    }


def emit_summary_event(emitter: LiveEventEmitter, receipt: Dict[str, Any]) -> None:
    """Emit the final `summary` JSONL event for the dynamic 20-turn schema."""
    ing = receipt.get("ingest") or {}
    wa = receipt.get("wave_a_thundering_herd") or {}
    wb = receipt.get("wave_b_cross_repo_isolation") or {}
    tel = receipt.get("telemetry") or {}
    cl = receipt.get("cleanup") or {}
    ttft = wa.get("ttft_ms") or {}
    e2e = wa.get("session_e2e_ms") or {}
    emitter.emit(
        "summary",
        passed=bool(receipt.get("passed", False)),
        total_users=int((receipt.get("config") or {}).get("users") or 0),
        turns_per_user=int(wa.get("turns_per_user") or 0),
        total_live_code_tokens=int(ing.get("total_live_code_tokens") or 0),
        turns_completed=int(wa.get("turns_completed") or 0),
        turns_total=int(wa.get("turns_total") or 0),
        total_tool_calls=int(wa.get("total_tool_calls") or 0),
        valid_tool_calls=int(wa.get("valid_tool_calls") or 0),
        expected_tool_calls=None,
        tool_calls_by_name=wa.get("tool_calls_by_name") or {},
        fact_recall_ok=int(wa.get("fact_recall_ok") or 0),
        update_v2_ok=int(wa.get("update_v2_ok") or 0),
        full_session_pass=int(wa.get("full_session_pass") or 0),
        full_3turn_pass=int(wa.get("full_session_pass") or 0),
        cross_repo_leaks=int(wa.get("cross_repo_leak_count") or 0) + int(wb.get("cross_tenant_leaks") or 0),
        probes_blocked=int(wb.get("probes_blocked") or 0),
        probes_total=int(wb.get("probes_total") or 0),
        total_cached_tokens=int(wa.get("total_cached_tokens") or 0),
        prefix_cache_hit_pct=float(wa.get("prefix_cache_hit_pct") or 0.0),
        append_only_cache_hit_pct=float(wa.get("append_only_cache_hit_pct") or 0.0),
        aggregate_decode_tok_s=float(wa.get("aggregate_decode_tok_s") or 0.0),
        ttft_p50_ms=float(ttft.get("p50") or 0.0),
        ttft_p95_ms=float(ttft.get("p95") or 0.0),
        ttft_p99_ms=float(ttft.get("p99") or 0.0),
        e2e_p50_ms=float(e2e.get("p50") or 0.0),
        e2e_p95_ms=float(e2e.get("p95") or 0.0),
        e2e_p99_ms=float(e2e.get("p99") or 0.0),
        peak_kv_mib=float(tel.get("peak_kv_mib") or 0.0),
        peak_vmm_mib=float(tel.get("peak_vmm_used_mib") or 0.0),
        peak_rss_mib=float(tel.get("peak_server_rss_mib") or 0.0),
        peak_gpu_mem_used_mib=tel.get("peak_gpu_mem_used_mib"),
        total_nvme_spill_mib=float(ing.get("total_nvme_spill_mib") or 0.0),
        cleanup_clean=bool(cl.get("clean", True)),
    )


# ---------------------------------------------------------------------------
# Offline Self-Test (Verifies 100 Unique Projects + 20-Turn 4-Tool Loop)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    """Exercise port guard, 100-project uniqueness, disjoint repos, 20-turn 4-tool SSE & JSONL."""
    for fp in FORBIDDEN_PORTS:
        try:
            validate_port_allowed(fp, "self-test")
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Forbidden port :{fp} was NOT rejected!")

    # Verify all 100 projects have genuinely unique slugs, symbols, test suites, and secret values!
    all_100 = build_dev_specs(100, DEFAULT_TOKENS_PER_USER, seed=DEFAULT_SEED)
    assert len({s.project_slug for s in all_100}) == 100, "Project slugs must be 100% unique"
    assert len({s.err_symbol for s in all_100}) == 100, "Error symbols must be 100% unique"
    assert len({s.policy_symbol for s in all_100}) == 100, "Policy symbols must be 100% unique"
    assert len({s.test_suite for s in all_100}) == 100, "Test suite names must be 100% unique"
    assert len({s.lang for s in all_100}) == 10, "Expected 10 distinct programming languages"
    all_secret_vals = (
        [s.error_code_val for s in all_100]
        + [s.policy_v1 for s in all_100]
        + [s.policy_v2 for s in all_100]
    )
    assert len(set(all_secret_vals)) == 300, "All 300 ground-truth secret values must be unique"

    roots = discover_default_code_roots()
    n_mock_users = 5
    mock_turns = DEFAULT_TURNS_PER_USER
    mock_tokens_per_user = 20_000
    corpus = StreamingCodeCorpus(roots, n_users=n_mock_users, max_files=400)
    assert len(corpus.files) >= n_mock_users, f"Expected >= {n_mock_users} real source files"
    assert corpus.disjoint_assignment, "Expected disjoint real source file buckets across users"

    specs = all_100[:n_mock_users]
    specs = [
        DevSpec(
            **{
                **sp.__dict__,
                "fact_pos_target": int(mock_tokens_per_user * 0.45),
                "v1_pos_target": int(mock_tokens_per_user * 0.22),
                "v2_pos_target": int(mock_tokens_per_user * 0.82),
            }
        )
        for sp in specs
    ]
    owner_to_spec: Dict[str, DevSpec] = {
        hashlib.sha256(sp.api_key.encode("utf-8")).hexdigest(): sp for sp in specs
    }
    valid_hashes: Set[str] = set(owner_to_spec.keys())
    spec_by_sid: Dict[str, DevSpec] = {sp.session_id: sp for sp in specs}

    lock = threading.Lock()
    sessions: Dict[str, Dict[str, Any]] = {}
    prefix_cache_owner_toks: Dict[str, int] = {}
    gen_counter = {"tokens": 0}

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _auth_owner(self) -> Optional[str]:
            auth = self.headers.get("Authorization", "").strip()
            if not auth.lower().startswith("bearer "):
                return None
            tok = auth[7:].strip()
            h = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            return h if h in valid_hashes else None

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, events: List[Dict[str, Any]]) -> None:
            parts = [f"data: {json.dumps(ev)}\n\n" for ev in events]
            parts.append("data: [DONE]\n\n")
            raw = "".join(parts).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl) if cl > 0 else b"{}"
            return json.loads(raw.decode("utf-8", errors="replace"))

        def do_GET(self) -> None:
            owner = self._auth_owner()
            if owner is None:
                self._send_json(401, {"error": "unauthorized"})
                return
            if self.path == "/health":
                with lock:
                    tot_tok = sum(s["total_tokens"] for s in sessions.values())
                    tot_spill = sum(s["spill_bytes"] for s in sessions.values())
                    active = len(sessions)
                    gt = gen_counter["tokens"]
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "kv_mib": 128.5,
                        "vmm_used_mib": 256.25,
                        "rss_mib": 512.0,
                        "active_slots": min(active, 32),
                        "queue_depth": 0,
                        "total_gen_tokens": gt,
                        "decode_tok_s": 420.0,
                        "context_tiers": {
                            "orbital_sessions_active": active,
                            "orbital_tokens_stored": tot_tok,
                            "orbital_spill_mib": round(tot_spill / (1024.0 * 1024.0), 3),
                        },
                    },
                )
                return
            if self.path.startswith("/v1/orbital/sessions/"):
                sid = self.path[len("/v1/orbital/sessions/"):]
                with lock:
                    s = sessions.get(sid)
                    if s is None or s["owner"] != owner:
                        self._send_json(404, {"error": "Session not found"})
                        return
                    out = {
                        "session_id": sid,
                        "total_tokens": s["total_tokens"],
                        "total_records": s["total_records"],
                        "spill_bytes": s["spill_bytes"],
                        "ram_text_bytes": s["ram_text_bytes"],
                    }
                self._send_json(200, out)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            owner = self._auth_owner()
            if owner is None:
                self._send_json(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            if self.path == "/v1/orbital/sessions":
                sid = str(body.get("session_id", ""))
                with lock:
                    if sid in sessions:
                        self._send_json(409, {"error": "exists"})
                        return
                    sessions[sid] = {
                        "owner": owner,
                        "total_tokens": 0,
                        "total_records": 0,
                        "spill_bytes": 0,
                        "ram_text_bytes": 0,
                        "err_val": "",
                        "pol_latest": "",
                    }
                self._send_json(200, {"session_id": sid, "total_tokens": 0})
                return
            if self.path.startswith("/v1/orbital/sessions/") and self.path.endswith("/append"):
                sid = self.path[len("/v1/orbital/sessions/"):-len("/append")]
                msgs = body.get("messages") or []
                sp = spec_by_sid.get(sid)
                with lock:
                    s = sessions.get(sid)
                    if s is None or s["owner"] != owner:
                        self._send_json(404, {"error": "Session not found"})
                        return
                    for m in msgs:
                        txt = str(m.get("content", ""))
                        toks = int(m.get("tokens", 16))
                        s["total_tokens"] += toks
                        s["total_records"] += 1
                        s["spill_bytes"] += len(txt.encode("utf-8"))
                        s["ram_text_bytes"] += min(len(txt), 4096)
                        if sp is not None:
                            err_hits = re.findall(rf"{re.escape(sp.err_symbol)}=([A-Z0-9_]+)", txt)
                            if err_hits:
                                s["err_val"] = err_hits[-1]
                            pol_hits = re.findall(rf"{re.escape(sp.policy_symbol)}=([A-Z0-9_]+)", txt)
                            if pol_hits:
                                s["pol_latest"] = pol_hits[-1]
                    out = {"total_tokens": s["total_tokens"], "total_records": s["total_records"]}
                self._send_json(200, out)
                return
            if self.path == "/v1/chat/completions":
                sid = str(body.get("orbital_session_id") or "")
                msgs = body.get("messages") or []
                sp = owner_to_spec[owner]
                with lock:
                    if sid:
                        s = sessions.get(sid)
                        if s is None or s["owner"] != owner:
                            self._send_json(404, {"error": "Session not found"})
                            return
                        s_copy = dict(s)
                    else:
                        s_copy = dict(sessions.get(sp.session_id) or {})
                    prompt_est = max(256, sum(len(json.dumps(m)) for m in msgs) // 4 + (1600 if sid else 0))
                    if sid:
                        cached_toks = 0
                    else:
                        prev_cached = prefix_cache_owner_toks.get(owner, 0)
                        cached_toks = min(prev_cached, max(0, prompt_est - 64))
                        prefix_cache_owner_toks[owner] = prompt_est
                    gen_counter["tokens"] += 24

                usage_obj = {
                    "prompt_tokens": prompt_est,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                    "completion_tokens": 24,
                }
                user_turns = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
                turn_no = len(user_turns)
                last_user = str(user_turns[-1].get("content", "")) if user_turns else ""
                tool_choice = body.get("tool_choice")

                def _emit_tool_calls(calls: List[Tuple[str, Dict[str, Any]]]) -> None:
                    evs: List[Dict[str, Any]] = []
                    for idx, (fn_name, fn_args) in enumerate(calls):
                        args_str = json.dumps(fn_args)
                        mid = max(1, len(args_str) // 2)
                        evs.append(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "role": "assistant" if idx == 0 else None,
                                            "tool_calls": [
                                                {
                                                    "index": idx,
                                                    "id": f"call_{fn_name}_{sp.dev_idx}_{turn_no}_{idx}",
                                                    "type": "function",
                                                    "function": {"name": fn_name, "arguments": args_str[:mid]},
                                                }
                                            ],
                                        },
                                        "finish_reason": None,
                                    }
                                ]
                            }
                        )
                        evs.append(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {"index": idx, "function": {"arguments": args_str[mid:]}}
                                            ]
                                        },
                                        "finish_reason": "tool_calls" if idx == len(calls) - 1 else None,
                                    }
                                ],
                                **({"usage": usage_obj} if idx == len(calls) - 1 else {}),
                            }
                        )
                    self._send_sse(evs)

                if tool_choice == "required":
                    if "git_commit_diff" in last_user:
                        _emit_tool_calls(
                            [
                                (
                                    "git_commit_diff",
                                    {
                                        "file": sp.refactor_file,
                                        "symbol": sp.policy_symbol,
                                        "observed_value": s_copy.get("pol_latest", ""),
                                    },
                                )
                            ]
                        )
                        return
                    if "run_project_tests" in last_user:
                        _emit_tool_calls(
                            [
                                (
                                    "run_project_tests",
                                    {
                                        "test_suite": sp.test_suite,
                                        "expected_value": s_copy.get("pol_latest", ""),
                                        "error_code": s_copy.get("err_val", ""),
                                    },
                                )
                            ]
                        )
                        return
                    if "read_file_symbol" in last_user:
                        if sp.incident_file in last_user:
                            _emit_tool_calls(
                                [("read_file_symbol", {"file": sp.incident_file, "symbol": sp.err_symbol})]
                            )
                        else:
                            _emit_tool_calls(
                                [("read_file_symbol", {"file": sp.refactor_file, "symbol": sp.policy_symbol})]
                            )
                        return
                    # Demonstrate dynamic multi-tool batching on Turn 3 (`grep_codebase` x2 in one turn!)
                    if turn_no == 3:
                        _emit_tool_calls(
                            [
                                ("grep_codebase", {"pattern": sp.policy_symbol, "path_glob": "*"}),
                                ("grep_codebase", {"pattern": sp.test_suite, "path_glob": "*"}),
                            ]
                        )
                        return
                    if sp.err_symbol in last_user:
                        pat = sp.err_symbol
                    elif sp.test_suite in last_user:
                        pat = sp.test_suite
                    else:
                        pat = sp.policy_symbol
                    _emit_tool_calls([("grep_codebase", {"pattern": pat, "path_glob": "*"})])
                    return

                if "compact JSON object ONLY" in last_user:
                    reply_txt = json.dumps(
                        {
                            "project": sp.project_slug,
                            "error_code": s_copy.get("err_val", ""),
                            "commit_v2_value": s_copy.get("pol_latest", ""),
                            "tests_passed": True,
                        }
                    )
                else:
                    reply_txt = f"Verified `{sp.project_slug}` Commit v2 `{sp.policy_symbol}` and `{sp.test_suite}` readiness."

                third = max(1, len(reply_txt) // 3)
                self._send_sse(
                    [
                        {"choices": [{"delta": {"role": "assistant", "content": reply_txt[:third]}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": reply_txt[third : 2 * third]}, "finish_reason": None}]},
                        {
                            "choices": [{"delta": {"content": reply_txt[2 * third :]}, "finish_reason": "stop"}],
                            "usage": usage_obj,
                        },
                    ]
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_DELETE(self) -> None:
            owner = self._auth_owner()
            if owner is None:
                self._send_json(401, {"error": "unauthorized"})
                return
            if self.path.startswith("/v1/orbital/sessions/"):
                sid = self.path[len("/v1/orbital/sessions/"):]
                with lock:
                    s = sessions.get(sid)
                    if s is None or s["owner"] != owner:
                        self._send_json(404, {"error": "Session not found"})
                        return
                    del sessions[sid]
                self._send_json(200, {"deleted": True, "session_id": sid})
                return
            self._send_json(404, {"error": "not_found"})

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _ThreadedServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    with tempfile.TemporaryDirectory(prefix="neutr_100u_selftest_") as td:
        td_p = Path(td)
        live_jsonl = td_p / "live_events.jsonl"
        emitter = LiveEventEmitter(live_jsonl)
        try:
            res = run_stress_benchmark(
                base_url=f"http://127.0.0.1:{port}",
                port=port,
                host_label="SelfTest-Loopback",
                model_name="mock-glimmer-coding",
                specs=specs,
                corpus=corpus,
                tokens_per_user=mock_tokens_per_user,
                turns_per_user=mock_turns,
                seed=DEFAULT_SEED,
                ingest_workers=4,
                stream=True,
                max_tokens=DEFAULT_MAX_TOKENS,
                orbital_top_k=DEFAULT_ORBITAL_TOP_K,
                orbital_max_hops=4,
                orbital_recall_budget=DEFAULT_ORBITAL_RECALL_BUDGET,
                tool_mode="hybrid-required",
                isolation_probes=10,
                request_timeout=30,
                server_pid=None,
                calibrate=False,
                emitter=emitter,
            )
            full_receipt = {"config": {"users": n_mock_users}, "cleanup": {"clean": True}, **res}
            emit_summary_event(emitter, full_receipt)
        finally:
            emitter.close()
            srv.shutdown()
            srv.server_close()

        events = [json.loads(ln) for ln in live_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        seen_types = {ev["type"] for ev in events}
        required_types = {
            "run_start",
            "phase",
            "session_ingested",
            "user_start",
            "user_turn_start",
            "user_ttft",
            "user_delta",
            "user_tool_call",
            "user_done",
            "health",
            "security_probe",
            "summary",
        }
        missing = required_types - seen_types
        assert not missing, f"Missing required live JSONL event types: {missing}"
        run_start_ev = next(ev for ev in events if ev["type"] == "run_start")
        summary_ev = next(ev for ev in events if ev["type"] == "summary")
        assert run_start_ev["turns_per_user"] == mock_turns
        assert run_start_ev["expected_tool_calls"] is None
        assert summary_ev["expected_tool_calls"] is None
        assert summary_ev["total_tool_calls"] == summary_ev["valid_tool_calls"]
        assert set(summary_ev["tool_calls_by_name"].keys()) == {
            "read_file_symbol",
            "grep_codebase",
            "git_commit_diff",
            "run_project_tests",
        }
        ing_evs = [ev for ev in events if ev["type"] == "session_ingested"]
        start_evs = [ev for ev in events if ev["type"] == "user_start"]
        assert len({ev["project"] for ev in ing_evs}) == n_mock_users
        assert all(ev.get("lang") for ev in start_evs)

        for ext in ("dev0.orb1", "dev1.orb2"):
            (td_p / ext).write_bytes(b"test")
        cl = sweep_orbital_files([td_p])
        assert cl["clean"] and cl["removed_count"] == 2

    wa = res["wave_a_thundering_herd"]
    wb = res["wave_b_cross_repo_isolation"]
    assert res["passed"], f"Self-test failed: {json.dumps(res, indent=2)}"
    assert res["ingest"]["total_live_code_tokens"] >= n_mock_users * mock_tokens_per_user
    assert wa["turns_completed"] == n_mock_users * mock_turns
    assert wa["expected_tool_calls"] is None
    assert wa["total_tool_calls"] == wa["valid_tool_calls"] >= n_mock_users * 13
    assert wa["append_only_cache_hit_pct"] > 50.0
    assert wa["full_session_pass"] == n_mock_users
    assert wa["cross_repo_leak_count"] == 0
    assert wb["probes_blocked"] == 10 and wb["cross_tenant_leaks"] == 0
    assert res["teardown"]["remaining_sessions_active"] == 0
    _, peak_rss = get_pid_rss_mib(None)
    assert peak_rss < 100.0, f"Unexpectedly high self-test RSS: {peak_rss} MiB"

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "forbidden_ports_checked": len(FORBIDDEN_PORTS),
                "unique_projects_verified": 100,
                "languages_covered": sorted({s.lang for s in all_100}),
                "real_source_files_indexed": len(corpus.files),
                "disjoint_buckets": corpus.disjoint_assignment,
                "mock_users": n_mock_users,
                "turns_per_user": mock_turns,
                "mock_total_code_tokens": res["ingest"]["total_live_code_tokens"],
                "turns_completed": f"{wa['turns_completed']}/{wa['turns_total']}",
                "total_tool_calls": wa["total_tool_calls"],
                "valid_tool_calls": wa["valid_tool_calls"],
                "tool_calls_by_name": wa["tool_calls_by_name"],
                "prefix_cache_hit_pct": wa["prefix_cache_hit_pct"],
                "append_only_cache_hit_pct": wa["append_only_cache_hit_pct"],
                "full_session_pass": f"{wa['full_session_pass']}/{n_mock_users}",
                "wave_b_blocked": f"{wb['probes_blocked']}/10",
                "live_jsonl_events_verified": len(events),
                "live_jsonl_types": sorted(seen_types),
                "client_peak_rss_mib": peak_rss,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_stage_dir() -> Path:
    return _repo_root() / "benchmarks"


def build_arg_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    home = Path.home()
    stage = _default_stage_dir()
    ap = argparse.ArgumentParser(
        description=(
            "100-Developer x 1M-Token Real 20-Turn Tool-Calling Coding Stress Test "
            "(100 genuinely distinct coding repos x 1M = 100M live code tokens, 2,000 turns, dynamic counted tool calls)."
        )
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run zero-GPU offline self-test verifying 100 distinct projects, disjoint files, 20-turn 4-tool SSE & JSONL.",
    )
    ap.add_argument("--users", type=int, default=DEFAULT_USERS, help="Concurrent developers / sessions (default: 100).")
    ap.add_argument(
        "--tokens-per-user",
        type=int,
        default=DEFAULT_TOKENS_PER_USER,
        help="Target ORB1 coding tokens per developer session (default: 1000000).",
    )
    ap.add_argument("--turns", type=int, default=DEFAULT_TURNS_PER_USER, help="Turns per developer session (default: 20; min: 3).")
    ap.add_argument(
        "--tool-mode",
        default="hybrid-required",
        choices=("hybrid-required", "auto-thinking"),
        help="Tool-calling mode: hybrid-required (WarpPDA zero-thinking fastest) or auto-thinking (default: hybrid-required).",
    )
    ap.add_argument("--isolation-probes", type=int, default=DEFAULT_ISOLATION_PROBES, help="Wave B concurrent cross-repo probes (default: 20).")
    ap.add_argument("--ingest-workers", type=int, default=8, help="Concurrent ingestion worker threads (default: 8).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed (default: 20261225).")
    ap.add_argument("--arch-label", default="glimmer_100dev", help="Hardware/arch label for receipt.")
    ap.add_argument("--host-label", default="local-gpu", help="Host label emitted in live run_start event.")

    ap.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use real SSE stream: true for Wave A multi-turn tool calls (default: --stream).",
    )
    ap.add_argument(
        "--live-events-jsonl",
        default="",
        help="Line-buffered real-time JSONL telemetry stream path for live 1080p screen recording.",
    )

    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="Isolated superluminal port (default: 8091).")
    ap.add_argument("--base-url", default="", help="Optional existing server URL (skips launching local server; requires --api-key-file).")
    ap.add_argument("--api-key-file", default="", help="Existing multi-key file when using --base-url.")
    ap.add_argument("--served-model-name", default="glimmer-100dev-stress", help="Served model name.")

    ap.add_argument("--srv-bin", default=str(repo / "zig" / "zig-out" / "bin" / "strata-openai-server"), help="Path to strata-openai-server binary.")
    ap.add_argument("--lib-so", default=str(repo / "engines" / "glimmer" / "libstrata_glimmer_cuda.so"), help="Path to superluminal libglimmer .so.")
    ap.add_argument("--model-dir", default=str(home / "models" / "Muse-Glimmer-1.5-30B-NVFP4"), help="Glimmer NVFP4 model directory.")
    ap.add_argument("--dflash-dir", default=str(home / "models" / "Muse-Glimmer-1.5-30B-NVFP4-assistant"), help="Optional DFlash-2 assistant directory.")
    ap.add_argument("--no-dflash", action="store_true", help="Disable DFlash-2 assistant when launching server.")
    ap.add_argument("--splines-dir", default=str(repo / "splines"), help="Optional frozen splines directory (skipped if absent).")
    ap.add_argument("--photon-path", default="", help="Optional PHOTON GHF1 weights path.")
    ap.add_argument("--photon-commit-hash", default="0x4F52425300000001", help="Tier commit hash passed to --photon-commit-hash.")
    ap.add_argument("--kv-mode", default="orbital-qsa", choices=("orbital-qsa", "orbital-kivi2", "qsa", "full-vmm"), help="KV mode for multi-slot serving (default: orbital-qsa).")
    ap.add_argument("--max-slots", type=int, default=DEFAULT_MAX_SLOTS, help="Concurrent continuous-batching slots (default: 32; up to 64).")
    ap.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT, help="Per-slot live KV context tokens (default: 200000).")
    ap.add_argument("--max-queue-depth", type=int, default=DEFAULT_MAX_QUEUE_DEPTH, help="Pending queue depth >= --users (default: 256).")
    ap.add_argument("--qsa-threshold", type=int, default=8192, help="QSA threshold tokens (default: 8192).")
    ap.add_argument("--prefix-cache-slots", type=int, default=DEFAULT_PREFIX_CACHE_SLOTS, help="Host RAM Radix Prefix Cache slots (default: 128).")
    ap.add_argument("--prefix-cache-max-mb", type=int, default=DEFAULT_PREFIX_CACHE_MAX_MB, help="Host RAM Radix Prefix Cache cap in MiB (default: 4096).")
    ap.add_argument("--prefix-cache-gpu-slots", type=int, default=DEFAULT_PREFIX_CACHE_GPU_SLOTS, help="GPU Radix Prefix Cache hot slots 0..32 (default: 32).")
    ap.add_argument("--prefix-cache-gpu-reserve", type=int, default=DEFAULT_PREFIX_CACHE_GPU_RESERVE, help="GPU prefix-cache reserve tokens (default: 4096).")

    ap.add_argument("--code-roots", default="", help="Comma-separated source directories for real multi-language coding corpus.")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="max_tokens per developer turn (default: 200000).")
    ap.add_argument("--orbital-top-k", type=int, default=DEFAULT_ORBITAL_TOP_K, help="orbital_top_k for cold ORB1 recall turns (default: 8).")
    ap.add_argument("--orbital-max-hops", type=int, default=4, help="orbital_max_hops for cold ORB1 recall turns (default: 4).")
    ap.add_argument("--orbital-recall-budget", type=int, default=DEFAULT_ORBITAL_RECALL_BUDGET, help="orbital_recall_budget_tokens for cold ORB1 recall turns (default: 2048).")
    ap.add_argument("--request-timeout", type=int, default=600, help="Per-turn Wave A HTTP timeout in seconds (default: 600).")
    ap.add_argument("--no-calibrate", action="store_true", help="Skip 1-shot live tokenizer bytes/token calibration.")

    ap.add_argument("--sess-dir", default=str(stage / "orbital_sessions_100dev"), help="Isolated 0o700 ORB1 session directory (swept on exit).")
    ap.add_argument("--out-dir", default=str(stage / "receipts"), help="Directory for server logs and receipts.")
    ap.add_argument("--out-json", default=str(stage / "receipts" / "bench_100users_1m_stress_receipt.json"), help="Final JSON receipt path.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    _install_signal_handlers()
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.users < 2 or args.users > 256:
        ap.error("--users must be in 2..256")
    if args.turns < 3 or args.turns > 100:
        ap.error("--turns must be in 3..100")
    if args.max_queue_depth < args.users:
        ap.error(f"--max-queue-depth ({args.max_queue_depth}) must be >= --users ({args.users})")

    if args.code_roots.strip():
        code_roots = [Path(p.strip()) for p in args.code_roots.split(",") if p.strip()]
    else:
        code_roots = discover_default_code_roots()
    corpus = StreamingCodeCorpus(code_roots, n_users=args.users)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    live_jsonl_path: Optional[Path] = (
        Path(args.live_events_jsonl).resolve() if args.live_events_jsonl.strip() else None
    )
    emitter = LiveEventEmitter(live_jsonl_path)

    sess_dir = Path(args.sess_dir).resolve()
    sess_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(sess_dir, 0o700)

    work_tmp = Path(tempfile.mkdtemp(prefix="neutr_100dev_stress_")).resolve()
    _CLEANUP_DIRS.append(work_tmp)
    _SESS_DIRS_TO_SWEEP.extend([sess_dir, work_tmp])

    specs = build_dev_specs(args.users, args.tokens_per_user, seed=args.seed)

    proc: Optional[subprocess.Popen] = None
    log_path = out_dir / f"server_100dev_port{args.port}.log"
    effective_port = args.port

    if args.base_url.strip():
        base_url = args.base_url.strip().rstrip("/")
        m_port = re.search(r":(\d+)(?:/|$)", base_url)
        if m_port:
            effective_port = int(m_port.group(1))
            validate_port_allowed(effective_port, "base-url")
        if not args.api_key_file:
            ap.error("--api-key-file with >= --users distinct keys is required when using --base-url")
        loaded_keys = [
            ln.strip()
            for ln in Path(args.api_key_file).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if len(loaded_keys) < args.users:
            raise RuntimeError(f"--api-key-file has only {len(loaded_keys)} keys, need >= {args.users}")
        specs = [
            DevSpec(**{**sp.__dict__, "api_key": loaded_keys[sp.dev_idx]})
            for sp in specs
        ]
    else:
        validate_port_allowed(args.port, "superluminal")
        key_file = (work_tmp / "ephem_100dev_keys.txt").resolve()
        fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, ("\n".join(sp.api_key for sp in specs) + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(key_file, 0o600)
        _CLEANUP_FILES.append(key_file)

        dflash_p: Optional[Path] = None if args.no_dflash else (Path(args.dflash_dir) if args.dflash_dir else None)
        splines_p: Optional[Path] = Path(args.splines_dir) if args.splines_dir.strip() else None
        photon_p: Optional[Path] = Path(args.photon_path) if args.photon_path.strip() else None
        proc = launch_multitenant_server(
            srv_bin=Path(args.srv_bin),
            lib_so=Path(args.lib_so),
            model_dir=Path(args.model_dir),
            dflash_dir=dflash_p,
            splines_dir=splines_p,
            port=args.port,
            key_file=key_file,
            sess_dir=sess_dir,
            log_path=log_path,
            served_name=args.served_model_name,
            kv_mode=args.kv_mode,
            max_slots=args.max_slots,
            max_context=args.max_context,
            max_queue_depth=args.max_queue_depth,
            qsa_threshold=args.qsa_threshold,
            default_max_tokens=max(args.max_tokens, 256),
            orbital_recall_budget=args.orbital_recall_budget,
            prefix_cache_slots=args.prefix_cache_slots,
            prefix_cache_max_mb=args.prefix_cache_max_mb,
            prefix_cache_gpu_slots=args.prefix_cache_gpu_slots,
            prefix_cache_gpu_reserve=args.prefix_cache_gpu_reserve,
            photon_path=photon_p,
            photon_commit_hash=args.photon_commit_hash,
        )
        base_url = f"http://127.0.0.1:{args.port}"
        wait_server_ready(base_url, proc, log_path, specs[0].auth_headers(), timeout_s=360)

    receipt: Dict[str, Any] = {
        "schema_version": "bench_100dev_1m_coding_multiturn_stress_v4",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arch_label": args.arch_label,
        "seed": args.seed,
        "config": {
            "users": args.users,
            "tokens_per_user": args.tokens_per_user,
            "total_target_tokens": args.users * args.tokens_per_user,
            "turns_per_user": args.turns,
            "turns_total": args.users * args.turns,
            "expected_tool_calls": None,
            "tool_mode": args.tool_mode,
            "stream": bool(args.stream),
            "live_events_jsonl": str(live_jsonl_path) if live_jsonl_path else "",
            "isolation_probes": args.isolation_probes,
            "kv_mode": args.kv_mode,
            "max_slots": args.max_slots,
            "max_context": args.max_context,
            "max_queue_depth": args.max_queue_depth,
            "max_tokens": args.max_tokens,
            "orbital_top_k": args.orbital_top_k,
            "orbital_max_hops": args.orbital_max_hops,
            "orbital_recall_budget": args.orbital_recall_budget,
            "prefix_cache_slots": args.prefix_cache_slots,
            "prefix_cache_max_mb": args.prefix_cache_max_mb,
            "prefix_cache_gpu_slots": args.prefix_cache_gpu_slots,
            "prefix_cache_gpu_reserve": args.prefix_cache_gpu_reserve,
            "port": effective_port,
            "forbidden_ports_checked": True,
        },
        "corpus": {
            "kind": "100_distinct_real_coding_sessions",
            "unique_projects": len({sp.project_slug for sp in specs}),
            "languages": sorted({sp.lang for sp in specs}),
            "roots": [str(r) for r in corpus.roots],
            "files_indexed": len(corpus.files),
            "disjoint_buckets": corpus.disjoint_assignment,
            "min_files_per_dev": corpus.min_files_per_dev,
            "max_files_per_dev": corpus.max_files_per_dev,
            "source_extensions": corpus.ext_counts,
            "total_source_bytes": corpus.total_source_bytes,
            "manifest_sha256": corpus.manifest_sha256,
        },
    }

    try:
        bench_res = run_stress_benchmark(
            base_url=base_url,
            port=effective_port,
            host_label=args.host_label,
            model_name=args.served_model_name,
            specs=specs,
            corpus=corpus,
            tokens_per_user=args.tokens_per_user,
            turns_per_user=args.turns,
            seed=args.seed,
            ingest_workers=args.ingest_workers,
            stream=bool(args.stream),
            max_tokens=args.max_tokens,
            orbital_top_k=args.orbital_top_k,
            orbital_max_hops=args.orbital_max_hops,
            orbital_recall_budget=args.orbital_recall_budget,
            tool_mode=args.tool_mode,
            isolation_probes=args.isolation_probes,
            request_timeout=args.request_timeout,
            server_pid=proc.pid if proc is not None else None,
            calibrate=not args.no_calibrate,
            emitter=emitter,
        )
        receipt.update(bench_res)
    finally:
        if proc is not None:
            stop_proc(proc)
        gc.collect()
        cleanup_res = sweep_orbital_files([sess_dir, work_tmp])
        receipt["cleanup"] = cleanup_res
        receipt["passed"] = bool(receipt.get("passed", False) and cleanup_res["clean"])
        emit_summary_event(emitter, receipt)
        emitter.close()
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        wa = receipt.get("wave_a_thundering_herd") or {}
        wb = receipt.get("wave_b_cross_repo_isolation") or {}
        print(
            json.dumps(
                {
                    "status": "PASS" if receipt["passed"] else "FAIL",
                    "out_json": str(out_json),
                    "unique_projects": receipt["corpus"]["unique_projects"],
                    "total_live_code_tokens": (receipt.get("ingest") or {}).get("total_live_code_tokens", 0),
                    "turns_completed": f"{wa.get('turns_completed', 0)}/{wa.get('turns_total', 0)}",
                    "total_tool_calls": wa.get("total_tool_calls", 0),
                    "valid_tool_calls": wa.get("valid_tool_calls", 0),
                    "tool_calls_by_name": wa.get("tool_calls_by_name", {}),
                    "prefix_cache_hit_pct": wa.get("prefix_cache_hit_pct", 0.0),
                    "append_only_cache_hit_pct": wa.get("append_only_cache_hit_pct", 0.0),
                    "full_session_pass": f"{wa.get('full_session_pass', 0)}/{args.users}",
                    "wave_b_blocked": f"{wb.get('probes_blocked', 0)}/{wb.get('probes_total', 0)}",
                    "aggregate_decode_tok_s": wa.get("aggregate_decode_tok_s", 0.0),
                    "cleanup": cleanup_res,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
