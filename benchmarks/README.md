# NeuTR Engine Benchmark Suite

One-command reproducible benchmark runner that emits structured JSON receipts
for health, raw `M=1` AR decode, DFlash-2 speculative decode, prefill
throughput, TTFT/TPOT p50, KV memory, `unsafe_excess`, and a passkey needle
sanity check.

## Quick Usage

Benchmark a server launched by the script:

```bash
./benchmarks/run_suite.sh \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash2-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --max-context 32768 \
  --kv-mode full-vmm \
  --out benchmarks/receipt.json
```

Include a separate `--no-dflash` launch to measure `m1_ar_tok_s` alongside
`df2_tok_s`:

```bash
./benchmarks/run_suite.sh \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --measure-ar \
  --out benchmarks/receipt.json
```

Attach to an already-running server (reads bearer token from env var name, never
prints secrets):

```bash
NEUTR_API_KEY=... ./benchmarks/run_suite.sh \
  --attach --port 8085 --api-key-env NEUTR_API_KEY \
  --out benchmarks/receipt.json
```

## Receipt Fields

| Field | Description |
| --- | --- |
| `m1_ar_tok_s` | Median `M=1` raw autoregressive decode throughput (`null` if attaching to a DFlash-2 server without `--no-dflash`) |
| `df2_tok_s` | Median DFlash-2 speculative decode throughput (`null` when DFlash-2 is disabled) |
| `prefill_tok_s` | Prompt prefill throughput derived from `prompt_tokens / ttft` |
| `ttft_p50_ms` | Median time to first non-empty streamed token (ms) |
| `tpot_p50_ms` | Median time per output token after TTFT (ms) |
| `kv_mib` | Post-run KV cache memory reported by `/health` (MiB) |
| `unsafe_excess` | Post-run `unsafe_excess_total` reported by `/health` (must be `0.0` on lossless tiers) |
| `needle_check` | Exact passkey recovery check (`expected`, `pass`, `response_snippet`) |
| `gpu` | Auto-detected GPU name, VRAM (MiB), compute capability, SM arch tag, and driver version |

## Notes

- Requires `bash` and `python3` (standard library only; no `jq` or pip packages).
- Automatically cleans up any server process it launches on exit.
- See `run_suite.sh --help` for all options (`--tp`, `--arch`, `--kv-mode`, `--runs`, `--gen-tokens`, `--prefill-tokens`).
