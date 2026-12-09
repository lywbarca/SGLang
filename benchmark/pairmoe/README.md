# PairMoE / AnyBCQ Integration in SGLang (Jetson AGX Thor)

This branch integrates the PairMoE / AnyBCQ 2/3/4-bit mixed-precision MoE runtime
into upstream SGLang (`main @ d9c0e50875`) for Qwen3-30B-A3B on NVIDIA Jetson AGX Thor (`sm_110`, `aarch64`).

## Modified & Added Files

- Upstream hooks (5 files):
  - `python/sglang/srt/configs/model_config.py`
  - `python/sglang/srt/layers/quantization/__init__.py`
  - `python/sglang/srt/model_loader/checkpoint_quantization.py`
  - `python/sglang/srt/model_loader/weight_utils.py`
  - `python/sglang/srt/models/qwen3_moe.py`
- New AnyBCQ / PairMoE modules (3 files):
  - `python/sglang/srt/layers/quantization/anybcq.py`
  - `python/sglang/srt/layers/quantization/anybcq_mpmoe_cache.py`
  - `python/sglang/srt/layers/quantization/anybcq_decode_graph.py`
- Benchmark:
  - `benchmark/pairmoe/bench_sglang_mpmoe.py`

## External Runtime Dependency (Not Committed as Binaries)

Compiled native extensions (`_resident_cuda`, `_uma`, `_cache`, `libsingle_fixed.so`, `liburing.so.2.5`)
and the `mpmoe` runtime wrapper live outside this repo. Point `SGLANG_ANYBCQ_EXT_DIR` to the extension
directory (default on Thor: `/home/nolan/moe/sglang-anybcq-ext`).

## Modes & Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SGLANG_ANYBCQ_CACHE_MODE` | `resident` | One of `resident`, `demand`, `mpmoe_off`, `mpmoe_on` |
| `SGLANG_ANYBCQ_EXT_DIR` | `/home/nolan/moe/sglang-anybcq-ext` | Path to native AnyBCQ / `mpmoe` extensions |
| `SGLANG_ANYBCQ_PACKED_WEIGHTS` | `/home/nolan/moe/weights/mixed.bin` | Local NVMe packed AnyBCQ bit-plane file |
| `SGLANG_ANYBCQ_PREDICTOR_PATH` | `/mnt/user-ssd/tomorin/xc/models/qwen3-predictor-fp16.pt` | 48-layer FP16 precision/prefetch/decider checkpoint |
| `SGLANG_ANYBCQ_CACHE_BYTES` | `3221225472` (3 GiB) | UMA expert cache budget |
| `SGLANG_ANYBCQ_ENABLE_STATS` | `0` | Set `1` to collect per-step cache/decider histograms |
| `SGLANG_ANYBCQ_PROFILE_OUT` | unset | Optional JSON output path for zero-overhead stage profiling |

## Running the 10x ShareGPT 512->15 Benchmark on Thor

```bash
# Shared Thor venv lives at /home/nolan/moe/.venv-sglang.
# Prefix PYTHONPATH=$PWD/python so each developer's clone is isolated cleanly.
PYTHONPATH=$PWD/python \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/nolan/moe/.venv-sglang/bin/python benchmark/pairmoe/bench_sglang_mpmoe.py \
    --mode mpmoe_on --tag eval --disable-overlap
```

## Verified Results on Idle Thor (10x ShareGPT 512->15, FP16, 3 GiB UMA)

| Mode | Accuracy vs `moe-optimal` | TTFT (mean / med) | TPOT (mean / med) | E2E (mean / med) |
|---|---|---|---|---|
| `mpmoe_on` | **150/150 (100.00%, 10/10 exact)** | 3072.6 / 3055.5 ms | 98.89 / 97.78 ms (10.11 tok/s) | 4457.1 / 4383.1 ms |
| `mpmoe_off` | **150/150 (100.00%, 10/10 exact)** | 3004.7 / 3017.8 ms | 101.69 / 102.32 ms (9.83 tok/s) | 4428.4 / 4377.8 ms |
| `demand` | **147/150 (98.00%, 9/10 exact)** | 2742.6 / 2761.9 ms | 145.83 / 140.79 ms (6.86 tok/s) | 4784.2 / 4747.2 ms |
