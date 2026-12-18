# Trantor Speedrun — CUDA PTX Climb Playbook (`cuda-ptx`)

This track swaps live CUDA PTX kernels into a running `trantor serve` process using in-process NVRTC compilation and `0 B` weight re-upload.

## Exact ABI (`internal/compute/cuda/hotreload_ptx.cuh`)

```c
extern "C" __global__ void k_q8_0_gemv(
    const signed char *W, const float *Wscale,
    const signed char *qX, const float *xScale,
    float *Y, int out, int in, int P, int block)
```

Launch shape: `block_dim=256` (8 warps/block), `grid_x=(out + warps - 1) / warps`, `grid_y=P`.

## Published Hardware Anchor (`[HW-WITNESSED]`)

From `docs/benchmarks/published/rtx5080-enginekit-live-cuda-climb-20261206/RESULTS.md` (`sm_120`, 16 GB):
- Cold NVRTC `sm_120` compile: **5.522 ms**
- Tournament throughput: **59.82 cand/s**
- Weight re-upload across swaps: **0 B**
- Bad-rung parity rejection & per-op rollback: **PASS**

## Run Against a Live GPU Server

```sh
trantor-engine speedrun run \
  --track cuda-ptx \
  --url http://127.0.0.1:8080 \
  --llama-url http://127.0.0.1:8081 \
  --op q8_0_gemv \
  --candidates examples/speedrun/cuda-ptx/climbs/bad_parity.cu,examples/speedrun/cuda-ptx/climbs/r1_int4_dp4a.cu,examples/speedrun/cuda-ptx/climbs/r2_dual_acc_dp4a.cu \
  --tournament --concurrency 4 \
  --out examples/speedrun/records/cuda-ptx-run.json
```

## Notes

- Keep `cuda-ptx` results strictly paired with a matched `llama.cpp` reference envelope (same model, quant, context length, and hardware).
- Never claim `[HW-WITNESSED]` ratios from mock/CPU runs.
