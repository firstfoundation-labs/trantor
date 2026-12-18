# Trantor Speedrun Records

Verified, signed receipts from real hot-reload runs (`0 B` weight re-upload, `0` dropped requests, fresh-nonce parity verified).

## Track 1: `q8-decode-cpu` (Universal Zero-GPU, Target: `>= 2.00x` in `< 60s`)

| Record | Time to 2.0x | Peak Speedup | Baseline -> Best | Reloads | Drops / Re-upload | Medals | Technique | Receipt |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Record #2: 4-Row Tiled + Fused SwiGLU + Persistent Worker Pool | **2.17s** | **7.04x** | 95.9 -> 675.7 tok/s | 1 | 0 / 0 B | OVERDRIVE_4X, SUB_15S, SUB_30S, SUB_60S, ZERO_DROP, ZERO_REUPLOAD | 4-row L1 blocking, fused gate/up, persistent row-striped worker pool | [`record-002-tiled-parallel`](records/record-002-tiled-parallel.json) |
| Record #1: Block-32 Hoist + 4x Unroll (with bad-parity rollback) | **3.67s** | **2.37x** | 133.4 -> 316.1 tok/s | 2 | 0 / 0 B | ROLLBACK_PROVEN, SUB_15S, SUB_30S, SUB_60S, ZERO_DROP, ZERO_REUPLOAD | Block-32 scale hoisting, 4x unroll, BCE, zero-alloc scratch | [`record-001-block-unroll`](records/record-001-block-unroll.json) |

## Track 2: `cuda-ptx` (Live GPU NVRTC Hot-Reload)

| Record | Hardware | Tournament Wall | Reloads (Applied / Rejected / Rolled Back) | Drops / Re-upload | Medals | Technique | Receipt |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| Record #3: Mixed 3-Candidate `q8_0_gemv` Tournament (`bad_parity` + `r1` + `r2`) | RTX PRO 6000 Blackwell (`sm_120f`, CUDA 13.0) | **0.24s** | 3 (1 / 1 / 1) | 0 / 0 B | ROLLBACK_PROVEN, ZERO_DROP, ZERO_REUPLOAD | Concurrent NVRTC `sm_120f` tournament (`bad_parity.cu` rejected at `51.83` max abs diff, `r1_int4_dp4a.cu` rolled back, `r2_dual_acc_dp4a.cu` applied gen 1; paired `llama.cpp` ref `345.48 tok/s`) | [`record-003-rtx6000-cuda-ptx`](records/record-003-rtx6000-cuda-ptx.json) |

Published hardware anchor (`[HW-WITNESSED]`, RTX 5080 `sm_120`, `docs/benchmarks/published/rtx5080-enginekit-live-cuda-climb-20261206/RESULTS.md`):
- Cold NVRTC `sm_120` compile: **5.522 ms** · Tournament rate: **59.82 cand/s** · Weight re-upload: **0 B** · Parity-gated auto-rollback verified.

### Open Bounty
- **Challenge:** Beat **Record #2** on `q8-decode-cpu` (lower `T2X` and/or higher `PeakX` in `<= 300` lines, stdlib-only Go) and submit a PR with your verified receipt from `trantor-engine speedrun verify-record --rerun`.
- **GPU Bounty:** Hit `>= 2.00x` over paired `llama.cpp` HTTP decode on `cuda-ptx` in `< 60s` using `trantor-engine speedrun run --track cuda-ptx --url <serve> --llama-url <llama> --op q8_0_gemv`.
