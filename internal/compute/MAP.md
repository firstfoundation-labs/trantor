# internal/compute — Compute HAL, Kernels & Layout Contracts Map

Hardware Abstraction Layer (`Backend`), tensor `Dtype` dispatch, FlashAttention-3, decode/prefill rooflines, CUDA kernel hot-reload, and quantized `layoutcontract` + differential micro-oracle.

## Concerns & Entry Points

| Concern | Entry Points | Key Symbols |
|---|---|---|
| `decode` | `internal/compute/decode_occupancy.go` | `NVArch`, `DecodeLaunch`, `DecodeOccupancy`, `DecodeHBMTraffic`, `DecodeGapReport` |
| `prefill` | `internal/compute/prefill.go`, `internal/compute/watchdog_prefill_scheduler.go` | `PrefillCostModel`, `PrefillRoofline`, `PrefillGEMM`, `CapturePrefillGraph` |
| `attention` | `internal/compute/flash_attn.go`, `internal/compute/cuda/attention.cuh` | `FlashAttentionConfig`, `AttentionTopology`, `TopologyMHA`, `TopologyGQA`, `TopologyMLA` |
| `kv-cache` | `internal/compute/compute.go` | `PagedKVBackend`, `KVStore`, `KVConfig` |
| `quantization` | `internal/compute/compute.go`, `internal/compute/layoutcontract/layoutcontract.go` | `Dtype`, `Q4_K`, `Q6_K`, `Q8_0`, `FP8`, `NVFP4` |
| `sampling` | `internal/compute/sampling_candidates.go`, `internal/compute/cuda_sampling_candidates.go` | `SamplingCandidatePacket`, `SamplingCandidateBackend`, `SamplingCandidateMaxK` |
| `cuda-hotreload` | `internal/compute/cuda_hotreload_types.go`, `internal/compute/cuda_hotreload_shape.go`, `internal/compute/hotreload_registry.go`, `internal/compute/hotreload_witness.go`, `internal/compute/cuda_hotreload_stub.go` | `CUDAHotReloadRequest`, `CUDAHotReloadShape`, `HotReloadSlotSpec`, `ValidateHotReloadHWWitness` |
| `layout-contract` | `internal/compute/layoutcontract/layoutcontract.go`, `internal/compute/layoutcontract/micro_oracle.go`, `internal/compute/layoutcontract/rosetta.go` | `StorageOrder`, `ScaleLayout`, `PackingPath`, `MicroOracleConfig`, `RosettaSchemaV1` |
| `scheduler` | `internal/compute/watchdog_prefill_scheduler.go` | `VulkanDecodePriorityQueue`, `ChunkingProfile`, `PrefillSchedule` |

## Key Invariants

- `Backend` isolates device storage from host slices: `Host(t)` returns `false` on device backends and `Read(t)` is the explicit host fence.
- `SamplingCandidatePacket` transmits raw top-`k+1` F32 logits (`SamplingCandidateMaxK = 64`) with deterministic lower-ID tie-breaking and zero RNG in the producer.
- Non-CUDA builds compile clean hot-reload stubs (`internal/compute/cuda_hotreload_stub.go`); `ValidateHotReloadHWWitness` enforces inactive baseline, parity, live launches, graph recapture, and rollback.
- `layoutcontract` pins storage order (`RowMajor`, `TileSwizzled`, `ColumnInterleaved`) and `DefaultMicroOracleShape` (`[2,4,8]`, 2s budget) against scalar references.

## Fast Test (<10s)

```sh
go test -count=1 -short ./internal/compute/layoutcontract/...
go test -count=1 -short ./internal/compute -run "TestFlashAttentionOnlineSoftmax|TestResolveCUDAHotReloadShape|TestHotReloadSlotCatalogCompleteness|TestValidateHotReloadHWWitness|TestPrefillCostModelStructure|TestNVArchTable|TestDeviceTopKTruncationMatchesHostOracle|TestVulkanDecodePriorityBetweenPrefillChunks"
```
