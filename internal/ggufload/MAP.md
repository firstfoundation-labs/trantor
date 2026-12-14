# internal/ggufload — GGUF Loader, Preflight & Transform Map

GGUF checkpoint loader (`WeightSource`), header-only `preflight` & `ServeEnvelope` fit solver, Q4_K/Q8_0/NVFP4/MXFP4 resident packing, tensor name/transform canonicalization, and speculative verify loop.

## Concerns & Entry Points

| Concern | Entry Points | Key Symbols |
|---|---|---|
| `prefill` | `internal/ggufload/prefill_chunk_planner.go` | `PrefillChunkPlanner`, `PrefillChunkBounds`, `ContextScaledPrefillChunk` |
| `attention` | `internal/ggufload/cascade_gqa.go` | `CascadeDecoderConfig`, `ComputeCascadeMemoryBudget`, `CascadeAttendLayer` |
| `quantization` | `internal/ggufload/quant_q4k_loader.go`, `internal/ggufload/gguf_quantize.go` | `LoadModelQ4K`, `QuantizeQ4KWeighted`, `ExpertShardForRank` |
| `gguf-load` | `internal/ggufload/gguf_weightsource.go`, `internal/ggufload/loader.go`, `internal/ggufload/preflight.go`, `internal/ggufload/serve_envelope.go` | `LoadModel`, `LoadModelQuant`, `ConfigureHostMemoryLimit`, `ModelPreflightSchema`, `ResolveServeEnvelope` |
| `speculative` | `internal/ggufload/draft_verifier.go`, `internal/ggufload/inkling2loop.go` | `SpeculativeDrafter`, `SpeculativeTarget`, `RunSpeculativeVerifyLoop` |
| `layout-contract` | `internal/ggufload/gguf_tensor_canonical.go`, `internal/ggufload/gguf_transform_contract.go` | `CanonicalTensorName`, `TensorTransformContract`, `TensorTransformContractsForArch`, `TransformIDForGGUFTensor` |
| `kv-cache` | `internal/ggufload/kv_dtype.go` | `KVDTypeDescriptor`, `KVDTypeNVFP4` |
| `scheduler` | `internal/ggufload/prefill_chunk_planner.go` | `PrefillSegment`, `ValidatePrefillChunkTokens` |

## Key Invariants

- `preflight.go` classifies `READY`, `REFUSE_TOO_BIG`, `REFUSE_BAD_ARCH`, and `REFUSE_BAD_HEADER` off parsed headers alone without reading tensor payloads.
- `ConfigureHostMemoryLimit` preserves caller-set `GOMEMLIMIT` or `debug.SetMemoryLimit` and defaults to `0.85` of host physical RAM.
- Non-identity GGUF-to-model tensor layouts declare explicit invertible `TensorTransformContract` metadata before weight streaming.
- `RunSpeculativeVerifyLoop` enforces context cancellation and explicit drafter/target acceptance accounting.

## Fast Test (<10s)

```sh
go test -count=1 -short ./internal/ggufload -run "TestPreflightReadyFitOKOnKnownBigDevice|TestPreflightDeterministic|TestLoadModelQ4KRoutesByIdentityNorm|TestNonIdentityMappingsDeclareTransformContracts|TestTransformIDExposedWithoutReadingPayloads|TestRunSpeculativeVerifyLoopMultiModelParity"
```
