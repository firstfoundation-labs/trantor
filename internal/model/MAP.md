# internal/model — In-Kernel Forward Pass & Speculation Map

In-kernel Transformer and hybrid forward pass (`Model`, `Session`, `BatchSession`), KV cache layouts (`KVCache`, MLA), quantized matmul kernels (Q4_K/Q8_0/AWQ/FP8), and speculative drafting/verification.

## Concerns & Entry Points

| Concern | Entry Points | Key Symbols |
|---|---|---|
| `decode` | `internal/model/batch_step.go`, `internal/model/batch.go`, `internal/model/decode_roofline.go` | `BatchSession`, `StepBatch`, `StepBatchActive`, `DecodeRoofline` |
| `prefill` | `internal/model/batch_prefill.go`, `internal/model/batch_prefill_packed.go` | `BatchSession.PrefillEach`, `BatchSession.PrefillPacked`, `Session.PackedPrefillEligible` |
| `attention` | `internal/model/batch_attn.go`, `internal/model/attn_observer.go`, `internal/model/kvlayout.go` | `AttnObserver`, `MLAConfig` |
| `kv-cache` | `internal/model/kvcache.go`, `internal/model/kv.go`, `internal/model/kvlayout.go` | `KVCache`, `NewKVCache`, `NewKVCacheWithPrecision`, `Session` |
| `quantization` | `internal/model/awq.go`, `internal/model/fp8_quantize.go`, `internal/model/quant_q4k_decode.go` | `LoadAWQ`, `fp8E4M3Lookup`, `q4kDecodeXSum` |
| `sampling` | `internal/model/hal_sampling_candidates.go`, `internal/model/verify_width_sampling.go` | `Session.StepSamplingCandidates`, `VerifyWidthSampleSchedule`, `InterpolateVerifyWidthCurve` |
| `gguf-load` | `internal/model/arch.go`, `internal/model/config.go` | `Config`, `BlockTopology`, `CacheClassManifest`, `NewCacheClassManifest` |
| `speculative` | `internal/model/speculative.go`, `internal/model/dflash2_block_drafter.go` | `ProposalGenerator`, `MTPProposalGenerator`, `DFlash2BlockDrafter`, `ErrSpeculativeTripwireDivergence` |
| `layout-contract` | `internal/model/kvlayout.go` | `MLAConfig` |

## Key Invariants

- `KVCache.mutGen` increments on every non-append row mutation so persistent decode graphs detect stale cache geometry.
- `StepBatch` refuses unsupported GLM5-Next/split configs explicitly before dispatch; `StepSamplingCandidates` retains compact distributions until consumed.
- Speculative verification fails closed on divergence or non-finite logits (`ErrSpeculativeTripwireDivergence`, `ErrSpeculativeNonFiniteLogits`).

## Fast Test (<10s)

```sh
go test -count=1 -short ./internal/model -run "TestQ8DecodeStreamBytes|TestDecodeStepAllocationStaysBounded|TestPackedPrefill|TestMLANaiveMatchesReference|TestStandardLayoutNoOp|TestCPUCacheClonePayloadIncludesNestedState|TestKVCacheMutationGenerationBumpsOnNonAppend|TestAWQMatRows|TestFP8TiledQuantLoadMatchesExpanded|TestStepSamplingCandidatesOwnsOutputUntilConsumed|TestSpeculativeDecodingSubstrate|TestArchLlamaNoOp"
```
