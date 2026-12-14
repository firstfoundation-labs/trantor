# internal/engine — Engine Control Plane Map

High-level inference control plane: iteration-level `ContinuousBatcher`, cooperative prefill cancellation, KV quantization pressure ladder, coordinate-invariant sampling PRNG, and extend-only recurrent prefix cache.

## Concerns & Entry Points

| Concern | Entry Points | Key Symbols |
|---|---|---|
| `decode` | `internal/engine/continuous_batcher_step.go` | `ContinuousBatcher.Step`, `StepPhase`, `DecodeResident` |
| `prefill` | `internal/engine/prefill_cancel.go`, `internal/engine/continuous_batcher_step.go` | `PrefillCancelController`, `PrefillCancelConfig`, `ErrPrefillCancelled` |
| `kv-cache` | `internal/engine/kv_quantization.go`, `internal/engine/recurrent_prefix.go` | `KVPrecision`, `ChooseKVQuantization`, `RecurrentPrefixCache` |
| `quantization` | `internal/engine/kv_quantization.go` | `DefaultKVPrecisionForContext`, `ApplyKVQuantization`, `DefaultNVFP4ContextThreshold` |
| `sampling` | `internal/engine/sampling_coordinates.go` | `SamplingCoord`, `SamplingStream`, `SamplingStreamDraft`, `SamplingStreamAccept` |
| `speculative` | `internal/engine/sampling_coordinates.go` | `SamplingStreamDraft`, `SamplingStreamAccept`, `SamplingStreamResidual` |
| `scheduler` | `internal/engine/continuous_batcher.go`, `internal/engine/continuous_batcher_types.go`, `internal/engine/continuous_batcher_admission.go` | `ContinuousBatcher`, `NewContinuousBatcher`, `ContinuousBatcherConfig` |

Core fallback/offline driver: `internal/engine/engine.go` (`Mock`, `Usage`).
Subpackages: `internal/engine/cachecap/cachecap.go`, `internal/engine/specutil/specutil.go`.

## Key Invariants

- `RecurrentPrefixCache` is extend-only (`ErrRecurrentPrefixBackwardRewind` and `ErrRecurrentPrefixDivergence` refuse shrinking or diverging held GDN linear-recurrence state).
- `SamplingCoord` draws depend strictly on `(Seed, Position, Stream, Token)` for topology-invariant parity across batch entry and accepted-draft count.
- KV quantization hysteresis keeps `PromotePressure < DemotePressure` and only quantizes backend-marked `Eligible` spans (`DefaultNVFP4ContextThreshold = 8192`).
- `ContinuousBatcher` bounds decode starvation across queued prefill refills and never mutates `internal/abi`.

## Fast Test (<10s)

```sh
go test -count=1 -short ./internal/engine -run "TestContinuousBatcher_BasicScheduling|TestContinuousBatcher_ModelEmitsPrefillTokenFirst|TestKVQuantizationPressureLadderBeforeEviction|TestSamplingCoordinates|TestMockCompleteStatusAndUsage"
```
