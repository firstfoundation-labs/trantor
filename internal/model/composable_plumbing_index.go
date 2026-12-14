package model

import "encoding/json"

// ComposableRouteClass identifies one of the four execution plumbing classes
// tracked by the composable building-block library.
type ComposableRouteClass string

const (
	RouteClassScratch  ComposableRouteClass = "scratch"
	RouteClassLayout   ComposableRouteClass = "layout"
	RouteClassCapture  ComposableRouteClass = "capture"
	RouteClassDispatch ComposableRouteClass = "dispatch"
)

// ComposablePlumbingEntry records a per-model duplicated execution plumbing
// pattern in internal/model, ranked by duplication priority so the next
// deduplication target for the composable building-block library is explicit.
type ComposablePlumbingEntry struct {
	PlumbingType    string               `json:"plumbing_type"`
	RouteClass      ComposableRouteClass `json:"route_class"`
	DuplicationRank int                  `json:"duplication_rank"`
	ModelFamilies   []string             `json:"model_families"`
	FilePaths       []string             `json:"file_paths"`
	SharedSeamPaths []string             `json:"shared_seam_paths"`
	Summary         string               `json:"summary"`
}

// ComposablePlumbingLibrary is the machine-readable ranked inventory of
// per-model execution plumbing in internal/model.
type ComposablePlumbingLibrary struct {
	SchemaVersion string                    `json:"schema_version"`
	Entries       []ComposablePlumbingEntry `json:"entries"`
}

// ComposablePlumbingIndex returns the ranked inventory of duplicated per-model
// execution plumbing across dispatch, scratch, layout, and capture in
// internal/model. Entries are ordered by ascending DuplicationRank, where rank
// 1 is the top-ranked next deduplication candidate.
func ComposablePlumbingIndex() ComposablePlumbingLibrary {
	return ComposablePlumbingLibrary{
		SchemaVersion: "composable-plumbing-index/1",
		Entries: []ComposablePlumbingEntry{
			{
				PlumbingType:    "hoisted_f32_decode_scratch",
				RouteClass:      RouteClassScratch,
				DuplicationRank: 1,
				ModelFamilies:   []string{"qwen35", "v41", "kimik31"},
				FilePaths: []string{
					"internal/model/qwen35.go",
					"internal/model/v41_forward_weights.go",
					"internal/model/v41_hostiq_adapter.go",
					"internal/model/kimik31_kda_chunked.go",
				},
				SharedSeamPaths: []string{
					"internal/model/qsa_shared_scratch.go",
					"internal/model/batch_attn.go",
				},
				Summary: "Per-model hoisted f32 materialization and chunk scratch buffers (linearDecodeScratch, v41ProjScratch, hostiqLayerScratch, kimiKDAChunkScratch) duplicating the shared hoisted-scratch pattern in qsa_shared_scratch.go and batch_attn.go.",
			},
			{
				PlumbingType:    "per_model_kv_and_state_layout",
				RouteClass:      RouteClassLayout,
				DuplicationRank: 2,
				ModelFamilies:   []string{"qwen35", "qwen38", "v41"},
				FilePaths: []string{
					"internal/model/qwen35_state_layout.go",
					"internal/model/qwen38_mtp_quant.go",
					"internal/model/v41_kv_cache_layout.go",
					"internal/model/v41_engram.go",
					"internal/model/v41_head_projection.go",
				},
				SharedSeamPaths: []string{
					"internal/model/kvlayout.go",
				},
				Summary: "Per-model KV cache, state, and tensor layout descriptors duplicating the shared KV-layout seam in kvlayout.go.",
			},
			{
				PlumbingType:    "per_model_graph_capture_binding",
				RouteClass:      RouteClassCapture,
				DuplicationRank: 3,
				ModelFamilies:   []string{"qwen35", "v41", "dense"},
				FilePaths: []string{
					"internal/model/qwen35_hal_graph_binding.go",
					"internal/model/qwen35_decode_graph.go",
					"internal/model/v41_dspark_capture.go",
					"internal/model/dense_decode_graph.go",
				},
				SharedSeamPaths: []string{
					"internal/model/cuda_capture_once.go",
					"internal/model/hal.go",
				},
				Summary: "Per-model CUDA/HAL graph capture bindings duplicating the reusable capture-once contract in cuda_capture_once.go consumed by hal.go.",
			},
			{
				PlumbingType:    "per_model_execution_dispatch",
				RouteClass:      RouteClassDispatch,
				DuplicationRank: 4,
				ModelFamilies:   []string{"qwen35", "v41", "v4"},
				FilePaths: []string{
					"internal/model/qwen35_hal_execution.go",
					"internal/model/v41_device_q8_dispatch.go",
					"internal/model/v4_expert_parallel.go",
				},
				SharedSeamPaths: []string{
					"internal/model/hal.go",
					"internal/model/quant_kquant.go",
				},
				Summary: "Per-model HAL/device kernel and expert-parallel dispatch routing duplicating shared dispatch seams in hal.go and quant_kquant.go.",
			},
		},
	}
}

// TopDedupCandidate returns the rank-1 entry from the library, which is the
// next deduplication target for the composable building-block library.
func (l ComposablePlumbingLibrary) TopDedupCandidate() (ComposablePlumbingEntry, bool) {
	if len(l.Entries) == 0 {
		return ComposablePlumbingEntry{}, false
	}
	best := l.Entries[0]
	for _, entry := range l.Entries[1:] {
		if entry.DuplicationRank < best.DuplicationRank {
			best = entry
		}
	}
	return best, true
}

// MarshalJSONBytes encodes the library as deterministic, machine-readable JSON.
func (l ComposablePlumbingLibrary) MarshalJSONBytes() ([]byte, error) {
	return json.MarshalIndent(l, "", "  ")
}
