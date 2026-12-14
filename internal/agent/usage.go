package agent

import (
	"encoding/json"

	"firstfoundation.si/trantor/internal/chatabi"
	"firstfoundation.si/trantor/internal/timingspan"
)

type Usage = chatabi.Usage
type UsageTokenDetails = chatabi.UsageTokenDetails
type UsageCompletionTokenDetails = chatabi.UsageCompletionTokenDetails

// Timings is llama.cpp server's per-request `timings` object, ported field for
// field so llama.cpp-aware clients and agents read trantor without an adapter.
// CacheN is the prompt prefix served from the KV cache (not re-prefilled).
type Timings struct {
	CacheN              int     `json:"cache_n"`
	PromptN             int     `json:"prompt_n"`
	PromptMS            float64 `json:"prompt_ms"`
	PromptPerTokenMS    float64 `json:"prompt_per_token_ms"`
	PromptPerSecond     float64 `json:"prompt_per_second"`
	PredictedN          int     `json:"predicted_n"`
	PredictedMS         float64 `json:"predicted_ms"`
	PredictedPerTokenMS float64 `json:"predicted_per_token_ms"`
	PredictedPerSecond  float64 `json:"predicted_per_second"`
	// FirstEmitMS is request receipt to the first byte sent to the client; it
	// includes the whole prefill and any reasoning decode that ran before it.
	FirstEmitMS float64 `json:"first_emit_ms,omitempty"`
	// DraftN / DraftNAccepted are llama.cpp's speculative-decoding pair, present
	// only when the turn drafted tokens.
	DraftN         int `json:"draft_n,omitempty"`
	DraftNAccepted int `json:"draft_n_accepted,omitempty"`
	// Inkling2Width is the cohort width an Inkling-2 turn decoded in (1 alone) and
	// Inkling2Mode names that path, so a client can witness server-side coalescing.
	Inkling2Width int    `json:"inkling2_width,omitempty"`
	Inkling2Mode  string `json:"inkling2_mode,omitempty"`
	// MetalPipelines is present when the model keeps a Metal pipeline archive,
	// so a cold start that compiled reads apart from an archive hit.
	MetalPipelines *MetalPipelineTimings `json:"metal_pipelines,omitempty"`
}

// MetalPipelineTimings counts the model's Metal pipelines since it loaded:
// those Metal compiled, those created from the archive, the archive's listed
// count at load, and the load time spent creating pipelines before any prompt.
type MetalPipelineTimings struct {
	Compiled    int     `json:"compiled"`
	ArchiveHits int     `json:"archive_hits"`
	Archived    int     `json:"archived"`
	LoadMS      float64 `json:"load_ms"`
}

// NewTimings builds Timings from token counts and phase seconds. Like llama.cpp,
// PromptN counts only the tokens actually prefilled (promptTokens - cachedTokens).
func NewTimings(promptTokens, cachedTokens, predicted int, prefillS, decodeS float64) *Timings {
	if cachedTokens < 0 {
		cachedTokens = 0
	}
	if cachedTokens > promptTokens {
		cachedTokens = promptTokens
	}
	t := &Timings{CacheN: cachedTokens, PromptN: promptTokens - cachedTokens, PredictedN: predicted}
	if prefillS > 0 {
		t.PromptMS = prefillS * 1e3
		if t.PromptN > 0 {
			t.PromptPerTokenMS = t.PromptMS / float64(t.PromptN)
			t.PromptPerSecond = float64(t.PromptN) / prefillS
		}
	}
	if decodeS > 0 {
		t.PredictedMS = decodeS * 1e3
		if predicted > 0 {
			t.PredictedPerTokenMS = t.PredictedMS / float64(predicted)
			t.PredictedPerSecond = float64(predicted) / decodeS
		}
	}
	return t
}

// MarshalJSON adds "spans", naming the span each measured clock field timed.
// It is derived here rather than stored so Timings stays comparable.
func (t Timings) MarshalJSON() ([]byte, error) {
	type plain Timings
	var spans map[string]string
	declare := func(field string, s timingspan.Span) {
		if spans == nil {
			spans = map[string]string{}
		}
		spans[field] = s.String()
	}
	if t.PromptMS > 0 {
		declare("prompt_ms", timingspan.PromptSpan)
	}
	if t.PredictedMS > 0 {
		declare("predicted_ms", timingspan.DecodeSpan)
	}
	if t.FirstEmitMS > 0 {
		declare("first_emit_ms", timingspan.FirstEmitSpan)
	}
	return json.Marshal(struct {
		plain
		Spans map[string]string `json:"spans,omitempty"`
	}{plain(t), spans})
}
