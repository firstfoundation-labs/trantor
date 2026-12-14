package chatabi

type Usage struct {
	PromptTokens             int                          `json:"prompt_tokens"`
	CompletionTokens         int                          `json:"completion_tokens"`
	CostUSD                  *float64                     `json:"cost_usd,omitempty"`
	CostStatus               string                       `json:"cost_status,omitempty"`
	CostProvenance           string                       `json:"cost_provenance,omitempty"`
	TotalTokens              int                          `json:"total_tokens"`
	PromptTokensDetails      *UsageTokenDetails           `json:"prompt_tokens_details,omitempty"`
	InputTokensDetails       *UsageTokenDetails           `json:"input_tokens_details,omitempty"`
	CacheReadInputTokens     int                          `json:"cache_read_input_tokens,omitempty"`
	CacheCreationInputTokens int                          `json:"cache_creation_input_tokens,omitempty"`
	PromptCacheHitTokens     int                          `json:"prompt_cache_hit_tokens,omitempty"`
	PromptCacheMissTokens    int                          `json:"prompt_cache_miss_tokens,omitempty"`
	CompletionTokensDetails  *UsageCompletionTokenDetails `json:"completion_tokens_details,omitempty"`
}

type UsageTokenDetails struct {
	CachedTokens int `json:"cached_tokens,omitempty"`
}

type UsageCompletionTokenDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

func (u Usage) CachedPromptTokens() int {
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0 {
		return u.PromptTokensDetails.CachedTokens
	}
	if u.InputTokensDetails != nil && u.InputTokensDetails.CachedTokens > 0 {
		return u.InputTokensDetails.CachedTokens
	}
	if u.CacheReadInputTokens > 0 {
		return u.CacheReadInputTokens
	}
	if u.PromptCacheHitTokens > 0 {
		return u.PromptCacheHitTokens
	}
	return 0
}

func (u Usage) UncachedPromptTokens() int {
	if u.PromptCacheMissTokens > 0 {
		return u.PromptCacheMissTokens
	}
	n := u.PromptTokens
	if (u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0) ||
		(u.InputTokensDetails != nil && u.InputTokensDetails.CachedTokens > 0) ||
		u.PromptCacheHitTokens > 0 {
		n -= u.CachedPromptTokens()
	}
	if n < 0 {
		n = 0
	}
	return n
}

func (u Usage) ContextWindowTokens() int {
	add := func(a, b int) int {
		maxInt := int(^uint(0) >> 1)
		if b > 0 && a > maxInt-b {
			return maxInt
		}
		return a + b
	}
	n := u.PromptTokens
	if n == 0 && (u.PromptCacheHitTokens > 0 || u.PromptCacheMissTokens > 0) {
		n = add(u.PromptCacheHitTokens, u.PromptCacheMissTokens)
	}
	if u.CacheReadInputTokens > 0 {
		n = add(n, u.CacheReadInputTokens)
	}
	if u.CacheCreationInputTokens > 0 {
		n = add(n, u.CacheCreationInputTokens)
	}
	return n
}

func (u Usage) ReasoningTokens() int {
	if u.CompletionTokensDetails != nil {
		return u.CompletionTokensDetails.ReasoningTokens
	}
	return 0
}
