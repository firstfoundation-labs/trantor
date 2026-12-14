package agent

import (
	"os"
	"strings"
)

func IsMiniClassModel(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	if m == "" {
		return false
	}
	tokens := strings.FieldsFunc(m, func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'))
	})
	for _, tok := range tokens {
		if tok == "mini" {
			return true
		}
	}
	return false
}

func ThinkingCapEnvExplicit() (enabled bool, set bool) {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(ThinkingCapEnv)))
	switch v {
	case "":
		return false, false
	case "1", "true", "on":
		return true, true
	case "0", "false", "off":
		return false, true
	default:
		return false, false
	}
}

func WithThinkingCap(enabled bool) RunOption {
	return func(c *runConfig) {
		v := enabled
		c.thinkingCap = &v
	}
}

func shouldApplyThinkingCap(cfg *runConfig, model string) bool {
	if cfg != nil && (cfg.reasoningProfile != "" || cfg.reasoningEffort != "" || cfg.thinkingBudget != nil) {
		return false
	}
	if cfg != nil && cfg.thinkingCap != nil {
		return *cfg.thinkingCap
	}
	if envEnabled, set := ThinkingCapEnvExplicit(); set {
		return envEnabled
	}
	return IsMiniClassModel(model)
}

func applyMiniLoopDefaults(cfg *runConfig, model string) {
	if cfg == nil {
		return
	}
	if !cfg.gracefulDrainSet && IsMiniClassModel(model) {
		cfg.gracefulDrain = true
	}
}
