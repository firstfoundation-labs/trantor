package enginekit

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"time"
)

const (
	defaultCanaryWindowSize        = 32
	defaultCanaryMinSamples        = 5
	defaultCanaryPromoteAfterTurns = 16
	defaultCanaryMaxErrorRate      = 0.05
)

// CanaryState represents the lifecycle state of a live bundle canary watch.
type CanaryState string

const (
	CanaryIdle      CanaryState = "idle"
	CanaryWatching  CanaryState = "watching"
	CanaryPromoted  CanaryState = "promoted"
	CanaryTriggered CanaryState = "triggered"
)

// CanaryConfig configures live post-reload canary thresholds and promotion rules.
type CanaryConfig struct {
	Enabled           bool    `json:"enabled,omitempty"`
	WindowSize        int     `json:"window_size,omitempty"`
	MinSamples        int     `json:"min_samples,omitempty"`
	PromoteAfterTurns int     `json:"promote_after_turns,omitempty"`
	MaxErrorRate      float64 `json:"max_error_rate,omitempty"`
	MaxP95LatencyMs   float64 `json:"max_p95_latency_ms,omitempty"`
	MaxP95Ratio       float64 `json:"max_p95_ratio,omitempty"`
	MaxRouterFlipRate float64 `json:"max_router_flip_rate,omitempty"`
}

// CanaryStatus captures a thread-safe snapshot of the canary watchdog ring buffer.
type CanaryStatus struct {
	State             CanaryState `json:"state"`
	Generation        uint64      `json:"generation,omitempty"`
	BundleID          string      `json:"bundle_id,omitempty"`
	Samples           int         `json:"samples"`
	WindowSize        int         `json:"window_size"`
	TotalTurns        int         `json:"total_turns"`
	CleanTurns        int         `json:"clean_turns"`
	ErrorCount        int         `json:"error_count"`
	ErrorRate         float64     `json:"error_rate"`
	P95LatencyMs      float64     `json:"p95_latency_ms"`
	RouterFlipRate    float64     `json:"router_flip_rate,omitempty"`
	MaxErrorRate      float64     `json:"max_error_rate,omitempty"`
	MaxP95LatencyMs   float64     `json:"max_p95_latency_ms,omitempty"`
	MaxRouterFlipRate float64     `json:"max_router_flip_rate,omitempty"`
	PromoteAfterTurns int         `json:"promote_after_turns,omitempty"`
	TriggerReason     string      `json:"trigger_reason,omitempty"`
	ArmedAt           string      `json:"armed_at,omitempty"`
	UpdatedAt         string      `json:"updated_at,omitempty"`
}

type canarySample struct {
	latencyMs      float64
	routerFlipRate float64
	isErr          bool
}

// CanaryWatchdog monitors live post-reload turn latency and error rates in a sliding ring buffer.
type CanaryWatchdog struct {
	mu            sync.Mutex
	cfg           CanaryConfig
	state         CanaryState
	generation    uint64
	bundleID      string
	ring          []canarySample
	head          int
	count         int
	totalTurns    int
	cleanTurns    int
	triggerReason string
	armedAt       string
	updatedAt     string
}

// NewCanaryWatchdog constructs an idle CanaryWatchdog with normalized defaults.
func NewCanaryWatchdog(cfg CanaryConfig) *CanaryWatchdog {
	norm := normalizeCanaryConfig(cfg, 0)
	return &CanaryWatchdog{
		cfg:   norm,
		state: CanaryIdle,
		ring:  make([]canarySample, norm.WindowSize),
	}
}

func validateCanaryConfig(cfg CanaryConfig) error {
	if cfg.WindowSize < 0 {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New("window_size must be non-negative")}
	}
	if cfg.MinSamples < 0 {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New("min_samples must be non-negative")}
	}
	if cfg.PromoteAfterTurns < 0 {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New("promote_after_turns must be non-negative")}
	}
	if reason, ok := validateFiniteRange("canary.max_error_rate", cfg.MaxErrorRate, 0, 1, true); !ok {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New(reason)}
	}
	if reason, ok := validateFiniteRange("canary.max_p95_latency_ms", cfg.MaxP95LatencyMs, 0, 0, false); !ok {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New(reason)}
	}
	if reason, ok := validateFiniteRange("canary.max_p95_ratio", cfg.MaxP95Ratio, 0, 0, false); !ok {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New(reason)}
	}
	if reason, ok := validateFiniteRange("canary.max_router_flip_rate", cfg.MaxRouterFlipRate, 0, 1, true); !ok {
		return &Error{Code: CodeInvalid, Op: "canary.config", Err: errors.New(reason)}
	}
	return nil
}

func mergeCanaryConfig(base, overlay CanaryConfig) CanaryConfig {
	out := base
	if overlay.Enabled {
		out.Enabled = true
	}
	if overlay.WindowSize > 0 {
		out.WindowSize = overlay.WindowSize
	}
	if overlay.MinSamples > 0 {
		out.MinSamples = overlay.MinSamples
	}
	if overlay.PromoteAfterTurns > 0 {
		out.PromoteAfterTurns = overlay.PromoteAfterTurns
	}
	if !math.IsNaN(overlay.MaxErrorRate) && !math.IsInf(overlay.MaxErrorRate, 0) && overlay.MaxErrorRate > 0 {
		out.MaxErrorRate = overlay.MaxErrorRate
	}
	if !math.IsNaN(overlay.MaxP95LatencyMs) && !math.IsInf(overlay.MaxP95LatencyMs, 0) && overlay.MaxP95LatencyMs > 0 {
		out.MaxP95LatencyMs = overlay.MaxP95LatencyMs
	}
	if !math.IsNaN(overlay.MaxP95Ratio) && !math.IsInf(overlay.MaxP95Ratio, 0) && overlay.MaxP95Ratio > 0 {
		out.MaxP95Ratio = overlay.MaxP95Ratio
	}
	if !math.IsNaN(overlay.MaxRouterFlipRate) && !math.IsInf(overlay.MaxRouterFlipRate, 0) && overlay.MaxRouterFlipRate > 0 {
		out.MaxRouterFlipRate = overlay.MaxRouterFlipRate
	}
	return out
}

func normalizeCanaryConfig(cfg CanaryConfig, baseLatencyMs float64) CanaryConfig {
	if cfg.PromoteAfterTurns <= 0 {
		cfg.PromoteAfterTurns = defaultCanaryPromoteAfterTurns
	}
	if cfg.MinSamples <= 0 {
		if cfg.PromoteAfterTurns < defaultCanaryMinSamples {
			cfg.MinSamples = cfg.PromoteAfterTurns
		} else {
			cfg.MinSamples = defaultCanaryMinSamples
		}
	}
	if cfg.WindowSize <= 0 {
		cfg.WindowSize = max(defaultCanaryWindowSize, cfg.MinSamples)
	} else if cfg.WindowSize < cfg.MinSamples {
		cfg.WindowSize = cfg.MinSamples
	}
	if math.IsNaN(cfg.MaxErrorRate) || math.IsInf(cfg.MaxErrorRate, 0) || cfg.MaxErrorRate <= 0 || cfg.MaxErrorRate > 1 {
		cfg.MaxErrorRate = defaultCanaryMaxErrorRate
	}
	if math.IsNaN(cfg.MaxP95LatencyMs) || math.IsInf(cfg.MaxP95LatencyMs, 0) || cfg.MaxP95LatencyMs < 0 {
		cfg.MaxP95LatencyMs = 0
	}
	if math.IsNaN(cfg.MaxP95Ratio) || math.IsInf(cfg.MaxP95Ratio, 0) || cfg.MaxP95Ratio < 0 {
		cfg.MaxP95Ratio = 0
	}
	if math.IsNaN(cfg.MaxRouterFlipRate) || math.IsInf(cfg.MaxRouterFlipRate, 0) || cfg.MaxRouterFlipRate < 0 || cfg.MaxRouterFlipRate > 1 {
		cfg.MaxRouterFlipRate = 0
	}
	if cfg.MaxP95LatencyMs <= 0 && cfg.MaxP95Ratio > 0 && baseLatencyMs > 0 && !math.IsNaN(baseLatencyMs) && !math.IsInf(baseLatencyMs, 0) {
		cfg.MaxP95LatencyMs = baseLatencyMs * cfg.MaxP95Ratio
	}
	return cfg
}

// Arm starts watching a newly activated bundle generation.
func (w *CanaryWatchdog) Arm(generation uint64, bundleID string, cfg CanaryConfig) {
	if w == nil {
		return
	}
	norm := normalizeCanaryConfig(cfg, 0)
	now := time.Now().UTC().Format(time.RFC3339Nano)
	w.mu.Lock()
	defer w.mu.Unlock()
	w.cfg = norm
	w.state = CanaryWatching
	w.generation = generation
	w.bundleID = bundleID
	w.ring = make([]canarySample, norm.WindowSize)
	w.head = 0
	w.count = 0
	w.totalTurns = 0
	w.cleanTurns = 0
	w.triggerReason = ""
	w.armedAt = now
	w.updatedAt = now
}

// Disarm stops watching without recording a trigger.
func (w *CanaryWatchdog) Disarm() {
	if w == nil {
		return
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	w.mu.Lock()
	defer w.mu.Unlock()
	w.state = CanaryIdle
	w.triggerReason = ""
	w.updatedAt = now
}

// Observe records one live turn and reports whether the watchdog transitioned to triggered.
func (w *CanaryWatchdog) Observe(latencyMs float64, turnErr error) (CanaryStatus, bool) {
	return w.ObserveWithRouterFlip(latencyMs, 0, turnErr)
}

// ObserveWithRouterFlip records one live turn including MoE router flip rate in [0,1].
func (w *CanaryWatchdog) ObserveWithRouterFlip(latencyMs, routerFlipRate float64, turnErr error) (CanaryStatus, bool) {
	if w == nil {
		return CanaryStatus{}, false
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.state != CanaryWatching {
		return w.statusLocked(), false
	}

	w.totalTurns++
	w.updatedAt = now

	if math.IsNaN(latencyMs) || math.IsInf(latencyMs, 0) || latencyMs < 0 {
		w.cleanTurns = 0
		w.state = CanaryTriggered
		w.triggerReason = fmt.Sprintf("non-finite or negative canary turn latency (%v)", latencyMs)
		return w.statusLocked(), true
	}
	if math.IsNaN(routerFlipRate) || math.IsInf(routerFlipRate, 0) || routerFlipRate < 0 || routerFlipRate > 1 {
		w.cleanTurns = 0
		w.state = CanaryTriggered
		w.triggerReason = fmt.Sprintf("non-finite or out-of-range canary router flip rate (%v)", routerFlipRate)
		return w.statusLocked(), true
	}

	w.ring[w.head] = canarySample{latencyMs: latencyMs, routerFlipRate: routerFlipRate, isErr: turnErr != nil}
	w.head = (w.head + 1) % len(w.ring)
	if w.count < len(w.ring) {
		w.count++
	}

	if turnErr == nil &&
		(w.cfg.MaxP95LatencyMs <= 0 || latencyMs <= w.cfg.MaxP95LatencyMs) &&
		(w.cfg.MaxRouterFlipRate <= 0 || routerFlipRate <= w.cfg.MaxRouterFlipRate) {
		w.cleanTurns++
	} else {
		w.cleanTurns = 0
	}

	errCount, errRate, p95, flipRate := w.windowStatsLocked()
	if w.count >= w.cfg.MinSamples {
		if errRate > w.cfg.MaxErrorRate {
			w.state = CanaryTriggered
			w.triggerReason = fmt.Sprintf("canary error rate %.3f > max %.3f (%d/%d)", errRate, w.cfg.MaxErrorRate, errCount, w.count)
			return w.statusLocked(), true
		}
		if w.cfg.MaxP95LatencyMs > 0 && p95 > w.cfg.MaxP95LatencyMs {
			w.state = CanaryTriggered
			w.triggerReason = fmt.Sprintf("canary p95 latency %.3fms > max %.3fms", p95, w.cfg.MaxP95LatencyMs)
			return w.statusLocked(), true
		}
		if w.cfg.MaxRouterFlipRate > 0 && flipRate > w.cfg.MaxRouterFlipRate {
			w.state = CanaryTriggered
			w.triggerReason = fmt.Sprintf("canary router flip rate %.4f > max %.4f", flipRate, w.cfg.MaxRouterFlipRate)
			return w.statusLocked(), true
		}
	}

	if w.cfg.PromoteAfterTurns > 0 && w.cleanTurns >= w.cfg.PromoteAfterTurns {
		w.state = CanaryPromoted
	}
	return w.statusLocked(), false
}

// Status returns a point-in-time snapshot of the watchdog state and window metrics.
func (w *CanaryWatchdog) Status() CanaryStatus {
	if w == nil {
		return CanaryStatus{State: CanaryIdle}
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.statusLocked()
}

func (w *CanaryWatchdog) statusLocked() CanaryStatus {
	errCount, errRate, p95, flipRate := w.windowStatsLocked()
	return CanaryStatus{
		State:             w.state,
		Generation:        w.generation,
		BundleID:          w.bundleID,
		Samples:           w.count,
		WindowSize:        len(w.ring),
		TotalTurns:        w.totalTurns,
		CleanTurns:        w.cleanTurns,
		ErrorCount:        errCount,
		ErrorRate:         errRate,
		P95LatencyMs:      p95,
		RouterFlipRate:    flipRate,
		MaxErrorRate:      w.cfg.MaxErrorRate,
		MaxP95LatencyMs:   w.cfg.MaxP95LatencyMs,
		MaxRouterFlipRate: w.cfg.MaxRouterFlipRate,
		PromoteAfterTurns: w.cfg.PromoteAfterTurns,
		TriggerReason:     w.triggerReason,
		ArmedAt:           w.armedAt,
		UpdatedAt:         w.updatedAt,
	}
}

func (w *CanaryWatchdog) windowStatsLocked() (int, float64, float64, float64) {
	if w.count == 0 {
		return 0, 0, 0, 0
	}
	latencies := make([]float64, 0, w.count)
	errCount := 0
	flipSum := 0.0
	for i := 0; i < w.count; i++ {
		idx := (w.head - w.count + i + len(w.ring)) % len(w.ring)
		s := w.ring[idx]
		latencies = append(latencies, s.latencyMs)
		flipSum += s.routerFlipRate
		if s.isErr {
			errCount++
		}
	}
	slices.Sort(latencies)
	rankIdx := (95*len(latencies)+99)/100 - 1
	p95 := latencies[rankIdx]
	errRate := float64(errCount) / float64(w.count)
	flipRate := flipSum / float64(w.count)
	return errCount, errRate, p95, flipRate
}
