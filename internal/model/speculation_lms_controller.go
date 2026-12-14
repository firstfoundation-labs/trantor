package model

import (
	"math"
	"strings"
	"sync"
)

type SpeculationMode int

const (
	SpecModeAuto SpeculationMode = iota
	SpecModeMTP
	SpecModeDFlash
	SpecModeLookup
	SpecModeNone
)

func ParseSpeculationMode(s string) (SpeculationMode, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "auto":
		return SpecModeAuto, true
	case "mtp":
		return SpecModeMTP, true
	case "dflash":
		return SpecModeDFlash, true
	case "lookup":
		return SpecModeLookup, true
	case "none":
		return SpecModeNone, true
	default:
		return SpecModeAuto, false
	}
}

func (m SpeculationMode) String() string {
	switch m {
	case SpecModeAuto:
		return "auto"
	case SpecModeMTP:
		return "mtp"
	case SpecModeDFlash:
		return "dflash"
	case SpecModeLookup:
		return "lookup"
	case SpecModeNone:
		return "none"
	default:
		return "?"
	}
}

type SpecSource int

const (
	SpecSourceNone SpecSource = iota
	SpecSourceMTP
	SpecSourceLookup
)

func (s SpecSource) String() string {
	switch s {
	case SpecSourceNone:
		return "none"
	case SpecSourceMTP:
		return "mtp"
	case SpecSourceLookup:
		return "lookup"
	default:
		return "?"
	}
}

type SpecDecision struct {
	Source SpecSource
	K      int
	Value  float64
	Probe  bool
}

func (d SpecDecision) Width() int {
	return 1 + d.K
}

type SpecSourceStats struct {
	Decisions      uint64
	Rounds         uint64
	DraftsOffered  uint64
	DraftsAccepted uint64
}

func (s SpecSourceStats) TokensPerRound() float64 {
	if s.Rounds == 0 {
		return 0.0
	}
	return float64(s.DraftsAccepted+s.Rounds) / float64(s.Rounds)
}

func (s SpecSourceStats) Acceptance() float64 {
	if s.DraftsOffered == 0 {
		return 0.0
	}
	return float64(s.DraftsAccepted) / float64(s.DraftsOffered)
}

const (
	MaxWidth         = 8
	MaxMTPDrafts     = 3
	MaxDFlashDrafts  = 7
	MaxModelDrafts   = 7
	MaxLookupDrafts  = 7
	StartWeight      = 10
	MaxWeight        = 50
	MinWeight        = 5
	WeightDecay      = 0.99
	LookupAlpha      = 0.05
	BaseSeconds      = 0.0035
	TokenShare       = 0.06
	CpuDelay         = 0.0
	CpuTokenSeconds  = 0.0
	BaseAlpha        = 0.2
	CpuTokenAlpha    = 0.05
	TokenShareRate   = 0.08
	CpuDelayRate     = 0.03
	MinTokenShare    = 0.01
	MaxTokenShare    = 0.5
	MaxCpuDelay      = 1.5
	ProbeInterval    = 32
	MaxProbeInterval = 128
	ProbeBudget      = 0.004
)

var (
	LookupWindows           = [3]int{8, 4, 2}
	DefaultMTPAcceptance    = [7]float64{0.7, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45}
	DefaultDFlashAcceptance = [7]float64{0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68}
)

type SpeculationLMSController struct {
	mu           sync.Mutex
	mode         SpeculationMode
	maxMTP       int
	maxLookup    int
	base         float64
	tokenShare   float64
	cpuDelay     float64
	cpuToken     float64
	recentWidth  float64
	recentCPU    float64
	measuredAny  bool
	measured     [MaxWidth]uint64
	mtpAccept    [MaxModelDrafts]float64
	mtpWeight    [MaxModelDrafts]float64
	lookupAccept [3]float64
	stats        [3]SpecSourceStats
	sinceProbe   int
	probeWider   bool
	probes       uint64
}

func NewSpeculationLMSController(mode SpeculationMode, maxMTP, maxLookup int) *SpeculationLMSController {
	clampedMTP := clampInt(maxMTP, 0, MaxModelDrafts)
	clampedLookup := clampInt(maxLookup, 0, MaxLookupDrafts)
	accept := DefaultMTPAcceptance
	if mode == SpecModeDFlash || clampedMTP > MaxMTPDrafts {
		accept = DefaultDFlashAcceptance
	}
	return &SpeculationLMSController{
		mode:        mode,
		maxMTP:      clampedMTP,
		maxLookup:   clampedLookup,
		base:        BaseSeconds,
		tokenShare:  TokenShare,
		cpuDelay:    CpuDelay,
		cpuToken:    CpuTokenSeconds,
		recentWidth: 1.0,
		mtpAccept:   accept,
		mtpWeight: [MaxModelDrafts]float64{
			StartWeight, StartWeight, StartWeight, StartWeight, StartWeight, StartWeight, StartWeight,
		},
		lookupAccept: [3]float64{0.8, 0.8, 0.8},
	}
}

func (c *SpeculationLMSController) Mode() SpeculationMode {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.mode
}

func (c *SpeculationLMSController) StepLatency(T int) float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stepLatencyLocked(T)
}

func (c *SpeculationLMSController) ExpectedValue(source SpecSource, k int, lookupTokenProb float64) float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	switch source {
	case SpecSourceMTP:
		k = clampInt(k, 0, c.maxMTP)
	case SpecSourceLookup:
		k = clampInt(k, 0, MaxLookupDrafts)
	default:
		k = 0
	}
	p := c.lookupProbLocked(lookupTokenProb, 0)
	return c.expectedTokensLocked(source, k, p) / c.stepLatencyLocked(1+k)
}

func (c *SpeculationLMSController) Decide(mtpDraftsAvailable, lookupDraftsAvailable int, lookupTokenProb float64, lookupWindow int) SpecDecision {
	c.mu.Lock()
	defer c.mu.Unlock()

	useMTP := c.mode == SpecModeAuto || c.mode == SpecModeMTP || c.mode == SpecModeDFlash
	useLookup := c.mode == SpecModeAuto || c.mode == SpecModeLookup
	kmtp := 0
	if useMTP {
		kmtp = clampInt(mtpDraftsAvailable, 0, c.maxMTP)
	}
	klook := 0
	if useLookup {
		klook = clampInt(lookupDraftsAvailable, 0, c.maxLookup)
	}
	p := c.lookupProbLocked(lookupTokenProb, lookupWindow)
	value := func(source SpecSource, k int) float64 {
		return c.expectedTokensLocked(source, k, p) / c.stepLatencyLocked(1+k)
	}

	if c.mode == SpecModeDFlash {
		var d SpecDecision
		if kmtp > 0 {
			d = SpecDecision{Source: SpecSourceMTP, K: kmtp, Value: value(SpecSourceMTP, kmtp)}
		} else {
			d = SpecDecision{Source: SpecSourceNone, K: 0, Value: 1.0 / c.stepLatencyLocked(1)}
		}
		c.stats[d.Source].Decisions++
		return d
	}

	best := SpecDecision{Source: SpecSourceNone, K: 0, Value: 1.0 / c.stepLatencyLocked(1)}
	dflashMode := c.maxMTP > MaxMTPDrafts
	maxK := kmtp
	if klook > maxK {
		maxK = klook
	}
	for k := 1; k <= maxK; k++ {
		if k <= kmtp && (!dflashMode || k == kmtp) {
			v := value(SpecSourceMTP, k)
			if v > best.Value*(1.0+1e-9) {
				best = SpecDecision{Source: SpecSourceMTP, K: k, Value: v}
			}
		}
		if k <= klook {
			v := value(SpecSourceLookup, k)
			if v > best.Value*(1.0+1e-9) {
				best = SpecDecision{Source: SpecSourceLookup, K: k, Value: v}
			}
		}
	}

	if !dflashMode && (kmtp > 0 || klook > 0) {
		c.sinceProbe++
		if c.sinceProbe >= ProbeInterval {
			source := best.Source
			if source == SpecSourceNone {
				if kmtp > 0 {
					source = SpecSourceMTP
				} else {
					source = SpecSourceLookup
				}
			}
			available := klook
			if source == SpecSourceMTP {
				available = kmtp
			}
			wider := 0
			if best.K+1 <= available {
				wider = best.K + 1
			}
			narrower := 0
			if best.K-1 >= 1 {
				narrower = best.K - 1
			}
			k := 0
			if c.probeWider {
				if wider != 0 {
					k = wider
				} else {
					k = narrower
				}
			} else {
				if narrower != 0 {
					k = narrower
				} else {
					k = wider
				}
			}
			if k > 0 {
				probeValue := value(source, k)
				lostRounds := math.Max(0.0, best.Value-probeValue) * c.stepLatencyLocked(1+k) /
					(best.Value * c.stepLatencyLocked(1+best.K))
				interval := math.Min(float64(MaxProbeInterval), lostRounds/ProbeBudget)
				if float64(c.sinceProbe) >= interval {
					c.probeWider = k < best.K
					best = SpecDecision{Source: source, K: k, Value: probeValue, Probe: true}
					c.sinceProbe = 0
					c.probes++
				}
			}
		}
	}

	c.stats[best.Source].Decisions++
	return best
}

func (c *SpeculationLMSController) RecordStep(T int, seconds, cpuSeconds float64) {
	if T < 1 || T > MaxWidth || !(seconds > 0.0) || math.IsNaN(seconds) || math.IsInf(seconds, 0) {
		return
	}
	if !(cpuSeconds >= 0.0) || math.IsNaN(cpuSeconds) || math.IsInf(cpuSeconds, 0) {
		cpuSeconds = 0.0
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	c.measured[T-1]++
	t := float64(T)
	if !c.measuredAny {
		c.base = math.Max(1e-30, math.Max(0.1*seconds, seconds-c.cpuDelay*cpuSeconds)/(1.0+c.tokenShare*t))
		c.cpuToken = cpuSeconds / t
		c.recentWidth = t
		c.recentCPU = cpuSeconds
		c.measuredAny = true
		return
	}

	errVal := seconds - (c.base*(1.0+c.tokenShare*t) + c.cpuDelay*cpuSeconds)
	dc := cpuSeconds - c.recentCPU
	dt := t - c.recentWidth
	cFloor := 0.05 * c.base
	if denom := dc*dc + cFloor*cFloor; denom > 0 {
		c.cpuDelay = clampFloat(c.cpuDelay+CpuDelayRate*errVal*dc/denom, 0.0, MaxCpuDelay)
	}
	if math.Abs(dt) >= 0.5 {
		if denom := c.base * (dt*dt + 0.25); denom > 0 {
			c.tokenShare = clampFloat(c.tokenShare+TokenShareRate*errVal*dt/denom, MinTokenShare, MaxTokenShare)
		}
	}
	c.base = math.Max(1e-6, c.base+BaseAlpha*errVal/(1.0+c.tokenShare*t))
	c.cpuToken += CpuTokenAlpha * (cpuSeconds/t - c.cpuToken)
	c.recentWidth += BaseAlpha * (t - c.recentWidth)
	c.recentCPU += BaseAlpha * (cpuSeconds - c.recentCPU)
}

func (c *SpeculationLMSController) RecordMTPOutcome(offered, accepted int) {
	if offered <= 0 {
		return
	}
	accepted = clampInt(accepted, 0, offered)

	c.mu.Lock()
	defer c.mu.Unlock()

	observed := offered
	if accepted+1 < observed {
		observed = accepted + 1
	}
	if c.maxMTP < observed {
		observed = c.maxMTP
	}
	for i := 0; i < observed; i++ {
		w := math.Min(MaxWeight, c.mtpWeight[i]+1.0)
		c.mtpWeight[i] = w
		target := 0.0
		if i < accepted {
			target = 1.0
		}
		c.mtpAccept[i] += (target - c.mtpAccept[i]) / w
	}
	c.ageMTPLocked(offered)
	c.stats[SpecSourceMTP].Rounds++
	c.stats[SpecSourceMTP].DraftsOffered += uint64(offered)
	c.stats[SpecSourceMTP].DraftsAccepted += uint64(accepted)
}

func (c *SpeculationLMSController) RecordLookupOutcome(window, offered, accepted int) {
	if offered <= 0 {
		return
	}
	accepted = clampInt(accepted, 0, offered)

	c.mu.Lock()
	defer c.mu.Unlock()

	if w := lookupWindowIndex(window); w >= 0 {
		a := c.lookupAccept[w]
		limit := offered
		if accepted+1 < limit {
			limit = accepted + 1
		}
		for i := 1; i <= limit; i++ {
			target := 0.0
			if i <= accepted {
				target = 1.0
			}
			a += LookupAlpha * (target - a)
		}
		c.lookupAccept[w] = a
	}
	c.stats[SpecSourceLookup].Rounds++
	c.stats[SpecSourceLookup].DraftsOffered += uint64(offered)
	c.stats[SpecSourceLookup].DraftsAccepted += uint64(accepted)
}

func (c *SpeculationLMSController) RecordPlainRound() {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.ageMTPLocked(0)
	c.stats[SpecSourceNone].Rounds++
}

func (c *SpeculationLMSController) Stats(s SpecSource) SpecSourceStats {
	c.mu.Lock()
	defer c.mu.Unlock()

	if s < 0 || int(s) >= len(c.stats) {
		return SpecSourceStats{}
	}
	return c.stats[s]
}

func (c *SpeculationLMSController) Probes() uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.probes
}

func (c *SpeculationLMSController) TokensPerRound() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()

	var rounds, tokens uint64
	for _, s := range c.stats {
		rounds += s.Rounds
		tokens += s.Rounds + s.DraftsAccepted
	}
	if rounds == 0 {
		return 0.0
	}
	return float64(tokens) / float64(rounds)
}

func (c *SpeculationLMSController) BaseSeconds() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.base
}

func (c *SpeculationLMSController) TokenShare() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.tokenShare
}

func (c *SpeculationLMSController) CpuDelay() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cpuDelay
}

func (c *SpeculationLMSController) CpuTokenSeconds() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cpuToken
}

func (c *SpeculationLMSController) StepsMeasured(T int) uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if T < 1 || T > MaxWidth {
		return 0
	}
	return c.measured[T-1]
}

func (c *SpeculationLMSController) MTPAcceptance(pos int) float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if pos < 1 || pos > MaxModelDrafts {
		return 0.0
	}
	return c.mtpAccept[pos-1]
}

func (c *SpeculationLMSController) LookupAcceptance(window int) float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.lookupAcceptanceLocked(window)
}

func (c *SpeculationLMSController) stepLatencyLocked(T int) float64 {
	t := float64(clampInt(T, 1, MaxWidth))
	return c.base*(1.0+c.tokenShare*t) + c.cpuDelay*c.cpuToken*t
}

func (c *SpeculationLMSController) lookupAcceptanceLocked(window int) float64 {
	if i := lookupWindowIndex(window); i >= 0 {
		return c.lookupAccept[i]
	}
	minAccept := c.lookupAccept[0]
	for _, a := range c.lookupAccept[1:] {
		if a < minAccept {
			minAccept = a
		}
	}
	return minAccept
}

func (c *SpeculationLMSController) lookupProbLocked(tokenProb float64, window int) float64 {
	if tokenProb > 0.0 && tokenProb <= 1.0 {
		return tokenProb
	}
	return c.lookupAcceptanceLocked(window)
}

func (c *SpeculationLMSController) expectedTokensLocked(source SpecSource, k int, p float64) float64 {
	tokens := 1.0
	run := 1.0
	switch source {
	case SpecSourceMTP:
		limit := clampInt(k, 0, c.maxMTP)
		for i := 0; i < limit; i++ {
			run *= c.mtpAccept[i]
			tokens += run
		}
	case SpecSourceLookup:
		limit := clampInt(k, 0, MaxLookupDrafts)
		for i := 0; i < limit; i++ {
			run *= p
			tokens += run
		}
	}
	return tokens
}

func (c *SpeculationLMSController) ageMTPLocked(offered int) {
	start := offered
	if start < 0 {
		start = 0
	}
	for i := start; i < c.maxMTP; i++ {
		c.mtpWeight[i] = math.Max(MinWeight, c.mtpWeight[i]*WeightDecay)
	}
}

func lookupWindowIndex(window int) int {
	for i, w := range LookupWindows {
		if w == window {
			return i
		}
	}
	return -1
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampFloat(v, lo, hi float64) float64 {
	if math.IsNaN(v) || v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
