package model

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute"
)

const (
	Qwen4StageProfileEnv      = "TRANTOR_QWEN4_STAGE_PROFILE"
	Qwen4StageProfileEveryEnv = "TRANTOR_QWEN4_STAGE_PROFILE_EVERY"
)

type Qwen4StageProfileSnapshot struct {
	Enabled     bool    `json:"enabled"`
	Steps       int64   `json:"steps"`
	BatchSize   int     `json:"batch_size"`
	MHCMS       float64 `json:"mhc_ms"`
	GDNMS       float64 `json:"gdn_ms"`
	QSAMS       float64 `json:"qsa_ms"`
	SharedMoEMS float64 `json:"shared_moe_ms"`
	RoutedMoEMS float64 `json:"routed_moe_ms"`
	LMHeadMS    float64 `json:"lm_head_ms"`
	OtherMS     float64 `json:"other_ms"`
	TotalMS     float64 `json:"total_ms"`
}

type qwen4StageProfileAccum struct {
	overrideSet atomic.Bool
	overrideVal atomic.Bool

	steps       atomic.Int64
	batchSize   atomic.Int64
	mhcNS       atomic.Int64
	gdnNS       atomic.Int64
	qsaNS       atomic.Int64
	sharedMoENS atomic.Int64
	routedMoENS atomic.Int64
	lmHeadNS    atomic.Int64
	otherNS     atomic.Int64

	emitMu     sync.Mutex
	emitWriter io.Writer
}

var (
	globalQwen4StageProfile     qwen4StageProfileAccum
	qwen4StageProfileEnvChecked atomic.Bool
	qwen4StageProfileEnvEnabled atomic.Bool
	qwen4StageProfileEmitEvery  atomic.Int64
)

func parseQwen4StageProfileOptIn(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func initQwen4StageProfileFromEnv() {
	if qwen4StageProfileEnvChecked.Load() {
		return
	}
	on := parseQwen4StageProfileOptIn(os.Getenv(Qwen4StageProfileEnv))
	every := int64(32)
	if raw := strings.TrimSpace(os.Getenv(Qwen4StageProfileEveryEnv)); raw != "" {
		if n, err := strconv.ParseInt(raw, 10, 64); err == nil && n > 0 {
			every = n
		}
	}
	qwen4StageProfileEmitEvery.Store(every)
	qwen4StageProfileEnvEnabled.Store(on)
	qwen4StageProfileEnvChecked.Store(true)
}

func RefreshQwen4StageProfileEnv() bool {
	qwen4StageProfileEnvChecked.Store(false)
	initQwen4StageProfileFromEnv()
	return Qwen4StageProfileEnabled()
}

func Qwen4StageProfileEnabled() bool {
	if globalQwen4StageProfile.overrideSet.Load() {
		return globalQwen4StageProfile.overrideVal.Load()
	}
	if !qwen4StageProfileEnvChecked.Load() {
		initQwen4StageProfileFromEnv()
	}
	return qwen4StageProfileEnvEnabled.Load()
}

func SetQwen4StageProfileEnabled(enabled bool) (restore func()) {
	hadPrev := globalQwen4StageProfile.overrideSet.Load()
	prevVal := globalQwen4StageProfile.overrideVal.Load()
	globalQwen4StageProfile.overrideVal.Store(enabled)
	globalQwen4StageProfile.overrideSet.Store(true)
	return func() {
		if hadPrev {
			globalQwen4StageProfile.overrideVal.Store(prevVal)
			globalQwen4StageProfile.overrideSet.Store(true)
		} else {
			globalQwen4StageProfile.overrideSet.Store(false)
		}
	}
}

func SetQwen4StageProfileWriter(w io.Writer) {
	globalQwen4StageProfile.emitMu.Lock()
	globalQwen4StageProfile.emitWriter = w
	globalQwen4StageProfile.emitMu.Unlock()
}

func ResetQwen4StageProfile() {
	globalQwen4StageProfile.steps.Store(0)
	globalQwen4StageProfile.batchSize.Store(0)
	globalQwen4StageProfile.mhcNS.Store(0)
	globalQwen4StageProfile.gdnNS.Store(0)
	globalQwen4StageProfile.qsaNS.Store(0)
	globalQwen4StageProfile.sharedMoENS.Store(0)
	globalQwen4StageProfile.routedMoENS.Store(0)
	globalQwen4StageProfile.lmHeadNS.Store(0)
	globalQwen4StageProfile.otherNS.Store(0)
}

func LiveQwen4StageProfileSnapshot() Qwen4StageProfileSnapshot {
	mhc := float64(globalQwen4StageProfile.mhcNS.Load()) / 1e6
	gdn := float64(globalQwen4StageProfile.gdnNS.Load()) / 1e6
	qsa := float64(globalQwen4StageProfile.qsaNS.Load()) / 1e6
	sh := float64(globalQwen4StageProfile.sharedMoENS.Load()) / 1e6
	rt := float64(globalQwen4StageProfile.routedMoENS.Load()) / 1e6
	lm := float64(globalQwen4StageProfile.lmHeadNS.Load()) / 1e6
	oth := float64(globalQwen4StageProfile.otherNS.Load()) / 1e6
	return Qwen4StageProfileSnapshot{
		Enabled:     Qwen4StageProfileEnabled(),
		Steps:       globalQwen4StageProfile.steps.Load(),
		BatchSize:   int(globalQwen4StageProfile.batchSize.Load()),
		MHCMS:       mhc,
		GDNMS:       gdn,
		QSAMS:       qsa,
		SharedMoEMS: sh,
		RoutedMoEMS: rt,
		LMHeadMS:    lm,
		OtherMS:     oth,
		TotalMS:     mhc + gdn + qsa + sh + rt + lm + oth,
	}
}

func FormatQwen4StageProfileJSON() ([]byte, error) {
	return json.Marshal(LiveQwen4StageProfileSnapshot())
}

type qwen4StageTimer struct {
	active bool
	syncer compute.Inkling2ExpertPtrDevice
	last   time.Time
	mhc    int64
	gdn    int64
	qsa    int64
	shared int64
	routed int64
	lmHead int64
	other  int64
}

func beginQwen4StageTimer(be compute.Backend) qwen4StageTimer {
	if !Qwen4StageProfileEnabled() {
		return qwen4StageTimer{}
	}
	var syncer compute.Inkling2ExpertPtrDevice
	if be != nil {
		if s, ok := be.(compute.Inkling2ExpertPtrDevice); ok {
			syncer = s
			_ = syncer.Ink2StreamSync()
		}
	}
	return qwen4StageTimer{
		active: true,
		syncer: syncer,
		last:   time.Now(),
	}
}

func (st *qwen4StageTimer) lap() int64 {
	if st.syncer != nil {
		_ = st.syncer.Ink2StreamSync()
	}
	now := time.Now()
	d := now.Sub(st.last).Nanoseconds()
	st.last = now
	if d < 0 {
		return 0
	}
	return d
}

func (st *qwen4StageTimer) markMHC()       { st.mhc += st.lap() }
func (st *qwen4StageTimer) markGDN()       { st.gdn += st.lap() }
func (st *qwen4StageTimer) markQSA()       { st.qsa += st.lap() }
func (st *qwen4StageTimer) markSharedMoE() { st.shared += st.lap() }
func (st *qwen4StageTimer) markRoutedMoE() { st.routed += st.lap() }
func (st *qwen4StageTimer) markLMHead()    { st.lmHead += st.lap() }
func (st *qwen4StageTimer) markOther()     { st.other += st.lap() }

func (st *qwen4StageTimer) finish(batchSize int) {
	if !st.active {
		return
	}
	st.other += st.lap()
	steps := globalQwen4StageProfile.steps.Add(1)
	globalQwen4StageProfile.batchSize.Store(int64(batchSize))
	globalQwen4StageProfile.mhcNS.Add(st.mhc)
	globalQwen4StageProfile.gdnNS.Add(st.gdn)
	globalQwen4StageProfile.qsaNS.Add(st.qsa)
	globalQwen4StageProfile.sharedMoENS.Add(st.shared)
	globalQwen4StageProfile.routedMoENS.Add(st.routed)
	globalQwen4StageProfile.lmHeadNS.Add(st.lmHead)
	globalQwen4StageProfile.otherNS.Add(st.other)

	every := qwen4StageProfileEmitEvery.Load()
	if every <= 0 {
		every = 32
	}
	if steps%every == 0 {
		if raw, err := FormatQwen4StageProfileJSON(); err == nil {
			globalQwen4StageProfile.emitMu.Lock()
			w := globalQwen4StageProfile.emitWriter
			if w == nil {
				w = os.Stderr
			}
			_, _ = fmt.Fprintf(w, "qwen4_stage_profile %s\n", raw)
			globalQwen4StageProfile.emitMu.Unlock()
		}
	}
}
