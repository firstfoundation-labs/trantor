package compute

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
	"firstfoundation.si/trantor/internal/compute/graphswap"
)

const (
	DefaultTIRGraphSwapRegion = "tir_rmsnorm"
	DefaultTIRGraphSwapProbe  = "tier_c1_ragged"
)

var tirGraphSwapEpoch atomic.Uint64

func TIRGraphSwapGeneration() uint64 {
	return tirGraphSwapEpoch.Load()
}

func BumpTIRGraphSwapGeneration() uint64 {
	return tirGraphSwapEpoch.Add(1)
}

func TIREffectiveGraphEpoch() uint64 {
	return CUDAHotReloadGraphGeneration() + tirGraphSwapEpoch.Load()
}

var (
	ErrTIRGraphSwapInvalidModule   = errors.New("compute: tir graphswap module image or entry is empty")
	ErrTIRGraphSwapModuleNotLoaded = errors.New("compute: tir graphswap module handle is not loaded")
	ErrTIRGraphSwapNoShadowOp      = errors.New("compute: tir graphswap shadow bank has no enabled module")
	ErrTIRGraphSwapNoIncumbent     = errors.New("compute: tir contract turn artifact has no winning incumbent trial")
)

type TIRGraphSwapDriverConfig struct {
	ProbeCfg         TIRTurnProbeConfig
	DefaultDtype     TIRRowDtype
	DefaultArch      string
	AutoSignalFences bool
	OnLaunch         func(bucket, bank int, ops []graphswap.ResolvedOp, stream graphswap.StreamHandle) error
}

type tirLoadedModule struct {
	handle  graphswap.ModuleHandle
	fn      uintptr
	entry   string
	image   []byte
	threads uint32
	dynSmem uint32
}

type TIRGraphSwapDriver struct {
	mu               sync.Mutex
	probeCfg         TIRTurnProbeConfig
	defaultDtype     TIRRowDtype
	defaultArch      string
	autoSignalFences bool
	onLaunch         func(bucket, bank int, ops []graphswap.ResolvedOp, stream graphswap.StreamHandle) error

	nextMod       graphswap.ModuleHandle
	modules       map[graphswap.ModuleHandle]*tirLoadedModule
	funcToMod     map[uintptr]graphswap.ModuleHandle
	unloadedCount int

	banks    map[int]map[int][]graphswap.ResolvedOp
	launches map[int]int

	nextFence graphswap.FenceHandle
	fences    map[graphswap.FenceHandle]bool

	pendingArtifact *TIRContractTurnArtifact
	lastReport      *TIRContractTurnArtifact
	lastReceipt     *TIRDeviceProbeReceipt
}

var _ graphswap.Driver = (*TIRGraphSwapDriver)(nil)

func NewTIRGraphSwapDriver(cfg TIRGraphSwapDriverConfig) *TIRGraphSwapDriver {
	dtype := cfg.DefaultDtype
	if dtype == "" {
		dtype = cfg.ProbeCfg.DefaultDtype
	}
	if dtype == "" {
		dtype = TIRRowDtypeBF16
	}
	arch := strings.TrimSpace(cfg.DefaultArch)
	if arch == "" {
		arch = "sm_120"
	}
	return &TIRGraphSwapDriver{
		probeCfg:         cfg.ProbeCfg,
		defaultDtype:     dtype,
		defaultArch:      arch,
		autoSignalFences: cfg.AutoSignalFences,
		onLaunch:         cfg.OnLaunch,
		modules:          make(map[graphswap.ModuleHandle]*tirLoadedModule),
		funcToMod:        make(map[uintptr]graphswap.ModuleHandle),
		banks:            make(map[int]map[int][]graphswap.ResolvedOp),
		launches:         make(map[int]int),
		fences:           make(map[graphswap.FenceHandle]bool),
	}
}

func (d *TIRGraphSwapDriver) SetPendingArtifact(art *TIRContractTurnArtifact) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if art == nil {
		d.pendingArtifact = nil
		return
	}
	cp := *art
	d.pendingArtifact = &cp
}

func (d *TIRGraphSwapDriver) LastDeviceReport() *TIRContractTurnArtifact {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.lastReport == nil {
		return nil
	}
	cp := *d.lastReport
	return &cp
}

func (d *TIRGraphSwapDriver) LastProbeReceipt() *TIRDeviceProbeReceipt {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.lastReceipt == nil {
		return nil
	}
	cp := *d.lastReceipt
	return &cp
}

func (d *TIRGraphSwapDriver) LoadedModuleCount() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.modules)
}

func (d *TIRGraphSwapDriver) UnloadedModuleCount() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.unloadedCount
}

func (d *TIRGraphSwapDriver) LaunchCount(bank int) int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.launches[bank]
}

func (d *TIRGraphSwapDriver) ActiveBankOps(bucket, bank int) []graphswap.ResolvedOp {
	d.mu.Lock()
	defer d.mu.Unlock()
	return slices.Clone(d.banks[bank][bucket])
}

func (d *TIRGraphSwapDriver) SignalFence(h graphswap.FenceHandle) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if _, ok := d.fences[h]; ok {
		d.fences[h] = true
	}
}

func (d *TIRGraphSwapDriver) SignalAllFences() {
	d.mu.Lock()
	defer d.mu.Unlock()
	for h := range d.fences {
		d.fences[h] = true
	}
}

func (d *TIRGraphSwapDriver) LoadModule(image []byte, entry string, threads, dynSmem uint32) (graphswap.ModuleHandle, uintptr, error) {
	entry = strings.TrimSpace(entry)
	if len(image) == 0 || entry == "" {
		return 0, 0, ErrTIRGraphSwapInvalidModule
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.nextMod++
	h := d.nextMod
	fn := uintptr(h) << 4
	d.modules[h] = &tirLoadedModule{
		handle:  h,
		fn:      fn,
		entry:   entry,
		image:   append([]byte(nil), image...),
		threads: threads,
		dynSmem: dynSmem,
	}
	d.funcToMod[fn] = h
	return h, fn, nil
}

func (d *TIRGraphSwapDriver) UnloadModule(h graphswap.ModuleHandle) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	mod, ok := d.modules[h]
	if !ok {
		return fmt.Errorf("%w: handle=%d", ErrTIRGraphSwapModuleNotLoaded, h)
	}
	delete(d.funcToMod, mod.fn)
	delete(d.modules, h)
	d.unloadedCount++
	tirGraphSwapEpoch.Add(1)
	return nil
}

func (d *TIRGraphSwapDriver) CloneBank(bucket, from, to int) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.banks[to] == nil {
		d.banks[to] = make(map[int][]graphswap.ResolvedOp)
	}
	d.banks[to][bucket] = slices.Clone(d.banks[from][bucket])
	return nil
}

func (d *TIRGraphSwapDriver) ApplyShadow(bucket, bank int, ops []graphswap.ResolvedOp) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.applyShadowLocked(bucket, bank, ops)
}

// applyShadowLocked also serves read-modify-write operations on a single
// slot. The caller holds d.mu across the snapshot and the replacement.
func (d *TIRGraphSwapDriver) applyShadowLocked(bucket, bank int, ops []graphswap.ResolvedOp) error {
	for _, op := range ops {
		if !op.Enable {
			continue
		}
		if _, ok := d.funcToMod[op.Func]; !ok {
			return fmt.Errorf("%w: func=0x%x", ErrTIRGraphSwapModuleNotLoaded, op.Func)
		}
	}
	if d.banks[bank] == nil {
		d.banks[bank] = make(map[int][]graphswap.ResolvedOp)
	}
	d.banks[bank][bucket] = slices.Clone(ops)
	tirGraphSwapEpoch.Add(1)
	return nil
}

func (d *TIRGraphSwapDriver) ProbeShadow(ctx context.Context, bank int, probes []string, maxKL float64) (graphswap.Parity, graphswap.Metrics, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return graphswap.Parity{}, graphswap.Metrics{}, err
		}
	} else {
		ctx = context.Background()
	}

	d.mu.Lock()
	mod := d.findEnabledShadowModuleLocked(bank)
	pendingArt := d.pendingArtifact
	baseCfg := d.probeCfg
	defaultDtype := d.defaultDtype
	d.mu.Unlock()

	if mod == nil {
		return graphswap.Parity{}, graphswap.Metrics{}, fmt.Errorf("%w: bank=%d", ErrTIRGraphSwapNoShadowOp, bank)
	}

	cfg := baseCfg
	if cfg.DefaultDtype == "" {
		cfg.DefaultDtype = defaultDtype
	}
	if cfg.MaxRegs <= 0 {
		cfg.MaxRegs = DefaultTIRProbeMaxRegs
	}
	if cfg.MaxSharedBytes <= 0 {
		cfg.MaxSharedBytes = DefaultTIRProbeMaxSharedBytes
	}
	if cfg.Epsilon <= 0 {
		if pendingArt != nil {
			cfg.Epsilon = inferContractTurnEpsilon(*pendingArt)
		}
		if cfg.Epsilon <= 0 {
			cfg.Epsilon = DefaultTIRProbeEps
		}
	}

	var latMu sync.Mutex
	var latenciesUS []float64
	recordLatency := func(elapsed time.Duration) {
		if elapsed <= 0 {
			return
		}
		latMu.Lock()
		latenciesUS = append(latenciesUS, float64(elapsed)/float64(time.Microsecond))
		latMu.Unlock()
	}

	origFactory := cfg.CanaryRunnerFactory
	origExec := cfg.RowExecutor
	if origExec == nil && origFactory == nil {
		return graphswap.Parity{}, graphswap.Metrics{}, ErrTIRRowExecutorMissing
	}
	if origExec == nil && origFactory != nil {
		origExec = func(binding TIRRowKernelBinding, gammaU16, xU16 []uint16, rows, hidden int, _ float32) ([]uint16, error) {
			runner := origFactory(binding, TIRTurnKey{Width: hidden, Threads: int(mod.threads)}, TIRRowTrialArtifact{
				Entry: binding.Entry,
				Dtype: binding.Dtype,
			})
			gammaF32 := decodeTIRRowToFloat32Slice(binding.Dtype, gammaU16)
			xF32 := decodeTIRRowToFloat32Slice(binding.Dtype, xU16)
			outF32, _, err := runner(ctx, cfg.Canary.StreamA, rows, hidden, gammaF32, xF32)
			if err != nil {
				return nil, err
			}
			return encodeFloat32SliceToTIRRow(binding.Dtype, outF32), nil
		}
	}
	cfg.RowExecutor = origExec

	cfg.CanaryRunnerFactory = func(binding TIRRowKernelBinding, key TIRTurnKey, trial TIRRowTrialArtifact) SlotCanaryRunner {
		var inner SlotCanaryRunner
		if origFactory != nil {
			inner = origFactory(binding, key, trial)
		} else {
			inner = MakeTIRRowCanaryRunner(binding, origExec, cfg.Epsilon)
		}
		return func(rctx context.Context, streamID int, T, H int, gamma, x []float32) ([]float32, time.Duration, error) {
			y, elapsed, err := inner(rctx, streamID, T, H, gamma, x)
			if err == nil {
				recordLatency(elapsed)
			}
			return y, elapsed, err
		}
	}

	cfg.CubinResolver = func(_ context.Context, _ TIRTurnKey, trial TIRRowTrialArtifact) ([]byte, TIRRowDtype, error) {
		dtype := trial.Dtype
		if dtype == "" {
			dtype = cfg.DefaultDtype
		}
		return append([]byte(nil), mod.image...), dtype, nil
	}

	var devReceipt *TIRDeviceProbeReceipt
	var devReport *TIRContractTurnArtifact

	if pendingArt != nil {
		res, err := ExecuteTIRContractTurnDeviceProbe(ctx, *pendingArt, cfg)
		if err != nil {
			return graphswap.Parity{}, graphswap.Metrics{}, err
		}
		resCopy := res
		devReport = &resCopy
		devReceipt = extractPrimaryDeviceReceipt(res)
		if devReceipt == nil {
			return graphswap.Parity{}, graphswap.Metrics{}, ErrTIRNoDeviceCandidates
		}
	} else {
		rec, err := probeShadowModuleDirect(ctx, mod, cfg)
		if err != nil {
			return graphswap.Parity{}, graphswap.Metrics{}, err
		}
		devReceipt = &rec
	}

	d.mu.Lock()
	d.lastReport = devReport
	receiptCopy := *devReceipt
	d.lastReceipt = &receiptCopy
	d.mu.Unlock()

	latMu.Lock()
	samples := slices.Clone(latenciesUS)
	latMu.Unlock()

	metrics := computeGraphSwapMetrics(samples, devReceipt.DurationNS)
	parity, err := buildGraphSwapCheck(*devReceipt, probes, maxKL)
	if err != nil {
		return parity, metrics, err
	}
	return parity, metrics, nil
}

func (d *TIRGraphSwapDriver) LaunchBank(bucket, bank int, stream graphswap.StreamHandle) error {
	d.mu.Lock()
	d.launches[bank]++
	ops := slices.Clone(d.banks[bank][bucket])
	onLaunch := d.onLaunch
	d.mu.Unlock()
	if onLaunch != nil {
		return onLaunch(bucket, bank, ops, stream)
	}
	return nil
}

func (d *TIRGraphSwapDriver) RecordFence(graphswap.StreamHandle) (graphswap.FenceHandle, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.nextFence++
	h := d.nextFence
	d.fences[h] = d.autoSignalFences
	return h, nil
}

func (d *TIRGraphSwapDriver) FenceDone(h graphswap.FenceHandle) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.fences[h]
}

func (d *TIRGraphSwapDriver) DestroyFence(h graphswap.FenceHandle) {
	d.mu.Lock()
	defer d.mu.Unlock()
	delete(d.fences, h)
}

func (d *TIRGraphSwapDriver) findEnabledShadowModuleLocked(bank int) *tirLoadedModule {
	buckets := d.banks[bank]
	if len(buckets) == 0 {
		return nil
	}
	keys := make([]int, 0, len(buckets))
	for b := range buckets {
		keys = append(keys, b)
	}
	slices.Sort(keys)
	for _, b := range keys {
		for _, op := range buckets[b] {
			if !op.Enable {
				continue
			}
			if h, ok := d.funcToMod[op.Func]; ok {
				if mod, exists := d.modules[h]; exists {
					return mod
				}
			}
		}
	}
	return nil
}

func probeShadowModuleDirect(ctx context.Context, mod *tirLoadedModule, cfg TIRTurnProbeConfig) (TIRDeviceProbeReceipt, error) {
	dtype := cfg.DefaultDtype
	if dtype == "" {
		dtype = TIRRowDtypeBF16
	}
	binding, err := BindTIRRowKernel3Ptr(mod.image, mod.entry, dtype, cfg.MaxRegs, cfg.MaxSharedBytes)
	if err != nil {
		return TIRDeviceProbeReceipt{}, err
	}
	hidden := cfg.Canary.HiddenDim
	if hidden <= 0 {
		hidden = 128
	}
	parityRows := cfg.ParityRows
	if parityRows <= 0 {
		parityRows = 4
	}
	tol := cfg.ParityTolerance
	if tol <= 0 {
		tol = DefaultTierC1MaxRelL2
	}
	key := TIRTurnKey{Width: hidden, Threads: int(mod.threads)}

	start := time.Now()
	gammaF32, xF32 := makeRaggedOutlierInputs(parityRows, hidden)
	gammaU16 := encodeFloat32SliceToTIRRow(binding.Dtype, gammaF32)
	xU16 := encodeFloat32SliceToTIRRow(binding.Dtype, xF32)
	parityRep, parityErr := RunTIRRowParityHarness(binding, cfg.RowExecutor, gammaU16, xU16, parityRows, hidden, cfg.Epsilon, tol)

	c1Cfg := cfg.Canary
	if c1Cfg.HiddenDim <= 0 {
		c1Cfg.HiddenDim = hidden
	}
	if len(c1Cfg.Shapes) == 0 {
		c1Cfg.Shapes = DefaultTierC1Shapes
	}
	if c1Cfg.MaxRelL2 <= 0 {
		c1Cfg.MaxRelL2 = tol
	}

	refFn := MakeTIRRowCPUCanaryRunner(binding.Dtype, cfg.Epsilon)
	candFn := cfg.CanaryRunnerFactory(binding, key, TIRRowTrialArtifact{
		Entry: binding.Entry,
		Dtype: binding.Dtype,
	})

	var c1Rep TierC1Report
	var c1Err error
	if parityErr == nil {
		c1Rep, c1Err = RunTierC1MicroCanary(ctx, c1Cfg, refFn, candFn)
	}
	elapsed := time.Since(start)
	if elapsed <= 0 {
		elapsed = time.Nanosecond
	}

	rec := TIRDeviceProbeReceipt{
		Key:         key,
		Entry:       binding.Entry,
		Dtype:       binding.Dtype,
		CubinSHA256: formatSHA256(mod.image),
		StageBAudit: &TIRStageBAuditSummary{
			Entry:       binding.Audit.Entry,
			SMArch:      binding.Audit.SMArch,
			Registers:   binding.Audit.RegCount,
			SharedBytes: binding.Audit.SharedBytes,
			Passed:      binding.Audit.Passed,
		},
		Parity:     &parityRep,
		DurationNS: elapsed.Nanoseconds(),
	}
	if parityErr == nil {
		rec.TierC1 = &c1Rep
	}
	evalErr := parityErr
	if evalErr == nil {
		evalErr = c1Err
	}
	if evalErr != nil {
		rec.Status = "device_failed"
		rec.Passed = false
		rec.FailureReason = evalErr.Error()
		if !isTIRNumericalOrCanaryFailure(evalErr) {
			return rec, evalErr
		}
	} else {
		rec.Status = "device_passed"
		rec.Passed = true
	}
	return rec, nil
}

func extractPrimaryDeviceReceipt(res TIRContractTurnArtifact) *TIRDeviceProbeReceipt {
	if res.Incumbent != nil && res.Incumbent.Device != nil {
		cp := *res.Incumbent.Device
		return &cp
	}
	for i := len(res.Observations) - 1; i >= 0; i-- {
		if res.Observations[i].Device != nil && res.Observations[i].Device.Status != "skipped_cpu_rejected" {
			cp := *res.Observations[i].Device
			return &cp
		}
	}
	return nil
}

func computeGraphSwapMetrics(samplesUS []float64, fallbackNS int64) graphswap.Metrics {
	if len(samplesUS) == 0 {
		if fallbackNS <= 0 {
			return graphswap.Metrics{}
		}
		us := float64(fallbackNS) / 1000.0
		return graphswap.Metrics{P50Micros: us, P95Micros: us}
	}
	slices.Sort(samplesUS)
	return graphswap.Metrics{
		P50Micros: nearestRankPercentile(samplesUS, 0.50),
		P95Micros: nearestRankPercentile(samplesUS, 0.95),
	}
}

func nearestRankPercentile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(q*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func buildGraphSwapCheck(rec TIRDeviceProbeReceipt, probes []string, maxKL float64) (graphswap.Parity, error) {
	total := len(probes)
	if total == 0 {
		total = 1
	}
	matched := 0
	nonFinite := 0
	maxRelL2 := 0.0

	if rec.Parity != nil {
		nonFinite += rec.Parity.NonFiniteCount
		if math.IsNaN(rec.Parity.RelL2) || math.IsInf(rec.Parity.RelL2, 0) || rec.Parity.RelL2 > maxRelL2 {
			maxRelL2 = rec.Parity.RelL2
		}
	}
	if rec.TierC1 != nil && len(rec.TierC1.Shapes) > 0 {
		total = len(rec.TierC1.Shapes)
		for _, s := range rec.TierC1.Shapes {
			nonFinite += s.NonFiniteCount
			if s.Passed {
				matched++
			}
		}
		if math.IsNaN(rec.TierC1.MaxRelL2) || math.IsInf(rec.TierC1.MaxRelL2, 0) || rec.TierC1.MaxRelL2 > maxRelL2 {
			maxRelL2 = rec.TierC1.MaxRelL2
		}
	} else if rec.Passed {
		matched = total
	}

	if nonFinite > 0 || math.IsNaN(maxRelL2) || math.IsInf(maxRelL2, 0) {
		p := graphswap.Parity{
			GreedyTokensMatched: 0,
			GreedyTokensTotal:   total,
			MaxKL:               math.NaN(),
		}
		return p, fmt.Errorf("%w: %s", ErrCanaryNonFinite, rec.FailureReason)
	}

	p := graphswap.Parity{
		GreedyTokensMatched: matched,
		GreedyTokensTotal:   total,
		MaxKL:               maxRelL2,
	}

	if rec.TierC1 != nil && (!rec.TierC1.AuditRAPassed || !rec.TierC1.AuditRCPassed) {
		return p, fmt.Errorf("compute: shadow Tier-C1 audit failed: %s", rec.FailureReason)
	}

	if !rec.Passed {
		if maxKL > 0 && p.MaxKL > maxKL {
			return p, nil
		}
		return p, fmt.Errorf("%w: %s", ErrCanaryRelL2Exceeded, rec.FailureReason)
	}
	return p, nil
}

func inferContractTurnEpsilon(rep TIRContractTurnArtifact) float32 {
	if len(rep.Plan) == 0 {
		return 0
	}
	var planMeta struct {
		Contract struct {
			Epsilon float64 `json:"epsilon"`
		} `json:"contract"`
	}
	if json.Unmarshal(rep.Plan, &planMeta) == nil && planMeta.Contract.Epsilon > 0 {
		return float32(planMeta.Contract.Epsilon)
	}
	return 0
}

type TIRGraphSwapControllerConfig struct {
	Region         string
	Layer          int32
	SubSlot        uint32
	Buckets        []int
	Stream         graphswap.StreamHandle
	Baseline       graphswap.Metrics
	Policy         graphswap.StagePolicy
	MaxRegs        uint32
	MaxSharedBytes uint64
	Probes         []string
	Driver         *TIRGraphSwapDriver
	ProbeCfg       TIRTurnProbeConfig
}

type TIRGraphSwapPromotion struct {
	Generation   uint64
	Bank         int
	Digest       string
	Entry        string
	Parity       graphswap.Parity
	Metrics      graphswap.Metrics
	DeviceReport *TIRContractTurnArtifact
}

type TIRGraphSwapController struct {
	mgr            *graphswap.Manager
	driver         *TIRGraphSwapDriver
	region         string
	layer          int32
	subSlot        uint32
	maxRegs        uint32
	maxSharedBytes uint64
	probes         []string
	policy         graphswap.StagePolicy
}

func NewTIRGraphSwapController(cfg TIRGraphSwapControllerConfig) *TIRGraphSwapController {
	region := strings.TrimSpace(cfg.Region)
	if region == "" {
		region = DefaultTIRGraphSwapRegion
	}
	layer := cfg.Layer
	if layer == 0 {
		layer = -1
	}
	buckets := cfg.Buckets
	if len(buckets) == 0 {
		buckets = []int{1}
	}
	maxRegs := cfg.MaxRegs
	if maxRegs == 0 {
		maxRegs = DefaultTIRProbeMaxRegs
	}
	maxShared := cfg.MaxSharedBytes
	if maxShared == 0 {
		maxShared = DefaultTIRProbeMaxSharedBytes
	}
	probes := slices.Clone(cfg.Probes)
	if len(probes) == 0 {
		probes = []string{DefaultTIRGraphSwapProbe}
	}
	policy := cfg.Policy
	if policy.MaxKL == 0 {
		policy.MaxKL = DefaultTierC1MaxRelL2
	}
	driver := cfg.Driver
	if driver == nil {
		probeCfg := cfg.ProbeCfg
		if probeCfg.MaxRegs <= 0 {
			probeCfg.MaxRegs = int(maxRegs)
		}
		if probeCfg.MaxSharedBytes <= 0 {
			probeCfg.MaxSharedBytes = int(maxShared)
		}
		driver = NewTIRGraphSwapDriver(TIRGraphSwapDriverConfig{
			ProbeCfg: probeCfg,
		})
	}
	mgr := graphswap.New(driver, map[string]uint32{region: 1}, buckets, cfg.Stream, cfg.Baseline)
	return &TIRGraphSwapController{
		mgr:            mgr,
		driver:         driver,
		region:         region,
		layer:          layer,
		subSlot:        cfg.SubSlot,
		maxRegs:        maxRegs,
		maxSharedBytes: maxShared,
		probes:         probes,
		policy:         policy,
	}
}

func (c *TIRGraphSwapController) Manager() *graphswap.Manager { return c.mgr }
func (c *TIRGraphSwapController) Driver() *TIRGraphSwapDriver { return c.driver }
func (c *TIRGraphSwapController) Active() graphswap.Epoch     { return c.mgr.Active() }
func (c *TIRGraphSwapController) Launch(bucket int) (uint64, error) {
	return c.mgr.Launch(bucket)
}
func (c *TIRGraphSwapController) Rollback() (uint64, error) {
	return c.mgr.Rollback()
}
func (c *TIRGraphSwapController) Reap() {
	c.mgr.Reap()
}

func (c *TIRGraphSwapController) Stager() graphswap.Stager {
	return graphswap.Stager{
		M: c.mgr,
		Slots: map[string]graphswap.SlotMapping{
			c.region: {
				Region:         c.region,
				Layer:          c.layer,
				SubSlot:        c.subSlot,
				ABI:            cubinelf.ABIProfileRow3Ptr,
				MaxRegs:        c.maxRegs,
				MaxSharedBytes: c.maxSharedBytes,
				Grid:           [3]uint32{1, 1, 1},
				Block:          [3]uint32{256, 1, 1},
				InRoute:        graphswap.RouteRegionIn,
				OutRoute:       graphswap.RouteRegionOut,
			},
		},
		Probes: slices.Clone(c.probes),
		Policy: c.policy,
	}
}

func (c *TIRGraphSwapController) StageContractTurn(ctx context.Context, artifact TIRContractTurnArtifact, cubin []byte) (*graphswap.Staged, *TIRContractTurnArtifact, error) {
	inc := selectContractTurnIncumbent(artifact)
	if inc == nil || inc.Trial == nil || strings.TrimSpace(inc.Trial.Entry) == "" {
		return nil, nil, ErrTIRGraphSwapNoIncumbent
	}
	incOnly := artifact
	incCopy := *inc
	incOnly.Incumbent = &incCopy
	incOnly.Observations = []TIRContractProbeReading{incCopy}

	threads := incCopy.Schedule.Threads
	if threads <= 0 {
		threads = 256
	}
	op := graphswap.PatchOp{
		Region:         c.region,
		Layer:          c.layer,
		SubSlot:        c.subSlot,
		Enable:         true,
		Image:          cubin,
		Entry:          strings.TrimSpace(incCopy.Trial.Entry),
		ABI:            cubinelf.ABIProfileRow3Ptr,
		MaxRegs:        c.maxRegs,
		MaxSharedBytes: c.maxSharedBytes,
		Grid:           [3]uint32{1, 1, 1},
		Block:          [3]uint32{uint32(threads), 1, 1},
		InRoute:        graphswap.RouteRegionIn,
		OutRoute:       graphswap.RouteRegionOut,
	}

	c.driver.SetPendingArtifact(&incOnly)
	defer c.driver.SetPendingArtifact(nil)

	staged, err := c.mgr.StageWithPolicy(ctx, []graphswap.PatchOp{op}, c.probes, c.policy)
	return staged, c.driver.LastDeviceReport(), err
}

func (c *TIRGraphSwapController) PromoteContractTurn(ctx context.Context, artifact TIRContractTurnArtifact, cubin []byte) (TIRGraphSwapPromotion, error) {
	inc := selectContractTurnIncumbent(artifact)
	if inc == nil || inc.Trial == nil || strings.TrimSpace(inc.Trial.Entry) == "" {
		return TIRGraphSwapPromotion{}, ErrTIRGraphSwapNoIncumbent
	}
	staged, rep, err := c.StageContractTurn(ctx, artifact, cubin)
	if err != nil {
		return TIRGraphSwapPromotion{}, err
	}
	gen, err := staged.Activate()
	if err != nil {
		staged.Discard()
		return TIRGraphSwapPromotion{}, err
	}
	active := c.mgr.Active()
	return TIRGraphSwapPromotion{
		Generation:   gen,
		Bank:         active.Bank,
		Digest:       active.Digest,
		Entry:        strings.TrimSpace(inc.Trial.Entry),
		Parity:       staged.Parity(),
		Metrics:      staged.Metrics(),
		DeviceReport: rep,
	}, nil
}

func selectContractTurnIncumbent(artifact TIRContractTurnArtifact) *TIRContractProbeReading {
	if artifact.Incumbent != nil && artifact.Incumbent.Trial != nil && strings.TrimSpace(artifact.Incumbent.Trial.Entry) != "" {
		cp := *artifact.Incumbent
		return &cp
	}
	for i := len(artifact.Observations) - 1; i >= 0; i-- {
		obs := artifact.Observations[i]
		if obs.Passed && obs.Trial != nil && obs.Trial.CPU.Passed && strings.TrimSpace(obs.Trial.Entry) != "" {
			cp := obs
			return &cp
		}
	}
	return nil
}
