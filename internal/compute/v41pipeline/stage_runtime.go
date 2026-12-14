package v41pipeline

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"time"
)

type RunnerIdentity struct {
	ModelSHA256  [32]byte
	QuantID      string
	EngramDigest [32]byte
	NumLayers    int
	HiddenDim    int
	MHCStreams   int
}

func RunnerIdentityFromPlan(plan PipelineStagePlan) RunnerIdentity {
	return RunnerIdentity{
		ModelSHA256:  plan.ModelSHA256,
		QuantID:      plan.QuantID,
		EngramDigest: plan.EngramDigest,
		NumLayers:    plan.NumLayers,
		HiddenDim:    plan.HiddenDim,
		MHCStreams:   plan.MHCStreams,
	}
}

func (id RunnerIdentity) ValidateAgainstPlan(plan PipelineStagePlan, requireEngram bool) error {
	if id.ModelSHA256 == ([32]byte{}) || plan.ModelSHA256 == ([32]byte{}) {
		return fmt.Errorf("%w: empty model sha256", ErrHandshakeMismatch)
	}
	if id.ModelSHA256 != plan.ModelSHA256 {
		return fmt.Errorf("%w: runner model sha256 mismatch", ErrHandshakeMismatch)
	}
	if id.QuantID != plan.QuantID {
		return fmt.Errorf("%w: runner quant %q != plan %q", ErrHandshakeMismatch, id.QuantID, plan.QuantID)
	}
	if requireEngram {
		if id.EngramDigest == ([32]byte{}) {
			return fmt.Errorf("%w: runner reported empty engram digest", ErrMissingEngramShard)
		}
		if id.EngramDigest != plan.EngramDigest {
			return fmt.Errorf("%w: runner engram digest mismatch", ErrHandshakeMismatch)
		}
	}
	if id.NumLayers != plan.NumLayers || id.HiddenDim != plan.HiddenDim || id.MHCStreams != plan.MHCStreams {
		return fmt.Errorf("%w: runner shape (%d,%d,%d) != plan (%d,%d,%d)",
			ErrHandshakeMismatch, id.NumLayers, id.HiddenDim, id.MHCStreams,
			plan.NumLayers, plan.HiddenDim, plan.MHCStreams)
	}
	return nil
}

type MHCHiddenState struct {
	SeqID        uint64
	MicroBatchID uint32
	TokenPos     uint32
	NumTokens    uint32
	HiddenDim    int
	MHCStreams   int
	Data         []float32
	TokenIDs     []int32
	CarryPre     []float32
	KVSync       []KVSyncBlock
}

func (s *MHCHiddenState) Stream(streamIdx int) ([]float32, error) {
	if streamIdx < 0 || streamIdx >= s.MHCStreams {
		return nil, fmt.Errorf("%w: stream %d out of [0,%d)", ErrInvalidStageConfig, streamIdx, s.MHCStreams)
	}
	stride := int(s.NumTokens) * s.HiddenDim
	lo := streamIdx * stride
	hi := lo + stride
	if hi > len(s.Data) {
		return nil, fmt.Errorf("%w: state buffer len %d < stream end %d", ErrCorruptFrame, len(s.Data), hi)
	}
	return s.Data[lo:hi], nil
}

type LayerRunner interface {
	ConfigIdentity() RunnerIdentity
	RunEmbed(ctx context.Context, state *MHCHiddenState) error
	RunLayer(ctx context.Context, layerIdx int, hasEngram bool, state *MHCHiddenState) error
	RunHead(ctx context.Context, state *MHCHiddenState) error
}

// SliceRunner is an optional fast-path interface that a LayerRunner may
// implement to execute an entire stage slice (e.g. on GPU with a single H2D/D2H
// transfer across [StartLayer, EndLayer)). Returning handled=false falls back
// to the default RunEmbed / RunLayer / RunHead loop.
type SliceRunner interface {
	RunStageSlice(ctx context.Context, slice StageSlice, state *MHCHiddenState) (layersExecuted int, handled bool, err error)
}

type StageRuntimeOptions struct {
	RequireEngram    bool
	QueueDepth       int
	HandshakeTimeout time.Duration
}

type StageRuntimeStats struct {
	StageIndex       int
	PacketsProcessed uint64
	TokensProcessed  uint64
	LayersExecuted   uint64
	ComputeNanos     uint64
	Errors           uint64
}

type StageRuntime struct {
	plan          PipelineStagePlan
	slice         StageSlice
	runner        LayerRunner
	requireEngram bool
	queueDepth    int
	handshakeTO   time.Duration
	engramLayers  map[int]bool

	packets atomic.Uint64
	tokens  atomic.Uint64
	layers  atomic.Uint64
	nanos   atomic.Uint64
	errs    atomic.Uint64
}

func NewStageRuntime(plan PipelineStagePlan, stageIndex int, runner LayerRunner, opts StageRuntimeOptions) (*StageRuntime, error) {
	if stageIndex < 0 || stageIndex >= len(plan.Stages) {
		return nil, fmt.Errorf("%w: stage index %d out of [0,%d)", ErrInvalidStageConfig, stageIndex, len(plan.Stages))
	}
	if runner == nil {
		return nil, fmt.Errorf("%w: nil LayerRunner", ErrInvalidStageConfig)
	}
	if err := runner.ConfigIdentity().ValidateAgainstPlan(plan, opts.RequireEngram); err != nil {
		return nil, err
	}
	slice := plan.Stages[stageIndex]
	engramSet := make(map[int]bool, len(slice.EngramLayers))
	for _, l := range slice.EngramLayers {
		engramSet[l] = true
	}
	qd := opts.QueueDepth
	if qd < 1 {
		qd = 4
	}
	to := opts.HandshakeTimeout
	if to <= 0 {
		to = 5 * time.Second
	}
	return &StageRuntime{
		plan:          plan,
		slice:         slice,
		runner:        runner,
		requireEngram: opts.RequireEngram,
		queueDepth:    qd,
		handshakeTO:   to,
		engramLayers:  engramSet,
	}, nil
}

func (sr *StageRuntime) Slice() StageSlice {
	return sr.slice
}

func (sr *StageRuntime) Plan() PipelineStagePlan {
	return sr.plan
}

func (sr *StageRuntime) ExecutePacket(ctx context.Context, slice StageSlice, in *ActivationPacket, out []float32) error {
	if in == nil {
		sr.errs.Add(1)
		return fmt.Errorf("%w: nil activation packet", ErrCorruptFrame)
	}
	elemCount := in.ElemCount()
	if elemCount != len(out) || int(in.HiddenDim) != sr.plan.HiddenDim || int(in.MHCStreams) != sr.plan.MHCStreams {
		sr.errs.Add(1)
		return fmt.Errorf("%w: packet shape (%dx%dx%d) != stage (%dx%d)",
			ErrCorruptFrame, in.NumTokens, in.HiddenDim, in.MHCStreams, sr.plan.HiddenDim, sr.plan.MHCStreams)
	}
	copy(out, in.Data[:elemCount])
	state := MHCHiddenState{
		SeqID:        in.SeqID,
		MicroBatchID: in.MicroBatchID,
		TokenPos:     in.TokenPos,
		NumTokens:    in.NumTokens,
		HiddenDim:    int(in.HiddenDim),
		MHCStreams:   int(in.MHCStreams),
		Data:         out,
		TokenIDs:     in.TokenIDs,
		CarryPre:     in.CarryPre,
		KVSync:       in.KVSync,
	}

	start := time.Now()
	handledSlice := false
	if sliceRunner, ok := sr.runner.(SliceRunner); ok {
		nLayers, handled, err := sliceRunner.RunStageSlice(ctx, slice, &state)
		if err != nil {
			sr.errs.Add(1)
			return err
		}
		if handled {
			handledSlice = true
			if nLayers > 0 {
				sr.layers.Add(uint64(nLayers))
			}
		}
	}
	if !handledSlice {
		if slice.HasEmbed {
			if err := sr.runner.RunEmbed(ctx, &state); err != nil {
				sr.errs.Add(1)
				return err
			}
		}
		for l := slice.StartLayer; l < slice.EndLayer; l++ {
			if err := sr.runner.RunLayer(ctx, l, sr.engramLayers[l], &state); err != nil {
				sr.errs.Add(1)
				return err
			}
			sr.layers.Add(1)
		}
		if slice.HasHead {
			if err := sr.runner.RunHead(ctx, &state); err != nil {
				sr.errs.Add(1)
				return err
			}
		}
	}
	in.CarryPre = state.CarryPre
	in.KVSync = state.KVSync
	sr.nanos.Add(uint64(time.Since(start).Nanoseconds()))
	sr.packets.Add(1)
	sr.tokens.Add(uint64(in.NumTokens))
	return nil
}

func (sr *StageRuntime) RunWithTransports(ctx context.Context, upstream, downstream *StageTransport) error {
	elemCap := sr.plan.HiddenDim * sr.plan.MHCStreams
	if elemCap < 1 {
		elemCap = 1
	}
	worker := NewStageWorker(sr.slice, upstream, downstream, NewPacketPool(elemCap), sr.ExecutePacket, sr.queueDepth)
	return worker.Run(ctx)
}

func (sr *StageRuntime) ServeStage(ctx context.Context, ln net.Listener, downstreamAddr string) error {
	upSpec, err := LinkHandshakeSpec(sr.plan, sr.slice.StageIndex-1, sr.slice.StageIndex, sr.requireEngram)
	if err != nil {
		return err
	}
	downSpec, err := LinkHandshakeSpec(sr.plan, sr.slice.StageIndex, sr.slice.StageIndex+1, sr.requireEngram)
	if err != nil {
		return err
	}

	connectCtx, connectCancel := context.WithTimeout(ctx, sr.handshakeTO)
	defer connectCancel()

	var (
		up, down       *StageTransport
		upErr, downErr error
		connectWG      sync.WaitGroup
	)
	connectWG.Add(2)
	go func() {
		defer connectWG.Done()
		up, upErr = AcceptStageTransportContext(connectCtx, ln, upSpec, sr.handshakeTO)
		if upErr != nil {
			connectCancel()
		}
	}()
	go func() {
		defer connectWG.Done()
		down, downErr = DialStageTransportWithRetry(connectCtx, downstreamAddr, downSpec, DefaultDialRetryBackoff)
		if downErr != nil {
			connectCancel()
		}
	}()
	connectWG.Wait()

	if upErr != nil || downErr != nil {
		if up != nil {
			_ = up.Close()
		}
		if down != nil {
			_ = down.Close()
		}
		if errors.Is(upErr, ErrHandshakeMismatch) {
			return upErr
		}
		if errors.Is(downErr, ErrHandshakeMismatch) {
			return downErr
		}
		if upErr != nil {
			return upErr
		}
		return downErr
	}
	defer func() {
		_ = up.Close()
		_ = down.Close()
	}()
	return sr.RunWithTransports(ctx, up, down)
}

func (sr *StageRuntime) Stats() StageRuntimeStats {
	return StageRuntimeStats{
		StageIndex:       sr.slice.StageIndex,
		PacketsProcessed: sr.packets.Load(),
		TokensProcessed:  sr.tokens.Load(),
		LayersExecuted:   sr.layers.Load(),
		ComputeNanos:     sr.nanos.Load(),
		Errors:           sr.errs.Load(),
	}
}

type LoopbackRuntimeCluster struct {
	Coordinator *PipelineCoordinator
	Plan        PipelineStagePlan
	Runtimes    []*StageRuntime
	listeners   []net.Listener
	transports  []*StageTransport
	workerWG    sync.WaitGroup
	workerErrs  []error
	closeOnce   sync.Once
}

func StartLoopbackRuntimeCluster(ctx context.Context, plan PipelineStagePlan, runners []LayerRunner, opts StageRuntimeOptions) (*LoopbackRuntimeCluster, error) {
	pp := len(plan.Stages)
	if pp < 1 || len(runners) != pp {
		return nil, fmt.Errorf("%w: stages=%d runners=%d", ErrInvalidStageConfig, pp, len(runners))
	}
	runtimes := make([]*StageRuntime, pp)
	for s := 0; s < pp; s++ {
		rt, err := NewStageRuntime(plan, s, runners[s], opts)
		if err != nil {
			return nil, err
		}
		runtimes[s] = rt
	}
	return StartLoopbackRuntimeClusterWithStagePlans(ctx, plan, nil, runtimes, opts)
}

func StartLoopbackRuntimeClusterWithStagePlans(
	ctx context.Context,
	coordPlan PipelineStagePlan,
	stagePlans []PipelineStagePlan,
	runtimes []*StageRuntime,
	opts StageRuntimeOptions,
) (*LoopbackRuntimeCluster, error) {
	pp := len(coordPlan.Stages)
	if pp < 1 || len(runtimes) != pp {
		return nil, fmt.Errorf("%w: stages=%d runtimes=%d", ErrInvalidStageConfig, pp, len(runtimes))
	}
	if len(stagePlans) == 0 {
		stagePlans = make([]PipelineStagePlan, pp)
		for s := 0; s < pp; s++ {
			stagePlans[s] = runtimes[s].plan
		}
	} else if len(stagePlans) != pp {
		return nil, fmt.Errorf("%w: stages=%d stagePlans=%d", ErrInvalidStageConfig, pp, len(stagePlans))
	}

	to := opts.HandshakeTimeout
	if to <= 0 {
		to = 5 * time.Second
	}

	listeners := make([]net.Listener, pp+1)
	for i := 0; i <= pp; i++ {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			for j := 0; j < i; j++ {
				_ = listeners[j].Close()
			}
			return nil, err
		}
		listeners[i] = ln
	}

	upstreams := make([]*StageTransport, pp+1)
	downstreams := make([]*StageTransport, pp+1)
	acceptErrs := make([]error, pp+1)
	dialErrs := make([]error, pp+1)

	linkCtx, linkCancel := context.WithCancel(ctx)
	defer linkCancel()

	var linkWG sync.WaitGroup
	for i := 0; i <= pp; i++ {
		linkIdx := i
		senderStage := linkIdx - 1
		receiverStage := linkIdx

		senderPlan := coordPlan
		if senderStage >= 0 {
			senderPlan = stagePlans[senderStage]
		}
		receiverPlan := coordPlan
		if receiverStage < pp {
			receiverPlan = stagePlans[receiverStage]
		}

		dialSpec, err := LinkHandshakeSpec(senderPlan, senderStage, receiverStage, opts.RequireEngram)
		if err != nil {
			linkCancel()
			linkWG.Wait()
			for _, t := range upstreams {
				_ = t.Close()
			}
			for _, t := range downstreams {
				_ = t.Close()
			}
			for _, ln := range listeners {
				_ = ln.Close()
			}
			return nil, err
		}
		acceptSpec, err := LinkHandshakeSpec(receiverPlan, senderStage, receiverStage, opts.RequireEngram)
		if err != nil {
			linkCancel()
			linkWG.Wait()
			for _, t := range upstreams {
				_ = t.Close()
			}
			for _, t := range downstreams {
				_ = t.Close()
			}
			for _, ln := range listeners {
				_ = ln.Close()
			}
			return nil, err
		}

		linkWG.Add(2)
		go func() {
			defer linkWG.Done()
			t, err := AcceptStageTransportContext(linkCtx, listeners[linkIdx], acceptSpec, to)
			if err != nil {
				acceptErrs[linkIdx] = err
				linkCancel()
				return
			}
			upstreams[linkIdx] = t
		}()
		go func() {
			defer linkWG.Done()
			t, err := DialStageTransport(linkCtx, listeners[linkIdx].Addr().String(), dialSpec)
			if err != nil {
				dialErrs[linkIdx] = err
				linkCancel()
				return
			}
			downstreams[linkIdx] = t
		}()
	}
	linkWG.Wait()

	var firstHandshakeErr error
	var firstOtherErr error
	for i := 0; i <= pp; i++ {
		for _, err := range []error{acceptErrs[i], dialErrs[i]} {
			if err == nil {
				continue
			}
			if errors.Is(err, ErrHandshakeMismatch) && firstHandshakeErr == nil {
				firstHandshakeErr = err
			}
			if firstOtherErr == nil {
				firstOtherErr = err
			}
		}
	}
	if firstHandshakeErr != nil || firstOtherErr != nil {
		for _, t := range upstreams {
			_ = t.Close()
		}
		for _, t := range downstreams {
			_ = t.Close()
		}
		for _, ln := range listeners {
			_ = ln.Close()
		}
		if firstHandshakeErr != nil {
			return nil, firstHandshakeErr
		}
		return nil, firstOtherErr
	}

	cluster := &LoopbackRuntimeCluster{
		Coordinator: NewPipelineCoordinator(coordPlan, downstreams[0], upstreams[pp]),
		Plan:        coordPlan,
		Runtimes:    runtimes,
		listeners:   listeners,
		workerErrs:  make([]error, pp),
	}
	for i := 0; i <= pp; i++ {
		cluster.transports = append(cluster.transports, upstreams[i], downstreams[i])
	}

	for s := 0; s < pp; s++ {
		stageIdx := s
		cluster.workerWG.Add(1)
		go func() {
			defer cluster.workerWG.Done()
			cluster.workerErrs[stageIdx] = runtimes[stageIdx].RunWithTransports(ctx, upstreams[stageIdx], downstreams[stageIdx+1])
		}()
	}
	return cluster, nil
}

func (c *LoopbackRuntimeCluster) StageStats() []StageRuntimeStats {
	out := make([]StageRuntimeStats, len(c.Runtimes))
	for i, rt := range c.Runtimes {
		out[i] = rt.Stats()
	}
	return out
}

func (c *LoopbackRuntimeCluster) Close() error {
	var firstErr error
	c.closeOnce.Do(func() {
		if err := c.Coordinator.Shutdown(); err != nil && firstErr == nil {
			firstErr = err
		}
		c.workerWG.Wait()
		for _, err := range c.workerErrs {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		for _, t := range c.transports {
			_ = t.Close()
		}
		for _, ln := range c.listeners {
			_ = ln.Close()
		}
	})
	return firstErr
}
