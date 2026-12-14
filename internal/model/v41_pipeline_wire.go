// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"firstfoundation.si/trantor/internal/compute/v41pipeline"
)

var (
	v41PipelineHandles sync.Map
	v41SessionSeqNext  atomic.Uint64
	v41SessionPPStates sync.Map
)

type v41SessionPPState struct {
	mu    sync.Mutex
	seqID uint64
	pos   int
}

func v41SessionPipelineStateFor(s *Session) *v41SessionPPState {
	if v, ok := v41SessionPPStates.Load(s); ok {
		return v.(*v41SessionPPState)
	}
	st := &v41SessionPPState{seqID: v41SessionSeqNext.Add(1)}
	actual, _ := v41SessionPPStates.LoadOrStore(s, st)
	return actual.(*v41SessionPPState)
}

func DeriveV41ModelSHA256(m *Model, modelPath string) [32]byte {
	if m == nil {
		if modelPath == "" {
			return [32]byte{}
		}
		return sha256.Sum256([]byte(modelPath))
	}
	h := sha256.New()
	h.Write([]byte("trantor-v41-pp-model/1\x00"))
	h.Write([]byte(m.Cfg.ModelType))
	h.Write([]byte{0})

	var buf [8]byte
	writeInt := func(v int) {
		binary.LittleEndian.PutUint64(buf[:], uint64(int64(v)))
		h.Write(buf[:])
	}
	writeInt(m.Cfg.NumLayers)
	writeInt(m.Cfg.HiddenSize)
	writeInt(m.Cfg.VocabSize)
	writeInt(m.Cfg.NumHeads)
	writeInt(m.Cfg.HeadDim)
	writeInt(m.Cfg.NumExperts)
	writeInt(m.Cfg.NumExpertsPerTok)
	if ds := m.Cfg.DeepSeekV41; ds != nil {
		writeInt(ds.HCMult)
		writeInt(len(ds.EngramLayerIDs))
		for _, id := range ds.EngramLayerIDs {
			writeInt(id)
		}
	}
	if len(m.manifest) > 0 {
		names := make([]string, 0, len(m.manifest))
		for k := range m.manifest {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, k := range names {
			meta := m.manifest[k]
			h.Write([]byte(k))
			h.Write([]byte{0})
			for _, dim := range meta.Shape {
				writeInt(dim)
			}
		}
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

func V41EngramLayerMetadata(m *Model) ([]int, map[int]int64) {
	if m != nil && m.Cfg.DeepSeekV41 != nil && len(m.Cfg.DeepSeekV41.EngramLayerIDs) > 0 {
		layers := append([]int(nil), m.Cfg.DeepSeekV41.EngramLayerIDs...)
		sort.Ints(layers)
		bytesMap := make(map[int]int64, len(layers))
		for _, l := range layers {
			switch l {
			case 1:
				bytesMap[l] = v41pipeline.DefaultV41EngramLayer1Bytes
			case 14:
				bytesMap[l] = v41pipeline.DefaultV41EngramLayer14Bytes
			default:
				bytesMap[l] = v41pipeline.DefaultV41EngramLayer1Bytes
			}
		}
		return layers, bytesMap
	}
	if m != nil && m.Cfg.NumLayers == v41pipeline.DefaultV41NumLayers {
		return []int{1, 14}, map[int]int64{
			1:  v41pipeline.DefaultV41EngramLayer1Bytes,
			14: v41pipeline.DefaultV41EngramLayer14Bytes,
		}
	}
	return nil, nil
}

func BuildV41StagePlanForModel(m *Model, nodeCfg v41pipeline.StageNodeConfig, modelPath string) (v41pipeline.PipelineStagePlan, error) {
	nodeCfg.NormalizeDefaults()
	if err := nodeCfg.Validate(); err != nil {
		return v41pipeline.PipelineStagePlan{}, err
	}
	sha := nodeCfg.ModelSHA256
	if sha == ([32]byte{}) {
		sha = DeriveV41ModelSHA256(m, modelPath)
	}
	numLayers := v41pipeline.DefaultV41NumLayers
	hiddenDim := v41pipeline.DefaultV41HiddenDim
	mhcStreams := v41pipeline.DefaultV41MHCStreams
	if m != nil {
		if m.Cfg.NumLayers > 0 {
			numLayers = m.Cfg.NumLayers
		}
		if m.Cfg.HiddenSize > 0 {
			hiddenDim = m.Cfg.HiddenSize
		}
		if m.Cfg.DeepSeekV41 != nil && m.Cfg.DeepSeekV41.HCMult > 0 {
			mhcStreams = m.Cfg.DeepSeekV41.HCMult
		}
	}
	engramLayers, engramBytes := V41EngramLayerMetadata(m)
	partCfg := nodeCfg.PartitionConfig(sha, numLayers, hiddenDim, mhcStreams, engramLayers, engramBytes)
	return v41pipeline.PlanV41PipelineStages(partCfg)
}

type V41PipelineHandle struct {
	plan       v41pipeline.PipelineStagePlan
	role       string
	stageIndex int
	coord      *v41pipeline.PipelineCoordinator
	runtime    *v41pipeline.StageRuntime
	runner     V41StageRunner
	cluster    *v41pipeline.LoopbackRuntimeCluster
	listeners  []net.Listener

	cancel    context.CancelFunc
	stageDone chan struct{}
	stageErr  error
	closeOnce sync.Once

	mu     sync.Mutex
	inPkt  v41pipeline.ActivationPacket
	outPkt v41pipeline.ActivationPacket
}

func AttachV41Pipeline(m *Model, h *V41PipelineHandle) {
	if m == nil {
		return
	}
	if h == nil {
		v41PipelineHandles.Delete(m)
		return
	}
	v41PipelineHandles.Store(m, h)
}

func DetachV41Pipeline(m *Model) *V41PipelineHandle {
	if m == nil {
		return nil
	}
	v, ok := v41PipelineHandles.LoadAndDelete(m)
	if !ok {
		return nil
	}
	return v.(*V41PipelineHandle)
}

func (m *Model) V41Pipeline() *V41PipelineHandle {
	if m == nil {
		return nil
	}
	v, ok := v41PipelineHandles.Load(m)
	if !ok {
		return nil
	}
	return v.(*V41PipelineHandle)
}

func NewV41PipelineHandleFromCluster(cluster *v41pipeline.LoopbackRuntimeCluster, runners []V41StageRunner) *V41PipelineHandle {
	if cluster == nil {
		return nil
	}
	elemCap := cluster.Plan.HiddenDim * cluster.Plan.MHCStreams
	if elemCap < 1 {
		elemCap = 1
	}
	var firstRunner V41StageRunner
	if len(runners) > 0 {
		firstRunner = runners[0]
	}
	return &V41PipelineHandle{
		plan:       cluster.Plan,
		role:       v41pipeline.RoleHead,
		stageIndex: 0,
		coord:      cluster.Coordinator,
		runner:     firstRunner,
		cluster:    cluster,
		inPkt:      v41pipeline.ActivationPacket{Data: make([]float32, elemCap)},
		outPkt:     v41pipeline.ActivationPacket{Data: make([]float32, elemCap)},
	}
}

func StartV41PipelineNode(
	ctx context.Context,
	m *Model,
	nodeCfg v41pipeline.StageNodeConfig,
	modelPath string,
	customRunner V41StageRunner,
) (*V41PipelineHandle, error) {
	nodeCfg.NormalizeDefaults()
	if err := nodeCfg.Validate(); err != nil {
		return nil, err
	}
	plan, err := BuildV41StagePlanForModel(m, nodeCfg, modelPath)
	if err != nil {
		return nil, err
	}

	runCtx, cancel := context.WithCancel(ctx)
	elemCap := plan.HiddenDim * plan.MHCStreams
	if elemCap < 1 {
		elemCap = 1
	}
	h := &V41PipelineHandle{
		plan:       plan,
		role:       nodeCfg.Role,
		stageIndex: nodeCfg.StageIndex,
		cancel:     cancel,
		inPkt:      v41pipeline.ActivationPacket{Data: make([]float32, elemCap)},
		outPkt:     v41pipeline.ActivationPacket{Data: make([]float32, elemCap)},
	}

	cleanupOnErr := func() {
		cancel()
		for _, ln := range h.listeners {
			_ = ln.Close()
		}
	}

	opts := v41pipeline.StageRuntimeOptions{
		RequireEngram:    nodeCfg.RequireEngram,
		QueueDepth:       nodeCfg.QueueDepth,
		HandshakeTimeout: nodeCfg.HandshakeTimeout,
	}

	if nodeCfg.Role == v41pipeline.RoleWorker || nodeCfg.Role == v41pipeline.RoleHead {
		runner := customRunner
		if runner == nil {
			runner, err = NewModelV41StageRunner(m, plan, nodeCfg.StageIndex)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
		}
		rt, err := v41pipeline.NewStageRuntime(plan, nodeCfg.StageIndex, runner, opts)
		if err != nil {
			cleanupOnErr()
			return nil, err
		}
		stageLn, err := net.Listen("tcp", nodeCfg.ListenAddr)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("v41pipeline: listen stage %d on %s: %w", nodeCfg.StageIndex, nodeCfg.ListenAddr, err)
		}
		h.runner = runner
		h.runtime = rt
		h.listeners = append(h.listeners, stageLn)
		h.stageDone = make(chan struct{})

		go func() {
			defer close(h.stageDone)
			h.stageErr = rt.ServeStage(runCtx, stageLn, nodeCfg.DownstreamAddr)
		}()
	}

	if nodeCfg.Role == v41pipeline.RoleHead || nodeCfg.Role == v41pipeline.RoleCoordinator {
		returnLn, err := net.Listen("tcp", nodeCfg.CoordinatorReturnAddr)
		if err != nil {
			cleanupOnErr()
			return nil, fmt.Errorf("v41pipeline: listen coordinator return on %s: %w", nodeCfg.CoordinatorReturnAddr, err)
		}
		h.listeners = append(h.listeners, returnLn)

		firstAddr := nodeCfg.FirstStageAddr
		if (firstAddr == "" || strings.HasSuffix(firstAddr, ":0")) && len(h.listeners) > 0 {
			firstAddr = h.listeners[0].Addr().String()
		}
		coord, err := v41pipeline.DialCoordinatorLinks(runCtx, plan, firstAddr, returnLn, nodeCfg.RequireEngram, nodeCfg.HandshakeTimeout)
		if err != nil {
			cleanupOnErr()
			return nil, err
		}
		h.coord = coord
	}

	return h, nil
}

func (h *V41PipelineHandle) Plan() v41pipeline.PipelineStagePlan { return h.plan }

func (h *V41PipelineHandle) Role() string { return h.role }

func (h *V41PipelineHandle) StageIndex() int { return h.stageIndex }

func (h *V41PipelineHandle) IsWorkerOnly() bool { return h.role == v41pipeline.RoleWorker }

func (h *V41PipelineHandle) Coordinator() *v41pipeline.PipelineCoordinator { return h.coord }

func (h *V41PipelineHandle) StageStats() (v41pipeline.StageRuntimeStats, bool) {
	if h == nil || h.runtime == nil {
		return v41pipeline.StageRuntimeStats{}, false
	}
	return h.runtime.Stats(), true
}

func (h *V41PipelineHandle) RunnerTelemetry() (V41StageRunnerTelemetry, bool) {
	if h == nil || h.runner == nil {
		return V41StageRunnerTelemetry{}, false
	}
	mr, ok := h.runner.(*ModelV41StageRunner)
	if !ok {
		return V41StageRunnerTelemetry{}, false
	}
	return mr.Telemetry(), true
}

func (h *V41PipelineHandle) Wait(ctx context.Context) error {
	if h == nil || h.stageDone == nil {
		return nil
	}
	select {
	case <-h.stageDone:
		return h.stageErr
	case <-ctx.Done():
		_ = h.Close()
		return ctx.Err()
	}
}

func (h *V41PipelineHandle) Close() error {
	if h == nil {
		return nil
	}
	var firstErr error
	h.closeOnce.Do(func() {
		if h.cluster != nil {
			if err := h.cluster.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
			return
		}
		if h.coord != nil {
			if err := h.coord.Shutdown(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		if h.cancel != nil {
			h.cancel()
		}
		for _, ln := range h.listeners {
			_ = ln.Close()
		}
		if h.stageDone != nil {
			<-h.stageDone
			if h.stageErr != nil && !errors.Is(h.stageErr, context.Canceled) && firstErr == nil {
				firstErr = h.stageErr
			}
		}
	})
	return firstErr
}

func (h *V41PipelineHandle) ForwardHidden(
	ctx context.Context,
	seqID uint64,
	tokenPos int,
	numTokens int,
	hiddenIn []float32,
	hiddenOut []float32,
) error {
	if h == nil || h.coord == nil {
		return fmt.Errorf("%w: pipeline handle has no coordinator", v41pipeline.ErrInvalidStageConfig)
	}
	elemCount := numTokens * h.plan.HiddenDim * h.plan.MHCStreams
	if len(hiddenIn) != elemCount || len(hiddenOut) != elemCount {
		return fmt.Errorf("%w: hidden len in=%d out=%d want=%d", v41pipeline.ErrInvalidStageConfig, len(hiddenIn), len(hiddenOut), elemCount)
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	h.inPkt.SeqID = seqID
	h.inPkt.MicroBatchID = 0
	h.inPkt.TokenPos = uint32(tokenPos)
	h.inPkt.NumTokens = uint32(numTokens)
	h.inPkt.HiddenDim = uint32(h.plan.HiddenDim)
	h.inPkt.MHCStreams = uint16(h.plan.MHCStreams)
	h.inPkt.DType = h.plan.WireDType
	h.inPkt.Flags = 0
	h.inPkt.Data = hiddenIn

	h.outPkt.Data = hiddenOut
	return h.coord.RunSingleInto(ctx, &h.inPkt, &h.outPkt)
}

func (h *V41PipelineHandle) ForwardTokens(
	ctx context.Context,
	m *Model,
	st *v41ForwardState,
	seqID uint64,
	tokenPos int,
	ids []int,
	wantLogits bool,
) ([]float32, error) {
	if h == nil || h.coord == nil {
		return nil, fmt.Errorf("%w: pipeline handle has no coordinator", v41pipeline.ErrInvalidStageConfig)
	}
	if len(ids) == 0 {
		return nil, nil
	}
	numTok := len(ids)
	H := h.plan.HiddenDim
	S := h.plan.MHCStreams
	elemCount := numTok * H * S

	h.mu.Lock()
	if cap(h.inPkt.Data) < elemCount {
		h.inPkt.Data = make([]float32, elemCount)
	}
	h.inPkt.Data = h.inPkt.Data[:elemCount]
	if cap(h.outPkt.Data) < elemCount {
		h.outPkt.Data = make([]float32, elemCount)
	}
	h.outPkt.Data = h.outPkt.Data[:elemCount]

	if m != nil && m.hasV41Embeddings() {
		full, err := v41ForwardGeometry(m.Cfg)
		if err != nil {
			h.mu.Unlock()
			return nil, err
		}
		_, streams, resident, err := m.initV41Streams(ids, full, H, nil, nil)
		if err != nil {
			h.mu.Unlock()
			return nil, err
		}
		if resident != nil {
			resident.free()
		}
		stride := numTok * H
		for s := 0; s < S; s++ {
			for t := 0; t < numTok; t++ {
				if s < len(streams[t]) {
					copy(h.inPkt.Data[s*stride+t*H:s*stride+(t+1)*H], streams[t][s])
				}
			}
		}
	} else {
		clear(h.inPkt.Data)
		for t, id := range ids {
			h.inPkt.Data[t*H] = float32(id)
		}
	}

	h.inPkt.SeqID = seqID
	h.inPkt.MicroBatchID = 0
	h.inPkt.TokenPos = uint32(tokenPos)
	h.inPkt.NumTokens = uint32(numTok)
	h.inPkt.HiddenDim = uint32(H)
	h.inPkt.MHCStreams = uint16(S)
	h.inPkt.DType = h.plan.WireDType
	h.inPkt.Flags = 0
	if cap(h.inPkt.TokenIDs) < numTok {
		h.inPkt.TokenIDs = make([]int32, numTok)
	}
	h.inPkt.TokenIDs = h.inPkt.TokenIDs[:numTok]
	for i, id := range ids {
		h.inPkt.TokenIDs[i] = int32(id)
	}
	needCarry := numTok * S
	if cap(h.inPkt.CarryPre) < needCarry {
		h.inPkt.CarryPre = make([]float32, needCarry)
	}
	h.inPkt.CarryPre = h.inPkt.CarryPre[:needCarry]
	clear(h.inPkt.CarryPre)
	for t := 0; t < numTok; t++ {
		h.inPkt.CarryPre[t*S] = 1.0
	}
	h.inPkt.KVSync = h.inPkt.KVSync[:0]

	if err := h.coord.RunSingleInto(ctx, &h.inPkt, &h.outPkt); err != nil {
		h.mu.Unlock()
		return nil, err
	}

	lastHidden := make([]float32, H)
	copy(lastHidden, h.outPkt.Data[(numTok-1)*H:numTok*H])
	h.mu.Unlock()

	if !wantLogits {
		return nil, nil
	}
	if m != nil && m.hasV41HeadWeights() {
		var headProjection v41DenseProjectionFunc
		var headNorm *v41FinalNormBinding
		var logitScale v41LogitScaleFunc
		var logitRefusal v41LogitHostRefusal
		if st != nil {
			headProjection = st.denseProjection()
			headNorm = st.headNorm
			logitScale = st.logitScale()
			logitRefusal = st.logitHostRefusal()
		}
		return m.v41HeadWithLogitScaleBound(lastHidden, headProjection, headNorm, st, logitScale, logitRefusal)
	}
	return lastHidden, nil
}

func (m *Model) hasV41Embeddings() bool {
	if m == nil {
		return false
	}
	if m.Q2KEmbedding != nil {
		return true
	}
	if m.hasWeight("token_embd.weight") || m.hasWeight("model.embed_tokens.weight") {
		return true
	}
	return false
}

func (m *Model) hasV41HeadWeights() bool {
	if m == nil {
		return false
	}
	for _, name := range []string{"output.weight", "lm_head.weight", "model.embed_tokens.weight", "token_embd.weight"} {
		if m.hasWeight(name) {
			return true
		}
	}
	return false
}

func (s *Session) prefillV41Pipeline(ids []int, wantLogits bool) ([]float32, bool, error) {
	if s == nil || s.M == nil {
		return nil, false, nil
	}
	h := s.M.V41Pipeline()
	if h == nil || h.coord == nil {
		return nil, false, nil
	}
	if len(ids) == 0 {
		return nil, true, nil
	}
	ppSt := v41SessionPipelineStateFor(s)
	ppSt.mu.Lock()
	pos := ppSt.pos
	seqID := ppSt.seqID
	ppSt.mu.Unlock()

	maxChunk := len(ids)
	if s.M.v41CUDAEngine != nil && s.M.v41CUDAEngine.eng != nil {
		if mc := s.M.v41CUDAEngine.eng.MaxPrefillTokens(); mc > 0 && mc < maxChunk {
			maxChunk = mc
		}
	}
	var logits []float32
	for off := 0; off < len(ids); off += maxChunk {
		end := off + maxChunk
		if end > len(ids) {
			end = len(ids)
		}
		isLast := end == len(ids)
		chunkLogits, err := h.ForwardTokens(context.Background(), s.M, s.v41State(), seqID, pos, ids[off:end], wantLogits && isLast)
		if err != nil {
			return nil, true, err
		}
		pos += end - off
		if isLast {
			logits = chunkLogits
		}
	}
	ppSt.mu.Lock()
	ppSt.pos = pos
	ppSt.mu.Unlock()
	return logits, true, nil
}

func (s *Session) stepV41Pipeline(id int) ([]float32, bool, error) {
	if s == nil || s.M == nil {
		return nil, false, nil
	}
	h := s.M.V41Pipeline()
	if h == nil || h.coord == nil {
		return nil, false, nil
	}
	ppSt := v41SessionPipelineStateFor(s)
	ppSt.mu.Lock()
	pos := ppSt.pos
	seqID := ppSt.seqID
	ppSt.mu.Unlock()

	var single [1]int
	single[0] = id
	logits, err := h.ForwardTokens(context.Background(), s.M, s.v41State(), seqID, pos, single[:], true)
	if err != nil {
		return nil, true, err
	}
	ppSt.mu.Lock()
	ppSt.pos++
	ppSt.mu.Unlock()
	return logits, true, nil
}
