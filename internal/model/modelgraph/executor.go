package modelgraph

import (
	"fmt"
	"strconv"
	"strings"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/modeldescriptor"
)

type Tensor struct {
	Shape []int
	Data  []float32
}

type WeightStore map[string]Tensor

func (w WeightStore) Resolve(bindings []TensorBinding, role, blockName string, layer, expert int) (Tensor, bool, error) {
	var matched *TensorBinding
	for i := range bindings {
		b := &bindings[i]
		if b.Role != role {
			continue
		}
		if b.BlockFilter != "" && b.BlockFilter != blockName {
			continue
		}
		if matched == nil || (b.BlockFilter == blockName && matched.BlockFilter == "") {
			matched = b
		}
	}

	if matched == nil {
		key := substituteTemplate(role, layer, expert)
		if t, ok := w[key]; ok {
			return t, true, nil
		}
		return Tensor{}, false, fmt.Errorf("modelgraph: no tensor binding for role %q (block=%q)", role, blockName)
	}

	canonical := substituteTemplate(matched.Canonical, layer, expert)
	if t, ok := w[canonical]; ok {
		return t, true, nil
	}
	for _, alias := range matched.Aliases {
		key := substituteTemplate(alias, layer, expert)
		if t, ok := w[key]; ok {
			return t, true, nil
		}
	}
	if matched.Optional {
		return Tensor{}, false, nil
	}
	return Tensor{}, false, fmt.Errorf("modelgraph: missing required weight for role %q (canonical=%q)", role, canonical)
}

func (w WeightStore) resolveOptionalBias(bindings []TensorBinding, weightRole, blockName string, layer, expert int) (Tensor, bool) {
	if !strings.HasSuffix(weightRole, ".weight") {
		return Tensor{}, false
	}
	biasRole := strings.TrimSuffix(weightRole, ".weight") + ".bias"
	t, ok, err := w.Resolve(bindings, biasRole, blockName, layer, expert)
	if err != nil || !ok {
		return Tensor{}, false
	}
	return t, true
}

func substituteTemplate(tmpl string, layer, expert int) string {
	out := tmpl
	if layer >= 0 {
		out = strings.ReplaceAll(out, "{layer}", strconv.Itoa(layer))
	}
	if expert >= 0 {
		out = strings.ReplaceAll(out, "{expert}", strconv.Itoa(expert))
	}
	return out
}

type kvCacheState struct {
	WindowSize int
	K          [][]float32
	V          [][]float32
}

func (c *kvCacheState) append(k, v []float32) {
	kc := make([]float32, len(k))
	copy(kc, k)
	vc := make([]float32, len(v))
	copy(vc, v)
	c.K = append(c.K, kc)
	c.V = append(c.V, vc)
	if c.WindowSize > 0 && len(c.K) > c.WindowSize {
		excess := len(c.K) - c.WindowSize
		c.K = c.K[excess:]
		c.V = c.V[excess:]
	}
}

func (c *kvCacheState) reset() {
	c.K = nil
	c.V = nil
}

type gdnRecurrentState struct {
	NumVHeads int
	VHeadDim  int
	KHeadDim  int
	Data      []float32
}

func (g *gdnRecurrentState) reset() {
	clear(g.Data)
}

type loopRecurrentState struct {
	LoopStep  int
	LastState []float32
}

func (l *loopRecurrentState) reset() {
	l.LoopStep = 0
	l.LastState = nil
}

type blockExecContext struct {
	q       []float32
	k       []float32
	v       []float32
	oRole   string
	hasBias bool
	anchors map[string][]float32
}

type Session struct {
	graph     *Graph
	weights   WeightStore
	backend   OpBackend
	steps     []ScheduledStep
	contracts []modeldescriptor.StateContract

	kvStates   map[string]*kvCacheState
	gdnStates  map[string]*gdnRecurrentState
	loopStates map[string]*loopRecurrentState

	pos int
}

func NewSession(g *Graph, weights map[string]Tensor) (*Session, error) {
	return NewSessionWithBackend(g, weights, ScalarF32Backend{})
}

func NewSessionWithBackend(g *Graph, weights map[string]Tensor, backend OpBackend) (*Session, error) {
	if backend == nil {
		backend = ScalarF32Backend{}
	}
	if err := Validate(g); err != nil {
		return nil, err
	}
	steps, err := ExpandLayerSchedule(g)
	if err != nil {
		return nil, err
	}
	contracts, err := BindStateContracts(g)
	if err != nil {
		return nil, err
	}

	s := &Session{
		graph:      g,
		weights:    WeightStore(weights),
		backend:    backend,
		steps:      steps,
		contracts:  contracts,
		kvStates:   make(map[string]*kvCacheState),
		gdnStates:  make(map[string]*gdnRecurrentState),
		loopStates: make(map[string]*loopRecurrentState),
	}

	numVHeads, _, vHeadDim, kHeadDim := gdnDims(g.Dimensions)
	for _, c := range contracts {
		switch c.Kind {
		case "kv_cache", "sliding_kv_cache":
			win := 0
			for _, d := range c.Consumers {
				if d.Retention == modeldescriptor.RetentionWindow && d.WindowSize > 0 {
					win = d.WindowSize
					break
				}
			}
			s.kvStates[c.ProducerID] = &kvCacheState{WindowSize: win}
		case "gdn_recurrent_state":
			s.gdnStates[c.ProducerID] = &gdnRecurrentState{
				NumVHeads: numVHeads,
				VHeadDim:  vHeadDim,
				KHeadDim:  kHeadDim,
				Data:      make([]float32, numVHeads*vHeadDim*kHeadDim),
			}
		case "loop_recurrent_state":
			s.loopStates[c.ProducerID] = &loopRecurrentState{}
		}
	}

	return s, nil
}

func (s *Session) SetDispatchRegistry(reg *compute.OpDispatchRegistry, backend compute.OpBackend, arch string) {
	if reg == nil {
		s.backend = ScalarF32Backend{}
		return
	}
	family := ""
	if s.graph != nil {
		family = s.graph.Family
	}
	s.backend = NewBackendBridge(reg, backend, arch, family)
}

func (s *Session) DispatchBridge() *BackendBridge {
	if b, ok := s.backend.(*BackendBridge); ok {
		return b
	}
	return nil
}

func (s *Session) Reset() {
	s.pos = 0
	for _, kv := range s.kvStates {
		kv.reset()
	}
	for _, st := range s.gdnStates {
		st.reset()
	}
	for _, ls := range s.loopStates {
		ls.reset()
	}
}

func (s *Session) StateContracts() []modeldescriptor.StateContract {
	out := make([]modeldescriptor.StateContract, len(s.contracts))
	for i, c := range s.contracts {
		cp := c
		cp.Consumers = append([]modeldescriptor.StateConsumerDemand(nil), c.Consumers...)
		out[i] = cp
	}
	return out
}

func (s *Session) KVCacheLen(producerID string) int {
	if kv, ok := s.kvStates[producerID]; ok {
		return len(kv.K)
	}
	return 0
}

func (s *Session) Prefill(tokenIDs []int) ([]float32, error) {
	if len(tokenIDs) == 0 {
		return nil, fmt.Errorf("modelgraph: prefill requires at least one token")
	}
	var logits []float32
	var err error
	for _, tok := range tokenIDs {
		logits, err = s.ForwardToken(tok)
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

func (s *Session) ForwardToken(tokenID int) ([]float32, error) {
	hidden, err := s.runEmbed(tokenID)
	if err != nil {
		return nil, err
	}

	var (
		isLoop        = s.graph.Schedule.Mode == ScheduleLoop && s.graph.Schedule.Loop != nil
		preludeLen    int
		coreLen       int
		loopScale     float64
		preludeAnchor []float32
		loopSt        *loopRecurrentState
	)
	if isLoop {
		ls := s.graph.Schedule.Loop
		preludeLen = len(ls.PreludeLayers)
		coreLen = len(ls.CoreLayers)
		loopScale = ls.LoopResidualScale
		loopSt = s.loopStates["loop.core.state"]
	}

	for _, step := range s.steps {
		if isLoop && coreLen > 0 {
			coreStart := preludeLen
			coreEnd := preludeLen + s.graph.Schedule.Loop.RepeatCount*coreLen
			if step.StepIndex == coreStart {
				preludeAnchor = cloneSlice(hidden)
				if loopSt != nil {
					loopSt.LoopStep = 0
					loopSt.LastState = cloneSlice(hidden)
				}
			} else if step.StepIndex > coreStart && step.StepIndex < coreEnd && (step.StepIndex-coreStart)%coreLen == 0 {
				if loopScale != 0 && len(preludeAnchor) == len(hidden) {
					s.backend.ResidualAdd(hidden, preludeAnchor, loopScale)
				}
			}
		}

		hidden, err = s.runBlock(step, hidden)
		if err != nil {
			return nil, fmt.Errorf("modelgraph: step %d (layer %d block %q): %w", step.StepIndex, step.LayerIndex, step.BlockName, err)
		}

		if isLoop && coreLen > 0 && loopSt != nil {
			coreStart := preludeLen
			coreEnd := preludeLen + s.graph.Schedule.Loop.RepeatCount*coreLen
			if step.StepIndex >= coreStart && step.StepIndex < coreEnd && (step.StepIndex-coreStart+1)%coreLen == 0 {
				loopSt.LoopStep = step.LoopIter + 1
				loopSt.LastState = cloneSlice(hidden)
			}
		}
	}

	hidden, err = s.runNorm(&s.graph.FinalNorm, "", -1, hidden)
	if err != nil {
		return nil, fmt.Errorf("modelgraph: final_norm: %w", err)
	}
	logits, err := s.runLMHead(hidden)
	if err != nil {
		return nil, fmt.Errorf("modelgraph: lm_head: %w", err)
	}

	s.pos++
	return logits, nil
}

func (s *Session) runBlock(step ScheduledStep, hidden []float32) ([]float32, error) {
	blk, ok := s.graph.Blocks[step.BlockName]
	if !ok {
		return nil, fmt.Errorf("unknown block %q", step.BlockName)
	}
	ctx := &blockExecContext{
		anchors: make(map[string][]float32),
	}
	var err error
	for _, op := range blk.Ops {
		switch op.Kind {
		case OpNorm:
			hidden, err = s.runNorm(op.Norm, step.BlockName, step.LayerIndex, hidden)
		case OpQKVProj:
			err = s.runQKVProj(op.QKV, step.BlockName, step.LayerIndex, hidden, ctx)
		case OpRoPE:
			err = s.runRoPE(op.RoPE, ctx)
		case OpAttn:
			pid := fmt.Sprintf("%s.%s", step.StateProducerID, op.Name)
			hidden, err = s.runAttn(op.Attn, pid, step.BlockName, step.LayerIndex, ctx)
		case OpGDN:
			pid := fmt.Sprintf("%s.%s", step.StateProducerID, op.Name)
			hidden, err = s.runGDN(op.GDN, pid, step.BlockName, step.LayerIndex, hidden)
		case OpDenseMLP:
			hidden, err = s.runDenseMLP(op.MLP, step.BlockName, step.LayerIndex, hidden)
		case OpMoE:
			hidden, err = s.runMoE(op.MoE, step.BlockName, step.LayerIndex, hidden)
		case OpResidual:
			hidden, err = s.runResidual(op.Residual, hidden, ctx)
		default:
			err = fmt.Errorf("unsupported op kind %q in op %q", op.Kind, op.Name)
		}
		if err != nil {
			return nil, fmt.Errorf("op %q (%s): %w", op.Name, op.Kind, err)
		}
	}
	return hidden, nil
}

func (s *Session) GreedyToken(logits []float32) int {
	return GreedyToken(logits)
}

func GreedyToken(logits []float32) int {
	if len(logits) == 0 {
		return -1
	}
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func cloneSlice(src []float32) []float32 {
	out := make([]float32, len(src))
	copy(out, src)
	return out
}

func gdnDims(d Dimensions) (numVHeads, numKHeads, vHeadDim, kHeadDim int) {
	numKHeads = d.LinearNumKeyHeads
	if numKHeads <= 0 {
		numKHeads = d.NumKVHeads
	}
	numVHeads = d.LinearNumValueHeads
	if numVHeads <= 0 {
		numVHeads = d.NumHeads
	}
	kHeadDim = d.LinearKeyHeadDim
	if kHeadDim <= 0 {
		kHeadDim = d.HeadDim
	}
	vHeadDim = d.LinearValueHeadDim
	if vHeadDim <= 0 {
		vHeadDim = d.HeadDim
	}
	return numVHeads, numKHeads, vHeadDim, kHeadDim
}
