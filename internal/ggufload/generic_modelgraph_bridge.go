package ggufload

import (
	"fmt"
	"strings"

	"firstfoundation.si/trantor/internal/model/modelgraph"
)

// GenericModelGraphBridgeConfig configures how a GGUF file is planned, bound,
// and executed through GenericResidentSession and modelgraph.Session.
type GenericModelGraphBridgeConfig struct {
	Spec                *GenericWeightPlanSpec
	KVDType             ServeKVDType
	MaxSeqLen           int
	RecurrentStateBytes int
}

// GenericModelGraphBridge wires a real GGUF v3 binary through
// GenericWeightPlanSpec -> CompileGenericWeightPlan -> GenericResidentSession ->
// modelgraph.WeightStore -> modelgraph.Session end-to-end.
type GenericModelGraphBridge struct {
	graph    *modelgraph.Graph
	plan     *BoundGenericWeightPlan
	resident *GenericResidentSession
	session  *modelgraph.Session
	weights  modelgraph.WeightStore
}

// OpenGenericModelGraphBridge opens a GGUF v3 file from disk, compiles its
// generic weight plan, binds its dequantized tensors into modelgraph.WeightStore,
// instantiates GenericResidentSession from the graph's StateContracts, and
// returns a ready-to-execute bridge.
func OpenGenericModelGraphBridge(path string, g *modelgraph.Graph, cfg ...GenericModelGraphBridgeConfig) (*GenericModelGraphBridge, error) {
	ws, err := OpenWeights(path)
	if err != nil {
		return nil, fmt.Errorf("generic modelgraph bridge: open gguf %q: %w", path, err)
	}
	defer ws.Close()
	return NewGenericModelGraphBridgeFromSource(ws, g, cfg...)
}

// NewGenericModelGraphBridgeFromSource constructs a GenericModelGraphBridge
// from an already-opened GGUF WeightSource.
func NewGenericModelGraphBridgeFromSource(ws *WeightSource, g *modelgraph.Graph, cfg ...GenericModelGraphBridgeConfig) (*GenericModelGraphBridge, error) {
	if ws == nil || ws.File == nil {
		return nil, fmt.Errorf("generic modelgraph bridge: nil weight source")
	}
	if g == nil {
		return nil, fmt.Errorf("generic modelgraph bridge: nil modelgraph")
	}
	if err := modelgraph.Validate(g); err != nil {
		return nil, fmt.Errorf("generic modelgraph bridge: invalid modelgraph: %w", err)
	}

	var opt GenericModelGraphBridgeConfig
	if len(cfg) > 0 {
		opt = cfg[0]
	}

	spec := resolveGenericBridgeSpec(ws.File, g, opt.Spec)
	plan, err := CompileGenericWeightPlan(ws.File, spec)
	if err != nil {
		return nil, fmt.Errorf("generic modelgraph bridge: compile weight plan: %w", err)
	}

	contracts, err := modelgraph.BindStateContracts(g)
	if err != nil {
		return nil, fmt.Errorf("generic modelgraph bridge: bind state contracts: %w", err)
	}

	maxSeqLen := opt.MaxSeqLen
	if maxSeqLen <= 0 && plan.Arch != "" {
		if ctxLen, ok := ws.File.Uint64(plan.Arch + ".context_length"); ok && ctxLen > 0 {
			maxSeqLen = int(ctxLen)
		}
	}
	resident, err := NewGenericResidentSession(GenericSessionConfig{
		Family:              plan.Family,
		KVDType:             opt.KVDType,
		MaxSeqLen:           maxSeqLen,
		KVHeads:             g.Dimensions.NumKVHeads,
		HeadDim:             g.Dimensions.HeadDim,
		RecurrentStateBytes: opt.RecurrentStateBytes,
		Contracts:           contracts,
	})
	if err != nil {
		return nil, fmt.Errorf("generic modelgraph bridge: create resident session: %w", err)
	}

	weights, err := loadPlannedModelGraphWeights(ws, plan)
	if err != nil {
		return nil, err
	}

	sess, err := modelgraph.NewSession(g, weights)
	if err != nil {
		return nil, fmt.Errorf("generic modelgraph bridge: create modelgraph session: %w", err)
	}

	resident.execution = sess
	return &GenericModelGraphBridge{
		graph:    g,
		plan:     plan,
		resident: resident,
		session:  sess,
		weights:  weights,
	}, nil
}

func resolveGenericBridgeSpec(f *File, g *modelgraph.Graph, override *GenericWeightPlanSpec) GenericWeightPlanSpec {
	if override != nil {
		return *override
	}
	family := ""
	if f != nil {
		if arch, ok := f.String("general.architecture"); ok {
			family = strings.TrimSpace(arch)
		}
	}
	if family == "" {
		family = strings.TrimSpace(g.Family)
	}
	if family == "" {
		family = "llama"
	}
	return DenseGQAWeightPlanSpec(family, g.Dimensions.NumLayers)
}

func loadPlannedModelGraphWeights(ws *WeightSource, plan *BoundGenericWeightPlan) (modelgraph.WeightStore, error) {
	weights := make(modelgraph.WeightStore, len(plan.Tensors))
	for _, bt := range plan.Tensors {
		data, info, err := ws.TensorF32(bt.Name)
		if err != nil {
			return nil, fmt.Errorf("generic modelgraph bridge: dequant tensor %q (%s): %w", bt.Name, bt.Type, err)
		}
		shape, elems, err := ggufDimsToRowMajorShape(info.Dims)
		if err != nil {
			return nil, fmt.Errorf("generic modelgraph bridge: tensor %q shape: %w", bt.Name, err)
		}
		if len(data) != elems {
			return nil, fmt.Errorf("generic modelgraph bridge: tensor %q element count %d != shape %v product %d", bt.Name, len(data), shape, elems)
		}

		canon := bt.CanonicalName
		if canon == "" {
			if mapped, ok := CanonicalTensorNameArch(bt.Name, plan.Arch); ok {
				canon = mapped
			} else {
				canon = bt.Name
			}
		}
		weights[canon] = modelgraph.Tensor{
			Shape: shape,
			Data:  data,
		}
	}
	return weights, nil
}

// ggufDimsToRowMajorShape converts GGUF innermost-first dims (e.g. [ne0=cols, ne1=rows])
// into row-major modelgraph Tensor shape (e.g. [rows, cols]).
func ggufDimsToRowMajorShape(dims []uint64) ([]int, int, error) {
	if len(dims) == 0 {
		return nil, 0, fmt.Errorf("empty dims")
	}
	shape := make([]int, len(dims))
	elems := 1
	for i := range dims {
		d := dims[len(dims)-1-i]
		if d == 0 {
			return nil, 0, fmt.Errorf("zero dim in %v", dims)
		}
		shape[i] = int(d)
		elems *= shape[i]
	}
	return shape, elems, nil
}

// Prefill runs a sequence of prompt tokens through modelgraph.Session and keeps
// GenericResidentSession synchronized at every token step.
func (b *GenericModelGraphBridge) Prefill(tokens []int) ([]float32, error) {
	if b == nil || b.session == nil || b.resident == nil {
		return nil, fmt.Errorf("generic modelgraph bridge: uninitialized bridge")
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("generic modelgraph bridge: prefill requires at least one token")
	}
	mu := b.resident.mutex()
	mu.Lock()
	defer mu.Unlock()
	if b.resident.cfg.MaxSeqLen > 0 && len(tokens) > b.resident.cfg.MaxSeqLen-b.resident.pos {
		return nil, fmt.Errorf("generic modelgraph bridge: prefill %d tokens from pos %d exceeds max_seq_len %d", len(tokens), b.resident.pos, b.resident.cfg.MaxSeqLen)
	}
	var logits []float32
	var err error
	for _, tok := range tokens {
		logits, err = b.forwardLocked(tok)
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

// ForwardToken executes one autoregressive step in modelgraph.Session and
// advances GenericResidentSession by one token.
func (b *GenericModelGraphBridge) ForwardToken(token int) ([]float32, error) {
	if b == nil || b.session == nil || b.resident == nil {
		return nil, fmt.Errorf("generic modelgraph bridge: uninitialized bridge")
	}
	mu := b.resident.mutex()
	mu.Lock()
	defer mu.Unlock()
	return b.forwardLocked(token)
}

func (b *GenericModelGraphBridge) forwardLocked(token int) ([]float32, error) {
	if b.session.Position() != b.resident.pos {
		return nil, fmt.Errorf("generic modelgraph bridge: execution and resident positions differ, restore or reset before continuing")
	}
	if b.resident.cfg.MaxSeqLen > 0 && b.resident.pos >= b.resident.cfg.MaxSeqLen {
		return nil, fmt.Errorf("generic modelgraph bridge: forward token from pos %d exceeds max_seq_len %d", b.resident.pos, b.resident.cfg.MaxSeqLen)
	}
	logits, err := b.session.ForwardToken(token)
	if err != nil {
		return nil, err
	}
	if err := b.resident.advanceLocked([]int{token}); err != nil {
		return nil, err
	}
	return logits, nil
}

// Reset clears both modelgraph.Session KV/recurrent state and GenericResidentSession.
func (b *GenericModelGraphBridge) Reset() error {
	if b == nil || b.session == nil || b.resident == nil {
		return fmt.Errorf("generic modelgraph bridge: uninitialized bridge")
	}
	return b.resident.Reset()
}

// Pos returns the synchronized token position tracked by GenericResidentSession.
func (b *GenericModelGraphBridge) Pos() int {
	if b == nil || b.resident == nil {
		return 0
	}
	return b.resident.Pos()
}

// GreedyToken returns the argmax token ID from logits.
func (b *GenericModelGraphBridge) GreedyToken(logits []float32) int {
	if b == nil || b.session == nil {
		return modelgraph.GreedyToken(logits)
	}
	return b.session.GreedyToken(logits)
}

// Plan returns the compiled and validated BoundGenericWeightPlan.
func (b *GenericModelGraphBridge) Plan() *BoundGenericWeightPlan {
	if b == nil {
		return nil
	}
	return b.plan
}

// ResidentSession returns the synchronized GenericResidentSession.
func (b *GenericModelGraphBridge) ResidentSession() *GenericResidentSession {
	if b == nil {
		return nil
	}
	return b.resident
}

// GraphSession returns the underlying modelgraph.Session executor.
// Use the bridge for execution and reset. Direct access to the executor
// must be serialized with all bridge operations by the caller.
func (b *GenericModelGraphBridge) GraphSession() *modelgraph.Session {
	if b == nil {
		return nil
	}
	return b.session
}

// Weights returns the bound modelgraph.WeightStore.
func (b *GenericModelGraphBridge) Weights() modelgraph.WeightStore {
	if b == nil {
		return nil
	}
	return b.weights
}
