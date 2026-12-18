package model

import (
	"fmt"

	"firstfoundation.si/trantor/internal/model/modelgraph"
)

// ModelGraphRunner bridges a loaded *model.Model to the declarative
// internal/model/modelgraph executor session.
type ModelGraphRunner struct {
	graph   *modelgraph.Graph
	session *modelgraph.Session
}

// BuildGraphFromConfig constructs a validated trantor.model-graph/v1 Graph from a
// model.Config via the canonical CompileModelGraph compiler.
func BuildGraphFromConfig(cfg Config) (*modelgraph.Graph, error) {
	return CompileModelGraph(cfg)
}

// ExtractModelWeights extracts all F32 tensors from a *model.Model manifest
// into a modelgraph.WeightStore preserving exact shapes and row-major layouts.
func ExtractModelWeights(m *Model) (modelgraph.WeightStore, error) {
	weights, err := ExtractModelGraphWeights(m)
	if err != nil {
		return nil, err
	}
	return modelgraph.WeightStore(weights), nil
}

// NewModelGraphRunner builds a declarative Graph from m.Cfg, extracts all
// weights from m, and initializes a ready-to-run modelgraph.Session.
func NewModelGraphRunner(m *Model) (*ModelGraphRunner, error) {
	if m == nil {
		return nil, fmt.Errorf("modelgraph_runner: nil model")
	}
	cfg := m.Cfg
	if _, hasLMHead := m.manifest["lm_head.weight"]; !hasLMHead {
		cfg.TieWordEmbeddings = true
	}
	g, err := BuildGraphFromConfig(cfg)
	if err != nil {
		return nil, err
	}
	return NewModelGraphRunnerWithGraph(m, g)
}

// NewModelGraphRunnerWithGraph extracts weights from m and binds them to an
// explicit modelgraph.Graph.
func NewModelGraphRunnerWithGraph(m *Model, g *modelgraph.Graph) (*ModelGraphRunner, error) {
	ws, err := ExtractModelWeights(m)
	if err != nil {
		return nil, err
	}
	sess, err := modelgraph.NewSession(g, ws)
	if err != nil {
		return nil, err
	}
	return &ModelGraphRunner{
		graph:   g,
		session: sess,
	}, nil
}

func (r *ModelGraphRunner) Prefill(ids []int) ([]float32, error) {
	return r.session.Prefill(ids)
}

func (r *ModelGraphRunner) ForwardToken(id int) ([]float32, error) {
	return r.session.ForwardToken(id)
}

func (r *ModelGraphRunner) Reset() {
	r.session.Reset()
}

func (r *ModelGraphRunner) Graph() *modelgraph.Graph {
	return r.graph
}

func (r *ModelGraphRunner) Session() *modelgraph.Session {
	return r.session
}
