package modelgraph

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

func (s *Session) runEmbed(tokenID int) ([]float32, error) {
	dims := s.graph.Dimensions
	if tokenID < 0 || tokenID >= dims.VocabSize {
		return nil, fmt.Errorf("modelgraph: token id %d out of range [0,%d)", tokenID, dims.VocabSize)
	}
	w, ok, err := s.weights.Resolve(s.graph.TensorBindings, s.graph.Embedding.WeightRole, "", -1, -1)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("modelgraph: missing embedding tensor for role %q", s.graph.Embedding.WeightRole)
	}
	if len(w.Shape) != 2 || w.Shape[0] < dims.VocabSize || w.Shape[1] != dims.HiddenSize {
		return nil, fmt.Errorf("modelgraph: embedding shape %v incompatible with [%d,%d]", w.Shape, dims.VocabSize, dims.HiddenSize)
	}
	start := tokenID * dims.HiddenSize
	out := make([]float32, dims.HiddenSize)
	copy(out, w.Data[start:start+dims.HiddenSize])
	if s.graph.Embedding.Scale != 0 {
		scale := float32(s.graph.Embedding.Scale)
		for i := range out {
			out[i] *= scale
		}
	}
	return out, nil
}

func (s *Session) runLMHead(hidden []float32) ([]float32, error) {
	var (
		w   Tensor
		ok  bool
		err error
	)
	if s.graph.LMHead.WeightRole != "" {
		w, ok, err = s.weights.Resolve(s.graph.TensorBindings, s.graph.LMHead.WeightRole, "", -1, -1)
		if err != nil && !s.graph.LMHead.TiedEmbeddings {
			return nil, err
		}
	}
	if !ok && s.graph.LMHead.TiedEmbeddings {
		w, ok, err = s.weights.Resolve(s.graph.TensorBindings, s.graph.Embedding.WeightRole, "", -1, -1)
		if err != nil {
			return nil, err
		}
	}
	if !ok {
		return nil, fmt.Errorf("modelgraph: missing lm_head weight")
	}
	return s.matVec(w, hidden)
}

func (s *Session) runNorm(n *NormOp, blockName string, layer int, x []float32) ([]float32, error) {
	w, ok, err := s.weights.Resolve(s.graph.TensorBindings, n.WeightRole, blockName, layer, -1)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("missing norm weight %q", n.WeightRole)
	}
	if len(w.Data) != len(x) {
		return nil, fmt.Errorf("norm weight len %d != input len %d", len(w.Data), len(x))
	}
	eps := n.Eps
	if eps == 0 {
		eps = s.graph.Dimensions.RMSEps
	}
	if eps == 0 {
		eps = 1e-6
	}

	out := make([]float32, len(x))
	switch n.Type {
	case "rmsnorm":
		s.backend.RMSNorm(out, x, w.Data, eps, n.UnitOffset)
		return out, nil
	case "layernorm":
		var bias []float32
		if n.BiasRole != "" {
			bt, bok, berr := s.weights.Resolve(s.graph.TensorBindings, n.BiasRole, blockName, layer, -1)
			if berr != nil {
				return nil, berr
			}
			if bok {
				if len(bt.Data) != len(x) {
					return nil, fmt.Errorf("layernorm bias len %d != input len %d", len(bt.Data), len(x))
				}
				bias = bt.Data
			}
		}
		wEff := w.Data
		if n.UnitOffset {
			wEff = make([]float32, len(w.Data))
			for i, v := range w.Data {
				wEff[i] = float32(float64(v) + 1.0)
			}
		}
		s.backend.LayerNorm(out, x, wEff, bias, eps)
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported norm type %q", n.Type)
	}
}

func (s *Session) runQKVProj(op *QKVProjOp, blockName string, layer int, hidden []float32, ctx *blockExecContext) error {
	dims := s.graph.Dimensions
	qDim := dims.NumHeads * dims.HeadDim
	kvDim := dims.NumKVHeads * dims.HeadDim

	var q, k, v []float32
	if op.FusedQKVRole != "" {
		w, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.FusedQKVRole, blockName, layer, -1)
		if err != nil {
			return err
		}
		if !ok {
			return fmt.Errorf("missing fused qkv weight %q", op.FusedQKVRole)
		}
		fused, err := s.matVec(w, hidden)
		if err != nil {
			return err
		}
		if op.HasBias {
			if b, bok := s.weights.resolveOptionalBias(s.graph.TensorBindings, op.FusedQKVRole, blockName, layer, -1); bok {
				s.backend.AddBias(fused, b.Data)
			}
		}
		if len(fused) != qDim+2*kvDim {
			return fmt.Errorf("fused qkv output len %d != expected %d", len(fused), qDim+2*kvDim)
		}
		q = cloneSlice(fused[:qDim])
		k = cloneSlice(fused[qDim : qDim+kvDim])
		v = cloneSlice(fused[qDim+kvDim:])
	} else {
		var err error
		wq, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.QRole, blockName, layer, -1)
		if err != nil || !ok {
			return fmt.Errorf("resolve q_proj: %w", err)
		}
		wk, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.KRole, blockName, layer, -1)
		if err != nil || !ok {
			return fmt.Errorf("resolve k_proj: %w", err)
		}
		wv, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.VRole, blockName, layer, -1)
		if err != nil || !ok {
			return fmt.Errorf("resolve v_proj: %w", err)
		}
		q, err = s.matVec(wq, hidden)
		if err != nil {
			return err
		}
		k, err = s.matVec(wk, hidden)
		if err != nil {
			return err
		}
		v, err = s.matVec(wv, hidden)
		if err != nil {
			return err
		}
		if op.HasBias {
			if b, bok := s.weights.resolveOptionalBias(s.graph.TensorBindings, op.QRole, blockName, layer, -1); bok {
				s.backend.AddBias(q, b.Data)
			}
			if b, bok := s.weights.resolveOptionalBias(s.graph.TensorBindings, op.KRole, blockName, layer, -1); bok {
				s.backend.AddBias(k, b.Data)
			}
			if b, bok := s.weights.resolveOptionalBias(s.graph.TensorBindings, op.VRole, blockName, layer, -1); bok {
				s.backend.AddBias(v, b.Data)
			}
		}
	}

	if op.QKNorm {
		eps := dims.RMSEps
		if eps == 0 {
			eps = 1e-6
		}
		if op.QNormRole != "" {
			qn, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.QNormRole, blockName, layer, -1)
			if err != nil {
				return err
			}
			if ok {
				s.applyPerHeadRMSNorm(q, dims.NumHeads, dims.HeadDim, qn.Data, eps)
			}
		}
		if op.KNormRole != "" {
			kn, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.KNormRole, blockName, layer, -1)
			if err != nil {
				return err
			}
			if ok {
				s.applyPerHeadRMSNorm(k, dims.NumKVHeads, dims.HeadDim, kn.Data, eps)
			}
		}
	}

	ctx.q = q
	ctx.k = k
	ctx.v = v
	ctx.oRole = op.ORole
	ctx.hasBias = op.HasBias
	return nil
}

func (s *Session) runRoPE(op *RoPEOp, ctx *blockExecContext) error {
	if ctx.q == nil || ctx.k == nil {
		return fmt.Errorf("rope requires q and k from qkv_proj")
	}
	dims := s.graph.Dimensions
	theta := op.Theta
	if theta == 0 {
		theta = dims.RoPETheta
	}
	if theta == 0 {
		theta = 10000.0
	}
	factor := op.PartialRotaryFactor
	if factor == 0 {
		factor = dims.PartialRotaryFactor
	}
	if factor <= 0 || factor > 1.0 {
		factor = 1.0
	}
	s.backend.ApplyRoPE(ctx.q, dims.NumHeads, dims.HeadDim, s.pos, theta, factor, op.Interleaved)
	s.backend.ApplyRoPE(ctx.k, dims.NumKVHeads, dims.HeadDim, s.pos, theta, factor, op.Interleaved)
	return nil
}

func (s *Session) runAttn(op *AttnOp, producerID, blockName string, layer int, ctx *blockExecContext) ([]float32, error) {
	if ctx.q == nil || ctx.k == nil || ctx.v == nil {
		return nil, fmt.Errorf("attn requires q, k, v from qkv_proj")
	}
	kv, ok := s.kvStates[producerID]
	if !ok {
		return nil, fmt.Errorf("missing kv state for producer %q", producerID)
	}
	kv.append(ctx.k, ctx.v)

	dims := s.graph.Dimensions
	numHeads := dims.NumHeads
	numKVHeads := dims.NumKVHeads
	headDim := dims.HeadDim

	scale := op.Scale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headDim))
	}

	attnOut := make([]float32, numHeads*headDim)
	s.backend.AttentionStep(attnOut, ctx.q, kv.K, kv.V, numHeads, numKVHeads, headDim, scale, op.LogitCap)

	wo, ok, err := s.weights.Resolve(s.graph.TensorBindings, ctx.oRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve o_proj %q: %w", ctx.oRole, err)
	}
	out, err := s.matVec(wo, attnOut)
	if err != nil {
		return nil, err
	}
	if ctx.hasBias {
		if b, bok := s.weights.resolveOptionalBias(s.graph.TensorBindings, ctx.oRole, blockName, layer, -1); bok {
			s.backend.AddBias(out, b.Data)
		}
	}
	return out, nil
}

func (s *Session) runGDN(op *GDNOp, producerID, blockName string, layer int, hidden []float32) ([]float32, error) {
	st, ok := s.gdnStates[producerID]
	if !ok {
		return nil, fmt.Errorf("missing gdn state for producer %q", producerID)
	}
	numVHeads, numKHeads, vHeadDim, kHeadDim := gdnDims(s.graph.Dimensions)

	wq, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.QRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn q_proj: %w", err)
	}
	wk, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.KRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn k_proj: %w", err)
	}
	wv, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.VRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn v_proj: %w", err)
	}
	wg, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.GateRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn gate_proj: %w", err)
	}
	wb, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.BetaRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn beta_proj: %w", err)
	}
	wa, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.DecayRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn decay_proj: %w", err)
	}
	wo, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.ORole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve gdn o_proj: %w", err)
	}

	q, err := s.matVec(wq, hidden)
	if err != nil {
		return nil, err
	}
	k, err := s.matVec(wk, hidden)
	if err != nil {
		return nil, err
	}
	v, err := s.matVec(wv, hidden)
	if err != nil {
		return nil, err
	}
	g, err := s.matVec(wg, hidden)
	if err != nil {
		return nil, err
	}
	bVec, err := s.matVec(wb, hidden)
	if err != nil {
		return nil, err
	}
	aVec, err := s.matVec(wa, hidden)
	if err != nil {
		return nil, err
	}

	var (
		normWeight Tensor
		hasNorm    bool
	)
	if op.NormRole != "" {
		var nerr error
		normWeight, hasNorm, nerr = s.weights.Resolve(s.graph.TensorBindings, op.NormRole, blockName, layer, -1)
		if nerr != nil {
			return nil, nerr
		}
	}

	out := make([]float32, numVHeads*vHeadDim)
	if hasNorm {
		s.backend.GDNStep(out, q, k, v, nil, bVec, aVec, st.Data, numKHeads, numVHeads, kHeadDim, vHeadDim)
		eps := s.graph.Dimensions.RMSEps
		if eps == 0 {
			eps = 1e-6
		}
		if len(normWeight.Data) == vHeadDim {
			s.applyPerHeadRMSNorm(out, numVHeads, vHeadDim, normWeight.Data, eps)
		} else if len(normWeight.Data) == len(out) {
			normed := make([]float32, len(out))
			s.backend.RMSNorm(normed, out, normWeight.Data, eps, false)
			out = normed
		} else {
			return nil, fmt.Errorf("gdn norm weight len %d incompatible with head_dim %d or total %d", len(normWeight.Data), vHeadDim, len(out))
		}
		gated := make([]float32, len(out))
		s.backend.ActivationMul(gated, g, out, "swiglu")
		out = gated
	} else {
		s.backend.GDNStep(out, q, k, v, g, bVec, aVec, st.Data, numKHeads, numVHeads, kHeadDim, vHeadDim)
	}

	return s.matVec(wo, out)
}

func (s *Session) runDenseMLP(op *DenseMLPOp, blockName string, layer int, hidden []float32) ([]float32, error) {
	return s.evalMLP(op.GateRole, op.UpRole, op.DownRole, op.Activation, blockName, layer, -1, hidden)
}

func (s *Session) runMoE(op *MoEOp, blockName string, layer int, hidden []float32) ([]float32, error) {
	wr, ok, err := s.weights.Resolve(s.graph.TensorBindings, op.RouterRole, blockName, layer, -1)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve moe router %q: %w", op.RouterRole, err)
	}
	routerLogits, err := s.matVec(wr, hidden)
	if err != nil {
		return nil, err
	}
	if len(routerLogits) != op.NumExperts {
		return nil, fmt.Errorf("moe router output len %d != num_experts %d", len(routerLogits), op.NumExperts)
	}
	probs := softmax(routerLogits)

	type expertChoice struct {
		idx  int
		prob float32
	}
	choices := make([]expertChoice, op.NumExperts)
	for i, p := range probs {
		choices[i] = expertChoice{idx: i, prob: p}
	}
	sort.Slice(choices, func(i, j int) bool {
		if choices[i].prob != choices[j].prob {
			return choices[i].prob > choices[j].prob
		}
		return choices[i].idx < choices[j].idx
	})
	selected := choices[:op.TopK]

	if op.NormTopKProb {
		var sum float64
		for _, c := range selected {
			sum += float64(c.prob)
		}
		if sum > 0 {
			for i := range selected {
				selected[i].prob = float32(float64(selected[i].prob) / sum)
			}
		}
	}

	acc := make([]float32, len(hidden))
	for _, c := range selected {
		eOut, err := s.evalMLP(op.GateRole, op.UpRole, op.DownRole, op.Activation, blockName, layer, c.idx, hidden)
		if err != nil {
			return nil, fmt.Errorf("expert %d: %w", c.idx, err)
		}
		s.backend.ResidualAdd(acc, eOut, float64(c.prob))
	}

	if op.SharedUpRole != "" && op.SharedDownRole != "" {
		wUp, upOK, upErr := s.weights.Resolve(s.graph.TensorBindings, op.SharedUpRole, blockName, layer, -1)
		if upErr != nil {
			return nil, upErr
		}
		wDown, downOK, downErr := s.weights.Resolve(s.graph.TensorBindings, op.SharedDownRole, blockName, layer, -1)
		if downErr != nil {
			return nil, downErr
		}
		if upOK && downOK {
			var wGate Tensor
			var hasGate bool
			if op.SharedGateRole != "" {
				var gErr error
				wGate, hasGate, gErr = s.weights.Resolve(s.graph.TensorBindings, op.SharedGateRole, blockName, layer, -1)
				if gErr != nil {
					return nil, gErr
				}
			}
			sharedOut, err := s.evalMLPTensors(wGate, hasGate, wUp, wDown, op.Activation, -1, hidden)
			if err != nil {
				return nil, fmt.Errorf("shared expert: %w", err)
			}
			s.backend.ResidualAdd(acc, sharedOut, 1.0)
		}
	}

	return acc, nil
}

func (s *Session) evalMLP(gateRole, upRole, downRole, activation, blockName string, layer, expert int, hidden []float32) ([]float32, error) {
	wUp, ok, err := s.weights.Resolve(s.graph.TensorBindings, upRole, blockName, layer, expert)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve up_proj %q: %w", upRole, err)
	}
	wDown, ok, err := s.weights.Resolve(s.graph.TensorBindings, downRole, blockName, layer, expert)
	if err != nil || !ok {
		return nil, fmt.Errorf("resolve down_proj %q: %w", downRole, err)
	}
	var (
		wGate   Tensor
		hasGate bool
	)
	if gateRole != "" {
		wGate, hasGate, err = s.weights.Resolve(s.graph.TensorBindings, gateRole, blockName, layer, expert)
		if err != nil {
			return nil, fmt.Errorf("resolve gate_proj %q: %w", gateRole, err)
		}
	}
	return s.evalMLPTensors(wGate, hasGate, wUp, wDown, activation, expert, hidden)
}

func (s *Session) evalMLPTensors(wGate Tensor, hasGate bool, wUp, wDown Tensor, activation string, expert int, hidden []float32) ([]float32, error) {
	matVecFn := func(w Tensor, x []float32) ([]float32, error) {
		if expert >= 0 {
			return s.routedExpertMatVec(w, x, expert)
		}
		return s.matVec(w, x)
	}
	up, err := matVecFn(wUp, hidden)
	if err != nil {
		return nil, err
	}
	act := strings.ToLower(strings.TrimSpace(activation))
	if act == "" {
		if hasGate {
			act = "swiglu"
		} else {
			act = "silu"
		}
	}

	var gate []float32
	switch act {
	case "swiglu", "geglu":
		if !hasGate {
			return nil, fmt.Errorf("%s requires gate_proj weight", act)
		}
		gate, err = matVecFn(wGate, hidden)
		if err != nil {
			return nil, err
		}
	case "gelu", "silu":
	default:
		return nil, fmt.Errorf("unsupported mlp activation %q", activation)
	}

	mid := make([]float32, len(up))
	s.backend.ActivationMul(mid, gate, up, act)
	return matVecFn(wDown, mid)
}

func (s *Session) runResidual(op *ResidualOp, hidden []float32, ctx *blockExecContext) ([]float32, error) {
	if op.SaveAnchor != "" {
		ctx.anchors[op.SaveAnchor] = cloneSlice(hidden)
	}
	if op.AddFrom != "" {
		anchor, ok := ctx.anchors[op.AddFrom]
		if !ok {
			return nil, fmt.Errorf("residual anchor %q not found", op.AddFrom)
		}
		if len(anchor) != len(hidden) {
			return nil, fmt.Errorf("residual anchor %q len %d != hidden len %d", op.AddFrom, len(anchor), len(hidden))
		}
		scale := op.Scale
		if scale == 0 {
			scale = 1.0
		}
		out := cloneSlice(hidden)
		s.backend.ResidualAdd(out, anchor, scale)
		return out, nil
	}
	return hidden, nil
}

func (s *Session) routedExpertMatVec(w Tensor, x []float32, expert int) ([]float32, error) {
	if len(w.Shape) != 2 {
		return nil, fmt.Errorf("matVec expects 2D weight, got shape %v", w.Shape)
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if cols != len(x) {
		return nil, fmt.Errorf("matVec weight cols %d != input len %d", cols, len(x))
	}
	if len(w.Data) != rows*cols {
		return nil, fmt.Errorf("matVec weight data len %d != %d*%d", len(w.Data), rows, cols)
	}
	out := make([]float32, rows)
	if re, ok := s.backend.(interface {
		RoutedExpertMatVec(dst, x, weight []float32, outDim, inDim, expert int)
	}); ok {
		re.RoutedExpertMatVec(out, x, w.Data, rows, cols, expert)
		return out, nil
	}
	s.backend.MatVec(out, x, w.Data, rows, cols)
	return out, nil
}

func (s *Session) matVec(w Tensor, x []float32) ([]float32, error) {
	if len(w.Shape) != 2 {
		return nil, fmt.Errorf("matVec expects 2D weight, got shape %v", w.Shape)
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if cols != len(x) {
		return nil, fmt.Errorf("matVec weight cols %d != input len %d", cols, len(x))
	}
	if len(w.Data) != rows*cols {
		return nil, fmt.Errorf("matVec weight data len %d != %d*%d", len(w.Data), rows, cols)
	}
	out := make([]float32, rows)
	s.backend.MatVec(out, x, w.Data, rows, cols)
	return out, nil
}

func (s *Session) applyPerHeadRMSNorm(x []float32, numHeads, headDim int, w []float32, eps float64) {
	tmp := make([]float32, headDim)
	for h := 0; h < numHeads; h++ {
		seg := x[h*headDim : (h+1)*headDim]
		s.backend.RMSNorm(tmp, seg, w, eps, false)
		copy(seg, tmp)
	}
}

func dotF64(a, b []float32) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func l2NormalizeInPlace(x []float32, eps float64) {
	var sumSq float64
	for _, v := range x {
		fv := float64(v)
		sumSq += fv * fv
	}
	invNorm := 1.0 / math.Sqrt(sumSq+eps)
	for i, v := range x {
		x[i] = float32(float64(v) * invNorm)
	}
}

func softmax(x []float32) []float32 {
	out := make([]float32, len(x))
	if len(x) == 0 {
		return out
	}
	maxVal := float64(x[0])
	for _, v := range x[1:] {
		if float64(v) > maxVal {
			maxVal = float64(v)
		}
	}
	var sum float64
	exps := make([]float64, len(x))
	for i, v := range x {
		e := math.Exp(float64(v) - maxVal)
		exps[i] = e
		sum += e
	}
	for i, e := range exps {
		out[i] = float32(e / sum)
	}
	return out
}

func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func softplus(x float64) float64 {
	if x > 20.0 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

func silu(x float32) float32 {
	fx := float64(x)
	return float32(fx / (1.0 + math.Exp(-fx)))
}

func gelu(x float32) float32 {
	fx := float64(x)
	const c = 0.7978845608028654 // sqrt(2/pi)
	return float32(0.5 * fx * (1.0 + math.Tanh(c*(fx+0.044715*fx*fx*fx))))
}
