package modelgraph

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"

	"firstfoundation.si/trantor/internal/compute"
)

const OpLinearGEMV compute.OpID = "linear_gemv"

type BackendBridgeStats struct {
	RegistryHits uint64 `json:"registry_hits"`
	FallbackHits uint64 `json:"fallback_hits"`
	Errors       uint64 `json:"errors"`
}

type BackendBridge struct {
	Registry    *compute.OpDispatchRegistry
	Backend     compute.OpBackend
	Arch        string
	ModelFamily string
	Fallback    OpBackend

	RegistryHits atomic.Uint64
	FallbackHits atomic.Uint64
	Errors       atomic.Uint64
}

var _ OpBackend = (*BackendBridge)(nil)

func NewBackendBridge(reg *compute.OpDispatchRegistry, backend compute.OpBackend, arch, modelFamily string) *BackendBridge {
	if backend == "" {
		backend = compute.OpBackendCPU
	}
	if arch == "" {
		arch = "*"
	}
	return &BackendBridge{
		Registry:    reg,
		Backend:     backend,
		Arch:        arch,
		ModelFamily: modelFamily,
		Fallback:    ScalarF32Backend{},
	}
}

func (b *BackendBridge) fallback() OpBackend {
	if b != nil && b.Fallback != nil {
		return b.Fallback
	}
	return ScalarF32Backend{}
}

func (b *BackendBridge) Stats() BackendBridgeStats {
	if b == nil {
		return BackendBridgeStats{}
	}
	return BackendBridgeStats{
		RegistryHits: b.RegistryHits.Load(),
		FallbackHits: b.FallbackHits.Load(),
		Errors:       b.Errors.Load(),
	}
}

func (b *BackendBridge) makeRequest(op compute.OpID, rows, cols int, params map[string]any) compute.OpInvokeRequest {
	backend := b.Backend
	if backend == "" {
		backend = compute.OpBackendCPU
	}
	arch := b.Arch
	if arch == "" {
		arch = "*"
	}
	return compute.OpInvokeRequest{
		ModelFamily: b.ModelFamily,
		Key: compute.OpDispatchKey{
			OpID:    op,
			DType:   compute.OpDTypeFP32,
			Layout:  compute.OpLayoutRowMajor,
			Backend: backend,
			Arch:    arch,
		},
		Rows:   rows,
		Cols:   cols,
		Params: params,
	}
}

func (b *BackendBridge) dispatchVec(op compute.OpID, rows, cols, expectedLen int, params map[string]any) ([]float32, bool) {
	if b == nil || b.Registry == nil {
		if b != nil {
			b.FallbackHits.Add(1)
		}
		return nil, false
	}
	req := b.makeRequest(op, rows, cols, params)
	_, err := b.Registry.Dispatch(context.Background(), req)
	if err == nil {
		if out, ok := req.Params["out"].([]float32); ok && len(out) == expectedLen {
			b.RegistryHits.Add(1)
			return out, true
		}
	} else if !errors.Is(err, compute.ErrOpDispatchNotFound) {
		b.Errors.Add(1)
	}
	b.FallbackHits.Add(1)
	return nil, false
}

func (b *BackendBridge) RMSNorm(dst, x, weight []float32, eps float64, unitOffset bool) {
	if out, ok := b.dispatchVec(compute.OpRMSNorm, 1, len(x), len(x), map[string]any{
		"x":           x,
		"w":           weight,
		"eps":         eps,
		"unit_offset": unitOffset,
	}); ok {
		copy(dst, out)
		return
	}
	b.fallback().RMSNorm(dst, x, weight, eps, unitOffset)
}

func (b *BackendBridge) LayerNorm(dst, x, weight, bias []float32, eps float64) {
	b.fallback().LayerNorm(dst, x, weight, bias, eps)
}

func (b *BackendBridge) MatVec(dst, x, weight []float32, outDim, inDim int) {
	if out, ok := b.dispatchVec(OpLinearGEMV, outDim, inDim, outDim, map[string]any{
		"w":     weight,
		"shape": []int{outDim, inDim},
		"x":     x,
		"rows":  outDim,
		"cols":  inDim,
	}); ok {
		copy(dst, out)
		return
	}
	b.fallback().MatVec(dst, x, weight, outDim, inDim)
}

func (b *BackendBridge) RoutedExpertMatVec(dst, x, weight []float32, outDim, inDim, expert int) {
	if out, ok := b.dispatchVec(compute.OpRoutedExpertGEMV, outDim, inDim, outDim, map[string]any{
		"w":      weight,
		"shape":  []int{outDim, inDim},
		"x":      x,
		"rows":   outDim,
		"cols":   inDim,
		"expert": expert,
	}); ok {
		copy(dst, out)
		return
	}
	b.fallback().MatVec(dst, x, weight, outDim, inDim)
}

func (b *BackendBridge) AddBias(dst, bias []float32) {
	b.fallback().AddBias(dst, bias)
}

func (b *BackendBridge) ApplyRoPE(vec []float32, numHeads, headDim, pos int, theta, partialFactor float64, interleaved bool) {
	if partialFactor <= 0 || partialFactor > 1.0 {
		partialFactor = 1.0
	}
	rotDim := int(float64(headDim) * partialFactor)
	rotDim &^= 1
	if rotDim <= 0 {
		return
	}
	if out, ok := b.dispatchVec(compute.OpRoPE, numHeads, headDim, len(vec), map[string]any{
		"x":              cloneSlice(vec),
		"num_heads":      numHeads,
		"head_dim":       headDim,
		"rot_dim":        rotDim,
		"partial_factor": partialFactor,
		"pos":            pos,
		"theta":          theta,
		"interleaved":    interleaved,
	}); ok {
		copy(vec, out)
		return
	}
	b.fallback().ApplyRoPE(vec, numHeads, headDim, pos, theta, partialFactor, interleaved)
}

func (b *BackendBridge) AttentionStep(out, q []float32, kCache, vCache [][]float32, numHeads, numKVHeads, headDim int, scale, logitCap float64) {
	b.fallback().AttentionStep(out, q, kCache, vCache, numHeads, numKVHeads, headDim, scale, logitCap)
}

func (b *BackendBridge) GDNStep(out, q, k, v, gate, beta, decay, state []float32, numKHeads, numVHeads, kHeadDim, vHeadDim int) {
	b.fallback().GDNStep(out, q, k, v, gate, beta, decay, state, numKHeads, numVHeads, kHeadDim, vHeadDim)
}

func (b *BackendBridge) ActivationMul(dst, gate, up []float32, activation string) {
	switch strings.ToLower(strings.TrimSpace(activation)) {
	case "swiglu":
		if out, ok := b.dispatchVec(compute.OpSwiGLU, 1, len(up), len(up), map[string]any{
			"gate": gate,
			"up":   up,
		}); ok {
			copy(dst, out)
			return
		}
	case "geglu":
		if out, ok := b.dispatchVec(compute.OpBF16GELULUT, 1, len(gate), len(gate), map[string]any{
			"x": gate,
		}); ok {
			for i := range up {
				dst[i] = out[i] * up[i]
			}
			return
		}
	case "gelu":
		if out, ok := b.dispatchVec(compute.OpBF16GELULUT, 1, len(up), len(up), map[string]any{
			"x": up,
		}); ok {
			copy(dst, out)
			return
		}
	}
	b.fallback().ActivationMul(dst, gate, up, activation)
}

func (b *BackendBridge) ResidualAdd(dst, anchor []float32, scale float64) {
	if out, ok := b.dispatchVec(compute.OpResidualAdd, 1, len(dst), len(dst), map[string]any{
		"hidden": cloneSlice(dst),
		"anchor": anchor,
		"scale":  scale,
	}); ok {
		copy(dst, out)
		return
	}
	b.fallback().ResidualAdd(dst, anchor, scale)
}

func RegisterDefaultCPUKernels(reg *compute.OpDispatchRegistry) error {
	if reg == nil {
		return fmt.Errorf("modelgraph: nil op dispatch registry")
	}

	var scalar ScalarF32Backend
	entries := []compute.OpKernelEntry{
		{
			Key: compute.OpDispatchKey{
				OpID:    compute.OpRMSNorm,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_rmsnorm_f32",
			Source: "modelgraph.cpu",
			Invoke: func(_ context.Context, req compute.OpInvokeRequest) (compute.OpInvokeResult, error) {
				x, okX := req.Params["x"].([]float32)
				w, okW := req.Params["w"].([]float32)
				if !okX || !okW {
					return compute.OpInvokeResult{}, fmt.Errorf("rmsnorm kernel: missing x or w")
				}
				eps, _ := req.Params["eps"].(float64)
				unitOffset, _ := req.Params["unit_offset"].(bool)
				out := make([]float32, len(x))
				scalar.RMSNorm(out, x, w, eps, unitOffset)
				req.Params["out"] = out
				return compute.OpInvokeResult{Backend: compute.OpBackendCPU, Arch: "*"}, nil
			},
		},
		{
			Key: compute.OpDispatchKey{
				OpID:    compute.OpRoPE,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_rope_f32",
			Source: "modelgraph.cpu",
			Invoke: func(_ context.Context, req compute.OpInvokeRequest) (compute.OpInvokeResult, error) {
				x, okX := req.Params["x"].([]float32)
				numHeads, okH := req.Params["num_heads"].(int)
				headDim, okD := req.Params["head_dim"].(int)
				pos, okP := req.Params["pos"].(int)
				theta, okT := req.Params["theta"].(float64)
				if !okX || !okH || !okD || !okP || !okT {
					return compute.OpInvokeResult{}, fmt.Errorf("rope kernel: missing required params")
				}
				partialFactor, _ := req.Params["partial_factor"].(float64)
				if partialFactor <= 0 {
					if rotDim, okR := req.Params["rot_dim"].(int); okR && headDim > 0 {
						partialFactor = float64(rotDim) / float64(headDim)
					}
				}
				interleaved, _ := req.Params["interleaved"].(bool)
				out := cloneSlice(x)
				scalar.ApplyRoPE(out, numHeads, headDim, pos, theta, partialFactor, interleaved)
				req.Params["out"] = out
				return compute.OpInvokeResult{Backend: compute.OpBackendCPU, Arch: "*"}, nil
			},
		},
		{
			Key: compute.OpDispatchKey{
				OpID:    OpLinearGEMV,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_linear_gemv_f32",
			Source: "modelgraph.cpu",
			Invoke: invokeCPUMatVec,
		},
		{
			Key: compute.OpDispatchKey{
				OpID:    compute.OpSwiGLU,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_swiglu_f32",
			Source: "modelgraph.cpu",
			Invoke: func(_ context.Context, req compute.OpInvokeRequest) (compute.OpInvokeResult, error) {
				gate, okG := req.Params["gate"].([]float32)
				up, okU := req.Params["up"].([]float32)
				if !okG || !okU || len(gate) != len(up) {
					return compute.OpInvokeResult{}, fmt.Errorf("swiglu kernel: invalid gate or up")
				}
				out := make([]float32, len(up))
				scalar.ActivationMul(out, gate, up, "swiglu")
				req.Params["out"] = out
				return compute.OpInvokeResult{Backend: compute.OpBackendCPU, Arch: "*"}, nil
			},
		},
		{
			Key: compute.OpDispatchKey{
				OpID:    compute.OpBF16GELULUT,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_gelu_f32",
			Source: "modelgraph.cpu",
			Invoke: func(_ context.Context, req compute.OpInvokeRequest) (compute.OpInvokeResult, error) {
				x, okX := req.Params["x"].([]float32)
				if !okX {
					return compute.OpInvokeResult{}, fmt.Errorf("gelu kernel: missing x")
				}
				out := make([]float32, len(x))
				scalar.ActivationMul(out, nil, x, "gelu")
				req.Params["out"] = out
				return compute.OpInvokeResult{Backend: compute.OpBackendCPU, Arch: "*"}, nil
			},
		},
		{
			Key: compute.OpDispatchKey{
				OpID:    compute.OpRoutedExpertGEMV,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_routed_expert_gemv_f32",
			Source: "modelgraph.cpu",
			Invoke: invokeCPUMatVec,
		},
		{
			Key: compute.OpDispatchKey{
				OpID:    compute.OpResidualAdd,
				DType:   compute.OpDTypeFP32,
				Layout:  compute.OpLayoutRowMajor,
				Backend: compute.OpBackendCPU,
				Arch:    "*",
			},
			Symbol: "cpu_residual_add_f32",
			Source: "modelgraph.cpu",
			Invoke: func(_ context.Context, req compute.OpInvokeRequest) (compute.OpInvokeResult, error) {
				hidden, okH := req.Params["hidden"].([]float32)
				anchor, okA := req.Params["anchor"].([]float32)
				if !okH || !okA || len(hidden) != len(anchor) {
					return compute.OpInvokeResult{}, fmt.Errorf("residual_add kernel: invalid hidden or anchor")
				}
				scale, _ := req.Params["scale"].(float64)
				out := cloneSlice(hidden)
				scalar.ResidualAdd(out, anchor, scale)
				req.Params["out"] = out
				return compute.OpInvokeResult{Backend: compute.OpBackendCPU, Arch: "*"}, nil
			},
		},
	}

	for _, entry := range entries {
		if _, err := reg.Register(entry); err != nil {
			return fmt.Errorf("modelgraph: register default cpu kernel %s: %w", entry.Key.OpID, err)
		}
	}
	return nil
}

func invokeCPUMatVec(_ context.Context, req compute.OpInvokeRequest) (compute.OpInvokeResult, error) {
	wData, okW := req.Params["w"].([]float32)
	x, okX := req.Params["x"].([]float32)
	if !okW || !okX {
		return compute.OpInvokeResult{}, fmt.Errorf("matvec kernel: missing w or x")
	}
	rows, okR := req.Params["rows"].(int)
	cols, okC := req.Params["cols"].(int)
	if !okR || !okC {
		rows, cols = req.Rows, req.Cols
	}
	if cols != len(x) || len(wData) != rows*cols {
		return compute.OpInvokeResult{}, fmt.Errorf("matvec kernel: shape [%d,%d] mismatch for input len %d, data len %d", rows, cols, len(x), len(wData))
	}
	out := make([]float32, rows)
	var scalar ScalarF32Backend
	scalar.MatVec(out, x, wData, rows, cols)
	req.Params["out"] = out
	return compute.OpInvokeResult{Backend: compute.OpBackendCPU, Arch: "*"}, nil
}
