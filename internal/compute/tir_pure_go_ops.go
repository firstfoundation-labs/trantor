package compute

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
)

const (
	TIRTop2LogitsPacketSize          = 24
	DefaultTIRSmallBatchExpertBudget = 40
)

type TIRWireSavingsReport struct {
	VocabSize          int     `json:"vocab_size"`
	NumRanks           int     `json:"num_ranks"`
	AllGatherBytes     int     `json:"all_gather_bytes"`
	Top2ReductionBytes int     `json:"top2_reduction_bytes"`
	SavedBytes         int     `json:"saved_bytes"`
	SavingsPercentage  float64 `json:"savings_percentage"`
}

func ComputeTIRGreedyWireSavings(vocabSize int, numRanks int) TIRWireSavingsReport {
	allGatherBytes := vocabSize * 4
	top2Bytes := (numRanks - 1) * TIRTop2LogitsPacketSize
	if numRanks <= 1 {
		top2Bytes = 0
	}
	saved := allGatherBytes - top2Bytes
	savingsPct := 0.0
	if allGatherBytes > 0 {
		savingsPct = (float64(saved) / float64(allGatherBytes)) * 100.0
	}
	return TIRWireSavingsReport{
		VocabSize:          vocabSize,
		NumRanks:           numRanks,
		AllGatherBytes:     allGatherBytes,
		Top2ReductionBytes: top2Bytes,
		SavedBytes:         saved,
		SavingsPercentage:  savingsPct,
	}
}

func RegisterPureGoTIRFallbackOps(reg *OpDispatchRegistry) error {
	if reg == nil {
		return fmt.Errorf("compute: nil OpDispatchRegistry")
	}
	entries := []OpKernelEntry{
		{
			Key: OpDispatchKey{
				OpID:    OpRMSNorm,
				DType:   OpDTypeFP32,
				Layout:  OpLayoutRowMajor,
				Backend: OpBackendCPU,
				Arch:    "generic",
			},
			Symbol: "tir_cpu_rmsnorm_f32",
			Source: "tir_pure_go",
			Invoke: invokePureGoRMSNorm,
		},
		{
			Key: OpDispatchKey{
				OpID:    OpResidualAdd,
				DType:   OpDTypeFP32,
				Layout:  OpLayoutRowMajor,
				Backend: OpBackendCPU,
				Arch:    "generic",
			},
			Symbol: "tir_cpu_residual_add_f32",
			Source: "tir_pure_go",
			Invoke: invokePureGoResidualAdd,
		},
		{
			Key: OpDispatchKey{
				OpID:    OpSwiGLU,
				DType:   OpDTypeFP32,
				Layout:  OpLayoutRowMajor,
				Backend: OpBackendCPU,
				Arch:    "generic",
			},
			Symbol: "tir_cpu_swiglu_f32",
			Source: "tir_pure_go",
			Invoke: invokePureGoSwiGLU,
		},
		{
			Key: OpDispatchKey{
				OpID:    OpArgmax,
				DType:   OpDTypeFP32,
				Layout:  OpLayoutRowMajor,
				Backend: OpBackendCPU,
				Arch:    "generic",
			},
			Symbol: "tir_cpu_argmax_f32",
			Source: "tir_pure_go",
			Invoke: invokePureGoArgmax,
		},
		{
			Key: OpDispatchKey{
				OpID:    OpRoutedExpertGEMV,
				DType:   OpDTypeFP32,
				Layout:  OpLayoutRowMajor,
				Backend: OpBackendCPU,
				Arch:    "generic",
			},
			Symbol: "tir_cpu_routed_expert_budget",
			Source: "tir_pure_go",
			Invoke: invokePureGoRoutedExpertBudget,
		},
	}
	for _, entry := range entries {
		if _, err := reg.Register(entry); err != nil {
			return err
		}
	}
	return nil
}

func invokePureGoRMSNorm(_ context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
	x, _ := req.Params["x"].([]float32)
	w, _ := req.Params["w"].([]float32)
	out, _ := req.Params["out"].([]float32)
	eps := float32(1e-5)
	if v, ok := req.Params["eps"].(float32); ok && v > 0 {
		eps = v
	}
	if len(x) == 0 || len(x) != len(w) || len(x) != len(out) {
		return OpInvokeResult{}, fmt.Errorf("compute: tir rmsnorm dimension mismatch x=%d w=%d out=%d", len(x), len(w), len(out))
	}
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	for i := range x {
		out[i] = x[i] * inv * w[i]
	}
	return OpInvokeResult{OutputDigest: digestFloat32Slice(out)}, nil
}

func invokePureGoResidualAdd(_ context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
	a, _ := req.Params["a"].([]float32)
	b, _ := req.Params["b"].([]float32)
	out, _ := req.Params["out"].([]float32)
	if len(a) == 0 || len(a) != len(b) || len(a) != len(out) {
		return OpInvokeResult{}, fmt.Errorf("compute: tir residual_add dimension mismatch a=%d b=%d out=%d", len(a), len(b), len(out))
	}
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return OpInvokeResult{OutputDigest: digestFloat32Slice(out)}, nil
}

func invokePureGoSwiGLU(_ context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
	gate, _ := req.Params["gate"].([]float32)
	up, _ := req.Params["up"].([]float32)
	out, _ := req.Params["out"].([]float32)
	if len(gate) == 0 || len(gate) != len(up) || len(gate) != len(out) {
		return OpInvokeResult{}, fmt.Errorf("compute: tir swiglu dimension mismatch gate=%d up=%d out=%d", len(gate), len(up), len(out))
	}
	for i := range gate {
		g := float64(gate[i])
		silu := g / (1.0 + math.Exp(-g))
		out[i] = float32(silu * float64(up[i]))
	}
	return OpInvokeResult{OutputDigest: digestFloat32Slice(out)}, nil
}

func invokePureGoArgmax(_ context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
	logits, _ := req.Params["logits"].([]float32)
	if len(logits) == 0 {
		return OpInvokeResult{}, fmt.Errorf("compute: tir argmax empty logits")
	}
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	if idxOut, ok := req.Params["best_index"].(*int); ok && idxOut != nil {
		*idxOut = bestIdx
	}
	if valOut, ok := req.Params["best_value"].(*float32); ok && valOut != nil {
		*valOut = bestVal
	}
	return OpInvokeResult{OutputDigest: fmt.Sprintf("argmax:%d:%08x", bestIdx, math.Float32bits(bestVal))}, nil
}

func invokePureGoRoutedExpertBudget(_ context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
	uniqueExperts, _ := req.Params["unique_experts"].(int)
	budget := DefaultTIRSmallBatchExpertBudget
	if b, ok := req.Params["budget"].(int); ok && b > 0 {
		budget = b
	}
	fits := uniqueExperts <= budget
	if fitsOut, ok := req.Params["within_budget"].(*bool); ok && fitsOut != nil {
		*fitsOut = fits
	}
	return OpInvokeResult{OutputDigest: fmt.Sprintf("expert_budget:%d/%d:%t", uniqueExperts, budget, fits)}, nil
}

func digestFloat32Slice(vals []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, v := range vals {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		_, _ = h.Write(buf[:])
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}
