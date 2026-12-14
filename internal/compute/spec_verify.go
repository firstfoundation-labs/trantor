package compute

import (
	"errors"
	"fmt"
	"math"
)

// HostFallbackStageSpecVerify labels a device backend's spec-verify attention
// that ran on the CPU reference because the backend has no verify kernel.
const HostFallbackStageSpecVerify = "spec_verify_attention"

// ErrSpecVerifyDeviceOnly is the sentinel under a device-only spec-verify call
// whose backend would hand the attention to the CPU reference.
var ErrSpecVerifyDeviceOnly = errors.New("compute: device-only spec-verify refuses the CPU reference")

// specVerifyHostReferenceBackend marks a device backend whose SpecVerifyAttention
// is the CPU reference, not a device kernel.
type specVerifyHostReferenceBackend interface {
	specVerifyRunsOnHost()
}

func init() { DeclareHostFallbackStage(HostFallbackStageSpecVerify) }

// SpecVerifyBackend is the optional capability interface a backend implements
// to run split-KV multi-query speculative verify attention (#11100).
type SpecVerifyBackend interface {
	Backend
	SpecVerifyAttention(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error
}

// SpecVerifyAttentionBackend exposes the speculative verify attention kernel method.
type SpecVerifyAttentionBackend interface {
	SpecVerifyAttention(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error
}

// specVerifyAttentionHost is the byte-for-byte CPU reference implementation for
// split-KV multi-query speculative verify attention (#11100).
// q is [qLen, nH, d], k is [kvLen, nHkv, d], v is [kvLen, nHkv, d], out is [qLen, nH, d].
// Causal masking is applied: each draft query token qi attends to all prefix keys
// plus preceding draft tokens up to qi (prefix = kvLen - qLen).
func specVerifyAttentionHost(q, k, v, out []float32, qLen, kvLen, nH, nHkv, d int, scale float32) error {
	if qLen <= 0 || kvLen <= 0 || kvLen < qLen {
		return fmt.Errorf("compute: specVerifyAttentionHost invalid lengths qLen=%d kvLen=%d", qLen, kvLen)
	}
	if nH <= 0 || nHkv <= 0 || (nH%nHkv) != 0 {
		return fmt.Errorf("compute: specVerifyAttentionHost invalid heads nH=%d nHkv=%d", nH, nHkv)
	}
	if d <= 0 {
		return fmt.Errorf("compute: specVerifyAttentionHost invalid head dim d=%d", d)
	}
	if scale <= 0 {
		scale = float32(1.0 / math.Sqrt(float64(d)))
	}
	grp := nH / nHkv
	w := nHkv * d
	prefix := kvLen - qLen

	// Clear out
	for i := range out {
		out[i] = 0
	}

	scores := make([]float32, kvLen)

	for qi := 0; qi < qLen; qi++ {
		attendLen := prefix + qi + 1
		if attendLen > kvLen {
			attendLen = kvLen
		}

		for h := 0; h < nH; h++ {
			kvh := h / grp
			qh := q[(qi*nH+h)*d : (qi*nH+h+1)*d]

			for j := 0; j < attendLen; j++ {
				kj := k[j*w+kvh*d : j*w+(kvh+1)*d]
				scores[j] = dot(qh, kj) * scale
			}

			softmaxInPlace(scores[:attendLen])

			oh := out[(qi*nH+h)*d : (qi*nH+h+1)*d]
			for j := 0; j < attendLen; j++ {
				vj := v[j*w+kvh*d : j*w+(kvh+1)*d]
				weight := scores[j]
				for dim := 0; dim < d; dim++ {
					oh[dim] += weight * vj[dim]
				}
			}
		}
	}
	return nil
}

// SpecVerifyAttention on cpuBackend is the CPU Reference implementation (#11100).
func (c *cpuBackend) SpecVerifyAttention(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	if q == nil || k == nil || v == nil || out == nil {
		return fmt.Errorf("compute: SpecVerifyAttention nil tensor argument")
	}
	if qLen <= 0 || kvLen <= 0 || kvLen < qLen {
		return fmt.Errorf("compute: SpecVerifyAttention invalid lengths qLen=%d kvLen=%d", qLen, kvLen)
	}
	if nH <= 0 || nHkv <= 0 || (nH%nHkv) != 0 {
		return fmt.Errorf("compute: SpecVerifyAttention invalid heads nH=%d nHkv=%d", nH, nHkv)
	}
	if d <= 0 {
		return fmt.Errorf("compute: SpecVerifyAttention invalid head dim d=%d", d)
	}
	expectedQ := qLen * nH * d
	expectedKV := kvLen * nHkv * d
	if q.Numel() != expectedQ {
		return fmt.Errorf("compute: SpecVerifyAttention q numel %d != expected %d", q.Numel(), expectedQ)
	}
	if k.Numel() != expectedKV {
		return fmt.Errorf("compute: SpecVerifyAttention k numel %d != expected %d", k.Numel(), expectedKV)
	}
	if v.Numel() != expectedKV {
		return fmt.Errorf("compute: SpecVerifyAttention v numel %d != expected %d", v.Numel(), expectedKV)
	}

	qf := c.f32(*q)
	kf := c.f32(*k)
	vf := c.f32(*v)

	outSlice := make([]float32, expectedQ)
	scale := float32(1.0 / math.Sqrt(float64(d)))
	if err := specVerifyAttentionHost(qf, kf, vf, outSlice, qLen, kvLen, nH, nHkv, d, scale); err != nil {
		return err
	}
	*out = c.result([]int{qLen, nH, d}, outSlice)
	return nil
}

// SpecVerifyAttention executes split-KV multi-query speculative verify attention (#11100).
// If the backend owning q has a verify kernel it dispatches there; otherwise the
// CPU reference runs, counted as a host fallback when q lives on a device backend.
func SpecVerifyAttention(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	return specVerifyAttention(false, q, k, v, out, qLen, kvLen, nH, nHkv, d)
}

// SpecVerifyAttentionDeviceOnly is SpecVerifyAttention for a device-only session:
// a device backend with no verify kernel refuses with ErrSpecVerifyDeviceOnly
// instead of running the CPU reference.
func SpecVerifyAttentionDeviceOnly(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	return specVerifyAttention(true, q, k, v, out, qLen, kvLen, nH, nHkv, d)
}

func specVerifyAttention(deviceOnly bool, q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	if q == nil {
		return fmt.Errorf("compute: SpecVerifyAttention nil q tensor")
	}
	be := q.Backend()
	if be == nil {
		be = Default()
	}
	_, hostReference := be.(specVerifyHostReferenceBackend)
	svb, ok := be.(SpecVerifyBackend)
	if ok && !hostReference {
		return svb.SpecVerifyAttention(q, k, v, out, qLen, kvLen, nH, nHkv, d)
	}
	if !be.Caps().DeviceMemory && !hostReference {
		return specVerifyReference(q, k, v, out, qLen, kvLen, nH, nHkv, d)
	}
	if deviceOnly {
		CountHostFallback(HostFallbackStageSpecVerify)
		return fmt.Errorf("%w: backend %s has no verify kernel", ErrSpecVerifyDeviceOnly, be.Name())
	}
	return specVerifyOnHost(q, k, v, out, qLen, kvLen, nH, nHkv, d)
}

// specVerifyOnHost is a device backend's counted hand-off to the CPU reference.
func specVerifyOnHost(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	CountHostFallback(HostFallbackStageSpecVerify)
	return specVerifyReference(q, k, v, out, qLen, kvLen, nH, nHkv, d)
}

func specVerifyReference(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	ref, ok := Default().(SpecVerifyBackend)
	if !ok {
		return fmt.Errorf("compute: Default backend does not implement SpecVerifyBackend")
	}
	return ref.SpecVerifyAttention(q, k, v, out, qLen, kvLen, nH, nHkv, d)
}

const (
	SpecStreamDraft    uint64 = 0xD2B74407B1CE6E93
	SpecStreamAccept   uint64 = 0xCA5A826395121157
	SpecStreamResidual uint64 = 0x9E6C63D0676A9A99
)

func specCoordMix(x uint64) uint64 {
	x ^= x >> 31
	x *= 0xBF58476D1CE4E5B9
	x ^= x >> 29
	x *= 0x94D049BB133111EB
	x ^= x >> 32
	return x
}

func SpecCoordU01(seed uint64, pos int64, stream uint64, tok uint32) float64 {
	p := uint64(uint32(pos))
	t := uint64(tok)
	h := specCoordMix(specCoordMix(seed^stream) ^ (p * 0x9E3779B97F4A7C15) ^ (t * 0xD1B54A32D192ED03))
	return (float64(h>>41) + 0.5) * (1.0 / 8388608.0)
}

type SpeculativeAcceptInput struct {
	TargetLogits Tensor
	DraftTokens  []int32
	DraftDists   []DraftDistribution
	Vocab        int
	Position     int64
	Temp         float32
	Seed         uint64
}

type SpeculativeAcceptResult struct {
	Accepted   int
	Keep       int
	NextPos    int64
	NextAnchor int32
	Emitted    []int32
}

type SpeculativeAcceptBackend interface {
	SpeculativeAcceptRound(req SpeculativeAcceptInput) (SpeculativeAcceptResult, bool, error)
}

func specSoftmaxRow(logits []float32, temp float32) (probs []float64, argmax int32) {
	n := len(logits)
	probs = make([]float64, n)
	if n == 0 {
		return probs, -1
	}
	maxV := logits[0]
	for i := 1; i < n; i++ {
		if logits[i] > maxV {
			maxV = logits[i]
			argmax = int32(i)
		}
	}
	if temp <= 0 {
		probs[argmax] = 1
		return probs, argmax
	}
	invTemp := 1.0 / float64(temp)
	var sum float64
	for i, v := range logits {
		e := math.Exp((float64(v) - float64(maxV)) * invTemp)
		probs[i] = e
		sum += e
	}
	if sum > 0 {
		inv := 1.0 / sum
		for i := range probs {
			probs[i] *= inv
		}
	}
	return probs, argmax
}

func SpeculativeAcceptRoundHost(targetLogits [][]float32, draftTokens []int32, draftDists []DraftDistribution, pos int64, temp float32, seed uint64) (SpeculativeAcceptResult, error) {
	nDraft := len(draftTokens)
	if len(targetLogits) != nDraft+1 {
		return SpeculativeAcceptResult{}, fmt.Errorf("compute: speculative accept target rows=%d, want %d", len(targetLogits), nDraft+1)
	}
	if temp > 0 && len(draftDists) < nDraft {
		return SpeculativeAcceptResult{}, fmt.Errorf("compute: speculative accept draft distributions=%d < nDraft=%d", len(draftDists), nDraft)
	}
	for i, row := range targetLogits {
		if len(row) == 0 {
			return SpeculativeAcceptResult{}, fmt.Errorf("compute: speculative accept empty target row %d", i)
		}
		for _, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 1) {
				return SpeculativeAcceptResult{}, fmt.Errorf("compute: speculative accept non-finite logit on row %d", i)
			}
		}
	}

	emitted := make([]int32, 0, nDraft+1)
	accepted := 0
	if temp <= 0 {
		for accepted < nDraft {
			_, arg := specSoftmaxRow(targetLogits[accepted], 0)
			if arg != draftTokens[accepted] {
				break
			}
			emitted = append(emitted, draftTokens[accepted])
			accepted++
		}
		_, nextTok := specSoftmaxRow(targetLogits[accepted], 0)
		emitted = append(emitted, nextTok)
		return SpeculativeAcceptResult{
			Accepted:   accepted,
			Keep:       accepted + 1,
			NextPos:    pos + int64(accepted+1),
			NextAnchor: nextTok,
			Emitted:    emitted,
		}, nil
	}

	var rejProbs []float64
	var rejArg int32
	for accepted < nDraft {
		tok := draftTokens[accepted]
		probs, arg := specSoftmaxRow(targetLogits[accepted], temp)
		var p float64
		if int(tok) >= 0 && int(tok) < len(probs) {
			p = probs[tok]
		}
		q := float64(draftDists[accepted].ProbOf(tok))
		u := SpecCoordU01(seed, pos+int64(accepted), SpecStreamAccept, uint32(tok))
		keep := p > 0
		if q > 0 {
			keep = p >= q*u
		}
		if !keep {
			rejProbs, rejArg = probs, arg
			break
		}
		emitted = append(emitted, tok)
		accepted++
	}

	chosen := rejArg
	if accepted < nDraft {
		var resMass float64
		for x, px := range rejProbs {
			qx := float64(draftDists[accepted].ProbOf(int32(x)))
			if px > qx {
				resMass += px - qx
			}
		}
		if resMass > 0 {
			target := SpecCoordU01(seed, pos+int64(accepted), SpecStreamResidual, 0) * resMass
			var acc float64
			for x, px := range rejProbs {
				qx := float64(draftDists[accepted].ProbOf(int32(x)))
				if px > qx {
					acc += px - qx
					chosen = int32(x)
					if acc >= target {
						break
					}
				}
			}
		}
	} else {
		bonusProbs, bonusArg := specSoftmaxRow(targetLogits[accepted], temp)
		chosen = bonusArg
		target := SpecCoordU01(seed, pos+int64(accepted), SpecStreamDraft, 0)
		var acc float64
		for x, px := range bonusProbs {
			acc += px
			chosen = int32(x)
			if acc >= target {
				break
			}
		}
	}

	emitted = append(emitted, chosen)
	return SpeculativeAcceptResult{
		Accepted:   accepted,
		Keep:       accepted + 1,
		NextPos:    pos + int64(accepted+1),
		NextAnchor: chosen,
		Emitted:    emitted,
	}, nil
}

func SpeculativeAcceptRound(req SpeculativeAcceptInput) (SpeculativeAcceptResult, error) {
	if be := req.TargetLogits.Backend(); be != nil {
		if sb, ok := be.(SpeculativeAcceptBackend); ok {
			if res, used, err := sb.SpeculativeAcceptRound(req); used || err != nil {
				return res, err
			}
		}
	}
	cpu, ok := Default().(*cpuBackend)
	if !ok {
		return SpeculativeAcceptResult{}, fmt.Errorf("compute: speculative accept requires cpu or CUDA backend")
	}
	vocab := req.Vocab
	nDraft := len(req.DraftTokens)
	if vocab <= 0 && len(req.TargetLogits.Shape) >= 2 {
		vocab = req.TargetLogits.Shape[len(req.TargetLogits.Shape)-1]
	}
	if vocab <= 0 || req.TargetLogits.Numel() < (nDraft+1)*vocab {
		return SpeculativeAcceptResult{}, fmt.Errorf("compute: speculative accept invalid tensor shape=%v vocab=%d nDraft=%d", req.TargetLogits.Shape, vocab, nDraft)
	}
	flat := cpu.f32(req.TargetLogits)
	rows := make([][]float32, nDraft+1)
	for i := range rows {
		rows[i] = flat[i*vocab : (i+1)*vocab]
	}
	return SpeculativeAcceptRoundHost(rows, req.DraftTokens, req.DraftDists, req.Position, req.Temp, req.Seed)
}
