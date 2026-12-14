package compute

import (
	"fmt"
	"math"
)

// BitonicTopKEntry holds a selected value and its original token/kv index.
type BitonicTopKEntry struct {
	Value float32 `json:"value"`
	Index int32   `json:"index"`
}

// BitonicTopKReceipt records operational metrics for the persistent bitonic top-k pass.
type BitonicTopKReceipt struct {
	N           int    `json:"n"`
	K           int    `json:"k"`
	PaddedN     int    `json:"padded_n"`
	Stages      int    `json:"stages"`
	Comparisons int    `json:"comparisons"`
	Strategy    string `json:"strategy"`
}

// nextPowerOfTwo returns the smallest power of two >= n.
func nextPowerOfTwo(n int) int {
	if n <= 1 {
		return 1
	}
	p := 1
	for p < n {
		p <<= 1
	}
	return p
}

// bitonicCompare returns true if entry A outranks entry B:
// Higher value wins; NaNs are treated as -Inf; ties broken by smaller index.
func bitonicCompare(a, b BitonicTopKEntry) bool {
	aNaN := math.IsNaN(float64(a.Value))
	bNaN := math.IsNaN(float64(b.Value))

	if aNaN && bNaN {
		return a.Index < b.Index
	}
	if aNaN {
		return false // B wins
	}
	if bNaN {
		return true // A wins
	}

	if a.Value != b.Value {
		return a.Value > b.Value
	}
	// Tie-break: smaller index wins
	return a.Index < b.Index
}

// PersistentBitonicTopK selects the top-k entries from up to N elements using a deterministic
// bitonic network. Ideal for sparse indexers where k approaches N and heap-based selection degrades.
func PersistentBitonicTopK(values []float32, k int) ([]BitonicTopKEntry, BitonicTopKReceipt, error) {
	n := len(values)
	var receipt BitonicTopKReceipt

	if n == 0 {
		return nil, receipt, fmt.Errorf("values must not be empty")
	}
	if k <= 0 || k > n {
		return nil, receipt, fmt.Errorf("k=%d must be in range [1, %d]", k, n)
	}

	paddedN := nextPowerOfTwo(n)
	entries := make([]BitonicTopKEntry, paddedN)

	// Populate entries; pad remaining slots with -Inf and index -1
	for i := 0; i < n; i++ {
		entries[i] = BitonicTopKEntry{
			Value: values[i],
			Index: int32(i),
		}
	}
	for i := n; i < paddedN; i++ {
		entries[i] = BitonicTopKEntry{
			Value: float32(math.Inf(-1)),
			Index: int32(i),
		}
	}

	stages := 0
	comparisons := 0

	// Bitonic sorting network: sorts in descending order (highest first)
	for segLen := 2; segLen <= paddedN; segLen <<= 1 {
		for inc := segLen >> 1; inc > 0; inc >>= 1 {
			stages++
			for i := 0; i < paddedN; i++ {
				partner := i ^ inc
				if partner > i {
					comparisons++
					// Direction for descending bitonic sort
					dirDesc := (i & segLen) == 0
					outranks := bitonicCompare(entries[i], entries[partner])

					if (dirDesc && !outranks) || (!dirDesc && outranks) {
						entries[i], entries[partner] = entries[partner], entries[i]
					}
				}
			}
		}
	}

	result := make([]BitonicTopKEntry, k)
	copy(result, entries[:k])

	receipt = BitonicTopKReceipt{
		N:           n,
		K:           k,
		PaddedN:     paddedN,
		Stages:      stages,
		Comparisons: comparisons,
		Strategy:    "bitonic-persistent",
	}

	return result, receipt, nil
}

const (
	SamplingBitonicDefaultK = 20
	SamplingBitonicMaxK     = 32
)

type DraftDistribution struct {
	Vocab        int
	Count        int
	GreedyID     int32
	IDs          [SamplingBitonicMaxK]int32
	Probs        [SamplingBitonicMaxK]float32
	MaxLogit     float32
	TotalExpSum  float32
	RetainedMass float32
	Flags        uint32
}

func (d DraftDistribution) ProbOf(id int32) float32 {
	for i := 0; i < d.Count; i++ {
		if d.IDs[i] == id {
			return d.Probs[i]
		}
	}
	return 0
}

func (d DraftDistribution) CollisionProb() float64 {
	var sum float64
	for i := 0; i < d.Count; i++ {
		p := float64(d.Probs[i])
		sum += p * p
	}
	return sum
}

func (d DraftDistribution) Sample(u float64) int32 {
	if d.Count <= 0 {
		return d.GreedyID
	}
	if u <= 0 {
		return d.IDs[0]
	}
	var acc float64
	for i := 0; i < d.Count; i++ {
		acc += float64(d.Probs[i])
		if acc >= u {
			return d.IDs[i]
		}
	}
	return d.IDs[d.Count-1]
}

type WarpBitonicTop20Backend interface {
	SampleWarpBitonicTop20(logits Tensor, topK int, temp, minP, topP float32) (DraftDistribution, bool, error)
}

func bitonicSort32Asc(keys *[32]BitonicTopKEntry) {
	for segLen := 2; segLen <= 32; segLen <<= 1 {
		for inc := segLen >> 1; inc > 0; inc >>= 1 {
			for lane := 0; lane < 32; lane++ {
				partner := lane ^ inc
				if partner <= lane {
					continue
				}
				asc := (lane & segLen) == 0
				lOutranks := bitonicCompare(keys[lane], keys[partner])
				if (asc && lOutranks) || (!asc && !lOutranks) {
					keys[lane], keys[partner] = keys[partner], keys[lane]
				}
			}
		}
	}
}

func bitonicMerge32Desc(keys *[32]BitonicTopKEntry) {
	for inc := 16; inc > 0; inc >>= 1 {
		for lane := 0; lane < 32; lane++ {
			partner := lane ^ inc
			if partner <= lane {
				continue
			}
			if bitonicCompare(keys[partner], keys[lane]) {
				keys[lane], keys[partner] = keys[partner], keys[lane]
			}
		}
	}
}

func WarpBitonicTop20Host(logits []float32, topK int, temp, minP, topP float32) (DraftDistribution, error) {
	var dist DraftDistribution
	vocab := len(logits)
	if vocab <= 0 {
		return dist, fmt.Errorf("compute: warp bitonic top-k requires non-empty logits")
	}
	if topK <= 0 {
		topK = SamplingBitonicDefaultK
	}
	if topK > SamplingBitonicMaxK {
		return dist, fmt.Errorf("compute: topK=%d exceeds %d", topK, SamplingBitonicMaxK)
	}
	if math.IsNaN(float64(temp)) || math.IsInf(float64(temp), 0) ||
		math.IsNaN(float64(minP)) || minP < 0 || minP > 1 ||
		math.IsNaN(float64(topP)) || topP <= 0 || topP > 1 {
		return dist, fmt.Errorf("compute: invalid sampling parameters temp=%v minP=%v topP=%v", temp, minP, topP)
	}

	var best [32]BitonicTopKEntry
	for i := range best {
		best[i] = BitonicTopKEntry{Value: float32(math.Inf(-1)), Index: int32(vocab + i)}
	}
	var flags uint32
	gMax := float32(math.Inf(-1))
	hasFinite := false

	for base := 0; base < vocab; base += 32 {
		var cand [32]BitonicTopKEntry
		for lane := 0; lane < 32; lane++ {
			idx := base + lane
			if idx < vocab {
				v := logits[idx]
				f64 := float64(v)
				if math.IsNaN(f64) || math.IsInf(f64, 1) {
					flags |= 1
				} else if !math.IsInf(f64, -1) {
					flags |= 2
					if !hasFinite || v > gMax {
						gMax = v
						hasFinite = true
					}
				}
				cand[lane] = BitonicTopKEntry{Value: v, Index: int32(idx)}
			} else {
				cand[lane] = BitonicTopKEntry{Value: float32(math.Inf(-1)), Index: int32(vocab + lane)}
			}
		}
		bitonicSort32Asc(&cand)
		for lane := 0; lane < 32; lane++ {
			if bitonicCompare(cand[lane], best[lane]) {
				best[lane] = cand[lane]
			}
		}
		bitonicMerge32Desc(&best)
	}

	dist.Vocab = vocab
	dist.Flags = flags
	if flags&1 != 0 || flags&2 == 0 || !hasFinite {
		dist.GreedyID = -1
		return dist, fmt.Errorf("compute: logits contain non-finite or missing finite entry (flags=%d)", flags)
	}

	dist.MaxLogit = gMax
	dist.GreedyID = best[0].Index
	if temp <= 0 {
		dist.Count = 1
		dist.IDs[0] = best[0].Index
		dist.Probs[0] = 1
		dist.TotalExpSum = 1
		dist.RetainedMass = 1
		return dist, nil
	}

	invTemp := 1.0 / float64(temp)
	var expSum float64
	for _, v := range logits {
		f64 := float64(v)
		if !math.IsInf(f64, -1) {
			expSum += math.Exp((f64 - float64(gMax)) * invTemp)
		}
	}
	dist.TotalExpSum = float32(expSum)

	limit := min(topK, vocab)
	var raw [SamplingBitonicMaxK]float64
	n := 0
	for i := 0; i < limit; i++ {
		if int(best[i].Index) >= vocab || math.IsInf(float64(best[i].Value), -1) {
			break
		}
		raw[n] = math.Exp((float64(best[i].Value)-float64(gMax))*invTemp) / expSum
		dist.IDs[n] = best[i].Index
		n++
	}
	if n == 0 {
		dist.Count = 1
		dist.IDs[0] = best[0].Index
		dist.Probs[0] = 1
		dist.RetainedMass = 1
		return dist, nil
	}

	minPThresh := float64(minP) * raw[0]
	kept := 0
	var mass float64
	for i := 0; i < n; i++ {
		p := raw[i]
		if i > 0 && minP > 0 && p < minPThresh {
			break
		}
		dist.IDs[kept] = dist.IDs[i]
		dist.Probs[kept] = float32(p)
		mass += p
		kept++
		if topP > 0 && topP < 1 && mass >= float64(topP) {
			break
		}
	}
	if kept > 0 && mass > 0 {
		invMass := 1.0 / mass
		for i := 0; i < kept; i++ {
			dist.Probs[i] = float32(float64(dist.Probs[i]) * invMass)
		}
	}
	dist.Count = kept
	dist.RetainedMass = float32(mass)
	return dist, nil
}

func SampleWarpBitonicTop20(logits *Tensor, topK int, temp, minP, topP float32) (DraftDistribution, error) {
	if logits == nil {
		return DraftDistribution{}, fmt.Errorf("compute: nil logits tensor")
	}
	if topK <= 0 {
		topK = SamplingBitonicDefaultK
	}
	be := logits.Backend()
	if be != nil {
		if b, ok := be.(WarpBitonicTop20Backend); ok {
			if dist, used, err := b.SampleWarpBitonicTop20(*logits, topK, temp, minP, topP); used || err != nil {
				return dist, err
			}
		}
	}
	cb := Default()
	if cpu, ok := cb.(*cpuBackend); ok {
		return WarpBitonicTop20Host(cpu.f32(*logits), topK, temp, minP, topP)
	}
	return DraftDistribution{}, fmt.Errorf("compute: warp bitonic top-20 requires host or CUDA backend")
}
