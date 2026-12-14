package agent

import (
	"errors"
	"fmt"
	"slices"
)

var (
	ErrQwen4DFlash2UntappableLayer       = errors.New("qwen4 dflash2: untappable aux capture layer")
	ErrQwen4DFlash2MonokernelUnsupported = errors.New("qwen4 dflash2: aux hidden-state capture does not support decode monokernel")
	ErrQwen4DFlash2AuxIncomplete         = errors.New("qwen4 dflash2: aux hidden-state capture incomplete")
	ErrQwen4DFlash2AuxDimMismatch        = errors.New("qwen4 dflash2: aux hidden-state dimension mismatch")
)

// Qwen4DFlash2CaptureSink receives copied layer i+1 mixed attention inputs as each tap executes.
type Qwen4DFlash2CaptureSink func(slot, targetLayer, tapLayer int, hidden []float32)

// Qwen4DFlash2AuxCapturePlan maps target layer i to tap layer i+1 mixed attention input.
type Qwen4DFlash2AuxCapturePlan struct {
	numLayers int
	targets   []int
	taps      []int
	tapToSlot map[int]int
}

// NewQwen4DFlash2AuxCapturePlan validates target layer IDs and builds an aux capture plan.
func NewQwen4DFlash2AuxCapturePlan(numLayers int, targetLayerIDs []int, decodeMonokernel bool) (*Qwen4DFlash2AuxCapturePlan, error) {
	if decodeMonokernel {
		return nil, ErrQwen4DFlash2MonokernelUnsupported
	}
	if numLayers < 2 {
		return nil, fmt.Errorf("%w: need at least 2 layers to tap layer i+1, got numLayers=%d", ErrQwen4DFlash2UntappableLayer, numLayers)
	}
	if len(targetLayerIDs) == 0 {
		return nil, fmt.Errorf("%w: target layer IDs must not be empty for numLayers=%d", ErrQwen4DFlash2UntappableLayer, numLayers)
	}
	var invalid []int
	var duplicates []int
	seen := make(map[int]struct{}, len(targetLayerIDs))
	for _, id := range targetLayerIDs {
		if id < 0 || id+1 >= numLayers {
			invalid = append(invalid, id)
			continue
		}
		if _, dup := seen[id]; dup {
			duplicates = append(duplicates, id)
			continue
		}
		seen[id] = struct{}{}
	}
	if len(invalid) > 0 {
		return nil, fmt.Errorf("%w: layer i+1 tap requires 0 <= id < %d; invalid target IDs %v for numLayers=%d", ErrQwen4DFlash2UntappableLayer, numLayers-1, invalid, numLayers)
	}
	if len(duplicates) > 0 {
		return nil, fmt.Errorf("%w: duplicate target layer IDs %v for numLayers=%d", ErrQwen4DFlash2UntappableLayer, duplicates, numLayers)
	}
	targets := slices.Clone(targetLayerIDs)
	taps := make([]int, len(targets))
	tapToSlot := make(map[int]int, len(targets))
	for slot, target := range targets {
		tap := target + 1
		taps[slot] = tap
		tapToSlot[tap] = slot
	}
	return &Qwen4DFlash2AuxCapturePlan{
		numLayers: numLayers,
		targets:   targets,
		taps:      taps,
		tapToSlot: tapToSlot,
	}, nil
}

// ShouldCaptureLayer reports whether layerID is a layer i+1 tap and returns its slot index.
func (p *Qwen4DFlash2AuxCapturePlan) ShouldCaptureLayer(layerID int) (int, bool) {
	if p == nil || layerID < 0 || layerID >= p.numLayers {
		return 0, false
	}
	slot, ok := p.tapToSlot[layerID]
	return slot, ok
}

// TargetLayers returns the ordered target layer IDs.
func (p *Qwen4DFlash2AuxCapturePlan) TargetLayers() []int {
	if p == nil {
		return nil
	}
	return slices.Clone(p.targets)
}

// TapLayers returns the ordered tap layer IDs (i+1 for each target i).
func (p *Qwen4DFlash2AuxCapturePlan) TapLayers() []int {
	if p == nil {
		return nil
	}
	return slices.Clone(p.taps)
}

// NewBuffer allocates a fixed-capacity aux hidden-state buffer reusable across decode steps.
func (p *Qwen4DFlash2AuxCapturePlan) NewBuffer(sink Qwen4DFlash2CaptureSink) *Qwen4DFlash2AuxCaptureBuffer {
	if p == nil {
		return &Qwen4DFlash2AuxCaptureBuffer{sink: sink}
	}
	n := len(p.targets)
	return &Qwen4DFlash2AuxCaptureBuffer{
		plan:     p,
		sink:     sink,
		slots:    make([][]float32, n),
		captured: make([]bool, n),
	}
}

// Qwen4DFlash2AuxCaptureBuffer holds fixed-slot copied tap hidden states for one forward step.
type Qwen4DFlash2AuxCaptureBuffer struct {
	plan      *Qwen4DFlash2AuxCapturePlan
	sink      Qwen4DFlash2CaptureSink
	slots     [][]float32
	captured  []bool
	hiddenDim int
}

// Reset clears per-step capture flags while retaining slot backing capacity across decode steps.
func (b *Qwen4DFlash2AuxCaptureBuffer) Reset() {
	if b == nil {
		return
	}
	for i := range b.captured {
		b.captured[i] = false
		if b.slots[i] != nil {
			b.slots[i] = b.slots[i][:0]
		}
	}
	b.hiddenDim = 0
}

// CaptureIfTapped copies mixed into its slot when layerID is a scheduled tap layer.
func (b *Qwen4DFlash2AuxCaptureBuffer) CaptureIfTapped(layerID int, mixed []float32) (bool, error) {
	if b == nil || b.plan == nil {
		return false, nil
	}
	slot, ok := b.plan.ShouldCaptureLayer(layerID)
	if !ok {
		return false, nil
	}
	if len(mixed) == 0 {
		return false, fmt.Errorf("%w: tap layer %d (target %d) received empty hidden state", ErrQwen4DFlash2AuxDimMismatch, layerID, b.plan.targets[slot])
	}
	if b.hiddenDim == 0 {
		b.hiddenDim = len(mixed)
	} else if len(mixed) != b.hiddenDim {
		return false, fmt.Errorf("%w: tap layer %d (target %d) got dim %d, want %d", ErrQwen4DFlash2AuxDimMismatch, layerID, b.plan.targets[slot], len(mixed), b.hiddenDim)
	}
	dst := b.slots[slot]
	if cap(dst) < len(mixed) {
		dst = make([]float32, len(mixed))
	} else {
		dst = dst[:len(mixed)]
	}
	copy(dst, mixed)
	b.slots[slot] = dst
	b.captured[slot] = true
	if b.sink != nil {
		b.sink(slot, b.plan.targets[slot], layerID, dst)
	}
	return true, nil
}

// Complete verifies every required tap slot was captured and returns the ordered hidden states.
func (b *Qwen4DFlash2AuxCaptureBuffer) Complete() ([][]float32, error) {
	if b == nil || b.plan == nil || len(b.captured) != len(b.plan.targets) {
		return nil, fmt.Errorf("%w: uninitialized aux capture buffer", ErrQwen4DFlash2AuxIncomplete)
	}
	var missing []int
	for i, ok := range b.captured {
		if !ok {
			missing = append(missing, b.plan.targets[i])
		}
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("%w: missing captures for target layers %v", ErrQwen4DFlash2AuxIncomplete, missing)
	}
	return slices.Clone(b.slots), nil
}
