package enginekit

import (
	"context"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"sync"
)

const (
	ConfigKernelSlot  = "kernel_slot"
	ConfigKernelEntry = "kernel_entry"
)

// KernelSlotParity is the device-level probe verdict for a staged kernel.
type KernelSlotParity struct {
	Probes           int      `json:"probes"`
	Matched          int      `json:"matched"`
	Passed           bool     `json:"passed"`
	Mode             string   `json:"mode,omitempty"`
	Mismatches       []string `json:"mismatches,omitempty"`
	MaxAbsDiff       float64  `json:"max_abs_diff,omitempty"`
	MaxLogitKL       *float64 `json:"max_logit_kl,omitempty"`
	CosineMin        *float64 `json:"cosine_min,omitempty"`
	TopKOverlap      *float64 `json:"topk_overlap,omitempty"`
	TopK             int      `json:"top_k,omitempty"`
	GreedyMatchRatio *float64 `json:"greedy_match_ratio,omitempty"`
}

func cloneFloatPtr(v *float64) *float64 {
	if v == nil {
		return nil
	}
	c := *v
	return &c
}

func validateFiniteRange(name string, v, minVal, maxVal float64, hasMax bool) (string, bool) {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < minVal || (hasMax && v > maxVal) {
		return fmt.Sprintf("invalid %s (%v)", name, v), false
	}
	return "", true
}

func validateQuantitativeParity(p KernelSlotParity) (string, bool) {
	if reason, ok := validateFiniteRange("max_abs_diff", p.MaxAbsDiff, 0, 0, false); !ok {
		return reason, false
	}
	if p.MaxLogitKL != nil {
		if reason, ok := validateFiniteRange("max_logit_kl", *p.MaxLogitKL, 0, 0, false); !ok {
			return reason, false
		}
	}
	if p.CosineMin != nil {
		if reason, ok := validateFiniteRange("cosine_min", *p.CosineMin, -1, 1, true); !ok {
			return reason, false
		}
	}
	if p.TopKOverlap != nil {
		if reason, ok := validateFiniteRange("topk_overlap", *p.TopKOverlap, 0, 1, true); !ok {
			return reason, false
		}
	}
	if p.GreedyMatchRatio != nil {
		if reason, ok := validateFiniteRange("greedy_match_ratio", *p.GreedyMatchRatio, 0, 1, true); !ok {
			return reason, false
		}
	}
	return "", true
}

// StagedKernel is a loaded, parity-checked kernel image that is not yet serving.
type StagedKernel interface {
	Parity() KernelSlotParity
	Digest() string
	Activate() (generation uint64, err error)
	Discard() error
}

// KernelSlotStager loads a compiled kernel image into a live in-process slot.
type KernelSlotStager interface {
	StageKernel(ctx context.Context, image []byte, entry string) (StagedKernel, error)
	DefaultEntry() string
	Disarm() error
}

var (
	kernelSlotsMu sync.RWMutex
	kernelSlots   = map[string]KernelSlotStager{}
)

func RegisterKernelSlot(name string, st KernelSlotStager) {
	kernelSlotsMu.Lock()
	defer kernelSlotsMu.Unlock()
	if st == nil {
		delete(kernelSlots, name)
		return
	}
	kernelSlots[name] = st
}

func LookupKernelSlot(name string) (KernelSlotStager, bool) {
	kernelSlotsMu.RLock()
	defer kernelSlotsMu.RUnlock()
	st, ok := kernelSlots[name]
	return st, ok
}

func KernelSlots() []string {
	kernelSlotsMu.RLock()
	defer kernelSlotsMu.RUnlock()
	out := make([]string, 0, len(kernelSlots))
	for k := range kernelSlots {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func stageKernelSlot(ctx context.Context, comp Component, ptxPath, digest string) (LoadedComponent, error) {
	name := strings.TrimSpace(comp.Config[ConfigKernelSlot])
	st, ok := LookupKernelSlot(name)
	if !ok {
		return LoadedComponent{}, &Error{Code: CodeUnsupported, Op: "kernel.slot", Err: fmt.Errorf("kernel slot %q is not registered (registered: %v)", name, KernelSlots())}
	}
	entry := strings.TrimSpace(comp.Config[ConfigKernelEntry])
	if entry == "" {
		entry = st.DefaultEntry()
		comp.Config[ConfigKernelEntry] = entry
	}
	image, err := os.ReadFile(ptxPath)
	if err != nil {
		return LoadedComponent{}, &Error{Code: CodeInvalid, Op: "kernel.slot", Err: err}
	}
	staged, err := st.StageKernel(ctx, image, entry)
	if err != nil {
		return LoadedComponent{}, &Error{Code: CodeInvalid, Op: "kernel.slot", Err: err}
	}
	p := staged.Parity()
	report := &ParityReport{
		Checked:          true,
		Passed:           p.Passed,
		CandidateDigest:  staged.Digest(),
		MaxDiff:          p.MaxAbsDiff,
		KLDivergenceNats: cloneFloatPtr(p.MaxLogitKL),
		TopKOverlap:      cloneFloatPtr(p.TopKOverlap),
		TopK:             p.TopK,
		GreedyMatchRatio: cloneFloatPtr(p.GreedyMatchRatio),
		CosineMin:        cloneFloatPtr(p.CosineMin),
		KernelProbes:     p.Probes,
		KernelMatched:    p.Matched,
	}
	if reason, ok := validateQuantitativeParity(p); !ok {
		report.Passed = false
		report.Reason = fmt.Sprintf("kernel slot %s quantitative parity invalid: %s", name, reason)
	}
	if !report.Passed {
		if report.MaxDiff == 0 {
			report.MaxDiff = 1.0
		}
		if report.Reason == "" {
			report.Reason = fmt.Sprintf("kernel slot %s parity %d/%d probes matched (%s)", name, p.Matched, p.Probes, p.Mode)
			if len(p.Mismatches) > 0 {
				report.Reason += ": " + p.Mismatches[0]
			}
		}
	}
	report.PopulateAssessments()
	return LoadedComponent{
		Component:      comp,
		ArtifactDigest: digest,
		KernelParity:   report,
		SlotName:       name,
		Commit: func() error {
			_, err := staged.Activate()
			return err
		},
		Rollback: st.Disarm,
		Close:    staged.Discard,
	}, nil
}
