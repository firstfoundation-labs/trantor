package compute

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
)

const (
	// DefaultOneRowProbeRows is the default number of deterministic seeded input
	// rows evaluated when qualifying a 1-row cuBLASLt GEMM algorithm against
	// the baseline multi-row plan.
	DefaultOneRowProbeRows = 64

	// DefaultOneRowProbeSeed is the default SplitMix64 seed used to generate
	// reproducible probe rows when OneRowProbeConfig.Seed is zero.
	DefaultOneRowProbeSeed uint64 = 0x517cc1b727220a95
)

// OneRowGEMMKey identifies a CUDA GEMM plan geometry and dtype tuple for which
// a 1-row cuBLASLt algorithm may be qualified and cached.
type OneRowGEMMKey struct {
	N           int   // output columns (rows of weight matrix)
	K           int   // contraction / reduction dimension
	InputDtype  Dtype // activation element dtype
	WeightDtype Dtype // weight element dtype
	OutputDtype Dtype // output element dtype
	SM          int   // CUDA compute capability (e.g. 89, 90, 100, 120); 0 if unspecified
}

// Validate checks that the GEMM key describes a non-empty matrix geometry.
func (k OneRowGEMMKey) Validate() error {
	if k.N <= 0 || k.K <= 0 {
		return fmt.Errorf("invalid one-row GEMM geometry: N=%d K=%d", k.N, k.K)
	}
	return nil
}

// OneRowAlgoCandidate describes a candidate 1-row cuBLASLt algorithm to probe
// against the baseline plan. Lower Rank values are probed and preferred first.
type OneRowAlgoCandidate struct {
	ID             int
	Name           string
	WorkspaceBytes int64
	Rank           int
}

// OneRowProbeConfig controls how the 1-row bit-exactness admission gate probes
// candidate algorithms.
//
// IMPORTANT: This gate is a conservative empirical admission filter over seeded
// probe rows, not a mathematical correctness proof over all possible inputs.
// Any candidate that fails to reproduce the reference plan's exact output bits
// on any probed row is rejected (fail-closed) in favor of the baseline plan.
type OneRowProbeConfig struct {
	// ProbeRows is the number of seeded input rows to compare bit-for-bit.
	// Zero or negative values default to DefaultOneRowProbeRows (64).
	ProbeRows int

	// Seed initializes the deterministic probe row generator.
	// Zero defaults to DefaultOneRowProbeSeed.
	Seed uint64

	// MaxWorkspace caps the candidate WorkspaceBytes allowed for admission.
	// Zero means no workspace cap.
	MaxWorkspace int64

	// AllowNonFinite permits NaN/Inf bit patterns during probing when true.
	// By default (false), any non-finite value in reference or candidate output
	// fails closed so NaN payloads or overflows never admit a fast path.
	AllowNonFinite bool

	// Disabled forces the gate to fail closed without running probes.
	Disabled bool
}

func (c OneRowProbeConfig) normalized() OneRowProbeConfig {
	out := c
	if out.ProbeRows <= 0 {
		out.ProbeRows = DefaultOneRowProbeRows
	}
	if out.Seed == 0 {
		out.Seed = DefaultOneRowProbeSeed
	}
	return out
}

// OneRowProbeRunner executes the baseline plan and candidate 1-row algorithms
// on identical seeded probe inputs. On CUDA hosts this wraps cuBLASLt plan
// execution; in host unit tests it can be implemented with deterministic CPU
// or mock executors.
type OneRowProbeRunner interface {
	// RunReference executes the baseline multi-row plan on a single probe row x
	// (length key.K) and returns the output row (length key.N) as raw IEEE-754
	// bit patterns (full 32-bit for F32, low 16 bits for F16/BF16).
	RunReference(key OneRowGEMMKey, rowIndex int, x []float32) ([]uint32, error)

	// RunCandidate executes a candidate 1-row algorithm on the same probe row x
	// and returns its output row (length key.N) as raw IEEE-754 bit patterns.
	RunCandidate(key OneRowGEMMKey, cand OneRowAlgoCandidate, rowIndex int, x []float32) ([]uint32, error)
}

// OneRowGateVerdict records whether the bit-exactness probe admitted a 1-row
// algorithm or failed closed to the baseline plan.
type OneRowGateVerdict uint8

const (
	// OneRowGateRejected indicates no candidate algorithm passed bit-exactness
	// probing; callers must execute the baseline plan.
	OneRowGateRejected OneRowGateVerdict = iota
	// OneRowGateAdmitted indicates a candidate algorithm reproduced the baseline
	// plan's exact bits across all seeded probe rows.
	OneRowGateAdmitted
)

// String returns the canonical snake_case verdict name.
func (v OneRowGateVerdict) String() string {
	switch v {
	case OneRowGateRejected:
		return "rejected"
	case OneRowGateAdmitted:
		return "admitted"
	default:
		return fmt.Sprintf("verdict(%d)", uint8(v))
	}
}

// OneRowCandidateReport records the probe outcome for one candidate algorithm.
type OneRowCandidateReport struct {
	Candidate        OneRowAlgoCandidate
	Admitted         bool
	RowsChecked      int
	FirstMismatchRow int
	FirstMismatchCol int
	ExpectedBits     uint32
	ActualBits       uint32
	Reason           string
}

// OneRowGateDecision captures the full, auditable result of probing candidate
// 1-row algorithms for a GEMM key.
type OneRowGateDecision struct {
	Key         OneRowGEMMKey
	Verdict     OneRowGateVerdict
	Selected    OneRowAlgoCandidate
	HasSelected bool
	ProbeRows   int
	Seed        uint64
	Candidates  []OneRowCandidateReport
	Reason      string
}

// OneRowRouteKind identifies which execution path a GEMM dispatch should take.
type OneRowRouteKind uint8

const (
	// OneRowRouteBaseline dispatches to the baseline multi-row GEMM plan.
	OneRowRouteBaseline OneRowRouteKind = iota
	// OneRowRouteSpecialized dispatches to the gate-admitted 1-row algorithm.
	OneRowRouteSpecialized
)

// String returns the canonical snake_case route name.
func (r OneRowRouteKind) String() string {
	switch r {
	case OneRowRouteBaseline:
		return "baseline"
	case OneRowRouteSpecialized:
		return "one_row_specialized"
	default:
		return fmt.Sprintf("route(%d)", uint8(r))
	}
}

// OneRowRouteDecision is the routing decision for a single GEMM call with M
// input rows. Only rows == 1 with an admitted gate decision routes to the
// specialized 1-row algorithm.
type OneRowRouteDecision struct {
	Kind    OneRowRouteKind
	Algo    OneRowAlgoCandidate
	HasAlgo bool
	Reason  string
}

// Float32SliceToBits converts a slice of float32 values to their exact IEEE-754
// binary32 bit patterns without canonicalizing -0.0 or NaN payloads.
func Float32SliceToBits(vals []float32) []uint32 {
	out := make([]uint32, len(vals))
	for i, v := range vals {
		out[i] = math.Float32bits(v)
	}
	return out
}

// GenerateOneRowProbeRow generates a deterministic, finite float32 probe vector
// of length k for the given (seed, rowIndex). Values span positive, negative,
// small fractional, and exact zero entries to expose reduction-order and FMA
// rounding differences between GEMM algorithms.
func GenerateOneRowProbeRow(seed uint64, rowIndex, k int) []float32 {
	if k <= 0 {
		return nil
	}
	if seed == 0 {
		seed = DefaultOneRowProbeSeed
	}
	state := seed ^ (uint64(rowIndex+1) * 0x9e3779b97f4a7c15)
	row := make([]float32, k)
	for i := 0; i < k; i++ {
		z := splitMix64Next(&state)
		// Inject occasional exact zeros (~1/32) to exercise signed-zero paths.
		if z&0x1f == 0 {
			row[i] = 0
			continue
		}
		// Map top 24 bits uniformly to [-2.0, 2.0) with full float32 significand
		// diversity and no subnormals/non-finites.
		u := float32(z>>40) / float32(1<<24) // [0, 1)
		row[i] = u*4.0 - 2.0
	}
	return row
}

func splitMix64Next(state *uint64) uint64 {
	*state += 0x9e3779b97f4a7c15
	z := *state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func bitsNonFinite(dtype Dtype, bits uint32) bool {
	switch dtype {
	case F16:
		return ((bits >> 10) & 0x1f) == 0x1f
	case BF16:
		return ((bits >> 7) & 0xff) == 0xff
	case F32:
		return ((bits >> 23) & 0xff) == 0xff
	default:
		// Treat unknown/other dtypes as F32 bit patterns for safety.
		return ((bits >> 23) & 0xff) == 0xff
	}
}

// SelectOneRowAlgorithm evaluates candidate 1-row algorithms against the baseline
// plan across cfg.ProbeRows deterministic seeded probe rows. Candidates are
// tested in ascending (Rank, ID) order; the first candidate that reproduces the
// baseline plan's exact bits on every probed row is admitted.
//
// Any error, geometry mismatch, workspace overflow, non-finite output (unless
// explicitly allowed), or single-bit divergence fails closed.
func SelectOneRowAlgorithm(
	key OneRowGEMMKey,
	candidates []OneRowAlgoCandidate,
	runner OneRowProbeRunner,
	cfg OneRowProbeConfig,
) OneRowGateDecision {
	norm := cfg.normalized()
	decision := OneRowGateDecision{
		Key:       key,
		Verdict:   OneRowGateRejected,
		ProbeRows: norm.ProbeRows,
		Seed:      norm.Seed,
	}

	if norm.Disabled {
		decision.Reason = "gate_disabled"
		return decision
	}
	if err := key.Validate(); err != nil {
		decision.Reason = "invalid_key: " + err.Error()
		return decision
	}
	if runner == nil {
		decision.Reason = "nil_runner"
		return decision
	}
	if len(candidates) == 0 {
		decision.Reason = "no_candidates"
		return decision
	}

	ordered := make([]OneRowAlgoCandidate, len(candidates))
	copy(ordered, candidates)
	sort.SliceStable(ordered, func(i, j int) bool {
		if ordered[i].Rank != ordered[j].Rank {
			return ordered[i].Rank < ordered[j].Rank
		}
		return ordered[i].ID < ordered[j].ID
	})

	// Precompute seeded probe rows and reference outputs once so all candidates
	// are compared against the exact same reference bits.
	probeInputs := make([][]float32, norm.ProbeRows)
	refOutputs := make([][]uint32, norm.ProbeRows)
	for r := 0; r < norm.ProbeRows; r++ {
		x := GenerateOneRowProbeRow(norm.Seed, r, key.K)
		probeInputs[r] = x

		ref, err := runner.RunReference(key, r, x)
		if err != nil {
			decision.Reason = fmt.Sprintf("reference_error row=%d: %v", r, err)
			return decision
		}
		if len(ref) != key.N {
			decision.Reason = fmt.Sprintf("reference_length_mismatch row=%d got=%d want=%d", r, len(ref), key.N)
			return decision
		}
		if !norm.AllowNonFinite {
			for col, b := range ref {
				if bitsNonFinite(key.OutputDtype, b) {
					decision.Reason = fmt.Sprintf("reference_non_finite row=%d col=%d bits=0x%08x", r, col, b)
					return decision
				}
			}
		}
		refCopy := make([]uint32, len(ref))
		copy(refCopy, ref)
		refOutputs[r] = refCopy
	}

	decision.Candidates = make([]OneRowCandidateReport, 0, len(ordered))
	for _, cand := range ordered {
		report := probeOneRowCandidate(key, cand, probeInputs, refOutputs, runner, norm)
		decision.Candidates = append(decision.Candidates, report)
		if report.Admitted {
			decision.Verdict = OneRowGateAdmitted
			decision.Selected = cand
			decision.HasSelected = true
			decision.Reason = "bit_exact_probe_passed"
			return decision
		}
	}

	decision.Reason = "no_bit_exact_candidate"
	return decision
}

func probeOneRowCandidate(
	key OneRowGEMMKey,
	cand OneRowAlgoCandidate,
	probeInputs [][]float32,
	refOutputs [][]uint32,
	runner OneRowProbeRunner,
	cfg OneRowProbeConfig,
) OneRowCandidateReport {
	report := OneRowCandidateReport{
		Candidate:        cand,
		FirstMismatchRow: -1,
		FirstMismatchCol: -1,
	}

	if cand.WorkspaceBytes < 0 {
		report.Reason = "invalid_workspace"
		return report
	}
	if cfg.MaxWorkspace > 0 && cand.WorkspaceBytes > cfg.MaxWorkspace {
		report.Reason = "workspace_exceeds_limit"
		return report
	}

	for r, x := range probeInputs {
		got, err := runner.RunCandidate(key, cand, r, x)
		if err != nil {
			report.RowsChecked = r
			report.Reason = fmt.Sprintf("candidate_error: %v", err)
			return report
		}
		if len(got) != key.N {
			report.RowsChecked = r
			report.Reason = fmt.Sprintf("output_length_mismatch got=%d want=%d", len(got), key.N)
			return report
		}

		ref := refOutputs[r]
		for col := 0; col < key.N; col++ {
			if !cfg.AllowNonFinite && bitsNonFinite(key.OutputDtype, got[col]) {
				report.RowsChecked = r + 1
				report.FirstMismatchRow = r
				report.FirstMismatchCol = col
				report.ExpectedBits = ref[col]
				report.ActualBits = got[col]
				report.Reason = fmt.Sprintf("non_finite_output row=%d col=%d bits=0x%08x", r, col, got[col])
				return report
			}
			if got[col] != ref[col] {
				report.RowsChecked = r + 1
				report.FirstMismatchRow = r
				report.FirstMismatchCol = col
				report.ExpectedBits = ref[col]
				report.ActualBits = got[col]
				report.Reason = fmt.Sprintf("bit_mismatch row=%d col=%d expected=0x%08x actual=0x%08x", r, col, ref[col], got[col])
				return report
			}
		}
		report.RowsChecked = r + 1
	}

	report.Admitted = true
	report.Reason = "admitted"
	return report
}

// RouteOneRowGEMM decides whether a GEMM call with M rows should use a
// gate-admitted 1-row algorithm or the baseline plan. Only rows == 1 with an
// admitted decision routes to the specialized algorithm.
func RouteOneRowGEMM(rows int, decision OneRowGateDecision) OneRowRouteDecision {
	if rows != 1 {
		return OneRowRouteDecision{
			Kind:   OneRowRouteBaseline,
			Reason: "rows_not_one",
		}
	}
	if decision.Verdict != OneRowGateAdmitted || !decision.HasSelected {
		return OneRowRouteDecision{
			Kind:   OneRowRouteBaseline,
			Reason: "gate_rejected",
		}
	}
	return OneRowRouteDecision{
		Kind:    OneRowRouteSpecialized,
		Algo:    decision.Selected,
		HasAlgo: true,
		Reason:  "gate_admitted",
	}
}

// OneRowGateCache caches per-plan 1-row bit-exactness gate decisions so each
// GEMM geometry is probed once and subsequent rows == 1 dispatches route in O(1).
type OneRowGateCache struct {
	mu      sync.RWMutex
	cfg     OneRowProbeConfig
	entries map[OneRowGEMMKey]OneRowGateDecision
}

// NewOneRowGateCache creates a cache with the given probe configuration.
func NewOneRowGateCache(cfg OneRowProbeConfig) *OneRowGateCache {
	return &OneRowGateCache{
		cfg:     cfg.normalized(),
		entries: make(map[OneRowGEMMKey]OneRowGateDecision),
	}
}

// ProbeAndCache returns the cached gate decision for key if already probed, or
// executes SelectOneRowAlgorithm and stores the resulting decision.
func (c *OneRowGateCache) ProbeAndCache(
	key OneRowGEMMKey,
	candidates []OneRowAlgoCandidate,
	runner OneRowProbeRunner,
) (OneRowGateDecision, error) {
	if c == nil {
		return OneRowGateDecision{}, errors.New("nil OneRowGateCache")
	}
	c.mu.RLock()
	if dec, ok := c.entries[key]; ok {
		c.mu.RUnlock()
		return dec, nil
	}
	cfg := c.cfg
	c.mu.RUnlock()

	dec := SelectOneRowAlgorithm(key, candidates, runner, cfg)

	c.mu.Lock()
	if existing, ok := c.entries[key]; ok {
		c.mu.Unlock()
		return existing, nil
	}
	c.entries[key] = dec
	c.mu.Unlock()
	return dec, nil
}

// Lookup returns the cached gate decision for key, if present.
func (c *OneRowGateCache) Lookup(key OneRowGEMMKey) (OneRowGateDecision, bool) {
	if c == nil {
		return OneRowGateDecision{}, false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	dec, ok := c.entries[key]
	return dec, ok
}

// Route resolves the execution path for a GEMM with the given row count and
// key. Unprobed plans fail closed to OneRowRouteBaseline.
func (c *OneRowGateCache) Route(rows int, key OneRowGEMMKey) OneRowRouteDecision {
	if rows != 1 {
		return OneRowRouteDecision{
			Kind:   OneRowRouteBaseline,
			Reason: "rows_not_one",
		}
	}
	dec, ok := c.Lookup(key)
	if !ok {
		return OneRowRouteDecision{
			Kind:   OneRowRouteBaseline,
			Reason: "unprobed_plan",
		}
	}
	return RouteOneRowGEMM(rows, dec)
}

// Invalidate removes a single cached plan decision.
func (c *OneRowGateCache) Invalidate(key OneRowGEMMKey) {
	if c == nil {
		return
	}
	c.mu.Lock()
	delete(c.entries, key)
	c.mu.Unlock()
}

// Reset clears all cached gate decisions.
func (c *OneRowGateCache) Reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	clear(c.entries)
	c.mu.Unlock()
}
