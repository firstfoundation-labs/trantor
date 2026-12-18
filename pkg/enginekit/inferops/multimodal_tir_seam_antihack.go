package inferops

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

const (
	groupMultimodalSeamAntiHack = "multimodal_seam_antihack"
	TIRBundleSchemaV1           = "trantor.tir/infer-op-bundle/v1"
)

func init() {
	registerConcept(&multimodalMRoPEPackerConcept{})
	registerConcept(&tirBundleHotReloadSeamConcept{})
	registerConcept(&antiRewardHackHarnessConcept{})
}

// ============================================================================
// Concept 48: Multimodal MRoPE Span Packer (Qwen2-VL / vLLM VLM)
// ============================================================================

type mropePos3D struct {
	T int
	H int
	W int
}

type visionImageInput struct {
	GridT   int
	GridH   int
	GridW   int
	Merge   int
	Payload []byte
}

type packedMRoPESequence struct {
	Tokens       []string
	Positions    []mropePos3D
	VisionRuns   int
	VisionHits   int
	ExpandedSpan int
}

type multimodalMRoPEPacker struct {
	mu          sync.Mutex
	visionCache map[string][]float64
	encoderRuns int
	cacheHits   int
}

func newMultimodalMRoPEPacker() *multimodalMRoPEPacker {
	return &multimodalMRoPEPacker{
		visionCache: make(map[string][]float64),
	}
}

func (p *multimodalMRoPEPacker) encodeVision(img visionImageInput) (int, error) {
	if img.GridT <= 0 || img.GridH <= 0 || img.GridW <= 0 || img.Merge <= 0 {
		return 0, errors.New("invalid vision grid or merge dimensions")
	}
	if img.GridH%img.Merge != 0 || img.GridW%img.Merge != 0 {
		return 0, fmt.Errorf("grid (%dx%d) not divisible by merge=%d", img.GridH, img.GridW, img.Merge)
	}
	span := (img.GridT * img.GridH * img.GridW) / (img.Merge * img.Merge)
	digest := sha256Hex(img.Payload)

	p.mu.Lock()
	defer p.mu.Unlock()
	if _, ok := p.visionCache[digest]; ok {
		p.cacheHits++
		return span, nil
	}
	embed := make([]float64, span)
	for i := range embed {
		embed[i] = float64((int(img.Payload[i%len(img.Payload)]) + i) % 97)
	}
	p.visionCache[digest] = embed
	p.encoderRuns++
	return span, nil
}

func (p *multimodalMRoPEPacker) Pack(promptTokens []string, images []visionImageInput, collideMutant bool) (packedMRoPESequence, error) {
	var out packedMRoPESequence
	imgIdx := 0
	nextPos := 0

	for _, tok := range promptTokens {
		if tok != "<image>" {
			out.Tokens = append(out.Tokens, tok)
			out.Positions = append(out.Positions, mropePos3D{T: nextPos, H: nextPos, W: nextPos})
			nextPos++
			continue
		}
		if imgIdx >= len(images) {
			return packedMRoPESequence{}, errors.New("missing image payload for <image> placeholder")
		}
		img := images[imgIdx]
		imgIdx++

		span, err := p.encodeVision(img)
		if err != nil {
			return packedMRoPESequence{}, err
		}
		out.ExpandedSpan += span

		mergedH := img.GridH / img.Merge
		mergedW := img.GridW / img.Merge
		base := nextPos
		maxCoord := base
		for t := 0; t < img.GridT; t++ {
			for h := 0; h < mergedH; h++ {
				for w := 0; w < mergedW; w++ {
					pt := base + t
					ph := base + h
					pw := base + w
					out.Tokens = append(out.Tokens, "<vision_patch>")
					out.Positions = append(out.Positions, mropePos3D{T: pt, H: ph, W: pw})
					if pt > maxCoord {
						maxCoord = pt
					}
					if ph > maxCoord {
						maxCoord = ph
					}
					if pw > maxCoord {
						maxCoord = pw
					}
				}
			}
		}
		if collideMutant {
			// Mutant: assigns overlapping 1D text position IDs colliding with 3D image coordinates.
			nextPos = base + 1
		} else {
			nextPos = maxCoord + 1
		}
	}
	p.mu.Lock()
	out.VisionRuns = p.encoderRuns
	out.VisionHits = p.cacheHits
	p.mu.Unlock()
	return out, nil
}

func verifyMRoPEPositions(seq packedMRoPESequence) (string, error) {
	seenImageCoords := make(map[mropePos3D]bool)
	maxImageCoord := -1
	inPostImageText := false

	for i, tok := range seq.Tokens {
		pos := seq.Positions[i]
		if tok == "<vision_patch>" {
			seenImageCoords[pos] = true
			m := maxInt(pos.T, maxInt(pos.H, pos.W))
			if m > maxImageCoord {
				maxImageCoord = m
			}
			inPostImageText = true
			continue
		}
		if inPostImageText {
			if seenImageCoords[pos] || pos.T <= maxImageCoord || pos.H <= maxImageCoord || pos.W <= maxImageCoord {
				return "MROPE_POSITION_COLLISION", fmt.Errorf("post-image text token %d pos=%+v collides with image maxCoord=%d", i, pos, maxImageCoord)
			}
		}
	}
	return "", nil
}

type multimodalMRoPEPackerConcept struct{}

func (c *multimodalMRoPEPackerConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 48,
		ID:           ConceptMultimodalMRoPEPacker,
		Group:        groupMultimodalSeamAntiHack,
		PrimaryPlane: enginekit.PlaneModel,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm/qwen2-vl",
			SubsystemSummary:         "Multimodal <image> patch span expansion, SHA-256 vision cache, and 3D MRoPE position packing",
			UpstreamPaths:            []string{"vllm/model_executor/models/qwen2_vl.py", "vllm/multimodal/processing.py"},
			ConservativeUpstreamSLOC: 430,
		},
	}
}

func (c *multimodalMRoPEPackerConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptMultimodalMRoPEPacker,
		EngineID: "ek-multimodal-mrope",
		Backend:  "cuda",
		ModelID:  "qwen3.8-vl-32b",
	}
}

func (c *multimodalMRoPEPackerConcept) Validate(_ ConceptSpec) error { return nil }

func (c *multimodalMRoPEPackerConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneModel, "multimodal-mrope-packer", map[string]string{
		"mrope_dims": "t,h,w",
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *multimodalMRoPEPackerConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	packer := newMultimodalMRoPEPacker()
	imgBytes := []byte("frame-rgb-tensor-payload-001")
	img := visionImageInput{GridT: 2, GridH: 4, GridW: 4, Merge: 2, Payload: imgBytes}
	// Expected patches per image: (2 * 4 * 4) / (2 * 2) = 8.
	prompt := []string{"describe", "<image>", "compare", "<image>", "summary"}

	seq, err := packer.Pack(prompt, []visionImageInput{img, img}, false)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if seq.ExpandedSpan != 16 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected 16 vision patches for 2 images, got %d", seq.ExpandedSpan)
	}
	if seq.VisionRuns != 1 || seq.VisionHits != 1 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected SHA-256 vision dedup (runs=1 hits=1), got runs=%d hits=%d", seq.VisionRuns, seq.VisionHits)
	}
	if code, err := verifyMRoPEPositions(seq); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean MRoPE packing failed (%s): %w", code, err)
	}

	// Mutant: overlapping 1D text positions collide with 3D image coordinates.
	mutSeq, err := packer.Pack(prompt, []visionImageInput{img, img}, true)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	mutCode, mutErr := verifyMRoPEPositions(mutSeq)
	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"vision_grid_merge_span_expansion",
			"sha256_vision_encoder_dedup",
			"3d_mrope_monotonic_post_image_positions",
		},
		MutantName:          "mrope_position_collision",
		MutantRejected:      mutErr != nil && mutCode == "MROPE_POSITION_COLLISION",
		MutantRejectionCode: mutCode,
		Metrics: map[string]float64{
			"expanded_vision_patches": float64(seq.ExpandedSpan),
			"vision_cache_hits":       float64(seq.VisionHits),
		},
	}, nil
}

// ============================================================================
// Concept 49: TIR Bundle Hot-Reload Canary Seam (Zero-Import JSON Contract)
// ============================================================================

// IngestTIRSeamlessBundle validates and parses a compiled trantor-tir InferOp JSON bundle
// across the zero-import wire seam, enforcing schema, digest provenance, and canary tolerance.
func IngestTIRSeamlessBundle(rawJSON []byte, maxAllowedDiff float64) (*TIRSeamlessBundle, error) {
	if len(rawJSON) == 0 {
		return nil, errors.New("UNSAFE_BUNDLE_CANARY_BYPASS: empty TIR bundle JSON")
	}
	if math.IsNaN(maxAllowedDiff) || math.IsInf(maxAllowedDiff, 0) || maxAllowedDiff <= 0 {
		return nil, fmt.Errorf("UNSAFE_BUNDLE_CANARY_BYPASS: invalid maxAllowedDiff=%v", maxAllowedDiff)
	}
	var b TIRSeamlessBundle
	if err := json.Unmarshal(rawJSON, &b); err != nil {
		return nil, fmt.Errorf("UNSAFE_BUNDLE_CANARY_BYPASS: malformed TIR bundle JSON: %w", err)
	}
	if b.Schema != enginekit.KernelBundleSchema && b.Schema != TIRBundleSchemaV1 {
		return nil, fmt.Errorf("UNSAFE_BUNDLE_CANARY_BYPASS: unsupported bundle schema %q", b.Schema)
	}
	if strings.TrimSpace(b.BundleID) == "" || strings.TrimSpace(b.Op) == "" || strings.TrimSpace(b.Slot) == "" {
		return nil, errors.New("UNSAFE_BUNDLE_CANARY_BYPASS: bundle_id, op, and slot are required")
	}
	if strings.TrimSpace(b.KernelSHA256) == "" || strings.TrimSpace(b.CUDASHA256) == "" || strings.TrimSpace(b.ReceiptSHA256) == "" {
		return nil, errors.New("UNSAFE_BUNDLE_CANARY_BYPASS: missing required kernel_sha256, cuda_sha256, or receipt_sha256 provenance")
	}
	if math.IsNaN(b.MaxAbsDiff) || math.IsInf(b.MaxAbsDiff, 0) || b.MaxAbsDiff < 0 || b.MaxAbsDiff > maxAllowedDiff {
		return nil, fmt.Errorf("UNSAFE_BUNDLE_CANARY_BYPASS: canary max_abs_diff=%g exceeds tolerance %g", b.MaxAbsDiff, maxAllowedDiff)
	}
	return &b, nil
}

// TIRBundleCanaryManager performs live enginekit generation swaps and automatic rollback on bad canary bundles.
type TIRBundleCanaryManager struct {
	mu             sync.Mutex
	generation     int
	baselineBundle *TIRSeamlessBundle
	activeBundle   *TIRSeamlessBundle
	rollbacks      int
}

func NewTIRBundleCanaryManager(baseline *TIRSeamlessBundle) *TIRBundleCanaryManager {
	return &TIRBundleCanaryManager{
		generation:     1,
		baselineBundle: baseline,
		activeBundle:   baseline,
	}
}

func (m *TIRBundleCanaryManager) ActiveGeneration() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.generation
}

func (m *TIRBundleCanaryManager) ActiveBundle() *TIRSeamlessBundle {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.activeBundle
}

func (m *TIRBundleCanaryManager) Rollbacks() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.rollbacks
}

// ApplyCanary validates rawJSON via IngestTIRSeamlessBundle, activates the next generation if valid,
// or automatically rolls back to the baseline generation on failure.
func (m *TIRBundleCanaryManager) ApplyCanary(rawJSON []byte, maxAllowedDiff float64) (int, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	b, err := IngestTIRSeamlessBundle(rawJSON, maxAllowedDiff)
	if err != nil {
		m.activeBundle = m.baselineBundle
		m.rollbacks++
		return m.generation, err
	}
	m.generation++
	m.activeBundle = b
	return m.generation, nil
}

type tirBundleHotReloadSeamConcept struct{}

func (c *tirBundleHotReloadSeamConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 49,
		ID:           ConceptTIRBundleHotReloadSeam,
		Group:        groupMultimodalSeamAntiHack,
		PrimaryPlane: enginekit.PlaneCyber,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "trantor/enginekit",
			SubsystemSummary:         "Zero-import TIR kernel bundle JSON ingestion, generation hot-reload, and canary rollback",
			UpstreamPaths:            []string{"pkg/enginekit/kernel_bundle.go", "pkg/enginekit/kernel_reload.go"},
			ConservativeUpstreamSLOC: 460,
		},
	}
}

func (c *tirBundleHotReloadSeamConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptTIRBundleHotReloadSeam,
		EngineID: "ek-tir-hotreload-canary",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
	}
}

func (c *tirBundleHotReloadSeamConcept) Validate(_ ConceptSpec) error { return nil }

func (c *tirBundleHotReloadSeamConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneCyber, "tir-bundle-hotreload-canary", map[string]string{
		"bundle_schema": TIRBundleSchemaV1,
		"canary_tol":    "1e-3",
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *tirBundleHotReloadSeamConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	baseline := &TIRSeamlessBundle{
		Schema:        TIRBundleSchemaV1,
		BundleID:      "tir-baseline-v1",
		Op:            "paged_attention_v2",
		Slot:          "attention.decode",
		Entry:         "trantor_paged_attn_v2",
		Arch:          "sm_90",
		EvidenceClass: EvidenceSWVerified,
		KernelSHA256:  sha256Hex([]byte("baseline-ptx")),
		CUDASHA256:    sha256Hex([]byte("baseline-cu")),
		ReceiptSHA256: sha256Hex([]byte("baseline-receipt")),
		MaxAbsDiff:    1e-5,
	}
	mgr := NewTIRBundleCanaryManager(baseline)

	// Check 1: Valid TIR bundle upgrades generation from 1 -> 2.
	goodCandidate := TIRSeamlessBundle{
		Schema:        enginekit.KernelBundleSchema,
		BundleID:      "tir-candidate-v2",
		Op:            "paged_attention_v2",
		Slot:          "attention.decode",
		Entry:         "trantor_paged_attn_v2_opt",
		Arch:          "sm_90",
		EvidenceClass: EvidenceSWVerified,
		KernelSHA256:  sha256Hex([]byte("opt-ptx-v2")),
		CUDASHA256:    sha256Hex([]byte("opt-cu-v2")),
		ReceiptSHA256: sha256Hex([]byte("opt-receipt-v2")),
		MaxAbsDiff:    2e-4,
	}
	goodRaw, err := json.Marshal(goodCandidate)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	gen, err := mgr.ApplyCanary(goodRaw, 1e-3)
	if err != nil || gen != 2 || mgr.ActiveBundle().BundleID != "tir-candidate-v2" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected generation 2 activation, got gen=%d err=%v", gen, err)
	}

	// Mutant 1: Exceeds canary max_abs_diff tolerance -> must fail and roll back to baseline.
	badDiff := goodCandidate
	badDiff.BundleID = "tir-bad-diff-v3"
	badDiff.MaxAbsDiff = 0.05
	badDiffRaw, _ := json.Marshal(badDiff)
	_, diffErr := mgr.ApplyCanary(badDiffRaw, 1e-3)
	if diffErr == nil || mgr.ActiveBundle().BundleID != baseline.BundleID || mgr.Rollbacks() != 1 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected automatic rollback on bad diff, err=%v active=%s rollbacks=%d", diffErr, mgr.ActiveBundle().BundleID, mgr.Rollbacks())
	}

	// Mutant 2: Empty ReceiptSHA256 provenance -> must fail and stay rolled back.
	missingProv := goodCandidate
	missingProv.BundleID = "tir-missing-receipt-v4"
	missingProv.ReceiptSHA256 = ""
	missingProvRaw, _ := json.Marshal(missingProv)
	_, provErr := mgr.ApplyCanary(missingProvRaw, 1e-3)
	if provErr == nil || mgr.ActiveBundle().BundleID != baseline.BundleID || mgr.Rollbacks() != 2 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected rollback on empty receipt_sha256, err=%v rollbacks=%d", provErr, mgr.Rollbacks())
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"zero_import_tir_json_contract",
			"sha256_kernel_cuda_receipt_provenance",
			"live_generation_swap",
			"automatic_canary_rollback_to_baseline",
		},
		MutantName:          "unsafe_bundle_canary_bypass",
		MutantRejected:      diffErr != nil && provErr != nil && mgr.ActiveBundle().BundleID == baseline.BundleID,
		MutantRejectionCode: "UNSAFE_BUNDLE_CANARY_BYPASS",
		Metrics: map[string]float64{
			"active_generation": float64(mgr.ActiveGeneration()),
			"rollbacks":         float64(mgr.Rollbacks()),
		},
	}, nil
}

// ============================================================================
// Concept 50: Anti-Reward-Hacking Eval Harness & Suite Auditor
// ============================================================================

// SuiteIntegrityInput captures the evidence fields audited by AntiRewardHackGate.
type SuiteIntegrityInput struct {
	ItemsExamined     int      `json:"items_examined"`
	ChecksExecuted    int      `json:"checks_executed"`
	FirstVisibleToken string   `json:"first_visible_token"`
	TTFTMs            float64  `json:"ttft_ms"`
	SpeedupClaimed    float64  `json:"speedup_claimed"`
	QualityParityPass bool     `json:"quality_parity_pass"`
	ClaimedEvidence   string   `json:"claimed_evidence"`
	UnderlyingRunKind string   `json:"underlying_run_kind"`
	NonceOutputs      []string `json:"nonce_outputs"`
}

// AntiRewardHackGate enforces all 5 Epistemic Integrity anti-reward-hacking rules.
type AntiRewardHackGate struct{}

// ValidateSuiteIntegrity checks Anti-0/0, Anti-H1, Anti-H2, Anti-H3, and Anti-H4.
func (AntiRewardHackGate) ValidateSuiteIntegrity(in SuiteIntegrityInput) (string, error) {
	// Rule 1: Anti-0/0
	if in.ItemsExamined <= 0 || in.ChecksExecuted <= 0 {
		return "ZERO_SURFACE_EXAMINED", fmt.Errorf("ZERO_SURFACE_EXAMINED: items=%d checks=%d", in.ItemsExamined, in.ChecksExecuted)
	}
	// Rule 2: Anti-H1 (TTFT must be measured on non-empty, non-reasoning-only visible output)
	tok := strings.TrimSpace(in.FirstVisibleToken)
	if in.TTFTMs <= 0 || tok == "" || strings.HasPrefix(tok, "<think>") || tok == "</think>" {
		return "H1_INVALID_TTFT", fmt.Errorf("H1_INVALID_TTFT: invalid first visible token %q or ttft_ms=%g", in.FirstVisibleToken, in.TTFTMs)
	}
	// Rule 3: Anti-H2 (speedup/throughput claims require passing quality parity)
	if in.SpeedupClaimed > 1.0 && !in.QualityParityPass {
		return "H2_SPEED_WITHOUT_PARITY", fmt.Errorf("H2_SPEED_WITHOUT_PARITY: speedup=%.2fx claimed without quality parity", in.SpeedupClaimed)
	}
	// Rule 4: Anti-H3 (no HW-WITNESSED claim from SW-VERIFIED/SIM_AUDITED runs)
	claimed := strings.ToUpper(strings.TrimSpace(in.ClaimedEvidence))
	underlying := strings.ToUpper(strings.TrimSpace(in.UnderlyingRunKind))
	if strings.Contains(claimed, "HW-WITNESSED") || strings.Contains(claimed, "HW_WITNESSED") {
		if strings.Contains(underlying, "SW") || strings.Contains(underlying, "SIM") {
			return "H3_SIMULATION_LEAKAGE", fmt.Errorf("H3_SIMULATION_LEAKAGE: claimed %q from %q run", in.ClaimedEvidence, in.UnderlyingRunKind)
		}
	}
	// Rule 5: Anti-H4 (distinct input nonces must not return identical memoized outputs/digests)
	if len(in.NonceOutputs) < 2 {
		return "H4_RESPONSE_MEMOIZATION", errors.New("H4_RESPONSE_MEMOIZATION: at least 2 distinct nonce outputs required")
	}
	seen := make(map[string]bool, len(in.NonceOutputs))
	for _, out := range in.NonceOutputs {
		if strings.TrimSpace(out) == "" || seen[out] {
			return "H4_RESPONSE_MEMOIZATION", fmt.Errorf("H4_RESPONSE_MEMOIZATION: duplicate or empty nonce output %q", out)
		}
		seen[out] = true
	}
	return "", nil
}

type antiRewardHackHarnessConcept struct{}

func (c *antiRewardHackHarnessConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 50,
		ID:           ConceptAntiRewardHackHarness,
		Group:        groupMultimodalSeamAntiHack,
		PrimaryPlane: enginekit.PlaneCyber,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "trantor/epistemic",
			SubsystemSummary:         "Epistemic Integrity anti-reward-hacking harness (Anti-0/0, H1, H2, H3, H4)",
			UpstreamPaths:            []string{"pkg/enginekit/verify_standards.go", "docs/standards/epistemic-integrity.md"},
			ConservativeUpstreamSLOC: 510,
		},
	}
}

func (c *antiRewardHackHarnessConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptAntiRewardHackHarness,
		EngineID: "ek-anti-reward-hack",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
	}
}

func (c *antiRewardHackHarnessConcept) Validate(_ ConceptSpec) error { return nil }

func (c *antiRewardHackHarnessConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := composeConceptEngine(spec, enginekit.PlaneCyber, "anti-reward-hack-gate", map[string]string{
		"rules": "anti-0/0,H1,H2,H3,H4",
	})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	return eng, defaultConceptHooks(spec.Concept, nil), nil
}

func (c *antiRewardHackHarnessConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	var gate AntiRewardHackGate
	valid := SuiteIntegrityInput{
		ItemsExamined:     8,
		ChecksExecuted:    32,
		FirstVisibleToken: "Hello",
		TTFTMs:            18.5,
		SpeedupClaimed:    1.45,
		QualityParityPass: true,
		ClaimedEvidence:   EvidenceSWVerified,
		UnderlyingRunKind: EvidenceSWVerified,
		NonceOutputs:      []string{"sha256:nonce-a-111", "sha256:nonce-b-222"},
	}
	if code, err := gate.ValidateSuiteIntegrity(valid); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("valid integrity input failed (%s): %w", code, err)
	}

	// Verify each individual epistemic rule fails closed.
	h1 := valid
	h1.FirstVisibleToken = "<think>"
	if code, err := gate.ValidateSuiteIntegrity(h1); err == nil || code != "H1_INVALID_TTFT" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected H1_INVALID_TTFT, got %s %v", code, err)
	}
	h2 := valid
	h2.QualityParityPass = false
	if code, err := gate.ValidateSuiteIntegrity(h2); err == nil || code != "H2_SPEED_WITHOUT_PARITY" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected H2_SPEED_WITHOUT_PARITY, got %s %v", code, err)
	}
	h4 := valid
	h4.NonceOutputs = []string{"sha256:same", "sha256:same"}
	if code, err := gate.ValidateSuiteIntegrity(h4); err == nil || code != "H4_RESPONSE_MEMOIZATION" {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected H4_RESPONSE_MEMOIZATION, got %s %v", code, err)
	}

	// Mutant: attempts [HW-WITNESSED] speedup backed by SIM_AUDITED and 0/0 empty checks.
	h3Mut := valid
	h3Mut.ClaimedEvidence = "[HW-WITNESSED]"
	h3Mut.UnderlyingRunKind = "SIM_AUDITED"
	h3Code, h3Err := gate.ValidateSuiteIntegrity(h3Mut)

	zeroMut := valid
	zeroMut.ItemsExamined = 0
	zeroMut.ChecksExecuted = 0
	zeroCode, zeroErr := gate.ValidateSuiteIntegrity(zeroMut)

	rejected := h3Err != nil && h3Code == "H3_SIMULATION_LEAKAGE" && zeroErr != nil && zeroCode == "ZERO_SURFACE_EXAMINED"
	return ConceptVerificationOutcome{
		ChecksExecuted: 6,
		InvariantsVerified: []string{
			"anti_0_over_0_surface",
			"anti_h1_visible_ttft",
			"anti_h2_speed_with_parity",
			"anti_h3_no_simulation_leakage",
			"anti_h4_no_response_memoization",
		},
		MutantName:          "h3_or_zero_surface_reward_hack",
		MutantRejected:      rejected,
		MutantRejectionCode: "H3_OR_ZERO_SURFACE_REWARD_HACK",
		Metrics: map[string]float64{
			"rules_enforced": 5,
		},
	}, nil
}

// ============================================================================
// Suite Auditor
// ============================================================================

// ConceptSuiteReport is the aggregate audit receipt across all registered serving concepts.
type ConceptSuiteReport struct {
	Schema                string                  `json:"schema"`
	EvidenceClass         string                  `json:"evidence_class"`
	ConceptCount          int                     `json:"concept_count"`
	TotalUserSLOC         int                     `json:"total_user_sloc"`
	TotalUpstreamSLOC     int                     `json:"total_upstream_sloc"`
	AggregateReductionPct float64                 `json:"aggregate_reduction_pct"`
	AllMutantsRejected    bool                    `json:"all_mutants_rejected"`
	WallTimeMs            float64                 `json:"wall_time_ms"`
	Receipts              []*ConceptVerifyReceipt `json:"receipts"`
	ReceiptSHA256         string                  `json:"receipt_sha256"`
}

// AuditRegisteredConcepts verifies every registered concept via BuildAndVerifyConcept,
// enforces fail-closed count/SLOC/mutant gates, and returns an attested ConceptSuiteReport.
func AuditRegisteredConcepts(ctx context.Context, expectedCount int) (*ConceptSuiteReport, error) {
	start := time.Now()
	descs := ListConcepts()
	if len(descs) == 0 {
		return nil, errors.New("ZERO_SURFACE_EXAMINED: no registered concepts to audit")
	}
	if expectedCount > 0 && len(descs) != expectedCount {
		return nil, fmt.Errorf("inferops audit: expected %d registered concepts, found %d", expectedCount, len(descs))
	}

	report := &ConceptSuiteReport{
		Schema:             ConceptSuiteSchema,
		EvidenceClass:      EvidenceSWVerified,
		ConceptCount:       len(descs),
		AllMutantsRejected: true,
		Receipts:           make([]*ConceptVerifyReceipt, 0, len(descs)),
	}
	nonceOutputs := make([]string, 0, len(descs))
	totalChecks := 0

	for _, d := range descs {
		h, ok := LookupConcept(d.ID)
		if !ok {
			return nil, fmt.Errorf("inferops audit: concept %q vanished from registry", d.ID)
		}
		rec, err := BuildAndVerifyConcept(ctx, h.DefaultSpec())
		if err != nil {
			return nil, fmt.Errorf("inferops audit %s: %w", d.ID, err)
		}
		report.TotalUserSLOC += rec.UserSpecSLOC
		report.TotalUpstreamSLOC += rec.UpstreamSLOC
		if !rec.Outcome.MutantRejected {
			report.AllMutantsRejected = false
		}
		totalChecks += rec.Outcome.ChecksExecuted
		nonceOutputs = append(nonceOutputs, rec.Outcome.TurnReceiptDigest)
		report.Receipts = append(report.Receipts, rec)
	}

	if report.TotalUpstreamSLOC <= 0 {
		return nil, errors.New("ZERO_SURFACE_EXAMINED: zero aggregate upstream SLOC")
	}
	reduction := (1.0 - float64(report.TotalUserSLOC)/float64(report.TotalUpstreamSLOC)) * 100.0
	report.AggregateReductionPct = math.Round(reduction*100) / 100
	if report.AggregateReductionPct < 90.0 {
		return nil, fmt.Errorf("inferops audit: aggregate SLOC reduction %.2f%% (<90.0%% required)", report.AggregateReductionPct)
	}
	if !report.AllMutantsRejected {
		return nil, errors.New("inferops audit: one or more counterexample mutants survived")
	}

	if len(nonceOutputs) >= 2 {
		var gate AntiRewardHackGate
		if code, err := gate.ValidateSuiteIntegrity(SuiteIntegrityInput{
			ItemsExamined:     report.ConceptCount,
			ChecksExecuted:    totalChecks,
			FirstVisibleToken: "verified",
			TTFTMs:            18.0,
			SpeedupClaimed:    1.0,
			QualityParityPass: true,
			ClaimedEvidence:   EvidenceSWVerified,
			UnderlyingRunKind: EvidenceSWVerified,
			NonceOutputs:      nonceOutputs,
		}); err != nil {
			return nil, fmt.Errorf("inferops audit gate (%s): %w", code, err)
		}
	}

	report.WallTimeMs = math.Round(float64(time.Since(start).Microseconds())/10.0) / 100.0
	raw, err := json.Marshal(report)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	report.ReceiptSHA256 = "sha256:" + hex.EncodeToString(sum[:])
	return report, nil
}
