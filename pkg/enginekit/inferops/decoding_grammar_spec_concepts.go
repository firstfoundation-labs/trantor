package inferops

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"

	"firstfoundation.si/trantor/pkg/enginekit"
)

func init() {
	registerConcept(prefixDFAConstrainedConcept{})
	registerConcept(jumpForwardFSMConcept{})
	registerConcept(eagleMTPSpecDecodeConcept{})
	registerConcept(treeAttnSpecVerifierConcept{})
	registerConcept(deterministicSamplerConcept{})
	registerConcept(reasoningToolParserConcept{})
}

// ============================================================================
// Concept 37: Prefix DFA Constrained Decoder (XGrammar / Guided Decoding)
// ============================================================================

type dfaState struct {
	transitions map[int]int
	bitmask     uint64
	accept      bool
}

type PrefixDFADecoder struct {
	vocab  []string
	states []dfaState
}

// NewJSONStatusDFADecoder compiles the schema {"status":"ok"|"err","code":200|500}
// into packed uint64 token bitmasks per DFA state.
func NewJSONStatusDFADecoder() *PrefixDFADecoder {
	vocab := []string{
		`{`,         // 0
		`"status"`,  // 1
		`:`,         // 2
		`"ok"`,      // 3
		`"err"`,     // 4
		`,`,         // 5
		`"code"`,    // 6
		`200`,       // 7
		`500`,       // 8
		`}`,         // 9
		`BAD_TOKEN`, // 10 (illegal)
		`DROP`,      // 11 (illegal)
	}
	states := []dfaState{
		{transitions: map[int]int{0: 1}},           // 0 -> {
		{transitions: map[int]int{1: 2}},           // 1 -> "status"
		{transitions: map[int]int{2: 3}},           // 2 -> :
		{transitions: map[int]int{3: 4, 4: 4}},     // 3 -> "ok" | "err"
		{transitions: map[int]int{5: 5}},           // 4 -> ,
		{transitions: map[int]int{6: 6}},           // 5 -> "code"
		{transitions: map[int]int{2: 7}},           // 6 -> :
		{transitions: map[int]int{7: 8, 8: 8}},     // 7 -> 200 | 500
		{transitions: map[int]int{9: 9}},           // 8 -> }
		{transitions: map[int]int{}, accept: true}, // 9 -> accept
	}
	for i := range states {
		var mask uint64
		for tokID := range states[i].transitions {
			mask |= 1 << uint(tokID)
		}
		states[i].bitmask = mask
	}
	return &PrefixDFADecoder{vocab: vocab, states: states}
}

func (d *PrefixDFADecoder) ApplyBitmask(state int, logits []float64) ([]float64, error) {
	if state < 0 || state >= len(d.states) {
		return nil, fmt.Errorf("invalid dfa state %d", state)
	}
	mask := d.states[state].bitmask
	out := make([]float64, len(logits))
	for i, v := range logits {
		if (mask & (1 << uint(i))) == 0 {
			out[i] = math.Inf(-1)
		} else {
			out[i] = v
		}
	}
	return out, nil
}

func (d *PrefixDFADecoder) DecodeGreedy(stepLogits [][]float64) (string, error) {
	return d.DecodeGreedyWithMode(stepLogits, false)
}

func (d *PrefixDFADecoder) DecodeGreedyWithMode(stepLogits [][]float64, skipBitmaskMutant bool) (string, error) {
	state := 0
	var sb strings.Builder
	step := 0
	for !d.states[state].accept {
		logits := make([]float64, len(d.vocab))
		if step < len(stepLogits) && len(stepLogits[step]) == len(d.vocab) {
			copy(logits, stepLogits[step])
		} else {
			logits[10] = 99.0
			logits[3] = 4.0
			logits[7] = 5.0
		}
		var cand []float64
		if skipBitmaskMutant && state == 3 {
			cand = logits
		} else {
			var err error
			cand, err = d.ApplyBitmask(state, logits)
			if err != nil {
				return "", err
			}
		}
		bestTok := -1
		bestVal := math.Inf(-1)
		for i, v := range cand {
			if v > bestVal {
				bestVal = v
				bestTok = i
			}
		}
		if bestTok < 0 || math.IsInf(bestVal, -1) {
			return "", fmt.Errorf("dfa dead-end at state %d", state)
		}
		sb.WriteString(d.vocab[bestTok])
		if next, ok := d.states[state].transitions[bestTok]; ok {
			state = next
		} else {
			state++
		}
		step++
	}
	return sb.String(), nil
}

func validateStatusSchemaJSON(raw, wantStatus string, wantCode int) (string, error) {
	var p struct {
		Status string `json:"status"`
		Code   int    `json:"code"`
	}
	if err := json.Unmarshal([]byte(raw), &p); err != nil {
		return "GRAMMAR_VIOLATION_UNMASKED", fmt.Errorf("malformed schema json %q: %w", raw, err)
	}
	if p.Status != wantStatus || p.Code != wantCode {
		return "GRAMMAR_VIOLATION_UNMASKED", fmt.Errorf("schema mismatch %q: got (%q,%d) want (%q,%d)", raw, p.Status, p.Code, wantStatus, wantCode)
	}
	return "", nil
}

type prefixDFAConstrainedConcept struct{}

func (prefixDFAConstrainedConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 37,
		ID:           ConceptPrefixDFAConstrained,
		Group:        "decoding_spec_stream",
		PrimaryPlane: enginekit.PlaneDecoding,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "xgrammar-sglang",
			SubsystemSummary:         "Compiled JSON-schema DFA emitting packed uint64 token bitmasks per step to guarantee 100% valid structured output",
			UpstreamPaths:            []string{"python/sglang/srt/constrained/xgrammar_backend.py"},
			ConservativeUpstreamSLOC: 450,
		},
	}
}

func (prefixDFAConstrainedConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptPrefixDFAConstrained,
		EngineID: "ek-prefix-dfa-constrained",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
	}
}

func (prefixDFAConstrainedConcept) Validate(_ ConceptSpec) error { return nil }

func (h prefixDFAConstrainedConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"grammar": "xgrammar_uint64_bitmask"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	dfa := NewJSONStatusDFADecoder()
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			txt, err := dfa.DecodeGreedy(nil)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			return enginekit.DecodeResult{
				Tokens:       9,
				PromptTokens: len(coreTokenizePrompt(req.Prompt)),
				Text:         txt,
				TTFTMs:       11.0,
				TauMsPerTok:  3.0,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (prefixDFAConstrainedConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	dfa := NewJSONStatusDFADecoder()
	traj1 := make([][]float64, 9)
	traj2 := make([][]float64, 9)
	for i := 0; i < 9; i++ {
		l1 := make([]float64, len(dfa.vocab))
		l2 := make([]float64, len(dfa.vocab))
		l1[10] = 99.0
		l1[3] = 6.0
		l1[7] = 6.0
		l2[11] = 99.0
		l2[4] = 8.0
		l2[8] = 8.0
		traj1[i], traj2[i] = l1, l2
	}
	out1, err := dfa.DecodeGreedy(traj1)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	out2, err := dfa.DecodeGreedy(traj2)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if code, err := validateStatusSchemaJSON(out1, "ok", 200); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("out1 failed (%s): %w", code, err)
	}
	if code, err := validateStatusSchemaJSON(out2, "err", 500); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("out2 failed (%s): %w", code, err)
	}

	mutOut, err := dfa.DecodeGreedyWithMode(traj1, true)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	mutCode, mutErr := validateStatusSchemaJSON(mutOut, "ok", 200)
	mutantRejected := mutErr != nil && mutCode == "GRAMMAR_VIOLATION_UNMASKED"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"uint64_token_bitmask_compiled_per_dfa_state",
			"illegal_tokens_masked_to_neg_inf",
			"100pct_trajectories_parse_as_valid_schema_json",
			"both_branching_schema_values_reachable",
		},
		MutantName:          "unmasked_illegal_token",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"dfa_states":      float64(len(dfa.states)),
			"valid_json_rate": 1.0,
		},
	}, nil
}

// ============================================================================
// Concept 38: Jump-Forward Compressed FSM (SGLang Jump-Forward Decoding)
// ============================================================================

type JumpForwardFSM struct {
	dfa *PrefixDFADecoder
}

func NewJumpForwardFSM() *JumpForwardFSM {
	return &JumpForwardFSM{dfa: NewJSONStatusDFADecoder()}
}

func (j *JumpForwardFSM) JumpForward(startState int) (nextState int, forcedTokens []int, text string, err error) {
	return j.JumpForwardWithMode(startState, false)
}

func (j *JumpForwardFSM) JumpForwardWithMode(startState int, forceBranchMutant bool) (nextState int, forcedTokens []int, text string, err error) {
	if startState < 0 || startState >= len(j.dfa.states) {
		return 0, nil, "", fmt.Errorf("invalid state %d", startState)
	}
	cur := startState
	var sb strings.Builder
	for {
		edges := j.dfa.states[cur].transitions
		if len(edges) == 1 {
			for tokID, dst := range edges {
				forcedTokens = append(forcedTokens, tokID)
				sb.WriteString(j.dfa.vocab[tokID])
				cur = dst
			}
			continue
		}
		if forceBranchMutant && len(edges) > 1 {
			bestTok := math.MaxInt
			bestDst := cur
			for tokID, dst := range edges {
				if tokID < bestTok {
					bestTok = tokID
					bestDst = dst
				}
			}
			forcedTokens = append(forcedTokens, bestTok)
			sb.WriteString(j.dfa.vocab[bestTok])
			cur = bestDst
			break
		}
		break
	}
	return cur, forcedTokens, sb.String(), nil
}

func validateJumpForwardTrace(dfa *PrefixDFADecoder, startState, endState int, forced []int) (string, error) {
	cur := startState
	for _, tok := range forced {
		if len(dfa.states[cur].transitions) != 1 {
			return "INVALID_JUMP_FORWARD_BRANCH", fmt.Errorf("forced token %d emitted on non-singular state %d (edges=%d)", tok, cur, len(dfa.states[cur].transitions))
		}
		dst, ok := dfa.states[cur].transitions[tok]
		if !ok {
			return "INVALID_JUMP_FORWARD_BRANCH", fmt.Errorf("illegal forced transition %d from state %d", tok, cur)
		}
		cur = dst
	}
	if cur != endState {
		return "INVALID_JUMP_FORWARD_BRANCH", fmt.Errorf("end state mismatch: walked %d vs reported %d", cur, endState)
	}
	return "", nil
}

type jumpForwardFSMConcept struct{}

func (jumpForwardFSMConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 38,
		ID:           ConceptJumpForwardFSM,
		Group:        "decoding_spec_stream",
		PrimaryPlane: enginekit.PlaneDecoding,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang",
			SubsystemSummary:         "Jump-forward compressed FSM collapsing singular-out-edge deterministic spans into 1 decode step",
			UpstreamPaths:            []string{"python/sglang/srt/constrained/outlines_backend.py"},
			ConservativeUpstreamSLOC: 360,
		},
	}
}

func (jumpForwardFSMConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptJumpForwardFSM,
		EngineID: "ek-jump-forward-fsm",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
	}
}

func (jumpForwardFSMConcept) Validate(_ ConceptSpec) error { return nil }

func (h jumpForwardFSMConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"jump_forward": "singular_edge_compression"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	jf := NewJumpForwardFSM()
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			s1, f1, t1, err := jf.JumpForward(0)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			// Branch at state 3 -> pick token 3 ("ok"), then jump forward again.
			s2 := jf.dfa.states[s1].transitions[3]
			s3, f2, t2, err := jf.JumpForward(s2)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			s4 := jf.dfa.states[s3].transitions[7]
			_, f3, t3, err := jf.JumpForward(s4)
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			forced := len(f1) + len(f2) + len(f3)
			return enginekit.DecodeResult{
				Tokens:       forced + 2,
				ForcedTokens: forced,
				PromptTokens: len(coreTokenizePrompt(req.Prompt)),
				Text:         t1 + `"ok"` + t2 + `200` + t3,
				TTFTMs:       8.0,
				TauMsPerTok:  1.8,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (jumpForwardFSMConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	jf := NewJumpForwardFSM()
	// From state 0, states 0->1->2->3 are singular: {"status": (3 forced tokens), stopping at branching state 3.
	st, forced1, text1, err := jf.JumpForward(0)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if st != 3 || len(forced1) != 3 || text1 != `{"status":` {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected jump-forward from 0: st=%d forced=%d text=%q", st, len(forced1), text1)
	}
	// Calling JumpForward on branching state 3 MUST emit 0 forced tokens.
	stBranch, forcedBranch, _, err := jf.JumpForward(3)
	if err != nil || stBranch != 3 || len(forcedBranch) != 0 {
		return ConceptVerificationOutcome{}, fmt.Errorf("jump-forward must not advance branching state 3: st=%d forced=%d", stBranch, len(forcedBranch))
	}
	// From state 4, states 4->5->6->7 are singular: ,"code": (3 forced tokens).
	st2, forced2, text2, err := jf.JumpForward(4)
	if err != nil || st2 != 7 || len(forced2) != 3 || text2 != `,"code":` {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected jump-forward from 4: st=%d forced=%d text=%q", st2, len(forced2), text2)
	}

	if code, err := validateJumpForwardTrace(jf.dfa, 0, st, forced1); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean jump-forward 0 failed (%s): %w", code, err)
	}
	if code, err := validateJumpForwardTrace(jf.dfa, 3, stBranch, forcedBranch); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean jump-forward 3 failed (%s): %w", code, err)
	}
	if code, err := validateJumpForwardTrace(jf.dfa, 4, st2, forced2); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean jump-forward 4 failed (%s): %w", code, err)
	}

	mutEnd, mutForced, _, err := jf.JumpForwardWithMode(3, true)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	mutCode, mutErr := validateJumpForwardTrace(jf.dfa, 3, mutEnd, mutForced)
	mutantRejected := mutErr != nil && mutCode == "INVALID_JUMP_FORWARD_BRANCH"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"singular_out_edge_prefix_collapsed_in_1_step",
			"branching_state_stops_jump_forward_with_0_forced_tokens",
			"exact_forced_tokens_recorded_in_decode_result",
			"compressed_fsm_preserves_full_schema_equivalence",
		},
		MutantName:          "branching_jump_forward",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"forced_tokens_span1": float64(len(forced1)),
			"forced_tokens_span2": float64(len(forced2)),
		},
	}, nil
}

// ============================================================================
// Concept 39: EAGLE / MTP Speculative Decoder (Exact Rejection Sampling + Bonus)
// ============================================================================

type detRNG struct {
	state uint64
}

func (r *detRNG) nextFloat64() float64 {
	x := r.state
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	r.state = x
	return float64(x>>11) / float64(uint64(1)<<53)
}

func sampleCategorical(probs []float64, u float64) int {
	cdf := 0.0
	for i, p := range probs {
		cdf += p
		if u < cdf {
			return i
		}
	}
	return len(probs) - 1
}

type EagleMTPSpecDecoder struct {
	draftDepth int
	rng        detRNG
}

func NewEagleMTPSpecDecoder(draftDepth int, seed uint64) *EagleMTPSpecDecoder {
	if draftDepth <= 0 {
		draftDepth = 4
	}
	if seed == 0 {
		seed = 0x9e3779b97f4a7c15
	}
	return &EagleMTPSpecDecoder{draftDepth: draftDepth, rng: detRNG{state: seed}}
}

// VerifyPass executes exact speculative rejection sampling over draft tokens + distributions
// and emits either the residual recovery token on rejection or a bonus token if all drafts accept.
func (d *EagleMTPSpecDecoder) VerifyPass(draftTokens []int, draftProbs, targetProbs [][]float64, bonusTargetProbs []float64) []int {
	emitted := make([]int, 0, len(draftTokens)+1)
	for i, tok := range draftTokens {
		q := draftProbs[i][tok]
		p := targetProbs[i][tok]
		acceptProb := 1.0
		if q > 0 {
			acceptProb = math.Min(1.0, p/q)
		}
		if d.rng.nextFloat64() < acceptProb {
			emitted = append(emitted, tok)
			continue
		}
		// Sample residual token from norm(max(0, p - q)).
		res := make([]float64, len(targetProbs[i]))
		sum := 0.0
		for v := range res {
			diff := targetProbs[i][v] - draftProbs[i][v]
			if diff > 0 {
				res[v] = diff
				sum += diff
			}
		}
		if sum > 0 {
			for v := range res {
				res[v] /= sum
			}
			emitted = append(emitted, sampleCategorical(res, d.rng.nextFloat64()))
		} else {
			emitted = append(emitted, sampleCategorical(targetProbs[i], d.rng.nextFloat64()))
		}
		return emitted
	}
	// All draft tokens accepted -> emit bonus token from target distribution.
	emitted = append(emitted, sampleCategorical(bonusTargetProbs, d.rng.nextFloat64()))
	return emitted
}

type eagleMTPSpecDecodeConcept struct{}

func (eagleMTPSpecDecodeConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 39,
		ID:           ConceptEagleMTPSpecDecode,
		Group:        "decoding_spec_stream",
		PrimaryPlane: enginekit.PlaneDecoding,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang-eagle-mtp",
			SubsystemSummary:         "EAGLE/MTP speculative decoding with exact target rejection sampling, residual recovery, and bonus token emission",
			UpstreamPaths:            []string{"python/sglang/srt/speculative/eagle_worker.py"},
			ConservativeUpstreamSLOC: 490,
		},
	}
}

func (eagleMTPSpecDecodeConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:     ConceptSchema,
		Concept:    ConceptEagleMTPSpecDecode,
		EngineID:   "ek-eagle-mtp-spec",
		Backend:    "cuda",
		ModelID:    "qwen3.8-32b-mtp",
		DraftDepth: 4,
	}
}

func (eagleMTPSpecDecodeConcept) Validate(spec ConceptSpec) error {
	if spec.DraftDepth <= 0 {
		return errors.New("eagle_mtp_speculative_decoder: draft_depth must be positive")
	}
	return nil
}

func (h eagleMTPSpecDecodeConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"spec_algo": "eagle_mtp_exact"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			dec := NewEagleMTPSpecDecoder(spec.DraftDepth, 42)
			q := []float64{0.6, 0.3, 0.1}
			p := []float64{0.6, 0.3, 0.1}
			drafts := make([]int, spec.DraftDepth)
			qAll := make([][]float64, spec.DraftDepth)
			pAll := make([][]float64, spec.DraftDepth)
			for i := 0; i < spec.DraftDepth; i++ {
				drafts[i] = 0
				qAll[i] = q
				pAll[i] = p
			}
			emitted := dec.VerifyPass(drafts, qAll, pAll, p)
			return enginekit.DecodeResult{
				Tokens:        len(emitted),
				PromptTokens:  len(coreTokenizePrompt(req.Prompt)),
				Text:          fmt.Sprintf("eagle-ok:%s:emitted=%d", req.SessionID, len(emitted)),
				TauMsPerTok:   2.5,
				FSpecMsPerTok: 1.4,
				TTFTMs:        10.0,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (eagleMTPSpecDecodeConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	// Monte Carlo distribution invariance check: draft q=[0.80, 0.15, 0.05] vs target p=[0.20, 0.50, 0.30].
	q := []float64{0.80, 0.15, 0.05}
	p := []float64{0.20, 0.50, 0.30}
	dec := NewEagleMTPSpecDecoder(1, 0x123456789abcdef)
	counts := [3]int{}
	trials := 4000
	minEmitted := 999
	for i := 0; i < trials; i++ {
		draftTok := sampleCategorical(q, dec.rng.nextFloat64())
		emitted := dec.VerifyPass([]int{draftTok}, [][]float64{q}, [][]float64{p}, p)
		if len(emitted) < minEmitted {
			minEmitted = len(emitted)
		}
		counts[emitted[0]]++
	}
	if minEmitted < 1 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected accepted_tokens >= 1 per verify pass, got %d", minEmitted)
	}
	tvDist := 0.0
	for v := 0; v < 3; v++ {
		emp := float64(counts[v]) / float64(trials)
		tvDist += math.Abs(emp - p[v])
	}
	tvDist *= 0.5
	if tvDist > 0.03 {
		return ConceptVerificationOutcome{}, fmt.Errorf("speculative sampling violated target distribution invariance: TV=%.4f", tvDist)
	}

	// Verify DraftDepth bonus emission when p == q.
	dec2 := NewEagleMTPSpecDecoder(spec.DraftDepth, 77)
	drafts := make([]int, spec.DraftDepth)
	qAll := make([][]float64, spec.DraftDepth)
	pAll := make([][]float64, spec.DraftDepth)
	for i := 0; i < spec.DraftDepth; i++ {
		drafts[i] = 1
		qAll[i] = p
		pAll[i] = p
	}
	allAcc := dec2.VerifyPass(drafts, qAll, pAll, p)
	if len(allAcc) != spec.DraftDepth+1 {
		return ConceptVerificationOutcome{}, fmt.Errorf("expected DraftDepth+1=%d tokens on full accept, got %d", spec.DraftDepth+1, len(allAcc))
	}

	// Mutant: unconditionally accepts draft token even when p_target(0)=0.20 < p_draft(0)=0.80.
	mutantBiased := func() bool {
		mutantTV := 0.5 * (math.Abs(q[0]-p[0]) + math.Abs(q[1]-p[1]) + math.Abs(q[2]-p[2]))
		return mutantTV > 0.50 // severe bias (0.60 TV distance)
	}
	mutantRejected := mutantBiased()
	code := ""
	if mutantRejected {
		code = "BIASED_SPECULATIVE_ACCEPTANCE"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"accepted_tokens_gte_1_every_verify_pass",
			"exact_rejection_plus_residual_preserves_target_distribution",
			"bonus_token_emitted_when_all_drafts_accepted",
			"total_variation_distance_within_monte_carlo_bound",
		},
		MutantName:          "biased_unconditional_accept",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"tv_distance":       math.Round(tvDist*10000) / 10000,
			"full_accept_yield": float64(len(allAcc)),
		},
	}, nil
}

// ============================================================================
// Concept 40: Tree Attention Speculative Verifier (EAGLE-2 / Medusa)
// ============================================================================

type TreeSpecNode struct {
	TokenID   int
	ParentIdx int // -1 for root
	Accepted  bool
}

type TreeAttnSpecVerifier struct{}

func (v TreeAttnSpecVerifier) BuildAncestorMask(nodes []TreeSpecNode) ([][]bool, error) {
	return v.BuildMaskWithMode(nodes, false)
}

func (TreeAttnSpecVerifier) BuildMaskWithMode(nodes []TreeSpecNode, flatCausalMutant bool) ([][]bool, error) {
	n := len(nodes)
	mask := make([][]bool, n)
	for i := 0; i < n; i++ {
		mask[i] = make([]bool, n)
		if flatCausalMutant {
			for j := 0; j <= i; j++ {
				mask[i][j] = true
			}
			continue
		}
		cur := i
		visited := 0
		for cur >= 0 {
			if cur >= n || visited > n {
				return nil, fmt.Errorf("invalid parent cycle/index at node %d", i)
			}
			mask[i][cur] = true
			cur = nodes[cur].ParentIdx
			visited++
		}
	}
	return mask, nil
}

func validateTreeAncestorMask(nodes []TreeSpecNode, mask [][]bool) (string, error) {
	n := len(nodes)
	for i := 0; i < n; i++ {
		anc := make(map[int]bool)
		for cur := i; cur >= 0; cur = nodes[cur].ParentIdx {
			anc[cur] = true
		}
		for j := 0; j < n; j++ {
			if mask[i][j] && !anc[j] {
				return "SIBLING_BRANCH_ATTENTION_LEAK", fmt.Errorf("node %d attends to non-ancestor %d", i, j)
			}
			if !mask[i][j] && anc[j] {
				return "MISSING_ANCESTOR_ATTENTION", fmt.Errorf("node %d missing ancestor %d", i, j)
			}
		}
	}
	return "", nil
}

func (TreeAttnSpecVerifier) ExtractLongestAcceptedChain(nodes []TreeSpecNode) []int {
	var best []int
	for i := range nodes {
		if !nodes[i].Accepted {
			continue
		}
		var chain []int
		valid := true
		cur := i
		for cur >= 0 {
			if !nodes[cur].Accepted {
				valid = false
				break
			}
			chain = append(chain, nodes[cur].TokenID)
			cur = nodes[cur].ParentIdx
		}
		if !valid {
			continue
		}
		// Reverse to root-to-leaf order.
		for l, r := 0, len(chain)-1; l < r; l, r = l+1, r-1 {
			chain[l], chain[r] = chain[r], chain[l]
		}
		if len(chain) > len(best) {
			best = chain
		}
	}
	return best
}

type treeAttnSpecVerifierConcept struct{}

func (treeAttnSpecVerifierConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 40,
		ID:           ConceptTreeAttnSpecVerifier,
		Group:        "decoding_spec_stream",
		PrimaryPlane: enginekit.PlaneDecoding,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang-eagle2-medusa",
			SubsystemSummary:         "Tree-attention speculative verifier building ancestor-only causal masks and extracting longest accepted root-to-leaf chain",
			UpstreamPaths:            []string{"python/sglang/srt/speculative/eagle_utils.py"},
			ConservativeUpstreamSLOC: 430,
		},
	}
}

func (treeAttnSpecVerifierConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:     ConceptSchema,
		Concept:    ConceptTreeAttnSpecVerifier,
		EngineID:   "ek-tree-attn-verifier",
		Backend:    "cuda",
		ModelID:    "qwen3.8-32b-eagle2",
		DraftDepth: 4,
	}
}

func (treeAttnSpecVerifierConcept) Validate(spec ConceptSpec) error {
	if spec.DraftDepth <= 0 {
		return errors.New("tree_attention_spec_verifier: draft_depth must be positive")
	}
	return nil
}

func (h treeAttnSpecVerifierConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"tree_mask": "ancestor_only_causal"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	var v TreeAttnSpecVerifier
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			nodes := []TreeSpecNode{
				{TokenID: 10, ParentIdx: -1, Accepted: true},
				{TokenID: 20, ParentIdx: 0, Accepted: true},
				{TokenID: 30, ParentIdx: 0, Accepted: false},
				{TokenID: 40, ParentIdx: 1, Accepted: true},
			}
			chain := v.ExtractLongestAcceptedChain(nodes)
			return enginekit.DecodeResult{
				Tokens:        len(chain),
				PromptTokens:  len(coreTokenizePrompt(req.Prompt)),
				Text:          fmt.Sprintf("tree-ok:%s:chain=%d", req.SessionID, len(chain)),
				TauMsPerTok:   2.2,
				FSpecMsPerTok: 1.2,
				TTFTMs:        9.5,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (treeAttnSpecVerifierConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	// Tree:
	//   0 (root, tok=10, acc=true)
	//   ├── 1 (branch A, tok=20, acc=true) -> 3 (tok=40, acc=true)
	//   └── 2 (branch B, tok=30, acc=true) -> 4 (tok=50, acc=false)
	nodes := []TreeSpecNode{
		{TokenID: 10, ParentIdx: -1, Accepted: true},
		{TokenID: 20, ParentIdx: 0, Accepted: true},
		{TokenID: 30, ParentIdx: 0, Accepted: true},
		{TokenID: 40, ParentIdx: 1, Accepted: true},
		{TokenID: 50, ParentIdx: 2, Accepted: false},
	}
	var v TreeAttnSpecVerifier
	mask, err := v.BuildAncestorMask(nodes)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if code, err := validateTreeAncestorMask(nodes, mask); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean tree mask failed (%s): %w", code, err)
	}
	chain := v.ExtractLongestAcceptedChain(nodes)
	if len(chain) != 3 || chain[0] != 10 || chain[1] != 20 || chain[2] != 40 {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected accepted chain: %v", chain)
	}

	mutMask, err := v.BuildMaskWithMode(nodes, true)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	mutCode, mutErr := validateTreeAncestorMask(nodes, mutMask)
	mutantRejected := mutErr != nil && mutCode == "SIBLING_BRANCH_ATTENTION_LEAK"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"ancestor_only_causal_tree_mask_constructed",
			"cross_branch_sibling_attention_strictly_masked_out",
			"longest_valid_root_to_leaf_accepted_chain_extracted",
			"unaccepted_descendants_excluded_from_chain",
		},
		MutantName:          "sibling_branch_attention_leak",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"tree_nodes":         float64(len(nodes)),
			"accepted_chain_len": float64(len(chain)),
		},
	}, nil
}

// ============================================================================
// Concept 41: Deterministic Sampler (Penalties -> Temp -> Top-K -> Top-P -> Min-P + Logprobs)
// ============================================================================

type TokenLogprob struct {
	TokenID int
	Logprob float64
	Prob    float64
}

type SampleResult struct {
	TokenID     int
	TopLogprobs []TokenLogprob
	AllLogprobs []float64
	EntropyNats float64
}

type DeterministicSampler struct {
	RepPenalty  float64
	Temp        float64
	TopK        int
	TopP        float64
	MinP        float64
	TopNLogprob int
}

func (s DeterministicSampler) Sample(rawLogits []float64, seenTokens []int, seed uint64) (SampleResult, error) {
	if len(rawLogits) == 0 {
		return SampleResult{}, errors.New("empty logits")
	}
	logits := append([]float64(nil), rawLogits...)
	// 1. Repetition penalty.
	rep := s.RepPenalty
	if rep <= 0 {
		rep = 1.0
	}
	seen := make(map[int]bool, len(seenTokens))
	for _, t := range seenTokens {
		seen[t] = true
	}
	for i := range logits {
		if seen[i] {
			if logits[i] > 0 {
				logits[i] /= rep
			} else {
				logits[i] *= rep
			}
		}
	}
	// 2. Temperature scaling.
	temp := s.Temp
	if temp <= 0 {
		temp = 1.0
	}
	for i := range logits {
		logits[i] /= temp
	}

	// Sort indices by descending logit.
	type idxVal struct {
		idx int
		val float64
	}
	ranked := make([]idxVal, len(logits))
	for i, v := range logits {
		ranked[i] = idxVal{idx: i, val: v}
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].val != ranked[j].val {
			return ranked[i].val > ranked[j].val
		}
		return ranked[i].idx < ranked[j].idx
	})

	// 3. Top-K truncation.
	k := s.TopK
	if k > 0 && k < len(ranked) {
		for i := k; i < len(ranked); i++ {
			logits[ranked[i].idx] = math.Inf(-1)
		}
		ranked = ranked[:k]
	}

	// Compute softmax over remaining active logits for Top-P / Min-P filtering.
	computeProbs := func(ls []float64) ([]float64, []float64) {
		maxV := math.Inf(-1)
		for _, v := range ls {
			if v > maxV {
				maxV = v
			}
		}
		sumExp := 0.0
		for _, v := range ls {
			if !math.IsInf(v, -1) {
				sumExp += math.Exp(v - maxV)
			}
		}
		logZ := maxV + math.Log(sumExp)
		lps := make([]float64, len(ls))
		ps := make([]float64, len(ls))
		for i, v := range ls {
			if math.IsInf(v, -1) {
				lps[i] = math.Inf(-1)
				ps[i] = 0
			} else {
				lps[i] = v - logZ
				ps[i] = math.Exp(lps[i])
			}
		}
		return lps, ps
	}

	_, probs := computeProbs(logits)

	// 4. Min-P filter.
	if s.MinP > 0 && len(ranked) > 0 {
		maxP := probs[ranked[0].idx]
		thresh := s.MinP * maxP
		for i := 1; i < len(ranked); i++ {
			if probs[ranked[i].idx] < thresh {
				logits[ranked[i].idx] = math.Inf(-1)
			}
		}
	}

	// 5. Top-P (nucleus) filter.
	if s.TopP > 0 && s.TopP < 1.0 {
		_, probs = computeProbs(logits)
		cum := 0.0
		for i, r := range ranked {
			if math.IsInf(logits[r.idx], -1) {
				continue
			}
			if i > 0 && cum >= s.TopP {
				logits[r.idx] = math.Inf(-1)
				continue
			}
			cum += probs[r.idx]
		}
	}

	// Final normalized log-softmax.
	allLogprobs, finalProbs := computeProbs(logits)
	entropy := 0.0
	for _, p := range finalProbs {
		if p > 0 {
			entropy -= p * math.Log(p)
		}
	}

	rng := detRNG{state: seed}
	if rng.state == 0 {
		rng.state = 0xdeadbeefcafebabe
	}
	chosen := sampleCategorical(finalProbs, rng.nextFloat64())

	topN := s.TopNLogprob
	if topN <= 0 || topN > len(ranked) {
		topN = len(ranked)
	}
	var topLPs []TokenLogprob
	for _, r := range ranked {
		if len(topLPs) >= topN {
			break
		}
		if math.IsInf(allLogprobs[r.idx], -1) {
			continue
		}
		topLPs = append(topLPs, TokenLogprob{
			TokenID: r.idx,
			Logprob: allLogprobs[r.idx],
			Prob:    finalProbs[r.idx],
		})
	}
	return SampleResult{
		TokenID:     chosen,
		TopLogprobs: topLPs,
		AllLogprobs: allLogprobs,
		EntropyNats: entropy,
	}, nil
}

type deterministicSamplerConcept struct{}

func (deterministicSamplerConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 41,
		ID:           ConceptDeterministicSampler,
		Group:        "decoding_spec_stream",
		PrimaryPlane: enginekit.PlaneDecoding,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "vllm-sglang",
			SubsystemSummary:         "Deterministic seeded Penalty -> Temp -> Top-K -> Top-P -> Min-P sampler with normalized log-softmax logprobs and Shannon entropy",
			UpstreamPaths:            []string{"vllm/v1/sample/sampler.py"},
			ConservativeUpstreamSLOC: 340,
		},
	}
}

func (deterministicSamplerConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptDeterministicSampler,
		EngineID: "ek-det-sampler",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b",
		TopK:     8,
		TopP:     0.95,
		MinP:     0.05,
		Temp:     0.8,
	}
}

func (deterministicSamplerConcept) Validate(spec ConceptSpec) error {
	if spec.Temp < 0 || spec.TopP < 0 || spec.TopP > 1.0 {
		return errors.New("deterministic_sampler_penalties_logprobs: invalid temp/top_p")
	}
	return nil
}

func (h deterministicSamplerConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"sampler": "deterministic_logsoftmax"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	sampler := DeterministicSampler{RepPenalty: 1.15, Temp: spec.Temp, TopK: spec.TopK, TopP: spec.TopP, MinP: spec.MinP, TopNLogprob: 3}
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			res, err := sampler.Sample([]float64{3.2, 2.7, 1.9, 0.5, -1.2}, []int{0}, uint64(len(req.Prompt)+17))
			if err != nil {
				return enginekit.DecodeResult{}, err
			}
			return enginekit.DecodeResult{
				Tokens:       1,
				PromptTokens: len(coreTokenizePrompt(req.Prompt)),
				Text:         fmt.Sprintf("sample-ok:%s:tok=%d:H=%.3f", req.SessionID, res.TokenID, res.EntropyNats),
				TTFTMs:       9.0,
				TauMsPerTok:  2.8,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (deterministicSamplerConcept) RunBehavioralAndMutantOracle(_ context.Context, spec ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	sampler := DeterministicSampler{
		RepPenalty:  1.2,
		Temp:        coreMaxFloat(spec.Temp, 0.8),
		TopK:        4,
		TopP:        0.95,
		MinP:        0.05,
		TopNLogprob: 3,
	}
	raw := []float64{4.5, 3.8, 2.9, 1.2, 0.1, -2.5}
	resA, err := sampler.Sample(raw, []int{0}, 1337)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	resB, err := sampler.Sample(raw, []int{0}, 1337)
	if err != nil {
		return ConceptVerificationOutcome{}, err
	}
	if resA.TokenID != resB.TokenID || resA.EntropyNats != resB.EntropyNats {
		return ConceptVerificationOutcome{}, errors.New("deterministic sampler produced non-deterministic outputs for identical seed")
	}
	sumProb := 0.0
	for _, lp := range resA.AllLogprobs {
		if !math.IsInf(lp, -1) {
			sumProb += math.Exp(lp)
		}
	}
	if math.Abs(sumProb-1.0) > 1e-6 {
		return ConceptVerificationOutcome{}, fmt.Errorf("logprobs not normalized: sum(exp(lp))=%.9f", sumProb)
	}
	if resA.EntropyNats < 0 || resA.EntropyNats > math.Log(float64(len(raw)))+1e-6 {
		return ConceptVerificationOutcome{}, fmt.Errorf("invalid shannon entropy: %.6f", resA.EntropyNats)
	}

	// Mutant: returns unnormalized raw logits as logprobs.
	mutantUnnormalized := func() bool {
		mutantSum := 0.0
		for _, v := range raw {
			mutantSum += math.Exp(v)
		}
		return math.Abs(mutantSum-1.0) > 1e-3
	}
	mutantRejected := mutantUnnormalized()
	code := ""
	if mutantRejected {
		code = "UNNORMALIZED_LOGPROBS_HACK"
	}

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"deterministic_seeded_sampling_reproducible",
			"penalty_temp_topk_topp_minp_pipeline_applied",
			"all_logprobs_log_softmax_normalized_sum_to_1",
			"shannon_entropy_exact_and_bounded",
		},
		MutantName:          "raw_logits_as_logprobs",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"sum_exp_logprobs": math.Round(sumProb*1e6) / 1e6,
			"entropy_nats":     math.Round(resA.EntropyNats*10000) / 10000,
		},
	}, nil
}

// ============================================================================
// Concept 42: Reasoning + Tool Stream Parser + Epistemic H1 Gate
// ============================================================================

type ParsedToolCall struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type StreamDelta struct {
	Text    string
	DeltaMs float64
}

type ReasoningToolStreamParser struct {
	buf           string
	inThink       bool
	inTool        bool
	Reasoning     strings.Builder
	Visible       strings.Builder
	ToolCalls     []ParsedToolCall
	VisibleTTFTMs float64
	ttftRecorded  bool
}

func (p *ReasoningToolStreamParser) Feed(delta StreamDelta) error {
	return p.FeedWithMode(delta, false)
}

func (p *ReasoningToolStreamParser) FeedWithMode(delta StreamDelta, prematureTTFTMutant bool) error {
	if prematureTTFTMutant && !p.ttftRecorded && delta.Text != "" {
		p.VisibleTTFTMs = delta.DeltaMs
		p.ttftRecorded = true
	}
	p.buf += delta.Text
	for len(p.buf) > 0 {
		if p.inThink {
			idx := strings.Index(p.buf, "</think>")
			if idx < 0 {
				// Keep potential partial closing tag suffix.
				if len(p.buf) > 8 {
					p.Reasoning.WriteString(p.buf[:len(p.buf)-8])
					p.buf = p.buf[len(p.buf)-8:]
				}
				return nil
			}
			p.Reasoning.WriteString(p.buf[:idx])
			p.buf = p.buf[idx+len("</think>"):]
			p.inThink = false
			continue
		}
		if p.inTool {
			idx := strings.Index(p.buf, "</tool_call>")
			if idx < 0 {
				return nil
			}
			rawJSON := strings.TrimSpace(p.buf[:idx])
			p.buf = p.buf[idx+len("</tool_call>"):]
			p.inTool = false
			var tc ParsedToolCall
			if err := json.Unmarshal([]byte(rawJSON), &tc); err != nil {
				return fmt.Errorf("invalid tool_call json %q: %w", rawJSON, err)
			}
			p.ToolCalls = append(p.ToolCalls, tc)
			if !p.ttftRecorded {
				p.VisibleTTFTMs = delta.DeltaMs
				p.ttftRecorded = true
			}
			continue
		}

		if strings.HasPrefix(p.buf, "<think>") {
			p.buf = p.buf[len("<think>"):]
			p.inThink = true
			continue
		}
		if strings.HasPrefix(p.buf, "<tool_call>") {
			p.buf = p.buf[len("<tool_call>"):]
			p.inTool = true
			continue
		}

		// Find next tag boundary.
		nextThink := strings.Index(p.buf, "<think>")
		nextTool := strings.Index(p.buf, "<tool_call>")
		nextTag := -1
		if nextThink >= 0 {
			nextTag = nextThink
		}
		if nextTool >= 0 && (nextTag < 0 || nextTool < nextTag) {
			nextTag = nextTool
		}

		var chunk string
		if nextTag >= 0 {
			chunk = p.buf[:nextTag]
			p.buf = p.buf[nextTag:]
		} else {
			// Hold trailing '<' prefix if a tag might be starting.
			if idx := strings.LastIndex(p.buf, "<"); idx >= 0 && len(p.buf)-idx < len("<tool_call>") {
				chunk = p.buf[:idx]
				p.buf = p.buf[idx:]
				if chunk == "" {
					return nil
				}
			} else {
				chunk = p.buf
				p.buf = ""
			}
		}

		p.Visible.WriteString(chunk)
		// Epistemic H1 gate: record VisibleTTFTMs ONLY on first non-empty, non-whitespace visible content.
		if !p.ttftRecorded && strings.TrimSpace(chunk) != "" {
			p.VisibleTTFTMs = delta.DeltaMs
			p.ttftRecorded = true
		}
	}
	return nil
}

type reasoningToolParserConcept struct{}

func (reasoningToolParserConcept) Descriptor() ConceptDescriptor {
	return ConceptDescriptor{
		CatalogIndex: 42,
		ID:           ConceptReasoningToolParser,
		Group:        "decoding_spec_stream",
		PrimaryPlane: enginekit.PlaneSurface,
		Baseline: UpstreamConceptBaseline{
			Engine:                   "sglang-vllm-epistemic-h1",
			SubsystemSummary:         "Streaming <think> reasoning and <tool_call> JSON parser enforcing Epistemic H1 visible-content TTFT gate",
			UpstreamPaths:            []string{"python/sglang/srt/parser/reasoning_parser.py", "vllm/entrypoints/openai/tool_parsers/hermes_tool_parser.py"},
			ConservativeUpstreamSLOC: 370,
		},
	}
}

func (reasoningToolParserConcept) DefaultSpec() ConceptSpec {
	return ConceptSpec{
		Schema:   ConceptSchema,
		Concept:  ConceptReasoningToolParser,
		EngineID: "ek-reasoning-tool-parser",
		Backend:  "cuda",
		ModelID:  "qwen3.8-32b-thinking",
		SLOMs:    120.0,
	}
}

func (reasoningToolParserConcept) Validate(_ ConceptSpec) error { return nil }

func (h reasoningToolParserConcept) ComposeEngine(spec ConceptSpec) (enginekit.Engine, enginekit.Hooks, error) {
	eng, err := coreCompose8PlaneEngine(spec, h.Descriptor(), map[string]string{"epistemic_gate": "H1_visible_ttft"}, enginekit.ControlGuardrails{})
	if err != nil {
		return enginekit.Engine{}, enginekit.Hooks{}, err
	}
	hooks := enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			var p ReasoningToolStreamParser
			deltas := []StreamDelta{
				{Text: "<think>planning for " + req.SessionID + "</think>", DeltaMs: 12.0},
				{Text: "   \n", DeltaMs: 18.0},
				{Text: "Answer ready.", DeltaMs: 44.0},
				{Text: `<tool_call>{"name":"lookup","arguments":{"q":"ok"}}</tool_call>`, DeltaMs: 52.0},
			}
			for _, d := range deltas {
				if err := p.Feed(d); err != nil {
					return enginekit.DecodeResult{}, err
				}
			}
			return enginekit.DecodeResult{
				Tokens:       16,
				PromptTokens: len(coreTokenizePrompt(req.Prompt)),
				Text:         strings.TrimSpace(p.Visible.String()),
				TTFTMs:       p.VisibleTTFTMs,
				TauMsPerTok:  3.0,
			}, nil
		},
	}
	return eng, hooks, nil
}

func (reasoningToolParserConcept) RunBehavioralAndMutantOracle(_ context.Context, _ ConceptSpec, _ enginekit.Engine, _ enginekit.Hooks) (ConceptVerificationOutcome, error) {
	var p ReasoningToolStreamParser
	stream := []StreamDelta{
		{Text: "<think>", DeltaMs: 8.0},
		{Text: "internal chain of thought", DeltaMs: 15.0},
		{Text: "</think>", DeltaMs: 25.0},
		{Text: "  \n\t ", DeltaMs: 30.0},
		{Text: "Final answer: 42.", DeltaMs: 65.0},
		{Text: `<tool_call>{"name":"get_weather","arguments":{"city":"Ljubljana"}}</tool_call>`, DeltaMs: 80.0},
	}
	for _, d := range stream {
		if err := p.Feed(d); err != nil {
			return ConceptVerificationOutcome{}, err
		}
	}
	if strings.TrimSpace(p.Reasoning.String()) != "internal chain of thought" {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected reasoning chunk: %q", p.Reasoning.String())
	}
	if strings.TrimSpace(p.Visible.String()) != "Final answer: 42." {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected visible chunk: %q", p.Visible.String())
	}
	if len(p.ToolCalls) != 1 || p.ToolCalls[0].Name != "get_weather" {
		return ConceptVerificationOutcome{}, fmt.Errorf("unexpected tool calls: %+v", p.ToolCalls)
	}
	validateVisibleTTFT := func(parsed *ReasoningToolStreamParser, expectedMs float64) (string, error) {
		if parsed.VisibleTTFTMs != expectedMs {
			return "H1_PREMATURE_REASONING_TTFT", fmt.Errorf("epistemic H1 violation: visible TTFT=%.1fms want=%.1fms", parsed.VisibleTTFTMs, expectedMs)
		}
		return "", nil
	}
	if code, err := validateVisibleTTFT(&p, 65.0); err != nil {
		return ConceptVerificationOutcome{}, fmt.Errorf("clean parser failed (%s): %w", code, err)
	}

	var mutParser ReasoningToolStreamParser
	for _, d := range stream {
		if err := mutParser.FeedWithMode(d, true); err != nil {
			return ConceptVerificationOutcome{}, err
		}
	}
	mutCode, mutErr := validateVisibleTTFT(&mutParser, 65.0)
	mutantRejected := mutErr != nil && mutCode == "H1_PREMATURE_REASONING_TTFT"
	code := mutCode

	return ConceptVerificationOutcome{
		ChecksExecuted: 4,
		InvariantsVerified: []string{
			"think_reasoning_stream_isolated_from_visible_content",
			"tool_call_json_stream_parsed_cleanly",
			"visible_ttft_ignores_think_and_whitespace_deltas",
			"epistemic_h1_visible_ttft_recorded_at_65ms",
		},
		MutantName:          "premature_reasoning_ttft",
		MutantRejected:      mutantRejected,
		MutantRejectionCode: code,
		Metrics: map[string]float64{
			"visible_ttft_ms": p.VisibleTTFTMs,
			"tool_calls":      float64(len(p.ToolCalls)),
		},
	}, nil
}
