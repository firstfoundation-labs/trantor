package ctxplan

import (
	"fmt"
	"math"
	"math/bits"
	"slices"
	"sort"
	"strings"
	"sync"
)

// Candidate is one span the planner may keep resident: a Span (SAFE metadata only —
// never the bytes of a sealed span) plus the two numbers the optimizer trades off — the
// token Cost to keep it resident and the estimated Benefit of doing so. The field is named
// Cell for the relational reading (a candidate row), but its type is the local Span.
type Candidate struct {
	Cell    Span    `json:"cell"`
	Cost    int     `json:"cost"`    // resident token cost (see CostModel)
	Benefit float64 `json:"benefit"` // Forecast.Benefit score (the ISOLATED, per-span score)
	Area    string  `json:"area,omitempty"`
	// Precision is the layout policy that produced this candidate. The optimizer only
	// needs the candidate's cost/benefit; layout-aware callers use this metadata to explain
	// why a span was forced resident, planned normally, or kept as a pointer.
	Precision string `json:"precision,omitempty"`

	coverQuery     *queryTokenList
	coverMask      uint64
	coverExtra     []uint32
	coverQTotal    int
	coverRelWeight float64
	coverRest      float64
}

// density is benefit per token — the planner's ORDER BY key (the greedy knapsack ratio).
// A zero-cost candidate is treated as infinitely dense (free to keep, so always taken if
// it has any benefit); a zero-benefit candidate has density 0.
func (c Candidate) density() float64 {
	// Fail closed on a non-finite benefit: a NaN/Inf signal (e.g. a poisoned utility) must
	// never sort ahead of a real candidate or corrupt the budgeted selection.
	if math.IsNaN(c.Benefit) || math.IsInf(c.Benefit, 0) {
		return 0
	}
	if c.Cost <= 0 {
		if c.Benefit > 0 {
			return inf
		}
		return 0
	}
	return c.Benefit / float64(c.Cost)
}

const inf = 1e308

// CostModel estimates the resident token cost of keeping a cell in context. The default
// is TokenCost; a caller with a real tokenizer can supply its own (the planner only
// needs a monotone, deterministic size proxy).
type CostModel func(Span) int

// TokenCost is the default resident-cost estimate: ceil(bytes/4), the standard 4-bytes/token
// proxy (the same one memq/recall use), so a ctxplan budget and a downstream render report
// the same token units. An empty span costs 0.
func TokenCost(c Span) int {
	if c.Bytes <= 0 {
		return 0
	}
	return int((c.Bytes + 3) / 4)
}

// Tokenizer counts the tokens of a text — the one-method contract a real BPE /
// SentencePiece tokenizer satisfies. ctxplan defines it LOCALLY (the leaf imports nothing
// internal, by the foundation-tier rule) so the planner can take a REAL per-span token
// cost in place of the bytes/4 proxy: a higher-tier adapter wraps
// internal/tokenizer.Encoder (or any tokenizer) into this interface and passes
// TokenizerCost(it) as the CostModel. The planner only ever needs a monotone,
// deterministic size proxy, so a real count is a strictly-more-honest CostModel, not a
// correctness change.
type Tokenizer interface {
	Count(text string) int
}

// TokenizerCost returns a CostModel that prices a span by tokenizing its renderable text
// (role + descriptor — the SAFE metadata the planner actually sees; the full resident body
// is behind the store's gate and is a higher-tier concern) with tok. It is the
// "real-tokenizer CostModel" wiring: pass a Tokenizer, get the CostModel the planner,
// Candidates, and Materialize already accept. A nil tok falls back to TokenCost
// (fail-closed to the documented bytes/4 proxy), so a caller with no tokenizer on hand
// gets the original estimate with no special case. A non-positive count costs 0.
func TokenizerCost(tok Tokenizer) CostModel {
	if tok == nil {
		return TokenCost
	}
	return func(c Span) int {
		n := tok.Count(c.Role + " " + c.Descriptor)
		if n < 0 {
			return 0
		}
		return n
	}
}

// Budget is the O(1) cap on the resident view: at most Tokens tokens may be resident.
// It is the constant the whole concept rests on — the resident context stays bounded by
// Tokens no matter how many turns the session runs.
type Budget struct {
	Tokens int `json:"tokens"`
	// Backpressure selects what the plan does when the budget is under pressure — when a
	// span cannot be admitted because the resident cap is full. "" or "drop" (the default)
	// is best-effort partial admit: keep the prefix that fits and elide the over-budget
	// tail recoverably (today's never-raise behavior, byte-identical). "wait_for_space"
	// raises a Backpressure signal on the plan so the producer can block/backpressure until
	// the budget frees rather than accept the drop. The planner itself never blocks — it is
	// a pure, deterministic function; WAIT_FOR_SPACE surfaces the wait decision to the
	// producer (the only tier that can actually stall a writer), it does not enact it here.
	Backpressure string `json:"backpressure,omitempty"`
}

// Backpressure policies for budget-pressure admission (#3381 — the DROP-vs-WAIT knob).
const (
	// BackpressureDrop is the default: best-effort partial admit. The over-budget tail is
	// elided cold (ElideOverBudget, recoverable) and nothing raises — the never-raise
	// behavior trantor shipped before this knob existed.
	BackpressureDrop = "drop"
	// BackpressureWaitForSpace signals the producer to wait for the budget to free instead
	// of accepting the recoverable drop. The plan carries the signal (Plan.Backpressure);
	// the producer decides whether to stall — the pure planner never blocks.
	BackpressureWaitForSpace = "wait_for_space"
)

// normBackpressure maps an empty/unknown policy to the default DROP. An unrecognized value
// is treated as DROP (fail-safe to never-raise), so a typo can never silently stall a
// producer.
func normBackpressure(policy string) string {
	if policy == BackpressureWaitForSpace {
		return BackpressureWaitForSpace
	}
	return BackpressureDrop
}

// Selection is one span the plan keeps resident, carried in RENDER order (step ascending,
// so the materialized view reads like a coherent history even though SELECTION was by
// density). It carries the cost/benefit/density the optimizer used, for EXPLAIN.
type Selection struct {
	ID               string  `json:"id"`
	Step             int     `json:"step"`
	Role             string  `json:"role,omitempty"`
	Descriptor       string  `json:"descriptor,omitempty"`
	Area             string  `json:"area,omitempty"`
	Precision        string  `json:"precision,omitempty"`
	EvidenceCluster  string  `json:"evidence_cluster,omitempty"`
	EvidenceKind     string  `json:"evidence_kind,omitempty"`
	Cost             int     `json:"cost"`
	Benefit          float64 `json:"benefit"`
	Density          float64 `json:"density"`
	Pinned           bool    `json:"pinned,omitempty"`
	MinEvidenceFloor bool    `json:"min_evidence_floor,omitempty"`
}

// Elision is one span the plan keeps COLD — out of the resident view but RECOVERABLE.
// Digest (and ID) are the recovery handle: a pointer back into the lossless store, so the
// span pages back in on demand (a forecast miss is a page fault, not a lost fact). The
// presence of a recovery handle is exactly what faithful.go checks to distinguish a
// planned view from lossy compaction.
type Elision struct {
	ID              string  `json:"id"`
	Step            int     `json:"step"`
	Role            string  `json:"role,omitempty"`
	Area            string  `json:"area,omitempty"`
	Precision       string  `json:"precision,omitempty"`
	EvidenceCluster string  `json:"evidence_cluster,omitempty"`
	EvidenceKind    string  `json:"evidence_kind,omitempty"`
	Digest          string  `json:"digest,omitempty"` // content address — the page-back-in handle
	Cost            int     `json:"cost"`
	Benefit         float64 `json:"benefit"`
	Reason          string  `json:"reason"` // over_budget | sealed | tombstoned | pointer
}

// Elision reasons.
const (
	ElideOverBudget = "over_budget" // lost the knapsack: a denser span took the room
	ElideSealed     = "sealed"      // quarantined by the trust gate — never a candidate
	ElideTombstoned = "tombstoned"  // suppressed by context control — never a candidate
	ElideDuplicate  = "duplicate"   // byte-identical to an already-resident span (equal Digest) — kept cold, recoverable
	ElidePointer    = "pointer"     // intentionally kept as a recoverable pointer by the area layout
	ElideReleased   = "released"    // agent-declared no-longer-useful (release.go) — kept cold, recoverable, NOT suppressed
)

// Objectives.
const (
	ObjGreedy   = "greedy-density" // sort by benefit/cost, take while it fits (the production planner)
	ObjExact    = "exact-dp"       // 0/1-knapsack DP — the optimal-benefit oracle (small inputs only)
	ObjCoverage = "coverage"       // submodular greedy: marginal benefit/cost, relevance discounted by covered intents (1-1/e)
)

// Binding constraints surfaced in Plan/Explain so operators can see whether the turn was
// shaped by the evidence floor or by the ordinary resident budget cap.
const (
	BindResidentBudgetCap = "resident_budget_cap"
	BindPinsOverBudget    = "pins_over_budget"
	BindMinEvidenceFloor  = "min_evidence_floor"
)

// Plan is the planner's chosen O(1) view: the resident Selected set, the cold-but-
// recoverable Elided set, and the cost/benefit accounting — the analogue of a query
// plan plus its EXPLAIN. Selected+Elided partition every candidate (faithful.go proves
// it), so a Plan never destroys a span; it only decides which are resident.
type Plan struct {
	ID                    string      `json:"plan_id,omitempty"`
	Budget                int         `json:"budget"`
	Objective             string      `json:"objective"`
	Horizon               int         `json:"horizon,omitempty"`
	Selected              []Selection `json:"selected"`
	Elided                []Elision   `json:"elided"`
	Candidates            int         `json:"candidates"`
	CostUsed              int         `json:"cost_used"`
	PinnedTokens          int         `json:"pinned_tokens"`
	MinEvidenceTokens     int         `json:"min_evidence_tokens,omitempty"`
	MinEvidenceClusters   []string    `json:"min_evidence_clusters,omitempty"`
	MinEvidenceOverBudget bool        `json:"min_evidence_over_budget,omitempty"`
	BindingConstraint     string      `json:"binding_constraint,omitempty"`
	Benefit               float64     `json:"benefit"`     // sum of selected benefits — the objective achieved
	OverBudget            bool        `json:"over_budget"` // pins alone exceeded the budget (they stay; nothing else fits)
	// Backpressure is the producer-facing wait signal (#3381). It is set to
	// BackpressureWaitForSpace only when the budget's Backpressure policy is
	// WAIT_FOR_SPACE AND budget pressure actually forced a span cold — an over_budget
	// elision, or pins/floor overrunning the budget. Empty under the default DROP policy,
	// and empty under WAIT_FOR_SPACE when everything fit (nothing to wait for). The
	// producer reads it to decide whether to stall a writer until the budget frees.
	Backpressure string `json:"backpressure,omitempty"`
}

// Optimize is the planner: it chooses the resident view that maximizes total benefit
// subject to the token budget, treating pins and the trust gate as hard constraints.
//
//  1. SEALED / TOMBSTONED candidates are elided up front (they are never resident —
//     the poison/suppression invariant). They keep their recovery handle for audit but
//     can never be selected; a pin naming one is refused here too.
//  2. DUPLICATE-DIGEST candidates are collapsed to one representative (the content-dedup
//     phase). Two byte-identical spans (equal Digest) would otherwise both ride into the
//     resident view and both charge the budget for the same bytes — pure redundancy. The
//     non-representatives are elided as ElideDuplicate (recoverable via their Digest) so
//     Audit still partitions them; a pin wins the representative slot when one is pinned.
//  3. PINNED candidates (ID in pins, and not sealed/tombstoned/duplicate) are forced
//     resident and charged to the budget FIRST. If the pins alone exceed the budget they
//     STILL stay (a turn cannot proceed without them) and OverBudget is set; nothing else
//     is added.
//  4. The remaining budget is filled by a 0/1 knapsack over the rest — greedy-by-density
//     (ObjGreedy, the deterministic production planner), exact DP (ObjExact, the optimal-
//     benefit oracle, used to bound the greedy gap on small inputs), or the submodular
//     coverage greedy (ObjCoverage, which discounts relevance by the intents already
//     resident — the broad-coverage axis).
//
// pins may be nil. The result is deterministic: every sort has a total tie-break, so the
// same (candidates, budget, pins, objective) yields a byte-identical Plan.
func Optimize(cands []Candidate, b Budget, pins map[string]bool, objective string) Plan {
	return OptimizeWithReleases(cands, b, pins, nil, objective)
}

// OptimizeWithReleases is Optimize plus the agent-declared release lane (#2225): a
// candidate in released that is NOT pinned and NOT owed by a needed evidence cluster is
// elided up front as ElideReleased — cold, recoverable, its budget freed — before dedup
// and the knapsack run. Precedence is sealed/tombstoned (the trust lanes always win),
// then pin over release, then the minimum evidence floor over release (#2949 — the same
// over-retain bias as the pin fence: a false-retain costs tokens, a false-free costs
// context), then release. A released span the floor holds stays RESIDENT and is reported
// FloorHeld (release.go), so the release lane can never strip a resident decisive fact's
// cluster neighborhood into an isolated needle — see minEvidenceFloorRows for the precise
// invariant. released may be nil; Optimize delegates here with nil, so the two entry
// points can never diverge.
type planScratch struct {
	cands            []Candidate
	trustedIdx       []int
	liveIdx          []int
	pinnedIdx        []int
	floorIdx         []int
	freeIdx          []int
	earlyElideIdx    []int
	earlyElideReason []uint8
	floorMask        []bool
	order            []int
	densities        []float64
	chosen           []bool
	dedupSlots       []int32
	dedupStamps      []uint32
	dedupGen         uint32
}

var planScratchPool = sync.Pool{
	New: func() any {
		return &planScratch{}
	},
}

func acquirePlanScratch() *planScratch {
	sc := planScratchPool.Get().(*planScratch)
	sc.trustedIdx = sc.trustedIdx[:0]
	sc.liveIdx = sc.liveIdx[:0]
	sc.pinnedIdx = sc.pinnedIdx[:0]
	sc.floorIdx = sc.floorIdx[:0]
	sc.freeIdx = sc.freeIdx[:0]
	sc.earlyElideIdx = sc.earlyElideIdx[:0]
	sc.earlyElideReason = sc.earlyElideReason[:0]
	sc.floorMask = sc.floorMask[:0]
	sc.order = sc.order[:0]
	sc.densities = sc.densities[:0]
	sc.chosen = sc.chosen[:0]
	return sc
}

func releasePlanScratch(sc *planScratch) {
	if len(sc.cands) > 0 {
		clear(sc.cands)
		sc.cands = sc.cands[:0]
	}
	planScratchPool.Put(sc)
}

const (
	reasonCodeSealed uint8 = iota
	reasonCodeTombstoned
	reasonCodeReleased
	reasonCodeDuplicate
)

func earlyReasonString(code uint8) string {
	switch code {
	case reasonCodeSealed:
		return ElideSealed
	case reasonCodeTombstoned:
		return ElideTombstoned
	case reasonCodeReleased:
		return ElideReleased
	default:
		return ElideDuplicate
	}
}

func OptimizeWithReleases(cands []Candidate, b Budget, pins, released map[string]bool, objective string) Plan {
	sc := acquirePlanScratch()
	p := optimizeWithScratch(sc, cands, b, pins, released, objective)
	releasePlanScratch(sc)
	return p
}

func optimizeWithScratch(sc *planScratch, cands []Candidate, b Budget, pins, released map[string]bool, objective string) Plan {
	budgetTokens := b.Tokens
	if budgetTokens < 0 {
		budgetTokens = 0
	}
	p := Plan{Budget: budgetTokens, Objective: objective, Candidates: len(cands)}
	if len(cands) == 0 {
		switch objective {
		case ObjExact, ObjCoverage:
		default:
			p.Objective = ObjGreedy
		}
		applyBackpressure(&p, b.Backpressure)
		finalize(&p, 0)
		return p
	}

	if cap(sc.trustedIdx) < len(cands) {
		sc.trustedIdx = make([]int, 0, len(cands))
	}
	trustedIdx := sc.trustedIdx[:0]
	earlyIdx := sc.earlyElideIdx[:0]
	earlyReason := sc.earlyElideReason[:0]

	for i := range cands {
		switch {
		case cands[i].Cell.Sealed:
			earlyIdx = append(earlyIdx, i)
			earlyReason = append(earlyReason, reasonCodeSealed)
		case cands[i].Cell.Tombstoned:
			earlyIdx = append(earlyIdx, i)
			earlyReason = append(earlyReason, reasonCodeTombstoned)
		default:
			trustedIdx = append(trustedIdx, i)
		}
	}

	var liveIdx []int
	if len(released) == 0 {
		liveIdx = trustedIdx
	} else {
		needed := neededEvidenceClustersIdx(cands, trustedIdx, pins, released)
		if cap(sc.liveIdx) < len(trustedIdx) {
			sc.liveIdx = make([]int, 0, len(trustedIdx))
		}
		liveIdx = sc.liveIdx[:0]
		for _, idx := range trustedIdx {
			c := &cands[idx]
			if released[c.Cell.ID] && !pins[c.Cell.ID] && !needed[evidenceCluster(c.Cell)] {
				earlyIdx = append(earlyIdx, idx)
				earlyReason = append(earlyReason, reasonCodeReleased)
				continue
			}
			liveIdx = append(liveIdx, idx)
		}
	}

	liveIdx, earlyIdx, earlyReason = sc.dedupIndices(cands, liveIdx, pins, earlyIdx, earlyReason)

	floorMask, floorClusters := sc.minEvidenceFloorMask(cands, liveIdx, pins, released)
	p.MinEvidenceClusters = floorClusters

	if cap(sc.freeIdx) < len(liveIdx) {
		sc.freeIdx = make([]int, 0, len(liveIdx))
	}
	pinnedIdx := sc.pinnedIdx[:0]
	floorIdx := sc.floorIdx[:0]
	freeIdx := sc.freeIdx[:0]

	for pos, idx := range liveIdx {
		id := cands[idx].Cell.ID
		switch {
		case len(pins) > 0 && pins[id]:
			pinnedIdx = append(pinnedIdx, idx)
		case len(floorMask) > 0 && floorMask[pos]:
			floorIdx = append(floorIdx, idx)
		case len(released) > 0 && released[id]:
			earlyIdx = append(earlyIdx, idx)
			earlyReason = append(earlyReason, reasonCodeReleased)
		default:
			freeIdx = append(freeIdx, idx)
		}
	}

	sc.trustedIdx = trustedIdx
	sc.liveIdx = liveIdx
	sc.pinnedIdx = pinnedIdx
	sc.floorIdx = floorIdx
	sc.freeIdx = freeIdx
	sc.earlyElideIdx = earlyIdx
	sc.earlyElideReason = earlyReason

	used := 0
	for _, idx := range pinnedIdx {
		used += cands[idx].Cost
	}
	p.PinnedTokens = used
	if len(floorMask) > 0 {
		for pos, idx := range liveIdx {
			if floorMask[pos] {
				p.MinEvidenceTokens += cands[idx].Cost
			}
		}
	}

	appendPinnedAndFloor := func() int {
		addedCost := 0
		for _, idx := range pinnedIdx {
			c := cands[idx]
			onFloor := len(floorMask) > 0 && floorMaskHasID(cands, liveIdx, floorMask, c.Cell.ID)
			p.Selected = append(p.Selected, selectionOf(c, true, onFloor))
			p.Benefit += c.Benefit
		}
		for _, idx := range floorIdx {
			c := cands[idx]
			p.Selected = append(p.Selected, selectionOf(c, false, true))
			addedCost += c.Cost
			p.Benefit += c.Benefit
		}
		return addedCost
	}

	appendEarlyElisions := func(totalElided int) {
		if totalElided > 0 {
			p.Elided = make([]Elision, 0, totalElided)
			for k, idx := range earlyIdx {
				p.Elided = append(p.Elided, elisionOf(cands[idx], earlyReasonString(earlyReason[k])))
			}
		}
	}

	remaining := budgetTokens - used
	if remaining < 0 {
		p.OverBudget = true
		totalSelected := len(pinnedIdx) + len(floorIdx)
		if totalSelected > 0 {
			p.Selected = make([]Selection, 0, totalSelected)
		}
		used += appendPinnedAndFloor()
		if len(floorIdx) > 0 {
			p.MinEvidenceOverBudget = true
			p.BindingConstraint = BindMinEvidenceFloor
		} else {
			p.BindingConstraint = BindPinsOverBudget
		}
		appendEarlyElisions(len(earlyIdx) + len(freeIdx))
		for _, idx := range freeIdx {
			p.Elided = append(p.Elided, elisionOf(cands[idx], ElideOverBudget))
		}
		applyBackpressureFlag(&p, b.Backpressure, len(freeIdx) > 0)
		finalize(&p, used)
		return p
	}

	floorCost := 0
	for _, idx := range floorIdx {
		floorCost += cands[idx].Cost
	}
	if budgetTokens-(used+floorCost) < 0 {
		totalSelected := len(pinnedIdx) + len(floorIdx)
		if totalSelected > 0 {
			p.Selected = make([]Selection, 0, totalSelected)
		}
		used += appendPinnedAndFloor()
		p.OverBudget = true
		p.MinEvidenceOverBudget = true
		p.BindingConstraint = BindMinEvidenceFloor
		appendEarlyElisions(len(earlyIdx) + len(freeIdx))
		for _, idx := range freeIdx {
			p.Elided = append(p.Elided, elisionOf(cands[idx], ElideOverBudget))
		}
		applyBackpressureFlag(&p, b.Backpressure, len(freeIdx) > 0)
		finalize(&p, used)
		return p
	}

	remaining = budgetTokens - (used + floorCost)
	var chosen []bool
	var chosenCount int
	switch objective {
	case ObjExact:
		chosen, chosenCount = sc.knapsackExactIdx(cands, freeIdx, remaining)
	case ObjCoverage:
		chosen, chosenCount = sc.knapsackCoverageIdx(cands, freeIdx, remaining)
	default:
		p.Objective = ObjGreedy
		chosen, chosenCount = sc.knapsackGreedyIdx(cands, freeIdx, remaining)
	}

	totalSelected := len(pinnedIdx) + len(floorIdx) + chosenCount
	if totalSelected > 0 {
		p.Selected = make([]Selection, 0, totalSelected)
	}
	used += appendPinnedAndFloor()

	overBudgetCount := len(freeIdx) - chosenCount
	appendEarlyElisions(len(earlyIdx) + overBudgetCount)

	for i, idx := range freeIdx {
		c := cands[idx]
		if chosen[i] {
			p.Selected = append(p.Selected, selectionOf(c, false, false))
			used += c.Cost
			p.Benefit += c.Benefit
		} else {
			p.Elided = append(p.Elided, elisionOf(c, ElideOverBudget))
		}
	}
	if p.MinEvidenceTokens > 0 {
		p.BindingConstraint = BindMinEvidenceFloor
	} else if overBudgetCount > 0 {
		p.BindingConstraint = BindResidentBudgetCap
	}
	applyBackpressureFlag(&p, b.Backpressure, overBudgetCount > 0)
	finalize(&p, used)
	return p
}

func applyBackpressure(p *Plan, policy string) {
	if normBackpressure(policy) != BackpressureWaitForSpace {
		return
	}
	if p.OverBudget || hasOverBudgetElision(*p) {
		p.Backpressure = BackpressureWaitForSpace
	}
}

func applyBackpressureFlag(p *Plan, policy string, hadOverBudgetElision bool) {
	if normBackpressure(policy) != BackpressureWaitForSpace {
		return
	}
	if p.OverBudget || hadOverBudgetElision {
		p.Backpressure = BackpressureWaitForSpace
	}
}

func finalize(p *Plan, used int) {
	p.CostUsed = used
	if len(p.Selected) > 1 {
		slices.SortStableFunc(p.Selected, func(a, b Selection) int {
			if a.Step != b.Step {
				if a.Step < b.Step {
					return -1
				}
				return 1
			}
			if a.ID < b.ID {
				return -1
			}
			if a.ID > b.ID {
				return 1
			}
			return 0
		})
	}
	if len(p.Elided) > 1 {
		slices.SortStableFunc(p.Elided, func(a, b Elision) int {
			if a.Step != b.Step {
				if a.Step < b.Step {
					return -1
				}
				return 1
			}
			if a.ID < b.ID {
				return -1
			}
			if a.ID > b.ID {
				return 1
			}
			return 0
		})
	}
}

func (sc *planScratch) ensureChosen(n int) []bool {
	if cap(sc.chosen) < n {
		sc.chosen = make([]bool, n)
	} else {
		sc.chosen = sc.chosen[:n]
		clear(sc.chosen)
	}
	return sc.chosen
}

func (sc *planScratch) knapsackGreedyIdx(cands []Candidate, freeIdx []int, budget int) ([]bool, int) {
	n := len(freeIdx)
	chosen := sc.ensureChosen(n)
	if n == 0 || budget < 0 {
		return chosen, 0
	}
	if cap(sc.order) < n {
		sc.order = make([]int, n)
	} else {
		sc.order = sc.order[:n]
	}
	if cap(sc.densities) < n {
		sc.densities = make([]float64, n)
	} else {
		sc.densities = sc.densities[:n]
	}
	order := sc.order
	densities := sc.densities
	hasNaN := false
	for i, idx := range freeIdx {
		order[i] = i
		b := cands[idx].Benefit
		if math.IsNaN(b) {
			hasNaN = true
		}
		densities[i] = cands[idx].density()
	}
	if hasNaN {
		sort.SliceStable(order, func(a, b int) bool {
			oa, ob := order[a], order[b]
			di, dj := densities[oa], densities[ob]
			if di != dj {
				return di > dj
			}
			ca, cb := &cands[freeIdx[oa]], &cands[freeIdx[ob]]
			if ca.Benefit != cb.Benefit {
				return ca.Benefit > cb.Benefit
			}
			if ca.Cell.Step != cb.Cell.Step {
				return ca.Cell.Step < cb.Cell.Step
			}
			return ca.Cell.ID < cb.Cell.ID
		})
	} else {
		slices.SortFunc(order, func(oa, ob int) int {
			di, dj := densities[oa], densities[ob]
			if di != dj {
				if di > dj {
					return -1
				}
				return 1
			}
			ca, cb := &cands[freeIdx[oa]], &cands[freeIdx[ob]]
			if ca.Benefit != cb.Benefit {
				if ca.Benefit > cb.Benefit {
					return -1
				}
				return 1
			}
			if ca.Cell.Step != cb.Cell.Step {
				if ca.Cell.Step < cb.Cell.Step {
					return -1
				}
				return 1
			}
			if ca.Cell.ID != cb.Cell.ID {
				if ca.Cell.ID < cb.Cell.ID {
					return -1
				}
				return 1
			}
			if oa < ob {
				return -1
			}
			if oa > ob {
				return 1
			}
			return 0
		})
	}
	used := 0
	chosenCount := 0
	for _, pos := range order {
		c := &cands[freeIdx[pos]]
		if c.Benefit <= 0 {
			continue
		}
		if used+c.Cost <= budget {
			chosen[pos] = true
			chosenCount++
			used += c.Cost
		}
	}
	return chosen, chosenCount
}

func (sc *planScratch) knapsackExactIdx(cands []Candidate, freeIdx []int, budget int) ([]bool, int) {
	nFree := len(freeIdx)
	chosen := sc.ensureChosen(nFree)
	type item struct {
		pos, cost int
		val       int64
	}
	var items []item
	for pos, idx := range freeIdx {
		c := &cands[idx]
		if c.Benefit > 0 && c.Cost <= budget {
			items = append(items, item{pos: pos, cost: c.Cost, val: scaleBenefit(c.Benefit)})
		}
	}
	if budget <= 0 || len(items) == 0 {
		return chosen, 0
	}
	if int64(len(items))*int64(budget) > DPExactLimit {
		return sc.knapsackGreedyIdx(cands, freeIdx, budget)
	}
	n := len(items)
	dp := make([]int64, budget+1)
	take := make([][]bool, n)
	for i := 0; i < n; i++ {
		take[i] = make([]bool, budget+1)
		ci, vi := items[i].cost, items[i].val
		for w := budget; w >= ci; w-- {
			if c := dp[w-ci] + vi; c > dp[w] {
				dp[w] = c
				take[i][w] = true
			}
		}
	}
	w := budget
	chosenCount := 0
	for i := n - 1; i >= 0; i-- {
		if take[i][w] {
			chosen[items[i].pos] = true
			chosenCount++
			w -= items[i].cost
		}
	}
	return chosen, chosenCount
}

func scaleBenefit(b float64) int64 {
	if math.IsNaN(b) || b <= 0 {
		return 0
	}
	v := math.Round(b * BenefitScale)
	if v > maxScaledBenefit {
		return maxScaledBenefit
	}
	return int64(v)
}

const maxScaledBenefit = 1_000_000_000_000_000

const DPExactLimit = 20_000_000

const BenefitScale = 1_000_000

func hashDigest64(d string) uint64 {
	h := uint64(14695981039346656037)
	n := len(d)
	if n <= 32 {
		for i := 0; i < n; i++ {
			h ^= uint64(d[i])
			h *= 1099511628211
		}
		return h
	}
	for i := 0; i < 16; i++ {
		h ^= uint64(d[i])
		h *= 1099511628211
	}
	for i := n - 8; i < n; i++ {
		h ^= uint64(d[i])
		h *= 1099511628211
	}
	h ^= uint64(n)
	return h
}

func nextPow2Dedup(need int) int {
	sz := 64
	for sz < need {
		sz <<= 1
	}
	return sz
}

func (sc *planScratch) dedupIndices(cands []Candidate, liveIdx []int, pins map[string]bool, earlyIdx []int, earlyReason []uint8) ([]int, []int, []uint8) {
	if len(liveIdx) <= 1 {
		return liveIdx, earlyIdx, earlyReason
	}
	tableSize := nextPow2Dedup(len(liveIdx) * 2)
	if len(sc.dedupSlots) < tableSize {
		sc.dedupSlots = make([]int32, tableSize)
		sc.dedupStamps = make([]uint32, tableSize)
		sc.dedupGen = 1
	} else {
		sc.dedupGen++
		if sc.dedupGen == 0 {
			clear(sc.dedupStamps)
			sc.dedupGen = 1
		}
	}
	mask := uint64(len(sc.dedupSlots) - 1)
	gen := sc.dedupGen
	slots := sc.dedupSlots
	stamps := sc.dedupStamps
	hasDup := false
	for _, idx := range liveIdx {
		d := cands[idx].Cell.Digest
		if d == "" {
			continue
		}
		slot := int(hashDigest64(d) & mask)
		for stamps[slot] == gen {
			prev := int(slots[slot])
			if cands[prev].Cell.Digest == d {
				hasDup = true
				break
			}
			slot = (slot + 1) & int(mask)
		}
		if hasDup {
			break
		}
		stamps[slot] = gen
		slots[slot] = int32(idx)
	}
	if !hasDup {
		return liveIdx, earlyIdx, earlyReason
	}

	groups := make(map[string][]int, len(liveIdx))
	order := make([]string, 0, len(liveIdx))
	for pos, idx := range liveIdx {
		d := cands[idx].Cell.Digest
		if d == "" {
			continue
		}
		if _, ok := groups[d]; !ok {
			order = append(order, d)
		}
		groups[d] = append(groups[d], pos)
	}
	elide := make([]bool, len(liveIdx))
	for _, d := range order {
		positions := groups[d]
		if len(positions) <= 1 {
			continue
		}
		best := positions[0]
		for _, pos := range positions[1:] {
			if betterRep(cands[liveIdx[pos]], cands[liveIdx[best]], pins) {
				best = pos
			}
		}
		for _, pos := range positions {
			if pos == best {
				continue
			}
			elide[pos] = true
			earlyIdx = append(earlyIdx, liveIdx[pos])
			earlyReason = append(earlyReason, reasonCodeDuplicate)
		}
	}
	w := 0
	for pos, idx := range liveIdx {
		if !elide[pos] {
			liveIdx[w] = idx
			w++
		}
	}
	return liveIdx[:w], earlyIdx, earlyReason
}

func betterRep(a, b Candidate, pins map[string]bool) bool {
	pa, pb := pins[a.Cell.ID], pins[b.Cell.ID]
	if pa != pb {
		return pa
	}
	return candidateStepIDLess(a, b)
}

func (sc *planScratch) minEvidenceFloorMask(cands []Candidate, liveIdx []int, pins, released map[string]bool) ([]bool, []string) {
	clusterNeeded := neededEvidenceClustersIdx(cands, liveIdx, pins, released)
	if len(clusterNeeded) == 0 {
		return nil, make([]string, 0)
	}
	clusters := make([]string, 0, len(clusterNeeded))
	for cluster := range clusterNeeded {
		clusters = append(clusters, cluster)
	}
	sort.Strings(clusters)
	n := len(liveIdx)
	if cap(sc.floorMask) < n {
		sc.floorMask = make([]bool, n)
	} else {
		sc.floorMask = sc.floorMask[:n]
		clear(sc.floorMask)
	}
	mask := sc.floorMask
	for pos, idx := range liveIdx {
		if clusterNeeded[evidenceCluster(cands[idx].Cell)] {
			mask[pos] = true
		}
	}
	return mask, clusters
}

func neededEvidenceClustersIdx(cands []Candidate, idxs []int, pins, released map[string]bool) map[string]bool {
	var needed map[string]bool
	for _, idx := range idxs {
		c := &cands[idx]
		cluster := evidenceCluster(c.Cell)
		if cluster == "" {
			continue
		}
		if NormEvidenceKind(evidenceKind(c.Cell)) != EvidenceDecisive {
			continue
		}
		if len(released) > 0 && released[c.Cell.ID] && !pins[c.Cell.ID] {
			continue
		}
		if c.Benefit > 0 || (len(pins) > 0 && pins[c.Cell.ID]) {
			if needed == nil {
				needed = make(map[string]bool)
			}
			needed[cluster] = true
		}
	}
	return needed
}

func evidenceCluster(s Span) string {
	if s.EvidenceCluster != "" {
		return s.EvidenceCluster
	}
	if len(s.Attrs) > 0 {
		return s.Attrs["evidence_cluster"]
	}
	return ""
}

func evidenceKind(s Span) string {
	if s.EvidenceKind != "" {
		return s.EvidenceKind
	}
	if len(s.Attrs) > 0 {
		return s.Attrs["evidence_kind"]
	}
	return ""
}

func floorMaskHasID(cands []Candidate, liveIdx []int, floorMask []bool, id string) bool {
	for pos, idx := range liveIdx {
		if floorMask[pos] && cands[idx].Cell.ID == id {
			return true
		}
	}
	return false
}

func hasOverBudgetElision(p Plan) bool {
	for _, e := range p.Elided {
		if e.Reason == ElideOverBudget {
			return true
		}
	}
	return false
}

func candidateStepIDLess(a, b Candidate) bool {
	if a.Cell.Step != b.Cell.Step {
		return a.Cell.Step < b.Cell.Step
	}
	return a.Cell.ID < b.Cell.ID
}

func (sc *planScratch) knapsackCoverageIdx(cands []Candidate, freeIdx []int, budget int) ([]bool, int) {
	n := len(freeIdx)
	chosen := sc.ensureChosen(n)
	if n == 0 || budget < 0 {
		return chosen, 0
	}
	fast := true
	var sharedQuery *queryTokenList
	for _, idx := range freeIdx {
		c := &cands[idx]
		if c.coverQTotal > 0 {
			if c.coverQTotal > queryFastMax || len(c.coverExtra) > 0 || c.coverQuery == nil {
				fast = false
				break
			}
			if sharedQuery == nil {
				sharedQuery = c.coverQuery
			} else if sharedQuery != c.coverQuery {
				fast = false
				break
			}
		}
	}
	if fast {
		var coveredMask uint64
		used := 0
		chosenCount := 0
		for {
			best := -1
			bestDensity := 0.0
			bestMarg := 0.0
			for pos, idx := range freeIdx {
				if chosen[pos] {
					continue
				}
				c := &cands[idx]
				if used+c.Cost > budget {
					continue
				}
				var marg float64
				if c.coverQTotal > 0 {
					fresh := bits.OnesCount64(c.coverMask &^ coveredMask)
					marg = c.coverRelWeight*float64(fresh)/float64(c.coverQTotal) + c.coverRest
				} else {
					marg = c.Benefit
				}
				if math.IsNaN(marg) || math.IsInf(marg, 0) || marg <= 0 {
					continue
				}
				d := inf
				if c.Cost > 0 {
					d = marg / float64(c.Cost)
				}
				if best < 0 || d > bestDensity ||
					(d == bestDensity && coverageTieBreak(*c, cands[freeIdx[best]], marg, bestMarg)) {
					best = pos
					bestDensity = d
					bestMarg = marg
				}
			}
			if best < 0 {
				break
			}
			chosen[best] = true
			chosenCount++
			bestCand := &cands[freeIdx[best]]
			coveredMask |= bestCand.coverMask
			used += bestCand.Cost
		}
		return chosen, chosenCount
	}

	covered := map[string]bool{}
	used := 0
	chosenCount := 0
	for {
		best := -1
		bestDensity := 0.0
		bestMarg := 0.0
		for pos, idx := range freeIdx {
			if chosen[pos] {
				continue
			}
			c := &cands[idx]
			if used+c.Cost > budget {
				continue
			}
			marg := coverageMarginal(*c, covered)
			if marg <= 0 {
				continue
			}
			d := inf
			if c.Cost > 0 {
				d = marg / float64(c.Cost)
			}
			if best < 0 || d > bestDensity ||
				(d == bestDensity && coverageTieBreak(*c, cands[freeIdx[best]], marg, bestMarg)) {
				best = pos
				bestDensity = d
				bestMarg = marg
			}
		}
		if best < 0 {
			break
		}
		chosen[best] = true
		chosenCount++
		bestCand := &cands[freeIdx[best]]
		if bestCand.coverQuery != nil {
			toks := bestCand.coverQuery.tokens
			m := bestCand.coverMask
			for m != 0 {
				bit := bits.TrailingZeros64(m)
				if bit < len(toks) {
					covered[toks[bit]] = true
				}
				m &= m - 1
			}
			for _, extraIdx := range bestCand.coverExtra {
				if int(extraIdx) < len(toks) {
					covered[toks[extraIdx]] = true
				}
			}
		}
		used += bestCand.Cost
	}
	return chosen, chosenCount
}

func coverageMarginal(c Candidate, covered map[string]bool) float64 {
	var marg float64
	if c.coverQTotal > 0 {
		fresh := 0
		if c.coverQuery != nil {
			toks := c.coverQuery.tokens
			m := c.coverMask
			for m != 0 {
				bit := bits.TrailingZeros64(m)
				if bit < len(toks) && !covered[toks[bit]] {
					fresh++
				}
				m &= m - 1
			}
			for _, extraIdx := range c.coverExtra {
				if int(extraIdx) < len(toks) && !covered[toks[extraIdx]] {
					fresh++
				}
			}
		}
		marg = c.coverRelWeight*float64(fresh)/float64(c.coverQTotal) + c.coverRest
	} else {
		marg = c.Benefit
	}
	if math.IsNaN(marg) || math.IsInf(marg, 0) {
		return 0
	}
	return marg
}

func coverageTieBreak(a, b Candidate, margA, margB float64) bool {
	if margA != margB {
		return margA > margB
	}
	return candidateStepIDLess(a, b)
}

func selectionOf(c Candidate, pinned bool, minEvidenceFloor bool) Selection {
	return Selection{
		ID: c.Cell.ID, Step: c.Cell.Step, Role: c.Cell.Role, Descriptor: c.Cell.Descriptor,
		Area: c.Area, Precision: c.Precision,
		EvidenceCluster: evidenceCluster(c.Cell), EvidenceKind: NormEvidenceKind(evidenceKind(c.Cell)),
		Cost: c.Cost, Benefit: c.Benefit, Density: c.density(), Pinned: pinned,
		MinEvidenceFloor: minEvidenceFloor,
	}
}

func elisionOf(c Candidate, reason string) Elision {
	return Elision{
		ID: c.Cell.ID, Step: c.Cell.Step, Role: c.Cell.Role, Area: c.Area, Precision: c.Precision,
		EvidenceCluster: evidenceCluster(c.Cell), EvidenceKind: NormEvidenceKind(evidenceKind(c.Cell)), Digest: c.Cell.Digest,
		Cost: c.Cost, Benefit: c.Benefit, Reason: reason,
	}
}

// Explain renders the plan as an operator-readable EXPLAIN — the "step through this
// before you trust it" surface, the analogue of EXPLAIN ANALYZE. It shows every resident
// span (step, role, cost, benefit, density, pin marker) and every elided span (with its
// recovery handle and the reason it stayed cold), plus the cost/benefit footer and the
// faithfulness verdict so a reader can see at a glance that nothing was destroyed.
func (p Plan) Explain() string {
	var b strings.Builder
	fmt.Fprintf(&b, "ctxplan %s: budget=%d tokens, %d candidate(s)", p.Objective, p.Budget, p.Candidates)
	if p.ID != "" {
		fmt.Fprintf(&b, ", plan_id=%s", p.ID)
	}
	if p.Horizon > 0 {
		fmt.Fprintf(&b, ", horizon=%d turn(s)", p.Horizon)
	}
	b.WriteByte('\n')
	if p.OverBudget {
		fmt.Fprintf(&b, "  WARNING: pins (%d tokens) exceed the budget; they stay resident, nothing else fits\n", p.PinnedTokens)
	}
	if p.MinEvidenceTokens > 0 {
		fmt.Fprintf(&b, "  MIN-EVIDENCE-FLOOR: clusters=%s tokens=%d over_budget=%v binding=%s\n",
			strings.Join(p.MinEvidenceClusters, ","), p.MinEvidenceTokens, p.MinEvidenceOverBudget, p.BindingConstraint)
	}
	fmt.Fprintf(&b, "  RESIDENT (%d span(s), %d tokens):\n", len(p.Selected), p.CostUsed)
	for _, s := range p.Selected {
		pin := " "
		if s.Pinned {
			pin = "*" // forced resident
		} else if s.MinEvidenceFloor {
			pin = "!" // paid by the minimum-evidence floor
		}
		fmt.Fprintf(&b, "   %s [step %d] %-16s cost=%-5d benefit=%.3f density=%.4f\n",
			pin, s.Step, truncate(s.Role, 16), s.Cost, s.Benefit, s.Density)
	}
	fmt.Fprintf(&b, "  ELIDED (%d span(s), recoverable on demand):\n", len(p.Elided))
	for _, e := range p.Elided {
		fmt.Fprintf(&b, "     [step %d] %-16s cost=%-5d reason=%-11s handle=%s\n",
			e.Step, truncate(e.Role, 16), e.Cost, e.Reason, short(e.Digest))
	}
	w := Audit(p)
	fmt.Fprintf(&b, "  total benefit=%.3f, residency=%d/%d tokens, faithful=%v (recoverable %d/%d elided)\n",
		p.Benefit, p.CostUsed, p.Budget, w.Faithful, w.Recoverable, w.Elided)
	return b.String()
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}

func short(d string) string {
	if len(d) > 12 {
		return d[:12]
	}
	if d == "" {
		return "(id-only)"
	}
	return d
}
