package ctxplan

import (
	"context"
	"errors"
	"math"
)

// Candidates scores a set of spans against a forecast into planner candidates — the pure,
// I/O-free step (no bytes are paged in; it reads only SAFE span metadata). It computes each
// span's resident token Cost (via cost, or TokenCost if nil) and its Benefit (via the
// forecast), normalizing recency against the largest step in the set. It ALSO precomputes
// the coverage geometry (the intent tokens each span matches, plus the non-relevance
// benefit split out) so the coverage objective can score MARGINAL relevance without
// re-scoring against the forecast — a hand-built Candidate skips this and the coverage
// objective degrades to the isolated Benefit.
func Candidates(spans []Span, f Forecast, cost CostModel) []Candidate {
	return buildCandidates(nil, spans, f, cost, true)
}

func buildCandidates(dst []Candidate, spans []Span, f Forecast, cost CostModel, withCover bool) []Candidate {
	if cost == nil {
		cost = TokenCost
	}
	maxStep := 0
	for i := range spans {
		if spans[i].Step > maxStep {
			maxStep = spans[i].Step
		}
	}
	w := f.Weights.orDefault()
	var q compiledQuery
	q.init(f.Intents)
	qLen := len(q.tokens)
	var qList *queryTokenList
	if withCover && qLen > 0 {
		copied := make([]string, qLen)
		copy(copied, q.tokens)
		qList = &queryTokenList{tokens: copied}
	}
	var out []Candidate
	if cap(dst) >= len(spans) {
		out = dst[:len(spans)]
	} else {
		out = make([]Candidate, len(spans))
	}
	for i := range spans {
		s := spans[i]
		cCost := cost(s)
		if !withCover && (s.Sealed || s.Tombstoned) {
			out[i] = Candidate{
				Cell: s,
				Cost: cCost,
			}
			continue
		}
		var rel float64
		var mask uint64
		var extra []uint32
		if qLen > 0 {
			var hit int
			hit, mask, extra = q.matchSpan(s.Role, s.Descriptor, withCover)
			rel = float64(hit) / float64(qLen)
		}
		u := spanUtility(s)
		d := durabilityPrior(s.Durability)
		rec := recency(s.Step, maxStep)
		rest := w.Utility*u + w.Durability*d + w.Recency*rec
		var b float64
		if !s.Sealed && !s.Tombstoned {
			prim := primacy(s.Step, maxStep)
			b = w.Relevance*rel + w.Utility*u + w.Durability*d + w.Recency*rec + w.Primacy*prim
			if math.IsNaN(b) || math.IsInf(b, 0) {
				b = 0
			}
		}
		out[i] = Candidate{
			Cell:           s,
			Cost:           cCost,
			Benefit:        b,
			coverQuery:     qList,
			coverMask:      mask,
			coverExtra:     extra,
			coverQTotal:    qLen,
			coverRelWeight: w.Relevance,
			coverRest:      rest,
		}
	}
	return out
}

// PlanCells is the pure planning entry point: score the spans against the forecast and
// optimize the resident view under the budget, greedily. It performs NO I/O — it is the
// deterministic core a caller can run, EXPLAIN, and audit before materializing anything.
// (It is named PlanCells, not Plan, because Plan is the result type.)
func PlanCells(spans []Span, f Forecast, budget Budget, cost CostModel) Plan {
	sc := acquirePlanScratch()
	cands := buildCandidates(sc.cands[:0], spans, f, cost, false)
	sc.cands = cands
	p := optimizeWithScratch(sc, cands, budget, pinSet(f.Pins), pinSet(f.Releases), ObjGreedy)
	releasePlanScratch(sc)
	p.Horizon = f.Horizon
	return StampPlanID(p, ForecastFingerprint(f))
}

// pinSet turns the forecast's pin id list into a lookup set.
func pinSet(pins []string) map[string]bool {
	if len(pins) == 0 {
		return nil
	}
	s := make(map[string]bool, len(pins))
	for _, id := range pins {
		s[id] = true
	}
	return s
}

// View is the materialized O(1) turn: the plan, the bytes actually rendered into the
// fresh history (through the trust gate), any spans the gate refused on page-in, and the
// witness reconciled against that rendered+refused outcome. Rendered is the resident view
// in step order — the history the next turn continues from. The Witness attests both that
// the plan was faithful (no candidate destroyed) AND that the page-in accounted for every
// selected span with bytes matching the Span.Bytes the planner charged.
type View struct {
	Plan     Plan       `json:"plan"`
	Rendered []Rendered `json:"rendered"`
	Refused  []Refusal  `json:"refused,omitempty"`
	Witness  Witness    `json:"witness"`
}

// Materialize is the full pass: scan the store, plan the O(1) view against the forecast
// under the budget, then RENDER the selected spans' bytes into the fresh history — routing
// every page-in through the store's trust gate (Store.Materialize), in step order. A
// selected span the gate refuses (it was concurrently sealed, or its bytes went missing)
// is reported in Refused, never rendered — the poison-never-enters-context invariant. The
// returned View's Witness proves the plan was faithful (every elided span recoverable).
//
// This is the replacement for "compact the transcript": instead of summarizing the
// history into the context, the planner re-derives an O(1) rendering of the lossless
// store each turn, and the elided remainder stays one demand-page away.
func Materialize(ctx context.Context, store Store, f Forecast, budget Budget, cost CostModel) (View, error) {
	spans, err := storeSpansReadOnly(ctx, store)
	if err != nil {
		return View{}, err
	}
	p := PlanCells(spans, f, budget, cost)
	return materializePlan(ctx, store, spans, p)
}

// MaterializeLayout is the layout-aware peer of Materialize: it uses the four-area Layout
// to choose the bounded candidate set and per-area precision, then renders the selected
// exact spans through the same trust gate and witness reconciliation as the default path.
func MaterializeLayout(ctx context.Context, store Store, f Forecast, budget Budget, cost CostModel, layout Layout) (View, error) {
	spans, err := storeSpansReadOnly(ctx, store)
	if err != nil {
		return View{}, err
	}
	p := BuildIndex(spans).PlanLayout(f, budget, cost, layout)
	return materializePlan(ctx, store, spans, p)
}

func storeSpansReadOnly(ctx context.Context, store Store) ([]Span, error) {
	if ms, ok := store.(*MemStore); ok && ms != nil {
		return ms.spans, nil
	}
	return store.Spans(ctx)
}

// pageInReason maps a Store.Materialize error to the canonical refusal reason both the
// fault path and the plan-materialize path record. The two trust-gate sentinels get their
// own reason; anything else is the generic "page_in_refused".
func pageInReason(err error) string {
	switch {
	case errors.Is(err, ErrSealed):
		return "sealed_by_trust_gate"
	case errors.Is(err, ErrTombstoned):
		return "tombstoned_by_context_control"
	default:
		return "page_in_refused"
	}
}

func materializePlan(ctx context.Context, store Store, spans []Span, p Plan) (View, error) {
	v := View{Plan: p}
	if len(p.Selected) > 0 {
		v.Rendered = make([]Rendered, 0, len(p.Selected))
	}
	for _, s := range p.Selected {
		body, err := store.Materialize(ctx, s.ID)
		if err != nil {
			v.Refused = append(v.Refused, Refusal{ID: s.ID, Step: s.Step, Role: s.Role, Reason: pageInReason(err)})
			continue
		}
		v.Rendered = append(v.Rendered, Rendered{
			ID: s.ID, Step: s.Step, Role: s.Role, Descriptor: s.Descriptor,
			Bytes: int64(len(body)), Tokens: tokenEstimate(len(body)),
		})
	}
	if len(v.Rendered) == 0 {
		v.Rendered = nil
	}
	var declared map[string]int64
	if len(v.Rendered) > 0 {
		if len(spans) > 64 && isSequentialSpanIDs(spans) {
			declared = make(map[string]int64, len(v.Rendered))
			for _, r := range v.Rendered {
				if idx, ok := parseSpanIndex(r.ID); ok && idx < len(spans) {
					declared[r.ID] = spans[idx].Bytes
				}
			}
		} else {
			declared = make(map[string]int64, len(spans))
			for _, s := range spans {
				declared[s.ID] = s.Bytes
			}
		}
	}
	v.Witness = Reconcile(p, Audit(p), v.Rendered, v.Refused, declared)
	return v, nil
}

func isSequentialSpanIDs(spans []Span) bool {
	for i := range spans {
		if spans[i].ID != spanID(i) {
			return false
		}
	}
	return true
}

// RenderedTokens is the total token cost actually paged into the fresh history — the
// realized resident size, which is <= the budget by construction.
func (v View) RenderedTokens() int {
	n := 0
	for _, r := range v.Rendered {
		n += r.Tokens
	}
	return n
}

// tokenEstimate is the 4-bytes/token proxy ((n+3)/4) — the same one the planner's
// TokenCost uses, so resident-budget units and rendered-token units agree.
func tokenEstimate(n int) int {
	if n <= 0 {
		return 0
	}
	return (n + 3) / 4
}
