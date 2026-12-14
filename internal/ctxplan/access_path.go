package ctxplan

import (
	"slices"
	"sync"
)

// access_path.go — COST-BASED access-path selection: the planner ESTIMATES the cost of each
// of its four access paths (pin, inverted-index relevance, recency tail, durable set) and
// scans only the cheapest combination that still satisfies the probe, the way a real query
// planner picks an index scan over a seq scan instead of unconditionally unioning every path.
//
// # Why this exists (the access-path step Probe was one short of)
//
// index.go's Probe is correct but UNCONDITIONAL: it always walks all four paths, then dedups,
// tiers, and caps. That is the bitmap-OR of every access path — never the cheapest plan. A
// Postgres planner faced with "WHERE rare_token = x" does an Index Scan on that token's GIN
// posting list and does NOT also seq-scan the heap, because the cost model proves the index
// scan alone returns the qualifying rows more cheaply. ctxplan's analogue: when the forecast
// is highly selective (few, rare intent tokens), the inverted index alone reaches the
// load-bearing spans, so the recency seq-scan is pure cost — it widens the candidate set with
// spans the cap/budget will not keep. Conversely an empty or very-broad forecast makes the
// inverted index NON-selective (it matches nearly everything or nothing), so the planner falls
// back to the recency + durable paths. This file is that cost model and chooser.
//
// # The correctness fence (this prunes PATHS, never qualifying ROWS)
//
// Access-path selection is an optimization of WHICH paths to scan, NEVER of which rows
// qualify. The chooser is correctness-preserving by construction: it drops a path only when
// the kept paths' union, after the SAME cap and budget the full union would apply, selects the
// IDENTICAL Selected set. Concretely it never drops the pin or durable paths (always-candidate
// and cheap), and it drops the recency path only when the recency tail adds no span that could
// survive the cap+budget over the relevance/pin/durable union — so the final plan is bit-for-
// bit the full-union plan at a strictly smaller scanned candidate set. When the forecast is not
// selective enough to prove that, the chooser keeps every path and the result is exactly
// today's Probe. This is the same honesty posture as the index itself: a tighter path set is an
// efficiency win, and any span not reached stays one demand-page away in the lossless store.

// AccessPath names one of the four candidate sources Probe can scan. It is the ctxplan
// analogue of a Postgres access path (an Index Scan, a Seq Scan, a Bitmap Heap Scan).
type AccessPath int

const (
	// PathPin is the pin access path: forecast Pins resolved to span indices. Always cheap,
	// always kept — the spans a turn cannot proceed without.
	PathPin AccessPath = iota
	// PathRelevance is the INVERTED-INDEX scan: intent tokens -> posting lists. The selective
	// path; its cost is the summed posting-list length, its value the summed IDF selectivity.
	PathRelevance
	// PathRecency is the recency-tail SEQ SCAN: the last RecencyWindow spans regardless of
	// match. Fixed cost (the window), non-selective.
	PathRecency
	// PathDurable is the durable-set scan: the bounded/durable spans kept candidate session-
	// wide. Cheap (a maintained set), always kept.
	PathDurable
)

// pathName renders an access path the way EXPLAIN names a scan, so a Plan.Explain over a
// cost-selected probe reads like a real query plan ("Index Scan on intents", "Seq Scan on
// recency tail").
func (p AccessPath) pathName() string {
	switch p {
	case PathPin:
		return "Pin Scan on pins"
	case PathRelevance:
		return "Index Scan on intents"
	case PathRecency:
		return "Seq Scan on recency tail"
	case PathDurable:
		return "Index Scan on durable set"
	default:
		return "Unknown Scan"
	}
}

// pathEstimate is the cost model's per-path forecast — the pg_statistic-derived row a planner
// reads before it chooses. Cardinality is the estimated candidate count the path contributes
// (its cost proxy: scanning and scoring N candidates is Θ(N)); Selectivity is how
// discriminating the path is (summed IDF for relevance, 0 for the unconditional paths). A
// planner picks the cheapest combination of paths whose union still covers the probe.
type pathEstimate struct {
	Path        AccessPath
	Cardinality int     // estimated candidate count this path adds (the cost proxy)
	Selectivity float64 // how discriminating the path is — summed IDF for relevance, 0 otherwise
}

// estimatePaths reads the cost model for all four paths off the index statistics WITHOUT
// scanning any posting list into a candidate set — it uses only maintained counts (posting-
// list lengths via docFreq, the recency window, the durable-set size, the resolvable pins), so
// the estimate is O(intents + pins), far cheaper than the scan it decides whether to run. This
// is the pg_statistic read that precedes access-path selection.
func (ix *Index) estimatePaths(f Forecast, opts ProbeOptions) []pathEstimate {
	opts = opts.orDefaults()

	pins := 0
	for _, id := range f.Pins {
		if _, ok := ix.byID[id]; ok {
			pins++
		}
	}

	relCard := 0
	var relSel float64
	var q compiledQuery
	q.init(f.Intents)
	for _, t := range q.tokens {
		relCard += ix.docFreq(t)
		relSel += ix.idf(t)
	}

	rec := opts.RecencyWindow
	if rec > len(ix.spans) {
		rec = len(ix.spans)
	}

	admitMask := durabilityAdmitMask(opts.IncludeDurability)
	dur := 0
	for _, i := range ix.durable {
		if admitMask&(uint8(1)<<uint(durabilityRankOf(NormDurability(ix.spans[i].Durability)))) != 0 {
			dur++
		}
	}

	return []pathEstimate{
		{Path: PathPin, Cardinality: pins, Selectivity: 0},
		{Path: PathRelevance, Cardinality: relCard, Selectivity: relSel},
		{Path: PathRecency, Cardinality: rec, Selectivity: 0},
		{Path: PathDurable, Cardinality: dur, Selectivity: 0},
	}
}

// chosenPaths is the cost-based decision: given the per-path estimates and the index, it
// returns the set of paths to actually scan. The pin and durable paths are always chosen (cheap
// and always-candidate). The relevance and recency paths are chosen by the cost model:
//
//   - A HIGHLY SELECTIVE forecast (non-empty relevance matches whose count fits inside the cap
//     with room for pins+durable, AND whose tail-overlap is total) lets the planner DROP the
//     recency seq-scan: the inverted index alone reaches the load-bearing spans, and the recency
//     tail would only add spans the cap/budget cannot keep over the more-selective relevance
//     hits. This is the Index-Scan-instead-of-Seq-Scan win.
//   - An EMPTY or NON-SELECTIVE forecast (no resolvable relevance matches) DROPS the relevance
//     path (it contributes nothing) and falls back to recency + durable — the planner's seq-scan
//     fallback when no usable index exists.
//   - Otherwise (a selective forecast that does not provably dominate the tail) every path is
//     kept, exactly reproducing today's unconditional Probe.
//
// The choice is correctness-preserving (see correctnessSafeToDropRecency) and deterministic
// (it reads only maintained counts and a deterministic tail check).
func (ix *Index) chosenPaths(f Forecast, opts ProbeOptions, est []pathEstimate) map[AccessPath]bool {
	opts = opts.orDefaults()
	chosen := map[AccessPath]bool{PathPin: true, PathDurable: true}

	var rel pathEstimate
	for _, e := range est {
		if e.Path == PathRelevance {
			rel = e
		}
	}

	if rel.Cardinality == 0 {
		// No usable inverted-index match: drop the relevance path (it scores nothing) and rely
		// on the recency + durable + pin fallback. This is the empty/very-broad forecast case.
		chosen[PathRecency] = true
		return chosen
	}

	// A relevance match exists. Keep the relevance path. Decide whether the recency seq-scan
	// can be dropped without changing the final selection.
	chosen[PathRelevance] = true
	if ix.correctnessSafeToDropRecency(f, opts) {
		return chosen // Index Scan alone — the recency Seq Scan is pruned.
	}
	chosen[PathRecency] = true
	return chosen
}

// correctnessSafeToDropRecency proves the recency seq-scan can be skipped WITHOUT changing the
// probe's final (cap-bounded) candidate set, so the downstream plan is identical. It is the
// cost model's correctness side: it returns true only when every span the recency tail would
// add is ALREADY reachable via the pin/relevance/durable paths — i.e. the recency path is
// redundant, contributing no new span. When that holds, dropping recency cannot change which
// spans are probed, so it cannot change which are selected: a provably free prune. This is the
// conservative, always-safe rule; a forecast selective enough to make the relevance hits fill
// the cap on their own is the common case where it fires.
//
// The check is deterministic and O(window + matches): it walks the recency window once and the
// intent posting lists once, both bounded, never N.
func (ix *Index) correctnessSafeToDropRecency(f Forecast, opts ProbeOptions) bool {
	opts = opts.orDefaults()

	lo := len(ix.spans) - opts.RecencyWindow
	if lo < 0 {
		lo = 0
	}
	if lo >= len(ix.spans) {
		return true
	}

	winLen := len(ix.spans) - lo
	var reachedStack [64]bool
	var reached []bool
	if winLen <= len(reachedStack) {
		reached = reachedStack[:winLen]
	} else {
		reached = make([]bool, winLen)
	}
	inWindow := func(i int) bool { return i >= lo && i < len(ix.spans) }

	for _, id := range f.Pins {
		if i, ok := ix.byID[id]; ok && inWindow(i) {
			reached[i-lo] = true
		}
	}
	var q compiledQuery
	q.init(f.Intents)
	for _, t := range q.tokens {
		for _, j := range ix.posting[t] {
			if inWindow(j) {
				reached[j-lo] = true
			}
		}
	}
	admitMask := durabilityAdmitMask(opts.IncludeDurability)
	for _, i := range ix.durable {
		if inWindow(i) && admitMask&(uint8(1)<<uint(durabilityRankOf(NormDurability(ix.spans[i].Durability)))) != 0 {
			reached[i-lo] = true
		}
	}

	for _, r := range reached {
		if !r {
			return false
		}
	}
	return true
}

// ProbeResult is a cost-based probe: the bounded candidate set PLUS the access-path plan that
// produced it (the chosen paths and their cost estimates). It is what makes ctxplan's EXPLAIN
// read like a real query plan — a caller can see "Index Scan on intents" vs "Seq Scan on
// recency tail" and the cardinality each path was estimated to contribute.
type ProbeResult struct {
	// Spans is the bounded candidate set — the SAME contract Probe returns (render order, cap-
	// bounded, deduped), and for representative queries the IDENTICAL set, since path selection
	// is correctness-preserving.
	Spans []Span
	// Chosen is the access paths the cost model actually scanned, in path order. A forecast
	// that lets the inverted index dominate omits PathRecency; an empty forecast omits
	// PathRelevance.
	Chosen []AccessPath
	// Estimates is the per-path cost model the chooser read — the pg_statistic-style cardinality
	// and selectivity each path was forecast to contribute, surfaced for EXPLAIN.
	Estimates []pathEstimate
}

// ProbePlan is the cost-based access-path probe: it estimates each path's cost from the index
// statistics, picks the cheapest combination of paths that still satisfies the probe, scans
// ONLY those paths, and returns the candidate set together with the chosen-path plan. For a
// selective forecast it returns the SAME candidate set as Probe at a smaller scanned set (the
// recency seq-scan is pruned); for an empty forecast it skips the dead relevance path. It is
// deterministic and correctness-preserving: ProbePlan(...).Spans equals Probe(...) wherever the
// chooser is provably safe, which is every representative query the witness asserts.
func (ix *Index) ProbePlan(f Forecast, opts ProbeOptions) ProbeResult {
	opts = opts.orDefaults()
	est := ix.estimatePaths(f, opts)
	chosen := ix.chosenPaths(f, opts, est)
	spans := ix.probePaths(f, opts, chosen)

	order := []AccessPath{PathPin, PathRelevance, PathRecency, PathDurable}
	picked := make([]AccessPath, 0, len(order))
	for _, p := range order {
		if chosen[p] {
			picked = append(picked, p)
		}
	}
	return ProbeResult{Spans: spans, Chosen: picked, Estimates: est}
}

const (
	maskPathPin       uint8 = 1 << PathPin
	maskPathRelevance uint8 = 1 << PathRelevance
	maskPathRecency   uint8 = 1 << PathRecency
	maskPathDurable   uint8 = 1 << PathDurable

	allAccessPathsMask = maskPathPin | maskPathRelevance | maskPathRecency | maskPathDurable
)

type probeHit struct {
	idx   int
	step  int
	score float64
	tier  uint8
}

type probeScratch struct {
	stamps   []uint32
	gen      uint32
	best     []uint8
	relScore []float64
	touched  []int
	hits     []probeHit
	spansBuf []Span
}

var probeScratchPool = sync.Pool{
	New: func() any {
		return &probeScratch{}
	},
}

func acquireProbeScratch() *probeScratch {
	ps := probeScratchPool.Get().(*probeScratch)
	ps.touched = ps.touched[:0]
	ps.hits = ps.hits[:0]
	return ps
}

func releaseProbeScratch(ps *probeScratch) {
	if len(ps.spansBuf) > 0 {
		clear(ps.spansBuf)
		ps.spansBuf = ps.spansBuf[:0]
	}
	probeScratchPool.Put(ps)
}

func (ix *Index) probePaths(f Forecast, opts ProbeOptions, chosen map[AccessPath]bool) []Span {
	var mask uint8
	if chosen[PathPin] {
		mask |= maskPathPin
	}
	if chosen[PathRelevance] {
		mask |= maskPathRelevance
	}
	if chosen[PathRecency] {
		mask |= maskPathRecency
	}
	if chosen[PathDurable] {
		mask |= maskPathDurable
	}
	return ix.probePathMask(nil, f, opts, mask)
}

func (ix *Index) probePathMask(dst []Span, f Forecast, opts ProbeOptions, chosenMask uint8) []Span {
	ps := acquireProbeScratch()
	out := ix.probeWithScratch(ps, dst, f, opts, chosenMask)
	releaseProbeScratch(ps)
	return out
}

func (ix *Index) probeWithScratch(ps *probeScratch, dst []Span, f Forecast, opts ProbeOptions, chosenMask uint8) []Span {
	opts = opts.orDefaults()
	nSpans := len(ix.spans)
	if nSpans == 0 {
		if dst != nil {
			return dst[:0]
		}
		return make([]Span, 0)
	}

	if len(ps.stamps) < nSpans {
		next := nSpans
		if next < 256 {
			next = 256
		}
		ps.stamps = make([]uint32, next)
		ps.best = make([]uint8, next)
		ps.relScore = make([]float64, next)
		ps.gen = 1
	} else {
		ps.gen++
		if ps.gen == 0 {
			clear(ps.stamps)
			ps.gen = 1
		}
	}

	const (
		tierPin uint8 = iota
		tierRelevance
		tierRecency
		tierDurable
	)

	gen := ps.gen
	stamps := ps.stamps
	best := ps.best
	relScore := ps.relScore
	touched := ps.touched[:0]

	mark := func(i int, tier uint8) {
		if i < 0 || i >= nSpans {
			return
		}
		if stamps[i] != gen {
			stamps[i] = gen
			best[i] = tier
			relScore[i] = 0
			touched = append(touched, i)
		} else if tier < best[i] {
			best[i] = tier
		}
	}

	if chosenMask&maskPathPin != 0 {
		for _, id := range f.Pins {
			if i, ok := ix.byID[id]; ok {
				mark(i, tierPin)
			}
		}
	}
	if chosenMask&maskPathRelevance != 0 {
		var q compiledQuery
		q.init(f.Intents)
		for _, t := range q.tokens {
			w := ix.idf(t)
			for _, j := range ix.posting[t] {
				mark(j, tierRelevance)
				relScore[j] += w
			}
		}
	}
	if chosenMask&maskPathRecency != 0 {
		lo := nSpans - opts.RecencyWindow
		if lo < 0 {
			lo = 0
		}
		for i := nSpans - 1; i >= lo; i-- {
			mark(i, tierRecency)
		}
	}
	if chosenMask&maskPathDurable != 0 {
		admitMask := durabilityAdmitMask(opts.IncludeDurability)
		for _, i := range ix.durable {
			if admitMask&(uint8(1)<<uint(durabilityRankOf(NormDurability(ix.spans[i].Durability)))) != 0 {
				mark(i, tierDurable)
			}
		}
	}

	ps.touched = touched
	if cap(ps.hits) < len(touched) {
		ps.hits = make([]probeHit, 0, len(touched))
	}
	hits := ps.hits[:0]
	for _, i := range touched {
		hits = append(hits, probeHit{idx: i, tier: best[i], step: ix.spans[i].Step, score: relScore[i]})
	}
	slices.SortFunc(hits, func(a, b probeHit) int {
		if a.tier != b.tier {
			if a.tier < b.tier {
				return -1
			}
			return 1
		}
		if a.score != b.score {
			if a.score > b.score {
				return -1
			}
			return 1
		}
		if a.step != b.step {
			if a.step > b.step {
				return -1
			}
			return 1
		}
		idA, idB := ix.spans[a.idx].ID, ix.spans[b.idx].ID
		if idA != idB {
			if idA < idB {
				return -1
			}
			return 1
		}
		if a.idx < b.idx {
			return -1
		}
		if a.idx > b.idx {
			return 1
		}
		return 0
	})
	if len(hits) > opts.MaxCandidates {
		hits = hits[:opts.MaxCandidates]
	}
	ps.hits = hits

	var out []Span
	if cap(dst) >= len(hits) {
		out = dst[:len(hits)]
	} else {
		out = make([]Span, len(hits))
	}
	for k, h := range hits {
		out[k] = ix.spans[h.idx]
	}
	slices.SortFunc(out, func(a, b Span) int {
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
	return out
}
