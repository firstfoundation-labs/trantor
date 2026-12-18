package model

type NgramDrafter struct {
	Enabled  bool
	MinMatch int
	MaxMatch int
	MinN     int
	MaxN     int
	MaxDraft int

	AdaptiveExpansion bool
	MaxAdaptiveDraft  int

	ConsecutiveHits            int
	ConsecutiveSaturatedRounds int
	CurrentDraft               int

	SuffixIndex         *SuffixHashIndex
	PeriodicSpanEnabled bool
	MaxPeriodicRows     int
	BackwardWindow      int
	EOSIDs              []int
	CUDAGraphRows       int
}

const (
	defaultNgramMinMatch         = 3
	defaultNgramMaxMatch         = 8
	defaultNgramMaxDraft         = 4
	defaultNgramMaxBranches      = 4
	defaultNgramMaxAdaptiveDraft = 16

	SuffixHashBuckets          = 1 << 16
	SuffixHashMask             = SuffixHashBuckets - 1
	SuffixHashNgramLen         = 4
	SuffixHashMaxBucketEntries = 512
	SuffixHashBackwardWindow   = 192
	PeriodicSpanDefaultMaxRows = 512
	PeriodicSpanMaxRows        = 1024
	PeriodicSpanMinRepeats     = 4
)

// CandidateDraftTree holds speculative continuation candidates extracted from prompt history.
type CandidateDraftTree struct {
	Tokens      []int
	Branches    [][]int
	MatchCount  int
	MatchLength int
}

func (d NgramDrafter) DraftTree(history []int, maxBranches int) *CandidateDraftTree {
	if !d.Enabled || len(history) < 2 {
		return nil
	}
	minMatch, maxMatch, maxDraft := d.limits(len(history))
	if maxMatch < minMatch || maxDraft == 0 {
		return nil
	}
	if maxBranches <= 0 {
		maxBranches = defaultNgramMaxBranches
	}
	if hasAVX512() {
		return draftTreeAVX512(history, minMatch, maxMatch, maxDraft, maxBranches)
	}
	return draftTreeScalar(history, minMatch, maxMatch, maxDraft, maxBranches)
}

// DraftTreeScalar extracts a candidate draft tree using scalar execution for reference comparison.
func (d NgramDrafter) DraftTreeScalar(history []int, maxBranches int) *CandidateDraftTree {
	if !d.Enabled || len(history) < 2 {
		return nil
	}
	minMatch, maxMatch, maxDraft := d.limits(len(history))
	if maxMatch < minMatch || maxDraft == 0 {
		return nil
	}
	if maxBranches <= 0 {
		maxBranches = defaultNgramMaxBranches
	}
	return draftTreeScalar(history, minMatch, maxMatch, maxDraft, maxBranches)
}

// DraftTree extracts a candidate draft tree from history using default drafter settings.
func DraftTree(history []int, maxBranches int) *CandidateDraftTree {
	return NgramDrafter{Enabled: true}.DraftTree(history, maxBranches)
}

// DraftTreeScalar extracts a candidate draft tree from history using scalar reference logic.
func DraftTreeScalar(history []int, maxBranches int) *CandidateDraftTree {
	return NgramDrafter{Enabled: true}.DraftTreeScalar(history, maxBranches)
}

// baseDraft returns the configured base draft token length.
func (d NgramDrafter) baseDraft() int {
	if d.MaxDraft < 0 {
		return 0
	}
	if d.MaxDraft == 0 {
		return defaultNgramMaxDraft
	}
	return d.MaxDraft
}

// maxAdaptiveDraft returns the maximum ceiling for adaptive draft expansion.
func (d NgramDrafter) maxAdaptiveDraft() int {
	if d.MaxAdaptiveDraft < 0 {
		return 0
	}
	if d.MaxAdaptiveDraft == 0 {
		return defaultNgramMaxAdaptiveDraft
	}
	return d.MaxAdaptiveDraft
}

func (d NgramDrafter) effectiveDraftLen() int {
	base := d.baseDraft()
	if !d.AdaptiveExpansion {
		return base
	}
	maxAdaptive := d.maxAdaptiveDraft()
	curr := d.CurrentDraft
	if curr < base {
		curr = base
	}
	if curr > maxAdaptive {
		curr = maxAdaptive
	}
	return curr
}

func (d NgramDrafter) EffectiveDraftLen() int {
	return d.effectiveDraftLen()
}

func (d *NgramDrafter) RecordVerificationResult(accepted int, draftLen int) {
	if d == nil {
		return
	}
	baseDraft := d.baseDraft()
	maxAdaptive := d.maxAdaptiveDraft()

	if accepted >= draftLen && draftLen > 0 {
		d.ConsecutiveHits++
		d.ConsecutiveSaturatedRounds = d.ConsecutiveHits
		if d.AdaptiveExpansion {
			curr := d.CurrentDraft
			if curr < baseDraft {
				curr = baseDraft
			}
			step := baseDraft
			if step <= 0 {
				step = defaultNgramMaxDraft
			}
			curr += step
			if curr > maxAdaptive {
				curr = maxAdaptive
			}
			d.CurrentDraft = curr
		}
	} else {
		d.ConsecutiveHits = 0
		d.ConsecutiveSaturatedRounds = 0
		if d.AdaptiveExpansion {
			d.CurrentDraft = baseDraft
		}
	}
}

// ResetAdaptive resets the adaptive expansion governor state back to baseline.
func (d *NgramDrafter) ResetAdaptive() {
	if d == nil {
		return
	}
	d.ConsecutiveHits = 0
	d.ConsecutiveSaturatedRounds = 0
	d.CurrentDraft = d.baseDraft()
}

func (d NgramDrafter) Draft(committed []int) []int {
	if !d.Enabled || len(committed) < 2 {
		return nil
	}
	minMatch, maxMatch, maxDraft := d.limits(len(committed))
	if maxMatch < minMatch || maxDraft == 0 {
		return nil
	}

	start, n := longestRecentTokenSuffix(committed, maxMatch)
	if n < minMatch {
		return nil
	}
	continuation := committed[start+n:]
	if len(continuation) > maxDraft {
		continuation = continuation[:maxDraft]
	}
	return append([]int(nil), continuation...)
}

func (d NgramDrafter) HybridDraft(committed []int, modelDraft func() []int) []int {
	window := d.effectiveDraftLen()
	if window <= 0 {
		return nil
	}
	prefix := d.Draft(committed)
	if len(prefix) >= window {
		return prefix[:window]
	}
	if modelDraft == nil {
		return prefix
	}
	rest := modelDraft()
	if cap := window - len(prefix); len(rest) > cap {
		rest = rest[:cap]
	}
	if len(rest) == 0 {
		return prefix
	}
	out := make([]int, 0, window)
	out = append(out, prefix...)
	return append(out, rest...)
}

func longestRecentTokenSuffix(tokens []int, maxMatch int) (start, length int) {
	var local [defaultNgramMaxMatch]int
	lps := local[:]
	if maxMatch > len(local) {
		lps = make([]int, maxMatch)
	}
	last := len(tokens) - 1
	position := 0
	for i, matched := 1, 0; i < len(tokens); {
		if tokens[last-matched] == tokens[last-i] {
			matched++
			if matched > length {
				length = matched
				position = i
			}
			if i < maxMatch {
				lps[i] = matched
			}
			if matched == maxMatch {
				// No longer match is permitted; this first one is most recent.
				break
			}
			i++
		} else if matched > 0 {
			matched = lps[matched-1]
		} else {
			i++
		}
	}
	return last - position, length
}

func (d NgramDrafter) limits(historyLen int) (minMatch, maxMatch, maxDraft int) {
	minMatch = d.MinN
	if minMatch <= 0 {
		minMatch = d.MinMatch
	}
	if minMatch <= 0 {
		minMatch = defaultNgramMinMatch
	}
	maxMatch = d.MaxN
	if maxMatch <= 0 {
		maxMatch = d.MaxMatch
	}
	if maxMatch <= 0 {
		maxMatch = defaultNgramMaxMatch
	}
	if maxMatch >= historyLen {
		maxMatch = historyLen - 1
	}
	maxDraft = d.effectiveDraftLen()
	return minMatch, maxMatch, maxDraft
}

// draftTreeScalar is the scalar reference implementation of candidate draft tree extraction.
func draftTreeScalar(history []int, minMatch, maxMatch, maxDraft, maxBranches int) *CandidateDraftTree {
	histLen := len(history)
	for n := maxMatch; n >= minMatch; n-- {
		searchBound := histLen - n
		if searchBound <= 0 {
			continue
		}
		pattern := history[histLen-n:]
		target := pattern[0]

		var branches [][]int
		matchCount := 0

		start := 0
		for start < searchBound {
			matchIdx := -1
			for i := start; i < searchBound; i++ {
				if history[i] == target {
					matchIdx = i
					break
				}
			}
			if matchIdx < 0 {
				break
			}

			matched := true
			for i := 1; i < n; i++ {
				if history[matchIdx+i] != pattern[i] {
					matched = false
					break
				}
			}
			if !matched {
				start = matchIdx + 1
				continue
			}

			matchCount++
			if len(branches) < maxBranches {
				contStart := matchIdx + n
				contEnd := contStart + maxDraft
				if contEnd > histLen {
					contEnd = histLen
				}
				if contEnd > contStart {
					branch := make([]int, contEnd-contStart)
					copy(branch, history[contStart:contEnd])
					branches = append(branches, branch)
				}
			}
			start = matchIdx + 1
		}

		if matchCount > 0 {
			var firstTokens []int
			if len(branches) > 0 {
				firstTokens = branches[0]
			}
			return &CandidateDraftTree{
				Tokens:      firstTokens,
				Branches:    branches,
				MatchCount:  matchCount,
				MatchLength: n,
			}
		}
	}

	return &CandidateDraftTree{
		Tokens:      nil,
		Branches:    nil,
		MatchCount:  0,
		MatchLength: 0,
	}
}

// findContinuationBranchesScalar extracts up to maxBranches continuation branches from haystack for pattern.
func findContinuationBranchesScalar(haystack, pattern []int, maxDraft, maxBranches int) [][]int {
	m := len(pattern)
	hLen := len(haystack)
	if m == 0 || hLen <= m || maxDraft <= 0 || maxBranches <= 0 {
		return nil
	}
	searchBound := hLen - m
	target := pattern[0]
	var branches [][]int
	start := 0
	for start < searchBound {
		matchIdx := -1
		for i := start; i < searchBound; i++ {
			if haystack[i] == target {
				matchIdx = i
				break
			}
		}
		if matchIdx < 0 {
			break
		}
		matched := true
		for i := 1; i < m; i++ {
			if haystack[matchIdx+i] != pattern[i] {
				matched = false
				break
			}
		}
		if matched {
			contStart := matchIdx + m
			contEnd := contStart + maxDraft
			if contEnd > hLen {
				contEnd = hLen
			}
			if contEnd > contStart {
				branch := make([]int, contEnd-contStart)
				copy(branch, haystack[contStart:contEnd])
				branches = append(branches, branch)
				if len(branches) >= maxBranches {
					break
				}
			}
		}
		start = matchIdx + 1
	}
	return branches
}

func firstTokenSubsequence(tokens, pattern []int) int {
	if hasAVX512() {
		return scanTokenSubsequenceAVX512(tokens, pattern)
	}
	return firstTokenSubsequenceScalar(tokens, pattern)
}

func firstTokenSubsequenceScalar(tokens, pattern []int) int {
	if len(pattern) == 0 {
		return 0
	}
	if len(pattern) > len(tokens) {
		return -1
	}
	lps := make([]int, len(pattern))
	for i, prefix := 1, 0; i < len(pattern); {
		if pattern[i] == pattern[prefix] {
			prefix++
			lps[i] = prefix
			i++
			continue
		}
		if prefix > 0 {
			prefix = lps[prefix-1]
			continue
		}
		i++
	}
	for i, matched := 0, 0; i < len(tokens); {
		if tokens[i] == pattern[matched] {
			i++
			matched++
			if matched == len(pattern) {
				return i - matched
			}
			continue
		}
		if matched > 0 {
			matched = lps[matched-1]
			continue
		}
		i++
	}
	return -1
}

func firstTokenSubsequenceI32(tokens, pattern []int32) int {
	if hasAVX512() {
		return scanTokenSubsequenceI32AVX512(tokens, pattern)
	}
	return firstTokenSubsequenceI32Scalar(tokens, pattern)
}

func firstTokenSubsequenceI32Scalar(tokens, pattern []int32) int {
	if len(pattern) == 0 {
		return 0
	}
	if len(pattern) > len(tokens) {
		return -1
	}
	lps := make([]int, len(pattern))
	for i, prefix := 1, 0; i < len(pattern); {
		if pattern[i] == pattern[prefix] {
			prefix++
			lps[i] = prefix
			i++
			continue
		}
		if prefix > 0 {
			prefix = lps[prefix-1]
			continue
		}
		i++
	}
	for i, matched := 0, 0; i < len(tokens); {
		if tokens[i] == pattern[matched] {
			i++
			matched++
			if matched == len(pattern) {
				return i - matched
			}
			continue
		}
		if matched > 0 {
			matched = lps[matched-1]
			continue
		}
		i++
	}
	return -1
}

type suffixHashBucket struct {
	entries []int32
	next    int
	total   int
}

func (b *suffixHashBucket) push(pos int32) {
	b.total++
	if len(b.entries) < SuffixHashMaxBucketEntries {
		b.entries = append(b.entries, pos)
		return
	}
	b.entries[b.next] = pos
	b.next++
	if b.next == SuffixHashMaxBucketEntries {
		b.next = 0
	}
}

type SuffixHashIndex struct {
	buckets    [SuffixHashBuckets]suffixHashBucket
	touched    []uint16
	indexedLen int
	firstToken int
	lastToken  int
}

func NewSuffixHashIndex() *SuffixHashIndex {
	return &SuffixHashIndex{}
}

func Hash4Tokens(t0, t1, t2, t3 int) uint16 {
	const (
		p0 uint64 = 0x9e3779b97f4a7c15
		p1 uint64 = 0xbf58476d1ce4e5b9
		p2 uint64 = 0x94d049bb133111eb
		p3 uint64 = 0x2545f4914f6cdd1d
	)
	h := uint64(t0)*p0 ^ uint64(t1)*p1 ^ uint64(t2)*p2 ^ uint64(t3)*p3
	h ^= h >> 33
	h *= 0xff51afd7ed558ccd
	h ^= h >> 33
	return uint16(h & SuffixHashMask)
}

func (idx *SuffixHashIndex) Reset() {
	if idx == nil {
		return
	}
	for _, h := range idx.touched {
		b := &idx.buckets[h]
		b.entries = b.entries[:0]
		b.next = 0
		b.total = 0
	}
	idx.touched = idx.touched[:0]
	idx.indexedLen = 0
	idx.firstToken = 0
	idx.lastToken = 0
}

func (idx *SuffixHashIndex) Rebuild(history []int) {
	if idx == nil {
		return
	}
	idx.Reset()
	idx.Index(history)
}

func (idx *SuffixHashIndex) Index(history []int) {
	if idx == nil {
		return
	}
	n := len(history)
	if n == 0 {
		if idx.indexedLen > 0 {
			idx.Reset()
		}
		return
	}
	if n < idx.indexedLen ||
		(idx.indexedLen > 0 && (history[0] != idx.firstToken || history[idx.indexedLen-1] != idx.lastToken)) {
		idx.Reset()
	}
	if n < SuffixHashNgramLen {
		idx.indexedLen = n
		idx.firstToken = history[0]
		idx.lastToken = history[n-1]
		return
	}
	startPos := idx.indexedLen
	if startPos < SuffixHashNgramLen-1 {
		startPos = SuffixHashNgramLen - 1
	}
	for pos := startPos; pos < n; pos++ {
		h := Hash4Tokens(history[pos-3], history[pos-2], history[pos-1], history[pos])
		b := &idx.buckets[h]
		if len(b.entries) == 0 && b.total == 0 {
			idx.touched = append(idx.touched, h)
		}
		b.push(int32(pos))
	}
	idx.indexedLen = n
	idx.firstToken = history[0]
	idx.lastToken = history[n-1]
}

func (idx *SuffixHashIndex) IndexedLen() int {
	if idx == nil {
		return 0
	}
	return idx.indexedLen
}

func (idx *SuffixHashIndex) BucketLen(h uint16) int {
	if idx == nil {
		return 0
	}
	return len(idx.buckets[h].entries)
}

func (idx *SuffixHashIndex) BucketTotalInsertions(h uint16) int {
	if idx == nil {
		return 0
	}
	return idx.buckets[h].total
}

func (idx *SuffixHashIndex) BucketEntries(h uint16) []int {
	if idx == nil {
		return nil
	}
	b := &idx.buckets[h]
	n := len(b.entries)
	if n == 0 {
		return nil
	}
	out := make([]int, n)
	cur := n - 1
	if n == SuffixHashMaxBucketEntries {
		cur = b.next - 1
		if cur < 0 {
			cur = SuffixHashMaxBucketEntries - 1
		}
	}
	for i := 0; i < n; i++ {
		out[i] = int(b.entries[cur])
		cur--
		if cur < 0 {
			cur = n - 1
		}
	}
	return out
}

type SuffixMatchOptions struct {
	MaxDraft           int
	BackwardWindow     int
	Lookahead          []int
	EnablePeriodicSpan bool
	MaxPeriodicRows    int
	MaxPeriod          int
}

type SuffixMatch struct {
	Pos              int
	BackwardMatchLen int
	LookaheadPrefix  int
	LookaheadMatches int
	Continuation     []int
	Periodic         bool
	Period           int
}

func (idx *SuffixHashIndex) Match(history []int, opts SuffixMatchOptions) (SuffixMatch, bool) {
	if idx == nil || len(history) < SuffixHashNgramLen {
		return SuffixMatch{}, false
	}
	idx.Index(history)

	maxDraft := opts.MaxDraft
	if maxDraft <= 0 {
		maxDraft = defaultNgramMaxDraft
	}
	backwardWindow := opts.BackwardWindow
	if backwardWindow <= 0 {
		backwardWindow = SuffixHashBackwardWindow
	}
	maxPeriod := opts.MaxPeriod
	if maxPeriod <= 0 {
		maxPeriod = backwardWindow
	}

	histLen := len(history)
	last := histLen - 1
	t0, t1, t2, t3 := history[last-3], history[last-2], history[last-1], history[last]
	h := Hash4Tokens(t0, t1, t2, t3)
	b := &idx.buckets[h]

	var best SuffixMatch
	found := false

	n := len(b.entries)
	if n > 0 {
		cur := n - 1
		if n == SuffixHashMaxBucketEntries {
			cur = b.next - 1
			if cur < 0 {
				cur = SuffixHashMaxBucketEntries - 1
			}
		}
		lookahead := opts.Lookahead
		for step := 0; step < n; step++ {
			pos := int(b.entries[cur])
			cur--
			if cur < 0 {
				cur = n - 1
			}
			if pos < SuffixHashNgramLen-1 || pos >= last {
				continue
			}
			if history[pos] != t3 || history[pos-1] != t2 || history[pos-2] != t1 || history[pos-3] != t0 {
				continue
			}

			maxBack := backwardWindow
			if pos+1 < maxBack {
				maxBack = pos + 1
			}
			if histLen < maxBack {
				maxBack = histLen
			}
			backMatch := SuffixHashNgramLen
			for backMatch < maxBack && history[pos-backMatch] == history[last-backMatch] {
				backMatch++
			}

			laPrefix, laMatches := scoreLookaheadSlice(history[pos+1:], lookahead)

			if !found || betterSuffixMatch(laPrefix, laMatches, backMatch, pos, best) {
				best = SuffixMatch{
					Pos:              pos,
					BackwardMatchLen: backMatch,
					LookaheadPrefix:  laPrefix,
					LookaheadMatches: laMatches,
				}
				found = true
			}
		}
	}

	if opts.EnablePeriodicSpan {
		if period, ok := DetectPeriodicSpan(history, maxPeriod); ok {
			maxRows := clampPeriodicRows(opts.MaxPeriodicRows)
			cycle := history[histLen-period:]
			pPrefix, pMatches := scoreLookaheadPeriodic(cycle, opts.Lookahead)
			usePeriodic := !found || len(opts.Lookahead) == 0 ||
				pPrefix > best.LookaheadPrefix ||
				(pPrefix == best.LookaheadPrefix && pMatches >= best.LookaheadMatches)
			if usePeriodic {
				projected := make([]int, maxRows)
				for i := 0; i < maxRows; i++ {
					projected[i] = cycle[i%period]
				}
				span := periodicBackwardSpan(history, period, backwardWindow)
				return SuffixMatch{
					Pos:              last - period,
					BackwardMatchLen: span,
					LookaheadPrefix:  pPrefix,
					LookaheadMatches: pMatches,
					Continuation:     projected,
					Periodic:         true,
					Period:           period,
				}, true
			}
		}
	}

	if !found {
		return SuffixMatch{}, false
	}

	contStart := best.Pos + 1
	contEnd := contStart + maxDraft
	if contEnd > histLen {
		contEnd = histLen
	}
	if contEnd <= contStart {
		return SuffixMatch{}, false
	}
	cont := make([]int, contEnd-contStart)
	copy(cont, history[contStart:contEnd])
	best.Continuation = cont
	return best, true
}

func betterSuffixMatch(laPrefix, laMatches, backMatch, pos int, best SuffixMatch) bool {
	if laPrefix != best.LookaheadPrefix {
		return laPrefix > best.LookaheadPrefix
	}
	if laMatches != best.LookaheadMatches {
		return laMatches > best.LookaheadMatches
	}
	if backMatch != best.BackwardMatchLen {
		return backMatch > best.BackwardMatchLen
	}
	return pos > best.Pos
}

func scoreLookaheadSlice(cont, lookahead []int) (prefix, matches int) {
	limit := len(lookahead)
	if len(cont) < limit {
		limit = len(cont)
	}
	contiguous := true
	for i := 0; i < limit; i++ {
		if cont[i] == lookahead[i] {
			matches++
			if contiguous {
				prefix++
			}
		} else {
			contiguous = false
		}
	}
	return prefix, matches
}

func scoreLookaheadPeriodic(cycle, lookahead []int) (prefix, matches int) {
	period := len(cycle)
	if period == 0 || len(lookahead) == 0 {
		return 0, 0
	}
	contiguous := true
	for i, tok := range lookahead {
		if cycle[i%period] == tok {
			matches++
			if contiguous {
				prefix++
			}
		} else {
			contiguous = false
		}
	}
	return prefix, matches
}

func clampPeriodicRows(maxRows int) int {
	if maxRows <= 0 {
		return PeriodicSpanDefaultMaxRows
	}
	if maxRows > PeriodicSpanMaxRows {
		return PeriodicSpanMaxRows
	}
	return maxRows
}

func periodicBackwardSpan(history []int, period, maxWindow int) int {
	histLen := len(history)
	last := histLen - 1
	maxBack := maxWindow
	if histLen-period < maxBack {
		maxBack = histLen - period
	}
	matched := 0
	for matched < maxBack && history[last-matched] == history[last-period-matched] {
		matched++
	}
	return matched
}

func DetectPeriodicSpan(history []int, maxPeriod int) (int, bool) {
	histLen := len(history)
	if histLen < PeriodicSpanMinRepeats {
		return 0, false
	}
	if maxPeriod <= 0 {
		maxPeriod = SuffixHashBackwardWindow
	}
	limit := histLen / 2
	if maxPeriod < limit {
		limit = maxPeriod
	}
	last := histLen - 1
	for p := 1; p <= limit; p++ {
		minSpan := 2 * p
		if minSpan < PeriodicSpanMinRepeats {
			minSpan = PeriodicSpanMinRepeats
		}
		if minSpan > histLen {
			continue
		}
		need := minSpan - p
		ok := true
		for k := 0; k < need; k++ {
			if history[last-k] != history[last-p-k] {
				ok = false
				break
			}
		}
		if ok {
			return p, true
		}
	}
	return 0, false
}

func ProjectPeriodicSpan(history []int, maxRows int, maxPeriod int) ([]int, int, bool) {
	period, ok := DetectPeriodicSpan(history, maxPeriod)
	if !ok {
		return nil, 0, false
	}
	rows := clampPeriodicRows(maxRows)
	cycle := history[len(history)-period:]
	out := make([]int, rows)
	for i := 0; i < rows; i++ {
		out[i] = cycle[i%period]
	}
	return out, period, true
}

type CUDAGraphDraftBatch struct {
	Tokens         []int
	ValidMask      []bool
	ValidRows      int
	GraphRows      int
	TruncatedAtEOS bool
	EOSIndex       int
	EOSToken       int
	PadToken       int
}

func (b CUDAGraphDraftBatch) ValidTokens() []int {
	if b.ValidRows <= 0 || b.ValidRows > len(b.Tokens) {
		return nil
	}
	return b.Tokens[:b.ValidRows]
}

func (b CUDAGraphDraftBatch) ValidMaskU8() []uint8 {
	if len(b.ValidMask) == 0 {
		return nil
	}
	out := make([]uint8, len(b.ValidMask))
	for i, v := range b.ValidMask {
		if v {
			out[i] = 1
		}
	}
	return out
}

func isEOSToken(tok int, eosIDs []int) bool {
	for _, eos := range eosIDs {
		if tok == eos {
			return true
		}
	}
	return false
}

func TruncateDraftAtEOS(draft []int, eosIDs []int, includeEOS bool) (truncated []int, eosIdx int, eosTok int, found bool) {
	if len(draft) == 0 {
		return nil, -1, 0, false
	}
	if len(eosIDs) > 0 {
		for i, tok := range draft {
			if isEOSToken(tok, eosIDs) {
				end := i
				if includeEOS {
					end = i + 1
				}
				if end == 0 {
					return nil, i, tok, true
				}
				out := make([]int, end)
				copy(out, draft[:end])
				return out, i, tok, true
			}
		}
	}
	out := make([]int, len(draft))
	copy(out, draft)
	return out, -1, 0, false
}

func BuildCUDAGraphDraftBatch(draft []int, graphRows int, eosIDs []int, padToken int, includeEOS bool) CUDAGraphDraftBatch {
	if graphRows <= 0 {
		return CUDAGraphDraftBatch{
			EOSIndex: -1,
			PadToken: padToken,
		}
	}
	span := draft
	if len(span) > graphRows {
		span = span[:graphRows]
	}
	truncated, eosIdx, eosTok, found := TruncateDraftAtEOS(span, eosIDs, includeEOS)
	validRows := len(truncated)
	if validRows > graphRows {
		validRows = graphRows
	}

	tokens := make([]int, graphRows)
	mask := make([]bool, graphRows)
	copy(tokens, truncated[:validRows])
	for i := 0; i < validRows; i++ {
		mask[i] = true
	}
	for i := validRows; i < graphRows; i++ {
		tokens[i] = padToken
	}

	return CUDAGraphDraftBatch{
		Tokens:         tokens,
		ValidMask:      mask,
		ValidRows:      validRows,
		GraphRows:      graphRows,
		TruncatedAtEOS: found,
		EOSIndex:       eosIdx,
		EOSToken:       eosTok,
		PadToken:       padToken,
	}
}

func MaskDraftForCUDAGraph(draft []int, graphRows int, eosIDs []int) CUDAGraphDraftBatch {
	return BuildCUDAGraphDraftBatch(draft, graphRows, eosIDs, 0, true)
}

func (d *NgramDrafter) DraftWithLookahead(committed []int, lookahead []int) []int {
	if d == nil || !d.Enabled || len(committed) < SuffixHashNgramLen {
		return nil
	}
	if d.SuffixIndex == nil {
		d.SuffixIndex = NewSuffixHashIndex()
	}
	opts := SuffixMatchOptions{
		MaxDraft:           d.effectiveDraftLen(),
		BackwardWindow:     d.BackwardWindow,
		Lookahead:          lookahead,
		EnablePeriodicSpan: d.PeriodicSpanEnabled,
		MaxPeriodicRows:    d.MaxPeriodicRows,
	}
	match, ok := d.SuffixIndex.Match(committed, opts)
	if !ok {
		return nil
	}
	if len(d.EOSIDs) > 0 {
		truncated, _, _, _ := TruncateDraftAtEOS(match.Continuation, d.EOSIDs, true)
		return truncated
	}
	return match.Continuation
}

func (d *NgramDrafter) DraftCUDAGraphBatch(committed []int, lookahead []int, graphRows int, eosIDs []int) CUDAGraphDraftBatch {
	if graphRows <= 0 && d != nil {
		graphRows = d.CUDAGraphRows
	}
	if len(eosIDs) == 0 && d != nil {
		eosIDs = d.EOSIDs
	}
	draft := d.DraftWithLookahead(committed, lookahead)
	return MaskDraftForCUDAGraph(draft, graphRows, eosIDs)
}
