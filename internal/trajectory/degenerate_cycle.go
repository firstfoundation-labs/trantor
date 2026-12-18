package trajectory

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	degenerateCycleMinSpanTokens   = 16
	degenerateCycleMinRepeatCount  = 4
	degenerateCycleMinOverlapRatio = 0.5
	degenerateCycleMaxExemplars    = 16
)

// AuditDegenerateCycle records one verbatim repetition cycle detected inside
// an assistant turn's reasoning or content channel.
type AuditDegenerateCycle struct {
	TurnIndex   int    `json:"turn_index"`
	Channel     string `json:"channel"`
	SpanTokens  int    `json:"span_tokens"`
	RepeatCount int    `json:"repeat_count"`
	FirstOffset int    `json:"first_offset"`
}

// DegenerateCycleSignature is the structured, deduplicable signature exported
// for downstream learners (such as platform/trajlearn) to auto-file guard tickets.
type DegenerateCycleSignature struct {
	Kind        string `json:"kind"`
	Signature   string `json:"signature"`
	DedupeKey   string `json:"dedupe_key"`
	Channel     string `json:"channel"`
	TurnIndex   int    `json:"turn_index"`
	SpanTokens  int    `json:"span_tokens"`
	RepeatCount int    `json:"repeat_count"`
	FirstOffset int    `json:"first_offset"`
}

// Signature converts a detected cycle into a structured DegenerateCycleSignature.
func (c AuditDegenerateCycle) Signature() DegenerateCycleSignature {
	ch := strings.TrimSpace(c.Channel)
	if ch == "" {
		ch = "unknown"
	}
	sig := fmt.Sprintf("degenerate_cycle:%s:span-%d", ch, c.SpanTokens)
	return DegenerateCycleSignature{
		Kind:        "degenerate_cycle",
		Signature:   sig,
		DedupeKey:   fmt.Sprintf("%s:turn-%d", sig, c.TurnIndex),
		Channel:     ch,
		TurnIndex:   c.TurnIndex,
		SpanTokens:  c.SpanTokens,
		RepeatCount: c.RepeatCount,
		FirstOffset: c.FirstOffset,
	}
}

// ExportDegenerateCycleSignatures converts detected cycles into structured,
// deduplicated signatures ordered by first appearance.
func ExportDegenerateCycleSignatures(cycles []AuditDegenerateCycle) []DegenerateCycleSignature {
	if len(cycles) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(cycles))
	out := make([]DegenerateCycleSignature, 0, len(cycles))
	for _, c := range cycles {
		sig := c.Signature()
		if _, dup := seen[sig.DedupeKey]; dup {
			continue
		}
		seen[sig.DedupeKey] = struct{}{}
		out = append(out, sig)
	}
	return out
}

type cycleToken struct {
	text   string
	offset int
}

// tokenizeForCycle splits text on whitespace and breaks long non-whitespace
// runs into 4-byte UTF-8 chunks so both spaced prose and spaceless strings
// map consistently to the >=16-token / >=64-char cycle threshold.
func tokenizeForCycle(text string) []cycleToken {
	if text == "" {
		return nil
	}
	var out []cycleToken
	i := 0
	for i < len(text) {
		r, size := utf8.DecodeRuneInString(text[i:])
		if unicode.IsSpace(r) {
			i += size
			continue
		}
		wordStart := i
		for i < len(text) {
			r2, s2 := utf8.DecodeRuneInString(text[i:])
			if unicode.IsSpace(r2) {
				break
			}
			i += s2
		}
		word := text[wordStart:i]
		if len(word) <= 4 {
			out = append(out, cycleToken{text: word, offset: wordStart})
			continue
		}
		for pos := 0; pos < len(word); {
			end := pos + 4
			if end >= len(word) {
				end = len(word)
			} else {
				for end < len(word) && !utf8.RuneStart(word[end]) {
					end++
				}
			}
			out = append(out, cycleToken{text: word[pos:end], offset: wordStart + pos})
			pos = end
		}
	}
	return out
}

func fnv1aTokens(tokens []cycleToken) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for _, tok := range tokens {
		for i := 0; i < len(tok.text); i++ {
			h ^= uint64(tok.text[i])
			h *= prime64
		}
		h ^= 0xff
		h *= prime64
	}
	return h
}

func tokenSlicesEqual(a, b []cycleToken) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].text != b[i].text {
			return false
		}
	}
	return true
}

// DetectDegenerateCycle scans a single assistant channel ("reasoning" or
// "content") for any contiguous span of >= 16 tokens repeating >= 4 consecutive
// times verbatim, or >= 4 non-overlapping exact occurrences covering > 50% of
// the channel's tokens.
func DetectDegenerateCycle(turnIndex int, channel, text string) (AuditDegenerateCycle, bool) {
	tokens := tokenizeForCycle(text)
	n := len(tokens)
	if n < degenerateCycleMinSpanTokens*degenerateCycleMinRepeatCount {
		return AuditDegenerateCycle{}, false
	}

	positionsByHash := make(map[uint64][]int, n)
	for i := 0; i <= n-degenerateCycleMinSpanTokens; i++ {
		h := fnv1aTokens(tokens[i : i+degenerateCycleMinSpanTokens])
		positionsByHash[h] = append(positionsByHash[h], i)
	}

	// Pass 1: consecutive verbatim repeats (>= 4x).
	for i := 0; i <= n-degenerateCycleMinSpanTokens*degenerateCycleMinRepeatCount; i++ {
		h := fnv1aTokens(tokens[i : i+degenerateCycleMinSpanTokens])
		positions := positionsByHash[h]
		if len(positions) < degenerateCycleMinRepeatCount {
			continue
		}
		for _, j := range positions {
			if j <= i {
				continue
			}
			span := j - i
			if span < degenerateCycleMinSpanTokens || i+span*degenerateCycleMinRepeatCount > n {
				continue
			}
			base := tokens[i : i+span]
			repeats := 1
			for pos := i + span; pos+span <= n; pos += span {
				if !tokenSlicesEqual(base, tokens[pos:pos+span]) {
					break
				}
				repeats++
			}
			if repeats >= degenerateCycleMinRepeatCount {
				return AuditDegenerateCycle{
					TurnIndex:   turnIndex,
					Channel:     channel,
					SpanTokens:  span,
					RepeatCount: repeats,
					FirstOffset: tokens[i].offset,
				}, true
			}
		}
	}

	// Pass 2: non-consecutive exact occurrences (>= 4x) with coverage > 0.5.
	for i := 0; i <= n-degenerateCycleMinSpanTokens; i++ {
		h := fnv1aTokens(tokens[i : i+degenerateCycleMinSpanTokens])
		positions := positionsByHash[h]
		if len(positions) < degenerateCycleMinRepeatCount {
			continue
		}
		maxSpan := n / degenerateCycleMinRepeatCount
		for span := degenerateCycleMinSpanTokens; span <= maxSpan; span++ {
			if i+span > n {
				break
			}
			base := tokens[i : i+span]
			count := 1
			nextAllowed := i + span
			for _, pos := range positions {
				if pos < nextAllowed || pos+span > n {
					continue
				}
				if tokenSlicesEqual(base, tokens[pos:pos+span]) {
					count++
					nextAllowed = pos + span
				}
			}
			if count >= degenerateCycleMinRepeatCount && float64(count*span)/float64(n) > degenerateCycleMinOverlapRatio {
				return AuditDegenerateCycle{
					TurnIndex:   turnIndex,
					Channel:     channel,
					SpanTokens:  span,
					RepeatCount: count,
					FirstOffset: tokens[i].offset,
				}, true
			}
		}
	}

	return AuditDegenerateCycle{}, false
}

// ScanDegenerateCycles checks both reasoning and content channels for one
// assistant turn and returns any detected cycles.
func ScanDegenerateCycles(turnIndex int, reasoning, content string) []AuditDegenerateCycle {
	var cycles []AuditDegenerateCycle
	if c, ok := DetectDegenerateCycle(turnIndex, "reasoning", reasoning); ok {
		cycles = append(cycles, c)
	}
	if c, ok := DetectDegenerateCycle(turnIndex, "content", content); ok {
		cycles = append(cycles, c)
	}
	return cycles
}

func observeAuditAssistantTurn(reasoning, content string, state *auditParseState) {
	observeAuditAssistantTurnWithID("", reasoning, content, state)
}

func observeAuditAssistantTurnWithID(turnID, reasoning, content string, state *auditParseState) {
	if strings.TrimSpace(reasoning) == "" && strings.TrimSpace(content) == "" {
		return
	}
	var turnIndex int
	if turnID != "" {
		if state.assistantTurnByID == nil {
			state.assistantTurnByID = map[string]int{}
		}
		if existing, ok := state.assistantTurnByID[turnID]; ok {
			turnIndex = existing
		} else {
			turnIndex = state.assistantTurnIndex
			state.assistantTurnIndex++
			state.assistantTurnByID[turnID] = turnIndex
		}
	} else {
		turnIndex = state.assistantTurnIndex
		state.assistantTurnIndex++
	}
	cycles := ScanDegenerateCycles(turnIndex, reasoning, content)
	if len(cycles) == 0 {
		return
	}
	if state.seenCycleKeys == nil {
		state.seenCycleKeys = map[string]struct{}{}
	}
	for _, c := range cycles {
		key := fmt.Sprintf("%d:%s", c.TurnIndex, c.Channel)
		if _, seen := state.seenCycleKeys[key]; seen {
			continue
		}
		state.seenCycleKeys[key] = struct{}{}
		state.degenerateCyclesCount++
		if len(state.degenerateCycles) < degenerateCycleMaxExemplars {
			state.degenerateCycles = append(state.degenerateCycles, c)
		}
	}
}

func extractClaudeAssistantChannels(content any) (reasoning, text string) {
	switch v := content.(type) {
	case string:
		return "", v
	case []any:
		var rBuf, tBuf strings.Builder
		for _, raw := range v {
			block, _ := raw.(map[string]any)
			if block == nil {
				continue
			}
			switch block["type"] {
			case "thinking", "reasoning":
				s, _ := block["thinking"].(string)
				if s == "" {
					s, _ = block["text"].(string)
				}
				if s != "" {
					if rBuf.Len() > 0 {
						rBuf.WriteByte('\n')
					}
					rBuf.WriteString(s)
				}
			case "text":
				if s, ok := block["text"].(string); ok && s != "" {
					if tBuf.Len() > 0 {
						tBuf.WriteByte('\n')
					}
					tBuf.WriteString(s)
				}
			}
		}
		return rBuf.String(), tBuf.String()
	}
	return "", ""
}

const (
	crossTurnRepeatDefaultMinTokens       = degenerateCycleMinSpanTokens
	crossTurnRepeatDefaultMinJaccard      = 0.72
	crossTurnAmnesiaMinContentWordJaccard = 0.24
	crossTurnAmnesiaMinBigramJaccard      = 0.12
	crossTurnAmnesiaMinTrigramJaccard     = 0.10
	crossTurnShingleSize                  = 3
)

type CrossTurnSample struct {
	TurnIndex       int    `json:"turn_index"`
	Channel         string `json:"channel"`
	CompactionDepth int    `json:"compaction_depth"`
	Text            string `json:"text"`
}

type CrossTurnRepeat struct {
	EarlierTurnIndex     int     `json:"earlier_turn_index"`
	LaterTurnIndex       int     `json:"later_turn_index"`
	Channel              string  `json:"channel"`
	MatchMode            string  `json:"match_mode"`
	Similarity           float64 `json:"similarity"`
	BigramSimilarity     float64 `json:"bigram_similarity,omitempty"`
	ContentWordJaccard   float64 `json:"content_word_jaccard,omitempty"`
	SharedTokens         int     `json:"shared_tokens"`
	ExactMatch           bool    `json:"exact_match"`
	CrossedCompaction    bool    `json:"crossed_compaction"`
	CompactionDepthDelta int     `json:"compaction_depth_delta,omitempty"`
}

var repeatStopWords = map[string]struct{}{
	"a": {}, "an": {}, "and": {}, "are": {}, "as": {}, "at": {}, "be": {},
	"been": {}, "but": {}, "by": {}, "for": {}, "from": {}, "has": {}, "have": {},
	"i": {}, "in": {}, "is": {}, "it": {}, "its": {}, "of": {}, "on": {}, "or": {},
	"that": {}, "the": {}, "their": {}, "then": {}, "there": {}, "these": {},
	"this": {}, "to": {}, "was": {}, "we": {}, "were": {}, "will": {}, "with": {},
}

func contentWordSet(words []string) map[string]struct{} {
	out := make(map[string]struct{}, len(words))
	for _, w := range words {
		if len(w) <= 2 {
			continue
		}
		if _, stop := repeatStopWords[w]; stop {
			continue
		}
		out[w] = struct{}{}
	}
	return out
}

func (r CrossTurnRepeat) Signature() DegenerateCycleSignature {
	ch := strings.TrimSpace(r.Channel)
	if ch == "" {
		ch = "content"
	}
	kind := "cross_turn_repeat"
	if r.CrossedCompaction {
		kind = "post_compaction_amnesia_repeat"
	}
	sig := fmt.Sprintf("%s:%s:delta-%d", kind, ch, r.CompactionDepthDelta)
	return DegenerateCycleSignature{
		Kind:        kind,
		Signature:   sig,
		DedupeKey:   fmt.Sprintf("%s:turn-%d-to-%d", sig, r.EarlierTurnIndex, r.LaterTurnIndex),
		Channel:     ch,
		TurnIndex:   r.LaterTurnIndex,
		SpanTokens:  r.SharedTokens,
		RepeatCount: 2,
		FirstOffset: 0,
	}
}

func normalizeRepeatWords(text string) []string {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	var words []string
	var buf strings.Builder
	flush := func() {
		if buf.Len() > 0 {
			words = append(words, buf.String())
			buf.Reset()
		}
	}
	for _, r := range strings.ToLower(text) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-' {
			buf.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return words
}

func wordShingles(words []string, k int) map[string]struct{} {
	if len(words) < k || k <= 0 {
		return nil
	}
	out := make(map[string]struct{}, len(words)-k+1)
	for i := 0; i <= len(words)-k; i++ {
		out[strings.Join(words[i:i+k], "\x00")] = struct{}{}
	}
	return out
}

func shingleJaccard(a, b map[string]struct{}) (float64, int) {
	if len(a) == 0 || len(b) == 0 {
		return 0, 0
	}
	small, large := a, b
	if len(small) > len(large) {
		small, large = large, small
	}
	inter := 0
	for k := range small {
		if _, ok := large[k]; ok {
			inter++
		}
	}
	union := len(a) + len(b) - inter
	if union == 0 {
		return 0, 0
	}
	return float64(inter) / float64(union), inter
}

func DetectCrossTurnRepeats(samples []CrossTurnSample, minTokens int, minJaccard float64) []CrossTurnRepeat {
	if len(samples) < 2 {
		return nil
	}
	if minTokens <= 0 {
		minTokens = crossTurnRepeatDefaultMinTokens
	}
	if minJaccard <= 0 {
		minJaccard = crossTurnRepeatDefaultMinJaccard
	}

	type indexedSample struct {
		sample       CrossTurnSample
		channel      string
		words        []string
		joined       string
		bigrams      map[string]struct{}
		shingles     map[string]struct{}
		contentWords map[string]struct{}
	}

	prepared := make([]indexedSample, 0, len(samples))
	for _, s := range samples {
		words := normalizeRepeatWords(s.Text)
		if len(words) < minTokens {
			continue
		}
		ch := strings.TrimSpace(s.Channel)
		if ch == "" {
			ch = "content"
		}
		prepared = append(prepared, indexedSample{
			sample:       s,
			channel:      ch,
			words:        words,
			joined:       strings.Join(words, " "),
			bigrams:      wordShingles(words, 2),
			shingles:     wordShingles(words, crossTurnShingleSize),
			contentWords: contentWordSet(words),
		})
	}
	if len(prepared) < 2 {
		return nil
	}

	var repeats []CrossTurnRepeat
	for i := 1; i < len(prepared); i++ {
		later := prepared[i]
		var best *CrossTurnRepeat
		for j := 0; j < i; j++ {
			earlier := prepared[j]
			if earlier.channel != later.channel || earlier.sample.TurnIndex == later.sample.TurnIndex {
				continue
			}
			crossed := later.sample.CompactionDepth > earlier.sample.CompactionDepth
			var sim, biSim, cwSim float64
			var shared int
			exact := false
			matchMode := ""
			if earlier.joined == later.joined {
				sim = 1.0
				biSim = 1.0
				cwSim = 1.0
				shared = len(later.words)
				exact = true
				matchMode = "verbatim"
			} else {
				var inter int
				sim, inter = shingleJaccard(earlier.shingles, later.shingles)
				biSim, _ = shingleJaccard(earlier.bigrams, later.bigrams)
				var cwInter int
				cwSim, cwInter = shingleJaccard(earlier.contentWords, later.contentWords)
				switch {
				case sim >= minJaccard:
					matchMode = "near_verbatim"
					shared = inter + crossTurnShingleSize - 1
				case crossed && sim >= crossTurnAmnesiaMinTrigramJaccard && (cwSim >= crossTurnAmnesiaMinContentWordJaccard || biSim >= crossTurnAmnesiaMinBigramJaccard):
					if biSim >= 0.25 || sim >= 0.20 {
						matchMode = "near_verbatim"
					} else {
						matchMode = "semantic_paraphrase"
					}
					shared = cwInter
				default:
					continue
				}
				if shared > len(later.words) {
					shared = len(later.words)
				}
			}
			delta := later.sample.CompactionDepth - earlier.sample.CompactionDepth
			if delta < 0 {
				delta = 0
			}
			cand := CrossTurnRepeat{
				EarlierTurnIndex:     earlier.sample.TurnIndex,
				LaterTurnIndex:       later.sample.TurnIndex,
				Channel:              later.channel,
				MatchMode:            matchMode,
				Similarity:           sim,
				BigramSimilarity:     biSim,
				ContentWordJaccard:   cwSim,
				SharedTokens:         shared,
				ExactMatch:           exact,
				CrossedCompaction:    crossed,
				CompactionDepthDelta: delta,
			}
			if best == nil || cand.Similarity > best.Similarity || (cand.Similarity == best.Similarity && cand.ContentWordJaccard > best.ContentWordJaccard) || (cand.Similarity == best.Similarity && cand.CrossedCompaction && !best.CrossedCompaction) {
				c := cand
				best = &c
			}
		}
		if best != nil {
			repeats = append(repeats, *best)
		}
	}
	return repeats
}
