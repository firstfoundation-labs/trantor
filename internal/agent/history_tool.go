package agent

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"firstfoundation.si/trantor/internal/abi"
	"firstfoundation.si/trantor/internal/sessionsearch"
)

const (
	ToolHistory     = "history"
	EngineHistory   = "agent.history"
	RungNameHistory = "historytools"

	historyToolRank = 26

	DefaultHistorySearchLimit = 10
	MaxHistorySearchLimit     = 50

	MinPageChars        = 1000
	MaxPageChars        = 40000
	PageMarginTokens    = 1000
	EstimatedImageChars = 4800

	historyExcerptBefore = 100
	historyExcerptAfter  = 400
	maxHistoryCursorLen  = 512
)

// ActiveContextSnapshot captures the entries currently visible in active model context.
type ActiveContextSnapshot struct {
	EntryIDs map[string]bool
	Texts    []string
}

// PageBudget describes the current context window usage used to size history tool pages.
type PageBudget struct {
	ContextWindow int
	ReserveTokens int
	CurrentTokens int
	HasUsage      bool
	ToolTokens    int
}

// RemainingTokens returns the estimated tokens remaining before context rollover.
func (b PageBudget) RemainingTokens() int {
	if b.ContextWindow <= 0 {
		return MaxPageChars/4 + PageMarginTokens
	}
	usable := b.ContextWindow - b.ReserveTokens
	rolloverAt := usable + 1
	rem := rolloverAt - b.CurrentTokens - b.ToolTokens
	if rem < 0 {
		return 0
	}
	return rem
}

// PageReservations tracks uncounted in-turn tool output tokens and reconciles them against
// subsequent context usage readings, shrinking pages gracefully down to MinPageChars near rollover.
type PageReservations struct {
	mu            sync.Mutex
	settled       bool
	hasBaseline   bool
	baseline      int
	pendingTokens int
}

// NewPageReservations constructs an empty in-turn PageReservations tracker.
func NewPageReservations() *PageReservations {
	return &PageReservations{}
}

// Reset clears in-turn reservations at a turn boundary.
func (p *PageReservations) Reset() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.settled = false
	p.hasBaseline = false
	p.baseline = 0
	p.pendingTokens = 0
}

// PendingTokens returns the currently reserved uncounted tokens.
func (p *PageReservations) PendingTokens() int {
	if p == nil {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.pendingTokens
}

// Reconcile absorbs any reserved tokens already reflected in the latest context usage reading.
func (p *PageReservations) Reconcile(budget PageBudget) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.reconcileLocked(budget)
}

func (p *PageReservations) reconcileLocked(budget PageBudget) {
	if p.settled && budget.HasUsage && p.hasBaseline {
		counted := budget.CurrentTokens - p.baseline
		if counted > 0 {
			p.pendingTokens -= counted
			if p.pendingTokens < 0 {
				p.pendingTokens = 0
			}
		}
	}
	p.settled = true
	p.hasBaseline = budget.HasUsage
	p.baseline = budget.CurrentTokens
}

// PageChars computes the character budget for the next page, shrinking gracefully down to MinPageChars.
func (p *PageReservations) PageChars(budget PageBudget, headerChars, imageCount int) int {
	if p == nil {
		return MinPageChars
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.pageCharsLocked(budget, headerChars, imageCount)
}

func (p *PageReservations) pageCharsLocked(budget PageBudget, headerChars, imageCount int) int {
	p.reconcileLocked(budget)
	remaining := budget.RemainingTokens() - p.pendingTokens
	if remaining < 0 {
		remaining = 0
	}
	usable := remaining - PageMarginTokens
	if usable < 0 {
		usable = 0
	}
	if imageCount < 0 {
		imageCount = 0
	}
	if headerChars < 0 {
		headerChars = 0
	}
	charBudget := usable*4 - imageCount*EstimatedImageChars
	if charBudget > MaxPageChars {
		charBudget = MaxPageChars
	}
	if charBudget < 0 {
		charBudget = 0
	}
	bodyChars := charBudget - headerChars
	if bodyChars < MinPageChars {
		return MinPageChars
	}
	return bodyChars
}

// Reserve accounts for delivered tool output tokens before the host reports updated usage.
func (p *PageReservations) Reserve(text string) {
	if p == nil || text == "" {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pendingTokens += int(sessionsearch.EstimateTokens(text))
}

// Deliver reconciles, computes page size, builds output, and reserves its token cost atomically.
func (p *PageReservations) Deliver(budget PageBudget, headerChars, imageCount int, build func(chars int) string) string {
	if p == nil {
		return build(MinPageChars)
	}
	p.mu.Lock()
	chars := p.pageCharsLocked(budget, headerChars, imageCount)
	p.mu.Unlock()
	out := build(chars)
	p.Reserve(out)
	return out
}

// HistoryCursor captures the opaque continuation anchor for paginated history search.
type HistoryCursor struct {
	ID       string
	Priority int
	Offset   int
	Key      string
}

// HistorySearchKey returns a stable opaque scope key binding a cursor to its query and all flag.
func HistorySearchKey(query string, all bool) string {
	raw, _ := json.Marshal([]any{strings.ToLower(strings.TrimSpace(query)), all})
	sum := sha256.Sum256(raw)
	return base64.RawURLEncoding.EncodeToString(sum[:9])
}

// EncodeHistoryCursor encodes a HistoryCursor into an opaque base64url token.
func EncodeHistoryCursor(c HistoryCursor) string {
	raw, _ := json.Marshal([]any{c.ID, c.Priority, c.Offset, c.Key})
	return base64.RawURLEncoding.EncodeToString(raw)
}

// DecodeHistoryCursor decodes and validates an opaque base64url cursor against expectedKey.
func DecodeHistoryCursor(encoded, expectedKey string) (*HistoryCursor, error) {
	trimmed := strings.TrimSpace(encoded)
	if trimmed == "" {
		return nil, nil
	}
	if len(trimmed) > maxHistoryCursorLen {
		return nil, fmt.Errorf("invalid history cursor: exceeds max length")
	}
	raw, err := base64.RawURLEncoding.DecodeString(trimmed)
	if err != nil {
		return nil, fmt.Errorf("invalid history cursor encoding: %w", err)
	}
	var parts []any
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil, fmt.Errorf("invalid history cursor payload: %w", err)
	}
	if len(parts) != 4 {
		return nil, fmt.Errorf("invalid history cursor tuple length")
	}
	id, ok := parts[0].(string)
	if !ok || id == "" {
		return nil, fmt.Errorf("invalid history cursor anchor id")
	}
	priFloat, ok := parts[1].(float64)
	if !ok || math.Trunc(priFloat) != priFloat || (int(priFloat) != sessionsearch.EchoPriorityOriginal && int(priFloat) != sessionsearch.EchoPriorityEcho) {
		return nil, fmt.Errorf("invalid history cursor priority")
	}
	offFloat, ok := parts[2].(float64)
	if !ok || math.IsNaN(offFloat) || math.IsInf(offFloat, 0) || math.Trunc(offFloat) != offFloat || offFloat < 0 {
		return nil, fmt.Errorf("invalid history cursor offset")
	}
	storedKey, ok := parts[3].(string)
	if !ok || storedKey != expectedKey {
		return nil, fmt.Errorf("history cursor does not match current query/scope")
	}
	return &HistoryCursor{
		ID:       id,
		Priority: int(priFloat),
		Offset:   int(offFloat),
		Key:      storedKey,
	}, nil
}

// HistorySource supplies session indices, active-context visibility, and page budget to the history tool.
type HistorySource struct {
	Index         *sessionsearch.Index
	AllIndex      *sessionsearch.Index
	ActiveContext func() ActiveContextSnapshot
	Budget        func() PageBudget
	Reservations  *PageReservations
}

// NewHistorySourceFromJournal parses a toolproc JSONL journal into a ready HistorySource.
func NewHistorySourceFromJournal(r io.Reader) (*HistorySource, error) {
	docs, err := sessionsearch.DocsFromJournal(r)
	if err != nil {
		return nil, err
	}
	ix := sessionsearch.NewIndex()
	for _, d := range docs {
		ix.Add(d)
	}
	return &HistorySource{
		Index:        ix,
		Reservations: NewPageReservations(),
	}, nil
}

// HistorySearchHit is one formatted match returned by history search.
type HistorySearchHit struct {
	ID       string `json:"id"`
	Priority int    `json:"priority"`
	Kind     string `json:"kind,omitempty"`
	WindowID string `json:"window_id,omitempty"`
	Ordinal  int    `json:"ordinal"`
	Excerpt  string `json:"excerpt"`
}

// HistorySearchResponse is the structured JSON payload returned by history op="search".
type HistorySearchResponse struct {
	Op         string             `json:"op"`
	Query      string             `json:"query"`
	All        bool               `json:"all,omitempty"`
	Hits       []HistorySearchHit `json:"hits"`
	Count      int                `json:"count"`
	Skipped    int                `json:"skipped"`
	More       bool               `json:"more"`
	NextCursor string             `json:"next_cursor,omitempty"`
	PageChars  int                `json:"page_chars"`
	Notice     string             `json:"notice,omitempty"`
}

// HistoryReadResponse is the structured JSON payload returned by history op="read".
type HistoryReadResponse struct {
	Op         string `json:"op"`
	ID         string `json:"id"`
	Kind       string `json:"kind,omitempty"`
	WindowID   string `json:"window_id,omitempty"`
	Ordinal    int    `json:"ordinal"`
	Offset     int    `json:"offset"`
	End        int    `json:"end"`
	TotalChars int    `json:"total_chars"`
	More       bool   `json:"more"`
	NextOffset int    `json:"next_offset,omitempty"`
	PageChars  int    `json:"page_chars"`
	Content    string `json:"content"`
}

type historyToolsState struct {
	src *HistorySource
}

var (
	armedHistoryTools   atomic.Pointer[historyToolsState]
	historyGateOnce     sync.Once
	historyEngineOnce   sync.Once
	activeHistoryEngine *historyEngine
)

type historyEngine struct{}

func (*historyEngine) Caps() []abi.Capability { return nil }
func (*historyEngine) WeightBearing() bool    { return false }

func (e *historyEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, m := decodeCallArgs(ctx, c.Args)
	st := armedHistoryTools.Load()
	if st == nil || st.src == nil {
		out, _ := json.Marshal(map[string]any{"error": "history tool is unarmed"})
		return engineResult(ctx, c, body, out, true, EngineHistory), nil
	}
	if c.Tool != ToolHistory {
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("unknown history tool %q", c.Tool)})
		return engineResult(ctx, c, body, out, true, EngineHistory), nil
	}

	op, _ := m["op"].(string)
	op = strings.ToLower(strings.TrimSpace(op))
	switch op {
	case "search":
		out, isErr := e.execSearch(st.src, m)
		return engineResult(ctx, c, body, out, isErr, EngineHistory), nil
	case "read":
		out, isErr := e.execRead(st.src, m)
		return engineResult(ctx, c, body, out, isErr, EngineHistory), nil
	default:
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("invalid op %q (allowed: search, read)", op)})
		return engineResult(ctx, c, body, out, true, EngineHistory), nil
	}
}

func (e *historyEngine) execSearch(src *HistorySource, m map[string]any) ([]byte, bool) {
	query, _ := m["query"].(string)
	query = strings.TrimSpace(query)
	if query == "" {
		return marshalHistoryError(src, "missing required field: query"), true
	}

	allScope, _ := m["all"].(bool)
	limit := intArg(m, "limit", DefaultHistorySearchLimit)
	if limit < 1 || limit > MaxHistorySearchLimit {
		return marshalHistoryError(src, fmt.Sprintf("history search limit must be between 1 and %d", MaxHistorySearchLimit)), true
	}

	key := HistorySearchKey(query, allScope)
	cursorStr, _ := m["cursor"].(string)
	cursor, err := DecodeHistoryCursor(cursorStr, key)
	if err != nil {
		return marshalHistoryError(src, "invalid history cursor or changed query/scope; restart the search without it"), true
	}

	ix := src.Index
	if allScope && src.AllIndex != nil {
		ix = src.AllIndex
	}

	var active ActiveContextSnapshot
	if src.ActiveContext != nil {
		active = src.ActiveContext()
	}

	res := ix.SearchFiltered(query, sessionsearch.SearchOptions{
		ActiveContextIDs: active.EntryIDs,
		ActiveTexts:      active.Texts,
		TwoTierEcho:      true,
		SubstringMatch:   true,
	})

	lowerQuery := strings.ToLower(query)
	type preparedHit struct {
		hit     sessionsearch.Hit
		excerpt string
	}
	prepared := make([]preparedHit, 0, len(res.Hits))
	for _, h := range res.Hits {
		prepared = append(prepared, preparedHit{
			hit:     h,
			excerpt: excerptAroundMatch(h.Doc.Text, lowerQuery, historyExcerptBefore, historyExcerptAfter),
		})
	}

	startIdx := 0
	startOffset := 0
	if cursor != nil {
		found := false
		for i, item := range prepared {
			if item.hit.Priority < cursor.Priority {
				continue
			}
			if item.hit.Priority == cursor.Priority {
				if item.hit.Doc.ID != cursor.ID {
					continue
				}
				if cursor.Offset > len(item.excerpt) {
					return marshalHistoryError(src, "history cursor is past the entry; restart the search without it"), true
				}
				found = true
				if cursor.Offset == len(item.excerpt) {
					startIdx = i + 1
					startOffset = 0
				} else {
					startIdx = i
					startOffset = cursor.Offset
				}
				break
			}
		}
		if !found {
			return marshalHistoryError(src, "history cursor entry no longer matches; restart the search without it"), true
		}
	}

	budget := currentHistoryBudget(src)
	reservations := src.Reservations
	if reservations == nil {
		reservations = NewPageReservations()
	}
	pageChars := reservations.PageChars(budget, 0, 0)

	hitsOut := make([]HistorySearchHit, 0, min(limit, len(prepared)))
	available := pageChars
	more := false
	nextCursor := ""

	for i := startIdx; i < len(prepared); i++ {
		if len(hitsOut) >= limit {
			more = true
			break
		}
		item := prepared[i]
		offset := 0
		if i == startIdx && startOffset > 0 {
			offset = utf8FloorBoundary(item.excerpt, startOffset)
		}
		remText := item.excerpt[offset:]
		if len(hitsOut) > 0 && len(remText) > available {
			more = true
			break
		}
		if available <= 0 {
			more = true
			break
		}
		end := len(item.excerpt)
		if len(remText) > available {
			end = utf8SliceEnd(item.excerpt, offset, offset+available)
		}
		chunk := item.excerpt[offset:end]
		hitsOut = append(hitsOut, HistorySearchHit{
			ID:       item.hit.Doc.ID,
			Priority: item.hit.Priority,
			Kind:     item.hit.Doc.Kind,
			WindowID: item.hit.Doc.WindowID,
			Ordinal:  item.hit.Doc.Ordinal,
			Excerpt:  chunk,
		})
		available -= len(chunk) + 1

		if end < len(item.excerpt) {
			more = true
			nextCursor = EncodeHistoryCursor(HistoryCursor{
				ID:       item.hit.Doc.ID,
				Priority: item.hit.Priority,
				Offset:   end,
				Key:      key,
			})
			break
		}
		if i+1 < len(prepared) && (len(hitsOut) >= limit || available <= 0) {
			more = true
			nextCursor = EncodeHistoryCursor(HistoryCursor{
				ID:       item.hit.Doc.ID,
				Priority: item.hit.Priority,
				Offset:   len(item.excerpt),
				Key:      key,
			})
			break
		}
		if i+1 < len(prepared) {
			nextCursor = EncodeHistoryCursor(HistoryCursor{
				ID:       item.hit.Doc.ID,
				Priority: item.hit.Priority,
				Offset:   len(item.excerpt),
				Key:      key,
			})
		}
	}

	if !more {
		nextCursor = ""
	}

	notice := ""
	if res.Skipped > 0 && cursor == nil {
		plural := "es"
		if res.Skipped == 1 {
			plural = ""
		}
		notice = fmt.Sprintf("Skipped %d match%s already in active context.", res.Skipped, plural)
	}

	resp := HistorySearchResponse{
		Op:         "search",
		Query:      query,
		All:        allScope,
		Hits:       hitsOut,
		Count:      len(hitsOut),
		Skipped:    res.Skipped,
		More:       more,
		NextCursor: nextCursor,
		PageChars:  pageChars,
		Notice:     notice,
	}
	out, _ := json.Marshal(resp)
	reservations.Reserve(string(out))
	return out, false
}

func (e *historyEngine) execRead(src *HistorySource, m map[string]any) ([]byte, bool) {
	id, _ := m["id"].(string)
	id = strings.TrimSpace(id)
	if id == "" {
		return marshalHistoryError(src, "missing required field: id"), true
	}

	doc, ok := src.Index.GetByID(id)
	if !ok && src.AllIndex != nil {
		doc, ok = src.AllIndex.GetByID(id)
	}
	if !ok {
		return marshalHistoryError(src, fmt.Sprintf("history entry %q not found", id)), true
	}

	offset := intArg(m, "offset", 0)
	if offset < 0 {
		return marshalHistoryError(src, "offset must be >= 0"), true
	}
	total := len(doc.Text)
	if (total == 0 && offset > 0) || (total > 0 && offset >= total) {
		return marshalHistoryError(src, fmt.Sprintf("offset %d is past the end of history entry %q (%d chars)", offset, id, total)), true
	}

	budget := currentHistoryBudget(src)
	reservations := src.Reservations
	if reservations == nil {
		reservations = NewPageReservations()
	}
	pageChars := reservations.PageChars(budget, 0, 0)

	safeOffset := utf8FloorBoundary(doc.Text, offset)
	end := total
	if safeOffset+pageChars < total {
		end = utf8SliceEnd(doc.Text, safeOffset, safeOffset+pageChars)
	}
	more := end < total
	nextOffset := 0
	if more {
		nextOffset = end
	}

	resp := HistoryReadResponse{
		Op:         "read",
		ID:         doc.ID,
		Kind:       doc.Kind,
		WindowID:   doc.WindowID,
		Ordinal:    doc.Ordinal,
		Offset:     safeOffset,
		End:        end,
		TotalChars: total,
		More:       more,
		NextOffset: nextOffset,
		PageChars:  pageChars,
		Content:    doc.Text[safeOffset:end],
	}
	out, _ := json.Marshal(resp)
	reservations.Reserve(string(out))
	return out, false
}

func currentHistoryBudget(src *HistorySource) PageBudget {
	if src != nil && src.Budget != nil {
		return src.Budget()
	}
	return PageBudget{}
}

func marshalHistoryError(src *HistorySource, msg string) []byte {
	out, _ := json.Marshal(map[string]any{"error": msg})
	if src != nil && src.Reservations != nil {
		src.Reservations.Reconcile(currentHistoryBudget(src))
		src.Reservations.Reserve(msg)
	}
	return out
}

func excerptAroundMatch(text, lowerQuery string, before, after int) string {
	if len(text) <= before+after {
		return text
	}
	idx := strings.Index(strings.ToLower(text), lowerQuery)
	if idx < 0 {
		end := utf8SliceEnd(text, 0, before+after)
		return text[:end]
	}
	start := idx - before
	if start < 0 {
		start = 0
	}
	start = utf8FloorBoundary(text, start)
	end := idx + len(lowerQuery) + after
	if end > len(text) {
		end = len(text)
	}
	end = utf8SliceEnd(text, start, end)
	return text[start:end]
}

func utf8FloorBoundary(s string, idx int) int {
	if idx <= 0 {
		return 0
	}
	if idx >= len(s) {
		return len(s)
	}
	for idx > 0 && !utf8.RuneStart(s[idx]) {
		idx--
	}
	return idx
}

func utf8SliceEnd(s string, start, end int) int {
	if end >= len(s) {
		return len(s)
	}
	if end <= start {
		_, size := utf8.DecodeRuneInString(s[start:])
		if size <= 0 {
			return len(s)
		}
		return min(len(s), start+size)
	}
	for end > start && !utf8.RuneStart(s[end]) {
		end--
	}
	if end == start {
		_, size := utf8.DecodeRuneInString(s[start:])
		if size <= 0 {
			return len(s)
		}
		return min(len(s), start+size)
	}
	return end
}

type historyToolGate struct{}

func (historyToolGate) Caps() []abi.Capability { return nil }

func (historyToolGate) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if armedHistoryTools.Load() == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameHistory}
	}
	if c.Tool == ToolHistory {
		c.Engine = EngineHistory
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameHistory}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameHistory}
}

// ArmHistoryTools registers the history tool engine and adjudicator gate and returns its ToolDef catalog.
func ArmHistoryTools(src *HistorySource) ([]ToolDef, error) {
	if src == nil {
		return nil, fmt.Errorf("history source is nil")
	}
	if src.Reservations == nil {
		src.Reservations = NewPageReservations()
	}
	armedHistoryTools.Store(&historyToolsState{src: src})

	historyEngineOnce.Do(func() {
		activeHistoryEngine = &historyEngine{}
		abi.RegisterEngine(EngineHistory, activeHistoryEngine)
	})

	historyGateOnce.Do(func() {
		abi.RegisterAdjudicator(historyToolRank, historyToolGate{})
	})

	return HistoryToolCatalog(), nil
}

// DisarmHistoryTools unarms the history tool.
func DisarmHistoryTools() {
	armedHistoryTools.Store(nil)
}

// ResetHistoryTurnReservations resets the active history tool's in-turn page reservations.
func ResetHistoryTurnReservations() {
	if st := armedHistoryTools.Load(); st != nil && st.src != nil && st.src.Reservations != nil {
		st.src.Reservations.Reset()
	}
}

// HistoryToolCatalog returns the planner-facing ToolDef for the history tool, or nil when unarmed.
func HistoryToolCatalog() []ToolDef {
	if armedHistoryTools.Load() == nil {
		return nil
	}
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name: ToolHistory,
				Description: "Search or read earlier session entries across context windows. " +
					"search skips entries already visible in active context, ranks original entries before compaction/reminder echoes, and paginates with opaque cursors. " +
					"read fetches an entry by id with character-offset pagination bounded by remaining context budget.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "op": {"type": "string", "enum": ["search", "read"], "description": "Operation to perform"},
    "query": {"type": "string", "description": "Case-insensitive text or terms to find (search)"},
    "id": {"type": "string", "description": "Entry id exactly as returned by search (read)"},
    "all": {"type": "boolean", "description": "Include other project sessions and child runs (search)"},
    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum results per page (search, default 10)"},
    "cursor": {"type": "string", "maxLength": 512, "description": "Opaque continuation cursor from previous search page"},
    "offset": {"type": "integer", "minimum": 0, "description": "Character offset for paginated read (default 0)"}
  },
  "required": ["op"]
}`),
			},
		},
	}
}

func historyToolAllow() []string {
	if armedHistoryTools.Load() == nil {
		return nil
	}
	return []string{ToolHistory}
}

func historyToolMeta(tool string) (map[string]string, bool) {
	if armedHistoryTools.Load() == nil {
		return nil, false
	}
	if tool == ToolHistory {
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "true",
			"consistency":    "BEST_EFFORT",
		}, true
	}
	return nil, false
}
