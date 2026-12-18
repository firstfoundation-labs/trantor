package gateway

import (
	"strings"
	"unicode"

	"firstfoundation.si/trantor/internal/agent"
	"firstfoundation.si/trantor/internal/model"
)

const thinkingReserveCloseTag = "</think>\n"

func (s *Server) thinkingAnswerBudget(maxTokens int) (int, bool) {
	if s == nil || s.thinkingAnswerReserve <= 0 || maxTokens <= 0 {
		return 0, false
	}
	alloc := model.ThinkingAnswerRoomConfig{MinReserve: s.thinkingAnswerReserve}.Allocate(maxTokens)
	return alloc.ThinkingBudget, true
}

func (s *Server) appendThinkingAnswerReserveOpt(opts []agent.SampleOpt, maxTokens int) []agent.SampleOpt {
	budget, ok := s.thinkingAnswerBudget(maxTokens)
	if !ok {
		return opts
	}
	return append(opts, agent.WithThinkingBudget(budget))
}

type thinkingReserveStreamEnforcer struct {
	budget        *agent.ThinkBudget
	strippedClose bool
	out           strings.Builder
}

func newThinkingReserveStreamEnforcer(thinkingBudget int) *thinkingReserveStreamEnforcer {
	return &thinkingReserveStreamEnforcer{
		budget: agent.NewThinkBudget(thinkingBudget, false),
	}
}

func (e *thinkingReserveStreamEnforcer) Observe(tok string) string {
	if tok == "" {
		return ""
	}
	if e.budget.Forced() {
		cleaned := tok
		if !e.strippedClose {
			if stripped, ok := stripFirstThinkClose(cleaned); ok {
				cleaned = stripped
				e.strippedClose = true
			}
		}
		e.out.WriteString(cleaned)
		return cleaned
	}
	if e.budget.Observe(tok) {
		emitted := thinkingReserveCloseTag + tok
		e.out.WriteString(emitted)
		return emitted
	}
	e.out.WriteString(tok)
	return tok
}

func (e *thinkingReserveStreamEnforcer) Forced() bool {
	return e != nil && e.budget.Forced()
}

func (e *thinkingReserveStreamEnforcer) Output() string {
	if e == nil {
		return ""
	}
	return e.out.String()
}

func stripFirstThinkClose(s string) (string, bool) {
	idx := strings.Index(strings.ToLower(s), "</think>")
	if idx < 0 {
		return s, false
	}
	return s[:idx] + s[idx+len("</think>"):], true
}

func enforceThinkingAnswerReserveContent(content string, thinkingBudget int) string {
	lower := strings.ToLower(content)
	openIdx := strings.Index(lower, "<think>")
	if openIdx < 0 {
		return content
	}
	afterOpen := openIdx + len("<think>")
	if strings.Contains(lower[afterOpen:], "</think>") {
		return content
	}
	pieces := splitThinkingPieces(content[afterOpen:])
	if len(pieces) == 0 {
		return content
	}
	b := agent.NewThinkBudget(thinkingBudget, true)
	var out strings.Builder
	out.WriteString(content[:afterOpen])
	for _, piece := range pieces {
		if b.Observe(piece) {
			out.WriteString(thinkingReserveCloseTag)
		}
		out.WriteString(piece)
	}
	return out.String()
}

func splitThinkingPieces(s string) []string {
	var pieces []string
	start := 0
	inSpace := false
	for i, r := range s {
		space := unicode.IsSpace(r)
		if i > start && space != inSpace {
			if !space {
				pieces = append(pieces, s[start:i])
				start = i
			}
		}
		inSpace = space
	}
	if start < len(s) {
		pieces = append(pieces, s[start:])
	}
	return pieces
}

func normalizeOpenAIChatUsage(u agent.Usage) agent.Usage {
	if u.PromptTokensDetails == nil {
		if cached := u.CachedPromptTokens(); cached > 0 {
			u.PromptTokensDetails = &agent.UsageTokenDetails{CachedTokens: cached}
		}
	}
	return u
}
