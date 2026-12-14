package agent

import (
	"log"

	"firstfoundation.si/trantor/internal/chatabi"
)

const (
	MinContextOutputTokens   = chatabi.MinContextOutputTokens
	contextClampSafetyTokens = chatabi.ContextClampSafetyTokens
)

type InKernelContextLengthError = chatabi.InKernelContextLengthError

// ContextWindow returns the exact total-token ceiling enforced by this planner.
// A positive configured cap narrows a known model window and supplies a bound
// when model metadata is absent. Zero means neither source declares a limit.
func (p *InKernelPlanner) ContextWindow() int {
	if p == nil {
		return 0
	}
	configured := p.contextTokens
	declared := 0
	if p.m != nil {
		declared = p.m.Cfg.MaxPositionEmbeddings
	}
	switch {
	case configured > 0 && declared > 0 && configured < declared:
		return configured
	case declared > 0:
		return declared
	case configured > 0:
		return configured
	default:
		return 0
	}
}

// clampMaxNewToContext reconciles the requested output budget with the window.
// A request that fits is returned unchanged. An oversize request whose prompt fits is
// clamped to the room left after the prompt minus contextClampSafetyTokens, provided
// that still leaves MinContextOutputTokens. A prompt that alone exceeds the window, or
// a clamp that would leave less than the floor, is refused. limit <= 0 means the window
// is unknown and nothing is enforced.
func clampMaxNewToContext(limit, promptTokens, maxNewTokens int) (effective int, clamped bool, err error) {
	return chatabi.ClampMaxNewToContext(limit, promptTokens, maxNewTokens)
}

func ClampMaxNewToContextWindow(window, promptTokens, maxNewTokens int) (int, error) {
	return chatabi.ClampMaxNewToContextWindow(window, promptTokens, maxNewTokens)
}

// clampThinkingBudgetToOutput keeps a thinking budget from consuming an output budget
// that was clamped to the context window. When the budget exceeds the room left after
// MinContextOutputTokens, it is reduced to that room, preserving budget_tokens < max_tokens
// and leaving the answer its floor. A zero result disables thinking for the request.
func clampThinkingBudgetToOutput(budget, clampedMaxNew int) int {
	room := clampedMaxNew - MinContextOutputTokens
	if room < 0 {
		room = 0
	}
	if budget > room {
		return room
	}
	return budget
}

// clampMaxNewForContext applies clampMaxNewToContext to this planner's window and
// records any clamp in the server log so the reduced budget is observable.
func (p *InKernelPlanner) clampMaxNewForContext(promptTokens, maxNewTokens int) (int, error) {
	effective, clamped, err := clampMaxNewToContext(p.ContextWindow(), promptTokens, maxNewTokens)
	if err == nil && clamped {
		log.Printf("in-kernel context clamp: max_tokens %d -> %d (prompt_tokens=%d context_window=%d)",
			maxNewTokens, effective, promptTokens, p.ContextWindow())
	}
	return effective, err
}

// refuseContextLength reports whether a prompt and output request can run at all in
// this planner's window, after any clamp. It returns nil exactly when the clamp path
// would admit the request.
func (p *InKernelPlanner) refuseContextLength(promptTokens, maxNewTokens int) error {
	_, err := p.clampMaxNewForContext(promptTokens, maxNewTokens)
	return err
}
