package chatabi

import (
	"context"
	"fmt"
)

const (
	MinContextOutputTokens   = 256
	ContextClampSafetyTokens = 16
)

type InKernelContextLengthError struct {
	PromptTokens int
	MaxNewTokens int
	MaxContext   int
}

func (e *InKernelContextLengthError) Error() string {
	if e == nil {
		return "in-kernel context length exceeded"
	}
	return fmt.Sprintf("in-kernel context length exceeded: prompt tokens %d plus max new tokens %d exceed context window %d",
		e.PromptTokens, e.MaxNewTokens, e.MaxContext)
}

func ClampMaxNewToContext(limit, promptTokens, maxNewTokens int) (effective int, clamped bool, err error) {
	if limit <= 0 {
		return maxNewTokens, false, nil
	}
	if promptTokens < 0 {
		promptTokens = 0
	}
	if maxNewTokens < 0 {
		maxNewTokens = 0
	}
	refuse := &InKernelContextLengthError{PromptTokens: promptTokens, MaxNewTokens: maxNewTokens, MaxContext: limit}
	if promptTokens > limit {
		return 0, false, refuse
	}
	room := limit - promptTokens
	if maxNewTokens <= room {
		return maxNewTokens, false, nil
	}
	effective = room - ContextClampSafetyTokens
	if effective < MinContextOutputTokens {
		return 0, false, refuse
	}
	return effective, true, nil
}

func ClampMaxNewToContextWindow(window, promptTokens, maxNewTokens int) (int, error) {
	effective, _, err := ClampMaxNewToContext(window, promptTokens, maxNewTokens)
	return effective, err
}

type textToolLiftObserverKey struct{}

func WithTextToolLiftObserver(ctx context.Context, observer func(dialect string, liftedCalls int)) context.Context {
	return context.WithValue(ctx, textToolLiftObserverKey{}, observer)
}

func TextToolLiftObserverFromContext(ctx context.Context) func(dialect string, liftedCalls int) {
	if ctx == nil {
		return nil
	}
	fn, _ := ctx.Value(textToolLiftObserverKey{}).(func(dialect string, liftedCalls int))
	return fn
}

type textToolExtensionKey struct{}

func WithTextToolExtension(ctx context.Context, extension func(string) bool) context.Context {
	return context.WithValue(ctx, textToolExtensionKey{}, extension)
}

func TextToolExtensionFromContext(ctx context.Context) func(string) bool {
	if ctx == nil {
		return nil
	}
	fn, _ := ctx.Value(textToolExtensionKey{}).(func(string) bool)
	return fn
}
