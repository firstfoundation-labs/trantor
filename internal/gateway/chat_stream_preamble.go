package gateway

import (
	"fmt"
	"net/http"
	"os"
	"strings"

	"firstfoundation.si/trantor/internal/chatabi"
)

type chatStreamWriter struct {
	sseStreamWriter
	includeUsage  bool
	routePreamble string
	liveIntegrity *LiveIntegrityTap
	sessionID     string
}

func newChatStreamWriter(w http.ResponseWriter, model string, includeUsage bool) *chatStreamWriter {
	return &chatStreamWriter{
		sseStreamWriter: newSSEStreamWriter(w, "chatcmpl-trantor-", model),
		includeUsage:    includeUsage,
		routePreamble:   streamRoutePreamblePayload(os.Getenv(streamRoutePreambleEnv), model),
	}
}

const streamRoutePreambleEnv = "TRANTOR_GATEWAY_STREAM_ROUTE_PREAMBLE"

func streamRoutePreamblePayload(raw, model string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "0", "false", "off", "no":
		return ""
	}
	upstream := sseCommentField(raw)
	if upstream == "" {
		return ""
	}
	m := sseCommentField(model)
	if m == "" {
		m = "unknown"
	}
	return "trantor-route upstream=" + upstream + " model=" + m
}

func sseCommentField(v string) string {
	var b strings.Builder
	for _, r := range v {
		if r >= ' ' && r != '\u007f' {
			b.WriteRune(r)
		}
	}
	return strings.TrimSpace(b.String())
}

type routePreambleWriter struct {
	inner   http.ResponseWriter
	comment string
	armed   bool
}

func (r *routePreambleWriter) Header() http.Header { return r.inner.Header() }

func (r *routePreambleWriter) WriteHeader(statusCode int) { r.inner.WriteHeader(statusCode) }

func (r *routePreambleWriter) Write(b []byte) (int, error) {
	if r.armed {
		r.armed = false
		if _, err := fmt.Fprintf(r.inner, ": %s\n\n", r.comment); err != nil {
			return 0, err
		}
		r.Flush()
	}
	return r.inner.Write(b)
}

func (r *routePreambleWriter) Flush() {
	if f, ok := r.inner.(http.Flusher); ok {
		f.Flush()
	}
}

func (p *chatStreamWriter) chunk(d ChatDelta, finish *string, usage *chatabi.Usage) ChatStreamResponse {
	return p.chunkWithLogprobs(d, nil, finish, usage)
}

func (p *chatStreamWriter) chunkWithLogprobs(d ChatDelta, logprobs *ChatLogprobs, finish *string, usage *chatabi.Usage) ChatStreamResponse {
	return ChatStreamResponse{
		ID:           p.id,
		Object:       "chat.completion.chunk",
		Created:      p.created,
		Model:        p.model,
		Choices:      []ChatStreamChoice{{Index: 0, Delta: d, Logprobs: logprobs, FinishReason: finish}},
		Usage:        usage,
		UsageEmitted: p.includeUsage && usage == nil,
	}
}

func (p *chatStreamWriter) open() error {
	if p.routePreamble != "" && !p.opened {
		p.w = &routePreambleWriter{inner: p.w, comment: p.routePreamble, armed: true}
	}
	return p.openWith(p.chunk(ChatDelta{Role: chatabi.RoleAssistant}, nil, nil))
}

func writeChatCompletionStream(p *chatStreamWriter, resp ChatResponse) {
	if err := p.open(); err != nil {
		return
	}
	choice := resp.Choices[0]
	for _, seg := range segmentContent(choice.Message.ReasoningContent) {
		if err := writeSSEData(p.w, p.chunk(ChatDelta{ReasoningContent: seg}, nil, nil)); err != nil {
			return
		}
	}

	if choice.Logprobs != nil && len(choice.Logprobs.Content) > 0 && chatLogprobsMatchContent(choice.Logprobs, choice.Message.Content) {
		for _, tok := range choice.Logprobs.Content {
			lp := &ChatLogprobs{Content: []ChatTokenLogprob{tok}}
			if err := writeSSEData(p.w, p.chunkWithLogprobs(ChatDelta{Content: tok.Token}, lp, nil, nil)); err != nil {
				return
			}
		}
	} else {
		segs := segmentContent(choice.Message.Content)
		if len(segs) > 0 {
			for i, seg := range segs {
				var lp *ChatLogprobs
				if i == 0 {
					lp = choice.Logprobs
				}
				if err := writeSSEData(p.w, p.chunkWithLogprobs(ChatDelta{Content: seg}, lp, nil, nil)); err != nil {
					return
				}
			}
		} else if choice.Logprobs != nil {
			if err := writeSSEData(p.w, p.chunkWithLogprobs(ChatDelta{}, choice.Logprobs, nil, nil)); err != nil {
				return
			}
		}
	}

	if calls := streamToolCalls(choice.Message.ToolCalls); len(calls) > 0 {
		if err := writeSSEData(p.w, p.chunk(ChatDelta{ToolCalls: calls}, nil, nil)); err != nil {
			return
		}
	}

	finish := choice.FinishReason
	final := p.chunk(ChatDelta{}, &finish, nil)
	final.Trantor = resp.Trantor
	// Upstream timings ride the terminal chunk, matching streamChatLive.
	if !p.includeUsage {
		final.Timings = resp.Timings
	}
	if err := writeSSEData(p.w, final); err != nil {
		return
	}
	if p.includeUsage {
		usage := resp.Usage
		usageChunk := usageOnlyChunk(p.id, p.model, p.created, &usage)
		usageChunk.Timings = resp.Timings
		if err := writeSSEData(p.w, usageChunk); err != nil {
			return
		}
	}
	writeSSEDone(p.w, p.flusher)
	p.liveIntegrity.ObserveChatTurn(p.sessionID, "openai_chat_completions", finish, choice.Message.Content, choice.Message.ToolCalls)
}

func chatLogprobsMatchContent(lp *ChatLogprobs, content string) bool {
	var b strings.Builder
	for _, tok := range lp.Content {
		b.WriteString(tok.Token)
	}
	return b.String() == content
}
