package chatabi

import (
	"bytes"
	"encoding/json"
	"strings"

	"firstfoundation.si/trantor/internal/abi"
)

const (
	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool"
	RoleGoal      = "goal"

	visionStartToken = "<|vision_start|>"
	visionEndToken   = "<|vision_end|>"
	imagePadToken    = "<|image_pad|>"
)

type ServiceMode string

type MultimodalMode string

type VisionImageInput struct {
	URL string
}

type NativeBeamSearchParams struct {
	Width         int      `json:"width"`
	LengthPenalty *float64 `json:"length_penalty,omitempty"`
}

type ToolCall struct {
	ID               string `json:"id"`
	Type             string `json:"type"`
	Function         Func   `json:"function"`
	ThoughtSignature string `json:"thought_signature,omitempty"`
}

type Func struct {
	Name      string `json:"name"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments"`
}

func (f *Func) UnmarshalJSON(raw []byte) error {
	var aux struct {
		Name      string          `json:"name"`
		Namespace string          `json:"namespace,omitempty"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(raw, &aux); err != nil {
		return err
	}
	f.Name = aux.Name
	f.Namespace = aux.Namespace
	f.Arguments = ""
	arg := bytes.TrimSpace(aux.Arguments)
	if len(arg) == 0 || bytes.Equal(arg, []byte("null")) {
		return nil
	}
	if arg[0] == '"' {
		var s string
		if err := json.Unmarshal(arg, &s); err != nil {
			return err
		}
		f.Arguments = s
		return nil
	}
	f.Arguments = string(arg)
	return nil
}

type CacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

type Message struct {
	ContentWasStructured bool               `json:"-"`
	VisionPrompt         string             `json:"-"`
	VisionImages         []VisionImageInput `json:"-"`

	Role                  string          `json:"role"`
	Content               string          `json:"content,omitempty"`
	ToolCalls             []ToolCall      `json:"tool_calls,omitzero"`
	FunctionCall          *Func           `json:"function_call,omitempty"`
	ToolCallID            string          `json:"tool_call_id,omitempty"`
	Name                  string          `json:"name,omitempty"`
	ToolResultIsError     bool            `json:"tool_result_is_error,omitempty"`
	Witness               string          `json:"trantor_witness,omitempty"`
	RefutesWitness        string          `json:"trantor_refutes_witness,omitempty"`
	Thinking              string          `json:"thinking,omitempty"`
	ThinkingSignature     string          `json:"thinking_signature,omitempty"`
	RedactedThinking      []string        `json:"redacted_thinking,omitempty"`
	ReasoningContent      string          `json:"reasoning_content,omitempty"`
	CacheControl          *CacheControl   `json:"cache_control,omitempty"`
	ResponsesRawInput     json.RawMessage `json:"-"`
	ResponsesCustomOutput bool            `json:"-"`
}

func (m *Message) UnmarshalJSON(raw []byte) error {
	var aux struct {
		Role              string          `json:"role"`
		Content           json.RawMessage `json:"content"`
		ContentBlocks     json.RawMessage `json:"content_blocks"`
		ToolCalls         []ToolCall      `json:"tool_calls,omitempty"`
		FunctionCall      *Func           `json:"function_call,omitempty"`
		ToolCallID        string          `json:"tool_call_id,omitempty"`
		Name              string          `json:"name,omitempty"`
		ToolResultIsError bool            `json:"tool_result_is_error,omitempty"`
		Thinking          string          `json:"thinking,omitempty"`
		ThinkingSignature string          `json:"thinking_signature,omitempty"`
		RedactedThinking  []string        `json:"redacted_thinking,omitempty"`
		ReasoningContent  string          `json:"reasoning_content,omitempty"`
		CacheControl      *CacheControl   `json:"cache_control,omitempty"`
	}
	if err := json.Unmarshal(raw, &aux); err != nil {
		return err
	}
	content, err := contentText(aux.Content)
	if err != nil {
		return err
	}
	rawContent := bytes.TrimSpace(aux.Content)
	blocks := bytes.TrimSpace(aux.ContentBlocks)
	m.ContentWasStructured = (len(rawContent) > 0 && rawContent[0] != '"' && !bytes.Equal(rawContent, []byte("null"))) ||
		(len(blocks) > 0 && !bytes.Equal(blocks, []byte("null")))
	m.VisionPrompt, m.VisionImages = visionContent(aux.Content)
	m.Role = aux.Role
	m.Content = content
	m.ToolCalls = aux.ToolCalls
	m.FunctionCall = aux.FunctionCall
	m.ToolCallID = aux.ToolCallID
	m.Name = aux.Name
	m.ToolResultIsError = aux.ToolResultIsError
	m.Thinking = aux.Thinking
	m.ThinkingSignature = aux.ThinkingSignature
	m.RedactedThinking = aux.RedactedThinking
	m.ReasoningContent = aux.ReasoningContent
	m.CacheControl = aux.CacheControl
	return nil
}

func trimmedTextScalar(raw json.RawMessage) (rest json.RawMessage, s string, done bool, err error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return raw, "", true, nil
	}
	if raw[0] == '"' {
		if e := json.Unmarshal(raw, &s); e != nil {
			return raw, "", true, e
		}
		return raw, s, true, nil
	}
	return raw, "", false, nil
}

func contentText(raw json.RawMessage) (string, error) {
	raw, s, done, err := trimmedTextScalar(raw)
	if done {
		return s, err
	}
	if raw[0] == '[' {
		var parts []json.RawMessage
		if err := json.Unmarshal(raw, &parts); err != nil {
			return "", err
		}
		texts := make([]string, 0, len(parts))
		for _, part := range parts {
			text, err := contentPartText(part)
			if err != nil {
				return "", err
			}
			if text != "" {
				texts = append(texts, text)
			}
		}
		return strings.Join(texts, "\n"), nil
	}
	return string(raw), nil
}

func contentPartText(raw json.RawMessage) (string, error) {
	raw, s, done, err := trimmedTextScalar(raw)
	if done {
		return s, err
	}
	var part struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(raw, &part); err != nil {
		return "", err
	}
	if part.Text != "" {
		return part.Text, nil
	}
	return part.Content, nil
}

func visionContent(raw json.RawMessage) (string, []VisionImageInput) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '[' {
		return "", nil
	}
	var parts []json.RawMessage
	if json.Unmarshal(raw, &parts) != nil {
		return "", nil
	}
	var rendered []string
	var images []VisionImageInput
	for _, rawPart := range parts {
		var part struct {
			Type     string          `json:"type"`
			ImageURL json.RawMessage `json:"image_url"`
		}
		if json.Unmarshal(rawPart, &part) != nil {
			continue
		}
		if part.Type == "image_url" {
			images = append(images, VisionImageInput{URL: imageURLValue(part.ImageURL)})
			rendered = append(rendered, visionStartToken+imagePadToken+visionEndToken)
			continue
		}
		if text, err := contentPartText(rawPart); err == nil && text != "" {
			rendered = append(rendered, text)
		}
	}
	if len(images) == 0 {
		return "", nil
	}
	return strings.Join(rendered, "\n"), images
}

func imageURLValue(raw json.RawMessage) string {
	var direct string
	if json.Unmarshal(raw, &direct) == nil {
		return direct
	}
	var object struct {
		URL string `json:"url"`
	}
	_ = json.Unmarshal(raw, &object)
	return object.URL
}

type ToolDef struct {
	Type          string          `json:"type"`
	Function      ToolDefFunction `json:"function"`
	ResponsesWire json.RawMessage `json:"-"`
}

type ToolDefFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
	Strict      *bool           `json:"strict,omitempty"`
}

func (f *ToolDefFunction) UnmarshalJSON(b []byte) error {
	var aux struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
		Strict      json.RawMessage `json:"strict"`
	}
	if err := json.Unmarshal(b, &aux); err != nil {
		return err
	}
	f.Name = aux.Name
	f.Description = aux.Description
	f.Parameters = aux.Parameters
	var v any
	if len(aux.Strict) > 0 && json.Unmarshal(aux.Strict, &v) == nil {
		if marked, ok := v.(bool); ok {
			mark := marked
			f.Strict = &mark
		}
	}
	return nil
}

func AutoWantsGrammar(tools []ToolDef) bool {
	for _, td := range tools {
		if f := td.Function.Strict; f != nil && *f {
			return true
		}
	}
	return false
}

type SampleParams struct {
	NativeBeamSearch           *NativeBeamSearchParams
	ServiceTier                ServiceMode
	MultimodalMode             MultimodalMode
	NativeVisionEncodeOnly     bool
	Model                      string
	MaxTokens                  *int
	Temperature                *float64
	TopP                       *float64
	TopK                       *int
	Seed                       *int64
	Stop                       []string
	InheritUpstreamTemperature bool
	ResponseFormat             json.RawMessage
	ToolChoice                 json.RawMessage
	LogitBias                  map[int]float64
	FrequencyPenalty           *float64
	PresencePenalty            *float64
	ChatWireTopK               bool
	MinP                       *float64
	ChatTemplateKwargs         json.RawMessage
	SpeculativeNMax            *int
	Loops                      int
	NativeInferenceReceipt     bool
	DecodeTrace                bool
	NativeDecodeTokenIDs       bool
	NativeDecodeTopLogprobs    int
	DecodeTokenObserver        func(tokenPiece, rawText string)
	CompactHistoryBudget       *int
	ElideStaleReads            *bool
	DeferColdTools             *bool
	OversizePagingSuppressed   string
	PerTokenStream             *bool
	GuidedDecode               map[string]json.RawMessage
	RawRequestBody             []byte
	UpstreamAPIKey             string
	UpstreamBeta               string
	ReasoningEffort            string
	ThinkingBudget             *int
	RawPrompt                  bool
	MaxAttempts                int
}

type SampleOpt func(*SampleParams)

func cloneIntPtr(p *int) *int {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneInt64Ptr(p *int64) *int64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneFloat64Ptr(p *float64) *float64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneBoolPtr(p *bool) *bool {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneRawJSON(raw json.RawMessage) json.RawMessage {
	if raw == nil {
		return nil
	}
	return append(json.RawMessage(nil), raw...)
}

func (sp SampleParams) Clone() SampleParams {
	out := sp
	if sp.NativeBeamSearch != nil {
		cp := *sp.NativeBeamSearch
		out.NativeBeamSearch = &cp
	}
	out.MaxTokens = cloneIntPtr(sp.MaxTokens)
	out.Temperature = cloneFloat64Ptr(sp.Temperature)
	out.TopP = cloneFloat64Ptr(sp.TopP)
	out.TopK = cloneIntPtr(sp.TopK)
	out.Seed = cloneInt64Ptr(sp.Seed)
	if sp.Stop != nil {
		out.Stop = append([]string(nil), sp.Stop...)
	}
	out.ResponseFormat = cloneRawJSON(sp.ResponseFormat)
	out.ToolChoice = cloneRawJSON(sp.ToolChoice)
	if sp.LogitBias != nil {
		out.LogitBias = make(map[int]float64, len(sp.LogitBias))
		for k, v := range sp.LogitBias {
			out.LogitBias[k] = v
		}
	}
	out.FrequencyPenalty = cloneFloat64Ptr(sp.FrequencyPenalty)
	out.PresencePenalty = cloneFloat64Ptr(sp.PresencePenalty)
	out.MinP = cloneFloat64Ptr(sp.MinP)
	out.ChatTemplateKwargs = cloneRawJSON(sp.ChatTemplateKwargs)
	out.SpeculativeNMax = cloneIntPtr(sp.SpeculativeNMax)
	out.CompactHistoryBudget = cloneIntPtr(sp.CompactHistoryBudget)
	out.ElideStaleReads = cloneBoolPtr(sp.ElideStaleReads)
	out.DeferColdTools = cloneBoolPtr(sp.DeferColdTools)
	out.PerTokenStream = cloneBoolPtr(sp.PerTokenStream)
	if sp.GuidedDecode != nil {
		out.GuidedDecode = make(map[string]json.RawMessage, len(sp.GuidedDecode))
		for k, v := range sp.GuidedDecode {
			out.GuidedDecode[k] = cloneRawJSON(v)
		}
	}
	if sp.RawRequestBody != nil {
		out.RawRequestBody = append([]byte(nil), sp.RawRequestBody...)
	}
	out.ThinkingBudget = cloneIntPtr(sp.ThinkingBudget)
	return out
}

type ToolCallDropView interface {
	ToolCallDropReason() abi.ReasonCode
	CompletionTokenCount() int
}
