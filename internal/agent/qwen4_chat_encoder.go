package agent

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

const (
	Qwen4IMStart   = "<|im_start|>"
	Qwen4IMEnd     = "<|im_end|>"
	Qwen4ToolCallO = "<tool_call>"
	Qwen4ToolCallC = "</tool_call>"
	Qwen4ThinkO    = "<think>"
	Qwen4ThinkC    = "</think>"
	Qwen4IgnoreIdx = -100
)

var Qwen4SupportedReasoningEfforts = []string{"xhigh", "high", "low", "off"}

type Qwen4EncodeSegment struct {
	Text         string
	AllowSpecial bool
	Trainable    bool
	Tag          string
}

type Qwen4TokenizerProtocol interface {
	TokenizeSegment(text string, allowSpecial bool) ([]int, error)
	Decode(tokenIDs []int) (string, error)
}

type Qwen4EncodeOptions struct {
	AddGenerationPrompt bool
	EnableThinking      *bool
	ReasoningEffort     string
	PreserveThinking    *bool
}

type Qwen4ChatEncoder struct {
	StrictArguments    bool
	ReorderToolResults bool
}

func NewQwen4ChatEncoder() *Qwen4ChatEncoder {
	return &Qwen4ChatEncoder{
		StrictArguments:    true,
		ReorderToolResults: true,
	}
}

func NormalizeQwen4ThinkingControls(enableThinking *bool, reasoningEffort string) (string, error) {
	effort := strings.TrimSpace(reasoningEffort)
	if effort != "" {
		valid := false
		for _, allowed := range Qwen4SupportedReasoningEfforts {
			if effort == allowed {
				valid = true
				break
			}
		}
		if !valid {
			return "", fmt.Errorf("qwen4 chat: unsupported reasoning_effort %q", reasoningEffort)
		}
	}
	if enableThinking == nil {
		if effort == "" {
			return "high", nil
		}
		return effort, nil
	}
	if !*enableThinking {
		if effort == "" || effort == "off" {
			return "off", nil
		}
		return "", fmt.Errorf("qwen4 chat: conflict thinking settings enable_thinking=false reasoning_effort=%q", effort)
	}
	if effort == "" {
		return "high", nil
	}
	if effort == "off" {
		return "", fmt.Errorf("qwen4 chat: conflict thinking settings enable_thinking=true reasoning_effort=%q", effort)
	}
	return effort, nil
}

func Qwen4ReasoningInstruction(effort string) string {
	return fmt.Sprintf("Reasoning effort is set to %s.", effort)
}

func (e *Qwen4ChatEncoder) NormalizeMessages(messages []Message, preserveThinking bool) ([]Message, error) {
	msgs := make([]Message, len(messages))
	copy(msgs, messages)
	for i := range msgs {
		if msgs[i].Role == "developer" {
			msgs[i].Role = RoleSystem
		}
		switch msgs[i].Role {
		case RoleSystem, RoleUser, RoleAssistant, RoleTool:
		default:
			return nil, fmt.Errorf("qwen4 chat: unsupported message role %q", msgs[i].Role)
		}
		if msgs[i].ReasoningContent == "" && msgs[i].Thinking != "" {
			msgs[i].ReasoningContent = msgs[i].Thinking
		}
	}
	if !preserveThinking {
		lastUser := -1
		for i := len(msgs) - 1; i >= 0; i-- {
			if msgs[i].Role == RoleUser {
				lastUser = i
				break
			}
		}
		for i := range msgs {
			if i < lastUser && msgs[i].Role == RoleAssistant {
				msgs[i].ReasoningContent = ""
			}
		}
	}
	if e.ReorderToolResults {
		msgs = qwen4ReorderToolResults(msgs)
	}
	return msgs, nil
}

func qwen4ReorderToolResults(messages []Message) []Message {
	type idMatch struct {
		pos  int
		name string
	}
	out := make([]Message, 0, len(messages))
	idIndex := map[string]idMatch{}
	i := 0
	for i < len(messages) {
		m := messages[i]
		if m.Role == RoleAssistant {
			idIndex = map[string]idMatch{}
			for pos, tc := range m.ToolCalls {
				if tc.ID == "" {
					continue
				}
				if _, dup := idIndex[tc.ID]; !dup {
					idIndex[tc.ID] = idMatch{pos: pos + 1, name: tc.Function.Name}
				}
			}
			out = append(out, m)
			i++
			continue
		}
		if m.Role != RoleTool {
			out = append(out, m)
			i++
			continue
		}
		type item struct {
			pos  int
			off  int
			msg  Message
			name string
		}
		var run []item
		unresolved := false
		for off := 0; i < len(messages) && messages[i].Role == RoleTool; off++ {
			tm := messages[i]
			matched, ok := idIndex[tm.ToolCallID]
			if !ok {
				unresolved = true
				run = append(run, item{off: off, msg: tm})
			} else {
				run = append(run, item{pos: matched.pos, off: off, msg: tm, name: matched.name})
			}
			i++
		}
		if unresolved {
			for _, it := range run {
				out = append(out, it.msg)
			}
			continue
		}
		sort.SliceStable(run, func(a, b int) bool {
			if run[a].pos == run[b].pos {
				return run[a].off < run[b].off
			}
			return run[a].pos < run[b].pos
		})
		for _, it := range run {
			resolved := it.msg
			if it.name != "" && resolved.Name != "" {
				resolved.Name = it.name
			}
			out = append(out, resolved)
		}
	}
	return out
}

func (e *Qwen4ChatEncoder) Encode(messages []Message, tools []ToolDef, opts Qwen4EncodeOptions) ([]Qwen4EncodeSegment, error) {
	effort, err := NormalizeQwen4ThinkingControls(opts.EnableThinking, opts.ReasoningEffort)
	if err != nil {
		return nil, err
	}
	preserve := true
	if opts.PreserveThinking != nil {
		preserve = *opts.PreserveThinking
	}
	msgs, err := e.NormalizeMessages(messages, preserve)
	if err != nil {
		return nil, err
	}
	msgs = append([]Message{{Role: RoleSystem, Content: Qwen4ReasoningInstruction(effort)}}, msgs...)
	toolsTarget := -1
	if len(tools) > 0 {
		if len(msgs) > 0 && msgs[0].Role == RoleSystem {
			toolsTarget = 0
		} else {
			msgs = append([]Message{{Role: RoleSystem, Content: ""}}, msgs...)
			toolsTarget = 0
		}
	}
	var segs []Qwen4EncodeSegment
	sp := func(text, tag string, trainable bool) {
		if text == "" {
			return
		}
		segs = append(segs, Qwen4EncodeSegment{Text: text, AllowSpecial: true, Trainable: trainable, Tag: tag})
	}
	dt := func(text, tag string, trainable bool) {
		if text == "" {
			return
		}
		segs = append(segs, Qwen4EncodeSegment{Text: text, AllowSpecial: false, Trainable: trainable, Tag: tag})
	}
	for i, m := range msgs {
		switch m.Role {
		case RoleSystem:
			sp(Qwen4IMStart+"system\n", "sys/role", false)
			dt(m.Content, "sys/content", false)
			if i == toolsTarget && len(tools) > 0 {
				if m.Content != "" {
					sp("\n\n", "sys/sep", false)
				}
				if err := qwen4RenderToolsBlock(&segs, tools); err != nil {
					return nil, err
				}
			}
			sp(Qwen4IMEnd+"\n", "sys/role", false)
		case RoleUser:
			sp(Qwen4IMStart+"user\n", "user/role", false)
			dt(m.Content, "user/content", false)
			sp(Qwen4IMEnd+"\n", "user/role", false)
		case RoleTool:
			sp(Qwen4IMStart+"tool\n", "tool/role", false)
			dt(m.Content, "tool/content", false)
			sp("\n"+Qwen4IMEnd+"\n", "tool/role", false)
		case RoleAssistant:
			sp(Qwen4IMStart+"assistant\n", "asst/role", false)
			reasoning := strings.TrimSpace(m.ReasoningContent)
			sp(Qwen4ThinkO, "asst/think", false)
			dt(reasoning, "asst/think", true)
			sp(Qwen4ThinkC, "asst/think", !(effort == "off" && reasoning == ""))
			content := strings.TrimSpace(m.Content)
			dt(content, "asst/content", true)
			for _, tc := range m.ToolCalls {
				tcSegs, err := e.toolCallSegments(tc)
				if err != nil {
					return nil, err
				}
				segs = append(segs, tcSegs...)
			}
			sp(Qwen4IMEnd, "asst/role", true)
			sp("\n", "asst/role", false)
		}
	}
	if opts.AddGenerationPrompt {
		sp(Qwen4IMStart+"assistant\n", "gen", false)
		sp(Qwen4ThinkO, "gen", false)
		if effort == "off" {
			sp(Qwen4ThinkC, "gen", false)
		}
	}
	return segs, nil
}

func (e *Qwen4ChatEncoder) RenderString(messages []Message, tools []ToolDef, opts Qwen4EncodeOptions) (string, error) {
	segs, err := e.Encode(messages, tools, opts)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	for _, s := range segs {
		b.WriteString(s.Text)
	}
	return b.String(), nil
}

func qwen4RenderToolsBlock(segs *[]Qwen4EncodeSegment, tools []ToolDef) error {
	*segs = append(*segs, Qwen4EncodeSegment{
		Text:         "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
		AllowSpecial: true,
		Tag:          "tools/prose",
	})
	for _, t := range tools {
		var buf bytes.Buffer
		enc := json.NewEncoder(&buf)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(t); err != nil {
			return err
		}
		raw := strings.TrimSuffix(buf.String(), "\n")
		*segs = append(*segs,
			Qwen4EncodeSegment{Text: raw, AllowSpecial: false, Tag: "tools/schema"},
			Qwen4EncodeSegment{Text: "\n", AllowSpecial: true, Tag: "tools/sep"},
		)
	}
	*segs = append(*segs,
		Qwen4EncodeSegment{
			Text:         "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
			AllowSpecial: true,
			Tag:          "tools/prose2",
		},
		Qwen4EncodeSegment{Text: Qwen4ToolCallO + "\n", AllowSpecial: true, Tag: "tools/ex"},
		Qwen4EncodeSegment{
			Text:         "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
			AllowSpecial: false,
			Tag:          "tools/ex",
		},
		Qwen4EncodeSegment{Text: Qwen4ToolCallC, AllowSpecial: true, Tag: "tools/ex"},
	)
	return nil
}

type qwen4ArgPair struct {
	key string
	val string
}

func (e *Qwen4ChatEncoder) normalizeArguments(raw string) ([]qwen4ArgPair, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, nil
	}
	dec := json.NewDecoder(strings.NewReader(s))
	tok, err := dec.Token()
	if err != nil {
		if e.StrictArguments {
			return nil, fmt.Errorf("qwen4 chat: invalid tool arguments JSON: %w", err)
		}
		return []qwen4ArgPair{{key: "", val: raw}}, nil
	}
	delim, ok := tok.(json.Delim)
	if !ok || delim != '{' {
		if e.StrictArguments {
			return nil, fmt.Errorf("qwen4 chat: expected JSON object for tool arguments")
		}
		return []qwen4ArgPair{{key: "", val: raw}}, nil
	}
	var pairs []qwen4ArgPair
	for dec.More() {
		ktok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := ktok.(string)
		if !ok {
			return nil, fmt.Errorf("qwen4 chat: expected string argument key")
		}
		var valRaw json.RawMessage
		if err := dec.Decode(&valRaw); err != nil {
			return nil, err
		}
		var asStr string
		if err := json.Unmarshal(valRaw, &asStr); err == nil {
			pairs = append(pairs, qwen4ArgPair{key: key, val: asStr})
		} else {
			pairs = append(pairs, qwen4ArgPair{key: key, val: string(bytes.TrimSpace(valRaw))})
		}
	}
	return pairs, nil
}

func (e *Qwen4ChatEncoder) toolCallSegments(tc ToolCall) ([]Qwen4EncodeSegment, error) {
	pairs, err := e.normalizeArguments(tc.Function.Arguments)
	if err != nil {
		return nil, err
	}
	var body strings.Builder
	body.WriteString("<function=")
	body.WriteString(tc.Function.Name)
	body.WriteString(">\n")
	for _, kv := range pairs {
		body.WriteString("<parameter=")
		body.WriteString(kv.key)
		body.WriteString(">\n")
		body.WriteString(kv.val)
		body.WriteString("\n</parameter>\n")
	}
	body.WriteString("</function>\n")
	return []Qwen4EncodeSegment{
		{Text: Qwen4ToolCallO + "\n", AllowSpecial: true, Trainable: true, Tag: "tc/open"},
		{Text: body.String(), AllowSpecial: false, Trainable: true, Tag: "tc/body"},
		{Text: Qwen4ToolCallC, AllowSpecial: true, Trainable: true, Tag: "tc/close"},
	}, nil
}

type Qwen4ParsedToolCall struct {
	Name      string
	Arguments map[string]any
}

type Qwen4ParsedAssistantResponse struct {
	ReasoningContent *string
	Content          *string
	ToolCalls        []Qwen4ParsedToolCall
}

var (
	qwen4ToolCallRE = regexp.MustCompile(`(?s)^<tool_call>\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n</tool_call>$`)
	qwen4ParamRE    = regexp.MustCompile(`(?s)(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>`)
)

func ParseQwen4AssistantResponseIDs(tokenIDs []int, tok Qwen4TokenizerProtocol) (Qwen4ParsedAssistantResponse, error) {
	if tok == nil {
		return Qwen4ParsedAssistantResponse{}, fmt.Errorf("qwen4 parse: nil tokenizer")
	}
	tags := []string{Qwen4ThinkO, Qwen4ThinkC, Qwen4ToolCallO, Qwen4ToolCallC, Qwen4IMEnd}
	controls := make(map[string]int, len(tags))
	seen := make(map[int]struct{}, len(tags))
	for _, tag := range tags {
		enc, err := tok.TokenizeSegment(tag, true)
		if err != nil || len(enc) != 1 {
			return Qwen4ParsedAssistantResponse{}, fmt.Errorf("qwen4 parse: control %q must encode to one ID", tag)
		}
		if _, dup := seen[enc[0]]; dup {
			return Qwen4ParsedAssistantResponse{}, fmt.Errorf("qwen4 parse: duplicate control token ID %d", enc[0])
		}
		seen[enc[0]] = struct{}{}
		controls[tag] = enc[0]
	}
	ids := append([]int(nil), tokenIDs...)
	for i, id := range ids {
		if id == controls[Qwen4IMEnd] {
			ids = ids[:i]
			break
		}
	}
	findControl := func(tag string, start int) (int, error) {
		target := controls[tag]
		for i := start; i < len(ids); i++ {
			if ids[i] == target {
				return i, nil
			}
		}
		return -1, fmt.Errorf("qwen4 parse: incomplete assistant block missing %s", tag)
	}
	var out Qwen4ParsedAssistantResponse
	start := 0
	if len(ids) > 0 && ids[0] == controls[Qwen4ThinkO] {
		closeIdx, err := findControl(Qwen4ThinkC, 1)
		if err != nil {
			return Qwen4ParsedAssistantResponse{}, err
		}
		r, err := tok.Decode(ids[1:closeIdx])
		if err != nil {
			return Qwen4ParsedAssistantResponse{}, err
		}
		out.ReasoningContent = &r
		start = closeIdx + 1
	}
	firstTC := len(ids)
	for i := start; i < len(ids); i++ {
		if ids[i] == controls[Qwen4ToolCallO] {
			firstTC = i
			break
		}
	}
	prefix, err := tok.Decode(ids[start:firstTC])
	if err != nil {
		return Qwen4ParsedAssistantResponse{}, err
	}
	if prefix != "" {
		out.Content = &prefix
	}
	pos := firstTC
	for pos < len(ids) {
		closeIdx, err := findControl(Qwen4ToolCallC, pos+1)
		if err != nil {
			return Qwen4ParsedAssistantResponse{}, err
		}
		inner, err := tok.Decode(ids[pos+1 : closeIdx])
		if err != nil {
			return Qwen4ParsedAssistantResponse{}, err
		}
		m := qwen4ToolCallRE.FindStringSubmatch(Qwen4ToolCallO + inner + Qwen4ToolCallC)
		if len(m) != 3 {
			return Qwen4ParsedAssistantResponse{}, fmt.Errorf("qwen4 parse: invalid tool-call markup")
		}
		args := map[string]any{}
		for _, pm := range qwen4ParamRE.FindAllStringSubmatch(m[2], -1) {
			if len(pm) != 3 {
				continue
			}
			var decoded any
			if err := json.Unmarshal([]byte(pm[2]), &decoded); err == nil {
				args[pm[1]] = decoded
			} else {
				args[pm[1]] = pm[2]
			}
		}
		out.ToolCalls = append(out.ToolCalls, Qwen4ParsedToolCall{Name: m[1], Arguments: args})
		next := len(ids)
		for i := closeIdx + 1; i < len(ids); i++ {
			if ids[i] == controls[Qwen4ToolCallO] {
				next = i
				break
			}
		}
		pos = next
	}
	return out, nil
}

func renderQwen4MoeChatMLRequest(messages []Message, tools []ToolDef, sp ...SampleParams) string {
	effort := ""
	if len(sp) > 0 {
		raw := strings.ToLower(strings.TrimSpace(sp[0].ReasoningEffort))
		switch raw {
		case "xhigh", "high", "low", "off":
			effort = raw
		case "none":
			effort = "off"
		case "medium", "balanced":
			effort = "low"
		}
	}
	enc := NewQwen4ChatEncoder()
	enc.StrictArguments = false
	rendered, err := enc.RenderString(messages, tools, Qwen4EncodeOptions{
		AddGenerationPrompt: true,
		ReasoningEffort:     effort,
	})
	if err != nil {
		return renderChatMLTools(messages, tools)
	}
	return rendered
}
