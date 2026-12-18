package gateway

import (
	"encoding/json"
	"strings"

	"firstfoundation.si/trantor/internal/chatabi"
)

type ToolDialect int

const (
	DialectBare ToolDialect = iota
	DialectClaudeMCPCanonical
	DialectClaudeMCP
	DialectOpenAIFunc
	DialectOpenCode
	DialectColonMCP
)

func (d ToolDialect) String() string {
	switch d {
	case DialectClaudeMCPCanonical:
		return "claude_mcp_canonical"
	case DialectClaudeMCP:
		return "claude_mcp"
	case DialectOpenAIFunc:
		return "openai_func"
	case DialectOpenCode:
		return "opencode"
	case DialectColonMCP:
		return "colon_mcp"
	default:
		return "bare"
	}
}

var knownCanonicalTools = map[string]bool{
	"trantor_context_restore": true,
	"trantor_context_spans":   true,
	"trantor_context_value":   true,
	"trantor_resume_history":  true,
	"trantor_lease_view":      true,
	"trantor_lease_acquire":   true,
	"trantor_lease_renew":     true,
	"trantor_lease_release":   true,
	"trantor_read":            true,
	"trantor_syscall":         true,
	"trantor_adjudicate":      true,
	"trantor_admit":           true,
	"trantor_changes":         true,
	"trantor_revoke":          true,
	"trantor_session_reset":   true,
	"trantor_context_change":  true,
	"trantor_memory_drivers":  true,
	"trantor_memory_explain":  true,
	"trantor_memory_run":      true,
	"trantor_tools_search":    true,
	"trantor_feature_query":   true,
	"trantor_capabilities":    true,
	"trantor_arch_check":      true,
	"trantor_index":           true,
	"trantor_unlease":         true,
	"trantor_translate":       true,
	"trantor_lattice_search":  true,
	"trantor_index_graph":     true,
	"exec_command":        true,
	"read_file":           true,
	"write_file":          true,
	"edit_file":           true,
	"apply_patch":         true,
	"view_file":           true,
	"run_test":            true,
	"dos_verify":          true,
}

func init() {
	for _, td := range toolDescriptors() {
		if name, ok := td["name"].(string); ok && name != "" {
			knownCanonicalTools[name] = true
		}
	}
}

func NormalizeToolDialect(wireName string) (canonical string, server string, dialect ToolDialect) {
	wireName = strings.TrimSpace(wireName)
	if wireName == "" {
		return "", "", DialectBare
	}

	// 1. OpenAI / Codex prefix: "functions.<tool>"
	if strings.HasPrefix(wireName, "functions.") {
		canonical = strings.TrimPrefix(wireName, "functions.")
		return canonical, "", DialectOpenAIFunc
	}

	// 2. Claude Code MCP canonical guard prefix: "mcp__trantor_guard__<tool>"
	if strings.HasPrefix(wireName, "mcp__trantor_guard__") {
		canonical = strings.TrimPrefix(wireName, "mcp__trantor_guard__")
		return canonical, "trantor_guard", DialectClaudeMCPCanonical
	}
	if strings.HasPrefix(wireName, "mcp__trantor_gateway__") {
		canonical = strings.TrimPrefix(wireName, "mcp__trantor_gateway__")
		return canonical, "trantor_gateway", DialectClaudeMCPCanonical
	}
	if strings.HasPrefix(wireName, "mcp__trantor_guard__") {
		canonical = strings.TrimPrefix(wireName, "mcp__trantor_guard__")
		return canonical, "trantor_guard", DialectClaudeMCPCanonical
	}
	if strings.HasPrefix(wireName, "mcp__trantor__") {
		canonical = strings.TrimPrefix(wireName, "mcp__trantor__")
		return canonical, "trantor", DialectClaudeMCP
	}

	// 3. Claude Code MCP generic prefix: "mcp__<server>__<tool>"
	if strings.HasPrefix(wireName, "mcp__") {
		rest := strings.TrimPrefix(wireName, "mcp__")
		if idx := strings.Index(rest, "__"); idx > 0 && idx+2 < len(rest) {
			server = rest[:idx]
			canonical = rest[idx+2:]
			if server == "trantor_guard" {
				return canonical, server, DialectClaudeMCPCanonical
			}
			return canonical, server, DialectClaudeMCP
		}
	}

	// 4. Colon MCP prefix: "mcp:<server>:<tool>"
	if strings.HasPrefix(wireName, "mcp:") {
		rest := strings.TrimPrefix(wireName, "mcp:")
		if idx := strings.Index(rest, ":"); idx > 0 && idx+1 < len(rest) {
			server = rest[:idx]
			canonical = rest[idx+1:]
			return canonical, server, DialectColonMCP
		}
	}

	// 5. OpenCode double trantor prefix: "trantor_trantor_<tool>"
	if strings.HasPrefix(wireName, "trantor_trantor_") {
		canonical = strings.TrimPrefix(wireName, "trantor_")
		return canonical, "trantor", DialectOpenCode
	}
	if strings.HasPrefix(wireName, "trantor_trantor_") {
		canonical = strings.TrimPrefix(wireName, "trantor_")
		return canonical, "trantor", DialectOpenCode
	}

	// 6. If already recognized as a known canonical bare tool, return as Bare.
	if knownCanonicalTools[wireName] {
		return wireName, "", DialectBare
	}

	// 7. OpenCode double server prefix: "<server>_<server>_<tool>"
	if idx1 := strings.Index(wireName, "_"); idx1 > 0 {
		srvName := wireName[:idx1]
		rest := wireName[idx1+1:]
		if strings.HasPrefix(rest, srvName+"_") {
			return rest, srvName, DialectOpenCode
		}
	}

	for k := range knownCanonicalTools {
		suffix := "_" + k
		if strings.HasSuffix(wireName, suffix) {
			server = strings.TrimSuffix(wireName, suffix)
			if server != "" && !isExcludedServerPrefix(server) {
				return k, server, DialectOpenCode
			}
		}
	}

	return wireName, "", DialectBare
}

func isExcludedServerPrefix(prefix string) bool {
	switch prefix {
	case "allow", "deny", "selfmod", "transform", "witness":
		return true
	default:
		return false
	}
}

// NormalizeToolName strips namespace and dialect prefixes, returning the canonical tool name.
func NormalizeToolName(wireName string) string {
	canonical, _, _ := NormalizeToolDialect(wireName)
	if canonical == "" {
		return strings.TrimSpace(wireName)
	}
	return canonical
}

// FormatToolDialect formats a canonical tool name according to the target ToolDialect.
func FormatToolDialect(canonical string, dialect ToolDialect) string {
	canonical = strings.TrimSpace(canonical)
	if canonical == "" {
		return ""
	}
	switch dialect {
	case DialectClaudeMCPCanonical:
		return "mcp__trantor_guard__" + canonical
	case DialectClaudeMCP:
		return "mcp__trantor__" + canonical
	case DialectOpenAIFunc:
		return "functions." + canonical
	case DialectOpenCode:
		return "trantor_" + canonical
	case DialectColonMCP:
		return "mcp:trantor:" + canonical
	default:
		return canonical
	}
}

// DetectToolDialectFromNames determines the predominant tool dialect from a slice of tool names.
func DetectToolDialectFromNames(names []string) ToolDialect {
	for _, name := range names {
		name = strings.TrimSpace(name)
		if strings.HasPrefix(name, "mcp__trantor_guard__") {
			return DialectClaudeMCPCanonical
		}
	}
	for _, name := range names {
		name = strings.TrimSpace(name)
		if strings.HasPrefix(name, "mcp__") {
			return DialectClaudeMCP
		}
	}
	for _, name := range names {
		name = strings.TrimSpace(name)
		if strings.HasPrefix(name, "mcp:") {
			return DialectColonMCP
		}
	}
	for _, name := range names {
		name = strings.TrimSpace(name)
		if strings.HasPrefix(name, "functions.") {
			return DialectOpenAIFunc
		}
	}
	for _, name := range names {
		name = strings.TrimSpace(name)
		if _, _, d := NormalizeToolDialect(name); d == DialectOpenCode {
			return DialectOpenCode
		}
	}
	return DialectBare
}

// DetectToolDialect inspects a slice of chatabi.ToolDef and determines the tool dialect.
func DetectToolDialect(tools []chatabi.ToolDef) ToolDialect {
	names := make([]string, 0, len(tools))
	for _, t := range tools {
		if t.Function.Name != "" {
			names = append(names, t.Function.Name)
		}
	}
	return DetectToolDialectFromNames(names)
}

func messageReferencesRestore(content string) bool {
	return strings.Contains(content, "trantor_context_restore") ||
		strings.Contains(content, "recover original via") ||
		strings.Contains(content, "[trantor: tool output elided") ||
		strings.Contains(content, "trantor_context_restore id=")
}

func messagesReferenceRestore(messages []chatabi.Message) bool {
	for _, m := range messages {
		if messageReferencesRestore(m.Content) {
			return true
		}
		for _, tc := range m.ToolCalls {
			if NormalizeToolName(tc.Function.Name) == "trantor_context_restore" {
				return true
			}
		}
	}
	return false
}

func messagesReferenceSpans(messages []chatabi.Message) bool {
	for _, m := range messages {
		if strings.Contains(m.Content, "trantor_context_spans") {
			return true
		}
		for _, tc := range m.ToolCalls {
			if NormalizeToolName(tc.Function.Name) == "trantor_context_spans" {
				return true
			}
		}
	}
	return false
}

func detectDialectFromMessages(messages []chatabi.Message) ToolDialect {
	for _, m := range messages {
		if strings.Contains(m.Content, "mcp__trantor_guard__") {
			return DialectClaudeMCPCanonical
		}
		if strings.Contains(m.Content, "mcp__") {
			return DialectClaudeMCP
		}
		if strings.Contains(m.Content, "mcp:trantor:") {
			return DialectColonMCP
		}
		if strings.Contains(m.Content, "functions.trantor_context_restore") {
			return DialectOpenAIFunc
		}
		if strings.Contains(m.Content, "trantor_trantor_context_restore") {
			return DialectOpenCode
		}
	}
	return DialectBare
}

func findFloorToolDef(name string) (chatabi.ToolDef, bool) {
	for _, t := range MCPFloorToolDefs() {
		if t.Function.Name == name {
			return t, true
		}
	}
	return chatabi.ToolDef{}, false
}

func SelfHealToolDefs(tools []chatabi.ToolDef, messages []chatabi.Message, forceRestore bool) []chatabi.ToolDef {
	if len(tools) == 0 && !forceRestore {
		return tools
	}
	hasRestore := false
	for _, t := range tools {
		if NormalizeToolName(t.Function.Name) == "trantor_context_restore" {
			hasRestore = true
			break
		}
	}

	needsRestore := forceRestore
	if !needsRestore {
		needsRestore = messagesReferenceRestore(messages)
	}

	dialect := DetectToolDialect(tools)
	if dialect == DialectBare && len(tools) == 0 {
		dialect = detectDialectFromMessages(messages)
	}

	out := append([]chatabi.ToolDef(nil), tools...)

	if !hasRestore && needsRestore {
		toolName := FormatToolDialect("trantor_context_restore", dialect)
		restoreDef, ok := findFloorToolDef("trantor_context_restore")
		if !ok {
			restoreDef = chatabi.ToolDef{
				Type: "function",
				Function: chatabi.ToolDefFunction{
					Name:        toolName,
					Description: "Restore dropped context by content-addressed sha256 id. Returns verbatim stashed bytes plus orientation; optional trace_id defaults to the current guarded session. Read-only and trust-gated.",
					Parameters:  json.RawMessage(`{"type":"object","properties":{"id":{"type":"string","description":"the content-address handle (sha256 hex) a compaction tombstone embedded as id=<hex>, or a recall page digest"},"trace_id":{"type":"string","description":"session trace id; omitted uses the gateway default trace"}},"required":["id"]}`),
				},
			}
		} else {
			restoreDef.Function.Name = toolName
		}
		out = append(out, restoreDef)
	}

	// Self-heal context spans when referenced in messages
	if messagesReferenceSpans(messages) {
		hasSpans := false
		for _, t := range out {
			if NormalizeToolName(t.Function.Name) == "trantor_context_spans" {
				hasSpans = true
				break
			}
		}
		if !hasSpans {
			spansName := FormatToolDialect("trantor_context_spans", dialect)
			spansDef, ok := findFloorToolDef("trantor_context_spans")
			if !ok {
				spansDef = chatabi.ToolDef{
					Type: "function",
					Function: chatabi.ToolDefFunction{
						Name:        spansName,
						Description: "List dropped context spans available to trantor_context_restore. Returns safe metadata (id, excerpt, bytes, evidence edges, suppression, restorable) without content or paging; sealed or tombstoned spans remain listed but not restorable. Optional trace_id defaults to the current guarded session; unknown traces return Count 0.",
						Parameters:  json.RawMessage(`{"type":"object","properties":{"trace_id":{"type":"string","description":"session trace id; omitted uses the gateway default trace"}},"additionalProperties":false}`),
					},
				}
			} else {
				spansDef.Function.Name = spansName
			}
			out = append(out, spansDef)
		}
	}

	return out
}
