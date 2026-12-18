package gateway

import (
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const DefaultMCPServerName = "trantor-gateway"

var fakToTrantorTool = map[string]string{
	"trantor_adjudicate":           "trantor_adjudicate",
	"trantor_syscall":              "trantor_syscall",
	"trantor_read":                 "trantor_read",
	"trantor_tools_search":         "trantor_tools_search",
	"trantor_admit":                "trantor_admit",
	"trantor_changes":              "trantor_changes",
	"trantor_revoke":               "trantor_revoke",
	"trantor_session_reset":        "trantor_session_reset",
	"trantor_context_change":       "trantor_context_change",
	"trantor_memory_drivers":       "trantor_memory_drivers",
	"trantor_memory_explain":       "trantor_memory_explain",
	"trantor_memory_run":           "trantor_memory_run",
	"trantor_feature_query":        "trantor_feature_query",
	"trantor_capabilities":         "trantor_capabilities",
	"trantor_arch_check":           "trantor_arch_check",
	"trantor_hil_probe":            "trantor_hil_probe",
	"trantor_hil_microdose":        "trantor_hil_microdose",
	"trantor_hil_audit_comparison": "trantor_hil_audit_comparison",
	"trantor_context_value":        "trantor_context_value",
	"trantor_context_restore":      "trantor_context_restore",
	"trantor_context_spans":        "trantor_context_spans",
	"trantor_resume_history":       "trantor_resume_history",
	"trantor_trajquery":            "trantor_trajquery",
	"trantor_lease_view":           "trantor_lease_view",
	"trantor_lease_acquire":        "trantor_lease_acquire",
	"trantor_lease_renew":          "trantor_lease_renew",
	"trantor_lease_release":        "trantor_lease_release",
	"trantor_proc_triage":          "trantor_proc_triage",
	"trantor_proc_reap":            "trantor_proc_reap",
	"trantor_remote_maintenance":   "trantor_remote_maintenance",
	"trantor_index":                "trantor_index",
	"trantor_unlease":              "trantor_unlease",
	"trantor_translate":            "trantor_translate",
	"trantor_lattice_search":       "trantor_lattice_search",
	"trantor_index_graph":          "trantor_index_graph",
}

var trantorToFakTool = map[string]string{}

func init() {
	for fakName, trantorName := range fakToTrantorTool {
		trantorToFakTool[trantorName] = fakName
	}
	for _, td := range toolDescriptors() {
		name, _ := td["name"].(string)
		if strings.HasPrefix(name, "trantor_") {
			if _, ok := fakToTrantorTool[name]; !ok {
				alias := "trantor_" + strings.TrimPrefix(name, "trantor_")
				fakToTrantorTool[name] = alias
				trantorToFakTool[alias] = name
			}
		}
	}
	for name := range knownCanonicalTools {
		if strings.HasPrefix(name, "trantor_") {
			if _, ok := fakToTrantorTool[name]; !ok {
				alias := "trantor_" + strings.TrimPrefix(name, "trantor_")
				fakToTrantorTool[name] = alias
				trantorToFakTool[alias] = name
			}
		}
	}
	for _, trantorName := range fakToTrantorTool {
		knownCanonicalTools[trantorName] = true
	}
}

func stripMCPToolPrefixes(name string) string {
	s := strings.TrimSpace(name)
	for _, p := range []string{
		"mcp__trantor_gateway__",
		"mcp__trantor_guard__",
		"mcp__trantor__",
		"mcp__trantor_guard__",
		"mcp__trantor__",
		"functions.",
	} {
		if strings.HasPrefix(s, p) {
			s = strings.TrimPrefix(s, p)
			break
		}
	}
	if strings.HasPrefix(s, "trantor_trantor_") {
		s = strings.TrimPrefix(s, "trantor_")
	} else if strings.HasPrefix(s, "trantor_trantor_") {
		s = strings.TrimPrefix(s, "trantor_")
	}
	return s
}

func gatewayDispatchToolName(name string) string {
	clean := stripMCPToolPrefixes(name)
	if fakName, ok := trantorToFakTool[clean]; ok {
		return fakName
	}
	return clean
}

func gatewayTrantorToolAlias(name string) (string, bool) {
	clean := stripMCPToolPrefixes(name)
	if fakName, ok := trantorToFakTool[clean]; ok {
		return fakToTrantorTool[fakName], true
	}
	alias, ok := fakToTrantorTool[clean]
	return alias, ok
}

func gatewayToolNameAllowed(allow func(string) bool, name string) bool {
	if allow == nil {
		return true
	}
	dispatch := gatewayDispatchToolName(name)
	if dispatch == name {
		return allow(name)
	}
	return allow(dispatch)
}

func resolveMCPToolNamesMode(configured string, getenv func(string) string) string {
	raw := strings.TrimSpace(configured)
	if raw == "" {
		raw = gatewayEnvFirst(getenv, "TRANTOR_MCP_TOOL_NAMES", "TRANTOR_MCP_TOOL_NAMES")
	}
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "trantor":
		return "trantor"
	case "dual":
		return "dual"
	default:
		return "trantor"
	}
}

func applyMCPToolNamesMode(descriptors []map[string]any, mode string) []map[string]any {
	switch mode {
	case "trantor":
		out := make([]map[string]any, 0, len(descriptors))
		for _, td := range descriptors {
			name, _ := td["name"].(string)
			if alias, ok := fakToTrantorTool[name]; ok {
				cloned := maps.Clone(td)
				cloned["name"] = alias
				out = append(out, cloned)
			} else {
				out = append(out, td)
			}
		}
		return out
	case "dual":
		out := make([]map[string]any, 0, len(descriptors)*2)
		out = append(out, descriptors...)
		for _, td := range descriptors {
			name, _ := td["name"].(string)
			if alias, ok := fakToTrantorTool[name]; ok {
				cloned := maps.Clone(td)
				cloned["name"] = alias
				out = append(out, cloned)
			}
		}
		return out
	default:
		return descriptors
	}
}

func gatewayEnvFirst(getenv func(string) string, keys ...string) string {
	if getenv == nil {
		return ""
	}
	for _, k := range keys {
		if v := strings.TrimSpace(getenv(k)); v != "" {
			return v
		}
	}
	return ""
}

func gatewayEnvForFak(getenv func(string) string, fakName string) string {
	if strings.HasPrefix(fakName, "TRANTOR_") {
		return gatewayEnvFirst(getenv, "TRANTOR_"+strings.TrimPrefix(fakName, "TRANTOR_"), fakName)
	}
	return gatewayEnvFirst(getenv, fakName)
}

func gatewayEnvPositiveInt(getenv func(string) string, fakName string, fallback int) int {
	raw := gatewayEnvForFak(getenv, fakName)
	if raw == "" {
		return fallback
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		return fallback
	}
	return n
}

func preferTrantorStateRel(trantorRel, fakRel string) string {
	if _, err := os.Stat(".trantor"); err == nil {
		return trantorRel
	}
	if _, err := os.Stat(filepath.Dir(fakRel)); err == nil {
		return fakRel
	}
	if _, err := os.Stat(".trantor"); err == nil {
		return fakRel
	}
	return trantorRel
}
