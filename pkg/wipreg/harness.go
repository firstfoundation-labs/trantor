package wipreg

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"regexp"
	"runtime"
	"strings"

	"firstfoundation.si/trantor/pkg/machineid"
)

var harnessSlugRE = regexp.MustCompile(`^[a-z][a-z0-9._-]{0,31}$`)

var harnessAliases = map[string]string{
	"claude-code":     "claude",
	"openai-codex":    "codex",
	"oc":              "opencode",
	"open-code":       "opencode",
	"agy":             "antigravity",
	"antigravity-ide": "antigravity",
	"gemini-cli":      "gemini",
}

func NormalizeHarness(raw string) (string, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return "unknown", nil
	}
	if mapped, ok := harnessAliases[s]; ok {
		return mapped, nil
	}
	if !harnessSlugRE.MatchString(s) {
		return "", fmt.Errorf("invalid harness name %q", raw)
	}
	return s, nil
}

func DetectHarness(getenv func(string) string, cwd string) HarnessIdentity {
	if getenv == nil {
		getenv = os.Getenv
	}
	id := HarnessIdentity{
		Kind:      "human",
		SwarmName: strings.TrimSpace(getenv("TRANTOR_SWARM_NAME")),
		SwarmRole: strings.TrimSpace(getenv("TRANTOR_SWARM_ROLE")),
		PID:       os.Getpid(),
	}

	if v := strings.TrimSpace(getenv("ANTIGRAVITY_CONVERSATION_ID")); v != "" {
		id.Kind = "antigravity"
		id.SessionID = v
		id.ConversationURI = "conversation://" + v
		return id
	}
	if v := strings.TrimSpace(getenv("CLAUDE_CODE_SESSION_ID")); v != "" {
		id.Kind = "claude"
		id.SessionID = v
		return id
	}
	for _, key := range []string{"CODEX_THREAD_ID", "CODEX_SESSION_ID"} {
		if v := strings.TrimSpace(getenv(key)); v != "" {
			id.Kind = "codex"
			id.SessionID = v
			return id
		}
	}
	checks := []struct {
		env  string
		kind string
	}{
		{"OPENCODE_SESSION_ID", "opencode"},
		{"PI_SESSION_ID", "pi"},
		{"GEMINI_CLI_SESSION_ID", "gemini"},
		{"CURSOR_SESSION_ID", "cursor"},
		{"WINDSURF_SESSION_ID", "windsurf"},
		{"AIDER_SESSION_ID", "aider"},
	}
	for _, c := range checks {
		if v := strings.TrimSpace(getenv(c.env)); v != "" {
			id.Kind = c.kind
			id.SessionID = v
			return id
		}
	}
	if v := strings.TrimSpace(getenv("TRANTOR_SESSION_ID")); v != "" {
		kind := "trantor"
		if raw := strings.TrimSpace(getenv("TRANTOR_HARNESS")); raw != "" {
			if norm, err := NormalizeHarness(raw); err == nil && norm != "unknown" {
				kind = norm
			}
		}
		id.Kind = kind
		id.SessionID = v
		return id
	}
	_ = cwd
	return id
}

func DetectMachine() MachineIdentity {
	host, _ := os.Hostname()
	mid := machineid.ID()
	if mid == "" {
		sum := sha256.Sum256([]byte(strings.ToLower(strings.TrimSpace(host))))
		mid = "host-" + hex.EncodeToString(sum[:])[:12]
	}
	label := strings.TrimSpace(os.Getenv("TRANTOR_MACHINE_LABEL"))
	if label == "" {
		label = host
	}
	return MachineIdentity{
		ID:       mid,
		Hostname: host,
		OS:       runtime.GOOS,
		Arch:     runtime.GOARCH,
		Label:    label,
	}
}
