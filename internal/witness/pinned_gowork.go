package witness

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// PublicDependencyRootEnv names the committed public-module snapshot that a land
// build must resolve instead of a sibling checkout's working tree.
const PublicDependencyRootEnv = "TRANTOR_LAND_PUBLIC_DEPENDENCY_ROOT"

const publicModulePath = "firstfoundation.si/trantor"

// StripForeignGoWork removes GOWORK entries pointing outside dir while keeping empty, off, and in-dir values.
func StripForeignGoWork(dir string, environ []string) []string {
	cleanDir := filepath.Clean(strings.TrimSpace(dir))
	out := make([]string, 0, len(environ))
	for _, kv := range environ {
		name, val, ok := strings.Cut(kv, "=")
		if !ok || !strings.EqualFold(name, "GOWORK") {
			out = append(out, kv)
			continue
		}
		trimmed := strings.TrimSpace(val)
		if trimmed == "" || strings.EqualFold(trimmed, "off") {
			out = append(out, kv)
			continue
		}
		if dir != "" && isPathInsideDir(cleanDir, trimmed) {
			out = append(out, kv)
		}
	}
	return out
}

func SetEnvOverride(environ []string, key, value string) []string {
	out := make([]string, 0, len(environ)+1)
	for _, kv := range environ {
		if name, _, ok := strings.Cut(kv, "="); ok && strings.EqualFold(name, key) {
			continue
		}
		out = append(out, kv)
	}
	return append(out, key+"="+value)
}

func isPathInsideDir(cleanDir, rawPath string) bool {
	cand := filepath.FromSlash(strings.Trim(strings.TrimSpace(rawPath), `"'`))
	if !filepath.IsAbs(cand) {
		cand = filepath.Join(cleanDir, cand)
	}
	cand = filepath.Clean(cand)
	rel, err := filepath.Rel(cleanDir, cand)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel))
}

// PinnedGoWork rewrites the go.work of dir so every use of the public module
// resolves to the pinned root in environ. It returns the temp go.work path and a
// cleanup func, or "" when no override applies (no valid pin, an explicit GOWORK,
// or no public use in the workspace).
func PinnedGoWork(dir string, environ []string) (string, func()) {
	noop := func() {}
	pin, ok := pinnedEnvValue(environ, PublicDependencyRootEnv)
	if !ok || dir == "" {
		return "", noop
	}
	if work, set := pinnedEnvValue(environ, "GOWORK"); set && strings.TrimSpace(work) != "" {
		return "", noop
	}
	pin = filepath.Clean(strings.TrimSpace(pin))
	if !filepath.IsAbs(pin) || !isPublicModuleRoot(pin) {
		return "", noop
	}
	raw, err := os.ReadFile(filepath.Join(dir, "go.work"))
	if err != nil {
		return "", noop
	}
	tmp, err := os.MkdirTemp("", "trantor-witness-pinned-gowork-")
	if err != nil {
		return "", noop
	}
	cleanup := func() { _ = os.RemoveAll(tmp) }
	text, replaced := rewriteGoWorkUses(string(raw), dir, tmp, pin)
	if !replaced {
		cleanup()
		return "", noop
	}
	if sum, err := os.ReadFile(filepath.Join(dir, "go.work.sum")); err == nil {
		_ = os.WriteFile(filepath.Join(tmp, "go.work.sum"), sum, 0o644)
	}
	out := filepath.Join(tmp, "go.work")
	if err := os.WriteFile(out, []byte(text), 0o644); err != nil {
		cleanup()
		return "", noop
	}
	return out, cleanup
}

func pinnedEnvValue(env []string, key string) (string, bool) {
	value, found := "", false
	for _, kv := range env {
		name, v, ok := strings.Cut(kv, "=")
		if ok && strings.EqualFold(name, key) {
			value, found = v, true
		}
	}
	return value, found
}

func rewriteGoWorkUses(body, wtPath, tmp, pin string) (string, bool) {
	lines := strings.Split(body, "\n")
	inBlock, replaced := false, false
	operand := func(raw string) string {
		dir := filepath.FromSlash(strings.Trim(raw, `"'`))
		if !filepath.IsAbs(dir) {
			dir = filepath.Join(wtPath, dir)
		}
		dir = filepath.Clean(dir)
		if !strings.EqualFold(dir, pin) && (isPublicModuleRoot(dir) || isMissingRelativePublicSibling(raw, dir)) {
			dir, replaced = pin, true
		}
		if rel, err := filepath.Rel(tmp, dir); err == nil {
			dir = rel
		}
		return filepath.ToSlash(dir)
	}
	for i, line := range lines {
		trimmed := strings.TrimSpace(strings.TrimRight(line, "\r"))
		if cut, _, found := strings.Cut(trimmed, "//"); found {
			trimmed = strings.TrimSpace(cut)
		}
		switch {
		case inBlock && trimmed == ")":
			inBlock = false
		case inBlock && trimmed != "":
			lines[i] = "\t" + operand(trimmed)
		case trimmed == "use (" || trimmed == "use(":
			inBlock = true
		case strings.HasPrefix(trimmed, "use ") && !strings.HasPrefix(trimmed, "use ("):
			lines[i] = "use " + operand(strings.TrimSpace(strings.TrimPrefix(trimmed, "use ")))
		}
	}
	return strings.Join(lines, "\n"), replaced
}

func isMissingRelativePublicSibling(raw, resolvedDir string) bool {
	trimmed := filepath.ToSlash(strings.Trim(strings.TrimSpace(raw), `"'`))
	if trimmed == "" || trimmed == "." || filepath.IsAbs(filepath.FromSlash(trimmed)) {
		return false
	}
	if _, err := os.Stat(resolvedDir); !errors.Is(err, os.ErrNotExist) {
		return false
	}
	switch strings.ToLower(filepath.Base(resolvedDir)) {
	case "trantor-lab", "trantor":
		return true
	default:
		return false
	}
}

func isPublicModuleRoot(dir string) bool {
	data, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		if f := strings.Fields(strings.TrimRight(line, "\r")); len(f) == 2 && f[0] == "module" {
			return strings.Trim(f[1], `"`) == publicModulePath
		}
	}
	return false
}
