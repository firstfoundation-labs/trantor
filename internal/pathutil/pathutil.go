// Package pathutil holds small, dependency-free path helpers shared across the trantor
// commands — chiefly normalizing user-supplied path flags before they reach the
// filesystem.
package pathutil

import (
	"io"
	"os"
	"path/filepath"
	"strings"
)

// ExpandTilde turns a leading "~" or "~/" (or "~\" on Windows) into the user's home
// directory. The shell normally does this, but PowerShell and most quoting pass "~"
// through literally, and neither Go's flag parsing nor os.Open expands it — so without
// this a flag like `--gguf ~/Downloads/model.gguf` is read as a literal "~" directory
// and fails with "the system cannot find the path specified".
//
// Only a leading "~" segment is expanded; a bare or mid-path "~" (e.g. "a/~/b", or a
// real filename that merely starts with a tilde like "~scratch") is left untouched.
// An empty string returns empty, so it is safe to call unconditionally on optional
// flags.
func ExpandTilde(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[1:])
		}
	}
	return p
}

// EnsureDir creates p and any missing parents with the repo's standard directory mode.
func EnsureDir(p string) error {
	return os.MkdirAll(p, 0o755)
}

// ReadFileOrStdin reads the whole named file, treating the conventional "-" as
// "read everything from stdin" so CLI flags that take a file path also compose
// with pipes.
func ReadFileOrStdin(path string) ([]byte, error) {
	if path == "-" {
		return io.ReadAll(os.Stdin)
	}
	return os.ReadFile(path)
}

// Base returns the final component of a slash- or backslash-delimited path.
func Base(p string) string {
	if i := strings.LastIndexAny(p, "/\\"); i >= 0 {
		return p[i+1:]
	}
	return p
}

func DualEnv(getenv func(string) string, primary, legacy string) string {
	if getenv == nil {
		return ""
	}
	if v := strings.TrimSpace(getenv(primary)); v != "" {
		return v
	}
	return strings.TrimSpace(getenv(legacy))
}

func pathExists(p string) bool {
	if p == "" {
		return false
	}
	_, err := os.Stat(p)
	return err == nil
}

func dualSubPath(base, primarySub, legacySub string, rel ...string) string {
	primaryParts := make([]string, 0, 2+len(rel))
	legacyParts := make([]string, 0, 2+len(rel))
	if base != "" {
		primaryParts = append(primaryParts, base)
		legacyParts = append(legacyParts, base)
	}
	primaryParts = append(primaryParts, primarySub)
	legacyParts = append(legacyParts, legacySub)
	primaryParts = append(primaryParts, rel...)
	legacyParts = append(legacyParts, rel...)
	primary := filepath.Join(primaryParts...)
	legacy := filepath.Join(legacyParts...)
	if pathExists(primary) {
		return primary
	}
	if pathExists(legacy) {
		return legacy
	}
	return primary
}

func DualUserConfigPath(rel ...string) string {
	if dir, err := os.UserConfigDir(); err == nil && strings.TrimSpace(dir) != "" {
		return dualSubPath(dir, "trantor", "trantor", rel...)
	}
	return DualWorkspaceDotPath("", rel...)
}

func DualUserCachePath(rel ...string) string {
	if dir, err := os.UserCacheDir(); err == nil && strings.TrimSpace(dir) != "" {
		return dualSubPath(dir, "trantor", "trantor", rel...)
	}
	return ""
}

func DualHomeDotPath(rel ...string) string {
	if home, err := os.UserHomeDir(); err == nil && strings.TrimSpace(home) != "" {
		return dualSubPath(home, ".trantor", ".trantor", rel...)
	}
	return ""
}

func DualWorkspaceDotPath(root string, rel ...string) string {
	return dualSubPath(strings.TrimSpace(root), ".trantor", ".trantor", rel...)
}
