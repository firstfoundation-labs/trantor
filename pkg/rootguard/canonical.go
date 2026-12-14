package rootguard

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
)

var ErrNotGitRepo = errors.New("not inside a git repository")

type RepoContext struct {
	RepoRoot        string
	CommonDir       string
	GitDir          string
	IsCanonicalRoot bool
}

func ResolveRepoRoot(targetPath string) (RepoContext, error) {
	if strings.TrimSpace(targetPath) == "" {
		return RepoContext{}, ErrNotGitRepo
	}
	cleaned := normalizeNativePath(targetPath)
	abs, err := filepath.Abs(cleaned)
	if err != nil {
		return RepoContext{}, err
	}
	abs = resolveSymlinksBestEffort(abs)

	cur := abs
	if st, statErr := os.Stat(cur); statErr == nil && !st.IsDir() {
		cur = filepath.Dir(cur)
	}

	for {
		dotGit := filepath.Join(cur, ".git")
		st, err := os.Stat(dotGit)
		if err == nil {
			if st.IsDir() {
				return RepoContext{
					RepoRoot:        cur,
					CommonDir:       dotGit,
					GitDir:          dotGit,
					IsCanonicalRoot: true,
				}, nil
			}
			gitDir, err := parseGitDirFile(dotGit, cur)
			if err != nil {
				return RepoContext{}, err
			}
			commonDir := resolveCommonDir(gitDir)
			return RepoContext{
				RepoRoot:        cur,
				CommonDir:       commonDir,
				GitDir:          gitDir,
				IsCanonicalRoot: false,
			}, nil
		}

		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return RepoContext{}, ErrNotGitRepo
}

func parseGitDirFile(dotGitFile, baseDir string) (string, error) {
	data, err := os.ReadFile(dotGitFile)
	if err != nil {
		return "", err
	}
	line := strings.TrimSpace(string(data))
	const prefix = "gitdir:"
	if len(line) < len(prefix) || !strings.EqualFold(line[:len(prefix)], prefix) {
		return "", errors.New("invalid .git file")
	}
	raw := strings.TrimSpace(line[len(prefix):])
	raw = normalizeNativePath(raw)
	if !filepath.IsAbs(raw) {
		raw = filepath.Join(baseDir, raw)
	}
	return filepath.Clean(raw), nil
}

func resolveCommonDir(gitDir string) string {
	commonFile := filepath.Join(gitDir, "commondir")
	data, err := os.ReadFile(commonFile)
	if err != nil {
		return gitDir
	}
	rel := strings.TrimSpace(string(data))
	if rel == "" {
		return gitDir
	}
	rel = normalizeNativePath(rel)
	if !filepath.IsAbs(rel) {
		rel = filepath.Join(gitDir, rel)
	}
	return filepath.Clean(rel)
}

func normalizeNativePath(p string) string {
	p = strings.TrimSpace(p)
	p = strings.Trim(p, `"'`)
	if len(p) >= 3 && p[0] == '/' && p[2] == '/' && isASCIIAlpha(p[1]) {
		p = strings.ToUpper(p[1:2]) + ":" + p[2:]
	}
	return filepath.FromSlash(p)
}

func isASCIIAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

// resolveSymlinksBestEffort resolves symlinks/junctions for abs. When abs does
// not exist yet, it walks up to the nearest existing ancestor, resolves
// symlinks there, and re-attaches the remaining path segments.
func resolveSymlinksBestEffort(abs string) string {
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return filepath.Clean(resolved)
	}
	cur := abs
	var suffix []string
	for {
		parent := filepath.Dir(cur)
		if parent == cur {
			return filepath.Clean(abs)
		}
		suffix = append(suffix, filepath.Base(cur))
		cur = parent
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			parts := make([]string, 0, len(suffix)+1)
			parts = append(parts, resolved)
			for i := len(suffix) - 1; i >= 0; i-- {
				parts = append(parts, suffix[i])
			}
			return filepath.Clean(filepath.Join(parts...))
		}
	}
}
