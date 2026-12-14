package rootguard

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	TokenRootWriteBlocked   = "ROOT_WRITE_BLOCKED"
	TokenDestructiveGitRoot = "DESTRUCTIVE_GIT_ROOT"
)

type WriteRequest struct {
	ToolName         string
	FilePath         string
	Cwd              string
	AllowEnv         string
	ReasonEnv        string
	Actor            string
	ExtraScratchDirs []string
	Now              time.Time
	SkipRecord       bool
}

type CommandRequest struct {
	ToolName         string
	Command          string
	Cwd              string
	AllowEnv         string
	ReasonEnv        string
	Actor            string
	ExtraScratchDirs []string
	Now              time.Time
}

type Violation struct {
	Token    string `json:"token"`
	Op       string `json:"op"`
	Target   string `json:"target"`
	Resolved string `json:"resolved"`
	Reason   string `json:"reason"`
}

type Decision struct {
	Allowed    bool        `json:"allowed"`
	Token      string      `json:"token,omitempty"`
	Reason     string      `json:"reason,omitempty"`
	Remedy     string      `json:"remedy,omitempty"`
	RepoRoot   string      `json:"repo_root,omitempty"`
	CommonDir  string      `json:"common_dir,omitempty"`
	Violations []Violation `json:"violations,omitempty"`
}

func EvaluateWrite(req WriteRequest) Decision {
	if strings.TrimSpace(req.FilePath) == "" {
		return Decision{Allowed: true}
	}
	abs, ok := resolveTargetPath(req.FilePath, req.Cwd)
	if !ok {
		return Decision{Allowed: true}
	}
	ctx, err := ResolveRepoRoot(abs)
	if err != nil || !ctx.IsCanonicalRoot {
		return Decision{Allowed: true}
	}
	if isExemptInCanonicalRoot(abs, ctx.RepoRoot, req.ExtraScratchDirs) {
		return Decision{Allowed: true, RepoRoot: ctx.RepoRoot, CommonDir: ctx.CommonDir}
	}

	op := normalizeWriteToolOp(req.ToolName)
	allowEnv, reasonEnv := ResolveEscapeHatchEnv(req.AllowEnv, req.ReasonEnv)
	if hasValidEscapeHatch(allowEnv, reasonEnv) {
		if !req.SkipRecord {
			_ = AppendWriteRecord(ctx.CommonDir, WriteRecord{
				Timestamp: nonZeroNow(req.Now),
				Actor:     req.Actor,
				Tool:      req.ToolName,
				Op:        op,
				Path:      relOrAbs(ctx.RepoRoot, abs),
				RepoRoot:  ctx.RepoRoot,
				Reason:    strings.TrimSpace(reasonEnv),
				Allowed:   true,
			})
		}
		return Decision{Allowed: true, RepoRoot: ctx.RepoRoot, CommonDir: ctx.CommonDir}
	}

	v := Violation{
		Token:    TokenRootWriteBlocked,
		Op:       op,
		Target:   req.FilePath,
		Resolved: abs,
		Reason:   buildEscapeReason(allowEnv, reasonEnv, "direct write inside canonical repo root is blocked"),
	}
	if !req.SkipRecord {
		_ = AppendWriteRecord(ctx.CommonDir, WriteRecord{
			Timestamp: nonZeroNow(req.Now),
			Actor:     req.Actor,
			Tool:      req.ToolName,
			Op:        op,
			Path:      relOrAbs(ctx.RepoRoot, abs),
			RepoRoot:  ctx.RepoRoot,
			Reason:    v.Reason,
			Allowed:   false,
		})
	}
	return Decision{
		Allowed:    false,
		Token:      TokenRootWriteBlocked,
		Reason:     v.Reason,
		Remedy:     repoRemedy(ctx.RepoRoot),
		RepoRoot:   ctx.RepoRoot,
		CommonDir:  ctx.CommonDir,
		Violations: []Violation{v},
	}
}

func EvaluateCommand(req CommandRequest) Decision {
	cmd := strings.TrimSpace(req.Command)
	if cmd == "" {
		return Decision{Allowed: true}
	}

	curDir := ""
	if strings.TrimSpace(req.Cwd) != "" {
		if abs, ok := resolveTargetPath(req.Cwd, ""); ok {
			curDir = abs
		}
	}
	var dirStack []string
	var violations []Violation
	var primaryCtx RepoContext

	for _, seg := range splitCommandSegments(cmd) {
		tokens := tokenizeShell(seg)
		if len(tokens) == 0 {
			continue
		}
		if nextDir, changed, pushed, popped := trackDirectoryChange(tokens, curDir, &dirStack); changed || pushed || popped {
			if nextDir != "" {
				curDir = nextDir
			}
			continue
		}

		for _, redir := range extractRedirections(tokens) {
			if isNullDevice(redir) {
				continue
			}
			abs, ok := resolveTargetPath(redir, curDir)
			if !ok {
				continue
			}
			ctx, err := ResolveRepoRoot(abs)
			if err != nil || !ctx.IsCanonicalRoot {
				continue
			}
			if isExemptInCanonicalRoot(abs, ctx.RepoRoot, req.ExtraScratchDirs) {
				continue
			}
			if primaryCtx.RepoRoot == "" {
				primaryCtx = ctx
			}
			violations = append(violations, Violation{
				Token:    TokenRootWriteBlocked,
				Op:       "redirect",
				Target:   redir,
				Resolved: abs,
				Reason:   "shell redirection targets canonical repo root",
			})
		}

		cleanTokens := stripRedirectionTokens(tokens)
		if len(cleanTokens) == 0 {
			continue
		}
		cleanTokens = stripEnvPrefix(cleanTokens)
		if len(cleanTokens) == 0 {
			continue
		}

		if v, ctx, hit := checkDestructiveGit(cleanTokens, curDir); hit {
			if primaryCtx.RepoRoot == "" {
				primaryCtx = ctx
			}
			violations = append(violations, v)
			continue
		}

		for _, tg := range extractCommandWriteTargets(cleanTokens, curDir) {
			if isNullDevice(tg.raw) {
				continue
			}
			abs, ok := resolveTargetPath(tg.raw, curDir)
			if !ok {
				continue
			}
			ctx, err := ResolveRepoRoot(abs)
			if err != nil || !ctx.IsCanonicalRoot {
				continue
			}
			if isExemptInCanonicalRoot(abs, ctx.RepoRoot, req.ExtraScratchDirs) {
				continue
			}
			if primaryCtx.RepoRoot == "" {
				primaryCtx = ctx
			}
			violations = append(violations, Violation{
				Token:    TokenRootWriteBlocked,
				Op:       tg.op,
				Target:   tg.raw,
				Resolved: abs,
				Reason:   "command targets canonical repo root",
			})
		}
	}

	if len(violations) == 0 {
		return Decision{Allowed: true}
	}

	allowEnv, reasonEnv := ResolveEscapeHatchEnv(req.AllowEnv, req.ReasonEnv)
	if hasValidEscapeHatch(allowEnv, reasonEnv) && !hasToken(violations, TokenDestructiveGitRoot) {
		for _, v := range violations {
			_ = AppendWriteRecord(primaryCtx.CommonDir, WriteRecord{
				Timestamp: nonZeroNow(req.Now),
				Actor:     req.Actor,
				Tool:      req.ToolName,
				Op:        v.Op,
				Path:      relOrAbs(primaryCtx.RepoRoot, v.Resolved),
				RepoRoot:  primaryCtx.RepoRoot,
				Reason:    strings.TrimSpace(reasonEnv),
				Allowed:   true,
			})
		}
		return Decision{Allowed: true, RepoRoot: primaryCtx.RepoRoot, CommonDir: primaryCtx.CommonDir}
	}

	topToken := TokenRootWriteBlocked
	if hasToken(violations, TokenDestructiveGitRoot) {
		topToken = TokenDestructiveGitRoot
	}
	reason := buildEscapeReason(allowEnv, reasonEnv, violations[0].Reason)
	for _, v := range violations {
		_ = AppendWriteRecord(primaryCtx.CommonDir, WriteRecord{
			Timestamp: nonZeroNow(req.Now),
			Actor:     req.Actor,
			Tool:      req.ToolName,
			Op:        v.Op,
			Path:      relOrAbs(primaryCtx.RepoRoot, v.Resolved),
			RepoRoot:  primaryCtx.RepoRoot,
			Reason:    reason,
			Allowed:   false,
		})
	}
	return Decision{
		Allowed:    false,
		Token:      topToken,
		Reason:     reason,
		Remedy:     repoRemedy(primaryCtx.RepoRoot),
		RepoRoot:   primaryCtx.RepoRoot,
		CommonDir:  primaryCtx.CommonDir,
		Violations: violations,
	}
}

func hasToken(vs []Violation, tok string) bool {
	for _, v := range vs {
		if v.Token == tok {
			return true
		}
	}
	return false
}

func ResolveEscapeHatchEnv(allowEnv, reasonEnv string) (string, string) {
	if strings.TrimSpace(allowEnv) == "" {
		for _, key := range []string{"TRANTOR_ROOT_WRITE", "TRANTOR_ALLOW_ROOT_WRITE", "TRANTOR_ROOT_WRITE", "TRANTOR_ALLOW_ROOT_WRITE"} {
			if v := os.Getenv(key); strings.TrimSpace(v) != "" {
				allowEnv = v
				break
			}
		}
	}
	if strings.TrimSpace(reasonEnv) == "" {
		for _, key := range []string{"TRANTOR_ROOT_WRITE_REASON", "TRANTOR_ROOT_WRITE_REASON"} {
			if v := os.Getenv(key); strings.TrimSpace(v) != "" {
				reasonEnv = v
				break
			}
		}
	}
	return allowEnv, reasonEnv
}

func isAllowRootWriteValue(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "allow", "1", "true":
		return true
	default:
		return false
	}
}

func hasValidEscapeHatch(allowEnv, reasonEnv string) bool {
	return isAllowRootWriteValue(allowEnv) && strings.TrimSpace(reasonEnv) != ""
}

func buildEscapeReason(allowEnv, reasonEnv, base string) string {
	if isAllowRootWriteValue(allowEnv) && strings.TrimSpace(reasonEnv) == "" {
		return base + " (TRANTOR_ROOT_WRITE=allow requires non-empty TRANTOR_ROOT_WRITE_REASON)"
	}
	return base
}

func repoRemedy(repoRoot string) string {
	if repoRoot == "" {
		return "create an isolated worktree with `trantor worktree worker prepare --lane <lane>`"
	}
	return fmt.Sprintf("create an isolated worktree: `trantor -C %s worktree worker prepare --lane <lane>` (or evacuate spills: `trantor -C %s wip evacuate --apply`)", repoRoot, repoRoot)
}

func nonZeroNow(t time.Time) time.Time {
	if t.IsZero() {
		return time.Now().UTC()
	}
	return t.UTC()
}

func relOrAbs(repoRoot, abs string) string {
	if repoRoot == "" {
		return abs
	}
	rel, err := filepath.Rel(repoRoot, abs)
	if err != nil {
		return abs
	}
	return filepath.ToSlash(rel)
}

func normalizeWriteToolOp(tool string) string {
	switch strings.ToLower(strings.TrimSpace(tool)) {
	case "edit_file", "replace_file_content", "multi_replace_file_content", "edit", "notebookedit":
		return "edit"
	case "write_file", "write_to_file", "write":
		return "write"
	default:
		if tool == "" {
			return "write"
		}
		return strings.ToLower(tool)
	}
}

func resolveTargetPath(raw, cwd string) (string, bool) {
	raw = strings.TrimSpace(raw)
	raw = strings.Trim(raw, `"'`)
	if raw == "" {
		return "", false
	}
	if strings.ContainsAny(raw, "$*?`~") {
		if cwd != "" {
			c := filepath.Clean(normalizeNativePath(cwd))
			if ctx, err := ResolveRepoRoot(c); err == nil && ctx.IsCanonicalRoot && !isExemptInCanonicalRoot(c, ctx.RepoRoot, nil) {
				return c, true
			}
		}
		return "", false
	}
	n := normalizeNativePath(raw)
	if filepath.IsAbs(n) {
		return filepath.Clean(n), true
	}
	if cwd == "" {
		return "", false
	}
	c := normalizeNativePath(cwd)
	return filepath.Clean(filepath.Join(c, n)), true
}

func isExemptInCanonicalRoot(absTarget, repoRoot string, extraScratch []string) bool {
	absTarget = resolveSymlinksBestEffort(absTarget)
	repoRoot = resolveSymlinksBestEffort(repoRoot)
	rel, err := filepath.Rel(repoRoot, absTarget)
	if err != nil {
		return false
	}
	slash := filepath.ToSlash(rel)
	if slash == "." {
		return false
	}
	if strings.HasPrefix(slash, "../") || slash == ".." {
		return true
	}
	lower := strings.ToLower(slash)
	for _, prefix := range []string{".worktrees", ".git", "_scratch", ".trantor/runs", ".trantor/runs"} {
		if lower == prefix || strings.HasPrefix(lower, prefix+"/") {
			return true
		}
	}
	absLower := strings.ToLower(filepath.ToSlash(absTarget))
	for _, extra := range extraScratch {
		e := strings.TrimSpace(extra)
		if e == "" {
			continue
		}
		eSlash := strings.ToLower(strings.TrimSuffix(filepath.ToSlash(normalizeNativePath(e)), "/"))
		if filepath.IsAbs(normalizeNativePath(e)) {
			if absLower == eSlash || strings.HasPrefix(absLower, eSlash+"/") {
				return true
			}
			continue
		}
		if lower == eSlash || strings.HasPrefix(lower, eSlash+"/") {
			return true
		}
	}
	return false
}

func isNullDevice(raw string) bool {
	s := strings.ToLower(strings.Trim(strings.TrimSpace(raw), `"'`))
	switch s {
	case "nul", "$null", "/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/stdout", "/dev/stderr", "/dev/tty":
		return true
	}
	return false
}

type cmdTarget struct {
	op  string
	raw string
}

func splitCommandSegments(cmd string) []string {
	var out []string
	var cur strings.Builder
	var quote byte
	for i := 0; i < len(cmd); i++ {
		ch := cmd[i]
		if quote != 0 {
			cur.WriteByte(ch)
			if ch == '\\' && quote == '"' && i+1 < len(cmd) {
				i++
				cur.WriteByte(cmd[i])
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		if ch == '\'' || ch == '"' {
			quote = ch
			cur.WriteByte(ch)
			continue
		}
		if ch == ';' || ch == '\n' || ch == '\r' || ch == '|' {
			if ch == '|' && i+1 < len(cmd) && cmd[i+1] == '|' {
				i++
			}
			out = append(out, cur.String())
			cur.Reset()
			continue
		}
		if ch == '&' && i+1 < len(cmd) && cmd[i+1] == '&' {
			i++
			out = append(out, cur.String())
			cur.Reset()
			continue
		}
		cur.WriteByte(ch)
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

func tokenizeShell(seg string) []string {
	var tokens []string
	var cur strings.Builder
	var quote byte
	inTok := false
	flush := func() {
		if inTok {
			tokens = append(tokens, cur.String())
			cur.Reset()
			inTok = false
		}
	}
	for i := 0; i < len(seg); i++ {
		ch := seg[i]
		if quote != 0 {
			if ch == quote {
				quote = 0
				continue
			}
			if ch == '\\' && quote == '"' && i+1 < len(seg) && (seg[i+1] == '"' || seg[i+1] == '\\') {
				i++
				cur.WriteByte(seg[i])
				continue
			}
			cur.WriteByte(ch)
			continue
		}
		if ch == '\'' || ch == '"' {
			quote = ch
			inTok = true
			continue
		}
		if ch == ' ' || ch == '\t' {
			flush()
			continue
		}
		if (ch == '>' || (i+1 < len(seg) && (ch == '1' || ch == '2' || ch == '&') && seg[i+1] == '>')) && !inTok {
			if ch != '>' {
				cur.WriteByte(ch)
				i++
			}
			cur.WriteByte('>')
			if i+1 < len(seg) && seg[i+1] == '>' {
				i++
				cur.WriteByte('>')
			} else if i+1 < len(seg) && seg[i+1] == '&' {
				i++
				cur.WriteByte('&')
				for i+1 < len(seg) && seg[i+1] >= '0' && seg[i+1] <= '9' {
					i++
					cur.WriteByte(seg[i])
				}
			}
			tokens = append(tokens, cur.String())
			cur.Reset()
			continue
		}
		inTok = true
		cur.WriteByte(ch)
	}
	flush()
	return tokens
}

func trackDirectoryChange(tokens []string, curDir string, stack *[]string) (nextDir string, changed, pushed, popped bool) {
	verb := strings.ToLower(strings.TrimLeft(tokens[0], "({"))
	verb = stripPSModulePrefix(verb)
	switch verb {
	case "cd", "set-location", "sl", "chdir":
		target := extractDirOperand(tokens[1:])
		if target == "" || target == "-" {
			return "", true, false, false
		}
		if abs, ok := resolveTargetPath(target, curDir); ok {
			return abs, true, false, false
		}
		return "", true, false, false
	case "pushd", "push-location":
		target := extractDirOperand(tokens[1:])
		if curDir != "" {
			*stack = append(*stack, curDir)
		}
		if abs, ok := resolveTargetPath(target, curDir); ok {
			return abs, false, true, false
		}
		return "", false, true, false
	case "popd", "pop-location":
		if len(*stack) > 0 {
			top := (*stack)[len(*stack)-1]
			*stack = (*stack)[:len(*stack)-1]
			return top, false, false, true
		}
		return "", false, false, true
	}
	return "", false, false, false
}

func extractPSColonParam(arg string, names ...string) (string, bool) {
	lower := strings.ToLower(arg)
	for _, name := range names {
		prefix := name + ":"
		if strings.HasPrefix(lower, prefix) {
			return arg[len(prefix):], true
		}
	}
	return "", false
}

func extractDirOperand(args []string) string {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if val, ok := extractPSColonParam(a, "-path", "-literalpath"); ok {
			return val
		}
		lower := strings.ToLower(a)
		if lower == "-path" || lower == "-literalpath" {
			if i+1 < len(args) {
				return args[i+1]
			}
			return ""
		}
		if strings.HasPrefix(a, "-") {
			continue
		}
		return a
	}
	return ""
}

var redirectionPrefixes = []string{
	"1>>", "2>>", "3>>", "4>>", "5>>", "6>>", "*>>", "&>>",
	">>", ">|",
	"1>", "2>", "3>", "4>", "5>", "6>", "*>", "&>",
	">",
}

func isRedirectionOperator(t string) bool {
	for _, pfx := range redirectionPrefixes {
		if t == pfx {
			return true
		}
	}
	return false
}

func extractRedirections(tokens []string) []string {
	var out []string
	for i := 0; i < len(tokens); i++ {
		t := tokens[i]
		if isRedirectionOperator(t) {
			if i+1 < len(tokens) {
				out = append(out, tokens[i+1])
				i++
			}
			continue
		}
		for _, pfx := range redirectionPrefixes {
			if strings.HasPrefix(t, pfx) && len(t) > len(pfx) {
				rest := t[len(pfx):]
				if !strings.HasPrefix(rest, "&") {
					out = append(out, rest)
				}
				break
			}
		}
	}
	return out
}

func stripRedirectionTokens(tokens []string) []string {
	var out []string
	for i := 0; i < len(tokens); i++ {
		t := tokens[i]
		if isRedirectionOperator(t) {
			i++
			continue
		}
		isInline := false
		for _, pfx := range redirectionPrefixes {
			if strings.HasPrefix(t, pfx) && len(t) > len(pfx) {
				isInline = true
				break
			}
		}
		if !isInline {
			out = append(out, t)
		}
	}
	return out
}

func stripEnvPrefix(tokens []string) []string {
	i := 0
	if i < len(tokens) && tokens[i] == "env" {
		i++
	}
	for i < len(tokens) && strings.Contains(tokens[i], "=") && !strings.HasPrefix(tokens[i], "-") {
		i++
	}
	return tokens[i:]
}

func checkDestructiveGit(tokens []string, curDir string) (Violation, RepoContext, bool) {
	verb := strings.ToLower(filepath.Base(strings.TrimLeft(tokens[0], "({")))
	if verb != "git" && verb != "git.exe" {
		return Violation{}, RepoContext{}, false
	}
	args := tokens[1:]
	effectiveDir := curDir
	var rest []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-C" && i+1 < len(args) {
			if abs, ok := resolveTargetPath(args[i+1], effectiveDir); ok {
				effectiveDir = abs
			}
			i++
			continue
		}
		if strings.HasPrefix(a, "-C") && len(a) > 2 {
			if abs, ok := resolveTargetPath(a[2:], effectiveDir); ok {
				effectiveDir = abs
			}
			continue
		}
		if a == "-c" || a == "--config-env" || a == "--git-dir" || a == "--work-tree" || a == "--namespace" {
			i++
			continue
		}
		if (strings.HasPrefix(a, "-c") && len(a) > 2) ||
			strings.HasPrefix(a, "--config-env=") ||
			strings.HasPrefix(a, "--git-dir=") ||
			strings.HasPrefix(a, "--work-tree=") ||
			strings.HasPrefix(a, "--namespace=") {
			continue
		}
		switch a {
		case "--no-pager", "-p", "--paginate", "--bare", "--no-replace-objects", "--no-optional-locks":
			continue
		}
		rest = args[i:]
		break
	}
	if len(rest) == 0 {
		return Violation{}, RepoContext{}, false
	}
	sub := strings.ToLower(rest[0])
	subArgs := rest[1:]

	ctx, err := ResolveRepoRoot(effectiveDir)
	if err != nil || !ctx.IsCanonicalRoot {
		return Violation{}, RepoContext{}, false
	}

	switch sub {
	case "checkout", "switch":
		if !hasFlag(subArgs, "--staged", "-S") {
			return destructiveGitViolation(sub, strings.Join(tokens, " "), ctx), ctx, true
		}
	case "restore":
		staged := hasFlag(subArgs, "--staged", "-S")
		worktree := hasFlag(subArgs, "--worktree", "-W")
		if !staged || worktree {
			return destructiveGitViolation(sub, strings.Join(tokens, " "), ctx), ctx, true
		}
	case "reset":
		return destructiveGitViolation(sub, strings.Join(tokens, " "), ctx), ctx, true
	case "add", "rm", "mv", "commit", "merge", "rebase", "cherry-pick", "pull", "am", "apply", "revert":
		return destructiveGitViolation(sub, strings.Join(tokens, " "), ctx), ctx, true
	case "clean":
		if !hasDryRunFlag(subArgs) {
			return destructiveGitViolation(sub, strings.Join(tokens, " "), ctx), ctx, true
		}
	case "stash":
		if len(subArgs) == 0 || (strings.ToLower(subArgs[0]) != "list" && strings.ToLower(subArgs[0]) != "show") {
			return destructiveGitViolation(sub, strings.Join(tokens, " "), ctx), ctx, true
		}
	}
	return Violation{}, RepoContext{}, false
}

func destructiveGitViolation(sub, raw string, ctx RepoContext) Violation {
	return Violation{
		Token:    TokenDestructiveGitRoot,
		Op:       "git " + sub,
		Target:   raw,
		Resolved: ctx.RepoRoot,
		Reason:   "destructive git operation in canonical repo root is blocked",
	}
}

func hasFlag(args []string, names ...string) bool {
	for _, a := range args {
		if a == "--" {
			break
		}
		for _, n := range names {
			if a == n {
				return true
			}
		}
	}
	return false
}

func hasDryRunFlag(args []string) bool {
	for _, a := range args {
		if a == "--" {
			break
		}
		if a == "-n" || a == "--dry-run" {
			return true
		}
		if strings.HasPrefix(a, "-") && !strings.HasPrefix(a, "--") && strings.ContainsRune(a[1:], 'n') {
			return true
		}
	}
	return false
}

func stripPSModulePrefix(verb string) string {
	if idx := strings.LastIndex(verb, `\`); idx >= 0 {
		return verb[idx+1:]
	}
	return verb
}

func extractCommandWriteTargets(tokens []string, curDir string) []cmdTarget {
	verbRaw := strings.TrimLeft(tokens[0], "({")
	verbLowerRaw := strings.ToLower(verbRaw)
	if strings.Contains(verbLowerRaw, "io.file]::writealltext") ||
		strings.Contains(verbLowerRaw, "io.file]::writeallbytes") ||
		strings.Contains(verbLowerRaw, "io.file]::writealllines") {
		return dotNetFileWriteTargets(tokens, curDir)
	}
	verb := stripPSModulePrefix(strings.ToLower(filepath.Base(verbRaw)))
	args := tokens[1:]

	switch verb {
	case "rm", "rmdir", "unlink", "shred", "trash", "trash-put", "del", "erase", "mkdir", "md", "touch":
		return allNonFlagTargets(verb, args)
	case "tee", "truncate":
		return allNonFlagTargets(verb, args)
	case "cp", "mv", "copy", "move", "install", "rsync", "ln":
		return destVerbTarget(verb, args)
	case "sed":
		return sedTargets(args)
	case "gofmt", "goimports":
		return gofmtTargets(verb, args, curDir)
	case "go", "go.exe":
		return goCommandTargets(args, curDir)
	case "git":
		return gitApplyTargets(args, curDir)
	case "set-content", "out-file", "add-content", "new-item", "remove-item",
		"clear-content", "rename-item", "set-item", "export-csv", "export-clixml",
		"sc", "ac", "ni", "ri", "clc", "rni", "ren", "si":
		return psWriteTargets(verb, args)
	case "copy-item", "move-item", "cpi", "mi":
		return psDestTargets(verb, args)
	case "patch":
		return patchTargets(args, curDir)
	case "tar":
		return tarTargets(args, curDir)
	case "unzip":
		return unzipTargets(args, curDir)
	case "dd":
		return ddTargets(args)
	case "curl", "curl.exe":
		return curlTargets(args, curDir)
	case "wget", "wget.exe":
		return wgetTargets(args, curDir)
	case "python", "python3", "py", "python.exe", "python3.exe":
		return pythonTargets(args, curDir)
	case "node", "node.exe":
		return nodeTargets(args, curDir)
	case "perl", "perl.exe":
		return perlTargets(args, curDir)
	}
	return nil
}

func allNonFlagTargets(op string, args []string) []cmdTarget {
	var out []cmdTarget
	afterDash := false
	for _, a := range args {
		if a == "--" {
			afterDash = true
			continue
		}
		if !afterDash && strings.HasPrefix(a, "-") {
			continue
		}
		out = append(out, cmdTarget{op: op, raw: a})
	}
	return out
}

func destVerbTarget(op string, args []string) []cmdTarget {
	var nonFlags []string
	afterDash := false
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			afterDash = true
			continue
		}
		if !afterDash && (a == "-t" || a == "--target-directory") && i+1 < len(args) {
			return []cmdTarget{{op: op, raw: args[i+1]}}
		}
		if !afterDash && strings.HasPrefix(a, "--target-directory=") {
			return []cmdTarget{{op: op, raw: strings.TrimPrefix(a, "--target-directory=")}}
		}
		if !afterDash && strings.HasPrefix(a, "-") {
			continue
		}
		nonFlags = append(nonFlags, a)
	}
	if len(nonFlags) >= 2 {
		return []cmdTarget{{op: op, raw: nonFlags[len(nonFlags)-1]}}
	}
	if len(nonFlags) == 1 {
		return []cmdTarget{{op: op, raw: nonFlags[0]}}
	}
	return nil
}

func sedTargets(args []string) []cmdTarget {
	inPlace := false
	hasExpr := false
	var files []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-i" || strings.HasPrefix(a, "-i") || a == "--in-place" || strings.HasPrefix(a, "--in-place=") {
			inPlace = true
			continue
		}
		if a == "-e" || a == "-f" {
			hasExpr = true
			i++
			continue
		}
		if strings.HasPrefix(a, "-") {
			continue
		}
		files = append(files, a)
	}
	if !inPlace {
		return nil
	}
	if !hasExpr && len(files) > 0 {
		files = files[1:]
	}
	var out []cmdTarget
	for _, f := range files {
		out = append(out, cmdTarget{op: "sed -i", raw: f})
	}
	return out
}

func gofmtTargets(op string, args []string, curDir string) []cmdTarget {
	write := false
	var files []string
	for _, a := range args {
		if strings.HasPrefix(a, "-") {
			if strings.ContainsRune(a[1:], 'w') {
				write = true
			}
			continue
		}
		files = append(files, a)
	}
	if !write {
		return nil
	}
	if len(files) == 0 && curDir != "" {
		return []cmdTarget{{op: op + " -w", raw: curDir}}
	}
	var out []cmdTarget
	for _, f := range files {
		out = append(out, cmdTarget{op: op + " -w", raw: f})
	}
	return out
}

func goCommandTargets(args []string, curDir string) []cmdTarget {
	if len(args) == 0 {
		return nil
	}
	sub := strings.ToLower(args[0])
	rest := args[1:]
	switch sub {
	case "get", "generate":
		if curDir != "" {
			return []cmdTarget{{op: "go " + sub, raw: curDir}}
		}
	case "mod":
		if len(rest) > 0 && strings.ToLower(rest[0]) == "tidy" && curDir != "" {
			return []cmdTarget{{op: "go mod tidy", raw: curDir}}
		}
	case "work":
		if len(rest) > 0 {
			wsub := strings.ToLower(rest[0])
			if (wsub == "use" || wsub == "sync") && curDir != "" {
				return []cmdTarget{{op: "go work " + wsub, raw: curDir}}
			}
		}
	case "build":
		if outPath := extractGoOutputFlag(rest); outPath != "" {
			return []cmdTarget{{op: "go build -o", raw: outPath}}
		}
	case "test":
		if outPath := extractGoOutputFlag(rest); outPath != "" {
			return []cmdTarget{{op: "go test -o", raw: outPath}}
		}
	}
	return nil
}

func extractGoOutputFlag(args []string) string {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			break
		}
		if a == "-o" && i+1 < len(args) {
			return args[i+1]
		}
		if strings.HasPrefix(a, "-o=") {
			return strings.TrimPrefix(a, "-o=")
		}
	}
	return ""
}

func dotNetFileWriteTargets(tokens []string, curDir string) []cmdTarget {
	joined := strings.Join(tokens, " ")
	if lp := strings.IndexByte(joined, '('); lp >= 0 {
		rest := strings.TrimSpace(joined[lp+1:])
		if comma := strings.IndexByte(rest, ','); comma >= 0 {
			rest = rest[:comma]
		} else if rp := strings.IndexByte(rest, ')'); rp >= 0 {
			rest = rest[:rp]
		}
		rest = strings.Trim(strings.TrimSpace(rest), `"'`)
		if rest != "" {
			return []cmdTarget{{op: "io.file.write", raw: rest}}
		}
	}
	if curDir != "" {
		return []cmdTarget{{op: "io.file.write", raw: curDir}}
	}
	return nil
}

func patchTargets(args []string, curDir string) []cmdTarget {
	dir := curDir
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--dry-run" {
			return nil
		}
		if (a == "-d" || a == "--directory") && i+1 < len(args) {
			dir = args[i+1]
			i++
			continue
		}
		if strings.HasPrefix(a, "--directory=") {
			dir = strings.TrimPrefix(a, "--directory=")
		}
	}
	if dir == "" {
		return nil
	}
	return []cmdTarget{{op: "patch", raw: dir}}
}

func tarTargets(args []string, curDir string) []cmdTarget {
	extract := false
	dir := curDir
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--extract" || a == "--get" {
			extract = true
			continue
		}
		if (a == "-C" || a == "--directory") && i+1 < len(args) {
			dir = args[i+1]
			i++
			continue
		}
		if strings.HasPrefix(a, "--directory=") {
			dir = strings.TrimPrefix(a, "--directory=")
			continue
		}
		if strings.HasPrefix(a, "-") && !strings.HasPrefix(a, "--") && strings.ContainsRune(a[1:], 'x') {
			extract = true
			continue
		}
		if i == 0 && !strings.HasPrefix(a, "-") && strings.ContainsRune(a, 'x') {
			extract = true
			continue
		}
	}
	if !extract || dir == "" {
		return nil
	}
	return []cmdTarget{{op: "tar -x", raw: dir}}
}

func unzipTargets(args []string, curDir string) []cmdTarget {
	dir := curDir
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-l" || a == "-t" || a == "-Z" || a == "-p" {
			return nil
		}
		if a == "-d" && i+1 < len(args) {
			dir = args[i+1]
			i++
			continue
		}
	}
	if dir == "" {
		return nil
	}
	return []cmdTarget{{op: "unzip", raw: dir}}
}

func ddTargets(args []string) []cmdTarget {
	for _, a := range args {
		if strings.HasPrefix(a, "of=") {
			val := strings.TrimPrefix(a, "of=")
			if val != "" {
				return []cmdTarget{{op: "dd", raw: val}}
			}
		}
	}
	return nil
}

func curlTargets(args []string, curDir string) []cmdTarget {
	var out []cmdTarget
	for i := 0; i < len(args); i++ {
		a := args[i]
		if (a == "-o" || a == "--output") && i+1 < len(args) {
			out = append(out, cmdTarget{op: "curl -o", raw: args[i+1]})
			i++
			continue
		}
		if strings.HasPrefix(a, "--output=") {
			out = append(out, cmdTarget{op: "curl -o", raw: strings.TrimPrefix(a, "--output=")})
			continue
		}
		if strings.HasPrefix(a, "-o") && len(a) > 2 {
			out = append(out, cmdTarget{op: "curl -o", raw: a[2:]})
			continue
		}
		if a == "-O" || a == "--remote-name" {
			if curDir != "" {
				out = append(out, cmdTarget{op: "curl -O", raw: curDir})
			}
		}
	}
	return out
}

func wgetTargets(args []string, curDir string) []cmdTarget {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--spider" {
			return nil
		}
		if (a == "-O" || a == "--output-document") && i+1 < len(args) {
			if args[i+1] == "-" {
				return nil
			}
			return []cmdTarget{{op: "wget -O", raw: args[i+1]}}
		}
		if strings.HasPrefix(a, "--output-document=") {
			val := strings.TrimPrefix(a, "--output-document=")
			if val == "-" {
				return nil
			}
			return []cmdTarget{{op: "wget -O", raw: val}}
		}
		if strings.HasPrefix(a, "-O") && len(a) > 2 {
			val := a[2:]
			if val == "-" {
				return nil
			}
			return []cmdTarget{{op: "wget -O", raw: val}}
		}
		if (a == "-P" || a == "--directory-prefix") && i+1 < len(args) {
			return []cmdTarget{{op: "wget", raw: args[i+1]}}
		}
	}
	if curDir != "" {
		return []cmdTarget{{op: "wget", raw: curDir}}
	}
	return nil
}

func pythonTargets(args []string, curDir string) []cmdTarget {
	for _, a := range args {
		if a == "-c" || strings.HasPrefix(a, "-c") {
			if curDir != "" {
				return []cmdTarget{{op: "python -c", raw: curDir}}
			}
		}
	}
	return nil
}

func nodeTargets(args []string, curDir string) []cmdTarget {
	for _, a := range args {
		if a == "-e" || a == "--eval" || strings.HasPrefix(a, "--eval=") {
			if curDir != "" {
				return []cmdTarget{{op: "node -e", raw: curDir}}
			}
		}
	}
	return nil
}

func perlTargets(args []string, curDir string) []cmdTarget {
	inPlace := false
	for _, a := range args {
		if a == "-i" || strings.HasPrefix(a, "-i") {
			inPlace = true
			break
		}
	}
	if !inPlace {
		return nil
	}
	if curDir != "" {
		return []cmdTarget{{op: "perl -i", raw: curDir}}
	}
	return nil
}

func gitApplyTargets(args []string, curDir string) []cmdTarget {
	effectiveDir := curDir
	var rest []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-C" && i+1 < len(args) {
			if abs, ok := resolveTargetPath(args[i+1], effectiveDir); ok {
				effectiveDir = abs
			}
			i++
			continue
		}
		rest = args[i:]
		break
	}
	if len(rest) == 0 || strings.ToLower(rest[0]) != "apply" {
		return nil
	}
	for _, a := range rest[1:] {
		if a == "--check" || a == "--stat" || a == "--summary" || a == "--numstat" {
			return nil
		}
	}
	if effectiveDir == "" {
		return nil
	}
	return []cmdTarget{{op: "git apply", raw: effectiveDir}}
}

func psWriteTargets(op string, args []string) []cmdTarget {
	if op == "sc" && len(args) > 0 {
		sub := strings.ToLower(args[0])
		if sub == "query" || sub == "start" || sub == "stop" || sub == "config" || sub == "delete" || sub == "qc" {
			return nil
		}
	}
	var out []cmdTarget
	var positional []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if val, ok := extractPSColonParam(a, "-path", "-literalpath", "-filepath"); ok {
			out = append(out, cmdTarget{op: op, raw: val})
			continue
		}
		lower := strings.ToLower(a)
		if lower == "-path" || lower == "-literalpath" || lower == "-filepath" {
			if i+1 < len(args) {
				out = append(out, cmdTarget{op: op, raw: args[i+1]})
				i++
			}
			continue
		}
		if lower == "-value" || lower == "-encoding" || lower == "-itemtype" || lower == "-name" {
			i++
			continue
		}
		if strings.HasPrefix(a, "-") {
			continue
		}
		positional = append(positional, a)
	}
	if len(out) > 0 {
		return out
	}
	if len(positional) > 0 {
		return []cmdTarget{{op: op, raw: positional[0]}}
	}
	return nil
}

func psDestTargets(op string, args []string) []cmdTarget {
	var positional []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if val, ok := extractPSColonParam(a, "-destination"); ok {
			return []cmdTarget{{op: op, raw: val}}
		}
		lower := strings.ToLower(a)
		if lower == "-destination" {
			if i+1 < len(args) {
				return []cmdTarget{{op: op, raw: args[i+1]}}
			}
		}
		if lower == "-path" || lower == "-literalpath" || lower == "-filter" {
			i++
			continue
		}
		if strings.HasPrefix(a, "-") {
			continue
		}
		positional = append(positional, a)
	}
	if len(positional) >= 2 {
		return []cmdTarget{{op: op, raw: positional[len(positional)-1]}}
	}
	if len(positional) == 1 {
		return []cmdTarget{{op: op, raw: positional[0]}}
	}
	return nil
}
