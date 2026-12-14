package gitgraph

import (
	"bytes"
	"context"
	"os/exec"
	"strconv"
	"strings"
	"sync"

	"firstfoundation.si/trantor/pkg/sysproc"
)

var (
	sinceAsFilterOnce sync.Once
	hasSinceAsFilter  bool
)

func supportsSinceAsFilter() bool {
	sinceAsFilterOnce.Do(func() {
		cmd := exec.Command("git", "--version")
		sysproc.ConfigureBackground(cmd)
		out, err := cmd.Output()
		if err != nil {
			return
		}
		hasSinceAsFilter = ParseGitVersionAtLeast(string(out), 2, 37)
	})
	return hasSinceAsFilter
}

// ParseGitVersionAtLeast reports whether `git --version` output is at least maj.min.
func ParseGitVersionAtLeast(out string, maj, min int) bool {
	for _, field := range strings.Fields(out) {
		parts := strings.Split(field, ".")
		if len(parts) < 2 {
			continue
		}
		gotMaj, err1 := strconv.Atoi(parts[0])
		gotMin, err2 := strconv.Atoi(parts[1])
		if err1 != nil || err2 != nil {
			continue
		}
		return gotMaj > maj || (gotMaj == maj && gotMin >= min)
	}
	return false
}

// SinceFilterArg returns "--since-as-filter="+since when Git >= 2.37, else "--since="+since.
func SinceFilterArg(since string) string {
	if supportsSinceAsFilter() {
		return "--since-as-filter=" + since
	}
	return "--since=" + since
}

// LogSinceWithStdin runs a two-phase rev-list + log --stdin --no-walk=unsorted
// so --since-as-filter does not trigger full-history diff/numstat walks.
func LogSinceWithStdin(ctx context.Context, dir, since string, revArgs, logArgs []string) ([]byte, error) {
	revCmdArgs := make([]string, 0, 4+len(revArgs))
	revCmdArgs = append(revCmdArgs, "-C", dir, "rev-list", SinceFilterArg(since))
	revCmdArgs = append(revCmdArgs, revArgs...)
	revCmd := exec.CommandContext(ctx, "git", revCmdArgs...)
	sysproc.ConfigureBackground(revCmd)
	revOut, err := revCmd.Output()
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(revOut)) == 0 {
		return nil, nil
	}

	logCmdArgs := make([]string, 0, 5+len(logArgs))
	logCmdArgs = append(logCmdArgs, "-C", dir, "log", "--stdin", "--no-walk=unsorted")
	logCmdArgs = append(logCmdArgs, logArgs...)
	logCmd := exec.CommandContext(ctx, "git", logCmdArgs...)
	sysproc.ConfigureBackground(logCmd)
	logCmd.Stdin = bytes.NewReader(revOut)
	return logCmd.Output()
}
