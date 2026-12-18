package conceptcatalog

import (
	"fmt"
	"path"
	"path/filepath"
	"strings"
)

// RegenerateFromMerged is the canonical generator entrypoint for the concept-union
// planner. It materializes treeish into a clean-room export, overlays the merged
// repo-relative bytes on top of it, and runs the same generator the freshness gate
// uses. It returns the rendered artifacts keyed by tracked path. Nothing is written
// to the source repository.
func RegenerateFromMerged(root, treeish string, merged map[string][]byte) (map[string][]byte, error) {
	for rel := range merged {
		clean := path.Clean(rel)
		// Backslash is a separator on Windows but an ordinary byte to path.Clean, so
		// reject it outright and then require the OS-local form to stay inside the tree.
		if strings.Contains(rel, `\`) || clean != rel || path.IsAbs(clean) || clean == "." || strings.HasPrefix(clean, "../") || clean == ".." || !filepath.IsLocal(filepath.FromSlash(rel)) {
			return nil, fmt.Errorf("merged path %q escapes the clean-room tree", rel)
		}
	}
	rendered, _, err := foldGitTreeInMemory(root, treeish, merged)
	return rendered, err
}
