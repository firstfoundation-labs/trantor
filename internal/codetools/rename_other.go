//go:build !windows

package codetools

import "os"

func renameReplacing(oldPath, newPath string) error {
	return os.Rename(oldPath, newPath)
}

func renameReplacingRoot(root *os.Root, oldRel, newRel string) error {
	return root.Rename(oldRel, newRel)
}
