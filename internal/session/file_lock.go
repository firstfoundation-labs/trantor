package session

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

const descriptorLockTimeout = 10 * time.Second

func lockDescriptorFile(path string) (func(), error) {
	lockPath := path + ".lock"
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if errors.Is(err, os.ErrNotExist) {
		if mkErr := os.MkdirAll(filepath.Dir(path), 0o755); mkErr != nil {
			return nil, fmt.Errorf("create session descriptor dir: %w", mkErr)
		}
		f, err = os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	}
	if err != nil {
		return nil, fmt.Errorf("open session descriptor lock: %w", err)
	}
	if err := lockFile(f, descriptorLockTimeout); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("lock session descriptor file: %w", err)
	}
	return func() {
		_ = unlockFile(f)
		_ = f.Close()
	}, nil
}

func cleanupDescriptorTemps(path string) error {
	matches, err := filepath.Glob(filepath.Join(filepath.Dir(path), ".session-descriptors-*.tmp"))
	if err != nil {
		return fmt.Errorf("list stale session descriptor temp files: %w", err)
	}
	for _, name := range matches {
		if err := os.Remove(name); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("remove stale session descriptor temp file: %w", err)
		}
	}
	return nil
}
