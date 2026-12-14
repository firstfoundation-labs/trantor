package workerworktree

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/flock"
)

const (
	landingLockFileName   = "trantor-land.lock"
	landingLockMinBackoff = 10 * time.Millisecond
	landingLockMaxBackoff = 250 * time.Millisecond
	landingLockWait       = 60 * time.Second
)

// LandingQueue provides a serialized landing coordinator backing landing operations
// per repository root to prevent thundering-herd livelocks under high concurrency (#11235).
type LandingQueue struct {
	mu       sync.Mutex
	locks    map[string]*sync.Mutex
	lockWait time.Duration
}

// NewLandingQueue creates an initialized LandingQueue.
func NewLandingQueue() *LandingQueue {
	return &LandingQueue{
		locks: make(map[string]*sync.Mutex),
	}
}

// DefaultLandingQueue is the default serialized landing coordinator.
var DefaultLandingQueue = NewLandingQueue()

func LandingLockPath(root string) string {
	commonDir := resolveCommonGitDir(root)
	if commonDir == "" {
		return ""
	}
	return filepath.Join(commonDir, landingLockFileName)
}

func resolveCommonGitDir(root string) string {
	trimmed := strings.TrimSpace(root)
	if trimmed == "" {
		return ""
	}
	cleanRoot := filepath.Clean(trimmed)
	if abs, err := filepath.Abs(cleanRoot); err == nil {
		cleanRoot = abs
	}
	dotGit := filepath.Join(cleanRoot, ".git")
	info, err := os.Stat(dotGit)
	if err != nil {
		return ""
	}
	var gitDir string
	if info.IsDir() {
		gitDir = dotGit
	} else {
		data, err := os.ReadFile(dotGit)
		if err != nil {
			return ""
		}
		firstLine, _, _ := strings.Cut(string(data), "\n")
		line := strings.TrimSpace(firstLine)
		rest, ok := strings.CutPrefix(line, "gitdir:")
		if !ok {
			return ""
		}
		gd := filepath.FromSlash(strings.TrimSpace(rest))
		if gd == "" {
			return ""
		}
		if !filepath.IsAbs(gd) {
			gd = filepath.Join(cleanRoot, gd)
		}
		gitDir = filepath.Clean(gd)
	}
	commonDir := gitDir
	if cb, err := os.ReadFile(filepath.Join(gitDir, "commondir")); err == nil {
		firstLine, _, _ := strings.Cut(string(cb), "\n")
		cd := filepath.FromSlash(strings.TrimSpace(firstLine))
		if cd != "" {
			if !filepath.IsAbs(cd) {
				cd = filepath.Join(gitDir, cd)
			}
			commonDir = filepath.Clean(cd)
		}
	}
	st, err := os.Stat(commonDir)
	if err != nil || !st.IsDir() {
		return ""
	}
	return commonDir
}

func (q *LandingQueue) repoMutex(root string) *sync.Mutex {
	key := canonicalComparisonPath(root)
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.locks == nil {
		q.locks = make(map[string]*sync.Mutex)
	}
	m, ok := q.locks[key]
	if !ok {
		m = &sync.Mutex{}
		q.locks[key] = m
	}
	return m
}

func acquireLandingFileLock(lockPath string, waitTimeout time.Duration) (*os.File, error) {
	if waitTimeout <= 0 {
		waitTimeout = landingLockWait
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, poolLockFilePerm)
	if err != nil {
		return nil, fmt.Errorf("open landing lock %s: %w", lockPath, err)
	}
	deadline := time.Now().Add(waitTimeout)
	backoff := landingLockMinBackoff
	for {
		err = flock.TryLock(f)
		if err == nil {
			_ = f.Truncate(0)
			_, _ = f.WriteAt([]byte(strconv.Itoa(os.Getpid())+"\n"), 0)
			return f, nil
		}
		if !errors.Is(err, flock.ErrLockBusy) {
			_ = f.Close()
			return nil, fmt.Errorf("acquire landing lock %s: %w", lockPath, err)
		}
		rem := time.Until(deadline)
		if rem <= 0 {
			_ = f.Close()
			return nil, fmt.Errorf("landing lock busy after %s (%s): %w", waitTimeout, lockPath, flock.ErrLockBusy)
		}
		time.Sleep(jitteredLandingBackoff(backoff, rem))
		backoff *= 2
		if backoff > landingLockMaxBackoff {
			backoff = landingLockMaxBackoff
		}
	}
}

func jitteredLandingBackoff(backoff, rem time.Duration) time.Duration {
	if backoff <= 0 {
		backoff = landingLockMinBackoff
	}
	half := backoff / 2
	jitter := time.Duration(0)
	if half > 0 {
		jitter = time.Duration(rand.Int64N(int64(half) + 1))
	}
	sleep := half + jitter
	if sleep > rem {
		sleep = rem
	}
	return sleep
}

func (q *LandingQueue) TryLock(root string) (func(), error) {
	lockPath := LandingLockPath(root)
	key := root
	if lockPath != "" {
		key = filepath.Dir(lockPath)
	}
	m := q.repoMutex(key)
	m.Lock()
	var lockFile *os.File
	if lockPath != "" {
		var err error
		lockFile, err = acquireLandingFileLock(lockPath, q.lockWait)
		if err != nil {
			m.Unlock()
			return nil, err
		}
	}
	var once sync.Once
	return func() {
		once.Do(func() {
			// Keep lockfile on disk and drop the OS lock before unlocking m so waiting peers lock one stable file.
			if lockFile != nil {
				_ = flock.Unlock(lockFile)
				_ = lockFile.Close()
			}
			m.Unlock()
		})
	}, nil
}

func (q *LandingQueue) Lock(root string) func() {
	unlock, err := q.TryLock(root)
	if err != nil {
		return func() {}
	}
	return unlock
}

func lockBusyResult(err error) Result {
	return Result{
		OK:        false,
		Code:      LandResultReconciliationRequired,
		Preserved: true,
		Reason:    "LOCK_BUSY",
		Detail:    err.Error(),
	}
}

func (q *LandingQueue) Coordinate(root string, op func() Result) Result {
	unlock, err := q.TryLock(root)
	if err != nil {
		return lockBusyResult(err)
	}
	defer unlock()
	return op()
}

func (q *LandingQueue) Enqueue(root string, op func() (Result, error)) (Result, error) {
	unlock, err := q.TryLock(root)
	if err != nil {
		return lockBusyResult(err), err
	}
	defer unlock()
	return op()
}
