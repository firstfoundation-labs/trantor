package committedtree

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
)

type snapshotMissJob struct {
	groupIdx int
	data     []byte
}

type snapshotMissGroup struct {
	entry         archiveEntry
	storePath     string
	targetIndices []int
}

func extractWithGitBuildSnapshot(parentCtx context.Context, repo, object, dir, tempParent string, paths []string, include func(string) bool, command commandFactory) error {
	files, targets, err := prepareFilteredTreeTargets(parentCtx, repo, object, dir, paths, include, command)
	if err != nil || len(files) == 0 {
		return err
	}

	storeParent := tempParent
	if storeParent == "" {
		storeParent = os.TempDir()
	}
	storeDir := filepath.Join(storeParent, "trantor-blob-store")

	storePaths := make([]string, len(files))
	for i, entry := range files {
		if validObjectID(entry.oid) {
			storePaths[i] = blobStorePath(storeDir, entry)
		}
	}

	missed := make([]bool, len(files))
	if err := linkStoredSnapshotFiles(parentCtx, files, targets, storePaths, missed); err != nil {
		return err
	}

	var (
		misses         []snapshotMissGroup
		missFiles      []archiveEntry
		missStorePaths []string
		byStorePath    = make(map[string]int)
	)
	for i, isMiss := range missed {
		if !isMiss {
			continue
		}
		sp := storePaths[i]
		if sp != "" {
			if idx, ok := byStorePath[sp]; ok {
				misses[idx].targetIndices = append(misses[idx].targetIndices, i)
				continue
			}
			byStorePath[sp] = len(misses)
			missStorePaths = append(missStorePaths, sp)
		}
		misses = append(misses, snapshotMissGroup{
			entry:         files[i],
			storePath:     sp,
			targetIndices: []int{i},
		})
		missFiles = append(missFiles, files[i])
	}
	if len(misses) == 0 {
		return nil
	}
	if parentCtx.Err() != nil {
		return extractionStopError(parentCtx)
	}
	if err := ensureParentDirs(missStorePaths); err != nil {
		return err
	}
	return populateAndLinkMisses(parentCtx, repo, misses, missFiles, targets, command)
}

func blobStorePath(storeDir string, entry archiveEntry) string {
	modeSuffix := "644"
	if entry.gitMode == executableFileMode {
		modeSuffix = "755"
	}
	return filepath.Join(storeDir, entry.oid[:2], entry.oid[2:]+"-"+modeSuffix)
}

func linkStoredSnapshotFiles(parentCtx context.Context, files []archiveEntry, targets, storePaths []string, missed []bool) error {
	ctx, cancel := context.WithCancel(parentCtx)
	defer cancel()

	var (
		nextIdx  atomic.Int64
		errOnce  sync.Once
		firstErr error
	)
	setErr := func(err error) {
		if err == nil {
			return
		}
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}

	workers := min(max(runtime.GOMAXPROCS(0)*2, 4), 16)
	if len(files) < workers {
		workers = len(files)
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for {
				if ctx.Err() != nil {
					return
				}
				i := int(nextIdx.Add(1) - 1)
				if i >= len(files) {
					return
				}
				storePath := storePaths[i]
				if storePath == "" {
					missed[i] = true
					continue
				}
				if err := os.Link(storePath, targets[i]); err == nil {
					continue
				}
				if _, statErr := os.Stat(storePath); statErr == nil {
					if err := copyFile(storePath, targets[i], blobFilePerm(files[i].gitMode)); err != nil {
						setErr(err)
						return
					}
					continue
				}
				missed[i] = true
			}
		}()
	}
	wg.Wait()

	if parentCtx.Err() != nil {
		return extractionStopError(parentCtx)
	}
	return firstErr
}

func populateAndLinkMisses(parentCtx context.Context, repo string, misses []snapshotMissGroup, missFiles []archiveEntry, targets []string, command commandFactory) error {
	ctx, cancel := context.WithCancel(parentCtx)
	defer cancel()

	jobs := make(chan snapshotMissJob, blobWriteQueueSize)
	var (
		errOnce  sync.Once
		firstErr error
	)
	setErr := func(err error) {
		if err == nil {
			return
		}
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}

	workers := min(max(runtime.GOMAXPROCS(0)*2, 4), 16)
	if len(misses) < workers {
		workers = len(misses)
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for job := range jobs {
				if ctx.Err() != nil {
					return
				}
				if err := populateMissGroup(misses[job.groupIdx], targets, job.data); err != nil {
					setErr(err)
					return
				}
			}
		}()
	}

	batchErr := forEachBlob(ctx, repo, missFiles, command, func(i int, data []byte) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		select {
		case jobs <- snapshotMissJob{groupIdx: i, data: data}:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	if batchErr != nil {
		cancel()
	}
	close(jobs)
	wg.Wait()

	if parentCtx.Err() != nil {
		return extractionStopError(parentCtx)
	}
	if firstErr != nil {
		return firstErr
	}
	return batchErr
}

func populateMissGroup(group snapshotMissGroup, targets []string, data []byte) error {
	if group.storePath == "" {
		for _, tIdx := range group.targetIndices {
			if err := writePrecreatedBlobFile(targets[tIdx], group.entry.gitMode, data); err != nil {
				return err
			}
		}
		return nil
	}
	perm := blobFilePerm(group.entry.gitMode)
	if err := writeStoredBlob(group.storePath, perm, data); err != nil {
		for _, tIdx := range group.targetIndices {
			if writeErr := writePrecreatedBlobFile(targets[tIdx], group.entry.gitMode, data); writeErr != nil {
				return writeErr
			}
		}
		return nil
	}
	for _, tIdx := range group.targetIndices {
		if err := os.Link(group.storePath, targets[tIdx]); err != nil {
			if writeErr := writePrecreatedBlobFile(targets[tIdx], group.entry.gitMode, data); writeErr != nil {
				return writeErr
			}
		}
	}
	return nil
}

func writeStoredBlob(storePath string, perm os.FileMode, data []byte) error {
	f, err := os.CreateTemp(filepath.Dir(storePath), filepath.Base(storePath)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := f.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Chmod(perm); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, storePath); err != nil {
		if _, statErr := os.Stat(storePath); statErr == nil {
			return nil
		}
		return err
	}
	cleanup = false
	return nil
}

func copyFile(src, dst string, perm os.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()

	out, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, perm|0o600)
	if err != nil {
		return err
	}
	_, copyErr := io.Copy(out, in)
	closeErr := out.Close()
	if copyErr != nil {
		return copyErr
	}
	return closeErr
}
