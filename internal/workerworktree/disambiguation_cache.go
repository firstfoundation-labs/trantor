package workerworktree

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/conceptcatalog"
	"firstfoundation.si/trantor/internal/conceptcatalog/scorecard"
)

func materializeDisambiguationArchive(ctx context.Context, repo, tree, dst string, setSubphase func(string)) (string, error) {
	setSubphase("git-archive")
	stream, err := runDisambiguationArchive(ctx, repo, tree)
	if err != nil {
		return "", err
	}
	if stream.Reader == nil || stream.Wait == nil {
		if stream.Reader != nil {
			_ = stream.Reader.Close()
		}
		if stream.Wait != nil {
			_ = stream.Wait()
		}
		return "", errors.New("git archive returned an incomplete stream")
	}

	h := newDisambiguationArchiveHash()
	tee := io.TeeReader(stream.Reader, h)
	setSubphase("extract-archive")
	extractErr := extractTarReaderBounded(ctx, tee, dst)

	var drainErr error
	if extractErr == nil {
		// tar.Reader stops at the end marker; drain padding and trailing bytes
		// through the same hash so the identity covers every byte of the stream.
		setSubphase("git-archive")
		_, drainErr = copyBounded(ctx, io.Discard, tee)
	}
	closeErr := stream.Reader.Close()
	waitErr := stream.Wait()
	if extractErr != nil {
		// Preserve the failing subphase even though joining the producer is
		// mandatory before returning.
		setSubphase("extract-archive")
	}
	// The producer's failure reaches the reader through the pipe and again from
	// Wait; keep one copy so the diagnosis is not repeated.
	if extractErr != nil && errors.Is(extractErr, waitErr) {
		extractErr = nil
	}
	if err := errors.Join(extractErr, drainErr, closeErr, waitErr); err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

type disambiguationCacheEntry struct {
	Schema  string                `json:"schema"`
	Key     string                `json:"key"`
	Witness DisambiguationWitness `json:"witness"`
}

func disambiguationArchiveCacheKey(archive []byte) string {
	h := newDisambiguationArchiveHash()
	h.Write(archive)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func newDisambiguationArchiveHash() hash.Hash {
	h := sha256.New()
	io.WriteString(h, disambiguationCacheSchema)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerConfig)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerVersion)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerSources)
	h.Write([]byte{0})
	return h
}

func disambiguationCacheKey(treeID string) string {
	h := sha256.New()
	io.WriteString(h, disambiguationCacheSchema)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerConfig)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerVersion)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerSources)
	h.Write([]byte{0})
	io.WriteString(h, treeID)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func readCachedDisambiguation(path, key string) (DisambiguationWitness, string, bool) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return DisambiguationWitness{}, "not-found", false
	}
	if err != nil {
		return DisambiguationWitness{}, "read-error", false
	}
	var entry disambiguationCacheEntry
	if json.Unmarshal(data, &entry) != nil {
		return DisambiguationWitness{}, "corrupt", false
	}
	if entry.Schema != disambiguationCacheSchema || entry.Key != key {
		return DisambiguationWitness{}, "mismatch", false
	}
	return entry.Witness, "content-addressed", true
}

const (
	disambiguationCacheTTL        = 14 * 24 * time.Hour
	disambiguationCacheMaxEntries = 512
)

func writeCachedDisambiguation(path, key string, witness DisambiguationWitness) error {
	witness.Tree, witness.CacheIdentity, witness.CacheState, witness.CacheReason, witness.ScratchCleanup = "", "", "", "", ""
	data, err := json.Marshal(disambiguationCacheEntry{Schema: disambiguationCacheSchema, Key: key, Witness: witness})
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), key+"-*.tmp")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if _, err = tmp.Write(data); err == nil {
		err = tmp.Close()
	} else {
		_ = tmp.Close()
	}
	if err != nil {
		return err
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.Rename(name, path); err != nil {
		return err
	}
	pruneDisambiguationCache(filepath.Dir(path), filepath.Base(path), time.Now(), disambiguationCacheTTL, disambiguationCacheMaxEntries)
	return nil
}

func pruneDisambiguationCache(dir, keepName string, now time.Time, ttl time.Duration, maxEntries int) int {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	type cacheFile struct {
		name    string
		path    string
		modTime time.Time
	}
	var survivors []cacheFile
	removed := 0
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		name := entry.Name()
		fullPath := filepath.Join(dir, name)
		if name != keepName && ttl > 0 && now.Sub(info.ModTime()) > ttl {
			if os.Remove(fullPath) == nil {
				removed++
			}
			continue
		}
		survivors = append(survivors, cacheFile{name: name, path: fullPath, modTime: info.ModTime()})
	}
	if maxEntries > 0 && len(survivors) > maxEntries {
		sort.Slice(survivors, func(i, j int) bool {
			if survivors[i].name == keepName && survivors[j].name != keepName {
				return true
			}
			if survivors[j].name == keepName && survivors[i].name != keepName {
				return false
			}
			if !survivors[i].modTime.Equal(survivors[j].modTime) {
				return survivors[i].modTime.After(survivors[j].modTime)
			}
			return survivors[i].name > survivors[j].name
		})
		for _, f := range survivors[maxEntries:] {
			if f.name == keepName {
				continue
			}
			if os.Remove(f.path) == nil {
				removed++
			}
		}
	}
	return removed
}

type disambiguationTreeEntry struct {
	Mode     string
	ObjectID string
	Size     int64
	Path     string
}

var disambiguationSkipDir = map[string]bool{
	".git": true, ".cache": true, "node_modules": true, "testdata": true,
	"_registry": true, "__pycache__": true, ".pytest_cache": true,
	".ruff_cache": true, "vendor": true, ".dispatch-runs": true,
	".goal-runs": true,
}

const disambiguationMaxCorpusBytes = 512 * 1024

func defaultDisambiguationAnalyzer(ctx context.Context, root, generated string) ([]byte, error) {
	p, err := scorecard.Generate(ctx, root, "", generated)
	if err != nil {
		return nil, err
	}
	return json.Marshal(p.Summary())
}

func isDefaultDisambiguationAnalyzer() bool {
	if runAnalyzer == nil {
		return false
	}
	return reflect.ValueOf(runAnalyzer).Pointer() == reflect.ValueOf(defaultDisambiguationAnalyzer).Pointer()
}

func computeDisambiguationWitness(ctx context.Context, repo, treeID string, w DisambiguationWitness, setSubphase func(string)) (result DisambiguationWitness, complete bool) {
	if isDefaultDisambiguationAnalyzer() {
		return computeDisambiguationWitnessInMemory(ctx, repo, treeID, w, setSubphase)
	}
	setSubphase("scratch-tree")
	tmp, release, err := createDisambiguationScratch()
	if err != nil {
		w.Detail = err.Error()
		return w, false
	}
	defer func() {
		if err := release(); err != nil {
			result.ScratchCleanup = err.Error()
		}
	}()
	out := filepath.Join(tmp, "tree")
	// Keep the stable subphase name used by timeout diagnostics. The old
	// implementation extracted every tracked blob from a whole-tree archive;
	// this now projects only the scorecard's exact corpus from Git objects.
	setSubphase("extract-archive")
	if err = materializeDisambiguationTree(ctx, repo, treeID, out); err != nil {
		w.Detail = fmt.Sprintf("materialize candidate tree: %v", err)
		return w, false
	}
	setSubphase("concept-invariant")
	inv, err := checkInvariantBounded(ctx, out, setSubphase)
	if err != nil {
		w.Detail = err.Error()
		return w, false
	}
	w.Fresh = inv.Freshness.Fresh
	w.SemanticValid = inv.SemanticValid
	w.CriticalClean = inv.CriticalClean
	w.ClarityDebt = inv.ClarityDebt
	w.Coverage = inv.Coverage
	w.CoverageDebt = inv.CoverageDebt
	w.FamilyCoverage = inv.FamilyCoverage
	w.Detail = inv.Detail
	return w, true
}

// disambiguationWriteWorkers bounds concurrent directory creates and blob
// writes. File creation on a loaded workstation is latency-bound (per-create
// filesystem scanning), so a small pool overlaps those waits; it is a variable
// so the measurement harness can sweep it.
var disambiguationWriteWorkers = min(16, runtime.NumCPU())

func materializeDisambiguationTree(ctx context.Context, repo, treeID, dst string) error {
	listing, err := listDisambiguationTree(ctx, repo, treeID)
	if err != nil {
		return err
	}
	entries, err := parseDisambiguationTree(listing)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dst, 0755); err != nil {
		return err
	}
	corpus := make([]disambiguationTreeEntry, 0, len(entries))
	targets := make([]string, 0, len(entries))
	dirSet := make(map[string]struct{})
	for _, entry := range entries {
		if !disambiguationCorpusPath(entry.Path, entry.Size) {
			continue
		}
		target, err := disambiguationTarget(dst, entry.Path)
		if err != nil {
			return err
		}
		corpus = append(corpus, entry)
		targets = append(targets, target)
		dirSet[filepath.Dir(target)] = struct{}{}
	}
	dirs := make([]string, 0, len(dirSet))
	for dir := range dirSet {
		dirs = append(dirs, dir)
	}
	if err := forEachBounded(ctx, disambiguationWriteWorkers, len(dirs), func(_ context.Context, i int) error {
		return os.MkdirAll(dirs[i], 0755)
	}); err != nil {
		return err
	}
	return forEachBounded(ctx, disambiguationWriteWorkers, len(corpus), func(ctx context.Context, i int) error {
		entry := corpus[i]
		body, err := readDisambiguationObject(ctx, repo, entry.ObjectID)
		if err != nil {
			return fmt.Errorf("read %s: %w", entry.Path, err)
		}
		if int64(len(body)) != entry.Size {
			return fmt.Errorf("read %s: blob size %d, want %d", entry.Path, len(body), entry.Size)
		}
		mode := os.FileMode(0644)
		if entry.Mode == "100755" {
			mode = 0755
		}
		return os.WriteFile(targets[i], body, mode)
	})
}

// forEachBounded runs fn(i) for i in [0,n) on at most workers goroutines. It
// returns the first error from fn (cancelling the rest) or the context error
// if ctx ends first, and only returns once every goroutine it started has
// exited.
func forEachBounded(ctx context.Context, workers, n int, fn func(ctx context.Context, i int) error) error {
	if n == 0 {
		return ctx.Err()
	}
	workers = max(1, min(workers, n))
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	jobs := make(chan int)
	var (
		wg       sync.WaitGroup
		errOnce  sync.Once
		firstErr error
	)
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if runCtx.Err() != nil {
					continue
				}
				if err := fn(runCtx, i); err != nil {
					fail(err)
				}
			}
		}()
	}
feed:
	for i := range n {
		select {
		case jobs <- i:
		case <-runCtx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	return ctx.Err()
}

func parseDisambiguationTree(listing []byte) ([]disambiguationTreeEntry, error) {
	records := bytes.Split(listing, []byte{0})
	entries := make([]disambiguationTreeEntry, 0, len(records))
	for _, record := range records {
		if len(record) == 0 {
			continue
		}
		parts := bytes.SplitN(record, []byte{'\t'}, 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("malformed git ls-tree record %q", record)
		}
		meta := strings.Fields(string(parts[0]))
		if len(meta) != 4 || meta[1] != "blob" {
			continue
		}
		size, err := strconv.ParseInt(meta[3], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("parse git ls-tree size %q: %w", meta[3], err)
		}
		path := string(parts[1])
		if _, err := disambiguationTarget(".", path); err != nil {
			return nil, err
		}
		entries = append(entries, disambiguationTreeEntry{Mode: meta[0], ObjectID: meta[2], Size: size, Path: path})
	}
	return entries, nil
}

// landgate:noreader
func disambiguationCorpusPath(path string, size int64) bool {
	path = filepath.ToSlash(path)
	required := path == disambiguationAnalyzerContractPath ||
		path == "tools/concept_disambiguation_scorecard.data/_meta.json" ||
		path == filepath.ToSlash(conceptcatalog.GeneratedReadme) ||
		path == filepath.ToSlash(conceptcatalog.GeneratedIndex)
	if required {
		return true
	}
	if size > disambiguationMaxCorpusBytes {
		return false
	}
	parts := strings.Split(path, "/")
	for _, part := range parts {
		if disambiguationSkipDir[part] {
			return false
		}
	}
	if strings.HasPrefix(path, "tools/concept_disambiguation_scorecard.data/") && strings.HasSuffix(path, ".json") {
		return true
	}
	if strings.HasPrefix(path, "docs/") && strings.HasSuffix(path, ".md") {
		return true
	}
	switch path {
	case "CLAIMS.md", "ARCHITECTURE.md", "README.md", "AGENTS.md", "INDEX.md", "GLOSSARY.md":
		return true
	}
	return (strings.HasPrefix(path, "internal/") || strings.HasPrefix(path, "cmd/")) &&
		strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go")
}

func disambiguationTarget(root, path string) (string, error) {
	clean := filepath.Clean(filepath.FromSlash(path))
	if filepath.IsAbs(clean) || clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("unsafe tree path %q", path)
	}
	return filepath.Join(root, clean), nil
}

// checkInvariantBounded is the context-aware equivalent of
// conceptcatalog.CheckInvariant for the isolated land path. It deliberately
// drives the scorecard once for both the verdict and the generated doc folder:
// the same fold supplies the semantic/coverage verdict and the artifacts used
// for freshness, and the fold observes the pre-CAS deadline between phases.
// landgate:noreader
func checkInvariantBounded(ctx context.Context, root string, setSubphase func(string)) (conceptcatalog.InvariantResult, error) {
	out, err := os.MkdirTemp("", "trantor-concept-fresh-*")
	if err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	defer os.RemoveAll(out)
	generated := filepath.Join(out, "generated")

	setSubphase("scorecard-command")
	payloadBytes, runErr := runAnalyzer(ctx, root, generated)
	if err := ctx.Err(); err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	if runErr != nil {
		if _, ok := runErr.(*exec.ExitError); !ok {
			return conceptcatalog.InvariantResult{}, runErr
		}
	}

	setSubphase("generated-freshness")
	fresh := conceptcatalog.FreshnessResult{Fresh: true, Regenerate: conceptcatalog.RegenerateCommand}
	for _, artifact := range []struct {
		tracked string
		name    string
	}{
		{tracked: conceptcatalog.GeneratedReadme, name: "README.md"},
		{tracked: conceptcatalog.GeneratedIndex, name: "INDEX.md"},
	} {
		expected, readErr := os.ReadFile(filepath.Join(generated, artifact.name))
		if readErr != nil {
			if runErr != nil {
				return conceptcatalog.InvariantResult{}, fmt.Errorf("analyzer contract missing generated %s after %w: %v", artifact.name, runErr, readErr)
			}
			return conceptcatalog.InvariantResult{}, fmt.Errorf("analyzer contract missing generated %s: %w", artifact.name, readErr)
		}
		actual, readErr := os.ReadFile(filepath.Join(root, filepath.FromSlash(artifact.tracked)))
		if readErr != nil || !bytes.Equal(normalizeDisambiguationNewlines(actual), normalizeDisambiguationNewlines(expected)) {
			fresh.Fresh = false
			fresh.StalePaths = append(fresh.StalePaths, artifact.tracked)
		}
	}
	sort.Strings(fresh.StalePaths)

	inv := conceptcatalog.InvariantResult{
		Freshness: fresh, SemanticValid: true, CriticalClean: true, FamilyCoverage: map[string]float64{},
	}
	setSubphase("catalog-validation")
	cat, loadErr := conceptcatalog.Load(root)
	if loadErr != nil {
		inv.SemanticValid = false
		inv.Detail = loadErr.Error()
	} else if diagnostics := conceptcatalog.Validate(cat); len(diagnostics) > 0 {
		inv.SemanticValid = false
		encoded, _ := json.Marshal(diagnostics)
		inv.Detail = string(encoded)
	}

	setSubphase("scorecard-decode")
	var payload struct {
		OK     bool   `json:"ok"`
		Reason string `json:"reason"`
		Corpus struct {
			CoverageDebt int `json:"coverage_debt"`
			ClarityDebt  int `json:"clarity_defects"`
			Coverage     struct {
				CoveragePct float64 `json:"coverage_pct"`
				PerFamily   []struct {
					Family     string `json:"family"`
					Discovered int    `json:"discovered"`
					Covered    int    `json:"covered"`
				} `json:"per_family"`
			} `json:"coverage"`
		} `json:"corpus"`
	}
	if err := json.Unmarshal(payloadBytes, &payload); err != nil {
		if runErr != nil {
			return inv, fmt.Errorf("decode scorecard after analyzer exit %w: %v", runErr, err)
		}
		return inv, fmt.Errorf("decode scorecard: %w", err)
	}
	inv.ClarityDebt = payload.Corpus.ClarityDebt
	inv.CriticalClean = inv.SemanticValid && inv.ClarityDebt == 0
	inv.Coverage = payload.Corpus.Coverage.CoveragePct
	inv.CoverageDebt = payload.Corpus.CoverageDebt
	for _, family := range payload.Corpus.Coverage.PerFamily {
		if family.Discovered > 0 {
			inv.FamilyCoverage[family.Family] = 100 * float64(family.Covered) / float64(family.Discovered)
		}
	}
	if !payload.OK && inv.Detail == "" {
		inv.Detail = payload.Reason
	}
	return inv, nil
}

func normalizeDisambiguationNewlines(b []byte) []byte {
	return bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n"))
}

func extractTar(archive []byte, dst string) error {
	return extractTarBounded(context.Background(), archive, dst)
}

func extractTarBounded(ctx context.Context, archive []byte, dst string) error {
	return extractTarReaderBounded(ctx, bytes.NewReader(archive), dst)
}

func extractTarReaderBounded(ctx context.Context, archive io.Reader, dst string) error {
	if err := os.MkdirAll(dst, 0755); err != nil {
		return err
	}
	tr := tar.NewReader(archive)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		h, e := tr.Next()
		if errors.Is(e, io.EOF) {
			break
		}
		if e != nil {
			return e
		}
		clean := filepath.Clean(filepath.FromSlash(h.Name))
		if filepath.IsAbs(clean) || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
			return fmt.Errorf("unsafe archive path %q", h.Name)
		}
		target := filepath.Join(dst, clean)
		if h.FileInfo().IsDir() {
			if e := os.MkdirAll(target, 0755); e != nil {
				return e
			}
			continue
		}
		if h.Typeflag != tar.TypeReg && h.Typeflag != tar.TypeRegA {
			continue
		}
		if e := os.MkdirAll(filepath.Dir(target), 0755); e != nil {
			return e
		}
		f, e := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, h.FileInfo().Mode())
		if e != nil {
			return e
		}
		_, copyErr := copyBounded(ctx, f, tr)
		closeErr := f.Close()
		if copyErr != nil {
			return copyErr
		}
		if closeErr != nil {
			return closeErr
		}
	}
	return nil
}

func copyBounded(ctx context.Context, dst io.Writer, src io.Reader) (int64, error) {
	buf := make([]byte, 64*1024)
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			return total, err
		}
		n, readErr := src.Read(buf)
		if n > 0 {
			written, writeErr := dst.Write(buf[:n])
			total += int64(written)
			if writeErr != nil {
				return total, writeErr
			}
			if written != n {
				return total, io.ErrShortWrite
			}
		}
		if errors.Is(readErr, io.EOF) {
			return total, nil
		}
		if readErr != nil {
			return total, readErr
		}
	}
}
