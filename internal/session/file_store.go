package session

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"weak"
)

// descriptorFileMagic is the self-describing schema-header magic on the durable
// session ledger — the forward-compat header for the live-deployment upgrade
// seam (#3424, mirroring #3395's L3 cache-record magic+version header). A ledger
// whose Version carries this magic but a version this trantor build does not support
// is an INCOMPATIBLE SCHEMA JUMP across the version boundary, not corruption: the
// records are intact but unreadable by this binary, so the runtime refuses to
// start loudly (IncompatibleSchemaError) rather than quarantining them — because
// quarantine-and-start-empty would silently drop every live durable session
// across the upgrade seam, the exact loss the drain/cutover path exists to
// prevent. A version with no recognizable magic is still treated as genuine
// corruption and quarantined.
const descriptorFileMagic = "trantor.session-descriptors."

const descriptorFileVersion = descriptorFileMagic + "v1"

const (
	childRegistrationSchema       = "trantor-child-registration/1"
	descriptorStoreDefault        = "<UserConfigDir>/trantor/session-registry.json"
	childRegistrationStoreDefault = "<UserConfigDir>/trantor/child-registrations.jsonl"
)

// ledgerSchemaIncompatibleReason is the stable, greppable named reason surfaced
// when the durable session ledger's schema is incompatible with this build. It
// is the "refuses with a named reason rather than partially migrating" contract
// from #3424's acceptance criteria.
const ledgerSchemaIncompatibleReason = "LEDGER_SCHEMA_INCOMPATIBLE"

// IncompatibleSchemaError reports that the durable session ledger carries a
// well-formed schema header (descriptorFileMagic) at a version this trantor build
// does not support — an incompatible schema jump across a live-deployment
// upgrade seam (#3424). Unlike CorruptDescriptorFileError it is NOT quarantined:
// the records are intact but unreadable by this version, so the runtime refuses
// to start against them rather than partially migrating or silently dropping
// live sessions. Recover by rolling back to a trantor build that supports
// FileVersion, or by running a forward migration for Supported.
type IncompatibleSchemaError struct {
	FileVersion string
	Supported   string
}

func (e *IncompatibleSchemaError) Error() string {
	return fmt.Sprintf("%s: durable session ledger schema %q is incompatible with this trantor build (supports %q); refusing to start rather than dropping live sessions — roll back to a build that supports %q, or run a forward migration",
		ledgerSchemaIncompatibleReason, e.FileVersion, e.Supported, e.FileVersion)
}

// IsIncompatibleSchema reports whether err is a refuse-to-start incompatible
// schema jump on the durable session ledger. It is deliberately distinct from
// IsCorruptDescriptorFile: an incompatible jump must NOT be recovered by
// quarantine (which would drop live sessions), it must halt the upgrade loudly.
func IsIncompatibleSchema(err error) bool {
	var target *IncompatibleSchemaError
	return errors.As(err, &target)
}

// SchemaCollisionError reports that the descriptor store was pointed at a
// child-lineage ledger. It is not corruption: callers must leave the file in
// place and refuse startup.
type SchemaCollisionError struct {
	FoundSchema              string
	ExpectedSchema           string
	DescriptorDefault        string
	ChildRegistrationDefault string
}

func (e *SchemaCollisionError) Error() string {
	return fmt.Sprintf("session registry schema collision: the session registry path (TRANTOR_SESSION_REGISTRY/--session-registry) names schema %q, but the descriptor store requires schema %q; defaults are descriptor %s and child-registration %s; refusing without changing the lineage ledger",
		e.FoundSchema, e.ExpectedSchema, e.DescriptorDefault, e.ChildRegistrationDefault)
}

func (*SchemaCollisionError) schemaCollision() {}

// IsSchemaCollision reports whether err is a cross-store schema collision.
func IsSchemaCollision(err error) bool {
	var target *SchemaCollisionError
	return errors.As(err, &target)
}

// fileStoreFaultHook is a test-only crash-boundary seam. Production leaves it nil.
// Tests install it only in isolated helper processes, so concurrent callers never
// share mutable hook state.
var fileStoreFaultHook func(stage string)

// fileStoreSaveHook is a test-only observation seam invoked whenever saveLocked
// successfully commits a file write. Production leaves it nil (#14275).
var fileStoreSaveHook func()

func fileStoreBoundary(stage string) {
	if fileStoreFaultHook != nil {
		fileStoreFaultHook(stage)
	}
}

const (
	descriptorDocPrefix          = `{"version":"` + descriptorFileVersion + `","descriptors":[`
	descriptorDocSuffix          = "]}\n"
	defaultCoalesceFlushInterval = 250 * time.Millisecond
)

type fileSignature struct {
	exists  bool
	size    int64
	modUnix int64
	dev     uint64
	ino     uint64
}

type fileStoreOpKind uint8

const (
	fileOpPut fileStoreOpKind = iota
	fileOpMutate
	fileOpDelete
	fileOpSweep
)

type fileStoreBatch struct {
	done chan struct{}
	lead chan struct{}
	err  error
}

type fileStoreOp struct {
	kind       fileStoreOpKind
	id         string
	desc       Descriptor
	fn         func(prev Descriptor, ok bool) Descriptor
	ids        []string
	now        time.Time
	sync       bool
	cleanTemps bool
	result     Descriptor
	live       []Descriptor
	reaped     int
	opErr      error
}

type filePathCoord struct {
	ioMu         sync.Mutex
	disk         map[string]Descriptor
	diskJSON     map[string][]byte
	diskSorted   []string
	tempsCleaned bool

	qmu          sync.Mutex
	batchRunning bool
	pending      []*fileStoreOp
	nextBatch    *fileStoreBatch

	mu         sync.RWMutex
	loaded     bool
	diskSig    fileSignature
	live       map[string]Descriptor
	liveSorted []string
	dirty      map[string]Descriptor
	lastFlush  time.Time
	flushing   bool
}

var (
	filePathCoordsMu sync.Mutex
	filePathCoords   = make(map[string]weak.Pointer[filePathCoord])
)

func getFilePathCoord(path string) *filePathCoord {
	key := canonicalStorePath(path)
	filePathCoordsMu.Lock()
	defer filePathCoordsMu.Unlock()
	if wp, ok := filePathCoords[key]; ok {
		if c := wp.Value(); c != nil {
			return c
		}
	}
	c := &filePathCoord{}
	wp := weak.Make(c)
	filePathCoords[key] = wp
	runtime.AddCleanup(c, func(k string) {
		filePathCoordsMu.Lock()
		if cur, ok := filePathCoords[k]; ok && cur == wp {
			delete(filePathCoords, k)
		}
		filePathCoordsMu.Unlock()
	}, key)
	return c
}

// FileStore persists Descriptor rows into one JSON file. It is the production
// DescriptorStore for the live session registry: Put/Delete rewrite the small
// descriptor index, while List reads the current file back. The file is an index
// of drive state only, not a transcript.
type FileStore struct {
	path         string
	syncWrites   atomic.Bool
	tempsCleaned atomic.Bool

	coordOnce sync.Once
	coord     *filePathCoord
}

// NewFileStore returns a DescriptorStore backed by path.
func NewFileStore(path string) *FileStore {
	return &FileStore{path: path}
}

func (s *FileStore) SetSyncWrites(enabled bool) {
	if s == nil {
		return
	}
	s.syncWrites.Store(enabled)
}

func (s *FileStore) pathCoord() *filePathCoord {
	s.coordOnce.Do(func() {
		s.coord = getFilePathCoord(s.path)
	})
	return s.coord
}

func (s *FileStore) Flush() error {
	if s == nil || s.path == "" {
		return registryError("descriptor file path must be non-empty")
	}
	coord := s.pathCoord()
	coord.mu.RLock()
	hasWork := len(coord.dirty) > 0 || coord.flushing
	coord.mu.RUnlock()
	if !hasWork {
		return nil
	}
	return coord.applyBatch(s.path, s.syncWrites.Load(), nil)
}

// CorruptDescriptorFileError reports malformed or unsupported descriptor-index
// content. Callers may recover by quarantining the index: descriptors are a
// rebuildable projection of live session state, not the session transcript.
// Cause carries the normalized, privacy-safe corruption class so recovery
// observability never has to echo descriptor contents (#4658).
type CorruptDescriptorFileError struct {
	Cause RecoveryCause
	Err   error
}

func (e *CorruptDescriptorFileError) Error() string { return e.Err.Error() }
func (e *CorruptDescriptorFileError) Unwrap() error { return e.Err }

// IsCorruptDescriptorFile reports whether err means the descriptor index was
// readable but its contents could not be trusted.
func IsCorruptDescriptorFile(err error) bool {
	var target *CorruptDescriptorFileError
	return errors.As(err, &target)
}

func corruptDescriptorFileError(cause RecoveryCause, err error) error {
	return &CorruptDescriptorFileError{Cause: cause, Err: err}
}

type descriptorFile struct {
	Version     string       `json:"version"`
	Descriptors []Descriptor `json:"descriptors"`
}

type rawDescriptorFile struct {
	Version     string            `json:"version"`
	Descriptors []json.RawMessage `json:"descriptors"`
}

// Put writes one descriptor keyed by ID, replacing any prior row for that ID.
// The cross-process lock orders writers: for the same ID, the last Put that
// acquires the lock wins, regardless of the descriptor's embedded Rev value.
func (s *FileStore) Put(d Descriptor) error {
	if d.ID == "" {
		return errBlankDescriptorID
	}
	if s == nil || s.path == "" {
		return registryError("descriptor file path must be non-empty")
	}
	return s.pathCoord().submit(s.path, &fileStoreOp{
		kind:       fileOpPut,
		id:         d.ID,
		desc:       d,
		sync:       s.syncWrites.Load(),
		cleanTemps: !s.tempsCleaned.Swap(true),
	})
}

func (s *FileStore) Get(id string) (Descriptor, bool, error) {
	if s == nil || s.path == "" {
		return Descriptor{}, false, registryError("descriptor file path must be non-empty")
	}
	if id == "" {
		return Descriptor{}, false, nil
	}
	coord := s.pathCoord()
	sig, statErr := statDescriptorFile(s.path)
	if statErr == nil {
		coord.mu.RLock()
		if coord.loaded && coord.diskSig == sig {
			d, ok := coord.live[id]
			if ok {
				d = cloneDescriptor(d)
			}
			coord.mu.RUnlock()
			return d, ok, nil
		}
		coord.mu.RUnlock()
	}
	byID, err := coord.reloadFromDisk(s.path)
	if err != nil {
		return Descriptor{}, false, err
	}
	d, ok := byID[id]
	if ok {
		d = cloneDescriptor(d)
	}
	return d, ok, nil
}

func (s *FileStore) Mutate(id string, fn func(prev Descriptor, ok bool) Descriptor, allowCoalesce bool) (Descriptor, error) {
	if id == "" {
		return Descriptor{}, errBlankDescriptorID
	}
	if s == nil || s.path == "" {
		return Descriptor{}, registryError("descriptor file path must be non-empty")
	}
	coord := s.pathCoord()
	syncWrites := s.syncWrites.Load() || fileStoreFaultHook != nil
	if !allowCoalesce || syncWrites {
		op := &fileStoreOp{
			kind:       fileOpMutate,
			id:         id,
			fn:         fn,
			sync:       syncWrites,
			cleanTemps: !s.tempsCleaned.Swap(true),
		}
		if err := coord.submit(s.path, op); err != nil {
			return Descriptor{}, err
		}
		return op.result, nil
	}

	if err := coord.ensureLoaded(s.path); err != nil {
		return Descriptor{}, err
	}

	coord.mu.Lock()
	prev, existed := coord.live[id]
	if existed {
		prev = cloneDescriptor(prev)
	}
	d := fn(prev, existed)
	if d.ID == "" {
		coord.mu.Unlock()
		return Descriptor{}, errBlankDescriptorID
	}
	if isStructuralDescriptorChange(prev, existed, d) {
		coord.mu.Unlock()
		op := &fileStoreOp{
			kind:       fileOpMutate,
			id:         id,
			fn:         fn,
			sync:       false,
			cleanTemps: !s.tempsCleaned.Swap(true),
		}
		if err := coord.submit(s.path, op); err != nil {
			return Descriptor{}, err
		}
		return op.result, nil
	}

	stored := cloneDescriptor(d)
	if coord.live == nil {
		coord.live = make(map[string]Descriptor)
	}
	if coord.dirty == nil {
		coord.dirty = make(map[string]Descriptor)
	}
	coord.live[id] = stored
	coord.dirty[id] = stored
	if !existed {
		coord.liveSorted = nil
	}
	needFlush := !coord.flushing && (coord.lastFlush.IsZero() || time.Since(coord.lastFlush) >= defaultCoalesceFlushInterval)
	if needFlush {
		coord.flushing = true
	}
	coord.mu.Unlock()

	if needFlush {
		if err := coord.flushDirty(s.path, false); err != nil {
			return cloneDescriptor(stored), err
		}
	}
	return cloneDescriptor(stored), nil
}

// Delete removes id from the file. Deleting a missing id is a no-op.
func (s *FileStore) Delete(id string) error {
	return s.DeleteMany([]string{id})
}

// DeleteMany removes multiple ids from the file in a single transaction (single lock,
// single load, drop all matching stale rows, and single save). If none of the requested
// ids exist in the store, it performs a pure-read fast path and performs zero writes (#14275).
func (s *FileStore) DeleteMany(ids []string) error {
	if len(ids) == 0 {
		return nil
	}
	if s == nil || s.path == "" {
		return registryError("descriptor file path must be non-empty")
	}
	return s.pathCoord().submit(s.path, &fileStoreOp{
		kind:       fileOpDelete,
		ids:        ids,
		sync:       s.syncWrites.Load(),
		cleanTemps: !s.tempsCleaned.Swap(true),
	})
}

func (s *FileStore) List() ([]Descriptor, error) {
	if s == nil || s.path == "" {
		return nil, registryError("descriptor file path must be non-empty")
	}
	return s.snapshotSorted()
}

func (s *FileStore) ListAndSweep(now time.Time, bestEffortSweep bool) ([]Descriptor, int, error) {
	if s == nil || s.path == "" {
		return nil, 0, registryError("descriptor file path must be non-empty")
	}
	all, err := s.snapshotSorted()
	if err != nil {
		return nil, 0, err
	}
	hasStale := false
	for _, d := range all {
		if d.stale(now) {
			hasStale = true
			break
		}
	}
	if !hasStale {
		return all, 0, nil
	}
	op := &fileStoreOp{
		kind:       fileOpSweep,
		now:        now,
		sync:       s.syncWrites.Load(),
		cleanTemps: !s.tempsCleaned.Swap(true),
	}
	if err := s.pathCoord().submit(s.path, op); err != nil {
		if !bestEffortSweep {
			return nil, 0, err
		}
		live := make([]Descriptor, 0, len(all))
		for _, d := range all {
			if !d.stale(now) {
				live = append(live, d)
			}
		}
		return live, 0, nil
	}
	return op.live, op.reaped, nil
}

func (s *FileStore) snapshotSorted() ([]Descriptor, error) {
	coord := s.pathCoord()
	sig, statErr := statDescriptorFile(s.path)
	if statErr == nil {
		coord.mu.RLock()
		if coord.loaded && coord.diskSig == sig {
			var out []Descriptor
			if coord.liveSorted != nil {
				out = make([]Descriptor, 0, len(coord.liveSorted))
				for _, id := range coord.liveSorted {
					out = append(out, cloneDescriptor(coord.live[id]))
				}
			} else {
				out = make([]Descriptor, 0, len(coord.live))
				for _, d := range coord.live {
					out = append(out, cloneDescriptor(d))
				}
				sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
			}
			coord.mu.RUnlock()
			return out, nil
		}
		coord.mu.RUnlock()
	}
	byID, err := coord.reloadFromDisk(s.path)
	if err != nil {
		return nil, err
	}
	out := make([]Descriptor, 0, len(byID))
	for _, d := range byID {
		out = append(out, cloneDescriptor(d))
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

func (c *filePathCoord) ensureLoaded(path string) error {
	c.mu.RLock()
	loaded := c.loaded
	c.mu.RUnlock()
	if loaded {
		return nil
	}
	_, err := c.reloadFromDisk(path)
	return err
}

func (c *filePathCoord) reloadFromDisk(path string) (map[string]Descriptor, error) {
	c.ioMu.Lock()
	defer c.ioMu.Unlock()

	sigBefore, statBeforeErr := statDescriptorFile(path)
	if statBeforeErr == nil {
		c.mu.RLock()
		if c.loaded && c.diskSig == sigBefore {
			out := make(map[string]Descriptor, len(c.live))
			for k, v := range c.live {
				out[k] = v
			}
			c.mu.RUnlock()
			return out, nil
		}
		c.mu.RUnlock()
	}

	byID, rawByID, err := loadWithRawLocked(path)
	if err != nil {
		return nil, err
	}
	sigAfter, statAfterErr := statDescriptorFile(path)
	diskSorted := sortedDescriptorIDs(byID)

	c.mu.Lock()
	merged := make(map[string]Descriptor, len(byID)+len(c.dirty))
	for k, v := range byID {
		merged[k] = v
	}
	for k, v := range c.dirty {
		merged[k] = v
	}
	if statBeforeErr == nil && statAfterErr == nil && sigBefore == sigAfter {
		c.disk = byID
		c.diskJSON = rawByID
		c.diskSorted = diskSorted
		c.diskSig = sigAfter
		c.live = merged
		if len(c.dirty) == 0 {
			c.liveSorted = diskSorted
		} else {
			c.liveSorted = nil
		}
		c.loaded = true
	}
	out := make(map[string]Descriptor, len(merged))
	for k, v := range merged {
		out[k] = v
	}
	c.mu.Unlock()
	return out, nil
}

func (c *filePathCoord) flushDirty(path string, syncWrites bool) error {
	defer func() {
		c.mu.Lock()
		c.flushing = false
		c.mu.Unlock()
	}()
	return c.applyBatch(path, syncWrites, nil)
}

func (c *filePathCoord) submit(path string, op *fileStoreOp) error {
	c.qmu.Lock()
	var batch *fileStoreBatch
	isBatchHead := false
	if c.nextBatch == nil {
		batch = &fileStoreBatch{done: make(chan struct{}), lead: make(chan struct{}, 1)}
		c.nextBatch = batch
		isBatchHead = true
	} else {
		batch = c.nextBatch
	}
	c.pending = append(c.pending, op)
	leader := false
	if !c.batchRunning {
		c.batchRunning = true
		leader = true
	}
	c.qmu.Unlock()

	if leader {
		c.runBatch(path)
	} else if isBatchHead {
		select {
		case <-batch.lead:
			c.runBatch(path)
		case <-batch.done:
		}
	} else {
		<-batch.done
	}
	if op.opErr != nil {
		return op.opErr
	}
	return batch.err
}

func (c *filePathCoord) runBatch(path string) {
	c.qmu.Lock()
	ops := c.pending
	batch := c.nextBatch
	c.pending = nil
	c.nextBatch = nil
	c.qmu.Unlock()

	defer func() {
		close(batch.done)
		c.qmu.Lock()
		if next := c.nextBatch; next != nil {
			next.lead <- struct{}{}
		} else {
			c.batchRunning = false
		}
		c.qmu.Unlock()
	}()

	batch.err = c.applyBatch(path, false, ops)
}

func (c *filePathCoord) applyBatch(path string, syncWrites bool, ops []*fileStoreOp) error {
	c.ioMu.Lock()
	defer c.ioMu.Unlock()

	unlock, err := lockDescriptorFile(path)
	if err != nil {
		return err
	}
	defer unlock()

	sig, statErr := statDescriptorFile(path)

	c.mu.RLock()
	wasLoaded := c.loaded
	prevSig := c.diskSig
	c.mu.RUnlock()

	hit := statErr == nil && wasLoaded && prevSig == sig && c.disk != nil
	externalChange := statErr == nil && wasLoaded && prevSig != sig

	needCleanup := !c.tempsCleaned || externalChange
	for _, op := range ops {
		if op.cleanTemps {
			needCleanup = true
			break
		}
	}
	if needCleanup {
		if err := cleanupDescriptorTemps(path); err != nil {
			return err
		}
		c.tempsCleaned = true
	}

	if !hit {
		loaded, loadedJSON, loadErr := loadWithRawLocked(path)
		if loadErr != nil {
			return loadErr
		}
		c.disk = loaded
		c.diskJSON = loadedJSON
		c.diskSorted = sortedDescriptorIDs(loaded)
	}

	c.mu.Lock()
	pendingDirty := c.dirty
	c.dirty = nil
	c.mu.Unlock()

	restoreDirty := func() {
		if len(pendingDirty) == 0 {
			return
		}
		c.mu.Lock()
		if c.dirty == nil {
			c.dirty = make(map[string]Descriptor, len(pendingDirty))
		}
		for id, d := range pendingDirty {
			if _, newer := c.dirty[id]; !newer {
				c.dirty[id] = d
			}
		}
		c.mu.Unlock()
	}

	base := c.disk
	baseJSON := c.diskJSON
	baseSorted := c.diskSorted

	staged := make(map[string]Descriptor, len(pendingDirty)+len(ops))
	deleted := make(map[string]struct{})
	lookup := func(id string) (Descriptor, bool) {
		if _, isDel := deleted[id]; isDel {
			return Descriptor{}, false
		}
		if d, ok := staged[id]; ok {
			return d, true
		}
		d, ok := base[id]
		return d, ok
	}

	changed := false
	keysChanged := false
	for id, d := range pendingDirty {
		_, existed := base[id]
		staged[id] = d
		changed = true
		if !existed {
			keysChanged = true
		}
	}

	for _, op := range ops {
		if op.sync {
			syncWrites = true
		}
		switch op.kind {
		case fileOpPut:
			_, existed := lookup(op.id)
			d := cloneDescriptor(op.desc)
			delete(deleted, op.id)
			staged[op.id] = d
			op.result = cloneDescriptor(d)
			changed = true
			if !existed {
				keysChanged = true
			}
		case fileOpMutate:
			prev, existed := lookup(op.id)
			if existed {
				prev = cloneDescriptor(prev)
			}
			d := op.fn(prev, existed)
			if d.ID == "" {
				op.opErr = errBlankDescriptorID
				continue
			}
			d = cloneDescriptor(d)
			delete(deleted, op.id)
			staged[op.id] = d
			op.result = cloneDescriptor(d)
			changed = true
			if !existed {
				keysChanged = true
			}
		case fileOpDelete:
			for _, id := range op.ids {
				if _, existed := lookup(id); existed {
					delete(staged, id)
					deleted[id] = struct{}{}
					changed = true
					keysChanged = true
				}
			}
		case fileOpSweep:
			live := make([]Descriptor, 0, len(base)+len(staged))
			for id, d := range base {
				if _, isDel := deleted[id]; isDel {
					continue
				}
				if sd, ok := staged[id]; ok {
					d = sd
				}
				if d.stale(op.now) {
					delete(staged, id)
					deleted[id] = struct{}{}
					op.reaped++
					changed = true
					keysChanged = true
				} else {
					live = append(live, cloneDescriptor(d))
				}
			}
			for id, d := range staged {
				if _, inBase := base[id]; inBase {
					continue
				}
				if d.stale(op.now) {
					delete(staged, id)
					deleted[id] = struct{}{}
					op.reaped++
					changed = true
					keysChanged = true
				} else {
					live = append(live, cloneDescriptor(d))
				}
			}
			sort.Slice(live, func(i, j int) bool { return live[i].ID < live[j].ID })
			op.live = live
		}
	}

	if !changed {
		if !hit && statErr == nil {
			c.mu.Lock()
			merged := make(map[string]Descriptor, len(base)+len(c.dirty))
			for k, v := range base {
				merged[k] = v
			}
			for k, v := range c.dirty {
				merged[k] = v
			}
			c.live = merged
			if len(c.dirty) == 0 {
				c.liveSorted = baseSorted
			} else {
				c.liveSorted = nil
			}
			c.diskSig = sig
			c.loaded = true
			c.lastFlush = time.Now()
			c.mu.Unlock()
		} else {
			c.mu.Lock()
			c.lastFlush = time.Now()
			c.mu.Unlock()
		}
		return nil
	}

	stagedJSON := make(map[string][]byte, len(staged))
	for id, d := range staged {
		b, encErr := json.Marshal(d)
		if encErr != nil {
			restoreDirty()
			return fmt.Errorf("encode session descriptor file: %w", encErr)
		}
		stagedJSON[id] = b
	}

	nextSorted := baseSorted
	if keysChanged {
		nextSorted = make([]string, 0, len(base)+len(staged))
		for id := range base {
			if _, isDel := deleted[id]; isDel {
				continue
			}
			nextSorted = append(nextSorted, id)
		}
		for id := range staged {
			if _, inBase := base[id]; inBase {
				continue
			}
			nextSorted = append(nextSorted, id)
		}
		sort.Strings(nextSorted)
	}

	docBytes := assembleDescriptorDocument(nextSorted, baseJSON, stagedJSON)
	if saveErr := saveEncodedLocked(path, docBytes, syncWrites); saveErr != nil {
		restoreDirty()
		c.tempsCleaned = false
		return saveErr
	}

	if c.disk == nil {
		c.disk = make(map[string]Descriptor, len(nextSorted))
	}
	if c.diskJSON == nil {
		c.diskJSON = make(map[string][]byte, len(nextSorted))
	}
	for id := range deleted {
		delete(c.disk, id)
		delete(c.diskJSON, id)
	}
	for id, d := range staged {
		c.disk[id] = d
		c.diskJSON[id] = stagedJSON[id]
	}
	c.diskSorted = nextSorted

	newSig, newSigErr := statDescriptorFile(path)
	c.mu.Lock()
	if newSigErr == nil {
		if externalChange || !wasLoaded || c.live == nil {
			merged := make(map[string]Descriptor, len(c.disk)+len(c.dirty))
			for k, v := range c.disk {
				merged[k] = v
			}
			for k, v := range c.dirty {
				merged[k] = v
			}
			c.live = merged
		} else {
			for id := range deleted {
				if _, newer := c.dirty[id]; !newer {
					delete(c.live, id)
				}
			}
			for id, d := range staged {
				if _, newer := c.dirty[id]; !newer {
					c.live[id] = d
				}
			}
		}
		if len(c.dirty) == 0 {
			c.liveSorted = c.diskSorted
		} else {
			c.liveSorted = nil
		}
		c.diskSig = newSig
		c.loaded = true
	} else {
		c.loaded = false
	}
	c.lastFlush = time.Now()
	c.mu.Unlock()
	return nil
}

func loadWithRawLocked(path string) (map[string]Descriptor, map[string][]byte, error) {
	if path == "" {
		return nil, nil, registryError("descriptor file path must be non-empty")
	}
	b, err := readDescriptorFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return map[string]Descriptor{}, map[string][]byte{}, nil
	}
	if err != nil {
		return nil, nil, fmt.Errorf("read session descriptor file: %w", err)
	}
	if len(bytes.TrimSpace(b)) == 0 {
		return map[string]Descriptor{}, map[string][]byte{}, nil
	}
	if schema := lineageSchema(b); schema != "" {
		return nil, nil, &SchemaCollisionError{
			FoundSchema: schema, ExpectedSchema: descriptorFileVersion,
			DescriptorDefault: descriptorStoreDefault, ChildRegistrationDefault: childRegistrationStoreDefault,
		}
	}
	var doc rawDescriptorFile
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, nil, corruptDescriptorFileError(RecoveryCauseDecode, fmt.Errorf("decode session descriptor file: %w", err))
	}
	if doc.Version != descriptorFileVersion {
		if strings.HasPrefix(doc.Version, descriptorFileMagic) {
			return nil, nil, &IncompatibleSchemaError{FileVersion: doc.Version, Supported: descriptorFileVersion}
		}
		return nil, nil, corruptDescriptorFileError(RecoveryCauseVersion, fmt.Errorf("unsupported session descriptor file version %q", doc.Version))
	}
	byID := make(map[string]Descriptor, len(doc.Descriptors))
	rawByID := make(map[string][]byte, len(doc.Descriptors))
	var compactBuf bytes.Buffer
	for _, raw := range doc.Descriptors {
		var d Descriptor
		if err := json.Unmarshal(raw, &d); err != nil {
			return nil, nil, corruptDescriptorFileError(RecoveryCauseDecode, fmt.Errorf("decode session descriptor file: %w", err))
		}
		if d.ID == "" {
			return nil, nil, corruptDescriptorFileError(RecoveryCauseBlankID, errBlankDescriptorID)
		}
		compactBuf.Reset()
		if err := json.Compact(&compactBuf, raw); err != nil {
			return nil, nil, corruptDescriptorFileError(RecoveryCauseDecode, fmt.Errorf("decode session descriptor file: %w", err))
		}
		rawCopy := make([]byte, compactBuf.Len())
		copy(rawCopy, compactBuf.Bytes())
		byID[d.ID] = d
		rawByID[d.ID] = rawCopy
	}
	return byID, rawByID, nil
}

func lineageSchema(data []byte) string {
	for _, line := range bytes.Split(data, []byte{'\n'}) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		var header struct {
			Schema string `json:"schema"`
		}
		if json.Unmarshal(line, &header) != nil {
			return ""
		}
		if header.Schema == childRegistrationSchema || strings.HasPrefix(header.Schema, "trantor-child-registration/") || strings.HasPrefix(header.Schema, "trantor.sessionjournal.") {
			return header.Schema
		}
		return ""
	}
	return ""
}

func sortedDescriptorIDs(byID map[string]Descriptor) []string {
	keys := make([]string, 0, len(byID))
	for id := range byID {
		keys = append(keys, id)
	}
	sort.Strings(keys)
	return keys
}

func assembleDescriptorDocument(sortedIDs []string, baseJSON, stagedJSON map[string][]byte) []byte {
	total := len(descriptorDocPrefix) + len(descriptorDocSuffix)
	if len(sortedIDs) > 1 {
		total += len(sortedIDs) - 1
	}
	for _, id := range sortedIDs {
		if b := stagedJSON[id]; b != nil {
			total += len(b)
		} else {
			total += len(baseJSON[id])
		}
	}
	buf := make([]byte, 0, total)
	buf = append(buf, descriptorDocPrefix...)
	for i, id := range sortedIDs {
		if i > 0 {
			buf = append(buf, ',')
		}
		if b := stagedJSON[id]; b != nil {
			buf = append(buf, b...)
		} else {
			buf = append(buf, baseJSON[id]...)
		}
	}
	buf = append(buf, descriptorDocSuffix...)
	return buf
}

func saveEncodedLocked(path string, docBytes []byte, syncWrites bool) error {
	if path == "" {
		return registryError("descriptor file path must be non-empty")
	}
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".session-descriptors-*.tmp")
	if errors.Is(err, os.ErrNotExist) {
		if mkErr := os.MkdirAll(dir, 0o755); mkErr != nil {
			return fmt.Errorf("create session descriptor dir: %w", mkErr)
		}
		tmp, err = os.CreateTemp(dir, ".session-descriptors-*.tmp")
	}
	if err != nil {
		return fmt.Errorf("create session descriptor temp file: %w", err)
	}
	tmpName := tmp.Name()
	committed := false
	defer func() {
		if !committed {
			_ = os.Remove(tmpName)
		}
	}()

	if _, err := tmp.Write(docBytes); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("encode session descriptor file: %w", err)
	}
	fileStoreBoundary("encode")
	strictSync := syncWrites || fileStoreFaultHook != nil
	if strictSync {
		if err := tmp.Sync(); err != nil {
			_ = tmp.Close()
			return fmt.Errorf("flush session descriptor file: %w", err)
		}
	}
	fileStoreBoundary("flush")
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close session descriptor file: %w", err)
	}
	fileStoreBoundary("close")
	if err := replaceFileSync(tmpName, path, strictSync); err != nil {
		return err
	}
	committed = true
	fileStoreBoundary("commit")
	if fileStoreSaveHook != nil {
		fileStoreSaveHook()
	}
	return nil
}

// DriverName returns the driver identifier "file".
func (s *FileStore) DriverName() string { return "file" }

func init() {
	RegisterStoreDriver("file", &FileStore{})
}
