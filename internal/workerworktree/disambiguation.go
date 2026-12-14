package workerworktree

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/committedtree"
	"firstfoundation.si/trantor/internal/conceptcatalog"
	"firstfoundation.si/trantor/internal/conceptcatalog/scorecard"
	"firstfoundation.si/trantor/internal/gitbroker"
	"firstfoundation.si/trantor/internal/processalive"
	"firstfoundation.si/trantor/internal/processstart"
	"firstfoundation.si/trantor/internal/windowgate"
)

const (
	// DisambiguationTimeoutEnv is the explicit bootstrap-only recovery knob for a
	// cold whole-tree oracle. It changes only the shared deadline around the same
	// three witnesses; it never skips, retries, or weakens one.
	DisambiguationTimeoutEnv = "TRANTOR_WORKTREE_DISAMBIGUATION_TIMEOUT_MS"

	// DisambiguationTimeoutCode is the stable machine-readable diagnosis for a
	// whole-tree witness that exceeded the single pre-CAS deadline.
	DisambiguationTimeoutCode = "DISAMBIGUATION_TIMEOUT"

	// DisambiguationApplicabilityCode identifies a pre-CAS failure while
	// deciding whether the selected Git trees carry the analyzer contract.
	DisambiguationApplicabilityCode = "DISAMBIGUATION_APPLICABILITY"

	// One deadline covers all three whole-tree witnesses together. The work is
	// intentionally bounded well below the 20+ minute stalls seen in #9579 while
	// leaving ample room for the normal full-corpus scan on a busy workstation.
	defaultDisambiguationTimeout = 2 * time.Minute
	maxDisambiguationTimeout     = 15 * time.Minute
)

const disambiguationAnalyzerContractPath = "tools/concept_disambiguation_scorecard.py"

var disambiguationCacheLockStripes = func() (stripes [64]chan struct{}) {
	for i := range stripes {
		stripes[i] = make(chan struct{}, 1)
	}
	return stripes
}()

const (
	disambiguationRecoveryDefault  = "default"
	disambiguationRecoveryExplicit = "explicit_bounded_override"
	disambiguationRecoveryInvalid  = "invalid_explicit_override"
)

// DisambiguationDiagnostic identifies the exact witness and expensive subphase
// that stopped a land. It is nested in the existing witness receipt so callers
// gain typed detail without weakening or bypassing any invariant.
type DisambiguationDiagnostic struct {
	Code      string `json:"code"`
	Witness   string `json:"witness"`
	Subphase  string `json:"subphase"`
	TimeoutMS int64  `json:"timeout_ms,omitempty"`
	// Recoverable names an incomplete deadline result, never an oracle verdict
	// or permission to retry automatically. Recovery preserves every witness.
	Recoverable bool   `json:"recoverable,omitempty"`
	Recovery    string `json:"recovery,omitempty"`
}

// DisambiguationTimeoutReceipt makes the deadline authority explicit on every
// whole-tree witness result. RequestedTimeoutMS is null on the ordinary path
// and when a malformed request cannot be safely represented as an integer.
type DisambiguationTimeoutReceipt struct {
	DefaultTimeoutMS   int64  `json:"default_timeout_ms"`
	RequestedTimeoutMS *int64 `json:"requested_timeout_ms"`
	EffectiveTimeoutMS int64  `json:"effective_timeout_ms"`
	RecoveryMode       string `json:"recovery_mode"`
}

// DisambiguationWitness is one independently materialized view used by land.
type DisambiguationWitness struct {
	Tree           string                    `json:"tree"`
	Fresh          bool                      `json:"fresh"`
	SemanticValid  bool                      `json:"semantic_valid"`
	CriticalClean  bool                      `json:"critical_clean"`
	ClarityDebt    int                       `json:"clarity_debt"`
	Coverage       float64                   `json:"coverage"`
	CoverageDebt   int                       `json:"coverage_debt"`
	FamilyCoverage map[string]float64        `json:"family_coverage,omitempty"`
	Detail         string                    `json:"detail,omitempty"`
	Diagnostic     *DisambiguationDiagnostic `json:"diagnostic,omitempty"`
	CacheIdentity  string                    `json:"cache_identity,omitempty"`
	CacheState     string                    `json:"cache_state,omitempty"`
	CacheReason    string                    `json:"cache_reason,omitempty"`
	// ScratchCleanup reports a scratch tree that could not be removed; it does
	// not affect the verdict and is never cached.
	ScratchCleanup string `json:"scratch_cleanup,omitempty"`
}
type DisambiguationWitnesses struct {
	Timeout   DisambiguationTimeoutReceipt `json:"timeout"`
	Before    DisambiguationWitness        `json:"before"`
	Worktree  DisambiguationWitness        `json:"worktree"`
	PostApply DisambiguationWitness        `json:"post_apply"`
}

type disambiguationLockOwner struct {
	PID                  int    `json:"pid"`
	ProcessStartIdentity string `json:"process_start_identity"`
}

const disambiguationLockOwnerFile = "owner.json"

func currentDisambiguationLockOwner() (disambiguationLockOwner, bool) {
	started, ok := processstart.Start(os.Getpid())
	if !ok || started.IsZero() {
		return disambiguationLockOwner{}, false
	}
	return disambiguationLockOwner{
		PID:                  os.Getpid(),
		ProcessStartIdentity: started.UTC().Format(time.RFC3339Nano),
	}, true
}

func tryAcquireDisambiguationLock(lock string) (bool, error) {
	owner, ok := currentDisambiguationLockOwner()
	if !ok {
		return false, errors.New("process-start identity unavailable")
	}
	if err := os.Mkdir(lock, 0o700); err != nil {
		if errors.Is(err, os.ErrExist) {
			return false, nil
		}
		return false, err
	}
	raw, err := json.Marshal(owner)
	if err != nil {
		_ = os.Remove(lock)
		return false, err
	}
	if err := os.WriteFile(filepath.Join(lock, disambiguationLockOwnerFile), raw, 0o600); err != nil {
		_ = os.Remove(lock)
		return false, err
	}
	return true, nil
}

func readDisambiguationLockOwner(lock string) (disambiguationLockOwner, error) {
	raw, err := os.ReadFile(filepath.Join(lock, disambiguationLockOwnerFile))
	if err != nil {
		return disambiguationLockOwner{}, err
	}
	var owner disambiguationLockOwner
	if err := json.Unmarshal(raw, &owner); err != nil {
		return disambiguationLockOwner{}, err
	}
	if owner.PID <= 0 || strings.TrimSpace(owner.ProcessStartIdentity) == "" {
		return disambiguationLockOwner{}, errors.New("invalid disambiguation lock owner")
	}
	return owner, nil
}

func disambiguationLockOwnerStale(owner disambiguationLockOwner) bool {
	if !processalive.Check(owner.PID) {
		return true
	}
	started, ok := processstart.Start(owner.PID)
	if !ok || started.IsZero() {
		return false
	}
	return started.UTC().Format(time.RFC3339Nano) != owner.ProcessStartIdentity
}

// tryReclaimDisambiguationLock removes only a lock whose stamped owner is
// provably dead or whose PID now names a different process. The exclusive claim
// serializes competing reclaimers; re-reading after the claim closes the ABA
// window where another caller may already have published a new live lock.
func tryReclaimDisambiguationLock(cacheRoot, lock, key string) (bool, error) {
	owner, err := readDisambiguationLockOwner(lock)
	if err != nil || !disambiguationLockOwnerStale(owner) {
		return false, nil
	}
	claim := filepath.Join(lock, ".reclaim")
	f, err := os.OpenFile(claim, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) || errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	_ = f.Close()
	defer os.Remove(claim)
	owner, err = readDisambiguationLockOwner(lock)
	if err != nil || !disambiguationLockOwnerStale(owner) {
		return false, nil
	}
	tombstone, err := os.MkdirTemp(cacheRoot, "."+key+".lock-reclaim-")
	if err != nil {
		return false, err
	}
	if err := os.Remove(tombstone); err != nil {
		return false, err
	}
	if err := os.Rename(lock, tombstone); err != nil {
		return false, nil
	}
	if err := os.RemoveAll(tombstone); err != nil {
		return false, err
	}
	return true, nil
}

func releaseDisambiguationLock(lock string) {
	parent := filepath.Dir(lock)
	tombstone, err := os.MkdirTemp(parent, "."+filepath.Base(lock)+".release-")
	if err != nil {
		return
	}
	if err := os.Remove(tombstone); err != nil {
		return
	}
	if err := os.Rename(lock, tombstone); err != nil {
		return
	}
	_ = os.RemoveAll(tombstone)
}

func disambiguationCacheReason(reason, recovery string) string {
	if recovery == "" {
		return reason
	}
	if reason == "" {
		return recovery
	}
	return reason + "; " + recovery
}

func disambiguationRelevant(paths []string) bool {
	for _, p := range paths {
		p = filepath.ToSlash(p)
		if conceptcatalog.RelevantPath(p) {
			return true
		}
		if strings.HasPrefix(p, "internal/") || strings.HasPrefix(p, "cmd/") || strings.HasPrefix(p, "docs/") || strings.HasPrefix(p, "tools/") {
			if strings.HasSuffix(p, ".go") || strings.HasSuffix(p, ".md") || strings.HasSuffix(p, ".json") {
				return true
			}
		}
	}
	return false
}

type boundedReader func(context.Context, string, string, func(string)) DisambiguationWitness

type disambiguationArchiveStream struct {
	Reader io.ReadCloser
	Wait   func() error
}

var (
	readDisambiguation = boundedReader(readDisambiguationWitness)

	newDeadline = func(timeout time.Duration) (context.Context, context.CancelFunc) {
		return context.WithTimeout(context.Background(), timeout)
	}

	// These narrow seams keep tree resolution, enumeration, and object reads
	// cancellable and let tests prove that irrelevant blobs are never fetched.
	resolveDisambiguationTree = func(ctx context.Context, repo, tree string) (string, error) {
		cmd := exec.CommandContext(ctx, "git", "rev-parse", tree+"^{tree}")
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.Output()
		return strings.TrimSpace(string(out)), err
	}
	hasDisambiguationContract = func(ctx context.Context, repo, tree string) (bool, error) {
		treeID, err := resolveDisambiguationTree(ctx, repo, tree)
		if err != nil {
			return false, err
		}
		cmd := exec.CommandContext(ctx, "git", "ls-tree", "--name-only", treeID, "--", disambiguationAnalyzerContractPath)
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.Output()
		if err != nil {
			return false, err
		}
		return strings.TrimSpace(string(out)) == disambiguationAnalyzerContractPath, nil
	}
	listDisambiguationTree = func(ctx context.Context, repo, tree string) ([]byte, error) {
		cmd := exec.CommandContext(ctx, "git", "ls-tree", "-r", "-z", "-l", tree)
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		return cmd.Output()
	}
	readDisambiguationObject = func(ctx context.Context, repo, objectID string) ([]byte, error) {
		info, data, err := gitbroker.Shared().ObjectBytes(ctx, repo, objectID)
		if err != nil {
			return nil, err
		}
		if info.Type != "blob" {
			return nil, fmt.Errorf("disambiguation object %s is %s, want blob", objectID, info.Type)
		}
		return data, nil
	}
	// committedtree.WriteTar keeps export-ignored paths, which git archive
	// would strip from the snapshot.
	runDisambiguationArchive = func(ctx context.Context, repo, tree string) (disambiguationArchiveStream, error) {
		pr, pw := io.Pipe()
		produced := make(chan error, 1)
		go func() {
			// committedtree keeps git's stderr in its error text, so the
			// snapshot's failure stays diagnosable without re-reading stderr here.
			err := committedtree.WriteTar(ctx, repo, tree, pw)
			if err != nil {
				err = fmt.Errorf("snapshot tree %s: %w", tree, err)
			}
			_ = pw.CloseWithError(err)
			produced <- err
		}()
		return disambiguationArchiveStream{
			Reader: pr,
			Wait:   func() error { return <-produced },
		}, nil
	}
	runAnalyzer                   = defaultDisambiguationAnalyzer
	disambiguationCacheSchema     = "disambiguation-witness-v2"
	disambiguationAnalyzerConfig  = "json+markdown;catalog-invariant-v1"
	disambiguationAnalyzerVersion = "concept-disambiguation-scorecard-go-v2"
	// The analyzer is compiled in, so its own sources are part of the witness
	// identity: a tree-keyed entry must not outlive the code that computed it.
	disambiguationAnalyzerSources = scorecard.SourceDigest()
	disambiguationCacheRoot       = func(repo string) (string, error) {
		cmd := exec.Command("git", "rev-parse", "--git-common-dir")
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.Output()
		if err != nil {
			return "", err
		}
		common := strings.TrimSpace(string(out))
		if !filepath.IsAbs(common) {
			common = filepath.Join(repo, common)
		}
		return filepath.Join(filepath.Clean(common), "trantor-cache", "disambiguation"), nil
	}
)

func verifyAppliedDisambiguation(root, wtPath, treeSHA string) (*DisambiguationWitnesses, bool) {
	timeoutReceipt, timeout, err := resolveDisambiguationTimeout(os.LookupEnv)
	if err != nil {
		all := newDisambiguationWitnesses(treeSHA, timeoutReceipt)
		all.Before.Diagnostic = &DisambiguationDiagnostic{
			Code: DisambiguationTimeoutCode, Witness: "configuration", Subphase: "timeout-config",
		}
		all.Before.Detail = fmt.Sprintf("%s: witness=configuration subphase=timeout-config: %v", DisambiguationTimeoutCode, err)
		return all, false
	}
	ctx, cancel := newDeadline(timeout)
	defer cancel()
	return verifyWithinDeadline(ctx, root, wtPath, treeSHA, timeoutReceipt)
}

func verifyApplicableDisambiguation(root, wtPath, treeSHA string) (*DisambiguationWitnesses, bool) {
	timeoutReceipt, timeout, configErr := resolveDisambiguationTimeout(os.LookupEnv)
	if configErr != nil {
		// Oracle-only configuration must not reject a root that never carried
		// the contract. Probe with the default, then let the oracle reject an
		// invalid override if any of the three trees makes it applicable.
		timeout = defaultDisambiguationTimeout
		timeoutReceipt = DisambiguationTimeoutReceipt{
			DefaultTimeoutMS:   timeout.Milliseconds(),
			EffectiveTimeoutMS: timeout.Milliseconds(),
			RecoveryMode:       disambiguationRecoveryDefault,
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	applicable, err := disambiguationApplicable(ctx, root, wtPath, treeSHA)
	// CommandContext can return an exit error after killing a timed-out Git
	// probe. Preserve that evidence while retaining the deadline's identity.
	if ctx.Err() != nil {
		err = errors.Join(err, ctx.Err())
	}
	cancel()
	if err != nil {
		all := newDisambiguationWitnesses(treeSHA, timeoutReceipt)
		if errors.Is(err, context.DeadlineExceeded) {
			all.Before = timeoutResult("HEAD", "applicability", "contract-probe", timeout, err)
			return all, false
		}
		all.Before.Detail = fmt.Sprintf("%s: witness=applicability subphase=contract-probe: %v", DisambiguationApplicabilityCode, err)
		all.Before.Diagnostic = &DisambiguationDiagnostic{
			Code: DisambiguationApplicabilityCode, Witness: "applicability", Subphase: "contract-probe",
		}
		return all, false
	}
	if !applicable {
		return nil, true
	}
	return verifyAppliedDisambiguation(root, wtPath, treeSHA)
}

func resolveDisambiguationTimeout(lookup func(string) (string, bool)) (DisambiguationTimeoutReceipt, time.Duration, error) {
	receipt := DisambiguationTimeoutReceipt{
		DefaultTimeoutMS:   defaultDisambiguationTimeout.Milliseconds(),
		EffectiveTimeoutMS: defaultDisambiguationTimeout.Milliseconds(),
		RecoveryMode:       disambiguationRecoveryDefault,
	}
	raw, present := lookup(DisambiguationTimeoutEnv)
	raw = strings.TrimSpace(raw)
	if !present {
		return receipt, defaultDisambiguationTimeout, nil
	}
	requestedMS, err := strconv.ParseInt(raw, 10, 64)
	if err == nil {
		receipt.RequestedTimeoutMS = &requestedMS
	}
	if err != nil || requestedMS < 1 || requestedMS > maxDisambiguationTimeout.Milliseconds() {
		receipt.EffectiveTimeoutMS = 0
		receipt.RecoveryMode = disambiguationRecoveryInvalid
		return receipt, 0, fmt.Errorf("%s must be an integer in [1,%d]", DisambiguationTimeoutEnv, maxDisambiguationTimeout.Milliseconds())
	}
	receipt.EffectiveTimeoutMS = requestedMS
	receipt.RecoveryMode = disambiguationRecoveryExplicit
	return receipt, time.Duration(requestedMS) * time.Millisecond, nil
}

func newDisambiguationWitnesses(treeSHA string, timeout DisambiguationTimeoutReceipt) *DisambiguationWitnesses {
	return &DisambiguationWitnesses{
		Timeout:   timeout,
		Before:    DisambiguationWitness{Tree: "HEAD"},
		Worktree:  DisambiguationWitness{Tree: "HEAD"},
		PostApply: DisambiguationWitness{Tree: treeSHA},
	}
}

// verifyWithinDeadline keeps the entire three-witness sweep under
// one deadline. landIsolated calls this only after write-tree populated a
// throwaway GIT_INDEX_FILE and before commit-tree, recovery publication, or the
// trunk CAS, so a timeout cannot move HEAD or touch the shared index by
// construction.
func verifyWithinDeadline(ctx context.Context, root, wtPath, treeSHA string, timeoutReceipt DisambiguationTimeoutReceipt) (*DisambiguationWitnesses, bool) {
	all := newDisambiguationWitnesses(treeSHA, timeoutReceipt)
	timeout := time.Duration(timeoutReceipt.EffectiveTimeoutMS) * time.Millisecond
	var complete bool
	all.Before, complete = readOneBounded(ctx, "before", root, "HEAD", timeout)
	if !complete {
		return all, false
	}
	all.Worktree, complete = readOneBounded(ctx, "worktree", wtPath, "HEAD", timeout)
	if !complete {
		return all, false
	}
	all.PostApply, complete = readOneBounded(ctx, "post_apply", root, treeSHA, timeout)
	if !complete {
		return all, false
	}
	before, post := all.Before, all.PostApply
	// Freshness is a NON-REGRESSION check, mirroring the coverage terms beside it: a land must
	// never turn a fresh HEAD stale, but it is not required to repair a peer's pre-existing
	// staleness. Requiring absolute post.Fresh over-refused every isolated land whenever an
	// unrelated doc-regen left the tree stale at HEAD (before.Fresh already false), even for a
	// diff that regressed nothing. See #5359.
	freshNonRegress := post.Fresh || !before.Fresh
	// Clarity is also a non-regression gate. A clean HEAD must remain clean, while a HEAD
	// with pre-existing clarity debt may land an unrelated change provided the candidate
	// does not increase that debt. Semantic validity remains an absolute requirement.
	clarityNonRegress := post.CriticalClean || (!before.CriticalClean && post.ClarityDebt <= before.ClarityDebt)
	ok := freshNonRegress && post.SemanticValid && clarityNonRegress && post.Coverage+0.0001 >= before.Coverage && post.CoverageDebt <= before.CoverageDebt && !coverageFamilyRegressed(before.FamilyCoverage, post.FamilyCoverage)
	if !ok && post.SemanticValid && clarityNonRegress && isDefaultDisambiguationReader() && isDefaultDisambiguationAnalyzer() {
		if detail, reconciled := reconcileHelperSplitDisambiguation(ctx, root, treeSHA, before); reconciled {
			all.PostApply.Detail = detail
			ok = true
		}
	}
	if !ok && post.Detail == "" {
		all.PostApply.Detail = fmt.Sprintf("clarity debt %d -> %d; coverage %.2f -> %.2f; coverage debt %d -> %d", before.ClarityDebt, post.ClarityDebt, before.Coverage, post.Coverage, before.CoverageDebt, post.CoverageDebt)
	}
	return all, ok
}

// disambiguationApplicable derives repository-level oracle admission solely
// from the three Git trees land already evaluates. Presence in any tree keeps
// the full invariant active, so adding or removing the analyzer cannot turn a
// violated contract into an inapplicable one. Only a root that carries the
// contract in none of the views skips this repository-specific oracle.
func disambiguationApplicable(ctx context.Context, root, wtPath, treeSHA string) (bool, error) {
	views := []struct {
		repo string
		tree string
	}{
		{repo: root, tree: "HEAD"},
		{repo: wtPath, tree: "HEAD"},
		{repo: root, tree: treeSHA},
	}
	for _, view := range views {
		present, err := hasDisambiguationContract(ctx, view.repo, view.tree)
		if err != nil {
			return false, fmt.Errorf("probe %s tree %s: %w", view.repo, view.tree, err)
		}
		if present {
			return true, nil
		}
	}
	return false, nil
}

// readOneBounded bounds even a non-command subphase such as
// the whole-corpus invariant scan. The worker owns its scratch directory until
// it eventually returns; the land caller may stop waiting immediately at the
// deadline without racing cleanup or touching trunk state.
func readOneBounded(ctx context.Context, witness, repo, tree string, timeout time.Duration) (DisambiguationWitness, bool) {
	type result struct {
		witness DisambiguationWitness
	}
	resultCh := make(chan result, 1)
	subphase := "witness-start"
	var subphaseMu sync.Mutex
	setSubphase := func(next string) {
		subphaseMu.Lock()
		subphase = next
		subphaseMu.Unlock()
	}
	currentSubphase := func() string {
		subphaseMu.Lock()
		defer subphaseMu.Unlock()
		return subphase
	}

	go func() {
		resultCh <- result{witness: readDisambiguation(ctx, repo, tree, setSubphase)}
	}()

	select {
	case got := <-resultCh:
		if err := ctx.Err(); err != nil {
			return timeoutResult(tree, witness, currentSubphase(), timeout, err), false
		}
		return got.witness, true
	case <-ctx.Done():
		return timeoutResult(tree, witness, currentSubphase(), timeout, ctx.Err()), false
	}
}

// validationDeadlineResult types a post-merge validation context deadline as the
// same recoverable DISAMBIGUATION_TIMEOUT class used by the whole-tree oracle
// (#13830). A load-caused expiry names the phase and the sanctioned knob instead
// of an opaque compilation failure; any real verdict keeps its reconciliation
// code and detail unchanged, and trunk is never moved either way.
func validationDeadlineResult(result Result, detail string) Result {
	if !strings.Contains(detail, context.DeadlineExceeded.Error()) {
		return result
	}
	result.Code = DisambiguationTimeoutCode
	result.Reason = "post-merge validation deadline exceeded; analysis incomplete, trunk unchanged"
	result.Detail = detail + "; analysis incomplete; inspect host contention, then rerun the same managed land with --validate-timeout <duration> on a quieter host; the verdict is not recorded as a failure"
	return result
}

func timeoutResult(tree, witness, subphase string, timeout time.Duration, err error) DisambiguationWitness {
	timeoutMS := timeout.Milliseconds()
	detail := fmt.Sprintf("%s: witness=%s subphase=%s timeout_ms=%d", DisambiguationTimeoutCode, witness, subphase, timeoutMS)
	diagnostic := &DisambiguationDiagnostic{
		Code: DisambiguationTimeoutCode, Witness: witness, Subphase: subphase, TimeoutMS: timeoutMS,
	}
	if err != nil {
		detail += ": " + err.Error()
	}
	if errors.Is(err, context.DeadlineExceeded) {
		diagnostic.Recoverable = true
		diagnostic.Recovery = fmt.Sprintf("analysis incomplete; inspect host contention and the stalled subphase, then rerun the same managed land with --disambiguation-timeout-ms <milliseconds> or %s=<milliseconds> (1..%d); all three witnesses remain required", DisambiguationTimeoutEnv, maxDisambiguationTimeout.Milliseconds())
		detail += "; " + diagnostic.Recovery
	}
	return DisambiguationWitness{
		Tree: tree, Detail: detail, Diagnostic: diagnostic,
	}
}

func (w *DisambiguationWitnesses) deadlineExceeded() bool {
	if w == nil {
		return false
	}
	for _, witness := range []DisambiguationWitness{w.Before, w.Worktree, w.PostApply} {
		if d := witness.Diagnostic; d != nil && d.Code == DisambiguationTimeoutCode && d.Recoverable {
			return true
		}
	}
	return false
}

func coverageFamilyRegressed(before, after map[string]float64) bool {
	for family, b := range before {
		if a, ok := after[family]; ok && a+0.0001 < b {
			return true
		}
	}
	return false
}

func readDisambiguationWitness(ctx context.Context, repo, tree string, setSubphase func(string)) DisambiguationWitness {
	w := DisambiguationWitness{Tree: tree}
	setSubphase("git-tree")
	treeID, err := resolveDisambiguationTree(ctx, repo, tree)
	if err != nil {
		w.Detail = err.Error()
		return w
	}

	key := disambiguationCacheKey(treeID)
	w.CacheIdentity = key
	stripe := disambiguationCacheLockStripes[int(key[0])%len(disambiguationCacheLockStripes)]
	setSubphase("cache-lock")
	if err := ctx.Err(); err != nil {
		w.Detail = err.Error()
		return w
	}
	select {
	case stripe <- struct{}{}:
		defer func() { <-stripe }()
	case <-ctx.Done():
		w.Detail = ctx.Err().Error()
		return w
	}
	// Cancellation and availability may become ready together. A canceled
	// waiter must return its token without entering the cache protocol.
	if err := ctx.Err(); err != nil {
		w.Detail = err.Error()
		return w
	}
	cacheRoot, cacheErr := disambiguationCacheRoot(repo)
	if cacheErr != nil {
		w.CacheState, w.CacheReason = "bypass", "git-common-dir-unavailable"
		result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
		return result
	}
	if err := os.MkdirAll(cacheRoot, 0755); err != nil {
		w.CacheState, w.CacheReason = "bypass", "cache-root-unavailable"
		result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
		return result
	}

	lock := filepath.Join(cacheRoot, key+".lock")
	setSubphase("cache-lock")
	recoveryReason := ""
	for {
		acquired, err := tryAcquireDisambiguationLock(lock)
		if err != nil {
			w.CacheState, w.CacheReason = "bypass", "cache-lock-unavailable"
			result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
			return result
		}
		if acquired {
			break
		}
		reclaimed, err := tryReclaimDisambiguationLock(cacheRoot, lock, key)
		if err != nil {
			w.CacheState, w.CacheReason = "bypass", "cache-lock-unavailable"
			result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
			return result
		}
		if reclaimed {
			recoveryReason = "stale-owner-reclaimed"
			continue
		}
		select {
		case <-ctx.Done():
			w.Detail = ctx.Err().Error()
			return w
		case <-time.After(10 * time.Millisecond):
		}
	}
	defer releaseDisambiguationLock(lock)

	cachePath := filepath.Join(cacheRoot, key+".json")
	setSubphase("cache-read")
	if cached, reason, ok := readCachedDisambiguation(cachePath, key); ok {
		cached.Tree = tree
		cached.CacheIdentity, cached.CacheState, cached.CacheReason = key, "hit", disambiguationCacheReason(reason, recoveryReason)
		return cached
	} else {
		w.CacheState, w.CacheReason = "miss", disambiguationCacheReason(reason, recoveryReason)
	}

	w, complete := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
	if complete {
		setSubphase("cache-write")
		if err := writeCachedDisambiguation(cachePath, key, w); err != nil {
			w.CacheReason = "write-error: " + err.Error()
		}
	}
	return w
}

func (w *DisambiguationWitnesses) compactDetail() string { b, _ := json.Marshal(w); return string(b) }
