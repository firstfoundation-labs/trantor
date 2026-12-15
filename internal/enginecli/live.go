package enginecli

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

type engineTelemetrySnapshot struct {
	ContractVersion    string                       `json:"contract_version"`
	EngineID           string                       `json:"engine_id"`
	SpecDigest         string                       `json:"spec_digest"`
	Generation         int                          `json:"generation"`
	ControlState       enginekit.ControlState       `json:"control_state"`
	PolicyHistoryDepth int                          `json:"policy_history_depth"`
	Telemetry          enginekit.TrafficObservation `json:"telemetry"`
}

type engineDevOutput struct {
	Kind      string                      `json:"kind"`
	Event     *enginekit.EngineEvent      `json:"event,omitempty"`
	Receipt   *enginekit.HotReloadReceipt `json:"receipt,omitempty"`
	Telemetry *engineTelemetrySnapshot    `json:"telemetry,omitempty"`
}

type kvFlag map[string]string

func (k *kvFlag) String() string {
	if k == nil || len(*k) == 0 {
		return ""
	}
	keys := make([]string, 0, len(*k))
	for key := range *k {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		parts = append(parts, key+"="+(*k)[key])
	}
	return strings.Join(parts, ",")
}

func (k *kvFlag) Set(val string) error {
	key, v, ok := strings.Cut(val, "=")
	if !ok || strings.TrimSpace(key) == "" {
		return fmt.Errorf("expected key=value, got %q", val)
	}
	if *k == nil {
		*k = make(map[string]string)
	}
	(*k)[strings.TrimSpace(key)] = strings.TrimSpace(v)
	return nil
}

func HasURLFlag(argv []string) bool {
	for _, arg := range argv {
		if arg == "--" {
			return false
		}
		if arg == "--url" || arg == "-url" || strings.HasPrefix(arg, "--url=") || strings.HasPrefix(arg, "-url=") {
			return true
		}
	}
	return false
}

func RunDev(stdout, stderr io.Writer, argv []string) int {
	return RunDevWithContext(context.Background(), stdout, stderr, argv)
}

func RunDevWithContext(ctx context.Context, stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine dev", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "", "component ID to watch and hot-reload")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	source := fs.String("source", "", "source file or directory path to watch")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command with {source}/{output}")
	interval := fs.Duration("interval", 250*time.Millisecond, "source poll interval")
	telemetryInterval := fs.Duration("telemetry-interval", 2*time.Second, "telemetry poll interval")
	parity := fs.Bool("parity", true, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", true, "automatically roll back on latency regression")
	maxEvents := fs.Int("max-events", 0, "stop after N dev events (0 = run until interrupted)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" || strings.TrimSpace(*source) == "" {
		fmt.Fprintln(stderr, "usage: trantor-engine dev --url <addr> --component <id> --source <path> [--plane hardware] [--interval 250ms] [--telemetry-interval 2s] [--parity] [--rollback-on-regression] [--toolchain go] [--build-cmd \"...\"] [--max-events N] [--json]")
		return 2
	}

	absSrc, err := filepath.Abs(*source)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine dev: %v\n", err)
		return 1
	}
	lastHash, err := sourcePathSHA256(absSrc)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine dev: %v\n", err)
		return 1
	}

	poll := *interval
	if poll <= 0 {
		poll = 250 * time.Millisecond
	}

	baseURL := normalizeEngineURL(*addr)
	loopCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	sseCh := make(chan enginekit.EngineEvent, 32)
	var sseActive atomic.Bool
	go streamEngineEvents(loopCtx, baseURL, sseCh, &sseActive)

	watchTicker := time.NewTicker(poll)
	defer watchTicker.Stop()

	var telCh <-chan time.Time
	if *telemetryInterval > 0 {
		telTicker := time.NewTicker(*telemetryInterval)
		defer telTicker.Stop()
		telCh = telTicker.C
	}

	emitted := 0
	emitRecord := func(rec engineDevOutput) bool {
		if *asJSON {
			if code := writeJSONLine(stdout, stderr, rec); code != 0 {
				return false
			}
		} else {
			fmt.Fprintln(stdout, formatEngineDevOutput(rec))
		}
		emitted++
		return *maxEvents > 0 && emitted >= *maxEvents
	}

	emitTelemetry := func() bool {
		snap, err := fetchEngineTelemetry(loopCtx, baseURL)
		if err != nil {
			return false
		}
		return emitRecord(engineDevOutput{Kind: "telemetry", Telemetry: &snap})
	}

	for {
		select {
		case <-loopCtx.Done():
			return 0
		case ev := <-sseCh:
			evCopy := ev
			if emitRecord(engineDevOutput{Kind: "event", Event: &evCopy}) {
				return 0
			}
		case <-watchTicker.C:
			curHash, err := sourcePathSHA256(absSrc)
			if err != nil || curHash == lastHash {
				continue
			}
			lastHash = curHash
			reqBody := enginekit.HotReloadRequest{
				ComponentID:          *component,
				Plane:                enginekit.EnginePlane(*plane),
				SourcePath:           absSrc,
				Toolchain:            *toolchain,
				BuildCmd:             strings.Fields(*buildCmd),
				RequireParity:        *parity,
				RollbackOnRegression: *rollbackOnReg,
			}
			status, raw, err := doEngineJSONRequest(loopCtx, http.MethodPost, baseURL+"/v1/engine/components/reload", reqBody)
			if err != nil {
				fmt.Fprintf(stderr, "trantor-engine dev: %v\n", err)
				continue
			}
			receipt, ok := decodeHotReloadReceipt(status, raw)
			if !ok {
				fmt.Fprintf(stderr, "trantor-engine dev: %s\n", extractEngineHTTPError(status, raw))
				continue
			}
			if sseActive.Load() {
				select {
				case ev := <-sseCh:
					evCopy := ev
					if emitRecord(engineDevOutput{Kind: "event", Event: &evCopy}) {
						return 0
					}
				case <-time.After(100 * time.Millisecond):
				case <-loopCtx.Done():
					return 0
				}
			} else {
				recCopy := receipt
				if emitRecord(engineDevOutput{Kind: "reload", Receipt: &recCopy}) {
					return 0
				}
			}
			if emitTelemetry() {
				return 0
			}
		case <-telCh:
			if emitTelemetry() {
				return 0
			}
		}
	}
}

func RunReload(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine reload", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "", "component ID to hot-reload")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	source := fs.String("source", "", "source file or directory path")
	artifact := fs.String("artifact", "", "precompiled artifact path")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command with {source}/{output}")
	var cfg kvFlag
	fs.Var(&cfg, "config", "repeatable key=value component config")
	parity := fs.Bool("parity", false, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", false, "automatically roll back on latency regression")
	dryRun := fs.Bool("dry-run", false, "evaluate without committing")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" {
		fmt.Fprintln(stderr, "usage: trantor-engine reload --url <addr> --component <id> [--plane hardware] [--source <path>] [--artifact <path>] [--toolchain go] [--build-cmd \"...\"] [--config k=v] [--parity] [--rollback-on-regression] [--dry-run] [--json]")
		return 2
	}

	srcPath := strings.TrimSpace(*source)
	if srcPath != "" {
		abs, err := filepath.Abs(srcPath)
		if err != nil {
			fmt.Fprintf(stderr, "trantor-engine reload: %v\n", err)
			return 1
		}
		srcPath = abs
	}
	artPath := strings.TrimSpace(*artifact)
	if artPath != "" {
		abs, err := filepath.Abs(artPath)
		if err != nil {
			fmt.Fprintf(stderr, "trantor-engine reload: %v\n", err)
			return 1
		}
		artPath = abs
	}

	reqBody := enginekit.HotReloadRequest{
		ComponentID:          strings.TrimSpace(*component),
		Plane:                enginekit.EnginePlane(strings.TrimSpace(*plane)),
		SourcePath:           srcPath,
		ArtifactPath:         artPath,
		Toolchain:            strings.TrimSpace(*toolchain),
		BuildCmd:             strings.Fields(*buildCmd),
		Config:               map[string]string(cfg),
		RequireParity:        *parity,
		RollbackOnRegression: *rollbackOnReg,
		DryRun:               *dryRun,
	}

	baseURL := normalizeEngineURL(*addr)
	status, raw, err := doEngineJSONRequest(context.Background(), http.MethodPost, baseURL+"/v1/engine/components/reload", reqBody)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine reload: %v\n", err)
		return 1
	}
	receipt, ok := decodeHotReloadReceipt(status, raw)
	if !ok {
		fmt.Fprintf(stderr, "trantor-engine reload: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}
	if *asJSON {
		if code := writeJSONLine(stdout, stderr, receipt); code != 0 {
			return code
		}
	} else {
		fmt.Fprintln(stdout, formatHotReloadVerdict(receipt))
	}
	switch receipt.Status {
	case enginekit.HotReloadApplied:
		return 0
	case enginekit.HotReloadRejected, enginekit.HotReloadRolledBack:
		return 3
	default:
		return 1
	}
}

func RunRollback(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine rollback", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	generation := fs.Int("generation", 0, "target generation to roll back to (0 = previous)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" {
		fmt.Fprintln(stderr, "usage: trantor-engine rollback --url <addr> [--generation N] [--json]")
		return 2
	}

	baseURL := normalizeEngineURL(*addr)
	payload := map[string]int{"generation": *generation}
	status, raw, err := doEngineJSONRequest(context.Background(), http.MethodPost, baseURL+"/v1/engine/components/rollback", payload)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine rollback: %v\n", err)
		return 1
	}
	if status < 200 || status >= 300 {
		fmt.Fprintf(stderr, "trantor-engine rollback: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}
	var receipt enginekit.HotReloadReceipt
	if err := json.Unmarshal(raw, &receipt); err != nil {
		fmt.Fprintf(stderr, "trantor-engine rollback: decode receipt: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSONLine(stdout, stderr, receipt)
	}
	fmt.Fprintln(stdout, formatHotReloadVerdict(receipt))
	return 0
}

func RunWatch(stdout, stderr io.Writer, argv []string) int {
	return runWatchWithContext(context.Background(), stdout, stderr, argv)
}

func runWatchWithContext(ctx context.Context, stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine watch", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "", "component ID to watch and hot-reload")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	source := fs.String("source", "", "source file or directory path to watch")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command with {source}/{output}")
	var cfg kvFlag
	fs.Var(&cfg, "config", "repeatable key=value component config")
	interval := fs.Duration("interval", 500*time.Millisecond, "source poll interval")
	parity := fs.Bool("parity", true, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", true, "automatically roll back on latency regression")
	maxEvents := fs.Int("max-events", 0, "stop after N reload events (0 = run until interrupted)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" || strings.TrimSpace(*source) == "" {
		fmt.Fprintln(stderr, "usage: trantor-engine watch --url <addr> --component <id> --source <path> [--plane hardware] [--interval 500ms] [--parity] [--rollback-on-regression] [--toolchain go] [--build-cmd \"...\"] [--config k=v] [--max-events N] [--json]")
		return 2
	}

	absSrc, err := filepath.Abs(*source)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine watch: %v\n", err)
		return 1
	}
	lastHash, err := sourcePathSHA256(absSrc)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine watch: %v\n", err)
		return 1
	}

	poll := *interval
	if poll <= 0 {
		poll = 500 * time.Millisecond
	}
	baseURL := normalizeEngineURL(*addr)
	ticker := time.NewTicker(poll)
	defer ticker.Stop()

	emitted := 0
	for {
		select {
		case <-ctx.Done():
			return 0
		case <-ticker.C:
			curHash, err := sourcePathSHA256(absSrc)
			if err != nil || curHash == lastHash {
				continue
			}
			lastHash = curHash
			reqBody := enginekit.HotReloadRequest{
				ComponentID:          strings.TrimSpace(*component),
				Plane:                enginekit.EnginePlane(strings.TrimSpace(*plane)),
				SourcePath:           absSrc,
				Toolchain:            strings.TrimSpace(*toolchain),
				BuildCmd:             strings.Fields(*buildCmd),
				Config:               map[string]string(cfg),
				RequireParity:        *parity,
				RollbackOnRegression: *rollbackOnReg,
			}
			status, raw, err := doEngineJSONRequest(ctx, http.MethodPost, baseURL+"/v1/engine/components/reload", reqBody)
			if err != nil {
				fmt.Fprintf(stderr, "trantor-engine watch: %v\n", err)
				continue
			}
			receipt, ok := decodeHotReloadReceipt(status, raw)
			if !ok {
				fmt.Fprintf(stderr, "trantor-engine watch: %s\n", extractEngineHTTPError(status, raw))
				continue
			}
			if *asJSON {
				if code := writeJSONLine(stdout, stderr, receipt); code != 0 {
					return code
				}
			} else {
				fmt.Fprintln(stdout, formatHotReloadVerdict(receipt))
			}
			emitted++
			if *maxEvents > 0 && emitted >= *maxEvents {
				return 0
			}
		}
	}
}

func RunRemoteComponents(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("trantor-engine components", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" {
		fmt.Fprintln(stderr, "usage: trantor-engine components --url <addr> [--json]")
		return 2
	}

	baseURL := normalizeEngineURL(*addr)
	status, raw, err := doEngineJSONRequest(context.Background(), http.MethodGet, baseURL+"/v1/engine/components", nil)
	if err != nil {
		fmt.Fprintf(stderr, "trantor-engine components: %v\n", err)
		return 1
	}
	if status != http.StatusOK {
		fmt.Fprintf(stderr, "trantor-engine components: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}
	var inv enginekit.ComponentInventory
	if err := json.Unmarshal(raw, &inv); err != nil {
		fmt.Fprintf(stderr, "trantor-engine components: decode inventory: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSONLine(stdout, stderr, inv)
	}
	fmt.Fprintf(stdout, "engine=%s generation=%d spec=%s\n", inv.EngineID, inv.Generation, inv.SpecDigest)
	for _, c := range inv.Components {
		fmt.Fprintf(stdout, "%s\t%s\tgen=%d\tdigest=%s\n", c.ID, c.Plane, c.Generation, c.ArtifactDigest)
	}
	return 0
}

func normalizeEngineURL(raw string) string {
	u := strings.TrimSpace(raw)
	if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		u = "http://" + u
	}
	return strings.TrimRight(u, "/")
}

func doEngineJSONRequest(ctx context.Context, method, target string, payload any) (int, []byte, error) {
	var body io.Reader
	if payload != nil {
		raw, err := json.Marshal(payload)
		if err != nil {
			return 0, nil, err
		}
		body = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, target, body)
	if err != nil {
		return 0, nil, err
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, raw, nil
}

func decodeHotReloadReceipt(status int, raw []byte) (enginekit.HotReloadReceipt, bool) {
	if status != http.StatusOK && status != http.StatusConflict && status != http.StatusUnprocessableEntity {
		return enginekit.HotReloadReceipt{}, false
	}
	var receipt enginekit.HotReloadReceipt
	if err := json.Unmarshal(raw, &receipt); err != nil {
		return enginekit.HotReloadReceipt{}, false
	}
	if receipt.Status == "" {
		return enginekit.HotReloadReceipt{}, false
	}
	return receipt, true
}

func extractEngineHTTPError(status int, raw []byte) string {
	var errResp struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &errResp) == nil && strings.TrimSpace(errResp.Error.Message) != "" {
		return fmt.Sprintf("HTTP %d: %s", status, strings.TrimSpace(errResp.Error.Message))
	}
	msg := strings.TrimSpace(string(raw))
	if msg == "" {
		return fmt.Sprintf("HTTP %d", status)
	}
	return fmt.Sprintf("HTTP %d: %s", status, msg)
}

func streamEngineEvents(ctx context.Context, baseURL string, out chan<- enginekit.EngineEvent, active *atomic.Bool) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/v1/engine/events?stream=1", nil)
	if err != nil {
		return
	}
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	active.Store(true)
	defer active.Store(false)

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var ev enginekit.EngineEvent
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
			continue
		}
		select {
		case out <- ev:
		case <-ctx.Done():
			return
		}
	}
}

func fetchEngineTelemetry(ctx context.Context, baseURL string) (engineTelemetrySnapshot, error) {
	status, raw, err := doEngineJSONRequest(ctx, http.MethodGet, baseURL+"/v1/engine/telemetry", nil)
	if err != nil {
		return engineTelemetrySnapshot{}, err
	}
	if status != http.StatusOK {
		return engineTelemetrySnapshot{}, fmt.Errorf("telemetry %s", extractEngineHTTPError(status, raw))
	}
	var snap engineTelemetrySnapshot
	if err := json.Unmarshal(raw, &snap); err != nil {
		return engineTelemetrySnapshot{}, err
	}
	return snap, nil
}

func sourcePathSHA256(path string) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		raw, err := os.ReadFile(path)
		if err != nil {
			return "", err
		}
		sum := sha256.Sum256(raw)
		return hex.EncodeToString(sum[:]), nil
	}
	var files []string
	err = filepath.WalkDir(path, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		files = append(files, p)
		return nil
	})
	if err != nil {
		return "", err
	}
	sort.Strings(files)
	h := sha256.New()
	for _, f := range files {
		rel, _ := filepath.Rel(path, f)
		raw, err := os.ReadFile(f)
		if err != nil {
			return "", err
		}
		h.Write([]byte(rel))
		h.Write([]byte{0})
		h.Write(raw)
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func formatHotReloadVerdict(r enginekit.HotReloadReceipt) string {
	line := fmt.Sprintf("RELOAD | status=%s component=%s plane=%s gen=%d->%d verdict=%s speedup=%.2fx",
		r.Status, r.ComponentID, r.Plane, r.PreviousGeneration, r.Generation, r.Delta.Verdict, r.Delta.SpeedupX)
	if r.Reason != "" {
		line += " reason=" + r.Reason
	}
	return line
}

func formatEngineDevOutput(rec engineDevOutput) string {
	switch rec.Kind {
	case "event":
		if rec.Event == nil {
			return "EVENT | empty"
		}
		return fmt.Sprintf("EVENT | seq=%d type=%s gen=%d engine=%s spec=%s", rec.Event.Seq, rec.Event.Type, rec.Event.Generation, rec.Event.EngineID, rec.Event.SpecDigest)
	case "reload":
		if rec.Receipt == nil {
			return "RELOAD | empty"
		}
		return formatHotReloadVerdict(*rec.Receipt)
	case "telemetry":
		if rec.Telemetry == nil {
			return "TELEMETRY | empty"
		}
		t := rec.Telemetry
		return fmt.Sprintf("TELEMETRY | engine=%s gen=%d turns=%d admitted=%d avg_tau=%.2fms/tok avg_ttft=%.2fms kv=%.2f", t.EngineID, t.Generation, t.Telemetry.TotalTurns, t.Telemetry.AdmittedTurns, t.Telemetry.AvgTauMsPerTok, t.Telemetry.AvgTTFTMs, t.Telemetry.AvgKVPressure)
	default:
		return rec.Kind
	}
}

func writeJSONLine(stdout, stderr io.Writer, v any) int {
	if err := json.NewEncoder(stdout).Encode(v); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}
