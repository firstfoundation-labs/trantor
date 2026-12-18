package speedrun

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const cliUsage = "usage: speedrun <init|serve|watch|run|verify-record|records> [flags]"

func RunCLI(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, cliUsage)
		return 2
	}
	switch argv[0] {
	case "init":
		return runInit(stdout, stderr, argv[1:])
	case "serve":
		return runServe(stdout, stderr, argv[1:])
	case "watch":
		return runWatch(stdout, stderr, argv[1:])
	case "run":
		return runOnce(stdout, stderr, argv[1:])
	case "verify-record":
		return runVerifyRecord(stdout, stderr, argv[1:])
	case "records":
		return runRecords(stdout, stderr, argv[1:])
	case "help", "-h", "--help":
		fmt.Fprintln(stdout, cliUsage)
		return 0
	default:
		fmt.Fprintf(stderr, "speedrun: unknown subcommand %q\n%s\n", argv[0], cliUsage)
		return 2
	}
}

func writeOutJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}

func runInit(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("speedrun init", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", "./speedrun-starter", "destination directory")
	track := fs.String("track", TrackCPUQ8Decode, "track (q8-decode-cpu or cuda-ptx)")
	asJSON := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	created, err := InitStarter(*dir, *track)
	if err != nil {
		fmt.Fprintf(stderr, "speedrun init: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeOutJSON(stdout, stderr, map[string]any{"ok": true, "dir": *dir, "track": *track, "created": created})
	}
	fmt.Fprintf(stdout, "Initialized %s starter in %s (%d files)\n", *track, *dir, len(created))
	for _, p := range created {
		fmt.Fprintf(stdout, "  %s\n", p)
	}
	return 0
}

func runServe(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("speedrun serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", "127.0.0.1:8090", "listen address")
	dir := fs.String("dir", "", "arena work dir (temp if empty)")
	baseline := fs.String("baseline", "", "baseline candidate.go path")
	targetX := fs.Float64("target-x", DefaultTargetX, "target speedup multiplier")
	budget := fs.Duration("budget", DefaultBudget, "race time budget")
	asJSON := fs.Bool("json", false, "emit JSON startup banner")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	cfg := ArenaConfig{
		WorkDir:        *dir,
		TargetX:        *targetX,
		Budget:         *budget,
		BackgroundLoad: true,
	}
	if strings.TrimSpace(*baseline) != "" {
		cfg.BaselineSourcePath = *baseline
	} else {
		cfg.BaselineSourceCode = starterCandidateGo
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	arena, err := NewArena(ctx, cfg)
	if err != nil {
		fmt.Fprintf(stderr, "speedrun serve: %v\n", err)
		return 1
	}
	defer arena.Close()

	srv := &http.Server{
		Addr:              *addr,
		Handler:           arena.NewHTTPHandler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	rec := arena.Receipt()
	if *asJSON {
		_ = json.NewEncoder(stdout).Encode(map[string]any{"ok": true, "addr": *addr, "baseline_tok_s": rec.BaselineTokS, "judge_sha256": rec.JudgeSHA256})
	} else {
		fmt.Fprintf(stdout, "SPEEDRUN ARENA listening on http://%s | baseline=%.1f tok/s | target=%.2fx in %s\n", *addr, rec.BaselineTokS, *targetX, *budget)
	}
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(stderr, "speedrun serve: %v\n", err)
		return 1
	}
	return 0
}

func runWatch(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("speedrun watch", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", "", "arena work dir")
	file := fs.String("file", "candidate.go", "candidate file to watch")
	targetX := fs.Float64("target-x", DefaultTargetX, "target speedup multiplier")
	budget := fs.Duration("budget", DefaultBudget, "race time budget")
	interval := fs.Duration("interval", 250*time.Millisecond, "poll interval")
	outPath := fs.String("out", "", "optional receipt JSON output path")
	maxReloads := fs.Int("max-reloads", 0, "stop after N reloads (0 = run until budget)")
	asJSON := fs.Bool("json", false, "emit JSON lines")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	absFile, err := filepath.Abs(*file)
	if err != nil {
		fmt.Fprintf(stderr, "speedrun watch: %v\n", err)
		return 1
	}
	initBytes, err := os.ReadFile(absFile)
	if err != nil {
		fmt.Fprintf(stderr, "speedrun watch: %v\n", err)
		return 1
	}
	lastSum := sha256.Sum256(initBytes)
	lastHex := hex.EncodeToString(lastSum[:])

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	arena, err := NewArena(ctx, ArenaConfig{
		WorkDir:            *dir,
		BaselineSourcePath: absFile,
		TargetX:            *targetX,
		Budget:             *budget,
		BackgroundLoad:     true,
	})
	if err != nil {
		fmt.Fprintf(stderr, "speedrun watch: %v\n", err)
		return 1
	}
	defer arena.Close()

	if !*asJSON {
		rec := arena.Receipt()
		fmt.Fprintf(stdout, "STOPWATCH STARTED | baseline=%.1f tok/s | target=%.2fx in %s | edit %s to hot-reload\n", rec.BaselineTokS, *targetX, *budget, absFile)
	}
	ticker := time.NewTicker(*interval)
	defer ticker.Stop()
	deadline := time.Now().Add(*budget)
	reloads := 0

	for {
		select {
		case <-ctx.Done():
			return finalizeWatch(stdout, stderr, arena, *outPath, *asJSON)
		case <-ticker.C:
			if *budget > 0 && time.Now().After(deadline) {
				return finalizeWatch(stdout, stderr, arena, *outPath, *asJSON)
			}
			b, rerr := os.ReadFile(absFile)
			if rerr != nil {
				continue
			}
			s := sha256.Sum256(b)
			sh := hex.EncodeToString(s[:])
			if sh == lastHex {
				continue
			}
			lastHex = sh
			att, serr := arena.SubmitReload(ctx, filepath.Base(absFile), absFile, string(b))
			if serr != nil {
				fmt.Fprintf(stderr, "speedrun watch: %v\n", serr)
				continue
			}
			reloads++
			if *asJSON {
				_ = json.NewEncoder(stdout).Encode(att)
			} else {
				fmt.Fprintf(stdout, "[%5.2fs] gen=%d status=%-11s %.2fx (%.1f tok/s) compile=%.0fms parity=%t\n",
					att.ElapsedMs/1000.0, att.Generation, att.Status, att.SpeedupX, att.CandidateTokS, att.CompileMs, att.Parity.Passed)
			}
			if *maxReloads > 0 && reloads >= *maxReloads {
				return finalizeWatch(stdout, stderr, arena, *outPath, *asJSON)
			}
		}
	}
}

func finalizeWatch(stdout, stderr io.Writer, arena *Arena, outPath string, asJSON bool) int {
	rec := arena.Receipt()
	if outPath != "" {
		if err := writeReceiptFile(outPath, rec); err != nil {
			fmt.Fprintf(stderr, "speedrun watch: write receipt: %v\n", err)
			return 1
		}
	}
	if asJSON {
		return writeOutJSON(stdout, stderr, rec)
	}
	fmt.Fprintf(stdout, "FINISH | crossed=%t t_target=%.2fs peak=%.2fx drops=%d reupload=%dB medals=%v\n",
		rec.TargetCrossed, rec.TimeToTargetMs/1000.0, rec.PeakSpeedupX, rec.DroppedRequests, rec.WeightReuploadBytes, rec.Medals)
	return 0
}

func runOnce(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("speedrun run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	track := fs.String("track", TrackCPUQ8Decode, "track (q8-decode-cpu or cuda-ptx)")
	baseline := fs.String("baseline", "", "baseline source path")
	candidatesCSV := fs.String("candidates", "", "comma-separated candidate source paths")
	targetX := fs.Float64("target-x", DefaultTargetX, "target speedup multiplier")
	budget := fs.Duration("budget", DefaultBudget, "race time budget")
	tournament := fs.Bool("tournament", false, "evaluate candidates in parallel tournament mode")
	concurrency := fs.Int("concurrency", 0, "max concurrent candidate compilations")
	url := fs.String("url", "", "live trantor serve URL (cuda-ptx track)")
	op := fs.String("op", "q8_0_gemv", "CUDA hot-reload op slot (cuda-ptx track)")
	llamaURL := fs.String("llama-url", "", "optional paired llama.cpp OpenAI URL")
	llamaRef := fs.Float64("llama-ref-tok-s", 0, "optional llama.cpp reference tok/s")
	modelID := fs.String("model", "default", "model ID for paired HTTP parity probes")
	label := fs.String("label", "", "record label")
	technique := fs.String("technique", "", "short technique summary")
	outPath := fs.String("out", "", "write signed receipt JSON to path")
	asJSON := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if strings.TrimSpace(*candidatesCSV) == "" {
		fmt.Fprintln(stderr, "speedrun run: --candidates is required")
		return 2
	}
	var cands []CandidateInput
	for _, raw := range strings.Split(*candidatesCSV, ",") {
		p := strings.TrimSpace(raw)
		if p != "" {
			cands = append(cands, CandidateInput{Name: filepath.Base(p), SourcePath: p})
		}
	}

	var rec SpeedrunReceipt
	var err error
	if *track == TrackCUDAPTX {
		rec, err = RunCUDASpeedrun(context.Background(), CUDASpeedrunConfig{
			URL:          *url,
			Op:           *op,
			Candidates:   cands,
			Tournament:   *tournament,
			Concurrency:  *concurrency,
			TargetX:      *targetX,
			Budget:       *budget,
			LlamaURL:     *llamaURL,
			LlamaRefTokS: *llamaRef,
			ModelID:      *modelID,
			Label:        *label,
			Technique:    *technique,
		})
	} else {
		cfg := ArenaConfig{
			Track:          *track,
			TargetX:        *targetX,
			Budget:         *budget,
			BackgroundLoad: true,
			Label:          *label,
			Technique:      *technique,
		}
		if strings.TrimSpace(*baseline) != "" {
			cfg.BaselineSourcePath = *baseline
		} else {
			cfg.BaselineSourceCode = starterCandidateGo
		}
		arena, aerr := NewArena(context.Background(), cfg)
		if aerr != nil {
			fmt.Fprintf(stderr, "speedrun run: %v\n", aerr)
			return 1
		}
		defer arena.Close()

		if *tournament {
			_, _, err = arena.SubmitTournament(context.Background(), cands, *concurrency)
		} else {
			for _, c := range cands {
				if _, err = arena.SubmitReload(context.Background(), c.Name, c.SourcePath, c.SourceCode); err != nil {
					break
				}
			}
		}
		rec = arena.Receipt()
	}
	if err != nil {
		fmt.Fprintf(stderr, "speedrun run: %v\n", err)
		return 1
	}
	if *outPath != "" {
		if err := writeReceiptFile(*outPath, rec); err != nil {
			fmt.Fprintf(stderr, "speedrun run: write receipt: %v\n", err)
			return 1
		}
	}
	if *asJSON {
		return writeOutJSON(stdout, stderr, rec)
	}
	fmt.Fprintf(stdout, "SPEEDRUN %s | crossed=%t t_target=%.2fs | base=%.1f -> best=%.1f tok/s (peak=%.2fx) | drops=%d reupload=%dB | medals=%v\n",
		rec.Track, rec.TargetCrossed, rec.TimeToTargetMs/1000.0, rec.BaselineTokS, rec.BestTokS, rec.PeakSpeedupX, rec.DroppedRequests, rec.WeightReuploadBytes, rec.Medals)
	return 0
}

func runVerifyRecord(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("speedrun verify-record", flag.ContinueOnError)
	fs.SetOutput(stderr)
	receiptPath := fs.String("receipt", "", "receipt JSON path")
	candidatePath := fs.String("candidate", "", "winning candidate source path")
	rerun := fs.Bool("rerun", false, "re-run candidate in a fresh arena to confirm parity and speedup")
	asJSON := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if strings.TrimSpace(*receiptPath) == "" {
		fmt.Fprintln(stderr, "speedrun verify-record: --receipt is required")
		return 2
	}
	rep, err := VerifyReceiptFile(*receiptPath, *candidatePath, *rerun)
	if *asJSON {
		_ = writeOutJSON(stdout, stderr, rep)
	} else {
		fmt.Fprintf(stdout, "VERIFY ok=%t sig=%t parity=%t zero_reupload=%t zero_drops=%t cand_match=%t rerun_ok=%t speedup=%.2fx\n",
			rep.OK, rep.SignatureValid, rep.ParityPassed, rep.ZeroReupload, rep.ZeroDrops, rep.CandidateMatched, rep.RerunPassed, rep.RerunSpeedupX)
	}
	if err != nil || !rep.OK {
		return 1
	}
	return 0
}

func runRecords(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("speedrun records", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", "examples/speedrun/records", "records directory containing receipt JSON files")
	outPath := fs.String("out", "", "write rendered Markdown leaderboard to path")
	asJSON := fs.Bool("json", false, "emit JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	recs, err := LoadRecords(*dir)
	if err != nil {
		fmt.Fprintf(stderr, "speedrun records: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeOutJSON(stdout, stderr, recs)
	}
	md := RenderRecordsMarkdown(recs)
	if *outPath != "" {
		if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
			fmt.Fprintf(stderr, "speedrun records: %v\n", err)
			return 1
		}
		if err := os.WriteFile(*outPath, []byte(md), 0o644); err != nil {
			fmt.Fprintf(stderr, "speedrun records: %v\n", err)
			return 1
		}
		fmt.Fprintf(stdout, "Wrote %s (%d records)\n", *outPath, len(recs))
		return 0
	}
	fmt.Fprint(stdout, md)
	return 0
}

func writeReceiptFile(path string, r SpeedrunReceipt) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}
