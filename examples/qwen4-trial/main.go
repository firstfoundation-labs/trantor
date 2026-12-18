// Command qwen4-trial measures warm CPU prefill on a reserved Linux worker.
package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/windowgate"
)

const (
	model   = "Qwen4-35B-A3B-Q4_K_M"
	weights = "8b2eaf5b9fb060196e0ad2132b87083beb7b66889a4a757ef3d83fdb0b708e9e"
	schema  = "qwen4.prefill.v1"
)

//go:embed prompts.txt
var prompts []byte

type identity struct {
	Schema  string `json:"schema"`
	Model   string `json:"model"`
	Weights string `json:"weights_sha256"`
	Threads int    `json:"threads"`
	Vocab   int    `json:"vocab"`
	Tokens  int    `json:"prompt_tokens"`
}

func evaluateScore(data []byte, binary string, tokens, blocks int) (bool, error) {
	var result struct {
		identity
		Binary string `json:"binary_sha256"`
		Pass   *bool  `json:"meets_conservative_1_5x"`
		Timing struct {
			Count int `json:"pair_count"`
		} `json:"timing"`
	}
	if err := json.Unmarshal(data, &result); err != nil {
		return false, err
	}
	want := identity{schema, model, weights, 8, 248320, tokens}
	if result.identity != want || result.Binary != binary || result.Timing.Count != blocks || result.Pass == nil {
		return false, fmt.Errorf("scorer did not return a verdict for this trial")
	}
	if *result.Pass && blocks < 30 {
		return false, fmt.Errorf("scorer promoted a pilot")
	}
	return *result.Pass, nil
}

func compareReference(reference, current []byte) error {
	type result struct {
		Arm    string `json:"arm"`
		Logits string `json:"logits_sha256"`
		NextID int    `json:"next_id"`
		Step   string `json:"continuation_sha256"`
		StepID int    `json:"continuation_id"`
	}
	type receipt struct {
		identity
		Blocks []struct {
			Prompt string   `json:"prompt_sha256"`
			Runs   []result `json:"runs"`
		} `json:"blocks"`
	}
	var prior, trial receipt
	if err := json.Unmarshal(reference, &prior); err != nil {
		return err
	}
	if err := json.Unmarshal(current, &trial); err != nil {
		return err
	}
	if prior.identity != trial.identity || len(trial.Blocks) == 0 || len(prior.Blocks) < len(trial.Blocks) {
		return fmt.Errorf("reference does not cover this workload")
	}
	for i, b := range trial.Blocks {
		a := prior.Blocks[i]
		if b.Prompt != a.Prompt || len(b.Runs) != 3 || !slices.Equal(b.Runs, a.Runs) {
			return fmt.Errorf("block %d changed prompt, run order, logits or greedy IDs", i+1)
		}
	}
	return nil
}

func readSmall(path string) []byte {
	const limit = 4 << 20
	f, err := os.Open(path)
	must(err)
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	must(err)
	must(f.Close())
	if len(b) > limit {
		log.Fatalf("%s exceeds 4 MiB", path)
	}
	return b
}

func scoreBytes(scorer string, input []byte) []byte {
	cmd := windowgate.Command(scorer, "/dev/stdin")
	cmd.Stdin = bytes.NewReader(input)
	cmd.Stderr = os.Stderr
	data, err := cmd.Output()
	must(err)
	return data
}

func snapshotDigest(path string, data []byte) (string, error) {
	sum := fmt.Sprintf("%x", sha256.Sum256(data))
	if digest(path) != sum {
		return "", fmt.Errorf("%s changed during the trial", path)
	}
	return sum, nil
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

func abs(raw string) string {
	if raw == "" {
		log.Fatal("provide the required paths with -score and -gguf")
	}
	p, err := filepath.Abs(raw)
	must(err)
	_, err = os.Stat(p)
	must(err)
	return p
}

func digest(path string) string {
	f, err := os.Open(path)
	must(err)
	h := sha256.New()
	_, err = io.Copy(h, f)
	must(err)
	must(f.Close())
	return fmt.Sprintf("%x", h.Sum(nil))
}

func main() {
	log.SetFlags(0)
	lab := flag.String("lab", ".", "source root containing internal/ggufload")
	score := flag.String("score", "", "built TIR examples/qwen4-score executable")
	gguf := flag.String("gguf", "", "first local Qwen4-35B-A3B-Q4_K_M shard")
	panel := flag.String("panel", "", "text file with separate warmup (default embedded English prompts)")
	reference := flag.String("reference", "", "prior runs.json to check all outputs against")
	root := flag.String("out", os.TempDir(), "existing directory for new results")
	blocks := flag.Int("blocks", 3, "3 for screen or 30 for confirmation")
	tokens := flag.Int("tokens", 4, "BPE prefix length per text line")
	limit := flag.Int("seconds", 900, "collector timeout in seconds")
	profile := flag.Bool("profile", false, "collect CPU samples during screening")
	flag.Parse()
	if flag.NArg() != 0 || (*blocks != 3 && *blocks != 30) || *tokens < 2 || *tokens > 4096 || *limit < 1 || *limit > 3600 || (*profile && *blocks != 3) {
		flag.Usage()
		os.Exit(2)
	}
	start := time.Now()
	repo, scorer, checkpoint := abs(*lab), abs(*score), abs(*gguf)
	pkg := filepath.Join(repo, "internal", "ggufload")
	source := abs(filepath.Join(pkg, "qwen4_cpu_bench_test.go"))
	out, err := os.MkdirTemp(abs(*root), "q4-")
	must(err)
	log.Printf("Evidence %s", out)
	path := func(file string) string { return filepath.Join(out, file) }
	bin := path("collector.test")
	text := path("panel.txt")
	input := prompts
	if *panel != "" {
		input = readSmall(abs(*panel))
	}
	must(os.WriteFile(text, input, 0600))
	scorerSHA := digest(scorer)
	var prior []byte
	if *reference != "" {
		prior = readSmall(abs(*reference))
		ref := path("reference.json")
		must(os.WriteFile(ref, prior, 0600))
		scoreBytes(scorer, prior)
	}

	replace := map[string]string{}
	files, err := os.ReadDir(pkg)
	must(err)
	for _, entry := range files {
		p := filepath.Join(pkg, entry.Name())
		if strings.HasSuffix(entry.Name(), "_test.go") && p != source {
			replace[p] = ""
		}
	}
	wire, err := json.Marshal(map[string]any{"Replace": replace})
	must(err)
	must(os.WriteFile(path("overlay.json"), wire, 0600))
	compileStart := time.Now()
	build := windowgate.Command("go", "test", "-c", "-overlay="+path("overlay.json"), "-o", bin, "./internal/ggufload")
	build.Dir = repo
	build.Env = append(os.Environ(), "GOWORK=off", "GOMAXPROCS=2", "GOFLAGS=-p=2", "CUDA_VISIBLE_DEVICES=-1")
	build.Stdout, build.Stderr = os.Stderr, os.Stderr
	must(build.Run())
	compileTime := time.Since(compileStart)
	binarySHA := digest(bin)
	limitArg := strconv.Itoa(*limit) + "s"
	args := []string{
		"--quiet", "--user", "--scope", "-p", "MemoryMax=21G", "-p", "MemorySwapMax=0",
		"--", "timeout", "-k", "10s", limitArg, bin, "-test.timeout=" + limitArg,
		"-test.run", "^TestQwen4CPUTriples$", "-test.v",
	}
	if *profile {
		args = append(args, "-test.cpuprofile="+path("trial.cpu"))
	}
	collect := windowgate.Command("systemd-run", args...)
	collect.Dir = pkg
	collect.Env = append(os.Environ(),
		"GOWORK=off", "CUDA_VISIBLE_DEVICES=-1", "GOMAXPROCS=8", "GOMEMLIMIT=18GiB", "GOGC=40",
		"TRANTOR_QWEN4_CPU_GGUF="+checkpoint, "TRANTOR_QWEN4_CPU_TEXT="+text,
		"TRANTOR_QWEN4_CPU_BLOCKS="+strconv.Itoa(*blocks), "TRANTOR_QWEN4_CPU_TOKENS="+strconv.Itoa(*tokens),
		"TRANTOR_QWEN4_CPU_OUTPUT="+path("runs.json"),
	)
	trace, err := os.Create(path("collector.log"))
	must(err)
	collect.Stdout, collect.Stderr = trace, trace
	collectStart := time.Now()
	err = collect.Run()
	collectTime := time.Since(collectStart)
	must(trace.Close())
	if err != nil {
		log.Fatalf("see %s (%v)", path("collector.log"), err)
	}
	runs := readSmall(path("runs.json"))
	scoreStart := time.Now()
	data := scoreBytes(scorer, runs)
	scoreTime := time.Since(scoreStart)
	pass, err := evaluateScore(data, binarySHA, *tokens, *blocks)
	must(err)
	var refSHA string
	if *reference != "" {
		must(compareReference(prior, runs))
		refSHA, err = snapshotDigest(path("reference.json"), prior)
		must(err)
	}
	if binarySHA != digest(bin) || scorerSHA != digest(scorer) {
		log.Fatal("collector or scorer changed during trial")
	}
	promptSHA, err := snapshotDigest(text, input)
	must(err)
	runsSHA, err := snapshotDigest(path("runs.json"), runs)
	must(err)
	must(os.WriteFile(path("score.json"), data, 0600))
	scoreSHA, err := snapshotDigest(path("score.json"), data)
	must(err)
	total := time.Since(start)
	meta := map[string]any{
		"schema": "qwen4.iteration.v1", "started_utc": start.UTC(),
		"compile_ns": compileTime.Nanoseconds(), "collection_ns": collectTime.Nanoseconds(),
		"score_ns": scoreTime.Nanoseconds(), "through_validation_ns": total.Nanoseconds(),
		"within_180_seconds": total <= 180*time.Second, "meets_conservative_1_5x": pass,
		"prompt_file_sha256": promptSHA, "scorer_sha256": scorerSHA, "reference_sha256": refSHA,
		"runs_sha256": runsSHA, "score_sha256": scoreSHA,
		"profile": *profile, "blocks": *blocks, "tokens": *tokens,
	}
	report, err := json.MarshalIndent(meta, "", "  ")
	must(err)
	must(os.WriteFile(path("iteration.json"), append(report, '\n'), 0600))
	log.Printf("Build %s, collect %s, score %s, total through validation %s", compileTime, collectTime, scoreTime, total)
	_, err = os.Stdout.Write(data)
	must(err)
	if *blocks == 3 {
		log.Print("Pilot only. Use 30 unprofiled blocks for confirmation.")
	} else if !pass {
		log.Print("Confirmation missed the 1.5x gate. See score.json for timing and drift.")
		os.Exit(3)
	}
}
