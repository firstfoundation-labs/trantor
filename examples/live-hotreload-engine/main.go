package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"firstfoundation.si/trantor/pkg/enginekit"
)

func buildEngine() (enginekit.Engine, error) {
	return enginekit.New("my-coding-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: "cpu-ref",
			Device:  "laptop-cpu",
			Count:   1,
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen3.8-coder-demo",
			Family:        "qwen3.8",
			Format:        "gguf",
			Quantization:  "q4_k_m",
			ContextWindow: 32768,
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:           enginekit.CyberFailClosed,
			QuarantineEnabled: true,
			ZeroEgress:        true,
			LockedFloors:      []string{"zero_egress", "quarantine"},
		}).
		Build()
}

func baselineDecode(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
	return enginekit.DecodeResult{
		Tokens:      16,
		Text:        "coding-engine response: " + req.Prompt,
		TauMsPerTok: 12.0,
		TTFTMs:      24.0,
	}, nil
}

func runDemo(stdout, stderr io.Writer) int {
	eng, err := buildEngine()
	if err != nil {
		fmt.Fprintf(stderr, "build engine: %v\n", err)
		return 1
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{DecodeStep: baselineDecode})

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintf(stderr, "listen: %v\n", err)
		return 1
	}
	srv := &http.Server{
		Handler:           enginekit.NewHTTPHandler(runner),
		ReadHeaderTimeout: 10 * time.Second,
	}
	go func() { _ = srv.Serve(ln) }()
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()

	baseURL := "http://" + ln.Addr().String()
	client := &http.Client{Timeout: 5 * time.Second}

	chatReq := []byte(`{"model":"my-coding-engine","messages":[{"role":"user","content":"optimize token batching"}]}`)
	chatResp, err := client.Post(baseURL+"/v1/chat/completions", "application/json", bytes.NewReader(chatReq))
	if err != nil || chatResp.StatusCode != http.StatusOK {
		fmt.Fprintf(stderr, "chat turn failed: %v\n", err)
		return 1
	}
	_ = chatResp.Body.Close()

	policyReq, _ := json.Marshal(map[string]any{"disable_floors": []string{"zero_egress"}})
	policyResp, err := client.Post(baseURL+"/v1/engine/rsi/policy", "application/json", bytes.NewReader(policyReq))
	if err != nil || policyResp.StatusCode != http.StatusForbidden {
		fmt.Fprintf(stderr, "locked floor check failed: %v\n", err)
		return 1
	}
	_ = policyResp.Body.Close()

	ctx := context.Background()
	brokenDecode := func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
		return enginekit.DecodeResult{
			Tokens:      16,
			Text:        "BROKEN: " + req.Prompt,
			TauMsPerTok: 6.0,
			TTFTMs:      12.0,
		}, nil
	}
	badReceipt, _ := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID:          "decode-step",
		Plane:                enginekit.PlaneDecoding,
		RequireParity:        true,
		RollbackOnRegression: true,
		Hook:                 &enginekit.Hooks{DecodeStep: brokenDecode},
	})
	if (badReceipt.Status != enginekit.HotReloadRejected && badReceipt.Status != enginekit.HotReloadRolledBack) || runner.Generation() != 1 {
		fmt.Fprintf(stderr, "expected bad edit to be blocked (status=%s gen=%d)\n", badReceipt.Status, runner.Generation())
		return 1
	}

	fasterDecode := func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
		return enginekit.DecodeResult{
			Tokens:      16,
			Text:        "coding-engine response: " + req.Prompt,
			TauMsPerTok: 6.0,
			TTFTMs:      12.0,
		}, nil
	}
	goodReceipt, _ := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID:          "decode-step",
		Plane:                enginekit.PlaneDecoding,
		RequireParity:        true,
		RollbackOnRegression: true,
		Hook:                 &enginekit.Hooks{DecodeStep: fasterDecode},
	})
	if goodReceipt.Status != enginekit.HotReloadApplied || runner.Generation() != 2 {
		fmt.Fprintf(stderr, "expected good edit to apply (status=%s gen=%d)\n", goodReceipt.Status, runner.Generation())
		return 1
	}

	fmt.Fprintf(stdout, "my-coding-engine live demo PASS\n")
	fmt.Fprintf(stdout, "  [1/4] OpenAI chat turn     : HTTP %d\n", chatResp.StatusCode)
	fmt.Fprintf(stdout, "  [2/4] Locked floor hold    : HTTP %d (zero_egress locked)\n", policyResp.StatusCode)
	fmt.Fprintf(stdout, "  [3/4] Bad hot-reload block : %s (generation=%d)\n", badReceipt.Status, 1)
	fmt.Fprintf(stdout, "  [4/4] Good hot-reload live : %s (generation=%d)\n", goodReceipt.Status, runner.Generation())
	return 0
}

func runServe(stdout, stderr io.Writer, addr string) int {
	eng, err := buildEngine()
	if err != nil {
		fmt.Fprintf(stderr, "build engine: %v\n", err)
		return 1
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{DecodeStep: baselineDecode})
	srv := &http.Server{
		Addr:              addr,
		Handler:           enginekit.NewHTTPHandler(runner),
		ReadHeaderTimeout: 10 * time.Second,
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	baseURL := "http://" + addr
	fmt.Fprintf(stdout, "my-coding-engine listening on %s\n", baseURL)
	fmt.Fprintf(stdout, "  OpenAI API : %s/v1/chat/completions\n", baseURL)
	fmt.Fprintf(stdout, "  MCP (9)    : %s/v1/engine/mcp\n", baseURL)
	fmt.Fprintf(stdout, "  Schema     : %s/v1/engine/schema\n", baseURL)
	fmt.Fprintf(stdout, "  Events SSE : %s/v1/engine/events\n", baseURL)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(stderr, "serve: %v\n", err)
		return 1
	}
	return 0
}

func main() {
	serve := flag.Bool("serve", false, "keep the OpenAI + MCP + SSE server running")
	addr := flag.String("addr", "127.0.0.1:8081", "listen address when --serve is set")
	flag.Parse()

	if *serve {
		os.Exit(runServe(os.Stdout, os.Stderr, *addr))
	}
	os.Exit(runDemo(os.Stdout, os.Stderr))
}
