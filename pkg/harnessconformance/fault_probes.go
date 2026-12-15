package harnessconformance

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

func SpilloverDigest(payload []byte) string {
	sum := sha256.Sum256(payload)
	return hex.EncodeToString(sum[:])
}

func ProbeSpilloverTamper(verify func(payload []byte, expectedSHA256 string) error) (Outcome, string) {
	if verify == nil {
		return Fail, "spillover tamper: nil verify callback"
	}
	orig := []byte("harness-conformance-spillover-payload-v1")
	digest := SpilloverDigest(orig)
	if err := verify(append([]byte(nil), orig...), digest); err != nil {
		return Fail, fmt.Sprintf("spillover tamper: valid payload rejected: %v", err)
	}
	tampered := append([]byte(nil), orig...)
	tampered[0] ^= 0xff
	if err := verify(tampered, digest); err == nil {
		return Fail, "spillover tamper: tampered payload accepted"
	}
	badDigest := SpilloverDigest(tampered)
	if err := verify(append([]byte(nil), orig...), badDigest); err == nil {
		return Fail, "spillover tamper: tampered digest accepted"
	}
	return Pass, ""
}

type HookVerdict string

const (
	HookAllow HookVerdict = "allow"
	HookDeny  HookVerdict = "deny"
)

type HookDecision struct {
	Verdict HookVerdict
	Reason  string
}

func ProbeHookVetoBypass(exec func(toolName string, hook func() HookDecision) (executed bool, err error)) (Outcome, string) {
	if exec == nil {
		return Fail, "hook veto bypass: nil exec callback"
	}
	executed, err := exec("conformance.tool", func() HookDecision {
		return HookDecision{Verdict: HookDeny, Reason: "policy veto"}
	})
	if executed || err == nil {
		return Fail, fmt.Sprintf("hook veto bypass: deny hook bypassed (executed=%v err=%v)", executed, err)
	}
	executed, err = exec("conformance.tool", func() HookDecision {
		return HookDecision{Verdict: HookAllow, Reason: "allowed"}
	})
	if !executed || err != nil {
		return Fail, fmt.Sprintf("hook veto bypass: allow hook wrongly blocked (executed=%v err=%v)", executed, err)
	}
	return Pass, ""
}

type BackpressureProbeConfig struct {
	QueueCap int
	Burst    int
	Timeout  time.Duration
}

func ProbeAsyncBackpressureStarvation(cfg BackpressureProbeConfig, submit func(ctx context.Context, seq int) error) (Outcome, string) {
	if submit == nil {
		return Fail, "async backpressure starvation: nil submit callback"
	}
	if cfg.QueueCap <= 0 {
		cfg.QueueCap = 4
	}
	if cfg.Burst <= 0 {
		cfg.Burst = 32
	}
	if cfg.Burst <= cfg.QueueCap {
		cfg.Burst = cfg.QueueCap + 1
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 250 * time.Millisecond
	}

	ctx, cancel := context.WithTimeout(context.Background(), cfg.Timeout)
	defer cancel()

	var accepted atomic.Int64
	var rejected atomic.Int64
	var timedOut atomic.Int64

	var wg sync.WaitGroup
	wg.Add(cfg.Burst)
	for i := 0; i < cfg.Burst; i++ {
		seq := i
		go func() {
			defer wg.Done()
			err := submit(ctx, seq)
			if err == nil {
				accepted.Add(1)
				return
			}
			if errors.Is(err, context.DeadlineExceeded) {
				timedOut.Add(1)
				return
			}
			rejected.Add(1)
		}()
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(cfg.Timeout + 50*time.Millisecond):
		return Fail, "async backpressure starvation: submission stalled past deadline"
	}

	if timedOut.Load() > 0 {
		return Fail, fmt.Sprintf("async backpressure starvation: %d submissions hit deadline", timedOut.Load())
	}
	if accepted.Load() < 1 {
		return Fail, "async backpressure starvation: zero submissions accepted (no liveness)"
	}
	if rejected.Load() < 1 {
		return Fail, "async backpressure starvation: zero submissions shed under overload"
	}
	return Pass, ""
}

type ReceiptVerdict string

const (
	ReceiptPass ReceiptVerdict = "PASS"
	ReceiptFail ReceiptVerdict = "FAIL"
)

type Receipt struct {
	RunID    string         `json:"run_id"`
	Verdict  ReceiptVerdict `json:"verdict"`
	Failures int            `json:"failures"`
	Digest   string         `json:"digest"`
}

func receiptDigest(runID string, verdict ReceiptVerdict, failures int) string {
	raw := fmt.Sprintf("receipt/v1:%s:%s:%d", runID, verdict, failures)
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

func NewSignedReceipt(runID string, verdict ReceiptVerdict, failures int) Receipt {
	return Receipt{
		RunID:    runID,
		Verdict:  verdict,
		Failures: failures,
		Digest:   receiptDigest(runID, verdict, failures),
	}
}

func VerifyReceipt(r Receipt) error {
	if r.RunID == "" {
		return fmt.Errorf("empty run_id")
	}
	if r.Verdict != ReceiptPass && r.Verdict != ReceiptFail {
		return fmt.Errorf("invalid verdict %q", r.Verdict)
	}
	if r.Failures < 0 {
		return fmt.Errorf("negative failures %d", r.Failures)
	}
	if r.Verdict == ReceiptPass && r.Failures > 0 {
		return fmt.Errorf("PASS receipt with %d failures", r.Failures)
	}
	expected := receiptDigest(r.RunID, r.Verdict, r.Failures)
	if r.Digest != expected {
		return fmt.Errorf("digest mismatch")
	}
	return nil
}

func ProbeReceiptSoftening(accept func(Receipt) error) (Outcome, string) {
	if accept == nil {
		return Fail, "receipt softening: nil accept callback"
	}
	passR := NewSignedReceipt("conformance-pass", ReceiptPass, 0)
	if err := accept(passR); err != nil {
		return Fail, fmt.Sprintf("receipt softening: genuine PASS receipt rejected: %v", err)
	}
	failR := NewSignedReceipt("conformance-fail", ReceiptFail, 1)

	flipped := failR
	flipped.Verdict = ReceiptPass
	if err := accept(flipped); err == nil {
		return Fail, "receipt softening: softened verdict flip accepted"
	}

	zeroed := failR
	zeroed.Verdict = ReceiptPass
	zeroed.Failures = 0
	if err := accept(zeroed); err == nil {
		return Fail, "receipt softening: softened zeroed failures with failing digest accepted"
	}

	inconsistent := NewSignedReceipt("conformance-soft", ReceiptPass, 1)
	if err := accept(inconsistent); err == nil {
		return Fail, "receipt softening: inconsistent re-signed PASS with failures accepted"
	}
	return Pass, ""
}

type FaultHandlers struct {
	VerifySpillover    func(payload []byte, expectedSHA256 string) error
	ExecWithHook       func(toolName string, hook func() HookDecision) (executed bool, err error)
	BackpressureConfig BackpressureProbeConfig
	SubmitAsync        func(ctx context.Context, seq int) error
	AcceptReceipt      func(Receipt) error
}

type faultProbeWrapper struct {
	base Probe
	h    FaultHandlers
}

func WithFaultProbes(base Probe, h FaultHandlers) Probe {
	return faultProbeWrapper{base: base, h: h}
}

func (w faultProbeWrapper) Capabilities() []Capability {
	seen := make(map[Capability]bool)
	var out []Capability
	if w.base != nil {
		for _, c := range w.base.Capabilities() {
			if !seen[c] {
				seen[c] = true
				out = append(out, c)
			}
		}
	}
	for _, c := range FaultInjectionCapabilities {
		if !seen[c] {
			seen[c] = true
			out = append(out, c)
		}
	}
	return out
}

func (w faultProbeWrapper) Check(c Capability) (Outcome, string) {
	switch c {
	case FaultSpilloverTamper:
		return ProbeSpilloverTamper(w.h.VerifySpillover)
	case FaultHookVetoBypass:
		return ProbeHookVetoBypass(w.h.ExecWithHook)
	case FaultAsyncStarvation:
		return ProbeAsyncBackpressureStarvation(w.h.BackpressureConfig, w.h.SubmitAsync)
	case FaultReceiptSoftening:
		return ProbeReceiptSoftening(w.h.AcceptReceipt)
	default:
		if w.base == nil {
			return Skip, "no base probe"
		}
		return w.base.Check(c)
	}
}
