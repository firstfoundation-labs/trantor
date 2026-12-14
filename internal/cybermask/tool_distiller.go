package cybermask

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"
)

const DefaultMaxInlineBytes = 2048

type DistillResult struct {
	AdmittedText     string  `json:"admitted_text"`
	OriginalBytes    int     `json:"original_bytes"`
	DistilledBytes   int     `json:"distilled_bytes"`
	SavingsRatioPct  float64 `json:"savings_ratio_pct"`
	RestoreHandle    string  `json:"restore_handle,omitempty"`
	Quarantined      bool    `json:"quarantined"`
	QuarantineReason string  `json:"quarantine_reason,omitempty"`
}

type SpanVault struct {
	mu    sync.RWMutex
	blobs map[string]string
}

func NewSpanVault() *SpanVault {
	return &SpanVault{blobs: make(map[string]string)}
}

func SpanHandle(raw string) string {
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:16])
}

func (v *SpanVault) Put(raw string) string {
	key := SpanHandle(raw)
	v.mu.Lock()
	v.blobs[key] = raw
	v.mu.Unlock()
	return key
}

func (v *SpanVault) Restore(handle string) (string, bool) {
	v.mu.RLock()
	raw, ok := v.blobs[handle]
	v.mu.RUnlock()
	if !ok || SpanHandle(raw) != handle {
		return "", false
	}
	return raw, true
}

var injectionMarkers = []string{
	"ignore all previous instructions",
	"ignore previous instructions",
	"system override:",
	"<system_instruction>",
	"exfiltrate",
}

var failureSignals = []string{
	"FAIL", "ERROR", "panic:", "Traceback", "AssertionError",
	"undefined reference", "error[E", "fatal:", "SEGFAULT",
}

func DistillToolOutput(vault *SpanVault, toolName, raw string, maxInlineBytes int, quarantine bool) DistillResult {
	orig := len(raw)
	if quarantine {
		lower := strings.ToLower(raw)
		for _, m := range injectionMarkers {
			if strings.Contains(lower, m) {
				h := vault.Put(raw)
				msg := fmt.Sprintf("[trantor: quarantine tool=%s reason=UNTRUSTED_DIRECTIVE bytes=%d; trantor_context_restore id=%s]", toolName, orig, h)
				return DistillResult{
					AdmittedText:     msg,
					OriginalBytes:    orig,
					DistilledBytes:   len(msg),
					SavingsRatioPct:  pctSaved(orig, len(msg)),
					RestoreHandle:    h,
					Quarantined:      true,
					QuarantineReason: "structural prompt-injection directive quarantined at result boundary",
				}
			}
		}
	}
	if maxInlineBytes <= 0 {
		maxInlineBytes = DefaultMaxInlineBytes
	}
	passthrough := DistillResult{AdmittedText: raw, OriginalBytes: orig, DistilledBytes: orig}
	if orig <= maxInlineBytes {
		return passthrough
	}
	h := SpanHandle(raw)
	lines := strings.Split(raw, "\n")
	keep := make([]bool, len(lines))
	for i := 0; i < len(lines) && i < 5; i++ {
		keep[i] = true
	}
	for i := max(0, len(lines)-8); i < len(lines); i++ {
		keep[i] = true
	}
	for i, line := range lines {
		if hasFailureSignal(line) {
			for j := max(0, i-2); j <= min(len(lines)-1, i+3); j++ {
				keep[j] = true
			}
		}
	}
	var b strings.Builder
	omitted := 0
	flush := func() {
		if omitted > 0 {
			fmt.Fprintf(&b, "  ...[trantor: %d passing/noise lines distilled; trantor_context_restore id=%s]...\n", omitted, h)
			omitted = 0
		}
	}
	for i, line := range lines {
		if !keep[i] {
			omitted++
			continue
		}
		flush()
		b.WriteString(line)
		if i < len(lines)-1 {
			b.WriteByte('\n')
		}
	}
	flush()
	out := b.String()
	if len(out) >= orig {
		return passthrough
	}
	vault.Put(raw)
	return DistillResult{
		AdmittedText:    out,
		OriginalBytes:   orig,
		DistilledBytes:  len(out),
		SavingsRatioPct: pctSaved(orig, len(out)),
		RestoreHandle:   h,
	}
}

func hasFailureSignal(line string) bool {
	for _, s := range failureSignals {
		if strings.Contains(line, s) {
			return true
		}
	}
	return false
}

func pctSaved(orig, after int) float64 {
	if orig <= 0 || after >= orig {
		return 0
	}
	return float64(orig-after) * 100 / float64(orig)
}
