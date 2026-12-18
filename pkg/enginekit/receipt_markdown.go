package enginekit

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
)

const (
	EvidenceTagHWWitnessed = "[HW-WITNESSED]"
	EvidenceTagSWVerified  = "[SW-VERIFIED]"

	VerdictPass    = "PASS"
	VerdictFail    = "FAIL"
	VerdictPivotP4 = "PIVOT_P4"

	VacuousEmptySHA256Digest = "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

	MinHighAmdahlWallSharePct        = 15.0
	MaxHighAmdahlLogitKL             = 1e-4
	MinHighAmdahlTokensVerified      = 64
	MaxHighAmdahlInactiveOverheadPct = 0.2
)

type CartridgeReceiptSummary struct {
	CartridgeRef        string  `json:"cartridge_ref"`
	OpName              string  `json:"op_name"`
	HardwareTarget      string  `json:"hardware_target"`
	EvidenceTag         string  `json:"evidence_tag"`
	OpWallSharePct      float64 `json:"op_wall_share_pct"`
	Trials              int     `json:"trials"`
	SpeedupPct          float64 `json:"speedup_pct"`
	CI95LowPct          float64 `json:"ci95_low_pct"`
	CI95HighPct         float64 `json:"ci95_high_pct"`
	MaxLogitKL          float64 `json:"max_logit_kl"`
	TokensVerified      int     `json:"tokens_verified"`
	WeightReuploadBytes int64   `json:"weight_reupload_bytes"`
	InactiveOverheadPct float64 `json:"inactive_overhead_pct"`
	ReceiptDigest       string  `json:"receipt_digest"`
	Verdict             string  `json:"verdict"`
}

func ComputeCartridgeReceiptSummaryDigest(in CartridgeReceiptSummary) (string, error) {
	in.ReceiptDigest = ""
	raw, err := json.Marshal(in)
	if err != nil {
		return "", &Error{Code: CodeInvalid, Op: "receipt_markdown.digest", Err: err}
	}
	digest, err := ComputeCanonicalJSONDigest(raw)
	if err != nil {
		return "", &Error{Code: CodeInvalid, Op: "receipt_markdown.digest", Err: err}
	}
	return digest, nil
}

func FormatReceiptMarkdown(in CartridgeReceiptSummary) (string, error) {
	cartridgeRef, err := validateSingleLineField("cartridge_ref", in.CartridgeRef)
	if err != nil {
		return "", err
	}
	opName, err := validateSingleLineField("op_name", in.OpName)
	if err != nil {
		return "", err
	}
	hwTarget, err := validateSingleLineField("hardware_target", in.HardwareTarget)
	if err != nil {
		return "", err
	}
	switch in.EvidenceTag {
	case EvidenceTagHWWitnessed, EvidenceTagSWVerified:
	default:
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid evidence_tag %q: must be %q or %q", in.EvidenceTag, EvidenceTagHWWitnessed, EvidenceTagSWVerified),
		}
	}
	switch in.Verdict {
	case VerdictPass, VerdictFail, VerdictPivotP4:
	default:
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid verdict %q: must be %q, %q, or %q", in.Verdict, VerdictPass, VerdictFail, VerdictPivotP4),
		}
	}
	digest, err := validateNonVacuousSHA256Digest(in.ReceiptDigest)
	if err != nil {
		return "", err
	}
	if !isFinite(in.OpWallSharePct) || in.OpWallSharePct < 0 || in.OpWallSharePct > 100 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid op_wall_share_pct %v: must be finite and within [0, 100]", in.OpWallSharePct),
		}
	}
	if in.Trials <= 0 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid trials %d: must be > 0", in.Trials),
		}
	}
	if !isFinite(in.SpeedupPct) || !isFinite(in.CI95LowPct) || !isFinite(in.CI95HighPct) {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  errors.New("speedup_pct, ci95_low_pct, and ci95_high_pct must be finite"),
		}
	}
	if in.CI95LowPct > in.CI95HighPct {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid 95%% CI bounds: low %v > high %v", in.CI95LowPct, in.CI95HighPct),
		}
	}
	if !isFinite(in.MaxLogitKL) || in.MaxLogitKL < 0 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid max_logit_kl %v: must be finite and >= 0", in.MaxLogitKL),
		}
	}
	if in.TokensVerified < 0 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid tokens_verified %d: must be >= 0", in.TokensVerified),
		}
	}
	if in.WeightReuploadBytes < 0 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid weight_reupload_bytes %d: must be >= 0", in.WeightReuploadBytes),
		}
	}
	if !isFinite(in.InactiveOverheadPct) || in.InactiveOverheadPct < 0 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("invalid inactive_overhead_pct %v: must be finite and >= 0", in.InactiveOverheadPct),
		}
	}

	line1 := fmt.Sprintf("**%s** %s | op=`%s` | cartridge=`%s` | target=`%s`",
		in.Verdict, in.EvidenceTag, opName, cartridgeRef, hwTarget)
	line2 := fmt.Sprintf("s_o=%.1f%% | ABAB(N=%d) speedup=%+.2f%% (95%% CI [%+.2f%%, %+.2f%%]) | max_kl=%.2e | tokens=%d",
		in.OpWallSharePct, in.Trials, in.SpeedupPct, in.CI95LowPct, in.CI95HighPct, in.MaxLogitKL, in.TokensVerified)
	line3 := fmt.Sprintf("weight_reupload=%dB | inactive_overhead=%.3f%% | receipt=`%s`",
		in.WeightReuploadBytes, in.InactiveOverheadPct, digest)

	return line1 + "\n" + line2 + "\n" + line3, nil
}

func EvaluateHighAmdahlGates(in CartridgeReceiptSummary) (bool, []string) {
	var reasons []string
	if !isFinite(in.OpWallSharePct) || in.OpWallSharePct < MinHighAmdahlWallSharePct {
		reasons = append(reasons, fmt.Sprintf("op_wall_share_pct=%.2f%% < %.1f%%", in.OpWallSharePct, MinHighAmdahlWallSharePct))
	}
	if !isFinite(in.MaxLogitKL) || in.MaxLogitKL < 0 || in.MaxLogitKL > MaxHighAmdahlLogitKL {
		reasons = append(reasons, fmt.Sprintf("max_logit_kl=%.2e > %.0e", in.MaxLogitKL, MaxHighAmdahlLogitKL))
	}
	if in.TokensVerified < MinHighAmdahlTokensVerified {
		reasons = append(reasons, fmt.Sprintf("tokens_verified=%d < %d", in.TokensVerified, MinHighAmdahlTokensVerified))
	}
	if in.WeightReuploadBytes != 0 {
		reasons = append(reasons, fmt.Sprintf("weight_reupload_bytes=%d != 0", in.WeightReuploadBytes))
	}
	if !isFinite(in.InactiveOverheadPct) || in.InactiveOverheadPct < 0 || in.InactiveOverheadPct > MaxHighAmdahlInactiveOverheadPct {
		reasons = append(reasons, fmt.Sprintf("inactive_overhead_pct=%.3f%% > %.1f%%", in.InactiveOverheadPct, MaxHighAmdahlInactiveOverheadPct))
	}
	return len(reasons) == 0, reasons
}

func validateSingleLineField(name, raw string) (string, error) {
	v := strings.TrimSpace(raw)
	if v == "" {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("%s must be non-empty", name),
		}
	}
	if strings.ContainsAny(v, "\r\n") {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("%s must not contain newlines", name),
		}
	}
	return v, nil
}

func validateNonVacuousSHA256Digest(raw string) (string, error) {
	d := strings.TrimSpace(raw)
	if d == "" {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  errors.New("receipt_digest must be non-empty"),
		}
	}
	if !strings.HasPrefix(d, "sha256:") {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("receipt_digest %q must have sha256: prefix", d),
		}
	}
	hexPart := strings.ToLower(strings.TrimPrefix(d, "sha256:"))
	if len(hexPart) != 64 {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("receipt_digest %q must contain 64 hex chars", d),
		}
	}
	if _, err := hex.DecodeString(hexPart); err != nil {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  fmt.Errorf("receipt_digest %q contains invalid hex: %w", d, err),
		}
	}
	normalized := "sha256:" + hexPart
	if normalized == VacuousEmptySHA256Digest {
		return "", &Error{
			Code: CodeInvalid,
			Op:   "receipt_markdown.format",
			Err:  errors.New("receipt_digest must not be vacuous sha256(\"\")"),
		}
	}
	return normalized, nil
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
