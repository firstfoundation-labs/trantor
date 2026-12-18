package speedrun

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"slices"
	"time"
)

const (
	ReceiptSchema        = "trantor.speedrun.receipt/v1"
	RecordSchema         = "trantor.speedrun.record/v1"
	TrackCPUQ8Decode     = "q8-decode-cpu"
	TrackCUDAPTX         = "cuda-ptx"
	DefaultTargetX       = 2.0
	DefaultBudget        = 60 * time.Second
	DefaultParityTol     = 1e-3
	DefaultRegressionTol = 0.01
	DefaultWarmupReps    = 1
	DefaultTimedReps     = 5
	DefaultParityNonces  = 3
	DefaultProbeIndices  = 8
	MaxSourceLines       = 300
	MaxSourceBytes       = 24576
	Q8Magic              = "TRSRQ8V1"
	Q8FormatVersion      = uint32(1)
	Q8Dim                = 512
	Q8HiddenDim          = 1536
	Q8VocabDim           = 1024
	Q8Layers             = 2
	Q8BlockSize          = 32
	Q8DecodeSteps        = 8
	Q8WeightSeed         = uint64(0x5452414E544F5231)
	Q8HeaderBytes        = 64
	DefaultColdRestartS  = 15.0
)

type EvalRequest struct {
	Seed         uint64 `json:"seed"`
	StartToken   int    `json:"start_token"`
	Steps        int    `json:"steps"`
	ProbeIndices []int  `json:"probe_indices"`
}

type EvalResponse struct {
	TokenIDs    []int     `json:"token_ids"`
	ProbeLogits []float32 `json:"probe_logits"`
}

type ParityDetail struct {
	Checked       bool    `json:"checked"`
	Passed        bool    `json:"passed"`
	Nonces        int     `json:"nonces"`
	TokensMatched int     `json:"tokens_matched"`
	TokensTotal   int     `json:"tokens_total"`
	MaxAbsDiff    float64 `json:"max_abs_diff"`
	Tolerance     float64 `json:"tolerance"`
	Reason        string  `json:"reason,omitempty"`
}

type AttemptReceipt struct {
	Index           int          `json:"index"`
	Name            string       `json:"name"`
	SourcePath      string       `json:"source_path,omitempty"`
	SourceSHA256    string       `json:"source_sha256,omitempty"`
	SourceLines     int          `json:"source_lines,omitempty"`
	Status          string       `json:"status"`
	Generation      int          `json:"generation"`
	CompileMs       float64      `json:"compile_ms"`
	EvalMs          float64      `json:"eval_ms"`
	SwapMs          float64      `json:"swap_ms,omitempty"`
	ElapsedMs       float64      `json:"elapsed_ms"`
	Parity          ParityDetail `json:"parity"`
	BaselineMsTok   float64      `json:"baseline_ms_per_tok"`
	CandidateMsTok  float64      `json:"candidate_ms_per_tok"`
	BaselineTokS    float64      `json:"baseline_tok_s"`
	CandidateTokS   float64      `json:"candidate_tok_s"`
	SpeedupX        float64      `json:"speedup_x"`
	AutoRolledBack  bool         `json:"auto_rolled_back,omitempty"`
	WeightReuploadB int64        `json:"weight_reupload_bytes"`
	Reason          string       `json:"reason,omitempty"`
	Timestamp       string       `json:"timestamp"`
}

type Anchors3 struct {
	ObservedTokS        float64 `json:"observed_tok_s"`
	BaselineTokS        float64 `json:"baseline_tok_s"`
	PhysicsCeilingTokS  float64 `json:"physics_ceiling_tok_s,omitempty"`
	PhysicsCeilingBasis string  `json:"physics_ceiling_basis,omitempty"`
	NominalRefTokS      float64 `json:"nominal_ref_tok_s,omitempty"`
	NominalRefLabel     string  `json:"nominal_ref_label,omitempty"`
	RooflinePct         float64 `json:"roofline_pct,omitempty"`
	NominalPct          float64 `json:"nominal_pct,omitempty"`
	PerfRegime          string  `json:"perf_regime"`
	EvidenceClass       string  `json:"evidence_class"`
}

type ColdRestartComparison struct {
	Modeled             bool    `json:"modeled"`
	AssumedColdRestartS float64 `json:"assumed_cold_restart_s"`
	ReloadCount         int     `json:"reload_count"`
	ModeledColdTotalS   float64 `json:"modeled_cold_total_s"`
	HotReloadTotalS     float64 `json:"hot_reload_total_s"`
	SavedS              float64 `json:"saved_s"`
	Note                string  `json:"note"`
}

type SpeedrunReceipt struct {
	Schema              string                `json:"schema"`
	Track               string                `json:"track"`
	JudgeSHA256         string                `json:"judge_sha256"`
	ReceiptSHA256       string                `json:"receipt_sha256"`
	HardwareLabel       string                `json:"hardware_label,omitempty"`
	Label               string                `json:"label,omitempty"`
	Technique           string                `json:"technique,omitempty"`
	StartedAt           string                `json:"started_at"`
	CompletedAt         string                `json:"completed_at"`
	TargetX             float64               `json:"target_x"`
	BudgetMs            float64               `json:"budget_ms"`
	BaselineTokS        float64               `json:"baseline_tok_s"`
	BaselineMsPerTok    float64               `json:"baseline_ms_per_tok"`
	BestTokS            float64               `json:"best_tok_s"`
	BestMsPerTok        float64               `json:"best_ms_per_tok"`
	BestSpeedupX        float64               `json:"best_speedup_x"`
	PeakSpeedupX        float64               `json:"peak_speedup_x"`
	TimeToTargetMs      float64               `json:"time_to_target_ms"`
	TargetCrossed       bool                  `json:"target_crossed"`
	WeightBytes         int64                 `json:"weight_bytes"`
	WeightReuploadBytes int64                 `json:"weight_reupload_bytes"`
	DroppedRequests     int64                 `json:"dropped_requests"`
	TotalReloads        int                   `json:"total_reloads"`
	AppliedReloads      int                   `json:"applied_reloads"`
	RejectedReloads     int                   `json:"rejected_reloads"`
	RolledBackReloads   int                   `json:"rolled_back_reloads"`
	WinnerName          string                `json:"winner_name,omitempty"`
	WinnerSourceSHA256  string                `json:"winner_source_sha256,omitempty"`
	Medals              []string              `json:"medals,omitempty"`
	Anchors             Anchors3              `json:"anchors"`
	ColdRestart         ColdRestartComparison `json:"cold_restart"`
	Attempts            []AttemptReceipt      `json:"attempts"`
}

type LeaderboardRecord struct {
	Schema         string   `json:"schema"`
	ID             string   `json:"id"`
	Track          string   `json:"track"`
	Label          string   `json:"label"`
	Technique      string   `json:"technique"`
	HardwareLabel  string   `json:"hardware_label"`
	BaselineTokS   float64  `json:"baseline_tok_s"`
	BestTokS       float64  `json:"best_tok_s"`
	PeakSpeedupX   float64  `json:"peak_speedup_x"`
	TimeToTargetMs float64  `json:"time_to_target_ms"`
	TargetX        float64  `json:"target_x"`
	TargetCrossed  bool     `json:"target_crossed"`
	TotalReloads   int      `json:"total_reloads"`
	Dropped        int64    `json:"dropped_requests"`
	WeightReupload int64    `json:"weight_reupload_bytes"`
	Medals         []string `json:"medals,omitempty"`
	ReceiptFile    string   `json:"receipt_file"`
	ReceiptSHA256  string   `json:"receipt_sha256"`
	EvidenceClass  string   `json:"evidence_class"`
	RecordedAt     string   `json:"recorded_at"`
}

type CandidateInput struct {
	Name       string `json:"name"`
	SourcePath string `json:"source_path,omitempty"`
	SourceCode string `json:"source_code,omitempty"`
}

type VerifyReport struct {
	OK               bool     `json:"ok"`
	ReceiptPath      string   `json:"receipt_path"`
	Schema           string   `json:"schema"`
	Track            string   `json:"track"`
	SignatureValid   bool     `json:"signature_valid"`
	ParityPassed     bool     `json:"parity_passed"`
	ZeroReupload     bool     `json:"zero_reupload"`
	ZeroDrops        bool     `json:"zero_drops"`
	CandidateMatched bool     `json:"candidate_matched"`
	RerunChecked     bool     `json:"rerun_checked"`
	RerunPassed      bool     `json:"rerun_passed"`
	RerunSpeedupX    float64  `json:"rerun_speedup_x,omitempty"`
	RerunTokS        float64  `json:"rerun_tok_s,omitempty"`
	Errors           []string `json:"errors,omitempty"`
}

func ComputeMedals(r SpeedrunReceipt) []string {
	var medals []string
	if r.TargetCrossed && r.TimeToTargetMs > 0 && r.TimeToTargetMs <= 60_000 {
		medals = append(medals, "SUB_60S")
	}
	if r.TargetCrossed && r.TimeToTargetMs > 0 && r.TimeToTargetMs <= 30_000 {
		medals = append(medals, "SUB_30S")
	}
	if r.TargetCrossed && r.TimeToTargetMs > 0 && r.TimeToTargetMs <= 15_000 {
		medals = append(medals, "SUB_15S")
	}
	if r.WeightReuploadBytes == 0 && r.AppliedReloads > 0 {
		medals = append(medals, "ZERO_REUPLOAD")
	}
	if r.DroppedRequests == 0 && r.AppliedReloads > 0 {
		medals = append(medals, "ZERO_DROP")
	}
	if r.RejectedReloads > 0 || r.RolledBackReloads > 0 {
		medals = append(medals, "ROLLBACK_PROVEN")
	}
	if r.PeakSpeedupX >= 4.0 {
		medals = append(medals, "OVERDRIVE_4X")
	}
	if r.PeakSpeedupX >= 8.0 {
		medals = append(medals, "HYPERDRIVE_8X")
	}
	slices.Sort(medals)
	return medals
}

func receiptDigestPayload(r SpeedrunReceipt) ([]byte, error) {
	clone := r
	clone.ReceiptSHA256 = ""
	return json.Marshal(clone)
}

func SignReceipt(r *SpeedrunReceipt) string {
	if r == nil {
		return ""
	}
	r.ReceiptSHA256 = ""
	b, err := receiptDigestPayload(*r)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(b)
	r.ReceiptSHA256 = hex.EncodeToString(sum[:])
	return r.ReceiptSHA256
}

func VerifyReceiptSignature(r SpeedrunReceipt) bool {
	if r.ReceiptSHA256 == "" {
		return false
	}
	want := r.ReceiptSHA256
	b, err := receiptDigestPayload(r)
	if err != nil {
		return false
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]) == want
}

func ClassifyPerfRegime(rooflinePct, nominalPct float64) string {
	if rooflinePct > 105.0 {
		return "EXCEEDS_PHYSICS_CEILING"
	}
	if (rooflinePct > 0 && rooflinePct < 10.0) || (nominalPct > 0 && nominalPct < 20.0) {
		return "EARLY_BRINGUP"
	}
	if (rooflinePct > 0 && rooflinePct < 35.0) || (nominalPct > 0 && nominalPct < 50.0) {
		return "SUB_NOMINAL"
	}
	if nominalPct > 0 && nominalPct < 80.0 {
		return "APPROACHING_NOMINAL"
	}
	if rooflinePct >= 70.0 && nominalPct >= 80.0 {
		return "NEAR_ROOFLINE"
	}
	return "NOMINAL"
}

func ComputeColdRestartRef(hotReloadTotalS float64, reloadCount int, assumedColdRestartS float64) ColdRestartComparison {
	if assumedColdRestartS <= 0 {
		assumedColdRestartS = DefaultColdRestartS
	}
	coldTotal := float64(reloadCount)*assumedColdRestartS + hotReloadTotalS
	saved := math.Max(0, coldTotal-hotReloadTotalS)
	return ColdRestartComparison{
		Modeled:             true,
		AssumedColdRestartS: assumedColdRestartS,
		ReloadCount:         reloadCount,
		ModeledColdTotalS:   coldTotal,
		HotReloadTotalS:     hotReloadTotalS,
		SavedS:              saved,
		Note:                "[MODELED] Assumes cold process restart + full weight reload per candidate attempt.",
	}
}
