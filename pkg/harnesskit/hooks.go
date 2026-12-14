package harnesskit

import (
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"
)

// SpilloverHandle references bounded out-of-band output written to disk.
type SpilloverHandle struct {
	Path        string `json:"path"`
	Encoding    string `json:"encoding,omitempty"`
	TotalBytes  int64  `json:"total_bytes"`
	TotalLines  int    `json:"total_lines"`
	ElidedLines int    `json:"elided_lines"`
	HeadLines   int    `json:"head_lines,omitempty"`
	TailLines   int    `json:"tail_lines,omitempty"`
	SHA256      string `json:"sha256,omitempty"`
}

func (h SpilloverHandle) Validate() error {
	if strings.TrimSpace(h.Path) == "" {
		return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: errors.New("path is required")}
	}
	if h.TotalBytes < 0 {
		return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: fmt.Errorf("total_bytes cannot be negative: %d", h.TotalBytes)}
	}
	if h.TotalLines < 0 || h.ElidedLines < 0 || h.HeadLines < 0 || h.TailLines < 0 {
		return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: errors.New("line counts cannot be negative")}
	}
	if h.ElidedLines > h.TotalLines {
		return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: fmt.Errorf("elided_lines (%d) exceeds total_lines (%d)", h.ElidedLines, h.TotalLines)}
	}
	if h.HeadLines+h.TailLines+h.ElidedLines > h.TotalLines {
		return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: fmt.Errorf("head+tail+elided (%d) exceeds total_lines (%d)", h.HeadLines+h.TailLines+h.ElidedLines, h.TotalLines)}
	}
	if h.SHA256 != "" {
		if len(h.SHA256) != 64 {
			return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: fmt.Errorf("sha256 must be 64 hex chars, got %d", len(h.SHA256))}
		}
		if _, err := hex.DecodeString(h.SHA256); err != nil {
			return &Error{Code: CodeInvalid, Op: "spillover_handle.validate", Err: fmt.Errorf("invalid sha256 hex: %w", err)}
		}
	}
	return nil
}

type HookPhase string

const (
	HookPhasePreInvocation HookPhase = "pre_invocation"
	HookPhasePreToolUse    HookPhase = "pre_tool_use"
	HookPhasePostToolUse   HookPhase = "post_tool_use"
	HookPhaseStop          HookPhase = "stop"
)

func (p HookPhase) IsValid() bool {
	switch p {
	case HookPhasePreInvocation, HookPhasePreToolUse, HookPhasePostToolUse, HookPhaseStop:
		return true
	default:
		return false
	}
}

type HookVerdict string

const (
	HookVerdictAllow   HookVerdict = "allow"
	HookVerdictRewrite HookVerdict = "rewrite"
	HookVerdictDeny    HookVerdict = "deny"
	HookVerdictAbstain HookVerdict = "abstain"
)

func (v HookVerdict) IsValid() bool {
	switch v {
	case HookVerdictAllow, HookVerdictRewrite, HookVerdictDeny, HookVerdictAbstain:
		return true
	default:
		return false
	}
}

type HookAuditRecord struct {
	HookID     string           `json:"hook_id"`
	Phase      HookPhase        `json:"phase"`
	Verdict    HookVerdict      `json:"verdict"`
	ToolName   string           `json:"tool_name,omitempty"`
	Reason     string           `json:"reason,omitempty"`
	DurationMs int64            `json:"duration_ms,omitempty"`
	Spillover  *SpilloverHandle `json:"spillover,omitempty"`
	Timestamp  time.Time        `json:"timestamp"`
}

func (r HookAuditRecord) Validate() error {
	if strings.TrimSpace(r.HookID) == "" {
		return &Error{Code: CodeInvalid, Op: "hook_audit_record.validate", Err: errors.New("hook_id is required")}
	}
	if !r.Phase.IsValid() {
		return &Error{Code: CodeInvalid, Op: "hook_audit_record.validate", Err: fmt.Errorf("invalid hook phase %q", r.Phase)}
	}
	if !r.Verdict.IsValid() {
		return &Error{Code: CodeInvalid, Op: "hook_audit_record.validate", Err: fmt.Errorf("invalid hook verdict %q", r.Verdict)}
	}
	if r.DurationMs < 0 {
		return &Error{Code: CodeInvalid, Op: "hook_audit_record.validate", Err: fmt.Errorf("duration_ms cannot be negative: %d", r.DurationMs)}
	}
	if r.Timestamp.IsZero() {
		return &Error{Code: CodeInvalid, Op: "hook_audit_record.validate", Err: errors.New("timestamp is required")}
	}
	if r.Spillover != nil {
		if err := r.Spillover.Validate(); err != nil {
			return err
		}
	}
	return nil
}
