package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"strings"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/toolbound"
	"firstfoundation.si/trantor/pkg/harnesskit"
)

type HookAuditObserver func(harnesskit.HookAuditRecord)

var armedHookAuditObserver atomic.Pointer[HookAuditObserver]

func ArmHookAuditObserver(fn HookAuditObserver) {
	if fn == nil {
		armedHookAuditObserver.Store(nil)
		return
	}
	armedHookAuditObserver.Store(&fn)
}

func DisarmHookAuditObserver() {
	armedHookAuditObserver.Store(nil)
}

func ActiveHookAuditObserver() HookAuditObserver {
	p := armedHookAuditObserver.Load()
	if p == nil {
		return nil
	}
	return *p
}

func emitHookAuditRecord(rec harnesskit.HookAuditRecord) {
	fn := ActiveHookAuditObserver()
	if fn == nil {
		return
	}
	if rec.Validate() != nil {
		return
	}
	fn(rec)
}

func SpilloverHandleFromBound(bo *toolbound.BoundedOutput) (*harnesskit.SpilloverHandle, error) {
	if bo == nil {
		return nil, errors.New("bounded output is nil")
	}
	headLines, tailLines, elidedLines := previewLineSplit(bo.Preview, bo.OriginalLines)
	h := harnesskit.SpilloverHandle{
		Path:        bo.CompletePath,
		Encoding:    "utf-8",
		TotalBytes:  int64(bo.OriginalBytes),
		TotalLines:  bo.OriginalLines,
		ElidedLines: elidedLines,
		HeadLines:   headLines,
		TailLines:   tailLines,
		SHA256:      fileSHA256Hex(bo.CompletePath),
	}
	if err := h.Validate(); err != nil {
		return nil, err
	}
	return &h, nil
}

func HookAuditRecordFromToolReceipt(
	hookID string,
	phase harnesskit.HookPhase,
	toolName string,
	rc ToolReceipt,
	durationMs int64,
	spillover *harnesskit.SpilloverHandle,
	ts time.Time,
) (harnesskit.HookAuditRecord, error) {
	if ts.IsZero() {
		ts = time.Now().UTC()
	}
	verdict := verdictFromToolReceipt(rc, spillover)
	reason := rc.Reason
	if reason == "" {
		reason = rc.Detail
	}
	rec := harnesskit.HookAuditRecord{
		HookID:     hookID,
		Phase:      phase,
		Verdict:    verdict,
		ToolName:   toolName,
		Reason:     reason,
		DurationMs: durationMs,
		Spillover:  spillover,
		Timestamp:  ts,
	}
	if err := rec.Validate(); err != nil {
		return harnesskit.HookAuditRecord{}, err
	}
	return rec, nil
}

func verdictFromToolReceipt(rc ToolReceipt, spillover *harnesskit.SpilloverHandle) harnesskit.HookVerdict {
	switch rc.Status {
	case ToolResultError:
		return harnesskit.HookVerdictDeny
	case ToolResultSkipped:
		return harnesskit.HookVerdictAbstain
	case ToolResultStatus(harnesskit.HookVerdictRewrite):
		return harnesskit.HookVerdictRewrite
	default:
		if spillover != nil {
			return harnesskit.HookVerdictRewrite
		}
		return harnesskit.HookVerdictAllow
	}
}

func previewLineSplit(preview string, totalLines int) (headLines, tailLines, elidedLines int) {
	const noticePrefix = "[... output truncated: spilled "
	idx := strings.Index(preview, noticePrefix)
	if idx < 0 || totalLines <= 0 {
		return 0, 0, 0
	}
	head := preview[:idx]
	rest := preview[idx:]
	tail := ""
	if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
		tail = rest[nl+1:]
	}
	headLines = countNonEmptyLines(head)
	tailLines = countNonEmptyLines(tail)
	if headLines+tailLines > totalLines {
		if headLines > totalLines {
			headLines = totalLines
			tailLines = 0
		} else {
			tailLines = totalLines - headLines
		}
	}
	elidedLines = totalLines - (headLines + tailLines)
	if elidedLines < 0 {
		elidedLines = 0
	}
	return headLines, tailLines, elidedLines
}

func countNonEmptyLines(s string) int {
	if s == "" {
		return 0
	}
	n := strings.Count(s, "\n")
	if !strings.HasSuffix(s, "\n") {
		n++
	}
	return n
}

func fileSHA256Hex(path string) string {
	if strings.TrimSpace(path) == "" {
		return ""
	}
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}
