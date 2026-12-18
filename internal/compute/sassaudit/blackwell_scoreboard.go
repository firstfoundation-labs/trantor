package sassaudit

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

const (
	RulePredicatedCCTLIVALLNoWait          RuleID = "BLACKWELL_PREDICATED_CCTL_IVALL_NO_WAIT"
	RuleUnwaitedMbarrierInvalToInit        RuleID = "BLACKWELL_UNWAITED_MBARRIER_INVAL_TO_INIT"
	RuleUnwaitedAsyncOpBeforeBarrierArrive RuleID = "BLACKWELL_UNWAITED_ASYNC_OP_BEFORE_BARRIER_ARRIVE"
	RuleSplitTryWaitPostLoopPredicateRead  RuleID = "BLACKWELL_SPLIT_TRYWAIT_POST_LOOP_PRED_READ"
	RuleEpilogueCCTLIVALLFullDrain         RuleID = "BLACKWELL_EPILOGUE_CCTL_IVALL_FULL_DRAIN"

	fullScoreboardWaitMask uint8 = 0x3f
	epilogueExitWindow           = 8
	fastPathLookback             = 8
)

type pendingScoreboardOp struct {
	pc     uint64
	opcode string
	sbMask uint8
}

func auditBlackwellScoreboardHazards(k KernelDisasm, loops []loopRange, addFinding func(Finding)) {
	var pendingInvals []pendingScoreboardOp
	var pendingAsyncOps []pendingScoreboardOp

	for idx, ins := range k.Instructions {
		if ins.Label != "" {
			pendingInvals = nil
			pendingAsyncOps = nil
		}

		if isCCTLIVALL(ins) && isLanePredicated(ins.Predicate) && ins.HasCtrl && ins.Ctrl.WaitMask == 0 {
			addFinding(Finding{
				RuleID:     RulePredicatedCCTLIVALLNoWait,
				Severity:   SeverityError,
				Kernel:     k.Name,
				PC:         ins.PC,
				LineNum:    ins.LineNum,
				Opcode:     ins.RawOpcode,
				SourceFile: ins.SourceFile,
				SourceLine: ins.SourceLine,
				Message:    fmt.Sprintf("lane-predicated %s %s has wait_mask=0x00; ptxas 13.3-13.4 predicated acquire.cluster lowering hazard (bug 7062445)", ins.Predicate, ins.RawOpcode),
			})
		}

		if ins.HasCtrl && ins.Ctrl.WaitMask != 0 {
			pendingInvals = clearWaitedScoreboards(pendingInvals, ins.Ctrl.WaitMask)
			pendingAsyncOps = clearWaitedScoreboards(pendingAsyncOps, ins.Ctrl.WaitMask)
		}

		if isMbarrierSyncBarrier(ins) {
			pendingInvals = nil
		}

		if isSTS64(ins) && len(pendingInvals) > 0 {
			first := pendingInvals[0]
			addFinding(Finding{
				RuleID:     RuleUnwaitedMbarrierInvalToInit,
				Severity:   SeverityError,
				Kernel:     k.Name,
				PC:         ins.PC,
				LineNum:    ins.LineNum,
				Opcode:     ins.RawOpcode,
				SourceFile: ins.SourceFile,
				SourceLine: ins.SourceLine,
				Message:    fmt.Sprintf("mbarrier re-init %s follows %s at pc=0x%04x without waiting on scoreboard mask 0x%02x (bug 7065084)", ins.RawOpcode, first.opcode, first.pc, first.sbMask),
			})
			pendingInvals = nil
		}

		if isBarrierArriveOp(ins) && len(pendingAsyncOps) > 0 {
			first := pendingAsyncOps[0]
			addFinding(Finding{
				RuleID:     RuleUnwaitedAsyncOpBeforeBarrierArrive,
				Severity:   SeverityError,
				Kernel:     k.Name,
				PC:         ins.PC,
				LineNum:    ins.LineNum,
				Opcode:     ins.RawOpcode,
				SourceFile: ins.SourceFile,
				SourceLine: ins.SourceLine,
				Message:    fmt.Sprintf("barrier arrive %s precedes scoreboard wait for async op %s at pc=0x%04x (pending mask 0x%02x)", ins.RawOpcode, first.opcode, first.pc, first.sbMask),
			})
			pendingAsyncOps = nil
		}

		if ins.HasCtrl && ins.Ctrl.WaitMask == fullScoreboardWaitMask {
			if (isCCTLIVALL(ins) && isNearKernelExit(k.Instructions, idx, epilogueExitWindow)) ||
				(ins.BaseOp == "MEMBAR" && isImmediatelyBeforeExit(k.Instructions, idx)) {
				addFinding(Finding{
					RuleID:     RuleEpilogueCCTLIVALLFullDrain,
					Severity:   SeverityWarning,
					Kernel:     k.Name,
					PC:         ins.PC,
					LineNum:    ins.LineNum,
					Opcode:     ins.RawOpcode,
					SourceFile: ins.SourceFile,
					SourceLine: ins.SourceLine,
					Message:    fmt.Sprintf("epilogue %s drains all 6 scoreboards (wait_mask=0x3f) near kernel exit (+2.5-12.2%% latency advisory)", ins.RawOpcode),
				})
			}
		}

		if ins.HasCtrl {
			if mask := allocatedScoreboardMask(ins.Ctrl); mask != 0 {
				if isMbarrierInval(ins) {
					pendingInvals = append(pendingInvals, pendingScoreboardOp{
						pc:     ins.PC,
						opcode: ins.RawOpcode,
						sbMask: mask,
					})
				}
				if isAsyncTMEMOrBulkOp(ins) {
					pendingAsyncOps = append(pendingAsyncOps, pendingScoreboardOp{
						pc:     ins.PC,
						opcode: ins.RawOpcode,
						sbMask: mask,
					})
				}
			}
		}

		if isBasicBlockTerminator(ins) {
			pendingInvals = nil
			pendingAsyncOps = nil
		}
	}

	auditSplitTryWaitLoops(k, loops, addFinding)
}

func auditSplitTryWaitLoops(k KernelDisasm, loops []loopRange, addFinding func(Finding)) {
	if len(loops) == 0 || len(k.Instructions) == 0 {
		return
	}
	reportedPCs := make(map[uint64]struct{})

	for _, lr := range loops {
		writtenPreds := make(map[string]struct{})
		startIdx := -1
		for i, ins := range k.Instructions {
			if ins.PC < lr.startPC {
				continue
			}
			if startIdx < 0 {
				startIdx = i
			}
			if ins.PC > lr.endPC {
				break
			}
			if isTryWaitInsn(ins) {
				if p := tryWaitDestPredicate(ins); p != "" {
					writtenPreds[p] = struct{}{}
				}
			}
		}

		if len(writtenPreds) == 1 && startIdx > 0 {
			if pFast := findPrecedingFastPathTryWaitPred(k, startIdx, lr.endPC); pFast != "" {
				writtenPreds[pFast] = struct{}{}
			}
		}

		if len(writtenPreds) < 2 {
			continue
		}

		predNames := make([]string, 0, len(writtenPreds))
		stalePreds := make(map[string]struct{}, len(writtenPreds))
		for p := range writtenPreds {
			predNames = append(predNames, p)
			stalePreds[p] = struct{}{}
		}
		sort.Strings(predNames)
		predSummary := strings.Join(predNames, ",")

		for _, ins := range k.Instructions {
			if ins.PC <= lr.endPC {
				continue
			}
			reads, writes := classifyPredicateAccesses(ins)
			for _, p := range reads {
				if _, stale := stalePreds[p]; stale {
					if _, seen := reportedPCs[ins.PC]; !seen {
						reportedPCs[ins.PC] = struct{}{}
						addFinding(Finding{
							RuleID:     RuleSplitTryWaitPostLoopPredicateRead,
							Severity:   SeverityError,
							Kernel:     k.Name,
							PC:         ins.PC,
							LineNum:    ins.LineNum,
							Opcode:     ins.RawOpcode,
							SourceFile: ins.SourceFile,
							SourceLine: ins.SourceLine,
							Message:    fmt.Sprintf("post-loop read of split TRYWAIT predicate %s (loop predicates [%s] in 0x%04x..0x%04x; ptxas 12.9-13.4 bug 7088307)", p, predSummary, lr.startPC, lr.endPC),
						})
					}
					break
				}
			}
			for _, p := range writes {
				delete(stalePreds, p)
			}
			if len(stalePreds) == 0 || ins.BaseOp == "EXIT" {
				break
			}
		}
	}
}

func findPrecedingFastPathTryWaitPred(k KernelDisasm, loopStartIdx int, loopEndPC uint64) string {
	minIdx := loopStartIdx - fastPathLookback
	if minIdx < 0 {
		minIdx = 0
	}
	branchPreds := make(map[string]struct{})
	for i := loopStartIdx - 1; i >= minIdx; i-- {
		ins := k.Instructions[i]
		if (ins.BaseOp == "BRA" || ins.BaseOp == "BRX") && branchTargetsAfter(k, ins, loopEndPC) {
			if p := guardPredicate(ins.Predicate); p != "" {
				branchPreds[p] = struct{}{}
			}
		}
		if isTryWaitInsn(ins) {
			if p := tryWaitDestPredicate(ins); p != "" {
				if _, ok := branchPreds[p]; ok {
					return p
				}
			}
		}
		if ins.Label != "" {
			break
		}
	}
	return ""
}

func branchTargetsAfter(k KernelDisasm, ins Instruction, pc uint64) bool {
	for _, tok := range strings.Fields(ins.Operands) {
		tok = strings.Trim(tok, ",;`()")
		if tok == "" {
			continue
		}
		if targetPC, ok := k.Labels[tok]; ok && targetPC > pc {
			return true
		}
		if strings.HasPrefix(tok, "0x") || strings.HasPrefix(tok, "0X") {
			if targetPC, err := strconv.ParseUint(tok[2:], 16, 64); err == nil && targetPC > pc {
				return true
			}
		}
	}
	return false
}

func allocatedScoreboardMask(ctrl ControlWord) uint8 {
	var mask uint8
	if ctrl.HasWriteBarrier() {
		mask |= 1 << ctrl.WriteBarrier
	}
	if ctrl.HasReadBarrier() {
		mask |= 1 << ctrl.ReadBarrier
	}
	return mask
}

func clearWaitedScoreboards(ops []pendingScoreboardOp, waitMask uint8) []pendingScoreboardOp {
	if len(ops) == 0 || waitMask == 0 {
		return ops
	}
	n := 0
	for _, op := range ops {
		op.sbMask &^= waitMask
		if op.sbMask != 0 {
			ops[n] = op
			n++
		}
	}
	return ops[:n]
}

func isCCTLIVALL(ins Instruction) bool {
	if ins.BaseOp == "CCTL" && ins.HasModifier("IVALL") {
		return true
	}
	if ins.BaseOp == "SYNCS" && ins.HasModifier("CCTL") && ins.HasModifier("IVALL") {
		return true
	}
	return false
}

func isMbarrierInval(ins Instruction) bool {
	return ins.BaseOp == "SYNCS" && ins.HasModifier("CCTL") && ins.HasModifier("IV")
}

func isSTS64(ins Instruction) bool {
	return ins.BaseOp == "STS" && ins.HasModifier("64")
}

func isMbarrierSyncBarrier(ins Instruction) bool {
	switch ins.BaseOp {
	case "WARPSYNC", "MEMBAR", "FENCE", "EXIT":
		return true
	case "BAR":
		return ins.HasModifier("SYNC")
	default:
		return false
	}
}

func isAsyncTMEMOrBulkOp(ins Instruction) bool {
	return strings.HasPrefix(ins.BaseOp, "STTM") ||
		strings.HasPrefix(ins.BaseOp, "LDTM") ||
		strings.HasPrefix(ins.BaseOp, "UBLKCP")
}

func isBarrierArriveOp(ins Instruction) bool {
	if ins.BaseOp == "BAR" && (hasModifierPrefix(ins, "ARV") || hasModifierPrefix(ins, "RED")) {
		return true
	}
	if ins.BaseOp == "SYNCS" && hasModifierPrefix(ins, "ARRIVE") {
		return true
	}
	return false
}

func isTryWaitInsn(ins Instruction) bool {
	if strings.Contains(ins.RawOpcode, "TRYWAIT") {
		return true
	}
	return ins.BaseOp == "SYNCS" && hasModifierPrefix(ins, "PHASECHK")
}

func isBasicBlockTerminator(ins Instruction) bool {
	switch ins.BaseOp {
	case "BRA", "BRX", "JMP", "JMX", "RET", "EXIT", "CALL":
		return true
	default:
		return false
	}
}

func hasModifierPrefix(ins Instruction, prefix string) bool {
	want := strings.ToUpper(prefix)
	for _, m := range ins.Modifiers {
		if strings.HasPrefix(strings.ToUpper(m), want) {
			return true
		}
	}
	return false
}

func isLanePredicated(pred string) bool {
	return guardPredicate(pred) != ""
}

func guardPredicate(pred string) string {
	p := strings.ToUpper(strings.TrimSpace(pred))
	if !strings.HasPrefix(p, "@") {
		return ""
	}
	p = strings.TrimPrefix(p, "@")
	p = strings.TrimPrefix(p, "!")
	if isLanePredicateName(p) {
		return p
	}
	return ""
}

func isLanePredicateName(tok string) bool {
	return len(tok) == 2 && tok[0] == 'P' && tok[1] >= '0' && tok[1] <= '6'
}

func extractPredicateToken(raw string) string {
	s := strings.ToUpper(strings.TrimSpace(raw))
	s = strings.TrimPrefix(s, "!")
	if isLanePredicateName(s) {
		return s
	}
	return ""
}

func tryWaitDestPredicate(ins Instruction) string {
	parts := strings.Split(ins.Operands, ",")
	if len(parts) == 0 {
		return ""
	}
	return extractPredicateToken(parts[0])
}

func classifyPredicateAccesses(ins Instruction) (reads []string, writes []string) {
	if g := guardPredicate(ins.Predicate); g != "" {
		reads = append(reads, g)
	}
	if strings.TrimSpace(ins.Operands) == "" {
		return reads, writes
	}
	parts := strings.Split(ins.Operands, ",")
	writeLimit := 0
	switch {
	case strings.Contains(ins.BaseOp, "SETP") || ins.BaseOp == "PLOP3":
		writeLimit = 2
	case isTryWaitInsn(ins) || ins.BaseOp == "R2P":
		writeLimit = 1
	}
	for i, part := range parts {
		p := extractPredicateToken(part)
		if p == "" {
			continue
		}
		if i < writeLimit {
			writes = append(writes, p)
		} else {
			reads = append(reads, p)
		}
	}
	return reads, writes
}

func isNearKernelExit(insns []Instruction, idx int, window int) bool {
	limit := idx + 1 + window
	if limit > len(insns) {
		limit = len(insns)
	}
	for j := idx + 1; j < limit; j++ {
		next := insns[j]
		if next.Label != "" {
			return false
		}
		if next.BaseOp == "EXIT" {
			return true
		}
		if isBasicBlockTerminator(next) {
			return false
		}
	}
	return false
}

func isImmediatelyBeforeExit(insns []Instruction, idx int) bool {
	for j := idx + 1; j < len(insns); j++ {
		next := insns[j]
		if next.Label != "" {
			return false
		}
		if next.BaseOp == "NOP" {
			continue
		}
		return next.BaseOp == "EXIT"
	}
	return false
}
