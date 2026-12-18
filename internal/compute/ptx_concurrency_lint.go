package compute

import (
	"fmt"
	"strconv"
	"strings"
)

func LintPTXConcurrencyHazards(ptx []byte) error {
	if len(ptx) == 0 {
		return nil
	}
	cleaned := stripPTXBlockComments(string(ptx))
	labelStmtIdx := make(map[string]int)
	oneshotWaitPred := make(map[string]int)
	pendingBulkWaitRead := false
	braceDepth := 0
	stmtIdx := 0

	resetKernelState := func() {
		clear(labelStmtIdx)
		clear(oneshotWaitPred)
		pendingBulkWaitRead = false
		stmtIdx = 0
	}

	for _, rawLine := range strings.Split(cleaned, "\n") {
		line := rawLine
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = line[:idx]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		openCount := strings.Count(line, "{")
		closeCount := strings.Count(line, "}")
		if strings.HasPrefix(line, ".entry") || strings.HasPrefix(line, ".func") ||
			strings.HasPrefix(line, ".visible .entry") || strings.HasPrefix(line, ".visible .func") {
			resetKernelState()
			braceDepth += openCount - closeCount
			if braceDepth < 0 {
				braceDepth = 0
			}
			continue
		}

		trimmed := strings.TrimSpace(strings.Trim(line, "{}"))
		if trimmed == "" || strings.HasPrefix(trimmed, ".") {
			braceDepth += openCount - closeCount
			if braceDepth <= 0 {
				braceDepth = 0
				resetKernelState()
			}
			continue
		}

		for {
			lbl, rest, ok := peelPTXLabel(trimmed)
			if !ok {
				break
			}
			labelStmtIdx[lbl] = stmtIdx
			trimmed = rest
		}

		for _, rawStmt := range strings.Split(trimmed, ";") {
			stmt := strings.TrimSpace(rawStmt)
			if stmt == "" || strings.HasPrefix(stmt, ".") {
				continue
			}
			for {
				lbl, rest, ok := peelPTXLabel(stmt)
				if !ok {
					break
				}
				labelStmtIdx[lbl] = stmtIdx
				stmt = rest
			}
			if stmt == "" {
				continue
			}

			hasPred, predNegated, predReg, body := parsePTXPredicate(stmt)
			opcode, operands := splitPTXInstruction(body)
			if opcode == "" {
				continue
			}

			if opcode == "bra.uni" && hasPred && !isPTXTruePredicate(predNegated, predReg) {
				return fmt.Errorf("%w: guarded bra.uni with predicate %s risks warp non-reconvergence", ErrFallbackEscapePTXRejected, formatPTXPredicate(predNegated, predReg))
			}

			if strings.HasPrefix(opcode, "mbarrier.test_wait") || strings.HasPrefix(opcode, "mbarrier.try_wait") {
				if len(operands) >= 1 && operands[0] != "" {
					oneshotWaitPred[operands[0]] = stmtIdx
				}
			} else if opcode == "bra" && hasPred && predNegated && len(operands) >= 1 {
				if waitIdx, tracked := oneshotWaitPred[predReg]; tracked {
					if lblIdx, seen := labelStmtIdx[operands[0]]; seen && lblIdx <= waitIdx {
						delete(oneshotWaitPred, predReg)
					}
				}
			} else if strings.HasPrefix(opcode, "mbarrier.inval") {
				if hasPred && !predNegated {
					if _, tracked := oneshotWaitPred[predReg]; tracked {
						return fmt.Errorf("%w: one-shot mbarrier wait predicate %s gates %s without retry loop", ErrFallbackEscapePTXRejected, predReg, opcode)
					}
				}
			} else if isPTXPredicateWriter(opcode) && len(operands) >= 1 {
				for _, dst := range strings.Split(operands[0], "|") {
					delete(oneshotWaitPred, strings.TrimSpace(dst))
				}
			}

			if strings.HasPrefix(opcode, "clusterlaunchcontrol.query_cancel.get_first_ctaid") {
				if !hasPred || isPTXTruePredicate(predNegated, predReg) {
					return fmt.Errorf("%w: unpredicated %s may read uninitialized CTA ID bits", ErrFallbackEscapePTXRejected, opcode)
				}
			}

			if opcode == "cp.async.bulk.wait_group.read" || strings.HasPrefix(opcode, "cp.async.bulk.wait_group.read.") {
				pendingBulkWaitRead = true
			} else if strings.HasPrefix(opcode, "fence.proxy.async") || opcode == "bar.sync" || strings.HasPrefix(opcode, "bar.sync.") {
				pendingBulkWaitRead = false
			} else if pendingBulkWaitRead && isPTXSharedWriteOrTMARefill(opcode) {
				return fmt.Errorf("%w: unfenced cp.async.bulk.wait_group.read followed by %s without fence.proxy.async or bar.sync", ErrFallbackEscapePTXRejected, opcode)
			}

			if err := lintPTXBitfieldBounds(opcode, operands); err != nil {
				return err
			}

			stmtIdx++
		}

		braceDepth += openCount - closeCount
		if braceDepth <= 0 {
			braceDepth = 0
			resetKernelState()
		}
	}

	return nil
}

func stripPTXBlockComments(src string) string {
	if !strings.Contains(src, "/*") {
		return src
	}
	var b strings.Builder
	b.Grow(len(src))
	inComment := false
	for i := 0; i < len(src); i++ {
		if !inComment && i+1 < len(src) && src[i] == '/' && src[i+1] == '*' {
			inComment = true
			i++
			continue
		}
		if inComment {
			if src[i] == '\n' {
				b.WriteByte('\n')
			} else if i+1 < len(src) && src[i] == '*' && src[i+1] == '/' {
				inComment = false
				i++
			}
			continue
		}
		b.WriteByte(src[i])
	}
	return b.String()
}

func peelPTXLabel(s string) (string, string, bool) {
	colon := strings.IndexByte(s, ':')
	if colon <= 0 {
		return "", s, false
	}
	if colon+1 < len(s) && s[colon+1] == ':' {
		return "", s, false
	}
	candidate := s[:colon]
	if strings.ContainsAny(candidate, " \t\r,@;[]{}()") {
		return "", s, false
	}
	return candidate, strings.TrimSpace(s[colon+1:]), true
}

func parsePTXPredicate(stmt string) (bool, bool, string, string) {
	if !strings.HasPrefix(stmt, "@") {
		return false, false, "", stmt
	}
	rest := strings.TrimSpace(stmt[1:])
	negated := false
	if strings.HasPrefix(rest, "!") {
		negated = true
		rest = strings.TrimSpace(rest[1:])
	}
	spaceIdx := strings.IndexAny(rest, " \t")
	if spaceIdx < 0 {
		return true, negated, rest, ""
	}
	return true, negated, rest[:spaceIdx], strings.TrimSpace(rest[spaceIdx+1:])
}

func isPTXTruePredicate(negated bool, pred string) bool {
	return !negated && (pred == "%pt" || pred == "pt")
}

func formatPTXPredicate(negated bool, pred string) string {
	if negated {
		return "@!" + pred
	}
	return "@" + pred
}

func splitPTXInstruction(body string) (string, []string) {
	body = strings.TrimSpace(body)
	if body == "" {
		return "", nil
	}
	spaceIdx := strings.IndexAny(body, " \t")
	if spaceIdx < 0 {
		return body, nil
	}
	opcode := body[:spaceIdx]
	rawOps := strings.Split(body[spaceIdx+1:], ",")
	operands := make([]string, 0, len(rawOps))
	for _, op := range rawOps {
		operands = append(operands, strings.TrimSpace(op))
	}
	return opcode, operands
}

func isPTXPredicateWriter(opcode string) bool {
	return strings.HasPrefix(opcode, "setp.") ||
		opcode == "mov.pred" ||
		opcode == "and.pred" ||
		opcode == "or.pred" ||
		opcode == "xor.pred" ||
		opcode == "not.pred" ||
		strings.HasPrefix(opcode, "selp.")
}

func isPTXSharedWriteOrTMARefill(opcode string) bool {
	if strings.HasPrefix(opcode, "st.") && strings.Contains(opcode, ".shared") {
		return true
	}
	if strings.HasPrefix(opcode, "cp.async.bulk") && strings.Contains(opcode, "shared") {
		return true
	}
	return false
}

func lintPTXBitfieldBounds(opcode string, operands []string) error {
	var posIdx, lenIdx int
	var maxPos, maxLen int64
	switch opcode {
	case "bfe.u64", "bfe.s64":
		posIdx, lenIdx = 2, 3
		maxPos, maxLen = 255, 255
	case "bfi.b64":
		posIdx, lenIdx = 3, 4
		maxPos, maxLen = 255, 255
	case "bfe.u32", "bfe.s32":
		posIdx, lenIdx = 2, 3
		maxPos, maxLen = 31, 32
	case "bfi.b32":
		posIdx, lenIdx = 3, 4
		maxPos, maxLen = 31, 32
	default:
		return nil
	}
	if len(operands) <= lenIdx {
		return nil
	}
	if pos, ok := parsePTXImmediateInt(operands[posIdx]); ok {
		if pos < 0 || pos > maxPos {
			return fmt.Errorf("%w: %s bit position immediate %s out of range [0,%d]", ErrFallbackEscapePTXRejected, opcode, operands[posIdx], maxPos)
		}
	}
	if length, ok := parsePTXImmediateInt(operands[lenIdx]); ok {
		if length < 0 || length > maxLen {
			return fmt.Errorf("%w: %s bit length immediate %s out of range [0,%d]", ErrFallbackEscapePTXRejected, opcode, operands[lenIdx], maxLen)
		}
	}
	return nil
}

func parsePTXImmediateInt(tok string) (int64, bool) {
	tok = strings.TrimSpace(tok)
	if tok == "" {
		return 0, false
	}
	tok = strings.TrimRight(tok, "uU")
	if tok == "" {
		return 0, false
	}
	if v, err := strconv.ParseInt(tok, 0, 64); err == nil {
		return v, true
	}
	if u, err := strconv.ParseUint(tok, 0, 64); err == nil {
		if u > 1<<62 {
			return 1 << 62, true
		}
		return int64(u), true
	}
	return 0, false
}
