package doomloop

type PatternKind string

const (
	PatternNone        PatternKind = "none"
	PatternRepeat      PatternKind = "repeat"
	PatternOscillation PatternKind = "oscillation"
	PatternFixOnFix    PatternKind = "fix_on_fix"
)

type InvariantClass string

const (
	InvariantUnknown InvariantClass = "unknown"
	InvariantFrozen  InvariantClass = "frozen"
	PolicySoft       InvariantClass = "policy_soft"
)

type CallStep struct {
	Tool   string
	ArgFP  string
	Reason string
	Denied bool
}

type CycleAssessment struct {
	Pattern   PatternKind
	Period    int
	Repeats   int
	Invariant InvariantClass
	PivotRung int
	PivotKind string
	Guidance  string
}

func stepEqual(a, b CallStep) bool {
	return a.Denied && b.Denied && a.Tool == b.Tool && a.ArgFP == b.ArgFP && a.Reason == b.Reason
}

func allStepsIdentical(steps []CallStep) bool {
	for i := 1; i < len(steps); i++ {
		if !stepEqual(steps[0], steps[i]) {
			return false
		}
	}
	return true
}

func trailingRepeatCount(steps []CallStep) int {
	n := len(steps)
	if n == 0 || !steps[n-1].Denied {
		return 0
	}
	last := steps[n-1]
	count := 1
	for i := n - 2; i >= 0; i-- {
		if !stepEqual(steps[i], last) {
			break
		}
		count++
	}
	return count
}

func trailingCycleRepeats(steps []CallStep, period int) int {
	n := len(steps)
	if period < 2 || n < period*2 {
		return 0
	}
	block := steps[n-period : n]
	for _, s := range block {
		if !s.Denied {
			return 0
		}
	}
	if allStepsIdentical(block) {
		return 0
	}
	repeats := 1
	for start := n - 2*period; start >= 0; start -= period {
		matched := true
		for j := 0; j < period; j++ {
			if !stepEqual(steps[start+j], block[j]) {
				matched = false
				break
			}
		}
		if !matched {
			break
		}
		repeats++
	}
	return repeats
}

func trailingFixOnFixCount(steps []CallStep) int {
	n := len(steps)
	if n < 4 || !steps[n-1].Denied {
		return 0
	}
	tool := steps[n-1].Tool
	seenArgs := map[string]struct{}{steps[n-1].ArgFP: {}}
	count := 1
	for i := n - 2; i >= 0; i-- {
		if !steps[i].Denied || steps[i].Tool != tool {
			break
		}
		seenArgs[steps[i].ArgFP] = struct{}{}
		count++
	}
	if count < 4 || len(seenArgs) < 3 {
		return 0
	}
	return count
}

func AssessPattern(pattern PatternKind, period, repeats int, inv InvariantClass) CycleAssessment {
	if inv == "" {
		inv = InvariantUnknown
	}
	out := CycleAssessment{
		Pattern:   pattern,
		Period:    period,
		Repeats:   repeats,
		Invariant: inv,
	}
	if pattern == PatternNone {
		return out
	}
	if inv == InvariantFrozen {
		out.PivotRung = 0
		out.PivotKind = "invariant_wall"
		out.Guidance = "frozen safety invariant: this boundary is immutable and retrying is futile; pivot away from this blocked action or escalate"
		return out
	}
	minRepeats := 3
	switch pattern {
	case PatternOscillation:
		minRepeats = 2
	case PatternFixOnFix:
		minRepeats = 4
	}
	depth := repeats - minRepeats + 1
	if depth <= 1 {
		out.PivotRung = 1
		out.PivotKind = "reframe"
		out.Guidance = "pivot to a different tool, adapt arguments, or reframe the approach before retrying"
	} else if depth == 2 {
		out.PivotRung = 2
		out.PivotKind = "decompose_or_delegate"
		out.Guidance = "pivot by decomposing the task into smaller steps or delegating to an alternate tool or worker"
	} else {
		out.PivotRung = 3
		out.PivotKind = "stop_loss_escalate"
		out.Guidance = "stop-loss reached: pivot out of this loop and emit a structured refusal or escalate"
	}
	return out
}

func ClassifyCycle(steps []CallStep, inv InvariantClass) CycleAssessment {
	if inv == "" {
		inv = InvariantUnknown
	}
	if len(steps) == 0 {
		return CycleAssessment{Pattern: PatternNone, Invariant: inv}
	}
	if repeats := trailingRepeatCount(steps); repeats >= 3 {
		return AssessPattern(PatternRepeat, 1, repeats, inv)
	}
	for _, period := range []int{2, 3} {
		if repeats := trailingCycleRepeats(steps, period); repeats >= 2 {
			return AssessPattern(PatternOscillation, period, repeats, inv)
		}
	}
	if count := trailingFixOnFixCount(steps); count >= 4 {
		return AssessPattern(PatternFixOnFix, 0, count, inv)
	}
	return CycleAssessment{Pattern: PatternNone, Invariant: inv}
}
