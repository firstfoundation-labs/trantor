package compute

import (
	"fmt"
	"strings"
)

// ArchDefaultEquivalence is what the cited run proved about the output when
// the default is on versus off. Bitwise needs no further owner decision; the
// other classes change bits, so they stay recorded rather than implied.
type ArchDefaultEquivalence string

const (
	// ArchDefaultBitwise means the run showed identical logits with the default on and off.
	ArchDefaultBitwise ArchDefaultEquivalence = "bitwise"
	// ArchDefaultKLChecked means the run bounded the logit change with a KL gate.
	ArchDefaultKLChecked ArchDefaultEquivalence = "kl_checked"
	// ArchDefaultGreedyIdentical means only greedy token identity against an
	// oracle was shown; a KL receipt is still owed.
	ArchDefaultGreedyIdentical ArchDefaultEquivalence = "greedy_identical"
)

// ArchDefault is one measured default: the variable a user would set, the
// value applied when they have not, and the run that earned it.
type ArchDefault struct {
	Env         string                 `json:"env"`
	Value       string                 `json:"value"`
	Evidence    string                 `json:"evidence"`
	Equivalence ArchDefaultEquivalence `json:"equivalence"`
}

// ArchDefaultCandidate is a staged architecture setting awaiting an ABBA receipt.
type ArchDefaultCandidate struct {
	Env         string                 `json:"env"`
	Value       string                 `json:"value"`
	GateReason  string                 `json:"gate_reason"`
	Evidence    string                 `json:"evidence,omitempty"`
	Equivalence ArchDefaultEquivalence `json:"equivalence"`
	Promoted    bool                   `json:"promoted"`
}

// ArchDefaultTable holds the defaults for one compute capability (120 for
// sm_120). Setting KillSwitch to "0" drops the whole table for that arch, so a
// regression on one card family is reverted without touching any other.
type ArchDefaultTable struct {
	SM         int                    `json:"sm"`
	KillSwitch string                 `json:"kill_switch"`
	Defaults   []ArchDefault          `json:"defaults"`
	Candidates []ArchDefaultCandidate `json:"candidates,omitempty"`
}

const sm120InklingKLReceipt = "docs/benchmarks/aegis2-inkling2-row-measurement-debt-20261124/perf-receipt-v2.json"

// archDefaultTables is the evidence-gated per-arch table. An arch with no row
// gets no defaults: a measurement on one card says nothing about another.
var archDefaultTables = []ArchDefaultTable{
	{
		SM:         120,
		KillSwitch: "TRANTOR_SM120_DEFAULTS",
		Defaults: []ArchDefault{
			// RTX 5080, Inkling-2-Mini UD-Q3_K_XL: 17.88 -> 120.14 decode tok/s ABBA against
			// the host-driven path; teacher-forced mean KL 1.09e-3 nats sits within the
			// 1.47e-3 floor of two host-path implementations.
			{Env: "TRANTOR_INKLING2_RESIDENT", Value: "1", Evidence: sm120InklingKLReceipt, Equivalence: ArchDefaultKLChecked},
			// Same receipt: graph replay is +2.5% over eager with bitwise logits.
			{Env: "TRANTOR_INKLING2_GRAPH", Value: "1", Evidence: sm120InklingKLReceipt, Equivalence: ArchDefaultKLChecked},
		},
		Candidates: []ArchDefaultCandidate{
			{
				Env:         "TRANTOR_INKLING2_AUX_STREAM",
				Value:       "1",
				GateReason:  "pending Step 5 G4 ABBA receipt: non-blocking g_aux_stream overlap at T>64",
				Equivalence: ArchDefaultBitwise,
			},
			{
				Env:         "TRANTOR_INKLING2_PREFILL_MMQ_IQ",
				Value:       "1",
				GateReason:  "pending Step 5 G4 ABBA receipt: IQ4_XS/IQ2_XXS/Q2_K grouped MMQ v2 prefill",
				Equivalence: ArchDefaultKLChecked,
			},
			{
				Env:         "TRANTOR_INKLING2_PREFILL_LRU_STAGE",
				Value:       "1",
				GateReason:  "pending Step 5 G4 ABBA receipt: bulk-DMA LRU expert wave staging",
				Equivalence: ArchDefaultKLChecked,
			},
		},
	},
}

// ArchDefaultSource says where a resolved value came from.
type ArchDefaultSource string

const (
	ArchDefaultFromUser   ArchDefaultSource = "user"
	ArchDefaultFromTable  ArchDefaultSource = "arch_default"
	ArchDefaultFromKilled ArchDefaultSource = "kill_switch"
	ArchDefaultFromNone   ArchDefaultSource = "none"
)

// ArchDefaultResolution is one variable's resolved value and its provenance.
// Value is empty when the source is kill_switch or none; the caller then keeps
// its own built-in behavior.
type ArchDefaultResolution struct {
	Env         string                 `json:"env"`
	Value       string                 `json:"value"`
	Source      ArchDefaultSource      `json:"source"`
	Evidence    string                 `json:"evidence,omitempty"`
	Equivalence ArchDefaultEquivalence `json:"equivalence,omitempty"`
}

// ArchDefaultTableFor returns the table for compute capability sm.
func ArchDefaultTableFor(sm int) (ArchDefaultTable, bool) {
	for _, t := range archDefaultTables {
		if t.SM == sm {
			return t, true
		}
	}
	return ArchDefaultTable{}, false
}

func ArchDefaultCandidatesFor(sm int) ([]ArchDefaultCandidate, bool) {
	t, ok := ArchDefaultTableFor(sm)
	if !ok {
		return nil, false
	}
	out := make([]ArchDefaultCandidate, len(t.Candidates))
	copy(out, t.Candidates)
	return out, true
}

// ResolveArchDefault resolves env on a device of compute capability sm. A
// variable the user set always wins, even to an empty-looking value such as
// "0"; then the arch kill switch; then the table.
func ResolveArchDefault(sm int, env string, lookup func(string) (string, bool)) ArchDefaultResolution {
	if v, ok := lookup(env); ok {
		return ArchDefaultResolution{Env: env, Value: v, Source: ArchDefaultFromUser}
	}
	t, ok := ArchDefaultTableFor(sm)
	if !ok {
		return ArchDefaultResolution{Env: env, Source: ArchDefaultFromNone}
	}
	for _, d := range t.Defaults {
		if d.Env != env {
			continue
		}
		if v, set := lookup(t.KillSwitch); set && strings.TrimSpace(v) == "0" {
			return ArchDefaultResolution{Env: env, Source: ArchDefaultFromKilled, Evidence: d.Evidence, Equivalence: d.Equivalence}
		}
		return ArchDefaultResolution{Env: env, Value: d.Value, Source: ArchDefaultFromTable, Evidence: d.Evidence, Equivalence: d.Equivalence}
	}
	return ArchDefaultResolution{Env: env, Source: ArchDefaultFromNone}
}

// validateArchDefaultTables refuses a row with no evidence, an unknown
// equivalence class, a duplicate arch or variable, or a missing kill switch.
func validateArchDefaultTables(tables []ArchDefaultTable) error {
	seenSM := map[int]bool{}
	for _, t := range tables {
		if t.SM <= 0 || seenSM[t.SM] {
			return fmt.Errorf("arch default table sm_%d: missing or duplicate arch", t.SM)
		}
		seenSM[t.SM] = true
		if t.KillSwitch == "" {
			return fmt.Errorf("arch default table sm_%d: no kill switch", t.SM)
		}
		seenEnv := map[string]bool{}
		for _, d := range t.Defaults {
			switch {
			case d.Env == "" || d.Env == t.KillSwitch || seenEnv[d.Env]:
				return fmt.Errorf("arch default sm_%d %q: missing, duplicate or kill-switch variable", t.SM, d.Env)
			case !strings.HasPrefix(d.Evidence, "docs/benchmarks/"):
				return fmt.Errorf("arch default sm_%d %s: evidence %q does not cite a benchmark run", t.SM, d.Env, d.Evidence)
			}
			switch d.Equivalence {
			case ArchDefaultBitwise, ArchDefaultKLChecked, ArchDefaultGreedyIdentical:
			default:
				return fmt.Errorf("arch default sm_%d %s: unknown equivalence %q", t.SM, d.Env, d.Equivalence)
			}
			seenEnv[d.Env] = true
		}
		seenCand := map[string]bool{}
		for _, c := range t.Candidates {
			switch {
			case c.Env == "" || c.Env == t.KillSwitch || c.Value == "" || seenCand[c.Env]:
				return fmt.Errorf("arch default sm_%d candidate %q: missing fields, duplicate or kill-switch variable", t.SM, c.Env)
			case strings.TrimSpace(c.GateReason) == "":
				return fmt.Errorf("arch default sm_%d candidate %s: missing gate reason", t.SM, c.Env)
			}
			switch c.Equivalence {
			case ArchDefaultBitwise, ArchDefaultKLChecked, ArchDefaultGreedyIdentical:
			default:
				return fmt.Errorf("arch default sm_%d candidate %s: unknown equivalence %q", t.SM, c.Env, c.Equivalence)
			}
			if c.Promoted {
				if !strings.HasPrefix(c.Evidence, "docs/benchmarks/") {
					return fmt.Errorf("arch default sm_%d candidate %s: promoted without benchmark evidence %q", t.SM, c.Env, c.Evidence)
				}
				if !seenEnv[c.Env] {
					return fmt.Errorf("arch default sm_%d candidate %s: marked promoted without Defaults entry", t.SM, c.Env)
				}
			} else if seenEnv[c.Env] {
				return fmt.Errorf("arch default sm_%d candidate %s: unpromoted candidate auto-enabled in Defaults", t.SM, c.Env)
			}
			seenCand[c.Env] = true
		}
	}
	return nil
}
