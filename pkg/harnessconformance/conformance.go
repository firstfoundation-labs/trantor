// Package harnessconformance provides an external black-box compatibility suite
// for harness adapters without importing trantor internals.
package harnessconformance

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
)

const ContractVersion = "harness-conformance/v1"

const ExtendedContractVersion = "harness-conformance/v1+extended"

type Capability string

const (
	Lifecycle       Capability = "lifecycle"
	Streaming       Capability = "streaming"
	Cancellation    Capability = "cancellation"
	Backpressure    Capability = "backpressure"
	Tools           Capability = "tools"
	Approvals       Capability = "approvals"
	StateResume     Capability = "state-resume"
	Policy          Capability = "policy"
	Telemetry       Capability = "telemetry"
	RemovedNegative Capability = "removed-negative"

	Hooks             Capability = "hooks"
	ReceiptIntegrity  Capability = "receipt-integrity"
	AsyncBackpressure Capability = "async-backpressure"

	FaultSpilloverTamper  Capability = "fault-spillover-tamper"
	FaultHookVetoBypass   Capability = "fault-hook-veto-bypass"
	FaultAsyncStarvation  Capability = "fault-async-starvation"
	FaultReceiptSoftening Capability = "fault-receipt-softening"
)

var Required = []Capability{Lifecycle, Streaming, Cancellation, Backpressure, Tools, Approvals, StateResume, Policy, Telemetry, RemovedNegative}

var FaultInjectionCapabilities = []Capability{FaultSpilloverTamper, FaultHookVetoBypass, FaultAsyncStarvation, FaultReceiptSoftening}

var ExtendedCapabilities = []Capability{
	Hooks,
	ReceiptIntegrity,
	AsyncBackpressure,
	FaultSpilloverTamper,
	FaultHookVetoBypass,
	FaultAsyncStarvation,
	FaultReceiptSoftening,
}

type Outcome string

const (
	Pass Outcome = "pass"
	Fail Outcome = "fail"
	Skip Outcome = "skip"
)

type Probe interface {
	Capabilities() []Capability
	Check(Capability) (Outcome, string)
}
type Check struct {
	Capability Capability `json:"capability"`
	Outcome    Outcome    `json:"outcome"`
	Detail     string     `json:"detail,omitempty"`
}
type Certificate struct {
	Contract      string  `json:"contract"`
	FixtureDigest string  `json:"fixture_digest"`
	Full          bool    `json:"full"`
	Checks        []Check `json:"checks"`
}

func Run(probe Probe) Certificate {
	declared := map[Capability]bool{}
	for _, c := range probe.Capabilities() {
		declared[c] = true
	}
	checks := make([]Check, 0, len(Required))
	full := true
	for _, capability := range Required {
		if !declared[capability] {
			checks = append(checks, Check{capability, Skip, "not declared"})
			full = false
			continue
		}
		outcome, detail := probe.Check(capability)
		if outcome != Pass {
			full = false
		}
		checks = append(checks, Check{capability, outcome, detail})
	}
	return Certificate{Contract: ContractVersion, FixtureDigest: fixtureDigest(), Full: full, Checks: checks}
}
func (c Certificate) JSON() ([]byte, error) { return json.Marshal(c) }
func (c Certificate) Validate() error {
	if c.Contract != ContractVersion {
		return fmt.Errorf("contract %q", c.Contract)
	}
	if c.FixtureDigest != fixtureDigest() {
		return fmt.Errorf("fixture digest mismatch")
	}
	for _, check := range c.Checks {
		if check.Outcome == Fail {
			return fmt.Errorf("%s failed: %s", check.Capability, check.Detail)
		}
		if check.Outcome == Skip {
			return fmt.Errorf("%s skipped: certificate is partial", check.Capability)
		}
	}
	if !c.Full {
		return fmt.Errorf("certificate is partial")
	}
	return nil
}
func fixtureDigest() string {
	return digestFor(ContractVersion, Required)
}

func RunExtended(probe Probe) Certificate {
	allCaps := allExtendedCapabilities()
	declared := map[Capability]bool{}
	for _, c := range probe.Capabilities() {
		declared[c] = true
	}
	checks := make([]Check, 0, len(allCaps))
	full := true
	for _, capability := range allCaps {
		if !declared[capability] {
			checks = append(checks, Check{capability, Skip, "not declared"})
			full = false
			continue
		}
		outcome, detail := probe.Check(capability)
		if outcome != Pass {
			full = false
		}
		checks = append(checks, Check{capability, outcome, detail})
	}
	return Certificate{Contract: ExtendedContractVersion, FixtureDigest: extendedFixtureDigest(), Full: full, Checks: checks}
}

func (c Certificate) ValidateExtended() error {
	if c.Contract != ExtendedContractVersion {
		return fmt.Errorf("contract %q", c.Contract)
	}
	if c.FixtureDigest != extendedFixtureDigest() {
		return fmt.Errorf("fixture digest mismatch")
	}
	seen := make(map[Capability]Outcome, len(c.Checks))
	for _, check := range c.Checks {
		if check.Outcome == Fail {
			return fmt.Errorf("%s failed: %s", check.Capability, check.Detail)
		}
		if check.Outcome == Skip {
			return fmt.Errorf("%s skipped: certificate is partial", check.Capability)
		}
		seen[check.Capability] = check.Outcome
	}
	for _, cap := range allExtendedCapabilities() {
		if seen[cap] != Pass {
			return fmt.Errorf("%s missing or not passed", cap)
		}
	}
	if !c.Full {
		return fmt.Errorf("certificate is partial")
	}
	return nil
}

func allExtendedCapabilities() []Capability {
	out := make([]Capability, 0, len(Required)+len(ExtendedCapabilities))
	out = append(out, Required...)
	out = append(out, ExtendedCapabilities...)
	return out
}

func extendedFixtureDigest() string {
	return digestFor(ExtendedContractVersion, allExtendedCapabilities())
}

func digestFor(contract string, caps []Capability) string {
	names := make([]string, len(caps))
	for i, c := range caps {
		names[i] = string(c)
	}
	sort.Strings(names)
	sum := sha256.Sum256([]byte(contract + ":" + fmt.Sprint(names)))
	return hex.EncodeToString(sum[:])
}
