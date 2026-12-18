package enginekit

import (
	"fmt"
	"slices"
	"strings"
)

// OpKind classifies an operator node in an operator-level computation graph.
type OpKind string

const (
	OpPointwise           OpKind = "pointwise"
	OpMatMul              OpKind = "matmul"
	OpSoftmax             OpKind = "softmax"
	OpCausalMask          OpKind = "causal_mask"
	OpAttention           OpKind = "attention"
	OpSlidingWindowSlice  OpKind = "sliding_window_slice"
	OpRecurrentScan       OpKind = "recurrent_scan"
	OpConv1D              OpKind = "conv1d"
	OpCrossTokenReduction OpKind = "cross_token_reduction"
	OpDynamicBranch       OpKind = "dynamic_branch"
	OpOpaqueCustom        OpKind = "opaque_custom"
)

// MaskNeutral identifies the absorbing neutral applied to future (upper-triangular) positions.
type MaskNeutral string

const (
	MaskNeutralNone                MaskNeutral = "none"
	MaskNeutralNegInfBeforeSoftmax MaskNeutral = "neg_inf_before_softmax"
	MaskNeutralZeroBeforeMatMul    MaskNeutral = "zero_before_matmul"
)

// MaskSpec describes causal masking properties on a mask or attention operator.
type MaskSpec struct {
	Causal                 bool        `json:"causal"`
	UpperTriangularNeutral MaskNeutral `json:"upper_triangular_neutral,omitempty"`
	WindowSize             int         `json:"window_size,omitempty"`
	BlockSize              int         `json:"block_size,omitempty"`
	DynamicMask            bool        `json:"dynamic_mask,omitempty"`
}

// ReadDemandKind over-approximates the sequence positions read by an operator for output y_t.
type ReadDemandKind string

const (
	DemandTokenLocal   ReadDemandKind = "token_local"
	DemandWindow       ReadDemandKind = "window"
	DemandFullPrefix   ReadDemandKind = "full_prefix"
	DemandAllPositions ReadDemandKind = "all_positions"
)

// OpNode is a single operator in an operator-level IR graph.
type OpNode struct {
	ID            string    `json:"id"`
	Kind          OpKind    `json:"kind"`
	Inputs        []string  `json:"inputs,omitempty"`
	Mask          *MaskSpec `json:"mask,omitempty"`
	WindowSize    int       `json:"window_size,omitempty"`
	BlockSize     int       `json:"block_size,omitempty"`
	KernelSize    int       `json:"kernel_size,omitempty"`
	Causal        bool      `json:"causal,omitempty"`
	CrossSequence bool      `json:"cross_sequence,omitempty"`
}

// OpGraph represents a directed acyclic operator graph for prefix-stability analysis.
type OpGraph struct {
	GraphID  string   `json:"graph_id,omitempty"`
	InputIDs []string `json:"input_ids,omitempty"`
	OutputID string   `json:"output_id"`
	Nodes    []OpNode `json:"nodes"`
}

// PrefixStabilityReport summarizes the one-sided backward-demand and prefix-stability proof.
type PrefixStabilityReport struct {
	PrefixStable     bool                      `json:"prefix_stable"`
	Mode             ExecutionMode             `json:"mode"`
	FallbackReason   string                    `json:"fallback_reason,omitempty"`
	Reasons          []string                  `json:"reasons,omitempty"`
	NodeDemands      map[string]ReadDemandKind `json:"node_demands,omitempty"`
	NodeStable       map[string]bool           `json:"node_stable,omitempty"`
	UnprovenNodes    []string                  `json:"unproven_nodes,omitempty"`
	TopologicalOrder []string                  `json:"topological_order,omitempty"`
}

// CheckPrefixStability runs a strictly one-sided analysis over graph:
// it over-approximates backward read demand from OutputID and under-approximates
// forward prefix stability in topological order without inspecting layer names.
// Any unproven node, invalid mask neutral, dynamic control flow, opaque op, cycle,
// or missing input fails closed to ExecutionModeReplay.
func CheckPrefixStability(graph OpGraph) PrefixStabilityReport {
	failClosed := func(reasons ...string) PrefixStabilityReport {
		return PrefixStabilityReport{
			PrefixStable:   false,
			Mode:           ExecutionModeReplay,
			FallbackReason: strings.Join(reasons, "; "),
			Reasons:        reasons,
		}
	}

	if strings.TrimSpace(graph.OutputID) == "" {
		return failClosed("op graph missing output_id")
	}
	if len(graph.Nodes) == 0 {
		return failClosed("op graph has no nodes")
	}

	inputSet := make(map[string]bool, len(graph.InputIDs))
	for _, id := range graph.InputIDs {
		if strings.TrimSpace(id) == "" {
			return failClosed("op graph contains empty input_id")
		}
		inputSet[id] = true
	}

	nodesByID := make(map[string]OpNode, len(graph.Nodes))
	nodeOrder := make(map[string]int, len(graph.Nodes))
	for i, n := range graph.Nodes {
		if strings.TrimSpace(n.ID) == "" {
			return failClosed(fmt.Sprintf("op graph node at index %d has empty id", i))
		}
		if _, dup := nodesByID[n.ID]; dup {
			return failClosed(fmt.Sprintf("duplicate node id %q", n.ID))
		}
		nodesByID[n.ID] = n
		nodeOrder[n.ID] = i
	}

	if _, ok := nodesByID[graph.OutputID]; !ok {
		return failClosed(fmt.Sprintf("output_id %q not found in op graph", graph.OutputID))
	}

	inDegree := make(map[string]int, len(graph.Nodes))
	dependents := make(map[string][]string, len(graph.Nodes))
	for _, n := range graph.Nodes {
		for _, inID := range n.Inputs {
			if _, isNode := nodesByID[inID]; isNode {
				inDegree[n.ID]++
				dependents[inID] = append(dependents[inID], n.ID)
			} else if !inputSet[inID] {
				return failClosed(fmt.Sprintf("node %q references missing input %q", n.ID, inID))
			}
		}
	}

	var queue []string
	for _, n := range graph.Nodes {
		if inDegree[n.ID] == 0 {
			queue = append(queue, n.ID)
		}
	}
	topo := make([]string, 0, len(graph.Nodes))
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		topo = append(topo, curr)
		for _, dep := range dependents[curr] {
			inDegree[dep]--
			if inDegree[dep] == 0 {
				queue = append(queue, dep)
			}
		}
	}
	if len(topo) != len(graph.Nodes) {
		return failClosed("cycle detected in op graph")
	}

	// Backward read-demand propagation (over-approximation) from OutputID.
	demands := make(map[string]ReadDemandKind, len(graph.Nodes)+len(graph.InputIDs))
	reachable := make(map[string]bool, len(graph.Nodes))
	demands[graph.OutputID] = DemandTokenLocal
	reachable[graph.OutputID] = true

	for i := len(topo) - 1; i >= 0; i-- {
		id := topo[i]
		if !reachable[id] {
			continue
		}
		n := nodesByID[id]
		outDemand := demands[id]
		inDemand := backwardInputDemand(n, outDemand)
		for _, inID := range n.Inputs {
			demands[inID] = joinReadDemand(demands[inID], inDemand)
			if _, isNode := nodesByID[inID]; isNode {
				reachable[inID] = true
			}
		}
	}

	// Forward prefix-stability proof (under-approximation) in topological order.
	nodeStable := make(map[string]bool, len(graph.Nodes)+len(graph.InputIDs))
	for _, id := range graph.InputIDs {
		nodeStable[id] = true
	}
	neutralOut := make(map[string]MaskNeutral, len(graph.Nodes))
	var reasons []string
	var unproven []string

	for _, id := range topo {
		if !reachable[id] {
			continue
		}
		n := nodesByID[id]
		stable, outNeutral, reason := evaluateNodeStability(n, nodeStable, neutralOut)
		nodeStable[id] = stable
		if outNeutral != MaskNeutralNone {
			neutralOut[id] = outNeutral
		}
		if !stable {
			unproven = append(unproven, id)
			if reason != "" {
				reasons = append(reasons, reason)
			}
		}
	}

	if !nodeStable[graph.OutputID] || len(reasons) > 0 {
		if len(reasons) == 0 {
			reasons = append(reasons, fmt.Sprintf("output node %q is not proven prefix-stable", graph.OutputID))
		}
		return PrefixStabilityReport{
			PrefixStable:     false,
			Mode:             ExecutionModeReplay,
			FallbackReason:   strings.Join(reasons, "; "),
			Reasons:          reasons,
			NodeDemands:      demands,
			NodeStable:       nodeStable,
			UnprovenNodes:    unproven,
			TopologicalOrder: topo,
		}
	}

	return PrefixStabilityReport{
		PrefixStable:     true,
		Mode:             ExecutionModeIncremental,
		NodeDemands:      demands,
		NodeStable:       nodeStable,
		TopologicalOrder: topo,
	}
}

func backwardInputDemand(n OpNode, outDemand ReadDemandKind) ReadDemandKind {
	if n.CrossSequence {
		return DemandAllPositions
	}
	switch n.Kind {
	case OpPointwise:
		return outDemand
	case OpMatMul:
		return outDemand
	case OpCausalMask:
		if n.Mask == nil || !n.Mask.Causal || n.Mask.DynamicMask {
			return DemandAllPositions
		}
		if n.Mask.WindowSize > 0 {
			return joinReadDemand(outDemand, DemandWindow)
		}
		return joinReadDemand(outDemand, DemandFullPrefix)
	case OpSoftmax:
		return joinReadDemand(outDemand, DemandFullPrefix)
	case OpAttention:
		if n.Mask == nil || !n.Mask.Causal || n.Mask.DynamicMask {
			return DemandAllPositions
		}
		if n.Mask.WindowSize > 0 {
			return joinReadDemand(outDemand, DemandWindow)
		}
		return joinReadDemand(outDemand, DemandFullPrefix)
	case OpSlidingWindowSlice:
		if n.WindowSize <= 0 && (n.Mask == nil || n.Mask.WindowSize <= 0) {
			return DemandAllPositions
		}
		if n.Mask != nil && n.Mask.DynamicMask {
			return DemandAllPositions
		}
		return joinReadDemand(outDemand, DemandWindow)
	case OpRecurrentScan:
		if !isCausalNode(n) {
			return DemandAllPositions
		}
		return joinReadDemand(outDemand, DemandFullPrefix)
	case OpConv1D:
		if !isCausalNode(n) {
			return DemandAllPositions
		}
		return joinReadDemand(outDemand, DemandWindow)
	case OpCrossTokenReduction, OpDynamicBranch, OpOpaqueCustom:
		return DemandAllPositions
	default:
		return DemandAllPositions
	}
}

func evaluateNodeStability(
	n OpNode,
	nodeStable map[string]bool,
	neutralOut map[string]MaskNeutral,
) (bool, MaskNeutral, string) {
	if n.CrossSequence {
		return false, MaskNeutralNone, fmt.Sprintf("node %q has cross-sequence coupling", n.ID)
	}
	allInputsStable := true
	for _, inID := range n.Inputs {
		if !nodeStable[inID] {
			allInputsStable = false
			break
		}
	}

	switch n.Kind {
	case OpPointwise:
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("pointwise node %q has unproven input", n.ID)
		}
		return true, MaskNeutralNone, ""

	case OpCausalMask:
		if n.Mask == nil {
			return false, MaskNeutralNone, fmt.Sprintf("causal_mask node %q missing mask specification", n.ID)
		}
		if n.Mask.DynamicMask {
			return false, MaskNeutralNone, fmt.Sprintf("causal_mask node %q uses dynamic mask", n.ID)
		}
		if !n.Mask.Causal {
			return false, MaskNeutralNone, fmt.Sprintf("causal_mask node %q is non-causal", n.ID)
		}
		if n.Mask.WindowSize < 0 || n.Mask.BlockSize < 0 {
			return false, MaskNeutralNone, fmt.Sprintf("causal_mask node %q has negative window or block size", n.ID)
		}
		switch n.Mask.UpperTriangularNeutral {
		case MaskNeutralNegInfBeforeSoftmax, MaskNeutralZeroBeforeMatMul:
		default:
			return false, MaskNeutralNone, fmt.Sprintf("causal_mask node %q missing absorbing upper-triangular neutral", n.ID)
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("causal_mask node %q has unproven input", n.ID)
		}
		return true, n.Mask.UpperTriangularNeutral, ""

	case OpSoftmax:
		if len(n.Inputs) == 0 {
			return false, MaskNeutralNone, fmt.Sprintf("softmax node %q has no inputs", n.ID)
		}
		hasNegInf := false
		for _, inID := range n.Inputs {
			if neutralOut[inID] == MaskNeutralZeroBeforeMatMul {
				return false, MaskNeutralNone, fmt.Sprintf("softmax node %q receives zero-masked input (exp(0)=1 is not absorbing; requires neg_inf_before_softmax)", n.ID)
			}
			if neutralOut[inID] == MaskNeutralNegInfBeforeSoftmax {
				hasNegInf = true
			}
		}
		if !hasNegInf {
			return false, MaskNeutralNone, fmt.Sprintf("softmax node %q lacks causal neg_inf_before_softmax mask", n.ID)
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("softmax node %q has unproven input", n.ID)
		}
		return true, MaskNeutralZeroBeforeMatMul, ""

	case OpMatMul:
		for _, inID := range n.Inputs {
			if neutralOut[inID] == MaskNeutralNegInfBeforeSoftmax {
				return false, MaskNeutralNone, fmt.Sprintf("matmul node %q receives neg_inf_before_softmax input directly without softmax (requires zero_before_matmul)", n.ID)
			}
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("matmul node %q has unproven input", n.ID)
		}
		return true, MaskNeutralNone, ""

	case OpAttention:
		if n.Mask == nil {
			return false, MaskNeutralNone, fmt.Sprintf("attention node %q missing mask specification", n.ID)
		}
		if n.Mask.DynamicMask {
			return false, MaskNeutralNone, fmt.Sprintf("attention node %q uses dynamic mask", n.ID)
		}
		if !n.Mask.Causal {
			return false, MaskNeutralNone, fmt.Sprintf("attention node %q is non-causal", n.ID)
		}
		if n.Mask.WindowSize < 0 || n.Mask.BlockSize < 0 {
			return false, MaskNeutralNone, fmt.Sprintf("attention node %q has negative window or block size", n.ID)
		}
		switch n.Mask.UpperTriangularNeutral {
		case MaskNeutralNegInfBeforeSoftmax, MaskNeutralZeroBeforeMatMul:
		default:
			return false, MaskNeutralNone, fmt.Sprintf("attention node %q missing absorbing upper-triangular neutral", n.ID)
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("attention node %q has unproven input", n.ID)
		}
		return true, MaskNeutralNone, ""

	case OpSlidingWindowSlice:
		win := n.WindowSize
		if win <= 0 && n.Mask != nil {
			win = n.Mask.WindowSize
		}
		if win <= 0 {
			return false, MaskNeutralNone, fmt.Sprintf("sliding_window_slice node %q requires window_size > 0", n.ID)
		}
		if n.Mask != nil && n.Mask.DynamicMask {
			return false, MaskNeutralNone, fmt.Sprintf("sliding_window_slice node %q uses dynamic mask", n.ID)
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("sliding_window_slice node %q has unproven input", n.ID)
		}
		return true, MaskNeutralNone, ""

	case OpRecurrentScan:
		if !isCausalNode(n) {
			return false, MaskNeutralNone, fmt.Sprintf("recurrent_scan node %q is not proven causal", n.ID)
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("recurrent_scan node %q has unproven input", n.ID)
		}
		return true, MaskNeutralNone, ""

	case OpConv1D:
		if !isCausalNode(n) {
			return false, MaskNeutralNone, fmt.Sprintf("conv1d node %q is not proven causal", n.ID)
		}
		if n.KernelSize < 0 {
			return false, MaskNeutralNone, fmt.Sprintf("conv1d node %q has negative kernel_size", n.ID)
		}
		if !allInputsStable {
			return false, MaskNeutralNone, fmt.Sprintf("conv1d node %q has unproven input", n.ID)
		}
		return true, MaskNeutralNone, ""

	case OpCrossTokenReduction:
		return false, MaskNeutralNone, fmt.Sprintf("cross_token_reduction node %q couples future positions", n.ID)

	case OpDynamicBranch:
		return false, MaskNeutralNone, fmt.Sprintf("dynamic_branch node %q introduces data-dependent control flow", n.ID)

	case OpOpaqueCustom:
		return false, MaskNeutralNone, fmt.Sprintf("opaque_custom node %q cannot be proven prefix-stable", n.ID)

	default:
		return false, MaskNeutralNone, fmt.Sprintf("unsupported op kind %q on node %q", n.Kind, n.ID)
	}
}

func isCausalNode(n OpNode) bool {
	if n.Mask != nil {
		if n.Mask.DynamicMask {
			return false
		}
		if n.Mask.Causal {
			return true
		}
	}
	return n.Causal
}

func readDemandRank(d ReadDemandKind) int {
	switch d {
	case DemandTokenLocal:
		return 1
	case DemandWindow:
		return 2
	case DemandFullPrefix:
		return 3
	case DemandAllPositions:
		return 4
	default:
		return 0
	}
}

func joinReadDemand(a, b ReadDemandKind) ReadDemandKind {
	if readDemandRank(a) >= readDemandRank(b) {
		return a
	}
	return b
}

// PositionEncodingKind identifies the positional encoding scheme used by a sliding window.
type PositionEncodingKind string

const (
	PosEncodingNone     PositionEncodingKind = "none"
	PosEncodingRelative PositionEncodingKind = "relative"
	PosEncodingRoPE     PositionEncodingKind = "rope"
	PosEncodingALiBi    PositionEncodingKind = "alibi"
	PosEncodingAbsolute PositionEncodingKind = "absolute"
)

// SlidingWindowGuardSpec describes a sliding-window suffix slice to check for shift invariance.
type SlidingWindowGuardSpec struct {
	ProducerID           string               `json:"producer_id,omitempty"`
	WindowSize           int                  `json:"window_size"`
	Stride               int                  `json:"stride,omitempty"`
	DynamicWindow        bool                 `json:"dynamic_window,omitempty"`
	CoordinateSystem     CoordinateSystem     `json:"coordinate_system,omitempty"`
	PositionEncoding     PositionEncodingKind `json:"position_encoding"`
	PreservesAbsolutePos bool                 `json:"preserves_absolute_pos,omitempty"`
	CaptureGuardEnabled  bool                 `json:"capture_guard_enabled,omitempty"`
}

// ShiftInvarianceReport reports whether a sliding-window slice is shift-invariant.
type ShiftInvarianceReport struct {
	ProducerID     string        `json:"producer_id,omitempty"`
	ShiftInvariant bool          `json:"shift_invariant"`
	Mode           ExecutionMode `json:"mode"`
	FallbackReason string        `json:"fallback_reason,omitempty"`
	Reasons        []string      `json:"reasons,omitempty"`
}

// CheckShiftInvariance verifies whether a sliding-window suffix slice can safely renumber
// local indices without violating positional semantics. Unproven cases fail closed to Replay.
func CheckShiftInvariance(spec SlidingWindowGuardSpec) ShiftInvarianceReport {
	var reasons []string
	if spec.WindowSize <= 0 {
		reasons = append(reasons, "sliding window requires window_size > 0")
	}
	if spec.DynamicWindow {
		reasons = append(reasons, "dynamic sliding window violates static shift invariance")
	}
	if spec.Stride < 0 {
		reasons = append(reasons, "sliding window stride must be >= 0")
	}
	if spec.PositionEncoding != "" && !isValidPositionEncoding(spec.PositionEncoding) {
		reasons = append(reasons, fmt.Sprintf("unsupported position encoding %q", spec.PositionEncoding))
	}
	if spec.CoordinateSystem != "" && !isValidCoordinateSystem(spec.CoordinateSystem) {
		reasons = append(reasons, fmt.Sprintf("invalid coordinate system %q", spec.CoordinateSystem))
	}
	usesAbsolute := spec.PositionEncoding == PosEncodingAbsolute || spec.CoordinateSystem == CoordAbsolutePosition
	if usesAbsolute && !(spec.PreservesAbsolutePos || spec.CaptureGuardEnabled) {
		reasons = append(reasons, "absolute position encoding requires preserves_absolute_pos or capture_guard_enabled for shift-invariant sliding window")
	}
	if len(reasons) > 0 {
		return ShiftInvarianceReport{
			ProducerID:     spec.ProducerID,
			ShiftInvariant: false,
			Mode:           ExecutionModeReplay,
			FallbackReason: strings.Join(reasons, "; "),
			Reasons:        reasons,
		}
	}
	return ShiftInvarianceReport{
		ProducerID:     spec.ProducerID,
		ShiftInvariant: true,
		Mode:           ExecutionModeIncremental,
	}
}

func isValidPositionEncoding(p PositionEncodingKind) bool {
	switch p {
	case PosEncodingNone,
		PosEncodingRelative,
		PosEncodingRoPE,
		PosEncodingALiBi,
		PosEncodingAbsolute:
		return true
	default:
		return false
	}
}

// StateContractVerification is the combined fail-closed verification result for a StateContract,
// its operator graph, and any sliding-window shift-invariance guards.
type StateContractVerification struct {
	Verified          bool                    `json:"verified"`
	Mode              ExecutionMode           `json:"mode"`
	FallbackToReplay  bool                    `json:"fallback_to_replay"`
	FallbackReason    string                  `json:"fallback_reason,omitempty"`
	Reasons           []string                `json:"reasons,omitempty"`
	PrefixStability   PrefixStabilityReport   `json:"prefix_stability"`
	ShiftInvariance   []ShiftInvarianceReport `json:"shift_invariance,omitempty"`
	EffectiveContract StateContract           `json:"effective_contract"`
}

// VerifyStateContractGraph validates contract, proves prefix stability over graph, and verifies
// shift invariance across all sliding-window guards. Any violation fails closed to ExecutionModeReplay
// and returns an EffectiveContract downgraded to Replay with the joined FallbackReason.
func VerifyStateContractGraph(
	contract StateContract,
	graph OpGraph,
	windows []SlidingWindowGuardSpec,
) StateContractVerification {
	effective := contract.Clone()
	var reasons []string

	if err := contract.Validate(); err != nil {
		reasons = append(reasons, fmt.Sprintf("state_contract: %v", err))
	}
	if contract.ExecutionMode == ExecutionModeReplay {
		if strings.TrimSpace(contract.FallbackReason) != "" {
			reasons = append(reasons, contract.FallbackReason)
		} else {
			reasons = append(reasons, "state_contract requested replay mode")
		}
	}

	prefixReport := CheckPrefixStability(graph)
	if !prefixReport.PrefixStable || prefixReport.Mode != ExecutionModeIncremental {
		if len(prefixReport.Reasons) > 0 {
			reasons = append(reasons, prefixReport.Reasons...)
		} else if prefixReport.FallbackReason != "" {
			reasons = append(reasons, prefixReport.FallbackReason)
		} else {
			reasons = append(reasons, "prefix stability unproven")
		}
	}

	var shiftReports []ShiftInvarianceReport
	if len(windows) > 0 {
		shiftReports = make([]ShiftInvarianceReport, 0, len(windows))
		for _, w := range windows {
			rep := CheckShiftInvariance(w)
			shiftReports = append(shiftReports, rep)
			if !rep.ShiftInvariant || rep.Mode != ExecutionModeIncremental {
				prefix := "shift_invariance"
				if rep.ProducerID != "" {
					prefix = fmt.Sprintf("shift_invariance(%s)", rep.ProducerID)
				}
				for _, r := range rep.Reasons {
					reasons = append(reasons, fmt.Sprintf("%s: %s", prefix, r))
				}
			}
		}
	}

	if len(reasons) > 0 {
		joined := strings.Join(reasons, "; ")
		if effective.SchemaVersion == "" {
			effective.SchemaVersion = StateContractSchemaVersion
		}
		effective.ExecutionMode = ExecutionModeReplay
		effective.FallbackReason = joined
		return StateContractVerification{
			Verified:          false,
			Mode:              ExecutionModeReplay,
			FallbackToReplay:  true,
			FallbackReason:    joined,
			Reasons:           slices.Clone(reasons),
			PrefixStability:   prefixReport,
			ShiftInvariance:   shiftReports,
			EffectiveContract: effective,
		}
	}

	effective = effective.Canonical()
	effective.ExecutionMode = ExecutionModeIncremental
	return StateContractVerification{
		Verified:          true,
		Mode:              ExecutionModeIncremental,
		FallbackToReplay:  false,
		PrefixStability:   prefixReport,
		ShiftInvariance:   shiftReports,
		EffectiveContract: effective,
	}
}
