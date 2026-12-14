package gateway

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/agent"
	"firstfoundation.si/trantor/internal/blob"
	"firstfoundation.si/trantor/internal/cacheobs"
	"firstfoundation.si/trantor/internal/maputil"
	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/internal/vdso"
)

func (m *gatewayMetrics) writeDenyAllMetrics(b *strings.Builder) {
	stops, consec := m.denyAllSnapshot()
	sameConsec := m.denyAllSameSnapshot()
	feedbackTurns, feedbackConsec := m.toolFeedbackSnapshot()
	writeCounter(b, "trantor_guard_deny_all_stops_total",
		"Served turns whose EVERY proposed tool call the capability floor refused, forcing the wire to report end_turn (a stop the agent did not choose; the v0.15.0 contract that keeps the client from hanging on a dropped tool_use block). The guard --deny-all-continue Stop-hook reads the consecutive gauge below to auto-continue the agent past these.",
		int64(stops))
	writeCounter(b, "trantor_gateway_policy_canary_rollbacks_total",
		"Capability-floor reloads automatically rolled back after a deny-all anomaly.",
		int64(m.policyCanaryRollbacks.Load()))
	writeHelpType(b, "trantor_guard_deny_all_consecutive",
		"Consecutive deny-all turns ending the most recent served turn (reset to 0 by any turn with a surviving or no tool call). Blind to WHICH call was refused — kept for observability; the guard Stop hook now keys its give-up on the same-issue gauge below instead.",
		"gauge")
	fmt.Fprintf(b, "trantor_guard_deny_all_consecutive %d\n", consec)
	writeHelpType(b, "trantor_guard_deny_all_same_consecutive",
		"Consecutive deny-all turns proposing the IDENTICAL refused action (same tool + same reason). Reset to 0 by any non-deny-all turn and re-seeded to 1 whenever the refused tool/reason changes, so a session hitting a fresh block each turn pins this at 1. The same-issue signal the guard --deny-all-continue Stop-hook keys its bounded give-up on: only a true repeated same issue (this gauge climbing to the give-up depth) stops the session; a varied session is never stopped.",
		"gauge")
	fmt.Fprintf(b, "trantor_guard_deny_all_same_consecutive %d\n", sameConsec)
	writeCounter(b, "trantor_guard_tool_feedback_turns_total",
		"Served turns whose EVERY proposed tool call was rejected as retryable model feedback (for example MALFORMED JSON/args). These turns may need guard auto-continue, but they are NOT hard deny-all stops and do not drive the bounded give-up policy.",
		int64(feedbackTurns))
	writeHelpType(b, "trantor_guard_tool_feedback_consecutive",
		"Consecutive retryable tool-feedback turns ending the most recent served turn. The guard Stop-hook may continue the turn from this signal, but a session stop must come from a separate declared stop policy, not from malformed tool calls accidentally accumulating as hard deny-all.",
		"gauge")
	fmt.Fprintf(b, "trantor_guard_tool_feedback_consecutive %d\n", feedbackConsec)
	writeCounter(b, "trantor_mcp_verb_calls_total",
		"Admitted MCP trantor-verb (tools/call) invocations since process start — the signal that trantor was USED as a substrate, not merely present as a passive guard. The guard Stop-hook reads this to warn when a long run ends having called ZERO trantor verbs (the unused-substrate pathology: trantor available but inert).",
		int64(m.fakVerbCallsSnapshot()))
}

func (s *Server) writeSessionMetrics(b *strings.Builder) {
	if s.listSessions == nil {
		return
	}
	sessions := s.listSessions(context.Background())
	counts := make(map[string]int, len(sessionRunStates)+1)
	refusals := make(map[string]int, len(sessionEnvelopeRefusalReasonOrder))
	for _, st := range sessions {
		state := strings.ToLower(strings.TrimSpace(st.Run))
		if state == "" {
			state = "unknown"
		}
		counts[state]++
		if sessionEnvelopeRefusalReasons[st.Reason] {
			refusals[st.Reason]++
		}
	}
	writeHelpType(b, "trantor_sessions", "Live served sessions by DRIVE run-state token (read-time fold of the session registry; a GC'd session decrements its bucket next scrape).", "gauge")
	known := make(map[string]bool, len(sessionRunStates))
	for _, state := range sessionRunStates {
		fmt.Fprintf(b, "trantor_sessions{state=\"%s\"} %d\n", promQuote(state), counts[state])
		known[state] = true
	}
	for state, n := range counts {
		if known[state] || n == 0 {
			continue
		}
		fmt.Fprintf(b, "trantor_sessions{state=\"%s\"} %d\n", promQuote(state), n)
	}
	writeHelpType(b, "trantor_session_refusals", "Live sessions refused by structured envelope ceiling reason.", "gauge")
	for _, reason := range sessionEnvelopeRefusalReasonOrder {
		fmt.Fprintf(b, "trantor_session_refusals{reason=\"%s\"} %d\n", reason, refusals[reason])
	}
}

func (s *Server) writeSpendGovernorMetrics(b *strings.Builder) {
	s.admissionMu.RLock()
	g := s.spendGovernor
	s.admissionMu.RUnlock()
	if g == nil {
		return
	}
	rows := g.Snapshot()
	writeHelpType(b, "trantor_gateway_spend_breaches_total",
		"Control-plane spend-cap breaches (#3273): each time a scope's cumulative provider spend crossed its versioned budget and the kernel hard-paused/killed the session, by scope (tenant/team/agent/session) and action (pause/kill). Absent until a governor is attached; a scope/action row appears only once it has fired.",
		"counter")
	for _, row := range rows {
		fmt.Fprintf(b, "trantor_gateway_spend_breaches_total{scope=\"%s\",action=\"%s\"} %d\n",
			promQuote(string(row.Scope)), promQuote(string(row.Action)), row.Count)
	}
}

func writeInflightRequestMetrics(b *strings.Builder, m *gatewayMetrics) {
	byRoute, maxAge := m.inflightSnapshot(time.Now())
	writeHelpType(b, "trantor_gateway_inflight_max_age_seconds", "Age of the oldest HTTP request currently in flight (0 when idle).", "gauge")
	fmt.Fprintf(b, "trantor_gateway_inflight_max_age_seconds %s\n", promFloat(maxAge))
	writeHelpType(b, "trantor_gateway_inflight_requests_by_route", "HTTP requests currently executing, by route.", "gauge")
	for _, route := range maputil.SortedKeys(byRoute) {
		fmt.Fprintf(b, "trantor_gateway_inflight_requests_by_route{route=\"%s\"} %d\n", promQuote(route), byRoute[route])
	}
}

func writeHttpRequestMetrics(b *strings.Builder, httpRows []httpMetricSnapshot) {
	writeHelpType(b, "trantor_gateway_http_requests_total", "HTTP requests served by route, method, and status.", "counter")
	for _, row := range httpRows {
		fmt.Fprintf(b, "trantor_gateway_http_requests_total{route=\"%s\",method=\"%s\",status=\"%s\"} %d\n",
			promQuote(row.key.route), promQuote(row.key.method), promQuote(row.key.status), row.val.count)
	}
	writeHelpType(b, "trantor_gateway_http_request_duration_seconds", "HTTP request latency by route, method, and status.", "histogram")
	for _, row := range httpRows {
		baseLabels := fmt.Sprintf("route=\"%s\",method=\"%s\",status=\"%s\"",
			promQuote(row.key.route), promQuote(row.key.method), promQuote(row.key.status))
		writeHistogram(b, "trantor_gateway_http_request_duration_seconds", baseLabels, row.val)
	}
}

func writeOperationMetrics(b *strings.Builder, opRows []operationMetricSnapshot) {
	writeHelpType(b, "trantor_gateway_operations_total", "Gateway kernel operations by operation, verdict, and deciding adjudicator (by).", "counter")
	for _, row := range opRows {
		fmt.Fprintf(b, "trantor_gateway_operations_total{operation=\"%s\",verdict=\"%s\",reason=\"%s\",refusal_subtype=\"%s\",disposition=\"%s\",by=\"%s\"} %d\n",
			promQuote(row.key.operation), promQuote(row.key.verdict), promQuote(row.key.reason),
			promQuote(row.key.refusalSubtype),
			promQuote(row.key.disposition), promQuote(row.key.by), row.val.count)
	}
	writeHelpType(b, "trantor_gateway_operation_duration_seconds", "Gateway kernel operation latency by operation, verdict, and deciding adjudicator (by).", "histogram")
	for _, row := range opRows {
		baseLabels := fmt.Sprintf("operation=\"%s\",verdict=\"%s\",reason=\"%s\",refusal_subtype=\"%s\",disposition=\"%s\",by=\"%s\"",
			promQuote(row.key.operation), promQuote(row.key.verdict), promQuote(row.key.reason),
			promQuote(row.key.refusalSubtype),
			promQuote(row.key.disposition), promQuote(row.key.by))
		writeHistogram(b, "trantor_gateway_operation_duration_seconds", baseLabels, row.val)
	}
}

func (s *Server) writeRungMetrics(b *strings.Builder) {
	if s.rungObs == nil {
		return
	}
	writeHelpType(b, "trantor_kernel_decisions_total", "Kernel decisions by winning adjudication rung, verdict kind, and reason (passive; re-derived off the hot path).", "counter")
	for _, row := range s.rungObs.Snapshot() {
		fmt.Fprintf(b, "trantor_kernel_decisions_total{rung=\"%s\",kind=\"%s\",reason=\"%s\"} %d\n",
			promQuote(row.Rung), promQuote(row.Kind), promQuote(row.Reason), row.Count)
	}
	fused := s.rungObs.FusedSnapshot()
	writeCounter(b, "trantor_fused_turns_total", "Turns that emitted at least one classical and one weight-classified operation.", fused.FusedTurns)
	writeCounter(b, "trantor_turns_total", "Turns that emitted at least one classified classical or weight operation.", fused.Turns)
	writeHelpType(b, "trantor_turn_ops_total", "Kernel operations by fused-turn concept family (unknown ops do not enter the fused-turn denominator).", "counter")
	for _, row := range fused.Ops {
		fmt.Fprintf(b, "trantor_turn_ops_total{family=\"%s\"} %d\n", promQuote(row.Family), row.Count)
	}
	writeHelpType(b, "trantor_fused_turn_rate", "Cumulative fused-turn rate: trantor_fused_turns_total / trantor_turns_total.", "gauge")
	fmt.Fprintf(b, "trantor_fused_turn_rate %s\n", promFloat(fused.Rate))
}

func (s *Server) writeTelemetryAndAuditMetrics(b *strings.Builder) {
	fmt.Fprintf(b, "# HELP trantor_traceparent_invalid_total Malformed inbound W3C traceparent headers.\n# TYPE trantor_traceparent_invalid_total counter\ntrantor_traceparent_invalid_total %d\n", atomic.LoadUint64(&s.traceparentInvalid))
	otlp := s.otlp.stats()
	fmt.Fprintf(b, "# HELP trantor_otlp_spans_total OTLP spans by outcome.\n# TYPE trantor_otlp_spans_total counter\n")
	fmt.Fprintf(b, "trantor_otlp_spans_total{outcome=\"accepted\"} %d\n", otlp.Accepted)
	fmt.Fprintf(b, "trantor_otlp_spans_total{outcome=\"exported\"} %d\n", otlp.Exported)
	fmt.Fprintf(b, "trantor_otlp_spans_total{outcome=\"dropped\"} %d\n", otlp.Dropped)
	fmt.Fprintf(b, "trantor_otlp_spans_total{outcome=\"failed\"} %d\n", otlp.Failed)
	fmt.Fprintf(b, "# HELP trantor_otlp_queue_depth Current OTLP span queue depth.\n# TYPE trantor_otlp_queue_depth gauge\ntrantor_otlp_queue_depth %d\n", otlp.QueueDepth)
	audit := s.orgAudit.Stats()
	fmt.Fprintf(b, "# HELP trantor_org_audit_receipts_total Organization audit receipts by outcome.\n# TYPE trantor_org_audit_receipts_total counter\n")
	fmt.Fprintf(b, "trantor_org_audit_receipts_total{outcome=\"accepted\"} %d\n", audit.Accepted)
	fmt.Fprintf(b, "trantor_org_audit_receipts_total{outcome=\"exported\"} %d\n", audit.Exported)
	fmt.Fprintf(b, "trantor_org_audit_receipts_total{outcome=\"buffered\"} %d\n", audit.Buffered)
	fmt.Fprintf(b, "trantor_org_audit_receipts_total{outcome=\"dropped\"} %d\n", audit.Dropped)
	fmt.Fprintf(b, "trantor_org_audit_receipts_total{outcome=\"failed\"} %d\n", audit.Failed)
	fmt.Fprintf(b, "# HELP trantor_org_audit_queue_depth Current organization audit receipt queue depth.\n# TYPE trantor_org_audit_queue_depth gauge\ntrantor_org_audit_queue_depth %d\n", audit.QueueDepth)
	traj := s.trajctlMetricsSnapshot()
	fmt.Fprintf(b, "# HELP trantor_trajctl_objectives Trajectory objectives by lifecycle status.\n# TYPE trantor_trajctl_objectives gauge\n")
	for _, status := range []string{"abandoned", "active", "met", "paused"} {
		fmt.Fprintf(b, "trantor_trajctl_objectives{status=%q} %d\n", status, traj.Objectives[status])
	}
	fmt.Fprintf(b, "# HELP trantor_trajctl_score Mean latest open-objective score by bounded objective kind.\n# TYPE trantor_trajctl_score gauge\n")
	for _, kind := range []string{"child", "root", "scorer"} {
		fmt.Fprintf(b, "trantor_trajctl_score{objective_kind=%q} %g\n", kind, traj.Scores[kind])
	}
	fmt.Fprintf(b, "# HELP trantor_trajctl_signals Trajectory objectives by current health signal.\n# TYPE trantor_trajctl_signals gauge\n")
	for _, signal := range []string{"DRIFT", "HEALTHY", "STALL"} {
		fmt.Fprintf(b, "trantor_trajctl_signals{signal=%q} %d\n", signal, traj.Signals[signal])
	}
	fmt.Fprintf(b, "# HELP trantor_trajctl_nudges_total Trajectory re-anchor nudges by delivery outcome.\n# TYPE trantor_trajctl_nudges_total counter\n")
	for _, outcome := range []string{"delivered", "failed"} {
		fmt.Fprintf(b, "trantor_trajctl_nudges_total{outcome=%q} %d\n", outcome, traj.Nudges[outcome])
	}
}

func (s *Server) renderMetrics() string {
	m := s.metrics
	if m == nil {
		m = newGatewayMetrics(time.Now())
	}
	httpRows, opRows := m.snapshot()
	var b strings.Builder
	m.featureActivations.Render(&b)
	m.featureProof.writeMetrics(&b)

	writeHelpType(&b, "trantor_gateway_up", "Whether the trantor gateway process is scrapeable.", "gauge")
	fmt.Fprintln(&b, "trantor_gateway_up 1")
	writeHelpType(&b, "trantor_gateway_start_time_seconds", "Unix start time of this trantor gateway process.", "gauge")
	fmt.Fprintf(&b, "trantor_gateway_start_time_seconds %d\n", m.start.Unix())
	s.writeStartupMetrics(&b)
	writeHelpType(&b, "trantor_gateway_inflight_requests", "HTTP requests currently executing in the trantor gateway.", "gauge")
	fmt.Fprintf(&b, "trantor_gateway_inflight_requests %d\n", atomic.LoadInt64(&m.inflight))
	writeInflightRequestMetrics(&b, m)

	writeScopeRefusalMetrics(&b, m)
	writeToolCallParseMetrics(&b, m)
	writeHelpType(&b, "trantor_gateway_build_info", "Static trantor gateway build and runtime labels: dispatch_engine = abi engine trantor_syscall dispatches to (capability identity, not a serving mode); planner = /v1/chat/completions serving-mode backend.", "gauge")
	fmt.Fprintf(&b, "trantor_gateway_build_info{version=\"%s\",dispatch_engine=\"%s\",planner=\"%s\",model=\"%s\",vdso=\"%s\"} 1\n",
		promQuote(s.version), promQuote(s.engineID), promQuote(plannerKind(s.planner)), promQuote(s.model), promQuote(strconv.FormatBool(s.k.VDSOEnabled())))

	writeHttpRequestMetrics(&b, httpRows)

	m.writeUpstreamErrorMetrics(&b)

	s.writeBgloopMetrics(&b)

	writeOperationMetrics(&b, opRows)

	c := s.k.Counters()
	writeCounter(&b, "trantor_kernel_submits_total", "Kernel submissions since process start.", c.Submits)
	writeCounter(&b, "trantor_kernel_vdso_hits_total", "Kernel submissions served by the vDSO fast path.", c.VDSOHits)
	writeCounter(&b, "trantor_kernel_engine_calls_total", "Kernel submissions that reached the engine.", c.EngineCalls)
	writeCounter(&b, "trantor_kernel_denies_total", "Kernel submissions denied before execution.", c.Denies)
	writeCounter(&b, "trantor_kernel_transforms_total", "Kernel submissions transformed by adjudication.", c.Transforms)
	writeCounter(&b, "trantor_kernel_quarantines_total", "Kernel result admissions quarantined by the result-side stack.", c.Quarantines)
	writeCounter(&b, "trantor_kernel_result_denies_total", "Kernel result admissions hard-refused by the result-side stack.", c.ResultDenies)
	writeCounter(&b, "trantor_kernel_admitted_total", "Kernel result admissions that were accepted or transformed.", c.Admitted)
	writeComputeWorkMetrics(&b)
	s.writeRungMetrics(&b)
	writeHelpType(&b, "trantor_gateway_vdso_hit_ratio", "Current cumulative vDSO hit ratio over kernel submissions.", "gauge")
	ratio := 0.0
	if c.Submits > 0 {
		ratio = float64(c.VDSOHits) / float64(c.Submits)
	}
	fmt.Fprintf(&b, "trantor_gateway_vdso_hit_ratio %s\n", promFloat(ratio))
	writeVDSOMetrics(&b)
	if s.cacheStream != nil {
		b.WriteString(s.cacheStream.Snapshot().Prometheus())
	}
	writeBlobMetrics(&b)
	writeKVPrefixMetrics(&b)
	s.writePrefixReuseAttributionMetrics(&b)
	kvStats, kvOK := s.kvMemoryStatsOnce()
	s.writeKVMemoryMetricsWithStats(&b, kvStats, kvOK)
	s.writeRequestMemoryMetrics(&b)
	m.writeRequestMemoryAggregateMetrics(&b)
	inf := m.writeInferenceMetrics(&b)
	m.writeNativeExecutionMetrics(&b)
	s.writeServingMetricsWithStats(&b, inf, kvStats, kvOK)
	m.writeHarnessMetrics(&b)  // trantor_harness_* — the guard harness's own CPU/mem/IO (epic #2044)
	m.writeLogvaultMetrics(&b) // trantor_logvault_* — vault last-capture age/footprint/verify mismatches (#2455)
	s.writeNativePDMetrics(&b) // #28: native prefill/decode role-split telemetry, when a cluster is wired
	if s.nativeReceiptMetrics != nil {
		b.WriteString(s.nativeReceiptMetrics.Prometheus(time.Now()))
	}
	s.writeTurnCostMetrics(&b)
	m.writeVCacheMetrics(&b)
	s.writeInkling2AutotuneMetrics(&b)
	m.writeVCacheWarmthMetrics(&b)
	m.writeVCacheWarmthDemotionMetrics(&b)
	m.writeVCacheGovernorMetrics(&b)
	m.writeInKernelOOMMetrics(&b)
	s.writeInKernelOOMRetryMetrics(&b)
	s.writeInKernelPressureTrimMetrics(&b)
	s.writeMoEResidencyMetrics(&b) // #5617: activated-expert residency for a serve that declared an expert budget
	s.writeDeviceWeightMemoryMetrics(&b)
	s.writeDeviceTransientPoolMetrics(&b)
	s.writePagedPrefixMetrics(&b)
	writeGoRuntimeMemoryMetrics(&b, goRuntimeMetricsSample())
	m.writeCompactionMetrics(&b)
	writeLlamaSoftSlotMetrics(&b)
	s.writeToolPageMetrics(&b) // #2440: ctxmmu tool-schema page catalog residency + dedup witnesses
	writeCtxPagingMetrics(&b)
	m.writeResetShadowMetrics(&b)
	m.writeCacheBreakMetrics(&b) // #2916: per-session cache-break events + cold-rebuild token cost, by closed cause
	m.writeDenyAllMetrics(&b)
	s.writeSessionMetrics(&b)           // #1204: live session count by DRIVE run-state token
	s.writeSessionSaturationMetrics(&b) // #3425: deployment session saturation vs the configured ceiling (TRANTOR_MAX_SESSIONS), when armed
	s.writeArmQueueMetrics(&b)          // research-arm bounded admission queue depth/saturation/sheds, when a coordinator is wired
	s.writeSpendGovernorMetrics(&b)     // #3273: control-plane spend-cap breaches by scope + action
	m.harnessCoherence.writeHarnessCoherenceMetrics(&b)
	m.writeRoutingMetrics(&b)            // #603: per-aspect model-routing decision distribution (rule/strategy/aspect)
	s.writeRouterMetrics(&b)             // local-router circuit cooldown, failover, and attempt counters
	outputNegframeAudit.writeMetrics(&b) // #3567: negative-framing spans in model OUTPUT prose (sampled shadow, observe-only)
	s.resumeProj.writeMetrics(&b)        // #941: resume projected-vs-observed residual (self-contained family)
	s.observers.writeMetrics(&b)         // #2434: async result-observer lag + auto-disable (self-contained family)
	s.writeFleetMembershipMetrics(&b)    // #42: live fleet membership/health/drain/failover transitions, per worker
	s.writeAdmissionMetrics(&b)          // #35: native serving-scheduler admission family (trantor_sched_*), when a controller is wired
	s.writeTenantAdmissionMetrics(&b)    // #14453: per-tenant admission shed counters (trantor_tenant_admission_shed_total), when a tenant gate is wired
	s.writePreemptionMetrics(&b)         // #31: native KV preemption/swap/recompute family, when a preemptor is wired

	var opSecs float64
	for _, row := range opRows {
		opSecs += row.val.sum
	}
	servedInline := m.servedInlineSnapshot()
	writeFleetValueMetrics(&b, c, servedInline, inf.decodeSecs+opSecs)
	cacheSavings := m.adjudicationSummary().MechanismSavings()
	if c.VDSOHits > 0 {
		cacheSavings.FakVDSOAvoidedCalls += uint64(c.VDSOHits)
	}
	cacheSavings.FakVDSOAvoidedCalls += servedInline
	writeCacheAttributionMetrics(&b, cacheSavings)

	s.writeModelLoadMetrics(&b)
	s.writeTelemetryAndAuditMetrics(&b)
	return b.String()
}

func (s *Server) writeRouterMetrics(b *strings.Builder) {
	snap := s.circuitTracker().snapshot()
	writeHelpType(b, "trantor_router_account_cooldown", "Whether a local-router upstream account is currently in circuit cooldown (1=cooldown, 0=healthy).", "gauge")
	for _, id := range maputil.SortedKeys(snap.accounts) {
		cooldown := 0
		if snap.accounts[id].cooldownRemaining > 0 {
			cooldown = 1
		}
		fmt.Fprintf(b, "trantor_router_account_cooldown{account=\"%s\"} %d\n", promQuote(id), cooldown)
	}
	writeCounter(b, "trantor_router_failover_total", "Total routed chat requests that failed over from a primary account to a fallback.", snap.totalFailovers)
	writeCounter(b, "trantor_router_attempts_total", "Total routed chat upstream attempts across all accounts.", snap.totalAttempts)
}

func (m *gatewayMetrics) writeNativeExecutionMetrics(b *strings.Builder) {
	rows := m.nativeExecutionSnapshot()
	writeHelpType(b, "trantor_native_execution_requests_total", "Completed ordinary native executions carrying authoritative request-local decode and timing observations, by bounded decode path.", "counter")
	writeHelpType(b, "trantor_native_execution_phase_seconds_total", "Cumulative planner-authored native execution time, by bounded decode path and phase.", "counter")
	writeHelpType(b, "trantor_native_execution_tokens_total", "Cumulative planner-authored native token counts, by bounded decode path and kind; prompt means uncached prefilled tokens.", "counter")
	for _, path := range []string{agent.NativeDecodePathSerial, agent.NativeDecodePathBatched, agent.NativeDecodePathSpeculative} {
		stats, ok := rows[path]
		if !ok {
			continue
		}
		fmt.Fprintf(b, "trantor_native_execution_requests_total{path=%q} %d\n", path, stats.requests)
		fmt.Fprintf(b, "trantor_native_execution_phase_seconds_total{path=%q,phase=%q} %s\n", path, "prefill", promFloat(stats.prefillSeconds))
		fmt.Fprintf(b, "trantor_native_execution_phase_seconds_total{path=%q,phase=%q} %s\n", path, "decode", promFloat(stats.decodeSeconds))
		fmt.Fprintf(b, "trantor_native_execution_tokens_total{path=%q,kind=%q} %d\n", path, "prompt", stats.promptTokens)
		fmt.Fprintf(b, "trantor_native_execution_tokens_total{path=%q,kind=%q} %d\n", path, "generated", stats.generatedTokens)
		fmt.Fprintf(b, "trantor_native_execution_tokens_total{path=%q,kind=%q} %d\n", path, "cached", stats.cachedTokens)
	}
}

func (s *Server) writeRequestMemoryMetrics(b *strings.Builder) {
	reporter, ok := s.planner.(agent.RequestMemoryReporter)
	if !ok {
		return
	}
	st := reporter.RequestMemoryStats()
	if !st.Observed {
		return
	}
	backend := defaultBackendLabel(st.Backend)
	writeHelpType(b, "trantor_gateway_in_kernel_request_memory_plan_bytes", "Most recent served in-kernel backend request memory plan, by class/scope/dtype. This is a last-request gauge, not a cumulative counter.", "gauge")
	for _, row := range requestMemoryPlanByClassScopeDType(st.MemoryPlan) {
		fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_plan_bytes{backend=\"%s\",class=\"%s\",scope=\"%s\",dtype=\"%s\"} %d\n",
			promQuote(backend), promQuote(row.Class), promQuote(row.Scope), promQuote(row.DType), row.Bytes)
	}
	writeHelpType(b, "trantor_gateway_in_kernel_request_memory_tokens", "Token window used by the most recent served in-kernel backend request memory plan.", "gauge")
	fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_tokens{backend=\"%s\",kind=\"prompt\"} %d\n", promQuote(backend), st.PromptTokens)
	fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_tokens{backend=\"%s\",kind=\"max_new\"} %d\n", promQuote(backend), st.MaxNewTokens)
	fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_tokens{backend=\"%s\",kind=\"planned\"} %d\n", promQuote(backend), st.PlannedTokens)
	if st.HeadroomRatio > 0 {
		writeHelpType(b, "trantor_gateway_in_kernel_request_memory_headroom_ratio", "Fraction of reported capacity reserved by the most recent in-kernel request fit check for runtime headroom.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_headroom_ratio{backend=\"%s\"} %s\n", promQuote(backend), promFloat(st.HeadroomRatio))
	}
	if len(st.Capacities) > 0 {
		writeHelpType(b, "trantor_gateway_in_kernel_request_memory_capacity_known", "Whether the backend reported capacity for a memory scope used by the most recent in-kernel request fit check.", "gauge")
		for _, cap := range sortedRequestMemoryCapacities(st.Capacities) {
			known := 0
			if cap.Known {
				known = 1
			}
			fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_capacity_known{backend=\"%s\",scope=\"%s\"} %d\n",
				promQuote(backend), promQuote(modelLoadScope(cap.Scope)), known)
		}
		writeHelpType(b, "trantor_gateway_in_kernel_request_memory_capacity_free_known", "Whether the backend reported current free bytes for a memory scope used by the most recent in-kernel request fit check.", "gauge")
		for _, cap := range sortedRequestMemoryCapacities(st.Capacities) {
			known := 0
			if cap.Known && cap.FreeKnown {
				known = 1
			}
			fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_capacity_free_known{backend=\"%s\",scope=\"%s\"} %d\n",
				promQuote(backend), promQuote(modelLoadScope(cap.Scope)), known)
		}
		writeHelpType(b, "trantor_gateway_in_kernel_request_memory_capacity_bytes", "Reported backend capacity bytes used by the most recent in-kernel request fit check. The free row is omitted when current free bytes are unknown.", "gauge")
		for _, cap := range sortedRequestMemoryCapacities(st.Capacities) {
			if !cap.Known {
				continue
			}
			scope := modelLoadScope(cap.Scope)
			fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_capacity_bytes{backend=\"%s\",scope=\"%s\",kind=\"total\"} %d\n",
				promQuote(backend), promQuote(scope), cap.TotalBytes)
			if cap.FreeKnown {
				fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_capacity_bytes{backend=\"%s\",scope=\"%s\",kind=\"free\"} %d\n",
					promQuote(backend), promQuote(scope), cap.FreeBytes)
			}
		}
	}
	if rows := requestMemoryFitRows(st.MemoryPlan, st.Capacities, st.HeadroomRatio); len(rows) > 0 {
		writeHelpType(b, "trantor_gateway_in_kernel_request_memory_fit_bytes", "Headroom-adjusted fit summary for the most recent in-kernel request by backend and scope. kind=want is planned bytes; kind=budget and kind=margin are omitted when capacity is unknown.", "gauge")
		for _, row := range rows {
			fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_fit_bytes{backend=\"%s\",scope=\"%s\",kind=\"want\"} %d\n",
				promQuote(backend), promQuote(row.Scope), row.WantBytes)
			if !row.CapacityKnown {
				continue
			}
			fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_fit_bytes{backend=\"%s\",scope=\"%s\",kind=\"budget\"} %d\n",
				promQuote(backend), promQuote(row.Scope), row.BudgetBytes)
			fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_fit_bytes{backend=\"%s\",scope=\"%s\",kind=\"margin\"} %d\n",
				promQuote(backend), promQuote(row.Scope), row.MarginBytes)
		}
	}
}

func (m *gatewayMetrics) writeRequestMemoryAggregateMetrics(b *strings.Builder) {
	snap := m.requestMemoryAggregateSnapshotData()
	if len(snap.observed) == 0 {
		return
	}
	writeHelpType(b, "trantor_gateway_in_kernel_request_memory_observations_total", "In-kernel backend request memory plans observed after served planner turns, by backend. Includes successful turns and local OOM/capacity refusals that produced a plan.", "counter")
	for _, backend := range maputil.SortedKeys(snap.observed) {
		fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_observations_total{backend=\"%s\"} %d\n",
			promQuote(backend), snap.observed[backend])
	}
	planLabels := func(row requestMemoryPlanSnapshot) string {
		k := row.key
		return fmt.Sprintf("backend=\"%s\",class=\"%s\",scope=\"%s\",dtype=\"%s\"",
			promQuote(k.backend), promQuote(k.class), promQuote(k.scope), promQuote(k.dtype))
	}
	tokenLabels := func(row requestMemoryTokenSnapshot) string {
		k := row.key
		return fmt.Sprintf("backend=\"%s\",kind=\"%s\"", promQuote(k.backend), promQuote(k.kind))
	}
	fitLabels := func(row requestMemoryFitSnapshot) string {
		k := row.key
		return fmt.Sprintf("backend=\"%s\",scope=\"%s\"", promQuote(k.backend), promQuote(k.scope))
	}

	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_plan_observations_total", "Observed in-kernel request memory plan rows by backend, class, scope, and dtype.", "counter",
		snap.plans, planLabels, func(r requestMemoryPlanSnapshot) any { return r.observations })
	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_plan_bytes_total", "Cumulative planned bytes observed for served in-kernel backend requests, by backend, class, scope, and dtype.", "counter",
		snap.plans, planLabels, func(r requestMemoryPlanSnapshot) any { return r.totalBytes })
	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_plan_high_water_bytes", "Largest single observed in-kernel request memory plan row, by backend, class, scope, and dtype.", "gauge",
		snap.plans, planLabels, func(r requestMemoryPlanSnapshot) any { return r.highWaterBytes })
	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_tokens_total", "Cumulative prompt/max_new/planned token windows from observed in-kernel request memory plans.", "counter",
		snap.tokens, tokenLabels, func(r requestMemoryTokenSnapshot) any { return r.total })
	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_tokens_high_water", "Largest prompt/max_new/planned token window from an observed in-kernel request memory plan.", "gauge",
		snap.tokens, tokenLabels, func(r requestMemoryTokenSnapshot) any { return r.highWater })
	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_fit_observations_total", "Observed in-kernel request memory fit rows by backend and scope.", "counter",
		snap.fits, fitLabels, func(r requestMemoryFitSnapshot) any { return r.observations })
	writeKeyedFamily(b, "trantor_gateway_in_kernel_request_memory_fit_want_high_water_bytes", "Largest observed planned in-kernel request memory bytes by backend and scope.", "gauge",
		snap.fits, fitLabels, func(r requestMemoryFitSnapshot) any { return r.wantHighWater })
	writeHelpType(b, "trantor_gateway_in_kernel_request_memory_fit_margin_low_water_bytes", "Smallest observed headroom-adjusted fit margin for known-capacity in-kernel requests, by backend and scope. Omitted for scopes whose capacity was unknown.", "gauge")
	for _, row := range snap.fits {
		if !row.marginKnown {
			continue
		}
		fmt.Fprintf(b, "trantor_gateway_in_kernel_request_memory_fit_margin_low_water_bytes{%s} %d\n", fitLabels(row), row.marginLowWater)
	}
}

func (s *Server) writeInKernelOOMRetryMetrics(b *strings.Builder) {
	if s == nil || s.planner == nil {
		return
	}
	reporter, ok := s.planner.(agent.InKernelOOMRetryReporter)
	if !ok {
		return
	}
	st := reporter.InKernelOOMRetryStats()
	if len(st.Rows) == 0 {
		return
	}
	backend := defaultBackendLabel(st.Backend)
	writeHelpType(b, "trantor_gateway_in_kernel_oom_retry_total", "Idle-pool trim retries attempted after local in-kernel device allocation OOMs, bucketed by backend, memory class, and outcome. These are decode retries only; capacity precheck refusals do not retry.", "counter")
	for _, row := range st.Rows {
		class := oomClassLabel(row.Class)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_oom_retry_total{backend=\"%s\",class=\"%s\",outcome=\"attempted\"} %d\n",
			promQuote(backend), promQuote(class), row.Attempts)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_oom_retry_total{backend=\"%s\",class=\"%s\",outcome=\"succeeded\"} %d\n",
			promQuote(backend), promQuote(class), row.Successes)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_oom_retry_total{backend=\"%s\",class=\"%s\",outcome=\"failed\"} %d\n",
			promQuote(backend), promQuote(class), row.Failures)
	}
	writeHelpType(b, "trantor_gateway_in_kernel_oom_retry_last_failed_bytes", "Most recent allocation size that triggered an idle-pool trim retry for each backend and memory class.", "gauge")
	for _, row := range st.Rows {
		fmt.Fprintf(b, "trantor_gateway_in_kernel_oom_retry_last_failed_bytes{backend=\"%s\",class=\"%s\"} %d\n",
			promQuote(backend), promQuote(oomClassLabel(row.Class)), row.LastFailedBytes)
	}
}

func (s *Server) writeDeviceWeightMemoryMetrics(b *strings.Builder) {
	if s == nil || s.planner == nil {
		return
	}
	reporter, ok := s.planner.(agent.DeviceWeightMemoryReporter)
	if !ok {
		return
	}
	mem, ok := reporter.DeviceWeightMemory()
	if !ok {
		return
	}
	backend := promQuote(defaultBackendLabel(mem.Backend))
	if mem.Arena {
		writeHelpType(b, "trantor_gateway_device_weight_arena_reserved_bytes", "Device memory reserved by the bump-only weight arena. Its blocks are released only when every arena buffer dies, so growth across prompts means arena bytes are being consumed by weights that come and go.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_device_weight_arena_reserved_bytes{backend=\"%s\"} %d\n", backend, mem.ArenaReservedBytes)
		writeHelpType(b, "trantor_gateway_device_weight_arena_live_bytes", "Bytes of live weight buffers bound in the weight arena.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_device_weight_arena_live_bytes{backend=\"%s\"} %d\n", backend, mem.ArenaLiveBytes)
		writeHelpType(b, "trantor_gateway_device_weight_arena_peak_reserved_bytes", "High-water device memory the weight arena has reserved.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_device_weight_arena_peak_reserved_bytes{backend=\"%s\"} %d\n", backend, mem.ArenaPeakReservedBytes)
		writeHelpType(b, "trantor_gateway_device_weight_arena_memory_allocations_total", "Device memory allocations the weight arena has made.", "counter")
		fmt.Fprintf(b, "trantor_gateway_device_weight_arena_memory_allocations_total{backend=\"%s\"} %d\n", backend, mem.ArenaMemoryAllocations)
	}
	if mem.PagedWeights {
		writeHelpType(b, "trantor_gateway_device_paged_weight_page_ins_total", "Paged-weight (expert ring) device page-ins, split by whether the page reused an evicted device buffer or allocated fresh device memory.", "counter")
		fmt.Fprintf(b, "trantor_gateway_device_paged_weight_page_ins_total{backend=\"%s\",allocation=\"reused\"} %d\n", backend, mem.PagedWeightsReused)
		fmt.Fprintf(b, "trantor_gateway_device_paged_weight_page_ins_total{backend=\"%s\",allocation=\"fresh\"} %d\n", backend, mem.PagedWeightsFreshly)
	}
}

func writeV41RoutedDispatchMetrics(b *strings.Builder, phases *agent.V41PhaseLifetimeSnapshot) {
	if phases == nil || phases.Routed.Prefill.RoutedLayers+phases.Routed.Decode.RoutedLayers == 0 {
		return
	}
	writeHelpType(b, "trantor_gateway_v41_routed_dispatches_total", "Compute dispatches the V4.1 batched routed-expert layer recorded, by forward phase. Divide by trantor_gateway_v41_phase_tokens_total for routed dispatches per token.", "counter")
	for _, ph := range v41RoutedDispatchPhases(phases) {
		fmt.Fprintf(b, "trantor_gateway_v41_routed_dispatches_total{phase=\"%s\"} %d\n", ph.name, ph.snap.RoutedLayerDispatches)
	}
	writeHelpType(b, "trantor_gateway_v41_routed_layers_total", "V4.1 layers the batched routed-expert path handled, by forward phase and arm: id is one dispatch per stage over every pick, per_pick one dispatch per pick.", "counter")
	for _, ph := range v41RoutedDispatchPhases(phases) {
		fmt.Fprintf(b, "trantor_gateway_v41_routed_layers_total{phase=\"%s\",arm=\"id\"} %d\n", ph.name, ph.snap.RoutedIDLayers)
		fmt.Fprintf(b, "trantor_gateway_v41_routed_layers_total{phase=\"%s\",arm=\"per_pick\"} %d\n", ph.name, ph.snap.RoutedLayers-ph.snap.RoutedIDLayers)
	}
	if phases.Routed.Prefill.CPUMissExperts+phases.Routed.Decode.CPUMissExperts > 0 {
		writeHelpType(b, "trantor_gateway_v41_cpu_miss_experts_total", "V4.1 routed-expert ring misses the TRANTOR_EXPERT_CPU_MISS=exact arm computed on the host instead of uploading, by forward phase.", "counter")
		for _, ph := range v41RoutedDispatchPhases(phases) {
			fmt.Fprintf(b, "trantor_gateway_v41_cpu_miss_experts_total{phase=\"%s\"} %d\n", ph.name, ph.snap.CPUMissExperts)
		}
		writeHelpType(b, "trantor_gateway_v41_cpu_miss_streamed_total", "V4.1 routed-expert ring misses past the host arm's per-layer cap that still streamed to the device, by forward phase.", "counter")
		for _, ph := range v41RoutedDispatchPhases(phases) {
			fmt.Fprintf(b, "trantor_gateway_v41_cpu_miss_streamed_total{phase=\"%s\"} %d\n", ph.name, ph.snap.CPUMissStreamed)
		}
		writeHelpType(b, "trantor_gateway_v41_cpu_miss_seconds_total", "Wall time of the V4.1 host CPU-miss arm, by forward phase. Divide by trantor_gateway_v41_phase_tokens_total for host expert seconds per token.", "counter")
		for _, ph := range v41RoutedDispatchPhases(phases) {
			fmt.Fprintf(b, "trantor_gateway_v41_cpu_miss_seconds_total{phase=\"%s\"} %g\n", ph.name, float64(ph.snap.CPUMissNanos)/1e9)
		}
		writeHelpType(b, "trantor_gateway_v41_cpu_miss_join_wait_seconds_total", "Time V4.1 routed layers waited on the host CPU-miss arm after their device work finished, by forward phase.", "counter")
		for _, ph := range v41RoutedDispatchPhases(phases) {
			fmt.Fprintf(b, "trantor_gateway_v41_cpu_miss_join_wait_seconds_total{phase=\"%s\"} %g\n", ph.name, float64(ph.snap.CPUMissJoinWaitNanos)/1e9)
		}
	}
	writeHelpType(b, "trantor_gateway_v41_phase_tokens_total", "Tokens the V4.1 forward attributed to each phase over the model lifetime.", "counter")
	for _, ph := range v41RoutedDispatchPhases(phases) {
		fmt.Fprintf(b, "trantor_gateway_v41_phase_tokens_total{phase=\"%s\"} %d\n", ph.name, ph.snap.Tokens)
	}
}

func writeV41CohortExpertUnionMetrics(b *strings.Builder, snap model.V41CohortExpertUnionCounters) {
	var shared uint64
	for _, n := range snap.SharedRows {
		shared += n
	}
	if snap.Selected+snap.DeclinedOverlap+snap.DeclinedCapacity+snap.DeclinedAdmission+shared == 0 {
		return
	}
	writeHelpType(b, "trantor_v41_cohort_expert_union_total", "V4.1 decode-cohort expert-union decisions by outcome: selected ran the cross-lane union, declined_overlap fell back to per-lane fused experts because lanes shared too few rows, declined_capacity exceeded the row cap, declined_admission was any routed-cohort lease decline.", "counter")
	fmt.Fprintf(b, "trantor_v41_cohort_expert_union_total{outcome=\"selected\"} %d\n", snap.Selected)
	fmt.Fprintf(b, "trantor_v41_cohort_expert_union_total{outcome=\"declined_overlap\"} %d\n", snap.DeclinedOverlap)
	fmt.Fprintf(b, "trantor_v41_cohort_expert_union_total{outcome=\"declined_capacity\"} %d\n", snap.DeclinedCapacity)
	fmt.Fprintf(b, "trantor_v41_cohort_expert_union_total{outcome=\"declined_admission\"} %d\n", snap.DeclinedAdmission)
	writeHelpType(b, "trantor_v41_cohort_expert_union_shared_rows_total", "Built V4.1 cohort expert unions by how many flat routed rows the lanes shared (flat rows minus distinct experts).", "counter")
	for rows, n := range snap.SharedRows {
		fmt.Fprintf(b, "trantor_v41_cohort_expert_union_shared_rows_total{shared=\"%d\"} %d\n", rows, n)
	}
}

type v41RoutedDispatchPhase struct {
	name string
	snap agent.V41RoutedPhaseSnapshot
}

func v41RoutedDispatchPhases(phases *agent.V41PhaseLifetimeSnapshot) []v41RoutedDispatchPhase {
	return []v41RoutedDispatchPhase{{"prefill", phases.Routed.Prefill}, {"decode", phases.Routed.Decode}}
}

func (s *Server) writeMoEResidencyMetrics(b *strings.Builder) {
	if s == nil || s.planner == nil {
		return
	}
	reporter, ok := s.planner.(agent.MoEResidencyReporter)
	if !ok {
		return
	}
	l := reporter.MoEResidencyStats()
	if l.Requests == 0 {
		return // no request ever engaged a routed-expert ring: not measured, not "measured as zero"
	}
	writeHelpType(b, "trantor_gateway_moe_expert_staging_total", "Routed-expert weight stagings served by the local activated-expert ring, split by outcome. A refusal is a staging no budget could admit, which falls back to permanent residency and means the declared budget stopped bounding anything.", "counter")
	fmt.Fprintf(b, "trantor_gateway_moe_expert_staging_total{outcome=\"hit\"} %d\n", l.Hits)
	fmt.Fprintf(b, "trantor_gateway_moe_expert_staging_total{outcome=\"page_in\"} %d\n", l.PageIns)
	fmt.Fprintf(b, "trantor_gateway_moe_expert_staging_total{outcome=\"refused\"} %d\n", l.Refusals)
	writeHelpType(b, "trantor_gateway_moe_expert_evictions_total", "Routed-expert weights evicted from the local activated-expert ring to stay inside the declared budget.", "counter")
	fmt.Fprintf(b, "trantor_gateway_moe_expert_evictions_total %d\n", l.Evictions)
	writeHelpType(b, "trantor_gateway_moe_expert_page_in_bytes_total", "Device bytes moved by cold routed-expert page-ins. Divided by trantor_gateway_moe_residency_tokens_total this is the expert bytes each forwarded token cost, which is the number an expert budget is sized against.", "counter")
	fmt.Fprintf(b, "trantor_gateway_moe_expert_page_in_bytes_total %d\n", l.PageInBytes)
	writeHelpType(b, "trantor_gateway_moe_residency_requests_total", "Completed local requests that engaged a routed-expert ring.", "counter")
	fmt.Fprintf(b, "trantor_gateway_moe_residency_requests_total %d\n", l.Requests)
	writeHelpType(b, "trantor_gateway_moe_residency_tokens_total", "Tokens those requests actually forwarded through the model. Prompt tokens served from the prefix cache are excluded: they activated no expert, and counting them would make the byte rates read cheaper than they are.", "counter")
	fmt.Fprintf(b, "trantor_gateway_moe_residency_tokens_total %d\n", l.Tokens)
	writeHelpType(b, "trantor_gateway_moe_residency_reconciliation_failures_total", "Requests whose own residency report failed its internal identity checks. Should be 0 forever; any increase means the ring's accounting disagreed with itself and every series in this family is suspect.", "counter")
	fmt.Fprintf(b, "trantor_gateway_moe_residency_reconciliation_failures_total %d\n", l.ReconciliationFailures)
	writeHelpType(b, "trantor_gateway_moe_expert_budget_bytes", "Declared device-byte ceiling for resident routed experts, as most recently observed.", "gauge")
	fmt.Fprintf(b, "trantor_gateway_moe_expert_budget_bytes %d\n", l.BudgetBytes)
	writeHelpType(b, "trantor_gateway_moe_expert_peak_resident_bytes", "High-water resident routed-expert footprint across every request. Staying well under the budget means the surplus could be given back to KV.", "gauge")
	fmt.Fprintf(b, "trantor_gateway_moe_expert_peak_resident_bytes %d\n", l.PeakBytes)
	writeHelpType(b, "trantor_gateway_moe_expert_ring_bytes", "Activated-expert device ring bytes: kind=budget is the declared ceiling, kind=resident the routed-expert bytes still resident after the most recent request (non-zero only for a model-scoped ring that persists across requests).", "gauge")
	fmt.Fprintf(b, "trantor_gateway_moe_expert_ring_bytes{kind=\"budget\"} %d\n", l.BudgetBytes)
	fmt.Fprintf(b, "trantor_gateway_moe_expert_ring_bytes{kind=\"resident\"} %d\n", l.ResidentBytes)
	writeV41RoutedDispatchMetrics(b, l.V41Phases)
	writeV41CohortExpertUnionMetrics(b, model.V41CohortExpertUnionSnapshot())

	last := l.Last
	if last.Shape.Experts > 0 {
		writeHelpType(b, "trantor_gateway_moe_activated_fraction", "Fraction of the model's experts a single token routes to (k/E) — the gap between stored and activated bytes this ladder exists to exploit.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_moe_activated_fraction %s\n", promFloat(last.Shape.ActivatedFraction))
	}
	if basis := strings.TrimSpace(last.Placement.Basis); basis != "" && basis != "none" {
		writeHelpType(b, "trantor_gateway_moe_placement_drift", "Share of the most recent request's resident-expert plan that the request never routed to. This is a last-request gauge, not a cumulative counter: drift against a pin set does not sum across requests.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_moe_placement_drift{basis=\"%s\"} %s\n", promQuote(basis), promFloat(last.Placement.Drift))
		writeHelpType(b, "trantor_gateway_moe_placement_served_share", "Share of the most recent request's expert touches that the resident plan actually served — the complement of drift. Last-request gauge.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_moe_placement_served_share{basis=\"%s\"} %s\n", promQuote(basis), promFloat(last.Placement.Coverage))
	}
	if last.Shared != nil && last.Shared.Agents > 0 {
		writeHelpType(b, "trantor_gateway_moe_shared_ring_agents", "Sessions attached to the shared activated-expert ring during the most recent request. Last-request gauge.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_moe_shared_ring_agents %d\n", last.Shared.Agents)
		writeHelpType(b, "trantor_gateway_moe_agents_per_page_in", "Sessions served by the average cold page-in under the shared ring. At 1.0 every page-in served only the agent that paid for it, which is N private rings wearing one name. Last-request gauge.", "gauge")
		fmt.Fprintf(b, "trantor_gateway_moe_agents_per_page_in %s\n", promFloat(last.Rates.AgentsPerPageIn))
	}
}

func (s *Server) writeInKernelPressureTrimMetrics(b *strings.Builder) {
	if s == nil || s.planner == nil {
		return
	}
	reporter, ok := s.planner.(agent.InKernelMemoryPressureTrimReporter)
	if !ok {
		return
	}
	st := reporter.InKernelMemoryPressureTrimStats()
	if len(st.Rows) == 0 {
		return
	}
	backend := defaultBackendLabel(st.Backend)
	writeHelpType(b, "trantor_gateway_in_kernel_memory_pressure_trim_total", "Idle-pool trims attempted before local in-kernel decode when a known request memory plan is refused or close to the headroom-adjusted budget. resolved means a capacity-precheck refusal fit after trimming.", "counter")
	for _, row := range st.Rows {
		scope := modelLoadScope(row.Scope)
		class := oomClassLabel(row.Class)
		reason := pressureTrimReasonLabel(row.Reason)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_total{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",outcome=\"attempted\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.Attempts)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_total{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",outcome=\"trimmed\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.Trimmed)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_total{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",outcome=\"no_hooks\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.NoHooks)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_total{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",outcome=\"resolved\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.Resolved)
	}
	writeHelpType(b, "trantor_gateway_in_kernel_memory_pressure_trim_last_bytes", "Most recent request memory pressure trim sizing by backend, scope, class, and reason. kind=margin may be negative for a refused precheck.", "gauge")
	for _, row := range st.Rows {
		scope := modelLoadScope(row.Scope)
		class := oomClassLabel(row.Class)
		reason := pressureTrimReasonLabel(row.Reason)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_last_bytes{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",kind=\"want\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.LastWantBytes)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_last_bytes{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",kind=\"budget\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.LastBudgetBytes)
		fmt.Fprintf(b, "trantor_gateway_in_kernel_memory_pressure_trim_last_bytes{backend=\"%s\",scope=\"%s\",class=\"%s\",reason=\"%s\",kind=\"margin\"} %d\n",
			promQuote(backend), promQuote(scope), promQuote(class), promQuote(reason), row.LastMarginBytes)
	}
}

func pressureTrimReasonLabel(reason string) string {
	reason = strings.TrimSpace(reason)
	switch reason {
	case "capacity_precheck", "low_margin":
		return reason
	case "":
		return "unknown"
	default:
		return "other"
	}
}

func requestMemoryPlanByClassScopeDType(plan []agent.RequestMemoryDemand) []agent.RequestMemoryDemand {
	type key struct {
		class string
		scope string
		dtype string
	}
	by := map[key]int64{}
	for _, row := range plan {
		if row.Bytes <= 0 {
			continue
		}
		k := key{class: modelLoadClass(row.Class), scope: modelLoadScope(row.Scope), dtype: modelLoadDType(row.DType)}
		by[k] += row.Bytes
	}
	out := make([]agent.RequestMemoryDemand, 0, len(by))
	for k, bytes := range by {
		out = append(out, agent.RequestMemoryDemand{Class: k.class, Scope: k.scope, DType: k.dtype, Bytes: bytes})
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Scope != out[j].Scope {
			return out[i].Scope < out[j].Scope
		}
		if out[i].Class != out[j].Class {
			return out[i].Class < out[j].Class
		}
		return out[i].DType < out[j].DType
	})
	return out
}

func sortedRequestMemoryCapacities(in []agent.RequestMemoryCapacity) []agent.RequestMemoryCapacity {
	out := append([]agent.RequestMemoryCapacity(nil), in...)
	sort.SliceStable(out, func(i, j int) bool { return modelLoadScope(out[i].Scope) < modelLoadScope(out[j].Scope) })
	return out
}

func writeVDSOMetrics(b *strings.Builder) {
	lookups, hits, fills, hitRate := vdso.Default.Stats()
	writeHelpType(b, "trantor_vdso_lookups_total", "vDSO fast-path lookups attempted (tier-1/2/3 consulted).", "counter")
	fmt.Fprintf(b, "trantor_vdso_lookups_total %d\n", lookups)
	writeHelpType(b, "trantor_vdso_hits_total", "vDSO fast-path lookups served locally (a hit at any tier).", "counter")
	fmt.Fprintf(b, "trantor_vdso_hits_total %d\n", hits)
	writeHelpType(b, "trantor_vdso_hit_rate", "vDSO lookup hit rate (hits/lookups) from the live vdso.Default stats API.", "gauge")
	fmt.Fprintf(b, "trantor_vdso_hit_rate %s\n", promFloat(hitRate))
	writeHelpType(b, "trantor_vdso_cache_fills_total", "vDSO tier-2 cache entries filled since start (cumulative; the vDSO exports no live occupancy).", "counter")
	fmt.Fprintf(b, "trantor_vdso_cache_fills_total %d\n", fills)
	writeHelpType(b, "trantor_vdso_invalidations_total", "Write-shaped completions that stranded cached reads (the vDSO exports no per-entry LRU-eviction counter; this is the nearest invalidation signal).", "counter")
	fmt.Fprintf(b, "trantor_vdso_invalidations_total %d\n", vdso.Default.Mutations())

	writeHelpType(b, "trantor_vdso_misses_total", "vDSO fast-path lookups that returned no local answer, by reason (DESTRUCTIVE: write-shaped tool, never cacheable; MISSING_HINTS: no readOnly/idempotent hint; RESOURCE_MISNAMED: read cannot name its entity; WITNESS_REVOKED: entry's external witness was refuted; NOT_CACHED: cacheable but unfilled or epoch-stranded).", "counter")
	misses := vdso.Default.MissReasons()
	for _, r := range maputil.SortedKeys(misses) {
		fmt.Fprintf(b, "trantor_vdso_misses_total{reason=\"%s\"} %d\n", promQuote(r), misses[r])
	}

	writeHelpType(b, "trantor_vdso_cachemeta_emit_dropped_total", "cachemeta cache-event emissions dropped because the tier-2 key failed to parse (FromVDSOKey error), by reason.", "counter")
	fmt.Fprintf(b, "trantor_vdso_cachemeta_emit_dropped_total{reason=\"key_parse\"} %d\n", vdso.Default.EmitDropped())
}

func writeBlobMetrics(b *strings.Builder) {
	puts, dedupHits, resolves := blob.Default.Stats()
	residentBlobs, residentBytes, evicted := blob.Default.Resident()

	writeCounter(b, "trantor_blob_puts_total", "Payloads stored into the content-addressed blob store (CAS puts; small inline payloads never reach the store and are not counted).", puts)
	writeCounter(b, "trantor_blob_dedup_hits_total", "CAS puts whose digest was already resident — content-addressed dedup, the byte stored once and shared by the vDSO cache and the context-MMU.", dedupHits)
	writeCounter(b, "trantor_blob_resolves_total", "Blob materializations (Resolve) served from the CAS.", resolves)
	writeHelpType(b, "trantor_blob_resident_blobs", "Distinct blobs currently resident in the shared CAS.", "gauge")
	fmt.Fprintf(b, "trantor_blob_resident_blobs %d\n", residentBlobs)
	writeHelpType(b, "trantor_blob_resident_bytes", "Total bytes currently resident in the shared CAS (the live footprint a leak/pressure alarm watches).", "gauge")
	fmt.Fprintf(b, "trantor_blob_resident_bytes %d\n", residentBytes)
	writeCounter(b, "trantor_blob_evicted_total", "Digests dropped by the CAS byte bound (only ever UNPINNED transient payloads; a rising count is real working pressure or a leak the bound is absorbing).", evicted)
	writeHelpType(b, "trantor_blob_max_bytes", "Configured resident-footprint ceiling for the CAS in bytes (0 = unbounded).", "gauge")
	fmt.Fprintf(b, "trantor_blob_max_bytes %d\n", blob.Default.MaxBytes())
	writeHelpType(b, "trantor_blob_dedup_ratio", "Fraction of CAS puts served by content dedup (dedup_hits/puts; 0 when nothing has been put).", "gauge")
	ratio := 0.0
	if puts > 0 {
		ratio = float64(dedupHits) / float64(puts)
	}
	fmt.Fprintf(b, "trantor_blob_dedup_ratio %s\n", promFloat(ratio))
}

func writeKVPrefixMetrics(b *strings.Builder) {
	s := cacheobs.Default.Snapshot()
	writeHelpType(b, "trantor_gateway_kv_prefix_tier_accesses_rejected_total",
		"Invalid KV-prefix tier observations rejected before attribution because a tier, operation, outcome, or backend fell outside its closed vocabulary.", "counter")
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_tier_accesses_rejected_total %d\n", s.RejectedTierAccesses)
	writeCounter(b, "trantor_gateway_kv_prefix_turns_total",
		"In-kernel model turns observed for KV-prefix reuse (the planner reported a prompt-token count).", int64(s.Turns))
	writeCounter(b, "trantor_gateway_kv_prefix_prompt_tokens_total",
		"Prompt (prefill) tokens summed across in-kernel turns — the denominator of the realized cache-hit.", int64(s.PromptTokens))
	writeCounter(b, "trantor_gateway_kv_prefix_reused_tokens_total",
		"Prompt tokens served from the cached KV prefix (the RadixAttention match) across in-kernel turns — the prefill work the kernel did NOT redo. Distinct from the provider's cache_read (trantor_gateway_inference_cached_prompt_tokens_total).", int64(s.ReusedTokens))
	writeHelpType(b, "trantor_gateway_kv_prefix_turns_by_regime_total",
		"In-kernel turns by reuse regime — the live cliff distribution. frozen: reuse >= 0.90 (the append-only ceiling); partial: 0.10-0.90; cold: < 0.10 (a cold first prefill, or a head-mutated / fanned-out turn that left the frozen single-linear regime — see docs/explainers/frozen-trajectory-cache-cliff.md).", "counter")
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_turns_by_regime_total{regime=\"frozen\"} %d\n", s.FrozenTurns)
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_turns_by_regime_total{regime=\"partial\"} %d\n", s.PartialTurns)
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_turns_by_regime_total{regime=\"cold\"} %d\n", s.ColdTurns)
	writeHelpType(b, "trantor_gateway_kv_prefix_reuse_ratio",
		"Realized in-kernel KV-prefix cache-hit: reused / prompt tokens across served turns (0 until the first turn). A single append-only agent climbs toward ~1 (the frozen ceiling); flexibility, cold fan-out, or a divergent prefix drives it down — the frozen-trajectory cache cliff, measured live.", "gauge")
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_reuse_ratio %s\n", promFloat(s.ReuseRatio))
	src := cacheobs.Default.SourceSnapshot()
	writeHelpType(b, "trantor_gateway_kv_prefix_prompt_tokens_by_source_total",
		"In-kernel prompt tokens by PROVENANCE (#3896). source=\"local_compute\": recomputed here (a miss); source=\"local_cache_hit\": served from a locally-resident KV prefix (the RadixAttention match); source=\"external_kv_transfer\": pulled across the fabric from the external / disaggregated KV tier. Sums to the by-source prompt tokens; external_kv_transfer is 0 until a remote tier feeds the planner. Orthogonal to trantor_gateway_kv_prefix_reused_tokens_total (which splits by depth, not source).", "counter")
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_prompt_tokens_by_source_total{source=\"local_compute\"} %d\n", src.LocalComputeTokens)
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_prompt_tokens_by_source_total{source=\"local_cache_hit\"} %d\n", src.LocalHitTokens)
	fmt.Fprintf(b, "trantor_gateway_kv_prefix_prompt_tokens_by_source_total{source=\"external_kv_transfer\"} %d\n", src.ExternalTransferTokens)
}

func writeCacheAttributionMetrics(b *strings.Builder, s MechanismSavings) {
	writeHelpType(b, "trantor_cache_saved_by_owner", "Cache-like token-equivalent saving by owner. owner=\"provider\" is OBSERVED provider prompt-cache net (read rebate minus write premium); owner=\"trantor\" is WITNESSED trantor-authored token savings (compaction shed + in-kernel KV-prefix reuse).", "gauge")
	fmt.Fprintf(b, "trantor_cache_saved_by_owner{owner=\"provider\"} %s\n", promFloat(s.ProviderTokenEquiv()))
	fmt.Fprintf(b, "trantor_cache_saved_by_owner{owner=\"trantor\"} %s\n", promFloat(s.FakTokenEquiv()))

	writeHelpType(b, "trantor_cache_saved_by_mechanism", "Cache-like token-equivalent saving by owner/mechanism. provider_prompt_cache_write_premium is negative when cache writes have not yet been repaid; trantor_vdso is not included here because its current witness is avoided calls, emitted separately.", "gauge")
	fmt.Fprintf(b, "trantor_cache_saved_by_mechanism{owner=\"provider\",mechanism=\"provider_prompt_cache_read\"} %s\n", promFloat(s.ProviderPromptCacheReadTokenEquiv))
	fmt.Fprintf(b, "trantor_cache_saved_by_mechanism{owner=\"provider\",mechanism=\"provider_prompt_cache_write_premium\"} %s\n", promFloat(s.ProviderPromptCacheWritePremiumTokenEquiv))
	fmt.Fprintf(b, "trantor_cache_saved_by_mechanism{owner=\"trantor\",mechanism=\"compaction_shed\"} %d\n", s.FakCompactionShedTokens)
	fmt.Fprintf(b, "trantor_cache_saved_by_mechanism{owner=\"trantor\",mechanism=\"kv_prefix_reuse\"} %d\n", s.FakKVPrefixReusedTokens)

	writeHelpType(b, "trantor_cache_saved_token_equiv_by_owner", "Cache-like token-equivalent saving by owner. owner=\"provider\" is OBSERVED provider prompt-cache net (read rebate minus write premium); owner=\"trantor\" is WITNESSED trantor-authored token savings (compaction shed + in-kernel KV-prefix reuse).", "gauge")
	fmt.Fprintf(b, "trantor_cache_saved_token_equiv_by_owner{owner=\"provider\"} %s\n", promFloat(s.ProviderTokenEquiv()))
	fmt.Fprintf(b, "trantor_cache_saved_token_equiv_by_owner{owner=\"trantor\"} %s\n", promFloat(s.FakTokenEquiv()))

	writeHelpType(b, "trantor_cache_saved_token_equiv_by_mechanism", "Cache-like token-equivalent saving by mechanism. provider_prompt_cache_write_premium is negative when cache writes have not yet been repaid; trantor_vdso is not included here because its current witness is avoided calls, emitted separately.", "gauge")
	fmt.Fprintf(b, "trantor_cache_saved_token_equiv_by_mechanism{owner=\"provider\",mechanism=\"provider_prompt_cache_read\"} %s\n", promFloat(s.ProviderPromptCacheReadTokenEquiv))
	fmt.Fprintf(b, "trantor_cache_saved_token_equiv_by_mechanism{owner=\"provider\",mechanism=\"provider_prompt_cache_write_premium\"} %s\n", promFloat(s.ProviderPromptCacheWritePremiumTokenEquiv))
	fmt.Fprintf(b, "trantor_cache_saved_token_equiv_by_mechanism{owner=\"trantor\",mechanism=\"compaction_shed\"} %d\n", s.FakCompactionShedTokens)
	fmt.Fprintf(b, "trantor_cache_saved_token_equiv_by_mechanism{owner=\"trantor\",mechanism=\"kv_prefix_reuse\"} %d\n", s.FakKVPrefixReusedTokens)

	writeHelpType(b, "trantor_cache_avoided_calls_by_mechanism_total", "Cache-like avoided engine calls by trantor-authored mechanism. VDSO is counted here, not in token-equivalent gauges, because the live witness is skipped calls rather than prompt tokens.", "counter")
	fmt.Fprintf(b, "trantor_cache_avoided_calls_by_mechanism_total{owner=\"trantor\",mechanism=\"vdso\"} %d\n", s.FakVDSOAvoidedCalls)
}

const kvStatsCacheTTL = 2 * time.Second
