package enginekit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

type bundleRunnerStatusWithHistory struct {
	BundleRunnerStatus
	History    []BundleReceipt `json:"history"`
	ChainValid bool            `json:"chain_valid"`
}

func bundleStatusPayload(br *BundleRunner, includeHistory bool) any {
	status := br.Status()
	if !includeHistory {
		return status
	}
	hist := br.History()
	if hist == nil {
		hist = []BundleReceipt{}
	}
	return bundleRunnerStatusWithHistory{
		BundleRunnerStatus: status,
		History:            hist,
		ChainValid:         VerifyReceiptChain(hist) == nil,
	}
}

func mcpToolDefinitionsForRunner(r *Runner) []mcpToolDefinition {
	tools := mcpToolDefinitions()
	if r == nil || r.BundleRunner() == nil {
		return tools
	}
	return append(tools, bundleMCPToolDefinitions()...)
}

func bundleMCPToolDefinitions() []mcpToolDefinition {
	return []mcpToolDefinition{
		{
			Name:        "engine_hotreload_bundle",
			Description: "Atomically verify PTX ABI, cyber floors, parity/KL, and probe latency to hot-reload a multi-op kernel bundle.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"bundle_path": map[string]any{
						"type":        "string",
						"description": "Path to a KernelBundle JSON manifest file on disk.",
					},
					"bundle": map[string]any{
						"type":        "object",
						"description": "Nested KernelBundle manifest object.",
					},
					"schema": map[string]any{
						"type":        "string",
						"description": "KernelBundle schema identifier.",
					},
					"id": map[string]any{
						"type":        "string",
						"description": "Kernel bundle identifier.",
					},
					"version": map[string]any{
						"type":        "string",
						"description": "Bundle version string.",
					},
					"description": map[string]any{
						"type":        "string",
						"description": "Human-readable bundle description.",
					},
					"ops": map[string]any{
						"type":        "array",
						"description": "Kernel bundle slot operations.",
						"items": map[string]any{
							"type": "object",
						},
					},
					"max_logit_kl": map[string]any{
						"type":        "number",
						"description": "Maximum allowed logit KL divergence in nats.",
					},
					"max_abs_diff": map[string]any{
						"type":        "number",
						"description": "Maximum allowed absolute output diff.",
					},
					"max_probe_latency_ratio": map[string]any{
						"type":        "number",
						"description": "Maximum allowed candidate-to-baseline probe latency ratio.",
					},
					"verify_ptx_abi": map[string]any{
						"type":        "boolean",
						"description": "Verify PTX entry parameter ABI and reject forbidden CDP symbols.",
					},
					"canary": map[string]any{
						"type":        "object",
						"description": "Post-reload live canary watchdog configuration.",
					},
					"cyber": map[string]any{
						"type":        "object",
						"description": "Optional cyber policy overrides enforced against locked floors.",
					},
					"dry_run": map[string]any{
						"type":        "boolean",
						"description": "Verify and probe without activating or mutating receipt history.",
					},
				},
				"required": []string{},
			},
		},
		{
			Name:        "engine_rollback_instant",
			Description: "Perform an O(1) warm rollback of the active kernel bundle to a prior generation.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"generation": map[string]any{
						"type":        "integer",
						"description": "Target warm generation to restore (0 or omitted restores the immediate previous generation).",
					},
					"reason": map[string]any{
						"type":        "string",
						"description": "Optional rollback reason recorded in the bundle receipt.",
					},
				},
				"required": []string{},
			},
		},
		{
			Name:        "engine_bundle_status",
			Description: "Return active kernel bundle generation, warm pool depth, canary watchdog state, and optional receipt history.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"include_history": map[string]any{
						"type":        "boolean",
						"description": "Include hash-chained bundle receipts and receipt chain verification status.",
					},
				},
				"required": []string{},
			},
		},
		{
			Name:        "engine_autotune_bundle",
			Description: "Evaluate candidate kernel bundles within a time budget and optionally commit the fastest verified winner.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"candidates": map[string]any{
						"type":        "array",
						"description": "Candidate bundles to evaluate.",
						"items": map[string]any{
							"type": "object",
						},
					},
					"max_iterations": map[string]any{
						"type":        "integer",
						"description": "Maximum number of candidate evaluations.",
					},
					"budget_ms": map[string]any{
						"type":        "integer",
						"description": "Total evaluation budget in milliseconds.",
					},
					"min_improvement_pct": map[string]any{
						"type":        "number",
						"description": "Minimum percentage latency improvement over baseline required to win.",
					},
					"stop_on_first_win": map[string]any{
						"type":        "boolean",
						"description": "Stop immediately once the first eligible winning candidate is found.",
					},
					"commit_best": map[string]any{
						"type":        "boolean",
						"description": "Commit the winning bundle live after search completes.",
					},
					"continue_on_error": map[string]any{
						"type":        "boolean",
						"description": "Continue evaluating remaining candidates if a candidate returns an error.",
					},
					"dry_run": map[string]any{
						"type":        "boolean",
						"description": "Evaluate candidates without committing the winning bundle.",
					},
				},
				"required": []string{"candidates"},
			},
		},
	}
}

func isBundleMCPTool(name string) bool {
	switch name {
	case "engine_hotreload_bundle", "engine_rollback_instant", "engine_bundle_status", "engine_autotune_bundle":
		return true
	default:
		return false
	}
}

func decodeBundleReloadMCPArgs(rawArgs json.RawMessage) (KernelBundle, error) {
	var env struct {
		BundlePath string        `json:"bundle_path"`
		Bundle     *KernelBundle `json:"bundle"`
		DryRun     *bool         `json:"dry_run"`
	}
	if len(rawArgs) > 0 && string(rawArgs) != "null" {
		if err := json.Unmarshal(rawArgs, &env); err != nil {
			return KernelBundle{}, fmt.Errorf("invalid arguments: %w", err)
		}
	}
	bundlePath := strings.TrimSpace(env.BundlePath)
	if bundlePath != "" && env.Bundle != nil {
		return KernelBundle{}, errors.New("specify either bundle_path or bundle, not both")
	}

	var bundle KernelBundle
	switch {
	case bundlePath != "":
		loaded, err := LoadKernelBundleFile(bundlePath)
		if err != nil {
			return KernelBundle{}, err
		}
		bundle = loaded
		if env.DryRun != nil {
			bundle.DryRun = *env.DryRun
		}
	case env.Bundle != nil:
		bundle = *env.Bundle
		if env.DryRun != nil {
			bundle.DryRun = *env.DryRun
		}
	default:
		if len(rawArgs) > 0 && string(rawArgs) != "null" {
			if err := json.Unmarshal(rawArgs, &bundle); err != nil {
				return KernelBundle{}, fmt.Errorf("invalid arguments: %w", err)
			}
		}
	}
	if strings.TrimSpace(bundle.Schema) == "" {
		bundle.Schema = KernelBundleSchema
	}
	return bundle, nil
}

func handleBundleMCPToolCall(req *http.Request, r *Runner, name string, rawArgs json.RawMessage) (any, bool, *mcpRPCError) {
	if !isBundleMCPTool(name) {
		return nil, false, nil
	}
	if r == nil || r.BundleRunner() == nil {
		return buildMCPToolResult(map[string]any{"error": "bundle runner is not attached"}, true), true, nil
	}
	br := r.BundleRunner()
	ctx := context.Background()
	if req != nil {
		ctx = req.Context()
	}

	switch name {
	case "engine_hotreload_bundle":
		bundle, err := decodeBundleReloadMCPArgs(rawArgs)
		if err != nil {
			return buildMCPToolResult(map[string]any{"error": err.Error()}, true), true, nil
		}
		receipt, err := br.HotReloadBundle(ctx, bundle)
		if err != nil {
			if receipt.Status != "" {
				return buildMCPToolResult(receipt, true), true, nil
			}
			return buildMCPToolResult(map[string]any{"error": err.Error()}, true), true, nil
		}
		isErr := receipt.Status == HotReloadRejected || receipt.Status == HotReloadRolledBack
		return buildMCPToolResult(receipt, isErr), true, nil

	case "engine_rollback_instant":
		var args struct {
			Generation int64  `json:"generation"`
			Reason     string `json:"reason"`
		}
		if len(rawArgs) > 0 && string(rawArgs) != "null" {
			if err := json.Unmarshal(rawArgs, &args); err != nil {
				return buildMCPToolResult(map[string]any{"error": fmt.Sprintf("invalid arguments: %v", err)}, true), true, nil
			}
		}
		if args.Generation < 0 {
			return buildMCPToolResult(map[string]any{"error": "generation must be non-negative"}, true), true, nil
		}
		receipt, err := br.RollbackInstant(ctx, uint64(args.Generation), args.Reason)
		if err != nil {
			return buildMCPToolResult(map[string]any{"error": err.Error()}, true), true, nil
		}
		return buildMCPToolResult(receipt, false), true, nil

	case "engine_bundle_status":
		var args struct {
			IncludeHistory bool `json:"include_history"`
		}
		if len(rawArgs) > 0 && string(rawArgs) != "null" {
			if err := json.Unmarshal(rawArgs, &args); err != nil {
				return buildMCPToolResult(map[string]any{"error": fmt.Sprintf("invalid arguments: %v", err)}, true), true, nil
			}
		}
		return buildMCPToolResult(bundleStatusPayload(br, args.IncludeHistory), false), true, nil

	case "engine_autotune_bundle":
		var cfg AutotuneConfig
		if len(rawArgs) > 0 && string(rawArgs) != "null" {
			if err := json.Unmarshal(rawArgs, &cfg); err != nil {
				return buildMCPToolResult(map[string]any{"error": fmt.Sprintf("invalid arguments: %v", err)}, true), true, nil
			}
		}
		report, err := RunKernelAutotune(ctx, br, cfg)
		if err != nil {
			payload := map[string]any{"error": err.Error()}
			if len(report.Trials) > 0 {
				payload["report"] = report
			}
			return buildMCPToolResult(payload, true), true, nil
		}
		return buildMCPToolResult(report, false), true, nil
	}

	return nil, false, nil
}
