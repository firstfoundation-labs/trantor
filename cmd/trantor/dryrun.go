package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/internal/hfhub"
	"firstfoundation.si/trantor/internal/macfit"
	"firstfoundation.si/trantor/internal/model"
	"firstfoundation.si/trantor/internal/modelreg"
)

const (
	maxDryRunSingleNodeGPUs = 8
	serveDryRunSchema       = "trantor-serve-dry-run/1"
	serveProfileSchema      = "trantor-serve-plan/1"
)

// Test seams for deterministic dry-run planning without mutating host hardware.
var (
	dryRunGOOS             = func() string { return runtime.GOOS }
	dryRunGOARCH           = func() string { return runtime.GOARCH }
	dryRunDetectGPUStats   = compute.SystemGPUStats
	dryRunDetectHostMemory = compute.HostSystemMemoryInfo
	dryRunInkling2Servable = func() error { return model.RefuseInkling2LoopBackend("metal") }
)

type dryRunConfig struct {
	Command         string
	Addr            string
	Backend         string
	Posture         string
	JSON            bool
	MemoryGiB       float64
	ModelOverride   string
	ContextOverride uint64
	KVPrecision     string
}

type memoryProbeReport struct {
	Mode             string            `json:"mode"`
	Platform         string            `json:"platform"`
	HostTotalBytes   uint64            `json:"host_total_bytes,omitempty"`
	HostFreeBytes    uint64            `json:"host_free_bytes,omitempty"`
	HostMemoryKnown  bool              `json:"host_memory_known"`
	GPUCount         int               `json:"gpu_count"`
	GPUDetectedCount int               `json:"gpu_detected_count,omitempty"`
	GPUClampedFrom   int               `json:"gpu_clamped_from,omitempty"`
	TotalVRAMBytes   uint64            `json:"total_vram_bytes,omitempty"`
	UsedVRAMBytes    uint64            `json:"used_vram_bytes,omitempty"`
	FreeVRAMBytes    uint64            `json:"free_vram_bytes,omitempty"`
	Devices          []compute.GPUStat `json:"devices,omitempty"`
	UnifiedMemory    bool              `json:"unified_memory,omitempty"`
	EffectiveBytes   uint64            `json:"effective_bytes"`
	BudgetSource     string            `json:"budget_source"`
	OverrideSource   string            `json:"override_source,omitempty"`
	ProbeErr         error             `json:"-"`
}

type serveDryRunReport struct {
	Schema            string                `json:"schema"`
	Command           string                `json:"command"`
	DryRun            bool                  `json:"dry_run"`
	Downloads         bool                  `json:"downloads"`
	Addr              string                `json:"addr"`
	Backend           string                `json:"backend"`
	Registered        []string              `json:"registered_backends"`
	Posture           string                `json:"posture"`
	MemoryProbe       memoryProbeReport     `json:"memory_probe"`
	Plan              macfit.TurnkeyProfile `json:"plan"`
	ModelRef          string                `json:"model_ref"`
	ResolvedURI       string                `json:"resolved_uri,omitempty"`
	ArtifactOnDisk    bool                  `json:"artifact_on_disk"`
	ArtifactLocalPath string                `json:"artifact_local_path,omitempty"`
}

func lookupDryRunEnv(primary, legacy string) (string, string) {
	if val := strings.TrimSpace(os.Getenv(primary)); val != "" {
		return val, primary
	}
	if val := strings.TrimSpace(os.Getenv(legacy)); val != "" {
		return val, legacy
	}
	return "", ""
}

func probeMemoryTopology(memoryGiB float64) memoryProbeReport {
	goos := dryRunGOOS()
	goarch := dryRunGOARCH()
	rep := memoryProbeReport{
		Platform:      fmt.Sprintf("%s/%s", goos, goarch),
		UnifiedMemory: goos == "darwin" && goarch == "arm64",
	}

	if hostTotal, hostFree, known := dryRunDetectHostMemory(); known && hostTotal > 0 {
		rep.HostMemoryKnown = true
		rep.HostTotalBytes = uint64(hostTotal)
		if hostFree > 0 {
			rep.HostFreeBytes = min(uint64(hostFree), rep.HostTotalBytes)
		}
	}

	if stats, ok := dryRunDetectGPUStats(); ok && len(stats) > 0 {
		valid := make([]compute.GPUStat, 0, len(stats))
		for _, st := range stats {
			if st.VRAMTotalBytes > 0 {
				valid = append(valid, st)
			}
		}
		if len(valid) > 0 {
			rep.GPUDetectedCount = len(valid)
			if len(valid) > maxDryRunSingleNodeGPUs {
				rep.GPUClampedFrom = len(valid)
				valid = valid[:maxDryRunSingleNodeGPUs]
			}
			if used, total, _, aggOK := compute.AggregateGPUStats(valid); aggOK && total > 0 {
				rep.GPUCount = len(valid)
				rep.Devices = valid
				rep.TotalVRAMBytes = total
				rep.UsedVRAMBytes = used
				if total > used {
					rep.FreeVRAMBytes = total - used
				}
			}
		}
	}

	switch {
	case rep.UnifiedMemory:
		rep.Mode = "apple-silicon-uma"
	case rep.GPUCount > 0:
		rep.Mode = "single-node-gpu"
	default:
		rep.Mode = "host-ram"
	}

	if memoryGiB > 0 {
		rep.EffectiveBytes = uint64(memoryGiB * float64(macfit.GiB))
		rep.BudgetSource = "flag:--memory-gib"
		rep.OverrideSource = "flag:--memory-gib"
		return rep
	}

	if val, key := lookupDryRunEnv("TRANTOR_UP_MEMORY_BYTES", "TRANTOR_UP_MEMORY_BYTES"); val != "" {
		n, err := strconv.ParseUint(val, 10, 64)
		if err != nil || n == 0 {
			rep.ProbeErr = fmt.Errorf("invalid %s value %q: want positive integer bytes", key, val)
			return rep
		}
		rep.EffectiveBytes = n
		rep.BudgetSource = "env:" + key
		rep.OverrideSource = "env:" + key
		return rep
	}

	if rep.Mode == "single-node-gpu" && rep.TotalVRAMBytes > 0 {
		rep.EffectiveBytes = rep.TotalVRAMBytes
		rep.BudgetSource = "gpu-vram"
		return rep
	}

	if rep.HostMemoryKnown && rep.HostTotalBytes > 0 {
		rep.EffectiveBytes = rep.HostTotalBytes
		if rep.UnifiedMemory {
			rep.BudgetSource = "apple-silicon-uma"
		} else {
			rep.BudgetSource = "host-ram"
		}
		return rep
	}

	rep.ProbeErr = errors.New("cannot determine memory capacity; pass --memory-gib <GiB>")
	return rep
}

func resolveDryRunKVPrecision(flagValue string) (model.KVPrecision, error) {
	raw := strings.TrimSpace(flagValue)
	if raw == "" {
		raw, _ = lookupDryRunEnv("TRANTOR_UP_KV_PRECISION", "TRANTOR_UP_KV_PRECISION")
	}
	if raw == "" {
		return model.KVPrecisionFP16, nil
	}
	return model.ParseKVPrecision(raw)
}

func resolveDryRunModelRef(ref string) string {
	trimmed := strings.TrimSpace(ref)
	if trimmed == "" {
		return "qwen38:27b-q4_k_m"
	}
	if hfhub.IsURI(trimmed) {
		return trimmed
	}
	if _, err := os.Stat(trimmed); err == nil {
		return trimmed
	}
	switch strings.ToLower(trimmed) {
	case "70b", "qwen3.8-70b-q4_k_m", "qwen3.8-70b", "qwen38-70b", "qwen38:70b", "qwen38:70b-q4_k_m":
		return "qwen38:70b-q4_k_m"
	case "27b", "qwen3.8-27b-q4_k_m", "qwen3.8-27b", "qwen38-27b", "qwen38:27b", "qwen38:27b-q4_k_m":
		return "qwen38:27b-q4_k_m"
	case "7b", "qwen3.8-7b-q4_k_m", "qwen3.8-7b":
		return "qwen3.8-7b-q4_k_m"
	case "3b", "qwen3.8-3b-q4_k_m", "qwen3.8-3b":
		return "qwen3.8-3b-q4_k_m"
	case "inkling2-mini", "inkling-2-mini", "inkling":
		return "inkling2-mini"
	}
	return trimmed
}

func lookupDryRunModelTier(override string) (macfit.ModelTier, bool) {
	if tier, ok := macfit.LookupModelTier(override); ok {
		return tier, true
	}
	switch resolveDryRunModelRef(override) {
	case "qwen38:3b-q4_k_m":
		return macfit.LookupModelTier("3B")
	case "qwen38:7b-q4_k_m":
		return macfit.LookupModelTier("7B")
	case "qwen38:27b-q4_k_m":
		return macfit.LookupModelTier("27B")
	case "qwen38:70b-q4_k_m":
		return macfit.LookupModelTier("70B")
	case "inkling2-mini":
		return macfit.LookupModelTier("inkling2-mini")
	default:
		return macfit.ModelTier{}, false
	}
}

func probeDryRunLocalArtifact(resolvedURI string) (bool, string) {
	if resolvedURI == "" {
		return false, ""
	}
	if hfhub.IsURI(resolvedURI) {
		parsed, err := hfhub.ParseURI(resolvedURI)
		if err != nil || parsed.File == "" {
			return false, ""
		}
		p := hfhub.NewClient().CachePath(parsed)
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() && fi.Size() > 0 {
			return true, p
		}
		if local, ok := modelreg.LocalMacDefaultArtifact(resolvedURI); ok {
			if fi, err := os.Stat(local); err == nil && !fi.IsDir() && fi.Size() > 0 {
				return true, local
			}
		}
		base := filepath.Base(parsed.File)
		pin, pinned := modelreg.PinnedArtifact(resolvedURI)
		sizeMatchesPin := func(fi os.FileInfo) bool {
			return !pinned || pin.Bytes <= 0 || fi.Size() == pin.Bytes
		}
		modelsDir := strings.TrimSpace(os.Getenv("TRANTOR_MODELS_DIR"))
		if modelsDir == "" {
			modelsDir = strings.TrimSpace(os.Getenv("TRANTOR_MODELS_DIR"))
		}
		if modelsDir != "" {
			for _, candidate := range []string{
				filepath.Join(modelsDir, "gguf", base),
				filepath.Join(modelsDir, base),
			} {
				if fi, err := os.Stat(candidate); err == nil && !fi.IsDir() && fi.Size() > 0 && sizeMatchesPin(fi) {
					return true, candidate
				}
			}
			return false, ""
		}
		if candidate, ok := modelreg.FindLocalModel(base); ok {
			if fi, err := os.Stat(candidate); err == nil && !fi.IsDir() && fi.Size() > 0 && sizeMatchesPin(fi) {
				return true, candidate
			}
		}
		return false, ""
	}
	if fi, err := os.Stat(resolvedURI); err == nil && !fi.IsDir() {
		return true, resolvedURI
	}
	return false, ""
}

func buildServeDryRunReport(cfg dryRunConfig) (serveDryRunReport, int, error) {
	if math.IsNaN(cfg.MemoryGiB) || math.IsInf(cfg.MemoryGiB, 0) || cfg.MemoryGiB < 0 {
		return serveDryRunReport{}, 2, fmt.Errorf("invalid --memory-gib %v: must be a finite non-negative number", cfg.MemoryGiB)
	}

	posture := strings.TrimSpace(cfg.Posture)
	if posture == "" {
		posture = defaultGuardMode
	}
	if posture != "fail_closed" && posture != "default_open" {
		return serveDryRunReport{}, 2, fmt.Errorf("invalid --posture %q (want fail_closed or default_open)", posture)
	}

	kvPrec, err := resolveDryRunKVPrecision(cfg.KVPrecision)
	if err != nil {
		return serveDryRunReport{}, 2, err
	}

	probe := probeMemoryTopology(cfg.MemoryGiB)
	if probe.ProbeErr != nil {
		return serveDryRunReport{}, 1, probe.ProbeErr
	}

	opts := macfit.TurnkeyOptions{
		KVPrecision:   kvPrec,
		ContextTokens: cfg.ContextOverride,
	}
	staticEnv, _ := lookupDryRunEnv("TRANTOR_UP_STATIC_ONLY", "TRANTOR_UP_STATIC_ONLY")
	availEnv, availKey := lookupDryRunEnv("TRANTOR_UP_AVAILABLE_BYTES", "TRANTOR_UP_AVAILABLE_BYTES")
	switch {
	case staticEnv == "1", probe.Mode == "single-node-gpu", probe.OverrideSource != "" && availEnv == "":
		opts.StaticOnly = true
	case availEnv != "":
		n, parseErr := strconv.ParseUint(availEnv, 10, 64)
		if parseErr != nil || n == 0 {
			return serveDryRunReport{}, 2, fmt.Errorf("invalid %s value %q: want positive integer bytes", availKey, availEnv)
		}
		opts.AvailableBytes = n
	case probe.HostFreeBytes > 0:
		opts.AvailableBytes = probe.HostFreeBytes
	}

	modelOverride := strings.TrimSpace(cfg.ModelOverride)
	var nonTierOverride string
	var unresolvedContext uint64
	if modelOverride == "" {
		if tier, ok := macfit.MacDefaultTier(dryRunGOOS(), dryRunGOARCH(), probe.EffectiveBytes, dryRunInkling2Servable() == nil); ok {
			opts.Tier = &tier
		}
	} else if tier, ok := lookupDryRunModelTier(modelOverride); ok {
		opts.Tier = &tier
	} else {
		nonTierOverride = modelOverride
		unresolvedContext = cfg.ContextOverride
		opts.ContextTokens = 0
	}

	plan, err := macfit.ConfigureTurnkeyWithOptions(probe.EffectiveBytes, opts)
	if err != nil {
		return serveDryRunReport{}, 1, fmt.Errorf("planning failed: %w", err)
	}
	if nonTierOverride != "" {
		plan.Tier.ModelID = nonTierOverride
		plan.Tier.Name = nonTierOverride
		plan.Tier.QuantTier = ""
		plan.Tier.FixedContextTokens = 0
		plan.ArtifactGeometryPending = true
		plan.HeadroomBytes = 0
		plan.HeadroomRatio = 0
		if unresolvedContext != 0 {
			plan.ContextBudgetTokens = unresolvedContext
		}
	}
	plan.Schema = serveProfileSchema

	modelRef := resolveDryRunModelRef(plan.Tier.ModelID)
	if blk, blocked := modelreg.Blocked(modelRef); blocked {
		return serveDryRunReport{}, 1, fmt.Errorf("model %q is blocked: %s", modelRef, blk.Reason)
	}
	resolvedURI, _ := modelreg.Resolve(modelRef)
	onDisk, localPath := probeDryRunLocalArtifact(resolvedURI)

	cmdName := cfg.Command
	if cmdName == "" {
		cmdName = "trantor serve"
	}
	return serveDryRunReport{
		Schema:            serveDryRunSchema,
		Command:           cmdName,
		DryRun:            true,
		Downloads:         false,
		Addr:              cfg.Addr,
		Backend:           activeBackendName(cfg.Backend),
		Registered:        compute.Registered(),
		Posture:           posture,
		MemoryProbe:       probe,
		Plan:              plan,
		ModelRef:          modelRef,
		ResolvedURI:       resolvedURI,
		ArtifactOnDisk:    onDisk,
		ArtifactLocalPath: localPath,
	}, 0, nil
}

func runServeDryRun(stdout, stderr io.Writer, cfg dryRunConfig) int {
	rep, code, err := buildServeDryRunReport(cfg)
	if err != nil {
		cmdName := cfg.Command
		if cmdName == "" {
			cmdName = "trantor serve"
		}
		fmt.Fprintf(stderr, "%s: %v\n", cmdName, err)
		return code
	}
	if cfg.JSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
		return 0
	}
	printServeDryRunReport(stdout, rep)
	return 0
}

func formatGiB(b uint64) string {
	return fmt.Sprintf("%.1f GiB", float64(b)/float64(macfit.GiB))
}

func printServeDryRunReport(w io.Writer, rep serveDryRunReport) {
	probe := rep.MemoryProbe
	plan := rep.Plan

	fmt.Fprintf(w, "%s — Dry-Run Plan (downloads: none, server: not started)\n", rep.Command)

	switch {
	case probe.OverrideSource != "":
		fmt.Fprintf(w, "Memory Probe   : %s effective (override via %s; mode=%s, platform=%s)\n",
			formatGiB(probe.EffectiveBytes), probe.OverrideSource, probe.Mode, probe.Platform)
	case probe.Mode == "single-node-gpu":
		fmt.Fprintf(w, "Memory Probe   : %s total VRAM, %s free (budget source: %s, platform=%s)\n",
			formatGiB(probe.TotalVRAMBytes), formatGiB(probe.FreeVRAMBytes), probe.BudgetSource, probe.Platform)
	case probe.Mode == "apple-silicon-uma":
		if probe.HostFreeBytes > 0 {
			fmt.Fprintf(w, "Memory Probe   : %s unified memory, %s free (budget source: %s, platform=%s)\n",
				formatGiB(probe.HostTotalBytes), formatGiB(probe.HostFreeBytes), probe.BudgetSource, probe.Platform)
		} else {
			fmt.Fprintf(w, "Memory Probe   : %s unified memory (budget source: %s, platform=%s)\n",
				formatGiB(probe.EffectiveBytes), probe.BudgetSource, probe.Platform)
		}
	default:
		if probe.HostFreeBytes > 0 {
			fmt.Fprintf(w, "Memory Probe   : %s host RAM, %s free (budget source: %s, platform=%s)\n",
				formatGiB(probe.HostTotalBytes), formatGiB(probe.HostFreeBytes), probe.BudgetSource, probe.Platform)
		} else {
			fmt.Fprintf(w, "Memory Probe   : %s host RAM (budget source: %s, platform=%s)\n",
				formatGiB(probe.EffectiveBytes), probe.BudgetSource, probe.Platform)
		}
	}

	switch {
	case probe.GPUCount > 0:
		msg := fmt.Sprintf("%d device(s), %s total VRAM, %s free",
			probe.GPUCount, formatGiB(probe.TotalVRAMBytes), formatGiB(probe.FreeVRAMBytes))
		if probe.GPUClampedFrom > 0 {
			msg = fmt.Sprintf("%s (clamped from %d detected)", msg, probe.GPUClampedFrom)
		}
		fmt.Fprintf(w, "GPU Topology   : %s\n", msg)
	case probe.UnifiedMemory:
		fmt.Fprintln(w, "GPU Topology   : unified memory (Apple Silicon)")
	default:
		fmt.Fprintln(w, "GPU Topology   : none detected (0 discrete GPUs)")
	}

	fmt.Fprintf(w, "Backend        : %s (registered: %s)\n", rep.Backend, strings.Join(rep.Registered, ", "))
	fmt.Fprintf(w, "Guard Posture  : %s (planned listen addr: %s)\n", rep.Posture, rep.Addr)

	if plan.Tier.QuantTier != "" {
		fmt.Fprintf(w, "Model Tier     : %s (%s, quant: %s)\n", plan.Tier.Name, plan.Tier.ModelID, plan.Tier.QuantTier)
	} else {
		fmt.Fprintf(w, "Model Tier     : %s (%s)\n", plan.Tier.Name, plan.Tier.ModelID)
	}

	if rep.ResolvedURI != "" {
		cacheNote := "(not cached; dry-run downloads nothing)"
		if rep.ArtifactOnDisk {
			cacheNote = "(cached locally)"
		}
		fmt.Fprintf(w, "Resolved URI   : %s %s\n", rep.ResolvedURI, cacheNote)
	}

	kvPrecLabel := string(plan.KVPrecision)
	if kvPrecLabel == "" {
		kvPrecLabel = string(model.KVPrecisionFP16)
	}
	if plan.ArtifactGeometryPending {
		fmt.Fprintf(w, "Context Budget : %d tokens (KV: %s)\n", plan.ContextBudgetTokens, kvPrecLabel)
		fmt.Fprintln(w, "Headroom       : unavailable before artifact admission")
	} else {
		fmt.Fprintf(w, "Weights Size   : %.2f GiB\n", float64(plan.Tier.WeightBytes)/float64(macfit.GiB))
		kvGiB := float64(plan.ContextBudgetTokens*plan.KVBytesPerToken) / float64(macfit.GiB)
		fmt.Fprintf(w, "Context Budget : %d tokens (KV: %s, %.2f GiB)\n", plan.ContextBudgetTokens, kvPrecLabel, kvGiB)
		fmt.Fprintf(w, "Headroom       : %.1f%% (20%% memory reserve)\n", plan.HeadroomRatio*100)
	}

	if plan.MemoryPressure {
		fmt.Fprintln(w, "Memory Pressure: active (live free memory clamped context budget to prevent swap)")
	}
}
