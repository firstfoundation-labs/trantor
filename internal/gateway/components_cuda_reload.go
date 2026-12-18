package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/compute"
	"firstfoundation.si/trantor/pkg/enginekit"
)

type cudaKernelComponentReloader struct {
	mu             sync.Mutex
	bridge         *compute.HotReloadGenericBridge
	attachedBridge bool
	lastGenericKey compute.OpDispatchKey
	hasGenericKey  bool
	generation     int
	reloads        int64
	rollbacks      int64
	lastOp         string
	lastStatus     string
	lastReloadAt   string
	lastError      string
	rollbackFn     func(context.Context, string, int) (compute.CUDAHotReloadReceipt, error)
}

func NewCUDAKernelComponentReloader() ComponentReloader {
	return NewCUDAKernelComponentReloaderWithBridge(nil)
}

func NewCUDAKernelComponentReloaderWithBridge(bridge *compute.HotReloadGenericBridge) ComponentReloader {
	return &cudaKernelComponentReloader{
		bridge:         bridge,
		attachedBridge: bridge != nil,
	}
}

func (r *cudaKernelComponentReloader) Bridge() *compute.HotReloadGenericBridge {
	return r.ensureBridge()
}

func (r *cudaKernelComponentReloader) ensureBridge() *compute.HotReloadGenericBridge {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.bridge == nil {
		r.bridge = compute.NewHotReloadGenericBridge(compute.HotReloadGenericBridgeConfig{})
	}
	return r.bridge
}

func (r *cudaKernelComponentReloader) ID() string    { return "cuda-kernel" }
func (r *cudaKernelComponentReloader) Plane() string { return "hardware" }

func (r *cudaKernelComponentReloader) Status() ComponentReloadStatus {
	avail, slots := compute.CUDAHotReloadStatus()
	_, argSlots := compute.CUDAHotReloadArgPackStatus()
	genericBindings := r.ensureBridge().ActiveBindings()
	parts := make([]string, 0, len(slots)+len(argSlots)+len(genericBindings))
	for _, s := range slots {
		parts = append(parts, fmt.Sprintf("%s:gen=%d,active=%t,launches=%d,active_graph_generation=%d,nvrtc_compile_ms=%.3f,live_decode_launches=%d,witness_scope=%s,model_families=%s", s.Op, s.Generation, s.Active, s.Launches, s.ActiveGraphGeneration, s.NVRTCCompileMs, s.LiveDecodeLaunches, s.WitnessScope, strings.Join(s.ModelFamilies, "|")))
	}
	for _, s := range argSlots {
		parts = append(parts, fmt.Sprintf("%s:gen=%d,active=%t,launches=%d,active_graph_generation=%d,nvrtc_compile_ms=%.3f,live_decode_launches=%d,witness_scope=%s,model_families=%s", s.Op, s.Generation, s.Active, s.Launches, s.ActiveGraphGeneration, s.NVRTCCompileMs, s.LiveDecodeLaunches, s.WitnessScope, strings.Join(s.ModelFamilies, "|")))
	}
	for _, b := range genericBindings {
		shortSHA := b.ImageSHA256
		if len(shortSHA) > 12 {
			shortSHA = shortSHA[:12]
		}
		parts = append(parts, fmt.Sprintf("generic:%s:gen=%d,entry=%s,sha256=%s", b.Key.String(), b.Generation, b.Entry, shortSHA))
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	return ComponentReloadStatus{
		ComponentID:  r.ID(),
		Plane:        r.Plane(),
		Configured:   avail || len(genericBindings) > 0,
		Generation:   r.generation,
		Reloads:      r.reloads,
		Rollbacks:    r.rollbacks,
		Source:       strings.Join(parts, " "),
		LastStatus:   r.lastStatus,
		LastReloadAt: r.lastReloadAt,
		LastError:    r.lastError,
	}
}

func (r *cudaKernelComponentReloader) Reload(ctx context.Context, payload json.RawMessage) (ComponentReloadResult, error) {
	if len(strings.TrimSpace(string(payload))) == 0 {
		return ComponentReloadResult{}, errors.New("cuda-kernel reload payload is required")
	}
	var probe struct {
		Schema     string          `json:"schema"`
		Candidates json.RawMessage `json:"candidates"`
	}
	if err := json.Unmarshal(payload, &probe); err != nil {
		return ComponentReloadResult{}, fmt.Errorf("invalid cuda-kernel payload: %w", err)
	}
	if schema := strings.TrimSpace(probe.Schema); schema != "" {
		return r.reloadGenericBundle(ctx, schema, payload)
	}
	if len(probe.Candidates) > 0 && string(bytes.TrimSpace(probe.Candidates)) != "null" {
		var batchReq compute.CUDAHotReloadBatchRequest
		if err := json.Unmarshal(payload, &batchReq); err != nil {
			return ComponentReloadResult{}, fmt.Errorf("invalid cuda-kernel batch payload: %w", err)
		}
		batchReceipt, err := compute.HotReloadCUDABatch(ctx, batchReq)
		now := time.Now().UTC().Format(time.RFC3339)

		r.mu.Lock()
		defer r.mu.Unlock()
		r.lastReloadAt = now
		if err != nil {
			r.lastStatus = "rejected"
			r.lastError = err.Error()
			return ComponentReloadResult{}, err
		}

		r.reloads++
		r.generation++
		r.lastOp = batchReceipt.Op
		r.hasGenericKey = false
		r.lastStatus = "applied"
		r.lastError = ""
		winSymbol := ""
		winDigest := ""
		if batchReceipt.WinnerIndex >= 0 && batchReceipt.WinnerIndex < len(batchReceipt.Results) {
			winSymbol = batchReceipt.Results[batchReceipt.WinnerIndex].Symbol
			winDigest = batchReceipt.Results[batchReceipt.WinnerIndex].ArtifactDigest
		}
		summaryBytes, _ := json.Marshal(batchReceipt)
		return ComponentReloadResult{
			ComponentID: r.ID(),
			Plane:       r.Plane(),
			Generation:  r.generation,
			Reloaded:    true,
			Source:      batchReceipt.Op + ":" + winSymbol,
			Summary:     string(summaryBytes),
			Digest:      winDigest,
		}, nil
	}

	var req compute.CUDAHotReloadRequest
	if err := json.Unmarshal(payload, &req); err != nil {
		return ComponentReloadResult{}, fmt.Errorf("invalid cuda-kernel payload: %w", err)
	}

	receipt, err := compute.HotReloadCUDAKernel(ctx, req)
	now := time.Now().UTC().Format(time.RFC3339)

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = now
	if err != nil {
		r.lastStatus = "rejected"
		r.lastError = err.Error()
		return ComponentReloadResult{}, err
	}

	r.reloads++
	r.generation++
	r.lastOp = receipt.Op
	r.hasGenericKey = false
	r.lastStatus = "applied"
	r.lastError = ""
	summaryBytes, _ := json.Marshal(receipt)
	return ComponentReloadResult{
		ComponentID: r.ID(),
		Plane:       r.Plane(),
		Generation:  r.generation,
		Reloaded:    true,
		Source:      receipt.Op + ":" + receipt.Symbol,
		Summary:     string(summaryBytes),
		Digest:      receipt.ArtifactDigest,
	}, nil
}

func (r *cudaKernelComponentReloader) reloadGenericBundle(ctx context.Context, schema string, payload json.RawMessage) (ComponentReloadResult, error) {
	var result ComponentReloadResult
	var key compute.OpDispatchKey
	var op string
	var err error
	switch {
	case !enginekit.CurrentRuntimeStage().AllowsLiveComputeHotSwap():
		err = enginekit.ErrProdLockedComputeHotSwap
	case ctx != nil && ctx.Err() != nil:
		err = ctx.Err()
	case !r.attachedBridge && schema == compute.TIRBundleSchemaRuntimeSlotV1:
		var rec compute.HotReloadTIRBundleReceipt
		rec, err = applyTIRRuntimeSlot(ctx, payload)
		if err == nil {
			slot := rec.CUDAReceipt
			summary, _ := json.Marshal(rec)
			op = slot.Op
			result = ComponentReloadResult{
				Generation: slot.Generation, Source: slot.Op + ":" + slot.Symbol,
				Summary: string(summary), Digest: rec.ImageSHA256,
			}
		}
	case schema == compute.TIRBundleSchemaMicroIRV1 || schema == compute.TIRBundleSchemaRuntimeSlotV1 || schema == compute.TIRBundleSchemaNativeRowV1:
		result, key, err = r.applyTIRBridge(ctx, schema, payload)
		op = string(key.OpID)
	default:
		err = fmt.Errorf("%w: unsupported schema %q", compute.ErrGenericBridgeInvalidBundle, schema)
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = time.Now().UTC().Format(time.RFC3339)
	if err != nil {
		r.lastStatus = "rejected"
		r.lastError = err.Error()
		return ComponentReloadResult{}, err
	}
	r.reloads++
	r.generation = result.Generation
	r.lastGenericKey = key
	r.hasGenericKey = key.OpID != ""
	r.lastOp = op
	r.lastStatus = "applied"
	r.lastError = ""
	result.ComponentID = r.ID()
	result.Plane = r.Plane()
	result.Reloaded = true
	return result, nil
}

// The default server has no model dispatch registry. Use the CUDA slot loader
// with the exact compiler receipt and image, never a path from an HTTP client.
func applyTIRRuntimeSlot(ctx context.Context, payload json.RawMessage) (compute.HotReloadTIRBundleReceipt, error) {
	var empty compute.HotReloadTIRBundleReceipt
	var req struct {
		Schema          string `json:"schema"`
		ReceiptBytes    []byte `json:"receipt_bytes"`
		ReceiptReferrer string `json:"receipt_referrer"`
		Image           []byte `json:"image"`
	}
	dec := json.NewDecoder(bytes.NewReader(payload))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		return empty, fmt.Errorf("invalid runtime-slot request: %w", err)
	}
	if len(req.Image) == 0 || len(req.ReceiptBytes) == 0 || strings.TrimSpace(req.ReceiptReferrer) == "" {
		return empty, errors.New("runtime-slot needs inline image, receipt_bytes and receipt_referrer")
	}
	var env compute.TIRBundleReceiptJSON
	if err := json.Unmarshal(req.ReceiptBytes, &env); err != nil {
		return empty, fmt.Errorf("invalid runtime-slot receipt: %w", err)
	}
	if env.Schema != compute.TIRBundleSchemaRuntimeSlotV1 || env.Arch != "sm_120" ||
		env.Backend != "" && env.Backend != compute.OpBackendCUDA || env.OpID != "" || env.Op != "" ||
		env.CubinPath != "" || len(env.Image) != 0 || env.ImageBase64 != "" ||
		env.Entry == "" || env.ImageSHA256 == "" || env.CubinBytes != len(req.Image) ||
		env.BlockDim != 256 || env.SharedBytes < 0 || env.SharedMemBytes != 0 || env.DynSmem != 0 {
		return empty, fmt.Errorf("%w: expected an SM120 runtime-slot compiler receipt with a single slot and external image", compute.ErrTIRBundleInvalid)
	}
	switch env.Slot {
	case "rmsnorm", "add", "q8_0_gemv", "q4k_gemv":
	default:
		return empty, fmt.Errorf("%w: no live CUDA runtime slot for %q", compute.ErrTIRBundleInvalid, env.Slot)
	}
	parity := true
	rec, err := compute.HotReloadTIRBundle(ctx, compute.HotReloadTIRBundleRequest{
		Envelope: &env, Cubin: req.Image, ExpectedSMArch: env.Arch,
		ReceiptBytes: req.ReceiptBytes, ReceiptReferrer: req.ReceiptReferrer,
		ApplyCUDASlot: true, CUDASlotParity: &parity, CUDASlotParityTol: 1e-4, RollbackOnRegression: true,
	})
	if err != nil {
		return empty, err
	}
	slot := rec.CUDAReceipt
	if rec.Status != "applied" || !rec.StageBAudited || !rec.Audit.Passed || slot == nil ||
		slot.Status != "applied" || !slot.ParityChecked || !slot.ParityPassed || slot.ArtifactDigest != rec.ImageSHA256 {
		return empty, errors.New("missing verified CUDA slot application")
	}
	return rec, nil
}

func (r *cudaKernelComponentReloader) applyTIRBridge(ctx context.Context, schema string, payload json.RawMessage) (ComponentReloadResult, compute.OpDispatchKey, error) {
	var empty ComponentReloadResult
	var noKey compute.OpDispatchKey
	if !r.attachedBridge {
		return empty, noKey, errors.New("TIR reload requires an attached dispatch bridge for this schema")
	}
	bridge := r.ensureBridge()
	var art compute.TIRBundleArtifact
	var micro compute.TIRMicroIRBundleV1
	var err error
	if schema == compute.TIRBundleSchemaMicroIRV1 {
		micro, err = compute.ParseTIRMicroIRBundle(payload)
		if err != nil {
			return empty, noKey, err
		}
		backend := compute.OpBackend(strings.ToLower(strings.TrimSpace(string(micro.Backend))))
		if backend == "" {
			backend = micro.PresentBackends()[0]
		}
		art, err = micro.ToTIRBundleArtifact(backend)
		if err != nil {
			return empty, noKey, err
		}
	} else {
		art, err = compute.ParseTIRBundleJSON(payload)
		if err != nil {
			return empty, noKey, err
		}
		if err := compute.VerifyTIRBundleArtifact(art, false); err != nil {
			return empty, noKey, err
		}
	}

	var invoke compute.OpKernelInvokeFunc
	if bridge.HasInvokerFactory() {
		invoke, err = bridge.BuildInvoker(art)
	} else if schema == compute.TIRBundleSchemaMicroIRV1 && art.Backend == compute.OpBackendCUDA && compute.IsCanonicalMicroIROp(micro.OpID) {
		invoke, err = compute.NewTIRMicroIRCUDAInvoker(micro)
	}
	if err != nil {
		return empty, noKey, err
	}
	if invoke == nil {
		return empty, noKey, errors.New("TIR reload requires an executable invoker for the selected backend")
	}
	// Only publish the selected backend. Reusing its invoker for the other
	// payloads would silently overwrite unrelated dispatch keys.
	receipt, err := bridge.HotReloadBundle(ctx, art, invoke)
	if err != nil {
		return empty, noKey, err
	}
	var detail any = receipt
	if schema == compute.TIRBundleSchemaMicroIRV1 {
		detail = compute.MicroIRBundleRegistration{
			Bundle: micro, RegisteredKeys: []compute.OpDispatchKey{receipt.Key},
			PrimaryKey: receipt.Key, BridgeReceipt: &receipt,
		}
	}
	summary, _ := json.Marshal(detail)
	return ComponentReloadResult{
		Generation: int(receipt.Generation), Source: receipt.Key.String(),
		Summary: string(summary), Digest: receipt.ImageSHA256,
	}, receipt.Key, nil
}

func (r *cudaKernelComponentReloader) Rollback(ctx context.Context, generation int) (ComponentReloadResult, error) {
	return r.RollbackOp(ctx, "", generation)
}

func (r *cudaKernelComponentReloader) RollbackOp(ctx context.Context, op string, generation int) (ComponentReloadResult, error) {
	op = strings.TrimSpace(op)
	bridge := r.ensureBridge()

	var (
		genericKey compute.OpDispatchKey
		useGeneric bool
	)
	if strings.Contains(op, "|") {
		if parsed, ok := parseOpDispatchKey(op); ok {
			genericKey = parsed
			useGeneric = true
		}
	} else if op != "" {
		normOp := strings.ToLower(op)
		for _, b := range bridge.ActiveBindings() {
			if string(b.Key.OpID) == normOp {
				genericKey = b.Key
				useGeneric = true
				break
			}
		}
	} else {
		r.mu.Lock()
		if r.hasGenericKey {
			genericKey = r.lastGenericKey
			useGeneric = true
		}
		r.mu.Unlock()
	}

	if useGeneric {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return ComponentReloadResult{}, err
			}
		}
		receipt, err := bridge.RollbackBundle(genericKey)
		now := time.Now().UTC().Format(time.RFC3339)

		r.mu.Lock()
		defer r.mu.Unlock()
		r.lastReloadAt = now
		if err != nil {
			r.lastStatus = "rollback_failed"
			r.lastError = err.Error()
			return ComponentReloadResult{}, err
		}

		r.rollbacks++
		r.generation = int(receipt.Generation)
		r.lastOp = string(receipt.Key.OpID)
		r.lastGenericKey = receipt.Key
		r.hasGenericKey = true
		r.lastStatus = "rolled_back"
		r.lastError = ""
		summaryBytes, _ := json.Marshal(receipt)
		return ComponentReloadResult{
			ComponentID: r.ID(),
			Plane:       r.Plane(),
			Generation:  int(receipt.Generation),
			RolledBack:  true,
			Source:      receipt.Key.String(),
			Summary:     string(summaryBytes),
			Digest:      receipt.ImageSHA256,
		}, nil
	}

	r.mu.Lock()
	if op == "" {
		op = r.lastOp
	}
	rollbackFn := r.rollbackFn
	r.mu.Unlock()
	if op == "" {
		op = "rmsnorm"
	}
	if rollbackFn == nil {
		rollbackFn = compute.RollbackCUDAKernel
	}

	receipt, err := rollbackFn(ctx, op, generation)
	now := time.Now().UTC().Format(time.RFC3339)

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = now
	if err != nil {
		r.lastStatus = "rollback_failed"
		r.lastError = err.Error()
		return ComponentReloadResult{}, err
	}

	r.rollbacks++
	r.generation = receipt.Generation
	r.lastStatus = "rolled_back"
	r.lastError = ""
	summaryBytes, _ := json.Marshal(receipt)
	return ComponentReloadResult{
		ComponentID: r.ID(),
		Plane:       r.Plane(),
		Generation:  receipt.Generation,
		RolledBack:  true,
		Source:      receipt.Op + ":" + receipt.Symbol,
		Summary:     string(summaryBytes),
		Digest:      receipt.ArtifactDigest,
	}, nil
}

func parseOpDispatchKey(raw string) (compute.OpDispatchKey, bool) {
	parts := strings.Split(strings.TrimSpace(raw), "|")
	if len(parts) != 5 {
		return compute.OpDispatchKey{}, false
	}
	key := compute.OpDispatchKey{
		OpID:    compute.OpID(parts[0]),
		DType:   compute.OpDType(parts[1]),
		Layout:  compute.OpLayoutContract(parts[2]),
		Backend: compute.OpBackend(parts[3]),
		Arch:    parts[4],
	}.Normalized()
	if key.OpID == "" || key.OpID == "*" {
		return compute.OpDispatchKey{}, false
	}
	return key, true
}
