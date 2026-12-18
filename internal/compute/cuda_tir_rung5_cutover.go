package compute

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
)

const (
	OpSGMVLoRA             OpID = "sgmv_lora"
	TIRRung5CutoverArch         = "sm_120"
	TIRRung5ReceiptDirRel       = "docs/benchmarks/receipts/tir-rung5-sm120-20261217"
	TIRRung5CutoverMaxDiff      = 1e-4
)

type TIRRung5CutoverResult struct {
	SwapReceipt     HotReloadBridgeReceipt `json:"swap_receipt"`
	RollbackReceipt HotReloadBridgeReceipt `json:"rollback_receipt"`
	CubinSHA256     string                 `json:"cubin_sha256"`
	LKGVerified     bool                   `json:"lkg_verified"`
}

func ExecuteTIRRung5Cutover(
	ctx context.Context,
	bridge *HotReloadGenericBridge,
	bundle TIRBundleArtifact,
	tirInvoke OpKernelInvokeFunc,
	lkgInvoke OpKernelInvokeFunc,
) (TIRRung5CutoverResult, error) {
	if bridge == nil || tirInvoke == nil || lkgInvoke == nil {
		return TIRRung5CutoverResult{}, errors.New("compute: nil bridge or invoker for rung5 cutover")
	}
	if !strings.EqualFold(strings.TrimSpace(bundle.Arch), TIRRung5CutoverArch) {
		return TIRRung5CutoverResult{}, fmt.Errorf("compute: rung5 cutover requires %s, got %q", TIRRung5CutoverArch, bundle.Arch)
	}
	if len(bundle.Image) == 0 {
		return TIRRung5CutoverResult{}, ErrGenericBridgeInvalidBundle
	}
	sum := sha256.Sum256(bundle.Image)
	digest := hex.EncodeToString(sum[:])
	if bundle.ImageSHA256 == "" {
		bundle.ImageSHA256 = digest
	}
	key := OpDispatchKey{OpID: bundle.OpID, DType: bundle.DType, Layout: bundle.Layout, Backend: bundle.Backend, Arch: bundle.Arch}.Normalized()
	if _, err := bridge.Registry().Register(OpKernelEntry{Key: key, Symbol: bundle.Entry, Source: "lkg", Invoke: lkgInvoke}); err != nil {
		return TIRRung5CutoverResult{}, err
	}
	swapRec, err := bridge.HotReloadBundle(ctx, bundle, tirInvoke)
	if err != nil {
		return TIRRung5CutoverResult{}, err
	}
	rbRec, err := bridge.RollbackBundle(key)
	if err != nil {
		return TIRRung5CutoverResult{}, err
	}
	return TIRRung5CutoverResult{
		SwapReceipt:     swapRec,
		RollbackReceipt: rbRec,
		CubinSHA256:     digest,
		LKGVerified:     rbRec.RolledBack && rbRec.Generation > swapRec.Generation,
	}, nil
}
