//go:build (!cuda && !tir_hw) || !cgo

package compute

import "context"

func TIRMicroIRCUDAAvailable() bool {
	return false
}

type TIRMicroIRLiveExecutor struct{}

func NewTIRMicroIRLiveExecutor(_ TIRMicroIRBundleV1) (*TIRMicroIRLiveExecutor, error) {
	return nil, ErrTIRMicroIRCUDAUnavailable
}

func (e *TIRMicroIRLiveExecutor) ExecuteCUDAKernel(_ context.Context, _ OpInvokeRequest) (TIRMicroIRCUDAHWReceipt, error) {
	return TIRMicroIRCUDAHWReceipt{}, ErrTIRMicroIRCUDAUnavailable
}

func (e *TIRMicroIRLiveExecutor) Invoker() OpKernelInvokeFunc {
	return func(_ context.Context, _ OpInvokeRequest) (OpInvokeResult, error) {
		return OpInvokeResult{}, ErrTIRMicroIRCUDAUnavailable
	}
}

func (e *TIRMicroIRLiveExecutor) Close() error {
	return nil
}

func NewTIRMicroIRCUDAInvoker(_ TIRMicroIRBundleV1) (OpKernelInvokeFunc, error) {
	return nil, ErrTIRMicroIRCUDAUnavailable
}

func NewTIRMicroIRCUDAArtifactInvoker(_ TIRBundleArtifact) (OpKernelInvokeFunc, error) {
	return nil, ErrTIRMicroIRCUDAUnavailable
}

func VerifyTIRMicroIRBundleCUDAHW(_ context.Context, _ TIRMicroIRBundleV1) (TIRMicroIRCUDAHWReceipt, error) {
	return TIRMicroIRCUDAHWReceipt{}, ErrTIRMicroIRCUDAUnavailable
}

func ExecuteCUDAKernel(_ context.Context, _ TIRMicroIRBundleV1, _ OpInvokeRequest) (TIRMicroIRCUDAHWReceipt, error) {
	return TIRMicroIRCUDAHWReceipt{}, ErrTIRMicroIRCUDAUnavailable
}
