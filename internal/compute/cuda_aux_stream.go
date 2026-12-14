//go:build cuda && cgo

package compute

/* #include "cuda_inkling2_prefill.h" */
import "C"

import "fmt"

var _ Inkling2AuxStreamDevice = (*cudaBackend)(nil)

func (c *cudaBackend) Ink2AuxOverlapEnabled(w Tensor, T int) bool {
	if !Ink2PAuxStreamEnabled() || !Ink2PMMQIQOptIn(w.Dtype) || !Ink2PAuxMatMulEligible(w, T, ink2PrefillFast("dense")) {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return C.fcuda_aux_init() == 0
}

func (c *cudaBackend) Ink2AuxFork() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_aux_fork(); rc != 0 {
		return fmt.Errorf("cuda aux stream fork failed: %d", int(rc))
	}
	return nil
}

func (c *cudaBackend) Ink2AuxBegin() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_aux_use(1); rc != 0 {
		return fmt.Errorf("cuda aux stream begin failed: %d", int(rc))
	}
	return nil
}

func (c *cudaBackend) Ink2AuxEnd() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_aux_use(0); rc != 0 {
		return fmt.Errorf("cuda aux stream end failed: %d", int(rc))
	}
	return nil
}

func (c *cudaBackend) Ink2AuxJoin() error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_aux_join(); rc != 0 {
		return fmt.Errorf("cuda aux stream join failed: %d", int(rc))
	}
	return nil
}

func AuxStreamStats() (forks, joins uint64, active bool) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var f, j C.uint64_t
	var a C.int
	C.fcuda_aux_stats(&f, &j, &a)
	return uint64(f), uint64(j), a != 0
}
