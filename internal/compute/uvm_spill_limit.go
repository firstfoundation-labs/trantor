package compute

import (
	"errors"
	"os"
	"strings"
	"sync/atomic"
)

const EnvCUDAForbidUVMSpill = "TRANTOR_CUDA_FORBID_UVM_SPILL"

var ErrUVMSpillForbidden = errors.New("cuda uvm spill forbidden by TRANTOR_CUDA_FORBID_UVM_SPILL")

type UVMSpillConfig struct {
	ForbidSpill bool
}

var (
	uvmSpillCount atomic.Uint64
	uvmSpillBytes atomic.Uint64
)

func ParseUVMSpillConfig(raw string) UVMSpillConfig {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on":
		return UVMSpillConfig{ForbidSpill: true}
	default:
		return UVMSpillConfig{}
	}
}

func LoadUVMSpillConfig() UVMSpillConfig {
	return ParseUVMSpillConfig(os.Getenv(EnvCUDAForbidUVMSpill))
}

func ForbidUVMSpill() bool {
	return LoadUVMSpillConfig().ForbidSpill
}

func (c UVMSpillConfig) CheckSpill(nbytes int64) error {
	if c.ForbidSpill {
		return ErrUVMSpillForbidden
	}
	return nil
}

func (c UVMSpillConfig) AdmitSpill(nbytes int64) error {
	if err := c.CheckSpill(nbytes); err != nil {
		return err
	}
	RecordUVMSpill(nbytes)
	return nil
}

func RecordUVMSpill(nbytes int64) {
	uvmSpillCount.Add(1)
	if nbytes > 0 {
		uvmSpillBytes.Add(uint64(nbytes))
	}
}

func UVMSpillSnapshot() (count uint64, spilledBytes uint64) {
	return uvmSpillCount.Load(), uvmSpillBytes.Load()
}

func ResetUVMSpillStatsForTest() {
	uvmSpillCount.Store(0)
	uvmSpillBytes.Store(0)
}
