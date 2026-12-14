//go:build !linux

package v41offload

import "os"

func openShardFile(path string, requireDirect bool, allowFallback bool) (*os.File, bool, error) {
	_ = requireDirect
	_ = allowFallback
	f, err := os.Open(path)
	if err != nil {
		return nil, false, err
	}
	return f, false, nil
}

func allocOffHeapArena(size, align int64) (raw, aligned []byte, offHeap bool, err error) {
	r, a := allocAlignedBytes(size, align)
	return r, a, false, nil
}

func freeOffHeapArena(raw []byte, offHeap bool) error {
	_ = raw
	_ = offHeap
	return nil
}
