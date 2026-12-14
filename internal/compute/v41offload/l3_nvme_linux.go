//go:build linux

package v41offload

import (
	"fmt"
	"os"
	"syscall"
)

func openShardFile(path string, requireDirect bool, allowFallback bool) (*os.File, bool, error) {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	if err == nil {
		return f, true, nil
	}
	if requireDirect && !allowFallback {
		return nil, false, fmt.Errorf("%w: %s: %v", ErrDirectIORequired, path, err)
	}
	f, ferr := os.OpenFile(path, os.O_RDONLY, 0)
	if ferr != nil {
		return nil, false, ferr
	}
	return f, false, nil
}

func allocOffHeapArena(size, align int64) (raw, aligned []byte, offHeap bool, err error) {
	if size <= 0 {
		return nil, nil, false, nil
	}
	if align <= 4096 {
		b, merr := syscall.Mmap(-1, 0, int(size), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
		if merr == nil {
			return b, b, true, nil
		}
	}
	r, a := allocAlignedBytes(size, align)
	return r, a, false, nil
}

func freeOffHeapArena(raw []byte, offHeap bool) error {
	if !offHeap || len(raw) == 0 {
		return nil
	}
	return syscall.Munmap(raw)
}
