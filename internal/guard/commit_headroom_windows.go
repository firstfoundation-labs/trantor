//go:build windows

package guard

import (
	"fmt"
	"syscall"
	"unsafe"
)

type commitMemoryStatusEx struct {
	dwLength                uint32
	dwMemoryLoad            uint32
	ullTotalPhys            uint64
	ullAvailPhys            uint64
	ullTotalPageFile        uint64
	ullAvailPageFile        uint64
	ullTotalVirtual         uint64
	ullAvailVirtual         uint64
	ullAvailExtendedVirtual uint64
}

var procGlobalMemoryStatusEx = syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")

func systemCommitHeadroom() (CommitHeadroomSnapshot, error) {
	var m commitMemoryStatusEx
	m.dwLength = uint32(unsafe.Sizeof(m))
	ok, _, err := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&m)))
	if ok == 0 {
		return CommitHeadroomSnapshot{}, fmt.Errorf("GlobalMemoryStatusEx failed: %w", err)
	}
	if m.ullTotalPageFile == 0 {
		return CommitHeadroomSnapshot{Supported: false}, nil
	}
	return CommitHeadroomSnapshot{
		CommitLimitBytes: m.ullTotalPageFile,
		CommitAvailBytes: m.ullAvailPageFile,
		Supported:        true,
	}, nil
}
