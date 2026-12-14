//go:build windows

package session

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const (
	lockfileExclusiveLock   = 0x00000002
	lockfileFailImmediately = 0x00000001
	movefileReplaceExisting = 0x00000001
	movefileWriteThrough    = 0x00000008
)

var (
	kernel32         = syscall.NewLazyDLL("kernel32.dll")
	procLockFileEx   = kernel32.NewProc("LockFileEx")
	procUnlockFileEx = kernel32.NewProc("UnlockFileEx")
	procMoveFileExW  = kernel32.NewProc("MoveFileExW")
)

func readDescriptorFile(path string) ([]byte, error) {
	deadline := time.Now().Add(descriptorLockTimeout)
	for {
		b, err := os.ReadFile(path)
		if err == nil || errors.Is(err, os.ErrNotExist) {
			return b, err
		}
		var pathErr *os.PathError
		if !errors.As(err, &pathErr) || (!errors.Is(pathErr.Err, syscall.Errno(5)) && !errors.Is(pathErr.Err, syscall.Errno(32))) {
			return nil, err
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("read session descriptor file: timed out after %s: %w", descriptorLockTimeout, err)
		}
		time.Sleep(time.Millisecond)
	}
}

func lockFile(f *os.File, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	var ov syscall.Overlapped
	for {
		r, _, callErr := procLockFileEx.Call(f.Fd(), lockfileExclusiveLock|lockfileFailImmediately, 0, 1, 0, uintptr(unsafe.Pointer(&ov)))
		if r != 0 {
			return nil
		}
		if !errors.Is(callErr, syscall.Errno(33)) {
			return callErr
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("timed out after %s", timeout)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func unlockFile(f *os.File) error {
	var ov syscall.Overlapped
	r, _, err := procUnlockFileEx.Call(f.Fd(), 0, 1, 0, uintptr(unsafe.Pointer(&ov)))
	if r == 0 {
		return err
	}
	return nil
}

func canonicalStorePath(path string) string {
	if abs, err := filepath.Abs(path); err == nil {
		return strings.ToLower(abs)
	}
	return strings.ToLower(filepath.Clean(path))
}

func statDescriptorFile(path string) (fileSignature, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return fileSignature{}, err
	}
	const shareAll = syscall.FILE_SHARE_READ | syscall.FILE_SHARE_WRITE | syscall.FILE_SHARE_DELETE
	deadline := time.Now().Add(descriptorLockTimeout)
	for {
		h, callErr := syscall.CreateFile(p, 0, shareAll, nil, syscall.OPEN_EXISTING, syscall.FILE_FLAG_BACKUP_SEMANTICS, 0)
		if callErr != nil {
			if errors.Is(callErr, syscall.ERROR_FILE_NOT_FOUND) || errors.Is(callErr, syscall.ERROR_PATH_NOT_FOUND) {
				return fileSignature{}, nil
			}
			if errors.Is(callErr, syscall.Errno(5)) || errors.Is(callErr, syscall.Errno(32)) {
				if !time.Now().After(deadline) {
					time.Sleep(time.Millisecond)
					continue
				}
			}
			return fileSignature{}, callErr
		}
		var fi syscall.ByHandleFileInformation
		infoErr := syscall.GetFileInformationByHandle(h, &fi)
		_ = syscall.CloseHandle(h)
		if infoErr != nil {
			return fileSignature{}, infoErr
		}
		if fi.FileAttributes&syscall.FILE_ATTRIBUTE_DIRECTORY != 0 {
			return fileSignature{}, &os.PathError{Op: "read", Path: path, Err: syscall.EISDIR}
		}
		return fileSignature{
			exists:  true,
			size:    int64(fi.FileSizeHigh)<<32 | int64(fi.FileSizeLow),
			modUnix: fi.LastWriteTime.Nanoseconds(),
			dev:     uint64(fi.VolumeSerialNumber),
			ino:     uint64(fi.FileIndexHigh)<<32 | uint64(fi.FileIndexLow),
		}, nil
	}
}

func replaceFile(tmpName, path string) error {
	return replaceFileSync(tmpName, path, true)
}

func replaceFileSync(tmpName, path string, writeThrough bool) error {
	src, err := syscall.UTF16PtrFromString(tmpName)
	if err != nil {
		return fmt.Errorf("replace session descriptor file: %w", err)
	}
	dst, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return fmt.Errorf("replace session descriptor file: %w", err)
	}
	flags := uintptr(movefileReplaceExisting)
	if writeThrough {
		flags |= movefileWriteThrough
	}
	deadline := time.Now().Add(descriptorLockTimeout)
	for {
		r, _, callErr := procMoveFileExW.Call(uintptr(unsafe.Pointer(src)), uintptr(unsafe.Pointer(dst)), flags)
		if r != 0 {
			break
		}
		if !errors.Is(callErr, syscall.Errno(5)) && !errors.Is(callErr, syscall.Errno(32)) {
			return fmt.Errorf("replace session descriptor file: %w", callErr)
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("replace session descriptor file: timed out after %s: %w", descriptorLockTimeout, callErr)
		}
		time.Sleep(time.Millisecond)
	}
	fileStoreBoundary("replace")
	fileStoreBoundary("directory-sync")
	return nil
}
