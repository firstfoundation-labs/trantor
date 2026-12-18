// SPDX-License-Identifier: Apache-2.0

//go:build cgo && linux

package dlfcncgo

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>

static uintptr_t ffiCgoDLOpenAddr(void)  { return (uintptr_t)(void *)&dlopen; }
static uintptr_t ffiCgoDLSymAddr(void)   { return (uintptr_t)(void *)&dlsym; }
static uintptr_t ffiCgoDLCloseAddr(void) { return (uintptr_t)(void *)&dlclose; }
static uintptr_t ffiCgoDLErrorAddr(void) { return (uintptr_t)(void *)&dlerror; }
*/
import "C"

func DLOpenAddr() uintptr  { return uintptr(C.ffiCgoDLOpenAddr()) }
func DLSymAddr() uintptr   { return uintptr(C.ffiCgoDLSymAddr()) }
func DLCloseAddr() uintptr { return uintptr(C.ffiCgoDLCloseAddr()) }
func DLErrorAddr() uintptr { return uintptr(C.ffiCgoDLErrorAddr()) }
