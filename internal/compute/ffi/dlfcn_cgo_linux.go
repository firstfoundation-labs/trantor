// SPDX-License-Identifier: Apache-2.0

//go:build cgo && linux

package ffi

import "firstfoundation.si/trantor/internal/compute/ffi/internal/dlfcncgo"

var (
	dlopenABI0  = dlfcncgo.DLOpenAddr()
	dlsymABI0   = dlfcncgo.DLSymAddr()
	dlcloseABI0 = dlfcncgo.DLCloseAddr()
	dlerrorABI0 = dlfcncgo.DLErrorAddr()
)
