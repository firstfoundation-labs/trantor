//go:build cuda && cgo

package compute

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*pfn_sm120_cuInit)(unsigned int);
typedef int (*pfn_sm120_cuDeviceGet)(int*, int);
typedef int (*pfn_sm120_cuDeviceGetName)(char*, int, int);
typedef int (*pfn_sm120_cuDeviceGetAttribute)(int*, int, int);
typedef int (*pfn_sm120_cuCtxGetCurrent)(void**);
typedef int (*pfn_sm120_cuDevicePrimaryCtxRetain)(void**, int);
typedef int (*pfn_sm120_cuCtxSetCurrent)(void*);
typedef int (*pfn_sm120_cuModuleLoadDataEx)(void**, const void*, unsigned int, int*, void**);
typedef int (*pfn_sm120_cuModuleUnload)(void*);
typedef int (*pfn_sm120_cuModuleGetFunction)(void**, void*, const char*);
typedef int (*pfn_sm120_cuFuncGetAttribute)(int*, int, void*);
typedef int (*pfn_sm120_cuMemAlloc)(uint64_t*, size_t);
typedef int (*pfn_sm120_cuMemFree)(uint64_t);
typedef int (*pfn_sm120_cuMemcpyHtoD)(uint64_t, const void*, size_t);
typedef int (*pfn_sm120_cuMemcpyDtoH)(void*, uint64_t, size_t);
typedef int (*pfn_sm120_cuMemsetD32)(uint64_t, unsigned int, size_t);
typedef int (*pfn_sm120_cuLaunchKernel)(
    void*, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void*, void**, void**);
typedef int (*pfn_sm120_cuCtxSynchronize)(void);
typedef int (*pfn_sm120_cuEventCreate)(void**, unsigned int);
typedef int (*pfn_sm120_cuEventDestroy)(void*);
typedef int (*pfn_sm120_cuEventRecord)(void*, void*);
typedef int (*pfn_sm120_cuEventSynchronize)(void*);
typedef int (*pfn_sm120_cuEventElapsedTime)(float*, void*, void*);
typedef int (*pfn_sm120_cuGetErrorName)(int, const char**);

typedef struct {
    int initialized;
    int available;
    int device;
    int sm_arch;
    int l2_bytes;
    char dev_name[128];
    void *lib;
    pfn_sm120_cuInit cuInit;
    pfn_sm120_cuDeviceGet cuDeviceGet;
    pfn_sm120_cuDeviceGetName cuDeviceGetName;
    pfn_sm120_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_sm120_cuCtxGetCurrent cuCtxGetCurrent;
    pfn_sm120_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    pfn_sm120_cuCtxSetCurrent cuCtxSetCurrent;
    pfn_sm120_cuModuleLoadDataEx cuModuleLoadDataEx;
    pfn_sm120_cuModuleUnload cuModuleUnload;
    pfn_sm120_cuModuleGetFunction cuModuleGetFunction;
    pfn_sm120_cuFuncGetAttribute cuFuncGetAttribute;
    pfn_sm120_cuMemAlloc cuMemAlloc;
    pfn_sm120_cuMemFree cuMemFree;
    pfn_sm120_cuMemcpyHtoD cuMemcpyHtoD;
    pfn_sm120_cuMemcpyDtoH cuMemcpyDtoH;
    pfn_sm120_cuMemsetD32 cuMemsetD32;
    pfn_sm120_cuLaunchKernel cuLaunchKernel;
    pfn_sm120_cuCtxSynchronize cuCtxSynchronize;
    pfn_sm120_cuEventCreate cuEventCreate;
    pfn_sm120_cuEventDestroy cuEventDestroy;
    pfn_sm120_cuEventRecord cuEventRecord;
    pfn_sm120_cuEventSynchronize cuEventSynchronize;
    pfn_sm120_cuEventElapsedTime cuEventElapsedTime;
    pfn_sm120_cuGetErrorName cuGetErrorName;
} sm120_cu_t;

static sm120_cu_t g_sm120_cu = {0};

static void* sm120_dlsym_any(void *lib, const char *a, const char *b) {
    void *s = dlsym(lib, a);
    if (!s && b) s = dlsym(lib, b);
    return s;
}

static const char* sm120_err_name(int rc) {
    if (g_sm120_cu.cuGetErrorName) {
        const char *n = NULL;
        if (g_sm120_cu.cuGetErrorName(rc, &n) == 0 && n) return n;
    }
    return "CUDA_ERROR";
}

static int sm120_cu_init(int *out_sm, int *out_l2, char *name_buf, size_t name_cap) {
    if (g_sm120_cu.initialized) {
        if (out_sm) *out_sm = g_sm120_cu.sm_arch;
        if (out_l2) *out_l2 = g_sm120_cu.l2_bytes;
        if (name_buf && name_cap > 0) snprintf(name_buf, name_cap, "%s", g_sm120_cu.dev_name);
        return g_sm120_cu.available;
    }
    g_sm120_cu.initialized = 1;
    const char *libs[] = {"libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1", "libcuda.so", NULL};
    void *lib = NULL;
    for (int i = 0; libs[i]; i++) {
        lib = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
        if (lib) break;
    }
    if (!lib) return 0;
    g_sm120_cu.lib = lib;
    g_sm120_cu.cuInit = (pfn_sm120_cuInit)dlsym(lib, "cuInit");
    g_sm120_cu.cuDeviceGet = (pfn_sm120_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    g_sm120_cu.cuDeviceGetName = (pfn_sm120_cuDeviceGetName)dlsym(lib, "cuDeviceGetName");
    g_sm120_cu.cuDeviceGetAttribute = (pfn_sm120_cuDeviceGetAttribute)dlsym(lib, "cuDeviceGetAttribute");
    g_sm120_cu.cuCtxGetCurrent = (pfn_sm120_cuCtxGetCurrent)dlsym(lib, "cuCtxGetCurrent");
    g_sm120_cu.cuDevicePrimaryCtxRetain = (pfn_sm120_cuDevicePrimaryCtxRetain)dlsym(lib, "cuDevicePrimaryCtxRetain");
    g_sm120_cu.cuCtxSetCurrent = (pfn_sm120_cuCtxSetCurrent)dlsym(lib, "cuCtxSetCurrent");
    g_sm120_cu.cuModuleLoadDataEx = (pfn_sm120_cuModuleLoadDataEx)dlsym(lib, "cuModuleLoadDataEx");
    g_sm120_cu.cuModuleUnload = (pfn_sm120_cuModuleUnload)dlsym(lib, "cuModuleUnload");
    g_sm120_cu.cuModuleGetFunction = (pfn_sm120_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
    g_sm120_cu.cuFuncGetAttribute = (pfn_sm120_cuFuncGetAttribute)dlsym(lib, "cuFuncGetAttribute");
    g_sm120_cu.cuMemAlloc = (pfn_sm120_cuMemAlloc)sm120_dlsym_any(lib, "cuMemAlloc_v2", "cuMemAlloc");
    g_sm120_cu.cuMemFree = (pfn_sm120_cuMemFree)sm120_dlsym_any(lib, "cuMemFree_v2", "cuMemFree");
    g_sm120_cu.cuMemcpyHtoD = (pfn_sm120_cuMemcpyHtoD)sm120_dlsym_any(lib, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    g_sm120_cu.cuMemcpyDtoH = (pfn_sm120_cuMemcpyDtoH)sm120_dlsym_any(lib, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
    g_sm120_cu.cuMemsetD32 = (pfn_sm120_cuMemsetD32)sm120_dlsym_any(lib, "cuMemsetD32_v2", "cuMemsetD32");
    g_sm120_cu.cuLaunchKernel = (pfn_sm120_cuLaunchKernel)dlsym(lib, "cuLaunchKernel");
    g_sm120_cu.cuCtxSynchronize = (pfn_sm120_cuCtxSynchronize)dlsym(lib, "cuCtxSynchronize");
    g_sm120_cu.cuEventCreate = (pfn_sm120_cuEventCreate)dlsym(lib, "cuEventCreate");
    g_sm120_cu.cuEventDestroy = (pfn_sm120_cuEventDestroy)sm120_dlsym_any(lib, "cuEventDestroy_v2", "cuEventDestroy");
    g_sm120_cu.cuEventRecord = (pfn_sm120_cuEventRecord)dlsym(lib, "cuEventRecord");
    g_sm120_cu.cuEventSynchronize = (pfn_sm120_cuEventSynchronize)dlsym(lib, "cuEventSynchronize");
    g_sm120_cu.cuEventElapsedTime = (pfn_sm120_cuEventElapsedTime)dlsym(lib, "cuEventElapsedTime");
    g_sm120_cu.cuGetErrorName = (pfn_sm120_cuGetErrorName)dlsym(lib, "cuGetErrorName");

    if (!g_sm120_cu.cuInit || !g_sm120_cu.cuDeviceGet || !g_sm120_cu.cuDeviceGetAttribute ||
        !g_sm120_cu.cuCtxGetCurrent || !g_sm120_cu.cuDevicePrimaryCtxRetain || !g_sm120_cu.cuCtxSetCurrent ||
        !g_sm120_cu.cuModuleLoadDataEx || !g_sm120_cu.cuModuleUnload || !g_sm120_cu.cuModuleGetFunction ||
        !g_sm120_cu.cuFuncGetAttribute || !g_sm120_cu.cuMemAlloc || !g_sm120_cu.cuMemFree ||
        !g_sm120_cu.cuMemcpyHtoD || !g_sm120_cu.cuMemcpyDtoH || !g_sm120_cu.cuMemsetD32 ||
        !g_sm120_cu.cuLaunchKernel || !g_sm120_cu.cuCtxSynchronize ||
        !g_sm120_cu.cuEventCreate || !g_sm120_cu.cuEventDestroy || !g_sm120_cu.cuEventRecord ||
        !g_sm120_cu.cuEventSynchronize || !g_sm120_cu.cuEventElapsedTime) {
        return 0;
    }
    if (g_sm120_cu.cuInit(0) != 0) return 0;
    int dev = 0;
    if (g_sm120_cu.cuDeviceGet(&dev, 0) != 0) return 0;
    int major = 0, minor = 0, l2 = 0;
    g_sm120_cu.cuDeviceGetAttribute(&major, 75, dev);
    g_sm120_cu.cuDeviceGetAttribute(&minor, 76, dev);
    g_sm120_cu.cuDeviceGetAttribute(&l2, 38, dev);
    g_sm120_cu.device = dev;
    g_sm120_cu.sm_arch = major * 10 + minor;
    g_sm120_cu.l2_bytes = l2;
    if (g_sm120_cu.cuDeviceGetName) {
        g_sm120_cu.cuDeviceGetName(g_sm120_cu.dev_name, sizeof(g_sm120_cu.dev_name), dev);
    }
    g_sm120_cu.available = 1;
    if (out_sm) *out_sm = g_sm120_cu.sm_arch;
    if (out_l2) *out_l2 = g_sm120_cu.l2_bytes;
    if (name_buf && name_cap > 0) snprintf(name_buf, name_cap, "%s", g_sm120_cu.dev_name);
    return 1;
}

static int sm120_ensure_ctx(char *errbuf, size_t errcap) {
    void *ctx = NULL;
    int rc = g_sm120_cu.cuCtxGetCurrent(&ctx);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuCtxGetCurrent: %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    if (!ctx) {
        rc = g_sm120_cu.cuDevicePrimaryCtxRetain(&ctx, g_sm120_cu.device);
        if (rc != 0) {
            snprintf(errbuf, errcap, "cuDevicePrimaryCtxRetain: %s (%d)", sm120_err_name(rc), rc);
            return rc;
        }
        rc = g_sm120_cu.cuCtxSetCurrent(ctx);
        if (rc != 0) {
            snprintf(errbuf, errcap, "cuCtxSetCurrent: %s (%d)", sm120_err_name(rc), rc);
            return rc;
        }
    }
    return 0;
}

static int sm120_load_cubin(
    const void *image, const char *entry,
    void **out_mod, void **out_fn,
    int *out_local, int *out_regs, int *out_shared,
    char *errbuf, size_t errcap)
{
    int rc = sm120_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    char logbuf[1024];
    memset(logbuf, 0, sizeof(logbuf));
    int opts[2] = {5, 6};
    void *vals[2] = {(void*)logbuf, (void*)(uintptr_t)(sizeof(logbuf)-1)};
    void *mod = NULL;
    rc = g_sm120_cu.cuModuleLoadDataEx(&mod, image, 2, opts, vals);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuModuleLoadDataEx: %s (%d): %s", sm120_err_name(rc), rc, logbuf);
        return rc;
    }
    void *fn = NULL;
    rc = g_sm120_cu.cuModuleGetFunction(&fn, mod, entry);
    if (rc != 0) {
        g_sm120_cu.cuModuleUnload(mod);
        snprintf(errbuf, errcap, "cuModuleGetFunction(%s): %s (%d)", entry, sm120_err_name(rc), rc);
        return rc;
    }
    g_sm120_cu.cuFuncGetAttribute(out_local, 3, fn);
    g_sm120_cu.cuFuncGetAttribute(out_regs, 4, fn);
    g_sm120_cu.cuFuncGetAttribute(out_shared, 1, fn);
    *out_mod = mod;
    *out_fn = fn;
    return 0;
}

static void sm120_unload(void *mod) {
    if (mod && g_sm120_cu.available) {
        char e[64];
        if (sm120_ensure_ctx(e, sizeof(e)) == 0) g_sm120_cu.cuModuleUnload(mod);
    }
}

static int sm120_alloc_htod(const void *host, size_t nbytes, uint64_t *out_dev, char *errbuf, size_t errcap) {
    int rc = sm120_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    uint64_t d = 0;
    size_t sz = nbytes > 0 ? nbytes : 4;
    rc = g_sm120_cu.cuMemAlloc(&d, sz);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuMemAlloc(%zu): %s (%d)", sz, sm120_err_name(rc), rc);
        return rc;
    }
    if (host && nbytes > 0) {
        rc = g_sm120_cu.cuMemcpyHtoD(d, host, nbytes);
        if (rc != 0) {
            g_sm120_cu.cuMemFree(d);
            snprintf(errbuf, errcap, "cuMemcpyHtoD: %s (%d)", sm120_err_name(rc), rc);
            return rc;
        }
    }
    *out_dev = d;
    return 0;
}

static int sm120_dtoh(void *host, uint64_t dev, size_t nbytes, char *errbuf, size_t errcap) {
    int rc = sm120_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    if (nbytes == 0) return 0;
    rc = g_sm120_cu.cuMemcpyDtoH(host, dev, nbytes);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuMemcpyDtoH: %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    return 0;
}

static void sm120_free(uint64_t dev) {
    if (dev && g_sm120_cu.available) g_sm120_cu.cuMemFree(dev);
}

static int sm120_launch_once(
    void *fn,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem,
    const uint64_t *ptrs, int nptrs,
    const uint32_t *scalars, int nscalars,
    const uint8_t *is_scalar, int nargs,
    char *errbuf, size_t errcap)
{
    int rc = sm120_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    uint64_t pvals[16];
    uint32_t svals[16];
    void *params[16];
    int pi = 0, si = 0;
    for (int i = 0; i < nargs; i++) {
        if (is_scalar[i]) {
            svals[si] = scalars[si];
            params[i] = &svals[si++];
        } else {
            pvals[pi] = ptrs[pi];
            params[i] = &pvals[pi++];
        }
    }
    rc = g_sm120_cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem, NULL, params, NULL);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuLaunchKernel: %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    rc = g_sm120_cu.cuCtxSynchronize();
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuCtxSynchronize: %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    return 0;
}

static int sm120_launch_coldl2_timed(
    void *fn,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem,
    const uint64_t *ptrs, int nptrs,
    const uint32_t *scalars, int nscalars,
    const uint8_t *is_scalar, int nargs,
    uint64_t flush_dev, size_t flush_u32_count, unsigned int flush_val,
    float *out_us,
    char *errbuf, size_t errcap)
{
    int rc = sm120_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    uint64_t pvals[16];
    uint32_t svals[16];
    void *params[16];
    int pi = 0, si = 0;
    for (int i = 0; i < nargs; i++) {
        if (is_scalar[i]) {
            svals[si] = scalars[si];
            params[i] = &svals[si++];
        } else {
            pvals[pi] = ptrs[pi];
            params[i] = &pvals[pi++];
        }
    }
    rc = g_sm120_cu.cuMemsetD32(flush_dev, flush_val, flush_u32_count);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuMemsetD32(L2 flush): %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    void *ev_start = NULL, *ev_stop = NULL;
    rc = g_sm120_cu.cuEventCreate(&ev_start, 0);
    if (rc != 0) {
        snprintf(errbuf, errcap, "cuEventCreate(start): %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    rc = g_sm120_cu.cuEventCreate(&ev_stop, 0);
    if (rc != 0) {
        g_sm120_cu.cuEventDestroy(ev_start);
        snprintf(errbuf, errcap, "cuEventCreate(stop): %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    rc = g_sm120_cu.cuEventRecord(ev_start, NULL);
    if (rc == 0) {
        rc = g_sm120_cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem, NULL, params, NULL);
    }
    if (rc == 0) {
        rc = g_sm120_cu.cuEventRecord(ev_stop, NULL);
    }
    if (rc == 0) {
        rc = g_sm120_cu.cuEventSynchronize(ev_stop);
    }
    float ms = 0.0f;
    if (rc == 0) {
        rc = g_sm120_cu.cuEventElapsedTime(&ms, ev_start, ev_stop);
    }
    g_sm120_cu.cuEventDestroy(ev_start);
    g_sm120_cu.cuEventDestroy(ev_stop);
    if (rc != 0) {
        snprintf(errbuf, errcap, "coldl2 timed launch: %s (%d)", sm120_err_name(rc), rc);
        return rc;
    }
    *out_us = ms * 1000.0f;
    return 0;
}
*/
import "C"

import (
	"fmt"
	"strings"
	"unsafe"
)

type sm120KernelHandle struct {
	mod         unsafe.Pointer
	fn          unsafe.Pointer
	localBytes  int
	numRegs     int
	sharedBytes int
}

func sm120DriverInit() (bool, string, int, int) {
	var sm, l2 C.int
	var nameBuf [128]C.char
	if C.sm120_cu_init(&sm, &l2, &nameBuf[0], C.size_t(len(nameBuf))) == 0 {
		return false, "", 0, 0
	}
	return true, strings.TrimSpace(C.GoString(&nameBuf[0])), int(sm), int(l2)
}

func sm120DriverLoadCubin(cubin []byte, entry string) (*sm120KernelHandle, error) {
	cEntry := C.CString(entry)
	defer C.free(unsafe.Pointer(cEntry))
	var mod, fn unsafe.Pointer
	var localBytes, numRegs, sharedBytes C.int
	var errBuf [512]C.char
	rc := C.sm120_load_cubin(
		unsafe.Pointer(&cubin[0]), cEntry,
		&mod, &fn, &localBytes, &numRegs, &sharedBytes,
		&errBuf[0], C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, fmt.Errorf("sm120_load_cubin(%s): %s", entry, C.GoString(&errBuf[0]))
	}
	return &sm120KernelHandle{
		mod:         mod,
		fn:          fn,
		localBytes:  int(localBytes),
		numRegs:     int(numRegs),
		sharedBytes: int(sharedBytes),
	}, nil
}

func (h *sm120KernelHandle) close() {
	if h != nil && h.mod != nil {
		C.sm120_unload(h.mod)
		h.mod = nil
		h.fn = nil
	}
}

func sm120DriverAllocHtoD(host unsafe.Pointer, nbytes int) (uint64, error) {
	var dev C.uint64_t
	var errBuf [256]C.char
	if rc := C.sm120_alloc_htod(host, C.size_t(nbytes), &dev, &errBuf[0], C.size_t(len(errBuf))); rc != 0 {
		return 0, fmt.Errorf("sm120_alloc_htod(%d): %s", nbytes, C.GoString(&errBuf[0]))
	}
	return uint64(dev), nil
}

func sm120DriverDtoH(host unsafe.Pointer, dev uint64, nbytes int) error {
	var errBuf [256]C.char
	if rc := C.sm120_dtoh(host, C.uint64_t(dev), C.size_t(nbytes), &errBuf[0], C.size_t(len(errBuf))); rc != 0 {
		return fmt.Errorf("sm120_dtoh(%d): %s", nbytes, C.GoString(&errBuf[0]))
	}
	return nil
}

func sm120DriverFree(dev uint64) {
	C.sm120_free(C.uint64_t(dev))
}

func sm120DriverLaunchOnce(
	fn unsafe.Pointer,
	gx, gy, gz, bx, by, bz, smem uint32,
	ptrs []uint64, scalars []uint32, isScalar []uint8,
) error {
	var pPtr *C.uint64_t
	if len(ptrs) > 0 {
		pPtr = (*C.uint64_t)(unsafe.Pointer(&ptrs[0]))
	}
	var sPtr *C.uint32_t
	if len(scalars) > 0 {
		sPtr = (*C.uint32_t)(unsafe.Pointer(&scalars[0]))
	}
	var mPtr *C.uint8_t
	if len(isScalar) > 0 {
		mPtr = (*C.uint8_t)(unsafe.Pointer(&isScalar[0]))
	}
	var errBuf [256]C.char
	rc := C.sm120_launch_once(
		fn,
		C.uint(gx), C.uint(gy), C.uint(gz),
		C.uint(bx), C.uint(by), C.uint(bz),
		C.uint(smem),
		pPtr, C.int(len(ptrs)),
		sPtr, C.int(len(scalars)),
		mPtr, C.int(len(isScalar)),
		&errBuf[0], C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return fmt.Errorf("sm120_launch_once: %s", C.GoString(&errBuf[0]))
	}
	return nil
}

func sm120DriverLaunchColdL2Timed(
	fn unsafe.Pointer,
	gx, gy, gz, bx, by, bz, smem uint32,
	ptrs []uint64, scalars []uint32, isScalar []uint8,
	flushDev uint64, flushU32 int, flushVal uint32,
) (float64, error) {
	var pPtr *C.uint64_t
	if len(ptrs) > 0 {
		pPtr = (*C.uint64_t)(unsafe.Pointer(&ptrs[0]))
	}
	var sPtr *C.uint32_t
	if len(scalars) > 0 {
		sPtr = (*C.uint32_t)(unsafe.Pointer(&scalars[0]))
	}
	var mPtr *C.uint8_t
	if len(isScalar) > 0 {
		mPtr = (*C.uint8_t)(unsafe.Pointer(&isScalar[0]))
	}
	var us C.float
	var errBuf [256]C.char
	rc := C.sm120_launch_coldl2_timed(
		fn,
		C.uint(gx), C.uint(gy), C.uint(gz),
		C.uint(bx), C.uint(by), C.uint(bz),
		C.uint(smem),
		pPtr, C.int(len(ptrs)),
		sPtr, C.int(len(scalars)),
		mPtr, C.int(len(isScalar)),
		C.uint64_t(flushDev), C.size_t(flushU32), C.uint(flushVal),
		&us,
		&errBuf[0], C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return 0, fmt.Errorf("sm120_launch_coldl2_timed: %s", C.GoString(&errBuf[0]))
	}
	return float64(us), nil
}
