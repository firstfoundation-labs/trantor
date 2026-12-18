//go:build (cuda || tir_hw) && cgo

package compute

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*pfn_cuInit)(unsigned int);
typedef int (*pfn_cuDeviceGet)(int*, int);
typedef int (*pfn_cuDeviceGetAttribute)(int*, int, int);
typedef int (*pfn_cuCtxGetCurrent)(void**);
typedef int (*pfn_cuDevicePrimaryCtxRetain)(void**, int);
typedef int (*pfn_cuCtxSetCurrent)(void*);
typedef int (*pfn_cuModuleLoadDataEx)(void**, const void*, unsigned int, int*, void**);
typedef int (*pfn_cuModuleUnload)(void*);
typedef int (*pfn_cuModuleGetFunction)(void**, void*, const char*);
typedef int (*pfn_cuFuncGetAttribute)(int*, int, void*);
typedef int (*pfn_cuMemAlloc)(uint64_t*, size_t);
typedef int (*pfn_cuMemFree)(uint64_t);
typedef int (*pfn_cuMemcpyHtoD)(uint64_t, const void*, size_t);
typedef int (*pfn_cuMemcpyDtoH)(void*, uint64_t, size_t);
typedef int (*pfn_cuLaunchKernel)(
    void*, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void*, void**, void**);
typedef int (*pfn_cuCtxSynchronize)(void);
typedef int (*pfn_cuGetErrorName)(int, const char**);

typedef struct {
    int initialized;
    int available;
    int device;
    int sm_arch;
    void *lib;
    pfn_cuInit cuInit;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_cuCtxGetCurrent cuCtxGetCurrent;
    pfn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    pfn_cuCtxSetCurrent cuCtxSetCurrent;
    pfn_cuModuleLoadDataEx cuModuleLoadDataEx;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuFuncGetAttribute cuFuncGetAttribute;
    pfn_cuMemAlloc cuMemAlloc;
    pfn_cuMemFree cuMemFree;
    pfn_cuMemcpyHtoD cuMemcpyHtoD;
    pfn_cuMemcpyDtoH cuMemcpyDtoH;
    pfn_cuLaunchKernel cuLaunchKernel;
    pfn_cuCtxSynchronize cuCtxSynchronize;
    pfn_cuGetErrorName cuGetErrorName;
} tir_cu_drv_t;

static tir_cu_drv_t g_tir_cu = {0};

static const char* tir_cu_err_name(int rc) {
    if (g_tir_cu.cuGetErrorName != NULL) {
        const char *name = NULL;
        if (g_tir_cu.cuGetErrorName(rc, &name) == 0 && name != NULL) {
            return name;
        }
    }
    return "CUDA_ERROR";
}

static void tir_cu_fmt_err(char *buf, size_t cap, const char *op, int rc) {
    if (buf == NULL || cap == 0) return;
    snprintf(buf, cap, "%s failed: %s (%d)", op, tir_cu_err_name(rc), rc);
}

static void* tir_cu_dlsym_any(void *lib, const char *primary, const char *fallback) {
    void *sym = dlsym(lib, primary);
    if (sym == NULL && fallback != NULL) {
        sym = dlsym(lib, fallback);
    }
    return sym;
}

static int tir_cu_init(int *out_sm_arch) {
    if (g_tir_cu.initialized) {
        if (out_sm_arch != NULL) *out_sm_arch = g_tir_cu.sm_arch;
        return g_tir_cu.available;
    }
    g_tir_cu.initialized = 1;
    g_tir_cu.available = 0;

    const char *libs[] = {
        "libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "libcuda.so",
        NULL
    };
    void *lib = NULL;
    for (int i = 0; libs[i] != NULL; i++) {
        lib = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
        if (lib != NULL) break;
    }
    if (lib == NULL) {
        return 0;
    }
    g_tir_cu.lib = lib;
    g_tir_cu.cuInit = (pfn_cuInit)dlsym(lib, "cuInit");
    g_tir_cu.cuDeviceGet = (pfn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    g_tir_cu.cuDeviceGetAttribute = (pfn_cuDeviceGetAttribute)dlsym(lib, "cuDeviceGetAttribute");
    g_tir_cu.cuCtxGetCurrent = (pfn_cuCtxGetCurrent)dlsym(lib, "cuCtxGetCurrent");
    g_tir_cu.cuDevicePrimaryCtxRetain = (pfn_cuDevicePrimaryCtxRetain)dlsym(lib, "cuDevicePrimaryCtxRetain");
    g_tir_cu.cuCtxSetCurrent = (pfn_cuCtxSetCurrent)dlsym(lib, "cuCtxSetCurrent");
    g_tir_cu.cuModuleLoadDataEx = (pfn_cuModuleLoadDataEx)dlsym(lib, "cuModuleLoadDataEx");
    g_tir_cu.cuModuleUnload = (pfn_cuModuleUnload)dlsym(lib, "cuModuleUnload");
    g_tir_cu.cuModuleGetFunction = (pfn_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
    g_tir_cu.cuFuncGetAttribute = (pfn_cuFuncGetAttribute)dlsym(lib, "cuFuncGetAttribute");
    g_tir_cu.cuMemAlloc = (pfn_cuMemAlloc)tir_cu_dlsym_any(lib, "cuMemAlloc_v2", "cuMemAlloc");
    g_tir_cu.cuMemFree = (pfn_cuMemFree)tir_cu_dlsym_any(lib, "cuMemFree_v2", "cuMemFree");
    g_tir_cu.cuMemcpyHtoD = (pfn_cuMemcpyHtoD)tir_cu_dlsym_any(lib, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    g_tir_cu.cuMemcpyDtoH = (pfn_cuMemcpyDtoH)tir_cu_dlsym_any(lib, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
    g_tir_cu.cuLaunchKernel = (pfn_cuLaunchKernel)dlsym(lib, "cuLaunchKernel");
    g_tir_cu.cuCtxSynchronize = (pfn_cuCtxSynchronize)dlsym(lib, "cuCtxSynchronize");
    g_tir_cu.cuGetErrorName = (pfn_cuGetErrorName)dlsym(lib, "cuGetErrorName");

    if (!g_tir_cu.cuInit || !g_tir_cu.cuDeviceGet || !g_tir_cu.cuDeviceGetAttribute ||
        !g_tir_cu.cuCtxGetCurrent || !g_tir_cu.cuDevicePrimaryCtxRetain || !g_tir_cu.cuCtxSetCurrent ||
        !g_tir_cu.cuModuleLoadDataEx || !g_tir_cu.cuModuleUnload || !g_tir_cu.cuModuleGetFunction ||
        !g_tir_cu.cuFuncGetAttribute || !g_tir_cu.cuMemAlloc || !g_tir_cu.cuMemFree ||
        !g_tir_cu.cuMemcpyHtoD || !g_tir_cu.cuMemcpyDtoH || !g_tir_cu.cuLaunchKernel ||
        !g_tir_cu.cuCtxSynchronize) {
        return 0;
    }

    if (g_tir_cu.cuInit(0) != 0) {
        return 0;
    }
    int dev = 0;
    if (g_tir_cu.cuDeviceGet(&dev, 0) != 0) {
        return 0;
    }
    int major = 0, minor = 0;
    if (g_tir_cu.cuDeviceGetAttribute(&major, 75, dev) == 0 &&
        g_tir_cu.cuDeviceGetAttribute(&minor, 76, dev) == 0) {
        g_tir_cu.sm_arch = major * 10 + minor;
    }
    g_tir_cu.device = dev;
    g_tir_cu.available = 1;
    if (out_sm_arch != NULL) *out_sm_arch = g_tir_cu.sm_arch;
    return 1;
}

static int tir_cu_ensure_ctx(char *errbuf, size_t errcap) {
    if (!g_tir_cu.available) {
        if (errbuf && errcap > 0) snprintf(errbuf, errcap, "cuda driver api unavailable");
        return -1;
    }
    void *ctx = NULL;
    int rc = g_tir_cu.cuCtxGetCurrent(&ctx);
    if (rc != 0) {
        tir_cu_fmt_err(errbuf, errcap, "cuCtxGetCurrent", rc);
        return rc;
    }
    if (ctx == NULL) {
        rc = g_tir_cu.cuDevicePrimaryCtxRetain(&ctx, g_tir_cu.device);
        if (rc != 0) {
            tir_cu_fmt_err(errbuf, errcap, "cuDevicePrimaryCtxRetain", rc);
            return rc;
        }
        rc = g_tir_cu.cuCtxSetCurrent(ctx);
        if (rc != 0) {
            tir_cu_fmt_err(errbuf, errcap, "cuCtxSetCurrent", rc);
            return rc;
        }
    }
    return 0;
}

static int tir_cu_load_module_and_func(
    const void *image,
    const char *entry,
    void **out_mod,
    void **out_func,
    int *out_local_bytes,
    int *out_num_regs,
    int *out_shared_bytes,
    char *errbuf,
    size_t errcap)
{
    int rc = tir_cu_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;

    char jit_err[1024];
    memset(jit_err, 0, sizeof(jit_err));
    int opts[2] = {5, 6}; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    void *opt_vals[2] = { (void*)jit_err, (void*)(uintptr_t)(sizeof(jit_err) - 1) };

    void *mod = NULL;
    rc = g_tir_cu.cuModuleLoadDataEx(&mod, image, 2, opts, opt_vals);
    if (rc != 0) {
        if (jit_err[0] != '\0') {
            snprintf(errbuf, errcap, "cuModuleLoadDataEx failed: %s (%d): %s", tir_cu_err_name(rc), rc, jit_err);
        } else {
            tir_cu_fmt_err(errbuf, errcap, "cuModuleLoadDataEx", rc);
        }
        return rc;
    }

    void *fn = NULL;
    rc = g_tir_cu.cuModuleGetFunction(&fn, mod, entry);
    if (rc != 0) {
        g_tir_cu.cuModuleUnload(mod);
        snprintf(errbuf, errcap, "cuModuleGetFunction(%s) failed: %s (%d)", entry, tir_cu_err_name(rc), rc);
        return rc;
    }

    int local_bytes = 0, num_regs = 0, shared_bytes = 0;
    rc = g_tir_cu.cuFuncGetAttribute(&local_bytes, 3, fn); // CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
    if (rc != 0) {
        g_tir_cu.cuModuleUnload(mod);
        tir_cu_fmt_err(errbuf, errcap, "cuFuncGetAttribute(LOCAL_SIZE_BYTES)", rc);
        return rc;
    }
    rc = g_tir_cu.cuFuncGetAttribute(&num_regs, 4, fn); // CU_FUNC_ATTRIBUTE_NUM_REGS
    if (rc != 0) {
        g_tir_cu.cuModuleUnload(mod);
        tir_cu_fmt_err(errbuf, errcap, "cuFuncGetAttribute(NUM_REGS)", rc);
        return rc;
    }
    rc = g_tir_cu.cuFuncGetAttribute(&shared_bytes, 1, fn); // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
    if (rc != 0) {
        g_tir_cu.cuModuleUnload(mod);
        tir_cu_fmt_err(errbuf, errcap, "cuFuncGetAttribute(SHARED_SIZE_BYTES)", rc);
        return rc;
    }

    *out_mod = mod;
    *out_func = fn;
    *out_local_bytes = local_bytes;
    *out_num_regs = num_regs;
    *out_shared_bytes = shared_bytes;
    return 0;
}

static void tir_cu_unload_module(void *mod) {
    if (mod != NULL && g_tir_cu.available && g_tir_cu.cuModuleUnload != NULL) {
        char errbuf[64];
        if (tir_cu_ensure_ctx(errbuf, sizeof(errbuf)) == 0) {
            g_tir_cu.cuModuleUnload(mod);
        }
    }
}

static int tir_cu_alloc_and_copy_htod(const void *host, size_t nbytes, uint64_t *out_dev, char *errbuf, size_t errcap) {
    int rc = tir_cu_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    uint64_t dptr = 0;
    size_t alloc_bytes = nbytes > 0 ? nbytes : 4;
    rc = g_tir_cu.cuMemAlloc(&dptr, alloc_bytes);
    if (rc != 0) {
        tir_cu_fmt_err(errbuf, errcap, "cuMemAlloc", rc);
        return rc;
    }
    if (host != NULL && nbytes > 0) {
        rc = g_tir_cu.cuMemcpyHtoD(dptr, host, nbytes);
        if (rc != 0) {
            g_tir_cu.cuMemFree(dptr);
            tir_cu_fmt_err(errbuf, errcap, "cuMemcpyHtoD", rc);
            return rc;
        }
    }
    *out_dev = dptr;
    return 0;
}

static int tir_cu_copy_dtoh(void *host, uint64_t dev, size_t nbytes, char *errbuf, size_t errcap) {
    int rc = tir_cu_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    if (nbytes == 0) return 0;
    rc = g_tir_cu.cuMemcpyDtoH(host, dev, nbytes);
    if (rc != 0) {
        tir_cu_fmt_err(errbuf, errcap, "cuMemcpyDtoH", rc);
        return rc;
    }
    return 0;
}

static void tir_cu_free(uint64_t dev) {
    if (dev != 0 && g_tir_cu.available && g_tir_cu.cuMemFree != NULL) {
        g_tir_cu.cuMemFree(dev);
    }
}

static int tir_cu_launch_args(
    void *hfunc,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem,
    const uint64_t *ptrs, int nptrs,
    const uint32_t *scalars, int nscalars,
    const uint8_t *arg_is_scalar, int nargs,
    char *errbuf, size_t errcap)
{
    int rc = tir_cu_ensure_ctx(errbuf, errcap);
    if (rc != 0) return rc;
    if (nargs <= 0 || nargs > 16 || nptrs > 16 || nscalars > 16) {
        snprintf(errbuf, errcap, "invalid kernel arg count: nargs=%d nptrs=%d nscalars=%d", nargs, nptrs, nscalars);
        return -1;
    }
    uint64_t ptr_vals[16];
    uint32_t scalar_vals[16];
    void *params[16];
    int pi = 0, si = 0;
    for (int i = 0; i < nargs; i++) {
        if (arg_is_scalar[i]) {
            if (si >= nscalars) {
                snprintf(errbuf, errcap, "scalar arg index overflow");
                return -1;
            }
            scalar_vals[si] = scalars[si];
            params[i] = &scalar_vals[si];
            si++;
        } else {
            if (pi >= nptrs) {
                snprintf(errbuf, errcap, "pointer arg index overflow");
                return -1;
            }
            ptr_vals[pi] = ptrs[pi];
            params[i] = &ptr_vals[pi];
            pi++;
        }
    }
    rc = g_tir_cu.cuLaunchKernel(hfunc, gx, gy, gz, bx, by, bz, smem, NULL, params, NULL);
    if (rc != 0) {
        tir_cu_fmt_err(errbuf, errcap, "cuLaunchKernel", rc);
        return rc;
    }
    rc = g_tir_cu.cuCtxSynchronize();
    if (rc != 0) {
        tir_cu_fmt_err(errbuf, errcap, "cuCtxSynchronize", rc);
        return rc;
    }
    return 0;
}
*/
import "C"

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
	"unsafe"

	"firstfoundation.si/trantor/internal/compute/cubinelf"
)

var tirCUDAMu sync.Mutex

func tirCUDAInit() (bool, int) {
	tirCUDAMu.Lock()
	defer tirCUDAMu.Unlock()
	var sm C.int
	avail := C.tir_cu_init(&sm) != 0
	return avail, int(sm)
}

func TIRMicroIRCUDAAvailable() bool {
	avail, _ := tirCUDAInit()
	return avail
}

type TIRMicroIRLiveExecutor struct {
	mu              sync.Mutex
	bundle          TIRMicroIRBundleV1
	entry           string
	arch            string
	deviceSM        int
	compiler        string
	cubinSHA256     string
	cubinBytes      int
	auditReport     cubinelf.Cubin7VectorReport
	localSpillBytes int
	numRegs         int
	sharedSizeBytes int
	mod             unsafe.Pointer
	fn              unsafe.Pointer
	closed          bool
}

func NewTIRMicroIRLiveExecutor(bundle TIRMicroIRBundleV1) (*TIRMicroIRLiveExecutor, error) {
	if err := ValidateTIRMicroIRBundle(bundle); err != nil {
		return nil, err
	}
	avail, devSM := tirCUDAInit()
	if !avail {
		return nil, ErrTIRMicroIRCUDAUnavailable
	}

	entry := resolveMicroIRCUDAEntry(bundle)
	arch := effectiveMicroIRCompileArch(bundle.Arch, devSM)

	cubin, compiler, err := compileMicroIRBundleToCubin(bundle, arch)
	if err != nil {
		return nil, err
	}

	expectedSM := parseSMArchUint32(arch)
	maxRegs := uint32(microIRScheduleInt(bundle.Schedule, "max_regs", DefaultHotReloadMaxRegs))
	if maxRegs == 0 || maxRegs > DefaultHotReloadMaxRegs {
		maxRegs = DefaultHotReloadMaxRegs
	}
	schedShared := microIRScheduleInt(bundle.Schedule, "shared_mem_bytes", 0)
	maxShared := uint64(DefaultHotReloadMaxSharedBytes)
	if schedShared > 0 && uint64(schedShared) > maxShared {
		maxShared = uint64(schedShared)
	}

	auditReport, auditErr := cubinelf.AuditCubin7Vector(cubin, cubinelf.CubinAuditSpec{
		Entry:          entry,
		ExpectedSM:     expectedSM,
		ABI:            cubinelf.ABIProfileAny,
		MaxRegs:        maxRegs,
		MaxSharedBytes: maxShared,
	})
	if auditErr != nil {
		return nil, fmt.Errorf("compute: tir microir cubin Stage-B 7-vector audit failed for %s (%s): %w", bundle.OpID, entry, auditErr)
	}
	if auditReport.FrameSize != 0 || auditReport.LocalBytes != 0 {
		return nil, fmt.Errorf("compute: tir microir cubin has non-zero local spill: eiattr_frame_size=%d local_bytes=%d", auditReport.FrameSize, auditReport.LocalBytes)
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	tirCUDAMu.Lock()
	defer tirCUDAMu.Unlock()

	cEntry := C.CString(entry)
	defer C.free(unsafe.Pointer(cEntry))

	var mod, fn unsafe.Pointer
	var localBytes, numRegs, sharedBytes C.int
	var errBuf [1024]C.char
	rc := C.tir_cu_load_module_and_func(
		unsafe.Pointer(&cubin[0]),
		cEntry,
		&mod,
		&fn,
		&localBytes,
		&numRegs,
		&sharedBytes,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, fmt.Errorf("compute: load tir microir cubin %s: %s", entry, strings.TrimSpace(C.GoString(&errBuf[0])))
	}
	if int(localBytes) != 0 {
		C.tir_cu_unload_module(mod)
		return nil, fmt.Errorf("compute: tir microir post-load CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES=%d (must be 0)", int(localBytes))
	}

	sum := sha256.Sum256(cubin)
	return &TIRMicroIRLiveExecutor{
		bundle:          bundle,
		entry:           entry,
		arch:            arch,
		deviceSM:        devSM,
		compiler:        compiler,
		cubinSHA256:     hex.EncodeToString(sum[:]),
		cubinBytes:      len(cubin),
		auditReport:     auditReport,
		localSpillBytes: int(localBytes),
		numRegs:         int(numRegs),
		sharedSizeBytes: int(sharedBytes),
		mod:             mod,
		fn:              fn,
	}, nil
}

func (e *TIRMicroIRLiveExecutor) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.mod == nil {
		return nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	tirCUDAMu.Lock()
	defer tirCUDAMu.Unlock()
	C.tir_cu_unload_module(e.mod)
	e.mod = nil
	e.fn = nil
	e.closed = true
	return nil
}

func (e *TIRMicroIRLiveExecutor) ExecuteCUDAKernel(ctx context.Context, req OpInvokeRequest) (TIRMicroIRCUDAHWReceipt, error) {
	if e == nil {
		return TIRMicroIRCUDAHWReceipt{}, ErrTIRMicroIRCUDAUnavailable
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return TIRMicroIRCUDAHWReceipt{}, err
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.fn == nil {
		return TIRMicroIRCUDAHWReceipt{}, fmt.Errorf("compute: tir microir cuda executor is closed")
	}

	op := OpID(strings.ToLower(strings.TrimSpace(string(e.bundle.OpID))))
	tol := e.bundle.ParityTol
	if tol <= 0 {
		tol = 1e-4
	}

	start := time.Now()
	var maxErr, maxOut float64
	var digest string
	var execErr error

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	tirCUDAMu.Lock()
	defer tirCUDAMu.Unlock()

	switch op {
	case MicroIROpFusedResidualRMSNorm:
		rows := req.Rows
		if rows <= 0 {
			rows = 4
		}
		dim := req.Cols
		if dim <= 0 {
			dim = 64
		}
		maxErr, maxOut, digest, execErr = e.execFusedResidualRMSNormLocked(rows, dim)
	case MicroIROpSwiGLUBF16GELULUT:
		n := req.Cols
		if n <= 0 {
			n = 128
		}
		useLUT := microIRScheduleBool(e.bundle.Schedule, "use_lut", true)
		maxErr, maxOut, digest, execErr = e.execSwiGLUBF16GELULUTLocked(n, useLUT)
	case MicroIROpQuant2RowGEMVQ80:
		rows := req.Rows
		if rows <= 0 {
			rows = 4
		}
		cols := req.Cols
		if cols <= 0 {
			cols = 64
		}
		maxErr, maxOut, digest, execErr = e.execQuant2RowGEMVQ80Locked(rows, cols)
	case MicroIROpQuant2RowGEMVQ4K:
		rows := req.Rows
		if rows <= 0 {
			rows = 4
		}
		cols := req.Cols
		if cols <= 0 {
			cols = 64
		}
		maxErr, maxOut, digest, execErr = e.execQuant2RowGEMVQ4KLocked(rows, cols)
	case MicroIROpRoPEQKNorm:
		numHeads := req.Rows
		if numHeads <= 0 {
			numHeads = 4
		}
		headDim := req.Cols
		if headDim <= 0 {
			headDim = 64
		}
		maxErr, maxOut, digest, execErr = e.execRoPEQKNormLocked(numHeads, headDim)
	case "native_graph_swiglu", "swiglu":
		maxErr, maxOut, digest, execErr = e.execNativeGraphSwiGLULocked(req.Rows, req.Cols)
	case "native_graph_mhc_rmsnorm_silu", "mhc_rmsnorm_silu":
		maxErr, maxOut, digest, execErr = e.execNativeGraphMHCRMSNormSiLULocked(req.Rows, req.Cols)
	default:
		return TIRMicroIRCUDAHWReceipt{}, fmt.Errorf("%w: %s", ErrTIRMicroIRUnsupportedOp, op)
	}

	elapsedUs := time.Since(start).Microseconds()
	receipt := TIRMicroIRCUDAHWReceipt{
		OpID:             op,
		Entry:            e.entry,
		Arch:             e.arch,
		DeviceSM:         e.deviceSM,
		Compiler:         e.compiler,
		CubinSHA256:      e.cubinSHA256,
		CubinBytes:       e.cubinBytes,
		StageBPassed:     e.auditReport.Passed,
		EIAttrFrameSize:  e.auditReport.FrameSize,
		LocalSpillBytes:  e.localSpillBytes,
		NumRegs:          e.numRegs,
		SharedSizeBytes:  e.sharedSizeBytes,
		AuditReport:      e.auditReport,
		MaxAbsErr:        maxErr,
		ParityTol:        tol,
		ParityPassed:     execErr == nil && !math.IsNaN(maxErr) && maxErr <= tol && maxOut > 0,
		MaxAbsGPUOutput:  maxOut,
		NonZeroOutput:    maxOut > 0,
		OutputDigest:     digest,
		ExecMicroseconds: elapsedUs,
	}
	if execErr != nil {
		return receipt, execErr
	}
	if maxOut <= 0 {
		return receipt, fmt.Errorf("%w: %s produced all-zero GPU output", ErrTIRMicroIRParityFailed, op)
	}
	if math.IsNaN(maxErr) || maxErr > tol {
		return receipt, fmt.Errorf("%w: %s max_abs_err=%g > tol=%g", ErrTIRMicroIRParityFailed, op, maxErr, tol)
	}
	return receipt, nil
}

func (e *TIRMicroIRLiveExecutor) Invoker() OpKernelInvokeFunc {
	return func(ctx context.Context, req OpInvokeRequest) (OpInvokeResult, error) {
		rec, err := e.ExecuteCUDAKernel(ctx, req)
		if err != nil {
			return OpInvokeResult{}, err
		}
		return OpInvokeResult{
			Backend:      OpBackendCUDA,
			Arch:         rec.Arch,
			Symbol:       rec.Entry,
			Source:       TIRBundleSchemaMicroIRV1,
			OutputDigest: rec.OutputDigest,
		}, nil
	}
}

func NewTIRMicroIRCUDAInvoker(bundle TIRMicroIRBundleV1) (OpKernelInvokeFunc, error) {
	exec, err := NewTIRMicroIRLiveExecutor(bundle)
	if err != nil {
		return nil, err
	}
	return exec.Invoker(), nil
}

func NewTIRMicroIRCUDAArtifactInvoker(art TIRBundleArtifact) (OpKernelInvokeFunc, error) {
	bundle := TIRMicroIRBundleV1{
		Schema:              TIRBundleSchemaMicroIRV1,
		OpID:                art.OpID,
		DType:               art.DType,
		Layout:              art.Layout,
		Arch:                art.Arch,
		Entry:               art.Entry,
		Backend:             OpBackendCUDA,
		Threads:             art.Threads,
		DynSmem:             art.DynSmem,
		LocalSpillBytes:     art.LocalSpillBytes,
		Grid:                art.Grid,
		Block:               art.Block,
		ParityTol:           art.ParityTol,
		ABISignature:        fmt.Sprintf("%s()", art.OpID),
		StageBDigest:        art.ImageSHA256,
		OracleReceiptSHA256: strings.Repeat("0", 64),
	}
	if bytes.Contains(art.Image, []byte("__global__")) {
		bundle.CUDASource = string(art.Image)
	} else {
		bundle.PTX = string(art.Image)
	}
	return NewTIRMicroIRCUDAInvoker(bundle)
}

func VerifyTIRMicroIRBundleCUDAHW(ctx context.Context, bundle TIRMicroIRBundleV1) (TIRMicroIRCUDAHWReceipt, error) {
	exec, err := NewTIRMicroIRLiveExecutor(bundle)
	if err != nil {
		return TIRMicroIRCUDAHWReceipt{}, err
	}
	defer exec.Close()
	return exec.ExecuteCUDAKernel(ctx, OpInvokeRequest{
		Key: OpDispatchKey{
			OpID:    bundle.OpID,
			DType:   bundle.DType,
			Layout:  bundle.Layout,
			Backend: OpBackendCUDA,
			Arch:    bundle.Arch,
		}.Normalized(),
	})
}

func ExecuteCUDAKernel(ctx context.Context, bundle TIRMicroIRBundleV1, req OpInvokeRequest) (TIRMicroIRCUDAHWReceipt, error) {
	exec, err := NewTIRMicroIRLiveExecutor(bundle)
	if err != nil {
		return TIRMicroIRCUDAHWReceipt{}, err
	}
	defer exec.Close()
	return exec.ExecuteCUDAKernel(ctx, req)
}

func (e *TIRMicroIRLiveExecutor) blockThreads(fallback int) uint32 {
	if e.bundle.Threads > 0 {
		return e.bundle.Threads
	}
	if e.bundle.Block[0] > 0 {
		return e.bundle.Block[0]
	}
	return uint32(microIRScheduleInt(e.bundle.Schedule, "block_threads", fallback))
}

func tirCUAllocFloat32(host []float32) (uint64, error) {
	var dptr C.uint64_t
	var errBuf [512]C.char
	var src unsafe.Pointer
	nbytes := C.size_t(len(host) * 4)
	if len(host) > 0 {
		src = unsafe.Pointer(&host[0])
	}
	rc := C.tir_cu_alloc_and_copy_htod(src, nbytes, &dptr, &errBuf[0], C.size_t(len(errBuf)))
	if rc != 0 {
		return 0, fmt.Errorf("compute: %s", strings.TrimSpace(C.GoString(&errBuf[0])))
	}
	return uint64(dptr), nil
}

func tirCUAllocBytes(host []byte) (uint64, error) {
	var dptr C.uint64_t
	var errBuf [512]C.char
	var src unsafe.Pointer
	nbytes := C.size_t(len(host))
	if len(host) > 0 {
		src = unsafe.Pointer(&host[0])
	}
	rc := C.tir_cu_alloc_and_copy_htod(src, nbytes, &dptr, &errBuf[0], C.size_t(len(errBuf)))
	if rc != 0 {
		return 0, fmt.Errorf("compute: %s", strings.TrimSpace(C.GoString(&errBuf[0])))
	}
	return uint64(dptr), nil
}

func tirCUCopyDtoHFloat32(dst []float32, dev uint64) error {
	if len(dst) == 0 {
		return nil
	}
	var errBuf [512]C.char
	rc := C.tir_cu_copy_dtoh(unsafe.Pointer(&dst[0]), C.uint64_t(dev), C.size_t(len(dst)*4), &errBuf[0], C.size_t(len(errBuf)))
	if rc != 0 {
		return fmt.Errorf("compute: %s", strings.TrimSpace(C.GoString(&errBuf[0])))
	}
	return nil
}

func (e *TIRMicroIRLiveExecutor) launchLocked(gx, bx uint32, ptrs []uint64, scalars []uint32, argIsScalar []uint8) error {
	var errBuf [512]C.char
	var cPtrs *C.uint64_t
	if len(ptrs) > 0 {
		cPtrs = (*C.uint64_t)(unsafe.Pointer(&ptrs[0]))
	}
	var cScalars *C.uint32_t
	if len(scalars) > 0 {
		cScalars = (*C.uint32_t)(unsafe.Pointer(&scalars[0]))
	}
	rc := C.tir_cu_launch_args(
		e.fn,
		C.uint(gx), 1, 1,
		C.uint(bx), 1, 1,
		0,
		cPtrs, C.int(len(ptrs)),
		cScalars, C.int(len(scalars)),
		(*C.uint8_t)(unsafe.Pointer(&argIsScalar[0])), C.int(len(argIsScalar)),
		&errBuf[0], C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return fmt.Errorf("compute: launch %s: %s", e.entry, strings.TrimSpace(C.GoString(&errBuf[0])))
	}
	return nil
}

func (e *TIRMicroIRLiveExecutor) execFusedResidualRMSNormLocked(rows, dim int) (float64, float64, string, error) {
	x := microIRPoisonedFloat32(rows*dim, 0)
	res := microIRPoisonedFloat32(rows*dim, 3)
	w := make([]float32, dim)
	wPat := []float32{1.1, 0.85, 1.35, 0.7, 1.0, 1.25, 0.9, 1.4}
	for i := range w {
		w[i] = wPat[i%len(wPat)]
	}
	out := make([]float32, rows*dim)
	resOut := make([]float32, rows*dim)

	dx, err := tirCUAllocFloat32(x)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dx))
	dres, err := tirCUAllocFloat32(res)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dres))
	dw, err := tirCUAllocFloat32(w)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dw))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))
	dresOut, err := tirCUAllocFloat32(resOut)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dresOut))

	bx := e.blockThreads(256)
	if err := e.launchLocked(
		uint32(rows), bx,
		[]uint64{dx, dres, dw, dout, dresOut},
		[]uint32{uint32(rows), uint32(dim)},
		[]uint8{0, 0, 0, 0, 0, 1, 1},
	); err != nil {
		return 0, 0, "", err
	}

	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	if err := tirCUCopyDtoHFloat32(resOut, dresOut); err != nil {
		return 0, 0, "", err
	}

	wantOut, wantRes := RefMicroIRFusedResidualRMSNormFP64(x, res, w, rows, dim, 1e-5)
	err1, max1, err := microIRCompareFloat32(out, wantOut)
	if err != nil {
		return err1, max1, "", err
	}
	err2, max2, err := microIRCompareFloat32(resOut, wantRes)
	if err != nil {
		return err2, max2, "", err
	}
	return math.Max(err1, err2), math.Max(max1, max2), microIRDigestFloat32(out, resOut), nil
}

func (e *TIRMicroIRLiveExecutor) execSwiGLUBF16GELULUTLocked(n int, useLUT bool) (float64, float64, string, error) {
	gate := microIRPoisonedFloat32(n, 0)
	up := microIRPoisonedFloat32(n, 2)
	out := make([]float32, n)

	dg, err := tirCUAllocFloat32(gate)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dg))
	du, err := tirCUAllocFloat32(up)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(du))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))

	bx := e.blockThreads(256)
	vecW := uint32(microIRScheduleInt(e.bundle.Schedule, "vector_width", 4))
	elemsPerBlock := bx * vecW
	gx := (uint32(n) + elemsPerBlock - 1) / elemsPerBlock
	if gx == 0 {
		gx = 1
	}
	if err := e.launchLocked(
		gx, bx,
		[]uint64{dg, du, dout},
		[]uint32{uint32(n)},
		[]uint8{0, 0, 0, 1},
	); err != nil {
		return 0, 0, "", err
	}

	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	want := RefMicroIRSwiGLUBF16GELULUTFP64(gate, up, useLUT)
	maxErr, maxOut, err := microIRCompareFloat32(out, want)
	return maxErr, maxOut, microIRDigestFloat32(out), err
}

func (e *TIRMicroIRLiveExecutor) execQuant2RowGEMVQ80Locked(rows, cols int) (float64, float64, string, error) {
	const blockSize = 32
	blocksPerRow := (cols + blockSize - 1) / blockSize
	splitK := microIRScheduleInt(e.bundle.Schedule, "split_k", 2)
	rowsPerWarp := microIRScheduleInt(e.bundle.Schedule, "rows_per_warp", 2)

	qwInt8 := make([]int8, rows*cols)
	qwBytes := make([]byte, rows*cols)
	qPat := []int8{1, 3, -1, 7, -5, 2, -3, 11}
	for i := range qwInt8 {
		v := qPat[(i+i/cols)%len(qPat)]
		qwInt8[i] = v
		qwBytes[i] = byte(v)
	}
	scales := make([]float32, rows*blocksPerRow)
	sPat := []float32{0.05, 0.09, 0.03, 0.11}
	for i := range scales {
		scales[i] = sPat[i%len(sPat)]
	}
	x := microIRPoisonedFloat32(cols, 1)
	partials := make([]float32, rows*splitK)
	out := make([]float32, rows)

	dqw, err := tirCUAllocBytes(qwBytes)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dqw))
	dsc, err := tirCUAllocFloat32(scales)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dsc))
	dx, err := tirCUAllocFloat32(x)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dx))
	dpart, err := tirCUAllocFloat32(partials)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dpart))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))

	bx := e.blockThreads(256)
	gx := uint32((rows + rowsPerWarp - 1) / rowsPerWarp)
	if gx == 0 {
		gx = 1
	}
	if err := e.launchLocked(
		gx, bx,
		[]uint64{dqw, dsc, dx, dpart, dout},
		[]uint32{uint32(rows), uint32(cols)},
		[]uint8{0, 0, 0, 0, 0, 1, 1},
	); err != nil {
		return 0, 0, "", err
	}

	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	want := RefMicroIRQuant2RowGEMVQ80FP64(qwInt8, scales, x, rows, cols, blockSize)
	maxErr, maxOut, err := microIRCompareFloat32(out, want)
	return maxErr, maxOut, microIRDigestFloat32(out), err
}

func (e *TIRMicroIRLiveExecutor) execQuant2RowGEMVQ4KLocked(rows, cols int) (float64, float64, string, error) {
	const blockSize = 32
	blocksPerRow := (cols + blockSize - 1) / blockSize
	splitK := microIRScheduleInt(e.bundle.Schedule, "split_k", 2)
	rowsPerWarp := microIRScheduleInt(e.bundle.Schedule, "rows_per_warp", 2)

	qw := make([]uint8, rows*cols)
	qPat := []uint8{9, 11, 7, 15, 3, 10, 5, 13}
	for i := range qw {
		qw[i] = qPat[(i+i/cols)%len(qPat)]
	}
	scales := make([]float32, rows*blocksPerRow)
	sPat := []float32{0.05, 0.09, 0.03, 0.11}
	for i := range scales {
		scales[i] = sPat[i%len(sPat)]
	}
	x := microIRPoisonedFloat32(cols, 1)
	partials := make([]float32, rows*splitK)
	out := make([]float32, rows)

	dqw, err := tirCUAllocBytes(qw)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dqw))
	dsc, err := tirCUAllocFloat32(scales)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dsc))
	dx, err := tirCUAllocFloat32(x)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dx))
	dpart, err := tirCUAllocFloat32(partials)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dpart))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))

	bx := e.blockThreads(256)
	gx := uint32((rows + rowsPerWarp - 1) / rowsPerWarp)
	if gx == 0 {
		gx = 1
	}
	if err := e.launchLocked(
		gx, bx,
		[]uint64{dqw, dsc, dx, dpart, dout},
		[]uint32{uint32(rows), uint32(cols)},
		[]uint8{0, 0, 0, 0, 0, 1, 1},
	); err != nil {
		return 0, 0, "", err
	}

	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	want := RefMicroIRQuant2RowGEMVQ4KFP64(qw, scales, x, rows, cols, blockSize)
	maxErr, maxOut, err := microIRCompareFloat32(out, want)
	return maxErr, maxOut, microIRDigestFloat32(out), err
}

func (e *TIRMicroIRLiveExecutor) execRoPEQKNormLocked(numHeads, headDim int) (float64, float64, string, error) {
	qk := microIRPoisonedFloat32(numHeads*headDim, 0)
	w := make([]float32, headDim)
	wPat := []float32{1.1, 0.85, 1.35, 0.7, 1.0, 1.25, 0.9, 1.4}
	for i := range w {
		w[i] = wPat[i%len(wPat)]
	}
	half := headDim / 2
	cosT := make([]float32, half)
	sinT := make([]float32, half)
	for i := 0; i < half; i++ {
		angle := float64(i+1) * 0.25
		cosT[i] = float32(math.Cos(angle))
		sinT[i] = float32(math.Sin(angle))
	}
	out := make([]float32, numHeads*headDim)

	dqk, err := tirCUAllocFloat32(qk)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dqk))
	dw, err := tirCUAllocFloat32(w)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dw))
	dcos, err := tirCUAllocFloat32(cosT)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dcos))
	dsin, err := tirCUAllocFloat32(sinT)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dsin))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))

	bx := e.blockThreads(128)
	if err := e.launchLocked(
		uint32(numHeads), bx,
		[]uint64{dqk, dw, dcos, dsin, dout},
		[]uint32{uint32(numHeads), uint32(headDim)},
		[]uint8{0, 0, 0, 0, 0, 1, 1},
	); err != nil {
		return 0, 0, "", err
	}

	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	want := RefMicroIRRoPEQKNormFP64(qk, w, cosT, sinT, numHeads, headDim, 1e-5)
	maxErr, maxOut, err := microIRCompareFloat32(out, want)
	return maxErr, maxOut, microIRDigestFloat32(out), err
}

func (e *TIRMicroIRLiveExecutor) resolveNativeGraphShape(reqRows, reqCols, fallbackRows, fallbackDim int) (rows, dim int, gx, bx uint32) {
	grid, block, _ := ResolveMicroIRNativeGraphLaunch(
		e.entry, e.bundle.Grid, e.bundle.Block, e.bundle.Threads, e.bundle.Schedule, reqRows, reqCols,
	)
	rows = int(grid[0])
	if rows <= 0 {
		rows = fallbackRows
	}
	dim = int(block[0]) * 2
	if dim <= 0 {
		dim = fallbackDim
	}
	gx = uint32(rows)
	bx = uint32(dim / 2)
	return rows, dim, gx, bx
}

func (e *TIRMicroIRLiveExecutor) execNativeGraphSwiGLULocked(reqRows, reqCols int) (float64, float64, string, error) {
	rows, dim, gx, bx := e.resolveNativeGraphShape(reqRows, reqCols, 4, 256)
	n := rows * dim
	gate := microIRPoisonedFloat32(n, 0)
	up := microIRPoisonedFloat32(n, 2)
	out := make([]float32, n)

	dg, err := tirCUAllocFloat32(gate)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dg))
	du, err := tirCUAllocFloat32(up)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(du))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))

	if err := e.launchLocked(
		gx, bx,
		[]uint64{dg, du, dout},
		nil,
		[]uint8{0, 0, 0},
	); err != nil {
		return 0, 0, "", err
	}
	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	want := make([]float32, n)
	for i := 0; i < n; i++ {
		g := float64(gate[i])
		silu := g / (1.0 + math.Exp(-g))
		want[i] = float32(silu * float64(up[i]))
	}
	maxErr, maxOut, err := microIRCompareFloat32(out, want)
	return maxErr, maxOut, microIRDigestFloat32(out), err
}

func (e *TIRMicroIRLiveExecutor) execNativeGraphMHCRMSNormSiLULocked(reqRows, reqCols int) (float64, float64, string, error) {
	rows, dim, gx, bx := e.resolveNativeGraphShape(reqRows, reqCols, 4, 2048)
	n := rows * dim
	x := microIRPoisonedFloat32(n, 1)
	w := make([]float32, dim)
	for i := range w {
		w[i] = 0.75 + float32(i%11)*0.05
	}
	out := make([]float32, n)

	dx, err := tirCUAllocFloat32(x)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dx))
	dw, err := tirCUAllocFloat32(w)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dw))
	dout, err := tirCUAllocFloat32(out)
	if err != nil {
		return 0, 0, "", err
	}
	defer C.tir_cu_free(C.uint64_t(dout))

	if err := e.launchLocked(
		gx, bx,
		[]uint64{dx, dw, dout},
		nil,
		[]uint8{0, 0, 0},
	); err != nil {
		return 0, 0, "", err
	}
	if err := tirCUCopyDtoHFloat32(out, dout); err != nil {
		return 0, 0, "", err
	}
	want := make([]float32, n)
	for r := 0; r < rows; r++ {
		base := r * dim
		var sumSq float64
		for j := 0; j < dim; j++ {
			v := float64(x[base+j])
			sumSq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(dim)+1e-6)
		for j := 0; j < dim; j++ {
			y := float64(x[base+j]) * invRMS * float64(w[j])
			want[base+j] = float32(y / (1.0 + math.Exp(-y)))
		}
	}
	maxErr, maxOut, err := microIRCompareFloat32(out, want)
	return maxErr, maxOut, microIRDigestFloat32(out), err
}

func effectiveMicroIRCompileArch(bundleArch string, deviceSM int) string {
	norm := strings.ToLower(strings.TrimSpace(bundleArch))
	if deviceSM > 0 {
		bundleSM := parseSMArchUint32(norm)
		if bundleSM == 0 || int(bundleSM)/10 != deviceSM/10 {
			return fmt.Sprintf("sm_%d", deviceSM)
		}
		return fmt.Sprintf("sm_%d", bundleSM)
	}
	if norm != "" {
		return norm
	}
	return "sm_120"
}

func parseSMArchUint32(arch string) uint32 {
	norm := strings.ToLower(strings.TrimSpace(arch))
	norm = strings.TrimPrefix(norm, "sm_")
	norm = strings.TrimSuffix(norm, "f")
	norm = strings.TrimSuffix(norm, "a")
	var v uint32
	if _, err := fmt.Sscanf(norm, "%d", &v); err == nil {
		return v
	}
	return 0
}

func findCUDATool(name string) string {
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	candidates := []string{
		filepath.Join("/usr/local/cuda/bin", name),
		filepath.Join("/usr/local/cuda-13.0/bin", name),
		filepath.Join("/usr/local/cuda-12.9/bin", name),
		filepath.Join("/usr/local/cuda-12.8/bin", name),
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	return ""
}

func compileMicroIRBundleToCubin(bundle TIRMicroIRBundleV1, arch string) ([]byte, string, error) {
	if raw := []byte(bundle.PTX); IsELFCubinImage(raw) {
		return raw, "precompiled-cubin", nil
	}
	if src := strings.TrimSpace(bundle.CUDASource); src != "" {
		if nvccPath := findCUDATool("nvcc"); nvccPath != "" {
			cubin, err := compileMicroIRSourceViaNVCC(nvccPath, prepareMicroIRCUDASource(src, false), arch)
			if err == nil {
				return cubin, "nvcc", nil
			}
			nvrtcCubin, nvrtcErr := compileMicroIRSourceViaNVRTC(prepareMicroIRCUDASource(src, true), arch)
			if nvrtcErr == nil {
				return nvrtcCubin, "nvrtc", nil
			}
			return nil, "", fmt.Errorf("compute: compile cuda source failed (nvcc: %v; nvrtc: %v)", err, nvrtcErr)
		}
		cubin, err := compileMicroIRSourceViaNVRTC(prepareMicroIRCUDASource(src, true), arch)
		if err != nil {
			return nil, "", err
		}
		return cubin, "nvrtc", nil
	}

	if ptx := strings.TrimSpace(bundle.PTX); ptx != "" {
		cubin, compiler, err := compileMicroIRPTXToCubin([]byte(ptx), arch)
		if err != nil {
			return nil, "", err
		}
		return cubin, compiler, nil
	}

	return nil, "", fmt.Errorf("%w: empty cuda_source and ptx", ErrTIRMicroIRUnsupportedBackend)
}

func compileMicroIRSourceViaNVCC(nvccPath, src, arch string) ([]byte, error) {
	tmpDir, err := os.MkdirTemp("", "trantor-tir-microir-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmpDir)

	srcPath := filepath.Join(tmpDir, "kernel.cu")
	cubinPath := filepath.Join(tmpDir, "kernel.cubin")
	if err := os.WriteFile(srcPath, []byte(src), 0o600); err != nil {
		return nil, err
	}
	cmd := exec.Command(nvccPath, "--cubin", "-O3", "-arch="+arch, "-o", cubinPath, srcPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("nvcc --cubin -arch=%s: %w: %s", arch, err, strings.TrimSpace(string(out)))
	}
	return os.ReadFile(cubinPath)
}

func compileMicroIRSourceViaNVRTC(src, arch string) ([]byte, error) {
	ptx, err := compilePTXViaNVRTC([]byte(src), arch)
	if err != nil {
		return nil, err
	}
	cubin, _, err := compileMicroIRPTXToCubin(ptx, arch)
	return cubin, err
}

func compileMicroIRPTXToCubin(ptx []byte, arch string) ([]byte, string, error) {
	if IsELFCubinImage(ptx) {
		return ptx, "precompiled-cubin", nil
	}
	if hook := currentNVJitLinkHook(); hook != nil {
		cubin, _, err := hook(ptx, arch, nil)
		if err == nil && len(cubin) > 0 {
			return cubin, "nvjitlink", nil
		}
	}
	ptxasPath := findCUDATool("ptxas")
	if ptxasPath == "" {
		return nil, "", fmt.Errorf("compute: neither nvJitLink nor ptxas is available to assemble PTX to %s cubin", arch)
	}
	tmpDir, err := os.MkdirTemp("", "trantor-tir-ptxas-*")
	if err != nil {
		return nil, "", err
	}
	defer os.RemoveAll(tmpDir)

	ptxPath := filepath.Join(tmpDir, "kernel.ptx")
	cubinPath := filepath.Join(tmpDir, "kernel.cubin")
	if err := os.WriteFile(ptxPath, ptx, 0o600); err != nil {
		return nil, "", err
	}
	cmd := exec.Command(ptxasPath, "-O3", "-arch="+arch, "-o", cubinPath, ptxPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, "", fmt.Errorf("ptxas -arch=%s: %w: %s", arch, err, strings.TrimSpace(string(out)))
	}
	cubin, err := os.ReadFile(cubinPath)
	if err != nil {
		return nil, "", err
	}
	return cubin, "ptxas", nil
}
