//go:build cuda && cgo

package cubinjit

/*
#cgo LDFLAGS: -lcuda
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>

static CUresult cubinjit_run_saxpy(const void *cubin, const char *name, const float *hx, float *hy, float alpha, uint32_t n) {
	CUresult r = cuInit(0);
	if (r != CUDA_SUCCESS) return r;
	CUdevice dev;
	r = cuDeviceGet(&dev, 0);
	if (r != CUDA_SUCCESS) return r;
	CUcontext ctx;
	r = cuCtxCreate(&ctx, 0, dev);
	if (r != CUDA_SUCCESS) return r;

	CUmodule mod = NULL;
	CUfunction fn = NULL;
	CUdeviceptr dx = 0, dy = 0;
	size_t bytes = (size_t)n * sizeof(float);

	r = cuModuleLoadData(&mod, cubin);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuModuleGetFunction(&fn, mod, name);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dx, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dy, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(dx, hx, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(dy, hy, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;

	void *args[] = { &dx, &dy, &alpha, &n };
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	r = cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, 0, args, NULL);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuCtxSynchronize();
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyDtoH(hy, dy, bytes);

cleanup:
	if (dx) cuMemFree(dx);
	if (dy) cuMemFree(dy);
	if (mod) cuModuleUnload(mod);
	cuCtxDestroy(ctx);
	return r;
}

static CUresult cubinjit_run_silu_mul(const void *cubin, const char *name, const float *hgate, const float *hup, float *hout, uint32_t n) {
	CUresult r = cuInit(0);
	if (r != CUDA_SUCCESS) return r;
	CUdevice dev;
	r = cuDeviceGet(&dev, 0);
	if (r != CUDA_SUCCESS) return r;
	CUcontext ctx;
	r = cuCtxCreate(&ctx, 0, dev);
	if (r != CUDA_SUCCESS) return r;

	CUmodule mod = NULL;
	CUfunction fn = NULL;
	CUdeviceptr dg = 0, du = 0, dout = 0;
	size_t bytes = (size_t)n * sizeof(float);

	r = cuModuleLoadData(&mod, cubin);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuModuleGetFunction(&fn, mod, name);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dg, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&du, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dout, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(dg, hgate, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(du, hup, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;

	void *args[] = { &dg, &du, &dout, &n };
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	r = cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, 0, args, NULL);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuCtxSynchronize();
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyDtoH(hout, dout, bytes);

cleanup:
	if (dg) cuMemFree(dg);
	if (du) cuMemFree(du);
	if (dout) cuMemFree(dout);
	if (mod) cuModuleUnload(mod);
	cuCtxDestroy(ctx);
	return r;
}
*/
import "C"

import "unsafe"

func cubinjitRunSAXPY(cubin []byte, name string, x, y []float32, alpha float32) int {
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	return int(C.cubinjit_run_saxpy(
		unsafe.Pointer(&cubin[0]),
		cname,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&y[0])),
		C.float(alpha),
		C.uint32_t(len(x)),
	))
}

func cubinjitRunSiLUMul(cubin []byte, name string, gate, up, out []float32) int {
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	return int(C.cubinjit_run_silu_mul(
		unsafe.Pointer(&cubin[0]),
		cname,
		(*C.float)(unsafe.Pointer(&gate[0])),
		(*C.float)(unsafe.Pointer(&up[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.uint32_t(len(gate)),
	))
}
