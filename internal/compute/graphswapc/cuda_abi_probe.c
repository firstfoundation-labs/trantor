//go:build cgo && (trantor_cuda_mock || cuda)

// internal/compute/graphswapc/cuda_abi_probe.c
#include "cuda_abi_probe.h"
#include <stddef.h>

CUresult trantor_cuda_verify_loaded_abi(
    CUfunction fn,
    uint32_t launch_threads,
    uint32_t dyn_smem_bytes,
    int32_t max_optin_smem,
    int32_t max_allowed_spill_bytes,
    FakKernelResourceReport* report_out
) {
    if (fn == NULL || launch_threads == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    static const size_t kExpectedOffsets[8] = {0, 8, 16, 24, 32, 40, 48, 56};
    static const size_t kExpectedSizes[8]   = {8, 8,  8,  8,  8,  8,  8,  4};

    for (size_t i = 0; i < 8; i++) {
        size_t off = 0, sz = 0;
        CUresult rc = cuFuncGetParamInfo(fn, i, &off, &sz);
        if (rc != CUDA_SUCCESS) return rc;
        if (off != kExpectedOffsets[i] || sz != kExpectedSizes[i]) {
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }

    size_t extra_off = 0, extra_sz = 0;
    if (cuFuncGetParamInfo(fn, 8, &extra_off, &extra_sz) == CUDA_SUCCESS) {
        return CUDA_ERROR_INVALID_IMAGE;
    }

    int cluster_must_be_set = 0;
    CUresult rc = cuFuncGetAttribute(&cluster_must_be_set, CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET, fn);
    if (rc == CUDA_SUCCESS && cluster_must_be_set != 0) {
        return CUDA_ERROR_NOT_PERMITTED;
    }

    FakKernelResourceReport rep = {0, 0, 0, 0, 0};
    if ((rc = cuFuncGetAttribute(&rep.num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn)) != CUDA_SUCCESS) return rc;
    if ((rc = cuFuncGetAttribute(&rep.local_spill_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)) != CUDA_SUCCESS) return rc;
    if ((rc = cuFuncGetAttribute(&rep.static_smem_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)) != CUDA_SUCCESS) return rc;
    if ((rc = cuFuncGetAttribute(&rep.max_threads_per_block, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn)) != CUDA_SUCCESS) return rc;
    if ((rc = cuFuncGetAttribute(&rep.binary_arch, CU_FUNC_ATTRIBUTE_BINARY_VERSION, fn)) != CUDA_SUCCESS) return rc;

    if (max_allowed_spill_bytes >= 0 && rep.local_spill_bytes > max_allowed_spill_bytes) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if ((int32_t)launch_threads > rep.max_threads_per_block) {
        return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    }
    if (rep.static_smem_bytes + (int32_t)dyn_smem_bytes > max_optin_smem) {
        return CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;
    }
    if (dyn_smem_bytes > 48 * 1024) {
        rc = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)dyn_smem_bytes);
        if (rc != CUDA_SUCCESS) return rc;
    }

    if (report_out) {
        *report_out = rep;
    }
    return CUDA_SUCCESS;
}
