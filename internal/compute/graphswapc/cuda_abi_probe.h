#pragma once

#ifdef TRANTOR_CUDA_MOCK
#include "cuda_mock.h"
#else
#include <cuda.h>
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t num_regs;
    int32_t local_spill_bytes;
    int32_t static_smem_bytes;
    int32_t max_threads_per_block;
    int32_t binary_arch;
} FakKernelResourceReport;

CUresult trantor_cuda_verify_loaded_abi(
    CUfunction fn,
    uint32_t launch_threads,
    uint32_t dyn_smem_bytes,
    int32_t max_optin_smem,
    int32_t max_allowed_spill_bytes,
    FakKernelResourceReport* report_out
);

#ifdef __cplusplus
}
#endif
