#pragma once

#if defined(TRANTOR_CUDA_REAL) && !defined(TRANTOR_CUDA_MOCK)
#include <cuda.h>
#else

#include <stddef.h>
#include <stdint.h>

typedef enum {
    CUDA_SUCCESS                              = 0,
    CUDA_ERROR_INVALID_VALUE                  = 1,
    CUDA_ERROR_OUT_OF_MEMORY                  = 2,
    CUDA_ERROR_NOT_INITIALIZED                = 3,
    CUDA_ERROR_INVALID_IMAGE                  = 200,
    CUDA_ERROR_INVALID_CONTEXT                = 201,
    CUDA_ERROR_SHARED_OBJECT_INIT_FAILED      = 302,
    CUDA_ERROR_NOT_READY                      = 600,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES        = 701,
    CUDA_ERROR_NOT_PERMITTED                  = 800
} CUresult;

typedef uint64_t CUdeviceptr;

typedef struct CUctx_st*       CUcontext;
typedef struct CUmod_st*       CUmodule;
typedef struct CUfunc_st*      CUfunction;
typedef struct CUgraph_st*     CUgraph;
typedef struct CUgraphNode_st* CUgraphNode;
typedef struct CUgraphExec_st* CUgraphExec;
typedef struct CUstream_st*    CUstream;
typedef struct CUevent_st*     CUevent;

typedef enum {
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK       = 0,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES           = 1,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES            = 2,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES            = 3,
    CU_FUNC_ATTRIBUTE_NUM_REGS                    = 4,
    CU_FUNC_ATTRIBUTE_PTX_VERSION                 = 5,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION              = 6,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
    CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET    = 13
} CUfunction_attribute;

typedef struct {
    CUfunction   func;
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    void**       kernelParams;
    void**       extra;
} CUDA_KERNEL_NODE_PARAMS;

CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute attrib, CUfunction hfunc);
CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value);
CUresult cuFuncGetParamInfo(CUfunction func, size_t paramIndex, size_t* paramOffset, size_t* paramSize);
CUresult cuGraphExecKernelNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS* nodeParams);
CUresult cuGraphNodeSetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int isEnabled);
CUresult cuGraphNodeGetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int* isEnabled);
CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream);
CUresult cuEventCreate(CUevent* phEvent, unsigned int Flags);
CUresult cuEventRecord(CUevent hEvent, CUstream hStream);
CUresult cuEventQuery(CUevent hEvent);
CUresult cuEventDestroy(CUevent hEvent);
CUresult cuModuleUnload(CUmodule hmod);

#endif // TRANTOR_CUDA_MOCK
