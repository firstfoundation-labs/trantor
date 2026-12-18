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

#define TRANTOR_MAX_SUBSLOTS   4
#define TRANTOR_SLOT_ABI_ARITY 8

typedef enum {
    TRANTOR_ROUTE_DEFAULT    = 0,
    TRANTOR_ROUTE_REGION_IN  = 1,
    TRANTOR_ROUTE_WORKSPACE  = 2,
    TRANTOR_ROUTE_REGION_OUT = 3,
    TRANTOR_ROUTE_REGION_MID = 4
} FakBufferRoute;

// Device-resident per-step metadata updated asynchronously at graph head (128-byte aligned).
typedef struct __attribute__((aligned(128))) {
    int32_t     batch_tokens;
    int32_t     max_kv_len;
    CUdeviceptr d_seq_positions;
    CUdeviceptr d_kv_lens;
    CUdeviceptr d_kv_page_indices;
    CUdeviceptr d_policy_bitmask;  // 16 KB GPU token-bitmask compiled from LockedFloors
    uint64_t    generation;
} FakGraphStepState;

// Canonical 60-byte, 8-argument constant-bank ABI for every swappable kernel node:
// void kernel(void* out, const void* in, const void* aux_in, const void* weights,
//             const void* kv_pool, void* workspace, const FakGraphStepState* step, uint32_t layer_id);
typedef struct {
    CUdeviceptr d_out;
    CUdeviceptr d_in;
    CUdeviceptr d_aux_in;
    CUdeviceptr d_weights;
    CUdeviceptr d_kv_pool;
    CUdeviceptr d_workspace;
    CUdeviceptr d_step_state;
    uint32_t    layer_id;
    void*       arg_ptrs[TRANTOR_SLOT_ABI_ARITY];
} FakSlotArgPack;

typedef struct {
    CUgraphNode             node;
    CUdeviceptr             default_d_in[2];
    CUdeviceptr             default_d_out[2];
    FakSlotArgPack          args[2];
    CUDA_KERNEL_NODE_PARAMS cur_params[2];
    uint8_t                 enabled[2];
} FakSubSlotNode;

typedef struct {
    uint32_t       region_id;
    uint32_t       layer_id;
    uint32_t       num_subslots;
    FakSubSlotNode subslots[TRANTOR_MAX_SUBSLOTS];
} FakMacroRegion;

typedef struct {
    uint32_t   region_id;
    int32_t    layer_mask; // -1 = apply across all decoder layers, >=0 = target single layer
    uint32_t   subslot_idx;
    uint8_t    enable;
    CUfunction func;
    uint32_t   grid[3];
    uint32_t   block[3];
    uint32_t   shared_mem_bytes;
    uint8_t    in_route;
    uint8_t    out_route;
} FakGraphPatchOp;

typedef struct {
    CUcontext       ctx;
    CUgraph         template_graph;
    CUgraphExec     exec_bank[2];
    CUdeviceptr     d_region_in[2];
    CUdeviceptr     d_region_mid[2];
    CUdeviceptr     d_region_out[2];
    CUdeviceptr     d_workspace[2];
    uint32_t        num_regions;
    FakMacroRegion* regions;
    int             active_bank;
    uint64_t        epoch;
    uint64_t        retired_epoch[2];
    CUevent         retire_event[2];
    CUmodule        retired_mod[2];
    uint8_t         bank_dirty[2];
} FakBucketGraph;

void trantor_slot_arg_pack_bind(FakSlotArgPack* pack);

CUresult trantor_cuda_clone_bank_state(FakBucketGraph* g, int active_bank, int shadow_bank);

CUresult trantor_cuda_apply_bundle_shadow(
    FakBucketGraph* g,
    int shadow_bank,
    const FakGraphPatchOp* ops,
    uint32_t num_ops
);

CUresult trantor_cuda_swap_commit_bank(
    FakBucketGraph* g,
    int shadow_bank,
    CUstream stream,
    CUmodule prev_module
);

CUresult trantor_cuda_rcu_reclaim_drained(FakBucketGraph* g, uint32_t* out_unloaded);

CUresult trantor_cuda_lazy_sync_shadow_if_dirty(FakBucketGraph* g);

#ifdef __cplusplus
}
#endif
