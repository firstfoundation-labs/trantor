//go:build cgo && (trantor_cuda_mock || cuda)

// internal/compute/graphswapc/cuda_graph_swap.c
#include "cuda_graph_swap.h"
#include <string.h>

void trantor_slot_arg_pack_bind(FakSlotArgPack* pack) {
    pack->arg_ptrs[0] = &pack->d_out;
    pack->arg_ptrs[1] = &pack->d_in;
    pack->arg_ptrs[2] = &pack->d_aux_in;
    pack->arg_ptrs[3] = &pack->d_weights;
    pack->arg_ptrs[4] = &pack->d_kv_pool;
    pack->arg_ptrs[5] = &pack->d_workspace;
    pack->arg_ptrs[6] = &pack->d_step_state;
    pack->arg_ptrs[7] = &pack->layer_id;
}

static CUdeviceptr resolve_route(const FakBucketGraph* g, int bank, uint8_t route, CUdeviceptr fallback) {
    switch (route) {
        case TRANTOR_ROUTE_REGION_IN:  return g->d_region_in[bank];
        case TRANTOR_ROUTE_WORKSPACE:  return g->d_workspace[bank];
        case TRANTOR_ROUTE_REGION_OUT: return g->d_region_out[bank];
        case TRANTOR_ROUTE_REGION_MID: return g->d_region_mid[bank];
        default:                   return fallback;
    }
}

CUresult trantor_cuda_clone_bank_state(FakBucketGraph* g, int active_bank, int shadow_bank) {
    if (!g || active_bank < 0 || active_bank > 1 || shadow_bank < 0 || shadow_bank > 1) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult rc = cuCtxSetCurrent(g->ctx);
    if (rc != CUDA_SUCCESS) return rc;

    CUgraphExec shadow_exec = g->exec_bank[shadow_bank];
    for (uint32_t r = 0; r < g->num_regions; r++) {
        FakMacroRegion* reg = &g->regions[r];
        for (uint32_t s = 0; s < reg->num_subslots; s++) {
            FakSubSlotNode* sub = &reg->subslots[s];
            trantor_slot_arg_pack_bind(&sub->args[shadow_bank]);

            // Mirror routing topology (e.g., if active_bank is currently fused region_in -> region_out)
            if (sub->args[active_bank].d_in == g->d_region_in[active_bank]) {
                sub->args[shadow_bank].d_in = g->d_region_in[shadow_bank];
            } else if (sub->args[active_bank].d_in == g->d_region_mid[active_bank]) {
                sub->args[shadow_bank].d_in = g->d_region_mid[shadow_bank];
            } else if (sub->args[active_bank].d_in == g->d_workspace[active_bank]) {
                sub->args[shadow_bank].d_in = g->d_workspace[shadow_bank];
            } else {
                sub->args[shadow_bank].d_in = sub->default_d_in[shadow_bank];
            }

            if (sub->args[active_bank].d_out == g->d_region_out[active_bank]) {
                sub->args[shadow_bank].d_out = g->d_region_out[shadow_bank];
            } else if (sub->args[active_bank].d_out == g->d_region_mid[active_bank]) {
                sub->args[shadow_bank].d_out = g->d_region_mid[shadow_bank];
            } else if (sub->args[active_bank].d_out == g->d_workspace[active_bank]) {
                sub->args[shadow_bank].d_out = g->d_workspace[shadow_bank];
            } else {
                sub->args[shadow_bank].d_out = sub->default_d_out[shadow_bank];
            }

            uint8_t en = sub->enabled[active_bank];
            if (en) {
                CUDA_KERNEL_NODE_PARAMS p = sub->cur_params[active_bank];
                p.kernelParams = sub->args[shadow_bank].arg_ptrs;
                rc = cuGraphExecKernelNodeSetParams(shadow_exec, sub->node, &p);
                if (rc != CUDA_SUCCESS) return rc;
                sub->cur_params[shadow_bank] = p;
            }
            rc = cuGraphNodeSetEnabled(shadow_exec, sub->node, en);
            if (rc != CUDA_SUCCESS) return rc;
            sub->enabled[shadow_bank] = en;
        }
    }
    return CUDA_SUCCESS;
}

CUresult trantor_cuda_apply_bundle_shadow(
    FakBucketGraph* g,
    int shadow_bank,
    const FakGraphPatchOp* ops,
    uint32_t num_ops
) {
    if (!g || (!ops && num_ops > 0) || shadow_bank < 0 || shadow_bank > 1) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult rc = cuCtxSetCurrent(g->ctx);
    if (rc != CUDA_SUCCESS) return rc;

    CUgraphExec shadow_exec = g->exec_bank[shadow_bank];

    for (uint32_t i = 0; i < num_ops; i++) {
        const FakGraphPatchOp* op = &ops[i];
        if (op->layer_mask < -1) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        uint32_t matched_regions = 0;

        for (uint32_t r = 0; r < g->num_regions; r++) {
            FakMacroRegion* reg = &g->regions[r];
            if (reg->region_id != op->region_id) continue;
            if (op->layer_mask >= 0 && (int32_t)reg->layer_id != op->layer_mask) continue;
            if (op->subslot_idx >= reg->num_subslots) return CUDA_ERROR_INVALID_VALUE;

            matched_regions++;
            FakSubSlotNode* sub = &reg->subslots[op->subslot_idx];

            if (!op->enable) {
                rc = cuGraphNodeSetEnabled(shadow_exec, sub->node, 0);
                if (rc != CUDA_SUCCESS) return rc;
                sub->enabled[shadow_bank] = 0;
                continue;
            }

            if (op->func == NULL || op->grid[0] == 0 || op->block[0] == 0) {
                return CUDA_ERROR_INVALID_VALUE;
            }

            FakSlotArgPack* pack = &sub->args[shadow_bank];
            trantor_slot_arg_pack_bind(pack);
            pack->d_in  = resolve_route(g, shadow_bank, op->in_route,  sub->default_d_in[shadow_bank]);
            pack->d_out = resolve_route(g, shadow_bank, op->out_route, sub->default_d_out[shadow_bank]);

            CUDA_KERNEL_NODE_PARAMS p;
            memset(&p, 0, sizeof(p));
            p.func           = op->func;
            p.gridDimX       = op->grid[0];
            p.gridDimY       = op->grid[1] ? op->grid[1] : 1;
            p.gridDimZ       = op->grid[2] ? op->grid[2] : 1;
            p.blockDimX      = op->block[0];
            p.blockDimY      = op->block[1] ? op->block[1] : 1;
            p.blockDimZ      = op->block[2] ? op->block[2] : 1;
            p.sharedMemBytes = op->shared_mem_bytes;
            p.kernelParams   = pack->arg_ptrs;
            p.extra          = NULL;

            rc = cuGraphExecKernelNodeSetParams(shadow_exec, sub->node, &p);
            if (rc != CUDA_SUCCESS) return rc;

            rc = cuGraphNodeSetEnabled(shadow_exec, sub->node, 1);
            if (rc != CUDA_SUCCESS) return rc;

            sub->cur_params[shadow_bank] = p;
            sub->enabled[shadow_bank]    = 1;
        }
        if (matched_regions == 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

CUresult trantor_cuda_swap_commit_bank(
    FakBucketGraph* g,
    int shadow_bank,
    CUstream stream,
    CUmodule prev_module
) {
    if (!g || shadow_bank < 0 || shadow_bank > 1) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult rc = cuCtxSetCurrent(g->ctx);
    if (rc != CUDA_SUCCESS) return rc;

    int prev_bank = 1 - shadow_bank;
    if (g->retire_event[prev_bank] != NULL) {
        CUresult qrc = cuEventQuery(g->retire_event[prev_bank]);
        if (qrc == CUDA_ERROR_NOT_READY) {
            return CUDA_ERROR_NOT_READY;
        }
        if (qrc != CUDA_SUCCESS) {
            return qrc;
        }
        if (g->retired_mod[prev_bank] != NULL) {
            rc = cuModuleUnload(g->retired_mod[prev_bank]);
            if (rc != CUDA_SUCCESS) return rc;
            g->retired_mod[prev_bank] = NULL;
        }
        (void)cuEventDestroy(g->retire_event[prev_bank]);
        g->retire_event[prev_bank] = NULL;
    }

    if (prev_module != NULL) {
        CUevent ev = NULL;
        rc = cuEventCreate(&ev, 0);
        if (rc != CUDA_SUCCESS) return rc;
        rc = cuEventRecord(ev, stream);
        if (rc != CUDA_SUCCESS) {
            (void)cuEventDestroy(ev);
            return rc;
        }
        g->retire_event[prev_bank] = ev;
        g->retired_mod[prev_bank] = prev_module;
        g->retired_epoch[prev_bank] = g->epoch;
    }

    g->active_bank = shadow_bank;
    g->epoch += 1;
    g->bank_dirty[prev_bank] = 1;
    g->bank_dirty[shadow_bank] = 0;
    return CUDA_SUCCESS;
}

CUresult trantor_cuda_rcu_reclaim_drained(FakBucketGraph* g, uint32_t* out_unloaded) {
    if (!g) return CUDA_ERROR_INVALID_VALUE;
    if (out_unloaded) *out_unloaded = 0;
    CUresult rc = cuCtxSetCurrent(g->ctx);
    if (rc != CUDA_SUCCESS) return rc;

    uint32_t unloaded = 0;
    for (int b = 0; b < 2; b++) {
        if (g->retire_event[b] == NULL) continue;
        CUresult qrc = cuEventQuery(g->retire_event[b]);
        if (qrc == CUDA_ERROR_NOT_READY) continue;
        if (qrc != CUDA_SUCCESS) return qrc;
        if (g->retired_mod[b] != NULL) {
            rc = cuModuleUnload(g->retired_mod[b]);
            if (rc != CUDA_SUCCESS) return rc;
            g->retired_mod[b] = NULL;
            unloaded++;
        }
        (void)cuEventDestroy(g->retire_event[b]);
        g->retire_event[b] = NULL;
    }
    if (out_unloaded) *out_unloaded = unloaded;
    return CUDA_SUCCESS;
}

CUresult trantor_cuda_lazy_sync_shadow_if_dirty(FakBucketGraph* g) {
    if (!g) return CUDA_ERROR_INVALID_VALUE;
    int active = g->active_bank & 1;
    int shadow = 1 - active;
    if (!g->bank_dirty[shadow]) {
        return CUDA_SUCCESS;
    }
    CUresult rc = trantor_cuda_clone_bank_state(g, active, shadow);
    if (rc != CUDA_SUCCESS) return rc;
    g->bank_dirty[shadow] = 0;
    return CUDA_SUCCESS;
}
