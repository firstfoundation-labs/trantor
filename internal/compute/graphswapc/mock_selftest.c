//go:build cgo && trantor_cuda_mock

#if !defined(TRANTOR_CUDA_REAL) || defined(TRANTOR_CUDA_MOCK)
#include "cuda_abi_probe.h"
#include "cuda_graph_swap.h"
#include <stdio.h>
#include <string.h>

struct CUctx_st { int id; };
struct CUgraph_st { int id; };

struct CUfunc_st {
    const char* name;
    int arity;
    size_t offsets[9];
    size_t sizes[9];
    int num_regs;
    int local_spill;
    int static_smem;
    int max_tpb;
    int binary_arch;
    int cluster_required;
    int configured_dyn_smem;
};

struct CUgraphNode_st { int node_id; };

typedef struct {
    CUDA_KERNEL_NODE_PARAMS params;
    unsigned int enabled;
    uint64_t captured_d_in;
    uint64_t captured_d_out;
} MockExecNodeSlot;

struct CUgraphExec_st {
    int bank_id;
    MockExecNodeSlot slots[32];
};

CUresult cuCtxSetCurrent(CUcontext ctx) { return ctx ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT; }

CUresult cuFuncGetParamInfo(CUfunction fn, size_t idx, size_t* off, size_t* sz) {
    if (!fn || (int)idx >= fn->arity) return CUDA_ERROR_INVALID_VALUE;
    *off = fn->offsets[idx];
    *sz  = fn->sizes[idx];
    return CUDA_SUCCESS;
}

CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute attrib, CUfunction fn) {
    if (!pi || !fn) return CUDA_ERROR_INVALID_VALUE;
    switch (attrib) {
        case CU_FUNC_ATTRIBUTE_NUM_REGS:                 *pi = fn->num_regs; break;
        case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:         *pi = fn->local_spill; break;
        case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:        *pi = fn->static_smem; break;
        case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:    *pi = fn->max_tpb; break;
        case CU_FUNC_ATTRIBUTE_BINARY_VERSION:           *pi = fn->binary_arch; break;
        case CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET: *pi = fn->cluster_required; break;
        default:                                         *pi = 0; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuFuncSetAttribute(CUfunction fn, CUfunction_attribute attrib, int val) {
    if (!fn) return CUDA_ERROR_INVALID_VALUE;
    if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) fn->configured_dyn_smem = val;
    return CUDA_SUCCESS;
}

CUresult cuGraphExecKernelNodeSetParams(CUgraphExec exec, CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS* p) {
    if (!exec || !node || !p || !p->func || !p->kernelParams) return CUDA_ERROR_INVALID_VALUE;
    MockExecNodeSlot* s = &exec->slots[node->node_id];
    s->params = *p;
    s->captured_d_out = *(uint64_t*)p->kernelParams[0];
    s->captured_d_in  = *(uint64_t*)p->kernelParams[1];
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeSetEnabled(CUgraphExec exec, CUgraphNode node, unsigned int isEnabled) {
    if (!exec || !node) return CUDA_ERROR_INVALID_VALUE;
    exec->slots[node->node_id].enabled = isEnabled ? 1u : 0u;
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeGetEnabled(CUgraphExec exec, CUgraphNode node, unsigned int* isEnabled) {
    if (!exec || !node || !isEnabled) return CUDA_ERROR_INVALID_VALUE;
    *isEnabled = exec->slots[node->node_id].enabled;
    return CUDA_SUCCESS;
}

static struct CUfunc_st make_valid_func(const char* name) {
    struct CUfunc_st f = {
        .name = name, .arity = 8,
        .offsets = {0, 8, 16, 24, 32, 40, 48, 56, 0},
        .sizes   = {8, 8, 8, 8, 8, 8, 8, 4, 0},
        .num_regs = 48, .local_spill = 0, .static_smem = 64, .max_tpb = 1024,
        .binary_arch = 120, .cluster_required = 0, .configured_dyn_smem = 0
    };
    return f;
}

#define CHECK(cond) do { if (!(cond)) return __LINE__; } while (0)

int trantor_selftest_abi_probe(void) {
    struct CUfunc_st fn_fused = make_valid_func("k_fused_rmsnorm_qkv_bf16");
    FakKernelResourceReport rep;
    CHECK(trantor_cuda_verify_loaded_abi(&fn_fused, 256, 65536, 99 * 1024, 0, &rep) == CUDA_SUCCESS);
    CHECK(rep.num_regs == 48 && rep.binary_arch == 120);
    CHECK(fn_fused.configured_dyn_smem == 65536);

    struct CUfunc_st bad = make_valid_func("k_bad_layer_id");
    bad.sizes[7] = 8;
    CHECK(trantor_cuda_verify_loaded_abi(&bad, 256, 16384, 99 * 1024, 0, NULL) == CUDA_ERROR_INVALID_IMAGE);

    struct CUfunc_st spilled = make_valid_func("k_spilled_ptx");
    spilled.local_spill = 16;
    CHECK(trantor_cuda_verify_loaded_abi(&spilled, 256, 16384, 99 * 1024, 0, NULL) == CUDA_ERROR_OUT_OF_MEMORY);

    struct CUfunc_st extra = make_valid_func("k_extra_param");
    extra.arity = 9;
    CHECK(trantor_cuda_verify_loaded_abi(&extra, 256, 16384, 99 * 1024, 0, NULL) == CUDA_ERROR_INVALID_IMAGE);

    struct CUfunc_st cluster = make_valid_func("k_cluster");
    cluster.cluster_required = 1;
    CHECK(trantor_cuda_verify_loaded_abi(&cluster, 256, 16384, 99 * 1024, 0, NULL) == CUDA_ERROR_NOT_PERMITTED);

    CHECK(trantor_cuda_verify_loaded_abi(NULL, 256, 0, 99 * 1024, 0, NULL) == CUDA_ERROR_INVALID_VALUE);
    return 0;
}

int trantor_selftest_graph_swap(void) {
    struct CUfunc_st fn_norm  = make_valid_func("k_rmsnorm_bf16");
    struct CUfunc_st fn_qkv   = make_valid_func("k_qkv_gemv_bf16");
    struct CUfunc_st fn_fused = make_valid_func("k_fused_rmsnorm_qkv_bf16");

    struct CUctx_st ctx = {1};
    struct CUgraph_st tmpl = {1};
    static struct CUgraphExec_st bank0, bank1;
    memset(&bank0, 0, sizeof(bank0));
    memset(&bank1, 0, sizeof(bank1));
    bank1.bank_id = 1;
    struct CUgraphNode_st nodes[4] = {{0}, {1}, {2}, {3}};

    FakMacroRegion regions[2];
    memset(regions, 0, sizeof(regions));

    FakBucketGraph bg = {
        .ctx = &ctx, .template_graph = &tmpl,
        .exec_bank    = {&bank0, &bank1},
        .d_region_in  = {0xA0001000ULL, 0xB0001000ULL},
        .d_region_mid = {0xA0002000ULL, 0xB0002000ULL},
        .d_region_out = {0xA0003000ULL, 0xB0003000ULL},
        .d_workspace  = {0xA0004000ULL, 0xB0004000ULL},
        .num_regions = 2, .regions = regions
    };

    for (uint32_t l = 0; l < 2; l++) {
        regions[l].region_id = 10;
        regions[l].layer_id = l;
        regions[l].num_subslots = 2;
        for (uint32_t s = 0; s < 2; s++) {
            FakSubSlotNode* sub = &regions[l].subslots[s];
            sub->node = &nodes[l * 2 + s];
            for (int b = 0; b < 2; b++) {
                sub->default_d_in[b]  = (s == 0) ? bg.d_region_in[b]  : bg.d_region_mid[b];
                sub->default_d_out[b] = (s == 0) ? bg.d_region_mid[b] : bg.d_region_out[b];
                sub->args[b].d_in = sub->default_d_in[b];
                sub->args[b].d_out = sub->default_d_out[b];
                sub->args[b].d_weights = 0xDEAD0000ULL;
                sub->args[b].layer_id = l;
                trantor_slot_arg_pack_bind(&sub->args[b]);

                CUDA_KERNEL_NODE_PARAMS p = {
                    .func = (s == 0) ? &fn_norm : &fn_qkv,
                    .gridDimX = (s == 0) ? 1 : 768, .gridDimY = 1, .gridDimZ = 1,
                    .blockDimX = 256, .blockDimY = 1, .blockDimZ = 1,
                    .sharedMemBytes = 0, .kernelParams = sub->args[b].arg_ptrs
                };
                sub->cur_params[b] = p;
                sub->enabled[b] = 1;
                CHECK(cuGraphExecKernelNodeSetParams(bg.exec_bank[b], sub->node, &p) == CUDA_SUCCESS);
                CHECK(cuGraphNodeSetEnabled(bg.exec_bank[b], sub->node, 1) == CUDA_SUCCESS);
            }
        }
    }

    CHECK(trantor_cuda_clone_bank_state(&bg, 0, 1) == CUDA_SUCCESS);

    FakGraphPatchOp fuse_ops[2] = {
        { .region_id = 10, .layer_mask = -1, .subslot_idx = 0, .enable = 1,
          .func = &fn_fused, .grid = {768, 1, 1}, .block = {256, 1, 1},
          .shared_mem_bytes = 16384,
          .in_route = TRANTOR_ROUTE_REGION_IN, .out_route = TRANTOR_ROUTE_REGION_OUT },
        { .region_id = 10, .layer_mask = -1, .subslot_idx = 1, .enable = 0 }
    };
    CHECK(trantor_cuda_apply_bundle_shadow(&bg, 1, fuse_ops, 2) == CUDA_SUCCESS);

    for (int l = 0; l < 2; l++) {
        int n0 = l * 2, n1 = l * 2 + 1;
        CHECK(bank1.slots[n0].enabled == 1);
        CHECK(bank1.slots[n0].params.func == &fn_fused);
        CHECK(bank1.slots[n0].captured_d_in  == 0xB0001000ULL);
        CHECK(bank1.slots[n0].captured_d_out == 0xB0003000ULL);
        CHECK(bank1.slots[n1].enabled == 0);

        CHECK(bank0.slots[n0].enabled == 1);
        CHECK(bank0.slots[n0].params.func == &fn_norm);
        CHECK(bank0.slots[n0].captured_d_in  == 0xA0001000ULL);
        CHECK(bank0.slots[n0].captured_d_out == 0xA0002000ULL);
        CHECK(bank0.slots[n1].enabled == 1);
        CHECK(bank0.slots[n1].params.func == &fn_qkv);
    }

    CHECK(trantor_cuda_clone_bank_state(&bg, 1, 0) == CUDA_SUCCESS);
    CHECK(bank0.slots[0].params.func == &fn_fused);
    CHECK(bank0.slots[0].captured_d_in  == 0xA0001000ULL);
    CHECK(bank0.slots[0].captured_d_out == 0xA0003000ULL);
    CHECK(bank0.slots[1].enabled == 0);

    CHECK(trantor_cuda_apply_bundle_shadow(&bg, 2, fuse_ops, 2) == CUDA_ERROR_INVALID_VALUE);
    FakGraphPatchOp unknown = { .region_id = 99, .layer_mask = -1, .subslot_idx = 0, .enable = 0 };
    CHECK(trantor_cuda_apply_bundle_shadow(&bg, 1, &unknown, 1) == CUDA_ERROR_INVALID_VALUE);
    return 0;
}

struct CUevent_st { int ready; int destroyed; };
struct CUmod_st { int id; int unloaded; };
struct CUstream_st { int id; };

static struct CUevent_st mock_events[8];
static int mock_event_next = 0;
static int mock_event_ready_state = 0;

CUresult cuEventCreate(CUevent* phEvent, unsigned int Flags) {
    (void)Flags;
    if (!phEvent || mock_event_next >= 8) return CUDA_ERROR_OUT_OF_MEMORY;
    struct CUevent_st* ev = &mock_events[mock_event_next++];
    ev->ready = mock_event_ready_state;
    ev->destroyed = 0;
    *phEvent = ev;
    return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    (void)hStream;
    if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuEventQuery(CUevent hEvent) {
    if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
    return hEvent->ready ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

CUresult cuEventDestroy(CUevent hEvent) {
    if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
    hEvent->destroyed = 1;
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule hmod) {
    if (!hmod) return CUDA_ERROR_INVALID_VALUE;
    hmod->unloaded++;
    return CUDA_SUCCESS;
}

int trantor_selftest_epoch_rcu(void) {
    mock_event_next = 0;
    mock_event_ready_state = 0;

    struct CUctx_st ctx = {1};
    struct CUstream_st stream = {1};
    struct CUmod_st mod0 = { .id = 10, .unloaded = 0 };
    struct CUgraphExec_st bank0;
    struct CUgraphExec_st bank1;
    memset(&bank0, 0, sizeof(bank0));
    memset(&bank1, 0, sizeof(bank1));

    FakBucketGraph bg;
    memset(&bg, 0, sizeof(bg));
    bg.ctx = &ctx;
    bg.exec_bank[0] = &bank0;
    bg.exec_bank[1] = &bank1;
    bg.active_bank = 0;
    bg.epoch = 1;

    CHECK(trantor_cuda_swap_commit_bank(&bg, 1, &stream, &mod0) == CUDA_SUCCESS);
    CHECK(bg.active_bank == 1);
    CHECK(bg.epoch == 2);
    CHECK(bg.bank_dirty[0] == 1 && bg.bank_dirty[1] == 0);
    CHECK(mod0.unloaded == 0);

    uint32_t unloaded = 99;
    CHECK(trantor_cuda_rcu_reclaim_drained(&bg, &unloaded) == CUDA_SUCCESS);
    CHECK(unloaded == 0 && mod0.unloaded == 0);

    bg.retire_event[0]->ready = 1;
    CHECK(trantor_cuda_rcu_reclaim_drained(&bg, &unloaded) == CUDA_SUCCESS);
    CHECK(unloaded == 1 && mod0.unloaded == 1);
    CHECK(bg.retire_event[0] == NULL && bg.retired_mod[0] == NULL);

    CHECK(trantor_cuda_lazy_sync_shadow_if_dirty(&bg) == CUDA_SUCCESS);
    CHECK(bg.bank_dirty[0] == 0);
    return 0;
}
#endif
