// megakernel_taskgraph.cuh - structure-only skeleton of a decode megakernel task graph.
//
// fixed-width int32 descriptors, dependency counters held in global memory, and a warp-role split
// (8 consumers, 1 controller, 1 producer, 1 storer). No upstream code is copied; only the ABI
// shape is re-expressed. Reference envelope upstream: H100 sm_90a BF16.
//
// SKELETON ONLY: constants and a descriptor layout. It declares no kernel, is included only under
// TRANTOR_CUDA_MEGAKERNEL_TASKGRAPH, and carries no tuning, loader change, or speed claim. The Go
// oracle in megakernel_taskgraph_test.go reads these #defines so the two cannot drift.
#ifndef TRANTOR_MEGAKERNEL_TASKGRAPH_CUH
#define TRANTOR_MEGAKERNEL_TASKGRAPH_CUH

#define TRANTOR_MK_TASK_INTS 32
#define TRANTOR_MK_CONSUMER_WARPS 8
#define TRANTOR_MK_CONTROLLER_WARPS 1
#define TRANTOR_MK_PRODUCER_WARPS 1
#define TRANTOR_MK_STORER_WARPS 1

// Descriptor int32 slots the oracle pins; the remaining slots are reserved (zero).
#define TRANTOR_MK_SLOT_OP 0
#define TRANTOR_MK_SLOT_IN_A 1
#define TRANTOR_MK_SLOT_IN_B 2
#define TRANTOR_MK_SLOT_OUT 3
#define TRANTOR_MK_SLOT_WAIT_COUNTER 4
#define TRANTOR_MK_SLOT_WAIT_TARGET 5
#define TRANTOR_MK_SLOT_SIGNAL_COUNTER 6
#define TRANTOR_MK_SLOT_ARG 7

typedef struct trantor_mk_task {
  int slots[TRANTOR_MK_TASK_INTS];
} trantor_mk_task;

#endif  // TRANTOR_MEGAKERNEL_TASKGRAPH_CUH
