#ifndef TRANTOR_CUDA_AUX_STREAM_CUH
#define TRANTOR_CUDA_AUX_STREAM_CUH

#include <cuda_runtime.h>
#include <stdint.h>

static cudaStream_t g_aux_stream = nullptr;
static cudaEvent_t g_aux_fork_evt = nullptr;
static cudaEvent_t g_aux_join_evt = nullptr;
static int g_aux_stream_use = 0;
static uint64_t g_aux_forks = 0;
static uint64_t g_aux_joins = 0;

static bool ink2_aux_stream_active(void) {
  return g_aux_stream_use != 0 && g_aux_stream != nullptr;
}

static cudaStream_t ink2_work_stream(void) {
  return ink2_aux_stream_active() ? g_aux_stream : g_stream;
}

extern "C" int fcuda_aux_init(void) {
  if (g_aux_stream && g_aux_fork_evt && g_aux_join_evt) return 0;
  if (g_capture_open) return (int)cudaErrorStreamCaptureUnsupported;
  if (!g_aux_stream) {
    cudaError_t e = cudaStreamCreateWithFlags(&g_aux_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return (int)e;
  }
  if (!g_aux_fork_evt) {
    cudaError_t e = cudaEventCreateWithFlags(&g_aux_fork_evt, cudaEventDisableTiming);
    if (e != cudaSuccess) return (int)e;
  }
  if (!g_aux_join_evt) {
    cudaError_t e = cudaEventCreateWithFlags(&g_aux_join_evt, cudaEventDisableTiming);
    if (e != cudaSuccess) return (int)e;
  }
  return 0;
}

extern "C" int fcuda_aux_fork(void) {
  int rc = fcuda_aux_init();
  if (rc != 0) return rc;
  cudaError_t e = cudaEventRecord(g_aux_fork_evt, g_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamWaitEvent(g_aux_stream, g_aux_fork_evt, 0);
  if (e != cudaSuccess) return (int)e;
  ++g_aux_forks;
  return 0;
}

extern "C" int fcuda_aux_use(int aux) {
  if (aux != 0 && !g_aux_stream) return (int)cudaErrorInvalidValue;
  g_aux_stream_use = aux ? 1 : 0;
  return 0;
}

extern "C" int fcuda_aux_join(void) {
  g_aux_stream_use = 0;
  if (!g_aux_stream || !g_aux_join_evt) return 0;
  cudaError_t e = cudaEventRecord(g_aux_join_evt, g_aux_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamWaitEvent(g_stream, g_aux_join_evt, 0);
  if (e != cudaSuccess) return (int)e;
  ++g_aux_joins;
  return 0;
}

extern "C" int fcuda_aux_stats(uint64_t *forks, uint64_t *joins, int *active) {
  if (forks) *forks = g_aux_forks;
  if (joins) *joins = g_aux_joins;
  if (active) *active = g_aux_stream_use;
  return 0;
}

#endif
