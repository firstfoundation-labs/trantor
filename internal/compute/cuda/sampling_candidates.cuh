// Raw bounded candidate transport. No float arithmetic, softmax, CDF or RNG.
// Included in cuda_kernels.cu after runtime services. Selection is opt-in at the
// serial host consumer, so ordinary CUDA builds retain their current behavior.
struct sampling_candidates_workspace {
  unsigned long long prefix;
  unsigned rank;
  unsigned histogram[256];
  unsigned words[2 + 2 * 65];
};

static int sampling_candidates_failure(int status) {
  if (status != 0 && g_cuda_cleanup_status == 0) g_cuda_cleanup_status = status;
  return status;
}

static int sampling_candidates_terminal_status(void) {
  return g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady;
}

// The direct operation status was captured and latched before timing end.
// Profiling can itself fail or drain a full event ring; neither may hide that
// first status or permit another submission on a closed shared stream.
static int sampling_candidates_post_submit(cudaError_t operation) {
  const cudaError_t consumed = cudaGetLastError();
  if (operation != cudaSuccess) return sampling_candidates_failure((int)operation);
  if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
  return sampling_candidates_failure((int)consumed);
}

extern "C" size_t fcuda_sampling_candidates_workspace_bytes(void) {
  return sizeof(sampling_candidates_workspace);
}

// The generic device allocator consumes ordinary OOM but leaves execution
// errors pending. Read those before any unwind can pool earlier live owners,
// including a successful pool allocation that exposes a prior async failure.
extern "C" int fcuda_sampling_candidates_allocation_status(void) {
  const cudaError_t pending = cudaGetLastError();
  if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
  return sampling_candidates_failure((int)pending);
}

// Native release preserves its own first failure and owner maps. Publish that
// outcome before a caller can report a successful candidate transaction.
extern "C" int fcuda_sampling_candidates_release(void *owned) {
  const int pending = fcuda_sampling_candidates_allocation_status();
  if (pending != 0) return pending;
  if (owned) fcuda_free(owned);
  if (v41_candidates_stream_uncertain())
    return g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady;
  return 0;
}

// 1 is supported, 0 is an unsubmitted envelope decline, negative is a checked
// runtime failure. A peer's terminal state can never turn into a host fallback.
extern "C" int fcuda_sampling_candidates_capability(void) {
  if (v41_candidates_stream_uncertain()) {
    const int status = g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady;
    return status < 0 ? status : -status;
  }
  if (g_capture_open) return 0;
  int device = -1;
  cudaError_t e = cudaGetDevice(&device);
  if (e != cudaSuccess) return -sampling_candidates_failure((int)e);
  if (device != 0) return 0;
  cudaStreamCaptureStatus capture;
  e = cudaStreamIsCapturing(g_stream, &capture);
  if (e != cudaSuccess) return -sampling_candidates_failure((int)e);
  if (capture != cudaStreamCaptureStatusNone) return 0;
  cudaDeviceProp prop;
  e = cudaGetDeviceProperties(&prop, device);
  if (e != cudaSuccess) return -sampling_candidates_failure((int)e);
  return prop.maxThreadsPerBlock >= 256 && prop.maxThreadsDim[0] >= 256 &&
      prop.maxGridSize[0] >= 256 && prop.sharedMemPerBlock >= 256 * sizeof(unsigned);
}

// Numeric F32 order plus deterministic lower-ID ties. Normalize signed zero
// only for the key; emitted values come from the unchanged uint32 input.
__device__ unsigned long long sampling_candidates_key(unsigned bits, unsigned id) {
  unsigned rankBits = (bits & 0x7fffffffU) == 0 ? 0 : bits;
  const unsigned ordered = (rankBits & 0x80000000U) ? ~rankBits : rankBits ^ 0x80000000U;
  return ((unsigned long long)ordered << 32) | (0xffffffffU - id);
}

__global__ void k_sampling_candidates_histogram(const unsigned *row, int vocab,
    sampling_candidates_workspace *w, int shift) {
  __shared__ unsigned local[256];
  local[threadIdx.x] = 0;
  __syncthreads();
  const unsigned long long mask = shift == 56 ? 0ULL : (~0ULL << (shift + 8));
  const unsigned long long prefix = w->prefix;
  unsigned flags = 0;
  for (size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       id < (size_t)vocab; id += (size_t)gridDim.x * blockDim.x) {
    const unsigned bits = row[id];
    if (shift == 56) {
      const unsigned magnitude = bits & 0x7fffffffU;
      if (magnitude > 0x7f800000U || bits == 0x7f800000U) flags |= 1;
      if (magnitude < 0x7f800000U) flags |= 2;
    }
    const unsigned long long key = sampling_candidates_key(bits, (unsigned)id);
    if ((key & mask) == prefix) atomicAdd(local + ((key >> shift) & 255), 1U);
  }
  if (flags) atomicOr(w->words, flags);
  __syncthreads();
  if (local[threadIdx.x]) atomicAdd(w->histogram + threadIdx.x, local[threadIdx.x]);
}

__global__ void k_sampling_candidates_cutoff(sampling_candidates_workspace *w,
    int shift, unsigned count) {
  if (threadIdx.x == 0) {
    unsigned rank = shift == 56 ? count : w->rank;
    for (int bucket = 255; bucket >= 0; --bucket) {
      const unsigned n = w->histogram[bucket];
      if (rank <= n) {
        w->prefix |= (unsigned long long)(unsigned)bucket << shift;
        w->rank = rank;
        break;
      }
      rank -= n;
    }
  }
  __syncthreads();
  w->histogram[threadIdx.x] = 0;
}

__global__ void k_sampling_candidates_emit(const unsigned *row, int vocab,
    sampling_candidates_workspace *w, unsigned count) {
  for (size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       id < (size_t)vocab; id += (size_t)gridDim.x * blockDim.x) {
    const unsigned bits = row[id];
    if (sampling_candidates_key(bits, (unsigned)id) < w->prefix) continue;
    const unsigned slot = atomicAdd(w->words + 1, 1U);
    if (slot < count) {
      w->words[2 + 2 * slot] = (unsigned)id;
      w->words[3 + 2 * slot] = bits;
    }
  }
}

static bool sampling_candidates_extent(const void *p, size_t bytes) {
  if (!p || (uintptr_t)p % sizeof(unsigned) || bytes == 0 || (uintptr_t)p > UINTPTR_MAX - bytes) return false;
  auto live = g_live.find((void *)p);
  if (live != g_live.end()) return live->second >= bytes;
  auto panel = g_panel_live.find((void *)p);
  return panel != g_panel_live.end() && panel->second >= bytes;
}

static bool sampling_candidates_overlap(const void *a, size_t an, const void *b, size_t bn) {
  return (uintptr_t)a < (uintptr_t)b + bn && (uintptr_t)b < (uintptr_t)a + an;
}

// Caller supplies exact-base device owners and pointer-free host words. Only a
// zero return publishes output. Any CUDA failure closes shared-stream cleanup
// before Go can unwind, protecting source, workspace and optional retained row.
extern "C" int fcuda_sampling_candidates(const uint32_t *row, int vocab, int k,
    void *workspace, uint32_t *retained, uint32_t *host_words) {
  if (!host_words || vocab <= 1 || k < 1 || k > 64 || k >= vocab) return -1;
  const int capability = fcuda_sampling_candidates_capability();
  if (capability != 1) return capability < 0 ? -capability : -2;
  const size_t row_bytes = (size_t)vocab * sizeof(uint32_t);
  const size_t workspace_bytes = sizeof(sampling_candidates_workspace);
  if (!sampling_candidates_extent(row, row_bytes) ||
      !sampling_candidates_extent(workspace, workspace_bytes) ||
      (retained && !sampling_candidates_extent(retained, row_bytes))) return -3;
  if ((uintptr_t)workspace % alignof(sampling_candidates_workspace) ||
      sampling_candidates_overlap(row, row_bytes, workspace, workspace_bytes) ||
      (retained && (sampling_candidates_overlap(row, row_bytes, retained, row_bytes) ||
                    sampling_candidates_overlap(workspace, workspace_bytes, retained, row_bytes)))) return -4;
  const void *owners[3] = {row, workspace, retained};
  for (int i = 0; i < 3; ++i) {
    if (!owners[i]) continue;
    cudaPointerAttributes attrs;
    const cudaError_t e = cudaPointerGetAttributes(&attrs, owners[i]);
    if (e != cudaSuccess) return sampling_candidates_failure((int)e);
    if (attrs.type != cudaMemoryTypeDevice || attrs.device != 0) return -5;
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return sampling_candidates_failure((int)e);
  FCUDA_TS("sampling_candidates_fill", dim3(0, 0),
    if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
    e = cudaMemsetAsync(workspace, 0, workspace_bytes, g_stream);
    if (e != cudaSuccess) (void)sampling_candidates_failure((int)e);
  );
  int submitted = sampling_candidates_post_submit(e);
  if (submitted != 0) return submitted;
  auto *w = (sampling_candidates_workspace *)workspace;
  const unsigned blocks = (unsigned)(((size_t)vocab + 255) / 256 < 256 ? ((size_t)vocab + 255) / 256 : 256);
  for (int shift = 56; shift >= 0; shift -= 8) {
    FCUDA_TS("k_sampling_candidates_histogram", blocks,
      if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
      k_sampling_candidates_histogram<<<blocks, 256, 0, g_stream>>>(row, vocab, w, shift);
      e = cudaPeekAtLastError();
      if (e != cudaSuccess) (void)sampling_candidates_failure((int)e);
    );
    submitted = sampling_candidates_post_submit(e);
    if (submitted != 0) return submitted;
    FCUDA_TS("k_sampling_candidates_cutoff", 1,
      if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
      k_sampling_candidates_cutoff<<<1, 256, 0, g_stream>>>(w, shift, (unsigned)k + 1);
      e = cudaPeekAtLastError();
      if (e != cudaSuccess) (void)sampling_candidates_failure((int)e);
    );
    submitted = sampling_candidates_post_submit(e);
    if (submitted != 0) return submitted;
  }
  FCUDA_TS("k_sampling_candidates_emit", blocks,
    if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
    k_sampling_candidates_emit<<<blocks, 256, 0, g_stream>>>(row, vocab, w, (unsigned)k + 1);
    e = cudaPeekAtLastError();
    if (e != cudaSuccess) (void)sampling_candidates_failure((int)e);
  );
  submitted = sampling_candidates_post_submit(e);
  if (submitted != 0) return submitted;
  if (retained) {
    FCUDA_TS("sampling_candidates_retain", dim3(0, 0),
      if (v41_candidates_stream_uncertain()) return sampling_candidates_terminal_status();
      e = cudaMemcpyAsync(retained, row, row_bytes, cudaMemcpyDeviceToDevice, g_stream);
      if (e != cudaSuccess) (void)sampling_candidates_failure((int)e);
    );
    submitted = sampling_candidates_post_submit(e);
    if (submitted != 0) return submitted;
  }
  // The existing checked synchronous copy fences this device-zero blocking
  // stream. Never issue async D2H into borrowed Go memory and then release it
  // after an uncertain final fence. Copy exactly k+1 ID/raw pairs plus flags.
  const size_t bytes = (2 + 2 * ((size_t)k + 1)) * sizeof(uint32_t);
  const int copied = fcuda_d2h_checked(host_words, w->words, bytes);
  if (copied != 0) return sampling_candidates_failure(copied);
  if (v41_candidates_stream_uncertain())
    return g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady;
  return 0;
}

#define TRANTOR_SAMPLING_BITONIC_MAX_K 32

struct sampling_bitonic_draft_dist {
  int32_t count;
  int32_t greedy_id;
  int32_t ids[TRANTOR_SAMPLING_BITONIC_MAX_K];
  float probs[TRANTOR_SAMPLING_BITONIC_MAX_K];
  float max_logit;
  float total_exp_sum;
  float retained_mass;
  uint32_t flags;
};

__device__ __forceinline__ void sampling_bitonic_warp_sort_asc(unsigned long long &key, unsigned &id, unsigned &bits, int lane) {
  for (int segLen = 2; segLen <= 32; segLen <<= 1) {
    for (int inc = segLen >> 1; inc > 0; inc >>= 1) {
      const int partner = lane ^ inc;
      const unsigned long long pKey = __shfl_xor_sync(0xffffffffU, key, inc);
      const unsigned pId = __shfl_xor_sync(0xffffffffU, id, inc);
      const unsigned pBits = __shfl_xor_sync(0xffffffffU, bits, inc);
      const bool keepLeft = (lane & segLen) == 0;
      const bool wantSmaller = (lane < partner) ? keepLeft : !keepLeft;
      const bool takePartner = wantSmaller ? (pKey < key) : (pKey > key);
      if (takePartner) {
        key = pKey;
        id = pId;
        bits = pBits;
      }
    }
  }
}

__device__ __forceinline__ void sampling_bitonic_warp_merge_desc(unsigned long long &key, unsigned &id, unsigned &bits, int lane) {
  for (int inc = 16; inc > 0; inc >>= 1) {
    const int partner = lane ^ inc;
    const unsigned long long pKey = __shfl_xor_sync(0xffffffffU, key, inc);
    const unsigned pId = __shfl_xor_sync(0xffffffffU, id, inc);
    const unsigned pBits = __shfl_xor_sync(0xffffffffU, bits, inc);
    const bool takePartner = (lane < partner) ? (pKey > key) : (pKey < key);
    if (takePartner) {
      key = pKey;
      id = pId;
      bits = pBits;
    }
  }
}

__global__ void k_sampling_warp_bitonic_top20(const float *logits, int vocab, int topk, float temp, float min_p, float top_p,
                                              sampling_bitonic_draft_dist *out) {
  __shared__ unsigned long long shKey[8][32];
  __shared__ unsigned shId[8][32];
  __shared__ unsigned shBits[8][32];
  __shared__ float shMax[8];
  __shared__ float shSum[8];
  __shared__ unsigned shFlags[8];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float invTemp = temp > 0.f ? (1.f / temp) : 0.f;

  unsigned long long bestKey = 0ULL;
  unsigned bestId = 0xffffffffU;
  unsigned bestBits = 0xff800000U;
  float tMax = -INFINITY;
  float tSum = 0.f;
  unsigned tFlags = 0U;

  for (size_t base = (size_t)warp * 32; base < (size_t)vocab; base += 256) {
    const size_t idx = base + (size_t)lane;
    unsigned bits = 0xff800000U;
    unsigned cId = 0xffffffffU;
    unsigned long long cKey = 0ULL;
    if (idx < (size_t)vocab) {
      bits = __float_as_uint(logits[idx]);
      const unsigned mag = bits & 0x7fffffffU;
      if (mag > 0x7f800000U || bits == 0x7f800000U) {
        tFlags |= 1U;
      } else if (mag < 0x7f800000U) {
        tFlags |= 2U;
        const float val = __uint_as_float(bits);
        if (temp > 0.f) {
          if (tSum == 0.f) {
            tMax = val;
            tSum = 1.f;
          } else if (val > tMax) {
            tSum = tSum * __expf((tMax - val) * invTemp) + 1.f;
            tMax = val;
          } else {
            tSum += __expf((val - tMax) * invTemp);
          }
        } else if (tSum == 0.f || val > tMax) {
          tMax = val;
          tSum = 1.f;
        }
      }
      cId = (unsigned)idx;
      cKey = sampling_candidates_key(bits, cId);
    }
    sampling_bitonic_warp_sort_asc(cKey, cId, bits, lane);
    if (cKey > bestKey) {
      bestKey = cKey;
      bestId = cId;
      bestBits = bits;
    }
    sampling_bitonic_warp_merge_desc(bestKey, bestId, bestBits, lane);
  }

  for (int off = 16; off > 0; off >>= 1) {
    const unsigned pFlags = __shfl_xor_sync(0xffffffffU, tFlags, off);
    const float pMax = __shfl_xor_sync(0xffffffffU, tMax, off);
    const float pSum = __shfl_xor_sync(0xffffffffU, tSum, off);
    tFlags |= pFlags;
    if (pSum > 0.f) {
      if (tSum == 0.f) {
        tMax = pMax;
        tSum = pSum;
      } else if (temp > 0.f) {
        if (pMax > tMax) {
          tSum = tSum * __expf((tMax - pMax) * invTemp) + pSum;
          tMax = pMax;
        } else {
          tSum += pSum * __expf((pMax - tMax) * invTemp);
        }
      } else if (pMax > tMax) {
        tMax = pMax;
      }
    }
  }

  shKey[warp][lane] = bestKey;
  shId[warp][lane] = bestId;
  shBits[warp][lane] = bestBits;
  if (lane == 0) {
    shMax[warp] = tMax;
    shSum[warp] = tSum;
    shFlags[warp] = tFlags;
  }
  __syncthreads();

  if (warp != 0) return;

  for (int w = 1; w < 8; ++w) {
    const int rev = 31 - lane;
    const unsigned long long cKey = shKey[w][rev];
    const unsigned cId = shId[w][rev];
    const unsigned cBits = shBits[w][rev];
    if (cKey > bestKey) {
      bestKey = cKey;
      bestId = cId;
      bestBits = cBits;
    }
    sampling_bitonic_warp_merge_desc(bestKey, bestId, bestBits, lane);
  }

  if (lane == 0) {
    unsigned allFlags = 0U;
    float gMax = -INFINITY;
    float gSum = 0.f;
    for (int w = 0; w < 8; ++w) {
      allFlags |= shFlags[w];
      if (shSum[w] > 0.f) {
        if (gSum == 0.f) {
          gMax = shMax[w];
          gSum = shSum[w];
        } else if (temp > 0.f) {
          if (shMax[w] > gMax) {
            gSum = gSum * __expf((gMax - shMax[w]) * invTemp) + shSum[w];
            gMax = shMax[w];
          } else {
            gSum += shSum[w] * __expf((shMax[w] - gMax) * invTemp);
          }
        } else if (shMax[w] > gMax) {
          gMax = shMax[w];
        }
      }
    }
    shMax[0] = gMax;
    shSum[0] = gSum;
    shFlags[0] = allFlags;
  }
  __syncwarp();

  shId[0][lane] = bestId;
  shBits[0][lane] = bestBits;
  __syncwarp();

  if (lane != 0) return;

  const unsigned allFlags = shFlags[0];
  out->flags = allFlags;
  if ((allFlags & 1U) != 0U || (allFlags & 2U) == 0U) {
    out->count = 0;
    out->greedy_id = -1;
    out->max_logit = 0.f;
    out->total_exp_sum = 0.f;
    out->retained_mass = 0.f;
    return;
  }

  const float gMax = shMax[0];
  const float gSum = shSum[0];
  out->max_logit = gMax;
  out->total_exp_sum = temp > 0.f ? gSum : 1.f;
  out->greedy_id = (int32_t)shId[0][0];

  if (temp <= 0.f) {
    out->count = 1;
    out->ids[0] = (int32_t)shId[0][0];
    out->probs[0] = 1.f;
    out->retained_mass = 1.f;
    return;
  }

  const int limit = topk < vocab ? topk : vocab;
  float rawProbs[TRANTOR_SAMPLING_BITONIC_MAX_K];
  const float invSum = gSum > 0.f ? (1.f / gSum) : 0.f;
  int n = 0;
  for (int i = 0; i < limit; ++i) {
    const unsigned id = shId[0][i];
    const float val = __uint_as_float(shBits[0][i]);
    if (id >= (unsigned)vocab || !isfinite(val)) break;
    rawProbs[n] = __expf((val - gMax) * invTemp) * invSum;
    out->ids[n] = (int32_t)id;
    ++n;
  }

  const float pTop = n > 0 ? rawProbs[0] : 0.f;
  const float minPThresh = min_p > 0.f ? min_p * pTop : 0.f;
  int kept = 0;
  float mass = 0.f;
  for (int i = 0; i < n; ++i) {
    const float p = rawProbs[i];
    if (i > 0 && min_p > 0.f && p < minPThresh) break;
    out->ids[kept] = out->ids[i];
    out->probs[kept] = p;
    mass += p;
    ++kept;
    if (top_p > 0.f && top_p < 1.f && mass >= top_p) break;
  }
  if (kept > 0 && mass > 0.f) {
    const float invMass = 1.f / mass;
    for (int i = 0; i < kept; ++i) out->probs[i] *= invMass;
  }
  out->count = kept;
  out->retained_mass = mass;
}

extern "C" int fcuda_sampling_warp_bitonic_top20(const float *logits, int vocab, int topk, float temp, float min_p,
                                               float top_p, void *d_scratch, void *out_host_dist) {
  if (!logits || !d_scratch || !out_host_dist || vocab <= 0 || topk < 1 || topk > TRANTOR_SAMPLING_BITONIC_MAX_K) {
    return (int)cudaErrorInvalidValue;
  }
  if (isnan(temp) || isinf(temp) || isnan(min_p) || min_p < 0.f || min_p > 1.f || isnan(top_p) || top_p <= 0.f ||
      top_p > 1.f) {
    return (int)cudaErrorInvalidValue;
  }
  auto *d_dist = (sampling_bitonic_draft_dist *)d_scratch;
  FCUDA_TS("k_sampling_warp_bitonic_top20", 1,
           k_sampling_warp_bitonic_top20<<<1, 256, 0, g_stream>>>(logits, vocab, topk, temp, min_p, top_p, d_dist));
  const int copied = fcuda_d2h_checked(out_host_dist, d_dist, sizeof(sampling_bitonic_draft_dist));
  if (copied != 0) return sampling_candidates_failure(copied);
  if (v41_candidates_stream_uncertain()) {
    return g_cuda_cleanup_status != 0 ? g_cuda_cleanup_status : (int)cudaErrorNotReady;
  }
  return 0;
}
