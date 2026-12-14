// inkling2_dflash_swa_tc.cuh: inline m16n8k16 BF16 Tensor Core DFlash2 sliding-window
// block attention with 4-warp KV split and online-softmax merge.
#include <stddef.h>
#include <stdint.h>

#ifndef TRANTOR_INK2DF_SWA_MAX_DIM
#define TRANTOR_INK2DF_SWA_MAX_DIM 128
#endif

#ifndef TRANTOR_INK2DF_SWA_MAX_DYN_SMEM
#define TRANTOR_INK2DF_SWA_MAX_DYN_SMEM (99u * 1024u)
#endif

static __host__ __device__ __forceinline__ size_t ink2df_swa_tc_align16(size_t n) {
  return (n + 15u) & ~(size_t)15u;
}

struct ink2df_swa_tc_smem_layout {
  size_t offQ;
  size_t offK;
  size_t offV;
  size_t offP;
  size_t offO;
  size_t offM;
  size_t offL;
  size_t offLo;
  size_t totalBytes;
};

static __host__ __device__ __forceinline__ ink2df_swa_tc_smem_layout ink2df_swa_tc_layout(int dim) {
  ink2df_swa_tc_smem_layout lay = {};
  size_t off = 0;
  const size_t qTileBytes = (size_t)16 * (size_t)dim * sizeof(float);
  lay.offQ = off;
  off = ink2df_swa_tc_align16(off + qTileBytes);
  lay.offK = off;
  off = ink2df_swa_tc_align16(off + 4u * qTileBytes);
  lay.offV = off;
  off = ink2df_swa_tc_align16(off + 4u * qTileBytes);
  lay.offP = off;
  off = ink2df_swa_tc_align16(off + (size_t)(4 * 16 * 16) * sizeof(float));
  lay.offO = off;
  off = ink2df_swa_tc_align16(off + (size_t)(4 * 16 * 32) * sizeof(float));
  lay.offM = off;
  off = ink2df_swa_tc_align16(off + (size_t)(4 * 16) * sizeof(float));
  lay.offL = off;
  off = ink2df_swa_tc_align16(off + (size_t)(4 * 16) * sizeof(float));
  lay.offLo = off;
  off = ink2df_swa_tc_align16(off + (size_t)16 * sizeof(int));
  lay.totalBytes = off;
  return lay;
}

static __device__ __forceinline__ uint32_t ink2df_swa_pack_bf162(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t lo = (uint32_t)ink2df_f32_to_bf16(a);
  const uint32_t hi = (uint32_t)ink2df_f32_to_bf16(b);
  return lo | (hi << 16);
#else
  (void)a;
  (void)b;
  return 0u;
#endif
}

static __device__ __forceinline__ float ink2df_swa_bf16_round(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint16_t h = ink2df_f32_to_bf16(v);
  return __uint_as_float((uint32_t)h << 16);
#else
  return v;
#endif
}

static __device__ __forceinline__ void ink2df_mma_m16n8k16_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                                 uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#else
  (void)d;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ const float *ink2df_swa_kv_row(const float *baseB, const float *ringC, int j, int nTileCtx,
                                                          int tileLo, int cap, int kvh, int kvDim, int dim) {
  if (j < nTileCtx) {
    const int slot = (tileLo + j) % cap;
    return ringC + (size_t)slot * kvDim + (size_t)kvh * dim;
  }
  return baseB + (size_t)(j - nTileCtx) * kvDim + (size_t)kvh * dim;
}

// 4 warps (128 threads) split key tiles and merge partial (m, l, O) via online softmax.
__global__ void k_ink2df_attend_swa_tc(const float *q, const float *kb, const float *vb, const float *kc,
                                       const float *vc, float *out, int heads, int kvHeads, int dim, int rows,
                                       const int *posDev, int window, int cap) {
  ink2_pdl_enter();
  const int pos = *posDev;
  if (pos < 0) return;

  const int kvh = (int)blockIdx.x;
  const int grp = heads / kvHeads;
  const int qStart = (int)blockIdx.y * 16;
  const int qTotal = rows * grp;
  const int mCount = qTotal - qStart < 16 ? qTotal - qStart : 16;
  if (mCount <= 0) return;

  const int kvDim = kvHeads * dim;
  const int lane = (int)(threadIdx.x & 31);
  const int warp = (int)(threadIdx.x >> 5);
  const float scale = rsqrtf((float)dim);

  extern __shared__ __align__(16) unsigned char smemRaw[];
  const ink2df_swa_tc_smem_layout lay = ink2df_swa_tc_layout(dim);
  float *shQ = reinterpret_cast<float *>(smemRaw + lay.offQ);
  float *shK = reinterpret_cast<float *>(smemRaw + lay.offK);
  float *shV = reinterpret_cast<float *>(smemRaw + lay.offV);
  float *shP = reinterpret_cast<float *>(smemRaw + lay.offP);
  float *shO = reinterpret_cast<float *>(smemRaw + lay.offO);
  float *shM = reinterpret_cast<float *>(smemRaw + lay.offM);
  float *shL = reinterpret_cast<float *>(smemRaw + lay.offL);
  int *shLo = reinterpret_cast<int *>(smemRaw + lay.offLo);
  float *shKWarp = shK + (size_t)warp * 16 * dim;
  float *shVWarp = shV + (size_t)warp * 16 * dim;
  float *shPWarp = shP + (size_t)warp * 256;

  if (threadIdx.x < 16) {
    const int m = (int)threadIdx.x;
    if (m < mCount) {
      const int qIdx = qStart + m;
      const int r = qIdx / grp;
      shLo[m] = ink2df_attend_context_lo(pos, r, window, cap);
    } else {
      shLo[m] = pos;
    }
  }
  for (int idx = (int)threadIdx.x; idx < 16 * dim; idx += (int)blockDim.x) {
    const int m = idx / dim;
    const int d = idx % dim;
    float v = 0.f;
    if (m < mCount) {
      const int qIdx = qStart + m;
      const int r = qIdx / grp;
      const int h = kvh * grp + (qIdx % grp);
      v = q[(size_t)r * heads * dim + (size_t)h * dim + d];
    }
    shQ[m * dim + d] = v;
  }
  __syncthreads();

  int tileLo = pos;
  for (int m = 0; m < mCount; ++m) {
    if (shLo[m] < tileLo) tileLo = shLo[m];
  }
  const int nTileCtx = pos - tileLo;
  const int nKeys = nTileCtx + rows;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const bool useTC = (dim % 16 == 0);
#else
  const bool useTC = false;
#endif
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  float rowMax[2] = {-INFINITY, -INFINITY};
  float rowSum[2] = {0.f, 0.f};
  float outReg[16][4];
  for (int dt = 0; dt < 16; ++dt) {
    outReg[dt][0] = 0.f;
    outReg[dt][1] = 0.f;
    outReg[dt][2] = 0.f;
    outReg[dt][3] = 0.f;
  }

  for (int keyBase = warp * 16; keyBase < nKeys; keyBase += 4 * 16) {
    const int tileKeys = nKeys - keyBase < 16 ? nKeys - keyBase : 16;
    for (int idx = lane; idx < 16 * dim; idx += 32) {
      const int kRow = idx / dim;
      const int d = idx % dim;
      if (kRow < tileKeys) {
        const float *kr = ink2df_swa_kv_row(kb, kc, keyBase + kRow, nTileCtx, tileLo, cap, kvh, kvDim, dim);
        const float *vr = ink2df_swa_kv_row(vb, vc, keyBase + kRow, nTileCtx, tileLo, cap, kvh, kvDim, dim);
        shKWarp[kRow * dim + d] = kr[d];
        shVWarp[kRow * dim + d] = vr[d];
      } else {
        shKWarp[kRow * dim + d] = 0.f;
        shVWarp[kRow * dim + d] = 0.f;
      }
    }
    __syncwarp();

    float scores0[4] = {0.f, 0.f, 0.f, 0.f};
    float scores1[4] = {0.f, 0.f, 0.f, 0.f};
    if (useTC) {
      for (int k0 = 0; k0 < dim; k0 += 16) {
        const uint32_t a0 = ink2df_swa_pack_bf162(shQ[gid * dim + k0 + tid4 * 2], shQ[gid * dim + k0 + tid4 * 2 + 1]);
        const uint32_t a1 =
            ink2df_swa_pack_bf162(shQ[(gid + 8) * dim + k0 + tid4 * 2], shQ[(gid + 8) * dim + k0 + tid4 * 2 + 1]);
        const uint32_t a2 =
            ink2df_swa_pack_bf162(shQ[gid * dim + k0 + tid4 * 2 + 8], shQ[gid * dim + k0 + tid4 * 2 + 9]);
        const uint32_t a3 =
            ink2df_swa_pack_bf162(shQ[(gid + 8) * dim + k0 + tid4 * 2 + 8], shQ[(gid + 8) * dim + k0 + tid4 * 2 + 9]);

        const uint32_t b0 =
            ink2df_swa_pack_bf162(shKWarp[gid * dim + k0 + tid4 * 2], shKWarp[gid * dim + k0 + tid4 * 2 + 1]);
        const uint32_t b1 =
            ink2df_swa_pack_bf162(shKWarp[gid * dim + k0 + tid4 * 2 + 8], shKWarp[gid * dim + k0 + tid4 * 2 + 9]);
        ink2df_mma_m16n8k16_bf16(scores0, a0, a1, a2, a3, b0, b1);

        if (tileKeys > 8) {
          const int kn = gid + 8;
          const uint32_t b0hi =
              ink2df_swa_pack_bf162(shKWarp[kn * dim + k0 + tid4 * 2], shKWarp[kn * dim + k0 + tid4 * 2 + 1]);
          const uint32_t b1hi =
              ink2df_swa_pack_bf162(shKWarp[kn * dim + k0 + tid4 * 2 + 8], shKWarp[kn * dim + k0 + tid4 * 2 + 9]);
          ink2df_mma_m16n8k16_bf16(scores1, a0, a1, a2, a3, b0hi, b1hi);
        }
      }
    } else {
      const int rHi = gid + 8;
      const int col0 = tid4 * 2;
      const int col1 = col0 + 1;
      float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
      float t00 = 0.f, t01 = 0.f, t10 = 0.f, t11 = 0.f;
      for (int d = 0; d < dim; ++d) {
        const float q0 = shQ[gid * dim + d];
        const float q1 = shQ[rHi * dim + d];
        s00 = fmaf(q0, shKWarp[col0 * dim + d], s00);
        s01 = fmaf(q0, shKWarp[col1 * dim + d], s01);
        s10 = fmaf(q1, shKWarp[col0 * dim + d], s10);
        s11 = fmaf(q1, shKWarp[col1 * dim + d], s11);
        if (tileKeys > 8) {
          t00 = fmaf(q0, shKWarp[(8 + col0) * dim + d], t00);
          t01 = fmaf(q0, shKWarp[(8 + col1) * dim + d], t01);
          t10 = fmaf(q1, shKWarp[(8 + col0) * dim + d], t10);
          t11 = fmaf(q1, shKWarp[(8 + col1) * dim + d], t11);
        }
      }
      scores0[0] = s00;
      scores0[1] = s01;
      scores0[2] = s10;
      scores0[3] = s11;
      scores1[0] = t00;
      scores1[1] = t01;
      scores1[2] = t10;
      scores1[3] = t11;
    }

    auto maskScore = [&](int m, int localKey, float raw) -> float {
      const int gKey = keyBase + localKey;
      if (m >= mCount || gKey >= nKeys) return -INFINITY;
      if (gKey < nTileCtx) {
        const int absPos = tileLo + gKey;
        if (absPos < shLo[m]) return -INFINITY;
      }
      return raw * scale;
    };

    const int rLo = gid;
    const int rHi = gid + 8;
    const int kLo0 = tid4 * 2;
    const int kLo1 = kLo0 + 1;
    scores0[0] = maskScore(rLo, kLo0, scores0[0]);
    scores0[1] = maskScore(rLo, kLo1, scores0[1]);
    scores0[2] = maskScore(rHi, kLo0, scores0[2]);
    scores0[3] = maskScore(rHi, kLo1, scores0[3]);
    scores1[0] = maskScore(rLo, 8 + kLo0, scores1[0]);
    scores1[1] = maskScore(rLo, 8 + kLo1, scores1[1]);
    scores1[2] = maskScore(rHi, 8 + kLo0, scores1[2]);
    scores1[3] = maskScore(rHi, 8 + kLo1, scores1[3]);

    float tMaxLo = fmaxf(fmaxf(scores0[0], scores0[1]), fmaxf(scores1[0], scores1[1]));
    float tMaxHi = fmaxf(fmaxf(scores0[2], scores0[3]), fmaxf(scores1[2], scores1[3]));
    tMaxLo = fmaxf(tMaxLo, __shfl_xor_sync(0xffffffffU, tMaxLo, 1));
    tMaxLo = fmaxf(tMaxLo, __shfl_xor_sync(0xffffffffU, tMaxLo, 2));
    tMaxHi = fmaxf(tMaxHi, __shfl_xor_sync(0xffffffffU, tMaxHi, 1));
    tMaxHi = fmaxf(tMaxHi, __shfl_xor_sync(0xffffffffU, tMaxHi, 2));

    const float newMaxLo = fmaxf(rowMax[0], tMaxLo);
    const float newMaxHi = fmaxf(rowMax[1], tMaxHi);
    const float alphaLo = (rowMax[0] > -INFINITY && newMaxLo > -INFINITY) ? __expf(rowMax[0] - newMaxLo) : 0.f;
    const float alphaHi = (rowMax[1] > -INFINITY && newMaxHi > -INFINITY) ? __expf(rowMax[1] - newMaxHi) : 0.f;

    auto expSafe = [](float s, float m) -> float { return (s > -INFINITY && m > -INFINITY) ? __expf(s - m) : 0.f; };
    const float p00 = expSafe(scores0[0], newMaxLo);
    const float p01 = expSafe(scores0[1], newMaxLo);
    const float p02 = expSafe(scores1[0], newMaxLo);
    const float p03 = expSafe(scores1[1], newMaxLo);
    const float p10 = expSafe(scores0[2], newMaxHi);
    const float p11 = expSafe(scores0[3], newMaxHi);
    const float p12 = expSafe(scores1[2], newMaxHi);
    const float p13 = expSafe(scores1[3], newMaxHi);

    float lTileLo = p00 + p01 + p02 + p03;
    float lTileHi = p10 + p11 + p12 + p13;
    lTileLo += __shfl_xor_sync(0xffffffffU, lTileLo, 1);
    lTileLo += __shfl_xor_sync(0xffffffffU, lTileLo, 2);
    lTileHi += __shfl_xor_sync(0xffffffffU, lTileHi, 1);
    lTileHi += __shfl_xor_sync(0xffffffffU, lTileHi, 2);

    rowSum[0] = rowSum[0] * alphaLo + lTileLo;
    rowSum[1] = rowSum[1] * alphaHi + lTileHi;
    rowMax[0] = newMaxLo;
    rowMax[1] = newMaxHi;

    const int nDTiles = (dim + 7) >> 3;
    for (int dt = 0; dt < nDTiles; ++dt) {
      outReg[dt][0] *= alphaLo;
      outReg[dt][1] *= alphaLo;
      outReg[dt][2] *= alphaHi;
      outReg[dt][3] *= alphaHi;
    }

    if (useTC) {
      const uint32_t a0 = ink2df_swa_pack_bf162(p00, p01);
      const uint32_t a1 = ink2df_swa_pack_bf162(p10, p11);
      const uint32_t a2 = ink2df_swa_pack_bf162(p02, p03);
      const uint32_t a3 = ink2df_swa_pack_bf162(p12, p13);
      for (int dt = 0; dt < nDTiles; ++dt) {
        const int dCol = dt * 8 + gid;
        const uint32_t b0 =
            ink2df_swa_pack_bf162(shVWarp[(tid4 * 2) * dim + dCol], shVWarp[(tid4 * 2 + 1) * dim + dCol]);
        const uint32_t b1 =
            ink2df_swa_pack_bf162(shVWarp[(tid4 * 2 + 8) * dim + dCol], shVWarp[(tid4 * 2 + 9) * dim + dCol]);
        ink2df_mma_m16n8k16_bf16(outReg[dt], a0, a1, a2, a3, b0, b1);
      }
    } else {
      shPWarp[rLo * 16 + kLo0] = p00;
      shPWarp[rLo * 16 + kLo1] = p01;
      shPWarp[rLo * 16 + 8 + kLo0] = p02;
      shPWarp[rLo * 16 + 8 + kLo1] = p03;
      shPWarp[rHi * 16 + kLo0] = p10;
      shPWarp[rHi * 16 + kLo1] = p11;
      shPWarp[rHi * 16 + 8 + kLo0] = p12;
      shPWarp[rHi * 16 + 8 + kLo1] = p13;
      __syncwarp();
      for (int dt = 0; dt < nDTiles; ++dt) {
        const int d0 = dt * 8 + tid4 * 2;
        const int d1 = d0 + 1;
        for (int k = 0; k < tileKeys; ++k) {
          const float pLo = shPWarp[rLo * 16 + k];
          const float pHi = shPWarp[rHi * 16 + k];
          if (d0 < dim) {
            const float v0 = shVWarp[k * dim + d0];
            outReg[dt][0] = fmaf(pLo, v0, outReg[dt][0]);
            outReg[dt][2] = fmaf(pHi, v0, outReg[dt][2]);
          }
          if (d1 < dim) {
            const float v1 = shVWarp[k * dim + d1];
            outReg[dt][1] = fmaf(pLo, v1, outReg[dt][1]);
            outReg[dt][3] = fmaf(pHi, v1, outReg[dt][3]);
          }
        }
      }
      __syncwarp();
    }
  }

  if (tid4 == 0) {
    shM[warp * 16 + gid] = rowMax[0];
    shM[warp * 16 + gid + 8] = rowMax[1];
    shL[warp * 16 + gid] = rowSum[0];
    shL[warp * 16 + gid + 8] = rowSum[1];
  }
  __syncthreads();

  if (threadIdx.x < 16) {
    const int m = (int)threadIdx.x;
    float gm = shM[m];
    for (int w = 1; w < 4; ++w) gm = fmaxf(gm, shM[w * 16 + m]);
    float gl = 0.f;
    for (int w = 0; w < 4; ++w) {
      const float mw = shM[w * 16 + m];
      const float a = (mw > -INFINITY && gm > -INFINITY) ? __expf(mw - gm) : 0.f;
      gl += shL[w * 16 + m] * a;
      shM[w * 16 + m] = a;
    }
    shL[m] = gl > 0.f ? (1.f / gl) : 0.f;
  }
  __syncthreads();

  const int nDTiles = (dim + 7) >> 3;
  for (int baseD = 0; baseD < dim; baseD += 32) {
    const int firstTile = baseD >> 3;
    const int endTile = firstTile + 4 < nDTiles ? firstTile + 4 : nDTiles;
    for (int dt = firstTile; dt < endTile; ++dt) {
      const int ld = (dt - firstTile) * 8 + tid4 * 2;
      shO[(warp * 16 + gid) * 32 + ld] = outReg[dt][0];
      shO[(warp * 16 + gid) * 32 + ld + 1] = outReg[dt][1];
      shO[(warp * 16 + gid + 8) * 32 + ld] = outReg[dt][2];
      shO[(warp * 16 + gid + 8) * 32 + ld + 1] = outReg[dt][3];
    }
    __syncthreads();
    const int chunkCols = dim - baseD < 32 ? dim - baseD : 32;
    for (int idx = (int)threadIdx.x; idx < mCount * chunkCols; idx += (int)blockDim.x) {
      const int m = idx / chunkCols;
      const int ld = idx % chunkCols;
      float acc = 0.f;
      for (int w = 0; w < 4; ++w) {
        acc = fmaf(shM[w * 16 + m], shO[(w * 16 + m) * 32 + ld], acc);
      }
      const int qIdx = qStart + m;
      const int r = qIdx / grp;
      const int h = kvh * grp + (qIdx % grp);
      out[(size_t)r * heads * dim + (size_t)h * dim + baseD + ld] = acc * shL[m];
    }
    __syncthreads();
  }
}

extern "C" int fcuda_ink2df_attend_swa_tc(const float *q, const float *kb, const float *vb, const float *kc,
                                          const float *vc, float *out, int rows, int heads, int kvHeads, int dim,
                                          const int *posDev, int window, int cap) {
  if (!q || !kb || !vb || !kc || !vc || !out || !posDev || rows < 1 || rows > 8 || heads < 1 || kvHeads < 1 ||
      heads % kvHeads != 0 || dim < 4 || dim > TRANTOR_INK2DF_SWA_MAX_DIM || dim % 4 != 0 || heads > INT_MAX / dim ||
      window < 0 || cap < 1 || cap > INT_MAX / (kvHeads * dim)) {
    return (int)cudaErrorInvalidValue;
  }
  const size_t smemBytes = ink2df_swa_tc_layout(dim).totalBytes;
  if (smemBytes > TRANTOR_INK2DF_SWA_MAX_DYN_SMEM) {
    return (int)cudaErrorInvalidValue;
  }
  const cudaError_t attrErr =
      cudaFuncSetAttribute(k_ink2df_attend_swa_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes);
  if (attrErr != cudaSuccess) {
    cudaGetLastError();
    return (int)attrErr;
  }
  const int grp = heads / kvHeads;
  const int yBlocks = (rows * grp + 15) / 16;
  const dim3 grid(kvHeads, yBlocks);
  FCUDA_TS("k_ink2df_attend_swa_tc", grid,
           k_ink2df_attend_swa_tc<<<grid, 128, smemBytes, g_stream>>>(q, kb, vb, kc, vc, out, heads, kvHeads, dim, rows,
                                                                      posDev, window, cap));
  return ink2_last_error();
}
