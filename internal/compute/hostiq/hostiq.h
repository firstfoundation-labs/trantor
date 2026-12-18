/*
 * Host CPU kernels for IQ1_M, IQ2_XXS and IQ2_XS expert rows (GGUF 256-weight
 * super-blocks). Two entry points, both over a contiguous range of output rows:
 *
 *   hostiq_exact_rows: f32 activations. Bit-identical to the Go reference
 *     (dequantize each super-block, then the eight-accumulator FDot order).
 *   hostiq_q8k_rows:   q8_K activations (one scale per 256 values). Integer
 *     group dots, fast and not bit-identical to the f32 path.
 *
 * No FMA: the build sets no -mfma, and the AVX2 functions are marked
 * target("avx2"), which does not enable FMA. The compiler therefore cannot fuse a
 * multiply into an add here, and the exact path keeps its rounding. Go's cgo flag
 * allowlist rejects -ffp-contract=off, so this property is a target-flag guarantee,
 * not a flag. Do not add -mfma or target("fma") without re-running the exact tests.
 * AVX2 code is confined to functions marked target("avx2") and is selected at
 * run time with hostiq_have_avx2(); the scalar path runs everywhere.
 */
#ifndef TRANTOR_HOSTIQ_H
#define TRANTOR_HOSTIQ_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Activation block: 256 int8 quants and one f32 scale (llama.cpp q8_K layout). */
typedef struct {
	float d;
	int8_t qs[256];
} hostiq_q8k;

enum {
	HOSTIQ_IQ2XXS = 0,
	HOSTIQ_IQ2XS = 1,
	HOSTIQ_IQ1M = 2,
	HOSTIQ_Q2K = 3,
};

/* Instruction levels for the q8_K path. VNNI requires AVX2 and AVX-512 BW/VL and VNNI. */
enum {
	HOSTIQ_ISA_SCALAR = 0,
	HOSTIQ_ISA_AVX2 = 1,
	HOSTIQ_ISA_VNNI = 2,
};

/* Copies the grid and sign tables into C-owned storage. Call once before use. */
void hostiq_load_tables(const uint64_t *g2xxs, const uint64_t *g2xs, const uint64_t *g1s, const uint8_t *ksigns);

/* Returns 1 when the CPU supports AVX2, else 0. */
int hostiq_have_avx2(void);

/* Returns 1 when the CPU supports AVX-512 F/BW/VL and VNNI, else 0. */
int hostiq_have_avx512vnni(void);

/* y[o-lo] = dot(row o, x) for o in [lo, hi); y points at row lo. Row o starts at raw + o*row_bytes and
 * holds nblk super-blocks; x has nblk*256 values. */
void hostiq_exact_rows(int fmt, int avx2, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                       const float *x, int64_t lo, int64_t hi, float *y);

/* y[o-lo] = dot(row o, q) for o in [lo, hi), with q the q8_K blocks of one token. */
void hostiq_q8k_rows(int fmt, int avx2, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                     const hostiq_q8k *q, int64_t lo, int64_t hi, float *y);

/* As hostiq_q8k_rows, with an explicit instruction level (HOSTIQ_ISA_*). The caller
 * must only request a level the CPU supports. Every level returns the same bits. */
void hostiq_q8k_rows_isa(int fmt, int isa, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                         const hostiq_q8k *q, int64_t lo, int64_t hi, float *y);

/* q8c expf and SwiGLU (same operations as the device kernel; see swiglu_q8c.go). */
float hostiq_q8c_expf(float x);
float hostiq_q8c_swiglu(float g, float u);

/* One q8_K row-range task for hostiq_q8k_run_batch. */
typedef struct {
	int fmt;
	int isa;
	const uint8_t *raw;
	int64_t row_bytes;
	int64_t nblk;
	const hostiq_q8k *q;
	int64_t lo;
	int64_t hi;
	float *y;
} hostiq_q8k_task;

/* Executes ntasks q8_K tasks across up to nworkers persistent C pthreads in one cgocall. */
void hostiq_q8k_run_batch(int nworkers, const hostiq_q8k_task *tasks, int ntasks, int pin);

#define HOSTIQ_MAX_BATCH 16

/* Multi-token q8_K row-range task: reads each weight row once for nq tokens in [1, HOSTIQ_MAX_BATCH]. */
typedef struct {
	int fmt;
	int isa;
	const uint8_t *raw;
	int64_t row_bytes;
	int64_t nblk;
	int nq;
	const hostiq_q8k *qs[HOSTIQ_MAX_BATCH];
	int64_t lo;
	int64_t hi;
	float *ys[HOSTIQ_MAX_BATCH];
} hostiq_q8k_batch_task;

/* Batched dot product: ys[t][o-lo] = dot(row o, qs[t]) for o in [lo, hi), t in [0, nq). */
void hostiq_q8k_rows_batch_isa(int fmt, int isa, const uint8_t *raw, int64_t row_bytes, int64_t nblk,
                                int nq, const hostiq_q8k *const *qs, int64_t lo, int64_t hi, float *const *ys);

/* Executes ntasks multi-token q8_K tasks across up to nworkers persistent C pthreads in one cgocall. */
void hostiq_q8k_run_batch_multi(int nworkers, const hostiq_q8k_batch_task *tasks, int ntasks, int pin);

/* Quantizes rows x cols f32 values into q8_K blocks (cols must be a multiple of 256). */
void hostiq_quantize_q8k_rows(const float *x, hostiq_q8k *q, int rows, int cols);

/* Applies SwiGLU(gate, up) with optional clamp and writes to out. */
void hostiq_swiglu_q8c_rows(const float *gate, const float *up, float *out, int rows, int cols, float swiglu_limit);

#ifdef __cplusplus
}
#endif

#endif
