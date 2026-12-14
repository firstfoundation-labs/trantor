//go:build cgo && (cuda || trantor_hostiq_cgo)

package hostiq

/*
#cgo CFLAGS: -O3 -std=c11
#cgo linux LDFLAGS: -lpthread
#include <stdint.h>
#include <stdlib.h>
#include "hostiq.h"
*/
import "C"

import (
	"os"
	"runtime"
	"sync"
	"unsafe"
)

// The cgo build binds the C kernels in hostiq.c. Without cgo, kernels_nocgo.go
// provides pure-Go kernels with the same results.

func init() {
	C.hostiq_load_tables(
		(*C.uint64_t)(unsafe.Pointer(&iq2xxsGrid[0])),
		(*C.uint64_t)(unsafe.Pointer(&iq2xsGrid[0])),
		(*C.uint64_t)(unsafe.Pointer(&iq1sGrid[0])),
		(*C.uint8_t)(unsafe.Pointer(&ksignsIQ2XS[0])),
	)
	// TRANTOR_HOSTIQ_SCALAR=1 forces the scalar C path.
	haveAVX2 = C.hostiq_have_avx2() == 1 && os.Getenv("TRANTOR_HOSTIQ_SCALAR") != "1"
	// TRANTOR_HOSTIQ_NOVNNI=1 keeps the AVX2 kernels even when VNNI is present.
	haveVNNI = haveAVX2 && C.hostiq_have_avx512vnni() == 1 && os.Getenv("TRANTOR_HOSTIQ_NOVNNI") != "1"
}

// runExact writes out[o-lo] = dot(row o, x) for o in [lo, hi), with f32 activations.
func runExact(m *Matrix, x []float32, lo, hi int, out []float32, avx bool) {
	if hi <= lo {
		return
	}
	C.hostiq_exact_rows(C.int(m.Format), boolInt(avx), (*C.uint8_t)(unsafe.Pointer(&m.Raw[0])),
		C.int64_t(m.RowBytes()), C.int64_t(m.Cols/BlockWeights), (*C.float)(unsafe.Pointer(&x[0])),
		C.int64_t(lo), C.int64_t(hi), (*C.float)(unsafe.Pointer(&out[0])))
}

// runQ8KISA writes out[o-lo] = dot(row o, q) for o in [lo, hi), with q8_K activations,
// at instruction level isa (isaScalar, isaAVX2 or isaVNNI). Every level gives the same bits.
func runQ8KISA(m *Matrix, q []Q8KBlock, lo, hi int, out []float32, isa int) {
	if hi <= lo {
		return
	}
	raw := m.Raw
	rb := m.RowBytes()
	nb := m.Cols / BlockWeights
	C.hostiq_q8k_rows_isa(C.int(m.Format), C.int(isa), (*C.uint8_t)(unsafe.Pointer(&raw[0])), C.int64_t(rb),
		C.int64_t(nb), (*C.hostiq_q8k)(unsafe.Pointer(&q[0])), C.int64_t(lo), C.int64_t(hi),
		(*C.float)(unsafe.Pointer(&out[0])))
}

func boolInt(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

// cQ8CExpf and cQ8CSwiGLU run the C q8c expf and SwiGLU, for the bit-identity test
// against q8cExpf and SwiGLU in swiglu_q8c.go.
func cQ8CExpf(x float32) float32 { return float32(C.hostiq_q8c_expf(C.float(x))) }

func cQ8CSwiGLU(g, u float32) float32 { return float32(C.hostiq_q8c_swiglu(C.float(g), C.float(u))) }

func runQ8KBatchISA(m *Matrix, qs [][]Q8KBlock, lo, hi int, outs [][]float32, isa int) {
	if hi <= lo || len(qs) == 0 {
		return
	}
	raw := (*C.uint8_t)(unsafe.Pointer(&m.Raw[0]))
	rb := C.int64_t(m.RowBytes())
	nb := C.int64_t(m.Cols / BlockWeights)
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(&m.Raw[0])
	for off := 0; off < len(qs); off += C.HOSTIQ_MAX_BATCH {
		end := min(off+C.HOSTIQ_MAX_BATCH, len(qs))
		nq := end - off
		var cQs [C.HOSTIQ_MAX_BATCH]*C.hostiq_q8k
		var cYs [C.HOSTIQ_MAX_BATCH]*C.float
		for i := 0; i < nq; i++ {
			pinner.Pin(&qs[off+i][0])
			pinner.Pin(&outs[off+i][0])
			cQs[i] = (*C.hostiq_q8k)(unsafe.Pointer(&qs[off+i][0]))
			cYs[i] = (*C.float)(unsafe.Pointer(&outs[off+i][0]))
		}
		C.hostiq_q8k_rows_batch_isa(C.int(m.Format), C.int(isa), raw, rb, nb, C.int(nq), &cQs[0], C.int64_t(lo), C.int64_t(hi), &cYs[0])
	}
}

type cBatchTaskBuf struct {
	ptr *C.hostiq_q8k_batch_task
	cap int
}

var cBatchTaskFree = sync.Pool{New: func() any { return new(cBatchTaskBuf) }}

func runQ8KBatch(workers int, g *groupCall, mats, upMats []Matrix) bool {
	if len(g.tasks) == 0 {
		return true
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(&g.q[0])
	pinner.Pin(&g.y[0])
	if upMats != nil {
		pinner.Pin(&g.yu[0])
	}
	total := 0
	for e := range mats {
		cnt := g.start[e+1] - g.start[e]
		if cnt == 0 {
			continue
		}
		pinner.Pin(&mats[e].Raw[0])
		if upMats != nil {
			pinner.Pin(&upMats[e].Raw[0])
		}
	}
	for _, tk := range g.tasks {
		cnt := g.start[tk.e+1] - g.start[tk.e]
		if cnt == 0 {
			continue
		}
		chunks := (cnt + C.HOSTIQ_MAX_BATCH - 1) / C.HOSTIQ_MAX_BATCH
		if upMats != nil {
			chunks *= 2
		}
		total += chunks
	}
	if total == 0 {
		return true
	}
	buf := cBatchTaskFree.Get().(*cBatchTaskBuf)
	if buf.cap < total {
		newCap := max(total, buf.cap*2)
		p := C.realloc(unsafe.Pointer(buf.ptr), C.size_t(newCap)*C.size_t(unsafe.Sizeof(C.hostiq_q8k_batch_task{})))
		if p == nil {
			cBatchTaskFree.Put(buf)
			return false
		}
		buf.ptr = (*C.hostiq_q8k_batch_task)(p)
		buf.cap = newCap
	}
	slice := unsafe.Slice(buf.ptr, total)
	idx := 0
	qBase := unsafe.Pointer(&g.q[0])
	qStep := uintptr(g.nb) * unsafe.Sizeof(Q8KBlock{})
	for _, tk := range g.tasks {
		order := g.order[g.start[tk.e]:g.start[tk.e+1]]
		if len(order) == 0 {
			continue
		}
		m := &mats[tk.e]
		mRaw := (*C.uint8_t)(unsafe.Pointer(&m.Raw[0]))
		mRB := C.int64_t(m.RowBytes())
		mISA := C.int(isaFor(m.Format, g.isa))
		mFmt := C.int(m.Format)
		var mu *Matrix
		var uRaw *C.uint8_t
		var uRB C.int64_t
		var uISA, uFmt C.int
		if upMats != nil {
			mu = &upMats[tk.e]
			uRaw = (*C.uint8_t)(unsafe.Pointer(&mu.Raw[0]))
			uRB = C.int64_t(mu.RowBytes())
			uISA = C.int(isaFor(mu.Format, g.isa))
			uFmt = C.int(mu.Format)
		}
		for off := 0; off < len(order); off += C.HOSTIQ_MAX_BATCH {
			end := min(off+C.HOSTIQ_MAX_BATCH, len(order))
			nq := end - off
			var bt C.hostiq_q8k_batch_task
			bt.fmt = mFmt
			bt.isa = mISA
			bt.raw = mRaw
			bt.row_bytes = mRB
			bt.nblk = C.int64_t(g.nb)
			bt.nq = C.int(nq)
			bt.lo = C.int64_t(tk.lo)
			bt.hi = C.int64_t(tk.hi)
			for i := 0; i < nq; i++ {
				pi := order[off+i]
				t := int(pi) / g.k
				bt.qs[i] = (*C.hostiq_q8k)(unsafe.Add(qBase, uintptr(t)*qStep))
				bt.ys[i] = (*C.float)(unsafe.Pointer(&g.y[int(pi)*g.rows+tk.lo]))
			}
			slice[idx] = bt
			idx++
			if mu != nil {
				btu := bt
				btu.fmt = uFmt
				btu.isa = uISA
				btu.raw = uRaw
				btu.row_bytes = uRB
				for i := 0; i < nq; i++ {
					pi := order[off+i]
					btu.ys[i] = (*C.float)(unsafe.Pointer(&g.yu[int(pi)*g.rows+tk.lo]))
				}
				slice[idx] = btu
				idx++
			}
		}
	}
	C.hostiq_q8k_run_batch_multi(C.int(workers), buf.ptr, C.int(idx), boolInt(pinEnabled))
	cBatchTaskFree.Put(buf)
	return true
}
