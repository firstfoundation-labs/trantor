//go:build cgo && cuda && !trantor_cuda_mock

package graphswapc

/*
#cgo CFLAGS: -DTRANTOR_CUDA_REAL -std=c11
#include "cuda_abi_probe.h"
#include "cuda_graph_swap.h"
*/
import "C"

const graphswapcRealCUDA = true
