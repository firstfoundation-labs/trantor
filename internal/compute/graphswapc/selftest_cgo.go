//go:build cgo && trantor_cuda_mock

package graphswapc

/*
#cgo CFLAGS: -DTRANTOR_CUDA_MOCK -std=c11
int trantor_selftest_abi_probe(void);
int trantor_selftest_graph_swap(void);
int trantor_selftest_epoch_rcu(void);
*/
import "C"

func SelftestABIProbe() int { return int(C.trantor_selftest_abi_probe()) }

func SelftestGraphSwap() int { return int(C.trantor_selftest_graph_swap()) }

func SelftestEpochRCU() int { return int(C.trantor_selftest_epoch_rcu()) }
