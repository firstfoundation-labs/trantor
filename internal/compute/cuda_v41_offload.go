// SPDX-License-Identifier: Apache-2.0

package compute

// CUDAV41TieredMoEFunc executes one non-resident MoE layer through the 3-tier offload controller.
type CUDAV41TieredMoEFunc func(layer, numTokens, topK int, topkIDs []int32, topkWts []float32) (hasGPU, hasCPU bool, err error)
