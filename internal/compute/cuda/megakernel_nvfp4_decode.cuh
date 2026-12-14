// megakernel_nvfp4_decode.cuh - structure-only contract for Blackwell NVFP4 persistent decode.
//
// decode pass targeting sm_120/sm_121a. No upstream code is copied.
//
// SKELETON ONLY: constants. No device run claim, no model loader change, no speed claim; included
// only under TRANTOR_CUDA_MEGAKERNEL_NVFP4_DECODE. The Go oracle in megakernel_nvfp4_decode_test.go
// reads these #defines.
#ifndef TRANTOR_MEGAKERNEL_NVFP4_DECODE_CUH
#define TRANTOR_MEGAKERNEL_NVFP4_DECODE_CUH

#define TRANTOR_NVFP4_DEC_GROUP_SIZE 16
#define TRANTOR_NVFP4_DEC_PACKED_PER_BYTE 2
#define TRANTOR_NVFP4_DEC_SM_MIN 120
#define TRANTOR_NVFP4_DEC_SINGLE_LAUNCH 1

#endif  // TRANTOR_MEGAKERNEL_NVFP4_DECODE_CUH
