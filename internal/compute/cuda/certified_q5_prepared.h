#pragma once
#include <stddef.h>

typedef struct {
    size_t activation_bytes;
    size_t fixup_bytes;
    int rows;
    int tile;
    int blocks;
    int fallback;
} trantor_certified_q5_prepared;

#ifdef __cplusplus
extern "C" {
#endif
int fcuda_certified_q5_prepare(int rows, trantor_certified_q5_prepared *out);
int fcuda_certified_q5_prepared_multiply(const unsigned char *w, const float *x, float *y,
    void *activation, float *fixup, const trantor_certified_q5_prepared *plan);
#ifdef __cplusplus
}
#endif
