#ifndef QDRIFT_KERNEL_H
#define QDRIFT_KERNEL_H

#include <stddef.h>
#include <stdint.h>

void qdrift_matmul_i8(const int8_t *a, const int8_t *b, float *out,
                      size_t rows, size_t inner, size_t cols,
                      float scale_a, float scale_b);
void qdrift_matmul_f32(const float *a, const float *b, float *out,
                       size_t rows, size_t inner, size_t cols);
void qdrift_quantize_f32(const float *input, int8_t *output, size_t len,
                         float scale);
void qdrift_residual_stats(const float *reference, const float *candidate,
                           size_t len, float *l2, float *max_abs);

#endif
