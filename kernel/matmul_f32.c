#include "qdrift_kernel.h"

void qdrift_matmul_f32(const float *a, const float *b, float *out,
                       size_t rows, size_t inner, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            float acc = 0.0f;
            for (size_t k = 0; k < inner; ++k)
                acc += a[r * inner + k] * b[k * cols + c];
            out[r * cols + c] = acc;
        }
    }
}
