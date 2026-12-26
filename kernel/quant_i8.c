#include "qdrift_kernel.h"

void qdrift_quantize_f32(const float *input, int8_t *output, size_t len,
                         float scale) {
    if (scale <= 0.0f) scale = 1.0f;
    for (size_t i = 0; i < len; ++i) {
        float value = input[i] / scale;
        if (value > 127.0f) value = 127.0f;
        if (value < -127.0f) value = -127.0f;
        output[i] = (int8_t)(value >= 0.0f ? value + 0.5f : value - 0.5f);
    }
}

void qdrift_matmul_i8(const int8_t *a, const int8_t *b, float *out,
                      size_t rows, size_t inner, size_t cols,
                      float scale_a, float scale_b) {
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            int32_t acc = 0;
            for (size_t k = 0; k < inner; ++k)
                acc += (int32_t)a[r * inner + k] * (int32_t)b[k * cols + c];
            out[r * cols + c] = (float)acc * scale_a * scale_b;
        }
    }
}
