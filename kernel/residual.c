#include "qdrift_kernel.h"
#include <math.h>

void qdrift_residual_stats(const float *reference, const float *candidate,
                           size_t len, float *l2, float *max_abs) {
    float sum = 0.0f;
    float maximum = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        float delta = reference[i] - candidate[i];
        float absolute = fabsf(delta);
        sum += delta * delta;
        if (absolute > maximum) maximum = absolute;
    }
    *l2 = sqrtf(sum);
    *max_abs = maximum;
}
