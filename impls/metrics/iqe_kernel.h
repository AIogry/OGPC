#pragma once

#include <algorithm>

namespace ogpc_iqe {
struct Distances {
    double forward = 0.;
    double reverse = 0.;
};

inline Distances directed(const float* x, const float* y, int width, const double* alpha) {
    Distances d;
    for (int head = 0; head < 2; ++head, x += width, y += width) {
        double positive = 0., negative = 0., pos_sum = 0., neg_sum = 0.;
        #pragma omp simd reduction(max:positive,negative) reduction(+:pos_sum,neg_sum)
        for (int k = 0; k < width; ++k) {
            const double v = double(x[k]) - double(y[k]);
            positive = std::max(positive, v);
            negative = std::max(negative, -v);
            pos_sum += std::max(v, 0.);
            neg_sum += std::max(-v, 0.);
        }
        const double weight = (1. - alpha[head]) / width;
        d.forward += .5 * (alpha[head] * positive + weight * pos_sum);
        d.reverse += .5 * (alpha[head] * negative + weight * neg_sum);
    }
    return d;
}

}  // namespace ogpc_iqe
