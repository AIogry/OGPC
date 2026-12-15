#include "impls/metrics/iqe_kernel.h"

#include <cmath>
#include <limits>
#include <vector>

using ogpc_iqe::directed;
constexpr double inf = std::numeric_limits<double>::infinity();

// Symmetric batches compute each unordered pair once. Cross batches retain direction.
extern "C" void pairwise(const float* a, const float* b, int na, int nb, int width,
                         const double* alpha, bool same, double* out) {
    for (int i = 0; i < na; ++i) {
        if (same) out[i * nb + i] = 0.;
        for (int j = same ? i + 1 : 0; j < nb; ++j) {
            auto d = directed(a + i * 2 * width, b + j * 2 * width, width, alpha);
            out[i * nb + j] = d.forward;
            if (same) out[j * nb + i] = d.reverse;
        }
    }
}

extern "C" int retain(const double* d, int size, double radius, int* order, double* energy) {
    int start = 0, max_degree = 0;
    for (int i = 0; i < size; ++i) {
        int degree = 0;
        for (int j = 0; j < size; ++j) {
            degree += i != j && std::min(d[i * size + j], d[j * size + i]) < radius;
        }
        // AQM's flat argmax is replaced with the first maximum-degree vertex.
        if (degree > max_degree) {
            max_degree = degree;
            start = i;
        }
    }

    std::vector<double> nearest(size, inf);
    std::vector<bool> blocked(size, false);
    int selected = start, count = 0;
    *energy = 0.;
    while (selected >= 0) {
        for (int i = 0; i < count; ++i) {
            const int other = order[i];
            *energy += 1. / (d[selected * size + other] + 1e-6)
                     + 1. / (d[other * size + selected] + 1e-6);
        }
        order[count++] = selected;
        blocked[selected] = true;
        int next = -1;
        double best = 2. * radius;
        for (int j = 0; j < size; ++j) {
            const double forward = d[selected * size + j], reverse = d[j * size + selected];
            blocked[j] = blocked[j] || std::min(forward, reverse) < radius;
            nearest[j] = std::min(nearest[j], std::max(forward, reverse));
            if (!blocked[j] && nearest[j] < best) {
                best = nearest[j];
                next = j;
            }
        }
        selected = next;
    }
    return count;
}

extern "C" void shortest_paths(double* scores, int size) {
    for (int k = 0; k < size; ++k) {
        const double* from_k = scores + k * size;
        for (int i = 0; i < size; ++i) {
            double* row = scores + i * size;
            const double to_k = row[k];
            if (!std::isfinite(to_k) || i == k) continue;
            for (int j = 0; j < size; ++j) row[j] = std::min(row[j], to_k + from_k[j]);
        }
    }
}
