#include "../metrics/iqe_kernel.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

namespace {
using ogpc_iqe::directed;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr int block_size = 16;

// Each coordinate is d(x, landmark) or d(landmark, x). The two
// signed differences are lower bounds in opposite directions.
int candidates(const double* a_min, const double* a_max, const double* b_min,
               const double* b_max, int dims, double threshold, int directions) {
    double forward = 0., reverse = 0.;
    #pragma omp simd reduction(max:forward,reverse)
    for (int k = 0; k < dims; k += 2) {
        forward = std::max({forward, a_min[k] - b_max[k], b_min[k+1] - a_max[k+1]});
        reverse = std::max({reverse, b_min[k] - a_max[k], a_min[k+1] - b_max[k+1]});
    }
    return directions & ((forward <= threshold ? 1 : 0) | (reverse <= threshold ? 2 : 0));
}

struct Seam {
    int rung, reverse, row, col;
    double d, c;
};

void representatives(const std::vector<double>& distances, const std::vector<double>& symmetric,
                     int rows, int cols, double eps, int rung, bool reverse,
                     std::vector<Seam>& output) {
    std::vector<uint8_t> seen(distances.size());
    std::vector<int> queue;
    for (int idx = 0; idx < rows * cols; ++idx) {
        if (seen[idx] || distances[idx] > eps)
            continue;
        using Rank = std::tuple<double, double, int, int>;
        const auto rank = [&](int cell) -> Rank {
            const int r = cell / cols, c = cell % cols;
            return {distances[cell], symmetric[cell], reverse ? c : r, reverse ? r : c};
        };
        Rank best = rank(idx);
        queue.clear();
        queue.push_back(idx);
        seen[idx] = 1;
        for (size_t i = 0; i < queue.size(); ++i) {
            const int cell = queue[i], row = cell / cols, col = cell % cols;
            best = std::min(best, rank(cell));
            for (int r = std::max(0, row - 1); r <= std::min(rows - 1, row + 1); ++r) {
                for (int c = std::max(0, col - 1); c <= std::min(cols - 1, col + 1); ++c) {
                    const int neighbor = r * cols + c;
                    if (!seen[neighbor] && distances[neighbor] <= eps) {
                        seen[neighbor] = 1;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
        const auto [d, c, r, s] = best;
        output.push_back({rung, reverse, r, s, d, c});
    }
}
}  // namespace

extern "C" void port_project(const float* frames, int count, const float* pivots, int n,
                             int width, const double* alpha, double* out) {
    const int stride = 2 * width;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < n; ++j) {
            const auto d = directed(frames + int64_t(i) * stride, pivots + int64_t(j) * stride,
                                    width, alpha);
            *out++ = d.forward;
            *out++ = d.reverse;
        }
    }
}

extern "C" void port_paired(const float* left, const float* right, int count, int width,
                            const double* alpha, double* out) {
    const int stride = 2 * width;
    for (int i = 0; i < count; ++i) {
        const auto d = directed(left + int64_t(i) * stride, right + int64_t(i) * stride, width, alpha);
        *out++ = d.forward;
        *out++ = d.reverse;
    }
}

extern "C" void port_query_costs(const float* query, const float* frames, int count, int width,
                                 const double* alpha, double* out) {
    for (int i = 0; i < count; ++i) {
        const auto d = directed(query, frames + int64_t(i) * 2 * width, width, alpha);
        *out++ = d.forward;
        *out++ = d.reverse;
    }
}

extern "C" int port_bands(const float* a, int rows, const double* ap, const double* ab,
                          const float* b, int cols, const double* bp, const double* bb,
                          int dims, int width, const double* alpha, const double* eps, int rungs,
                          double margin, int capacity, int32_t* indices, double* costs,
                          int64_t* evaluations) {
    const double bound = eps[rungs - 1] + margin;
    const int directions = candidates(ab, ab + dims, bb, bb + dims, dims, bound, 3);
    *evaluations = 0;
    if (!directions)
        return 0;
    const int stride = 2 * width;
    std::vector<double> forward, reverse, symmetric;
    bool any_forward = false, any_reverse = false;
    for (int i = 0; i < rows; i += block_size) {
        const double* a_box = ab + (1 + i / block_size) * 2 * dims;
        for (int j = 0; j < cols; j += block_size) {
            const double* b_box = bb + (1 + j / block_size) * 2 * dims;
            const int block = candidates(a_box, a_box + dims, b_box, b_box + dims,
                                         dims, bound, directions);
            if (!block)
                continue;
            for (int r = i; r < std::min(i + block_size, rows); ++r) {
                const double* x = ap + r * dims;
                const int row = candidates(x, x, b_box, b_box + dims, dims, bound, block);
                if (!row)
                    continue;
                for (int c = j; c < std::min(j + block_size, cols); ++c) {
                    const double* y = bp + c * dims;
                    if (!candidates(x, x, y, y, dims, bound, row))
                        continue;
                    const auto d = directed(a + r * stride, b + c * stride, width, alpha);
                    ++*evaluations;
                    if (std::min(d.forward, d.reverse) > eps[rungs - 1])
                        continue;
                    if (symmetric.empty()) {
                        forward.assign(rows * cols, infinity);
                        reverse.assign(rows * cols, infinity);
                        symmetric.resize(rows * cols);
                    }
                    const int index = r * cols + c;
                    forward[index] = d.forward;
                    reverse[index] = d.reverse;
                    symmetric[index] = std::max(d.forward, d.reverse);
                    any_forward |= d.forward <= eps[rungs - 1];
                    any_reverse |= d.reverse <= eps[rungs - 1];
                }
            }
        }
    }
    std::vector<Seam> output;
    for (int rung = 0; rung < rungs; ++rung) {
        if (any_forward)
            representatives(forward, symmetric, rows, cols, eps[rung], rung, false, output);
        if (any_reverse)
            representatives(reverse, symmetric, rows, cols, eps[rung], rung, true, output);
    }
    if (int(output.size()) > capacity)
        return -int(output.size());
    for (const auto& seam : output) {
        *indices++ = seam.rung;
        *indices++ = seam.reverse;
        *indices++ = seam.row;
        *indices++ = seam.col;
        *costs++ = seam.d;
        *costs++ = seam.c;
    }
    return int(output.size());
}
