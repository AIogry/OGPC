#include "../../metrics/iqe_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int levels = 4;
constexpr int projection_dim = 16;

using ogpc_iqe::directed;

int cell(double x, double origin, double unit) {
    return int(std::floor((x - origin) / unit));
}

bool open(const int8_t* grid, int nr, int nc, int row, int col) {
    return row >= 0 && row < nr && col >= 0 && col < nc && grid[row * nc + col] == 0;
}

// 0=open, 1=wall, 2=corner-only passage, 3=invalid endpoint (included in wall).
int chord(const float* p, const float* q, int pi, int pj, int qi, int qj,
          const int8_t* grid, int nr, int nc, double ox, double oy, double unit) {
    if (!open(grid, nr, nc, pi, pj) || !open(grid, nr, nc, qi, qj))
        return 3;
    if (std::abs(pi - qi) + std::abs(pj - qj) <= 1)
        return 0;
    const double dx = double(q[0]) - p[0], dy = double(q[1]) - p[1];
    const int sx = (dx > 0.) - (dx < 0.), sy = (dy > 0.) - (dy < 0.);
    double previous = 0.;
    bool corner = false;
    while (pi != qi || pj != qj) {
        const double tx = pj == qj ? 2. : (ox + (pj + (sx > 0)) * unit - p[0]) / dx;
        const double ty = pi == qi ? 2. : (oy + (pi + (sy > 0)) * unit - p[1]) / dy;
        const double crossing = std::min(tx, ty);
        if (crossing - previous > 1e-14 && !open(grid, nr, nc, pi, pj))
            return 1;
        if (std::abs(tx - ty) <= 1e-14) {
            pj += sx;
            pi += sy;
            corner |= crossing > 1e-14 && crossing < 1. - 1e-14;
        } else if (tx < ty) {
            pj += sx;
        } else {
            pi += sy;
        }
        previous = crossing;
    }
    return corner ? 2 : 0;
}
}  // namespace

extern "C" void project(const float* frames, int count, const float* landmarks,
                        int width, const double* alpha, double* out) {
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < projection_dim / 2; ++j) {
            const auto d = directed(frames + i * 2LL * width, landmarks + j * 2 * width, width, alpha);
            *out++ = d.forward;
            *out++ = d.reverse;
        }
    }
}

// All target rows are covered. The directed triangle inequalities provide
// |d(x,l)-d(y,l)| and |d(l,x)-d(l,y)| lower bounds on max(d(x,y),d(y,x)).
extern "C" int64_t score(const float* query, const double* q_proj, int qn,
                         const float* target, const double* t_proj, const double* first_key,
                         const int32_t* order, const int32_t* segments, int tn, int ns,
                         int skip, int key, int width, const double* alpha,
                         const double* eps, double rounding_margin, uint8_t* bins, uint8_t* hits) {
    const double radius = eps[levels - 1] + rounding_margin;
    int64_t full_costs = 0;
    std::fill(bins, bins + int64_t(qn) * tn, levels);
    std::fill(hits, hits + int64_t(qn) * ns, 0);
    for (int i = 0; i < qn; ++i) {
        const double* qp = q_proj + i * projection_dim;
        const float* x = query + i * 2LL * width;
        auto* row = bins + i * int64_t(tn);
        const auto lo = std::lower_bound(first_key, first_key + tn, qp[key] - radius) - first_key;
        const auto hi = std::upper_bound(first_key + lo, first_key + tn, qp[key] + radius) - first_key;
        for (auto j = lo; j < hi; ++j) {
            const int a = order[j], segment = segments[a];
            if (segment == skip)
                continue;
            double lower = 0.;
            const double* tp = t_proj + j * projection_dim;
            #pragma omp simd reduction(max:lower)
            for (int k = 0; k < projection_dim; ++k)
                lower = std::max(lower, std::abs(qp[k] - tp[k]));
            if (lower > radius)
                continue;
            const auto d = directed(x, target + j * 2LL * width, width, alpha);
            ++full_costs;
            const double cost = std::max(d.forward, d.reverse);
            if (cost <= eps[levels - 1]) {
                row[a] = std::lower_bound(eps, eps + levels, cost) - eps;
                hits[i * ns + segment] = 1;
            }
        }
    }
    return full_costs;
}

extern "C" void cotravel(const uint8_t* bins, const uint8_t* hits, int qn,
                           const int32_t* offsets, int ns, int delta, uint8_t* membership) {
    const int tn = offsets[ns];
    for (int t = 0; t < qn - delta; ++t) {
        const auto* now = bins + t * int64_t(tn);
        const auto* ahead = bins + (t + delta) * int64_t(tn);
        for (int y = 0; y < ns; ++y) {
            int first = offsets[y], last = offsets[y + 1], best = levels;
            if (hits[t * ns + y] && hits[(t + delta) * ns + y]) {
                int next[levels] = {last, last, last, last};
                for (int a = last - 2; a >= first && best > 0; --a) {
                    const int bin = ahead[a + 1];
                    if (bin < best)
                        next[bin] = a + 1;
                    if (now[a] >= best)
                        continue;
                    for (int e = 0; e < best; ++e) {
                        if (next[e] < last && next[e] <= a + 2 * delta)
                            best = std::min(best, std::max(e, int(now[a])));
                    }
                }
            }
            *membership++ = best;
        }
    }
}

extern "C" void audit_chords(const uint8_t* bins, const float* query_xy, int qn,
                              const float* target_xy, int tn, const int8_t* grid,
                              int nr, int nc, double ox, double oy,
                              double unit, const int32_t* target_cells, int64_t* counts) {
    for (int t = 0; t < qn; ++t) {
        const float* p = query_xy + 2 * t;
        const int pi = cell(p[1], oy, unit), pj = cell(p[0], ox, unit);
        const auto* row = bins + t * int64_t(tn);
        for (int a = 0; a < tn; ++a) {
            const int bin = row[a];
            if (bin >= levels)
                continue;
            const auto reason = chord(p, target_xy + 2 * a, pi, pj,
                                      target_cells[2 * a], target_cells[2 * a + 1],
                                      grid, nr, nc, ox, oy, unit);
            ++counts[4 * bin + reason];
        }
    }
}
