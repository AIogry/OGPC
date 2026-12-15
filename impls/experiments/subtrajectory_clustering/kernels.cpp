// Use the same double-precision, vectorized IQE reduction as the pileup test.
#include "../pre_test/kernels.cpp"
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

namespace {
constexpr double unreachable = std::numeric_limits<double>::infinity();

bool within_bound(const double* a, const double* b, int dims, double radius) {
    double lower = 0.;
    #pragma omp simd reduction(max:lower)
    for (int k = 0; k < dims; ++k)
        lower = std::max(lower, std::abs(a[k] - b[k]));
    return lower <= radius;
}

double symmetric(const float* a, const float* b, int width, const double* alpha) {
    const auto cost = directed(a, b, width, alpha);
    return std::max(cost.forward, cost.reverse);
}

struct Pool {
    const float* features;
    int width;
    const double* alpha;
    int stride() const { return 2 * width; }
    const float* operator[](int row) const { return features + int64_t(row) * stride(); }
};

struct Chunk {
    const int32_t* order;
    const double* keys;
    const double* proj;
    const int32_t* offsets;
    const int32_t* segments;
    const int32_t* episodes;
    int total;
    int ns;
    int base;
    int key;
    int dims;
};

int64_t score_row(Pool pool, Chunk chunk, const double* qp, int query, int skip,
                  const uint8_t* keep, double eps, double margin, uint8_t* row,
                  uint8_t* hit) {
    const double radius = eps + margin;
    const auto lo = std::lower_bound(chunk.keys, chunk.keys + chunk.total, qp[chunk.key] - radius)
        - chunk.keys;
    const auto hi = std::upper_bound(chunk.keys + lo, chunk.keys + chunk.total, qp[chunk.key] + radius)
        - chunk.keys;
    int64_t evaluated = 0;
    for (auto j = lo; j < hi; ++j) {
        const int a = chunk.order[j], seg = chunk.segments[a];
        if (chunk.episodes[seg] == skip || (keep && !keep[seg]))
            continue;
        if (!within_bound(qp, chunk.proj + int64_t(j) * chunk.dims, chunk.dims, radius))
            continue;
        ++evaluated;
        if (symmetric(pool[query], pool[chunk.base + a], pool.width, pool.alpha) <= eps) {
            row[a] = 1;
            hit[seg] = 1;
        }
    }
    return evaluated;
}

// The value of a feasible cell is the latest reachable entry on row zero.
// At the final row emit only the first column of each feasible run.
int trimmed(const uint8_t* cells, int rows, int cols, int stride, int32_t* pairs) {
    std::vector<int> previous(cols + 1, -1), current(cols + 1, -1);
    for (int r = 0; r < rows; ++r) {
        bool any = false;
        for (int c = 0; c < cols; ++c) {
            int start = -1;
            if (cells[r * int64_t(stride) + c])
                start = r == 0 ? c : std::max({previous[c], previous[c + 1], current[c]});
            current[c + 1] = start;
            any |= start >= 0;
        }
        if (!any)
            return 0;
        current.swap(previous);
    }
    int count = 0;
    for (int c = 0; c < cols; ++c) {
        if (previous[c] < 0 && previous[c + 1] >= 0) {
            *pairs++ = previous[c + 1];
            *pairs++ = c;
            ++count;
        }
    }
    return count;
}
}  // namespace

extern "C" void iqe_project(const float* frames, int count, const float* landmarks,
                            int pivots, int width, const double* alpha, double* out) {
    const Pool data{frames, width, alpha}, reference{landmarks, width, alpha};
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < pivots; ++j) {
            const auto d = directed(data[i], reference[j], width, alpha);
            *out++ = d.forward;
            *out++ = d.reverse;
        }
    }
}

extern "C" void iqe_adjacent(const float* input, int count, int width, const double* alpha,
                             double* out) {
    const Pool pool{input, width, alpha};
    for (int i = 0; i < count; ++i)
        out[i] = directed(pool[i], pool[i + 1], width, alpha).forward;
}

extern "C" double iqe_directed(const float* first, const float* last, int width, const double* alpha) {
    return directed(first, last, width, alpha).forward;
}

extern "C" int64_t iqe_cotravel(
        const float* features, const double* projection, int width, const double* alpha,
        int start, int rows, int skip, const int32_t* order, const double* keys, const double* sorted,
        const int32_t* offsets, const int32_t* segments, const int32_t* episodes,
        int total, int ns, int base, int key, int dims, double eps, double margin, int delta,
        uint8_t* out) {
    const Pool pool{features, width, alpha};
    const Chunk chunk{order, keys, sorted, offsets, segments, episodes, total, ns, base, key, dims};
    std::vector<uint8_t> cells(int64_t(rows) * total), hits(int64_t(rows) * ns);
    int64_t evaluated = 0;
    for (int r = 0; r < rows; ++r)
        evaluated += score_row(pool, chunk, projection + int64_t(start + r) * dims,
                               start + r, skip, nullptr, eps, margin,
                               cells.data() + int64_t(r) * total, hits.data() + int64_t(r) * ns);
    for (int r = 0; r < rows - delta; ++r) {
        const auto* left = cells.data() + int64_t(r) * total;
        const auto* right = left + int64_t(delta) * total;
        for (int y = 0; y < ns; ++y) {
            if (!hits[r * ns + y] || !hits[(r + delta) * ns + y])
                continue;
            const int first = offsets[y], last = offsets[y + 1];
            for (int a = first; a < last - 1; ++a) {
                if (left[a] && std::memchr(right + a + 1, 1, std::min(last - a - 1, 2 * delta))) {
                    out[y * (rows - delta) + r] = 1;
                    break;
                }
            }
        }
    }
    return evaluated;
}

extern "C" int64_t iqe_trimmed_matches(
        const float* features, const double* projection, int width, const double* alpha,
        int start, int rows, int skip, const int32_t* order, const double* keys, const double* sorted,
        const int32_t* offsets, const int32_t* segments, const int32_t* episodes,
        int total, int ns, int base, int key, int dims, double eps, double margin,
        const double* arc, double min_arc, double max_arc, double min_eta, double eta_offset,
        int32_t* matches) {
    const Pool pool{features, width, alpha};
    const Chunk chunk{order, keys, sorted, offsets, segments, episodes, total, ns, base, key, dims};
    std::vector<uint8_t> cells(int64_t(rows) * total), hits(int64_t(rows) * ns), keep(ns);
    for (int y = 0; y < ns; ++y)
        keep[y] = arc[base + offsets[y + 1] - 1] - arc[base + offsets[y]] >= min_arc;
    const auto score = [&](int r) {
        return score_row(pool, chunk, projection + int64_t(start + r) * dims, start + r,
                         skip, keep.data(), eps, margin, cells.data() + int64_t(r) * total,
                         hits.data() + int64_t(r) * ns);
    };
    const auto restrict_to = [&](int r) {
        bool any = false;
        for (int y = 0; y < ns; ++y) {
            keep[y] &= hits[r * ns + y];
            any |= keep[y];
        }
        return any;
    };
    int64_t evaluated = score(0);
    if (!restrict_to(0))
        return evaluated;
    evaluated += score(rows - 1);
    if (!restrict_to(rows - 1))
        return evaluated;
    for (int r = 1; r < rows - 1; ++r) {
        evaluated += score(r);
        if (!restrict_to(r))
            return evaluated;
    }
    std::vector<int32_t> windows;
    for (int y = 0; y < ns; ++y) {
        if (!keep[y])
            continue;
        const int first = offsets[y], len = offsets[y + 1] - first;
        windows.resize(2 * len);
        const int count = trimmed(cells.data() + first, rows, len, total, windows.data());
        for (int w = 0; w < count; ++w) {
            const int a = base + first + windows[2 * w], b = base + first + windows[2 * w + 1];
            const double length = arc[b] - arc[a];
            if (length >= min_arc && length <= max_arc &&
                directed(pool[a], pool[b], width, alpha).forward >= min_eta * (length + eta_offset))
                matches[b - base] = a;
        }
    }
    return evaluated;
}

extern "C" int iqe_trimmed(const uint8_t* cells, int rows, int cols, int32_t* pairs) {
    return trimmed(cells, rows, cols, cols, pairs);
}

extern "C" void iqe_choose(const float* features, int width, const double* alpha, int start,
                           const int32_t* support, int stride, const int32_t* uncovered,
                           int first, int last, int min_frames, double min_net, int min_support,
                           int longest_first, int32_t* selected) {
    const Pool pool{features, width, alpha};
    const int min_overlap = (min_frames + 1) / 2;
    std::tuple<int64_t, int, int> best{0, 0, 0};
    for (int i = 0; i <= last - min_overlap + 1 && i < stride; ++i) {
        for (int j = stride - 1; j >= std::max(i + min_frames - 1, first + min_overlap - 1); --j) {
            const int count = support[int64_t(i) * stride + j] + 1;
            if (count < min_support)
                continue;
            const int gain = uncovered[j + 1] - uncovered[i], len = j - i + 1;
            const auto rank = longest_first ? std::make_tuple(int64_t(len), gain, count)
                                            : std::make_tuple(int64_t(gain) * count, gain, len);
            if (rank > best && directed(pool[start + i], pool[start + j], width, alpha).forward >= min_net) {
                best = rank;
                selected[0] = i;
                selected[1] = j;
                selected[2] = count;
            }
        }
    }
}

extern "C" double iqe_frechet(const float* features, const double* proj, int dims, int width,
                              const double* alpha, int first, int rows, int second, int cols,
                              double eps, double margin, int trace, int32_t* path, int32_t* length) {
    const Pool pool{features, width, alpha};
    const auto cost = [&](int a, int b) {
        if (within_bound(proj + int64_t(a) * dims, proj + int64_t(b) * dims, dims, eps + margin))
            return symmetric(pool[a], pool[b], width, alpha);
        return unreachable;
    };
    if (cost(first, second) > eps || cost(first + rows - 1, second + cols - 1) > eps)
        return unreachable;
    std::vector<double> previous(cols + 1, unreachable), current(cols + 1, unreachable);
    std::vector<uint8_t> parent(trace ? int64_t(rows) * cols : 0);
    previous[0] = 0.;
    for (int r = 0; r < rows; ++r) {
        bool any = false;
        for (int c = 0; c < cols; ++c) {
            double best = previous[c];
            uint8_t from = 0;
            if (previous[c + 1] < best) {
                best = previous[c + 1];
                from = 1;
            }
            if (current[c] < best) {
                best = current[c];
                from = 2;
            }
            double value = best <= eps ? std::max(best, cost(first + r, second + c)) : unreachable;
            current[c + 1] = value <= eps ? value : unreachable;
            any |= value <= eps;
            if (trace)
                parent[r * int64_t(cols) + c] = from;
        }
        previous[0] = unreachable;
        current.swap(previous);
        if (!any)
            return unreachable;
    }
    if (trace && previous[cols] <= eps) {
        int r = rows - 1, c = cols - 1;
        while (true) {
            path[2 * *length] = first + r;
            path[2 * *length + 1] = second + c;
            ++*length;
            if (r == 0 && c == 0)
                break;
            const uint8_t from = parent[r * int64_t(cols) + c];
            r -= from != 2;
            c -= from != 1;
        }
    }
    return previous[cols];
}

extern "C" void iqe_port_costs(const float* left, int rows, const double* lp,
                              const float* right, int cols, const double* rp,
                              int dims, int width, const double* alpha, double eps,
                              double margin, double* costs) {
    const Pool a{left, width, alpha}, b{right, width, alpha};
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            *costs++ = within_bound(lp + int64_t(r) * dims, rp + int64_t(c) * dims, dims, eps + margin)
                ? symmetric(a[r], b[c], width, alpha) : unreachable;
        }
    }
}

extern "C" void iqe_chords(const float* left, const float* right, int count,
                           const int8_t* grid, int nr, int nc, double ox, double oy,
                           double unit, uint8_t* out) {
    for (int i = 0; i < count; ++i) {
        const auto* p = left + 2 * i;
        const auto* q = right + 2 * i;
        *out++ = chord(p, q, cell(p[1], oy, unit), cell(p[0], ox, unit),
                       cell(q[1], oy, unit), cell(q[0], ox, unit), grid, nr, nc, ox, oy, unit);
    }
}
