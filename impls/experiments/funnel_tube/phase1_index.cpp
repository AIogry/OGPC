#include "../../metrics/iqe_kernel.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using ogpc_iqe::directed;
using Match = std::pair<double, int>;
constexpr int leaf_size = 24;

struct Node {
    int first, last, left = -1, right = -1;
};

struct Index {
    const float* features;
    const double* projections;
    const double* alpha;
    int width, dims;
    double margin;
    std::vector<int> rows;
    std::vector<Node> nodes;
    std::vector<double> bounds;

    Index(const float* f, const double* p, const double* a, int w, int d,
          double m, const int* ids, int count)
        : features(f), projections(p), alpha(a), width(w), dims(d), margin(m),
          rows(ids, ids + count) {
        build(0, count);
    }

    const double* projection(int row) const {
        return projections + size_t(row) * dims;
    }

    const double* box(int node) const {
        return bounds.data() + size_t(node) * 2 * dims;
    }

    int build(int first, int last) {
        const int index = int(nodes.size());
        nodes.push_back({first, last});
        std::vector<double> limit(2 * dims);
        std::copy_n(projection(rows[first]), dims, limit.data());
        std::copy_n(limit.data(), dims, limit.data() + dims);
        for (int i = first + 1; i < last; ++i) {
            const auto* p = projection(rows[i]);
            for (int dim = 0; dim < dims; ++dim) {
                limit[dim] = std::min(limit[dim], p[dim]);
                limit[dims + dim] = std::max(limit[dims + dim], p[dim]);
            }
        }
        bounds.insert(bounds.end(), limit.begin(), limit.end());
        if (last - first > leaf_size) {
            int dimension = 0;
            for (int dim = 1; dim < dims; ++dim) {
                if (limit[dims + dim] - limit[dim] > limit[dims + dimension] - limit[dimension])
                    dimension = dim;
            }
            const int mid = first + (last - first) / 2;
            std::nth_element(rows.begin() + first, rows.begin() + mid, rows.begin() + last,
                [&](int a, int b) {
                    return Match(projection(a)[dimension], a) < Match(projection(b)[dimension], b);
                });
            nodes[index].left = build(first, mid);
            nodes[index].right = build(mid, last);
        }
        return index;
    }

    double distance(int a, int b) const {
        const auto pair = directed(features + size_t(a) * 2 * width,
                                   features + size_t(b) * 2 * width, width, alpha);
        return std::max(pair.forward, pair.reverse);
    }

    double lower_box(const double* point, int node) const {
        const double* limit = box(node);
        double lower = 0.;
        #pragma omp simd reduction(max:lower)
        for (int d = 0; d < dims; ++d)
            lower = std::max({lower, limit[d] - point[d], point[d] - limit[dims + d]});
        return lower;
    }

    bool within(const double* a, const double* b, double threshold) const {
        for (int d = 0; d < dims; ++d) {
            if (std::abs(a[d] - b[d]) > threshold)
                return false;
        }
        return true;
    }

    void nearest(int row, const double* point, int node, Match& best) const {
        const Node& part = nodes[node];
        if (part.left < 0) {
            for (int i = part.first; i < part.last; ++i) {
                const int candidate = rows[i];
                if (within(point, projection(candidate), best.first + margin)) {
                    const double cost = distance(row, candidate);
                    if (cost <= best.first)
                        best = std::min(best, Match(cost, candidate));
                }
            }
            return;
        }
        std::pair<double, int> left(lower_box(point, part.left), part.left);
        std::pair<double, int> right(lower_box(point, part.right), part.right);
        if (right < left)
            std::swap(right, left);
        if (left.first <= best.first + margin)
            nearest(row, point, left.second, best);
        if (right.first <= best.first + margin)
            nearest(row, point, right.second, best);
    }

    void neighbors(int row, const double* point, int node, int budget, double& limit,
                   std::priority_queue<Match>& best) const {
        const Node& part = nodes[node];
        if (part.left < 0) {
            for (int i = part.first; i < part.last; ++i) {
                const int candidate = rows[i];
                if (!within(point, projection(candidate), limit + margin))
                    continue;
                const Match match(distance(row, candidate), candidate);
                if (match.first <= limit && (int(best.size()) < budget || match < best.top())) {
                    if (int(best.size()) == budget)
                        best.pop();
                    best.push(match);
                    if (int(best.size()) == budget)
                        limit = best.top().first;
                }
            }
            return;
        }
        std::pair<double, int> left(lower_box(point, part.left), part.left);
        std::pair<double, int> right(lower_box(point, part.right), part.right);
        if (right < left)
            std::swap(right, left);
        if (left.first <= limit + margin)
            neighbors(row, point, left.second, budget, limit, best);
        if (right.first <= limit + margin)
            neighbors(row, point, right.second, budget, limit, best);
    }
};

bool boxes_meet(const double* a, const double* b, int dims, double threshold) {
    for (int i = 0; i < dims; ++i) {
        if (std::max(a[i] - b[dims + i], b[i] - a[dims + i]) > threshold)
            return false;
    }
    return true;
}

void gather(const Index& source, const Index& tube, int node, int first, int last,
            const uint8_t* covered, double radius, int* projected, double* costs) {
    const Node& part = source.nodes[node];
    if (part.last <= first || part.first >= last ||
        !boxes_meet(source.box(node), tube.box(0), source.dims, radius + source.margin))
        return;
    if (part.left >= 0) {
        gather(source, tube, part.left, first, last, covered, radius, projected, costs);
        gather(source, tube, part.right, first, last, covered, radius, projected, costs);
        return;
    }
    for (int i = std::max(part.first, first); i < std::min(part.last, last); ++i) {
        const int row = source.rows[i];
        if (covered[row])
            continue;
        const double* point = source.projection(row);
        if (tube.lower_box(point, 0) > radius + tube.margin)
            continue;
        Match best(radius, std::numeric_limits<int>::max());
        tube.nearest(row, point, 0, best);
        if (best.second != std::numeric_limits<int>::max()) {
            projected[row] = best.second;
            costs[row] = best.first;
        }
    }
}
}  // namespace

extern "C" Index* funnel_index(const float* features, const double* projections,
                              const double* alpha, int width, int dims, double margin,
                              const int* rows, int count) {
    return new Index(features, projections, alpha, width, dims, margin, rows, count);
}

extern "C" void funnel_free(Index* index) {
    delete index;
}

extern "C" void funnel_project(const Index* source, const Index* tube, int first, int last,
                               const uint8_t* covered, double radius, int* projected, double* costs) {
    gather(*source, *tube, 0, first, last, covered, radius, projected, costs);
}

extern "C" void funnel_top_neighbors(const Index* index, const int* rows, int count,
                                     int budget, double radius, int* output) {
    for (int i = 0; i < count; ++i) {
        const int row = rows[i];
        const double* point = index->projection(row);
        auto limit = radius;
        std::priority_queue<Match> matches;
        if (index->lower_box(point, 0) <= limit + index->margin)
            index->neighbors(row, point, 0, budget, limit, matches);
        int* start = output + size_t(i) * budget;
        std::fill_n(start, budget, -1);
        for (int j = int(matches.size()) - 1; j >= 0; --j) {
            start[j] = matches.top().second;
            matches.pop();
        }
    }
}

extern "C" void funnel_progress(const Index* index, const int* source, const int* goals,
                                int count, double* progress) {
    const int stride = 2 * index->width;
    for (int i = 0; i < count; ++i) {
        const float* state = index->features + size_t(source[i]) * stride;
        const float* goal = index->features + size_t(goals[i]) * stride;
        progress[i] = directed(state, goal, index->width, index->alpha).forward
                    - directed(state + stride, goal, index->width, index->alpha).forward;
    }
}

extern "C" int funnel_bridge_spans(const int* indptr, const int* fragments, const int* anchors,
                                    const double* costs, const double* arc, int lo, int hi,
                                    int count, double max_arc, int* ids, double* weights) {
    std::vector<int> last_row(count, -1), last_hit(count, -1), active;
    std::unordered_map<int, int> pairs;
    int size = 0;
    for (int b = lo; b < hi; ++b) {
        for (int j = indptr[b]; j < indptr[b + 1]; ++j) {
            const int target = fragments[j];
            for (int source : active) {
                const int a = last_row[source];
                const double length = arc[b] - arc[a];
                if (source == target || length > max_arc)
                    continue;
                const int i = last_hit[source];
                const double cost = costs[i] + length + costs[j];
                const auto [slot, inserted] = pairs.try_emplace(source * count + target, size);
                size += inserted;
                int* out = ids + 6 * slot->second;
                double* w = weights + 3 * slot->second;
                if (!inserted && std::pair(length, cost) >= std::pair(w[0], w[1] + w[0] + w[2]))
                    continue;
                out[0] = a;
                out[1] = b;
                out[2] = source;
                out[3] = target;
                out[4] = anchors[i];
                out[5] = anchors[j];
                w[0] = length;
                w[1] = costs[i];
                w[2] = costs[j];
            }
        }
        for (int i = indptr[b]; i < indptr[b + 1]; ++i) {
            const int fragment = fragments[i];
            if (last_row[fragment] < 0)
                active.push_back(fragment);
            // Equal-arc stationary frames retain the cheaper anchor.
            if (last_row[fragment] < 0 || arc[b] > arc[last_row[fragment]] || costs[i] < costs[last_hit[fragment]]) {
                last_row[fragment] = b;
                last_hit[fragment] = i;
            }
        }
    }
    return size;
}

extern "C" int funnel_flux_spans(const int* indptr, const int* fragments, const int* anchors,
                                 const int* incoming, const int* outgoing, const double* costs,
                                 const double* arc, const int* passed, const int* labels,
                                 const uint8_t* reachable, int components, const double* walk,
                                 const double* port_distances, int nports, double epsilon,
                                 int lo, int hi, double max_arc, int capacity, int* ids, double* weights) {
    struct Hit { int row, index; };
    struct Recent { Hit latest{-1, -1}, before{-1, -1}; };
    struct Witness { Hit start{}, end{}; double quality, cost, distance; };
    const bool detour = nports != 0;
    const auto rank = [detour](const Witness& w) {
        const double saving = detour ? w.distance - w.cost : 0.;
        return std::make_tuple(-saving, -w.quality, w.cost, w.start.row, w.end.row,
                               w.start.index, w.end.index);
    };
    std::unordered_map<int, Recent> starts;
    std::unordered_map<uint64_t, size_t> pairs;
    std::vector<Witness> witnesses;
    for (int b = lo; b < hi; ++b) {
        for (int j = indptr[b]; j < indptr[b + 1]; ++j) {
            if (outgoing[j] < 0)
                continue;
            for (const auto& [port, recent] : starts) {
                const auto hit = arc[recent.latest.row] < arc[b] ? recent.latest : recent.before;
                if (hit.row < 0)
                    continue;
                const int a = hit.row, i = hit.index;
                const double length = arc[b] - arc[a];
                if (fragments[i] == fragments[j] || length <= 0 || length > max_arc)
                    continue;
                const int src = labels[port], dst = labels[outgoing[j]];
                if (!detour && reachable[size_t(src) * components + dst])
                    continue;
                const double cost = length + costs[i] + costs[j];
                const double distance = detour
                    ? port_distances[size_t(outgoing[i]) * nports + incoming[j]] + walk[2*i] + walk[2*j + 1]
                    : 0.;
                if (detour && (distance <= 2.5 * std::max(cost, epsilon) || !std::isfinite(distance)))
                    continue;
                const double quality = double(passed[b] - passed[a]) / (b - a);
                const auto candidate = Witness{hit, {b, j}, quality, cost, distance};
                const uint64_t key = detour ? ((uint64_t(a) << 32) | uint32_t(b))
                                            : ((uint64_t(port) << 32) | uint32_t(outgoing[j]));
                const auto [it, inserted] = pairs.try_emplace(key, witnesses.size());
                if (inserted) {
                    witnesses.push_back(candidate);
                } else {
                    auto& old = witnesses[it->second];
                    if (rank(candidate) < rank(old))
                        old = candidate;
                }
            }
        }
        for (int i = indptr[b]; i < indptr[b + 1]; ++i) {
            if (incoming[i] < 0)
                continue;
            auto& recent = starts[incoming[i]];
            if (recent.latest.row < 0 || arc[b] > arc[recent.latest.row]) {
                recent.before = recent.latest;
                recent.latest = {b, i};
            } else if (costs[i] < costs[recent.latest.index]) {
                recent.latest = {b, i};
            }
        }
    }
    constexpr size_t detour_limit = 64;
    if (detour && witnesses.size() > detour_limit) {
        std::nth_element(witnesses.begin(), witnesses.begin() + detour_limit, witnesses.end(),
                         [&](const Witness& a, const Witness& b) { return rank(a) < rank(b); });
        witnesses.resize(detour_limit);
    }
    const int count = int(witnesses.size());
    if (count > capacity)
        return -count;
    for (const auto& witness : witnesses) {
        const auto [a, i] = witness.start;
        const auto [b, j] = witness.end;
        *ids++ = a;
        *ids++ = b;
        *ids++ = fragments[i];
        *ids++ = fragments[j];
        *ids++ = anchors[i];
        *ids++ = anchors[j];
        *weights++ = arc[b] - arc[a];
        *weights++ = costs[i];
        *weights++ = costs[j];
        *weights++ = witness.quality;
        *weights++ = witness.distance;
    }
    return count;
}

extern "C" void funnel_port_distances(const int* indptr, const int* targets, const double* weights,
                                      int size, const int* entries, const int* exits, const int* order,
                                      const int* cuts, int lo, int hi, double* output) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> distances(size);
    std::vector<int> wanted(size, -1);
    std::vector<Match> heap;
    const std::greater<Match> greater;
    for (int group = lo; group < hi; ++group) {
        std::fill(distances.begin(), distances.end(), inf);
        heap.clear();
        const int first = cuts[group], last = cuts[group + 1];
        int pending = 0;
        for (int i = first; i < last; ++i) {
            const int target = exits[order[i]];
            if (wanted[target] != group) {
                wanted[target] = group;
                ++pending;
            }
        }
        const int source = entries[order[first]];
        distances[source] = 0.;
        heap.emplace_back(0., source);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), greater);
            const auto [distance, node] = heap.back();
            heap.pop_back();
            if (distance != distances[node])
                continue;
            if (wanted[node] == group && --pending == 0)
                break;
            for (int edge = indptr[node]; edge < indptr[node + 1]; ++edge) {
                const int target = targets[edge];
                const double path = distance + weights[edge];
                if (path < distances[target]) {
                    distances[target] = path;
                    heap.emplace_back(path, target);
                    std::push_heap(heap.begin(), heap.end(), greater);
                }
            }
        }
        for (int i = first; i < last; ++i) {
            const int row = order[i];
            output[row] = distances[exits[row]];
        }
    }
}

extern "C" int funnel_fragment_candidates(const double* boxes, int count, int dims,
                                          int source, double threshold, int* candidates) {
    int found = 0;
    const double* a = boxes + size_t(source) * 2 * dims;
    for (int target = source + 1; target < count; ++target) {
        const double* b = boxes + size_t(target) * 2 * dims;
        bool forward = true, reverse = true;
        for (int k = 0; k < dims && (forward || reverse); k += 2) {
            forward &= std::max(a[k] - b[dims + k], b[k + 1] - a[dims + k + 1]) <= threshold;
            reverse &= std::max(b[k] - a[dims + k], a[k + 1] - b[dims + k + 1]) <= threshold;
        }
        if (forward || reverse)
            candidates[found++] = target;
    }
    return found;
}

