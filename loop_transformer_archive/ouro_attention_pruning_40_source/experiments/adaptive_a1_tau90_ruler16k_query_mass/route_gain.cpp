#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>

namespace {
constexpr int pair_index[4][4] = {
    {-1, 0, 1, 2}, {-1, -1, 3, 4}, {-1, -1, -1, 5}, {-1, -1, -1, -1}
};

inline double route_loss(const float* cost, uint8_t mask) {
    double loss = 0.0;
    for (int r = 0; r < 3; ++r) {
        int s = r;
        while (s < 4 && !(mask & (1u << s))) ++s;
        if (s == 4) return NAN;
        if (s != r) loss += static_cast<double>(cost[pair_index[r][s]]);
    }
    return loss;
}

struct Node {
    double gain;
    int32_t group;
    int8_t loop;
    int8_t revision;
};
struct LowerPriority {
    bool operator()(const Node& a, const Node& b) const {
        if (a.gain != b.gain) return a.gain < b.gain;
        if (a.group != b.group) return a.group > b.group;
        if (a.loop != b.loop) return a.loop > b.loop;
        return a.revision > b.revision;
    }
};
}

extern "C" int allocate_route_gain(const float* costs, const uint8_t* available,
                                    const uint8_t* live, int64_t groups,
                                    int64_t extra_slots, uint8_t* masks) {
    if (!costs || !available || !live || !masks || groups < 0 || extra_slots < 0)
        return -1;
    std::vector<int8_t> revisions(groups, 0);
    std::priority_queue<Node, std::vector<Node>, LowerPriority> heap;
    auto refresh = [&](int32_t g) {
        const float* cost = costs + 6LL * g;
        double before = route_loss(cost, masks[g]);
        for (int8_t r = 0; r < 3; ++r) {
            uint8_t bit = static_cast<uint8_t>(1u << r);
            if ((available[g] & bit) && !(masks[g] & bit)) {
                double gain = before - route_loss(cost, masks[g] | bit);
                if (gain > 0.0) heap.push({gain, g, r, revisions[g]});
            }
        }
    };
    for (int64_t g = 0; g < groups; ++g) {
        masks[g] = live[g] ? 8u : 0u;
        if (live[g]) {
            if (!(available[g] & 8u)) return -2;
            refresh(static_cast<int32_t>(g));
        }
    }
    int64_t used = 0;
    while (!heap.empty() && used < extra_slots) {
        Node best = heap.top();
        heap.pop();
        int32_t g = best.group;
        if (best.revision != revisions[g]) continue;
        masks[g] |= static_cast<uint8_t>(1u << best.loop);
        ++revisions[g];
        ++used;
        refresh(g);
    }
    return static_cast<int>(used);
}
