// Double-precision first-hit rays for the SDForcer texture guide on macOS.
// Build with -ffp-contract=off. The reference advances ALL axes tied at a
// crossing. No heap storage per iteration and no floating point atomics.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <limits>

namespace {
constexpr double slab = 1e-14;
constexpr double tie = 1e-12;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr size_t chunk = 256;
struct Job {
    const uint8_t* bits;
    const double* eye;
    const double* directions;
    int64_t* result;
    size_t count;
    int res;
};

void cast(const Job& j, const double* d, int64_t* out) {
    out[0] = out[1] = out[2] = -1;
    const double* o = j.eye;
    double enter = -inf, exit = inf;
    for (int a = 0; a < 3; ++a) {
        if (!std::isfinite(o[a]) || !std::isfinite(d[a])) return;
        if (std::abs(d[a]) < slab) {
            if (o[a] < -0.5 || o[a] > 0.5) return;
        } else {
            const double l = (-0.5 - o[a]) / d[a];
            const double h = ( 0.5 - o[a]) / d[a];
            enter = std::max(enter, std::min(l, h));
            exit = std::min(exit, std::max(l, h));
        }
    }
    if (!std::isfinite(enter) || enter > exit || exit < 0.) return;
    const double start = std::max(0., enter);
    const double t = start + std::max(1e-12, start * 1e-12);
    const double cell = 1. / j.res;
    int cur[3], step[3];
    double next[3], delta[3];
    for (int a = 0; a < 3; ++a) {
        const double point = o[a] + t * d[a];
        const double v = std::floor((point + 0.5) / cell);
        cur[a] = static_cast<int>(std::max(0., std::min(v, j.res - 1.)));
        step[a] = (d[a] > slab) - (d[a] < -slab);
        const double boundary = -0.5 + (cur[a] + (step[a] > 0)) * cell;
        next[a] = step[a] ? (boundary - o[a]) / d[a] : inf;
        delta[a] = step[a] ? cell / std::abs(d[a]) : inf;
    }
    for (int k = 0; k < 3 * j.res + 3; ++k) {
        const size_t key = (size_t(cur[0]) * j.res + cur[1]) * j.res + cur[2];
        if ((j.bits[key >> 3] >> (key & 7)) & 1) {
            for (int a = 0; a < 3; ++a) out[a] = cur[a];
            return;
        }
        const double n = std::min(next[0], std::min(next[1], next[2]));
        if (!std::isfinite(n) || n > exit + tie) return;
        const double eps = tie * std::max(1., std::abs(n));
        for (int a = 0; a < 3; ++a) {
            if (std::abs(next[a] - n) > eps) continue;
            cur[a] += step[a];
            if (cur[a] < 0 || cur[a] >= j.res) return;
            next[a] += delta[a];
        }
    }
}

void group(void* ctx, size_t i) {
    const auto& job = *static_cast<const Job*>(ctx);
    const size_t end = std::min(job.count, (i + 1) * chunk);
    for (size_t k = i * chunk; k < end; ++k)
        cast(job, job.directions + 3 * k, job.result + 3 * k);
}
} // namespace

extern "C" int first_hit(const uint8_t* bits, size_t bytes, const double* origin,
                         const double* directions, int64_t* out, size_t n, int res) {
    if (!n) return 0;
    if (!bits || !origin || !directions || !out || n > (size_t(1) << 28) ||
        res < 1 || res > 16384 || bytes < (size_t(res) * res * res + 7) / 8)
        return 1;
    Job job{bits, origin, directions, out, n, res};
    dispatch_apply_f((n + chunk - 1) / chunk, DISPATCH_APPLY_AUTO, &job, group);
    return 0;
}
