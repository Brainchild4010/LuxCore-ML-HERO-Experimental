#ifndef SLG_SMS_GLASS_SURFACE15TR_H
#define SLG_SMS_GLASS_SURFACE15TR_H

#include <array>
#include <cmath>

#include "luxrays/core/geometry/point.h"
#include "luxrays/core/geometry/normal.h"

namespace slg::sms15tr {

// A flat surface may be split into triangles with duplicated vertex indices.
// Compare the ordered edge positions so a disconnected parallel face cannot match.
inline bool SamePlanarEdge(const std::array<luxrays::Point, 3> &expected,
        const std::array<luxrays::Point, 3> &actual, const luxrays::Normal &expectedNormal,
        const luxrays::Normal &actualNormal) {
    constexpr float normalTolerance = 1e-5f;
    for (unsigned axis = 0; axis < 3u; ++axis)
        if (!(std::abs(expectedNormal[axis] - actualNormal[axis]) <= normalTolerance))
            return false;

    for (unsigned a = 0; a < 3u; ++a) {
        const auto &begin = expected[a];
        const auto &end = expected[(a + 1u) % 3u];
        if (begin == end)
            continue;
        for (unsigned b = 0; b < 3u; ++b)
            if (begin == actual[(b + 1u) % 3u] && end == actual[b])
                return true;
    }
    return false;
}

}

#endif
