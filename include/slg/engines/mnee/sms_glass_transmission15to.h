#ifndef SLG_SMS_GLASS_TRANSMISSION15TO_H
#define SLG_SMS_GLASS_TRANSMISSION15TO_H

#include <cmath>
#include <cstddef>
#include <vector>

#include "luxrays/core/geometry/frame.h"
#include "luxrays/core/geometry/point.h"

namespace slg::sms15to {

struct Slab {
    unsigned mesh;
    luxrays::Point lo, hi;
};

// 15tp BEGIN preserve the first failing certification check for the run log.
struct Certification {
    const char *reason = "accepted";
    int mesh = -1, triangle = -1;
    std::size_t observed = 0, expected = 0;
};
// 15tp END

struct Stack {
    Certification certification;
    std::vector<Slab> slabs;
    unsigned axis = 0;
    luxrays::Point commonLo, commonHi;
    double thickness = 0.;

    // 15tq BEGIN use an orthonormal stack frame, with distances still in world units.
    luxrays::Frame frame;
    luxrays::Point frameOrigin;
    bool localFrame = false;
    float coordinateTolerance = 0.f;

    luxrays::Point ToStack(const luxrays::Point &p) const {
        if (!localFrame)
            return p;
        const auto v = frame.ToLocal(p - frameOrigin);
        return luxrays::Point(v.x, v.y, v.z);
    }

    luxrays::Normal ToStack(const luxrays::Normal &n) const {
        return localFrame ? luxrays::Normal(frame.ToLocal(luxrays::Vector(n))) : n;
    }

    luxrays::Point ToWorld(const luxrays::Point &p) const {
        return localFrame ? frameOrigin + frame.ToWorld(luxrays::Vector(p.x, p.y, p.z)) : p;
    }
    // 15tq END
};

struct Angles {
    double slopeAir, slopeGlass, geometry;
};

// The transverse travel is strictly increasing in the external sin(theta).
// The two air/glass slopes are shared by all slabs of the same material.
inline bool Solve(const luxrays::Vector &lateral, const double height, const double thickness,
        const double eta, const luxrays::Vector &axis, const luxrays::Normal &lightNormal,
        Angles &result) {
    const double rho = lateral.Length();
    const double air = height - thickness;
    if (!(air > 0.) || !(eta > 0.) || !std::isfinite(eta) || !std::isfinite(rho))
        return false;

    double lo = 0., hi = std::min(eta, 1.);
    if (rho > 0.) {
        for (unsigned i = 0; i < 32; ++i) {
            const double q = (lo + hi) * .5, s = q / eta;
            const double travel = air * q / std::sqrt(1. - q * q) +
                thickness * s / std::sqrt(1. - s * s);
            if (travel > rho)
                hi = q;
            else
                lo = q;
        }
    } else
        hi = 0.;

    const double q = (lo + hi) * .5, s = q / eta;
    const double ca = std::sqrt(1. - q * q), cg = std::sqrt(1. - s * s);
    const double derivative = air / (ca * ca * ca) + thickness / (eta * cg * cg * cg);
    const double radialScale = rho > 0. ? q / rho : 1. / derivative;
    const auto direction = static_cast<float>(ca) * axis + static_cast<float>(radialScale) * lateral;
    result = {q / ca, s / cg, radialScale * std::abs(Dot(lightNormal, direction)) / (ca * ca * derivative)};
    return result.geometry > 0. && std::isfinite(result.geometry);
}

}

#endif
