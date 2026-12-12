#ifndef SLG_SMS_GLASS_SIDE15TH_H
#define SLG_SMS_GLASS_SIDE15TH_H

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>

#include "luxrays/core/geometry/normal.h"
#include "luxrays/core/geometry/point.h"

namespace slg::sms15th {

struct Plane {
    luxrays::Point point;
    luxrays::Normal normal;
    float Distance(const luxrays::Point &p) const { return Dot(p - point, normal); }
};

struct Box {
    unsigned meshIndex;
    std::array<Plane, 6> planes;
};

struct Path {
    std::array<luxrays::Point, 3> points;
    double solidAnglePerArea;
};

inline bool Solve(const luxrays::Point &receiver, const luxrays::Point &light,
        const luxrays::Normal &lightNormal, const Plane &entry, const Plane &side,
        const double a, const double b, const double thickness, const double eta, Path &path) {
    using namespace luxrays;
    const double lightSide = side.Distance(light);
    if (!std::isfinite(eta) || !(eta > 0.) || !(thickness > 0.) ||
            !(lightSide < 0.) || !(side.Distance(receiver) < 0.))
        return false;

    // Unfold the internal reflection. The virtual exit plane stays parallel to
    // the entry, since the side normal is perpendicular to both.
    const Point virtualLight = light - static_cast<float>(2. * lightSide) * Vector(side.normal);
    const Vector axis = -Vector(entry.normal);
    const Vector delta = virtualLight - receiver;
    const Vector lateral = delta - Dot(delta, axis) * axis;
    const double rho = lateral.Length();
    if (!(rho > 0.) || !std::isfinite(rho))
        return false;

    double lo = 0., hi = std::min(eta, 1.);
    for (unsigned i = 0; i < 32; ++i) {
        const double q = (lo + hi) * .5;
        const double s = q / eta;
        const double offset = (a + b) * q / std::sqrt(1. - q * q) +
            thickness * s / std::sqrt(1. - s * s);
        if (offset > rho)
            hi = q;
        else
            lo = q;
    }
    const double q = (lo + hi) * .5, s = q / eta;
    const double outsideCos = std::sqrt(1. - q * q), insideCos = std::sqrt(1. - s * s);
    const Vector d = static_cast<float>(q / rho) * lateral + static_cast<float>(outsideCos) * axis;
    const Point front = receiver + static_cast<float>(a / outsideCos) * d;
    const Point virtualExit = virtualLight - static_cast<float>(b / outsideCos) * d;
    const float frontSide = side.Distance(front), exitSide = side.Distance(virtualExit);
    if (!(frontSide < 0.f && exitSide > 0.f))
        return false;

    const Point bounce = front + (-frontSide / (exitSide - frontSide)) * (virtualExit - front);
    const Point back = virtualExit - (2.f * exitSide) * Vector(side.normal);
    const Vector virtualNormal = Vector(lightNormal) - (2.f * Dot(lightNormal, side.normal)) * Vector(side.normal);

    // Implicit derivative of transverse travel with respect to the external
    // sin(theta). Mirroring the endpoint preserves area.
    const double derivative = (a + b) / (outsideCos * outsideCos * outsideCos) +
        thickness / (eta * insideCos * insideCos * insideCos);
    const double geometry = q * std::abs(Dot(virtualNormal, d)) /
        (outsideCos * outsideCos * derivative * rho);
    if (!(geometry > 0.) || !std::isfinite(geometry))
        return false;
    path = {{front, bounce, back}, geometry};
    return true;
}

// 15tj BEGIN solve the unfolded path through a parallel glass stack.
struct Layer {
    float entry, exit, eta;
    const Box *pane;
};

struct StackPath {
    struct Hit { luxrays::Point point; unsigned mesh; bool entering; };
    std::vector<Hit> hits;
    unsigned reflection;
    double solidAnglePerArea;
};

// 15tl BEGIN share the unfolded solution between coplanar candidate reflectors.
struct StackProjection {
    struct Pane { luxrays::Point front, back; const Box *box; };
    std::vector<Pane> panes;
    double solidAnglePerArea = 0.;
};

inline bool ProjectStack(const luxrays::Point &receiver, const luxrays::Point &light,
        const luxrays::Normal &lightNormal, const luxrays::Vector &axis,
        const luxrays::Normal &sideNormal, const float lightSide, const std::span<const Layer> layers,
        StackProjection &projection) {
    using namespace luxrays;
    const Point virtualLight = light - 2.f * lightSide * Vector(sideNormal);
    const Vector delta = virtualLight - receiver;
    const float height = Dot(delta, axis);
    const Vector lateral = delta - height * axis;
    const double rho = lateral.Length();
    if (!(rho > 0.) || !std::isfinite(rho))
        return false;

    double air = height, hi = 1.;
    for (const auto &layer : layers) {
        air -= layer.exit - layer.entry;
        hi = std::min<double>(hi, layer.eta);
    }
    if (!(air > 0.) || !(hi > 0.))
        return false;
    const auto cosine = [](const double q) { return std::sqrt(1. - q * q); };
    double lo = 0.;
    for (unsigned i = 0; i < 32; ++i) {
        const double q = (lo + hi) * .5;
        double offset = air * q / cosine(q);
        for (const auto &layer : layers) {
            const double s = q / layer.eta;
            offset += (layer.exit - layer.entry) * s / cosine(s);
        }
        if (offset > rho)
            hi = q;
        else
            lo = q;
    }
    const double q = (lo + hi) * .5, cosOutside = cosine(q);
    const double airSlope = q / cosOutside;
    double derivative = air / (cosOutside * cosOutside * cosOutside);
    double travel = 0.;
    float depth = 0.f;
    const Vector tangent = lateral / static_cast<float>(rho);
    const auto position = [&](float h, double t) {
        return receiver + h * axis + static_cast<float>(t) * tangent;
    };
    projection.panes.clear();
    projection.panes.reserve(layers.size());
    for (const auto &layer : layers) {
        travel += (layer.entry - depth) * airSlope;
        const Point front = position(layer.entry, travel);
        const double s = q / layer.eta, c = cosine(s);
        travel += (layer.exit - layer.entry) * s / c;
        derivative += (layer.exit - layer.entry) / (layer.eta * c * c * c);
        projection.panes.push_back({front, position(layer.exit, travel), layer.pane});
        depth = layer.exit;
    }

    const Vector d = static_cast<float>(q) * tangent + static_cast<float>(cosOutside) * axis;
    const Vector n = Vector(lightNormal) - 2.f * Dot(lightNormal, sideNormal) * Vector(sideNormal);
    const double geometry = q * std::abs(Dot(n, d)) / (cosOutside * cosOutside * derivative * rho);
    if (!(geometry > 0.) || !std::isfinite(geometry))
        return false;
    projection.solidAnglePerArea = geometry;
    return true;
}

inline bool FoldStack(const StackProjection &projection, const Plane &side,
        const Box &reflector, StackPath &path) {
    using namespace luxrays;
    const auto reflected = std::find_if(projection.panes.begin(), projection.panes.end(),
        [&reflector](const auto &pane) { return pane.box == &reflector; });
    if (reflected == projection.panes.end())
        return false;
    const float a = side.Distance(reflected->front), b = side.Distance(reflected->back);
    if (!(a < 0.f && b > 0.f))
        return false;

    bool folded = false;
    const auto fold = [&](const Point &p) {
        return folded ? p - 2.f * side.Distance(p) * Vector(side.normal) : p;
    };
    path.hits.clear();
    path.hits.reserve(2 * projection.panes.size() + 1);
    for (const auto &pane : projection.panes) {
        path.hits.push_back({fold(pane.front), pane.box->meshIndex, true});
        if (&pane == &*reflected) {
            path.reflection = path.hits.size();
            path.hits.push_back({pane.front + (-a / (b - a)) * (pane.back - pane.front),
                pane.box->meshIndex, false});
            folded = true;
        }
        path.hits.push_back({fold(pane.back), pane.box->meshIndex, false});
    }
    path.solidAnglePerArea = projection.solidAnglePerArea;
    return true;
}
// 15tl END

} // namespace slg::sms15th

#endif
