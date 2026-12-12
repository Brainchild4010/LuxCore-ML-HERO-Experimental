#ifndef SLG_MLHERO_BIDIR_LINE_DIAGNOSTICS15TG_H
#define SLG_MLHERO_BIDIR_LINE_DIAGNOSTICS15TG_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "slg/engines/bidircpu/bidircpu.h"

namespace slg::mlhero15tg {

constexpr unsigned MaxDepth = 32;
constexpr unsigned MaxClasses = 128;
constexpr unsigned DetailCount = 8;

struct Region {
    int x, y;
    const char *name;
};

struct Vertex {
    luxrays::Point position;
    luxrays::Normal normal;
    unsigned object, material, event;
    bool entering;
};

inline Vertex Surface(const PathVertexVM &v, const unsigned event) {
    return {v.bsdf.hitPoint.p, v.bsdf.hitPoint.geometryN,
        v.bsdf.IsVolume() ? ~0u : v.bsdf.GetObjectID(),
        static_cast<unsigned>(v.bsdf.GetMaterialType()), event, v.bsdf.hitPoint.intoObject};
}

inline std::string Signature(const Vertex &v) {
    const bool glass = v.material == GLASS || v.material == ROUGHGLASS || v.material == ARCHGLASS;
    const char *event = v.event & TRANSMIT ? "T" : v.event & REFLECT ? "R" : "V";
    const auto &n = v.normal;
    const float ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    const char *face = ax >= ay && ax >= az ? (n.x < 0.f ? "-X" : "+X") :
        ay >= az ? (n.y < 0.f ? "-Y" : "+Y") : (n.z < 0.f ? "-Z" : "+Z");
    if (glass)
        return "|G" + std::to_string(v.object) + face + event + (v.entering ? "in" : "out");
    return "|M" + std::to_string(v.material) + "#" + std::to_string(v.object) + event;
}

struct PathClass {
    unsigned long long count = 0;
    double sumY = 0., sumAbsY = 0., sumMIS = 0., maxAbsY = -1.;
    luxrays::Spectrum peakRgb;
    float x = 0.f, y = 0.f, peakMIS = 0.f;
    std::vector<Vertex> vertices;
};

struct Totals {
    unsigned long long count = 0, omitted = 0;
    double sumY = 0., omittedY = 0.;
    std::map<std::string, PathClass> classes;
};

class Trace {
public:
    bool Configure(const char *settings, unsigned width, unsigned height) {
        int consumed = -1;
        if (std::sscanf(settings, "%d,%d;%d,%d;%d,%d;%d%n", &regions[0].x, &regions[0].y,
                &regions[1].x, &regions[1].y, &regions[2].x, &regions[2].y, &radius, &consumed) != 7 ||
                consumed < 0 || settings[consumed] != '\0' || radius < 0 || radius > 24)
            return false;
        for (const auto &region : regions) {
            if (region.x < 0 || region.y < 0 || static_cast<unsigned>(region.x) >= width ||
                    static_cast<unsigned>(region.y) >= height)
                return false;
        }
        filmHeight = height;
        return true;
    }

    void Record(const char *technique, float x, float filmY, const luxrays::Spectrum &rgb,
            float mis, unsigned lightGroup, unsigned lightType, const PathVertexVM *eye,
            unsigned eyeEvent, const PathVertexVM *light, unsigned lightEvent) {
        const float y = filmHeight - filmY;
        unsigned mask = 0;
        for (unsigned i = 0; i < regions.size(); ++i) {
            if (x >= regions[i].x - radius && x < regions[i].x + radius + 1 &&
                    y >= regions[i].y - radius && y < regions[i].y + radius + 1)
                mask |= 1u << i;
        }
        if (!mask || rgb.Black() || !std::isfinite(rgb.Y()))
            return;

        std::string key = std::string(technique) + "/type" + std::to_string(lightType) +
            "/group" + std::to_string(lightGroup);
        std::array<Vertex, 2 * MaxDepth + 2> vertices;
        unsigned count = 0;
        const auto append = [&](const Vertex &vertex) {
            vertices[count++] = vertex;
            key += Signature(vertex);
        };
        // Log the complete sequence in transport order, from emitter to camera.
        if (light) {
            for (unsigned i = 1; i < light->depth && i <= MaxDepth; ++i)
                append(lightPrefix[i - 1]);
            if (light->depth > MaxDepth + 1)
                key += "|...";
            append(Surface(*light, lightEvent));
        }
        key += "|JOIN";
        if (eye) {
            if (eyeEvent)
                append(Surface(*eye, eyeEvent));
            if (eye->depth > MaxDepth + 1)
                key += "|...";
            for (unsigned i = std::min(eye->depth - 1, MaxDepth); i > 0; --i) {
                auto vertex = eyePrefix[i - 1];
                if (vertex.event & TRANSMIT)
                    vertex.entering = !vertex.entering;
                append(vertex);
            }
        }

        for (unsigned i = 0; i < regions.size(); ++i) {
            if (!(mask & (1u << i)))
                continue;
            auto &total = totals[i];
            ++total.count;
            total.sumY += rgb.Y();
            auto pos = total.classes.find(key);
            if (pos == total.classes.end()) {
                if (total.classes.size() == MaxClasses) {
                    ++total.omitted;
                    total.omittedY += rgb.Y();
                    continue;
                }
                pos = total.classes.try_emplace(key).first;
            }
            auto &entry = pos->second;
            ++entry.count;
            entry.sumY += rgb.Y();
            entry.sumAbsY += std::fabs(rgb.Y());
            entry.sumMIS += mis;
            if (std::fabs(rgb.Y()) > entry.maxAbsY) {
                entry.maxAbsY = std::fabs(rgb.Y());
                entry.peakRgb = rgb;
                entry.peakMIS = mis;
                entry.x = x;
                entry.y = y;
                entry.vertices.assign(vertices.begin(), vertices.begin() + count);
            }
        }
    }

    void Report(FILE *file, unsigned thread) const {
        for (unsigned i = 0; i < regions.size(); ++i) {
            const auto &region = regions[i];
            const auto &total = totals[i];
            std::fprintf(file, "phase15tg REGION thread=%u name=%s pixel=(%d,%d) radius=%d "
                "contributions=%llu sumY=%.12g classes=%zu omitted=%llu omittedY=%.12g\n",
                thread, region.name, region.x, region.y, radius, total.count, total.sumY,
                total.classes.size(), total.omitted, total.omittedY);
            using Class = std::pair<const std::string, PathClass>;
            std::vector<const Class *> ranked;
            for (const auto &entry : total.classes)
                ranked.push_back(&entry);
            std::sort(ranked.begin(), ranked.end(), [](const Class *a, const Class *b) {
                return a->second.sumAbsY > b->second.sumAbsY;
            });
            for (unsigned rank = 0; rank < ranked.size() && rank < DetailCount; ++rank) {
                const auto &[key, entry] = *ranked[rank];
                const auto &rgb = entry.peakRgb;
                std::fprintf(file, "phase15tg PATH thread=%u region=%s rank=%u route=%s "
                    "count=%llu sumY=%.12g sumAbsY=%.12g meanMIS=%.9g "
                    "examplePixel=(%.4f,%.4f) exampleRGB=(%.9g,%.9g,%.9g) exampleMIS=%.9g\n",
                    thread, region.name, rank + 1, key.c_str(), entry.count, entry.sumY, entry.sumAbsY,
                    entry.sumMIS / entry.count, entry.x, entry.y, rgb.c[0], rgb.c[1], rgb.c[2], entry.peakMIS);
                for (unsigned j = 0; j < entry.vertices.size(); ++j) {
                    const auto &v = entry.vertices[j];
                    std::fprintf(file, "phase15tg VERTEX thread=%u region=%s rank=%u order=%u "
                        "object=%u material=%u event=%u entering=%u p=(%.7g,%.7g,%.7g) Ng=(%.7g,%.7g,%.7g)\n",
                        thread, region.name, rank + 1, j + 1, v.object, v.material, v.event,
                        v.entering ? 1u : 0u, v.position.x, v.position.y, v.position.z,
                        v.normal.x, v.normal.y, v.normal.z);
                }
            }
        }
    }

    std::array<Vertex, MaxDepth> eyePrefix, lightPrefix;
    float eyeX = 0.f, eyeY = 0.f;
    unsigned emittedLightType = ~0u;

private:
    std::array<Region, 3> regions{{{0, 0, "line"}, {0, 0, "beside"}, {0, 0, "through"}}};
    std::array<Totals, 3> totals;
    unsigned filmHeight = 0;
    int radius = 0;
};

} // namespace slg::mlhero15tg

#endif
