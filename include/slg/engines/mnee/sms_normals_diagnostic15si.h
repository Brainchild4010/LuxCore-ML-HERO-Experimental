#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>

#include "slg/engines/mnee/sms_sphere_diagnostic15sg.h"
#include "slg/scene/scene.h"

namespace slg::sms15si {

inline constexpr std::array<double, 5> thresholds{.001, .01, .1, 1., 5.};
using Counts = std::array<unsigned long long, thresholds.size() + 2>;

struct Histogram {
	std::array<std::atomic<unsigned long long>, thresholds.size() + 2> counts{};

	void Record(const unsigned bin) {
		counts[bin].fetch_add(1, std::memory_order_relaxed);
	}

	Counts Read() const {
		Counts values{};
		for (unsigned i = 0; i < values.size(); ++i)
			values[i] = counts[i].load(std::memory_order_relaxed);
		return values;
	}
};

inline std::array<Histogram, std::size(sms15sg::regions)> byRegion;
inline std::vector<Histogram> shadowObjects;

inline void Reset(const unsigned objectCount) {
	for (auto &region : byRegion)
		for (auto &counter : region.counts)
			counter.store(0, std::memory_order_relaxed);
	shadowObjects = std::vector<Histogram>(objectCount);
}

inline void Record(const sms15sg::Region &region, const unsigned meshIndex,
		const luxrays::Normal &geometry, const luxrays::Normal &shading) {
	const double x = static_cast<double>(geometry.y) * shading.z - static_cast<double>(geometry.z) * shading.y;
	const double y = static_cast<double>(geometry.z) * shading.x - static_cast<double>(geometry.x) * shading.z;
	const double z = static_cast<double>(geometry.x) * shading.y - static_cast<double>(geometry.y) * shading.x;
	const double dot = static_cast<double>(geometry.x) * shading.x +
		static_cast<double>(geometry.y) * shading.y + static_cast<double>(geometry.z) * shading.z;
	const double cross = std::sqrt(x*x + y*y + z*z);
	unsigned bin = thresholds.size() + 1;
	if (std::isfinite(cross) && std::isfinite(dot) && (cross > 0. || dot != 0.)) {
		const double degrees = std::atan2(cross, dot) * (180. / std::acos(-1.));
		bin = std::lower_bound(thresholds.begin(), thresholds.end(), degrees) - thresholds.begin();
	}
	const unsigned regionIndex = static_cast<unsigned>(&region - sms15sg::regions);
	byRegion[regionIndex].Record(bin);
	if (regionIndex == 0 && meshIndex < shadowObjects.size())
		shadowObjects[meshIndex].Record(bin);
}

inline unsigned long long Total(const Counts &counts) {
	unsigned long long total = 0;
	for (const auto count : counts)
		total += count;
	return total;
}

inline void PrintCounts(FILE *file, const Counts &counts) {
	std::fprintf(file, " total=%llu le0p001deg=%llu le0p01deg=%llu le0p1deg=%llu "
		"le1deg=%llu le5deg=%llu gt5deg=%llu invalid=%llu\n", Total(counts),
		counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6]);
}

inline void Log(FILE *file, SceneConstRef scene) {
	for (unsigned i = 0; i < byRegion.size(); ++i) {
		std::fprintf(file, "phase15si SMS_NORMAL_ANGLES region=%s", sms15sg::regions[i].name);
		PrintCounts(file, byRegion[i].Read());
	}
	struct Row {
		unsigned index;
		unsigned long long count;
	};
	std::vector<Row> objects;
	for (unsigned i = 0; i < shadowObjects.size(); ++i) {
		const auto count = Total(shadowObjects[i].Read());
		if (count)
			objects.push_back({i, count});
	}
	const auto outputEnd = objects.begin() + std::min<std::size_t>(objects.size(), 8);
	std::partial_sort(objects.begin(), outputEnd, objects.end(), [](const Row &a, const Row &b) {
		return a.count != b.count ? a.count > b.count : a.index < b.index;
	});
	for (auto it = objects.begin(); it != outputEnd; ++it) {
		const char *name = it->index < scene.GetObjects().GetSize() ?
			scene.GetObjects().GetSceneObject(it->index).GetName().c_str() : "<unavailable>";
		std::fprintf(file, "phase15si SMS_NORMAL_OBJECT region=carportShadow meshIndex=%u name=\"%s\"",
			it->index, name);
		PrintCounts(file, shadowObjects[it->index].Read());
	}
}

} // namespace slg::sms15si
