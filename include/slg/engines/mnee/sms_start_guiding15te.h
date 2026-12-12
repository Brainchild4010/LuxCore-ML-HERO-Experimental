#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <random>

#include "slg/engines/mnee/sms_replay_diagnostic15rk.h"

namespace slg::sms15te {

using namespace luxrays;

inline constexpr unsigned historySize = 4;
inline constexpr unsigned cacheSize = 256;
inline constexpr unsigned tileSize = 16;
inline constexpr float guideProbability = .5f;
inline constexpr float guideRadius = .012f;

struct Key {
	const void *scene = nullptr, *receiver = nullptr, *light = nullptr;
	unsigned tileX = 0, tileY = 0;
	bool operator==(const Key &) const = default;
};

struct Entry {
	Key key;
	std::array<Point, historySize> starts;
	unsigned size = 0, next = 0;

	void Record(const Point &start) {
		starts[next] = start;
		next = (next + 1u) % historySize;
		size = std::min(size + 1u, historySize);
	}
};

struct Counters {
	std::atomic<unsigned long long> starts{0}, guided{0}, contributed{0},
		guidedContributed{0}, retries{0};
};

inline std::atomic<unsigned> generation{0};
inline Counters counters;

inline void Reset() {
	counters.starts.store(0, std::memory_order_relaxed);
	counters.guided.store(0, std::memory_order_relaxed);
	counters.contributed.store(0, std::memory_order_relaxed);
	counters.guidedContributed.store(0, std::memory_order_relaxed);
	counters.retries.store(0, std::memory_order_relaxed);
	generation.fetch_add(1, std::memory_order_relaxed);
}

inline Entry &History(const Key &key) {
	struct Cache {
		unsigned generation = 0;
		std::array<Entry, cacheSize> entries;
	};
	static thread_local Cache cache;
	const unsigned current = generation.load(std::memory_order_relaxed);
	if (cache.generation != current) {
		for (auto &entry : cache.entries)
			entry.size = 0;
		cache.generation = current;
	}
	size_t hash = std::hash<const void *>{}(key.receiver);
	const auto mix = [&](const size_t value) {
		hash ^= value + 0x9e3779b9u + (hash << 6) + (hash >> 2);
	};
	mix(std::hash<const void *>{}(key.scene));
	mix(std::hash<const void *>{}(key.light));
	mix(key.tileX);
	mix(key.tileY);
	Entry &entry = cache.entries[hash % cacheSize];
	if (!entry.size || !(entry.key == key)) {
		entry.key = key;
		entry.size = entry.next = 0u;
	}
	return entry;
}

struct Snapshot {
	std::array<mnee15rb::Vec2, historySize> centers;
	unsigned size = 0;

	Snapshot(const Entry *history, const Frame &frame, const Point &origin) {
		if (!history)
			return;
		for (unsigned i = 0; i < history->size; ++i) {
			const Vector start = frame.ToLocal(history->starts[i] - origin);
			if (!(start.z > .5f * start.Length()) || !mnee15rb::Finite(start))
				continue;
			centers[size++] = mnee15rb::Vec2(start.x / start.z, start.y / start.z);
		}
	}

	Ray Sample(std::mt19937 &rng, const Frame &frame, const Point &origin,
			const float distance, const float time) const {
		std::uniform_int_distribution<unsigned> pick(0, size - 1u);
		const auto &center = centers[pick(rng)];
		float x, y;
		const float u = std::generate_canonical<float, 24>(rng);
		const float v = std::generate_canonical<float, 24>(rng);
		ConcentricSampleDisk(u, v, &x, &y);
		const Vector direction = Normalize(frame.ToWorld(Vector(
			center.x + guideRadius * x, center.y + guideRadius * y, 1.f)));
		return Ray(origin, direction, 0.f, distance / Dot(direction, frame.Z), time);
	}
};

} // namespace slg::sms15te
