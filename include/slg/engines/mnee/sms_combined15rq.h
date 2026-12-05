#pragma once

#include <array>
#include <atomic>
#include <initializer_list>
#include <random>

// 15rq BEGIN bounded SMS/PATH MIS
namespace slg::sms15rq {

inline constexpr unsigned budget = 16u;
enum Winner { NATIVE, SMS, EXHAUSTED };

struct Race {
	Winner winner;
	unsigned trials;
};

template <typename Repeat>
Race SampleRace(const double nativePdfA, const double smsBasePdfA,
		Repeat &&matchesPath, std::mt19937 &branch) {
	const double nativeChance = nativePdfA / (nativePdfA + smsBasePdfA);
	for (unsigned i = 1u; i <= budget; ++i) {
		if (std::generate_canonical<double, 53>(branch) < nativeChance)
			return {NATIVE, i};
		if (matchesPath())
			return {SMS, i};
	}
	return {EXHAUSTED, budget};
}

// With native density q, SMS base density a and SMS success probability p,
// each race trial fails with r = a * (1 - p) / (q + a).
// An SMS sample contributes f * min(T, budget) / (q + a). Its expected
// share is a*p/(q+a) * sum(r^j, j=0..budget-1). A native sample is suppressed
// exactly when SMS wins a fresh race, leaving the complementary share.

struct Counters {
	std::atomic<unsigned long long> smsAdded{0u}, smsExhausted{0u},
		nativeKept{0u}, nativeDelegated{0u}, nativeExhausted{0u};

	void Reset() {
		for (auto *counter : {&smsAdded, &smsExhausted, &nativeKept, &nativeDelegated, &nativeExhausted})
			counter->store(0u, std::memory_order_relaxed);
	}
};

inline Counters counters;

// 15rv BEGIN count SMS film contributions from point and sphere lights
inline std::array<std::atomic<unsigned long long>, 2> analyticAdded{};
// 15rv END count SMS film contributions from point and sphere lights

// 15rw BEGIN count contributions by point-light chain length
inline std::array<std::atomic<unsigned long long>, 4> pointAddedByLength{};
// 15rw END count contributions by point-light chain length

// 15rx BEGIN count contributions by sphere-light chain length
inline std::array<std::atomic<unsigned long long>, 4> sphereAddedByLength{};
// 15rx END count contributions by sphere-light chain length

// 15rs BEGIN counters for camera-side chain lengths 2, 4, 6 and 8
struct CameraCounters {
	std::atomic<unsigned long long> smsAdded{0u}, nativeKept{0u}, nativeDelegated{0u};

	void Reset() {
		for (auto *counter : {&smsAdded, &nativeKept, &nativeDelegated})
			counter->store(0u, std::memory_order_relaxed);
	}
};

inline std::array<CameraCounters, 4> cameraCounters;

// 15ry BEGIN counters for the actual area/mesh light chain
inline std::array<CameraCounters, 4> meshByLength;
// 15ry END counters for the actual area/mesh light chain
// 15rs END counters for camera-side chain lengths 2, 4, 6 and 8

// 15ru BEGIN counters for dispersive light paths with a colored Matte receiver
struct SpectralCounters {
	std::atomic<unsigned long long> smsAdded{0u}, nativeDelegated{0u};

	void Reset() {
		smsAdded.store(0u, std::memory_order_relaxed);
		nativeDelegated.store(0u, std::memory_order_relaxed);
	}
};

inline std::array<SpectralCounters, 2> spectralCounters;
// 15ru END counters for dispersive light paths with a colored Matte receiver

} // namespace slg::sms15rq
// 15rq END bounded SMS/PATH MIS
