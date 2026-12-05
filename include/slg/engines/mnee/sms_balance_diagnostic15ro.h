#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>

#include "slg/engines/mnee/sms_survival_diagnostic15rm.h"

// 15ro BEGIN SMS/PATH balance-weight diagnostic in emitter area
namespace slg::sms15ro {

// Independent trial with success probability (nativePdfA + smsBasePdfA * p) / majorant,
// where p is the chance that the SMS seed sampler returns this solution.
template <typename Repeat>
double SampleInverseMixture(const double nativePdfA, const double smsBasePdfA, Repeat &&repeat,
		std::mt19937 &branchRng, std::mt19937 &rouletteRng) {
	const double majorant = nativePdfA + smsBasePdfA;
	if (!(majorant > 0.) || !std::isfinite(majorant))
		return 0.;
	if (smsBasePdfA == 0.)
		return 1. / nativePdfA;
	const double nativeChance = nativePdfA / majorant;
	return sms15rm::SampleRetryWeight([&]() {
		return std::generate_canonical<double, 53>(branchRng) < nativeChance || repeat();
	}, rouletteRng).weight / majorant;
}

struct Audit {
	static constexpr unsigned probeCount = 2u, probabilityTrials = 8192u, groups = 2048u;

	struct Measurement {
		double nativePdfA = 0., smsBasePdfA = 0.;
		double meanInverse = 0., squaredDeltas = 0.;
		unsigned matches = 0u;
	};

	std::atomic<unsigned> claimed{0u};
	std::array<Measurement, probeCount> measurements{};

	void Reset() {
		claimed.store(0u, std::memory_order_relaxed);
		measurements = {};
	}

	bool Available() const { return claimed.load(std::memory_order_relaxed) < probeCount; }

	template <typename Repeat>
	void Run(const double nativePdfA, const double smsBasePdfA, Repeat &&repeat) {
		unsigned slot = claimed.load(std::memory_order_relaxed);
		do {
			if (slot >= probeCount)
				return;
		} while (!claimed.compare_exchange_weak(slot, slot + 1u, std::memory_order_relaxed));

		auto &measurement = measurements[slot];
		measurement.nativePdfA = nativePdfA;
		measurement.smsBasePdfA = smsBasePdfA;
		std::mt19937 referenceRng(15000u + 4u * slot), seedRng(15001u + 4u * slot),
			branchRng(15002u + 4u * slot), rouletteRng(15003u + 4u * slot);
		for (unsigned i = 0u; i < probabilityTrials; ++i)
			measurement.matches += repeat(referenceRng) ? 1u : 0u;
		for (unsigned i = 1u; i <= groups; ++i) {
			const double inverse = SampleInverseMixture(nativePdfA, smsBasePdfA,
				[&]() { return repeat(seedRng); }, branchRng, rouletteRng);
			const double delta = inverse - measurement.meanInverse;
			measurement.meanInverse += delta / i;
			measurement.squaredDeltas += delta * (inverse - measurement.meanInverse);
		}
	}

	void Log(FILE *file) const {
		for (unsigned i = 0u; i < claimed.load(std::memory_order_relaxed); ++i) {
			const auto &m = measurements[i];
			const double p = static_cast<double>(m.matches) / probabilityTrials;
			const double smsPdfA = m.smsBasePdfA * p;
			const double mixturePdfA = m.nativePdfA + smsPdfA;
			fprintf(file, "phase15ro SMS_MIS_BALANCE slot=%u groups=%u probabilityTrials=%u matches=%u "
				"estimatedP=%.9g nativePdfA=%.9g smsBasePdfA=%.9g smsPdfA=%.9g "
				"meanInversePdfA=%.9g meanWeightSum=%.9g standardErrorWeightSum=%.9g filmChanged=0\n",
				i, groups, probabilityTrials, m.matches, p, m.nativePdfA, m.smsBasePdfA, smsPdfA,
				m.meanInverse, mixturePdfA * m.meanInverse,
				mixturePdfA * std::sqrt(m.squaredDeltas / (groups * (groups - 1.))));
		}
	}
};

inline Audit audit;

} // namespace slg::sms15ro
// 15ro END SMS/PATH balance-weight diagnostic in emitter area
