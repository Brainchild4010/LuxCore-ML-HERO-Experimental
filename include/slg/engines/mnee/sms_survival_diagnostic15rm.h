#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

// 15rm BEGIN SMS survival-weighted retry diagnostic
namespace slg::sms15rm {

struct Estimate {
	static constexpr unsigned batchSize = 16u;
	static constexpr unsigned groupCount = 1024u;
	static constexpr unsigned probabilityTrials = 8192u;

	std::uint64_t totalTrials = 0u;
	unsigned terminated = 0u, matches = 0u;
	double mean = 0., sumSquaredDeltas = 0., maximum = 0.;

	double Probability() const { return static_cast<double>(matches) / probabilityTrials; }

	double StandardError() const {
		return std::sqrt(sumSquaredDeltas / (groupCount * (groupCount - 1.)));
	}

	template <typename Repeat>
	void Run(Repeat &&matchesReference, const unsigned seed) {
		std::mt19937 retryRng(seed), rouletteRng(seed + 1u), probabilityRng(seed + 2u);
		for (unsigned i = 0; i < probabilityTrials; ++i)
			matches += matchesReference(probabilityRng) ? 1u : 0u;
		for (unsigned group = 1u; group <= groupCount; ++group) {
			double weight = 0.;
			// Block j is reached with roulette probability S_j = (4 / (4 + j))^2.
			// Every executed trial contributes 1 / S_j, including the successful trial.
			// Averaging over roulette recovers the survival sum E[T] = sum_k P(T > k).
			double scale = 4.;
			bool matched = false;
			for (;;) {
				const double trialWeight = (scale * scale) / 16.;
				for (unsigned trial = 0u; trial < batchSize; ++trial) {
					++totalTrials;
					weight += trialWeight;
					if (matchesReference(retryRng)) {
						matched = true;
						break;
					}
				}
				if (matched)
					break;
				const double ratio = scale / (scale + 1.);
				if (std::generate_canonical<double, 53>(rouletteRng) >= ratio * ratio) {
					++terminated;
					break;
				}
				scale += 1.;
			}
			const double delta = weight - mean;
			mean += delta / group;
			sumSquaredDeltas += delta * (weight - mean);
			maximum = std::max(maximum, weight);
		}
	}
};

} // namespace slg::sms15rm
// 15rm END SMS survival-weighted retry diagnostic
