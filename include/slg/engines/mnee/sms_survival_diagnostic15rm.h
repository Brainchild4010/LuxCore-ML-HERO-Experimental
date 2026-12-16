#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

// 15rm BEGIN SMS survival-weighted retry diagnostic
namespace slg::sms15rm {

inline constexpr unsigned batchSize = 16u;

struct RetryWeight {
	double weight = 0.;
	std::uint64_t trials = 0u;
	bool terminated = false;
};

template <typename Repeat>
RetryWeight SampleRetryWeight(Repeat &&matchesReference, std::mt19937 &rouletteRng,
		const double initialScale = 4., const unsigned survivalMultiplier = 1u) {
	RetryWeight result;
	// Block j is reached with roulette probability S_j = (initialScale / (initialScale + j))^2.
	// Each trial contributes 1 / S_j, recovering E[T] = sum_k P(T > k).
	const double inverseInitialSquared = 1. / (initialScale * initialScale);
	for (double scale = initialScale;; scale += 1.) {
		// Boost late survival, with probability 1 while the boosted survival would exceed 1.
		const double invSurvival = std::max(1., scale * scale * inverseInitialSquared / survivalMultiplier);
		for (unsigned trial = 0u; trial < batchSize; ++trial) {
			++result.trials;
			result.weight += invSurvival;
			if (matchesReference())
				return result;
		}
		const double ratio = scale / (scale + 1.);
		const double nextScale = scale + 1.;
		const double invNext = std::max(1., nextScale * nextScale * inverseInitialSquared / survivalMultiplier);
		const double continuation = survivalMultiplier == 1u ? ratio * ratio : invSurvival / invNext;
		if (std::generate_canonical<double, 53>(rouletteRng) >= continuation) {
			result.terminated = true;
			return result;
		}
	}
}

struct Estimate {
	static constexpr unsigned batchSize = sms15rm::batchSize;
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
			const auto result = SampleRetryWeight([&]() { return matchesReference(retryRng); }, rouletteRng);
			totalTrials += result.trials;
			terminated += result.terminated ? 1u : 0u;
			const double weight = result.weight;
			const double delta = weight - mean;
			mean += delta / group;
			sumSquaredDeltas += delta * (weight - mean);
			maximum = std::max(maximum, weight);
		}
	}
};

} // namespace slg::sms15rm
// 15rm END SMS survival-weighted retry diagnostic
