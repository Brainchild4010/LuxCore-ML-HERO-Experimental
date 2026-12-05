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
RetryWeight SampleRetryWeight(Repeat &&matchesReference, std::mt19937 &rouletteRng) {
	RetryWeight result;
	// Block j is reached with roulette probability S_j = (4 / (4 + j))^2.
	// Each trial contributes 1 / S_j, recovering E[T] = sum_k P(T > k).
	for (double scale = 4.;; scale += 1.) {
		for (unsigned trial = 0u; trial < batchSize; ++trial) {
			++result.trials;
			result.weight += scale * scale / 16.;
			if (matchesReference())
				return result;
		}
		const double ratio = scale / (scale + 1.);
		if (std::generate_canonical<double, 53>(rouletteRng) >= ratio * ratio) {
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
