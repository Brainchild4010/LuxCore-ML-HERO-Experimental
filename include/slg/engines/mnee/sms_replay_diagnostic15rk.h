#pragma once

#include <random>

#include "luxrays/utils/mc.h"
#include "slg/engines/mnee/mnee_diagnostic15rb.h"

// 15rm BEGIN survival-weighted replay include
#include "slg/engines/mnee/sms_survival_diagnostic15rm.h"
// 15rm END survival-weighted replay include

// 15rk BEGIN fixed-endpoint SMS replay
namespace slg::sms15rk {

inline constexpr float slopeRadius = .08f;

inline luxrays::Ray DrawSeed(std::mt19937 &rng, const luxrays::Frame &frame,
		const luxrays::Point &origin, const float mint, const float distance, const float time) {
	using namespace luxrays;
	float x, y;
	const float u0 = std::generate_canonical<float, 24>(rng);
	const float u1 = std::generate_canonical<float, 24>(rng);
	ConcentricSampleDisk(u0, u1, &x, &y);
	const Vector direction = Normalize(frame.ToWorld(Vector(slopeRadius * x, slopeRadius * y, 1.f)));
	return Ray(origin, direction, mint, distance / Dot(direction, frame.Z), time);
}

struct Replay {
	static constexpr unsigned probabilityTrials = 512u;
	static constexpr unsigned groups = 128u, retryLimit = 16u;

	unsigned trials = 0u, matches = 0u, seedRejected = 0u, topologyRejected = 0u,
		solverRejected = 0u, invalid = 0u, different = 0u, completed = 0u, retryWeightSum = 0u;
	float positionTolerance = 0.f, maxMatchedDelta = 0.f;
	luxrays::Point receiverPoint, lightPoint;

	void Run(luxrays::IntersectionDevice *device, SceneConstRef scene, const PathVolumeInfo &volume,
			const BSDF &receiver, const luxrays::Point &endpoint, const unsigned emitterMesh,
			const luxrays::Ray &nominal, const float wavelength,
			const std::vector<mnee15rb::Vertex> &reference, const unsigned randomSeed = 1512u,
			sms15rm::Estimate *survival = nullptr) {
		using namespace luxrays;
		receiverPoint = receiver.hitPoint.p;
		lightPoint = endpoint;
		positionTolerance = 1e-4f * Distance(receiverPoint, endpoint);
		const Frame frame(nominal.d);
		const auto length = static_cast<unsigned>(reference.size());
		std::vector<mnee15rb::Vertex> vertices(length);

		const auto matchesReference = [&](std::mt19937 &rng, Replay &counters) {
			const Ray seed = DrawSeed(rng, frame, nominal.o, nominal.mint, nominal.maxt, nominal.time);
			mnee15rb::Result result;
			if (!mnee15rb::BuildSeed(device, scene, volume, seed, wavelength, vertices.data(),
					&result, length, emitterMesh) || result.vertexCount != length) {
				++counters.seedRejected;
				return false;
			}
			for (unsigned i = 0; i < length; ++i) {
				if (vertices[i].meshIndex != reference[i].meshIndex ||
						vertices[i].materialHitPoint.intoObject != reference[i].materialHitPoint.intoObject ||
						Dot(vertices[i].ng, reference[i].ng) < 1.f - 1e-5f) {
					++counters.topologyRejected;
					return false;
				}
			}
			if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, nominal.time,
					vertices.data(), &result, wavelength, nullptr, 1e-5f, false, nullptr, true)) {
				++counters.solverRejected;
				return false;
			}
			Spectrum transmission;
			if (!mnee15rb::AuditSolutionPath(device, length, vertices.data(), receiverPoint,
					endpoint, wavelength, nominal.time, &transmission, nullptr, false)) {
				++counters.invalid;
				return false;
			}
			float delta = 0.f;
			for (unsigned i = 0; i < length; ++i)
				delta = std::max(delta, Distance(vertices[i].p, reference[i].p));
			if (delta > positionTolerance) {
				++counters.different;
				return false;
			}
			counters.maxMatchedDelta = std::max(counters.maxMatchedDelta, delta);
			return true;
		};

		std::mt19937 probabilityRng(randomSeed), retryRng(randomSeed + 1u);
		for (; trials < probabilityTrials; ++trials)
			matches += matchesReference(probabilityRng, *this) ? 1u : 0u;
		for (unsigned group = 0; group < groups; ++group) {
			for (unsigned attempt = 1; attempt <= retryLimit; ++attempt) {
				if (matchesReference(retryRng, *this)) {
					++completed;
					retryWeightSum += attempt;
					break;
				}
			}
		}
		// 15rm BEGIN independent survival-weighted trials
		if (survival) {
			Replay survivalCounters;
			survival->Run([&](std::mt19937 &rng) { return matchesReference(rng, survivalCounters); },
				randomSeed + 4096u);
		}
		// 15rm END independent survival-weighted trials
	}

	double Probability() const { return trials ? static_cast<double>(matches) / trials : 0.; }

	double PredictedCappedWeight() const {
		const double p = Probability();
		// With a finite retry budget, a failed group contributes zero.
		double predictedCappedWeight = 0.;
		double missPrefix = 1.;
		for (unsigned attempt = 1; attempt <= retryLimit; ++attempt) {
			predictedCappedWeight += attempt * missPrefix * p;
			missPrefix *= 1. - p;
		}
		return predictedCappedWeight;
	}

	void Log(FILE *file) const {
		if (!trials)
			return;
		fprintf(file, "phase15rk SMS_REPLAY_PROBABILITY trials=%u matches=%u estimatedP=%.9g "
			"slopeRadius=%.9g receiver=(%.9g,%.9g,%.9g) light=(%.9g,%.9g,%.9g) "
			"positionTolerance=%.9g maxMatchedDelta=%.9g filmChanged=0\n",
			trials, matches, Probability(), slopeRadius, receiverPoint.x, receiverPoint.y, receiverPoint.z,
			lightPoint.x, lightPoint.y, lightPoint.z, positionTolerance, maxMatchedDelta);
		fprintf(file, "phase15rk SMS_REPLAY_WEIGHT groups=%u retryLimit=%u completed=%u exhausted=%u "
			"meanCappedWeight=%.9g predictedCappedWeight=%.9g "
			"seedRejected=%u topologyRejected=%u solverRejected=%u invalid=%u different=%u\n",
			groups, retryLimit, completed, groups - completed, static_cast<double>(retryWeightSum) / groups,
			PredictedCappedWeight(), seedRejected, topologyRejected, solverRejected, invalid, different);
	}
};

} // namespace slg::sms15rk
// 15rk END fixed-endpoint SMS replay
