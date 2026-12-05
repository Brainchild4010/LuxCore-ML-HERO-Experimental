#pragma once

#include <mutex>

#include "slg/engines/mnee/sms_replay_diagnostic15rk.h"

// 15rl BEGIN four-slab spatial replay comparison
namespace slg::sms15rl {

enum Region : unsigned { CENTER, EDGE, REGION_COUNT };

struct Placement {
	Region region = REGION_COUNT;
	float relativeClearance = 0.f;
	float separation = 0.f;
};

inline Placement Classify(SceneConstRef scene, const std::vector<mnee15rb::Vertex> &vertices,
		const float time) {
	using namespace luxrays;
	float clearance = 1.f;
	float radius = std::numeric_limits<float>::infinity();
	for (unsigned i = 0; i < vertices.size(); i += 2u) {
		const auto &entry = vertices[i];
		const auto &exit = vertices[i + 1u];
		const auto &mesh = scene.GetObjects().GetSceneObject(entry.meshIndex).GetExtMesh();
		const auto vertexCount = mesh.GetTotalVertexCount();
		const auto triangleCount = mesh.GetTotalTriangleCount();
		if (!vertexCount || vertexCount > 64u || triangleCount > 64u)
			return {};

		Transform transform;
		mesh.GetLocal2World(time, transform);
		Vector centerOffset(0.f);
		for (unsigned vertex = 0; vertex < vertexCount; ++vertex)
			centerOffset += mesh.GetVertex(transform, vertex) - entry.p;
		const Point center = entry.p + centerOffset / static_cast<float>(vertexCount);

		unsigned sideTriangles = 0u;
		for (unsigned triangle = 0; triangle < triangleCount; ++triangle) {
			const auto normal = mesh.GetGeometryNormal(transform, triangle);
			const float alignment = std::abs(Dot(normal, entry.ng));
			if (alignment > 1.f - 1e-5f)
				continue;
			if (alignment > 1e-5f)
				return {};

			const auto plane = mesh.GetVertex(transform, mesh.GetTriangles()[triangle].v[0]);
			const float centerDistance = Dot(plane - center, normal);
			if (!(centerDistance > 0.f))
				return {};
			const float distance = std::min(Dot(plane - entry.p, normal), Dot(plane - exit.p, normal));
			clearance = std::min(clearance, distance / centerDistance);
			radius = std::min(radius, centerDistance);
			++sideTriangles;
		}
		if (sideTriangles < 4u)
			return {};
	}
	const Region region = clearance >= .55f ? CENTER : (clearance <= .18f ? EDGE : REGION_COUNT);
	return {region, clearance, .15f * radius};
}

struct Comparison {
	static constexpr unsigned pathsPerRegion = 4u;
	static constexpr unsigned solverBudget = 256u;

	struct Sample {
		luxrays::Point receiver;
		float clearance = 0.f, wavelength = 0.f;
		sms15rk::Replay replay;
		// 15rm BEGIN survival-weighted result
		sms15rm::Estimate survival;
		// 15rm END survival-weighted result
	};

	struct Pool {
		std::mutex mutex;
		std::atomic<unsigned> picked{0u}, attempted{0u};
		std::array<Sample, pathsPerRegion> samples{};

		bool Available() const {
			return picked.load(std::memory_order_relaxed) < pathsPerRegion &&
				attempted.load(std::memory_order_relaxed) < solverBudget;
		}

		bool HasRoom(const luxrays::Point &receiver, const float separation) const {
			const unsigned count = picked.load(std::memory_order_relaxed);
			if (count >= pathsPerRegion)
				return false;
			for (unsigned i = 0; i < count; ++i) {
				if (luxrays::Distance(samples[i].receiver, receiver) < separation)
					return false;
			}
			return true;
		}
	};

	std::array<Pool, REGION_COUNT> pools;

	void Reset() {
		for (auto &pool : pools) {
			pool.attempted.store(0u, std::memory_order_relaxed);
			pool.picked.store(0u, std::memory_order_relaxed);
			pool.samples = {};
		}
	}

	bool Available() const { return pools[CENTER].Available() || pools[EDGE].Available(); }

	bool ReserveSolve(const Placement &placement, const luxrays::Point &receiver) {
		if (placement.region == REGION_COUNT)
			return false;
		auto &pool = pools[placement.region];
		if (!pool.Available())
			return false;
		const std::lock_guard lock(pool.mutex);
		if (!pool.Available() || !pool.HasRoom(receiver, placement.separation))
			return false;
		pool.attempted.fetch_add(1u, std::memory_order_relaxed);
		return true;
	}

	void Run(const Placement &placement, luxrays::IntersectionDevice *device, SceneConstRef scene,
			const PathVolumeInfo &volume, const BSDF &receiver, const luxrays::Point &endpoint,
			const unsigned emitterMesh, const luxrays::Ray &seed, const float wavelength,
			const std::vector<mnee15rb::Vertex> &solution) {
		if (placement.region == REGION_COUNT)
			return;
		auto &pool = pools[placement.region];
		unsigned slot;
		{
			const std::lock_guard lock(pool.mutex);
			if (!pool.HasRoom(receiver.hitPoint.p, placement.separation))
				return;
			slot = pool.picked.load(std::memory_order_relaxed);
			pool.samples[slot].receiver = receiver.hitPoint.p;
			pool.picked.store(slot + 1u, std::memory_order_relaxed);
		}
		auto &sample = pool.samples[slot];
		sample.clearance = placement.relativeClearance;
		sample.wavelength = wavelength;
		const unsigned randomSeed = 15800u + 2u * (placement.region * pathsPerRegion + slot);
		sample.replay.Run(device, scene, volume, receiver, endpoint, emitterMesh, seed, wavelength,
			solution, randomSeed, &sample.survival);
	}

	void Log(FILE *file) const {
		for (unsigned region = 0; region < pools.size(); ++region) {
			const auto &pool = pools[region];
			const char *name = region == CENTER ? "center" : "edge";
			const unsigned count = pool.picked.load(std::memory_order_relaxed);
			unsigned exhausted = 0u;
			for (unsigned slot = 0; slot < count; ++slot) {
				const auto &sample = pool.samples[slot];
				const auto &replay = sample.replay;
				exhausted += sms15rk::Replay::groups - replay.completed;
				fprintf(file, "phase15rl SMS_REGION_PATH region=%s slot=%u clearance=%.9g "
					"receiver=(%.9g,%.9g,%.9g) wavelengthNm=%.9g trials=%u matches=%u estimatedP=%.9g "
					"groups=%u exhausted=%u meanCappedWeight=%.9g predictedCappedWeight=%.9g "
					"predictedExhaustedGroups=%.9g\n",
					name, slot, sample.clearance, sample.receiver.x, sample.receiver.y, sample.receiver.z,
					sample.wavelength, replay.trials, replay.matches, replay.Probability(),
					sms15rk::Replay::groups, sms15rk::Replay::groups - replay.completed,
					static_cast<double>(replay.retryWeightSum) / sms15rk::Replay::groups,
					replay.PredictedCappedWeight(), sms15rk::Replay::groups *
						std::pow(1. - replay.Probability(), sms15rk::Replay::retryLimit));
				// 15rm BEGIN survival-weighted result log
				const auto &survival = sample.survival;
				fprintf(file, "phase15rm SMS_SURVIVAL_WEIGHT region=%s slot=%u groups=%u "
					"batchSize=%u rouletteTerminated=%u meanTrials=%.9g meanWeight=%.9g "
					"standardError=%.9g maxWeight=%.9g probabilityTrials=%u matches=%u estimatedP=%.9g "
					"pTimesMeanWeight=%.9g pTimesCappedMean=%.9g filmChanged=0\n",
					name, slot, sms15rm::Estimate::groupCount, sms15rm::Estimate::batchSize,
					survival.terminated, static_cast<double>(survival.totalTrials) / sms15rm::Estimate::groupCount,
					survival.mean, survival.StandardError(), survival.maximum, sms15rm::Estimate::probabilityTrials,
					survival.matches, survival.Probability(), survival.Probability() * survival.mean,
					survival.Probability() * replay.retryWeightSum / sms15rk::Replay::groups);
				// 15rm END survival-weighted result log
			}
			fprintf(file, "phase15rl SMS_REGION_SUMMARY region=%s paths=%u targetPaths=%u "
				"solverAttempts=%u retryLimit=%u groups=%u exhausted=%u filmChanged=0\n",
				name, count, pathsPerRegion, pool.attempted.load(std::memory_order_relaxed),
				sms15rk::Replay::retryLimit, count * sms15rk::Replay::groups, exhausted);
		}
	}
};

} // namespace slg::sms15rl
// 15rl END four-slab spatial replay comparison
