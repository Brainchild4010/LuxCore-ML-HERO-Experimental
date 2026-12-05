#pragma once

#include <charconv>
#include <cstdlib>
#include <string_view>

#include "slg/engines/mnee/mnee_diagnostic15rb.h"
#include "slg/lights/trianglelight.h"

// 15rk BEGIN replay include
#include "slg/engines/mnee/sms_replay_diagnostic15rk.h"
// 15rk END replay include
// 15rl BEGIN regional replay include
#include "slg/engines/mnee/sms_region_diagnostic15rl.h"
// 15rl END regional replay include
// 15rt BEGIN fixed-endpoint spectral comparison include
#include "slg/engines/mnee/sms_dispersion_diagnostic15rt.h"
// 15rt END fixed-endpoint spectral comparison include

// 15ri BEGIN exact-length SMS transmission probe
namespace slg::sms15ri {

inline unsigned ReadChainLength() {
	const char *value = std::getenv("MLHERO_SMS_CHAIN_LENGTH");
	if (!value)
		return 0u;
	const std::string_view text(value);
	unsigned length = 0u;
	const auto parsed = std::from_chars(text.data(), text.data() + text.size(), length);
	return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() ? length : 0u;
}

inline bool InDepthBudget(const unsigned length, const unsigned total, const unsigned specular) {
	return length >= 2u && length % 2u == 0u && total > 1u &&
		length < total - 1u && length < specular;
}

struct Probe {
	static constexpr unsigned tiles = 8u, seedBudget = 128u, solverBudget = 128u;
	static constexpr unsigned lastShortBin = 16u;
	unsigned width = 1u, height = 1u;
	std::array<std::atomic<unsigned>, tiles * tiles> tileSeeds{};
	std::array<std::atomic<unsigned>, lastShortBin + 1u> shortLengths{};
	std::atomic<unsigned> solverAttempts{0};

	std::atomic<unsigned> inspected{0}, overflow{0}, seedFailed{0}, wrongLength{0},
		wrongInterfaces{0}, solverFailed{0}, solved{0}, invalidPath{0}, transferFailed{0}, valid{0};

	struct Interface {
		unsigned mesh, triangle;
		bool entering;
	};

	// 15rk BEGIN replay state
	sms15rk::Replay replay;
	// 15rk END replay state
	// 15rl BEGIN regional replay state
	sms15rl::Comparison regionReplay;
	// 15rl END regional replay state
	sms15rt::DispersionAudit dispersion;
	std::vector<Interface> exampleInterfaces;
	float exampleWavelength = 0.f, exampleResidual = 0.f, exampleGeometry = 0.f, exampleTransmission = 0.f;

	void Reset(const unsigned filmWidth, const unsigned filmHeight) {
		width = std::max(filmWidth, 1u);
		height = std::max(filmHeight, 1u);
		for (auto &counter : tileSeeds)
			counter.store(0u, std::memory_order_relaxed);
		for (auto &counter : shortLengths)
			counter.store(0u, std::memory_order_relaxed);
		solverAttempts.store(0u, std::memory_order_relaxed);
		for (auto *counter : {&inspected, &overflow, &seedFailed, &wrongLength, &wrongInterfaces,
				&solverFailed, &solved, &invalidPath, &transferFailed, &valid})
			counter->store(0u, std::memory_order_relaxed);
		exampleInterfaces.clear();
		dispersion = {};
		// 15rk BEGIN replay reset
		replay = {};
		// 15rk END replay reset
		// 15rl BEGIN regional replay reset
		regionReplay.Reset();
		// 15rl END regional replay reset
	}

	static bool Reserve(std::atomic<unsigned> &counter, const unsigned limit) {
		unsigned count = counter.load(std::memory_order_relaxed);
		while (count < limit) {
			if (counter.compare_exchange_weak(count, count + 1u,
					std::memory_order_relaxed, std::memory_order_relaxed))
				return true;
		}
		return false;
	}

	void Run(luxrays::IntersectionDevice *device, SceneConstRef scene, const PathVolumeInfo &volume,
			const BSDF &receiver, const TriangleLight &light, const float u0, const float u1,
			const luxrays::Ray &seed, const unsigned length, const float wavelength,
			const unsigned pixelX, const unsigned pixelY) {
		// 15rl BEGIN continue sampling when a region still needs paths
		const bool compareRegions = length == 8u && regionReplay.Available();
		// 15rl END continue sampling when a region still needs paths
		if (solverAttempts.load(std::memory_order_relaxed) >= solverBudget && !compareRegions)
			return;
		const unsigned tileX = std::min(pixelX * tiles / width, tiles - 1u);
		const unsigned tileY = std::min(pixelY * tiles / height, tiles - 1u);
		if (!Reserve(tileSeeds[tileY * tiles + tileX], seedBudget))
			return;
		inspected.fetch_add(1u, std::memory_order_relaxed);

		struct SpectralScope {
			SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
			~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
		} spectralScope;
		using namespace luxrays;
		const auto &mesh = light.sceneObject->GetExtMesh();
		Transform localToWorld;
		mesh.GetLocal2World(seed.time, localToWorld);
		Point endpoint;
		float b0, b1, b2;
		mesh.Sample(localToWorld, light.triangleIndex, u0, u1, &endpoint, &b0, &b1, &b2);
		const auto lightNormal = mesh.GetGeometryNormal(localToWorld, light.triangleIndex);

		std::vector<mnee15rb::Vertex> vertices(length);
		mnee15rb::Result result;
		if (!mnee15rb::BuildSeed(device, scene, volume, seed, wavelength, vertices.data(), &result, length)) {
			auto &counter = result.failure == mnee15rb::FAIL_VERTEX_OVERFLOW ? overflow : seedFailed;
			counter.fetch_add(1u, std::memory_order_relaxed);
			return;
		}
		if (result.vertexCount != length) {
			wrongLength.fetch_add(1u, std::memory_order_relaxed);
			shortLengths[std::min(result.vertexCount, lastShortBin)].fetch_add(
				1u, std::memory_order_relaxed);
			return;
		}
		for (unsigned i = 0; i < length; i += 2u) {
			const auto &enter = vertices[i];
			const auto &exit = vertices[i + 1u];
			if (enter.meshIndex != exit.meshIndex || enter.glassMaterial != exit.glassMaterial ||
					!enter.materialHitPoint.intoObject || exit.materialHitPoint.intoObject ||
					enter.materialHitPoint.interiorVolume || enter.materialHitPoint.exteriorVolume ||
					exit.materialHitPoint.interiorVolume || exit.materialHitPoint.exteriorVolume ||
					Dot(enter.ng, exit.ng) > -1.f + 1e-5f) {
				wrongInterfaces.fetch_add(1u, std::memory_order_relaxed);
				return;
			}
		}

		const bool recordChain = Reserve(solverAttempts, solverBudget);
		// 15rl BEGIN reserve regional solver budget
		const auto seedPlacement = compareRegions ? sms15rl::Classify(scene, vertices, seed.time) :
			sms15rl::Placement{};
		const bool recordRegion = regionReplay.ReserveSolve(seedPlacement, receiver.hitPoint.p);
		// 15rl END reserve regional solver budget
		if (!recordChain && !recordRegion)
			return;

		// Newton projection preserves the mesh, side and normal of every
		// interface. The solution audit then retraces the complete path.
		if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time,
				vertices.data(), &result, wavelength, nullptr, 1e-5f, false, nullptr, true)) {
			if (recordChain)
				solverFailed.fetch_add(1u, std::memory_order_relaxed);
			return;
		}
		if (recordChain)
			solved.fetch_add(1u, std::memory_order_relaxed);

		Spectrum transmission;
		if (!mnee15rb::AuditSolutionPath(device, length, vertices.data(), receiver.hitPoint.p,
				endpoint, wavelength, seed.time, &transmission, nullptr, false)) {
			if (recordChain)
				invalidPath.fetch_add(1u, std::memory_order_relaxed);
			return;
		}
		float dx1DxLight, dhDx, geometry;
		if (mnee15rb::ComputeTransferDiagnostics(length, vertices.data(), receiver.hitPoint.p,
				endpoint, Vector(lightNormal), true, &dx1DxLight, &dhDx, &geometry) !=
				mnee15rb::TRANSFER_OK || !(geometry > 0.f)) {
			if (recordChain)
				transferFailed.fetch_add(1u, std::memory_order_relaxed);
			return;
		}
		if (recordChain && valid.fetch_add(1u, std::memory_order_relaxed) == 0u) {
			exampleWavelength = wavelength;
			exampleResidual = result.finalResidual;
			exampleGeometry = geometry;
			exampleTransmission = transmission.Y();
			for (const auto &vertex : vertices)
				exampleInterfaces.push_back({vertex.meshIndex, vertex.triangleIndex,
					vertex.materialHitPoint.intoObject});
			// 15rt BEGIN compare alternate wavelengths at the same endpoints
			dispersion.Run(device, scene, volume, receiver, endpoint, lightNormal, seed, vertices);
			// 15rt END compare alternate wavelengths at the same endpoints
			// 15rk BEGIN run replay for the first validated four-slab path
			if (length == 8u)
				replay.Run(device, scene, volume, receiver, endpoint, light.meshIndex,
					seed, wavelength, vertices);
			// 15rk END run replay for the first validated four-slab path
		}
		// 15rl BEGIN replay a validated path in its solved region
		if (recordRegion) {
			const auto placement = sms15rl::Classify(scene, vertices, seed.time);
			if (placement.region == seedPlacement.region)
				regionReplay.Run(placement, device, scene, volume, receiver, endpoint, light.meshIndex,
					seed, wavelength, vertices);
		}
		// 15rl END replay a validated path in its solved region
	}

	void Log(FILE *file, const unsigned length, const unsigned totalDepth, const unsigned specularDepth) const {
		if (!length)
			return;
		fprintf(file, "phase15ri SMS_CHAIN_SUMMARY length=%u withinDepthBudget=%u inspected=%u tilesPerAxis=%u seedBudgetPerTile=%u "
			"overflow=%u seedFailed=%u wrongLength=%u wrongInterfaces=%u solverAttempts=%u solverBudget=%u solverFailed=%u solved=%u "
			"invalidPath=%u transferFailed=%u valid=%u filmChanged=0\n",
			length, InDepthBudget(length, totalDepth, specularDepth) ? 1u : 0u,
			inspected.load(std::memory_order_relaxed), tiles, seedBudget, overflow.load(std::memory_order_relaxed),
			seedFailed.load(std::memory_order_relaxed), wrongLength.load(std::memory_order_relaxed),
			wrongInterfaces.load(std::memory_order_relaxed), solverAttempts.load(std::memory_order_relaxed),
			solverBudget, solverFailed.load(std::memory_order_relaxed),
			solved.load(std::memory_order_relaxed), invalidPath.load(std::memory_order_relaxed),
			transferFailed.load(std::memory_order_relaxed), valid.load(std::memory_order_relaxed));
		for (unsigned i = 0; i < shortLengths.size(); ++i) {
			const auto count = shortLengths[i].load(std::memory_order_relaxed);
			if (count)
				fprintf(file, "phase15ri SMS_CHAIN_SHORT_SEED %s=%u count=%u\n",
					i == lastShortBin ? "atLeast" : "length", i, count);
		}
		// 15rk BEGIN replay log
		replay.Log(file);
		// 15rk END replay log
		// 15rl BEGIN regional replay log
		if (length == 8u)
			regionReplay.Log(file);
		// 15rl END regional replay log
		dispersion.Log(file);
		if (exampleInterfaces.empty())
			return;
		fprintf(file, "phase15ri SMS_CHAIN_SAMPLE wavelengthNm=%.9g residual=%.9g geometry=%.9g transmissionY=%.9g\n",
			exampleWavelength, exampleResidual, exampleGeometry, exampleTransmission);
		for (unsigned i = 0; i < exampleInterfaces.size(); ++i) {
			const auto &hit = exampleInterfaces[i];
			fprintf(file, "phase15ri SMS_CHAIN_INTERFACE index=%u mesh=%u triangle=%u entering=%u\n",
				i, hit.mesh, hit.triangle, hit.entering ? 1u : 0u);
		}
	}
};

inline Probe probe;

} // namespace slg::sms15ri
// 15ri END exact-length SMS transmission probe
