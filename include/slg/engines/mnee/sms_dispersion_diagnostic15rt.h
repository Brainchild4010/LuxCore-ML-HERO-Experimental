#pragma once

#include <array>

#include "slg/engines/mnee/mnee_diagnostic15rb.h"

// 15rt BEGIN fixed-endpoint spectral comparison
namespace slg::sms15rt {

struct DispersionAudit {
	static constexpr unsigned interfaces = 8u;
	static constexpr std::array<float, 3> wavelengths{450.f, 550.f, 650.f};

	struct Measurement {
		const char *status = "seed";
		float residual = 0.f, geometry = 0.f, transmission = 0.f;
		std::array<float, interfaces> eta{};
		std::array<luxrays::Point, interfaces> points;
	};

	bool ran = false;
	luxrays::Point receiverPoint, lightPoint;
	std::array<Measurement, wavelengths.size()> samples;

	void Run(luxrays::IntersectionDevice *device, SceneConstRef scene, const PathVolumeInfo &volume,
			const BSDF &receiver, const luxrays::Point &endpoint, const luxrays::Normal &lightNormal,
			const luxrays::Ray &seed, const std::vector<mnee15rb::Vertex> &reference) {
		using namespace luxrays;
		if (reference.size() != interfaces ||
				std::none_of(reference.begin(), reference.end(), [](const auto &vertex) {
					return vertex.glassMaterial->HasMLHeroDispersion(vertex.materialHitPoint);
				}))
			return;
		ran = true;
		receiverPoint = receiver.hitPoint.p;
		lightPoint = endpoint;
		for (unsigned i = 0u; i < wavelengths.size(); ++i) {
			auto &sample = samples[i];
			const float wavelength = wavelengths[i];
			std::array<mnee15rb::Vertex, interfaces> vertices;
			mnee15rb::Result result;
			if (!mnee15rb::BuildSeed(device, scene, volume, seed, wavelength, vertices.data(),
					&result, interfaces) || result.vertexCount != interfaces)
				continue;
			sample.status = "solve";
			if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time,
					vertices.data(), &result, wavelength, nullptr, 1e-5f, false, nullptr, true))
				continue;
			sample.residual = result.finalResidual;
			sample.status = "path";
			Spectrum transmission;
			if (!mnee15rb::AuditSolutionPath(device, interfaces, vertices.data(), receiverPoint,
					endpoint, wavelength, seed.time, &transmission, nullptr, false))
				continue;
			sample.status = "jacobian";
			float dx1DxLight, dhDx;
			if (mnee15rb::ComputeTransferDiagnostics(interfaces, vertices.data(), receiverPoint,
					endpoint, Vector(lightNormal), true, &dx1DxLight, &dhDx, &sample.geometry) !=
					mnee15rb::TRANSFER_OK || !(sample.geometry > 0.f))
				continue;
			for (unsigned j = 0u; j < interfaces; ++j) {
				sample.eta[j] = vertices[j].eta;
				sample.points[j] = vertices[j].p;
			}
			sample.transmission = transmission.Y();
			sample.status = "valid";
		}
	}

	void Log(FILE *file) const {
		if (!ran)
			return;
		fprintf(file, "phase15rt SMS_DISPERSION_ENDPOINTS receiver=(%.9g,%.9g,%.9g) light=(%.9g,%.9g,%.9g) "
			"interfaces=%u filmChanged=0\n", receiverPoint.x, receiverPoint.y, receiverPoint.z,
			lightPoint.x, lightPoint.y, lightPoint.z, interfaces);
		for (unsigned i = 0u; i < samples.size(); ++i) {
			const auto &s = samples[i];
			fprintf(file, "phase15rt SMS_DISPERSION_WAVELENGTH nm=%.9g status=%s residual=%.9g "
				"geometry=%.9g transmissionY=%.9g\n", wavelengths[i], s.status, s.residual,
				s.geometry, s.transmission);
			if (!(s.transmission > 0.f))
				continue;
			for (unsigned j = 0u; j < interfaces; ++j) {
				const auto &p = s.points[j];
				fprintf(file, "phase15rt SMS_DISPERSION_VERTEX nm=%.9g index=%u eta=%.9g p=(%.9g,%.9g,%.9g)\n",
					wavelengths[i], j, s.eta[j], p.x, p.y, p.z);
			}
		}
	}
};

} // namespace slg::sms15rt
// 15rt END fixed-endpoint spectral comparison
