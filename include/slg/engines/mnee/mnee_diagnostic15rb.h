/***************************************************************************
 * Copyright 1998-2020 by authors (see AUTHORS.txt)                        *
 *                                                                         *
 *   This file is part of LuxCoreRender.                                   *
 *                                                                         *
 * Licensed under the Apache License, Version 2.0 (the "License");         *
 * you may not use this file except in compliance with the License.        *
 * You may obtain a copy of the License at                                 *
 *                                                                         *
 *     http://www.apache.org/licenses/LICENSE-2.0                          *
 *                                                                         *
 * Unless required by applicable law or agreed to in writing, software     *
 * distributed under the License is distributed on an "AS IS" BASIS,       *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.*
 * See the License for the specific language governing permissions and     *
 * limitations under the License.                                          *
 ***************************************************************************/

// ML-HERO phase 15rb r8: first active MNEE prototype.
//
// The manifold constraint, block-tridiagonal Newton solve and conservative
// projection walk are adapted from the Apache-2.0 Cycles MNEE implementation
// (Blender Foundation, intern/cycles/kernel/integrator/mnee.h), which in turn
// implements Hanika, Droske and Fascione, "Manifold Next Event Estimation",
// Computer Graphics Forum 34(4), 2015.
//
// The active scope is deliberately narrow: PATHCPU, SphereLight, smooth GLASS,
// no hybrid light tracing and no PhotonGI.  Revision r9 is a deliberately
// expensive full-selection reference: every eligible blocked SphereLight
// sample runs the manifold solver and receives no stochastic compensation.
// Use a small render border.  No new sample dimension is consumed and the
// original production ray and path state remain untouched.

#ifndef _SLG_MNEE_DIAGNOSTIC15RB_H
#define _SLG_MNEE_DIAGNOSTIC15RB_H

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <mutex>
#include <vector>

#include "luxrays/core/intersectiondevice.h"
#include "slg/bsdf/bsdf.h"
#include "slg/cameras/projective.h"
#include "slg/lights/light.h"
#include "slg/lights/spherelight.h"
#include "slg/engines/mnee/sms_glass_surface15tr.h"
#include "slg/materials/glass.h"
#include "slg/scene/scene.h"
#include "slg/utils/pathvolumeinfo.h"

// The CPU HERO spectral cursor functions are defined in the global namespace.
void SetMLHeroActiveLane(const u_int lane);
bool GetMLHeroEnabled();
float GetMLCurrentWaveLength();

namespace slg { namespace mnee15rb {

static constexpr unsigned MAX_VERTICES = 6u;
static constexpr unsigned MAX_ITERATIONS = 64u;
static constexpr unsigned MAX_PROJECTION_INTERSECTIONS = 10u;
static constexpr unsigned CANDIDATE_BUDGET = 1024u;
static constexpr float ACTIVE_SELECTION_PROBABILITY = 1.f;
static constexpr float ACTIVE_SELECTION_COMPENSATION = 1.f;
static constexpr float SOLVER_THRESHOLD = .001f;
static constexpr float MINIMUM_STEP_SIZE = .0001f;
static constexpr float MIN_DISTANCE = .001f;
static constexpr float MIN_PROGRESS_DISTANCE = .0001f;
static constexpr float MIN_DETERMINANT = .0001f;
static constexpr float PROJECTION_DISTANCE_MULTIPLIER = 2.f;

struct Vec2 {
	float x, y;
	Vec2(const float xx = 0.f, const float yy = 0.f) : x(xx), y(yy) { }
};

inline Vec2 operator-(const Vec2 &a, const Vec2 &b) {
	return Vec2(a.x - b.x, a.y - b.y);
}

struct Mat2 {
	float x, y, z, w;
	Mat2(const float xx = 0.f, const float yy = 0.f,
			const float zz = 0.f, const float ww = 0.f) : x(xx), y(yy), z(zz), w(ww) { }
};

inline Mat2 operator-(const Mat2 &a, const Mat2 &b) {
	return Mat2(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

inline Vec2 Mul(const Mat2 &a, const Vec2 &b) {
	return Vec2(a.x * b.x + a.y * b.y, a.z * b.x + a.w * b.y);
}

inline Mat2 Mul(const Mat2 &a, const Mat2 &b) {
	return Mat2(a.x * b.x + a.y * b.z, a.x * b.y + a.y * b.w,
		a.z * b.x + a.w * b.z, a.z * b.y + a.w * b.w);
}

inline Mat2 Scale(const Mat2 &m, const float s) {
	return Mat2(m.x * s, m.y * s, m.z * s, m.w * s);
}

inline float Determinant(const Mat2 &m) {
	return m.x * m.w - m.y * m.z;
}

inline bool Inverse(const Mat2 &m, Mat2 *inverse) {
	const float det = m.x * m.w - m.y * m.z;
	if (!std::isfinite(det) || fabsf(det) < MIN_DETERMINANT)
		return false;
	const float invDet = 1.f / det;
	*inverse = Mat2(m.w * invDet, -m.y * invDet,
		-m.z * invDet, m.x * invDet);
	return true;
}

inline bool Finite(const luxrays::Vector &v) {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool Finite(const luxrays::Point &p) {
	return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

struct Vertex {
	luxrays::Point p;
	luxrays::Vector dpdu, dpdv;
	luxrays::Vector n, ng;
	luxrays::Vector dndu, dndv;
	luxrays::Frame materialFrame;
	HitPoint materialHitPoint;
	const GlassMaterial *glassMaterial;
	float eta;
	unsigned meshIndex, triangleIndex;
	Vec2 constraint;
	Mat2 a, b, c;
};

enum Failure : unsigned {
	FAIL_NONE = 0,
	FAIL_NO_GLASS,
	FAIL_NON_GLASS_BLOCKER,
	FAIL_VERTEX_OVERFLOW,
	FAIL_VERTEX_SETUP,
	FAIL_CONSTRAINT,
	FAIL_MATRIX,
	FAIL_PROJECTION,
	FAIL_PROGRESS,
	FAIL_TRANSMISSION,
	FAIL_STEP_SIZE,
	FAIL_ITERATIONS,
	FAIL_COUNT
};

enum ProjectionOutcome : unsigned {
	PROJECTION_OK,
	PROJECTION_INVALID_DISTANCE,
	PROJECTION_RAY_MISS,
	PROJECTION_MISS_AFTER_OTHER_MESH,
	PROJECTION_VERTEX_SETUP,
	PROJECTION_SEGMENT_EXHAUSTED,
	PROJECTION_HIT_LIMIT,
	PROJECTION_OUTCOME_COUNT
};

enum ProjectionPlanePosition : unsigned {
	PROJECTION_PLANE_NOT_EVALUATED,
	PROJECTION_PLANE_NON_FINITE,
	PROJECTION_PLANE_PARALLEL,
	PROJECTION_PLANE_BEFORE_MINT,
	PROJECTION_PLANE_WITHIN_SEGMENT,
	PROJECTION_PLANE_BEYOND_MAXT,
	PROJECTION_PLANE_POSITION_COUNT
};

struct ProjectionDiagnostic {
	ProjectionPlanePosition planePosition = PROJECTION_PLANE_NOT_EVALUATED;
};

struct NewtonTerminalProjection {
	ProjectionOutcome outcome = PROJECTION_OK;
	ProjectionPlanePosition planePosition = PROJECTION_PLANE_NOT_EVALUATED;
	unsigned interfaceIndex = 0u, meshIndex = 0u, triangleIndex = 0u;
	float beta = 0.f;
	luxrays::Point origin, tentative, source;
	luxrays::Vector sourceNormal;
};

// 15sq BEGIN classify the terminal Newton transmission rejection
enum NewtonTransmissionOutcome : unsigned {
	NEWTON_TRANS_UNKNOWN,
	NEWTON_TRANS_SIDE,
	NEWTON_TRANS_PLANE,
	NEWTON_TRANS_SIDE_AND_PLANE,
	NEWTON_TRANS_GEOMETRIC_HEMISPHERE,
	NEWTON_TRANS_SHADING_HEMISPHERE,
	NEWTON_TRANS_COUNT
};

struct NewtonTerminalTransmission {
	NewtonTransmissionOutcome outcome = NEWTON_TRANS_UNKNOWN;
	unsigned interfaceIndex = 0u;
	// 15sr BEGIN status of the diagnostic search past the rejected face
	ProjectionOutcome laterProjection = PROJECTION_OUTCOME_COUNT;
	unsigned expectedMesh = ~0u, hitMesh = ~0u;
	unsigned expectedTriangle = ~0u, hitTriangle = ~0u;
	luxrays::Vector expectedNormal, hitNormal;
	// 15sr END status of the diagnostic search past the rejected face
};
// 15sq END classify the terminal Newton transmission rejection

enum TransferOutcome : unsigned {
	TRANSFER_OK,
	TRANSFER_INVALID_LIGHT_SURFACE,
	TRANSFER_INVALID_GEOMETRY,
	TRANSFER_SINGULAR_MATRIX,
	TRANSFER_NON_FINITE,
	TRANSFER_OUTCOME_COUNT
};

enum ValueBin : unsigned {
	VALUE_ZERO,
	VALUE_LT_1E_6,
	VALUE_LT_1E_3,
	VALUE_LT_1,
	VALUE_LT_1E3,
	VALUE_GE_1E3,
	VALUE_BIN_COUNT
};

enum SolutionSegmentOutcome : unsigned {
	SOLUTION_SEGMENT_EXACT_TRIANGLE,
	SOLUTION_SEGMENT_ADJACENT_TRIANGLE,
	SOLUTION_SEGMENT_PREMATURE_TARGET_MESH,
	SOLUTION_SEGMENT_OTHER_BLOCKER,
	SOLUTION_SEGMENT_MISS,
	SOLUTION_SEGMENT_INVALID,
	SOLUTION_SEGMENT_WRONG_INTERFACE,
	SOLUTION_SEGMENT_OUTCOME_COUNT
};

enum LightSegmentOutcome : unsigned {
	LIGHT_SEGMENT_CLEAR,
	LIGHT_SEGMENT_PREMATURE_LAST_MESH,
	LIGHT_SEGMENT_OTHER_BLOCKER,
	LIGHT_SEGMENT_INVALID,
	LIGHT_SEGMENT_OUTCOME_COUNT
};

enum MaterialOutcome : unsigned {
	MATERIAL_OK,
	MATERIAL_INVALID_WAVELENGTH,
	MATERIAL_HELPER_REJECTED,
	MATERIAL_TIR,
	MATERIAL_NON_FINITE,
	MATERIAL_OUT_OF_RANGE,
	MATERIAL_ZERO_TRANSMISSION,
	MATERIAL_OUTCOME_COUNT
};

enum DirectionDeltaBin : unsigned {
	DIRECTION_DELTA_LE_1E_4,
	DIRECTION_DELTA_LE_1E_3,
	DIRECTION_DELTA_LE_1E_2,
	DIRECTION_DELTA_GT_1E_2,
	DIRECTION_DELTA_BIN_COUNT
};

enum ActiveOutcome : unsigned {
	ACTIVE_CONTRIBUTED,
	ACTIVE_REJECT_SOLVER,
	ACTIVE_REJECT_TRANSFER,
	ACTIVE_REJECT_SOLUTION,
	ACTIVE_REJECT_VOLUME,
	ACTIVE_REJECT_RECEIVER,
	ACTIVE_REJECT_PDF,
	ACTIVE_REJECT_NON_FINITE,
	ACTIVE_OUTCOME_COUNT
};

enum Counter : unsigned {
	CNT_ELIGIBLE = 0,
	CNT_BUDGET_ACCEPTED,
	CNT_BUDGET_SKIPPED,
	CNT_SEED_OK,
	CNT_SOLVER_RUN,
	CNT_CONVERGED,
	CNT_FAIL_NO_GLASS,
	CNT_FAIL_NON_GLASS_BLOCKER,
	CNT_FAIL_VERTEX_OVERFLOW,
	CNT_FAIL_VERTEX_SETUP,
	CNT_FAIL_CONSTRAINT,
	CNT_FAIL_MATRIX,
	CNT_FAIL_PROJECTION,
	CNT_FAIL_PROGRESS,
	CNT_FAIL_TRANSMISSION,
	CNT_FAIL_STEP_SIZE,
	CNT_FAIL_ITERATIONS,
	CNT_SEED_VERTICES_1,
	CNT_SEED_VERTICES_2,
	CNT_SEED_VERTICES_3,
	CNT_SEED_VERTICES_4,
	CNT_SEED_VERTICES_5,
	CNT_SEED_VERTICES_6,
	CNT_TOTAL_ITERATIONS,
	CNT_COUNT
};

inline std::array<std::atomic<unsigned long long>, CNT_COUNT> counters;
inline std::atomic<unsigned long long> candidateTickets(0ull);
inline std::atomic<unsigned> maxIterations(0u);
inline std::atomic<unsigned long long> finalResidualNanoSum(0ull);

struct LightCounters {
	std::atomic<unsigned long long> selected{0}, illuminated{0}, tested{0};
	std::atomic<unsigned long long> blocked{0}, nativeGlass{0}, invalidSegment{0};
};

inline std::array<LightCounters, LIGHT_SOURCE_TYPE_COUNT> lightCounters;

struct SolverVertexCounters {
	std::atomic<unsigned long long> converged{0};
	std::array<std::atomic<unsigned long long>, FAIL_COUNT> failures{};
};

inline std::array<SolverVertexCounters, MAX_VERTICES> solverVertexCounters;

using ProjectionFailureCounters =
	std::array<std::atomic<unsigned long long>, PROJECTION_OUTCOME_COUNT>;
inline std::array<std::array<ProjectionFailureCounters, MAX_VERTICES>,
	MAX_VERTICES> terminalProjectionCounters{};

using ProjectionPlaneCounters =
	std::array<std::atomic<unsigned long long>, PROJECTION_PLANE_POSITION_COUNT>;
inline std::array<std::array<ProjectionPlaneCounters, MAX_VERTICES>,
	MAX_VERTICES> terminalRayMissPlaneCounters{};

struct TransferCounters {
	std::array<std::atomic<unsigned long long>, TRANSFER_OUTCOME_COUNT> outcomes{};
	std::array<std::atomic<unsigned long long>, VALUE_BIN_COUNT> dx1DxLight{};
	std::array<std::atomic<unsigned long long>, VALUE_BIN_COUNT> dhDx{};
	std::array<std::atomic<unsigned long long>, VALUE_BIN_COUNT> rawGeometry{};
	std::atomic<unsigned long long> geometryClamped{0};
};

inline std::array<TransferCounters, MAX_VERTICES> transferCounters;

struct SolutionPathCounters {
	std::atomic<unsigned long long> audited{0};
	std::atomic<unsigned long long> geometryComplete{0};
	std::atomic<unsigned long long> materialComplete{0};
	std::atomic<unsigned long long> fullyValid{0};
	std::array<std::atomic<unsigned long long>, LIGHT_SEGMENT_OUTCOME_COUNT> light{};
};

struct SolutionSegmentCounters {
	std::array<std::atomic<unsigned long long>, SOLUTION_SEGMENT_OUTCOME_COUNT> outcomes{};
};

struct MaterialInterfaceCounters {
	std::array<std::atomic<unsigned long long>, MATERIAL_OUTCOME_COUNT> outcomes{};
	std::array<std::atomic<unsigned long long>, DIRECTION_DELTA_BIN_COUNT> directionDelta{};
};

inline std::array<SolutionPathCounters, MAX_VERTICES> solutionPathCounters;
inline std::array<std::array<SolutionSegmentCounters, MAX_VERTICES>,
	MAX_VERTICES> solutionSegmentCounters;
inline std::array<std::array<MaterialInterfaceCounters, MAX_VERTICES>,
	MAX_VERTICES> materialInterfaceCounters;

struct ActiveCounters {
	std::array<std::atomic<unsigned long long>, ACTIVE_OUTCOME_COUNT> outcomes{};
	std::array<std::atomic<unsigned long long>, VALUE_BIN_COUNT> geometryFactor{};
	std::array<std::atomic<unsigned long long>, VALUE_BIN_COUNT> estimatorFactor{};
};

inline ActiveCounters activeCounters;
inline std::atomic<unsigned long long> geometricTransferCount{0}, legacyTransferCount{0};

struct GlassInterfaceAudit {
	luxrays::Spectrum tint;
	float fresnel = 0.f, transportFactor = 0.f, nativeEventMass = 0.f;
};

struct ActiveResult {
	luxrays::Spectrum incomingRadiance;
	luxrays::Spectrum receiverEval, glassTransmission;
	// 15sv: direction of the solved connection for spectral receiver evaluation
	luxrays::Vector receiverDirection;
	std::array<GlassInterfaceAudit, MAX_VERTICES> glassInterfaces{};
	std::vector<GlassInterfaceAudit> extendedGlassInterfaces;

	const GlassInterfaceAudit &GlassInterface(const unsigned index) const {
		return extendedGlassInterfaces.empty() ? glassInterfaces[index] : extendedGlassInterfaces[index];
	}
	bool solverConverged = false;
	bool solverNoProgress = false;
	BSDFEvent receiverEvent = NONE;
	float geometryFactor = 0.f;
	bool geometricTransfer = false;
	float estimatorFactor = 0.f;
	float dx1DxLight = 0.f;
	float dhDx = 0.f;
	float directPdfW = 0.f;
	float directPdfA = 0.f;
	float solvedEmissionCos = 0.f;
	float lightCos = 0.f;
	float lightDistance = 0.f;
	float lightPickPdf = 0.f;
	float lightPdfA = 0.f;
	float receiverPdfW = 0.f;
	float mneeEquivalentPdfW = 0.f;
	float mneeOverReceiverPdfRatio = 0.f;
	float provisionalPowerMISWeight = 0.f;
	float receiverEvalY = 0.f;
	float glassTransmissionY = 0.f;
	float lightRadianceY = 0.f;
	float incomingRadianceY = 0.f;
	unsigned vertexCount = 0u;
};

struct Result {
	Failure failure = FAIL_NONE;
	unsigned vertexCount = 0u;
	unsigned iterations = 0u;
	float initialResidual = 0.f;
	float finalResidual = 0.f;
	float minimumBeta = 1.f;
	bool converged = false;
};

inline void Reset() {
	geometricTransferCount.store(0, std::memory_order_relaxed);
	legacyTransferCount.store(0, std::memory_order_relaxed);
	for (auto &counter : counters)
		counter.store(0ull, std::memory_order_relaxed);
	for (auto &light : lightCounters) {
		light.selected.store(0, std::memory_order_relaxed);
		light.illuminated.store(0, std::memory_order_relaxed);
		light.tested.store(0, std::memory_order_relaxed);
		light.blocked.store(0, std::memory_order_relaxed);
		light.nativeGlass.store(0, std::memory_order_relaxed);
		light.invalidSegment.store(0, std::memory_order_relaxed);
	}
	for (auto &entry : solverVertexCounters) {
		entry.converged.store(0, std::memory_order_relaxed);
		for (auto &failure : entry.failures)
			failure.store(0, std::memory_order_relaxed);
	}
	for (auto &pathLength : terminalProjectionCounters)
		for (auto &surface : pathLength)
			for (auto &failure : surface)
				failure.store(0, std::memory_order_relaxed);
	for (auto &pathLength : terminalRayMissPlaneCounters)
		for (auto &surface : pathLength)
			for (auto &position : surface)
				position.store(0, std::memory_order_relaxed);
	for (auto &entry : transferCounters) {
		for (auto &outcome : entry.outcomes)
			outcome.store(0, std::memory_order_relaxed);
		for (auto &bin : entry.dx1DxLight)
			bin.store(0, std::memory_order_relaxed);
		for (auto &bin : entry.dhDx)
			bin.store(0, std::memory_order_relaxed);
		for (auto &bin : entry.rawGeometry)
			bin.store(0, std::memory_order_relaxed);
		entry.geometryClamped.store(0, std::memory_order_relaxed);
	}
	for (auto &path : solutionPathCounters) {
		path.audited.store(0, std::memory_order_relaxed);
		path.geometryComplete.store(0, std::memory_order_relaxed);
		path.materialComplete.store(0, std::memory_order_relaxed);
		path.fullyValid.store(0, std::memory_order_relaxed);
		for (auto &outcome : path.light)
			outcome.store(0, std::memory_order_relaxed);
	}
	for (auto &path : solutionSegmentCounters)
		for (auto &segment : path)
			for (auto &outcome : segment.outcomes)
				outcome.store(0, std::memory_order_relaxed);
	for (auto &path : materialInterfaceCounters)
		for (auto &materialEntry : path) {
			for (auto &outcome : materialEntry.outcomes)
				outcome.store(0, std::memory_order_relaxed);
			for (auto &bin : materialEntry.directionDelta)
				bin.store(0, std::memory_order_relaxed);
		}
	for (auto &outcome : activeCounters.outcomes)
		outcome.store(0, std::memory_order_relaxed);
	for (auto &bin : activeCounters.geometryFactor)
		bin.store(0, std::memory_order_relaxed);
	for (auto &bin : activeCounters.estimatorFactor)
		bin.store(0, std::memory_order_relaxed);
	candidateTickets.store(0ull, std::memory_order_relaxed);
	maxIterations.store(0u, std::memory_order_relaxed);
	finalResidualNanoSum.store(0ull, std::memory_order_relaxed);
}

inline void RecordFailure(const Failure failure) {
	static constexpr Counter map[FAIL_COUNT] = {
		CNT_COUNT,
		CNT_FAIL_NO_GLASS,
		CNT_FAIL_NON_GLASS_BLOCKER,
		CNT_FAIL_VERTEX_OVERFLOW,
		CNT_FAIL_VERTEX_SETUP,
		CNT_FAIL_CONSTRAINT,
		CNT_FAIL_MATRIX,
		CNT_FAIL_PROJECTION,
		CNT_FAIL_PROGRESS,
		CNT_FAIL_TRANSMISSION,
		CNT_FAIL_STEP_SIZE,
		CNT_FAIL_ITERATIONS
	};
	if ((failure > FAIL_NONE) && (failure < FAIL_COUNT))
		counters[map[failure]].fetch_add(1ull, std::memory_order_relaxed);
}

inline void RecordSolverOutcome(const Result &result) {
	auto &entry = solverVertexCounters[result.vertexCount - 1u];
	if (result.converged) {
		entry.converged.fetch_add(1ull, std::memory_order_relaxed);
		counters[CNT_CONVERGED].fetch_add(1ull, std::memory_order_relaxed);
	} else {
		const Failure failure = result.failure < FAIL_COUNT ? result.failure : FAIL_NONE;
		entry.failures[failure].fetch_add(1ull, std::memory_order_relaxed);
		RecordFailure(failure);
	}
}

inline bool SetupVertex(const BSDF &bsdf, const unsigned meshIndex, const float wavelength,
		Vertex *vertex) {
	using namespace luxrays;
	if ((bsdf.GetMaterialType() != GLASS) || !vertex)
		return false;

	const auto &material = bsdf.GetSceneObject().GetMaterial();
	const GlassMaterial &glass = static_cast<const GlassMaterial &>(material);
	const float nc = ExtractExteriorIors(bsdf.hitPoint, glass.GetExteriorIOR());
	const float nt = glass.GetMLHeroInteriorIorAtWavelength(bsdf.hitPoint, wavelength);
	if (!std::isfinite(nc) || !std::isfinite(nt) || nc <= 0.f || nt <= 0.f)
		return false;

	vertex->p = bsdf.hitPoint.p;
	vertex->n = Vector(bsdf.hitPoint.shadeN);
	vertex->ng = Vector(bsdf.hitPoint.geometryN);
	vertex->dpdu = bsdf.hitPoint.dpdu;
	vertex->dpdv = bsdf.hitPoint.dpdv;
	vertex->dndu = Vector(bsdf.hitPoint.dndu);
	vertex->dndv = Vector(bsdf.hitPoint.dndv);
	vertex->materialFrame = bsdf.GetFrame();
	vertex->materialHitPoint = bsdf.hitPoint;
	vertex->glassMaterial = &glass;
	vertex->eta = nt / nc;
	vertex->meshIndex = meshIndex;
	vertex->triangleIndex = bsdf.hitPoint.triangleIndex;

	if (!Finite(vertex->p) || !Finite(vertex->n) || !Finite(vertex->ng) ||
			!Finite(vertex->dpdu) || !Finite(vertex->dpdv) ||
			!Finite(vertex->dndu) || !Finite(vertex->dndv) ||
			!std::isfinite(vertex->eta))
		return false;

	const float nLength = vertex->n.Length();
	const float ngLength = vertex->ng.Length();
	const float duLength = vertex->dpdu.Length();
	if (nLength <= 1e-12f || ngLength <= 1e-12f || duLength <= 1e-12f)
		return false;
	vertex->n /= nLength;
	vertex->ng /= ngLength;

	// Orthonormalize the differential basis and transform the normal
	// derivatives with the same linear operation.
	vertex->dpdu /= duLength;
	vertex->dndu /= duLength;
	const float duDotDv = Dot(vertex->dpdu, vertex->dpdv);
	vertex->dpdv -= duDotDv * vertex->dpdu;
	vertex->dndv -= duDotDv * vertex->dndu;
	const float dvLength = vertex->dpdv.Length();
	if (!std::isfinite(dvLength) || dvLength <= 1e-12f)
		return false;
	vertex->dpdv /= dvLength;
	vertex->dndv /= dvLength;

	Vector frameU, frameV;
	CoordinateSystem(vertex->ng, &frameU, &frameV);
	const float cosTheta = Dot(vertex->dpdu, frameU);
	const float sinTheta = -Dot(vertex->dpdv, frameU);
	const Vector oldDnDu = vertex->dndu;
	const Vector oldDnDv = vertex->dndv;
	vertex->dpdu = frameU;
	vertex->dpdv = frameV;
	vertex->dndu = cosTheta * oldDnDu - sinTheta * oldDnDv;
	vertex->dndv = sinTheta * oldDnDu + cosTheta * oldDnDv;

	vertex->constraint = Vec2();
	vertex->a = Mat2();
	vertex->b = Mat2(1.f, 0.f, 0.f, 1.f);
	vertex->c = Mat2();
	return Finite(vertex->dpdu) && Finite(vertex->dpdv) &&
		Finite(vertex->dndu) && Finite(vertex->dndv);
}

inline float ConstraintResidual(const unsigned vertexCount,
		const Vertex *vertices) {
	float residual = 0.f;
	for (unsigned i = 0u; i < vertexCount; ++i) {
		const float value = sqrtf(vertices[i].constraint.x * vertices[i].constraint.x +
			vertices[i].constraint.y * vertices[i].constraint.y);
		residual = luxrays::Max(residual, value);
	}
	return residual;
}

// 15tt BEGIN distinguish representable distances from a fixed scene-space cutoff.
inline float GlassSegmentRoundoff15tt(const luxrays::Point &a, const luxrays::Point &b) {
	const float scale = std::max({std::abs(a.x), std::abs(a.y), std::abs(a.z),
		std::abs(b.x), std::abs(b.y), std::abs(b.z)});
	return 2.f * std::numeric_limits<float>::epsilon() * scale;
}

inline bool IsResolvableGlassSegment15tt(const luxrays::Point &a, const luxrays::Point &b, const float length) {
	return std::isfinite(length) && length > GlassSegmentRoundoff15tt(a, b);
}
// Position rounding on either neighboring segment perturbs the normalized
// transmission half-vector. Only use this bound once Newton stops improving.
inline bool GlassResidualAtRoundoff15tt(const unsigned count, const Vertex *vertices,
		const luxrays::Point &receiver, const luxrays::Point &light, const float threshold,
		const bool sphereManifold) {
	using namespace luxrays;
	for (unsigned i = 0u; i < count; ++i) {
		const auto &v = vertices[i];
		const auto &previous = i ? vertices[i - 1u].p : receiver;
		const auto &next = i + 1u < count ? vertices[i + 1u].p : light;
		const Vector incoming = previous - v.p, outgoing = next - v.p;
		const float incomingLength = incoming.Length(), outgoingLength = outgoing.Length();
		if (!IsResolvableGlassSegment15tt(previous, v.p, incomingLength) ||
				!IsResolvableGlassSegment15tt(v.p, next, outgoingLength))
			return false;
		const float incomingError = GlassSegmentRoundoff15tt(previous, v.p) / incomingLength;
		const float outgoingError = GlassSegmentRoundoff15tt(v.p, next) / outgoingLength;
		float error;
		if (sphereManifold) {
			const float eta = Dot(incoming, v.n) < 0.f ? 1.f / v.eta : v.eta;
			const float halfLength = (incoming / incomingLength + eta * outgoing / outgoingLength).Length();
			if (!(halfLength > std::numeric_limits<float>::epsilon()))
				return false;
			error = (incomingError + eta * outgoingError) / halfLength;
		} else
			error = (incomingLength < MIN_DISTANCE ? incomingError : 0.f) +
				(outgoingLength < MIN_DISTANCE ? outgoingError : 0.f);
		const float tolerance = std::min(SOLVER_THRESHOLD, threshold + error);
		if (!(v.constraint.x * v.constraint.x + v.constraint.y * v.constraint.y < tolerance * tolerance))
			return false;
	}
	return true;
}
// 15tt END

inline bool ComputeConstraintDerivatives(const unsigned vertexCount,
		Vertex *vertices, const luxrays::Point &receiver,
		const luxrays::Point &lightPoint, const bool shadingNormalIor = false) {
	using namespace luxrays;
	for (unsigned i = 0u; i < vertexCount; ++i) {
		Vertex &v = vertices[i];
		const Point &neighbor = ((i == 0u) ? receiver : vertices[i - 1u].p);
		Vector wi = neighbor - v.p;
		float wiLength = wi.Length();
		if (!IsResolvableGlassSegment15tt(neighbor, v.p, wiLength))
			return false;
		float ili = 1.f / wiLength;
		wi *= ili;

		const Point &nextPoint = (i + 1u == vertexCount) ? lightPoint : vertices[i + 1u].p;
		Vector wo = nextPoint - v.p;
		float woLength = wo.Length();
		if (!IsResolvableGlassSegment15tt(nextPoint, v.p, woLength))
			return false;
		float ilo = 1.f / woLength;
		wo *= ilo;

		float eta = v.eta;
		if (Dot(wi, shadingNormalIor ? v.n : v.ng) < 0.f)
			eta = 1.f / eta;
		Vector h = -(wi + eta * wo);
		const float hLength = h.Length();
		if (!std::isfinite(hLength) || hLength <= 1e-12f)
			return false;
		h /= hLength;
		ilo *= eta / hLength;
		ili /= hLength;

		const float dpduDotN = Dot(v.dpdu, v.n);
		Vector s = v.dpdu - dpduDotN * v.n;
		const float sLength = s.Length();
		if (!std::isfinite(sLength) || sLength <= 1e-12f)
			return false;
		const float invSLength = 1.f / sLength;
		s *= invSLength;
		const Vector t = Cross(v.n, s);

		Vector dhdu, dhdv;
		if (i > 0u) {
			const Vertex &previous = vertices[i - 1u];
			dhdu = (previous.dpdu - wi * Dot(wi, previous.dpdu)) * ili;
			dhdv = (previous.dpdv - wi * Dot(wi, previous.dpdv)) * ili;
			dhdu -= h * Dot(dhdu, h);
			dhdv -= h * Dot(dhdv, h);
			dhdu = -dhdu;
			dhdv = -dhdv;
			v.a = Mat2(Dot(dhdu, s), Dot(dhdv, s), Dot(dhdu, t), Dot(dhdv, t));
		} else
			v.a = Mat2();

		dhdu = -v.dpdu * (ili + ilo) + wi * (Dot(wi, v.dpdu) * ili) +
			wo * (Dot(wo, v.dpdu) * ilo);
		dhdv = -v.dpdv * (ili + ilo) + wi * (Dot(wi, v.dpdv) * ili) +
			wo * (Dot(wo, v.dpdv) * ilo);
		dhdu -= h * Dot(dhdu, h);
		dhdv -= h * Dot(dhdv, h);
		dhdu = -dhdu;
		dhdv = -dhdv;

		Vector dsdu = -invSLength * (Dot(v.dpdu, v.dndu) * v.n + dpduDotN * v.dndu);
		Vector dsdv = -invSLength * (Dot(v.dpdu, v.dndv) * v.n + dpduDotN * v.dndv);
		dsdu -= s * Dot(s, dsdu);
		dsdv -= s * Dot(s, dsdv);
		const Vector dtdu = Cross(v.dndu, s) + Cross(v.n, dsdu);
		const Vector dtdv = Cross(v.dndv, s) + Cross(v.n, dsdv);
		v.b = Mat2(Dot(dhdu, s) + Dot(h, dsdu), Dot(dhdv, s) + Dot(h, dsdv),
			Dot(dhdu, t) + Dot(h, dtdu), Dot(dhdv, t) + Dot(h, dtdv));

		if (i + 1u < vertexCount) {
			const Vertex &next = vertices[i + 1u];
			dhdu = (next.dpdu - wo * Dot(wo, next.dpdu)) * ilo;
			dhdv = (next.dpdv - wo * Dot(wo, next.dpdv)) * ilo;
			dhdu -= h * Dot(dhdu, h);
			dhdv -= h * Dot(dhdv, h);
			dhdu = -dhdu;
			dhdv = -dhdv;
			v.c = Mat2(Dot(dhdu, s), Dot(dhdv, s), Dot(dhdu, t), Dot(dhdv, t));
		} else
			v.c = Mat2();

		v.constraint = Vec2(Dot(s, h), Dot(t, h));
		if (!std::isfinite(v.constraint.x) || !std::isfinite(v.constraint.y))
			return false;
	}
	return true;
}

// Preserve stack storage for the existing MNEE paths. Longer paths use
// their actual length rather than enlarging every per-ray scratch buffer.
template <typename T, unsigned inlineCapacity = MAX_VERTICES>
class ChainScratch {
public:
	explicit ChainScratch(const unsigned size) :
		overflow(size > inlineCapacity ? size : 0u) {}

	T *data() { return overflow.empty() ? local.data() : overflow.data(); }
	T &operator[](const unsigned index) { return data()[index]; }

private:
	std::array<T, inlineCapacity> local;
	std::vector<T> overflow;
};

inline bool SolveConstraintSystem(const unsigned vertexCount,
		Vertex *vertices, Vec2 *dx) {
	ChainScratch<Mat2> inverseL(vertexCount);
	ChainScratch<Vec2> rhs(vertexCount);
	Mat2 lk = vertices[0].b;
	if (!Inverse(lk, &inverseL[0]))
		return false;
	rhs[0] = vertices[0].constraint;

	for (unsigned k = 1u; k < vertexCount; ++k) {
		const Mat2 lower = Mul(vertices[k].a, inverseL[k - 1u]);
		lk = vertices[k].b - Mul(lower, vertices[k - 1u].c);
		if (!Inverse(lk, &inverseL[k]))
			return false;
		rhs[k] = vertices[k].constraint - Mul(lower, rhs[k - 1u]);
	}

	dx[vertexCount - 1u] = Mul(inverseL[vertexCount - 1u], rhs[vertexCount - 1u]);
	for (int k = static_cast<int>(vertexCount) - 2; k >= 0; --k)
		dx[k] = Mul(inverseL[k], rhs[k] - Mul(vertices[k].c, dx[k + 1]));
	return true;
}

inline ValueBin ClassifyValue(const float value) {
	if (value == 0.f)
		return VALUE_ZERO;
	if (value < 1e-6f)
		return VALUE_LT_1E_6;
	if (value < 1e-3f)
		return VALUE_LT_1E_3;
	if (value < 1.f)
		return VALUE_LT_1;
	if (value < 1e3f)
		return VALUE_LT_1E3;
	return VALUE_GE_1E3;
}

inline TransferOutcome ComputeTransferDiagnostics(const unsigned vertexCount,
		Vertex *vertices, const luxrays::Point &receiver,
		const luxrays::Point &lightPoint, const luxrays::Vector &lightNormal,
		const bool lightSurfaceValid, float *dx1DxLight, float *dhDx,
		float *rawGeometry, const bool geometricChart = false) {
	using namespace luxrays;
	if (!lightSurfaceValid || !Finite(lightNormal))
		return TRANSFER_INVALID_LIGHT_SURFACE;

	const float lightNormalLength = lightNormal.Length();
	if (!std::isfinite(lightNormalLength) || lightNormalLength < MIN_DISTANCE)
		return TRANSFER_INVALID_LIGHT_SURFACE;
	const Vector lightN = lightNormal / lightNormalLength;

	ChainScratch<Mat2, MAX_VERTICES - 1u> upper(vertexCount - 1u);
	Mat2 inverseL;
	Mat2 lk = vertices[0].b;
	float lkDet = Determinant(lk);
	if (!std::isfinite(lkDet))
		return TRANSFER_NON_FINITE;
	if (fabsf(lkDet) < MIN_DETERMINANT || !Inverse(lk, &inverseL))
		return TRANSFER_SINGULAR_MATRIX;
	// The block determinant is diagnostic. Its magnitude can exceed float range
	// even when the endpoint transfer and its geometry factor are finite.
	double logAbsDetDhDx = std::log(std::abs(static_cast<double>(lkDet)));

	for (unsigned k = 1u; k < vertexCount; ++k) {
		upper[k - 1u] = Mul(inverseL, vertices[k - 1u].c);
		lk = vertices[k].b - Mul(vertices[k].a, upper[k - 1u]);
		lkDet = Determinant(lk);
		if (!std::isfinite(lkDet))
			return TRANSFER_NON_FINITE;
		if (fabsf(lkDet) < MIN_DETERMINANT || !Inverse(lk, &inverseL))
			return TRANSFER_SINGULAR_MATRIX;
		logAbsDetDhDx += std::log(std::abs(static_cast<double>(lkDet)));
	}

	const Vertex &last = vertices[vertexCount - 1u];
	Vector s = last.dpdu - Dot(last.dpdu, last.n) * last.n;
	const float sLength = s.Length();
	if (!std::isfinite(sLength) || sLength < MIN_DISTANCE)
		return TRANSFER_INVALID_GEOMETRY;
	s /= sLength;
	const Vector t = Cross(last.n, s);

	Vector lightDu, lightDv;
	CoordinateSystem(lightN, &lightDu, &lightDv);
	const Point &neighbor = ((vertexCount == 1u) ? receiver : vertices[vertexCount - 2u].p);
	Vector wi = neighbor - last.p;
	float wiLength = wi.Length();
	if (!IsResolvableGlassSegment15tt(neighbor, last.p, wiLength))
		return TRANSFER_INVALID_GEOMETRY;
	wi /= wiLength;

	float eta = last.eta;
	if (Dot(wi, geometricChart ? last.n : last.ng) < 0.f)
		eta = 1.f / eta;
	Vector wo = lightPoint - last.p;
	float woLength = wo.Length();
	if (!IsResolvableGlassSegment15tt(last.p, lightPoint, woLength) ||
			!std::isfinite(eta) || eta <= 0.f)
		return TRANSFER_INVALID_GEOMETRY;
	wo /= woLength;

	Vector h = -(wi + eta * wo);
	const float hLength = h.Length();
	if (!std::isfinite(hLength) || hLength < MIN_DISTANCE)
		return TRANSFER_INVALID_GEOMETRY;
	h /= hLength;
	const float endpointScale = eta / (woLength * hLength);
	Vector dhdu = endpointScale * (lightDu - wo * Dot(wo, lightDu));
	Vector dhdv = endpointScale * (lightDv - wo * Dot(wo, lightDv));
	dhdu -= h * Dot(dhdu, h);
	dhdv -= h * Dot(dhdv, h);
	dhdu = -dhdu;
	dhdv = -dhdv;
	const Mat2 dcDLight(Dot(dhdu, s), Dot(dhdv, s),
		Dot(dhdu, t), Dot(dhdv, t));

	Mat2 transfer = Scale(Mul(inverseL, dcDLight), -1.f);
	for (int k = static_cast<int>(vertexCount) - 2; k >= 0; --k)
		transfer = Scale(Mul(upper[k], transfer), -1.f);
	*dx1DxLight = fabsf(Determinant(transfer));
	const double largestReportedDet = std::numeric_limits<float>::max();
	*dhDx = logAbsDetDhDx >= std::log(largestReportedDet) ?
		std::numeric_limits<float>::max() : static_cast<float>(std::exp(logAbsDetDhDx));

	Vector receiverDirection = vertices[0].p - receiver;
	const float receiverDistance = receiverDirection.Length();
	if (!IsResolvableGlassSegment15tt(receiver, vertices[0].p, receiverDistance))
		return TRANSFER_INVALID_GEOMETRY;
	receiverDirection /= receiverDistance;
	const float dw0Dx1 = fabsf(Dot(receiverDirection, geometricChart ? vertices[0].ng : vertices[0].n)) /
		(receiverDistance * receiverDistance);
	*rawGeometry = dw0Dx1 * *dx1DxLight;
	if (!std::isfinite(*dx1DxLight) || !std::isfinite(*dhDx) ||
			!std::isfinite(*rawGeometry) || *dx1DxLight < 0.f ||
			*dhDx < 0.f || *rawGeometry < 0.f)
		return TRANSFER_NON_FINITE;
	return TRANSFER_OK;
}

inline void RecordTransferDiagnostics(const unsigned vertexCount,
		const TransferOutcome outcome, const float dx1DxLight,
		const float dhDx, const float rawGeometry) {
	auto &entry = transferCounters[vertexCount - 1u];
	entry.outcomes[outcome].fetch_add(1ull, std::memory_order_relaxed);
	if (outcome != TRANSFER_OK)
		return;
	entry.dx1DxLight[ClassifyValue(dx1DxLight)].fetch_add(1ull,
		std::memory_order_relaxed);
	entry.dhDx[ClassifyValue(dhDx)].fetch_add(1ull, std::memory_order_relaxed);
	entry.rawGeometry[ClassifyValue(rawGeometry)].fetch_add(1ull,
		std::memory_order_relaxed);
	if (rawGeometry > 2.f)
		entry.geometryClamped.fetch_add(1ull, std::memory_order_relaxed);
}

inline float SegmentTolerance(const luxrays::Point &origin,
		const luxrays::Point &target, const float distance) {
	const float endpointEpsilon = luxrays::Max(
		luxrays::MachineEpsilon::E(origin),
		luxrays::MachineEpsilon::E(target));
	return luxrays::Max(8.f * endpointEpsilon,
		luxrays::Max(1e-5f, 1e-4f * distance));
}

enum LTReplayOutcome : unsigned {
	LT_REPLAY_MATCH, LT_REPLAY_WAVELENGTH, LT_REPLAY_INVALID_SEGMENT,
	LT_REPLAY_MISS, LT_REPLAY_WRONG_SURFACE, LT_REPLAY_POSITION,
	LT_REPLAY_BLOCKED_TRANSPARENCY, LT_REPLAY_TRANSMISSION,
	LT_REPLAY_DIRECTION, LT_REPLAY_RECEIVER, LT_REPLAY_TRIANGLE_CHANGED,
	LT_REPLAY_EDGE_NOT_SHARED, LT_REPLAY_EDGE_NORMAL, LT_REPLAY_EDGE_OPTICS,
	LT_REPLAY_OUTCOME_COUNT
};

static constexpr unsigned LT_REPLAY_BUDGET = 1024u;
static constexpr const char *LT_REPLAY_NAMES[] = {
	"match", "wavelength", "invalidSegment", "miss", "wrongSurface", "position",
	"shadowTransparency", "transmission", "direction", "receiver", "triangleChanged",
	"edgeNotShared", "edgeNormalMismatch", "edgeOpticsMismatch"
};
static_assert(std::size(LT_REPLAY_NAMES) == LT_REPLAY_OUTCOME_COUNT, "Replay outcome names");

enum LTReplayFactor : unsigned {
	LT_EMIT_PICK, LT_EMIT_AREA, LT_EMIT_DIRECTION, LT_GLASS_MASS,
	LT_EMIT_CHAIN, LT_MNEE_SELECTED_AREA, LT_FACTOR_COUNT
};

static constexpr const char *LT_FACTOR_NAMES[] = {
	"emitLightPickMass", "emitPositionPdfA", "emitDirectionPdfW", "glassTransmissionMass",
	"launchAndGlassDensity", "mneeSelectedEndpointPdfA"
};
static_assert(std::size(LT_FACTOR_NAMES) == LT_FACTOR_COUNT, "Replay factor names");

struct LTReplayFactorStats {
	double minimum = std::numeric_limits<double>::infinity();
	double maximum = 0.;
	double sum = 0.;

	void Add(const double value) {
		minimum = (value < minimum) ? value : minimum;
		maximum = (value > maximum) ? value : maximum;
		sum += value;
	}
};

enum LTJacobianStatus : unsigned {
	LT_JACOBIAN_OK, LT_JACOBIAN_PROBE_FAILED, LT_JACOBIAN_DEGENERATE,
	LT_JACOBIAN_UNSTABLE, LT_JACOBIAN_STATUS_COUNT
};

static constexpr unsigned LT_JACOBIAN_BUDGET = 128u;
static constexpr float LT_JACOBIAN_STEP = 2.e-4f;
static constexpr double LT_JACOBIAN_REL_TOLERANCE = .1;
static constexpr const char *LT_JACOBIAN_NAMES[] = {
	"valid", "probeFailed", "degenerate", "unstable"
};
static_assert(std::size(LT_JACOBIAN_NAMES) == LT_JACOBIAN_STATUS_COUNT, "Jacobian outcome names");

// Replay outcomes describe trace failures. Launch hemisphere failures happen
// before replay, so give them their own bin.
static constexpr unsigned LT_JACOBIAN_EMITTER_HEMISPHERE = LT_REPLAY_OUTCOME_COUNT;
static constexpr unsigned LT_JACOBIAN_PROBE_REASON_COUNT = LT_JACOBIAN_EMITTER_HEMISPHERE + 1u;

struct LTJacobianResult {
	LTJacobianStatus status = LT_JACOBIAN_PROBE_FAILED;
	double areaPerSolidAngle = 0.;
	double relativeStepError = 0.;
	unsigned failedProbeReason = LT_JACOBIAN_EMITTER_HEMISPHERE;
	unsigned segmentFromLight = 0;
	float failedStep = 0.f;
	unsigned failedDirection = 0;
};

struct LTReplayGeometry {
	std::array<unsigned, MAX_VERTICES + 1> triangles{};
	std::array<HitPoint, MAX_VERTICES + 1> centerHits;
	std::array<int, MAX_VERTICES + 1> centerMaterials{};
	std::array<std::array<float, 3>, MAX_VERTICES + 1> centerIors{};
	std::array<const GlassMaterial *, MAX_VERTICES + 1> centerGlass{};
	std::array<luxrays::Vector, MAX_VERTICES + 1> centerLocalFixed{};
	std::array<luxrays::Frame, MAX_VERTICES + 1> centerFrame{};
	luxrays::Normal receiverNormal;
};

struct LTReplayProbe {
	luxrays::Vector launchDirection;
	luxrays::Point receiverPoint;
	unsigned segmentFromLight = 0;
	bool allowCoplanarEdges = false;
	HitPoint failedHit{};
	bool hasFailedHit = false;
	bool failedVolume = false;
	int failedMaterial = -1;
	std::array<float, 3> failedIor{};
	const GlassMaterial *failedGlass = nullptr;
	luxrays::Vector failedLocalFixed{};
};

struct LTJacobianGlassOptics {
	bool present = false, valid = false, tir = false;
	float exteriorIor = 0.f, interiorIorLambda = 0.f;
	float eta = 0.f, cosFixed = 0.f, sinT2 = 0.f, transmissionMass = 0.f;
};

struct LTJacobianSideDetail {
	unsigned reason = LT_JACOBIAN_EMITTER_HEMISPHERE;
	unsigned segmentFromLight = 0;
	bool hasSurface = false;
	unsigned object = 0, triangle = 0;
	luxrays::Vector receiverDelta{};
};

struct LTJacobianFailureDetail {
	LTJacobianResult original, quarter, eighth;
	LTReplayProbe probe;
	HitPoint center{};
	std::array<float, 3> centerIor{};
	int centerMaterial = -1;
	float wavelength = 0.f;
	luxrays::Normal receiverNormal;
	LTJacobianGlassOptics centerOptics, actualOptics;
	bool hasSideDetails = false;
	static constexpr std::array<float, 4> sideStepScales{{.25f, .125f, .0625f, .03125f}};
	std::array<std::array<LTJacobianSideDetail, 8>, sideStepScales.size()> sides{};
};

struct LTSlabReference {
	struct InterfaceOptics {
		bool valid = false;
		double analyticR = 0., analyticLightTransport = 0.;
		float helperR = 0.f, helperLightTransport = 0.f;
		float helperReflectMass = 0.f, helperTransmitMass = 0.f, nativeTransmitMass = 0.f;
		float incidentCos = 0.f;
		bool nativeReverseValid = false;
		double analyticEyeTransport = 0.;
		float nativeForwardReflectMass = 0.f, nativeReverseReflectMass = 0.f, nativeReverseTransmitMass = 0.f;
		float nativeReverseReflectY = 0.f, nativeReverseTransmitY = 0.f, reciprocalDirectionError = 0.f;
	};
	static constexpr std::array<float, 4> sweepScales{{4.f, 1.f, .25f, .0625f}};
	double airDepth = 0., glassDepth = 0., relativeIor = 0., cosIncident = 0.;
	double measured = 0., analytic = 0.;
	float wavelength = 0.f;
	luxrays::Point light, receiver;
	std::array<LTJacobianResult, sweepScales.size()> floatSweep{};
	std::array<double, sweepScales.size()> doubleSweep{};
	std::array<InterfaceOptics, 2> interfaceOptics{};
	double emitPickMass = 0., emitPositionPdfA = 0., emitDirectionPdfW = 0.;
	double lightChainMass = 0., mneePickMass = 0., mneeEndpointPdfGivenLightA = 0.;
	double mneeSelectionMass = 0.;
	double cameraPdfW = 0., cameraPdfA = 0., cameraDistance = 0., cameraReceiverCos = 0.;
	double eyeGeometry = 0., solvedEmissionCos = 0., eyeEstimatorFactor = 0.;
	luxrays::Spectrum eyeReceiverRgb, eyeLightRgb, eyeIncomingRgb;
	std::array<GlassInterfaceAudit, 2> eyeGlassInterfaces{};
};

struct LTThreeSlabReference {
	static constexpr unsigned plateCount = 3u;
	float wavelength = 0.f;
	double exteriorDepth = 0., cosIncident = 0., endpointPdfA = 0.;
	double measuredJacobian = 0., analyticJacobian = 0.;
	double measuredGeometry = 0., analyticGeometry = 0.;
	double analyticTransmission = 1.;
	std::array<double, plateCount> thickness{}, relativeIor{};
	std::array<GlassInterfaceAudit, 2 * plateCount> eyeInterfaces{};
	luxrays::Spectrum receiverRgb, lightRgb;
};

struct LTReplayCounters {
	std::atomic<unsigned> started{0};
	std::array<std::atomic<unsigned>, LT_REPLAY_OUTCOME_COUNT> outcomes{};
	std::mutex pdfMutex;
	unsigned pdfValid = 0, pdfZeroEmitPick = 0, pdfInvalid = 0;
	std::array<LTReplayFactorStats, LT_FACTOR_COUNT> pdfFactors{};
	std::array<LTReplayFactorStats, MAX_VERTICES> interfaceMass{};
	std::atomic<unsigned> jacobianStarted{0};
	std::array<unsigned, LT_JACOBIAN_STATUS_COUNT> jacobianOutcomes{};
	// Segment 0 denotes launch, then 1 through vertexCount + 1 trace toward
	// the glass interfaces and finally the receiver.
	std::array<std::array<unsigned, LT_JACOBIAN_PROBE_REASON_COUNT>,
		MAX_VERTICES + 2> jacobianProbeFailures{};
	std::array<unsigned, LT_JACOBIAN_STATUS_COUNT> edgeRetryOutcomes{};
	std::array<std::array<unsigned, LT_JACOBIAN_PROBE_REASON_COUNT>,
		MAX_VERTICES + 2> edgeRetryFailures{};
	LTReplayFactorStats edgeRetryStepError;
	LTReplayFactorStats jacobianAreaPerW, jacobianStepError, ltEndpointPdfAA;
	unsigned ltEndpointPdfSamples = 0;
	static constexpr unsigned slabReferenceBudget = 12;
	std::atomic<unsigned> slabReferenceTickets{0};
	std::array<LTSlabReference, slabReferenceBudget> slabReferences{};
	std::atomic<unsigned> threeSlabReferenceTickets{0};
	std::array<LTThreeSlabReference, slabReferenceBudget> threeSlabReferences{};
	static constexpr unsigned failureDetailBudget = 2;
	std::array<std::array<std::atomic<unsigned>, LT_JACOBIAN_PROBE_REASON_COUNT>, 2> failureDetailTickets{};
	std::array<std::array<std::array<LTJacobianFailureDetail, failureDetailBudget>,
		LT_JACOBIAN_PROBE_REASON_COUNT>, 2> failureDetails{};
};

inline std::array<LTReplayCounters, MAX_VERTICES> ltReplayCounters;

inline void RecordLTReplayPdfs(LTReplayCounters &counter, const unsigned vertexCount,
		const float emitLightPickMass, const float radius, const float emissionCosine,
		const double mneeSelectedEndpointPdfA,
		const std::array<float, MAX_VERTICES> &nativeMass, const LTJacobianResult *jacobian,
		const LTJacobianResult *edgeRetry) {
	constexpr double invPi = .31830988618379067154;
	const double r = radius;
	const double positionPdfA = (std::isfinite(r) && r > 0.) ? invPi / (4. * r * r) : 0.;
	const double directionPdfW = emissionCosine * invPi;
	double glassMass = 1.;
	bool valid = emissionCosine <= 1.000001f &&
		std::isfinite(emitLightPickMass) && emitLightPickMass >= 0.f && emitLightPickMass <= 1.f;
	for (unsigned i = 0; i < vertexCount; ++i) {
		valid &= nativeMass[i] > 0.f && nativeMass[i] <= 1.f;
		glassMass *= nativeMass[i];
	}
	const double launchAndGlass = emitLightPickMass * positionPdfA * directionPdfW * glassMass;
	const std::array<double, LT_FACTOR_COUNT> factors = {{
		emitLightPickMass, positionPdfA, directionPdfW, glassMass,
		launchAndGlass, mneeSelectedEndpointPdfA
	}};
	// A zero emission-selection mass is useful support information. All other
	// factors must be positive, including the product when the light is selectable.
	for (unsigned i = 0; i < LT_FACTOR_COUNT; ++i) {
		const bool zeroAllowed = emitLightPickMass == 0.f &&
			(i == LT_EMIT_PICK || i == LT_EMIT_CHAIN);
		valid &= std::isfinite(factors[i]) &&
			(factors[i] > 0. || (zeroAllowed && factors[i] == 0.));
	}
	std::lock_guard<std::mutex> lock(counter.pdfMutex);
	if (edgeRetry) {
		++counter.edgeRetryOutcomes[edgeRetry->status];
		if (edgeRetry->status == LT_JACOBIAN_PROBE_FAILED)
			++counter.edgeRetryFailures[edgeRetry->segmentFromLight][edgeRetry->failedProbeReason];
		if (edgeRetry->status == LT_JACOBIAN_OK)
			counter.edgeRetryStepError.Add(edgeRetry->relativeStepError);
	}
	if (jacobian) {
		++counter.jacobianOutcomes[jacobian->status];
		if (jacobian->status == LT_JACOBIAN_PROBE_FAILED)
			++counter.jacobianProbeFailures[jacobian->segmentFromLight][jacobian->failedProbeReason];
		if (jacobian->status == LT_JACOBIAN_OK) {
			counter.jacobianAreaPerW.Add(jacobian->areaPerSolidAngle);
			counter.jacobianStepError.Add(jacobian->relativeStepError);
			const double converted = launchAndGlass / jacobian->areaPerSolidAngle;
			if (valid && emitLightPickMass > 0.f && std::isfinite(converted) && converted > 0.) {
				counter.ltEndpointPdfAA.Add(converted);
				++counter.ltEndpointPdfSamples;
			}
		}
	}
	if (!valid) {
		++counter.pdfInvalid;
		return;
	}
	if (emitLightPickMass == 0.f) {
		++counter.pdfZeroEmitPick;
		return;
	}
	++counter.pdfValid;
	for (unsigned i = 0; i < LT_FACTOR_COUNT; ++i)
		counter.pdfFactors[i].Add(factors[i]);
	for (unsigned i = 0; i < vertexCount; ++i)
		counter.interfaceMass[i].Add(nativeMass[i]);
}

inline bool ClaimLTReplaySlot(std::atomic<unsigned> &tickets, const unsigned budget) {
	unsigned started = tickets.load(std::memory_order_relaxed);
	while (started < budget) {
		if (tickets.compare_exchange_weak(started, started + 1,
				std::memory_order_relaxed))
			return true;
	}
	return false;
}

inline bool LTReplaySameNormal(const luxrays::Normal &a, const luxrays::Normal &b) {
	constexpr float tolerance = 1.e-5f;
	return std::abs(a.x - b.x) <= tolerance && std::abs(a.y - b.y) <= tolerance &&
		std::abs(a.z - b.z) <= tolerance;
}

// A shared edge with opposite winding and matching oriented face normals
// identifies two adjacent triangles on the same plane.
inline LTReplayOutcome CheckLTReplayEdge(const HitPoint &center, const BSDF &bsdf,
		const bool glassInterface) {
	const auto &probe = bsdf.hitPoint;
	if (!center.mesh || center.mesh != probe.mesh)
		return LT_REPLAY_EDGE_NOT_SHARED;
	const auto *triangles = center.mesh->GetTriangles();
	const auto &a = triangles[center.triangleIndex];
	const auto &b = triangles[probe.triangleIndex];
	bool sharedEdge = false;
	for (unsigned i = 0; i < 3; ++i) {
		for (unsigned j = 0; j < 3; ++j)
			sharedEdge |= a.v[i] == b.v[(j + 1u) % 3u] && a.v[(i + 1u) % 3u] == b.v[j];
	}
	if (!sharedEdge)
		return LT_REPLAY_EDGE_NOT_SHARED;
	if (!LTReplaySameNormal(center.geometryN, probe.geometryN) ||
			!LTReplaySameNormal(center.geometryN, center.shadeN) ||
			!LTReplaySameNormal(probe.geometryN, probe.shadeN))
		return LT_REPLAY_EDGE_NORMAL;
	if (center.intoObject != probe.intoObject || center.interiorVolume != probe.interiorVolume ||
			center.exteriorVolume != probe.exteriorVolume)
		return LT_REPLAY_EDGE_OPTICS;
	if (glassInterface) {
		const auto *glass = dynamic_cast<const GlassMaterial *>(&bsdf.GetSceneObject().GetMaterial());
		if (!glass || bsdf.GetMaterialType() != GLASS)
			return LT_REPLAY_EDGE_OPTICS;
		const auto cauchy = glass->GetCauchyB();
		const std::array<float, 3> centerIor = {{
			ExtractExteriorIors(center, glass->GetExteriorIOR()),
			ExtractInteriorIors(center, glass->GetInteriorIOR()),
			cauchy ? cauchy->GetFloatValue(center) : 0.f
		}};
		const std::array<float, 3> probeIor = {{
			ExtractExteriorIors(probe, glass->GetExteriorIOR()),
			ExtractInteriorIors(probe, glass->GetInteriorIOR()),
			cauchy ? cauchy->GetFloatValue(probe) : 0.f
		}};
		if (centerIor != probeIor || !std::isfinite(centerIor[0]) ||
				!std::isfinite(centerIor[1]) || !std::isfinite(centerIor[2]) ||
				centerIor[0] <= 0.f || centerIor[1] <= 0.f)
			return LT_REPLAY_EDGE_OPTICS;
	}
	return LT_REPLAY_MATCH;
}

inline const GlassMaterial *LTReplayGlass(const BSDF &bsdf) {
	return !bsdf.IsVolume() && bsdf.GetMaterialType() == GLASS ?
		dynamic_cast<const GlassMaterial *>(&bsdf.GetSceneObject().GetMaterial()) : nullptr;
}

inline std::array<float, 3> LTReplayIor(const HitPoint &hit, const GlassMaterial *glass) {
	if (!glass)
		return {};
	const auto cauchy = glass->GetCauchyB();
	return {{ExtractExteriorIors(hit, glass->GetExteriorIOR()),
		ExtractInteriorIors(hit, glass->GetInteriorIOR()),
		cauchy ? cauchy->GetFloatValue(hit) : 0.f}};
}

inline LTReplayOutcome ReplayLightChain(luxrays::IntersectionDevice *device,
		SceneConstRef scene, const unsigned vertexCount, const Vertex *vertices,
		const BSDF &receiver, const luxrays::Point &lightPoint,
		const float waveLength, const float time,
		std::array<float, MAX_VERTICES> &nativeMass, LTReplayGeometry &geometry,
		LTReplayProbe *probe = nullptr) {
	using namespace luxrays;
	// Run() already has a spectral cursor save/restore scope. Selecting
	// lane zero here reuses the wavelength of the solved path.
	::SetMLHeroActiveLane(0u);
	if (!::GetMLHeroEnabled() || ::GetMLCurrentWaveLength() != waveLength)
		return LT_REPLAY_WAVELENGTH;

	Vector direction = vertices[vertexCount - 1].p - lightPoint;
	const float initialLength = direction.Length();
	if (!std::isfinite(initialLength) || initialLength < MIN_DISTANCE)
		return LT_REPLAY_INVALID_SEGMENT;
	direction /= initialLength;
	if (probe)
		direction = probe->launchDirection;
	Point origin = lightPoint;
	PathVolumeInfo volume;
	// Trace the sampled transmission direction from each actual hit. The
	// expected vertices are references only and never steer later rays.
	for (unsigned remaining = vertexCount; ; --remaining) {
		const unsigned pathIndex = vertexCount - remaining;
		if (probe) {
			probe->segmentFromLight = pathIndex + 1u;
			probe->hasFailedHit = false;
		}
		const Point &target = remaining ? vertices[remaining - 1].p : receiver.hitPoint.p;
		const float distance = (target - origin).Length();
		if (!std::isfinite(distance) || distance < MIN_DISTANCE || !Finite(direction))
			return LT_REPLAY_INVALID_SEGMENT;
		const float tolerance = SegmentTolerance(origin, target, distance);
		Ray ray(origin, direction);
		ray.time = time;
		if (!probe)
			ray.maxt = distance + tolerance;
		if (!(ray.maxt > ray.mint) || (!probe && !std::isfinite(ray.maxt)))
			return LT_REPLAY_INVALID_SEGMENT;
		RayHit hit;
		BSDF bsdf;
		Spectrum throughput;
		if (!scene.Intersect(device, LIGHT_RAY | INDIRECT_RAY, &volume, .5f,
				&ray, &hit, &bsdf, &throughput))
			return LT_REPLAY_MISS;
		const auto captureFailedHit = [&]() {
			if (!probe)
				return;
			probe->failedVolume = bsdf.IsVolume();
			probe->hasFailedHit = !probe->failedVolume;
			if (probe->hasFailedHit) {
				probe->failedHit = bsdf.hitPoint;
				probe->failedGlass = LTReplayGlass(bsdf);
				probe->failedIor = LTReplayIor(bsdf.hitPoint, probe->failedGlass);
				probe->failedLocalFixed = bsdf.GetFrame().ToLocal(bsdf.hitPoint.fixedDir);
			}
			probe->failedMaterial = static_cast<int>(bsdf.GetMaterialType());
		};
		if (bsdf.IsVolume() || (remaining ?
				hit.meshIndex != vertices[remaining - 1].meshIndex :
				&bsdf.GetSceneObject() != &receiver.GetSceneObject())) {
			captureFailedHit();
			return LT_REPLAY_WRONG_SURFACE;
		}
		if (probe) {
			if (hit.triangleIndex != geometry.triangles[pathIndex]) {
				if (!probe->allowCoplanarEdges) {
					captureFailedHit();
					return LT_REPLAY_TRIANGLE_CHANGED;
				}
				const auto edge = CheckLTReplayEdge(geometry.centerHits[pathIndex], bsdf, remaining != 0u);
				if (edge != LT_REPLAY_MATCH) {
					captureFailedHit();
					return edge;
				}
			}
		} else {
			const float positionError = (bsdf.hitPoint.p - target).Length();
			if (!std::isfinite(positionError) || positionError > tolerance)
				return LT_REPLAY_POSITION;
			geometry.triangles[pathIndex] = hit.triangleIndex;
			geometry.centerHits[pathIndex] = bsdf.hitPoint;
			geometry.centerMaterials[pathIndex] = static_cast<int>(bsdf.GetMaterialType());
			geometry.centerGlass[pathIndex] = LTReplayGlass(bsdf);
			geometry.centerIors[pathIndex] = LTReplayIor(bsdf.hitPoint, geometry.centerGlass[pathIndex]);
			geometry.centerLocalFixed[pathIndex] = bsdf.GetFrame().ToLocal(bsdf.hitPoint.fixedDir);
			geometry.centerFrame[pathIndex] = bsdf.GetFrame();
		}
		if (!bsdf.GetPassThroughShadowTransparency().Black() &&
				!bsdf.GetPassThroughShadowTransparencyOverride())
			return LT_REPLAY_BLOCKED_TRANSPARENCY;

		BSDFEvent event = NONE;
		if (!remaining) {
			if (probe) {
				probe->receiverPoint = bsdf.hitPoint.p;
				return Finite(probe->receiverPoint) ? LT_REPLAY_MATCH : LT_REPLAY_POSITION;
			}
			geometry.receiverNormal = bsdf.hitPoint.geometryN;
			const Spectrum eval = bsdf.Evaluate(receiver.hitPoint.fixedDir, &event);
			return !eval.Black() && !eval.IsNaN() && !eval.IsInf() &&
				(event & REFLECT) && !(event & TRANSMIT) ?
				LT_REPLAY_MATCH : LT_REPLAY_RECEIVER;
		}
		if (bsdf.GetMaterialType() != GLASS)
			return LT_REPLAY_WRONG_SURFACE;
		// In ideal GLASS, the native sampler assigns the lower interval
		// to transmission. An interior selector probes that branch.
		BSDF transmissionBsdf(bsdf);
		transmissionBsdf.hitPoint.passThroughEvent = .125f;
		float eventPdf = 0.f, cosSample = 0.f;
		const Spectrum weight = transmissionBsdf.Sample(&direction, .5f, .5f,
			&eventPdf, &cosSample, &event);
		if (!(event & SPECULAR) || !(event & TRANSMIT) || (event & REFLECT) ||
				weight.Black() || weight.IsNaN() || weight.IsInf() ||
				!(eventPdf > 0.f) || !std::isfinite(eventPdf))
			return LT_REPLAY_TRANSMISSION;
		nativeMass[vertexCount - remaining] = eventPdf;

		if (!probe) {
			const Point &nextTarget = (remaining > 1) ? vertices[remaining - 2].p : receiver.hitPoint.p;
			Vector expectedDirection = nextTarget - bsdf.hitPoint.p;
			const float nextDistance = expectedDirection.Length();
			if (!(nextDistance >= MIN_DISTANCE) || !std::isfinite(nextDistance))
				return LT_REPLAY_INVALID_SEGMENT;
			expectedDirection /= nextDistance;
			const float directionError = (direction - expectedDirection).Length();
			if (!std::isfinite(directionError) || directionError > SOLVER_THRESHOLD)
				return LT_REPLAY_DIRECTION;
		}
		volume.Update(event, bsdf);
		origin = bsdf.GetRayOrigin(direction);
	}
}

// Central differences in an orthonormal tangent chart at the emission
// direction. Its solid-angle Jacobian at the chart origin is one.
inline double LTReceiverAreaDerivative(const std::array<luxrays::Point, 4> &points,
		const luxrays::Normal &normal, const double step) {
	const double scale = .5 / step;
	const double ux = (static_cast<double>(points[0].x) - points[1].x) * scale;
	const double uy = (static_cast<double>(points[0].y) - points[1].y) * scale;
	const double uz = (static_cast<double>(points[0].z) - points[1].z) * scale;
	const double vx = (static_cast<double>(points[2].x) - points[3].x) * scale;
	const double vy = (static_cast<double>(points[2].y) - points[3].y) * scale;
	const double vz = (static_cast<double>(points[2].z) - points[3].z) * scale;
	return (uy * vz - uz * vy) * normal.x + (uz * vx - ux * vz) * normal.y +
		(ux * vy - uy * vx) * normal.z;
}

inline std::array<luxrays::Vector, 4> LTJacobianOffsets(const luxrays::Vector &direction) {
	using namespace luxrays;
	const Vector axis = (fabsf(direction.z) < .9f) ? Vector(0.f, 0.f, 1.f) : Vector(1.f, 0.f, 0.f);
	const Vector tangentU = Normalize(Cross(axis, direction));
	const Vector tangentV = Cross(direction, tangentU);
	return {{tangentU, -tangentU, tangentV, -tangentV}};
}

inline LTSlabReference *RecordLTSlabReference(LTReplayCounters &counter, const LTReplayGeometry &geometry,
		const luxrays::Point &light, const luxrays::Point &firstVertex,
		const float wavelength, const LTJacobianResult &jacobian, const bool primaryCameraPath) {
	using namespace luxrays;
	// Reserve part of the sample budget for direct camera paths.
	const unsigned budget = primaryCameraPath ? LTReplayCounters::slabReferenceBudget : 4u;
	if (jacobian.status != LT_JACOBIAN_OK ||
			counter.slabReferenceTickets.load(std::memory_order_relaxed) >= budget)
		return nullptr;
	const auto &entry = geometry.centerHits[0];
	const auto &exit = geometry.centerHits[1];
	const auto &receiver = geometry.centerHits[2];
	const auto *glass = geometry.centerGlass[0];
	const auto &ior = geometry.centerIors[0];
	if (!glass || glass != geometry.centerGlass[1] || entry.mesh != exit.mesh ||
			!entry.intoObject || exit.intoObject || ior != geometry.centerIors[1] ||
			!std::isfinite(ior[0]) || !std::isfinite(ior[1]) || ior[0] <= 0.f || ior[1] <= 0.f ||
			!LTReplaySameNormal(entry.geometryN, -exit.geometryN) ||
			!LTReplaySameNormal(entry.geometryN, entry.shadeN) ||
			!LTReplaySameNormal(exit.geometryN, exit.shadeN) ||
			!(LTReplaySameNormal(entry.geometryN, receiver.geometryN) ||
				LTReplaySameNormal(entry.geometryN, -receiver.geometryN)))
		return nullptr;

	const auto axis = -Normalize(entry.geometryN);
	const double before = Dot(entry.p - light, axis);
	const double thickness = Dot(exit.p - entry.p, axis);
	const double after = Dot(receiver.p - exit.p, axis);
	if (!(before > 0. && thickness > 0. && after > 0.))
		return nullptr;
	const float entryIor = glass->GetMLHeroInteriorIorAtWavelength(entry, wavelength);
	const float exitIor = glass->GetMLHeroInteriorIorAtWavelength(exit, wavelength);
	if (!(entryIor > 0.f) || !std::isfinite(entryIor) || entryIor != exitIor)
		return nullptr;
	const double relativeIor = static_cast<double>(entryIor) / ior[0];
	const double cosAir = std::min(1., static_cast<double>(Dot(Normalize(firstVertex - light), axis)));
	if (!(cosAir > 0.))
		return nullptr;
	const double cosGlassSquared = 1. - (1. - cosAir * cosAir) / (relativeIor * relativeIor);
	if (!(cosGlassSquared > 0.))
		return nullptr;
	const double cosGlass = std::sqrt(cosGlassSquared);
	const double airDepth = before + after;
	// For parallel planes the lateral radius is sum(depth * tan(theta_i)).
	// Differentiate it in the meridional direction using Snell's law,
	// and divide the azimuthal derivative by sin(theta_air) for solid angle.
	const double meridional = airDepth / (cosAir * cosAir) +
		thickness * cosAir / (relativeIor * cosGlassSquared * cosGlass);
	const double azimuthal = airDepth / cosAir + thickness / (relativeIor * cosGlass);
	const double analytic = meridional * azimuthal;
	if (!std::isfinite(analytic) || !(analytic > 0.))
		return nullptr;
	unsigned slot = counter.slabReferenceTickets.load(std::memory_order_relaxed);
	while (slot < budget && !counter.slabReferenceTickets.compare_exchange_weak(
			slot, slot + 1u, std::memory_order_relaxed)) {}
	if (slot >= budget)
		return nullptr;
	auto &reference = counter.slabReferences[slot];
	reference = {airDepth, thickness, relativeIor, cosAir,
		jacobian.areaPerSolidAngle, analytic, wavelength, light, receiver.p};
	return &reference;
}

inline void RecordLTThreeSlabReference(LTReplayCounters &counter, const LTReplayGeometry &geometry,
		const luxrays::Point &light, const luxrays::Point &firstVertex,
		const float wavelength, const LTJacobianResult &jacobian, const ActiveResult &active,
		const float lightPickMass, const luxrays::Spectrum &lightRgb) {
	using namespace luxrays;
	constexpr unsigned interfaceCount = 2 * LTThreeSlabReference::plateCount;
	if (jacobian.status != LT_JACOBIAN_OK ||
			counter.threeSlabReferenceTickets.load(std::memory_order_relaxed) >= LTReplayCounters::slabReferenceBudget)
		return;
	const auto &first = geometry.centerHits[0];
	const auto &receiver = geometry.centerHits[interfaceCount];
	if (!(LTReplaySameNormal(first.geometryN, receiver.geometryN) ||
			LTReplaySameNormal(first.geometryN, -receiver.geometryN)))
		return;
	const auto axis = -Normalize(first.geometryN);
	const double cosAir = std::min(1., static_cast<double>(Dot(Normalize(firstVertex - light), axis)));
	const float exteriorIor = geometry.centerIors[0][0];
	if (!(cosAir > 0.) || !(exteriorIor > 0.f) || !std::isfinite(exteriorIor))
		return;

	LTThreeSlabReference sample;
	sample.wavelength = wavelength;
	sample.cosIncident = cosAir;
	Point previousExit = light;
	double glassMeridional = 0., glassAzimuthal = 0.;
	for (unsigned plate = 0; plate < sample.plateCount; ++plate) {
		const unsigned i = 2u * plate;
		const auto &entry = geometry.centerHits[i];
		const auto &exit = geometry.centerHits[i + 1u];
		const auto *glass = geometry.centerGlass[i];
		if (!glass || glass != geometry.centerGlass[i + 1u] || entry.mesh != exit.mesh ||
				!entry.intoObject || exit.intoObject || geometry.centerIors[i][0] != exteriorIor ||
				geometry.centerIors[i + 1u][0] != exteriorIor ||
				!LTReplaySameNormal(first.geometryN, entry.geometryN) ||
				!LTReplaySameNormal(first.geometryN, -exit.geometryN) ||
				!LTReplaySameNormal(entry.geometryN, entry.shadeN) ||
				!LTReplaySameNormal(exit.geometryN, exit.shadeN))
			return;
		const float entryIor = glass->GetMLHeroInteriorIorAtWavelength(entry, wavelength);
		const float exitIor = glass->GetMLHeroInteriorIorAtWavelength(exit, wavelength);
		const double gap = Dot(entry.p - previousExit, axis);
		const double thickness = Dot(exit.p - entry.p, axis);
		if (!(gap > 0. && thickness > 0.) || !(entryIor > 0.f) ||
				!std::isfinite(entryIor) || entryIor != exitIor)
			return;
		sample.exteriorDepth += gap;
		previousExit = exit.p;
		const double n = static_cast<double>(entryIor) / exteriorIor;
		const double eta = 1. / n;
		const double cosGlassSquared = 1. - (1. - cosAir * cosAir) * eta * eta;
		if (!(cosGlassSquared > 0.))
			return;
		const double cosGlass = std::sqrt(cosGlassSquared);
		glassMeridional += thickness * eta * cosAir / (cosGlassSquared * cosGlass);
		glassAzimuthal += thickness * eta / cosGlass;
		const double rs = (eta * cosAir - cosGlass) / (eta * cosAir + cosGlass);
		const double rp = (cosAir - eta * cosGlass) / (cosAir + eta * cosGlass);
		const double transmitted = 1. - .5 * (rs * rs + rp * rp);
		// The two faces have equal Fresnel transmission and reciprocal
		// radiance eta^2 factors because each plate exits into the same medium.
		sample.analyticTransmission *= transmitted * transmitted;
		sample.thickness[plate] = thickness;
		sample.relativeIor[plate] = n;
	}
	const double after = Dot(receiver.p - previousExit, axis);
	if (!(after > 0.))
		return;
	sample.exteriorDepth += after;
	// Parallel layers add lateral displacement. Their two angular
	// derivatives add before taking the determinant, not afterward.
	const double meridional = sample.exteriorDepth / (cosAir * cosAir) + glassMeridional;
	const double azimuthal = sample.exteriorDepth / cosAir + glassAzimuthal;
	sample.analyticJacobian = meridional * azimuthal;
	sample.analyticGeometry = active.solvedEmissionCos / (cosAir * sample.analyticJacobian);
	sample.measuredJacobian = jacobian.areaPerSolidAngle;
	sample.measuredGeometry = active.geometryFactor;
	sample.endpointPdfA = static_cast<double>(active.directPdfA) * lightPickMass * ACTIVE_SELECTION_PROBABILITY;
	if (!(sample.analyticJacobian > 0. && sample.analyticGeometry > 0. && sample.endpointPdfA > 0.) ||
			!std::isfinite(sample.analyticJacobian) || !std::isfinite(sample.analyticGeometry))
		return;
	sample.receiverRgb = active.receiverEval;
	sample.lightRgb = lightRgb;
	for (unsigned i = 0; i < interfaceCount; ++i)
		sample.eyeInterfaces[i] = active.glassInterfaces[i];

	unsigned slot = counter.threeSlabReferenceTickets.load(std::memory_order_relaxed);
	while (slot < LTReplayCounters::slabReferenceBudget && !counter.threeSlabReferenceTickets.compare_exchange_weak(
			slot, slot + 1u, std::memory_order_relaxed)) {}
	if (slot < LTReplayCounters::slabReferenceBudget)
		counter.threeSlabReferences[slot] = sample;
}

inline void RecordLTSlabCameraDensity(LTSlabReference &reference, SceneConstRef scene,
		const BSDF &receiver, const luxrays::Ray *primaryRay) {
	using namespace luxrays;
	const auto &camera = scene.GetCamera();
	if (!primaryRay || camera.GetType() != Camera::PERSPECTIVE ||
			static_cast<const ProjectiveCamera &>(camera).GetLensRadius() != 0.f)
		return;
	Point pinhole;
	if (!camera.SampleLens(primaryRay->time, .5f, .5f, &pinhole))
		return;
	const double distance = (receiver.hitPoint.p - pinhole).Length();
	const double receiverCos = std::abs(Dot(primaryRay->d, receiver.hitPoint.geometryN));
	if (!(distance > 0.) || !(receiverCos > 0.))
		return;
	float pdfW = 0.f;
	// Perspective GetPDF uses the direction and full screen window.
	camera.GetPDF(*primaryRay, static_cast<float>(distance), 0.f, 0.f, &pdfW, nullptr);
	const double pdfA = pdfW * receiverCos / (distance * distance);
	if (!(pdfA > 0.) || !std::isfinite(pdfA))
		return;
	reference.cameraPdfW = pdfW;
	reference.cameraPdfA = pdfA;
	reference.cameraDistance = distance;
	reference.cameraReceiverCos = receiverCos;
}

inline double LTSlabDoubleDifference(const LTSlabReference &reference, const double step) {
	const double c = reference.cosIncident;
	const double s = std::sqrt(std::max(0., 1. - c * c));
	const double n = reference.relativeIor;
	const double invLength = 1. / std::sqrt(1. + step * step);
	// Local slab coordinates: Z is the plane normal, X is the incidence
	// plane. These orthonormal tangents give unit solid-angle scale at zero.
	const auto hit = [&](const double u, const double v) {
		const double x = (s + c * u) * invLength;
		const double y = v * invLength;
		const double z = (c - s * u) * invLength;
		const double glassZ2 = 1. - (x * x + y * y) / (n * n);
		if (!(z > 0. && glassZ2 > 0.))
			return std::array<double, 2>{{NAN, NAN}};
		const double travel = reference.airDepth / z + reference.glassDepth / (n * std::sqrt(glassZ2));
		return std::array<double, 2>{{x * travel, y * travel}};
	};
	const auto uPlus = hit(step, 0.), uMinus = hit(-step, 0.);
	const auto vPlus = hit(0., step), vMinus = hit(0., -step);
	return std::abs((uPlus[0] - uMinus[0]) * (vPlus[1] - vMinus[1]) -
		(uPlus[1] - uMinus[1]) * (vPlus[0] - vMinus[0])) / (4. * step * step);
}

inline LTJacobianResult AuditLTReplayJacobian(luxrays::IntersectionDevice *device,
		SceneConstRef scene, const unsigned vertexCount, const Vertex *vertices,
		const BSDF &receiver, const luxrays::Point &lightPoint,
		const luxrays::Vector &lightNormal, const float waveLength, const float time,
		LTReplayGeometry &geometry, const bool allowCoplanarEdges = false,
		const float stepScale = 1.f, LTReplayProbe *failedProbe = nullptr) {
	using namespace luxrays;
	const Vector direction = Normalize(vertices[vertexCount - 1].p - lightPoint);
	const auto offsets = LTJacobianOffsets(direction);
	double signedArea[2];
	for (unsigned scale = 0; scale < 2; ++scale) {
		const float step = stepScale * (scale ? .5f * LT_JACOBIAN_STEP : LT_JACOBIAN_STEP);
		std::array<Point, 4> points;
		for (unsigned i = 0; i < points.size(); ++i) {
			LTReplayProbe probe;
			probe.allowCoplanarEdges = allowCoplanarEdges;
			probe.launchDirection = Normalize(direction + step * offsets[i]);
			if (!(Dot(lightNormal, probe.launchDirection) > 0.f))
				return {};
			std::array<float, MAX_VERTICES> nativeMass{};
			const auto outcome = ReplayLightChain(device, scene, vertexCount, vertices,
				receiver, lightPoint, waveLength, time, nativeMass, geometry, &probe);
			if (outcome != LT_REPLAY_MATCH) {
				if (failedProbe)
					*failedProbe = probe;
				return {LT_JACOBIAN_PROBE_FAILED, 0., 0., outcome, probe.segmentFromLight, step, i};
			}
			points[i] = probe.receiverPoint;
		}
		signedArea[scale] = LTReceiverAreaDerivative(points, geometry.receiverNormal, step);
	}
	const double coarse = std::abs(signedArea[0]);
	const double fine = std::abs(signedArea[1]);
	if (!(coarse > 0.) || !(fine > 0.) || !std::isfinite(coarse) || !std::isfinite(fine))
		return {LT_JACOBIAN_DEGENERATE, 0., 0.};
	const double error = std::abs(fine - coarse) / (fine > coarse ? fine : coarse);
	if ((signedArea[0] < 0.) != (signedArea[1] < 0.) || error > LT_JACOBIAN_REL_TOLERANCE)
		return {LT_JACOBIAN_UNSTABLE, 0., error};
	return {LT_JACOBIAN_OK, fine, error};
}

inline LTJacobianGlassOptics EvaluateLTJacobianGlassOptics(const GlassMaterial *glass,
		const HitPoint &hit, const luxrays::Vector &localFixed, const float wavelength) {
	LTJacobianGlassOptics optics;
	if (!glass)
		return optics;
	optics.present = true;
	float baseIor, fresnel, eta2, factor, directionDelta;
	luxrays::Spectrum multiplier;
	// No outgoing direction exists for a rejected probe. Only log quantities
	// derived from the incoming direction and the material at the given lambda.
	optics.valid = glass->EvaluateMLHeroDebugAtWaveLength(hit, localFixed, -localFixed,
		static_cast<BSDFEvent>(SPECULAR | TRANSMIT), 1.f, wavelength,
		&optics.exteriorIor, &baseIor, &optics.interiorIorLambda, &fresnel, &optics.eta,
		&eta2, &factor, &directionDelta, &multiplier, &optics.cosFixed,
		nullptr, &optics.sinT2, &optics.tir, &optics.transmissionMass);
	return optics;
}

inline void RecordLTSlabInterfaceOptics(LTSlabReference &reference, const LTReplayGeometry &geometry,
		const std::array<float, MAX_VERTICES> &nativeMass) {
	for (unsigned i = 0; i < reference.interfaceOptics.size(); ++i) {
		auto &optics = reference.interfaceOptics[i];
		const auto &hit = geometry.centerHits[i];
		const auto &fixed = geometry.centerLocalFixed[i];
		const auto *glass = geometry.centerGlass[i];
		optics.nativeTransmitMass = nativeMass[i];
		optics.incidentCos = std::abs(fixed.z);
		if (!glass || !hit.fromLight || !(optics.incidentCos > 0.f) || optics.incidentCos > 1.f)
			continue;
		const double ci = optics.incidentCos;
		const double eta = hit.intoObject ? 1. / reference.relativeIor : reference.relativeIor;
		const double ct2 = 1. - eta * eta * (1. - ci * ci);
		if (!(ct2 > 0.))
			continue;
		const double ct = std::sqrt(ct2);
		const double rs = (eta * ci - ct) / (eta * ci + ct);
		const double rp = (ci - eta * ct) / (ci + eta * ct);
		optics.analyticR = .5 * (rs * rs + rp * rp);
		optics.analyticLightTransport = (1. - optics.analyticR) * ci / ct;

		float nc, baseIor, nt, etaOut, eta2, factor, directionDelta, transmitFresnel;
		luxrays::Spectrum multiplier;
		// The outgoing direction is unused here: we compare specular factors
		// and discrete event masses, not the helper's direction residual.
		const bool reflected = glass->EvaluateMLHeroDebugAtWaveLength(hit, fixed, -fixed,
			static_cast<BSDFEvent>(SPECULAR | REFLECT), 1.f, reference.wavelength,
			&nc, &baseIor, &nt, &optics.helperR, &etaOut, &eta2, &factor, &directionDelta,
			&multiplier, nullptr, nullptr, nullptr, nullptr, &optics.helperReflectMass);
		const bool transmitted = glass->EvaluateMLHeroDebugAtWaveLength(hit, fixed, -fixed,
			static_cast<BSDFEvent>(SPECULAR | TRANSMIT), 1.f, reference.wavelength,
			&nc, &baseIor, &nt, &transmitFresnel, &etaOut, &eta2, &optics.helperLightTransport,
			&directionDelta, &multiplier, nullptr, nullptr, nullptr, nullptr, &optics.helperTransmitMass);
		optics.valid = reflected && transmitted && std::isfinite(optics.helperR) &&
			std::isfinite(optics.helperLightTransport) && std::isfinite(optics.helperReflectMass) &&
			std::isfinite(optics.helperTransmitMass) && std::isfinite(optics.nativeTransmitMass);
		if (!optics.valid)
			continue;

		using namespace luxrays;
		Vector forwardTransmit, forwardReflect, reverseTransmit, reverseReflect;
		float forwardTransmitMass = 0.f;
		BSDFEvent forwardTransmitEvent = NONE, forwardReflectEvent = NONE;
		BSDFEvent reverseTransmitEvent = NONE, reverseReflectEvent = NONE;
		::SetMLHeroActiveLane(0u);
		if (::GetMLCurrentWaveLength() != reference.wavelength)
			continue;
		const Spectrum forwardT = glass->Sample(hit, fixed, &forwardTransmit, .5f, .5f, .125f,
			&forwardTransmitMass, &forwardTransmitEvent);
		const Spectrum forwardR = glass->Sample(hit, fixed, &forwardReflect, .5f, .5f, .875f,
			&optics.nativeForwardReflectMass, &forwardReflectEvent);
		if (forwardTransmitEvent != (SPECULAR | TRANSMIT) || forwardReflectEvent != (SPECULAR | REFLECT) ||
				forwardT.Black() || forwardR.Black() || !Finite(forwardTransmit) ||
				forwardTransmitMass != optics.nativeTransmitMass)
			continue;

		HitPoint reverseHit(hit);
		reverseHit.fromLight = false;
		reverseHit.fixedDir = geometry.centerFrame[i].ToWorld(forwardTransmit);
		reverseHit.intoObject = Dot(reverseHit.fixedDir, hit.geometryN) > 0.f;
		if (reverseHit.intoObject == hit.intoObject)
			continue;
		const Spectrum reverseT = glass->Sample(reverseHit, forwardTransmit, &reverseTransmit, .5f, .5f, .125f,
			&optics.nativeReverseTransmitMass, &reverseTransmitEvent);
		const Spectrum reverseR = glass->Sample(reverseHit, forwardTransmit, &reverseReflect, .5f, .5f, .875f,
			&optics.nativeReverseReflectMass, &reverseReflectEvent);
		if (reverseTransmitEvent != (SPECULAR | TRANSMIT) || reverseReflectEvent != (SPECULAR | REFLECT) ||
				reverseT.Black() || reverseR.Black() || !Finite(reverseTransmit))
			continue;
		optics.nativeReverseTransmitY = reverseT.Y() * optics.nativeReverseTransmitMass;
		optics.nativeReverseReflectY = reverseR.Y() * optics.nativeReverseReflectMass;
		optics.reciprocalDirectionError = (reverseTransmit - fixed).Length();
		optics.analyticEyeTransport = (1. - optics.analyticR) / (eta * eta);
		optics.nativeReverseValid = std::isfinite(optics.nativeReverseTransmitY) &&
			std::isfinite(optics.nativeReverseReflectY) && std::isfinite(optics.reciprocalDirectionError);
	}
}

inline void RecordLTJacobianFailureDetail(LTReplayCounters &counter, luxrays::IntersectionDevice *device,
		SceneConstRef scene, unsigned vertexCount, const Vertex *vertices, const BSDF &receiver,
		const luxrays::Point &lightPoint, const luxrays::Vector &lightNormal, float wavelength, float time,
		LTReplayGeometry &geometry, const LTJacobianResult &result, const LTReplayProbe &probe, bool edgeRetry) {
	if (result.status != LT_JACOBIAN_PROBE_FAILED || !result.segmentFromLight)
		return;
	const auto reason = result.failedProbeReason;
	if (reason != LT_REPLAY_WRONG_SURFACE && reason != LT_REPLAY_TRIANGLE_CHANGED &&
			reason != LT_REPLAY_EDGE_NOT_SHARED)
		return;
	auto &tickets = counter.failureDetailTickets[edgeRetry][reason];
	const unsigned slot = tickets.fetch_add(1u, std::memory_order_relaxed);
	if (slot >= LTReplayCounters::failureDetailBudget)
		return;
	auto &detail = counter.failureDetails[edgeRetry][reason][slot];
	detail.original = result;
	detail.probe = probe;
	const unsigned index = result.segmentFromLight - 1u;
	detail.center = geometry.centerHits[index];
	detail.centerMaterial = geometry.centerMaterials[index];
	detail.centerIor = geometry.centerIors[index];
	detail.wavelength = wavelength;
	detail.receiverNormal = geometry.receiverNormal;
	detail.centerOptics = EvaluateLTJacobianGlassOptics(geometry.centerGlass[index],
		detail.center, geometry.centerLocalFixed[index], wavelength);
	detail.actualOptics = EvaluateLTJacobianGlassOptics(probe.hasFailedHit ? probe.failedGlass : nullptr,
		probe.failedHit, probe.failedLocalFixed, wavelength);
	detail.quarter = AuditLTReplayJacobian(device, scene, vertexCount, vertices, receiver,
		lightPoint, lightNormal, wavelength, time, geometry, edgeRetry, .25f);
	detail.eighth = AuditLTReplayJacobian(device, scene, vertexCount, vertices, receiver,
		lightPoint, lightNormal, wavelength, time, geometry, edgeRetry, .125f);
	detail.hasSideDetails = detail.quarter.status != LT_JACOBIAN_OK &&
		detail.eighth.status != LT_JACOBIAN_OK;
	if (!detail.hasSideDetails)
		return;

	using namespace luxrays;
	const Vector direction = Normalize(vertices[vertexCount - 1u].p - lightPoint);
	const auto axes = LTJacobianOffsets(direction);
	const std::array<Vector, 8> offsets{{axes[0], axes[1], axes[2], axes[3],
		Normalize(axes[0] + axes[2]), Normalize(axes[0] + axes[3]),
		Normalize(axes[1] + axes[2]), Normalize(axes[1] + axes[3])}};
	for (unsigned level = 0; level < detail.sides.size(); ++level) {
		const float step = LT_JACOBIAN_STEP * LTJacobianFailureDetail::sideStepScales[level];
		for (unsigned side = 0; side < offsets.size(); ++side) {
			auto &sideDetail = detail.sides[level][side];
			sideDetail = {};
			LTReplayProbe sideProbe;
			sideProbe.allowCoplanarEdges = edgeRetry;
			sideProbe.launchDirection = Normalize(direction + step * offsets[side]);
			if (!(Dot(lightNormal, sideProbe.launchDirection) > 0.f))
				continue;
			std::array<float, MAX_VERTICES> nativeMass{};
			sideDetail.reason = ReplayLightChain(device, scene, vertexCount, vertices,
				receiver, lightPoint, wavelength, time, nativeMass, geometry, &sideProbe);
			sideDetail.segmentFromLight = sideProbe.segmentFromLight;
			if (sideDetail.reason == LT_REPLAY_MATCH)
				sideDetail.receiverDelta = sideProbe.receiverPoint - geometry.centerHits[vertexCount].p;
			else if (sideProbe.hasFailedHit) {
				sideDetail.hasSurface = true;
				sideDetail.object = sideProbe.failedHit.objectID;
				sideDetail.triangle = sideProbe.failedHit.triangleIndex;
			}
		}
	}
}

inline bool IsAdjacentGlassTriangle15tr(const HitPoint &point, const unsigned originTriangle,
		const unsigned triangleIndex) {
	using namespace luxrays;
	const auto &mesh = point.mesh;
	if (!mesh)
		return false;
	const auto &transform = point.localToWorld;
	const auto trianglePoints = [&](const unsigned index) {
		const auto &triangle = mesh->GetTriangles()[index];
		return std::array<Point, 3>{{mesh->GetVertex(transform, triangle.v[0]),
			mesh->GetVertex(transform, triangle.v[1]), mesh->GetVertex(transform, triangle.v[2])}};
	};
	const Normal actualNormal = mesh->GetGeometryNormal(transform, triangleIndex);
	return sms15tr::SamePlanarEdge(trianglePoints(originTriangle), trianglePoints(triangleIndex),
		point.geometryN, actualNormal);
}

inline bool IsAdjacentGlassTriangle15tr(const Vertex &target, const unsigned triangleIndex) {
	return IsAdjacentGlassTriangle15tr(target.materialHitPoint, target.triangleIndex, triangleIndex);
}

// 15ts BEGIN use LuxRays' representable-float step without scene epsilon clamping.
// Moving tnear on the same ray needs a parametric margin for intersection rounding.
// A scene-space minimum can jump over a nearby, distinct interface.
inline bool AdvanceGlassTraversal15ts(luxrays::Ray &ray, const float hitT) {
	if (!std::isfinite(hitT) || hitT < 0.f || hitT < ray.mint || hitT >= ray.maxt)
		return false;
	const float next = luxrays::MachineEpsilon::NextFloat(std::abs(hitT));
	if (!(next > ray.mint && next < ray.maxt))
		return false;
	ray.mint = next;
	return true;
}
// 15ts END

// 15tt BEGIN start a short ray at the known glass vertex and skip only its self-hit.
inline bool SetGlassSurfaceOrigin(luxrays::Ray &ray, const Vertex *previous, const float length) {
	// The coordinate-scaled scene epsilon can exceed an otherwise resolvable gap.
	if (!previous || (length >= MIN_DISTANCE && ray.mint * 2.f < length))
		return false;
	ray.mint = std::numeric_limits<float>::min();
	return true;
}

inline bool TraceGlassSegment15tt(luxrays::IntersectionDevice *device, luxrays::Ray &ray,
		const Vertex *previous, luxrays::RayHit &hit) {
	if (!previous)
		return device->TraceRay(&ray, &hit);

	const float selfTolerance = GlassSegmentRoundoff15tt(ray.o, ray.o);
	for (unsigned retry = 0u; retry < 4u; ++retry) {
		if (!device->TraceRay(&ray, &hit))
			return false;
		if (hit.meshIndex != previous->meshIndex || (hit.triangleIndex != previous->triangleIndex &&
				(hit.t > selfTolerance || !IsAdjacentGlassTriangle15tr(*previous, hit.triangleIndex))))
			return true;
		const float next = std::max(std::numeric_limits<float>::min(),
			luxrays::MachineEpsilon::NextFloat(std::abs(hit.t)));
		if (!(next > ray.mint && next < ray.maxt))
			return false;
		ray.mint = next;
	}
	return false;
}

inline float GlassSegmentTolerance15tt(const luxrays::Point &origin, const luxrays::Point &target, const float distance) {
	if (distance >= MIN_DISTANCE)
		return SegmentTolerance(origin, target, distance);
	return GlassSegmentRoundoff15tt(origin, target);
}
// 15tt END

inline SolutionSegmentOutcome TraceExpectedGlassSegment(
		luxrays::IntersectionDevice *device, const luxrays::Point &origin,
		const Vertex &target, const float time, const Vertex *previous) {
	using namespace luxrays;
	Vector direction = target.p - origin;
	const float distance = direction.Length();
	if (!IsResolvableGlassSegment15tt(origin, target.p, distance) || !Finite(direction))
		return SOLUTION_SEGMENT_INVALID;
	direction /= distance;
	Ray ray(origin, direction);
	const bool surfaceOrigin = SetGlassSurfaceOrigin(ray, previous, distance);
	const float tolerance = surfaceOrigin ? GlassSegmentRoundoff15tt(origin, target.p) :
		GlassSegmentTolerance15tt(origin, target.p, distance);
	ray.maxt = distance + tolerance;
	ray.time = time;
	if (!std::isfinite(ray.mint) || !std::isfinite(ray.maxt) || ray.mint >= ray.maxt)
		return SOLUTION_SEGMENT_INVALID;

	RayHit hit;
	if (!TraceGlassSegment15tt(device, ray, surfaceOrigin ? previous : nullptr, hit))
		return SOLUTION_SEGMENT_MISS;
	if (hit.meshIndex != target.meshIndex)
		return SOLUTION_SEGMENT_OTHER_BLOCKER;
	if (!std::isfinite(hit.t) || fabsf(hit.t - distance) > tolerance)
		return SOLUTION_SEGMENT_PREMATURE_TARGET_MESH;
	if (hit.triangleIndex == target.triangleIndex)
		return SOLUTION_SEGMENT_EXACT_TRIANGLE;

	// 15tr BEGIN accept a triangle change only at a shared coplanar edge.
	return IsAdjacentGlassTriangle15tr(target, hit.triangleIndex) ?
		SOLUTION_SEGMENT_ADJACENT_TRIANGLE : SOLUTION_SEGMENT_WRONG_INTERFACE;
	// 15tr END
}

inline LightSegmentOutcome TraceLightSegment(luxrays::IntersectionDevice *device,
		const luxrays::Point &origin, const luxrays::Point &lightPoint,
		const unsigned lastMeshIndex, const float time) {
	using namespace luxrays;
	Vector direction = lightPoint - origin;
	const float distance = direction.Length();
	if (!std::isfinite(distance) || distance < MIN_DISTANCE || !Finite(direction))
		return LIGHT_SEGMENT_INVALID;
	direction /= distance;
	Ray ray(origin, direction);
	const float tolerance = SegmentTolerance(origin, lightPoint, distance);
	ray.maxt = distance - tolerance;
	ray.time = time;
	if (!std::isfinite(ray.mint) || !std::isfinite(ray.maxt) || ray.mint >= ray.maxt)
		return LIGHT_SEGMENT_INVALID;
	RayHit hit;
	if (!device->TraceRay(&ray, &hit))
		return LIGHT_SEGMENT_CLEAR;
	return (hit.meshIndex == lastMeshIndex) ? LIGHT_SEGMENT_PREMATURE_LAST_MESH :
		LIGHT_SEGMENT_OTHER_BLOCKER;
}

inline DirectionDeltaBin ClassifyDirectionDelta(const float delta) {
	if (delta <= 1e-4f)
		return DIRECTION_DELTA_LE_1E_4;
	if (delta <= 1e-3f)
		return DIRECTION_DELTA_LE_1E_3;
	if (delta <= 1e-2f)
		return DIRECTION_DELTA_LE_1E_2;
	return DIRECTION_DELTA_GT_1E_2;
}

inline MaterialOutcome AuditMaterialInterface(const unsigned vertexCount,
		const unsigned interfaceIndex, const Vertex *vertices,
		const luxrays::Point &receiver, const luxrays::Point &lightPoint,
		const float waveLength, luxrays::Spectrum *transmission,
		float *directionDeltaOut, GlassInterfaceAudit *interfaceAudit) {
	using namespace luxrays;
	if (transmission)
		*transmission = Spectrum();
	if (directionDeltaOut)
		*directionDeltaOut = std::numeric_limits<float>::infinity();
	const Vertex &vertex = vertices[interfaceIndex];
	if (!vertex.glassMaterial)
		return MATERIAL_HELPER_REJECTED;

	const Point &previous = (interfaceIndex == 0u) ? receiver : vertices[interfaceIndex - 1u].p;
	const Point &next = (interfaceIndex + 1u == vertexCount) ? lightPoint : vertices[interfaceIndex + 1u].p;
	Vector fixedDirection = previous - vertex.p;
	Vector sampledDirection = next - vertex.p;
	const float fixedLength = fixedDirection.Length();
	const float sampledLength = sampledDirection.Length();
	if (!IsResolvableGlassSegment15tt(previous, vertex.p, fixedLength) ||
			!IsResolvableGlassSegment15tt(vertex.p, next, sampledLength))
		return MATERIAL_NON_FINITE;
	fixedDirection /= fixedLength;
	sampledDirection /= sampledLength;
	const Vector localFixed = vertex.materialFrame.ToLocal(fixedDirection);
	const Vector localSampled = vertex.materialFrame.ToLocal(sampledDirection);
	if (!std::isfinite(waveLength) || waveLength < 380.f || waveLength > 780.f)
		return MATERIAL_INVALID_WAVELENGTH;

	float exteriorIOR = 0.f, interiorIORBase = 0.f, interiorIORLambda = 0.f;
	float fresnelR = 0.f, eta = 0.f, eta2 = 0.f, transportFactor = 0.f;
	float directionDelta = 0.f, cosFixed = 0.f, sinI2 = 0.f, sinT2 = 0.f;
	float laneEventPdfW = 0.f;
	bool tir = false;
	Spectrum multiplier;
	const bool valid = vertex.glassMaterial->EvaluateMLHeroDebugAtWaveLength(
		vertex.materialHitPoint, localFixed, localSampled,
		static_cast<BSDFEvent>(SPECULAR | TRANSMIT), 1.f, waveLength,
		&exteriorIOR, &interiorIORBase, &interiorIORLambda, &fresnelR,
		&eta, &eta2, &transportFactor, &directionDelta, &multiplier,
		&cosFixed, &sinI2, &sinT2, &tir, &laneEventPdfW);
	if (tir)
		return MATERIAL_TIR;
	if (!valid)
		return MATERIAL_HELPER_REJECTED;
	if (!std::isfinite(exteriorIOR) || !std::isfinite(interiorIORBase) ||
			!std::isfinite(interiorIORLambda) || !std::isfinite(fresnelR) ||
			!std::isfinite(eta) || !std::isfinite(eta2) ||
			!std::isfinite(transportFactor) || !std::isfinite(directionDelta) ||
			!std::isfinite(cosFixed) || !std::isfinite(sinI2) ||
			!std::isfinite(sinT2) || !std::isfinite(laneEventPdfW) ||
			multiplier.IsNaN() || multiplier.IsInf())
		return MATERIAL_NON_FINITE;
	if (exteriorIOR <= 0.f || interiorIORBase <= 0.f || interiorIORLambda <= 0.f ||
			fresnelR < 0.f || fresnelR > 1.f || eta <= 0.f || eta2 <= 0.f ||
			transportFactor < 0.f || directionDelta < 0.f || sinI2 < 0.f ||
			sinT2 < 0.f || laneEventPdfW < 0.f || laneEventPdfW > 1.f ||
			multiplier.IsNeg())
		return MATERIAL_OUT_OF_RANGE;
	if (transportFactor <= 0.f || multiplier.Black())
		return MATERIAL_ZERO_TRANSMISSION;

	if (vertexCount <= MAX_VERTICES)
		materialInterfaceCounters[vertexCount - 1u][interfaceIndex]
			.directionDelta[ClassifyDirectionDelta(directionDelta)].fetch_add(
				1ull, std::memory_order_relaxed);
	if (transmission)
		// The helper was called with samplePdfW=1. Its multiplier is
		// Kt times physical radiance transport. MNEE solves transmission
		// directly, so no native branch-selection probability belongs here.
		*transmission = multiplier;
	if (directionDeltaOut)
		*directionDeltaOut = directionDelta;
	if (interfaceAudit) {
		// The glass helper was called with samplePdfW=1, so its multiplier
		// is Kt times the radiance transport factor for this interface.
		interfaceAudit->tint = multiplier / transportFactor;
		interfaceAudit->fresnel = fresnelR;
		interfaceAudit->transportFactor = transportFactor;
		interfaceAudit->nativeEventMass = laneEventPdfW;
	}
	return MATERIAL_OK;
}

inline bool AuditSolutionPath(luxrays::IntersectionDevice *device,
		const unsigned vertexCount, const Vertex *vertices,
		const luxrays::Point &receiver, const luxrays::Point &lightPoint,
		const float waveLength, const float time,
		luxrays::Spectrum *glassTransmission,
		std::array<GlassInterfaceAudit, MAX_VERTICES> *interfaceAudit,
		const bool recordCounters = true, double *nativeEventProduct = nullptr,
		GlassInterfaceAudit *extendedAudit = nullptr) {
	using namespace luxrays;
	if (nativeEventProduct)
		*nativeEventProduct = 1.;
	if (glassTransmission)
		*glassTransmission = Spectrum(1.f);
	if (vertexCount == 0u || (interfaceAudit && vertexCount > MAX_VERTICES))
		return false;
	const bool hasLegacyCounters = recordCounters && vertexCount <= MAX_VERTICES;
	auto *path = hasLegacyCounters ? &solutionPathCounters[vertexCount - 1u] : nullptr;
	if (path)
		path->audited.fetch_add(1ull, std::memory_order_relaxed);
	bool geometryComplete = true;
	for (unsigned i = 0u; i < vertexCount; ++i) {
		const luxrays::Point &origin = (i == 0u) ? receiver : vertices[i - 1u].p;
		const auto outcome = TraceExpectedGlassSegment(device, origin, vertices[i], time,
			i ? &vertices[i - 1u] : nullptr);
		if (path)
			solutionSegmentCounters[vertexCount - 1u][i].outcomes[outcome].fetch_add(
				1ull, std::memory_order_relaxed);
		geometryComplete &= (outcome == SOLUTION_SEGMENT_EXACT_TRIANGLE) ||
			(outcome == SOLUTION_SEGMENT_ADJACENT_TRIANGLE);
	}
	const auto lightOutcome = TraceLightSegment(device,
		vertices[vertexCount - 1u].p, lightPoint,
		vertices[vertexCount - 1u].meshIndex, time);
	if (path)
		path->light[lightOutcome].fetch_add(1ull, std::memory_order_relaxed);
	geometryComplete &= lightOutcome == LIGHT_SEGMENT_CLEAR;
	if (path && geometryComplete)
		path->geometryComplete.fetch_add(1ull, std::memory_order_relaxed);

	bool materialComplete = true;
	for (unsigned i = 0u; i < vertexCount; ++i) {
		Spectrum transmission;
		float directionDelta;
		// 15ro BEGIN collect native branch masses without a fixed-size interface array
		GlassInterfaceAudit nativeInterface;
		auto *audit = interfaceAudit ? &(*interfaceAudit)[i] :
			(extendedAudit ? &extendedAudit[i] : (nativeEventProduct ? &nativeInterface : nullptr));
		const auto outcome = AuditMaterialInterface(vertexCount, i, vertices,
			receiver, lightPoint, waveLength, &transmission, &directionDelta, audit);
		if (nativeEventProduct && outcome == MATERIAL_OK)
			*nativeEventProduct *= audit->nativeEventMass;
		// 15ro END collect native branch masses without a fixed-size interface array
		if (path)
			materialInterfaceCounters[vertexCount - 1u][i].outcomes[outcome].fetch_add(
				1ull, std::memory_order_relaxed);
		const bool interfaceValid = (outcome == MATERIAL_OK) &&
			std::isfinite(directionDelta) && directionDelta <= SOLVER_THRESHOLD;
		materialComplete &= interfaceValid;
		if (interfaceValid && glassTransmission)
			*glassTransmission *= transmission;
	}
	if (path && materialComplete)
		path->materialComplete.fetch_add(1ull, std::memory_order_relaxed);
	if (path && geometryComplete && materialComplete)
		path->fullyValid.fetch_add(1ull, std::memory_order_relaxed);
	return geometryComplete && materialComplete && glassTransmission &&
		!glassTransmission->Black() && !glassTransmission->IsNaN() &&
		!glassTransmission->IsInf() && !glassTransmission->IsNeg();
}

inline ProjectionOutcome ProjectVertex(luxrays::IntersectionDevice *device, SceneConstRef scene,
		const PathVolumeInfo &pathVolume, const luxrays::Point &origin,
		const luxrays::Point &tentativePoint, const Vertex &source,
		const float time, const float wavelength, Vertex *projected, ProjectionDiagnostic *diagnostic,
		// 15sr BEGIN optional probe for the expected interface
		const bool findMatchingInterface = false, const Vertex *previous = nullptr) {
	// 15sr END optional probe for the expected interface
	using namespace luxrays;
	if (diagnostic)
		*diagnostic = ProjectionDiagnostic();
	Vector direction = tentativePoint - origin;
	const float distance = direction.Length();
	if (!IsResolvableGlassSegment15tt(origin, tentativePoint, distance))
		return PROJECTION_INVALID_DISTANCE;
	direction /= distance;
	Ray ray(origin, direction);
	const bool surfaceOrigin = SetGlassSurfaceOrigin(ray, previous, distance);
	ray.maxt = distance * PROJECTION_DISTANCE_MULTIPLIER;
	ray.time = time;
	if (diagnostic) {
		const float denominator = Dot(source.ng, direction);
		const float numerator = Dot(source.ng, source.p - origin);
		if (!std::isfinite(denominator) || !std::isfinite(numerator))
			diagnostic->planePosition = PROJECTION_PLANE_NON_FINITE;
		else if (fabsf(denominator) < 1e-7f)
			diagnostic->planePosition = PROJECTION_PLANE_PARALLEL;
		else {
			const float planeT = numerator / denominator;
			if (!std::isfinite(planeT))
				diagnostic->planePosition = PROJECTION_PLANE_NON_FINITE;
			else if (planeT < ray.mint)
				diagnostic->planePosition = PROJECTION_PLANE_BEFORE_MINT;
			else if (planeT <= ray.maxt)
				diagnostic->planePosition = PROJECTION_PLANE_WITHIN_SEGMENT;
			else
				diagnostic->planePosition = PROJECTION_PLANE_BEYOND_MAXT;
		}
	}
	PathVolumeInfo volume(pathVolume);

	for (unsigned i = 0u; i < MAX_PROJECTION_INTERSECTIONS; ++i) {
		RayHit hit;
		if (!TraceGlassSegment15tt(device, ray, surfaceOrigin ? previous : nullptr, hit))
			return i == 0u ? PROJECTION_RAY_MISS : PROJECTION_MISS_AFTER_OTHER_MESH;
		if (hit.meshIndex == source.meshIndex) {
			BSDF bsdf(false, false, scene, ray, hit, .5f, &volume);
			// 15sr BEGIN skip mismatched faces only during the probe
			if (!SetupVertex(bsdf, hit.meshIndex, wavelength, projected))
				return PROJECTION_VERTEX_SETUP;
			if (!findMatchingInterface ||
					(projected->materialHitPoint.intoObject == source.materialHitPoint.intoObject &&
						Dot(projected->ng, source.ng) >= 1.f - 1e-5f))
				return PROJECTION_OK;
			// 15sr END skip mismatched faces only during the probe
		}
		if (!AdvanceGlassTraversal15ts(ray, hit.t))
			return PROJECTION_SEGMENT_EXHAUSTED;
	}
	return PROJECTION_HIT_LIMIT;
}

inline bool BuildSeed(luxrays::IntersectionDevice *device, SceneConstRef scene,
		const PathVolumeInfo &pathVolume, const luxrays::Ray &seedRay, const float wavelength,
		Vertex *vertices, Result *result, const unsigned vertexCapacity = MAX_VERTICES,
		const unsigned seedEndpointMesh = std::numeric_limits<unsigned>::max(),
		MaterialType *blockingMaterial = nullptr) {
	using namespace luxrays;
	Ray ray(seedRay);
	PathVolumeInfo volume(pathVolume);
	unsigned count = 0u;
	for (;;) {
		RayHit hit;
		if (!device->TraceRay(&ray, &hit))
			break;
		// 15rk BEGIN optional emitter termination for perturbed seeds
		if (hit.meshIndex == seedEndpointMesh)
			break;
		// 15rk END optional emitter termination for perturbed seeds
		BSDF bsdf(false, false, scene, ray, hit, .5f, &volume);
		if (bsdf.GetMaterialType() != GLASS) {
			if (count && blockingMaterial)
				*blockingMaterial = bsdf.GetMaterialType();
			result->failure = count ? FAIL_NON_GLASS_BLOCKER : FAIL_NO_GLASS;
			return false;
		}
		if (count >= vertexCapacity) {
			result->failure = FAIL_VERTEX_OVERFLOW;
			return false;
		}
		if (!SetupVertex(bsdf, hit.meshIndex, wavelength, &vertices[count])) {
			result->failure = FAIL_VERTEX_SETUP;
			return false;
		}
		++count;
		volume.Update(static_cast<BSDFEvent>(SPECULAR | TRANSMIT), bsdf);
		if (!AdvanceGlassTraversal15ts(ray, hit.t))
			break;
	}
	result->vertexCount = count;
	if (!count) {
		result->failure = FAIL_NO_GLASS;
		return false;
	}
	return true;
}

struct NewtonNoProgressSample {
	unsigned vertexCount = 0, iteration = 0, firstSmallInterface = 0;
	unsigned projected = 0, failedProjectionInterface = 0;
	ProjectionOutcome projectionOutcome = PROJECTION_OK;
	bool transmissionValid = false, residualValid = false, accepted = false;
	float wavelength = 0.f, beta = 0.f, initialResidual = 0.f;
	float residualBefore = 0.f, residualAfter = 0.f;
	luxrays::Point receiver, light;
	std::array<float, MAX_VERTICES> projectedDistance{};
	std::array<float, MAX_ITERATIONS> residualHistory{};
};

struct NewtonNoProgressAudit {
	static constexpr unsigned budget = 12;
	std::atomic<unsigned> tickets{0};
	std::array<NewtonNoProgressSample, budget> samples{};
};

inline bool NewtonSolve(luxrays::IntersectionDevice *device, SceneConstRef scene,
		const PathVolumeInfo &pathVolume, const BSDF &receiverBsdf,
		const luxrays::Point &lightPoint, const float time,
		Vertex *vertices, Result *result, const float wavelength,
		NewtonNoProgressAudit *audit, const float threshold = SOLVER_THRESHOLD,
		const bool recordTerminalProjection = true,
		NewtonTerminalProjection *terminalProjection = nullptr, const bool preserveInterfaces = false,
		bool (*prepareVertex)(Vertex &) = nullptr,
		NewtonTerminalTransmission *terminalTransmission = nullptr,
		// 15ss BEGIN optional later projection in the diagnostic replay
		const bool replayLaterProjection = false, const bool allowFaceChange = false,
		const bool probeLaterInterface = true, const bool reuseConstraintWork = false) {
	// 15ss END optional later projection in the diagnostic replay
	using namespace luxrays;
	if (result->vertexCount == 0u) {
		result->failure = FAIL_NO_GLASS;
		return false;
	}
	ChainScratch<Vec2> dx(result->vertexCount);
	ChainScratch<Vertex> tentative(result->vertexCount);
	if (result->vertexCount > MAX_VERTICES) {
		audit = nullptr;
	}
	float beta = .1f;
	bool reduceStep = false;
	bool resolveConstraint = true, constraintCached = false;
	float cachedResidual = 0.f;
	Failure reductionReason = FAIL_NONE;
	ProjectionOutcome projectionFailure = PROJECTION_OK;
	ProjectionDiagnostic projectionDiagnostic;
	unsigned failedInterface = 0u;
	if (audit && audit->tickets.load(std::memory_order_relaxed) >= NewtonNoProgressAudit::budget)
		audit = nullptr;
	std::array<float, MAX_ITERATIONS> residualHistory;

	for (unsigned iteration = 0u; iteration < MAX_ITERATIONS; ++iteration) {
		result->iterations = iteration + 1u;
		if (resolveConstraint) {
			if (!constraintCached && !ComputeConstraintDerivatives(result->vertexCount, vertices,
					receiverBsdf.hitPoint.p, lightPoint, prepareVertex != nullptr)) {
				result->failure = FAIL_CONSTRAINT;
				return false;
			}
			const float residual = constraintCached ? cachedResidual : ConstraintResidual(result->vertexCount, vertices);
			constraintCached = false;
			if (iteration == 0u)
				result->initialResidual = residual;
			result->finalResidual = residual;
			if (!std::isfinite(residual)) {
				result->failure = FAIL_CONSTRAINT;
				return false;
			}
			if (residual < threshold) {
				result->converged = true;
				return true;
			}
			if (!SolveConstraintSystem(result->vertexCount, vertices, dx.data())) {
				result->failure = FAIL_MATRIX;
				return false;
			}
		}

		if (audit)
			residualHistory[iteration] = result->finalResidual;
		NewtonNoProgressSample *sample = nullptr;
		bool smallStep = false;
		for (unsigned i = 0u; i < result->vertexCount; ++i) {
			const Vertex &v = vertices[i];
			Point tentativePoint = v.p - beta *
				(dx[i].x * v.dpdu + dx[i].y * v.dpdv);
			if (i == 0u) {
				const Vector outgoing = tentativePoint - receiverBsdf.hitPoint.p;
				if (Dot(receiverBsdf.hitPoint.geometryN, outgoing) <= 0.f)
					tentativePoint = v.p + beta *
						(dx[i].x * v.dpdu + dx[i].y * v.dpdv);
			}
			const Point origin = (i == 0u) ? receiverBsdf.hitPoint.p : vertices[i - 1u].p;
			const Vertex *previous = i ? &vertices[i - 1u] : nullptr;
			const auto outcome = ProjectVertex(device, scene, pathVolume, origin,
				tentativePoint, v, time, wavelength, &tentative[i],
				(!reuseConstraintWork || ((terminalProjection || recordTerminalProjection) &&
					beta * .5f < MINIMUM_STEP_SIZE)) ? &projectionDiagnostic : nullptr, false, previous);
			if (outcome != PROJECTION_OK) {
				if (terminalProjection && beta * .5f < MINIMUM_STEP_SIZE)
					*terminalProjection = {outcome, projectionDiagnostic.planePosition,
						i + 1u, v.meshIndex, v.triangleIndex, beta, origin, tentativePoint, v.p, v.ng};
				reduceStep = true;
				reductionReason = FAIL_PROJECTION;
				projectionFailure = outcome;
				failedInterface = i;
				break;
			}
			if (prepareVertex && !prepareVertex(tentative[i])) {
				reduceStep = true;
				reductionReason = FAIL_VERTEX_SETUP;
				failedInterface = i;
				break;
			}
			// 15ss BEGIN try the later face only during the diagnostic replay
			if (replayLaterProjection && preserveInterfaces && Dot(tentative[i].ng, v.ng) < 1.f - 1e-5f) {
				Vertex matching;
				if (ProjectVertex(device, scene, pathVolume, origin, tentativePoint,
						v, time, wavelength, &matching, nullptr, true, previous) == PROJECTION_OK &&
						(!prepareVertex || prepareVertex(matching)))
					tentative[i] = matching;
			}
			// 15ss END try the later face only during the diagnostic replay
			if (preserveInterfaces &&
					(tentative[i].materialHitPoint.intoObject != v.materialHitPoint.intoObject ||
						(!allowFaceChange && Dot(tentative[i].ng, v.ng) < 1.f - 1e-5f))) {
				reduceStep = true;
				reductionReason = FAIL_TRANSMISSION;
				// 15sq BEGIN distinguish the side and plane checks
				if (terminalTransmission && beta * .5f < MINIMUM_STEP_SIZE) {
					const bool changesSide = tentative[i].materialHitPoint.intoObject != v.materialHitPoint.intoObject;
					const bool changesPlane = Dot(tentative[i].ng, v.ng) < 1.f - 1e-5f;
					*terminalTransmission = {changesSide ?
						(changesPlane ? NEWTON_TRANS_SIDE_AND_PLANE : NEWTON_TRANS_SIDE) :
						NEWTON_TRANS_PLANE, i};
					terminalTransmission->expectedMesh = v.meshIndex;
					terminalTransmission->hitMesh = tentative[i].meshIndex;
					terminalTransmission->expectedTriangle = v.triangleIndex;
					terminalTransmission->hitTriangle = tentative[i].triangleIndex;
					terminalTransmission->expectedNormal = v.ng;
					terminalTransmission->hitNormal = tentative[i].ng;
					// 15sr BEGIN probe the same ray segment after a normal mismatch
					if (changesPlane && probeLaterInterface) {
						Vertex matching;
						auto &status = terminalTransmission->laterProjection;
						status = ProjectVertex(device, scene, pathVolume, origin, tentativePoint,
							v, time, wavelength, &matching, nullptr, true, previous);
						if (status == PROJECTION_OK && prepareVertex && !prepareVertex(matching))
							status = PROJECTION_VERTEX_SETUP;
					}
					// 15sr END probe the same ray segment after a normal mismatch
				}
				// 15sq END distinguish the side and plane checks
				failedInterface = i;
				break;
			}
			if (!smallStep && (tentative[i].p - v.p).Length() < MIN_PROGRESS_DISTANCE) {
				smallStep = true;
				const unsigned slot = audit ? audit->tickets.fetch_add(1u, std::memory_order_relaxed) :
					NewtonNoProgressAudit::budget;
				if (slot >= NewtonNoProgressAudit::budget)
					continue;
				sample = &audit->samples[slot];
				*sample = {};
				sample->vertexCount = result->vertexCount;
				sample->iteration = iteration + 1u;
				sample->firstSmallInterface = i + 1u;
				sample->wavelength = wavelength;
				sample->beta = beta;
				sample->initialResidual = result->initialResidual;
				sample->residualBefore = result->finalResidual;
				sample->receiver = receiverBsdf.hitPoint.p;
				sample->light = lightPoint;
				for (unsigned j = 0; j <= iteration; ++j)
					sample->residualHistory[j] = residualHistory[j];
			}
		}

		if (sample) {
			sample->projected = reduceStep ? failedInterface : result->vertexCount;
			if (reduceStep) {
				sample->projectionOutcome = projectionFailure;
				sample->failedProjectionInterface = failedInterface + 1u;
			}
			for (unsigned i = 0; i < sample->projected; ++i)
				sample->projectedDistance[i] = (tentative[i].p - vertices[i].p).Length();
		}

		if (!reduceStep) {
			for (unsigned i = 0u; i < result->vertexCount; ++i) {
				const Vertex &v = tentative[i];
				const Vector wi = ((i == 0u) ? receiverBsdf.hitPoint.p :
					tentative[i - 1u].p) - v.p;
				const Vector wo = ((i + 1u == result->vertexCount) ? lightPoint :
					tentative[i + 1u].p) - v.p;
				if (Dot(v.n, wi) * Dot(v.n, wo) >= 0.f) {
					reduceStep = true;
					reductionReason = FAIL_TRANSMISSION;
					// 15sq BEGIN distinguish geometric and shading hemispheres
					if (terminalTransmission && beta * .5f < MINIMUM_STEP_SIZE)
						*terminalTransmission = {Dot(v.ng, wi) * Dot(v.ng, wo) >= 0.f ?
							NEWTON_TRANS_GEOMETRIC_HEMISPHERE : NEWTON_TRANS_SHADING_HEMISPHERE, i};
					// 15sq END distinguish geometric and shading hemispheres
					break;
				}
			}
		}

		if (sample)
			sample->transmissionValid = !reduceStep;
		if (smallStep && !reduceStep) {
			// One nearly stationary interface can coexist with a productive
			// coupled Newton step. Check the complete projected chain.
			float trialResidual = 0.f;
			bool residualValid = ComputeConstraintDerivatives(result->vertexCount, tentative.data(),
				receiverBsdf.hitPoint.p, lightPoint, prepareVertex != nullptr);
			if (residualValid) {
				trialResidual = ConstraintResidual(result->vertexCount, tentative.data());
				residualValid = std::isfinite(trialResidual);
			}
			const bool improved = residualValid && trialResidual < result->finalResidual;
			// The accepted candidate already has the same derivatives the next iteration needs.
			if (reuseConstraintWork && improved) {
				constraintCached = true;
				cachedResidual = trialResidual;
			}
			if (sample) {
				sample->residualAfter = trialResidual;
				sample->residualValid = residualValid;
				sample->accepted = improved;
			}
			if (!improved) {
				reduceStep = true;
				reductionReason = FAIL_PROGRESS;
			}
		}

		if (reduceStep) {
			reduceStep = false;
			resolveConstraint = false;
			beta *= .5f;
			result->minimumBeta = luxrays::Min(result->minimumBeta, beta);
			if (beta < MINIMUM_STEP_SIZE) {
				// 15tt: allow the FP32 floor only after a stalled SMS transmission solve.
				if (preserveInterfaces && reductionReason == FAIL_PROGRESS && result->finalResidual < SOLVER_THRESHOLD &&
						GlassResidualAtRoundoff15tt(result->vertexCount, vertices, receiverBsdf.hitPoint.p,
							lightPoint, threshold, prepareVertex != nullptr)) {
					result->converged = true;
					return true;
				}
				result->failure = (reductionReason == FAIL_NONE) ?
					FAIL_STEP_SIZE : reductionReason;
				// Count the terminal cause once, after the last retry.
				if (recordTerminalProjection && result->vertexCount <= MAX_VERTICES &&
						result->failure == FAIL_PROJECTION) {
					terminalProjectionCounters[result->vertexCount - 1u][failedInterface]
						[projectionFailure].fetch_add(1ull, std::memory_order_relaxed);
					if (projectionFailure == PROJECTION_RAY_MISS)
						terminalRayMissPlaneCounters[result->vertexCount - 1u][failedInterface]
							[projectionDiagnostic.planePosition].fetch_add(1ull,
								std::memory_order_relaxed);
				}
				return false;
			}
			continue;
		}

		for (unsigned i = 0u; i < result->vertexCount; ++i)
			vertices[i] = tentative[i];
		resolveConstraint = true;
		reductionReason = FAIL_NONE;
		beta = luxrays::Min(1.f, 2.f * beta);
	}

	result->failure = FAIL_ITERATIONS;
	return false;
}

inline bool Run(luxrays::IntersectionDevice *device, SceneConstRef scene,
		const PathVolumeInfo &pathVolume, const BSDF &receiverBsdf,
		const SphereLight &sphereLight,
		const luxrays::Ray &seedRay, const luxrays::Point &lightPoint, const luxrays::Vector &lightNormal,
		const float lightCos, const float directPdfA,
		const bool lightSurfaceValid, const float waveLength,
		const float selectionSample, const float directPdfW,
		const float lightPickPdf, const luxrays::Spectrum &lightRadiance,
		const unsigned replayMaxDepth, ActiveResult *activeResult,
		NewtonNoProgressAudit *noProgressAudit = nullptr,
		const luxrays::Ray *primaryCameraRay = nullptr, const unsigned vertexBudget = MAX_VERTICES,
		bool (*prepareTransferVertex)(Vertex &) = nullptr) {
	using namespace luxrays;
	if (activeResult)
		*activeResult = ActiveResult();
	counters[CNT_ELIGIBLE].fetch_add(1ull, std::memory_order_relaxed);
	candidateTickets.fetch_add(1ull, std::memory_order_relaxed);
	if (!std::isfinite(selectionSample) || selectionSample < 0.f ||
			selectionSample >= ACTIVE_SELECTION_PROBABILITY) {
		counters[CNT_BUDGET_SKIPPED].fetch_add(1ull, std::memory_order_relaxed);
		return false;
	}
	counters[CNT_BUDGET_ACCEPTED].fetch_add(1ull, std::memory_order_relaxed);
	if (pathVolume.HasCurrentVolume() || pathVolume.GetListSize() != 0u) {
		activeCounters.outcomes[ACTIVE_REJECT_VOLUME].fetch_add(1ull,
			std::memory_order_relaxed);
		return false;
	}

	// Isolate the worker's spectral cursor while evaluating diagnostic hits.
	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	Result result;
	ChainScratch<Vertex> vertices(vertexBudget);
	if (!BuildSeed(device, scene, pathVolume, seedRay, waveLength, vertices.data(), &result, vertexBudget)) {
		RecordFailure(result.failure);
		activeCounters.outcomes[ACTIVE_REJECT_SOLVER].fetch_add(1ull,
			std::memory_order_relaxed);
		return false;
	}
	counters[CNT_SEED_OK].fetch_add(1ull, std::memory_order_relaxed);
	if (result.vertexCount >= 1u && result.vertexCount <= MAX_VERTICES)
		counters[CNT_SEED_VERTICES_1 + result.vertexCount - 1u].fetch_add(
			1ull, std::memory_order_relaxed);
	counters[CNT_SOLVER_RUN].fetch_add(1ull, std::memory_order_relaxed);

	NewtonSolve(device, scene, pathVolume, receiverBsdf, lightPoint, seedRay.time,
		vertices.data(), &result, waveLength, noProgressAudit);
	if (activeResult) {
		activeResult->solverConverged = result.converged;
		activeResult->solverNoProgress = result.failure == FAIL_PROGRESS;
	}
	bool activeContributed = false;
	if (result.converged) {
		float dx1DxLight = 0.f;
		float dhDx = 0.f;
		float rawGeometry = 0.f;
		// Keep the solved positions and the transport audit. Rebuild the derivative
		// in the triangle chart so that normal changes follow the actual mesh.
		const Point &receiver = receiverBsdf.hitPoint.p;
		ChainScratch<Vertex> transferVertices(prepareTransferVertex ? result.vertexCount : 0u);
		bool geometricChart = false;
		if (prepareTransferVertex) {
			auto *first = transferVertices.data();
			std::copy_n(vertices.data(), result.vertexCount, first);
			geometricChart = std::all_of(first, first + result.vertexCount, prepareTransferVertex) &&
				ComputeConstraintDerivatives(result.vertexCount, first, receiver, lightPoint, true);
			(geometricChart ? geometricTransferCount : legacyTransferCount).fetch_add(1, std::memory_order_relaxed);
		}
		const TransferOutcome outcome = ComputeTransferDiagnostics(result.vertexCount,
			geometricChart ? transferVertices.data() : vertices.data(), receiver, lightPoint, lightNormal,
			lightSurfaceValid, &dx1DxLight, &dhDx, &rawGeometry, geometricChart);
		RecordTransferDiagnostics(result.vertexCount, outcome, dx1DxLight, dhDx,
			rawGeometry);
		Spectrum glassTransmission;
		if (activeResult && result.vertexCount > MAX_VERTICES)
			activeResult->extendedGlassInterfaces.resize(result.vertexCount);
		const bool solutionValid = AuditSolutionPath(device, result.vertexCount,
			vertices.data(), receiverBsdf.hitPoint.p, lightPoint, waveLength,
			seedRay.time, &glassTransmission,
			activeResult && result.vertexCount <= MAX_VERTICES ? &activeResult->glassInterfaces : nullptr,
			true, nullptr, activeResult && result.vertexCount > MAX_VERTICES ?
				activeResult->extendedGlassInterfaces.data() : nullptr);
		if (outcome != TRANSFER_OK)
			activeCounters.outcomes[ACTIVE_REJECT_TRANSFER].fetch_add(1ull,
				std::memory_order_relaxed);
		else if (!solutionValid)
			activeCounters.outcomes[ACTIVE_REJECT_SOLUTION].fetch_add(1ull,
				std::memory_order_relaxed);
		else {
			Vector receiverDirection = vertices[0].p - receiverBsdf.hitPoint.p;
			const float receiverDistance = receiverDirection.Length();
			if (!std::isfinite(receiverDistance) || receiverDistance < MIN_DISTANCE) {
				activeCounters.outcomes[ACTIVE_REJECT_RECEIVER].fetch_add(1ull,
					std::memory_order_relaxed);
			} else {
				receiverDirection /= receiverDistance;
				BSDFEvent receiverEvent = NONE;
				float receiverPdfW = 0.f;
				const Spectrum receiverEval = receiverBsdf.Evaluate(receiverDirection,
					&receiverEvent, &receiverPdfW);
				// DirectLightSampling converted the density using the same sphere
				// intersection that supplied this seed endpoint and its normal.
				const float lightDistance = seedRay.maxt;
				const float lightPdf = directPdfA * lightPickPdf;
				if (receiverEval.Black() || receiverEval.IsNaN() || receiverEval.IsInf() ||
						receiverEval.IsNeg() || !std::isfinite(receiverPdfW) || receiverPdfW < 0.f)
					activeCounters.outcomes[ACTIVE_REJECT_RECEIVER].fetch_add(1ull,
						std::memory_order_relaxed);
				else if (!std::isfinite(lightPdf) || lightPdf <= 0.f ||
						!std::isfinite(rawGeometry) || rawGeometry <= 0.f)
					activeCounters.outcomes[ACTIVE_REJECT_PDF].fetch_add(1ull,
						std::memory_order_relaxed);
				else {
					const float estimatorFactor = rawGeometry *
						ACTIVE_SELECTION_COMPENSATION / lightPdf;
					const Spectrum incomingRadiance = receiverEval * glassTransmission *
						lightRadiance * estimatorFactor;
					if (!std::isfinite(estimatorFactor) || estimatorFactor <= 0.f ||
							incomingRadiance.Black() || incomingRadiance.IsNaN() ||
							incomingRadiance.IsInf() || incomingRadiance.IsNeg())
						activeCounters.outcomes[ACTIVE_REJECT_NON_FINITE].fetch_add(1ull,
							std::memory_order_relaxed);
					else {
						activeCounters.outcomes[ACTIVE_CONTRIBUTED].fetch_add(1ull,
							std::memory_order_relaxed);
						activeCounters.geometryFactor[ClassifyValue(rawGeometry)].fetch_add(
							1ull, std::memory_order_relaxed);
						activeCounters.estimatorFactor[ClassifyValue(estimatorFactor)].fetch_add(
							1ull, std::memory_order_relaxed);
						activeContributed = true;
						if (activeResult) {
							const float mneeEquivalentPdfW = lightPdf / rawGeometry;
							const float mneeOverReceiverPdfRatio =
								(receiverPdfW > 0.f) ?
									mneeEquivalentPdfW / receiverPdfW : 0.f;
							const double mneePdf2 =
								static_cast<double>(mneeEquivalentPdfW) *
								static_cast<double>(mneeEquivalentPdfW);
							const double receiverPdf2 =
								static_cast<double>(receiverPdfW) *
								static_cast<double>(receiverPdfW);
							const double powerDenominator = mneePdf2 + receiverPdf2;
							activeResult->incomingRadiance = incomingRadiance;
							activeResult->receiverEval = receiverEval;
							activeResult->receiverDirection = receiverDirection;
							activeResult->glassTransmission = glassTransmission;
							activeResult->receiverEvent = receiverEvent;
							activeResult->geometryFactor = rawGeometry;
							activeResult->geometricTransfer = geometricChart;
							activeResult->estimatorFactor = estimatorFactor;
							activeResult->dx1DxLight = dx1DxLight;
							activeResult->dhDx = dhDx;
							activeResult->directPdfW = directPdfW;
							activeResult->directPdfA = directPdfA;
							// The reverse light path leaves the sphere towards the last
							// solved glass vertex, not along the original seed ray.
							const auto lightToGlass = vertices[result.vertexCount - 1u].p - lightPoint;
							const float edgeLength = lightToGlass.Length();
							activeResult->solvedEmissionCos =
								(std::isfinite(edgeLength) && edgeLength > 0.f) ?
									luxrays::Dot(lightNormal, lightToGlass / edgeLength) : 0.f;
							if (result.vertexCount <= MAX_VERTICES && result.vertexCount < replayMaxDepth &&
									!receiverBsdf.IsVolume() && !receiverBsdf.IsDelta() &&
									(receiverEvent & REFLECT) && !(receiverEvent & TRANSMIT) &&
									std::isfinite(activeResult->solvedEmissionCos) &&
									activeResult->solvedEmissionCos > 0.f) {
								auto &replay = ltReplayCounters[result.vertexCount - 1u];
								if (ClaimLTReplaySlot(replay.started, LT_REPLAY_BUDGET)) {
									LTReplayGeometry geometry;
									std::array<float, MAX_VERTICES> nativeMass{};
									const auto outcome = ReplayLightChain(device, scene, result.vertexCount,
										vertices.data(), receiverBsdf, lightPoint, waveLength, seedRay.time,
										nativeMass, geometry);
									if (outcome == LT_REPLAY_MATCH) {
										const auto &hit = receiverBsdf.hitPoint;
										const float emitPickMass = scene.GetLightSources().GetEmitLightStrategy()
											.SampleLightPdf(sphereLight, hit.p, hit.geometryN, receiverBsdf.IsVolume());
										const bool auditJacobian = ClaimLTReplaySlot(replay.jacobianStarted,
											LT_JACOBIAN_BUDGET);
										LTJacobianResult jacobian;
										LTReplayProbe failedProbe;
										if (auditJacobian)
											jacobian = AuditLTReplayJacobian(device, scene, result.vertexCount,
												vertices.data(), receiverBsdf, lightPoint, lightNormal,
												waveLength, seedRay.time, geometry, false, 1.f, &failedProbe);
										if (auditJacobian && result.vertexCount == 2u) {
											auto *reference = RecordLTSlabReference(replay, geometry,
												lightPoint, vertices[1].p, waveLength, jacobian, primaryCameraRay != nullptr);
											if (reference) {
												RecordLTSlabCameraDensity(*reference, scene, receiverBsdf, primaryCameraRay);
												reference->emitPickMass = emitPickMass;
												const double radius = sphereLight.radius;
												reference->emitPositionPdfA = static_cast<double>(INV_PI) / (4. * radius * radius);
												reference->emitDirectionPdfW = activeResult->solvedEmissionCos * static_cast<double>(INV_PI);
												reference->lightChainMass = static_cast<double>(nativeMass[0]) * nativeMass[1];
												reference->mneePickMass = lightPickPdf;
												reference->mneeEndpointPdfGivenLightA = directPdfA;
												reference->mneeSelectionMass = ACTIVE_SELECTION_PROBABILITY;
												reference->eyeGeometry = rawGeometry;
												reference->solvedEmissionCos = activeResult->solvedEmissionCos;
												reference->eyeEstimatorFactor = estimatorFactor;
												reference->eyeReceiverRgb = receiverEval;
												reference->eyeLightRgb = lightRadiance;
												reference->eyeIncomingRgb = incomingRadiance;
												for (unsigned k = 0; k < reference->eyeGlassInterfaces.size(); ++k)
													reference->eyeGlassInterfaces[k] = activeResult->glassInterfaces[k];
												RecordLTSlabInterfaceOptics(*reference, geometry, nativeMass);
												for (unsigned j = 0; j < LTSlabReference::sweepScales.size(); ++j) {
													const float scale = LTSlabReference::sweepScales[j];
													reference->floatSweep[j] = scale == 1.f ? jacobian :
														AuditLTReplayJacobian(device, scene, result.vertexCount,
															vertices.data(), receiverBsdf, lightPoint, lightNormal,
															waveLength, seedRay.time, geometry, false, scale);
													reference->doubleSweep[j] = LTSlabDoubleDifference(*reference,
														.5 * scale * LT_JACOBIAN_STEP);
												}
											}
										}
										if (auditJacobian && result.vertexCount == 2u * LTThreeSlabReference::plateCount)
											RecordLTThreeSlabReference(replay, geometry, lightPoint,
												vertices[result.vertexCount - 1u].p, waveLength, jacobian,
												*activeResult, lightPickPdf, lightRadiance);
										const bool retryEdge = auditJacobian &&
											jacobian.status == LT_JACOBIAN_PROBE_FAILED &&
											jacobian.failedProbeReason == LT_REPLAY_TRIANGLE_CHANGED;
										LTJacobianResult edgeRetry;
										LTReplayProbe failedEdgeProbe;
										if (retryEdge)
											edgeRetry = AuditLTReplayJacobian(device, scene, result.vertexCount,
												vertices.data(), receiverBsdf, lightPoint, lightNormal,
												waveLength, seedRay.time, geometry, true, 1.f, &failedEdgeProbe);
										if (auditJacobian)
											RecordLTJacobianFailureDetail(replay, device, scene, result.vertexCount,
												vertices.data(), receiverBsdf, lightPoint, lightNormal, waveLength,
												seedRay.time, geometry, jacobian, failedProbe, false);
										if (retryEdge)
											RecordLTJacobianFailureDetail(replay, device, scene, result.vertexCount,
												vertices.data(), receiverBsdf, lightPoint, lightNormal, waveLength,
												seedRay.time, geometry, edgeRetry, failedEdgeProbe, true);
										RecordLTReplayPdfs(replay, result.vertexCount, emitPickMass,
											sphereLight.radius, activeResult->solvedEmissionCos,
											static_cast<double>(lightPdf) * ACTIVE_SELECTION_PROBABILITY,
											nativeMass, auditJacobian ? &jacobian : nullptr,
											retryEdge ? &edgeRetry : nullptr);
									}
									replay.outcomes[outcome].fetch_add(1u, std::memory_order_relaxed);
								}
							}
							activeResult->lightCos = lightCos;
							activeResult->lightDistance = lightDistance;
							activeResult->lightPickPdf = lightPickPdf;
							activeResult->lightPdfA = lightPdf;
							activeResult->receiverPdfW = receiverPdfW;
							activeResult->mneeEquivalentPdfW = mneeEquivalentPdfW;
							activeResult->mneeOverReceiverPdfRatio = mneeOverReceiverPdfRatio;
							activeResult->provisionalPowerMISWeight =
								powerDenominator > 0. ?
									static_cast<float>(mneePdf2 / powerDenominator) : 0.f;
							activeResult->receiverEvalY = receiverEval.Y();
							activeResult->glassTransmissionY = glassTransmission.Y();
							activeResult->lightRadianceY = lightRadiance.Y();
							activeResult->incomingRadianceY = incomingRadiance.Y();
							activeResult->vertexCount = result.vertexCount;
						}
					}
				}
			}
		}
	}
	else
		activeCounters.outcomes[ACTIVE_REJECT_SOLVER].fetch_add(1ull,
			std::memory_order_relaxed);
	counters[CNT_TOTAL_ITERATIONS].fetch_add(result.iterations, std::memory_order_relaxed);
	unsigned observedMax = maxIterations.load(std::memory_order_relaxed);
	while (observedMax < result.iterations && !maxIterations.compare_exchange_weak(
			observedMax, result.iterations, std::memory_order_relaxed)) { }
	if (std::isfinite(result.finalResidual) && result.finalResidual >= 0.f) {
		const double scaled = luxrays::Min(1.e12, static_cast<double>(result.finalResidual) * 1.e9);
		finalResidualNanoSum.fetch_add(static_cast<unsigned long long>(scaled),
			std::memory_order_relaxed);
	}
	RecordSolverOutcome(result);
	return activeContributed;
}

inline unsigned long long Count(const Counter counter) {
	return counters[counter].load(std::memory_order_relaxed);
}

} }

#endif // _SLG_MNEE_DIAGNOSTIC15RB_H
