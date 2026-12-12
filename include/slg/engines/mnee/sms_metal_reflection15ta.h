#pragma once

#include "slg/engines/mnee/sms_smooth_glass15sj.h"
#include "slg/lights/pointlight.h"
#include "slg/materials/metal2.h"

namespace slg::sms15ta {

using namespace luxrays;
using mnee15rb::Vec2;
using mnee15rb::Mat2;

inline constexpr float slopeTolerance = 1e-6f;

// One deterministic seed per reflector and endpoint pair. Replaying that
// seed gives a density on its branch without assuming all roots are sampled.
struct Connection {
	BSDF bsdf;
	RayHit hit;
	Vec2 slope;
	Mat2 derivative;
	Vector du, dv;
	float roughness = 0.f;
};

inline bool EligibleObject(const SceneObject &object) {
	const auto &material = object.GetMaterial();
	return material.GetType() == METAL2 && !material.GetBumpTexture() &&
		object.GetExtMesh().GetBevelRadius() == 0.f;
}

inline bool Trace(IntersectionDevice *device, SceneConstRef scene, const BSDF &receiver,
		const Point &target, const float time, const unsigned mesh, Connection &connection) {
	const Vector direction = target - receiver.hitPoint.p;
	if (!(direction.LengthSquared() > 0.f))
		return false;
	const Vector sampleDir = Normalize(direction);
	Ray ray(receiver.GetRayOrigin(sampleDir), sampleDir, 0.f,
		std::numeric_limits<float>::infinity(), time);
	const float mint = ray.mint;
	PathVolumeInfo volume;
	Spectrum throughput;
	return scene.Intersect(device, EYE_RAY | INDIRECT_RAY, &volume, .5f,
		&ray, &connection.hit, &connection.bsdf, &throughput, nullptr, nullptr) &&
		connection.hit.meshIndex == mesh &&
		!connection.bsdf.IsVolume() && !connection.bsdf.IsHoldout() &&
		!connection.bsdf.IsShadowCatcher() && !connection.bsdf.hitPoint.throughShadowTransparency &&
		!connection.bsdf.hitPoint.interiorVolume && !connection.bsdf.hitPoint.exteriorVolume &&
		!connection.bsdf.HasBakeMap(COMBINED) && !connection.bsdf.HasBakeMap(LIGHTMAP) &&
		!volume.HasCurrentVolume() && volume.GetListSize() == 0u &&
		ray.mint == mint && throughput == Spectrum(1.f);
}

inline bool Slopes(const Point &receiver, const Point &emitter, const Vector &axis,
		Connection &connection) {
	const auto &hit = connection.bsdf.hitPoint;
	mnee15rb::Vertex vertex{};
	vertex.materialHitPoint = hit;
	const float side = hit.intoObject ? 1.f : -1.f;
	vertex.n = Vector(hit.shadeN);
	vertex.ng = Vector(hit.geometryN);
	CoordinateSystem(vertex.ng, &vertex.dpdu, &vertex.dpdv);
	if (!sms15sj::PrepareVertex(vertex))
		return false;
	connection.du = vertex.dpdu;
	connection.dv = vertex.dpdv;

	const auto &material = static_cast<const Metal2Material &>(connection.bsdf.GetSceneObject().GetMaterial());
	const float u = Clamp(material.GetNu()->GetFloatValue(hit), 1e-9f, 1.f);
	const float v = Clamp(material.GetNv()->GetFloatValue(hit), 1e-9f, 1.f);
	if (u != v || u < 1e-4f || !material.GetFresnel() ||
		material.GetNu()->GetType() != CONST_FLOAT || material.GetNv()->GetType() != CONST_FLOAT)
		return false;
	connection.roughness = u * v;

	const Vector n = side * vertex.n;
	const Vector wi0 = receiver - hit.p, wo0 = emitter - hit.p;
	const float di = wi0.Length(), do_ = wo0.Length();
	if (!(di > mnee15rb::MIN_DISTANCE) || !(do_ > mnee15rb::MIN_DISTANCE))
		return false;
	const Vector wi = wi0 / di, wo = wo0 / do_;
	if (Dot(wi, n) <= 0.f || Dot(wo, n) <= 0.f ||
		side * Dot(wi, vertex.ng) <= 0.f || side * Dot(wo, vertex.ng) <= 0.f)
		return false;
	const Vector sum = wi + wo;
	const float hLength = sum.Length();
	if (!(hLength > 1e-5f))
		return false;
	const Vector h = sum / hLength;
	const Vector x0 = Cross(axis, n);
	const float xLength = x0.Length();
	const float hn = Dot(h, n);
	if (!(xLength > 1e-4f) || !(hn > 1e-5f))
		return false;
	const Vector x = x0 / xLength, y = Cross(n, x);
	connection.slope = Vec2(Dot(h, x) / hn, Dot(h, y) / hn);

	const auto column = [&](const Vector &dp, const Vector &dn) {
		const Vector dSum = (Dot(wi, dp) * wi - dp) / di + (Dot(wo, dp) * wo - dp) / do_;
		const Vector dh = (dSum - Dot(h, dSum) * h) / hLength;
		const Vector dCross = Cross(axis, dn);
		const Vector dx = (dCross - Dot(x, dCross) * x) / xLength;
		const Vector dy = Cross(dn, x) + Cross(n, dx);
		const float dHn = Dot(dh, n) + Dot(h, dn);
		return Vec2((Dot(dh, x) + Dot(h, dx) - connection.slope.x * dHn) / hn,
			(Dot(dh, y) + Dot(h, dy) - connection.slope.y * dHn) / hn);
	};
	const Vec2 a = column(vertex.dpdu, side * vertex.dndu);
	const Vec2 b = column(vertex.dpdv, side * vertex.dndv);
	connection.derivative = Mat2(a.x, b.x, a.y, b.y);
	return std::isfinite(mnee15rb::Determinant(connection.derivative));
}

inline bool Seed(IntersectionDevice *device, SceneConstRef scene, const BSDF &receiver,
		const Point &light, const float time, const unsigned mesh, Connection &connection, Vector &axis) {
	const auto &object = scene.GetObjects().GetSceneObject(mesh);
	if (!Trace(device, scene, receiver, object.GetExtMesh().GetBBox().Center(), time, mesh, connection))
		return false;
	Vector other;
	CoordinateSystem(Vector(connection.bsdf.hitPoint.shadeN), &axis, &other);
	return Slopes(receiver.hitPoint.p, light, axis, connection);
}

inline bool Solve(IntersectionDevice *device, SceneConstRef scene, const BSDF &receiver,
		const Point &light, const float time, const unsigned mesh, const Vector &axis,
		const Vec2 &desired, Connection &connection) {
	for (unsigned iteration = 0; iteration < 16; ++iteration) {
		const Vec2 residual = connection.slope - desired;
		const float norm = residual.x * residual.x + residual.y * residual.y;
		if (norm <= slopeTolerance * slopeTolerance)
			return true;
		// Near focus the entire Jacobian can be small while well conditioned.
		// Test its determinant relative to its entries instead of glass's absolute cutoff.
		const Mat2 &j = connection.derivative;
		const double determinant = static_cast<double>(j.x) * j.w - static_cast<double>(j.y) * j.z;
		const double scale = std::max({fabs(j.x), fabs(j.y), fabs(j.z), fabs(j.w)});
		if (!(fabs(determinant) > 1e-7 * scale * scale))
			return false;
		const float du = (j.w * residual.x - j.y * residual.y) / determinant;
		const float dv = (j.x * residual.y - j.z * residual.x) / determinant;
		const Vector offset = du * connection.du + dv * connection.dv;
		bool progressed = false;
		for (float scale = 1.f; scale >= .03125f; scale *= .5f) {
			Connection candidate;
			if (!Trace(device, scene, receiver, connection.bsdf.hitPoint.p - scale * offset,
					time, mesh, candidate) || !Slopes(receiver.hitPoint.p, light, axis, candidate))
				continue;
			const Vec2 next = candidate.slope - desired;
			if (next.x * next.x + next.y * next.y < norm) {
				connection = candidate;
				progressed = true;
				break;
			}
		}
		if (!progressed)
			return false;
	}
	return false;
}

// Identical branch test for the offset sample and a native Metal2 hit.
inline float PositionTolerance(const Point &point) {
	return 8.f * MachineEpsilon::E(point);
}

inline bool Replays(IntersectionDevice *device, SceneConstRef scene, const BSDF &receiver,
		const Point &light, const float time, const unsigned mesh, const Vector &axis,
		const Connection &actual, Connection seed) {
	if (!Solve(device, scene, receiver, light, time, mesh, axis, actual.slope, seed))
		return false;
	const auto &hit = actual.bsdf.hitPoint;
	const float tolerance = PositionTolerance(hit.p);
	return seed.bsdf.hitPoint.triangleIndex == hit.triangleIndex &&
		(seed.bsdf.hitPoint.p - hit.p).LengthSquared() <= tolerance * tolerance;
}

inline double PdfW(const Point &receiver, const Connection &connection) {
	const Vector direction = receiver - connection.bsdf.hitPoint.p;
	const double distance2 = direction.LengthSquared();
	const double cosine = fabs(Dot(direction, connection.bsdf.hitPoint.geometryN)) / sqrt(distance2);
	const double sx = connection.slope.x, sy = connection.slope.y;
	const double denom = connection.roughness + sx * sx + sy * sy;
	const double slopePdf = connection.roughness / (M_PI * denom * denom);
	const Mat2 &j = connection.derivative;
	const double determinant = fabs(static_cast<double>(j.x) * j.w - static_cast<double>(j.y) * j.z);
	const double adjugateNorm = std::hypot(std::hypot(j.x, j.y), std::hypot(j.z, j.w));
	// At a focal singularity the accepted slope error can correspond to
	// more than one distinguishable hit. Leave those paths to native PATH.
	if (!(determinant * PositionTolerance(connection.bsdf.hitPoint.p) > slopeTolerance * adjugateNorm))
		return 0.;
	const double pdf = slopePdf * determinant * distance2 / cosine;
	return pdf > 0. && std::isfinite(pdf) ? pdf : 0.;
}

inline Point Position(const PointLight &light) {
	float position[3];
	light.GetPreprocessedData(nullptr, position, nullptr);
	return Point(position);
}

} // namespace slg::sms15ta
