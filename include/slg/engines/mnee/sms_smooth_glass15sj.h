#pragma once

#include <span>

#include "slg/engines/mnee/mnee_diagnostic15rb.h"

namespace slg::sms15sj {

// Use a chart in the actual triangle plane. The interpolated normal field
// is an affine barycentric blend followed by normalization in world space.
inline bool PrepareVertex(mnee15rb::Vertex &vertex) {
	using namespace luxrays;
	const auto &hit = vertex.materialHitPoint;
	const ExtMesh &mesh = *hit.mesh;
	if (!mesh.HasNormals()) {
		vertex.dndu = Vector();
		vertex.dndv = Vector();
		return true;
	}

	const ExtTriangleMesh *base;
	switch (mesh.GetType()) {
		case TYPE_EXT_TRIANGLE:
			base = &static_cast<const ExtTriangleMesh &>(mesh);
			break;
		case TYPE_EXT_TRIANGLE_INSTANCE:
			base = &static_cast<const ExtInstanceTriangleMesh &>(mesh).GetExtTriangleMesh();
			break;
		case TYPE_EXT_TRIANGLE_MOTION:
			base = &static_cast<const ExtMotionTriangleMesh &>(mesh).GetExtTriangleMesh();
			break;
		default:
			return false;
	}
	const auto triangle = mesh.GetTriangles()[hit.triangleIndex];
	const Point p0 = mesh.GetVertex(hit.localToWorld, triangle.v[0]);
	const Vector e1 = mesh.GetVertex(hit.localToWorld, triangle.v[1]) - p0;
	const Vector e2 = mesh.GetVertex(hit.localToWorld, triangle.v[2]) - p0;
	const Vector area = Cross(e1, e2);
	const float areaSquared = area.LengthSquared();
	if (!(areaSquared > 0.f) || !std::isfinite(areaSquared))
		return false;
	const Vector gradB1 = Cross(e2, area) / areaSquared;
	const Vector gradB2 = Cross(area, e1) / areaSquared;

	const auto normal = [&](const unsigned i) {
		const Normal n = base->GetShadeNormal(Transform::TRANS_IDENTITY, hit.triangleIndex, i);
		if (base == &mesh)
			return Vector(n);
		const float sign = hit.localToWorld.SwapsHandedness() ? -1.f : 1.f;
		return sign * Vector(hit.localToWorld * n);
	};
	const Vector n0 = normal(0);
	const Vector dn1 = normal(1) - n0;
	const Vector dn2 = normal(2) - n0;
	const Vector field = n0 + hit.triangleBariCoord1 * dn1 + hit.triangleBariCoord2 * dn2;
	const float fieldLength = field.Length();
	if (!(fieldLength > 0.f) || !std::isfinite(fieldLength) ||
			!((field / fieldLength - vertex.n).LengthSquared() <= 1e-10f))
		return false;
	const auto derivative = [&](const Vector &direction) {
		const Vector dn = Dot(gradB1, direction) * dn1 + Dot(gradB2, direction) * dn2;
		return (dn - Dot(dn, vertex.n) * vertex.n) / fieldLength;
	};
	vertex.dndu = derivative(vertex.dpdu);
	vertex.dndv = derivative(vertex.dpdv);
	return mnee15rb::Finite(vertex.dndu) && mnee15rb::Finite(vertex.dndv);
}

inline bool ValidTransmissionSides(const std::span<const mnee15rb::Vertex> vertices,
		const luxrays::Point &receiver, const luxrays::Point &endpoint) {
	using namespace luxrays;
	for (unsigned i = 0u; i < vertices.size(); ++i) {
		const auto &vertex = vertices[i];
		const Vector wi = (i == 0 ? receiver : vertices[i - 1].p) - vertex.p;
		const Vector wo = (i + 1 == vertices.size() ? endpoint : vertices[i + 1].p) - vertex.p;
		const float side = vertex.materialHitPoint.intoObject ? 1.f : -1.f;
		if (!(side * Dot(wi, vertex.ng) > 0.f && side * Dot(wi, vertex.n) > 0.f &&
				side * Dot(wo, vertex.ng) < 0.f && side * Dot(wo, vertex.n) < 0.f))
			return false;
	}
	return true;
}

} // namespace slg::sms15sj
