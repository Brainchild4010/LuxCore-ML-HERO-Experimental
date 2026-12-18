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

#include <cmath>
#include <algorithm>
#include <limits>

#include "luxrays/core/epsilon.h"
#include "slg/bsdf/bsdf.h"
#include "slg/lights/spherelight.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// SphereLight
//------------------------------------------------------------------------------

SphereLight::SphereLight() : PointLight(), radius(1.f) {
}

SphereLight::~SphereLight() {
}

void SphereLight::Preprocess() {
	PointLight::Preprocess();

	radiusSquared = radius * radius;
	invArea = 1.f / (4.f * M_PI * radiusSquared);
}

namespace {

struct SphereCone {
	double distance, oneMinusCosThetaMax;
};

SphereCone GetSphereCone(const double radius, const Point &center, const Point &receiver) {
	const double x = static_cast<double>(center.x) - receiver.x;
	const double y = static_cast<double>(center.y) - receiver.y;
	const double z = static_cast<double>(center.z) - receiver.z;
	const double distance = std::sqrt(x * x + y * y + z * z);
	if (!(radius > 0. && distance > radius))
		return {distance, 0.};
	const double ratio = radius / distance;
	const double sinThetaMaxSquared = ratio * ratio;
	return {distance, sinThetaMaxSquared / (1. + std::sqrt(1. - sinThetaMaxSquared))};
}

double ConePdf(const SphereCone &cone) {
	return cone.oneMinusCosThetaMax > 0. ? 1. / (2. * M_PI * cone.oneMinusCosThetaMax) : 0.;
}

}

Spectrum SphereLight::EvaluateEmission(const Vector &) const {
    return emittedFactor * invArea * INV_PI;
}

bool SphereLight::IntersectEmission(const Ray &ray, const Point &origin, double &t) const {
    // Use the physical shading point, as in Illuminate. Ray offsets only affect visibility.
    const double x = static_cast<double>(absolutePos.x) - origin.x;
    const double y = static_cast<double>(absolutePos.y) - origin.y;
    const double z = static_cast<double>(absolutePos.z) - origin.z;
    const double dx = ray.d.x, dy = ray.d.y, dz = ray.d.z;
    const double a = dx * dx + dy * dy + dz * dz;
    const double projection = x * dx + y * dy + z * dz;
    const double r2 = static_cast<double>(radius) * radius;
    const double c = x * x + y * y + z * z - r2;
    // The existing sphere emits outward and the direct sampler rejects interior origins.
    if (!(c > 0. && projection > 0.))
        return false;

    const double crossX = y * dz - z * dy;
    const double crossY = z * dx - x * dz;
    const double crossZ = x * dy - y * dx;
    // Avoid subtracting two squared distances to recover a tiny perpendicular distance.
    const double discriminant = r2 * a - (crossX * crossX + crossY * crossY + crossZ * crossZ);
    if (!(discriminant >= 0.))
        return false;
    const double shift = ((static_cast<double>(ray.o.x) - origin.x) * dx +
        (static_cast<double>(ray.o.y) - origin.y) * dy +
        (static_cast<double>(ray.o.z) - origin.z) * dz) / a;
    t = c / (projection + std::sqrt(discriminant)) - shift;
    return t >= ray.mint && t < ray.maxt;
}

double SphereLight::DirectPdfW(const Point &receiver) const {
	return ConePdf(GetSphereCone(radius, absolutePos, receiver));
}

double SphereLight::EmissionPdfWOverCosine() const {
	return invArea * static_cast<double>(INV_PI);
}

Spectrum SphereLight::Emit(SceneConstRef scene,
		const float time, const float u0, const float u1,
		const float u2, const float u3, const float passThroughEvent,
		Ray &ray, float &emissionPdfW,
		float *directPdfA, float *cosThetaAtLight) const {
	const Vector normal = UniformSampleSphere(u0, u1);
	const Point rayOrig = absolutePos + radius * normal;

	// Build a local coordinate system
	Frame localFrame(normal);

	// The concentric disk radius is 1 - 2 * edgeDistance. Recover the
	// cosine from the original samples before the disk coordinates round.
	Vector localDirOut;
	ConcentricSampleDisk(u2, u3, &localDirOut.x, &localDirOut.y);
	const double directionU = u2;
	const double directionV = u3;
	const double edgeDistance = std::min(std::min(directionU, 1. - directionU),
		std::min(directionV, 1. - directionV));
	localDirOut.z = static_cast<float>(2. * sqrt(edgeDistance * (1. - edgeDistance)));
	emissionPdfW = (localDirOut.z * INV_PI) * invArea;

	// The direction expressed relative to global coordinate system
	const Vector rayDir = localFrame.ToWorld(localDirOut);

	if (directPdfA)
		*directPdfA =  invArea;

	if (cosThetaAtLight)
		*cosThetaAtLight = CosTheta(localDirOut);

	ray.Update(rayOrig, rayDir, time);

	return emittedFactor * emissionPdfW;
}

Spectrum SphereLight::Illuminate(SceneConstRef scene, const BSDF &bsdf,
		const float time, const float u0, const float u1, const float passThroughEvent,
		Ray &shadowRay, float &directPdfW, float *emissionPdfW, float *cosThetaAtLight) const {
	return IlluminateWithEndpoint(bsdf, time, u0, u1, shadowRay, directPdfW,
		nullptr, emissionPdfW, cosThetaAtLight);
}

Spectrum SphereLight::IlluminateWithEndpoint(const BSDF &bsdf, const float time,
		const float u0, const float u1, Ray &shadowRay, float &directPdfW,
		DirectSample *sample, float *emissionPdfW, float *cosThetaAtLight) const {
	const Point &receiver = bsdf.hitPoint.p;
	const SphereCone cone = GetSphereCone(radius, absolutePos, receiver);
	const double pdf = ConePdf(cone);
	if (!(pdf > 0.) || pdf > std::numeric_limits<float>::max())
		return Spectrum();

	// Sample 1 - cos(theta) directly. Even when cos(theta) rounds to one,
	// sin(theta) retains the angular extent of the emitter.
	const double delta = cone.oneMinusCosThetaMax * u0;
	const double cosine = 1. - delta;
	const double sineSquared = delta * (2. - delta);
	const double sine = std::sqrt(sineSquared);

	const double x = (static_cast<double>(absolutePos.x) - receiver.x) / cone.distance;
	const double y = (static_cast<double>(absolutePos.y) - receiver.y) / cone.distance;
	const double z = (static_cast<double>(absolutePos.z) - receiver.z) / cone.distance;
	const bool useX = std::abs(x) > std::abs(y);
	const double tangentLength = std::sqrt((useX ? x * x : y * y) + z * z);
	const double tx = useX ? -z / tangentLength : 0.;
	const double ty = useX ? 0. : z / tangentLength;
	const double tz = (useX ? x : -y) / tangentLength;
	const double phi = 2. * M_PI * u1;
	const double cp = std::cos(phi), sp = std::sin(phi);
	const double rx = tx * cp + (y * tz - z * ty) * sp;
	const double ry = ty * cp + (z * tx - x * tz) * sp;
	const double rz = tz * cp + (x * ty - y * tx) * sp;
	const double dx = x * cosine + rx * sine;
	const double dy = y * cosine + ry * sine;
	const double dz = z * cosine + rz * sine;
	const Vector direction(dx, dy, dz);

	// Intersect the sampled ray in cone coordinates. This is the near root
	// with a factored discriminant and a rationalized distance.
	const double lightCos = std::sqrt((1. - u0) *
		(2. - cone.oneMinusCosThetaMax * (1. + u0)) /
		(2. - cone.oneMinusCosThetaMax));
	const double distance = (cone.distance - radius) * (cone.distance + radius) /
		(cone.distance * cosine + radius * lightCos);

	// Offset the visibility ray only. The physical endpoint, normal and
	// density stay those of the proposal at the original shading point.
	const Point origin = bsdf.GetRayOrigin(direction);
	const double offset = (static_cast<double>(origin.x) - receiver.x) * dx +
		(static_cast<double>(origin.y) - receiver.y) * dy +
		(static_cast<double>(origin.z) - receiver.z) * dz;
	const float end = static_cast<float>(distance - offset);
	if (!(end > 0.f) || !std::isfinite(end))
		return Spectrum();
	shadowRay = Ray(origin, direction, 0.f, end, time);

	directPdfW = static_cast<float>(pdf);
	if (emissionPdfW)
		*emissionPdfW = static_cast<float>(EmissionPdfWOverCosine() * lightCos);
	if (cosThetaAtLight)
		*cosThetaAtLight = static_cast<float>(lightCos);

	if (sample) {
		const double axial = -cone.distance * sineSquared - radius * lightCos * cosine;
		const double radial = distance * sine;
		const double nx = (axial * x + radial * rx) / radius;
		const double ny = (axial * y + radial * ry) / radius;
		const double nz = (axial * z + radial * rz) / radius;
		sample->point = Point(absolutePos.x + radius * nx, absolutePos.y + radius * ny,
			absolutePos.z + radius * nz);
		sample->normal = Vector(nx, ny, nz);
		sample->distance = static_cast<float>(distance);
		sample->cosine = static_cast<float>(lightCos);
		sample->pdfA = pdf * lightCos / (distance * distance);
	}

	return emittedFactor * invArea * INV_PI;
}

PropertiesUPtr SphereLight::ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const {
	const string prefix = "scene.lights." + GetName();
	PropertiesUPtr props = PointLight::ToProperties(imgMapCache, useRealFileName);

	props->Set(Property(prefix + ".type")("sphere"));
	props->Set(Property(prefix + ".radius")(radius));
    if (pathMISEnabled)
        props->Set(Property(prefix + ".mis.enable")(true));

	return props;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
