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

#ifndef _SLG_SPHERELIGHT_H
#define	_SLG_SPHERELIGHT_H

#include "luxrays/core/geometry/ray.h"

#include "slg/lights/pointlight.h"

namespace slg {

//------------------------------------------------------------------------------
// SphereLight implementation
//------------------------------------------------------------------------------

class SphereLight : public PointLight {
public:
	SphereLight();
	virtual ~SphereLight();

	virtual void Preprocess();

	virtual LightSourceType GetType() const { return TYPE_SPHERE; }

	virtual luxrays::Spectrum Emit(SceneConstRef scene,
		const float time, const float u0, const float u1,
		const float u2, const float u3, const float passThroughEvent,
		luxrays::Ray &ray, float &emissionPdfW,
		float *directPdfA = NULL, float *cosThetaAtLight = NULL) const;

    virtual luxrays::Spectrum Illuminate(SceneConstRef scene, const BSDF &bsdf,
		const float time, const float u0, const float u1, const float passThroughEvent,
        luxrays::Ray &shadowRay, float &directPdfW,
		float *emissionPdfW = NULL, float *cosThetaAtLight = NULL) const;

	virtual luxrays::PropertiesUPtr ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const;

	struct DirectSample {
		luxrays::Point point;
		luxrays::Vector normal;
		float distance, cosine;
		double pdfA;
	};

	luxrays::Spectrum IlluminateWithEndpoint(const BSDF &bsdf,
		float time, float u0, float u1, luxrays::Ray &shadowRay, float &directPdfW,
		DirectSample *sample, float *emissionPdfW = nullptr, float *cosThetaAtLight = nullptr) const;

    bool pathMISEnabled = false;
    bool HasPathMIS() const { return pathMISEnabled && radius > 0.f; }

    bool IntersectEmission(const luxrays::Ray &ray, const luxrays::Point &origin, double &t) const;
    virtual luxrays::Spectrum EvaluateEmission(const luxrays::Vector &outgoing) const;
	double DirectPdfW(const luxrays::Point &receiver) const;
	double EmissionPdfWOverCosine() const;

	float radius;

protected:

	float radiusSquared, invArea;
};

}

#endif	/* _SLG_SPHERELIGHT_H */
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
