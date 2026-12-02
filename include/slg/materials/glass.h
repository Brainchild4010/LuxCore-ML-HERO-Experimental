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

#ifndef _SLG_GLASSMAT_H
#define	_SLG_GLASSMAT_H

#include "slg/materials/material.h"
#include "slg/engines/mlhero_glass_reverse15kt.h"

namespace slg {

//------------------------------------------------------------------------------
// Glass dispersion models
//------------------------------------------------------------------------------

enum GlassDispersionModel {
	GLASS_DISPERSION_CAUCHY = 0,
	GLASS_DISPERSION_SELLMEIER = 1
};

enum GlassSellmeierPreset {
	GLASS_SELLMEIER_N_BK7 = 0,
	GLASS_SELLMEIER_FUSED_SILICA = 1,
	GLASS_SELLMEIER_SF10 = 2,
	GLASS_SELLMEIER_SF11 = 3
};

// ML HERO shared per-thread spectral state
void SetMLHeroEnabled(const bool enabled);
bool GetMLHeroEnabled();

void SetMLDispersionWaveLength(const float waveLength);
void SetMLDispersionWaveLength(const float waveLength, const float sampleWeight);
float GetMLCurrentWaveLength();
void MarkMLDispersionUsed();
// 15lx: isolate a bounded shadow-child Bounce from the worker's production
// spectral TLS. These are a strict single-level pair used only by BIDIR audit.
void PushMLHeroTransportTLS15lx();
void PopMLHeroTransportTLS15lx();

//------------------------------------------------------------------------------
// Glass material
//------------------------------------------------------------------------------

class GlassMaterial : public Material {
public:
	using TexRef = TextureConstPtr;
	GlassMaterial(TexRef frontTransp, TexRef backTransp,
			TexRef emitted, TexRef bump,
			TexRef refl, TexRef trans,
			TexRef exteriorIorFact, TexRef interiorIorFact,
			TexRef B,
			const GlassDispersionModel dispersionModel,
			const GlassSellmeierPreset sellmeierPreset,
			TexRef filmThickness, TexRef filmIor);

	virtual MaterialType GetType() const { return GLASS; }
	virtual BSDFEvent GetEventTypes() const { return SPECULAR | REFLECT | TRANSMIT; };

	virtual bool IsDelta() const { return true; }

	virtual luxrays::Spectrum Evaluate(const HitPoint &hitPoint,
		const luxrays::Vector &localLightDir, const luxrays::Vector &localEyeDir, BSDFEvent *event,
		float *directPdfW = NULL, float *reversePdfW = NULL) const;
	virtual luxrays::Spectrum Sample(const HitPoint &hitPoint,
		const luxrays::Vector &localFixedDir, luxrays::Vector *localSampledDir,
		const float u0, const float u1, const float passThroughEvent,
		float *pdfW, BSDFEvent *event) const;
	virtual void Pdf(const HitPoint &hitPoint,
		const luxrays::Vector &localLightDir, const luxrays::Vector &localEyeDir,
		float *directPdfW, float *reversePdfW) const;

	virtual void AddReferencedTextures(std::unordered_set<const Texture *>  &referencedTexsreferencedTexs) const;
	virtual void UpdateTextureReferences(TextureConstRef oldTex, TextureRef newTex);

	virtual luxrays::PropertiesUPtr ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const;

	TexRef GetKr() const { return Kr; }
	TexRef GetKt() const { return Kt; }
	TexRef GetExteriorIOR() const { return exteriorIor; }
	TexRef GetInteriorIOR() const { return interiorIor; }
	TexRef GetCauchyB() const { return cauchyB; }
	GlassDispersionModel GetDispersionModel() const { return dispersionModel; }
	GlassSellmeierPreset GetSellmeierPreset() const { return sellmeierPreset; }
	TexRef GetFilmThickness() const { return filmThickness; }
	TexRef GetFilmIOR() const { return filmIor; }

	static luxrays::Spectrum EvalSpecularReflection(const HitPoint &hitPoint,
			const luxrays::Vector &localFixedDir,
			const luxrays::Spectrum &kr, const float nc, const float nt,
			luxrays::Vector *localSampledDir,
			const float localFilmThickness, const float localFilmIor);
	static luxrays::Spectrum EvalSpecularTransmission(const HitPoint &hitPoint,
			const luxrays::Vector &localFixedDir, const float u0,
			const luxrays::Spectrum &kt,
			const float nc, const float nt, const float cauchyB,
			luxrays::Vector *localSampledDir);

	// ML HERO phase 15au diagnostic: evaluate one GLASS lane at a specific
	// wavelength for the already chosen specular event. This does not alter
	// transport; it exposes IOR/Fresnel/eta and the wavelength-specific ideal
	// multiplier/direction so BIDIR can validate the current HERO glass path.
    bool HasMLHeroDispersion(const HitPoint &hitPoint) const;
	float GetMLHeroInteriorIorAtWavelength(const HitPoint &hitPoint, float wavelength) const;
	bool EvaluateMLHeroDebugAtWaveLength(const HitPoint &hitPoint,
			const luxrays::Vector &localFixedDir,
			const luxrays::Vector &actualLocalSampledDir,
			const BSDFEvent sampledEvent, const float samplePdfW,
			const float waveLength,
			float *exteriorIOR, float *interiorIORBase, float *interiorIORLambda,
			float *fresnelR, float *eta, float *eta2, float *transportFactor,
			float *directionDelta, luxrays::Spectrum *sampleMultiplier,
			float *cosFixedOut = nullptr, float *sinI2Out = nullptr,
			float *sinT2Out = nullptr, bool *tirOut = nullptr,
			float *laneEventPdfWOut = nullptr) const;

    slg::mlhero15kt::Evidence EvaluateMLHeroReverseMass15kt(
            const HitPoint &forwardHit,const HitPoint &reverseHit,
            const luxrays::Vector &fixed,const luxrays::Vector &reverseFixed,
            const BSDFEvent event,const float nativeForwardMass) const;

private:

	TexRef Kr;
	TexRef Kt;
	TexRef exteriorIor;
	TexRef interiorIor;
	TexRef cauchyB;
	GlassDispersionModel dispersionModel;
	GlassSellmeierPreset sellmeierPreset;
	TexRef filmThickness;
	TexRef filmIor;
};

}

#endif	/* _SLG_GLASSMAT_H */
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
