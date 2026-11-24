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

#ifndef _SLG_BSDF_H
#define	_SLG_BSDF_H

#include "luxrays/luxrays.h"
#include "luxrays/core/geometry/frame.h"
#include "luxrays/core/exttrianglemesh.h"
#include "luxrays/core/color/color.h"
#include "luxrays/usings.h"
#include "slg/lights/light.h"
#include "slg/lights/trianglelight.h"
#include "slg/materials/material.h"
#include "slg/engines/mlhero_glass_reverse15kt.h"
#include "slg/volumes/volume.h"
#include "slg/bsdf/bsdfevents.h"
#include "slg/bsdf/hitpoint.h"
#include "slg/scene/sceneobject.h"
#include "slg/utils/pathvolumeinfo.h"

namespace slg {

// ML HERO phase 15qh: exact rejection site for the wavelength-specific ideal
// Glass helper. Values are diagnostic metadata only and never select transport.
enum MLHeroGlassRejectReason15qh : u_int {
	MLHERO_GLASS_REJECT_NONE_15QH = 0u,
	MLHERO_GLASS_REJECT_INPUT_15QH,
	MLHERO_GLASS_REJECT_NOT_EVALUATED_15QH,
	MLHERO_GLASS_REJECT_WRAPPER_CONTRACT_15QH,
	MLHERO_GLASS_REJECT_OUTER_FIXED_GRAZING_15QH,
	MLHERO_GLASS_REJECT_BASE_SELECTION_WEIGHT_15QH,
	MLHERO_GLASS_REJECT_BASE_PDF_15QH,
	MLHERO_GLASS_REJECT_BASE_HELPER_15QH,
	MLHERO_GLASS_REJECT_BASE_HELPER_TIR_15QH,
	MLHERO_GLASS_REJECT_OUTER_GEOMETRY_GRAZING_15QH,
	MLHERO_GLASS_REJECT_WRAPPER_SIDE_EVENT_15QH,
	MLHERO_GLASS_REJECT_WRAPPER_MULTIPLIER_15QH,
	MLHERO_GLASS_REJECT_DIRECT_MATERIAL_15QH,
	MLHERO_GLASS_REJECT_DIRECT_HELPER_15QH,
	MLHERO_GLASS_REJECT_DIRECTION_NONFINITE_15QH,
	MLHERO_GLASS_REJECT_DIRECTION_TOLERANCE_15QH,
	MLHERO_GLASS_REJECT_ADJOINT_COS_15QH,
	MLHERO_GLASS_REJECT_FINAL_VALUE_15QH,
	MLHERO_GLASS_REJECT_REASON_COUNT_15QH
};

struct MLHeroGlossy2SpectralEndpoint15nk;
struct MLHeroMixSpectralEndpoint15nm;
struct MLHeroMixDiagnostic15no;

// OpenCL data types
namespace ocl {
#include "slg/bsdf/bsdf_types.cl"
}

typedef enum {
	NO_REFLECT_TRANSMIT, ONLY_REFLECT, ONLY_TRANSMIT, REFLECT_TRANSMIT
} AlbedoSpecularSetting;

extern AlbedoSpecularSetting String2AlbedoSpecularSetting(const std::string &type);
extern const std::string AlbedoSpecularSetting2String(const AlbedoSpecularSetting type);

class Scene;

class BSDF {
public:
	// An empty BSDF
	BSDF() { };

	// A BSDF initialized from a ray hit
	BSDF(const bool fixedFromLight, const bool throughShadowTransparency,
		SceneConstRef scene, const luxrays::Ray &ray,
		const luxrays::RayHit &rayHit, const float passThroughEvent,
		const PathVolumeInfo *volInfo)
	{
		assert (!rayHit.Miss());
		Init(fixedFromLight, throughShadowTransparency, scene,
				ray, rayHit, passThroughEvent, volInfo);
	}
	// A BSDF initialized with a point on a surface
	BSDF(SceneConstRef scene,
		const u_int meshIndex, const u_int triangleIndex,
		const luxrays::Point &surfacePoint,
		const float surfacePointBary1, const float surfacePointBary2,
		const float time,
		const float passThroughEvent, const PathVolumeInfo *volInfo) {
		Init(scene, meshIndex, triangleIndex,
				surfacePoint, surfacePointBary1, surfacePointBary2,
				time, passThroughEvent, volInfo);
	}
	// A BSDF initialized with a volume scattering point
	BSDF(const bool fixedFromLight, const bool throughShadowTransparency,
		SceneConstRef scene, const luxrays::Ray &ray,
		VolumeConstRef volume, const float t, const float passThroughEvent) {
		Init(fixedFromLight, throughShadowTransparency,
				scene, ray, volume, t, passThroughEvent);
	}

	// Used when hitting a surface
	void Init(
		const bool fixedFromLight,
		const bool throughShadowTransparency,
		SceneConstRef scene,
		const luxrays::Ray &ray,
		const luxrays::RayHit &rayHit,
		const float passThroughEvent,
		const PathVolumeInfo *volInfo
	);
	// Used when have a point of a surface
	void Init(SceneConstRef scene,
		const u_int meshIndex, const u_int triangleIndex,
		const luxrays::Point &surfacePoint,
		const float surfacePointBary1, const float surfacePointBary2,
		const float time,
		const float passThroughEvent, const PathVolumeInfo *volInfo);
	// Used when hitting a volume scatter point
	void Init(const bool fixedFromLight, const bool throughShadowTransparency,
		SceneConstRef scene, const luxrays::Ray &ray,
		VolumeConstRef volume, const float t, const float passThroughEvent);

	void MoveHitPoint(const luxrays::Point &p, const luxrays::Normal &n);
	
	bool IsEmpty() const { return (not material); }
	bool IsLightSource() const { return material->IsLightSource(); }
	bool IsDelta() const { return material->IsDelta(); }
	bool IsVisibleIndirectDiffuse() const { return material->IsVisibleIndirectDiffuse(); }
	bool IsVisibleIndirectGlossy() const { return material->IsVisibleIndirectGlossy(); }
	bool IsVisibleIndirectSpecular() const { return material->IsVisibleIndirectSpecular(); }
	bool IsShadowCatcher() const { return material->IsShadowCatcher(); }
	bool IsShadowCatcherOnlyInfiniteLights() const { return material->IsShadowCatcherOnlyInfiniteLights(); }
	bool IsCameraInvisible() const;
	bool IsVolume() const {
		auto ptr = dynamic_observer_cast<const Volume>(material);
		return bool(ptr);
	}
	bool IsPhotonGIEnabled() const { return material->IsPhotonGIEnabled(); }
	bool IsHoldout() const { return material->IsHoldout(); }
	bool IsAlbedoEndPoint(const AlbedoSpecularSetting albedoSpecularSetting,
		const float albedoSpecularGlossinessThreshold) const;
	u_int GetObjectID() const;
	const std::string &GetMaterialName() const;
	u_int GetMaterialID() const { return material->GetID(); }
	u_int GetLightID() const { return material->GetLightID(); }

	VolumeConstPtr GetMaterialInteriorVolume() const {
		return material->GetInteriorVolume(hitPoint, hitPoint.passThroughEvent);
	}
	VolumeConstPtr GetMaterialExteriorVolume() const {
		return material->GetExteriorVolume(hitPoint, hitPoint.passThroughEvent);
	}

	float GetGlossiness() const { return material->GetGlossiness(); }
	SceneObjectConstRef GetSceneObject() const { return *sceneObject; }

	BSDFEvent GetEventTypes() const { return material->GetEventTypes(); }
	MaterialType GetMaterialType() const { return material->GetType(); }

	luxrays::Spectrum GetPassThroughTransparency(const bool backTracing) const;
	const luxrays::Spectrum &GetPassThroughShadowTransparency() const { return material->GetPassThroughShadowTransparency(); }
	const bool &GetPassThroughShadowTransparencyOverride() const { return material->GetPassThroughShadowTransparencyOverride(); }
	const luxrays::Frame &GetFrame() const { return frame; }

    slg::mlhero15kt::Evidence EvaluateMLHeroGlassReverse15kt(const luxrays::Vector &sampled,
            const BSDFEvent event,const float nativeForwardMass) const;

	luxrays::Spectrum Albedo() const;
	luxrays::Spectrum EvaluateTotal() const;
	luxrays::Spectrum Evaluate(const luxrays::Vector &generatedDir,
		BSDFEvent *event, float *directPdfW = NULL, float *reversePdfW = NULL) const;
	luxrays::Spectrum Sample(luxrays::Vector *sampledDir,
		const float u0, const float u1,
		float *pdfW, float *absCosSampledDir,
		BSDFEvent *event) const;

	// ML-HERO phase 6 diagnostic path: evaluate the already sampled Metal2
	// bounce at an explicit wavelength. Returns false for non-Metal2 materials
	// or Metal2 materials without measured Fresnel n/k data.
// 15fe BEGIN
    bool GetMLHeroMatteTranslucentFactors15fe(const luxrays::Vector &dir,
        const BSDFEvent event, const bool sampled, luxrays::Spectrum *kr,
        luxrays::Spectrum *kt, float *wrapper) const;
// 15fe END
// 15fd BEGIN diagnostic-only
    bool GetMLHeroMatteTranslucentInputs15fd(luxrays::Spectrum *kr,
        luxrays::Spectrum *kt) const;
// 15fd END diagnostic-only
	bool EvaluateMLHeroMetal2SampleAtWaveLength(const luxrays::Vector &sampledDir,
			const float waveLength, luxrays::Spectrum *sampleMultiplier) const;
	bool EvaluateMLHeroMetal2AtWaveLength(const luxrays::Vector &generatedDir,
			const float waveLength, luxrays::Spectrum *value) const;

	// ML HERO phase 15n diagnostic: exact factor breakdown for a Metal2 endpoint.
	bool EvaluateMLHeroMetal2DebugAtWaveLength(const luxrays::Vector &generatedDir,
			const float waveLength,
			luxrays::Spectrum *eta, luxrays::Spectrum *kk,
			luxrays::Spectrum *fresnel, float *microfacetFactor,
			float *wrapperFactor, float *cosWH,
			luxrays::Spectrum *value) const;

	// ML HERO phase 15au diagnostic: wavelength-specific GLASS breakdown for
	// the already selected specular bounce. Diagnostic only.
	bool EvaluateMLHeroGlassDebugAtWaveLength(const luxrays::Vector &sampledDir,
			const BSDFEvent sampledEvent, const float samplePdfW,
			const float waveLength,
			float *exteriorIOR, float *interiorIORBase, float *interiorIORLambda,
			float *fresnelR, float *eta, float *eta2, float *transportFactor,
			float *directionDelta, luxrays::Spectrum *sampleMultiplier,
			float *cosFixedOut = nullptr, float *sinI2Out = nullptr,
			float *sinT2Out = nullptr, bool *tirOut = nullptr,
			float *laneEventPdfWOut = nullptr,
			u_int *rejectReason15qh = nullptr,
			float *rejectMetric15qh = nullptr) const;

    bool HasMLHeroGlassDispersion() const;
    // Direct ideal Glass or one direct GlossyCoating wrapper around ideal Glass.
    // This classification is intentionally narrow; other nested materials are
    // audited separately before being admitted to spectral Glass transport.
    bool IsMLHeroGlassFamily() const;
    // ML HERO phase 15qf retained audit: report the direct base material hidden
    // by a GlossyCoating wrapper without issuing additional material queries.
    bool GetMLHeroGlossyCoatingBaseTypeDiagnostic(MaterialType *baseType) const;
    // Sample multiplier for the selected Dirac event, with the shared HERO
    // PDF and the same light-side adjoint factor as BSDF::Sample().
    bool EvaluateMLHeroGlassSampleAtWaveLength(const luxrays::Vector &dir,
        const BSDFEvent event, const float pdfW, const float wavelength,
        luxrays::Spectrum *value, float *directionDelta = nullptr,
		u_int *rejectReason15qh = nullptr,
		float *rejectMetric15qh = nullptr) const;
    bool HasMLHeroRoughGlassDispersion() const;
    bool EvaluateMLHeroRoughGlassAtWaveLength(const luxrays::Vector &dir,
        const BSDFEvent expectedEvent, const float wavelength,
        luxrays::Spectrum *value) const;

	// ML HERO phase 15du: RoughGlass microfacet-domain ownership diagnostic.
	bool EvaluateMLHeroRoughGlassMicrofacetOwnershipDebug(
			const luxrays::Vector &sampledDir, const BSDFEvent sampledEvent,
			const float heroWaveLength, const float laneWaveLength,
			float *heroEta, float *laneEta,
			float *heroMicrofacetPdf, float *laneSharedMicrofacetPdf,
			float *naturalJacobian, float *sharedJacobian,
			float *naturalDirPdf, float *sharedDirPdf,
			float *naturalDirDelta, float *sharedWhDelta, bool *naturalTir,
			luxrays::Vector *naturalChildDir = nullptr,
			BSDFEvent *naturalChildEvent = nullptr,
			luxrays::Spectrum *naturalChildValue = nullptr,
			float *naturalChildDirectPdf = nullptr,
			float *naturalChildReversePdf = nullptr,
			bool *naturalChildPairValid = nullptr,
			bool *naturalChildPairTransmit = nullptr,
			float *naturalChildAbsLightZ = nullptr,
			float *naturalChildAbsEyeZ = nullptr,
			bool *naturalChildHemisphereZero = nullptr,
			luxrays::Spectrum *naturalChildWrappedValue = nullptr) const;

	// ML HERO phase 15ac diagnostic: exact RGB component split for Glossy2
	// using the already sampled bounce direction and mixture PDF.
	bool EvaluateMLHeroGlossy2DebugSampleComponents(
			const luxrays::Vector &sampledDir, const float pdfW,
			luxrays::Spectrum *kdValue, luxrays::Spectrum *ksValue,
			luxrays::Spectrum *schlickS, luxrays::Spectrum *absorptionValue,
			luxrays::Spectrum *baseContribution, luxrays::Spectrum *coatingContribution,
			float *wrapperFactor, luxrays::Spectrum *combinedResult) const;

	// ML HERO phase 15nd: exact Glossy2 Evaluate() decomposition after the
	// same BSDF wrapper corrections used by DirectLightSampling.
	bool EvaluateMLHeroGlossy2Components15nd(
			const luxrays::Vector &generatedDir, const BSDFEvent expectedEvent,
			luxrays::Spectrum *kdValue,
			luxrays::Spectrum *baseContribution,
			luxrays::Spectrum *coatingContribution,
			luxrays::Spectrum *combinedResult) const;

	// ML HERO phase 15nj: exact wavelength-domain Glossy2 endpoint value,
	// including the same public BSDF wrapper corrections as Evaluate().
	bool EvaluateMLHeroGlossy2AtWaveLength15nj(
			const luxrays::Vector &generatedDir,
			const BSDFEvent expectedEvent, const float waveLength,
			const bool basisCompensation,
			luxrays::Spectrum *value) const;
	bool PrepareMLHeroGlossy2SpectralEndpoint15nk(
			const luxrays::Vector &generatedDir,
			const BSDFEvent expectedEvent,
			MLHeroGlossy2SpectralEndpoint15nk *prepared) const;
	bool EvaluateMLHeroGlossy2Prepared15nk(
			const MLHeroGlossy2SpectralEndpoint15nk &prepared,
			const float waveLength, const bool basisCompensation,
			luxrays::Spectrum *value) const;
	bool EvaluateMLHeroGlossy2NativeComponentsPrepared15nk(
			const MLHeroGlossy2SpectralEndpoint15nk &prepared,
			luxrays::Spectrum *baseContribution,
			luxrays::Spectrum *coatingContribution,
			luxrays::Spectrum *combinedResult) const;

	// ML HERO phase 15nl: read-only Mix material audit. These helpers expose
	// the native child weights and RGB Evaluate() decomposition only to the
	// bounded CPU BIDIR diagnostic. They never participate in transport.
	bool GetMLHeroMixMetadata15nl(MaterialType *typeA, MaterialType *typeB,
			u_int *idA, u_int *idB, float *mixFactor) const;
	bool EvaluateMLHeroMixComponents15nl(const luxrays::Vector &generatedDir,
			luxrays::Spectrum *weightedA, luxrays::Spectrum *weightedB,
			luxrays::Spectrum *combinedResult,
			BSDFEvent *eventA, BSDFEvent *eventB,
			float *directPdfA, float *directPdfB,
			float *reversePdfA, float *reversePdfB) const;

	// ML HERO phase 15nm: fail-closed spectral evaluation of an outer MIX.
	// The native direction, child selection, mixture PDF and event remain
	// authoritative.  Only the already selected endpoint value is evaluated at
	// the packet wavelength after an exact native-closure check.
	bool PrepareMLHeroMixSpectralEndpoint15nm(
			const luxrays::Vector &generatedDir,
			const BSDFEvent expectedEvent,
			const luxrays::Spectrum &nativeValue,
			const bool sampled, const float nativePdfW,
			MLHeroMixSpectralEndpoint15nm *prepared,
			MLHeroMixDiagnostic15no *diagnostic15no = nullptr) const;
	bool EvaluateMLHeroMixPrepared15nm(
			const MLHeroMixSpectralEndpoint15nm &prepared,
			const float waveLength, const bool glossy2BasisCompensation,
			const bool velvetBasisCompensation,
			luxrays::Spectrum *value,
			MLHeroMixDiagnostic15no *diagnostic15no = nullptr) const;

	luxrays::Spectrum ShadowCatcherSample(Vector *sampledDir,
		float *pdfW, float *absCosSampledDir, BSDFEvent *event) const;
	void Pdf(const luxrays::Vector &sampledDir, float *directPdfW, float *reversePdfW) const;

	luxrays::Spectrum GetEmittedRadiance(float *directPdfA = NULL, float *emissionPdfW = NULL) const ;

	LightSourceConstPtr GetLightSource() const { return triangleLightSource; }

	luxrays::Point GetRayOrigin(const luxrays::Vector &sampleDir) const {
		if (IsVolume())
			return hitPoint.p;
		else {
			// Rise the ray origin along the geometry normal to avoid self intersection
			const float riseDirection = (Dot(sampleDir, hitPoint.geometryN) > 0.f) ? 1.f : -1.f;

			return hitPoint.p + riseDirection * luxrays::Vector(hitPoint.geometryN * luxrays::MachineEpsilon::E(hitPoint.p));
		}
	}

	bool HasBakeMap(const BakeMapType type) const;
	luxrays::Spectrum GetBakeMapValue() const;

	HitPoint hitPoint;

private:
	// Nota: following properties are intrisecally const. However, due to
	// design particulars, they are not initialized in constructor, but in
	// Init(). Therefore they have to be modifiable somehow, thus the mutable
	// attribute (not fully satisfying, however).
	mutable SceneObjectConstPtr sceneObject;  // Optional reference, owned by scene
	mutable MaterialConstPtr material;  // Optional reference, owned by scene
	mutable TriangleLightConstPtr triangleLightSource; // != NULL only if it is an area light, optional, owned by scen
	luxrays::Frame frame;
};

}

#endif	/* _SLG_BSDF_H */
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
