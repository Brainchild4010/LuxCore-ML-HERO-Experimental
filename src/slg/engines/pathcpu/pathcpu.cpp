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

#include "slg/engines/pathcpu/pathcpu.h"
#include "../mlherolog.h"
#include "slg/engines/mlhero_version.h"
#include <cstdlib>
#include <string_view>

#include "slg/engines/pathcpu/pathcpurenderstate.h"
#include "slg/film/filters/filter.h"
#include "slg/samplers/sobol.h"
#include "slg/samplers/metropolis.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// PathCPURenderEngine
//------------------------------------------------------------------------------

PathCPURenderEngine::PathCPURenderEngine(RenderConfigRef rcfg) :
		CPUNoTileRenderEngine(rcfg), photonGICache(nullptr),
		lightSampleSplatter(nullptr), lightSamplerSharedData(nullptr) {
}

PathCPURenderEngine::~PathCPURenderEngine() {
	delete photonGICache;
}

void PathCPURenderEngine::InitFilm() {
	GetFilm().AddChannel(Film::RADIANCE_PER_PIXEL_NORMALIZED);

	// pathTracer has not yet been initialized
	const bool hybridBackForwardEnable = renderConfig.GetConfig().Get(PathTracer::GetDefaultProps()->
			Get("path.hybridbackforward.enable")).Get<bool>();
	if (hybridBackForwardEnable)
		GetFilm().AddChannel(Film::RADIANCE_PER_SCREEN_NORMALIZED);

	GetFilm().SetRadianceGroupCount(renderConfig.GetScene().GetLightSources().GetLightGroupCount());
	GetFilm().SetThreadCount(renderThreads.size());
	GetFilm().Init();
}

RenderStateSPtr PathCPURenderEngine::GetRenderState() {
	return std::make_shared<PathCPURenderState>(bootStrapSeed, photonGICache);
}

void PathCPURenderEngine::StartLockLess() {
	auto& cfg = renderConfig.GetConfig();

	//--------------------------------------------------------------------------
	// Check to have the right sampler settings
	//--------------------------------------------------------------------------

	if (GetType() == RTPATHCPU) {
		const string samplerType = cfg.Get(Property("sampler.type")(SobolSampler::GetObjectTag())).Get<string>();
		if (samplerType != "RTPATHCPUSAMPLER")
			throw runtime_error("RTPATHCPU render engine can use only RTPATHCPUSAMPLER");
	} else
		CheckSamplersForNoTile(RenderEngineType2String(GetType()), cfg);

	//--------------------------------------------------------------------------
	// Check to have the right sampler settings
	//--------------------------------------------------------------------------

	const string samplerType = cfg.Get(Property("sampler.type")(SobolSampler::GetObjectTag())).Get<string>();
	if (GetType() == RTPATHCPU) {
		if (samplerType != "RTPATHCPUSAMPLER")
			throw runtime_error("RTPATHCPU render engine can use only RTPATHCPUSAMPLER");
	} else {
		if (samplerType == "RTPATHCPUSAMPLER")
			throw runtime_error("PATHCPU render engine can not use RTPATHCPUSAMPLER");
	}

	//--------------------------------------------------------------------------
	// Restore render state if there is one
	//--------------------------------------------------------------------------

	if (startRenderState) {
		// Check if the render state is of the right type
		startRenderState->CheckEngineTag(GetObjectTag());

		auto rs = static_pointer_cast<PathCPURenderState>(startRenderState);

		// Use a new seed to continue the rendering
		const u_int newSeed = rs->bootStrapSeed + 1;
		SLG_LOG("Continuing the rendering with new PATHCPU seed: " + ToString(newSeed));
		SetSeed(newSeed);

		// Transfer the ownership of PhotonGI cache pointer
		photonGICache = rs->photonGICache;
		rs->photonGICache = nullptr;

		// I have to set the scene pointer in photonGICache because it is not
		// saved by serialization
		if (photonGICache)
			photonGICache->SetScene(renderConfig.GetScene());

		startRenderState = nullptr;
	}

	//--------------------------------------------------------------------------
	// Allocate PhotonGICache if enabled
	//--------------------------------------------------------------------------

	// note: photonGICache could have been restored from the render state
	if ((GetType() != RTPATHCPU) && !photonGICache) {
		photonGICache = PhotonGICache::FromProperties(renderConfig.GetScene(), cfg);

		// photonGICache will be nullptr if the cache is disabled
		if (photonGICache)
			photonGICache->Preprocess(renderThreads.size());
	}

	//--------------------------------------------------------------------------
	// Initialize the PathTracer class with rendering parameters
	//--------------------------------------------------------------------------

	pathTracer.ParseOptions(cfg, *GetDefaultProps());
	pathTracer.PrepareSMSGlassSide15th(renderConfig.GetScene());
	// 15rb: reset once before any worker can enter DirectLightSampling().
	pathTracer.ResetMNEEDiagnostic15rb(GetFilm(), renderConfig.GetScene());
	// 15tn BEGIN opt-in timing with the existing diagnostics independent of the switch.
	const char *smsTiming = std::getenv("MLHERO_SMS_TIMING");
	smsTiming15tn.Reset(GetType() == PATHCPU && smsTiming && std::string_view(smsTiming) == "1" &&
		pathTracer.mlHeroSMSCombined15rq && !pathTracer.hybridBackForwardEnable && !photonGICache);
	if (smsTiming15tn.enabled && mlhero15gb::ActivePath().empty())
		mlhero15gb::Begin("PATH", true, ML_HERO_BUILD);
	// 15tn END

	if (pathTracer.hybridBackForwardEnable)
		lightSamplerSharedData = MetropolisSamplerSharedData::FromProperties(Properties(), seedBaseGenerator, GetFilm());

	pathTracer.InitPixelFilterDistribution(GetPixelFilter());

	lightSampleSplatter.reset();
	if (pathTracer.hybridBackForwardEnable)
		lightSampleSplatter = std::make_unique<FilmSampleSplatter>(GetPixelFilter());

	pathTracer.SetPhotonGICache(photonGICache);
	pathTracer.ResetCpuPathGuiding();
    pathTracer.PrepareAnalyticSphereLights(renderConfig.GetScene());
	const auto &lights = renderConfig.GetScene().GetLightSources();
	const bool sphereSMS = pathTracer.mlHeroSMSCombined15rq && !pathTracer.hybridBackForwardEnable &&
		!photonGICache && (lights.GetLightTypeCount(TYPE_SPHERE) || lights.GetLightTypeCount(TYPE_MAPSPHERE));
	if (pathTracer.mlHeroEnabled) {
		const bool glossyGlassEye = sphereSMS && !pathTracer.mlHeroMNEEEye15rb &&
			pathTracer.smsGlossyGlassEye;
		const bool sphereFaceFallback = sphereSMS &&
			(!pathTracer.mlHeroMNEEEye15rb || lights.GetLightTypeCount(TYPE_MAPSPHERE)) &&
			pathTracer.smsSphereFaceFallback;
		std::ostringstream settings;
		settings << "SMS_EXPERIMENTAL_EFFECTIVE path.mlhero.sms.glossyglasseye.enable=" << glossyGlassEye
			<< " path.mlhero.sms.spherefacefallback.enable=" << sphereFaceFallback
			<< " path.mlhero.sms.longretrywarmup.enable=" << (pathTracer.smsLongRetryWarmup &&
				!pathTracer.hybridBackForwardEnable && !photonGICache);
		SLG_LOG(settings.str());
		if (!mlhero15gb::ActivePath().empty()) {
			if (FILE *file = std::fopen(mlhero15gb::FilePath(), "a")) {
				std::fprintf(file, "%s\n", settings.str().c_str());
				std::fclose(file);
			}
		}
	}

	//--------------------------------------------------------------------------

	CPUNoTileRenderEngine::StartLockLess();
}

void PathCPURenderEngine::StopLockLess() {
	CPUNoTileRenderEngine::StopLockLess();
	// 15rb: all workers are stopped; emit one process-wide snapshot.
	pathTracer.LogMNEEDiagnostic15rb(GetFilm(), renderConfig.GetScene());
	pathTracer.LogCpuPathGuiding();
	// 15tn BEGIN merge the timing report after all workers have stopped.
	if (smsTiming15tn.enabled) {
		if (FILE *file = std::fopen(mlhero15gb::FilePath(), "a")) {
			std::fprintf(file, "phase15tn SMS_TIMING_CONFIG interval=%u unit=worker_elapsed "
				"guiding=%u startAttempts=%u existingAudit=%u eyeSamples=%.0f\n", sms15tn::sampleInterval,
				pathTracer.mlHeroSMSGuiding15te ? 1u : 0u, pathTracer.mlHeroSMSStartAttempts15tj,
				pathTracer.mlHeroMNEEDiagnostic15rb ? 1u : 0u,
				GetFilm().GetTotalEyeSampleCount());
			smsTiming15tn.Log(file);
			std::fclose(file);
		}
	}
	// 15tn END
	slg::mlhero15gb::Finish("PATH");

	pathTracer.DeletePixelFilterDistribution();

	delete photonGICache;
	photonGICache = nullptr;
}

void PathCPURenderEngine::EndSceneEditLockLess(const EditActionList &editActions) {
	if (lightSamplerSharedData)
		lightSamplerSharedData->Reset();

	pathTracer.PrepareSMSGlassSide15th(renderConfig.GetScene());
	pathTracer.ResetCpuPathGuiding();
    pathTracer.PrepareAnalyticSphereLights(renderConfig.GetScene());
	CPURenderEngine::EndSceneEditLockLess(editActions);
}

//------------------------------------------------------------------------------
// Static methods used by RenderEngineRegistry
//------------------------------------------------------------------------------

PropertiesUPtr PathCPURenderEngine::ToProperties(const Properties &cfg) {
	PropertiesUPtr props = std::make_unique<Properties>();

	*props << *CPUNoTileRenderEngine::ToProperties(cfg) <<
				cfg.Get(GetDefaultProps()->Get("renderengine.type")) <<
			PathTracer::ToProperties(cfg) <<
			PhotonGICache::ToProperties(cfg);

	return props;
}

RenderEngine *PathCPURenderEngine::FromProperties(RenderConfigRef rcfg) {
	return new PathCPURenderEngine(rcfg);
}

PropertiesUPtr PathCPURenderEngine::GetDefaultProps() {
	auto props = std::make_unique<Properties>();
	*props <<
			CPUNoTileRenderEngine::GetDefaultProps() <<
			Property("renderengine.type")(GetObjectTag()) <<
			PathTracer::GetDefaultProps() <<
			PhotonGICache::GetDefaultProps();

	return props;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
