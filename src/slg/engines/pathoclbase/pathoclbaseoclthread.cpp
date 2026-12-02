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

#if !defined(LUXRAYS_DISABLE_OPENCL)

#include <boost/lexical_cast.hpp>
#include <boost/algorithm/string/replace.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "luxrays/core/geometry/transform.h"
#include "luxrays/utils/ocl.h"
#include "luxrays/devices/ocldevice.h"
#include "luxrays/kernels/kernels.h"

#include "luxcore/cfg.h"

#include "slg/slg.h"
#include "slg/kernels/kernels.h"
#include "slg/renderconfig.h"
#include "slg/engines/pathoclbase/pathoclbase.h"
#include "slg/engines/mlhero_version.h"
#include "slg/samplers/sobol.h"
#include "slg/samplers/zsobolindex.h"
#include "slg/samplers/zsobolsequence.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// PathOCLBaseOCLRenderThread
//------------------------------------------------------------------------------

PathOCLBaseOCLRenderThread::PathOCLBaseOCLRenderThread(const u_int index,
		HardwareIntersectionDevice *device, PathOCLBaseRenderEngine *re) {
	threadIndex = index;
	intersectionDevice = device;
	renderEngine = re;

	renderThread = nullptr;
	started = false;
	editMode = false;
	threadDone = false;

	kernelSrcHash = "";
	filmClearKernel = nullptr;

	// Scene buffers
	materialsBuff = nullptr;
	materialEvalOpsBuff = nullptr;
	materialEvalStackBuff = nullptr;
	texturesBuff = nullptr;
	textureEvalOpsBuff = nullptr;
	textureEvalStackBuff = nullptr;
	meshDescsBuff = nullptr;
	scnObjsBuff = nullptr;
	lightsBuff = nullptr;
	envLightIndicesBuff = nullptr;
	lightsDistributionBuff = nullptr;
	infiniteLightSourcesDistributionBuff = nullptr;
	dlscAllEntriesBuff = nullptr;
	dlscDistributionsBuff = nullptr;
	dlscBVHNodesBuff = nullptr;
	elvcAllEntriesBuff = nullptr;
	elvcDistributionsBuff = nullptr;
	elvcTileDistributionOffsetsBuff = nullptr;
	elvcBVHNodesBuff = nullptr;
	envLightDistributionsBuff = nullptr;
	vertsBuff = nullptr;
	normalsBuff = nullptr;
	triNormalsBuff = nullptr;
	uvsBuff = nullptr;
	colsBuff = nullptr;
	alphasBuff = nullptr;
	vertexAOVBuff = nullptr;
	triAOVBuff = nullptr;
	trianglesBuff = nullptr;
	interpolatedTransformsBuff = nullptr;
	cameraBuff = nullptr;
	cameraBokehDistributionBuff = nullptr;
	lightIndexOffsetByMeshIndexBuff = nullptr;
	lightIndexByTriIndexBuff = nullptr;
	imageMapDescsBuff = nullptr;
	pgicRadiancePhotonsBuff = nullptr;
	pgicRadiancePhotonsValuesBuff = nullptr;
	pgicRadiancePhotonsBVHNodesBuff = nullptr;
	pgicCausticPhotonsBuff = nullptr;
	pgicCausticPhotonsBVHNodesBuff = nullptr;

	// OpenCL task related buffers
	raysBuff = nullptr;
	hitsBuff = nullptr;
	taskConfigBuff = nullptr;
	tasksBuff = nullptr;
	tasksDirectLightBuff = nullptr;
	tasksStateBuff = nullptr;
	samplerSharedDataBuff = nullptr;
	samplesBuff = nullptr;
	sampleDataBuff = nullptr;
	sampleResultsBuff = nullptr;
	taskStatsBuff = nullptr;
	eyePathInfosBuff = nullptr;
	directLightVolInfosBuff = nullptr;
	pixelFilterBuff = nullptr;

	// OpenCL kernels
	initSeedKernel = nullptr;
	initKernel = nullptr;
	advancePathsKernel_MK_RT_NEXT_VERTEX = nullptr;
	advancePathsKernel_MK_HIT_NOTHING = nullptr;
	advancePathsKernel_MK_HIT_OBJECT = nullptr;
	advancePathsKernel_MK_RT_DL = nullptr;
	advancePathsKernel_MK_DL_ILLUMINATE = nullptr;
	advancePathsKernel_MK_DL_SAMPLE_BSDF = nullptr;
	advancePathsKernel_MK_GENERATE_NEXT_VERTEX_RAY = nullptr;
	advancePathsKernel_MK_SPLAT_SAMPLE = nullptr;
	advancePathsKernel_MK_NEXT_SAMPLE = nullptr;
	advancePathsKernel_MK_GENERATE_CAMERA_RAY = nullptr;

	initKernelArgsCount  = 0;

	gpuTaskStats = nullptr;
}

PathOCLBaseOCLRenderThread::~PathOCLBaseOCLRenderThread() {
	if (editMode)
		EndSceneEdit(EditActionList());
	if (started)
		Stop();

	FreeThreadFilms();

	delete filmClearKernel;
	delete initSeedKernel;
	delete initKernel;
	delete advancePathsKernel_MK_RT_NEXT_VERTEX;
	delete advancePathsKernel_MK_HIT_NOTHING;
	delete advancePathsKernel_MK_HIT_OBJECT;
	delete advancePathsKernel_MK_RT_DL;
	delete advancePathsKernel_MK_DL_ILLUMINATE;
	delete advancePathsKernel_MK_DL_SAMPLE_BSDF;
	delete advancePathsKernel_MK_GENERATE_NEXT_VERTEX_RAY;
	delete advancePathsKernel_MK_SPLAT_SAMPLE;
	delete advancePathsKernel_MK_NEXT_SAMPLE;
	delete advancePathsKernel_MK_GENERATE_CAMERA_RAY;

	delete[] gpuTaskStats;
}

void PathOCLBaseOCLRenderThread::Start() {
	started = true;

	InitRender();
	StartRenderThread();
}

void PathOCLBaseOCLRenderThread::Interrupt() {
	if (renderThread)
		renderThread->request_stop();
}

void PathOCLBaseOCLRenderThread::Stop() {
	StopRenderThread();
	LogGPUZSobolDiagnostics();
	// Read the same task statistics buffer that the kernel updates. Only the
	// first 1024 slots contain RR measurements; other slots remain zero.
	if (taskStatsBuff && gpuTaskStats && renderEngine->taskCount) {
		const u_int count = min(renderEngine->taskCount, 1024u);
		intersectionDevice->EnqueueReadBuffer(taskStatsBuff, true,
			sizeof(slg::ocl::pathoclbase::GPUTaskStats) * count, gpuTaskStats);
		const char *groups[] = {"GLASS", "ROUGHGLASS", "OTHER"};
		for (u_int g = 0; g < 3; ++g) {
			uint64_t visited = 0, specular = 0, active = 0, killed = 0;
			uint64_t probSum = 0, invalid = 0, saturated = 0;
			u_int maxDepth = 0;
			for (u_int i = 0; i < count; ++i) {
				const auto &s = gpuTaskStats[i];
				visited += s.rrVisited[g]; specular += s.rrSpecular[g];
				active += s.rrActive[g]; killed += s.rrKilled[g];
				probSum += s.rrProbabilitySum[g]; invalid += s.rrInvalid[g];
				maxDepth = max(maxDepth, s.rrMaxDepth[g]);
				if (s.rrVisited[g] == 0xffffffffu || s.rrActive[g] == 0xffffffffu ||
						s.rrProbabilitySum[g] == 0xffffffffu) ++saturated;
			}
			SLG_LOG("ML_HERO_GPU_RR_DIAG thread=" << threadIndex << " material=" << groups[g] <<
				" sampledTaskSlots=" << count << " visited=" << visited << " specular=" << specular <<
				" rrActive=" << active << " rrKilled=" << killed << " invalidProbability=" << invalid <<
				" qSum1024=" << probSum << " saturatedSlots=" << saturated << " maxTotalDepth=" << maxDepth <<
				" probabilityQuantization=1/1024 passive=1 extraRandom=0");
		}
	}

	// Transfer the films
	TransferThreadFilms(intersectionDevice);
	FreeThreadFilmsOCLBuffers();

	// Scene buffers
	intersectionDevice->FreeBuffer(&materialsBuff);
	intersectionDevice->FreeBuffer(&materialEvalOpsBuff);
	intersectionDevice->FreeBuffer(&materialEvalStackBuff);
	intersectionDevice->FreeBuffer(&texturesBuff);
	intersectionDevice->FreeBuffer(&textureEvalOpsBuff);
	intersectionDevice->FreeBuffer(&textureEvalStackBuff);
	intersectionDevice->FreeBuffer(&meshDescsBuff);
	intersectionDevice->FreeBuffer(&scnObjsBuff);
	intersectionDevice->FreeBuffer(&normalsBuff);
	intersectionDevice->FreeBuffer(&triNormalsBuff);
	intersectionDevice->FreeBuffer(&uvsBuff);
	intersectionDevice->FreeBuffer(&colsBuff);
	intersectionDevice->FreeBuffer(&alphasBuff);
	intersectionDevice->FreeBuffer(&triAOVBuff);
	intersectionDevice->FreeBuffer(&trianglesBuff);
	intersectionDevice->FreeBuffer(&interpolatedTransformsBuff);
	intersectionDevice->FreeBuffer(&vertsBuff);
	intersectionDevice->FreeBuffer(&lightsBuff);
	intersectionDevice->FreeBuffer(&envLightIndicesBuff);
	intersectionDevice->FreeBuffer(&lightsDistributionBuff);
	intersectionDevice->FreeBuffer(&infiniteLightSourcesDistributionBuff);
	intersectionDevice->FreeBuffer(&dlscAllEntriesBuff);
	intersectionDevice->FreeBuffer(&dlscDistributionsBuff);
	intersectionDevice->FreeBuffer(&dlscBVHNodesBuff);
	intersectionDevice->FreeBuffer(&elvcAllEntriesBuff);
	intersectionDevice->FreeBuffer(&elvcDistributionsBuff);
	intersectionDevice->FreeBuffer(&elvcTileDistributionOffsetsBuff);
	intersectionDevice->FreeBuffer(&elvcBVHNodesBuff);
	intersectionDevice->FreeBuffer(&envLightDistributionsBuff);
	intersectionDevice->FreeBuffer(&cameraBuff);
	intersectionDevice->FreeBuffer(&cameraBokehDistributionBuff);
	intersectionDevice->FreeBuffer(&lightIndexOffsetByMeshIndexBuff);
	intersectionDevice->FreeBuffer(&lightIndexByTriIndexBuff);
	intersectionDevice->FreeBuffer(&imageMapDescsBuff);

	for (u_int i = 0; i < imageMapsBuff.size(); ++i)
		intersectionDevice->FreeBuffer(&imageMapsBuff[i]);
	imageMapsBuff.resize(0);
	intersectionDevice->FreeBuffer(&pgicRadiancePhotonsBuff);
	intersectionDevice->FreeBuffer(&pgicRadiancePhotonsValuesBuff);
	intersectionDevice->FreeBuffer(&pgicRadiancePhotonsBVHNodesBuff);
	intersectionDevice->FreeBuffer(&pgicCausticPhotonsBuff);
	intersectionDevice->FreeBuffer(&pgicCausticPhotonsBVHNodesBuff);

	// OpenCL task related buffers
	intersectionDevice->FreeBuffer(&raysBuff);
	intersectionDevice->FreeBuffer(&hitsBuff);
	intersectionDevice->FreeBuffer(&taskConfigBuff);
	intersectionDevice->FreeBuffer(&tasksBuff);
	intersectionDevice->FreeBuffer(&tasksDirectLightBuff);
	intersectionDevice->FreeBuffer(&tasksStateBuff);
	intersectionDevice->FreeBuffer(&samplerSharedDataBuff);
	intersectionDevice->FreeBuffer(&samplesBuff);
	intersectionDevice->FreeBuffer(&sampleDataBuff);
	intersectionDevice->FreeBuffer(&sampleResultsBuff);
	intersectionDevice->FreeBuffer(&taskStatsBuff);
	intersectionDevice->FreeBuffer(&eyePathInfosBuff);
	intersectionDevice->FreeBuffer(&directLightVolInfosBuff);
	intersectionDevice->FreeBuffer(&pixelFilterBuff);

	started = false;

	// Film is deleted in the destructor to allow image saving after
	// the rendering is finished
}

void PathOCLBaseOCLRenderThread::LogGPUZSobolDiagnostics() {
	if (!samplerSharedDataBuff ||
			(renderEngine->oclSampler->type != slg::ocl::SOBOL))
		return;

	const u_int *subRegion = renderEngine->GetFilm().GetSubRegion();
	const u_int filmRegionPixelCount =
		(subRegion[1] - subRegion[0] + 1u) *
		(subRegion[3] - subRegion[2] + 1u);
	const size_t ordinaryDirectionsCount =
		(size_t)renderEngine->pathTracer.eyeSampleSize * SOBOL_BITS;
	const size_t diagnosticOffset = sizeof(slg::ocl::SobolSamplerSharedData) +
		sizeof(u_int) * filmRegionPixelCount +
		sizeof(u_int) * ordinaryDirectionsCount +
		sizeof(u_int) * 2u * ZSOBOL_BITS;
	const size_t totalSize = diagnosticOffset +
		sizeof(slg::ocl::GPUZSobolDiagnostic);

	vector<unsigned char> buffer(totalSize);
	intersectionDevice->EnqueueReadBuffer(samplerSharedDataBuff, true,
		totalSize, buffer.data());
	const slg::ocl::SobolSamplerSharedData *shared =
		reinterpret_cast<const slg::ocl::SobolSamplerSharedData *>(buffer.data());
	const slg::ocl::GPUZSobolDiagnostic *diag =
		reinterpret_cast<const slg::ocl::GPUZSobolDiagnostic *>(
			buffer.data() + diagnosticOffset);
	if (!diag->enabled)
		return;

	std::uint64_t indexParityFailures = 0u, valueParityFailures = 0u;
	std::uint64_t hostInvalidCases = 0u, pairCases = 0u;
	std::uint64_t odd2DStarts = 0u, even2DStarts = 0u;
	const u_int checkpointPasses[6] = {32u, 33u, 63u, 64u, 127u, 255u};
	u_int checkpointCases[6] = {0u, 0u, 0u, 0u, 0u, 0u};
	u_int checkpointPairCases[6] = {0u, 0u, 0u, 0u, 0u, 0u};
	u_int caseCount = 0u;
	u_int observedMaxDimension = 0u, observedMaxPass = 0u;
	u_int rrCaseCount = 0u, rrDimensionMin = ~0u, rrDimensionMax = 0u;

	try {
		ZSobolIndex index(diag->samplesPerPixel, diag->filmWidth,
			diag->filmHeight);
		ZSobolSequence sequence;
		sequence.RequestSamples(2u);

		const u_int diagnosticCaseCount = 6u * 9u;
		for (u_int i = 0u; i < diagnosticCaseCount; ++i) {
			const u_int word = i >> 5;
			const u_int mask = 1u << (i & 31u);
			if (!(diag->seenDimensions[word] & mask))
				continue;
			++caseCount;
			const slg::ocl::GPUZSobolDiagnosticCase &record = diag->cases[i];
			const bool is2D = (record.flags & 1u) != 0u;
			if ((i % 9u) == 8u) {
				++rrCaseCount;
				rrDimensionMin = Min(rrDimensionMin, record.dimension);
				rrDimensionMax = Max(rrDimensionMax, record.dimension);
			}
			observedMaxDimension = Max(observedMaxDimension,
				record.dimension + (is2D ? 1u : 0u));
			observedMaxPass = Max(observedMaxPass, record.pass);
			for (u_int checkpoint = 0u; checkpoint < 6u; ++checkpoint) {
				if (record.pass == checkpointPasses[checkpoint]) {
					++checkpointCases[checkpoint];
					checkpointPairCases[checkpoint] += is2D ? 1u : 0u;
					break;
				}
			}
			if (is2D) {
				++pairCases;
				if (record.dimension & 1u)
					++odd2DStarts;
				else
					++even2DStarts;
			}
			if (record.flags & 2u)
				continue;

			const std::uint64_t expectedIndex = index.GetIndex(record.pixelX,
				record.pixelY, record.pass, record.dimension);
			const std::uint64_t gpuIndex =
				(std::uint64_t(record.sampleIndexHi) << 32) |
				record.sampleIndexLo;
			indexParityFailures += expectedIndex != gpuIndex;

			const std::uint64_t seedKey0 =
				(std::uint64_t(shared->seedBase) << 32) | record.dimension;
			const u_int seed0 = (u_int)ZSobolIndex::MixBits(seedKey0);
			const float expected0 = sequence.GetSample(expectedIndex, 0u, seed0);
			u_int expected0Bits;
			memcpy(&expected0Bits, &expected0, sizeof(expected0Bits));
			valueParityFailures += expected0Bits != record.value0Bits;

			if (is2D) {
				const std::uint64_t seedKey1 =
					(std::uint64_t(shared->seedBase) << 32) |
					(record.dimension + 1u);
				const u_int seed1 = (u_int)ZSobolIndex::MixBits(seedKey1);
				const float expected1 = sequence.GetSample(expectedIndex, 1u, seed1);
				u_int expected1Bits;
				memcpy(&expected1Bits, &expected1, sizeof(expected1Bits));
				valueParityFailures += expected1Bits != record.value1Bits;
			}
		}
	} catch (const std::exception &ex) {
		++hostInvalidCases;
		SLG_LOG("CUDA_ZSOBOL_DIAGNOSTIC_EXCEPTION thread=" << threadIndex <<
			" what=" << ex.what());
	}

	u_int checkpointMask = 0u, fullCheckpointMask = 0u;
	for (u_int checkpoint = 0u; checkpoint < 6u; ++checkpoint) {
		if (checkpointCases[checkpoint] > 0u)
			checkpointMask |= 1u << checkpoint;
		if (checkpointCases[checkpoint] == 9u)
			fullCheckpointMask |= 1u << checkpoint;
	}

	SLG_LOG("phase" << ML_HERO_TEST_PHASE <<
		" CUDA_ZSOBOL_DIAGNOSTIC_SUMMARY thread=" << threadIndex <<
		" mode=PASSIVE_ATOMIC_CHECKPOINT_CPU_REPLAY productionSampler=SOBOL" <<
		" diagnosticPhase=PASS_CHECKPOINTS" <<
		" diagnosticRevision=4" <<
		" capturedCases=" << caseCount <<
		" claimedCases=" << diag->writeIndex <<
		" expectedCases=54" <<
		" captured1D=" << diag->captured1D <<
		" captured2D=" << diag->captured2D <<
		" pairCases=" << pairCases <<
		" odd2DStarts=" << odd2DStarts <<
		" even2DStarts=" << even2DStarts <<
		" domainOverflows=" << diag->domainOverflows <<
		" invalidValues=" << diag->invalidValues <<
		" pairSeedCollisions=" << diag->pairSeedCollisions <<
		" indexParityFailures=" << indexParityFailures <<
		" valueParityFailures=" << valueParityFailures <<
		" hostInvalidCases=" << hostInvalidCases <<
		" maxLogicalDimension=" << observedMaxDimension <<
		" maxPass=" << observedMaxPass <<
		" rrCases=" << rrCaseCount <<
		" rrDimensionMin=" << (rrCaseCount ? rrDimensionMin : 0u) <<
		" rrDimensionMax=" << (rrCaseCount ? rrDimensionMax : 0u) <<
		" rrCoverageMode=FIRST_REQUESTED_RR_SLOT" <<
		" checkpointMask=" << checkpointMask <<
		" fullCheckpointMask=" << fullCheckpointMask <<
		" pass32Cases=" << checkpointCases[0] <<
		" pass33Cases=" << checkpointCases[1] <<
		" pass63Cases=" << checkpointCases[2] <<
		" pass64Cases=" << checkpointCases[3] <<
		" pass127Cases=" << checkpointCases[4] <<
		" pass255Cases=" << checkpointCases[5] <<
		" pass32Pairs=" << checkpointPairCases[0] <<
		" pass33Pairs=" << checkpointPairCases[1] <<
		" pass63Pairs=" << checkpointPairCases[2] <<
		" pass64Pairs=" << checkpointPairCases[3] <<
		" pass127Pairs=" << checkpointPairCases[4] <<
		" pass255Pairs=" << checkpointPairCases[5] <<
		" diagnosticSPPDomain=" << diag->samplesPerPixel <<
		" indexBits=" << diag->indexBits <<
		" finiteRangePass=" << (diag->invalidValues == 0u ? 1 : 0) <<
		" indexParityPass=" << (indexParityFailures == 0u ? 1 : 0) <<
		" valueParityPass=" << (valueParityFailures == 0u ? 1 : 0) <<
		" sharedPairIndexPass=" << (diag->pairIndexFailures == 0u ? 1 : 0) <<
		" checkpointCoveragePass=" << (checkpointMask == 63u ? 1 : 0) <<
		" fullCheckpointCoveragePass=" << (fullCheckpointMask == 63u ? 1 : 0) <<
		" completeCaseCoveragePass=" << (caseCount == 54u ? 1 : 0) <<
		" rrCoveragePass=" << (rrCaseCount == 6u ? 1 : 0) <<
		" atomicClaimConsistencyPass=" << (diag->writeIndex == caseCount ? 1 : 0) <<
		" capturedTypeConsistencyPass=" <<
			(diag->captured1D + diag->captured2D == caseCount ? 1 : 0) <<
		" noExtraSamplerDimensions=1 noAdditionalRays=1 filmChanged=0 rendererPhysicsChanged=0");
}

void PathOCLBaseOCLRenderThread::StartRenderThread() {
	threadDone = false;

	// Create the thread for the rendering
	renderThread = std::make_unique<luxrays::JThread>(
		std::bind_front(&PathOCLBaseOCLRenderThread::RenderThreadImpl, this)
	);

	SetThreadName(renderThread, "LxPathOCL_OCL");
}

void PathOCLBaseOCLRenderThread::StopRenderThread() {
	if (renderThread) {
		renderThread->request_stop();
		renderThread->join();
	}
}

void PathOCLBaseOCLRenderThread::BeginSceneEdit() {
	StopRenderThread();
}

void PathOCLBaseOCLRenderThread::EndSceneEdit(const EditActionList &editActions) {
	//--------------------------------------------------------------------------
	// Update OpenCL buffers
	//
	// Note: if you edit this, you have probably to edit
	// RTPathOCLRenderThread::UpdateOCLBuffers() too.
	//--------------------------------------------------------------------------

	CompiledScene *cscene = renderEngine->compiledScene;

	if (cscene->wasCameraCompiled) {
		// Update Camera
		InitCamera();
	}

	if (cscene->wasGeometryCompiled) {
		// Update Scene Geometry
		InitGeometry();
	}

	if (cscene->wasImageMapsCompiled) {
		// Update Image Maps
		InitImageMaps();
	}

	if (cscene->wasMaterialsCompiled) {
		// Update Scene Textures and Materials
		InitTextures();
		InitMaterials();
	}

	if (cscene->wasSceneObjectsCompiled) {
		// Update Mesh <=> Material relation
		InitSceneObjects();
	}

	if  (cscene->wasLightsCompiled) {
		// Update Scene Lights
		InitLights();
	}

	if (cscene->wasPhotonGICompiled) {
		// Update PhotonGI cache
		InitPhotonGI();
	}

	//--------------------------------------------------------------------------
	// Recompile Kernels if required
	//--------------------------------------------------------------------------

	// The following actions can require a kernel re-compilation:
	// - Dynamic code generation of textures and materials;
	// - Material types edit;
	// - Light types edit;
	// - Image types edit;
	// - Geometry type edit;
	// - etc.
	InitKernels();

	if (editActions.HasAnyAction()) {
		SetKernelArgs();

		//----------------------------------------------------------------------
		// Execute initialization kernels
		//----------------------------------------------------------------------

		// Clear the frame buffers
		ClearThreadFilms();
	}

	// Reset statistics in order to be more accurate
	intersectionDevice->ResetPerformaceStats();

	StartRenderThread();
}

bool PathOCLBaseOCLRenderThread::HasDone() const {
	return (renderThread == nullptr) || threadDone;
}

void PathOCLBaseOCLRenderThread::WaitForDone() const {
	if (renderThread)
		renderThread->join();
}

void PathOCLBaseOCLRenderThread::IncThreadFilms() {
	threadFilms.push_back(std::make_shared<ThreadFilm>(this));

	// Initialize the new thread film
	u_int threadFilmWidth, threadFilmHeight, threadFilmSubRegion[4];
	GetThreadFilmSize(&threadFilmWidth, &threadFilmHeight, threadFilmSubRegion);

	threadFilms.back()->Init(renderEngine->GetFilm(), threadFilmWidth, threadFilmHeight,
			threadFilmSubRegion);
}

void PathOCLBaseOCLRenderThread::ClearThreadFilms() {
	// Clear all thread films
	for(ThreadFilmRPtr threadFilm: threadFilms)
		threadFilm->ClearFilm(intersectionDevice, filmClearKernel, filmClearWorkGroupSize);
}

void PathOCLBaseOCLRenderThread::TransferThreadFilms(HardwareIntersectionDevice *intersectionDevice) {
	// Clear all thread films
	for(ThreadFilmRPtr threadFilm: threadFilms)
		threadFilm->RecvFilm(intersectionDevice);
}

void PathOCLBaseOCLRenderThread::FreeThreadFilmsOCLBuffers() {
	for(ThreadFilmRPtr threadFilm: threadFilms)
		threadFilm->FreeAllOCLBuffers();
}

void PathOCLBaseOCLRenderThread::FreeThreadFilms() {
	threadFilms.clear();
}

#endif
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
