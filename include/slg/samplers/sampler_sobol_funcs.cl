#line 2 "sampler_sobol_funcs.cl"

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

//------------------------------------------------------------------------------
// Sobol Sequence
//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE uint SobolSequence_SobolDimension(
		__global const uint* restrict sobolDirections,
		const uint index, const uint dimension) {
	const uint offset = dimension * SOBOL_BITS;
	uint result = 0;
	uint i = index;

	for (uint j = 0; i; i >>= 1, j++) {
		if (i & 1)
			result ^= sobolDirections[offset + j];
	}

	return result;
}

OPENCL_FORCE_INLINE float SobolSequence_GetSample(
		__global const uint* restrict sobolDirections,
		const uint pass, const uint rngPass, const float rng0, const float rng1,
		const uint index) {
	// I scramble pass too in order avoid correlations visible with LIGHTCPU and PATHCPU
	const uint iResult = SobolSequence_SobolDimension(sobolDirections, pass + rngPass, index);
	const float fResult = iResult * (1.f / 0xffffffffu);

	// Cranley-Patterson rotation to reduce visible regular patterns
	const float shift = (index & 1) ? rng0 : rng1;
	const float val = fResult + shift;

	return val - floor(val);
}

//------------------------------------------------------------------------------
// Sobol Sampler Kernel
//------------------------------------------------------------------------------

#define SOBOLSAMPLER_TOTAL_U_SIZE 2

OPENCL_FORCE_INLINE __global uint *SobolSampler_GetPassesPtr(__global SobolSamplerSharedData *samplerSharedData) {
	// Sobol pass array is appended at the end of slg::ocl::SobolSamplerSharedData
	return (__global uint *)(
			(__global char *)samplerSharedData +
			sizeof(SobolSamplerSharedData));
}

OPENCL_FORCE_INLINE __global const uint* restrict SobolSampler_GetSobolDirectionsPtr(__global SobolSamplerSharedData *samplerSharedData) {
	// Sobol directions array is appended at the end of slg::ocl::SobolSamplerSharedData + all pass values
	return (__global uint *)(
			(__global char *)samplerSharedData +
			sizeof(SobolSamplerSharedData) +
			sizeof(uint) * samplerSharedData->filmRegionPixelCount);
}

//------------------------------------------------------------------------------
// Passive GPU ZSobol diagnostics
//------------------------------------------------------------------------------

#define GPU_ZSOBOL_BITS 52
#define GPU_ZSOBOL_GENERATOR_DIMENSIONS 2

OPENCL_FORCE_INLINE __global const uint *GPUZSobol_GetDirectionsPtr(
		__global SobolSamplerSharedData *samplerSharedData) {
	return SobolSampler_GetSobolDirectionsPtr(samplerSharedData) +
		samplerSharedData->sobolDirectionCount * SOBOL_BITS;
}

OPENCL_FORCE_INLINE __global GPUZSobolDiagnostic *GPUZSobol_GetDiagnosticPtr(
		__global SobolSamplerSharedData *samplerSharedData) {
	return (__global GPUZSobolDiagnostic *)(GPUZSobol_GetDirectionsPtr(samplerSharedData) +
		GPU_ZSOBOL_GENERATOR_DIMENSIONS * GPU_ZSOBOL_BITS);
}

OPENCL_FORCE_INLINE ulong GPUZSobol_MixBits(ulong value) {
	value ^= value >> 30;
	value *= (ulong)0xbf58476d1ce4e5b9ULL;
	value ^= value >> 27;
	value *= (ulong)0x94d049bb133111ebULL;
	value ^= value >> 31;
	return value;
}

OPENCL_FORCE_INLINE uint GPUZSobol_ReverseBits32(uint value) {
	value = ((value & 0x55555555u) << 1) | ((value >> 1) & 0x55555555u);
	value = ((value & 0x33333333u) << 2) | ((value >> 2) & 0x33333333u);
	value = ((value & 0x0f0f0f0fu) << 4) | ((value >> 4) & 0x0f0f0f0fu);
	return (value << 24) | ((value & 0xff00u) << 8) |
		((value >> 8) & 0xff00u) | (value >> 24);
}

OPENCL_FORCE_INLINE uint GPUZSobol_FastOwenScramble(uint value, const uint seed) {
	value = GPUZSobol_ReverseBits32(value);
	value ^= value * 0x3d20adeau;
	value += seed;
	value *= (seed >> 16) | 1u;
	value ^= value * 0x05526c56u;
	value ^= value * 0x53a22864u;
	return GPUZSobol_ReverseBits32(value);
}

OPENCL_FORCE_INLINE ulong GPUZSobol_Part1By1(const uint value) {
	ulong result = value;
	result = (result | (result << 16)) & (ulong)0x0000ffff0000ffffULL;
	result = (result | (result << 8)) & (ulong)0x00ff00ff00ff00ffULL;
	result = (result | (result << 4)) & (ulong)0x0f0f0f0f0f0f0f0fULL;
	result = (result | (result << 2)) & (ulong)0x3333333333333333ULL;
	result = (result | (result << 1)) & (ulong)0x5555555555555555ULL;
	return result;
}

OPENCL_FORCE_INLINE ulong GPUZSobol_GetMortonIndex(const uint pixelX,
		const uint pixelY, const uint pass, const uint log2SamplesPerPixel) {
	return ((GPUZSobol_Part1By1(pixelX) | (GPUZSobol_Part1By1(pixelY) << 1)) <<
		log2SamplesPerPixel) | pass;
}

// ZSobol doesn't use SobolSample::rngPass/rng0 for sample generation. Reuse
// their 64 bits to keep the extended Morton index for the complete path. This
// avoids rebuilding it from pixel X/Y for every requested dimension without
// increasing the per-task sample footprint.
OPENCL_FORCE_INLINE void GPUZSobol_StoreMortonIndex(
		__global SobolSample *sample, const ulong mortonIndex) {
	sample->rngPass = (uint)mortonIndex;
	sample->rng0 = as_float((uint)(mortonIndex >> 32));
}

OPENCL_FORCE_INLINE ulong GPUZSobol_LoadMortonIndex(
		__global const SobolSample *sample) {
	return (ulong)sample->rngPass | ((ulong)as_uint(sample->rng0) << 32);
}

OPENCL_FORCE_INLINE uint GPUZSobol_PermuteDigit(const uint permutation,
		const uint digit) {
	// PBRT's 24 permutations, packed as two bits per input digit.
	uint packed;
	switch (permutation) {
		case 0u: packed = 0xe4u; break; case 1u: packed = 0xb4u; break;
		case 2u: packed = 0xd8u; break; case 3u: packed = 0x78u; break;
		case 4u: packed = 0x6cu; break; case 5u: packed = 0x9cu; break;
		case 6u: packed = 0xe1u; break; case 7u: packed = 0xb1u; break;
		case 8u: packed = 0xc9u; break; case 9u: packed = 0x39u; break;
		case 10u: packed = 0x2du; break; case 11u: packed = 0x8du; break;
		case 12u: packed = 0xc6u; break; case 13u: packed = 0x36u; break;
		case 14u: packed = 0xd2u; break; case 15u: packed = 0x72u; break;
		case 16u: packed = 0x4eu; break; case 17u: packed = 0x1eu; break;
		case 18u: packed = 0x27u; break; case 19u: packed = 0x87u; break;
		case 20u: packed = 0x1bu; break; case 21u: packed = 0x4bu; break;
		case 22u: packed = 0x63u; break; default: packed = 0x93u; break;
	}
	return (packed >> (2u * digit)) & 3u;
}

OPENCL_FORCE_INLINE ulong GPUZSobol_PermuteIndex(const ulong mortonIndex,
		const uint dimension, const uint log2SamplesPerPixel,
		const uint base4Digits) {
	ulong sampleIndex = 0;
	const bool oddLog2Samples = (log2SamplesPerPixel & 1u) != 0u;
	const int lastDigit = oddLog2Samples ? 1 : 0;
	const uint dimensionKey = 0x55555555u * dimension;

	for (int i = (int)base4Digits - 1; i >= lastDigit; --i) {
		const int digitShift = 2 * i - (oddLog2Samples ? 1 : 0);
		uint digit = (uint)((mortonIndex >> digitShift) & 3u);
		const ulong higherDigits = mortonIndex >> (digitShift + 2);
		const uint permutation = (uint)((GPUZSobol_MixBits(
			higherDigits ^ (ulong)dimensionKey) >> 24) % 24u);
		digit = GPUZSobol_PermuteDigit(permutation, digit);
		sampleIndex |= (ulong)digit << digitShift;
	}

	if (oddLog2Samples) {
		const uint digit = (uint)(mortonIndex & 1u);
		sampleIndex |= digit ^ (uint)(GPUZSobol_MixBits(
			(mortonIndex >> 1) ^ (ulong)dimensionKey) & 1u);
	}
	return sampleIndex;
}

OPENCL_FORCE_INLINE uint GPUZSobol_GetRawSample(
		__global const uint *directions, ulong sampleIndex,
		const uint generatorDimension) {
	uint result = 0u;
	const uint offset = generatorDimension * GPU_ZSOBOL_BITS;
	for (uint column = 0u; sampleIndex; sampleIndex >>= 1u, ++column) {
		if (sampleIndex & 1u)
			result ^= directions[offset + column];
	}
	return result;
}

OPENCL_FORCE_INLINE float GPUZSobol_GetValue(__global const uint *directions,
		const ulong sampleIndex, const uint generatorDimension,
		const uint scrambleSeed) {
	const uint raw = GPUZSobol_GetRawSample(directions, sampleIndex,
		generatorDimension);
	const uint scrambled = GPUZSobol_FastOwenScramble(raw, scrambleSeed);
	return fmin((float)scrambled * (1.f / 4294967296.f),
		0.999999940395355224609375f);
}

OPENCL_FORCE_INLINE void GPUZSobol_GetProductionMapping(const uint dimension,
		uint *indexDimension, uint *generatorDimension) {
	*indexDimension = dimension;
	*generatorDimension = 0u;
	if ((dimension == IDX_SCREEN_Y) || (dimension == IDX_DOF_Y)) {
		*indexDimension = dimension - 1u;
		*generatorDimension = 1u;
	} else if (dimension >= IDX_BSDF_OFFSET) {
		const uint relative = (dimension - IDX_BSDF_OFFSET) % VERTEX_SAMPLE_SIZE;
		if ((relative == IDX_BSDF_Y) || (relative == IDX_DIRECTLIGHT_Y) ||
				(relative == IDX_DIRECTLIGHT_W)) {
			*indexDimension = dimension - 1u;
			*generatorDimension = 1u;
		}
	}
}

OPENCL_FORCE_INLINE float GPUZSobol_GetProductionValue(
		__global SobolSamplerSharedData *samplerSharedData,
		const ulong mortonIndex, const uint dimension) {
	uint indexDimension, generatorDimension;
	GPUZSobol_GetProductionMapping(dimension, &indexDimension,
		&generatorDimension);
	const ulong sampleIndex = GPUZSobol_PermuteIndex(mortonIndex,
		indexDimension, samplerSharedData->zsobolLog2SamplesPerPixel,
		samplerSharedData->zsobolBase4Digits);
	const uint seed = (uint)GPUZSobol_MixBits(
		((ulong)samplerSharedData->seedBase << 32) | dimension);
	return GPUZSobol_GetValue(GPUZSobol_GetDirectionsPtr(samplerSharedData),
		sampleIndex, generatorDimension, seed);
}

// Generate a native ZSobol 2D pair with one hierarchical index permutation.
// This is bit-identical to two scalar calls because each coordinate keeps its
// original logical-dimension seed and Sobol generator dimension.
OPENCL_FORCE_INLINE void GPUZSobol_GetProductionPair(
		__global SobolSamplerSharedData *samplerSharedData,
		const ulong mortonIndex, const uint firstDimension,
		float *u0, float *u1) {
	const ulong sampleIndex = GPUZSobol_PermuteIndex(mortonIndex,
		firstDimension, samplerSharedData->zsobolLog2SamplesPerPixel,
		samplerSharedData->zsobolBase4Digits);
	const ulong seedKey = (ulong)samplerSharedData->seedBase << 32;
	const uint seed0 = (uint)GPUZSobol_MixBits(seedKey | firstDimension);
	const uint seed1 = (uint)GPUZSobol_MixBits(seedKey | (firstDimension + 1u));
	__global const uint *directions = GPUZSobol_GetDirectionsPtr(samplerSharedData);
	*u0 = GPUZSobol_GetValue(directions, sampleIndex, 0u, seed0);
	*u1 = GPUZSobol_GetValue(directions, sampleIndex, 1u, seed1);
}

OPENCL_FORCE_INLINE bool GPUZSobol_Is2DStart(const uint dimension) {
	if ((dimension == IDX_SCREEN_X) || (dimension == IDX_DOF_X))
		return true;
	if (dimension < IDX_BSDF_OFFSET)
		return false;
	const uint relative = (dimension - IDX_BSDF_OFFSET) % VERTEX_SAMPLE_SIZE;
	return (relative == IDX_BSDF_X) || (relative == IDX_DIRECTLIGHT_X) ||
		(relative == IDX_DIRECTLIGHT_Z);
}

#define GPU_ZSOBOL_DIAGNOSTIC_CHECKPOINT_COUNT 6u
#define GPU_ZSOBOL_DIAGNOSTIC_SELECTED_DIMENSION_COUNT 9u

OPENCL_FORCE_INLINE int GPUZSobol_GetDiagnosticCheckpoint(const uint pass) {
	switch (pass) {
		case 32u: return 0;
		case 33u: return 1;
		case 63u: return 2;
		case 64u: return 3;
		case 127u: return 4;
		case 255u: return 5;
		default: return -1;
	}
}

OPENCL_FORCE_INLINE int GPUZSobol_GetDiagnosticDimension(const uint dimension) {
	// Screen pair, time, DOF pair, first-vertex pass-through, BSDF pair,
	// both direct-light pairs, direct-light A and the first RR value that is
	// actually requested. RR is not necessarily dimension 13: its logical
	// dimension follows path.russianroulette.depth. Treat every RR slot as the
	// same diagnostic key so the first reachable one wins the atomic claim.
	switch (dimension) {
		case 0u: return 0;
		case 2u: return 1;
		case 3u: return 2;
		case 5u: return 3;
		case 6u: return 4;
		case 8u: return 5;
		case 10u: return 6;
		case 12u: return 7;
		default: {
			if (dimension >= IDX_BSDF_OFFSET) {
				const uint relative =
						(dimension - IDX_BSDF_OFFSET) % VERTEX_SAMPLE_SIZE;
				if (relative == IDX_RR)
					return 8;
			}
			return -1;
		}
	}
}

OPENCL_FORCE_INLINE bool GPUZSobol_ClaimDiagnosticKey(
		__global uint *seenWord, const uint mask) {
	uint oldValue = *seenWord;
	while (!(oldValue & mask)) {
		const uint previous = atomic_cmpxchg(seenWord, oldValue,
			oldValue | mask);
		if (previous == oldValue)
			return true;
		oldValue = previous;
	}
	return false;
}

OPENCL_FORCE_INLINE void GPUZSobol_CaptureDiagnostic(
		__global SobolSamplerSharedData *samplerSharedData,
		const uint pixelX, const uint pixelY, const uint pass,
		const uint dimension, const bool is2D) {
	__global GPUZSobolDiagnostic *diag = GPUZSobol_GetDiagnosticPtr(samplerSharedData);
	if (!diag->enabled)
		return;

	const int checkpoint = GPUZSobol_GetDiagnosticCheckpoint(pass);
	const int selectedDimension = GPUZSobol_GetDiagnosticDimension(dimension);
	if ((checkpoint < 0) || (selectedDimension < 0))
		return;

	// Each selected logical dimension is captured once per pass checkpoint.
	const uint captureKey = (uint)checkpoint *
		GPU_ZSOBOL_DIAGNOSTIC_SELECTED_DIMENSION_COUNT +
		(uint)selectedDimension;
	const uint word = captureKey >> 5;
	const uint mask = 1u << (captureKey & 31u);
	if (!GPUZSobol_ClaimDiagnosticKey(&diag->seenDimensions[word], mask))
		return;

	// A fixed slot per checkpoint/dimension key makes the multi-task capture
	// deterministic. The atomic claim above guarantees a single writer.
	const uint slot = captureKey;
	if (slot >= GPU_ZSOBOL_DIAGNOSTIC_CASES)
		return;
	atomic_inc(&diag->writeIndex);

	if (is2D)
		atomic_inc(&diag->captured2D);
	else
		atomic_inc(&diag->captured1D);

	__global GPUZSobolDiagnosticCase *record = &diag->cases[slot];
	record->pixelX = pixelX;
	record->pixelY = pixelY;
	record->pass = pass;
	record->dimension = dimension;
	record->flags = is2D ? 1u : 0u;
	record->sampleIndexLo = 0u;
	record->sampleIndexHi = 0u;
	record->value0Bits = 0u;
	record->value1Bits = 0u;

	if (pass >= diag->samplesPerPixel) {
		record->flags |= 2u;
		atomic_inc(&diag->domainOverflows);
		return;
	}

	const ulong mortonIndex = GPUZSobol_GetMortonIndex(pixelX, pixelY, pass,
		diag->log2SamplesPerPixel);
	const ulong sampleIndex = GPUZSobol_PermuteIndex(mortonIndex, dimension,
		diag->log2SamplesPerPixel, diag->base4Digits);
	record->sampleIndexLo = (uint)sampleIndex;
	record->sampleIndexHi = (uint)(sampleIndex >> 32);

	__global const uint *directions = GPUZSobol_GetDirectionsPtr(samplerSharedData);
	const uint seed0 = (uint)GPUZSobol_MixBits(((ulong)samplerSharedData->seedBase << 32) |
		dimension);
	const float value0 = GPUZSobol_GetValue(directions, sampleIndex, 0u, seed0);
	record->value0Bits = as_uint(value0);

	if (is2D) {
		const uint seed1 = (uint)GPUZSobol_MixBits(((ulong)samplerSharedData->seedBase << 32) |
			(dimension + 1u));
		const float value1 = GPUZSobol_GetValue(directions, sampleIndex, 1u, seed1);
		record->value1Bits = as_uint(value1);
		if (seed0 == seed1)
			atomic_inc(&diag->pairSeedCollisions);
		if (!isfinite(value1) || (value1 < 0.f) || (value1 >= 1.f))
			atomic_inc(&diag->invalidValues);
	}
	if (!isfinite(value0) || (value0 < 0.f) || (value0 >= 1.f))
		atomic_inc(&diag->invalidValues);
}

OPENCL_FORCE_INLINE float SobolSampler_GetSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		const uint index
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);

	switch (index) {
		case IDX_SCREEN_X: {
			__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];
			return samplesData[IDX_SCREEN_X];
		}
		case IDX_SCREEN_Y: {
			__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];
			return samplesData[IDX_SCREEN_Y];
		}
		default: {
			__global SobolSamplerSharedData *samplerSharedData = (__global SobolSamplerSharedData *)samplerSharedDataBuff;

			__global SobolSample *samples = (__global SobolSample *)samplesBuff;
			__global SobolSample *sample = &samples[gid];

			__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];
			if (taskConfig->sampler.type == ZSOBOL)
				return GPUZSobol_GetProductionValue(samplerSharedData,
					GPUZSobol_LoadMortonIndex(sample), index);

			__global const uint* restrict sobolDirections = SobolSampler_GetSobolDirectionsPtr(samplerSharedData);
			GPUZSobol_CaptureDiagnostic(samplerSharedData,
				(uint)floor(samplesData[IDX_SCREEN_X]),
				(uint)floor(samplesData[IDX_SCREEN_Y]), sample->pass, index,
				GPUZSobol_Is2DStart(index));

			return SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, index);	
		}
	}
}

OPENCL_FORCE_INLINE void SobolSampler_GetSample2D(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		const uint index, float *u0, float *u1
		SAMPLER_PARAM_DECL) {
	if (taskConfig->sampler.type == ZSOBOL) {
		const size_t gid = get_global_id(0);
		__global SobolSamplerSharedData *samplerSharedData =
			(__global SobolSamplerSharedData *)samplerSharedDataBuff;
		__global SobolSample *samples = (__global SobolSample *)samplesBuff;
		GPUZSobol_GetProductionPair(samplerSharedData,
			GPUZSobol_LoadMortonIndex(&samples[gid]), index, u0, u1);
	} else {
		*u0 = SobolSampler_GetSample(taskConfig, index SAMPLER_PARAM);
		*u1 = SobolSampler_GetSample(taskConfig, index + 1u SAMPLER_PARAM);
	}
}

OPENCL_FORCE_INLINE void SobolSampler_SplatSample(
		__constant const GPUTaskConfiguration* restrict taskConfig
		SAMPLER_PARAM_DECL
		FILM_PARAM_DECL
		) {
	const size_t gid = get_global_id(0);
	__global SampleResult *sampleResult = &sampleResultsBuff[gid];

	Film_AddSample(sampleResult->pixelX, sampleResult->pixelY,
			sampleResult, 1.f
			FILM_PARAM);
}

OPENCL_FORCE_INLINE void SobolSamplerSharedData_GetNewBucket(__global SobolSamplerSharedData *samplerSharedData,
		const uint bucketCount, uint *newBucketIndex, uint *seed) {
	*newBucketIndex = atomic_inc(&samplerSharedData->bucketIndex) % bucketCount;

    *seed = (samplerSharedData->seedBase + *newBucketIndex) % (0xFFFFFFFFu - 1u) + 1u;
}

OPENCL_FORCE_INLINE void SobolSampler_InitNewSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float * filmUserImportance,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);
	__constant const Sampler *sampler = &taskConfig->sampler;
	__global SobolSamplerSharedData *samplerSharedData = (__global SobolSamplerSharedData *)samplerSharedDataBuff;
	__global SobolSample *samples = (__global SobolSample *)samplesBuff;
	__global SobolSample *sample = &samples[gid];
	__global float *samplesData = &samplesDataBuff[gid * SOBOLSAMPLER_TOTAL_U_SIZE];

	const bool useZSobol = sampler->type == ZSOBOL;
	const uint bucketSize = useZSobol ? sampler->zsobol.bucketSize : sampler->sobol.bucketSize;
	const uint tileSize = useZSobol ? sampler->zsobol.tileSize : sampler->sobol.tileSize;
	const uint superSampling = useZSobol ? sampler->zsobol.superSampling : sampler->sobol.superSampling;
	const uint overlapping = useZSobol ? sampler->zsobol.overlapping : sampler->sobol.overlapping;
	
	const uint subRegionWidth = filmSubRegion1 - filmSubRegion0 + 1;
	const uint subRegionHeight = filmSubRegion3 - filmSubRegion2 + 1;

	const uint tiletWidthCount = (subRegionWidth + tileSize - 1) / tileSize;
	const uint tileHeightCount = (subRegionHeight + tileSize - 1) / tileSize;

	const uint bucketCount = overlapping * (tiletWidthCount * tileSize * tileHeightCount * tileSize + bucketSize - 1) / bucketSize;

	// Pick the pixel to render

	uint bucketIndex = sample->bucketIndex;
	uint pixelOffset = sample->pixelOffset;
	uint passOffset = sample->passOffset;

	Seed rngGeneratorSeed = sample->rngGeneratorSeed;
	for (;;) {
		passOffset++;
		if (passOffset >= superSampling) {
			pixelOffset++;
			passOffset = 0;

			if (pixelOffset >= bucketSize) {
				// Ask for a new bucket
				uint bucketSeed;
				SobolSamplerSharedData_GetNewBucket(samplerSharedData, bucketCount,
						&bucketIndex, &bucketSeed);

				sample->bucketIndex = bucketIndex;
				pixelOffset = 0;
				passOffset = 0;

				Rnd_Init(bucketSeed, &rngGeneratorSeed);
			}
		}

		// Transform the bucket index in a pixel coordinate

		const uint pixelBucketIndex = (bucketIndex / overlapping) * bucketSize + pixelOffset;
		const uint mortonCurveOffset = pixelBucketIndex % (tileSize * tileSize);
		const uint pixelTileIndex = pixelBucketIndex / (tileSize * tileSize);

		const uint subRegionPixelX = (pixelTileIndex % tiletWidthCount) * tileSize + DecodeMorton2X(mortonCurveOffset);
		const uint subRegionPixelY = (pixelTileIndex / tiletWidthCount) * tileSize + DecodeMorton2Y(mortonCurveOffset);
		if ((subRegionPixelX >= subRegionWidth) || (subRegionPixelY >= subRegionHeight)) {
			// Skip the pixels out of the film sub region
			continue;
		}

		const uint pixelX = filmSubRegion0 + subRegionPixelX;
		const uint pixelY = filmSubRegion2 + subRegionPixelY;

		if (filmNoise) {
			const float adaptiveStrength = useZSobol ? sampler->zsobol.adaptiveStrength : sampler->sobol.adaptiveStrength;

			if (adaptiveStrength > 0.f) {
				// Pixels are sampled in accordance with how far from convergence they are
				const float noise = filmNoise[pixelX + pixelY * filmWidth];

				// Factor user driven importance sampling too
				float threshold;
				if (filmUserImportance) {
					const float userImportance = filmUserImportance[pixelX + pixelY * filmWidth];

					// Noise is initialized to INFINITY at start
					if (isinf(noise))
						threshold = userImportance;
					else
						threshold = (userImportance > 0.f) ? Lerp(
							useZSobol ? sampler->zsobol.adaptiveUserImportanceWeight : sampler->sobol.adaptiveUserImportanceWeight,
							noise, userImportance) : 0.f;
				} else
					threshold = noise;

				// The floor for the pixel importance is given by the adaptiveness strength
				threshold = fmax(threshold, 1.f - adaptiveStrength);

				if (Rnd_FloatValue(seed) > threshold) {
					// Skip this pixel and try the next one

					// Workaround for preserving random number distribution behavior
					Rnd_UintValue(&rngGeneratorSeed);
					Rnd_FloatValue(&rngGeneratorSeed);
					Rnd_FloatValue(&rngGeneratorSeed);

					continue;
				}
			}
		}

		//----------------------------------------------------------------------
		// This code crashes the AMD OpenCL compiler:
		//
		// The array of fields is attached to the SamplerSharedData structure
#if !defined(LUXCORE_AMD_OPENCL)
		__global uint *pixelPasses = SobolSampler_GetPassesPtr(samplerSharedData);
		// Get the pass to do
		sample->pass = atomic_inc(&pixelPasses[subRegionPixelX + subRegionPixelY * subRegionWidth]);
#else   //----------------------------------------------------------------------
		// This one works:
		//
		// The array of fields is attached to the SamplerSharedData structure
		__global uint *pixelPass = SobolSampler_GetPassesPtr(samplerSharedData) + (subRegionPixelX + subRegionPixelY * subRegionWidth);
		// Get the pass to do
		uint oldVal, newVal;
		do {
				oldVal = *pixelPass;
				newVal = oldVal + 1;
		} while (atomic_cmpxchg(pixelPass, oldVal, newVal) != oldVal);
		sample->pass = oldVal;
#endif
		//----------------------------------------------------------------------

		// Initialize rng0 and rng1

		// Limit the number of pass skipped
		sample->rngPass = Rnd_UintValue(&rngGeneratorSeed);
		sample->rng0 = Rnd_FloatValue(&rngGeneratorSeed);
		sample->rng1 = Rnd_FloatValue(&rngGeneratorSeed);

		// Initialize IDX_SCREEN_X and IDX_SCREEN_Y sample

		if (useZSobol) {
			const ulong mortonIndex = GPUZSobol_GetMortonIndex(pixelX, pixelY,
				sample->pass, samplerSharedData->zsobolLog2SamplesPerPixel);
			GPUZSobol_StoreMortonIndex(sample, mortonIndex);
			float screenU0, screenU1;
			GPUZSobol_GetProductionPair(samplerSharedData, mortonIndex,
				IDX_SCREEN_X, &screenU0, &screenU1);
			samplesData[IDX_SCREEN_X] = pixelX + screenU0;
			samplesData[IDX_SCREEN_Y] = pixelY + screenU1;
		} else {
			__global const uint* restrict sobolDirections = SobolSampler_GetSobolDirectionsPtr(samplerSharedData);
			samplesData[IDX_SCREEN_X] = pixelX + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_X);
			samplesData[IDX_SCREEN_Y] = pixelY + SobolSequence_GetSample(sobolDirections, sample->pass, sample->rngPass, sample->rng0, sample->rng1, IDX_SCREEN_Y);
			GPUZSobol_CaptureDiagnostic(samplerSharedData, pixelX, pixelY,
				sample->pass, IDX_SCREEN_X, true);
		}
		break;
	}
	
	sample->rngGeneratorSeed = rngGeneratorSeed;

	// Save the new values
	sample->pixelOffset = pixelOffset;
	sample->passOffset = passOffset;
}

OPENCL_FORCE_INLINE void SobolSampler_NextSample(
		__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float *filmUserImportance,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
	SobolSampler_InitNewSample(taskConfig,
			filmNoise,
			filmUserImportance,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);
}

OPENCL_FORCE_INLINE bool SobolSampler_Init(__constant const GPUTaskConfiguration* restrict taskConfig,
		__global float *filmNoise,
		__global float *filmUserImportance,
		const uint filmWidth, const uint filmHeight,
		const uint filmSubRegion0, const uint filmSubRegion1,
		const uint filmSubRegion2, const uint filmSubRegion3
		SAMPLER_PARAM_DECL) {
	const size_t gid = get_global_id(0);
	__constant const Sampler *sampler = &taskConfig->sampler;
	__global SobolSample *samples = (__global SobolSample *)samplesBuff;
	__global SobolSample *sample = &samples[gid];

	const bool useZSobol = sampler->type == ZSOBOL;
	const uint bucketSize = useZSobol ? sampler->zsobol.bucketSize : sampler->sobol.bucketSize;
	sample->pixelOffset = bucketSize * bucketSize;
	sample->passOffset = useZSobol ? sampler->zsobol.superSampling : sampler->sobol.superSampling;

	SobolSampler_NextSample(taskConfig,
			filmNoise,
			filmUserImportance,
			filmWidth, filmHeight,
			filmSubRegion0, filmSubRegion1, filmSubRegion2, filmSubRegion3
			SAMPLER_PARAM);

	return true;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
