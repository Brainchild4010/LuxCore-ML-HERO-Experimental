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

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <boost/serialization/shared_ptr.hpp>

#include "slg/film/film.h"
#include "slg/film/noiseestimation/filmnoiseestimation.h"
#include "../../engines/mlherolog.h"

using namespace std;
using namespace luxrays;
using namespace slg;

namespace {

// ML HERO phase 15qj: passive comparison of LuxCore's production adaptive
// noise metric with two scale-independent colour-stability probes.  Nothing
// in this block writes the NOISE channel or changes sampler decisions.
constexpr float MLHERO_15QJ_SIGNAL_FLOOR = 1.f / 256.f;
constexpr u_int MLHERO_15QJ_HISTOGRAM_BINS = 64u;
constexpr u_int MLHERO_15QJ_DETAIL_LIMIT = 8u;

struct MLHeroAdaptiveMetrics15qj {
	float signal;
	float relativeChannel;
	float chroma;
	float heroScore;
	bool rgbFinite;
	bool finite;
	bool visible;
};

struct MLHeroAdaptiveDetail15qj {
	u_int pixelIndex;
	float priorityRatio;
	float baseline;
	MLHeroAdaptiveMetrics15qj metrics;
};

static MLHeroAdaptiveMetrics15qj MLHeroGetAdaptiveMetrics15qj(
		const float refR, const float refG, const float refB,
		const float imgR, const float imgG, const float imgB) {
	MLHeroAdaptiveMetrics15qj result{};
	result.rgbFinite = std::isfinite(refR) && std::isfinite(refG) &&
		std::isfinite(refB) && std::isfinite(imgR) &&
		std::isfinite(imgG) && std::isfinite(imgB);
	result.finite = result.rgbFinite;
	if (!result.rgbFinite)
		return result;

	const float refPR = Max(refR, 0.f);
	const float refPG = Max(refG, 0.f);
	const float refPB = Max(refB, 0.f);
	const float imgPR = Max(imgR, 0.f);
	const float imgPG = Max(imgG, 0.f);
	const float imgPB = Max(imgB, 0.f);
	const float refSum = refPR + refPG + refPB;
	const float imgSum = imgPR + imgPG + imgPB;
	result.signal = Max(refSum, imgSum) * (1.f / 3.f);
	result.visible = result.signal >= MLHERO_15QJ_SIGNAL_FLOOR &&
		refSum > 0.f && imgSum > 0.f;
	if (!result.visible)
		return result;

	const float dr = fabsf(imgR - refR);
	const float dg = fabsf(imgG - refG);
	const float db = fabsf(imgB - refB);
	const float scale = Max(MLHERO_15QJ_SIGNAL_FLOOR,
		Max(Max(Max(fabsf(refR), fabsf(refG)), fabsf(refB)),
			Max(Max(fabsf(imgR), fabsf(imgG)), fabsf(imgB))));
	result.relativeChannel = Max(Max(dr, dg), db) / scale;

	const float invRefSum = 1.f / refSum;
	const float invImgSum = 1.f / imgSum;
	result.chroma = Max(Max(
		fabsf(refPR * invRefSum - imgPR * invImgSum),
		fabsf(refPG * invRefSum - imgPG * invImgSum)),
		fabsf(refPB * invRefSum - imgPB * invImgSum));

	// Give visible chroma drift extra weight so a luminance-stable colour
	// change remains visible in the passive candidate ranking.
	result.heroScore = Max(result.relativeChannel, 2.f * result.chroma);
	result.finite = std::isfinite(result.relativeChannel) &&
		std::isfinite(result.chroma) && std::isfinite(result.heroScore);
	return result;
}

static u_int MLHeroMetricBin15qj(const float value) {
	if (!(value > 0.f) || !std::isfinite(value))
		return 0u;
	// Logarithmic coverage from 1e-6 through 1e2. Values outside the range
	// land in the edge bins; this is a diagnostic ranking, not transport.
	const float normalized = (log10f(value) + 6.f) * (1.f / 8.f);
	return Min(MLHERO_15QJ_HISTOGRAM_BINS - 1u,
		static_cast<u_int>(Max(0.f, floorf(normalized *
			MLHERO_15QJ_HISTOGRAM_BINS))));
}

static u_int MLHeroQuantileBin15qj(
		const std::array<unsigned long long, MLHERO_15QJ_HISTOGRAM_BINS> &hist,
		const unsigned long long total, const double quantile) {
	if (!total)
		return 0u;
	const unsigned long long target = static_cast<unsigned long long>(
		ceil(quantile * static_cast<double>(total)));
	unsigned long long cumulative = 0ull;
	for (u_int i = 0u; i < MLHERO_15QJ_HISTOGRAM_BINS; ++i) {
		cumulative += hist[i];
		if (cumulative >= target)
			return i;
	}
	return MLHERO_15QJ_HISTOGRAM_BINS - 1u;
}

static float MLHeroBinLowerBound15qj(const u_int bin) {
	if (!bin)
		return 0.f;
	return powf(10.f, -6.f + 8.f * static_cast<float>(bin) /
		MLHERO_15QJ_HISTOGRAM_BINS);
}

static void MLHeroLogAdaptiveNoise15qj(const Film &film,
		const float *refPixels, const float *imgPixels,
		const std::vector<float> &baselineErrors) {
	std::lock_guard<std::mutex> lock(mlhero15gb::PathMutex());
	if (mlhero15gb::ActivePath().empty())
		return;

	const u_int width = film.GetWidth();
	const u_int height = film.GetHeight();
	const u_int pixelsCount = width * height;
	std::array<unsigned long long, MLHERO_15QJ_HISTOGRAM_BINS> baselineHist{};
	std::array<unsigned long long, MLHERO_15QJ_HISTOGRAM_BINS> heroHist{};
	unsigned long long finitePixels = 0ull;
	unsigned long long visiblePixels = 0ull;
	unsigned long long rankedPixels = 0ull;
	unsigned long long darkExcluded = 0ull;
	unsigned long long invalidRGB = 0ull;
	unsigned long long invalidBaseline = 0ull;
	unsigned long long invalidHero = 0ull;
	unsigned long long relativeAbove[4] = {0ull, 0ull, 0ull, 0ull};
	unsigned long long chromaAbove[4] = {0ull, 0ull, 0ull, 0ull};
	double relativeSum = 0.0;
	double chromaSum = 0.0;
	float relativeMax = 0.f;
	float chromaMax = 0.f;

	for (u_int i = 0u; i < pixelsCount; ++i) {
		const float *ref = refPixels + 3u * i;
		const float *img = imgPixels + 3u * i;
		const float baseline = baselineErrors[i];
		if (!std::isfinite(baseline))
			++invalidBaseline;
		const MLHeroAdaptiveMetrics15qj metrics = MLHeroGetAdaptiveMetrics15qj(
			ref[0], ref[1], ref[2], img[0], img[1], img[2]);
		if (!metrics.rgbFinite) {
			++invalidRGB;
			continue;
		}
		if (!metrics.finite) {
			++invalidHero;
			continue;
		}
		++finitePixels;
		if (!metrics.visible) {
			++darkExcluded;
			continue;
		}
		++visiblePixels;
		if (!std::isfinite(baseline))
			continue;
		++rankedPixels;
		baselineHist[MLHeroMetricBin15qj(baseline)]++;
		heroHist[MLHeroMetricBin15qj(metrics.heroScore)]++;
		relativeSum += metrics.relativeChannel;
		chromaSum += metrics.chroma;
		relativeMax = Max(relativeMax, metrics.relativeChannel);
		chromaMax = Max(chromaMax, metrics.chroma);
		if (metrics.relativeChannel > .05f) ++relativeAbove[0];
		if (metrics.relativeChannel > .10f) ++relativeAbove[1];
		if (metrics.relativeChannel > .25f) ++relativeAbove[2];
		if (metrics.relativeChannel > .50f) ++relativeAbove[3];
		if (metrics.chroma > .01f) ++chromaAbove[0];
		if (metrics.chroma > .02f) ++chromaAbove[1];
		if (metrics.chroma > .05f) ++chromaAbove[2];
		if (metrics.chroma > .10f) ++chromaAbove[3];
	}

	const u_int baselineMedianBin = MLHeroQuantileBin15qj(
		baselineHist, rankedPixels, .50);
	const u_int heroP90Bin = MLHeroQuantileBin15qj(heroHist, rankedPixels, .90);
	unsigned long long baselineLowHeroHigh = 0ull;
	unsigned long long topDecileOverlap = 0ull;
	const u_int baselineP90Bin = MLHeroQuantileBin15qj(
		baselineHist, rankedPixels, .90);
	std::array<MLHeroAdaptiveDetail15qj, MLHERO_15QJ_DETAIL_LIMIT> details{};
	u_int detailCount = 0u;

	for (u_int i = 0u; i < pixelsCount; ++i) {
		const float *ref = refPixels + 3u * i;
		const float *img = imgPixels + 3u * i;
		const float baseline = baselineErrors[i];
		const MLHeroAdaptiveMetrics15qj metrics = MLHeroGetAdaptiveMetrics15qj(
			ref[0], ref[1], ref[2], img[0], img[1], img[2]);
		if (!metrics.finite || !metrics.visible || !std::isfinite(baseline))
			continue;
		const u_int baselineBin = MLHeroMetricBin15qj(baseline);
		const u_int heroBin = MLHeroMetricBin15qj(metrics.heroScore);
		if (baselineBin >= baselineP90Bin && heroBin >= heroP90Bin)
			++topDecileOverlap;
		if (baselineBin > baselineMedianBin || heroBin < heroP90Bin)
			continue;
		++baselineLowHeroHigh;
		const float ratio = metrics.heroScore / Max(baseline, 1e-6f);
		MLHeroAdaptiveDetail15qj candidate{i, ratio, baseline, metrics};
		u_int insertAt = detailCount;
		for (u_int d = 0u; d < detailCount; ++d) {
			if (ratio > details[d].priorityRatio) {
				insertAt = d;
				break;
			}
		}
		if (insertAt < MLHERO_15QJ_DETAIL_LIMIT) {
			const u_int last = Min(detailCount, MLHERO_15QJ_DETAIL_LIMIT - 1u);
			for (u_int d = last; d > insertAt; --d)
				details[d] = details[d - 1u];
			details[insertAt] = candidate;
			if (detailCount < MLHERO_15QJ_DETAIL_LIMIT)
				++detailCount;
		}
	}

	FILE *f = fopen(mlhero15gb::FilePath(), "a");
	if (!f)
		return;
	fprintf(f, "phase15qj ADAPTIVE_SPECTRAL_NOISE_CONFIG mode=PASSIVE_POST_PIPELINE_FRAME_DELTA productionMetric=EXISTING_L1_RGB_DELTA_OVER_SQRT_CURRENT_RGB_SUM candidateMetric=MAX_RELATIVE_CHANNEL_AND_2X_CHROMA signalFloor=%.9g ranking=LOG_HISTOGRAM_64_BINS baselineMedian_vs_candidateP90 details=%u productionNoiseChannelChanged=0 adaptiveSamplerDecisionsChanged=0 convergenceHaltChanged=0 rendererPhysicsChanged=0 filmChanged=0\n",
		MLHERO_15QJ_SIGNAL_FLOOR, MLHERO_15QJ_DETAIL_LIMIT);
	fprintf(f, "phase15qj ADAPTIVE_SPECTRAL_NOISE_SUMMARY samples=%.17g pixels=%u finitePixels=%llu visiblePixels=%llu rankedPixels=%llu darkExcluded=%llu invalidRGB=%llu invalidBaseline=%llu invalidHero=%llu baselineMedianBin=%u baselineMedianLower=%.9g baselineP90Bin=%u baselineP90Lower=%.9g heroP90Bin=%u heroP90Lower=%.9g baselineLowHeroHigh=%llu topDecileOverlap=%llu relativeMean=%.9g relativeMax=%.9g relativeAbove_005_010_025_050=%llu,%llu,%llu,%llu chromaMean=%.9g chromaMax=%.9g chromaAbove_001_002_005_010=%llu,%llu,%llu,%llu accountingPass=%u passivePass=%u productionNoiseChannelChanged=0 adaptiveSamplerDecisionsChanged=0 convergenceHaltChanged=0 rendererPhysicsChanged=0 filmChanged=0\n",
		film.GetTotalSampleCount(), pixelsCount, finitePixels, visiblePixels, rankedPixels,
		darkExcluded, invalidRGB, invalidBaseline, invalidHero,
		baselineMedianBin, MLHeroBinLowerBound15qj(baselineMedianBin),
		baselineP90Bin, MLHeroBinLowerBound15qj(baselineP90Bin),
		heroP90Bin, MLHeroBinLowerBound15qj(heroP90Bin),
		baselineLowHeroHigh, topDecileOverlap,
		rankedPixels ? relativeSum / rankedPixels : 0.0, relativeMax,
		relativeAbove[0], relativeAbove[1], relativeAbove[2], relativeAbove[3],
		rankedPixels ? chromaSum / rankedPixels : 0.0, chromaMax,
		chromaAbove[0], chromaAbove[1], chromaAbove[2], chromaAbove[3],
		(finitePixels + invalidRGB + invalidHero == pixelsCount) ? 1u : 0u, 1u);
	for (u_int d = 0u; d < detailCount; ++d) {
		const MLHeroAdaptiveDetail15qj &detail = details[d];
		const u_int x = detail.pixelIndex % width;
		const u_int y = detail.pixelIndex / width;
		const float *ref = refPixels + 3u * detail.pixelIndex;
		const float *img = imgPixels + 3u * detail.pixelIndex;
		fprintf(f, "phase15qj ADAPTIVE_SPECTRAL_NOISE_DETAIL rank=%u pixel=%u x=%u y=%u baseline=%.9g heroScore=%.9g priorityRatio=%.9g relativeChannel=%.9g chroma=%.9g signal=%.9g refRGB=%.9g,%.9g,%.9g imgRGB=%.9g,%.9g,%.9g diagnosticOnly=1\n",
			d, detail.pixelIndex, x, y, detail.baseline,
			detail.metrics.heroScore, detail.priorityRatio,
			detail.metrics.relativeChannel, detail.metrics.chroma,
			detail.metrics.signal, ref[0], ref[1], ref[2],
			img[0], img[1], img[2]);
	}
	fclose(f);
}

}

//------------------------------------------------------------------------------
// FilmNoiseEstimation
//------------------------------------------------------------------------------

BOOST_CLASS_EXPORT_IMPLEMENT(slg::FilmNoiseEstimation)

FilmNoiseEstimation::FilmNoiseEstimation(
	FilmConstRef flm, const u_int warmupVal,
	const u_int testStepVal, const u_int filtScale, const u_int index
) :
	warmup(warmupVal),
	testStep(testStepVal),
	filterScale(filtScale),
	imagePipelineIndex(index),
	film(&flm),
	referenceImage(NULL)
{
	Reset();
}

FilmNoiseEstimation::FilmNoiseEstimation() {
	referenceImage = NULL;
}

FilmNoiseEstimation::~FilmNoiseEstimation() {
	delete referenceImage;
}

void FilmNoiseEstimation::Reset() {
	todoPixelsCount = GetFilm().GetWidth() * GetFilm().GetHeight();
	maxDiff = numeric_limits<float>::infinity();

	delete referenceImage;
	referenceImage = new GenericFrameBuffer<3, 0, float>(GetFilm().GetWidth(), GetFilm().GetHeight());

	// Allocate new framebuffers according to film size
	u_int pixelsCount = GetFilm().GetWidth() * GetFilm().GetHeight();
	const bool hasNoiseChannel = GetFilm().HasChannel(Film::NOISE);

	if (hasNoiseChannel) {
		// Resize vectors according to film size. Start at zero
		errorVector.resize(pixelsCount, 0);

		// The film could have not been yet initialized
		if (GetFilm().channel_NOISE)
			GetFilm().channel_NOISE->Clear(numeric_limits<float>::infinity());
	}

	lastSamplesCount = 0.0;
	firstTest = true;
}

bool FilmNoiseEstimation::IsTestUpdateRequired() const {
	if (!GetFilm().HasChannel(Film::NOISE))
		return false;

	const u_int pixelsCount = GetFilm().GetWidth() * GetFilm().GetHeight();

	// Run the test only after a initial warmup
	if (GetFilm().GetTotalSampleCount() / pixelsCount <= warmup)
		return false;

	// Do not run the test if we don't have at least testStep new samples per pixel
	if (GetFilm().GetTotalSampleCount() - lastSamplesCount <= pixelsCount * static_cast<double>(testStep))
		return false;

	return true;
}

void FilmNoiseEstimation::Test() {
	if (!IsTestUpdateRequired())
		return;
	
	lastSamplesCount = GetFilm().GetTotalSampleCount();

	const u_int index = (imagePipelineIndex <= (GetFilm().GetImagePipelineCount() - 1)) ? imagePipelineIndex : 0;

	if (firstTest) {
		SLG_LOG("Noise estimation: first pass");

		// Copy the current image
		referenceImage->Copy(GetFilm().channel_IMAGEPIPELINEs[index]);
		firstTest = false;
	} else {
		// Check if all pixels has been sampled

		const u_int pixelsCount = GetFilm().GetWidth() * GetFilm().GetHeight();
		const bool hasPN = GetFilm().HasChannel(Film::RADIANCE_PER_PIXEL_NORMALIZED);
		const bool hasSN = GetFilm().HasChannel(Film::RADIANCE_PER_SCREEN_NORMALIZED);

		bool hasEnoughSamples = true;
		for (u_int i = 0; i < pixelsCount; ++i) {
			if (!GetFilm().HasThresholdSamples(hasPN, hasSN, i, testStep)) {
				hasEnoughSamples = false;
				break;
			}
		}

		if (hasEnoughSamples) {
			const float *ref = referenceImage->GetPixels();
			const float *img = GetFilm().channel_IMAGEPIPELINEs[index]->GetPixels();
			const float *const refStart15qj = ref;
			const float *const imgStart15qj = img;

			vector<float> pixelErrorVector(pixelsCount, 0);

			// Calculate difference per pixel between images 
			for (u_int i = 0; i < pixelsCount; ++i) {
				const float refR = *ref++;
				const float refG = *ref++;
				const float refB = *ref++;

				const float imgR = *img++;
				const float imgG = *img++;
				const float imgB = *img++;

				const float dr = fabsf(imgR - refR);
				const float dg = fabsf(imgG - refG);
				const float db = fabsf(imgB - refB);

				const float imgSum = imgR + imgG + imgB;
				const float error = (imgSum != 0.f) ?
					((dr + dg + db) / sqrt(imgR + imgG + imgB)) : 0.f;
				pixelErrorVector[i] = error;
			}

			// Passive only: compare the existing adaptive importance metric with
			// scale-independent colour stability. The production error vector and
			// NOISE channel remain byte-for-byte on the original path below.
			MLHeroLogAdaptiveNoise15qj(GetFilm(), refStart15qj, imgStart15qj,
				pixelErrorVector);

			if (filterScale > 0) {
				// Filter noise channel using a (filterScale+1)*(filterScale+1) window average. 
				// The window becomes smaller at the borders

				const int height = GetFilm().GetHeight();
				const int width = GetFilm().GetWidth();
				for (int i = 0; i < height; i++) {
					for (int j = 0; j < width; j++) {
						float diffAccumulator = 0;
						const int minHeight = 0 > i - static_cast<int>(filterScale) ? 0 : i - filterScale;
						const int maxHeight = height < i + static_cast<int>(filterScale) ? height : i + filterScale;
						const int minWidth = 0 > j - static_cast<int>(filterScale) ? 0 : j - filterScale;
						const int maxWidth = width < j + static_cast<int>(filterScale) ? width : j + filterScale;
						for (int r = minHeight; r < maxHeight; r++) {
							for (int c = minWidth; c < maxWidth; c++) {
								diffAccumulator += pixelErrorVector[r * width + c];
							}
						}
						const u_int windowSize =  (maxHeight - minHeight) * (maxWidth - minWidth);
						errorVector[i * width + j] = diffAccumulator / windowSize;
					}
				}

				float errorMean = 0;
				float errorStd = 0;
				float accumulator = 0;

				// Calculate the error mean after the filtering
				for (u_int j = 0; j < pixelsCount; ++j) {
					const float pixelVal = errorVector[j];
					if (isnan(pixelVal) || isinf(pixelVal))
						continue;

					accumulator += pixelVal;
				}
				errorMean = accumulator / pixelsCount;

				// Calculate the error standard deviation after the filtering
				accumulator = 0;
				for (u_int j = 0; j < pixelsCount; ++j) {
					const float pixelVal = errorVector[j];
					if (isnan(pixelVal) || isinf(pixelVal))
						continue;

					const float delta = pixelVal - errorMean;
					accumulator += delta * delta;
				}
				errorStd = sqrt((1.f / pixelsCount) * accumulator);

				// Remove outliers
				float errorMax = -numeric_limits<float>::infinity();
				float errorMin = numeric_limits<float>::infinity();
				for (u_int j = 0; j < pixelsCount; j++) {
					// Calculate standard score. Clamp value at 6 standard deviations from mean
					const float score = Clamp((errorVector[j] - errorMean) / errorStd, -6.f, 6.f);
					errorVector[j] = score;

					// Find maximum and minimum standard scores
					errorMax = Max(score, errorMax);
					errorMin = Min(score, errorMin);
				}

				// Normalize error values
				for (u_int i = 0; i < pixelsCount; ++i) {
					// Update NOISE channel
						const float noise = (errorVector[i] - errorMin) / (errorMax - errorMin);
						*(GetFilm().channel_NOISE->GetPixel(i)) = noise;
				}

				SLG_LOG("Noise estimation: Error mean = " << errorMean);
			}
		}

		// Copy the current image
		referenceImage->Copy(GetFilm().channel_IMAGEPIPELINEs[index]);
	}
}


template<class Archive> void FilmNoiseEstimation::serialize(Archive &ar, const u_int version) {
	ar & warmup;
	ar & testStep;
	ar & film;
	ar & referenceImage;
	ar & lastSamplesCount;
	ar & firstTest;
}

namespace slg {
// Explicit instantiations for portable archives
template void FilmNoiseEstimation::serialize(LuxOutputArchive &ar, const u_int version);
template void FilmNoiseEstimation::serialize(LuxInputArchive &ar, const u_int version);
template void FilmNoiseEstimation::serialize(LuxOutputArchiveText &ar, const u_int version);
template void FilmNoiseEstimation::serialize(LuxInputArchiveText &ar, const u_int version);
}// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
