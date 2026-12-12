#pragma once

#include <algorithm>

#include "luxrays/core/color/color.h"

namespace slg::mlhero15sy {

// Preserve a flat spectrum for the neutral part of a glass transport weight.
// Convert only the remaining chroma, so arbitrarily small RGB differences
// cannot switch the entire weight to a different spectral shape.
template <typename ChromaticBasis>
float SampleGlassColor(const luxrays::Spectrum &rgb, const float wavelength, ChromaticBasis sampleChromatic) {
	const float neutral = std::min({rgb.c[0], rgb.c[1], rgb.c[2]});
	if (rgb.c[0] == rgb.c[1] && rgb.c[1] == rgb.c[2])
		return neutral;
	return neutral + sampleChromatic(rgb - luxrays::Spectrum(neutral), wavelength);
}

} // namespace slg::mlhero15sy
