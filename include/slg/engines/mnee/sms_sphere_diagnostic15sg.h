#pragma once

#include <array>
#include <atomic>
#include <cstdio>

namespace slg::sms15sg {

enum class SeedOutcome : unsigned {
	NoGlass, Blocked, Capacity, VertexSetup, Length, InterfacePair,
	NonParallel, Material, Newton, Validation, Solved, Count
};

// 15sh BEGIN classify the first failing glass eligibility check
enum class GlassRejection : unsigned {
	None, Volume, Bump, Transparency, ReflectionTexture, TransmissionTexture, IorTexture,
	DispersionTexture, FilmTexture, Dispersion, TransmissionTint, ShadingNormal,
	NormalDerivatives, ThinFilm, Count
};
// 15sh END classify the first failing glass eligibility check

struct Region {
	const char *name;
	double minX, maxX, minY, maxY;
	std::atomic<unsigned long long> samples{0}, smsAdded{0}, mneeAdded{0}, smsCameraAdded{0},
		smsCameraReflected{0};
	std::array<std::atomic<unsigned long long>, static_cast<unsigned>(SeedOutcome::Count)> seed{};
	// 15st BEGIN pair the outcomes of alternate starts after a Newton failure
	std::array<std::array<std::atomic<unsigned long long>, 2>, 2> alternateStart{};

	void RecordAlternateStart(const bool straight, const bool random) {
		alternateStart[straight][random].fetch_add(1, std::memory_order_relaxed);
	}
	// 15st END pair the outcomes of alternate starts after a Newton failure
	// 15sh BEGIN record material rejections by cause
	std::array<std::atomic<unsigned long long>, static_cast<unsigned>(GlassRejection::Count)> glassRejections{};

	void RecordGlassRejection(const GlassRejection reason) {
		glassRejections[static_cast<unsigned>(reason)].fetch_add(1, std::memory_order_relaxed);
	}
	// 15sh END record material rejections by cause
	std::atomic<double> smsY{0.}, mneeY{0.}, smsCameraY{0.}, smsCameraReflectedY{0.};

	void RecordSeed(const SeedOutcome outcome) {
		seed[static_cast<unsigned>(outcome)].fetch_add(1, std::memory_order_relaxed);
	}

	void Reset() {
		for (auto *counter : {&samples, &smsAdded, &mneeAdded, &smsCameraAdded, &smsCameraReflected})
			counter->store(0, std::memory_order_relaxed);
		for (auto &counter : seed)
			counter.store(0, std::memory_order_relaxed);
		// 15st BEGIN reset the alternate-start counts
		for (auto &row : alternateStart)
			for (auto &counter : row)
				counter.store(0, std::memory_order_relaxed);
		// 15st END reset the alternate-start counts
		for (auto &counter : glassRejections)
			counter.store(0, std::memory_order_relaxed);
		smsY.store(0., std::memory_order_relaxed);
		mneeY.store(0., std::memory_order_relaxed);
		smsCameraY.store(0., std::memory_order_relaxed);
		smsCameraReflectedY.store(0., std::memory_order_relaxed);
	}

	void Log(FILE *file) const {
		const auto count = samples.load(std::memory_order_relaxed);
		const double sms = smsY.load(std::memory_order_relaxed);
		const double mnee = mneeY.load(std::memory_order_relaxed);
		std::fprintf(file, "phase15sg SPHERE_REGION region=%s bounds=(%.2f,%.2f,%.2f,%.2f) "
			"cameraSamples=%llu smsAdded=%llu mneeAdded=%llu smsMeanY=%.12g mneeMeanY=%.12g\n",
			name, minX, maxX, minY, maxY, count, smsAdded.load(), mneeAdded.load(),
			count ? sms / count : 0., count ? mnee / count : 0.);
		// 15sl BEGIN compare the sphere contribution seen through camera glass
		std::fprintf(file, "phase15sl SMS_SPHERE_THROUGH_GLASS region=%s added=%llu meanY=%.12g\n",
			name, smsCameraAdded.load(), count ? smsCameraY.load() / count : 0.);
		// 15sl END compare the sphere contribution seen through camera glass
		// 15sn BEGIN report sphere contributions with a camera-side glass reflection
		std::fprintf(file, "phase15sn SMS_SPHERE_GLASS_REFLECTION region=%s added=%llu meanY=%.12g\n",
			name, smsCameraReflected.load(), count ? smsCameraReflectedY.load() / count : 0.);
		// 15sn END report sphere contributions with a camera-side glass reflection
		constexpr const char *names[] = {"noGlass", "blocked", "capacity", "vertexSetup",
			"length", "interfacePair", "nonParallel", "material", "newton", "validation", "solved"};
		static_assert(std::size(names) == static_cast<unsigned>(SeedOutcome::Count));
		std::fprintf(file, "phase15sg SMS_SPHERE_FIRST_SEED region=%s", name);
		for (unsigned i = 0; i < seed.size(); ++i)
			std::fprintf(file, " %s=%llu", names[i], seed[i].load());
		std::fputc('\n', file);
		// 15st BEGIN log valid alternate starts with the same endpoint and wavelength
		const auto neither = alternateStart[0][0].load(), straightOnly = alternateStart[1][0].load(),
			randomOnly = alternateStart[0][1].load(), both = alternateStart[1][1].load();
		const auto tested = neither + straightOnly + randomOnly + both;
		const auto initialNewton = seed[static_cast<unsigned>(SeedOutcome::Newton)].load();
		std::fprintf(file, "phase15st SMS_SPHERE_ALTERNATE_START region=%s "
			"neither=%llu straightOnly=%llu randomOnly=%llu both=%llu tested=%llu accountingPass=%u\n",
			name, neither, straightOnly, randomOnly, both, tested, static_cast<unsigned>(tested == initialNewton));
		// 15st END log valid alternate starts with the same endpoint and wavelength

		// 15sh BEGIN report the reasons behind the material counter
		constexpr const char *reasons[] = {"volume", "bump", "transparency", "reflectionTexture",
			"transmissionTexture", "iorTexture", "dispersionTexture", "filmTexture", "dispersion",
			"transmissionTint", "shadingNormal", "normalDerivatives", "thinFilm"};
		static_assert(std::size(reasons) + 1 == static_cast<unsigned>(GlassRejection::Count));
		std::fprintf(file, "phase15sh SMS_SPHERE_GLASS_REJECTIONS region=%s", name);
		unsigned long long classified = 0;
		for (unsigned i = 1; i < glassRejections.size(); ++i) {
			const auto failures = glassRejections[i].load(std::memory_order_relaxed);
			classified += failures;
			std::fprintf(file, " %s=%llu", reasons[i - 1], failures);
		}
		const auto material = seed[static_cast<unsigned>(SeedOutcome::Material)].load(std::memory_order_relaxed);
		std::fprintf(file, " classified=%llu material=%llu accountingPass=%u\n",
			classified, material, static_cast<unsigned>(classified == material));
		// 15sh END report the reasons behind the material counter
	}
};

// Normalized full-film coordinates measured from the lower left.
inline Region regions[] = {
	{"carportShadow", .41, .67, .10, .23},
	{"nearbyFloor", .80, .91, .10, .23},
	{"carportThroughGlass", .29, .63, .24, .43},
	{"rest", 0., 1., 0., 1.}
};
inline thread_local Region *current = nullptr;

inline void SetPixel(const double x, const double y) {
	current = &regions[std::size(regions) - 1];
	for (auto &region : regions) {
		if (x >= region.minX && x < region.maxX && y >= region.minY && y < region.maxY) {
			current = &region;
			break;
		}
	}
	current->samples.fetch_add(1, std::memory_order_relaxed);
}

} // namespace slg::sms15sg
