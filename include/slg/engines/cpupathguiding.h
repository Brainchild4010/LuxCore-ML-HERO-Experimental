#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <mutex>
#include <optional>
#include <thread>
#include <string>
#include <vector>

#include "luxrays/core/color/color.h"
#include "luxrays/core/geometry/frame.h"
#include "luxrays/utils/mc.h"
#include "slg/samplers/random.h"

namespace slg::cpupathguiding {

struct Key {
	const void *receiver = nullptr;
	unsigned tileX = 0, tileY = 0;
	bool front = false;
	unsigned tileZ = 0;
	bool operator==(const Key &) const = default;
};

constexpr unsigned directionsPerCell = 16;
constexpr float defaultGuideFraction = .5f;
constexpr float maxGlossyGuideFraction = .99f;
constexpr unsigned generalMinimumHits = 1u;
constexpr float floorGuideFraction = .25f;
constexpr unsigned floorMinimumHits = 8;
constexpr unsigned floorCellsPerAxis = 16;
constexpr unsigned maxDiagnosticPanes = 32;
constexpr float coneCosine = .9998f;

struct Observation {
	luxrays::Vector direction;
	float weight = 0.f;
};

struct Reservoir {
	std::array<Observation, directionsPerCell> observations{};
	unsigned count = 0, next = 0;

	void Record(const Observation &observation) {
		observations[next] = observation;
		next = (next + 1) % directionsPerCell;
		count = std::min(count + 1, directionsPerCell);
	}
};

struct Snapshot {
	Snapshot(const Reservoir &reservoir, const float guideFraction,
        const std::optional<std::array<float, directionsPerCell>> &cosines = {}) : fraction(guideFraction) {
        widths.fill(coneCosine);
        if(cosines) widths=*cosines;
		count = reservoir.count;
		double sum = 0.;
		for (unsigned i = 0; i < count; ++i) {
			const auto &observation = reservoir.observations[i];
			directions[i] = observation.direction;
			weights[i] = observation.weight;
			sum += observation.weight;
			cumulative[i] = sum;
		}
	}

    using ExternalPdf = float (*)(const void *, const luxrays::Vector &);
    using ExternalSample = luxrays::Vector (*)(const void *, float, float);
    Snapshot(float fraction, const void *distribution, ExternalPdf pdf, ExternalSample sample) :
        count(0), fraction(fraction), external(distribution), externalPdf(pdf), externalSample(sample) {}
    const void *external = nullptr;
    ExternalPdf externalPdf = nullptr;
    ExternalSample externalSample = nullptr;
    std::array<float, directionsPerCell> widths{};
	std::array<luxrays::Vector, directionsPerCell> directions;
	std::array<float, directionsPerCell> weights;
	std::array<double, directionsPerCell> cumulative;
	unsigned count;
	const float fraction;

	float Pdf(const luxrays::Vector &direction, const float bsdfPdf) const {
        if (external)
            return (1.f-fraction)*bsdfPdf+fraction*externalPdf(external,direction);
        if (!count)
            return bsdfPdf;
        double mass = 0.;
        for (unsigned i = 0; i < count; ++i)
            if (luxrays::Dot(direction, directions[i]) >= widths[i])
                mass += weights[i]*luxrays::UniformConePdf(widths[i]);
        const float guidePdf = static_cast<float>(mass / cumulative[count - 1]);
		return (1.f - fraction) * bsdfPdf + fraction * guidePdf;
	}

	luxrays::Vector Sample(float u, const float v) const {
		if (external) return externalSample(external,u,v);
		const double total = cumulative[count - 1];
		const double draw = std::min(u * total, std::nextafter(total, 0.));
		const auto end = cumulative.begin() + count;
		const auto index = std::upper_bound(cumulative.begin(), end, draw) - cumulative.begin();
		const double low = index ? cumulative[index - 1] : 0.;
		u = static_cast<float>((draw - low) / weights[index]);
		return luxrays::Frame(directions[index]).ToWorld(luxrays::UniformSampleCone(u, v, widths[index]));
	}
};

struct StackReplayState {
	RandomSampler::ReplayState sampler;
	unsigned quarterStep;
	float quarterPhase;
	bool quarterValid;
	unsigned long long ordinal;
};

struct StackGlassLane {
	bool valid, tir;
	float fresnel, eta, eta2Applied, laneProbability, weightedBSDF;
};

struct StackLightTrace {
	luxrays::Spectrum emission;
	float mis = 0.f;
	float cosLight = 0.f;
	unsigned source = 0; // 1 classic, 2 packet, 3 continuation
};

struct StackTraceStep {
	unsigned depth, mesh, event, laneCount;
	bool entering;
	float eventPdf, rr, cosine, rawBsdf, guidePdf, mixPdf;
	float position[3], direction[3], classic[3], lane[8], wavelengths[8];
	bool glassChecked;
	StackGlassLane glass[8];
};

struct StackPathTrace {
	StackPathTrace() {}
	std::array<StackTraceStep, 128> steps;
	unsigned size = 0, floor = 0;
	bool truncated = false;
	float filmX = 0.f, filmY = 0.f;
	StackLightTrace light;
};

struct PaneId {
	unsigned mesh, component;
	bool operator==(const PaneId &) const = default;
};

struct FloorAudit {
	const std::string floorName, lightName;
	const float minX, maxX, minY, maxY;
	const unsigned panes;
	const bool floorOnly;
	const std::string capturePath, frozenPath, contributionsPath;
	const int traceX, traceY;
	const float replayThreshold;
	const std::string replayText;
	const std::array<unsigned, 4> peakROI;

	// Indexed by scene object and triangle. Unmapped objects retain mesh identity.
	std::vector<std::vector<unsigned>> paneComponents;
	PaneId PaneAt(const unsigned mesh, const unsigned triangle) const {
		if (mesh < paneComponents.size() && triangle < paneComponents[mesh].size())
			return {mesh, paneComponents[mesh][triangle]};
		return {mesh, 0u};
	}

	struct EyePeak {
		unsigned x = 0, y = 0;
		float total = 0.f, stack = 0.f;
	};
	mutable std::array<EyePeak, 10> eyePeaks{};
	mutable std::atomic<float> peakFloor{0.f};

	bool InPeakROI(const unsigned x, const unsigned y) const {
		return x >= peakROI[0] && x < peakROI[1] && y >= peakROI[2] && y < peakROI[3];
	}

	void RecordEyePeak(const unsigned x, const unsigned y, const float total, const float stack) const {
		if (!(total > peakFloor.load(std::memory_order_relaxed)) || !std::isfinite(total))
			return;
		std::lock_guard lock(contributionsMutex);
		if (total <= eyePeaks.back().total)
			return;
		const auto position = std::upper_bound(eyePeaks.begin(), eyePeaks.end(), total,
			[](const float value, const EyePeak &peak) { return value > peak.total; });
		std::move_backward(position, eyePeaks.end() - 1, eyePeaks.end());
		*position = {x, y, total, stack};
		peakFloor.store(eyePeaks.back().total, std::memory_order_relaxed);
	}

	bool CaptureReplay() const { return replayThreshold >= 0.f; }
	std::string ArchivedGuide() const { return contributionsPath + ".guide.directions"; }

	void SetupReplay() {
		replayClaimed.store(false, std::memory_order_relaxed);
		if (replayText.empty())
			return;
		StackReplayState state{};
		std::istringstream input(replayText);
		unsigned version;
		auto &r = state.sampler.rng;
		if (!(input >> version >> state.sampler.filmX >> state.sampler.filmY >>
				r.z1 >> r.z2 >> r.z3 >> r.z4 >> r.cursor >>
				state.quarterStep >> state.quarterPhase >> state.quarterValid) ||
				version != 1 || r.cursor < 0 || r.cursor >= RAN_BUFFER_AMOUNT ||
				!(std::isfinite(state.sampler.filmX) && std::isfinite(state.sampler.filmY) &&
					std::isfinite(state.quarterPhase)) ||
				(input >> std::ws && input.peek() != std::char_traits<char>::eof()))
			throw std::runtime_error("Invalid CPU PATH stack replay state");
		replayInput = state;
	}

	mutable std::atomic<bool> replayClaimed{false};
	std::optional<StackReplayState> replayInput;

	Key FloorKey(const luxrays::Point &p, const bool front) const {
		return {this, static_cast<unsigned>(floorCellsPerAxis * (p.x - minX) / (maxX - minX)),
			static_cast<unsigned>(floorCellsPerAxis * (p.y - minY) / (maxY - minY)), front};
	}

	void OpenCapture() {
		capture.open(capturePath, std::ios::out | std::ios::trunc);
		if (!capture)
			throw std::runtime_error("Unable to open SMS floor guide capture");
		capture << std::setprecision(std::numeric_limits<float>::max_digits10);
	}

	void RecordCapture(const Key &key, const luxrays::Vector &direction) const {
		std::lock_guard lock(captureMutex);
		capture << key.tileX << ' ' << key.tileY << ' ' << key.front << ' ' <<
			direction.x << ' ' << direction.y << ' ' << direction.z << '\n';
	}

	void CloseCapture() const {
		capture.close();
		if (!capture)
			throw std::runtime_error("Unable to write SMS floor guide capture");
	}

	void OpenContributions() {
		eyePeaks = {};
		peakFloor.store(0.f, std::memory_order_relaxed);
		contributions.open(contributionsPath, std::ios::out | std::ios::trunc);
		if (!contributions)
			throw std::runtime_error("Unable to open the glass stack contribution audit");
		contributions << std::setprecision(std::numeric_limits<float>::max_digits10);
		contributions << "x,y,guided,r,g,b\n";
		if (traceX >= 0 && traceY >= 0) {
			trace.open(contributionsPath + ".paths.csv", std::ios::out | std::ios::trunc);
			if (!trace)
				throw std::runtime_error("Unable to open glass stack path traces");
			trace << std::setprecision(std::numeric_limits<float>::max_digits10);
			trace << "id,film_x,film_y,guided,kind,depth,mesh,event,entering,p_event,rr,cosine,p_bsdf,p_guide,p_mix,pos_x,pos_y,pos_z,dir_x,dir_y,dir_z,classic_r,classic_g,classic_b,lanes";
			for (unsigned i = 0; i < 8; ++i)
				trace << ",beta" << i;
			for (unsigned i = 0; i < 8; ++i)
				trace << ",lambda" << i;
			trace << ",emit_r,emit_g,emit_b,mis,cos_light,endpoint_source,r,g,b\n";
			glassLog.open(contributionsPath + ".glass.csv", std::ios::out | std::ios::trunc);
			if (!glassLog)
				throw std::runtime_error("Unable to open the HERO glass weight log");
			glassLog << std::setprecision(std::numeric_limits<float>::max_digits10);
			glassLog << "id,step_from_floor,depth,mesh,entering,event,lane,wavelength,valid,tir,fresnel,eta,eta2_applied,p_event,p_event_lane,bsdf_over_event_pdf,rr,beta_after\n";
		}
		if (CaptureReplay()) {
			std::filesystem::copy_file(frozenPath, ArchivedGuide(), std::filesystem::copy_options::overwrite_existing);
			replayLog.open(contributionsPath + ".replay.csv", std::ios::out | std::ios::trunc);
			if (!replayLog)
				throw std::runtime_error("Unable to open CPU PATH stack replay capture");
			replayLog << std::setprecision(std::numeric_limits<float>::max_digits10);
			replayLog << "ordinal,version,sample_x,sample_y,z1,z2,z3,z4,cursor,quarter_step,quarter_phase,quarter_valid,dir_x,dir_y,dir_z,r,g,b\n";
		}
	}

	void RecordContribution(const unsigned x, const unsigned y, const bool guided,
			const luxrays::Spectrum &rgb) const {
		std::lock_guard lock(contributionsMutex);
		contributions << x << ',' << y << ',' << guided << ',' <<
			rgb.c[0] << ',' << rgb.c[1] << ',' << rgb.c[2] << '\n';
	}

	void RecordTrace(const StackPathTrace &path, const bool guided, const luxrays::Spectrum &rgb) const {
		if (path.truncated)
			return;
		std::lock_guard lock(contributionsMutex);
		const auto id = ++traceCount;
		for (unsigned i = 0; i < path.size; ++i) {
			const auto &s = path.steps[i];
			trace << id << ',' << path.filmX << ',' << path.filmY << ',' << guided << ',' <<
				(i < path.floor ? "camera" : (i == path.floor ? "floor" : "glass")) << ',' <<
				s.depth << ',' << s.mesh << ',' << s.event << ',' << s.entering << ',' <<
				s.eventPdf << ',' << s.rr << ',' << s.cosine << ',' <<
				s.rawBsdf << ',' << s.guidePdf << ',' << s.mixPdf;
			for (const auto *v : {s.position, s.direction, s.classic})
				for (unsigned k = 0; k < 3; ++k)
					trace << ',' << v[k];
			trace << ',' << s.laneCount;
			for (float beta : s.lane)
				trace << ',' << beta;
			for (float lambda : s.wavelengths)
				trace << ',' << lambda;
			trace << ',' << path.light.emission.c[0] << ',' << path.light.emission.c[1] <<
				',' << path.light.emission.c[2] << ',' << path.light.mis << ',' << path.light.cosLight <<
				',' << path.light.source << ',' << rgb.c[0] << ',' << rgb.c[1] << ',' << rgb.c[2] << '\n';
			if (s.glassChecked)
				for (unsigned lane = 0; lane < s.laneCount; ++lane) {
					const auto &g = s.glass[lane];
					glassLog << id << ',' << static_cast<int>(i) - static_cast<int>(path.floor) << ',' <<
						s.depth << ',' << s.mesh << ',' << s.entering << ',' << s.event << ',' <<
						lane << ',' << s.wavelengths[lane] << ',' << g.valid << ',' << g.tir << ',' <<
						g.fresnel << ',' << g.eta << ',' << g.eta2Applied << ',' << s.eventPdf << ',' <<
						g.laneProbability << ',' << g.weightedBSDF << ',' << s.rr << ',' << s.lane[lane] << '\n';
				}
		}
	}

	void RecordReplay(const StackReplayState &s, const luxrays::Vector &dir, const luxrays::Spectrum &rgb) const {
		const auto &r = s.sampler.rng;
		std::lock_guard lock(contributionsMutex);
		replayLog << s.ordinal << ",1," << s.sampler.filmX << ',' << s.sampler.filmY << ',' <<
			r.z1 << ',' << r.z2 << ',' << r.z3 << ',' << r.z4 << ',' << r.cursor << ',' <<
			s.quarterStep << ',' << s.quarterPhase << ',' << s.quarterValid << ',' <<
			dir.x << ',' << dir.y << ',' << dir.z << ',' <<
			rgb.c[0] << ',' << rgb.c[1] << ',' << rgb.c[2] << '\n';
	}

	void CloseContributions() const {
		if (trace.is_open()) {
			trace.close();
			if (!trace)
				throw std::runtime_error("Unable to write glass stack path traces");
		}
		if (glassLog.is_open()) {
			glassLog.close();
			if (!glassLog)
				throw std::runtime_error("Unable to write the HERO glass weight log");
		}
		if (replayLog.is_open()) {
			replayLog.close();
			if (!replayLog)
				throw std::runtime_error("Unable to write the CPU PATH stack replay capture");
		}
		if (peakROI[0] < peakROI[1] && peakROI[2] < peakROI[3]) {
			std::ofstream output(contributionsPath + ".eye-peaks.csv");
			output << std::setprecision(std::numeric_limits<float>::max_digits10);
			output << "x,y,eye_y,full_stack_y\n";
			for (const auto &peak : eyePeaks)
				if (peak.total > 0.f)
					output << peak.x << ',' << peak.y << ',' << peak.total << ',' << peak.stack << '\n';
			output.close();
			if (!output)
				throw std::runtime_error("Unable to write the CPU PATH peak sample audit");
		}
		contributions.close();
		if (!contributions)
			throw std::runtime_error("Unable to write the glass stack contribution audit");
	}

	mutable std::ofstream contributions, trace, glassLog, replayLog;
	mutable unsigned long long traceCount = 0;
	mutable std::mutex contributionsMutex;
	mutable std::atomic<unsigned long long> transformedContributions{0};

	mutable std::ofstream capture;
	mutable std::mutex captureMutex;
	unsigned long long preloaded = 0;

	struct alignas(64) Counters {
		std::atomic<unsigned long long> floor{0}, partial{0}, full{0}, valid{0}, trainable{0},
			fullGuided{0}, guideReady{0}, competingMIS{0},
			pass1{0}, pass8{0}, pass16{0}, pass24{0},
			smsStarts{0}, smsFullSolved{0}, smsAccepted{0};
	};

	Counters &ThreadCounters() const {
		static thread_local const unsigned index = nextThread.fetch_add(1, std::memory_order_relaxed) % 32;
		return counters[index];
	}

	unsigned long long Total(std::atomic<unsigned long long> Counters::*counter) const {
		unsigned long long sum = 0;
		for (const auto &shard : counters)
			sum += (shard.*counter).load(std::memory_order_relaxed);
		return sum;
	}

	mutable std::array<Counters, 32> counters{};
	inline static std::atomic<unsigned> nextThread{0};
};

struct FloorPath {
	std::array<PaneId, maxDiagnosticPanes> completedPanes;
	unsigned count = 0;
	std::optional<PaneId> insidePane;
	bool active = false;
	bool fromGuide = false;
	float mixtureOverBsdf = 1.f;

	void Transmission(const PaneId pane, const bool entering) {
		if (entering) {
			if (insidePane) {
				active = false;
				return;
			}
			insidePane = pane;
		} else if (insidePane == pane) {
			insidePane.reset();
			const auto end = completedPanes.begin() + count;
			if (std::find(completedPanes.begin(), end, pane) == end) {
				if (count < completedPanes.size())
					completedPanes[count++] = pane;
				else
					active = false;
			}
		} else {
			active = false;
		}
	}
};

class Field {
public:
	struct alignas(64) Counters {
		std::atomic<unsigned long long> eligible{0}, guided{0}, trained{0}, refreshes{0}, nativeFallbacks{0};
		std::atomic<unsigned long long> glossyNativeFallbacks{0};
		std::atomic<unsigned long long> glossyEligible{0}, glossyGuided{0}, glossyGuidedValid{0},
			glossyTrained{0}, glossyNativeSamples{0}, glossyNativeChecks{0}, glossyNativeMismatches{0};
	};

	Counters &ThreadCounters() const {
		static thread_local const unsigned index = nextThread.fetch_add(1, std::memory_order_relaxed) % 32;
		return counters[index];
	}

	explicit Field(const bool floorOnly, const float glossyFraction) :
		fraction(floorOnly ? floorGuideFraction : defaultGuideFraction),
		glossyFraction(glossyFraction),
		minimumHits(floorOnly ? floorMinimumHits : generalMinimumHits) {}

	const Snapshot *Read(const Key &key, const bool glossy2) const {
		// The receiver object in key has a fixed material for this field's lifetime.
		struct CachedCell {
			Key key;
			std::optional<Snapshot> snapshot;
			unsigned uses = 0;
		};
		struct Cache {
			unsigned id = 0;
			std::array<CachedCell, 128> cells;
		};
		static thread_local Cache cache;
		if (cache.id != id) {
			for (auto &entry : cache.cells)
				entry.uses = 0;
			cache.id = id;
		}
		const auto hash = Hash(key);
		auto &entry = cache.cells[hash % cache.cells.size()];
		if (!entry.uses || !(entry.key == key)) {
			auto &cell = cells[CellIndex(key)];
			std::lock_guard lock(cell.mutex);
			entry.key = key;
			entry.snapshot.reset();
			if (cell.key == key && cell.samples.count >= minimumHits)
				entry.snapshot.emplace(cell.samples, glossy2 ? glossyFraction : fraction);
			entry.uses = 16;
			ThreadCounters().refreshes.fetch_add(1, std::memory_order_relaxed);
		}
		--entry.uses;
		return entry.snapshot ? &*entry.snapshot : nullptr;
	}

	unsigned long long LoadFrozen(const FloorAudit &audit) {
		std::ifstream input(audit.CaptureReplay() ? audit.ArchivedGuide() : audit.frozenPath);
		if (!input)
			throw std::runtime_error("Unable to open frozen SMS floor guide");
		frozenFloor = true;
		unsigned long long loaded = 0;
		Key key{&audit};
		luxrays::Vector direction;
		while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
			if (!(input >> key.tileX >> key.tileY >> key.front >> direction.x >> direction.y >> direction.z) ||
					key.tileX >= floorCellsPerAxis || key.tileY >= floorCellsPerAxis ||
					!(std::abs(direction.LengthSquared() - 1.f) < 1e-4f))
				throw std::runtime_error("Invalid observation in frozen SMS floor guide");
			Train(key, luxrays::Normalize(direction), 1.f, false);
			++loaded;
		}
		if (!loaded)
			throw std::runtime_error("Frozen SMS floor guide contains no observations");
		return loaded;
	}

	void Train(const Key &key, const luxrays::Vector &direction, const float estimate,
			const bool countAsTraining = true, const bool glossy2 = false) {
		if (!(estimate > 0.f) || !std::isfinite(estimate))
			return;
		auto &cell = cells[CellIndex(key)];
		std::lock_guard lock(cell.mutex);
		if (!(cell.key == key)) {
			cell.key = key;
			cell.samples = Reservoir{};
		}
		// Compress large estimates for training only. They are never clamped in the film.
		const float weight = std::clamp(std::sqrt(estimate), 1e-4f, 1e4f);
		cell.samples.Record({direction, weight});
		if (countAsTraining) {
			auto &stats = ThreadCounters();
			stats.trained.fetch_add(1, std::memory_order_relaxed);
			if (glossy2)
				stats.glossyTrained.fetch_add(1, std::memory_order_relaxed);
		}
	}

	unsigned long long Total(std::atomic<unsigned long long> Counters::*counter) const {
		unsigned long long sum = 0;
		for (const auto &shard : counters)
			sum += (shard.*counter).load(std::memory_order_relaxed);
		return sum;
	}

private:
	const float fraction, glossyFraction;
	const unsigned minimumHits;

	struct Cell {
		std::mutex mutex;
		Key key;
		Reservoir samples;
	};
	static constexpr unsigned cellCapacity = 1024;
	static_assert(cellCapacity >= 2u * floorCellsPerAxis * floorCellsPerAxis);
	mutable std::array<Cell, cellCapacity> cells;
	mutable std::array<Counters, 32> counters;
	inline static std::atomic<unsigned> nextId{1}, nextThread{0};
	const unsigned id = nextId.fetch_add(1, std::memory_order_relaxed);

	bool frozenFloor = false;

	std::size_t CellIndex(const Key &key) const {
		// A frozen field contains one receiver on a fixed grid. Give each
		// cell and each side its own slot so loading cannot evict a neighbor.
		if (frozenFloor)
			return (static_cast<unsigned>(key.front) * floorCellsPerAxis + key.tileY)
				* floorCellsPerAxis + key.tileX;
		return Hash(key) % cells.size();
	}

	static std::size_t Hash(const Key &key) {
		return std::hash<const void *>{}(key.receiver) ^
			(key.tileX * 73856093u) ^ (key.tileY * 19349663u) ^ (key.front ? 83492791u : 0u);
	}
};

}
