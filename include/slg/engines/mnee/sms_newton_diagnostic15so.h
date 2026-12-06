#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>

#include "slg/engines/mnee/mnee_diagnostic15rb.h"
#include "slg/engines/mnee/sms_sphere_diagnostic15sg.h"

namespace slg::sms15so {

// 15ss BEGIN replay outcomes
enum class ReplayOutcome : unsigned { Newton, Sides, Path, Valid, Count };
static constexpr unsigned replayOutcomeCount = static_cast<unsigned>(ReplayOutcome::Count);
// 15ss END replay outcomes

struct NewtonCounters {
	std::array<std::atomic<unsigned long long>, mnee15rb::FAIL_COUNT> failure{};
	std::array<std::atomic<unsigned long long>, mnee15rb::PROJECTION_OUTCOME_COUNT> projection{};
	std::array<std::atomic<unsigned long long>, 5> lastResidual{};
	// 15sq BEGIN terminal transmission counters by cause and interface position
	std::array<std::array<std::atomic<unsigned long long>, 4>, mnee15rb::NEWTON_TRANS_COUNT> transmission{};
	// 15sq END terminal transmission counters by cause and interface position
	// 15sr BEGIN counts of the diagnostic search past rejected faces
	std::array<std::atomic<unsigned long long>, mnee15rb::PROJECTION_OUTCOME_COUNT> laterProjection{};
	// 15sr END counts of the diagnostic search past rejected faces
	// 15ss BEGIN count paired replay outcomes
	std::array<std::array<std::atomic<unsigned long long>, replayOutcomeCount>, replayOutcomeCount> replay{};

	void RecordReplay(const ReplayOutcome control, const ReplayOutcome later) {
		replay[static_cast<unsigned>(control)][static_cast<unsigned>(later)].fetch_add(1, std::memory_order_relaxed);
	}
	// 15ss END count paired replay outcomes

	void Reset() {
		for (auto &value : failure)
			value.store(0, std::memory_order_relaxed);
		for (auto &value : projection)
			value.store(0, std::memory_order_relaxed);
		for (auto &value : lastResidual)
			value.store(0, std::memory_order_relaxed);
		// 15sr BEGIN reset later projection counts
		for (auto &value : laterProjection)
			value.store(0, std::memory_order_relaxed);
		// 15sr END reset later projection counts
		// 15ss BEGIN reset paired replay counts
		for (auto &row : replay)
			for (auto &value : row)
				value.store(0, std::memory_order_relaxed);
		// 15ss END reset paired replay counts
		for (auto &row : transmission)
			for (auto &value : row)
				value.store(0, std::memory_order_relaxed);
	}

	void Record(const mnee15rb::Result &result, const mnee15rb::NewtonTerminalProjection &terminal,
			const mnee15rb::NewtonTerminalTransmission &rejection) {
		failure[result.failure].fetch_add(1, std::memory_order_relaxed);
		if (result.failure == mnee15rb::FAIL_PROJECTION)
			projection[terminal.outcome].fetch_add(1, std::memory_order_relaxed);
		if (result.failure == mnee15rb::FAIL_TRANSMISSION) {
			const auto i = rejection.interfaceIndex;
			const unsigned position = rejection.outcome == mnee15rb::NEWTON_TRANS_UNKNOWN ? 0u :
				(i == 0 ? 1u : (i + 1 == result.vertexCount ? 3u : 2u));
			transmission[rejection.outcome][position].fetch_add(1, std::memory_order_relaxed);
			// 15sr BEGIN count the result of the diagnostic search
			if (rejection.laterProjection != mnee15rb::PROJECTION_OUTCOME_COUNT)
				laterProjection[rejection.laterProjection].fetch_add(1, std::memory_order_relaxed);
			// 15sr END count the result of the diagnostic search
		}
		const float residual = result.finalResidual;
		const unsigned bin = !std::isfinite(residual) || !(residual > 0.f) ? 4u :
			(residual < 2e-5f ? 0u : (residual < 1e-4f ? 1u : (residual < 1e-3f ? 2u : 3u)));
		lastResidual[bin].fetch_add(1, std::memory_order_relaxed);
	}

	void Log(FILE *file, const sms15sg::Region &region) const {
		constexpr const char *names[] = {"none", "noGlass", "blocked", "capacity", "vertexSetup",
			"constraint", "matrix", "projection", "progress", "transmission", "stepSize", "iterations"};
		static_assert(std::size(names) == mnee15rb::FAIL_COUNT);
		std::fprintf(file, "phase15so SMS_SPHERE_NEWTON region=%s", region.name);
		unsigned long long total = 0;
		for (unsigned i = 0; i < failure.size(); ++i) {
			const auto count = failure[i].load(std::memory_order_relaxed);
			total += count;
			std::fprintf(file, " %s=%llu", names[i], count);
		}
		const auto rejected = region.seed[static_cast<unsigned>(sms15sg::SeedOutcome::Newton)].load();
		std::fprintf(file, " total=%llu accountingPass=%u\n", total, static_cast<unsigned>(total == rejected));

		std::fprintf(file, "phase15so SMS_SPHERE_LAST_RESIDUAL region=%s "
			"lt2em5=%llu from2em5To1em4=%llu from1em4To1em3=%llu ge1em3=%llu unknown=%llu\n",
			region.name, lastResidual[0].load(), lastResidual[1].load(),
			lastResidual[2].load(), lastResidual[3].load(), lastResidual[4].load());

		constexpr const char *projectionNames[] = {"unknown", "invalidDistance", "rayMiss",
			"missAfterOtherMesh", "vertexSetup", "segmentExhausted", "hitLimit"};
		static_assert(std::size(projectionNames) == mnee15rb::PROJECTION_OUTCOME_COUNT);
		std::fprintf(file, "phase15so SMS_SPHERE_NEWTON_PROJECTION region=%s", region.name);
		for (unsigned i = 0; i < projection.size(); ++i)
			std::fprintf(file, " %s=%llu", projectionNames[i], projection[i].load());
		std::fputc('\n', file);

		// 15sq BEGIN log terminal transmission rejections
		constexpr const char *transmissionNames[] = {"unknown", "side", "plane", "sideAndPlane",
			"geometricHemisphere", "shadingHemisphere"};
		static_assert(std::size(transmissionNames) == mnee15rb::NEWTON_TRANS_COUNT);
		unsigned long long transmissionTotal = 0;
		for (unsigned i = 0; i < transmission.size(); ++i) {
			const auto &row = transmission[i];
			const auto unknown = row[0].load(), first = row[1].load(),
				interior = row[2].load(), last = row[3].load();
			const auto count = unknown + first + interior + last;
			transmissionTotal += count;
			std::fprintf(file, "phase15sq SMS_NEWTON_TRANSMISSION region=%s cause=%s "
				"unknown=%llu first=%llu interior=%llu last=%llu total=%llu\n",
				region.name, transmissionNames[i], unknown, first, interior, last, count);
		}
		std::fprintf(file, "phase15sq SMS_NEWTON_TRANSMISSION_SUMMARY region=%s total=%llu accountingPass=%u\n",
			region.name, transmissionTotal,
			static_cast<unsigned>(transmissionTotal == failure[mnee15rb::FAIL_TRANSMISSION].load()));
		// 15sq END log terminal transmission rejections

		// 15sr BEGIN log the diagnostic search results
		std::fprintf(file, "phase15sr SMS_NEWTON_LATER_PROJECTION region=%s", region.name);
		unsigned long long searched = 0;
		for (unsigned i = 0; i < laterProjection.size(); ++i) {
			const auto count = laterProjection[i].load(std::memory_order_relaxed);
			searched += count;
			const char *name = i == mnee15rb::PROJECTION_OK ? "matched" :
				(i == mnee15rb::PROJECTION_MISS_AFTER_OTHER_MESH ? "missAfterSkipping" : projectionNames[i]);
			std::fprintf(file, " %s=%llu", name, count);
		}
		unsigned long long expected = 0;
		for (const auto cause : {mnee15rb::NEWTON_TRANS_PLANE, mnee15rb::NEWTON_TRANS_SIDE_AND_PLANE})
			for (const auto &count : transmission[cause])
				expected += count.load(std::memory_order_relaxed);
		std::fprintf(file, " searched=%llu accountingPass=%u\n", searched, static_cast<unsigned>(searched == expected));
		// 15sr END log the diagnostic search results

		// 15ss BEGIN log paired replays from the last accepted chain
		constexpr const char *replayNames[] = {"newtonRejected", "sidesRejected", "pathRejected", "valid"};
		static_assert(std::size(replayNames) == replayOutcomeCount);
		unsigned long long replayTotal = 0;
		for (unsigned control = 0; control < replay.size(); ++control) {
			std::fprintf(file, "phase15ss SMS_NEWTON_REPLAY region=%s control=%s",
				region.name, replayNames[control]);
			for (unsigned later = 0; later < replay[control].size(); ++later) {
				const auto count = replay[control][later].load(std::memory_order_relaxed);
				replayTotal += count;
				std::fprintf(file, " later_%s=%llu", replayNames[later], count);
			}
			std::fputc('\n', file);
		}
		const auto matched = laterProjection[mnee15rb::PROJECTION_OK].load(std::memory_order_relaxed);
		std::fprintf(file, "phase15ss SMS_NEWTON_REPLAY_SUMMARY region=%s compared=%llu accountingPass=%u\n",
			region.name, replayTotal, static_cast<unsigned>(replayTotal == matched));
		// 15ss END log paired replays from the last accepted chain
	}
};

inline std::array<NewtonCounters, std::size(sms15sg::regions)> counters;

} // namespace slg::sms15so
