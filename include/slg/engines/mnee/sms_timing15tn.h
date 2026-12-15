#ifndef SLG_SMS_TIMING15TN_H
#define SLG_SMS_TIMING15TN_H

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>

namespace slg::sms15tn {

// 15tn: use worker-local counters and sample the clock once per 256 calls.
// Worker elapsed times include scheduling delays and may overlap across threads.
enum Stage { InitialSearch, WeightReplay, SideReflection, ExactTransmission, InitialLockedNewton, InitialFallbackNewton, StageCount };
inline constexpr unsigned sampleInterval = 256;

struct Counters {
    unsigned long long calls = 0;
    unsigned long long timedCalls = 0;
    unsigned long long elapsedNs = 0;
};

struct Totals {
    bool enabled = false;
    struct Entry {
        std::atomic<unsigned long long> calls{0}, timedCalls{0}, elapsedNs{0};
    };
    std::array<Entry, StageCount> entries;

    void Reset(const bool active) {
        enabled = active;
        for (auto &entry : entries) {
            entry.calls.store(0, std::memory_order_relaxed);
            entry.timedCalls.store(0, std::memory_order_relaxed);
            entry.elapsedNs.store(0, std::memory_order_relaxed);
        }
    }

    void Log(FILE *file) const {
        static constexpr const char *names[] = {"seed_and_newton", "weight_replay", "side_reflection", "parallel_tt", "initial_locked_newton", "initial_fallback_newton"};
        for (unsigned i = 0; i < entries.size(); ++i) {
            const auto calls = entries[i].calls.load(std::memory_order_relaxed);
            const auto timed = entries[i].timedCalls.load(std::memory_order_relaxed);
            const auto ns = entries[i].elapsedNs.load(std::memory_order_relaxed);
            const double meanUs = timed ? static_cast<double>(ns) / timed / 1e3 : 0.;
            std::fprintf(file, "phase15tn SMS_TIMING stage=%s calls=%llu timedCalls=%llu "
                "sampledWorkerSeconds=%.9g meanUs=%.9g estimatedWorkerSeconds=%.9g\n",
                names[i], calls, timed, ns / 1e9, meanUs, calls * meanUs / 1e6);
        }
    }
};

struct Worker;
inline thread_local Worker *current = nullptr;

struct Worker {
    Worker(Totals &output, const unsigned index) : totals(output), offset(index * 73u) {
        if (totals.enabled)
            current = this;
    }

    ~Worker() {
        if (!totals.enabled)
            return;
        for (unsigned i = 0; i < counters.size(); ++i) {
            auto &entry = totals.entries[i];
            entry.calls.fetch_add(counters[i].calls, std::memory_order_relaxed);
            entry.timedCalls.fetch_add(counters[i].timedCalls, std::memory_order_relaxed);
            entry.elapsedNs.fetch_add(counters[i].elapsedNs, std::memory_order_relaxed);
        }
        current = nullptr;
    }

    Totals &totals;
    unsigned offset;
    std::array<Counters, StageCount> counters{};
};

class Scope {
public:
    explicit Scope(const Stage stage) {
        if (!current)
            return;
        if (stage == StageCount)
            return;
        auto &entry = current->counters[stage];
        if ((entry.calls++ + current->offset) % sampleInterval == 0) {
            timed = &entry;
            start = Clock::now();
        }
    }

    ~Scope() {
        if (timed) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            timed->elapsedNs += elapsed.count();
            ++timed->timedCalls;
        }
    }

private:
    using Clock = std::chrono::steady_clock;
    Counters *timed = nullptr;
    Clock::time_point start;
};

}

#endif
