"""Two-solution reference for Specular Manifold Sampling.

Run with Python directly. The original seed and the resampling stream are
independent. Mirror selection probabilities are known here so the reciprocal
probability estimator can be tested against a deterministic optical reference.
"""

# 15rh BEGIN two-mirror SMS reference
from dataclasses import dataclass
from math import hypot
from random import Random


RECEIVER = (-2.0, 2.0)
EMITTER = (2.0, 2.0)


@dataclass(frozen=True)
class Mirror:
    height: float
    half_width: float
    seed_probability: float


MIRRORS = (Mirror(0.0, 0.75, 0.2), Mirror(1.0, 0.25, 0.6))


def reflected_seed_solution(mirror, x):
    """Solve the stationarity condition of the reflected optical path."""
    before = RECEIVER[1] - mirror.height
    after = EMITTER[1] - mirror.height
    for _ in range(12):
        dx_receiver = x - RECEIVER[0]
        dx_emitter = x - EMITTER[0]
        distance_receiver = hypot(dx_receiver, before)
        distance_emitter = hypot(dx_emitter, after)
        residual = dx_receiver / distance_receiver + dx_emitter / distance_emitter
        if abs(residual) < 1e-12:
            return x if abs(x) < mirror.half_width else None
        derivative = before ** 2 / distance_receiver ** 3 + after ** 2 / distance_emitter ** 3
        x -= residual / derivative
        if abs(x) >= mirror.half_width:
            break
    return None


def visible(x, mirror, other):
    if other.height <= mirror.height:
        return True
    for end_x, end_z in (RECEIVER, EMITTER):
        fraction = (other.height - mirror.height) / (end_z - mirror.height)
        if abs(x + fraction * (end_x - x)) <= other.half_width:
            return False
    return True


def sample_solution(rng):
    choice = rng.random()
    for i, mirror in enumerate(MIRRORS):
        if choice < mirror.seed_probability:
            start = rng.uniform(-mirror.half_width, mirror.half_width)
            x = reflected_seed_solution(mirror, start)
            if x is not None and visible(x, mirror, MIRRORS[1 - i]):
                return i, x
            return None
        choice -= mirror.seed_probability
    return None


def mirror_image_reference(mirror):
    """Unit-intensity point light and an ideal mirror, evaluated as a virtual light."""
    virtual_light_z = 2 * mirror.height - EMITTER[1]
    normal_distance = RECEIVER[1] - virtual_light_z
    distance = hypot(RECEIVER[0] - EMITTER[0], normal_distance)
    return normal_distance / distance ** 3


def reflected_contribution(mirror, x):
    dz_receiver = RECEIVER[1] - mirror.height
    dz_emitter = EMITTER[1] - mirror.height
    distance_receiver = hypot(RECEIVER[0] - x, dz_receiver)
    distance_emitter = hypot(EMITTER[0] - x, dz_emitter)
    cosine_at_receiver = dz_receiver / distance_receiver
    return cosine_at_receiver / (distance_receiver + distance_emitter) ** 2


def reciprocal_probability(rng, solution_id):
    """A geometric first-success count has expectation 1 / p(solution)."""
    trials = 1
    while True:
        result = sample_solution(rng)
        if result is not None and result[0] == solution_id:
            return trials
        trials += 1


def main():
    initial_rng = Random(1508)
    resampling_rng = Random(1509)
    samples = 100_000
    selected = [0, 0]
    totals = [0.0, 0.0]
    inverse_probability_totals = [0, 0]
    for _ in range(samples):
        result = sample_solution(initial_rng)
        if result is None:
            continue
        i, x = result
        assert abs(x) < 1e-10
        selected[i] += 1
        inverse_probability = reciprocal_probability(resampling_rng, i)
        inverse_probability_totals[i] += inverse_probability
        totals[i] += reflected_contribution(MIRRORS[i], x) * inverse_probability

    expected = [mirror_image_reference(mirror) for mirror in MIRRORS]
    estimates = [total / samples for total in totals]
    for i, mirror in enumerate(MIRRORS):
        measured_probability = selected[i] / samples
        measured_reciprocal = inverse_probability_totals[i] / selected[i]
        assert abs(measured_probability - mirror.seed_probability) < 0.006
        assert abs(measured_reciprocal * mirror.seed_probability - 1) < 0.03
        assert abs(estimates[i] / expected[i] - 1) < 0.03
        print(f"phase15rh SMS_REFERENCE path={i} seedP={measured_probability:.6f} "
              f"meanInverseP={measured_reciprocal:.6f} estimate={estimates[i]:.9f} "
              f"reference={expected[i]:.9f}")
    print(f"phase15rh SMS_REFERENCE_SUMMARY paths=2 samples={samples} "
          f"misses={samples - sum(selected)} estimate={sum(estimates):.9f} "
          f"reference={sum(expected):.9f}")
# 15rh END two-mirror SMS reference


if __name__ == "__main__":
    main()
