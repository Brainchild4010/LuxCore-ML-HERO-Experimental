"""Independent 2-D reference for seed weighting through four glass slabs."""

# 15rj BEGIN four-slab SMS weighting reference
from math import hypot, isclose
from random import Random


# Each entry is (bottom, top, IOR). Every surface spans -HALF_WIDTH to HALF_WIDTH.
SLABS = ((2., 2.5, 1.5), (4., 4.5, 1.5), (6., 6.5, 1.5), (8., 8.5, 1.5))
RECEIVER_X, EMITTER_X, EMITTER_Z = 0., 1.8, 12.
HALF_WIDTH, SEED_SLOPE_LIMIT = 2., 0.8


def trace(seed_slope):
    """Straight initial chain with an independent, uniformly sampled slope."""
    return all(
        abs(RECEIVER_X + seed_slope * z) < HALF_WIDTH
        for bottom, top, _ in SLABS
        for z in (bottom, top)
    )


def refracted_chain():
    """Solve for the conserved tangential optical momentum n*sin(theta)."""
    layers = []
    previous_z = 0.
    for bottom, top, ior in SLABS:
        layers.extend(((bottom - previous_z, 1.), (top - bottom, ior)))
        previous_z = top
    layers.append((EMITTER_Z - previous_z, 1.))

    def offsets(momentum):
        return [dz * momentum / (ior * ior - momentum * momentum) ** .5
                for dz, ior in layers]

    low, high = -1., 1.
    for _ in range(60):
        momentum = (low + high) / 2.
        if sum(offsets(momentum)) < EMITTER_X - RECEIVER_X:
            low = momentum
        else:
            high = momentum

    x = RECEIVER_X
    interfaces = []
    for dx in offsets((low + high) / 2.):
        x += dx
        interfaces.append(x)
    assert isclose(interfaces.pop(), EMITTER_X, abs_tol=1e-12)
    assert all(abs(x) < HALF_WIDTH for x in interfaces)
    return interfaces


def fresnel_transmission(interfaces):
    """Product of interface power transmission for the primary chain."""
    x0, z0 = RECEIVER_X, 0.
    transmission = 1.
    surfaces = [(z, ior) for bottom, top, glass in SLABS
                for z, ior in ((bottom, glass), (top, 1.))]
    n_in = 1.
    for x, (z, n_out) in zip(interfaces, surfaces):
        dx, dz = x - x0, z - z0
        cos_in = dz / hypot(dx, dz)
        sin_out = n_in / n_out * abs(dx) / hypot(dx, dz)
        cos_out = (1. - sin_out * sin_out) ** .5
        rs = (n_in * cos_in - n_out * cos_out) / (n_in * cos_in + n_out * cos_out)
        rp = (n_out * cos_in - n_in * cos_out) / (n_out * cos_in + n_in * cos_out)
        transmission *= 1. - (rs * rs + rp * rp) / 2.
        x0, z0, n_in = x, z, n_out
    return transmission


def main():
    interfaces = refracted_chain()
    assert len(interfaces) == 8
    reference = fresnel_transmission(interfaces)
    exact_p = HALF_WIDTH / SLABS[-1][1] / SEED_SLOPE_LIMIT
    seed_rng, retry_rng = Random(1510), Random(1511)
    samples, successes, total_trials = 200_000, 0, 0
    for _ in range(samples):
        if not trace(seed_rng.uniform(-SEED_SLOPE_LIMIT, SEED_SLOPE_LIMIT)):
            continue
        successes += 1
        trials = 1
        while not trace(retry_rng.uniform(-SEED_SLOPE_LIMIT, SEED_SLOPE_LIMIT)):
            trials += 1
        total_trials += trials
    estimated_p = successes / samples
    mean_trials = total_trials / successes
    estimate = reference * total_trials / samples
    assert abs(estimated_p - exact_p) < .005
    assert abs(mean_trials * exact_p - 1.) < .02
    assert abs(estimate / reference - 1.) < .02
    print(f"phase15rj SMS_SLAB_WEIGHT_REFERENCE interfaces={len(interfaces)} "
          f"samples={samples} exactP={exact_p:.9f} measuredP={estimated_p:.9f} "
          f"exactInverseP={1. / exact_p:.9f} meanTrials={mean_trials:.9f} "
          f"weightedTransmission={estimate:.9f} referenceTransmission={reference:.9f}")


if __name__ == "__main__":
    main()
# 15rj END four-slab SMS weighting reference
