"""Independent planar optics regression for HERO's recorded 24-pane double reflection.

Run with Python 3.10+ and the adjacent JSON fixture. The test only reads the fixture.
Distances are in metres, angles are in radians, and endpoint densities use sphere area.
This reference covers the two broad faces of parallel, constant-index panes in air.
"""
import json
import math
import unittest
from pathlib import Path


def unit(vector):
    length = math.hypot(*vector)
    return tuple(value / length for value in vector)


def unfolded_path(data, pane, endpoint):
    """Solve for the ray hitting both broad faces internally in the specified pane."""
    floor = data["floor"]
    planes = data["planes_z"]
    index = data["ior"] + data["cauchy_b"] * (
        (1000 / data["wavelength_nm"]) ** 2 - 1 / 0.58756 ** 2
    )
    total_glass = sum(hi - lo for lo, hi in zip(planes[::2], planes[1::2]))
    lower, upper = planes[2 * pane:2 * pane + 2]
    effective_glass = total_glass + 2 * (upper - lower)
    air = endpoint[2] - floor[2] - total_glass
    dx, dy = endpoint[0] - floor[0], endpoint[1] - floor[1]
    radius = math.hypot(dx, dy)
    if not (radius > 0 and air > 0):
        raise ValueError("This off-axis fixture requires a light above the stack")
    axis = (dx / radius, dy / radius)
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        cosine = math.sqrt(1 - p*p)
        glass = math.sqrt(index*index - p*p)
        if p * (air / cosine + effective_glass / glass) > radius:
            high = p
        else:
            low = p

    targets = planes[:2 * pane + 1] + [upper, lower] + planes[2 * pane + 1:]
    inside = False
    radial = 0.0
    previous_z = floor[2]
    hits = []
    for i, z in enumerate(targets):
        radial += abs(z - previous_z) * p / (glass if inside else cosine)
        hits.append((floor[0] + axis[0]*radial, floor[1] + axis[1]*radial, z))
        if i not in (2*pane + 1, 2*pane + 2):
            inside = not inside
        previous_z = z

    direction = (axis[0]*p, axis[1]*p, cosine)
    normal = unit(tuple(x-y for x, y in zip(endpoint, data["sphere_center"])))
    emitter_cosine = -sum(x*y for x, y in zip(normal, direction))
    derivative = air / cosine**3 + effective_glass * index**2 / glass**3
    jacobian = max(0.0, emitter_cosine) * p / (radius * cosine**2 * derivative)
    fresnel = 0.5 * (((cosine-glass)/(cosine+glass))**2 +
                     ((index**2*cosine-glass)/(index**2*cosine+glass))**2)
    return hits, direction, jacobian, fresnel


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


class InternalReflectionReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))

    def test_native_vertices_identify_exactly_one_pane(self):
        target = self.data["hits_xyz_triangle"]
        self.assertEqual(len(target), 50)
        matched = []
        starts = []
        for pane in range(24):
            hits, direction, _, _ = unfolded_path(self.data, pane, self.data["emitter"])
            error = max(math.dist(hit, recorded[:3]) for hit, recorded in zip(hits, target))
            if error < 1e-5:
                matched.append(pane + 1)
            starts.append(direction)
        self.assertEqual(matched, [11])
        self.assertLess(max(math.dist(starts[0], d) for d in starts), 1e-7)

    def test_common_area_density(self):
        endpoint = self.data["emitter"]
        _, _, jacobian, fresnel = unfolded_path(self.data, 10, endpoint)
        normal = unit(tuple(x-y for x,y in zip(endpoint,self.data["sphere_center"])))
        tangent = unit(cross(normal, (1, 0, 0)))
        derivatives = []
        for axis in (tangent, cross(normal, tangent)):
            ds = []
            for eps in (-0.0001, 0.0001):
                displaced = [x+eps*t for x,t in zip(endpoint,axis)]
                ds.append(unfolded_path(self.data, 10, displaced)[1])
            derivatives.append(tuple((v-u)/0.0002 for u,v in zip(*ds)))
        numerical_jacobian = math.hypot(*cross(*derivatives))
        self.assertLess(abs(jacobian / numerical_jacobian - 1), 1e-7)
        event_mass = (1 - fresnel)**48 * fresnel**2
        self.assertLess(abs(event_mass / self.data["glass_event_mass"] - 1), 1e-5)
        native = self.data["floor_pdf_w"] * self.data["glass_event_mass"] * self.data["survival_product"] * jacobian
        self.assertLess(abs(native / 1.14049806e-8 - 1), 1e-5)
        # One uniform sphere-area proposal, with one uniformly selected pane.
        sphere = 1 / (24 * 4 * math.pi * self.data["radius"]**2)
        self.assertAlmostEqual(native / (sphere + native), 3.43964928e-6, places=10)


if __name__ == "__main__":
    unittest.main()
