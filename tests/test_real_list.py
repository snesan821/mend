"""The lists behind the test on real holes, and the parts of examples/real.py that need no network."""
import csv
import json
import unittest

import numpy as np

from examples.real import RESULTS, cut_twins, distances, holes
from tests.test_real_holes import flat


def records(name):
    with (RESULTS/name).open(newline="") as f:
        return list(csv.DictReader(f))


class Lists(unittest.TestCase):
    def test_omitted_shapes(self):
        areas = {(r["segment"], int(r["hole"])): int(r["missing"]) for r in records("real_holes.csv")}
        twins = json.loads((RESULTS/"twins.json").read_text())
        kept = {(s, t["hole"]) for s, ts in twins.items() for t in ts}
        dropped = [areas[key] for key in areas.keys() - kept]
        self.assertEqual((len(dropped), sum(dropped), sum(n >= 300 for n in dropped)), (13, 5628, 5))

    def test_cross_comparison_denominators(self):
        rows = json.loads((RESULTS/"cross.json").read_text())
        self.assertEqual(len(rows), 11)
        for method, expected in (("new", [1089, 950, 83]), ("inpaint", [1089, 959, 142])):
            counts = [sum(row[method][key] for row in rows) for key in ("written", "compared", "missed")]
            self.assertEqual(counts, expected)

    def test_the_counts_of_the_readme(self):
        rows = records("real_holes.csv")
        self.assertEqual((len(rows), sum(int(r["missing"]) for r in rows)), (144, 22335))
        self.assertEqual({k: sum(r[k] == r["missing"] for r in rows) for k in ("new", "old", "inpaint", "smooth")},
                         dict(new=70, old=12, inpaint=144, smooth=144))
        twins = records("hidden_twins.csv")
        total = {m: [sum(int(r[k]) for r in twins if r["method"] == m) for k in ("written", "missed", "far")]
                 for m in ("new", "old", "inpaint", "smooth")}
        self.assertEqual(total, dict(new=[16329, 249, 0], old=[14195, 186, 0], inpaint=[16707, 728, 27], smooth=[16707, 3058, 721]))

    def test_every_twin_belongs_to_a_hole(self):
        listed = {(r["segment"], int(r["hole"])) for r in records("real_holes.csv")}
        twins = [(s, r["hole"]) for s, q in json.loads((RESULTS/"twins.json").read_text()).items() for r in q]
        self.assertEqual(len(twins), 131)
        self.assertTrue(set(twins) <= listed)


class Twins(unittest.TestCase):
    def test_a_twin_has_the_shape_of_its_hole_and_distances_follow_the_normal(self):
        s = flat(62., n=20)
        s.xyz[3:5, 3:7] = -1
        s.xyz[5, 3] = -1
        labels, numbers = holes(s.valid)
        self.assertEqual(len(numbers), 1)
        cut, twin = cut_twins(s, [dict(twin=1, hole=numbers[0], at=[12, 10])])
        self.assertEqual(sorted(map(tuple, np.argwhere(twin))), sorted((r+9, c+7) for r, c in np.argwhere(labels == numbers[0])))
        self.assertFalse(cut.valid[twin > 0].any())
        with self.assertRaises(ValueError):
            cut_twins(s, [dict(twin=1, hole=numbers[0], at=[4, 4])])
        self.assertAlmostEqual(abs(distances(s, s.xyz+(0, 0, 5))[12, 12]), 5, places=3)


if __name__ == "__main__":
    unittest.main()
