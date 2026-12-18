"""Small exhaustive checks on the public scheduling rule."""
from itertools import product
from random import Random
import unittest

from mend.budget import CHUNK, cost, schedule

SCAN = {"shape_zyx": [600, 400, 5000], "exclude_z": 319}


def case(k, n, blocks, start=0):
    return dict(component=k, missing=n, lo_xyz=[0, 0, start], hi_xyz=[128 * blocks, 8, start + 20],
                initial_remote_bytes=CHUNK * blocks, mode="local", skip="")


class BudgetTests(unittest.TestCase):
    def test_largest_patch_can_be_suboptimal(self):
        rows = [case(1, 23, 5), case(2, 12, 3), case(3, 12, 3)]
        self.assertEqual(schedule(rows, SCAN, 6*CHUNK), {"default":[1], "area":[2,3]})

    def test_tie_order(self):
        rows = [case(1, 10, 5), case(2, 5, 3), case(3, 5, 2), case(5, 5, 2), case(8, 5, 2)]
        self.assertEqual(schedule(rows, SCAN, 5*CHUNK)["area"], [3,5])

    def test_extent_and_chunk_exclusion(self):
        # The actual requested positions are below 319. Reading the chunk would exceed it.
        self.assertEqual(cost(case(1, 10, 1, 270), SCAN), 0)
        self.assertEqual(cost(case(1, 10, 1, -1), SCAN), 0)
        self.assertEqual(cost(case(1, 10, 1, 200), SCAN), CHUNK)
        self.assertEqual(cost(case(1, 10, 40), SCAN), 0)
        self.assertEqual(cost(dict(skip="protected-mask"), SCAN), 0)
        self.assertIsNone(schedule([dict(case(1, 5, 1), mode="band")], SCAN, CHUNK))
        with self.assertRaises(ValueError):
            cost(dict(case(1, 2, 2), initial_remote_bytes=100), SCAN)
        with self.assertRaises(ValueError):
            schedule([case(1, 3, 3)]*2, SCAN, CHUNK)

    def test_exhaustive_against_subsets(self):
        rng = Random(6582)
        for _ in range(75):
            limit = rng.randrange(1, 23) * CHUNK + rng.randrange(0, CHUNK)
            rows = [case(i+1, rng.randrange(1, 50), rng.randrange(1, 7)) for i in range(rng.randrange(10))]
            possible = []
            for bits in product((False,True), repeat=len(rows)):
                subset = [r for r, b in zip(rows, bits) if b]
                charge = sum(r["initial_remote_bytes"] for r in subset)
                if charge <= limit:
                    possible.append((sum(r["missing"] for r in subset), len(subset), -charge,
                                     [-r["component"] for r in subset]))
            self.assertEqual(schedule(rows, SCAN, limit)["area"], [-k for k in max(possible)[-1]])
