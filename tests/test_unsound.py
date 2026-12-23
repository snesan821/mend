"""A gap whose fill mostly lacks support is refused, also when nothing else is wrong."""
import unittest
from unittest.mock import patch

import numpy as np

from mend.fill import fill
from recto import repair as module
from recto.guard import propose
from tests.test_fill import Memory, scan, sheet


class Unsupported(unittest.TestCase):
    def outcome(self, share):
        s = sheet()
        s.xyz[22:32, 20:30] = -1

        def solver(d, ct, lo, ignore=None):
            e = propose(d, ct, lo, ignore)
            e.support = np.ones(d.shape[:2])
            e.support[:, :4+int(10*share)] = 0
            return e
        with patch.object(module, "HARD", module.HARD):
            _, changed, report = module.repair(s, Memory(scan()), partial=True, include_flagged=True, solver=solver)
        return int(changed.sum()), report["decisions"][0]

    def test_mostly_unsupported_is_refused(self):
        written, row = self.outcome(.6)
        self.assertEqual((written, row["skip"]), (0, "refused"))
        self.assertIn("unsound", row["flags"])

    def test_partly_unsupported_is_filled_in_part(self):
        written, row = self.outcome(.3)
        self.assertEqual(written, 70)
        self.assertEqual(row["left_open"], 30)

    def test_nothing_is_filled_in_an_empty_scan(self):
        s = sheet()
        s.xyz[22:32, 20:30] = -1
        for value in (0, 90):
            _, changed, _, report = fill(s, Memory(np.full((140, 360, 360), value, np.uint8)))
            self.assertEqual(int(changed.sum()), 0)
            self.assertEqual(report["decisions"][0]["skip"], "refused")


if __name__ == "__main__":
    unittest.main()
