"""The public recipe: its list, its windows and its counting. No network."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples import holes


class Recipe(unittest.TestCase):
    def test_list_matches_the_windows(self):
        with (holes.HERE/"holes.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        places = holes.sites()
        points = {name: int(m.sum()) for name, m in holes.shapes()}
        self.assertEqual((len(rows), len(places), len({p["scan"] for p in places})), (280, 40, 9))
        self.assertEqual([(r["trace"], r["part"], r["row"], r["scan"], r["hole"], int(r["points"])) for r in rows],
                         [(p["trace"], str(p["part"]), str(p["row"]), p["scan"], n, k) for p in places for n, k in points.items()])
        total = {k: sum(int(r[k]) for r in rows) for k in ("points", "mend_missed", "smooth_missed", "default_written", "default_missed")}
        self.assertEqual(total, dict(points=172040, mend_missed=1407, smooth_missed=11729, default_written=149400, default_missed=1110))

    def test_a_miss_is_measured_along_the_normal(self):
        i, j = np.indices((51, 51), dtype=float)
        trace = np.stack((100+4*j, 100+4*i, np.full((51, 51), 50.)), -1).astype("f4")
        where = np.zeros((51, 51), bool)
        where[20:30, 20:30] = True
        for shift, expected in (((9, 9, 0), 0), ((0, 0, 4), 0), ((0, 0, 4.1), 100)):
            self.assertEqual(holes.missed(trace, trace+np.float32(shift), where), expected)

    def test_plan_reads_nothing_and_a_wrong_box_is_refused(self):
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(holes.main([]), 0)
        self.assertIn("280 holes. 1386 MiB", text.getvalue())
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as error:
            site = holes.sites()[0]
            lo, hi = holes.box(site)
            np.save(Path(t)/f"{site['trace']}.npy", np.zeros((hi-lo)[::-1], np.uint8))
            with self.assertRaises(SystemExit):
                holes.main(["--cache", t, "--sites", "1"])
        self.assertIn("differs from the one that was scored", error.getvalue())


if __name__ == "__main__":
    unittest.main()
