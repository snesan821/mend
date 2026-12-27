# Initial split and counting rules, December 26, 2026, with later amendments below

Data: the published PHerc. 814 segments in `PHerc0814/segments/*/mesh/*-on-20250804134230-9.362um.tifxyz`
of the public Vesuvius Challenge bucket. An enclosed hole is a group of missing points, joined by sides or
corners, that does not touch the edge of the grid. The nine segments of the earlier count hold 180 such holes
with 28,179 missing points (checked with `scripts/census8.py`).

| Use | Segment | Holes | Missing points |
|---|---|---:|---:|
| tune | 20250925212701 | 7 | 868 |
| tune | 20250929040153 | 5 | 176 |
| tune | 20250925222237 | 12 | 3,072 |
| tune | 20251001060526 | 12 | 1,728 |
| **sealed** | 20250925161630 | 21 | 3,449 |
| **sealed** | 20250925182632 | 21 | 3,672 |
| **sealed** | 20250926165636 | 44 | 7,035 |
| **sealed** | 20250926203608 | 38 | 4,376 |
| **sealed** | 20250930083742 | 20 | 3,803 |

Sealed: 144 holes, 22,335 points. Tune: 36 holes, 5,844 points.

Why this split: the first two were already looked at by the judge, so they cannot be sealed. The other two
overlap with the first one in space (`scripts/overlap.py`, geometry only), so papyrus seen in tuning hardly
appears in the sealed set. The one exception: 14% of 20250930083742 lies within 12 voxels of 20250929040153.

Three larger published segments (20250925204843, 20250926051122, 20250928235953; 168 holes, 28,118 points)
are outside the nine. Their grids were available to the tuning code for geometric comparisons.
They provided comparison traces after the freeze. We do not report a second independent benchmark on them.

A separate VC3D trial on PHerc. 1447, segment 20250502182456, closed one of 20 holes (574 missing points). Its grid extends outside the volume. It was excluded from the nine-segment comparison.

## Hidden holes

For every real hole of a segment its own shape is cut out of an intact part of the same segment, at the
nearest shift (grid distance, ties by row then column) where the shape and every point within five points of it
are traced and no other hidden hole or its rim is touched. A second copy is the shape turned by 180 degrees. If there
is no such place within 150 points, the copy is dropped and counted. All hidden holes of a segment are at least five points apart
from one another and from every real gap. The answer is the published trace itself.

## Counting

* Completed: every missing point of the hole is written. Nothing less counts.
* Miss: a written point more than 4 voxels from the hidden trace, along the trace's normal (as in the README).
* Wrong share (headline): missed written points / written points, on the hidden holes.
* Wrong fill: a hidden hole in which more than 5% of the written points are missed, or any run of four joined missed points.
* Folds: cells touching a written point whose two triangles, or a triangle and its neighbor, face opposite ways.
* Next winding: a written point nearer to another winding of the segment than to its own hidden trace, or behind that winding.
* A wrong fill is worse than an open hole. A change that completes more holes and raises the wrong share above
  the old release on the tuning segments is not kept, unless the points it adds are themselves under 1% wrong.

Tuning uses the four tune segments only: their real holes and their hidden holes. Then the code is committed, its hash is
written to FREEZE.md, and the five sealed segments are run once, whatever comes out.

## Changes to this file

* December 27, 00:23 MST, before the freeze. On the test segments only the first
  copy of each hidden hole is used (one hidden twin per real hole). The second copies would push the downloads past 20 GB.
  On the tuning segments both copies stay.
* At the same time we set an 80% rim agreement threshold. The implementation uses the nearest densely sampled trace point,
  with absolute normal offset under 4 voxels and lateral offset under 8. For each written point the later comparison uses the smallest absolute offset along its own fill normal within 45 voxels and under 6 laterally. Points without matches are excluded.
* By 01:26 MST, after the solver freeze and before the scored run, we placed twins at the nearest eligible sites
  in blocks already cached or needed for real holes. This depended on block locations and trace geometry.
  Remaining shapes were tried largest first within the same radius and a total extra budget of 0.9 GB.
  Five lacked an eligible site and eight exceeded that budget. Together these omit 5,628 of 22,335 points. See [placements](twins.json).

*Working files under `scripts/`, `data/` and `work/` are outside this repository. `examples/real.py` replays Mend with the saved placements.*
