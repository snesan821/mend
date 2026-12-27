# Guide

## Install and check

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python -m unittest discover
python -m examples.smoke offline
```

The last two commands work offline. The tests need about 2 GB of free memory. The smoke test makes a small artificial scan, fills a square hole in it and writes the result to `offline/proposal`.

## Fill a segment

You need the segment as a tifxyz folder (`meta.json`, `x.tif`, `y.tif`, `z.tif`, optionally `mask.tif` and `growth_exclusions.tif`) and the scan it was traced on. Coordinates are full-resolution voxels of that scan. Missing points are `(-1, -1, -1)`.

```bash
python -m mend segment.tifxyz --plan
python -m mend segment.tifxyz filled.tifxyz --volume volume.zarr/0
```

* `--volume` takes the full-resolution array inside a local Zarr, or a `.npy` file. For a crop, add `--origin-xyz X Y Z` with the position of its first voxel.
* `--scan NAME` reads the needed blocks of a public scan over HTTPS. `python -m mend --catalog` lists the names. Make sure it is the scan the segment was traced on. Reading stops at 256 MiB unless you raise `--max-read-mib`.
* `--at ROW COLUMN` fills only the hole that contains this grid point, together with the holes joined to it. Repeat it for more holes. The report then lists only these.
* `--level N` with `--scan` works on pyramid level N. Use it for 2.4 µm scans: a segment with 20 voxels between points becomes 5 at level 2, and the scan data needed drops to about 1/64.
* `--replace-rim` also writes over folded or stretched traced points at the rim of a hole. Without it, no traced point ever changes.
* Every run needs a new output folder. The input is never changed.

**The top third of the prize scrolls.** Up to version 1.2, `--scan` refused to read the top third of 13 scrolls in the catalog, among them PHerc. 1447 and PHerc. 800. That rule belongs to training: people who train ink models leave this part out, so that a result there counts as unseen. Filling a hole trains nothing, so the rule is gone for filling. `--skip-top-third` brings it back if you build training data from the filled surface.

**Holes that stay closed to Mend.** A hole is left alone as a whole when any of its points is black in `mask.tif` or marked in `growth_exclusions.tif`, the file in which VC3D records points that must stay empty. This holds in every mode, `--slits` included. When VC3D grows a segment further, it writes a mask that is black at every hole, so Mend fills nothing by default. For such a segment add `--allow-masked-gaps`. It lifts the black mask only. A hole with a point marked in `growth_exclusions.tif` stays open either way. If one of these files is there but cannot be read, Mend stops.

**Point spacing.** From 0.5 to 24 voxels between points. Tested on real scans at 2, 4, 5, 8, 12 and 20. Lengths in the checks count in voxels, so the same hole gets the same answer on a fine and on a coarse grid. The largest single hole filled in these tests had 20,081 missing points. For one hole, Mend holds at most 2 GiB of scan at a time, all its buffers together. Solving, and the libraries that read the scan, need some memory on top. A hole that needs more, or is too large for the solver, stays open.

## What it does to a hole

1. **Rim.** Automatic tracers often leave folded or stretched points where a patch ran out. Mend solves without such points and their direct neighbors within eight points of a hole, thin spurs, and loose pieces of fewer than 64 points. They stay in the surface as they were, unless you add `--replace-rim`. Trimming never joins an enclosed hole to the outside.
2. **Neighbors.** Enclosed holes with fewer than four points between them are filled as one. Such joins can form a chain. At least 60% of the four points around the result must be traced, so a hole may lie next to the open edge of the segment.
3. **Fill.** A smooth fill is moved along its normals toward the sheet the scan shows. Neighboring points should agree with each other and with the rim. A solve that runs into its search limit goes on from there once. That is the aim, not a guarantee.
4. **Test.** The traced rim is an answer that Mend already has. So each of the four sides of the rim is let go in turn, the scan carries the fill across from the other three, and Mend measures how far from the traced points it arrives. Together with three more measurements (how far the fill moves inside the hole during this, how much the scan changes on the easiest way in from the rim, and how much the scan across the fill looks like the scan across the rim) this gives each point an estimated chance of being more than four voxels off its sheet. Points above 12% stay open. If they make up at most a tenth of the hole and none is above 30%, the hole is closed and they are marked in `suspect.tif`, like every point above 5%. The weights come from hidden holes in four published PHerc. 814 segments, listed in the [split file](results/SPLIT.md) of the test. `python -m examples.real` repeats that test on one segment.
5. **Checks.** These points stay open:

| Reason in `repair.json` | Meaning |
|---|---|
| its sides lie on different sheets | A signed median offset on one released side has magnitude at least six voxels. This suggests a possible sheet change. Inspect any points written in the same region. See `sides_missed_by`. |
| the scan does not carry the sheet across | The chance of being off the sheet is too high, for example where papyrus is torn or missing |
| the scan shows nothing at the rim | There is no contrast to follow |
| folded or stretched cells | The two sides of the hole do not meet cleanly |
| behind the next winding | The fill puts the point on the wrong side of another winding of the same segment. This is checked only when enough windings are near and at least 90% of them are in the same order. Places where the traced points beside the hole are behind it already do not count |
| the sheet turns back at the rim | The sheet bends away from the other side, so there is no direction to fill in |
| no sheet like the rim in the scan | Only where less than 60% of the 40 voxels around a hole are traced, which is too little rim for the test: the scan across the fill looks much less like a sheet than the scan across the rim |

If less than half of a hole is sound, or another check of the solver fails, all of it stays open (`refused`). For every hole in the report, `missing` is `written` plus `left_open`. `holes` lists each enclosed hole of the input, whatever was joined on the way.

`sides_missed_by` holds four signed distances in voxels: toward higher columns, higher rows, lower columns and lower rows.

What the test cannot see: a trace that steps to the next sheet right beside a small hole, on both sides of it alike. Then the traced rim and the fill agree with each other, and both are wrong.

With `--strict` Mend never replaces a traced point, and it fills a hole completely or not at all, and only without any warning. This is close to how release 1.1 worked, and it does not use the test. Add `--include-flagged` to also fill holes with soft warnings.

## Close stripes

```bash
python -m mend segment.tifxyz filled.tifxyz --slits
```

This fills runs of up to 12 missing points, in rows and in columns, also when they reach the edge of the segment. Both sides must be the right distance apart for the number of missing points. That leaves many steps in the surface alone, but it cannot tell every real step from a stripe. A hole with a switched-off point stays open as a whole. Other narrow gaps of this kind are filled too, also round holes up to 12 points across and parts of slightly wider ones. It uses the smooth fill and needs no scan: on the one mesh tested, the 2.4 µm mesh of [villa #2923](https://github.com/ScrollPrize/villa/issues/2923), that was closer to the undamaged surface than following the scan, on the parts of 11 stripes where both were tried. If the segment has other holes, run `--slits` first and a normal fill of its result after it, into another new folder.

## Check the result

| File | Content |
|---|---|
| `x.tif`, `y.tif`, `z.tif`, `meta.json` | The filled surface, with a new UUID |
| `repair.tif` | White where a point was written: every new point, and with `--replace-rim` also the replaced ones |
| `suspect.tif` | White where a written point is less certain: a chance above 5% of being off, little to see in the scan, or a damaged traced point next to it |
| `repair.json` | Each hole Mend looked at: what was missing, what was written, what stayed open and why. With `--at` only the selected holes, with `--slits` one entry for each stripe that could be filled. Holes left out because of a switched-off point are only counted there, by reason |
| `mask.tif` | Which points are in use |
| `growth_exclusions.tif` | Copied from the input when it has one |

Open both surfaces in a viewer and look at a few slices through each large fill: both ends, the middle, and wherever `suspect.tif` is white. If the line leaves its sheet, keep the original there. Make new renders, flattenings and ink predictions from the filled surface. The old ones do not fit it.

For one hole in `--strict` mode, Mend can draw the slices for you:

```bash
python -m mend.example natural --natural --fetch
python -m mend natural/segment natural/comparison --at 38 73 --scan PHerc0009B --max-read-mib 120 --strict --sections --compare --texture
```

This fetches a small public PHerc. 9B segment with a real hole and reads 120 MiB of the scan. Read the [data terms](NOTICE.md) first. `review.svg` shows two raw slices with the smooth fill and Mend drawn in, `texture.svg` the papyrus laid flat for both. Mend writes 82 points there and marks 24 of them as weak, because several layers are plausible.

With `--scan`, `--prioritize-area` picks the holes that together have the most missing points and fit the read limit. It plans before anything is read. If a hole will use the separate method for large rectangles (more than 10,000 points, 3 to 7 voxels apart, no other hole in its rim), the normal order is kept.

## Repeat the main test

```bash
python -m examples.holes
python -m examples.holes --fetch --sites 1
python -m examples.holes --fetch --cache holes-ct --csv holes.csv
```

The first line only says how much would be read. The second does one place (36 MiB). The third does all 40 places and 280 holes (1.4 GB, about ten minutes) and prints the numbers of the README. Read the [data terms](NOTICE.md) first.

[`examples/holes.csv`](examples/holes.csv) lists every hole: the trace, its Parquet file and row in ATLAS-15k, the scan, a checksum of the scan box, the shape, and the counts to expect. `examples/holes.npz` holds the 40 traces, cut to 51 x 51 points. If you have the ATLAS-15k files, `--check-atlas FOLDER` compares the two. With `--vc-mend PROGRAM` the same holes also go through the C++ version.

## Repeat the release 1.1 test

This optional benchmark measures masked reconstruction on **previously scored** traces. It leaves the input files unchanged. It can also make local annotated figures that include the source CT. Read [data conditions and attribution](NOTICE.md) first. Keep the inputs, figures and CSV out of a software release.

### One tracing and three widths

Run these plans without any downloads. They list file names, sizes, numbers of masks and whole CT chunks charged in MiB. The default run just prints the full plan.

```bash
python -m examples.reproduce
python -m examples.reproduce --study width --part 9
```

1. Open the [November 2026 award list](https://scrollprize.org/winners) and follow **ATLAS-15k** by Samir Lerognon to the dataset. Use the `data` directory at revision `fabd0c5496d5584a5f4c5783ee60d471198e182f` (December 7, 2026, checked December 20). Put the actual `train-00009-of-00018.parquet` file in a directory named `atlas`. It takes 470,727,939 bytes. The program checks size and SHA-256 before reading the table. A pointer or a rewritten Parquet file will fail.
2. Install the optional Parquet reader in the same environment. The tested release [PyArrow 26.0.1](https://arrow.apache.org/blog/2026/11/03/26.0.1-release/) dates to November 3, 2026, checked December 20. Mend itself does not require this package.
3. Allow anonymous CT reads with `--fetch` after checking the terms. The first command below installs the reader. The second uses one shared CT box for three sizes on PHerc. 813 and charges 64 MiB. Keep `boxes` to repeat from disk. The final command makes the same measurements with no CT requests.

```bash
python -m pip install pyarrow==26.0.1
python -m examples.reproduce --study width --part 9 --atlas atlas --fetch --cache boxes --figures views --csv part9.csv
python -m examples.reproduce --study width --part 9 --atlas atlas --cache boxes --csv repeat.csv
```

Open `views/PHerc0813-w080.svg`. At width 80, Mend had 112 points beyond four voxels and biharmonic had 1,637 out of 6,400. The raw section here crosses the original center at z = 5,483. Mend would write this proposal. Inspect the dark discontinuity at lower right in the flattened comparison. For a loss, repeat with part 11, the matching Parquet file, a fresh output directory and a different CSV. Open `PHerc0826-w020.svg`. Here Mend flags the proposal for review. It has 40 large errors in 400 points and interpolation has zero. No extra scans are needed for the pictures.

The upper panels average the scan at three depths along the respective surface normals. The lower panels use the same contrast and XY cut for all three surfaces. The first is unmarked. White dashes trace the reference on the others. Intersections use a diagonal from the upper left to the lower right of each grid cell. A single cut cannot reveal the whole error pattern. The withheld grid is used for scoring and drawing only. Even good agreement cannot establish that the original tracing followed the right layer.

### Full replay

Use the 16 Parquet files listed in the plan, 7,647,032,311 bytes in total. These two commands share their verified CT cache. Use new paths for the figures and CSVs. For a smaller run, add `--part` with one of the numbers printed in that study's plan. Omitting `--cache` with `--fetch` skips saving CT.

```bash
python -m examples.reproduce --atlas atlas --fetch --cache boxes --max-read-mib 2870 --csv both.csv
python -m examples.reproduce --study width --atlas atlas --cache boxes --max-read-mib 784 --figures all-widths
```

The full run visits 130 sites. The primary masks charge 2,086 MiB and the nested widths charge 784 MiB. Stored CT boxes take about 626 MB in total. These charges count full 128³-voxel chunks even on cache hits. They exclude metadata, network retries and the separate Parquet files. The default ceiling is 256 MiB. A repeated run with only `--cache` stops on any missing or changed box. If interrupted, keep the verified cache and use new output names. Treat any partial set of figures as incomplete.

| Masks | Points | Mend over 4 | Biharmonic over 4 | Mend mean | Biharmonic mean |
|---|---:|---:|---:|---:|---:|
| 120 primary | 54,782 | 39 | 499 | 0.406473 | 0.620038 |
| 10 at 20 × 20 | 4,000 | 45 | 3 | 0.534098 | 0.747906 |
| 10 at 40 × 40 | 16,000 | 256 | 1,475 | 0.889209 | 1.548556 |
| 10 at 80 × 80 | 64,000 | 2,499 | 19,381 | 1.264047 | 3.373198 |

Means in the table give each physical scroll equal weight. Each error is the absolute displacement along the centered normal of the withheld tracing in voxels. First average within the gap, then within a scroll, then across scrolls. The runner also prints the equal-gap means. On the primary panel these are 0.410559 and 0.653671. The primary sample has 14 physical groups across 17 catalog entries, counting A and B together. All three widths use the same ten sites. Do not treat individual vertices or nested squares as independent trials.

Both methods produced estimates for every mask. With the rules of `--strict` there are 127 writes, 22 reviews and one refusal. Release 1.1 gave the same numbers. The benchmark measures every estimate, including the refused one. A score row includes the method, source locator, policy, hidden count, error counts, mean and coordinate digest. It never writes a repaired surface. This command compares only the two implementations bundled here. The other published methods in the README have separate code, inputs and licenses.

## Use it from Python

```python
import numpy as np
from mend.fill import fill
from recto import surface
from recto.volume import Volume

# "filled.tifxyz" must not exist yet
src = surface.read("segment.tifxyz")
with Volume("volume.zarr/0", limit_mib=100_000) as ct:
    out, changed, suspect, report = fill(src, ct, keep_rim=True)
surface.write("filled.tifxyz", out, change=changed, suspect=suspect, report=report)
```

* `mend.fill.fill` with `keep_rim=True` does what the command does. Without it, damaged rim points are replaced.
* `recto.evidence` holds the test of a fill on its own rim. `mend.fill.fill_slits(src)` closes stripes.
* `mend.windings.Walls` and `mend.windings.switches` find places where a segment with several windings passes through its own neighbor. `mend.windings.reopen` cuts such a patch out, together with the folded points around it, so it can be filled again.
* `recto.guard.propose` solves a single window and returns the estimate with all its warnings.

## Older readers

Software that looks only at `mask.tif` can take an open hole for traced points. This writes a copy whose mask is also black at every open point:

```bash
python -m interop.mask filled.tifxyz portable.tifxyz
```

Use the copy for that software only. Mend itself treats black points as switched off.

## Draw the comparison pictures

`examples/pictures.py` holds the drawing functions behind the pictures in the README. `images/gallery.csv` names the trace, gap and counts for each one.
