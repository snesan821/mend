# Mend

**Mend follows the CT scan to propose repairs for holes in a traced papyrus surface. Uncertain areas can remain open.**

![A real hole in a published PHerc. 814 segment: the scan on the surface before and after, and a cut through the sheets](images/real.jpg)

*A real hole in the published PHerc. 814 segment 20250925161630, the largest one completed there. Left and middle: the scan laid flat, before and after. Right: a cut through the sheets along the red line. Traced points blue, new ones orange.*

Mend starts with a smooth fill and moves it along its normals toward the sheet in the scan. Where possible, it releases one side of the rim at a time and measures how closely the result returns to the trace. The default command preserves original points. The Python function needs `keep_rim=True` for that guarantee.

It reads and writes tifxyz and runs on the CPU. A logistic risk model fitted on hidden holes in four segments is built into the code. No weights need downloading.

## Real holes in published segments

Nine published PHerc. 814 segments have 180 enclosed holes with 28,179 missing points. After tuning on four, we froze the Python repair code and scored the other five.

| Five segments, 144 holes, 22,335 missing points | Holes completed | Points written | Folded cells | Elapsed time, including reads |
|---|---:|---:|---:|---:|
| **Mend** | **70** | 8,857 (40%) | 4 | 21 min |
| Mend 1.2, the release before | 12 | 9,053 (41%) | 0 | 13 min |
| VC3D Inpaint | 144 | 22,335 (100%) | 1,334 | 70 min |
| Smooth fill | 144 | 22,335 (100%) | 90 | unmeasured |

VC3D Inpaint (villa 9adb258d, with a three-cell border added to the input) and smooth fill completed every scored hole here. The runs had different input and cache costs. Mend completed 55 of 87 holes under 100 points, 13 of 36 at 100–299 and 2 of 21 at 300 or more. Including tuning segments it completed 90 of 180. See [all test holes](results/real_holes.csv).

The repaired segments are ordinary tifxyz folders. Every new point is white in `repair.tif`, and every original point is bit for bit as published.

**Why holes stay open.** Of 74 incomplete holes, 30 were partly filled. In 47 the scan gave too little support. Six holes had a possible sheet change, based on a median miss of at least 6 voxels in magnitude on one side of a repair region. This warning can accompany a partial fill. Check the proposed points against the scan. Other reasons include distortion, nearby windings and too little rim.

## How often a fill is wrong

A wrong fill is worse than an open hole, because nobody sees it. A real hole has no answer to compare with, so this was measured in three ways.

**1. Hidden twins.** We placed 131 of 144 shapes on traced areas of the same segments under the [placement rules](results/SPLIT.md). The score counts offsets over 4 voxels along the smoothed trace normal among written points. Straight-line distances can be larger.

| 131 hidden holes, 16,707 points | Completed | Points written | Missed | More than 10 voxels off | Holes with a wrong fill |
|---|---:|---:|---:|---:|---:|
| **Mend** | 121 | 98% | **1.52%** | 0 | 20 |
| Mend 1.2 | 52 | 85% | 1.31% | 0 | 17 |
| VC3D Inpaint | 131 | 100% | 4.36% | 27 points | 23 |
| Smooth fill | 131 | 100% | 18.30% | 721 points | 61 |

A wrong fill has over 5% of written points missed or at least four connected misses, including diagonal links. Partial fills count. The largest normal offsets were 8.4 voxels for Mend and 16.7 for Inpaint. Mend 1.2 wrote fewer points and missed a smaller share.

**Inpaint** completed every test hole. In the 16 hidden holes of at least 300 points it had fewer wrong fills (7 against 11), although it missed more points (415 against 169). Excluding points marked unsupported gives 340 misses among 15,544 remaining points (2.19%).

Five large shapes lacked eligible placements and eight exceeded the scan budget. The 13 exclusions remove 5,628 of 22,335 points. See [per-twin scores](results/hidden_twins.csv) and [locations](results/twins.json).

**2. Another trace.** At 11 real holes the other trace agreed with at least 80% of the rim under the [matching rule](results/SPLIT.md). Of 1,089 points each, Mend missed 83/950 comparable points (8.7%) and Inpaint 142/959 (14.8%). Smooth fill missed 247/953 and Mend 1.2 missed 36/696. These are offsets over 4 voxels along each fill’s own normal. Coverage depends on the prediction. The other trace can itself be wrong. See [counts](results/cross.json).

**3. A look.** An initial AI review of cuts through 70 completions flagged [six](results/LOOK.md). This subjective list can miss other questionable repairs. It does not establish correctness.

**Repeat Mend’s counts.** `python -m examples.real 20250930083742 --fetch --twins` fetches one test segment and its scan blocks, fills it and prints counts. The [initial rules and later amendments](results/SPLIT.md) describe selection. The [freeze](results/FREEZE.md) covers the Python repair code.

So a completed hole still needs a look in the scan. Weak points are white in `suspect.tif`; start there.

## Use it

```bash
git clone https://github.com/snesan821/mend && cd mend
python -m pip install -r requirements-runtime.txt
python -m mend segment.tifxyz filled.tifxyz --volume volume.zarr/0
```

`volume.zarr/0` is the full-resolution array the segment was traced on. For a public scan, `--scan PHerc0814 --max-read-mib 6000` reads the needed blocks over HTTPS instead. The command prints a summary:

```text
Mend filled 683 points: 4 holes completely, 3 in part, 1 left open. 0 damaged rim points replaced.
Of 7 enclosed holes in the input, 4 are complete now.
```

* `--plan` lists the holes without reading the scan.
* `--at ROW COLUMN` fills only the hole at that point, together with enclosed holes joined to it (fewer than four points apart).
* `--replace-rim` also writes over folded or stretched traced points at a rim. `--strict` fills only holes without any warning, completely or not at all.
* `--slits` closes stripes up to 12 missing points wide, such as those in [villa #2923](https://github.com/ScrollPrize/villa/issues/2923). It needs no scan.
* `--level 2` with `--scan` reads a coarser copy of a 2.4 µm public scan, for segments with 20 voxels between points.
* A hole with a point that is switched off stays open as a whole: black in `mask.tif` or marked in `growth_exclusions.tif`. **When VC3D has grown a segment further, its mask is black at every hole, and Mend fills nothing.** Add `--allow-masked-gaps` for such a segment. Marked points are never filled.

The [guide](GUIDE.md) covers public scans, the test on the rim, checking a fill, and use from Python.

## In VC3D

[`vc3d/`](vc3d) adds Mend to VC3D: a command, `vc_mend`, and a menu entry, **Fill Holes from CT (Mend)**, when you right-click a surface that is in the project's object store. It fills the holes from the volume you have open and saves the result as a new surface.

<img src="images/vc3d-menu.png" width="225" alt="VC3D's surface menu with the entry Fill Holes from CT (Mend)">

This is a patch for now, so VC3D has to be built from source: [how to build it](vc3d/README.md). On the five test segments `vc_mend` wrote the same 8,857 points as the Python version, bit for bit.

## Artificial holes on other scrolls

These older tests hide holes of simple shapes in existing traces on many scrolls. They measure the solver on clean ground and say less about real holes. The table scores the solver's **estimates** for every hidden point, before any point is left open.

| Estimates | Points | Mend missed | Smooth fill missed | Holes without a miss |
|---|---:|---:|---:|---:|
| 280 holes: 7 overlapping shapes at each of 40 places on 9 scrolls | 172,040 | **0.82%** | 6.82% | **221** against 174 |
| Of those, the 200 holes up to 120 voxels long | 54,520 | **0.14%** | 0.90% | **191** against 169 |
| Release 1.1 test, 120 holes on 14 scrolls | 54,782 | **0.07%** | 0.91% | |

**What the command writes.** On the same 280 holes, each in a small window of its trace, it fills 267, 261 of them completely. It writes 164,517 of the hidden points and misses 0.83% of those. Version 1.2 filled 252 completely and missed 0.74%. The other 13 have no clean rim once damaged points are taken out. The rules changed twice after these holes had first been scored, so the written points are not a blind test. The estimates do not depend on the rules.

**Repeat it:** `python -m examples.holes --fetch` reads 1.4 GB of public scan and repeats the 280 holes in about ten minutes. [`examples/holes.csv`](examples/holes.csv) lists them.

**Spacing.** On 10 older places, estimates for the same holes at different distances between points:

| Hole | At 4 voxels per point: Mend | smooth | At 20: Mend | smooth | Median time at 4, one CPU thread |
|---|---:|---:|---:|---:|---:|
| 80 voxels across, 20 holes | 0.83% | 0.07% | 1.05% | 4.21% | 0.3 s |
| 160 voxels across, 16 holes | 1.68% | 7.65% | 3.46% | 17.12% | 0.9 s |
| 320 voxels across, 14 holes | 3.70% | 29.04% | not tested | | 5.3 s |

Mend refused two more holes of 320 voxels at 4 voxels per point, and they are not in the row. On small holes the smooth fill can be the better one, as in the first row.

**Stripes.** The mesh of villa #2923 is the one mesh tested. Its 43 stripes have 715,536 points, and `--slits` fills all but 1,128. Mend misses 3.0% of the 713,948 filled points that have an answer, straight lines between the two sides 8.4%.

![The same hidden hole in PHerc. 800, filled smoothly and with Mend. The smooth fill misses 2,410 of 6,561 points, Mend 215.](images/top.png)

*A hidden hole, picked because it shows the effect clearly.* The pictures below were picked by a rule: of the holes 160 voxels across on each scroll, the one with the middle error (the worse of the two middle ones). The last one is the hole with the most missed points.

| | |
|---|---|
| ![PHerc. 125](images/PHerc0125.jpg) | ![PHerc. 175A](images/PHerc0175A.jpg) |
| ![PHerc. 800](images/PHerc0800.jpg) | ![PHerc. 813](images/PHerc0813.jpg) |
| ![PHerc. 826](images/PHerc0826.jpg) | ![PHerc. 846A](images/PHerc0846A.jpg) |
| ![PHerc. 1203](images/PHerc1203.jpg) | ![PHerc. 1218](images/PHerc1218.jpg) |
| ![PHerc. 1545](images/PHerc1545.jpg) | ![Mend's worst case](images/worst.jpg) |

## Limits

* A fill can pass every check and still follow the wrong layer, most of all in folds and torn places. If the trace beside a small hole is itself on the wrong sheet on both sides, the test cannot see it.
* The main real-hole comparison covers one scroll, PHerc. 814, at 9.362 µm and 20 voxels between points. The test was fitted there. Its 5-voxel version was only checked on finer copies of two of the tuning segments.
* A fill can sit a few voxels deeper or higher in the same sheet than the trace around it. Then the flat view can show the fibers of its other face.
* Hidden holes lie in papyrus that somebody could trace, and real holes are harder.
* The tests measure distance to an existing trace, which can itself be wrong. They do not measure whether fibers carry on or whether text gets easier to read.
* On two PHerc. 1447 windings, a smooth fill kept ink readings closer to the original than Mend 1.1 did.
* Mend fills holes in surfaces. It does not repair voxel labels, extend a segment past its edge, or find ink.

## Credits

[MIT license](LICENSE) for the Python code, [GPL-3.0](vc3d/LICENSE) for the villa patches. The pictures contain scan data and are [CC BY-NC 4.0](NOTICE.md#pictures). CT scans by the [Vesuvius Challenge](https://scrollprize.org/data). The test traces are [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon. Development and testing used AI assistance.

The real holes and the repaired PHerc. 814 segments come from the Vesuvius Challenge, not from that test set, which supplied the artificial holes.
