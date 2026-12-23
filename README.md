# Mend

**Fill the holes in a traced papyrus surface by following the CT scan.**

![The same hole in PHerc. 800, filled smoothly and with Mend. The smooth fill misses 2,410 of 6,561 points, Mend 215.](images/top.png)

A smooth fill guesses a curve across the hole. Mend starts from that curve and moves it along its normals toward the sheet the scan shows. The aim is a fill on the right sheet, with fibers that carry on. Points that fail one of its checks stay open, and a report gives the reason.

It reads and writes tifxyz, runs on the CPU, and needs no model or weights.

*This hole was picked because it shows the effect clearly. The [gallery](#gallery) below was picked by a rule.*

## Use it

```bash
git clone https://github.com/snesan821/mend && cd mend
python -m pip install -r requirements-runtime.txt
python -m mend segment.tifxyz filled.tifxyz --volume volume.zarr/0
```

`volume.zarr/0` is the full-resolution array the segment was traced on. The command prints a summary:

```text
Mend filled 650 points: 6 holes completely, 0 in part, 3 left open. 0 damaged rim points replaced.
       2 holes: open to the edge of the segment
       1 hole: fewer than four traced points between the hole and the edge
```

Open `filled.tifxyz` next to the original. Written points are white in `repair.tif`, weak ones also in `suspect.tif`, and `repair.json` lists each hole Mend looked at. The original is never changed.

A hole with a point that is switched off stays open as a whole. Points are switched off by black in `mask.tif` or a mark in `growth_exclusions.tif`. **When VC3D has grown a segment further, its mask is black at every hole, and Mend fills nothing.** Add `--allow-masked-gaps` for such a segment. Marked points are never filled, with or without it.

* `--plan` lists the holes without reading the scan.
* `--at ROW COLUMN` fills only the hole at that point, together with enclosed holes joined to it (fewer than four points apart).
* `--slits` closes stripes up to 12 missing points wide, such as those in [villa #2923](https://github.com/ScrollPrize/villa/issues/2923). It needs no scan.
* `--level 2` with `--scan` reads a coarser copy of a 2.4 µm public scan, for segments with 20 voxels between points.
* `--strict` never replaces a traced point and fills only holes without any warning. `--include-flagged` also fills those with soft warnings.

The [guide](GUIDE.md) covers public scans, checking a fill, and use from Python.

## Numbers

Holes were hidden in existing traces, filled, and compared with what had been there. A point is missed when it lies more than 4 voxels from the trace, measured along the trace's normal. The table scores the solver's **estimates** for every hidden point, before any point is left open.

| Estimates | Points | Mend missed | Smooth fill missed | Holes without a miss |
|---|---:|---:|---:|---:|
| 280 holes: 7 overlapping shapes at each of 40 places on 9 scrolls | 172,040 | **0.82%** | 6.82% | **221** against 174 |
| Of those, the 200 holes up to 120 voxels long | 54,520 | **0.14%** | 0.90% | **191** against 169 |
| Release 1.1 test, 120 holes on 14 scrolls | 54,782 | **0.07%** | 0.91% | |

The 40 places were kept out of tuning the solver, which was frozen before these estimates were scored. The rule for leaving points open was changed after a first look at this test, as described below. In the release 1.1 test the RF frame solver missed 2.85% and villa's own hole fill 3.44%.

**What the command writes.** The normal command leaves some points open. On the same holes, each in a small window of its trace, it fills 266 of 280, 252 of them completely. It writes 149,400 of the hidden points and misses 0.74% of those. It also replaces 574 damaged rim points, which are not scored. The other 14 have no clean rim once damaged points are taken out: nine reach the edge of the window, three have another opening in the rim, and two have too narrow a rim. The rule for leaving points open was changed once after these holes had been scored with it, so these written points are not a blind test. The estimates do not depend on that rule.

**Repeat it:** `python -m examples.holes --fetch` reads 1.4 GB of public scan and repeats the 280 holes, estimates and written points, in about ten minutes. [`examples/holes.csv`](examples/holes.csv) lists all 280 holes.

**Spacing.** On 10 older places, estimates for the same holes at different distances between points:

| Hole | At 4 voxels per point: Mend | smooth | At 20: Mend | smooth | Median time at 4, one CPU thread |
|---|---:|---:|---:|---:|---:|
| 80 voxels across, 20 holes | 0.83% | 0.07% | 1.05% | 4.21% | 0.3 s |
| 160 voxels across, 16 holes | 1.68% | 7.65% | 3.46% | 17.12% | 0.9 s |
| 320 voxels across, 14 holes | 3.70% | 29.04% | not tested | | 5.3 s |

Each row compares the same holes. Mend refused two more holes of 320 voxels at 4 voxels per point, and they are not in the row or its time. On small holes the smooth fill can be the better one, as in the first row.

**Stripes.** The mesh of villa #2923 is the one mesh tested. Its 43 stripes have 715,536 points, and `--slits` fills all but 1,128. The surface from before the stripes were lost gives an answer for 713,948 of the filled points. Mend misses 3.0% of those, straight lines between the two sides 8.4%. It also fills 4,624 points of other narrow gaps.

## Gallery

One picture for each scroll in the new test. The rule, written down before any was drawn: take the holes 160 voxels across, order them by Mend's mean error, show the middle one (the worse of the two middle ones). The last picture is the hole with the most missed points in the whole test.

| | |
|---|---|
| ![PHerc. 125](images/PHerc0125.jpg) | ![PHerc. 175A](images/PHerc0175A.jpg) |
| ![PHerc. 800](images/PHerc0800.jpg) | ![PHerc. 813](images/PHerc0813.jpg) |
| ![PHerc. 826](images/PHerc0826.jpg) | ![PHerc. 846A](images/PHerc0846A.jpg) |
| ![PHerc. 1203](images/PHerc1203.jpg) | ![PHerc. 1218](images/PHerc1218.jpg) |
| ![PHerc. 1545](images/PHerc1545.jpg) | ![Mend's worst case](images/worst.jpg) |

## In VC3D

[`vc3d/`](vc3d) adds Mend to VC3D: a command, `vc_mend`, and a menu entry, **Fill Holes from CT (Mend)**, when you right-click a surface that is in the project's object store. It fills the holes from the volume you have open and saves the result as a new surface.

<img src="images/vc3d-menu.png" width="225" alt="VC3D's surface menu with the entry Fill Holes from CT (Mend)">

```bash
vc_mend --volume volume.zarr --input segment.tifxyz --output filled.tifxyz
```

This is a patch for now, so VC3D has to be built from source: [how to build it](vc3d/README.md). On the 280 holes above both versions wrote the same points, at most 0.00002 voxel apart.

## How it decides

1. Folded or stretched points near a hole are taken out, with their neighbors, thin spurs and loose pieces under 64 points. Where no fill is written, they are put back. Enclosed holes with fewer than four points between them are filled as one, and such joins can form a chain.
2. The smooth fill is moved along its normals toward positions where neighboring points agree with each other and with the rim in the scan.
3. Points stay open where cells fold, where the scan shows no sheet like the one at the rim, and where the sheet turns back at the rim. If at least 90% of the nearby windings are in the same order, points that land behind the next winding stay open too, once a hole has enough of them to count. If less than half of a hole is sound, or the solver refuses it, all of it stays open.

## Limits

* Check the result in the scan before you use it. A fill can pass every check and still follow the wrong layer.
* The tests measure distance to an existing trace, which can itself be wrong. They do not measure whether the layer is right, whether fibers carry on, or whether text gets easier to read.
* Hidden holes lie in papyrus that somebody could trace. Real holes may be harder.
* On two PHerc. 1447 windings, a smooth fill kept ink readings closer to the original than Mend 1.1 did.
* `--slits` uses the smooth fill, because on the one mesh tested, on parts of 11 stripes, it was closer than following the scan.
* Mend fills holes in surfaces. It does not repair voxel labels, extend a segment past its edge, or find ink.

## Credits

[MIT license](LICENSE) for the Python code, [GPL-3.0](vc3d/LICENSE) for the villa patches. The pictures contain scan data and are [CC BY-NC 4.0](NOTICE.md#pictures). CT scans by the [Vesuvius Challenge](https://scrollprize.org/data). The test traces are [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon. Development and testing used AI assistance.
