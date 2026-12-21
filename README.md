# Mend

A hole in a papyrus trace interrupts the fibers in a flattened image. Filling it by smooth interpolation can follow a neighboring layer. Mend checks the CT along the estimated surface normal and writes a second tifxyz grid for comparison. It keeps every observed vertex fixed. It runs on CPU without model weights.

## Try it

From a fresh Python environment, install with `python -m pip install -r requirements-runtime.txt`. Then use the original tifxyz and its matching level-zero array.

```bash
python -m mend segment.tifxyz --plan
python -m mend segment.tifxyz proposal.tifxyz --volume volume.zarr/0
```

Open the original and the proposal together. White in `repair.tif` marks the new points. Check those points in raw CT across both edges and the middle. A zero exit can mean every gap was skipped. Read `repair.json` for the reason. The [guide](GUIDE.md) includes a real PHerc. 9B hole, a controlled PHerc. 800 example, an offline test and Python integration.

For a single local gap, add `--at ROW COL --sections` to the second command. Open `review.svg` beside the new grid to see two cuts of raw CT, each paired with the same cut under the mesh. A red line touches a point marked for review. The figure uses the CT already read by the solver.

With `--sections --compare`, the same two cuts also show how a biharmonic fill would track the scan. Add `--texture` to [follow the fibers](GUIDE.md#follow-the-fibers-through-the-hole) across both estimates in `texture.svg`. Inspect differences against the original slices. These comparisons reuse the same CT read and leave the output grid unchanged.

For several gaps on the same public scan, `--prioritize-area` chooses which local repairs to try under the read limit. It can skip a hole the default would fill. See [the two PHerc. 9B runs](GUIDE.md#choose-which-holes-to-attempt).

## What changed in testing

* **39 of 54,782** hidden vertices missed by more than four voxels along the reference normal. Biharmonic interpolation missed 499, RF missed 1,564 and Villa's default fill missed 1,886. The test covered 120 gaps from 14 physical scroll groups. It includes soft warnings.
* **3.905%** exceeded four voxels on 80-node squares at ten fresh sites on ten physical scrolls. The lowest alternative was RF at 7.678%. On 20-node squares, biharmonic interpolation had the fewest large misses.
* **0.196 s** median solve time over all 120 gaps. One Intel Core i7-11800H thread, CT already in memory. Download and file handling can take longer.

```text
Vertices beyond four voxels (%)    20 × 20   40 × 40   80 × 80
Mend                                 1.125     1.600     3.905   ██
RF                                   4.475     8.506     7.678   ████
SurfNet S5                           1.750    14.200    26.956   █████████████
Biharmonic                           0.075     9.219    30.283   ███████████████
Villa                                2.175    24.256    50.142   █████████████████████████
```

Bars show the 80-node rates. We hid three nested squares on each trace. All five methods returned all 30 proposals. RF and SurfNet S5 used the same limited scan box as Mend, with zero outside it. This tests a local crop. Full scan access could change the comparison.

**Try the comparison yourself.** Run `python -m examples.reproduce` for a download plan. The [benchmark guide](GUIDE.md#reproduce-the-geometry-comparison) shows how to regenerate all 150 Mend and biharmonic comparisons or start with a single tracing. Each optional width figure puts both repairs beside the original tracing and overlays their contours on a shared CT slice. Inspect PHerc. 813 at 80 vertices across, then PHerc. 826 at 20. The latter has 40 large misses with Mend and none with interpolation. All review and refusal cases count.

In a survey of public segments, the defaults proposed 135 fills in 46 of 232 folders, using one alignment per folder. They covered 1.62% of estimated missing grid area. Under the same 256 MiB allowance per grid, the optional area setting raised this to 3.10% overall. Six folders lost coverage. We do not know the correct points inside the natural gaps.

On two previously studied PHerc. 1447 windings we also hid 32 gaps and checked what happened to a fixed ink reader. Biharmonic interpolation stayed closer to the original trace on 27 of 32 holes and gave higher ink average precision on both windings. It won on mean normal error on all eight narrow slits. Compare both approaches before accepting a repair.

The accuracy tests hid parts of existing traces on real CT. The reference can be inaccurate. The four-voxel threshold measures error. A sheet change needs separate evidence. On the 120 gaps, mean absolute normal error was 0.4065 voxels against 0.5307 for a hindsight choice among nine alternatives. A separate 14-gap native test went the other way, 0.8593 against 0.8094. The hindsight comparison includes refiners applied outside their intended use. See the appendix below.

## When to leave a gap open

Use this on an isolated hole with at least four rows of sound surrounding geometry. Mend skips exposed borders and ambiguous or unsupported gaps by default. A real tear can be physically impossible to fill. Of 104 proposals the default checks would write on the 120-gap test, 13 had at least one vertex more than four voxels from the trace along its normal. Those 13 accounted for 35 of the 39 large misses. Inspect the entire repair, including unmarked points.

## Appendix on comparisons

Villa's default fill and biharmonic interpolation use geometry alone. The RF frame solver and the five-run SurfNet S5 with base weights use CT. The 1,564 figure uses RF with the original volume context. A later 120-gap check with S5 limited to the local box yielded 1,047 misses. Both comparisons were added after the original Mend results. Neither supplied an initial estimate to Mend. Several used Chase Hendrick's tools for refining complete surfaces, applied after interpolating a hole. That experiment measures the combination and cannot establish how those refiners perform in their intended setting. The nine-way choice used the hidden answer for each gap. Such a choice is unavailable when repairing a real surface. No claim of overall superiority.

[MIT license](LICENSE) · [Data conditions and credit](NOTICE.md). The package is code only. It contains no scans, traces, weights or measurements at individual coordinates.
