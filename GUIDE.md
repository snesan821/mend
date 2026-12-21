# Mend · CT-guided gap repair

An enclosed gap in a traced papyrus sheet can cut across a strip of fibers in an unwrapped image. Mend proposes replacement XYZ coordinates from the surrounding trace and the original scan. It writes a new tifxyz grid you can inspect in a viewer. You can keep the original open beside it.

Use this for an **isolated missing patch with a trusted surrounding surface**. A genuine tear, an intentionally deleted region or a rim on several windings can make any interpolation misleading. A smooth output can still follow the wrong sheet. Inspect every proposal.

## Quick start

Run from the directory containing `mend/` and `recto/`. A CPU is sufficient. The solver has no weights, model service or telemetry. The supplied package pins are the ones exercised in a local virtual environment on Linux. The original dependency release dates were checked December 15, 2026. The package adds [numcodecs](https://pypi.org/project/numcodecs/0.17.1/) for Blosc frames, released October 20 and checked December 16, 2026. Installation needs a source for Python packages. The two checks below work offline after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python -m unittest discover -v
python -m examples.smoke offline
```

The last command creates a small artificial CT stack, writes a damaged grid and makes a proposal in `offline/proposal`. Repeating the command requires a new directory. Check that `repair.tif` marks only the square gap. The smoke test checks file handling. See below for tests with real data.

## Repair a gap in an existing surface

1. Choose a single tifxyz directory containing `meta.json`, `x.tif`, `y.tif`, `z.tif` and optionally `mask.tif`. Coordinates are float32, in level-zero **XYZ voxels**, in the frame of the named scan. Missing nodes must be exactly `(-1,-1,-1)`. The positive scale pair in the metadata should approximate the reciprocal grid spacing in voxels. A 20-voxel lattice normally uses `[0.05, 0.05]`.
2. Preview all enclosed components. No CT is read. The file paths and indices here are examples. Replace them with the actual inputs. Indices are zero-based and box ends are exclusive.

```bash
python -m mend segment.tifxyz --plan
python -m mend segment.tifxyz --plan --at 12 19
```

3. Pick a missing **row and column** from the grid. A bounding-box corner may be outside an irregular gap. Repeat `--at` for additional holes. Omit it to consider every component. The command always writes to a new directory outside the source. Point `--volume` at the level-zero **array** within a local Zarr hierarchy, or at a local uint8 ZYX NumPy file. Set `--origin-xyz` to the global coordinate of the crop’s first voxel if the file contains a crop.

```bash
python -m mend segment.tifxyz reviewed-candidate.tifxyz \
  --at 12 19 --volume volume.zarr/0 --max-read-mib 128
python -m mend offline/gap offline/another \
  --at 12 19 --volume offline/ct.npy --origin-xyz 0 0 0
```

4. For a cataloged open scan, `--scan PHerc0009B` in place of `--volume …` explicitly enables anonymous HTTPS reads of public chunks. Verify that the full volume ID shown by `python -m mend --catalog` matches the mesh. A sample name alone is insufficient. Check the [data terms](https://scrollprize.org/data) for your use. The named reader excludes whole chunks crossing the high-z boundary in the recorded Grand Prize scans. A local array has no identity check or automatic reserved-region filter. Respect all plans for held-out regions and all data restrictions yourself.

## Review a real hole on PHerc. 9B

The open [PHerc. 9B catalog](https://scrollprize.org/data_browser/PHerc0009B) includes surface 20250919064353 aligned to 20250521125136 at 8.64 µm. Read the [terms and credit](NOTICE.md) before using these commands. The first downloads 1,169,974 bytes of geometry and verifies all four files. The second requests 60 scan chunks, at most 120 MiB of raw CT. To use local geometry instead, replace `--fetch` with `--local` followed by the matching tifxyz path.

```bash
python -m mend.example natural --natural --fetch
python -m mend natural/segment natural/proposal --at 38 73 --scan PHerc0009B --max-read-mib 120 --sections
```

Expected output on the December 16, 2026 inputs

```text
Saved natural/segment unchanged. The gap includes row 38, column 73.
Saved natural/proposal/review.svg with two CT sections.
Mend proposed 82 vertices. 0 components skipped. CT 125829120 bytes. Review natural/proposal/repair.json, repair.tif and suspect.tif before use.
```

Open `natural/proposal/review.svg`. The left side shows slices from the original scan. The right side draws the surface intersections over the same pixels. Check the red stretch near the middle of the second cut. The proposal passes through a region with several plausible layers. Mend left 60,668 original vertices intact and marked 24 of the 82 proposals for review. The gap has no reference inside it. This example shows what to inspect before adopting a repair.

To compare the CT-guided proposal with simple interpolation, append `--compare` to the command with `--sections`. To try both commands, choose a new directory for the second run.

```bash
python -m mend natural/segment natural/comparison --at 38 73 --scan PHerc0009B --max-read-mib 120 --sections --compare
```

The rightmost column now shows a biharmonic fill computed from visible XYZ alone. The cuts, grayscale limits and pixels are identical in all columns. `comparison.json` records the Euclidean separation between the two predictions at missing nodes, in scan voxels. On this example the average was 1.15 and the maximum 4.07. Neither value is an error against a known trace. The second mesh is for comparison only. The saved tifxyz and review flags are unchanged. Each invocation has its own read budget. Adding the comparison to a single invocation takes no extra CT reads.

### Follow the fibers through the hole

Use all three switches in one command to see the raw sections and two flattened surfaces from one read.

```bash
python -m mend natural/segment natural/texture --at 38 73 --scan PHerc0009B --max-read-mib 120 --sections --compare --texture
```

Open `texture.svg` next to `review.svg`. Follow a fiber from the intact rim into the blue opening in the left panel. Compare where it continues on the two proposals. Then check the corresponding cuts and nearby raw planes. A fiber that looks continuous in texture can run along a different layer.

* The left view hides every sample whose position or normal depends on a proposed vertex. Blue in either other view means the required CT was unavailable. No synthetic fill is added to these pixels.
* All three panels use the same row and column coordinates. Each pixel averages trilinear samples one voxel on either side of the surface and at the surface. Display limits come from the 1st and 99.5th percentiles on the shared visible rim, rounded to byte values. A flat range falls back to the full byte scale. The views show scan intensity and cannot establish the presence of ink.
* `texture.json` records the limits, support counts, sampling grid, spacing and nominal span. The image has at most 1,024 samples on its longer side. The scale uses median intact edge lengths and can vary locally. The XYZ proposal, flags and CT charge are unchanged. The command requires common visible CT to set contrast. If this fails, omit `--texture` to review the cuts alone.

### Check the raw sections

For your own surface, add `--sections` to a repair with exactly one `--at ROW COL` and a gap listed as `local` in the plan. The option reuses the same CT read. It saves static comparisons only when the solver writes points. Keep the images with the data and respect the same terms. They contain scan samples.

* Each pair passes through the nearest integer section to the selected proposal. XY comes first. The second plane is XZ or YZ, chosen to cut across the local mesh. The arrows show how the native axes run across the page. Each cut uses a window of up to 448 × 448 voxels with a shared grayscale range across both cuts. The figure prints the window limits. Use the original CT to inspect intensities outside that range.
* Lines intersect the triangles formed by the top-left to bottom-right diagonal of each grid cell. Cyan marks observed triangles. Yellow marks a triangle with at least one new vertex. Red takes priority when a triangle touches a vertex in `suspect.tif`. A cut tangent to a triangle can give no visible line. The overlay does not imply subvoxel accuracy.
* Scale bars use the catalog pitch for public scans and raw voxels for local arrays. Inspect adjacent planes and both ends of the repair. If the line leaves the intended layer, keep the original and review the surrounding trace.

## Choose which holes to attempt

For multiple gaps on a public scan, Mend normally tries each component in order if the remaining read budget permits. With `--prioritize-area`, it instead finds the set of local boxes that covers the most missing nodes within that limit. Each node on one chart has the same nominal area. Ties favor more components, then fewer bytes, then earlier component IDs. The plan uses the visible boundary only. It cannot tell which proposals will pass review.

To compare the two policies, use the same PHerc. 9B input prepared above. These commands make separate HTTPS requests. Run only after reviewing the scan terms.

```bash
python -m mend natural/segment natural/default --scan PHerc0009B --max-read-mib 256
python -m mend natural/segment natural/area --scan PHerc0009B --max-read-mib 256 --prioritize-area
```

```text
Mend proposed 192 vertices. 18 components skipped. CT 245366784 bytes. Review natural/default/repair.json, repair.tif and suspect.tif before use.
Mend proposed 236 vertices. 19 components skipped. CT 251658240 bytes. Review natural/area/repair.json, repair.tif and suspect.tif before use.
```

The first run fills components 2, 3 and 14, with 51 proposed points marked for inspection. The second attempts 4, 14, 18 and 19. Two stay open for review. Components 4 and 14 contribute all 236 new points, including 58 marked for inspection. The gap at row 38 and column 73 is component 2, so only the first run fills it. A larger total can still miss the gap you care about. Use `--at` to request specific gaps.

Read `schedule` in the second `repair.json` for the two sets of IDs, planned points and bytes. If a gap needs adaptive reads in band mode, Mend falls back to the original order for the entire selection. The option requires `--scan` and cannot be combined with `--sections`. All mask, exclusion and review checks still apply.

## One surface, before and after hiding a patch

The [PHerc. 800 catalog](https://scrollprize.org/data_browser/PHerc0800) supplies a 108 × 112 tracing aligned to scan 20250521135224 at 8.64 µm. Check its [terms and citation](NOTICE.md) before downloading. The 6,098 missing nodes at the edge belong to the open background. The public grid has no enclosed hole. The example keeps that grid unchanged in `demo/segment` and masks a 4 × 4 square on a second copy. Run once in an empty directory within the project. The first command fetches four public files. The last reads 27 CT chunks. Use a fresh destination when repeating.

```bash
python -m mend.example demo --fetch
python -m mend demo/segment --plan
python -m mend demo/segment demo/check --scan PHerc0800
python -m mend demo/gap demo/filled --scan PHerc0800
```

Expected output on the December 16, 2026 inputs

```text
Saved demo/segment unchanged. In demo/gap only, removed rows 52–55 and columns 54–57.
{"component": 1, "end_rc": [108, 112], "missing": 6098, "skip": "edge", "start_rc": [0, 0]}
Mend proposed 0 vertices. 1 component skipped. CT 0 bytes. Review demo/check/repair.json, repair.tif and suspect.tif before use.
Mend proposed 16 vertices. 1 component skipped. CT 56623104 bytes. Review demo/filled/repair.json, repair.tif and suspect.tif before use.
```

Compare the 16 white pixels in `demo/filled/repair.tif` with the corresponding original XYZ. Their mean Euclidean displacement from the withheld coordinates was 0.375 voxels. The largest was 0.942. These distances use all three axes, unlike the normal errors in the README. This controlled demonstration has a known answer. A natural hole does not. A proposal with no warnings can still be on a different layer.

## Reproduce the geometry comparison

This optional benchmark measures masked reconstruction on **previously scored** traces. It leaves the input files unchanged. It can also make local annotated figures that include the source CT. Read [data conditions and attribution](NOTICE.md) first. Keep the inputs, figures and CSV out of a software release.

### One tracing and three widths

Run these plans without any downloads. They list file names, sizes, numbers of masks and whole CT chunks charged in MiB. The default run just prints the full plan.

```bash
python -m examples.reproduce
python -m examples.reproduce --study width --part 9
```

1. Open the [November 2026 award list](https://scrollprize.org/winners) and follow **ATLAS-15k** by Samir Lerognon to the dataset. Use the `data` directory at revision `fabd0c5496d5584a5f4c5783ee60d471198e182f` (December 7, 2026, checked December 20). Put the actual `train-00009-of-00018.parquet` file in a directory named `atlas`. It takes 470,727,939 bytes. The program checks size and SHA-256 before reading the table. A pointer or a rewritten Parquet file will fail.
2. Install the optional Parquet reader in the environment from Quick start. The tested release [PyArrow 26.0.1](https://arrow.apache.org/blog/2026/11/03/26.0.1-release/) dates to November 3, 2026, checked December 20. Mend itself does not require this package.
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

Both methods produced estimates for every mask. The 127 writes, 22 reviews and one refusal describe what the Mend output policy would do. The benchmark measures every estimate, including the refused one. A score row includes the method, source locator, policy, hidden count, error counts, mean and coordinate digest. It never writes a repaired surface. This command compares only the two implementations bundled here. The other published methods in the README have separate code, inputs and licenses.

## Read the result

| File | Interpretation |
|---|---|
| `meta.json`, `x.tif`, `y.tif`, `z.tif` | New geometry, deterministic UUID, preserved scale, bounds recomputed from valid nodes. Old derived maps and other optional channels are deliberately omitted. |
| `mask.tif` | Node enablement, separate from the XYZ missing sentinel. If a finer input mask is provided, a zero anywhere in a node block disables that node. |
| `repair.tif` | White wherever a new XYZ was written. Every other coordinate, including masked finite coordinates, is bitwise preserved. |
| `suspect.tif` | White at some newly written points with weak support, a trough or high solve disagreement. These are local cues. Dark pixels can still be wrong. |
| `repair.json` | Source and result digests, volume description, budget, decisions per component, half-open boxes, CT hashes, flags, written counts and diagnostics. |

A zero process exit means a proposal directory was created. **Check `written` and each `skip`**. The tool can skip every gap. Incomplete runs may leave a directory without metadata. Do not load it. Use a fresh output directory for the next attempt.

* By default a flagged component remains missing. `--include-flagged` can emit a soft warning case for inspection, including large rectangles. It cannot override a hard refusal such as severe distortion or an out-of-crop proposal.
* Treat `check-frame`, `folded-rim`, `rough-rim` and `irregular-rim` as reasons to inspect the source mesh. Check `low-contrast`, `dark`, `trough`, `lost-profile`, `disagreement`, `unstable` and `search-limit` against the underlying CT. These diagnostics are heuristics. They cannot establish the correct frame, material or winding.
* Leave `--allow-masked-gaps` off unless a disabled region of missing coordinates really should be repaired. It can enable masked sentinel pixels. Protected finite coordinates never change. Holes meeting a border, lacking four intact rows of rim, or sharing the repair window with another gap are skipped. Repairs from the same run never become anchors.
* The default 256 MiB raw read budget is cumulative across components. Local reads count the requested dense boxes. Remote reads count whole 128³ chunks per request and may count repeated keys again. Metadata, network retries and memory overhead are additional. Large mode may read extra tiles after the first pass. Its plan reports initial cost. Check memory separately. A large local box can occupy gigabytes even when the stored tiles are sparse.
* Use the original mesh, a separate proposal and several raw XY sections through the same gap. Inspect both edges of the repair, the middle and the largest changes. Follow fibers across multiple depths. If the surface crosses a void or steps to another layer, leave the original gap intact. Only after review should you regenerate derivatives such as flattenings and ink predictions.

## Export for downstream readers

Some older software treats a white pixel in `mask.tif` as sufficient evidence of a valid XYZ, even when a gap was left untouched. The Villa revision checked on December 15, 2026 checks coordinates first. For sharing with another tool, use this extra local step. It takes an original, unmodified proposal and a fresh destination.

```bash
python -m interop.mask offline/proposal offline/portable
```

The new copy has zero mask pixels for **all** unresolved nodes. XYZ, prior decisions and review maps stay intact. Its UUID and export record identify the change. Active points at Z = 0 cannot be exported for these older readers. The export will refuse a changed or incomplete proposal. Keep the original for future repairs. Masked gaps in the exported copy are protected unless explicitly enabled. This interoperability check follows the older reader model documented in tifxyz-doctor.

## Python integration

```python
import numpy as np
from recto import surface
from recto.repair import repair
from recto.volume import Volume

src = surface.read("offline/gap")
suspect = np.zeros_like(src.enabled)
with Volume("offline/ct.npy", limit_mib=8) as ct:
    out, changed, log = repair(src, ct, locations=[(12, 19)], suspect=suspect)
surface.write("offline/from-python", out, change=changed, report=log, suspect=suspect)
```

Use `recto.repair.repair` for practical work. The lower-level `recto.guard.propose` assumes an already isolated local window and returns all estimates, including refused ones. Large rectangular gaps over 10,000 vertices at 3–7 voxel pitch use a separate tile-based path. The method never infers ink, recognizes letters, decides whether a missing surface exists, grows an open boundary or re-flattens a whole scroll.

Original software under [MIT](LICENSE). Read [the credits and separate data terms](NOTICE.md) before using or sharing any derived output.
