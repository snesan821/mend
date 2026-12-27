## Real holes, five sealed segments

| Method | Holes completed | Missing points written | Traced points moved | Folded cells | Points put behind the next winding* | Elapsed time |
|---|---:|---:|---:|---:|---:|---:|
| new Mend | 70 of 144 | 8,857 of 22,335 (40%) | 0 | 4 | 0 | 21 min |
| Mend 1.2 | 12 of 144 | 9,053 of 22,335 (41%) | 31 | 0 | 1 | 13 min |
| VC3D Inpaint | 144 of 144 | 22,335 of 22,335 (100%) | 0 | 1334 | 110 | 70 min |
| smooth fill | 144 of 144 | 22,335 of 22,335 (100%) | 0 | 90 | 178 | unmeasured |

\* on the 1 of 5 segments whose windings have a clear order.

## Hidden twins, same five segments

| Method | Holes completed | Points written | Missed (normal offset over 4 voxels) | Normal offset over 10 voxels | Holes with a wrong fill** | Folded cells | Points nearer to the next winding |
|---|---:|---:|---:|---:|---:|---:|---:|
| new Mend | 121 of 131 | 16,329 of 16,707 (98%) | 249 (**1.52%**) | 0 | 20 | 0 | 1 |
| Mend 1.2 | 52 of 131 | 14,195 of 16,707 (85%) | 186 (**1.31%**) | 0 | 17 | 0 | 1 |
| VC3D Inpaint | 131 of 131 | 16,707 of 16,707 (100%) | 728 (**4.36%**) | 27 | 23 | 1 | 0 |
| smooth fill | 131 of 131 | 16,707 of 16,707 (100%) | 3058 (**18.30%**) | 721 | 61 | 4 | 281 |

\** more than 5% of its written points missed, or a connected group of at least four misses, counting diagonals.

Inpaint marks its own points: supported 12484 (69 missed), weak 3060 (271 missed), unsupported 1163 (388 missed).

| Hidden holes by size | new Mend | Mend 1.2 | VC3D Inpaint | smooth fill |
|---|---:|---:|---:|---:|
| under 100 points, 85 holes: missed / written | 36 / 4,088 | 26 / 3,507 | 84 / 4,139 | 266 / 4,139 |
| 100 to 299, 30 holes: missed / written | 44 / 4,893 | 46 / 4,511 | 229 / 4,934 | 825 / 4,934 |
| 300 and more, 16 holes: missed / written | 169 / 7,348 | 114 / 6,177 | 415 / 7,634 | 1967 / 7,634 |

How Inpaint was run: `vc_grow_seg_from_seed --resume SEGMENT --inpaint`, villa main of December 27 (9adb258d), `generations` 0, `min_area_cm` 0,
one solver thread, with the public normal grids of the same scan (20250804134230, surface m7, threshold 0.2). Three empty rows and columns were added around
each grid and cut off again, because it skips holes near the edge of the grid otherwise. It reads the normal grids and not the scan.
Times include different I/O and cache conditions. The scan reader can use parallel requests. Inpaint took 4,189 elapsed seconds and 4,061 user CPU seconds. Mend's time includes reading the scan blocks: from the network where they were not on disk yet, which was the case for most of the new version's run.
