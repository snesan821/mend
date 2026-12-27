# Data and software credits

The Python code and its instructions are available under [MIT](LICENSE). The villa patches in `vc3d/` are GPL-3.0 or later, and the [pictures](#pictures) are CC BY-NC 4.0. This package contains no scan volumes. Coefficients for the fitted risk model are in `recto/evidence.py`. It contains 40 [small windows of public traces](#traces). A source address, header check or example command grants no data rights. Review each scan's terms before retrieving or sharing anything. Observe restrictions on commercial use, reserved regions, scholarly publication and derived material.

**Vesuvius Challenge – CT Scans of Herculaneum Papyri**. Credit Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. Vesuvius Challenge. [Dataset and requested citation](https://scrollprize.org/data), HTTP last modified December 17, checked December 20, 2026. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) on the scans used here.

The optional example uses the Vesuvius Challenge contributors’ PHerc. 800 segment 20251028213516, aligned to 20250521135224. The example copies the source, removes a 4 × 4 square on a second grid, then uses a crop of the scan to estimate missing points. The coordinates of the original surface are an approximate reference. The input is available in the [catalog](https://scrollprize.org/data_browser/PHerc0800), checked December 16, 2026. Keep data attribution and changes with any permitted derivatives.

The real-gap example uses the Vesuvius Challenge contributors’ [PHerc. 9B](https://scrollprize.org/data_browser/PHerc0009B) segment 20250919064353, aligned to 20250521125136. The source is unchanged. The new local surface carries proposed vertices. The optional review images show two contrast-adjusted scan sections with a mesh overlay and local textures sampled through both surface proposals. These derivatives retain the data terms. [Scan and segment catalog](https://scrollprize.org/data_browser/PHerc0009B) checked December 16, 2026.

The optional benchmark uses [ATLAS-15k by Samir Lerognon](https://scrollprize.org/winners) from the November 2026 prizes. That entry links to the dataset. The December 7 revision identifies its own material as MIT and retains separate scan terms. Source and organizer links checked December 20, 2026. The program selects existing traces, hides vertices, reconstructs them and can display cropped and contrast-adjusted slices, sampled projections and overlaid intersections. The [catalog](https://scrollprize.org/data_browser/index.json) entries for all 18 CT sources identified CC BY-NC 4.0 on December 20, 2026. Keep the attribution above, the tracing credit, source and license links and a description of changes with any allowed copy of such a figure. Keep the CT, geometry, derived data and generated graphics separate from the software license.

The broader evaluation also used Villa by Vesuvius Challenge contributors, and comparison methods from Chase Hendrick and Mihajlo Nestorović. No code or weights of these methods are distributed here, except the lines of villa that surround the changes in the patches. The CT and traces keep their original terms. Neither endorsement nor affiliation is implied. Software development and testing used AI assistance.

## Traces

`examples/holes.npz` holds 40 windows of 51 x 51 points, copied unchanged from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon, revision `fabd0c5496d5584a5f4c5783ee60d471198e182f`, which its page licenses under MIT (checked December 22, 2026). `examples/holes.csv` names each one. The scans they were traced on are not included and keep their own terms.

## Pictures

The files in `images/` show slices of public CT scans and views sampled from them. They are **not** under the MIT license. They are adapted from **Vesuvius Challenge – CT Scans of Herculaneum Papyri** (authors listed above), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), and are shared under the same license. Changes made: cropped, contrast adjusted, sampled along a surface, surface contours and labels drawn in. The traced surfaces are from ATLAS-15k by Samir Lerognon (MIT).

One picture differs: the trace in `real.jpg` is the Vesuvius Challenge contributors’ [PHerc. 814 segment](https://scrollprize.org/data_browser/PHerc0814) with proposed additions.

| Picture | Scan |
|---|---|
| `real.jpg` | PHerc. 814, 20250804134230, 9.362 µm, on the published segment 20250925161630 |
| `top.png`, `PHerc0800.jpg` | PHerc. 800, 20250521135224, 8.64 µm |
| `PHerc0125.jpg` | PHerc. 125, 20250821151825, 9.362 µm |
| `PHerc0175A.jpg` | PHerc. 175A, 20250521115057, 8.64 µm |
| `PHerc0813.jpg` | PHerc. 813, 20250821151723, 9.362 µm |
| `PHerc0826.jpg` | PHerc. 826, 20250821151701, 9.362 µm |
| `PHerc0846A.jpg` | PHerc. 846A, 20250728152254, 9.362 µm |
| `PHerc1203.jpg` | PHerc. 1203, 20250820131727, 9.362 µm |
| `PHerc1218.jpg` | PHerc. 1218, 20250521120456, 8.64 µm |
| `PHerc1545.jpg`, `worst.jpg` | PHerc. 1545, 20250821151648, 9.362 µm |

`vc3d-menu.png` is a screenshot of VC3D's menu and shows no scan data.

Checked December 22, 2026: the [data page](https://scrollprize.org/data) gives CC BY-NC 4.0 as the default license and asks that publications cite the dataset. It has no separate rule for pictures made from the scans. Reusers must keep the credit and may not use the pictures commercially. A picture used on its own needs its scan, the credit and the license next to it.

The patches in `vc3d/` change [villa](https://github.com/ScrollPrize/villa)'s `volume-cartographer`, contain lines of it, and carry its license, GPL-3.0 or later. Its [license](vc3d/LICENSE) and [notice](vc3d/NOTICE) are included.
