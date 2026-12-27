# A look at all 70 completed real holes

Two cuts through each completed hole of the five sealed segments (`scripts/review.py`), looked at by the AI that wrote the code.
This records the first review. Two cuts do not show a whole hole. Other repairs may also be doubtful.

64 look right: the new line runs on with the sheet it started from, or crosses a short gap between two ends of it. 6 are doubtful:

| Segment | Hole ID in real_holes.csv | Points | Why |
|---|---|---:|---|
| 20250926165636 | 29 | 33 | The trace is torn here, its two sides stand far apart, and the fill crosses packed layers |
| 20250926203608 | 23 | 77 | A sharp step beside one traced point. One side starts near another layer |
| 20250925182632 | 7 | 65 | Crosses layers that stand upright in a fold |
| 20250925182632 | 17 | 38 | The same, in a smaller fold |
| 20250930083742 | 15 | 71 | Half of it runs through torn papyrus, where there is no sheet to follow |
| 20250926165636 | 44 | 43 | Crosses an empty space. Another published trace takes the layer below there (18 points, up to 16 voxels apart, cross.json) |

*File names under `scripts/`, `data/` and `work/` are working files of the test and not in this repository. `examples/real.py` repeats Mend’s counts only.*
