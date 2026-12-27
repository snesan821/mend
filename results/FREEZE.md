# Freeze

We froze the 30 Python files under `mend/` and `recto/` at 01:23 MST on December 27, 2026. Regrouping the commits for publication left those files byte-identical. The digest recorded before the run was `b9eb76b57306a5fa167588ad18801952cb1a2f13123bde50b99f2360442d4b27`. The original sort depended on locale. This reproduces that order for these filenames.

```bash
python - <<'PYTHON'
from hashlib import sha256
from pathlib import Path
paths = [p for d in ("mend", "recto") for p in Path(d).glob("*.py")]
digest = sha256(b"".join(p.read_bytes() for p in sorted(paths, key=lambda p: str(p).replace("_", ""))))
print(digest.hexdigest())
PYTHON
```

The freeze covers the solver and command. Placement and scan loading were revised afterwards. The five segment grids were available for planning. The [placement rules](SPLIT.md) were finalized before scoring. Some scan blocks overlap with tuning.

The recorded test run used `fill(..., keep_rim=True)` and a custom reader that deferred some scan blocks. On the four tuning segments its real-hole coordinates and masks matched ordinary loading. Test outputs for Mend were saved from 01:36 to 01:56 and for Mend 1.2 through 02:21 MST. The reader was committed during the run. The other-trace comparison and counts above 10 voxels are additional diagnostics. Later checks included a C++ comparison.

Tuning results were 20/36 real holes and 61/69 hidden holes complete (previous release 1 and 22). The hidden miss rate was 1.53% of written points (previously 1.92%). See [the example](../examples/real.py) to reproduce Mend’s counts on a test segment.
