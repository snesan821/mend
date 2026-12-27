# Mend in VC3D

Two patches for [villa](https://github.com/ScrollPrize/villa), made on commit `9adb258d` (December 27, 2026):

1. `vc_mend`, a command that fills a tifxyz folder or a surface in an object store.
2. **Fill Holes from CT (Mend)** in VC3D: right-click a surface in the list. The surface has to be in the project's object store. It uses the volume you have open, asks whether to include holes that are black in the mask, and saves a new surface named `<name>_mended`. If it can fill nothing, it saves nothing. The command output has one line per hole.

## Build

On Debian or Ubuntu. The last line installs packages and programs with `sudo`.

```bash
git clone https://github.com/snesan821/mend
git clone https://github.com/ScrollPrize/villa
cd villa
git checkout 9adb258d
git apply ../mend/vc3d/*.patch
cd volume-cartographer
./build_from_src_debian.sh
```

## Use the command

```bash
vc_mend --volume volume.zarr --input segment.tifxyz --output filled.tifxyz
```

* The input is only read. The output must be a new folder outside it. If nothing can be filled, the command says why, ends with exit code 2 and writes no surface and no report. Otherwise the report on the selected holes is `mend.json` in the output folder; `--report NAME.json` gives it another name there.
* `--volume` is an OME-Zarr path or a URL. Coordinates of the segment are its full-resolution voxels. The command follows the stored pyramid level nearest 8 µm per voxel. `--level N` overrides this.
* `--at ROW COLUMN` fills one hole and the enclosed holes joined to it. `--certain-only` fills only holes without warnings. Traced points stay fixed by default. `--replace-rim` also writes over damaged ones at the rim of a hole.
* A hole with a point that is black in the mask or marked in `growth_exclusions` stays open as a whole. Growing a surface further in VC3D leaves its mask black at every hole, so by default nothing is filled there; `--fill-masked` lifts the black mask. It never lifts a mark in `growth_exclusions`.
* The channels `mend_filled` and `mend_review` mark the written points and the weak ones.
* For one hole, at most 2 GiB of scan is held at a time. One that needs more stays open. Solving and the volume reader's own cache need memory on top.
* The new surface takes over the grid layout from the old metadata, and nothing that can hold an address, a folder or a command.
* An input with an unfinished save (`.vc-save-rollback`) is refused. Open it in VC3D once, then run again.

## Compared with the Python version

Both versions ran on five published PHerc. 814 segments with 144 holes. They wrote and marked the same points, 8,857, all of them bit-identical. They also ran on the 280 artificial holes of the [older test](../README.md#artificial-holes-on-other-scrolls), each in a window of 51 x 51 points, again with the same points in all 280: 164,505 of 164,517 were bit-identical, and the largest distance was 0.000015 voxel.

These windows are too small to exercise the check against other windings; the real segments do that. To repeat the 280 holes:

```bash
python -m examples.holes --fetch --vc-mend /usr/local/bin/vc_mend
```

Differences: the C++ version has no `--slits`, no pictures and no separate method for very large rectangular holes. How both compare with VC3D's own Inpaint on the same holes is in the [README](../README.md#how-often-a-fill-is-wrong).

## License

The patches change villa's `volume-cartographer` and carry its license, GPL-3.0 or later: [LICENSE](LICENSE), [NOTICE](NOTICE).
