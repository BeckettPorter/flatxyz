# `flatxyz`

A fast, standalone `tifxyz` papyrus flattener for the Vesuvius Challenge, written in pure standard-library Rust with zero external Cargo crates.

If you work with Herculaneum scroll surfaces on Windows, Linux, or macOS, `flatxyz` gives you a single executable with no C++, PaStiX, Qt, OpenCV, Docker, WSL, or GPU setup. It reads Vesuvius `tifxyz` folders directly (uncompressed, LZW, Deflate, stripped, tiled, or BigTIFF), flattens them with Hierarchical SLIM + geometric multigrid, keeps your input orientation by default, and writes `VC3D`-ready outputs with [ScrollPrize/villa#2279](https://github.com/ScrollPrize/villa/issues/2279) `meta.json["isometry"]` metrics.

![flatxyz v0.3.20 output opened inside official Windows VC3D](docs/figures/fig5_vc3d_windows_v0320.png)
*A `flatxyz v0.3.20` output (`PHerc0175B-x02482`) opened inside official Windows `VC3D` (commit `583a11a`, Dec 29 2026), rendering full Level-0 papyrus fibers on the left against the public `PHerc0175B` micro-CT volume (the right-hand XY and YZ panels show the scroll center).*

## Quick Start

Download a prebuilt binary from [GitHub Releases](https://github.com/BeckettPorter/flatxyz/releases) (check the release `SHA256SUMS` file), or build locally in a few seconds with `cargo build --release`:

```bash
# Downloaded binary (or ./target/release/flatxyz after cargo build --release)
./flatxyz path/to/input.tifxyz path/to/output.tifxyz --threads 4
```

```powershell
# Windows PowerShell (or .\target\release\flatxyz.exe after cargo build --release)
.\flatxyz.exe path\to\input.tifxyz path\to\output.tifxyz --threads 4
```

Importing straight into `VC3D`'s `.vcobj` object store? Pass an RFC 4122 UUID with `--uuid` (or import with a UUID namespace inside `VC3D`):

```powershell
.\flatxyz.exe examples\PHerc0175B.tifxyz out.tifxyz --threads 4 --uuid 9f7e1c2a-4b3d-4a8e-9c10-2d3e4f5a6b7c
```

Optional Python CLI wrapper (Python 3.11+):

```bash
python -m pip install -e .
python -m flatxyz_py.cli path/to/input.tifxyz path/to/output.tifxyz --threads 4
```

Common flags: `--threads 4`, `--iters 20`, `--mode {hslim|slim|arap}`, `--align-z` (opt-in scroll `+Z` alignment; default keeps input direction), `--no-crease-opt`, `--no-chord-guard`, `--step <voxels>`, `--overwrite`.

To reprint the main archived benchmark tables offline using standard-library Python:

```bash
python benchmarks/print_results.py
```

## Results

Every distortion score compares input and flattened grids on the **exact same 3D papyrus area** using area-weighted Symmetric Dirichlet energy `E_SD` (`2.0` = no distortion; excess = `E_SD - 2`), checked with both exact continuous polygon clipping and nearest-point lattice sampling under uniform defaults (`--mode hslim --iters 20 --threads 4`).

### Side-by-Side Against `flatboi`

![Real micro-CT side-by-side: Input vs flatboi vs flatxyz v0.3.20](docs/figures/fig3_flatboi_vs_flatxyz_v0320.png)

On shared papyrus across all 4 tested surfaces (3 micro-CT patches from the original benchmark set plus million-quad `PHerc1667 w036`), `flatxyz v0.3.20` beats upstream `flatboi` (`VC3D-bf9ae14`, 4 cores) **4 of 4** on untrimmed mean `E_SD` at both 50 iterations (`0.014x–0.699x` continuous excess ratio; nearest-point agrees `4/4`) and 20 iterations (`0.015x–0.557x`), while keeping `94.62%–99.69%` papyrus coverage vs `flatboi`'s `98.68%–99.68%` at 50 iters (`98.63%–99.69%` at 20 iters, nearest-point; `flatxyz` clipped coverage is `94.65%–99.69%`) and splitting **1 lower, 2 level, 1 higher** on same-mask 1%-trimmed excess at both budgets.

| Surface (4 cores) | Shared excess ratio (50 iters / 20 iters) | Same-mask 1% trim (50 iters) | Kept area, nearest (`flatboi` 50 / `flatxyz`) | Wall time, matched Linux (`flatboi` 50 vs `flatxyz`) | Peak RAM, Linux (`flatboi` vs `flatxyz`) |
|---|---|---|---|---|---|
| `PHerc0268-x06062` | `0.019x` / `0.025x` (`flatxyz` lower) | `0.789x` (lower) | `98.68%` / `94.62%` | `9.37 s` vs `0.58 s` (**16.3x**) | `226` vs `49 MiB` (**4.7x**) |
| `PHerc0483B-x02680` | `0.014x` / `0.015x` (`flatxyz` lower) | `1.092x` (higher) | `98.72%` / `96.30%` | `9.82 s` vs `0.44 s` (**22.2x**) | `217` vs `47 MiB` (**4.7x**) |
| `PHerc0175B-x02482` | `0.032x` / `0.029x` (`flatxyz` lower) | `0.954x` (level) | `98.68%` / `97.14%` | `11.24 s` vs `0.50 s` (**22.7x**) | `252` vs `54 MiB` (**4.7x**) |
| `PHerc1667 w036` | `0.699x` / `0.557x` (`flatxyz` lower) | `1.022x` (level) | `99.68%` / `99.69%` | `313.69 s` vs `11.94 s` (**26.3x**) | `5,420` vs `1,304 MiB` (**4.2x**) |

*Windows `flatxyz` wall times are `0.42–0.55 s` on the 3 patches and `11.12 s` on `PHerc1667 w036` (`17.2x–28.2x` vs WSL2 `flatboi` 50-iter; matched-Linux speedup at 20 iters is `7.3x–11.0x`). Neither tool flips a triangle (`flatboi` also writes 4 heatmap PNGs).*

### Held-Out & Original `ATLAS-15k` Segments

![12 held-out ATLAS-15k segments and 12 original benchmark segments plus PHerc1667 w036](docs/figures/fig1_blind_and_dev_v0320.png)

On **12 held-out blind `ATLAS-15k` segments** (8 scrolls, evaluated once after freezing `v0.3.20`) and **12 original `ATLAS-15k` benchmark segments** *(originally blind in `v0.3.1`, inspected while diagnosing creases for `v0.3.20`)*, `v0.3.20` cuts saved-grid distortion excess on **all 12 of 12** segments in both sets, combining on-surface crease refinement with a collapsed-chord guard (`E ≈ 5`, dropping folds whose 3D chord shrinks below `1/2.8` of a grid step):

| Benchmark set | Saved-grid excess cut, clipped `[min / med / max]` (nearest med) | Improved (`v0.3.19` -> `v0.3.20` no guard -> `v0.3.20` full) | No-guard clipped med & shared-area ratio vs `v0.3.19` | Full shared-area ratio vs `v0.3.19` (med) | Old area lost vs `v0.3.19` (guard-only loss) | Charged-drop score, all-12 med | Wall time (Win / Linux) |
|---|---|---|---|---|---|---|---|
| **12 held-out blind** (`ATLAS-15k`) | **`+42.8%` / `+61.0%` / `+97.9%`** (`+60.2%`) | `3/12` -> `6/12` -> **`12/12`** | `+4.99%`, ratio `0.242` | `0.188` (`11/12` lower, `1` unchanged) | `0.09–0.97 pp` (`0.00–0.69 pp`) | `-152.0%` | `0.28–0.63 s` / `<= 0.63 s` |
| **12 original benchmark** *(inspected)* | **`+23.7%` / `+66.0%` / `+96.9%`** (`+64.8%`) | `2/12` -> `4/12` -> **`12/12`** | `-8.68%`, ratio `0.188` | `0.093` (`11/12` lower, `1` unchanged) | `0.23–1.24 pp` (`0.00–1.00 pp`) | `-224.7%` | `0.30–0.70 s` / `< 0.76 s` |
| **`PHerc1667 w036`** (`1.16M` quads) | **`+70.2%`** (`+69.6%`) | `+60.0%` -> `+69.6%` -> **`+70.2%`** | `+69.63%`, ratio `0.780` | `0.781` | `0.10 pp` (`0.01 pp`) | **`+68.3%`** | `11.12 s` / `11.94 s` |

*Percentage points (`pp`) measure share of total 3D input surface area. Charged-drop scores fill any papyrus `v0.3.20` leaves out with `v0.3.19`'s own distortion there. Net coverage exceeds `v0.3.19` on **24 of 25** surfaces (`12/12` original, `11/12` held-out, `1/1` `PHerc1667`; flat held-out `PHerc1451-x03298` shifts by `-0.024 pp`, `99.19%` vs `99.21%`). Outside the worst 1% of shared area (same-mask 1% trim vs `v0.3.19`), `v0.3.20` leaves slightly more distortion on 24 of 25 surfaces (median `1.040x` held-out [`0.994x–1.401x`, `4/12 > 1.05x`], `1.116x` original [`1.003x–1.349x`, `9/12 > 1.05x`], and `1.001x` on `PHerc1667 w036`) — the untrimmed gains come from resolving the crease folds.*

![Before vs v0.3.19 vs v0.3.20 per-quad distortion heatmaps](docs/figures/fig2_distortion_maps_v0320.png)

### Fixing the `v0.3.19` 180-Degree Flip on `PHerc0846B` Letters

![PHerc0846B letters ink prediction comparison](docs/figures/fig4_letters_pherc0846b_v0320.png)

In `v0.3.19`, default `+Z` alignment flipped the published `PHerc0846B` letters surface (`brkzak/Pherc0846B_submission`) 180° upside down, cutting `reader-v3` fine detail by `-0.069` to `-0.091` below `flatboi`. `v0.3.20` preserves the input direction by default (`0.00°` forced rotation; opt-in `--align-z`). Across three synthetically distorted grids of that surface, `v0.3.20` recovers the blurred strokes (`+0.042` to `+0.112` full, `+0.108` to `+0.211` fine over the uneven input), beats `v0.3.19` default by `+0.077` to `+0.095` fine, and scores level with `flatboi` (`+0.004`, `+0.011`, `-0.005` fine). Pure 180° image rotation controls confirm rotation alone drops fine detail by `-0.088` to `-0.109`.

### 34 Published Stretched Segments & Official Windows `VC3D` Check

- **34 published stretched segments (`SharpMeow/vesuvius-segment-atlas`):** On shared papyrus steps within 10% of true length, `v0.3.20` scores **23 better, 8 level, 3 worse, and 0 failed** (`22/8/4/0` under continuous `#2279` bounds; median rises `0.8937 -> 0.9163` on shared papyrus and `0.8421 -> 0.8988` whole-grid). Post-hoc, large segments (`>= 20 cm²`) improve `19/19` under `|q-1| <= 0.1` (`18/19` under `#2279`, where `PHerc0306B w074` is level), while smaller crumpled pieces (`< 20 cm²`) split `4` better, `8` level, and `3` worse. All 34 pass `vc_reader` `checkScale < 2.0%` (max `1.86%`), `#2279` parity `< 5.0e-7`, and `0` geometry errors.
- **Official Windows `VC3D` (`VC3D-583a11a-2026-12-29-win64.zip`):** All 6 distinct tested `v0.3.20` surfaces (`7` conversions, including the bundled example) convert cleanly with `vc_tifxyz2obj.exe` (`0` errors, `0.12–0.20 s`), and in live `VC3D.exe` the import job ingested the surfaces with zero problems and rendered Level-0 fibers (top image). `vc_render_tifxyz.exe --strict-scale` also wrote a `29×29` remote S3 tile cleanly without a scale error before hanging on remote S3 teardown (matching the raw unmodified input surface's behavior).
- **Zero geometry errors & cross-platform determinism:** Across all **59 distinct geometry input meshes** (`58` surfaces, since `PHerc1667 w036` appears in two published meshes; `63` total evaluations including the 4 repeated `flatboi` runs), `v0.3.20` produces `0` flipped triangles, `0` source-chart reversals, `0` overlaps, `0` crossings, `0` bridged holes, `0` checked float32 surface-drift violations (`25,000`-node samples on `w036` and large stretched meshes), `checkScale < 2.0%`, and `#2279` parity `< 5.0e-7`. On all 27 core tested grids (`12` held-out + `12` original + `PHerc1667 w036` + `PHerc0500P2_00225` + bundled example), `x.tif`, `y.tif`, `z.tif`, `mask.tif`, and correspondence files (`FCR1`) are byte-identical across Windows x64, Linux x64, and `1/2/4` threads (`12` Rust tests and `24` Linux / `8` core Windows Python tests pass). At 4 threads, all 3 `PHerc0846B` letters grids also match across the four TIFFs between Windows and Linux, and `32/34` stretched meshes match across the four TIFFs and `FCR1` between OSes; the two largest stretched meshes (`PHerc1667 w011` and `PHercParis4 spiral`) differ between Windows and Linux (`w011` matches across 2 and 4 threads within each OS, with `0.000002` `within_10pct` diff between OSes; `spiral` was not thread-swept).

## What Changed in `v0.3.20`

- **Resolved extreme crease triangles:** Added on-surface crease refinement, an exact enclosed-hole guard, an `E ≈ 5` collapsed-chord guard, and a global overlap guard so all `E > 100` spikes disappear (`max E < 5.94` across all 25 `ATLAS-15k` / `PHerc1667` surfaces) while keeping more total papyrus than `v0.3.19` on 24 of 25 surfaces.
- **Preserved input orientation & collision-only island packing:** Keeps your input direction by default (`--align-z` opt-in) and shifts disconnected components only when their snapped footprints actually collide.
- **Native compressed, tiled, and BigTIFF reader:** Pure-Rust TIFF decoder reads uncompressed, LZW, Deflate, stripped, tiled, and BigTIFF files directly.
- **Reader scale safety & exact `#2279` metadata:** Round-trip exact `scale` formatting keeps `#2279` parity `< 5.0e-7`, and a single deterministic tighter-tolerance retry (`rel_energy_tol = 1e-4`, per-attempt `max_iters` cap, zero metadata rescaling) resolves cases where default early stopping left `checkScale >= 2.0%`.
- **Cross-platform & cross-thread determinism:** Fixed 4-chunk reductions and quantized UV snapping keep all 27 core tested grids byte-identical across `1/2/4` threads and between Windows and Linux (four TIFFs + `FCR1`); at 4 threads, all 3 letters grids match on the four TIFFs and `32/34` stretched meshes match on the four TIFFs + `FCR1` between OSes (the two largest stretched meshes differ between Windows and Linux).

See [CHANGELOG.md](CHANGELOG.md) for release notes and [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for full tables, controls, and CLI reference.

## Limitations

- **Folded margins & charged-drop scores:** On tightly folded patches where `v0.3.19` bridged creases with `E > 100` faces, `v0.3.20`'s collapsed-chord guard leaves out `0.00–1.00 pp` of folded area (`0.01 pp` on `PHerc1667 w036`). Charging all old-only area back at `v0.3.19`'s distortion leaves all-12 charged medians negative (`-152.0%` held-out, `-224.7%` original; `+68.3%` on `PHerc1667 w036`), while distortion **excess** on the shared intersection drops **26.8%–97.6%** across the 22 creased `ATLAS-15k` segments (where `v0.3.19` had a face with `E > 5`; `24.9%–95.5%` without the guard; full-set medians `81.2%` held-out / `90.7%` original with guard, `75.8%` / `81.2%` without; `PHerc1667 w036` drops `21.9%`).
- **Whole-grid step uniformity on `ATLAS-15k` patches:** Whole-grid `within_10pct` shifts by `-1.17` to `0.00 pp` relative to `v0.3.19`, combining small changes on shared papyrus (`-0.67` to `+0.01 pp` held-out, `-0.70` to `-0.01 pp` original) with step uniformity on newly recovered edges (`38.3%–100%`, median `47.3%` held-out; `33.7%–100%`, median `42.4%` original; `33.7%–96.7%` across the 22 `E > 5` creased `ATLAS-15k` patches, or `~34%–66%` on the 21 where `v0.3.19` exceeded `E > 100`).
- **Input orientation:** Preserving input direction leaves upright grids upright and already-inverted grids inverted; pass `--align-z` to align along the scroll axis.
- **No `VC3D` SLIM-button wrapper:** Native `tifxyz` outputs open directly in Windows `VC3D` (`583a11a`), while an experimental `flatxyz-vc3d` button wrapper was excluded because `VC3D`'s `meshGrid` exporter skips non-full-quad boundary points.
- **Platforms & authorship:** Local testing covers Windows x64 and Linux x64; GitHub Actions builds and tests Windows x64, Linux x64, and Apple Silicon (`macos-arm64`), and cross-builds Intel macOS (`macos-x86_64`, build-only, untested locally). Built with AI assistance.

## License

MIT — see [LICENSE](LICENSE).
