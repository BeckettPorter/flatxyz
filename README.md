# `flatxyz`

`flatxyz` flattens curved 3D Herculaneum scroll surfaces (`tifxyz` folders) into clean, low-distortion flat grids on any CPU. It runs 16.3x to 26.3x faster than `flatboi` on Linux (17.2x to 28.2x on Windows vs WSL2) using 4.2x to 4.7x less RAM, needs no GPU, C++, Qt, OpenCV, Docker, or WSL setup, and writes outputs that open straight in `VC3D`.

Written in pure standard-library Rust with zero external crates, `flatxyz` reads uncompressed, LZW, Deflate, stripped, tiled, and BigTIFF `tifxyz` files natively, keeps your surface's original orientation by default, and writes [ScrollPrize/villa#2279](https://github.com/ScrollPrize/villa/issues/2279) `meta.json["isometry"]` metrics.

![flatxyz v0.3.20 output opened inside official Windows VC3D](docs/figures/fig5_vc3d_windows_v0320.png)
*A flattened scroll surface (`PHerc0175B-x02482`) opened directly in official Windows `VC3D` (`583a11a`, Dec 29 2026), showing Level-0 papyrus fibers on the left and the scroll cross-sections on the right.*

## Quick Start

### 1. Download or build

- **Prebuilt binaries (recommended):** Download for Windows, Linux, or macOS from [GitHub Releases](https://github.com/BeckettPorter/flatxyz/releases). Verify downloads with `SHA256SUMS.txt` (all 6 release files) or `SHA256SUMS` (the 4 CI archives).
- **Build from source:** Requires Rust 1.73+ (`cargo build --release` finishes in a few seconds with no downloads).

### 2. Flatten a scroll surface

Test immediately on the bundled real scroll patch (`examples/PHerc0175B.tifxyz`), or replace it with any `tifxyz` folder:

```bash
# Linux / macOS (or ./target/release/flatxyz if built from source)
./flatxyz examples/PHerc0175B.tifxyz out.tifxyz --threads 4
```

```powershell
# Windows PowerShell (or .\target\release\flatxyz.exe if built from source)
.\flatxyz.exe examples\PHerc0175B.tifxyz out.tifxyz --threads 4
```

This creates a standard `tifxyz` folder (`x.tif`, `y.tif`, `z.tif`, `mask.tif`, and `meta.json`) ready for `VC3D` or ink readers.

### 3. Open in `VC3D`

To import straight into `VC3D`'s `.vcobj` object store, pass a standard RFC 4122 UUID with `--uuid` (or assign a UUID namespace inside `VC3D`'s import dialog):

```powershell
.\flatxyz.exe examples\PHerc0175B.tifxyz out_vc3d.tifxyz --threads 4 --uuid 9f7e1c2a-4b3d-4a8e-9c10-2d3e4f5a6b7c
```

### Optional Python wrapper

If you prefer Python (3.11+), install the wrapper package (it calls the compiled `flatxyz` binary from `target/release/`, `FLATXYZ_BIN`, or `PATH`):

```bash
python -m pip install -e .
python -m flatxyz_py.cli examples/PHerc0175B.tifxyz out_py.tifxyz --threads 4
```

### Common options

| Flag | Default | What it does |
|---|---|---|
| `--threads <1..4>` | `4` | Number of CPU threads to use |
| `--iters <N>` | `20` | Maximum outer iterations on the finest pyramid level |
| `--step <voxels>` | Input step | Output grid spacing in voxels |
| `--uuid <NAME>` | From input name | Output `meta.json` UUID for `VC3D` import (native binary) |
| `--align-z` | Off | Rotate output so scroll `+Z` runs along image rows (default keeps input direction) |
| `--overwrite` | Off | Replace an existing output folder instead of stopping |

Run `flatxyz --help` or see [`docs/VERIFICATION.md#8-cli-reference`](docs/VERIFICATION.md#8-cli-reference) for advanced solver and diagnostic flags.

## Results at a Glance

![Real micro-CT side-by-side: Input vs flatboi vs flatxyz v0.3.20](docs/figures/fig3_flatboi_vs_flatxyz_v0320.png)
*Real micro-CT renders of three scroll patches: curved input (left), upstream `flatboi` at 50 iterations (center), and `flatxyz v0.3.20` with default settings (right).*

Every distortion comparison below evaluates grids on the **exact same 3D papyrus area** using uniform defaults (`--mode hslim --iters 20 --threads 4`), with no per-segment tuning.

| Benchmark | What was tested | Result (`flatxyz v0.3.20`, 4 CPU cores) |
|---|---|---|
| **Speed vs `flatboi`** | 3 micro-CT patches + 1.16M-quad `PHerc1667 w036` | **16.3x to 26.3x faster** on matched Linux (`0.44–11.94 s` vs `9.37–313.69 s` at 50 iters; `17.2x–28.2x` Windows vs WSL2; `7.3x–11.0x` at 20 iters) |
| **Memory vs `flatboi`** | Same 4 surfaces (Linux peak RSS) | **4.2x to 4.7x less RAM** (`47–1,304 MiB` vs `217–5,420 MiB`) |
| **Distortion vs `flatboi`** | Same 4 surfaces on shared papyrus (`E_SD`) | **Lower untrimmed distortion on 4 of 4** at 50 iters (`0.014x–0.699x` excess) and 20 iters (`0.015x–0.557x`); keeps `94.62%–99.69%` nearest area vs `flatboi` `98.68%–99.68%` at 50 iters (`98.63%–99.69%` at 20 iters); 1%-trimmed excess splits 1 lower, 2 level, 1 higher |
| **Scroll patches (`ATLAS-15k`)** | 12 held-out blind + 12 original benchmark *(inspected)* | **24/24 clean** (`0` flips, `max E < 5.94`), `94.65%–99.26%` area kept, `0.28–0.70 s` Windows / `< 0.76 s` Linux *(distortion & ablation below)* |
| **Million-quad scroll** | `PHerc1667 w036` (`1.16M` quads / `2.32M` tris) | **70.16%** distortion excess cut (`69.63%` without guard, `68.32%` charged-drop), `99.69%` area kept, `10.39–11.12 s` Windows / `11.94 s` Linux |
| **Ink readability** | `PHerc0846B` letters (3 synthetically distorted grids on 1 public surface, `reader-v3`) | Recovers blurred strokes (`+0.042` to `+0.112` full, `+0.108` to `+0.211` fine over uneven input), matches `flatboi` (`level`), preserves input direction (`0.00°` forced rotation) |
| **Stretched atlas segments** | 34 published stretched segments (`>= 1 cm²`) | **23 better, 8 level, 3 worse, 0 failed** on shared-area step uniformity (`19/19` segments `>= 20 cm²` improve under `abs(q-1) <= 0.1`, `18/19` under `#2279`) |
| **Geometry & `VC3D` checks** | All 59 tested input meshes (`58` surfaces) + Windows `VC3D` | **0 flipped triangles, 0 overlaps, 0 bridged holes**; all pass `vc_reader` scale (`< 2.0%`, max `1.86%`) and `#2279` metadata checks (`< 5.0e-7`); opens and renders directly in `VC3D` (`583a11a`) |

*Benchmark notes:* Neither `flatxyz` nor `flatboi` flips a triangle (`flatboi` also writes 4 heatmap PNGs). Using on-surface crease refinement plus an `E ≈ 5` (`s2_3d < 1/2.8`) collapsed-chord guard, `flatxyz v0.3.20` improves saved-grid distortion excess on `12/12` held-out blind `ATLAS-15k` segments (`+42.84%` min, `+60.96%` median, `+97.90%` max; without the chord guard, `6/12` improve, median `+4.99%`, shared-area ratio `0.242` vs `v0.3.19`; area lost vs `v0.3.19` is `0.09–0.97 pp`, with `0.00–0.69 pp` from the guard) and `12/12` original inspected benchmark segments (`+23.69%` min, `+66.04%` median, `+96.89%` max; without the guard, `4/12` improve, median `-8.68%`, shared-area ratio `0.188`; area lost vs `v0.3.19` is `0.23–1.24 pp`, with `0.00–1.00 pp` from the guard), keeping higher net area than `v0.3.19` on `24/25` surfaces (`11/12` held-out, `12/12` original, `1/1` `w036`) while leaving slightly more distortion outside the worst 1% of shared area on `24/25` surfaces (medians `1.040x` held-out, `1.116x` original, `1.001x` `w036`), confirming the untrimmed gains come from resolving crease folds.

**Full Benchmark Methodology & Verification:** See [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for all per-segment tables across all 59 input meshes, distortion heatmaps, ink-prediction crops, full ablation studies (including guard-off comparisons, charged-drop scores, and same-mask 1%-trimmed ratios), metric sanity controls, and full CLI reference. You can also reprint the archived tables offline with standard-library Python:

```bash
python benchmarks/print_results.py
```

## How It Works & Repository Layout

`flatxyz` flattens the 3D surface mesh using a multi-level isometric solver (Hierarchical SLIM with geometric multigrid) and resamples it onto a regular `tifxyz` grid with guards against folded creases, overlapping faces, and bridged holes. Because it uses only the Rust standard library, there are no external dependencies to build or install.

- `src/`: Standalone pure-Rust flattener and native TIFF codec (`main.rs`, `slim.rs`, `rasterize.rs`, `mesh.rs`, `tiff_io.rs`, `tiff_codec.rs`).
- `examples/PHerc0175B.tifxyz/`: Bundled real scroll patch for quick testing.
- `flatxyz_py/`: Optional Python wrapper and independent evaluators.
- `benchmarks/`: Archived `v0.3.20` JSON results (`results/`), pinned dataset manifests (`manifests/`), offline table printer (`print_results.py`), and nearest-point shared-papyrus evaluator (`same_papyrus.py`).
- `docs/VERIFICATION.md` & `docs/figures/`: Full per-segment tables, verification checks, and figures.
- `tests/`: Automated Rust and Python test suites (`12` Rust tests; `24` Linux / `8` core Windows Python tests).
- `CHANGELOG.md`: Version history and release notes (see [CHANGELOG.md](CHANGELOG.md)).

## Limitations

- **Tightly folded margins:** Along sharp folds where a flat grid cannot follow a crease without extreme stretching, the collapsed-chord guard trims a small amount of folded area (`0.00–1.00 pp` of surface area on tightly folded patches, `0.01 pp` on `PHerc1667 w036`) instead of creating severe distortion spikes. Full coverage, charged-drop, trimmed-distortion, and ablation numbers are documented in [`docs/VERIFICATION.md`](docs/VERIFICATION.md).
- **Small crumpled pieces:** Large stretched segments (`>= 20 cm²`) consistently improve (`19/19` under `abs(q-1) <= 0.1`, `18/19` under `#2279`), while small crumpled segments (`< 20 cm²`) have mixed step-uniformity results (`4` better, `8` level, `3` worse).
- **Input orientation:** Preserving input direction keeps upright grids upright and already-inverted grids inverted. Pass `--align-z` if you want scroll-axis alignment.
- **Determinism on the largest meshes:** The output TIFF grids (`x.tif`, `y.tif`, `z.tif`, `mask.tif`) and correspondence exports (`FCR1`) are byte-identical across Windows, Linux, and `1/2/4` threads on all 27 core tested grids (at 4 threads, all 3 letters grids also match on the four TIFFs and `32/34` stretched meshes match on the four TIFFs + `FCR1` between OSes; `meta.json` still records run-specific wall timings). The two largest stretched meshes (`PHerc1667 w011` and `PHercParis4 spiral`) have small floating-point coordinate differences between Windows and Linux (`w011` matches across 2 and 4 threads within each OS, with `0.000002` step-uniformity difference between OSes; `spiral` was only tested at 4 threads).
- **Standalone CLI (not a `VC3D` plugin):** Native `tifxyz` outputs open directly in Windows `VC3D` (`583a11a`), while an experimental in-app `VC3D` button wrapper was excluded because `VC3D`'s `meshGrid` exporter skips non-full-quad boundary points.
- **Platforms & authorship:** Local testing covers Windows x64 and Linux x64; GitHub Actions builds and tests Windows x64, Linux x64, and Apple Silicon (`macos-arm64`), and cross-builds Intel macOS (`macos-x86_64`, build-only, untested locally). Built with AI assistance.

## License

MIT. See [LICENSE](LICENSE).
