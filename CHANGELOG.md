# Changelog

All notable changes to `flatxyz` are documented here.

## v0.3.20 (2026-12-29)

### Fixed
- **Crease-spanning distortion spikes (`src/rasterize.rs`):** Added fixed-perimeter on-surface crease refinement, an exact enclosed-hole guard, an unconditional `E ≈ 5` (`s2_3d < 1/2.8`) collapsed-chord guard, and a global positive-area triangle-overlap guard. Eliminates all `E > 100` crease triangles (`max E < 5.94` across all 25 `ATLAS-15k` / `PHerc1667` surfaces and `0` overlaps across all 34 published stretched segments, fixing `PHerc0306B w074` from `v0.3.19`'s `mult = 1.2054` / `44` overlapping pairs to `0` overlaps) while keeping more net papyrus than `v0.3.19` on 24 of 25 surfaces (`12/12` original, `11/12` held-out, `1/1` `PHerc1667`).
- **Default 180° flip on `PHerc0846B` letters (`src/main.rs`, `flatxyz_py/cli.py`):** Preserves the input grid's orientation by default (`0.00°` forced rotation). Scroll `+Z` alignment is now opt-in via `--align-z` (`--no-align-z` kept as an explicit alias; passing both exits with an error).
- **Phantom island shifts during component packing (`src/rasterize.rs`):** Separated component packing from orientation and switched collision checks to exact snapped raster footprints with a 2-cell halo so non-colliding islands stay in place.
- **`vc_reader` scale conformance & `#2279` metadata precision (`src/main.rs`, `src/tiff_io.rs`, `src/mesh.rs`):** Switched `meta.json` `scale` formatting to round-trip exact IEEE-754 (`#2279` parity `< 5.0e-7` across all 59 distinct geometry input meshes / 58 surfaces) and added a single deterministic tighter-tolerance retry (`rel_energy_tol = 1e-4`, per-attempt `max_iters` cap, zero metadata rescaling) when measured `checkScale >= 2.0%`, resolving `PHerc0500P2_00225` from `v0.3.19`'s `2.25%` down to `0.75%`.
- **Exact barycentric correspondence replay (`src/rasterize.rs`):** Computes `w2 = 1.0 - w0 - w1` before evaluating 3D coordinates and source coordinates in both initial rasterization and crease refinement, eliminating float32 replay mismatches (`0` mismatches across all checked nodes).

### Added
- **Native compressed, tiled, and BigTIFF reader (`src/tiff_codec.rs`, `src/tiff_io.rs`):** Reads uncompressed, LZW, Deflate, stripped, tiled, and BigTIFF inputs directly in pure Rust (`16` automated codec tests).
- **Cross-platform & cross-thread byte determinism (`src/slim.rs`, `src/rasterize.rs`):** Deterministic 4-chunk reductions and quantized UV snapping make all 27 core tested grids (12 held-out, 12 original, `PHerc1667 w036`, `PHerc0500P2_00225`, bundled example) byte-identical across `1/2/4` threads and between Windows x64 and Linux x64 (four TIFFs + `FCR1`); at 4 threads, all 3 `PHerc0846B` letters grids match on the four TIFFs and `32/34` stretched meshes match on the four TIFFs + `FCR1` between OSes (the two largest stretched meshes, `PHerc1667 w011` and `PHercParis4 spiral`, differ between Windows and Linux; `w011` matches across 2 and 4 threads within each OS).
- **Official Windows `VC3D` compatibility verification (`583a11a`, Dec 29 2026):** Verified `vc_tifxyz2obj.exe` across 6 distinct surfaces (`7` conversions, `0` errors) and live `VC3D.exe` GUI import and Level-0 rendering (`docs/figures/fig5_vc3d_windows_v0320.png`).
- **GitHub Actions release workflow (`.github/workflows/build.yml`):** Automated builds and tests for Windows x64, Linux x64, and Apple Silicon (`macos-arm64`), plus cross-build packaging for Intel macOS (`macos-x86_64`, build-only).
- **Offline benchmark tables (`benchmarks/print_results.py`) & 12 held-out blind `ATLAS-15k` segments:** Self-contained JSON archives and standard-library table printer.

### Changed / Removed
- **Superseded `v0.3.1–v0.3.19` own-area grid claims:** Earlier docs reported `67.33%` grid distortion reduction and `4/4` `flatboi` wins on own-area metrics that did not hold on shared papyrus in `v0.3.19`. `v0.3.20` fixes those rasterizer bugs and reports strict shared-papyrus measurements throughout (the archived `benchmarks/results/heldout_flatxyz_v3_1_results.json` file is retained only for historical `v0.3.1` core UV solver baselines).
- Removed the legacy `flatxyz_py/verdict.py` replay gate and `benchmarks/run_heldout_v3_13.py` (still preserved in commit `32f500e`); kept the experimental `flatxyz-vc3d` wrapper out of `v0.3.20` because `VC3D`'s `meshGrid` exporter skips non-full-quad boundary points.

## v0.3.18 – v0.3.19 (2026-12-28)
- Added initial `flatboi` comparison figures and documentation updates on top of the `v0.3.13` solver core.

## v0.3.1 – v0.3.13 (2026-12)
- Initial pure-Rust Hierarchical SLIM + Galerkin geometric multigrid (`MG-PCG`) flattener, `vc_reader` conformance checks, and `#2279` `meta.json["isometry"]` support.
