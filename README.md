# `flatxyz` — Pure-Rust `tifxyz` Flattener for the Vesuvius Challenge

`flatxyz` flattens Vesuvius Challenge `tifxyz` papyrus surfaces (`x.tif`, `y.tif`, `z.tif`, optional `mask.tif`, `meta.json`) on CPU in pure standard-library Rust with zero external Cargo crates and no C++, PaStiX, Qt, OpenCV, Docker, WSL, or GPU stack. Tested on Windows (`4.67 s` release build with 4 jobs; standard-library source also targets Linux and macOS), it optimizes Symmetric Dirichlet distortion with Hierarchical SLIM + Galerkin Geometric Multigrid (`MG-PCG`), rotates each component's area-weighted `+Z` gradient toward image rows, and writes `vc_reader`-compatible grids with [ScrollPrize/villa#2279](https://github.com/ScrollPrize/villa/issues/2279) `meta.json["isometry"]` v1 metrics.

*Release note: the code, tests, and frozen blind data are byte-identical to `v0.3.13`; only this `README.md` was rewritten and [`docs/VERIFICATION.md`](docs/VERIFICATION.md) is new (with detailed material moved from `README.md`).*

## Install & Run

Requires a Rust toolchain and platform linker:

```bash
cargo build --release
```

Flatten a `tifxyz` folder with uncompressed, stripped classic float32 TIFFs (or `.fxyz`; tiled TIFF and BigTIFF are rejected by the native reader):

```powershell
# Windows (PowerShell)
.\target\release\flatxyz.exe path\to\input_tifxyz path\to\output_tifxyz --mode hslim --threads 4
```

```bash
# Linux / macOS example (untested on Linux/macOS)
./target/release/flatxyz path/to/input_tifxyz path/to/output_tifxyz --mode hslim --threads 4
```

For compressed `tifxyz` inputs supported by Pillow, install the Python wrapper (Python 3.11+):

```bash
python -m pip install -e .
python -m flatxyz_py.cli path/to/input_tifxyz path/to/output_tifxyz --mode hslim --threads 4
```

## Side-by-Side Results on Real Scroll Data

![Matched-Volume Real Micro-CT Before vs After](docs/figures/fig3_real_ct_before_after_v3_1.png)
*Compare the same CT volume before and after remapping across three blind scrolls (`PHerc0268`, `PHerc0483B`, `PHerc0175B`): whole-segment grid distortion fell in all three (`2.1647 -> 2.0387`, `2.1133 -> 2.0346`, `2.0797 -> 2.0218`); yellow bars mark `1 mm` at nominal grid scale.*

![Blind Benchmark Distortion Reduction and Matched-Energy Speedup](docs/figures/fig1_blind_benchmark_v3_1.png)
*Left: every green output bar drops below its orange input bar (`12/12` blind segments cut grid excess `E_SD - 2`, median `67.33%`). Right: all `10/10` blue multi-level bars exceed `1.0x` (`1.63x–6.74x` matched-energy solve speedup over single-scale SLIM, median `2.32x`).*

## Blind Benchmark Summary

Evaluated once in frozen `v0.3.1` on **12 segments across 8 `Qualzz20/ATLAS-15k` scrolls previously unscored by `flatxyz`** plus published million-quad `PHerc1667 w036` (solver and rasterizer cores are byte-identical here; ranges rounded strictly outward):

| Metric | Outcome | Median & Range |
|---|---|---|
| UV mean excess `(E_SD - 2)` reduction | **12 of 12** improved (8 scrolls) | Median **79.10%**, range `70.17%–96.46%` (worst `PHerc0846B-x01495` at `70.18%`) |
| Serialized grid excess `(E_SD - 2)` reduction | **12 of 12** improved (8 scrolls) | Median **67.33%**, range `35.78%–96.96%` (worst `PHerc0483A-x01418` at `35.78%`) |
| Multi-level matched-energy solve speedup vs single-scale SLIM | **10 of 10** multi-level wins | Median **2.32x**, range `1.63x–6.74x` (wall median `1.52x`, `1.26x–3.60x`) |
| vs fair ARAP (same fine-level limits, true ARAP energy) | **12 of 12** UV mean; **11 of 12** UV P99 | Sole P99 loss `0.000595` on `PHerc1451` |
| Published `PHerc1667 w036` (`1,159,754` quads / `2,320,250` tris) | **11.69 s** median wall (incl. TIFF write) | `74.34%` UV / `72.68%` grid excess reduction, `5.07x` matched-energy solve speedup, `99.65%` coverage, `1,310.35 MiB` peak RSS (`25,000`-vertex archived fidelity sample) |
| Solver UV flips & source-chart output reversals | **0** flips / **0** reversals | All `1,063,592` blind UV triangles, `1,032,034` blind retained output faces, 3 warps, and `PHerc1667` |

**Print archived results** offline (requires Python 3.11+ with `python -m pip install -e ".[dev]"` installed in advance):

```bash
python benchmarks/run_heldout_v3_13.py --print-table benchmarks/results/heldout_flatxyz_v3_1_results.json
```

## What `flatxyz` Does NOT Do & What Is Unproven

- **Internal gate verdict is `INCONCLUSIVE (NOT YET)`** (`15/17` under `v0.3.1`, `12/17` under `v0.3.13`, `0` hard failures): `PHerc0268-x06062` retained `93.51%` coverage (below `95%`, after masking `1,162` sites mostly along a distorted margin), and 6 of 12 segment records reached `5–6` sampled nonzero-CPU thread IDs despite 4-core OS affinity and `peak_compute_workers == 4`.
- **Not opened in the `VC3D` GUI:** `12/12` segments passed independent Python checks against saved `vc_reader` format/scale rules (`<= 0.84%`, project cutoff `< 2%`) plus separate `#2279` proposal parity, not live GUI inspection.
- **No direct benchmark against `flatboi` on the same segment:** upstream disables `VC_BUILD_FLATBOI` by default on Windows; comparisons are against fair ARAP, single-scale SLIM, and SciPy sparse-direct SLIM.
- **Built with AI assistance:** the Rust solver/rasterizer, Python harness, and docs were built with AI assistance and checked across independent cross-model audits.
- **Codex `v0.3.13` audit remains open (`NOT CLEAR`) on the replay harness:** all packaged tests passed (`8/8` Rust, `9/9` Python, 0 privacy hits) with no erroneous `PASS / SUBMIT` across 6,372 modified-report trials, while three `verdict.py` / runner fault-reporting edge cases remain open.

## Full Verification & License

See [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for the full 12-segment blind table, distortion heatmaps, SciPy parity, fixed-vertex warps, `PHerc1667` details, CLI flags, and patch lineage.

MIT License — see [LICENSE](LICENSE).
