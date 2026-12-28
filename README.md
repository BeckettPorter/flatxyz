# `flatxyz` — Pure-Rust `tifxyz` Flattener for the Vesuvius Challenge

`flatxyz` flattens Vesuvius Challenge `tifxyz` papyrus surfaces (`x.tif`, `y.tif`, `z.tif`, optional `mask.tif`, `meta.json`) on CPU in pure standard-library Rust with zero external Cargo crates and no C++, PaStiX, Qt, OpenCV, Docker, WSL, or GPU stack. Tested on Windows (`4.67 s` release build with 4 jobs; standard-library source also targets Linux and macOS), it optimizes Symmetric Dirichlet distortion with Hierarchical SLIM + Galerkin Geometric Multigrid (`MG-PCG`), rotates each component's area-weighted `+Z` gradient toward image rows, and writes `vc_reader`-compatible grids with [ScrollPrize/villa#2279](https://github.com/ScrollPrize/villa/issues/2279) `meta.json["isometry"]` v1 metrics.

*Release note: the code, tests, and frozen `v0.3.1` blind data are byte-identical to `v0.3.13`; only this `README.md`, [`docs/VERIFICATION.md`](docs/VERIFICATION.md), and `docs/figures/fig4_flatboi_vs_flatxyz_v3_18.png` were updated to add the direct comparison against upstream `flatboi`.*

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

![Side-by-Side Comparison: Input, flatboi, and flatxyz on Real Micro-CT](docs/figures/fig4_flatboi_vs_flatxyz_v3_18.png)
*Compare input (left), upstream `flatboi` in WSL2 Linux (center, 50-iter default, 4 cores), and native Windows `flatxyz` (right, default 20-fine-iteration cap, 4 cores) on the same three blind CT volumes (`1 mm` yellow bars at nominal scale): `flatxyz` reaches lower area-weighted grid `E_SD` (`2.0218–2.0388` vs `2.0523–2.1388`, outward bounds) in `0.52–0.66 s` vs `6.73–8.27 s`, while `flatboi` retains ~1.1%–2.6% more valid grid sites.*

![Blind Benchmark Distortion Reduction and Matched-Energy Speedup](docs/figures/fig1_blind_benchmark_v3_1.png)
*Left: every green output bar drops below its orange input bar (`12/12` blind segments cut grid excess `E_SD - 2`, median `67.33%`). Right: all `10/10` blue multi-level bars exceed `1.0x` (`1.63x–6.74x` matched-energy solve speedup over single-scale SLIM, median `2.32x`).*

## Blind Benchmark Summary

Evaluated once in frozen `v0.3.1` on **12 segments across 8 `Qualzz20/ATLAS-15k` scrolls previously unscored by `flatxyz`** plus published million-quad `PHerc1667 w036` (solver and rasterizer cores are byte-identical here; ranges rounded strictly outward), plus a pre-registered 4-core comparison against upstream `flatboi` on the 3 CT blind segments and `PHerc1667 w036`:

| Metric | Outcome | Median & Range |
|---|---|---|
| UV mean excess `(E_SD - 2)` reduction | **12 of 12** improved (8 scrolls) | Median **79.10%**, range `70.17%–96.46%` (worst `PHerc0846B-x01495` at `70.18%`) |
| Serialized grid excess `(E_SD - 2)` reduction | **12 of 12** improved (8 scrolls) | Median **67.33%**, range `35.78%–96.96%` (worst `PHerc0483A-x01418` at `35.78%`) |
| Multi-level matched-energy solve speedup vs single-scale SLIM | **10 of 10** multi-level wins | Median **2.32x**, range `1.63x–6.74x` (wall median `1.52x`, `1.26x–3.60x`) |
| vs fair ARAP (same fine-level limits, true ARAP energy) | **12 of 12** UV mean; **11 of 12** UV P99 | Sole P99 loss `0.000595` on `PHerc1451` |
| Direct vs upstream `flatboi` (4 cores: `flatboi` 50-iter WSL2 vs `flatxyz` default 20-fine-cap Windows; 3 CT blind + `PHerc1667`) | **4 of 4** lower mean grid `E_SD`, faster wall, lower RSS; both **0** grid flips | Blind: `0.52–0.66 s` vs `6.73–8.27 s` (`11.0x–15.6x`), `51–60` vs `217–252 MiB`; `PHerc1667`: `10.71 s` vs `278.39 s` (`26.0x`), `1,310.3` vs `5,484.6 MiB` (whole-grid triangle medians close; `flatboi` also writes 4 heatmap PNGs) |
| Published `PHerc1667 w036` (`1,159,754` quads / `2,320,250` tris) | **11.69 s** median wall (incl. TIFF write; `10.71 s` on uncompressed `tifxyz`) | `74.34%` UV / `72.68%` grid excess reduction (`72.86%` on uncompressed `tifxyz`), `5.07x` matched-energy solve speedup, `99.65%` coverage, `1,310.35 MiB` peak RSS (`25,000`-vertex archived fidelity sample) |
| Solver UV flips & source-chart output reversals | **0** flips / **0** reversals | All `1,063,592` blind UV triangles, `1,032,034` blind retained output faces, 3 warps, and `PHerc1667` |

**Print archived results** offline (requires Python 3.11+ with `python -m pip install -e ".[dev]"` installed in advance):

```bash
python benchmarks/run_heldout_v3_13.py --print-table benchmarks/results/heldout_flatxyz_v3_1_results.json
```

## What `flatxyz` Does NOT Do & What Is Unproven

- **Internal gate verdict is `INCONCLUSIVE (NOT YET)`** (`15/17` under `v0.3.1`, `12/17` under `v0.3.13`, `0` hard failures): `PHerc0268-x06062` retained `93.51%` coverage (below `95%`, after masking `1,162` sites mostly along a distorted margin), and 6 of 12 segment records reached `5–6` sampled nonzero-CPU thread IDs despite 4-core OS affinity and `peak_compute_workers == 4`.
- **Not opened in the `VC3D` GUI:** `12/12` segments passed independent Python checks against saved `vc_reader` format/scale rules (`<= 0.84%`, project cutoff `< 2%`) plus separate `#2279` proposal parity, not live GUI inspection.
- **Direct `flatboi` comparison caveats:** `flatboi` ran inside WSL2 Linux (local `/tmp`) because upstream disables `VC_BUILD_FLATBOI` by default on Windows, writes 4 diagnostic heatmap PNGs alongside `tifxyz`, matches `flatxyz`'s whole-grid triangle median `E_SD` (`2.0010–2.0038` vs `2.0007–2.0033`), and retains ~1.1%–2.6% more valid grid sites on the 3 blind segments (full 50-iter and 20-iter tables in [`docs/VERIFICATION.md`](docs/VERIFICATION.md)).
- **Built with AI assistance:** the Rust solver/rasterizer, Python harness, and docs were built with AI assistance and checked across independent cross-model audits.
- **Codex `v0.3.13` audit remains open (`NOT CLEAR`) on the replay harness:** all packaged tests passed (`8/8` Rust, `9/9` Python, 0 privacy hits) with no erroneous `PASS / SUBMIT` across 6,372 modified-report trials, while three `verdict.py` / runner fault-reporting edge cases remain open.

## Full Verification & License

See [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for the full 12-segment blind table, full `flatboi` vs `flatxyz` comparison (50-iter and 20-iter `flatboi`, fidelity, `checkScale`, and load notes), before/after micro-CT and distortion heatmap figures, SciPy parity, fixed-vertex warps, `PHerc1667` details, CLI flags, and patch lineage.

MIT License — see [LICENSE](LICENSE).
