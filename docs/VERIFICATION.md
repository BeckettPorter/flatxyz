# Verification & Benchmarks (`flatxyz v0.3.20`)

This page documents all archived benchmark tables stored in `benchmarks/results/`. You can reprint the main stored tables offline using Python 3.11+ standard library only (the standalone exact polygon-clipping evaluator used to produce the JSON archives is not bundled in this package):

```bash
python benchmarks/print_results.py
```

What lives in `benchmarks/`:
- `benchmarks/results/`: Archived JSON metrics for all `v0.3.20` evaluations (plus the archived `v0.3.1` core UV solver baseline).
- `benchmarks/print_results.py`: Standard-library table printer for the archived `v0.3.20` JSONs.
- `benchmarks/same_papyrus.py`: Bundled nearest-point `4×4` lattice shared-papyrus distortion evaluator used as the sensitivity check alongside exact continuous polygon clipping.
- `benchmarks/manifests/`: Pinned dataset source snapshots (`v030_blind_sources_snapshot_v2.json` and `atlas15k_v031_untouched_shard_map.json`) referenced by SHA-256 in the archived `v0.3.1` JSON.

- **Evaluation scope (zero geometry errors):** All **59 distinct geometry input meshes** (`58` surfaces, since `PHerc1667 w036` appears in two published meshes; `63` total evaluations including the 4 repeated `flatboi` runs) have `0` flipped triangles, `0` source-chart reversals, `0` overlaps, `0` crossings, `0` bridged holes, `0` checked float32 surface-drift violations (`25,000`-node samples on `w036` and large stretched meshes), `vc_reader` `checkScale < 2.0%` (max `1.86%`), and `#2279` metadata parity `< 5.0e-7`. The `PHerc0846B` letters test (3 synthetically distorted grids) and 3 real S3 micro-CT volumes (`8.64 um/vx`) are reported separately.
- **Local audited `v0.3.20` builds** *(GitHub Releases compiles separate CI binaries; check `SHA256SUMS.txt` for all 6 release assets or `SHA256SUMS` for the 4 CI archives)*:
  - Windows x64 MSVC: `sha256 991262828cd554e522255ce382d33a72f421249b1c6004180620b4d5fae29170`
  - Linux x64 musl: `sha256 4ed0690b86e833dc5fc613765a26292d8bb43fda1016b4c704029623089d5820`
- **Uniform defaults (used across every benchmark with no per-segment tuning):** `--mode hslim --iters 20 --pcg-iters 80 --pcg-tol 5e-2 --rel-tol 1e-3 --threads 4 --levels 4`
- **How distortion is measured:** Area-weighted Symmetric Dirichlet energy `E_SD` (`2.0` = isometric; excess = `E_SD - 2`), measured over the **exact same 3D input papyrus area** using two independent estimators: **exact continuous polygon clipping** (primary) and **nearest-point 4×4 lattice sampling** (sensitivity check). Throughout this document, **percentage points (`pp`)** express changes in a percentage: for coverage and area loss the denominator is total 3D input surface area, and for step uniformity they express changes in the share of grid steps within tolerance. **Charged-drop scores** evaluate `v0.3.20` over `v0.3.19`'s full retained support by filling any papyrus `v0.3.20` leaves out with `v0.3.19`'s own distortion there.
- **Wall-time scope:** Sections 1–3 report 3-run median end-to-end process wall times (including TIFF read/write). Section 5 (34 stretched segments, with debug exports enabled; `PHerc0500P2_00225` timed on Windows and the other 33 on Linux) and Section 6 (`vc_tifxyz2obj.exe`) report single-run wall times. Sections 2, 3, and 33/34 of Section 5 reuse timings from the pre-retry build whose `x/y/z/mask/FCR1` outputs match the final frozen Linux binary (`scale_retry_used = false` on all of them; on Sections 1–3 and 32/34 of Section 5, Windows and Linux also match bit-for-bit).
- **Export file semantics:** `--export-corresp` (`FCR1`) records the final barycentric coordinates on the source mesh after on-surface crease refinement (`0` float32 replay mismatches across all checked nodes). `--export-uv` (`FUV1`) records the snapped SLIM UV coordinates before rasterization.

---

## 1. 12 Held-Out `ATLAS-15k` Segments (Blind Evaluation)

Twelve fresh segments across 8 scrolls of `Qualzz20/ATLAS-15k` (revision `fabd0c5496d5584a5f4c5783ee60d471198e182f`), excluding all 12 segments from `v0.3.1`. Eligible rows in row-group 0 of each scroll's first shard were ranked by `sha256("flatxyz_v0320_blind|" + scroll + "|" + seg_id)` and picked round-robin across all 8 scrolls (`0` exhausted scrolls). This set was downloaded and run **once** on the frozen `v0.3.20` binaries; no solver or rasterizer code changed afterward.

| Segment | Input E_SD (v0.3.20 area) | v0.3.20 E_SD | v0.3.19 red. | No-guard red. | v0.3.20 red. (clip) | v0.3.20 red. (nearest) | Shared excess ratio vs v0.3.19 / noalign (no guard) | Same-mask 1% trim vs v0.3.19 | Kept area (lost vs v0.3.19 / noalign; guard) | Charged-drop score vs v0.3.19 | Step share within 10% | Max E | Win / Linux wall (3-run med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `PHerc0175B-x06437-y02331-z05957` | 2.0335 | 2.0169 | -772.5% | -36.6% | +49.37% | +47.34% | 0.074 / 0.216 (`0.106`) | 1.096x | 96.92% (0.76 / 0.53 pp; guard 0.43 pp) | -345.4% | 97.85% -> 97.06% (shared -0.28 pp, new 39.2%) | 5.32 | 0.38 s / 0.41 s |
| `PHerc0268-x06467-y09385-z10024` | 2.0457 | 2.0172 | -1077.1% | -14.2% | +62.34% | +61.67% | 0.027 / 0.154 (`0.045`) | 1.312x | 96.78% (0.86 / 0.54 pp; guard 0.44 pp) | -208.6% | 98.10% -> 97.17% (shared -0.39 pp, new 38.3%) | 5.67 | 0.53 s / 0.54 s |
| `PHerc0483A-x02098-y05102-z12818` | 2.0169 | 2.0086 | -1533.6% | -36.3% | +49.11% | +48.82% | 0.193 / 0.167 (`0.228`) | 1.039x | 97.33% (0.70 / 0.42 pp; guard 0.35 pp) | -1402.3% | 99.05% -> 98.63% (shared -0.20 pp, new 48.1%) | 5.10 | 0.39 s / 0.40 s |
| `PHerc0483B-x03864-y05997-z04366` | 2.0339 | 2.0194 | -1053.2% | -28.0% | +42.84% | +41.00% | 0.070 / 0.087 (`0.094`) | 1.243x | 96.22% (0.97 / 0.75 pp; guard 0.63 pp) | -597.6% | 97.77% -> 96.64% (shared -0.45 pp, new 39.9%) | 5.23 | 0.43 s / 0.50 s |
| `PHerc0490A-x04718-y02094-z03161` | 2.0542 | 2.0229 | -517.4% | +24.0% | +57.73% | +57.06% | 0.072 / 0.102 (`0.113`) | 1.401x | 96.92% (0.96 / 0.66 pp; guard 0.69 pp) | -163.7% | 97.75% -> 96.74% (shared -0.67 pp, new 38.3%) | 5.64 | 0.42 s / 0.52 s |
| `PHerc0490B-x03489-y05061-z02637` | 2.0194 | 2.0024 | +83.2% | +87.3% | +87.66% | +87.63% | 0.732 / 0.813 (`0.742`) | 0.994x | 99.00% (0.28 / 0.01 pp; guard 0.00 pp) | +87.6% | 99.53% -> 99.52% (shared +0.01 pp, new 96.7%) | 4.81 | 0.36 s / 0.35 s |
| `PHerc0846B-x02463-y04738-z06820` | 2.0290 | 2.0117 | -536.0% | -99.4% | +59.59% | +58.80% | 0.183 / 0.253 (`0.477`) | 1.040x | 97.81% (0.56 / 0.28 pp; guard 0.27 pp) | -398.7% | 98.01% -> 97.63% (shared -0.16 pp, new 48.3%) | 5.10 | 0.63 s / 0.63 s |
| `PHerc1451-x03298-y02025-z07401` | 2.0533 | 2.0011 | +97.9% | +97.9% | +97.90% | +97.89% | 1.000 / 1.000 (`1.000`) | 1.001x | 99.19% (0.09 / 0.00 pp; guard 0.00 pp) | +97.9% | 99.83% -> 99.83% (shared -0.00 pp, new 100.0%) | 2.44 | 0.39 s / 0.46 s |
| `PHerc0175B-x02698-y02871-z13051` | 2.0354 | 2.0088 | -134.9% | +30.0% | +75.04% | +74.54% | 0.283 / 0.089 (`0.343`) | 1.020x | 98.57% (0.43 / 0.17 pp; guard 0.14 pp) | -88.7% | 98.74% -> 98.50% (shared -0.12 pp, new 54.4%) | 5.07 | 0.28 s / 0.35 s |
| `PHerc0268-x06424-y09309-z10071` | 2.0247 | 2.0107 | -1039.5% | -14.1% | +56.84% | +54.99% | 0.024 / 0.110 (`0.062`) | 1.049x | 97.29% (0.58 / 0.35 pp; guard 0.35 pp) | -140.3% | 98.98% -> 98.25% (shared -0.20 pp, new 43.3%) | 5.36 | 0.51 s / 0.61 s |
| `PHerc0483A-x03727-y05580-z05682` | 2.3021 | 2.0117 | +82.9% | +92.3% | +96.12% | +96.08% | 0.222 / 0.117 (`0.255`) | 1.013x | 98.28% (0.49 / 0.17 pp; guard 0.20 pp) | +92.0% | 98.25% -> 97.86% (shared -0.15 pp, new 46.4%) | 5.20 | 0.49 s / 0.60 s |
| `PHerc0483B-x02788-y04129-z02902` | 2.0326 | 2.0093 | -98.3% | +44.5% | +71.46% | +70.30% | 0.246 / 0.172 (`0.322`) | 1.028x | 97.89% (0.57 / 0.29 pp; guard 0.21 pp) | -32.0% | 98.66% -> 98.34% (shared -0.17 pp, new 55.0%) | 5.22 | 0.33 s / 0.40 s |

**Summary & component breakdown across the 12 held-out blind segments:**
- **`v0.3.20` default (on-surface crease refinement + `E ≈ 5` `s2_3d < 1/2.8` collapsed-chord guard):** **12/12 improved** (`>= +5%` under both estimators), continuous median **`+60.96%`** (`+42.84%` to `+97.90%`), nearest-point median **`+60.23%`** (`+41.00%` to `+97.89%`), shared-area excess ratio vs `v0.3.19` median **`0.1882`** (`11/12` creased segments `< 0.733`, cutting excess `26.77%–97.59%`; flat `PHerc1451-x03298` unchanged at `1.000`), lost area `0.09–0.97 pp` vs `v0.3.19` (`< 0.001–0.75 pp` vs `--no-align-z`; chord guard dropped `0.00–0.69 pp`), all-12 charged-drop median `-152.01%` (`3/12 >= +5%`), `max E < 5.68` (`2.44–5.6736`), `0` geometry or integrity violations across all `565,110` valid nodes, `0/12` Windows/Linux/`1/2/4`-thread diffs, recorded Linux ext4 max median wall **`0.6285 s`**; **without the chord guard (`--no-chord-guard`):** **6/12** improved, continuous median `+4.99%` (`-99.40%` to `+97.90%`), shared-area excess ratio median **`0.2415`** (`25.80%–95.47%` drop across the 11 creased segments). **Same-mask 1% trim vs `v0.3.19`:** outside the worst 1% of shared area, `v0.3.20` leaves slightly more distortion on `11/12` segments (ratio `0.994x` / **`1.040x`** / `1.401x`, `> 1.05x` on `4/12`).
- **Baselines (`v0.3.19` & orientation-only):** `v0.3.19` default (`--align-z`) improved **3/12** (median `-526.69%`, `-1533.60%` to `+97.90%`); `v0.3.19 --no-align-z` improved **3/12** (median `-305.24%`); `v0.3.20` orientation & packing only (`--no-crease-opt --no-chord-guard`) improved **3/12** (median `-305.37%`).
- **Net-coverage exception (separate from 0 geometry errors):** Net coverage beats `v0.3.19` on `11/12` held-out segments and drops by **`-0.024 pp`** (`-0.02371 pp`, `99.19%` vs `99.21%`) on nearly-flat `PHerc1451-x03298` due to boundary lattice phase from disabling default `+Z` rotation (`0.00002 pp` lost vs `--no-align-z`).
- **Step uniformity & normal diagnostics:** Whole-grid `within_10pct` shifts by `-1.13` to `0.00 pp` vs `v0.3.19`, coming from both shared-area changes (`-0.67` to `+0.01 pp`) and step uniformity on newly recovered papyrus (`38.3%–100.0%`, median `47.3%`). Independent normal checks: faces with non-positive dot against the area-integrated source normal = `473` (vs `399` in `v0.3.19`); unguarded opposite-diagonal (`10-01`) normal sums = `2,092` (vs `1,189` in `v0.3.19`; `10-01` source-chart orientation is guarded with `0` reversals).

---

## 2. 12 Original `ATLAS-15k` Benchmark Segments & `PHerc1667 w036`

These 12 segments were originally blind in `v0.3.1` and were inspected while diagnosing crease spikes for `v0.3.20`. They are therefore reported separately from the 12 held-out blind segments above.

| Segment | Input E_SD (v0.3.20 area) | v0.3.20 E_SD | v0.3.19 red. | No-guard red. | v0.3.20 red. (clip) | v0.3.20 red. (nearest) | Shared excess ratio vs v0.3.19 / noalign (no guard) | Same-mask 1% trim vs v0.3.19 | Kept area (lost vs v0.3.19 / noalign; guard) | Charged-drop score vs v0.3.19 | Step share within 10% | Max E | Win / Linux wall (3-run med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `PHerc0175B-x02454-y06850-z11342` | 2.0374 | 2.0136 | -514.9% | +28.5% | +63.71% | +63.10% | 0.085 / 0.184 (`0.116`) | 1.098x | 97.67% (0.72 / 0.39 pp; guard 0.35 pp) | -224.2% | 97.91% -> 97.27% (shared -0.34 pp, new 49.1%) | 5.36 | 0.32 s / 0.36 s |
| `PHerc0175B-x02482-y06860-z11306` | 2.0561 | 2.0166 | -260.4% | -71.5% | +70.34% | +70.17% | 0.103 / 0.017 (`0.751`) | 1.349x | 97.14% (0.89 / 0.61 pp; guard 0.56 pp) | -97.5% | 98.28% -> 97.25% (shared -0.33 pp, new 45.1%) | 5.56 | 0.41 s / 0.50 s |
| `PHerc0268-x06062-y09397-z10116` | 2.1256 | 2.0376 | -154.9% | +14.5% | +70.07% | +69.63% | 0.127 / 0.106 (`0.182`) | 1.148x | 94.65% (1.24 / 0.99 pp; guard 1.00 pp) | -26.5% | 92.83% -> 91.83% (shared -0.27 pp, new 33.7%) | 5.93 | 0.48 s / 0.58 s |
| `PHerc0268-x06063-y09503-z10141` | 2.1280 | 2.0327 | -346.5% | -15.8% | +74.49% | +74.42% | 0.101 / 0.193 (`0.194`) | 1.107x | 96.12% (1.18 / 0.83 pp; guard 0.74 pp) | -181.6% | 91.97% -> 91.00% (shared -0.34 pp, new 37.7%) | 5.39 | 0.41 s / 0.49 s |
| `PHerc0483A-x01375-y03774-z04064` | 2.0280 | 2.0156 | -1433.4% | -836.3% | +44.15% | +42.24% | 0.034 / 0.099 (`0.284`) | 1.153x | 96.56% (0.84 / 0.56 pp; guard 0.44 pp) | -455.2% | 98.26% -> 97.32% (shared -0.32 pp, new 41.6%) | 5.33 | 0.34 s / 0.40 s |
| `PHerc0483A-x01418-y03849-z04269` | 2.0224 | 2.0146 | -2148.4% | -131.1% | +34.91% | +33.36% | 0.036 / 0.075 (`0.057`) | 1.170x | 96.31% (0.98 / 0.66 pp; guard 0.53 pp) | -1085.6% | 98.44% -> 97.53% (shared -0.36 pp, new 41.9%) | 5.22 | 0.70 s / 0.75 s |
| `PHerc0483B-x01653-y04456-z05747` | 2.0173 | 2.0132 | -1898.1% | -8.2% | +23.69% | +22.30% | 0.044 / 0.047 (`0.053`) | 1.126x | 96.43% (0.93 / 0.61 pp; guard 0.36 pp) | -983.0% | 98.86% -> 97.98% (shared -0.27 pp, new 43.2%) | 5.14 | 0.44 s / 0.47 s |
| `PHerc0483B-x02680-y03984-z03042` | 2.0862 | 2.0273 | -541.8% | -23.8% | +68.37% | +66.59% | 0.070 / 0.038 (`0.231`) | 1.294x | 96.28% (1.04 / 0.75 pp; guard 0.65 pp) | -225.2% | 96.67% -> 95.50% (shared -0.70 pp, new 38.0%) | 5.87 | 0.37 s / 0.44 s |
| `PHerc0490A-x02770-y06220-z07874` | 2.0448 | 2.0082 | +9.3% | +73.5% | +81.66% | +81.38% | 0.252 / 0.099 (`0.246`) | 1.023x | 98.68% (0.36 / 0.10 pp; guard 0.07 pp) | +52.6% | 98.68% -> 98.45% (shared -0.14 pp, new 65.8%) | 5.33 | 0.30 s / 0.37 s |
| `PHerc0490B-x01619-y06033-z04630` | 2.0361 | 2.0156 | -1030.3% | -9.1% | +56.85% | +56.36% | 0.050 / 0.078 (`0.082`) | 1.074x | 96.49% (0.87 / 0.56 pp; guard 0.44 pp) | -543.5% | 97.94% -> 97.15% (shared -0.20 pp, new 42.5%) | 5.08 | 0.38 s / 0.46 s |
| `PHerc0846B-x01495-y04823-z06524` | 2.0277 | 2.0140 | -454.2% | +16.1% | +49.50% | +48.47% | 0.142 / 0.082 (`0.177`) | 1.049x | 97.12% (0.74 / 0.47 pp; guard 0.41 pp) | -247.5% | 98.27% -> 97.57% (shared -0.20 pp, new 42.3%) | 5.35 | 0.37 s / 0.45 s |
| `PHerc1451-x03250-y02008-z07280` | 2.0311 | 2.0010 | +96.9% | +96.9% | +96.89% | +96.89% | 0.992 / 1.000 (`0.992`) | 1.003x | 99.26% (0.23 / 0.00 pp; guard 0.00 pp) | +96.9% | 99.90% -> 99.89% (shared -0.01 pp, new 100.0%) | 2.34 | 0.35 s / 0.42 s |

**Summary & component breakdown across the 12 original benchmark segments:**
- **`v0.3.20` default (on-surface crease refinement + `E ≈ 5` `s2_3d < 1/2.8` collapsed-chord guard):** **12/12 improved**, continuous median **`+66.04%`** (`+23.69%` to `+96.89%`), nearest-point median **`+64.84%`** (`+22.30%` to `+96.89%`), shared-area excess ratio median **`0.0932`** (`11/12` creased segments `< 0.253`, cutting excess `74.79%–96.65%`; `1` unchanged `PHerc1451` at `0.992 / 1.000` with `0` `E > 5` faces), higher net coverage than `v0.3.19` on **12/12** (`94.65%–99.26%` vs `93.51%–99.25%`), lost `0.23–1.24 pp` vs `v0.3.19` (`0.00–0.99 pp` vs `--no-align-z`; chord guard dropped `0.00–1.00 pp`), all-12 charged-drop median `-224.70%` (`2/12 >= +5%`), `max E < 5.94` (`2.34–5.9349`), `0` integrity errors, `0` Windows/Linux/`1/2/4`-thread diffs, Linux ext4 max median wall **`0.7529 s`** (`< 0.76 s`); **without the chord guard (`--no-chord-guard`):** **4/12** improved, continuous median `-8.68%`, shared-area excess ratio median **`0.1877`** (`24.91%–94.72%` drop across the 11 creased segments). **Same-mask 1% trim vs `v0.3.19`:** outside the worst 1% of shared area, `v0.3.20` leaves slightly more distortion on `12/12` segments (ratio `1.003x` / **`1.116x`** / `1.349x`, `> 1.05x` on `9/12`).
- **Baselines (`v0.3.19` & orientation-only):** `v0.3.19` default improved **2/12** (median `-484.55%`, `-2148.38%` to `+96.89%`); `v0.3.19 --no-align-z` improved **1/12** (median `-516.62%`); `v0.3.20` orientation & packing only improved **1/12** (median `-517.56%`).
- **Step uniformity & normal diagnostics:** Whole-grid `within_10pct` shifts `-1.17` to `-0.01 pp`, combining shared-area changes (`-0.70` to `-0.01 pp`) with step uniformity on newly recovered papyrus (`33.7%–100.0%`, median `42.4%`). Area-integrated normal mismatches = `765` (vs `597` in `v0.3.19`); unguarded `10-01` normal sums = `3,891` (vs `1,814` in `v0.3.19`).

### Published Million-Quad Scalability (`PHerc1667 w036`, `1,159,754` quads / `2,320,250` tris)

| Segment | Input E_SD (v0.3.20 area) | v0.3.20 E_SD | v0.3.19 red. | No-guard red. | v0.3.20 red. (clip) | v0.3.20 red. (nearest) | Shared excess ratio vs v0.3.19 / noalign (no guard) | Same-mask 1% trim vs v0.3.19 | Kept area (lost vs v0.3.19 / noalign; guard) | Charged-drop score vs v0.3.19 | Step share within 10% | Max E | Win / Linux wall (3-run med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `20260119120000` | 2.0344 | 2.0103 | +60.0% | +69.6% | +70.16% | +69.58% | 0.781 / 0.682 (`0.780`) | 1.001x | 99.69% (0.10 / 0.02 pp; guard 0.01 pp) | +68.3% | 96.08% -> 96.00% (shared -0.05 pp, new 66.2%) | 5.80 | 10.39 s / 11.94 s |

On `PHerc1667 w036`, `v0.3.20` cuts saved-grid excess by **`+70.16%`** clipped (`+69.58%` nearest, `+69.63%` without chord guard, **`+68.32%`** charged-drop, shared-area ratio `0.781` full / `0.780` guard-off, same-mask 1% trim `1.001x` vs `v0.3.19`; chord guard dropped just `0.01 pp`), raises coverage from `99.66%` (`v0.3.19`) to **`99.69%`**, applies `0` island packing shifts, runs in `10.39 s` (standalone benchmark run) / `11.12 s` (comparison run) on Windows and `11.94 s` on Linux ext4 (`1,310 / 1,304 MiB` RSS), passes a deterministic `25,000`-vertex float32 half-ULP surface fidelity check (`0` exceedances), `vc_check_scale = 0.16%`, `#2279` parity `4.79e-7`, and `0` integrity errors.

**Combined creased-segment summary (`ATLAS-15k` + `PHerc1667 w036`):** Across the 22 creased `ATLAS-15k` segments where `v0.3.19` had a face with `E > 5`, distortion excess on the shared intersection drops **`26.8%–97.6%`** with the collapsed-chord guard (`24.9%–95.5%` without it; full-set medians `81.2%` held-out / `90.7%` original with guard, `75.8%` / `81.2%` without; `PHerc1667 w036` drops `21.9%`), and newly recovered crease edges score `33.7%–96.7%` within 10% step uniformity (or `~34%–66%` across the 21 segments where `v0.3.19` exceeded `E > 100`). Outside the worst 1% of shared area (same-mask 1% trim vs `v0.3.19`), `v0.3.20` leaves slightly more distortion on `24/25` surfaces (medians `1.040x` held-out, `1.116x` original, `1.001x` on `w036`), confirming that the untrimmed gains come from resolving crease folds.

![12 held-out ATLAS-15k segments and 12 original benchmark segments plus PHerc1667 w036](figures/fig1_blind_and_dev_v0320.png)

![Before vs v0.3.19 vs v0.3.20 per-quad distortion heatmaps](figures/fig2_distortion_maps_v0320.png)

### Archived `v0.3.1` Core UV Solver Baselines (`benchmarks/results/heldout_flatxyz_v3_1_results.json`)

The Hierarchical SLIM + Galerkin MG-PCG UV solver (`src/slim.rs`) is mathematically unchanged since `v0.3.1` (only deterministic 4-chunk reduction order was added for cross-thread bit identity). Its archived `v0.3.1` whole-mesh UV baselines on the 12 original segments stand *(note: the legacy `67.33%` own-area grid reduction and `INCONCLUSIVE` replay gate inside that archived JSON are superseded by `v0.3.20`)*:
- **UV excess `(E_SD - 2)` reduction (all `1,063,592` input triangles):** `12/12` improved, median `79.10%` (`70.18%–96.46%`), `0` UV flips.
- **vs ARAP (same fine-level limits):** lower UV mean on `12/12`, lower UV P99 on `11/12` (sole P99 loss `0.000595` on `PHerc1451`).
- **vs single-scale SLIM:** `1.63x–6.74x` matched-energy solve speedup on `10/10` multi-level segments (median `2.32x`; `5.07x` on `PHerc1667 w036`).
- **vs independent SciPy sparse-direct SLIM (3 segments):** UV `E_SD` matches within `0.000116`, `11.36x–15.10x` faster solve.
- **Synthetic warps (`1.6x` stretch + `25°` shear, 3 segments):** `95.99%–97.67%` UV excess removed, `0` flips.

---

## 3. Head-to-Head Against Upstream `flatboi`

Upstream `flatboi` from `VC3D-bf9ae14-2026-12-28-linux-x86_64.AppImage` (`sha256 bc50a85b8196f94f4097999b82c190d12c08f4beafe501f5f661de01a328a6d5`) in WSL2 Ubuntu 24.04 (ext4 `/tmp`, `taskset -c 0-3`, 4 cores, 3 runs) vs `flatxyz v0.3.20` on **matched WSL2 Linux** (ext4 `/tmp`, 4 cores, 3 runs) and native Windows 11 (4 cores, 3 runs). The 3 micro-CT patches come from the original benchmark set. Exact continuous polygon clipping and nearest-point sampling agree `4/4` (`0` undecided, self-map `>= 99.92%`, mapped share `>= 99.23%`, `0` integrity errors). Because `flatboi` does not export barycentric correspondences (`FCR1`), continuous clipping uses `flatboi`'s reconstructed map and the table below shows like-for-like nearest-point coverage for both tools alongside `flatxyz`'s exact-clipped coverage. Neither tool flips a triangle; `flatboi` also writes 4 heatmap PNGs.

### 3a. Against `flatboi` Default (50 iterations)

| Segment | flatboi shared E_SD (clip / nearest) | flatxyz shared E_SD (clip / nearest) | Shared excess ratio | Same-mask 1% trim | Kept area nearest: flatboi / flatxyz | flatboi Linux wall [3-run range] | flatxyz Linux / Win wall [3-run range] | Peak RSS (Linux) |
|---|---|---|---|---|---|---|---|---|
| `PHerc0268-x06062-y09397-z10116` | 3.9875 (4.1703) | 2.0370 (2.0377) | 0.019x (`flatxyz lower`) | 0.789x (`flatxyz lower`) | 98.68% / 94.62% (clip 94.65%) | 9.37 s [8.63–10.96] | 0.58 s [0.57–0.58] (`16.3x`) / Win 0.55 s [0.54–0.55] (`17.2x`) | 226 vs 49 MiB (`4.7x`) |
| `PHerc0483B-x02680-y03984-z03042` | 3.9383 (3.7195) | 2.0267 (2.0282) | 0.014x (`flatxyz lower`) | 1.092x (`flatxyz higher`) | 98.72% / 96.30% (clip 96.28%) | 9.82 s [8.37–10.11] | 0.44 s [0.44–0.44] (`22.2x`) / Win 0.42 s [0.42–0.42] (`23.2x`) | 217 vs 47 MiB (`4.7x`) |
| `PHerc0175B-x02482-y06860-z11306` | 2.4848 (2.5075) | 2.0156 (2.0157) | 0.032x (`flatxyz lower`) | 0.954x (`level`) | 98.68% / 97.14% (clip 97.14%) | 11.24 s [10.46–11.39] | 0.50 s [0.48–0.50] (`22.7x`) / Win 0.46 s [0.46–0.46] (`24.3x`) | 252 vs 54 MiB (`4.7x`) |
| `PHerc1667 w036` | 2.0146 (2.0144) | 2.0102 (2.0102) | 0.699x (`flatxyz lower`) | 1.022x (`level`) | 99.68% / 99.69% (clip 99.69%) | 313.69 s [289.54–353.53] | 11.94 s [11.87–11.96] (`26.3x`) / Win 11.12 s [11.11–11.15] (`28.2x`) | 5,420 vs 1,304 MiB (`4.2x`) |

### 3b. Against `flatboi` Matched Cap (20 iterations)

| Segment | flatboi shared E_SD (clip / nearest) | flatxyz shared E_SD (clip / nearest) | Shared excess ratio | Same-mask 1% trim | Kept area nearest: flatboi / flatxyz | flatboi Linux wall [3-run range] | flatxyz Linux / Win wall [3-run range] | Peak RSS (Linux) |
|---|---|---|---|---|---|---|---|---|
| `PHerc0268-x06062-y09397-z10116` | 3.4871 (3.3313) | 2.0371 (2.0379) | 0.025x (`flatxyz lower`) | 0.823x (`flatxyz lower`) | 98.73% / 94.62% (clip 94.65%) | 4.19 s [4.02–4.57] | 0.58 s [0.57–0.58] (`7.3x`) / Win 0.55 s [0.54–0.55] (`7.7x`) | 231 vs 49 MiB (`4.8x`) |
| `PHerc0483B-x02680-y03984-z03042` | 3.7659 (3.8319) | 2.0264 (2.0279) | 0.015x (`flatxyz lower`) | 1.132x (`flatxyz higher`) | 98.63% / 96.30% (clip 96.28%) | 4.87 s [4.56–4.95] | 0.44 s [0.44–0.44] (`11.0x`) / Win 0.42 s [0.42–0.42] (`11.5x`) | 218 vs 47 MiB (`4.7x`) |
| `PHerc0175B-x02482-y06860-z11306` | 2.5378 (2.4745) | 2.0157 (2.0158) | 0.029x (`flatxyz lower`) | 0.975x (`level`) | 98.74% / 97.14% (clip 97.14%) | 5.07 s [4.98–5.27] | 0.50 s [0.48–0.50] (`10.2x`) / Win 0.46 s [0.46–0.46] (`10.9x`) | 252 vs 54 MiB (`4.7x`) |
| `PHerc1667 w036` | 2.0183 (2.0182) | 2.0102 (2.0102) | 0.557x (`flatxyz lower`) | 0.999x (`level`) | 99.69% / 99.69% (clip 99.69%) | 127.40 s [120.65–140.39] | 11.94 s [11.87–11.96] (`10.7x`) / Win 11.12 s [11.11–11.15] (`11.4x`) | 5,420 vs 1,304 MiB (`4.2x`) |

![Real micro-CT side-by-side: Input vs flatboi vs flatxyz v0.3.20](figures/fig3_flatboi_vs_flatxyz_v0320.png)

---

## 4. Orientation & `PHerc0846B` Letters Ink Test

Run on the published `PHerc0846B` letters surface (`brkzak/Pherc0846B_submission`, commit `daabe53b90654f9aa46e1512bf4bef251fd3975b`, three synthetically distorted grids, evaluated across 3 crops at rows/cols `4203/2633`, `2689/2691`, `832/2494` with `reader-v3` CPU 4-thread ink inference) using the frozen `v0.3.20` Linux binary (`4ed0690b...`). Pure 180° image rotation controls separate rotation from sampling phase and show that rotating 180° alone drops fine ink detail by `-0.0883` to `-0.1089`.

| Case | Full mean (3 windows) | Fine mean (3 windows) | Forced rotation | Measured row angle | Notes |
|---|---|---|---|---|---|
| Published reference | 0.9813 | 0.9526 | n/a | 0.00 deg | Reference (`>= 0.95` check) |
| Published reference rotated 180° | 0.9389 | 0.8437 | 180.00 deg | 180.00 deg | Pure rotation fine delta `-0.1089` |
| Grid 0: Uneven input | 0.9271 | 0.8127 | n/a | -0.00 deg | corr `+1.0000/+0.9999` |
| Grid 0: `flatboi` (50 iters) | 0.9663 | 0.9165 | n/a | +0.25 deg | corr `+0.9991/+0.9987` |
| Grid 0: `flatxyz v0.3.19` default | 0.9272 | 0.8254 | +180.90 deg | +179.92 deg | flipped 180°; corr `-0.9989/-0.9989` |
| Grid 0: `flatxyz v0.3.19 --no-align-z` | 0.9690 | 0.9202 | 0.00 deg | +0.80 deg | corr `+0.9992/+0.9984` |
| Grid 0: `v0.3.19 --no-align-z` rotated 180° | 0.9293 | 0.8319 | 180.00 deg | -179.20 deg | pure 180° fine delta `-0.0883` |
| Grid 0: `flatxyz v0.3.20` default | 0.9690 | 0.9202 | 0.00 deg | +0.80 deg | matches `--no-align-z`; corr `+0.9992/+0.9984` |
| Grid 1: Uneven input | 0.8568 | 0.7054 | n/a | -0.00 deg | corr `+0.9977/+0.9982` |
| Grid 1: `flatboi` (50 iters) | 0.9626 | 0.9057 | n/a | +0.23 deg | corr `+0.9991/+0.9987` |
| Grid 1: `flatxyz v0.3.19` default | 0.9324 | 0.8368 | +180.25 deg | +179.78 deg | flipped 180°; corr `-0.9990/-0.9989` |
| Grid 1: `flatxyz v0.3.19 --no-align-z` | 0.9684 | 0.9161 | 0.00 deg | +0.03 deg | corr `+0.9991/+0.9988` |
| Grid 1: `v0.3.19 --no-align-z` rotated 180° | 0.9274 | 0.8246 | 180.00 deg | -179.97 deg | pure 180° fine delta `-0.0915` |
| Grid 1: `flatxyz v0.3.20` default | 0.9684 | 0.9162 | 0.00 deg | +0.03 deg | matches `--no-align-z`; corr `+0.9991/+0.9988` |
| Grid 2: Uneven input | 0.8733 | 0.7367 | n/a | +0.44 deg | corr `+0.9982/+0.9981` |
| Grid 2: `flatboi` (50 iters) | 0.9698 | 0.9191 | n/a | +0.04 deg | corr `+0.9990/+0.9986` |
| Grid 2: `flatxyz v0.3.19` default | 0.9333 | 0.8373 | +180.88 deg | +179.66 deg | flipped 180°; corr `-0.9989/-0.9989` |
| Grid 2: `flatxyz v0.3.19 --no-align-z` | 0.9679 | 0.9137 | 0.00 deg | +0.52 deg | corr `+0.9991/+0.9984` |
| Grid 2: `v0.3.19 --no-align-z` rotated 180° | 0.9216 | 0.8155 | 180.00 deg | -179.48 deg | pure 180° fine delta `-0.0982` |
| Grid 2: `flatxyz v0.3.20` default | 0.9680 | 0.9138 | 0.00 deg | +0.51 deg | matches `--no-align-z`; corr `+0.9991/+0.9984` |

`v0.3.20` applies `0.00°` forced rotation (matching `--no-align-z` byte-for-byte; measured row angles `+0.80°`, `+0.03°`, `+0.51°`), recovers blurred strokes across all 3 grids (`+0.0419..+0.1116` full, `+0.1075..+0.2108` fine over uneven input), improves `+0.0765..+0.0948` fine detail over `v0.3.19` default, and scores **`level`** in aggregate with `flatboi` (`+0.0037`, `+0.0105`, `-0.0053` fine across Grids 0–2; differences are computed from the displayed four-decimal means, and Grid 1 slightly exceeds `+0.01`). Unevenness is synthetic on one public surface, and preserving input direction leaves upright grids upright without flipping already-inverted inputs.

![PHerc0846B letters ink prediction comparison](figures/fig4_letters_pherc0846b_v0320.png)

---

## 5. 34 Published Stretched Segments

All 34 published meshes (`>= 1 cm²`, `< 90%` steps within 10% of nominal scale, median step in `[0.8, 1.25]`, smallest mesh per segment) from `SharpMeow/vesuvius-segment-atlas`, measured on shared papyrus steps within 10% of true length (`abs(q - 1) <= 0.1`, where nearest-point and exact continuous agree 34/34; continuous `#2279` reciprocal `[1/1.1, 1.1]` bounds are shown alongside). Wall times are single runs with debug correspondence/UV exports enabled (`PHerc0500P2_00225` timed on Windows and verified byte-identical to Linux; the other 33 timed on Linux). In the table below, `w10` is the share of grid steps within 10% of nominal scale.

| Segment | cm² | Whole w10 | Same-area w10 (within 10%) | Outcome | Continuous #2279 w10 | Area kept | checkScale | #2279 diff | Wall (single run) |
|---|---|---|---|---|---|---|---|---|---|
| `PHerc0500P2_20250716055227-z_dbg_gen_00260_inp_hr` | 2.0 | 0.837 -> 0.871 | 0.903 -> 0.896 | `level` | 0.895 -> 0.885 (`worse`) | 88.0% | 1.37% | 4.8e-07 | 0.09 s |
| `PHerc0500P2_20250716055228-z_dbg_gen_00333_inp_hr` | 3.4 | 0.855 -> 0.895 | 0.909 -> 0.914 | `level` | 0.903 -> 0.907 (`level`) | 91.0% | 0.75% | 4.9e-07 | 0.16 s |
| `PHerc0500P2_20250611161023-z_dbg_gen_00205_inp_hr` | 3.5 | 0.895 -> 0.922 | 0.930 -> 0.938 | `level` | 0.926 -> 0.933 (`level`) | 94.0% | 0.36% | 5.0e-07 | 0.14 s |
| `PHerc0500P2_20250611153347-z_dbg_gen_00105_inp_hr` | 4.2 | 0.842 -> 0.898 | 0.915 -> 0.920 | `level` | 0.908 -> 0.913 (`level`) | 91.4% | 0.87% | 4.2e-07 | 0.15 s |
| `PHerc0500P2_20250611133823-z_dbg_gen_00130_inp_hr` | 4.5 | 0.888 -> 0.928 | 0.927 -> 0.940 | `better` | 0.922 -> 0.937 (`better`) | 93.8% | 0.72% | 4.5e-07 | 0.18 s |
| `PHerc0500P2_20250611171745-z_dbg_gen_00225_inp_hr` | 5.4 | 0.797 -> 0.953 | 0.821 -> 0.961 | `better` | 0.820 -> 0.958 (`better`) | 94.7% | 0.75% | 4.8e-07 | 0.29 s |
| `PHerc0500P2_20250716055234-z_dbg_gen_00709_inp_hr` | 5.4 | 0.857 -> 0.871 | 0.908 -> 0.893 | `worse` | 0.901 -> 0.883 (`worse`) | 90.8% | 1.21% | 5.0e-07 | 0.24 s |
| `PHerc0500P2_20250716055236-z_dbg_gen_00356_inp_hr` | 8.0 | 0.894 -> 0.919 | 0.937 -> 0.930 | `level` | 0.932 -> 0.926 (`level`) | 93.3% | 0.66% | 4.9e-07 | 0.35 s |
| `PHerc0500P2_20250716055232-z_dbg_gen_00505_inp_hr` | 8.0 | 0.875 -> 0.912 | 0.911 -> 0.926 | `better` | 0.903 -> 0.918 (`better`) | 94.7% | 0.86% | 3.9e-07 | 0.25 s |
| `PHerc0500P2_20250716055233-z_dbg_gen_00565_inp_hr` | 8.1 | 0.879 -> 0.918 | 0.924 -> 0.932 | `level` | 0.917 -> 0.926 (`level`) | 94.0% | 0.94% | 4.2e-07 | 0.34 s |
| `PHerc0500P2_20250611173014-z_dbg_gen_00506_inp_hr` | 7.9 | 0.813 -> 0.856 | 0.872 -> 0.880 | `level` | 0.861 -> 0.868 (`level`) | 91.9% | 1.30% | 4.5e-07 | 0.36 s |
| `PHerc1447_20251105093211-z_dbg_gen_00320` | 7.4 | 0.782 -> 0.861 | 0.871 -> 0.889 | `better` | 0.858 -> 0.879 (`better`) | 86.9% | 0.91% | 4.3e-07 | 0.44 s |
| `PHerc0500P2_20250716055230-z_dbg_gen_00377_inp_hr` | 9.7 | 0.869 -> 0.875 | 0.914 -> 0.896 | `worse` | 0.907 -> 0.884 (`worse`) | 92.3% | 1.22% | 4.9e-07 | 0.38 s |
| `PHerc0500P2_20250716055235-z_dbg_gen_00779_inp_hr` | 10.2 | 0.865 -> 0.902 | 0.912 -> 0.917 | `level` | 0.904 -> 0.910 (`level`) | 93.4% | 1.34% | 3.4e-07 | 0.41 s |
| `PHerc0500P2_20250611170257-z_dbg_gen_00308_inp_hr` | 10.8 | 0.842 -> 0.872 | 0.902 -> 0.888 | `worse` | 0.894 -> 0.881 (`worse`) | 92.3% | 1.19% | 4.8e-07 | 0.31 s |
| `PHercParis4_20260623171400-w126-127` | 341.6 | 0.776 -> 0.890 | 0.847 -> 0.906 | `better` | 0.837 -> 0.899 (`better`) | 95.2% | 1.24% | 4.9e-07 | 0.59 s |
| `PHercParis4_20260623171929-w128-129` | 356.1 | 0.641 -> 0.835 | 0.746 -> 0.857 | `better` | 0.731 -> 0.845 (`better`) | 92.3% | 1.49% | 4.9e-07 | 0.87 s |
| `PHercParis4_20260701183149-w124-125` | 509.9 | 0.836 -> 0.898 | 0.888 -> 0.915 | `better` | 0.877 -> 0.906 (`better`) | 96.4% | 1.28% | 4.9e-07 | 0.70 s |
| `PHercParis4_20260701183151-w128-129` | 503.8 | 0.659 -> 0.895 | 0.735 -> 0.910 | `better` | 0.716 -> 0.899 (`better`) | 96.3% | 1.04% | 4.9e-07 | 1.01 s |
| `PHerc1447_20260928183143-w058` | 21.7 | 0.815 -> 0.959 | 0.821 -> 0.964 | `better` | 0.812 -> 0.959 (`better`) | 99.1% | 0.38% | 4.3e-07 | 0.57 s |
| `PHercParis4_20260701183150-w126-127` | 524.6 | 0.670 -> 0.826 | 0.768 -> 0.854 | `better` | 0.747 -> 0.838 (`better`) | 93.7% | 1.86% | 4.9e-07 | 0.90 s |
| `PHerc0306B_20261028110559-w074own_touchup_V5Rc` | 23.9 | 0.856 -> 0.818 | 0.823 -> 0.843 | `better` | 0.820 -> 0.828 (`level`) | 95.4% | 1.85% | 4.6e-07 | 1.01 s |
| `PHerc1447_20260928183144-w060` | 22.4 | 0.831 -> 0.965 | 0.839 -> 0.968 | `better` | 0.828 -> 0.965 (`better`) | 99.1% | 0.33% | 5.0e-07 | 0.55 s |
| `PHerc1667_20260205070000-w041_2026020507_flatboi` | 27.2 | 0.856 -> 0.953 | 0.898 -> 0.960 | `better` | 0.882 -> 0.954 (`better`) | 99.2% | 0.41% | 4.9e-07 | 0.86 s |
| `PHerc1667_20260203210000-w040_2026020321_flatboi` | 32.4 | 0.876 -> 0.951 | 0.905 -> 0.956 | `better` | 0.890 -> 0.950 (`better`) | 99.3% | 0.48% | 5.0e-07 | 1.06 s |
| `PHerc1667_20260128140000-w038_2026012814_flatboi` | 36.5 | 0.876 -> 0.940 | 0.904 -> 0.946 | `better` | 0.886 -> 0.938 (`better`) | 99.2% | 0.72% | 4.6e-07 | 1.24 s |
| `PHerc1667_20260130150000-w039_2026013015_flatboi` | 37.7 | 0.811 -> 0.883 | 0.845 -> 0.894 | `better` | 0.826 -> 0.882 (`better`) | 99.2% | 0.74% | 5.0e-07 | 1.15 s |
| `PHerc1667_20260119120000-w036_2026011912_flatboi` | 47.7 | 0.897 -> 0.953 | 0.924 -> 0.960 | `better` | 0.911 -> 0.953 (`better`) | 99.3% | 0.30% | 3.9e-07 | 1.70 s |
| `PHerc0172_20250926122938-w082_20250926122938619_fl` | 72.2 | 0.800 -> 0.884 | 0.833 -> 0.886 | `better` | 0.819 -> 0.879 (`better`) | 98.8% | 1.42% | 4.9e-07 | 3.43 s |
| `PHerc0172_20250926132117-w083_20250926132117595_fl` | 73.5 | 0.825 -> 0.876 | 0.852 -> 0.881 | `better` | 0.840 -> 0.873 (`better`) | 98.9% | 1.70% | 4.6e-07 | 2.93 s |
| `PHerc0172_20250926112011-w078_20250926112011918_fl` | 83.9 | 0.890 -> 0.930 | 0.922 -> 0.935 | `better` | 0.913 -> 0.930 (`better`) | 98.1% | 1.74% | 3.8e-07 | 3.47 s |
| `PHerc0172_20251111151836-w069_20251111151836406_fl` | 135.9 | 0.865 -> 0.900 | 0.889 -> 0.905 | `better` | 0.879 -> 0.898 (`better`) | 99.2% | 0.42% | 4.8e-07 | 5.04 s |
| `PHercParis4_20260926044226-spiral-output-generation-` | 16764.2 | 0.650 -> 0.940 | 0.680 -> 0.954 | `better` | 0.650 -> 0.947 (`better`) | 99.3% | 1.06% | 4.4e-07 | 31.61 s |
| `PHerc1667_20260612121456-w011_20260108140509268_me` | 882.4 | 0.639 -> 0.965 | 0.630 -> 0.967 | `better` | 0.625 -> 0.964 (`better`) | 99.0% | 1.80% | 4.6e-07 | 66.81 s |

- **Outcome:** **`23` better / `8` level / `3` worse / `0` failed** (continuous `#2279`: `22/8/4/0`). Because `23/34` does not clear our pre-set `>= 28/34` threshold for a broad claim, all 34 rows are reported directly. Post-hoc, large segments (`>= 20 cm²`) improve `19/19` under `abs(q-1) <= 0.1` (`18/19` under `#2279`, where `PHerc0306B w074` is `level`), while the `15` segments `< 20 cm²` split `4` better, `8` level, and `3` worse.
- **Medians & control:** Equal-ground `within_10pct` median rises `0.8937 -> 0.9163` (whole grid `0.8421 -> 0.8988`), keeping `86.9%–99.3%` of papyrus (median `94.9%`). An independent 90%-face-subset control raises naive whole-grid share by `+0.0993` while keeping shared-area change at `0.0000`.
- **Reader & geometry checks across all 34/34:** `0` overlapping output pairs, `0` boundary crossings, `0` enclosed holes, `0` correspondence mismatches (`PHerc0306B w074` fixed from `v0.3.19`'s `mult = 1.2054` / `44` overlapping pairs to `mult = 1.000000` / `0` overlaps), `34/34` `vc_check_scale < 2.0%` (max `1.86%`; `PHerc0500P2_00225` cleared from `v0.3.19`'s `2.25%` to `0.75% / 0.27%` via the deterministic `rel_energy_tol = 1e-4` retry with `scale_retry_used: true`), and `34/34` `#2279` parity `< 5.0e-7` (max `4.982e-07`). Large stretched grids use a deterministic 25,000-node surface-drift sample (`0` exceedances).

---

## 6. Official Windows `VC3D` Compatibility Check (`583a11a`)

Tested directly against the official Windows portable release `VC3D-583a11a-2026-12-29-win64.zip` (commit `583a11a`, `2026-12-29T03:19:04Z`, `sha256 c5358d9b8d0fda701d2d36c4871e228bad3d1984d4224dbc12121cc50807b8d3`), archived in `benchmarks/results/vc3d_windows_v0320.json`:

1. **`vc_tifxyz2obj.exe` CLI reader (6 distinct surfaces / 7 single-run conversions, exit 0, empty stderr; `bundled_example` produces byte-identical TIFFs to `PHerc0175B-x02482`):**

| Surface (`v0.3.20` output) | Exit code | OBJ vertices | OBJ faces | Wall (single run) |
|---|---|---|---|---|
| `bundled_example` | `0` | 47,272 | 92,586 | 0.15 s |
| `PHerc0268-x06062` | `0` | 40,878 | 79,372 | 0.14 s |
| `PHerc0483B-x02680` | `0` | 40,194 | 78,520 | 0.13 s |
| `PHerc0175B-x02482` | `0` | 47,272 | 92,586 | 0.18 s |
| `heldout_PHerc0268-x06467` | `0` | 44,451 | 87,098 | 0.17 s |
| `PHerc0500P2_00225` | `0` | 15,154 | 28,724 | 0.12 s |
| `PHerc0306B_w074` | `0` | 79,419 | 154,652 | 0.20 s |

2. **`vc_render_tifxyz.exe --strict-scale` volume rendering (remote S3 check):** Run on `PHerc0175B-x02482` against the public `PHerc0175B` OME-Zarr micro-CT volume (`group 2`, `scale 0.25`), the renderer passed scale validation without error and wrote a valid `29×29` grayscale tile (`00.tif`, `1234` bytes, `sha256 21278432b6fa09ad...`), then did not exit on remote S3 teardown and had to be stopped manually. The raw unmodified input surface showed the same non-exit, indicating an upstream remote-S3 teardown issue unrelated to `flatxyz`.
3. **Live `VC3D.exe` Windows GUI load & Level-0 rendering:** Imported frozen `v0.3.20` outputs into a live `.vcproj` + `.vcobj` store both via an explicit RFC 4122 `--uuid` flag (`bundled_example`, `ingested: 1, problems: 0`) and via a UUID namespace (`PHerc0175B-x02482`, `ingested: 1, problems: 0`), activated the surface, and rendered full Level-0 papyrus fibers on the left panel (`docs/figures/fig5_vc3d_windows_v0320.png`; the right-hand XY/YZ cross-sections show the scroll center at `(4806, 4806, 7948)`). An experimental in-app `flatxyz-vc3d` button wrapper was excluded from `v0.3.20` because `VC3D`'s `meshGrid` exporter drops non-full-quad boundary points; native `tifxyz` folders load directly in `VC3D`.

![flatxyz v0.3.20 output opened inside official Windows VC3D](figures/fig5_vc3d_windows_v0320.png)

---

## 7. Metric Sanity Controls, Synthetic Fault Checks & Determinism

- **Area-drop & swap metric controls (frozen `v0.3.19` output on `PHerc0268-x06062`, uncut `-154.86%`):**
  - Dropping the worst 3% of output faces inflates naive reduction to `+88.88%`, while the shared-area excess ratio stays **`1.0000`** and charged-drop stays **`-154.86%`**.
  - Dropping 3% worst faces and adding 3% easy papyrus inflates naive reduction to `+91.81%`, while the shared-area excess ratio stays **`1.0000`** and charged-drop stays **`-154.86%`**.
  - Applying `s2_3d` node deletion alone to `v0.3.19` (`305` nodes, `1.11 pp` lost) gives shared-area excess ratio `0.6499` and charged-drop score **`-145.69%`** (vs `v0.3.20` default `0.127` and guard-off `0.182`).
- **13/13 synthetic fault checks caught:** Reflected grid, 180° rotated grid, inverted sampling-field triangle, float32 quantization sign flip, step-2 bridged 1-cell hole, step-64 wholly enclosed 1-vertex hole on a 129×129 plane, low-multiplicity boundary crossings, duplicated `0.25×0.25` patch overlay, tampered correspondence column tag, `NaN` UV coordinate, degenerate height-`1e-4` sliver, and conflicting `--align-z --no-align-z` flags in both Rust and Python CLIs.
- **Cross-platform & cross-thread byte identity:** Across all 27 core tested grids (12 held-out segments, 12 original segments, `PHerc1667 w036`, `PHerc0500P2_00225`, and the bundled example), `x.tif`, `y.tif`, `z.tif`, `mask.tif`, and `FCR1` are 100% byte-identical across `--threads 1`, `2`, `4` and between Windows 11 (MSVC) and Ubuntu 24.04 WSL2 (musl) (with an active negative control verifying the comparator detects single-flag changes). At 4 threads, all 3 `PHerc0846B` letters grids also match byte-for-byte on the four TIFFs between Windows and Linux, and `32/34` stretched meshes match across the four TIFFs and `FCR1` between OSes. The two largest stretched meshes (`PHerc1667 w011` and `PHercParis4 spiral`) differ between Windows and Linux (`w011` matches across 2 and 4 threads within each OS, with `0.000002` `within_10pct` diff between OSes; `spiral` was not tested across thread counts).
- **Automated tests & TIFF codecs:** `12/12` Rust unit tests (Windows & Linux) and `24/24` Linux Python tests pass (on Windows without optional `tifffile`/`imagecodecs`, the 8 core Python tests pass and the 16 TIFF codec tests are skipped as configured; CI installs `.[dev]` to run all 24).

---

## 8. CLI Reference

Run `flatxyz --help` for the full flag list. Common options:
- `--mode {hslim|slim|arap}` (default `hslim`), `--iters 20`, `--rel-tol 1e-3`, `--pcg-iters 80`, `--pcg-tol 5e-2`, `--threads 4`, `--levels 4`
- `--step <voxels>`, `--input-scale <sx>,<sy>`, `--uuid <name>` (native `flatxyz` binary; `flatxyz-py` derives the default UUID from `meta.json` or the input folder name), `--overwrite`
- `--align-z` (opt-in scroll `+Z` alignment; `--no-align-z` explicit default; passing both exits with an error)
- `--no-crease-opt` (disable on-surface crease refinement), `--no-chord-guard` (disable `s2_3d < 1/2.8` collapsed-chord guard)
- Optional debug and benchmark flags: `--target-esd <F>`, `--init-uv <PATH>`, `--export-uv <PATH>`, `--export-corresp <PATH>`, `--export-level-init <PATH>`, `--trace-json <PATH>`, `--no-write-tifxyz`
- When measured `vc_reader` `checkScale >= 2.0%` under default tolerance (`--rel-tol > 1e-4`, `--iters > 0`, no `--target-esd`), a single deterministic retry runs at `rel_energy_tol = 1e-4` with the same per-attempt `max_iters` cap (no metadata rescaling) and is kept if it reduces scale deviation (`"scale_retry_used": true` records when the retry was selected; internal `solve_s`/`raster_s` sum both attempts only when the retry is selected, while process wall time includes all work; custom low caps such as `--iters 10` can still exceed 2%).
