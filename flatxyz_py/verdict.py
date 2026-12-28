"""Pure-function pre-registered gate evaluator for flatxyz v0.3.13 (RULES_v030.md + Amendments / RULES_v031.md).
Validates core gate fields of saved benchmark reports (leaving unrelated descriptive metadata outside the gate):
reference scorer thresholds (`min_det > 1e-12`, `min_det_src > 1e-9`, `bbox_err_vx < 0.01`,
`isometry_2279.version == 1`, `max_abs_dev < 0.02`, `max_dist_vx - bound <= max_pointwise_excess_vx + 1e-12`
and `max_pointwise_excess_vx <= 0`), producer-bounded counts (`1 .. 2^32 - 1`) with `src/rasterize.rs` raster
caps (`3..65,536` per side, `<= 100,000,000` cells) and planar Euler grid feasibility (`V >= 3`,
`F <= 2V - 5`), exact `solver_defaults`, strict `1..4` blind and `2..4` warp level budgets, warp
`cropped_180x180` consistency and exact uncropped face counts, uniform energy checks across all 5 metric
blocks, zero-slack `0 <= mean_3d_drift_vx <= max_3d_drift_vx < 1e-9` with exact duplicate-max equality,
exact raw-number `solve <= wall` clocks across recorded pairs (plus optional warp/PHerc1667 matched walls if
present) with strictly positive speedups, blind `rust_rep0_hslim` (`method`, `1e-6` UV/grid/step parity,
call-0 workers), PHerc1667 identity (`scroll=='PHerc1667'`, `seg_id=='20260119120000'`),
`num_complete_quads >= 1_000_000` (`num_tris >= 2 * num_complete_quads`), `slim_rep0` evidence
(`SingleScaleSlim`, `levels_used == 1`, zero UV/grid/source flips, determinant, face/Euler/shape counts,
zero-slack drift, call-3 workers), unconditional full-precision `slim_uv_esd_mean` target recomputation, and
iterative exact-type comparison without recursion. Always emits all 17 check keys and classifies measured
solver UV flips (`hslim_uv`, `slim_uv`, `arap_uv`, `PHerc1667` `slim_rep0.uv_flipped_tris`), retained
orientation/continuity violations, `excess > 1e-6`, `0 <= cov < 0.85`, 12-segment `med_grid_red < 30%`, and
12-segment `arap_mean_wins < 8` (evaluated from means independently of P95/P99) as hard `FAIL`, while
malformed or truncated evidence returns `INCONCLUSIVE`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

ESD_FLOOR_TOL = 1e-9
RED_CEIL_TOL = 1e-6
UV_FLIP_DET_TOL = 1e-12
MAX_U32_COUNT = (1 << 32) - 1
MAX_OUT_DIM = 65_536
MAX_OUT_CELLS = 100_000_000
EXPECTED_SOLVER_DEFAULTS = {
    "iters": 20,
    "pcg_iters": 80,
    "pcg_tol": 0.05,
    "rel_tol": 0.001,
    "threads": 4,
    "levels": 4,
}
ALL_CHECK_KEYS = (
    "blind_count_12",
    "distinct_scrolls_ge_7",
    "distinct_ml_scrolls_ge_3",
    "zero_flips_and_reversals",
    "union_coverage_ge_95",
    "f32_fidelity_pointwise_100pct",
    "vc_reader_2279_conformance",
    "all_12_reduce_uv_and_grid",
    "median_red_ge_60pct",
    "beats_fair_arap",
    "bootstrap_cis_positive",
    "hslim_vs_slim_two_regime",
    "warps_pass",
    "scipy_parity_ge_3x",
    "branch_and_thread_compliance",
    "scalability_pherc1667_pass",
    "ct_visuals_ge_3_scrolls",
)


def _is_finite_num(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, ValueError, TypeError):
        return False


def _is_valid_int_range(val: Any, lo: int, hi: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and lo <= val <= hi


def _is_exact_zero_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val == 0


def _is_positive_int(val: Any, max_val: int = MAX_U32_COUNT) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= max_val


def _is_valid_esd(val: Any) -> bool:
    return _is_finite_num(val) and float(val) >= 2.0 - ESD_FLOOR_TOL


def _is_valid_red_pct(val: Any) -> bool:
    return _is_finite_num(val) and float(val) <= 100.0 + RED_CEIL_TOL


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _close_num(a: float, b: float, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def _check_positive_ratio(stored: Any, recomp: float, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    return (
        _is_finite_num(stored)
        and float(stored) > 0.0
        and math.isfinite(recomp)
        and recomp > 0.0
        and _close_num(float(stored), recomp, rtol=rtol, atol=atol)
    )


def _check_out_shape(shape_val: Any, out_tris: int | None, out_valid_cells: int | None) -> bool:
    """Enforce exact src/rasterize.rs output grid bounds (3 <= H, W <= 65,536; H*W <= 100,000,000)."""
    if (
        not isinstance(shape_val, list)
        or len(shape_val) != 2
        or not _is_valid_int_range(shape_val[0], 3, MAX_OUT_DIM)
        or not _is_valid_int_range(shape_val[1], 3, MAX_OUT_DIM)
    ):
        return False
    h, w = int(shape_val[0]), int(shape_val[1])
    if h * w > MAX_OUT_CELLS:
        return False
    if out_valid_cells is not None and out_valid_cells > h * w:
        return False
    if out_tris is not None and out_tris > 2 * (h - 1) * (w - 1):
        return False
    return True


def _extract_dict_list(report: dict[str, Any], key: str, reasons: list[str]) -> tuple[list[dict[str, Any]], bool]:
    raw = report.get(key)
    if not isinstance(raw, list):
        reasons.append(f"{key}: expected a JSON list, got {type(raw).__name__}")
        return [], False
    bad_idx = [i for i, x in enumerate(raw) if not isinstance(x, dict)]
    if bad_idx:
        reasons.append(f"{key}: non-object entries at indices {bad_idx}")
        return [x for x in raw if isinstance(x, dict)], False
    return list(raw), True


def _strict_json_equal(a: Any, b: Any) -> bool:
    """Iterative recursion-free JSON equality requiring exact Python type identity (True != 1, 4.0 != 4)."""
    stack: list[tuple[Any, Any]] = [(a, b)]
    while stack:
        x, y = stack.pop()
        if type(x) is not type(y):
            return False
        if isinstance(x, dict):
            if x.keys() != y.keys():
                return False
            for k in x:
                stack.append((x[k], y[k]))
        elif isinstance(x, list):
            if len(x) != len(y):
                return False
            for xi, yi in zip(x, y):
                stack.append((xi, yi))
        elif x != y:
            return False
    return True


def _valid_pos_num_list(val: Any, expected_len: int | None = None, min_len: int = 1) -> list[int | float] | None:
    """Validate a list of finite positive numbers, preserving exact Python int/float values for paired comparisons."""
    if not isinstance(val, list) or len(val) < min_len:
        return None
    if expected_len is not None and len(val) != expected_len:
        return None
    out: list[int | float] = []
    for x in val:
        if not _is_finite_num(x) or x <= 0:
            return None
        out.append(x)
    return out


def _median_f(vals: list[int | float]) -> float:
    return float(np.median([float(x) for x in vals]))


def _validate_pool_list(plist: Any, label: str, reasons: list[str]) -> tuple[bool, list[int]]:
    if not isinstance(plist, list) or len(plist) == 0:
        reasons.append(f"{label}: pool list missing or empty")
        return False, []
    ok = True
    blas_vals: list[int] = []
    for p_entry in plist:
        if not isinstance(p_entry, dict):
            ok = False
            reasons.append(f"{label}: pool entry not a dict")
            continue
        p_nt = p_entry.get("num_threads")
        if not _is_valid_int_range(p_nt, 1, 4):
            ok = False
            reasons.append(f"{label}: num_threads={p_nt!r} (expected strict int in 1..4)")
        elif p_entry.get("user_api") == "blas":
            blas_vals.append(int(p_nt))
        for sk in ("version", "prefix", "filepath", "internal_api", "architecture", "user_api"):
            if sk in p_entry and p_entry[sk] is not None and not isinstance(p_entry[sk], str):
                ok = False
                reasons.append(f"{label}: pool field {sk!r} has non-string type {type(p_entry[sk]).__name__}")
    if not blas_vals:
        ok = False
        reasons.append(f"{label}: no genuine user_api=='blas' pool")
    return ok, blas_vals


def evaluate_v030_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all pre-registered PASS / FAIL / INCONCLUSIVE clauses from RULES_v030.md + RULES_v031.md."""
    fail_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    checks: dict[str, bool] = {k: False for k in ALL_CHECK_KEYS}

    if not isinstance(report, dict):
        return {
            "verdict": "INCONCLUSIVE",
            "action": "NOT YET",
            "checks": checks,
            "fail_reasons": [],
            "inconclusive_reasons": [f"report must be a JSON object, got {type(report).__name__}"],
        }

    blind, blind_struct_ok = _extract_dict_list(report, "blind_segments", inconclusive_reasons)
    locked_inputs: list[dict[str, Any]] | None = report.get("locked_blind_inputs")
    warps, warp_struct_ok = _extract_dict_list(report, "warps", inconclusive_reasons)
    scipy_p, scipy_struct_ok = _extract_dict_list(report, "scipy_parity", inconclusive_reasons)
    scale_raw = report.get("scalability_pherc1667")
    if scale_raw is not None and not isinstance(scale_raw, dict):
        inconclusive_reasons.append(f"scalability_pherc1667: expected JSON object, got {type(scale_raw).__name__}")
        scale_1m: dict[str, Any] | None = None
    else:
        scale_1m = scale_raw
    cis_raw = report.get("bootstrap_cis")
    if not isinstance(cis_raw, dict):
        inconclusive_reasons.append(f"bootstrap_cis: expected JSON object, got {type(cis_raw).__name__}")
        cis: dict[str, Any] = {}
    else:
        cis = cis_raw
    ct_vis, ct_struct_ok = _extract_dict_list(report, "ct_visuals", inconclusive_reasons)

    # --- 1. Suite size, diversity & ordered match against locked_blind_inputs ---
    n_blind = len(blind)
    blind_order = [
        (s.get("scroll"), s.get("seg_id"))
        for s in blind
        if isinstance(s.get("scroll"), str) and s.get("scroll")
        and isinstance(s.get("seg_id"), str) and s.get("seg_id")
    ]
    distinct_blind_ids = set(blind_order)
    distinct_scrolls = {sc for sc, _ in blind_order}
    blind_tris_by_id: dict[tuple[str, str], int] = {
        (s["scroll"], s["seg_id"]): int(s["num_tris"])
        for s in blind
        if isinstance(s.get("scroll"), str) and isinstance(s.get("seg_id"), str) and _is_positive_int(s.get("num_tris"))
    }
    ml_segs = [s for s in blind if s.get("eligible_ml") is True]
    sl_segs = [s for s in blind if s.get("eligible_ml") is False]
    distinct_ml_scrolls = {s.get("scroll") for s in ml_segs if isinstance(s.get("scroll"), str) and s.get("scroll")}

    lock_ok = False
    if isinstance(locked_inputs, list) and len(locked_inputs) == 12:
        lock_order = [
            (x.get("scroll"), x.get("seg_id"))
            for x in locked_inputs
            if isinstance(x, dict) and isinstance(x.get("scroll"), str) and isinstance(x.get("seg_id"), str)
        ]
        lock_ok = (len(lock_order) == 12 and lock_order == blind_order)
    if not lock_ok:
        inconclusive_reasons.append("blind_segments do not match locked_blind_inputs in exact order (or locked_blind_inputs missing)")

    checks["blind_count_12"] = (
        blind_struct_ok
        and n_blind == 12 and len(blind_order) == 12 and len(distinct_blind_ids) == 12
        and (len(ml_segs) + len(sl_segs) == 12) and lock_ok
    )
    checks["distinct_scrolls_ge_7"] = (len(distinct_scrolls) >= 7)
    checks["distinct_ml_scrolls_ge_3"] = (len(distinct_ml_scrolls) >= 3)
    if not checks["blind_count_12"]:
        inconclusive_reasons.append(f"Expected 12 distinct ordered blind segments matching lock, got n={n_blind}, unique={len(distinct_blind_ids)}, lock_ok={lock_ok}")
    if not checks["distinct_scrolls_ge_7"]:
        inconclusive_reasons.append(f"Expected >= 7 distinct untouched scrolls, got {len(distinct_scrolls)}")
    if not checks["distinct_ml_scrolls_ge_3"]:
        inconclusive_reasons.append(f"Expected >= 3 distinct multi-level untouched scrolls, got {len(distinct_ml_scrolls)}")

    # Deterministic expected picks from ordered blind list (RULES_v031_amendment1.md lines 21-22)
    expected_warp_picks: list[tuple[str, str]] = []
    seen_w_sc: set[str] = set()
    for s in blind:
        sc, sid = s.get("scroll"), s.get("seg_id")
        if isinstance(sc, str) and isinstance(sid, str) and sc not in seen_w_sc:
            seen_w_sc.add(sc)
            expected_warp_picks.append((sc, sid))
        if len(expected_warp_picks) == 3:
            break

    by_sc_under_180k: dict[str, list[tuple[int, str]]] = {}
    for s in blind:
        sc, sid, nt = s.get("scroll"), s.get("seg_id"), s.get("num_tris")
        if isinstance(sc, str) and isinstance(sid, str) and _is_positive_int(nt) and nt < 180_000:
            by_sc_under_180k.setdefault(sc, []).append((nt, sid))
    expected_scipy_picks: list[tuple[str, str]] = []
    seen_sp_sc: set[str] = set()
    for s in blind:
        sc = s.get("scroll")
        if isinstance(sc, str) and sc in by_sc_under_180k and sc not in seen_sp_sc:
            seen_sp_sc.add(sc)
            _, best_sid = sorted(by_sc_under_180k[sc], key=lambda t: (t[0], t[1]))[0]
            expected_scipy_picks.append((sc, best_sid))
        if len(expected_scipy_picks) == 3:
            break

    # --- 2. Hard FAIL checks + reconciliation of geometry, fidelity, scale & solver duplicates ---
    any_uv_flip = False
    any_orient_or_cont_fail = False
    any_f32_hard_fail = False
    any_f32_strict_exceed = False
    any_f64_drift_fail = False
    any_cov_hard_fail = False
    any_cov_below_95 = False
    any_branch_mismatch = False
    any_thread_violation = False
    any_vcr_fail = False

    def _check_geometry_block(
        name: str,
        rec: dict[str, Any],
        require_cov: bool = True,
        require_nested_blind: bool = False,
        is_scalability: bool = False,
    ) -> None:
        nonlocal any_uv_flip, any_orient_or_cont_fail, any_f32_hard_fail, any_f32_strict_exceed
        nonlocal any_f64_drift_fail, any_cov_hard_fail, any_cov_below_95, any_vcr_fail, any_branch_mismatch, any_thread_violation

        uv_fl = rec.get("uv_flipped_tris")
        sc_fl = rec.get("source_chart_flipped_tris")
        nm_bad = rec.get("normal_mismatch_tris")
        ct_bad = rec.get("continuity_failed_tris")
        cm_bad = rec.get("component_mismatch_tris")
        if _is_positive_int(uv_fl):
            any_uv_flip = True
            fail_reasons.append(f"{name}: uv_flipped_tris={uv_fl} > 0")
        elif not _is_exact_zero_int(uv_fl):
            any_uv_flip = True
            inconclusive_reasons.append(f"{name}: uv_flipped_tris={uv_fl!r} (expected int 0)")
        if require_nested_blind or is_scalability or "grid_flipped_tris" in rec:
            gr_fl = rec.get("grid_flipped_tris")
            if _is_positive_int(gr_fl):
                any_uv_flip = True
                fail_reasons.append(f"{name}: grid_flipped_tris={gr_fl} > 0")
            elif not _is_exact_zero_int(gr_fl):
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: grid_flipped_tris={gr_fl!r} (expected int 0)")
        for lbl_k, val_k in (
            ("source_chart_flipped_tris", sc_fl),
            ("normal_mismatch_tris", nm_bad),
            ("continuity_failed_tris", ct_bad),
            ("component_mismatch_tris", cm_bad),
        ):
            if _is_positive_int(val_k):
                any_orient_or_cont_fail = True
                fail_reasons.append(f"{name}: {lbl_k}={val_k} > 0")
            elif not _is_exact_zero_int(val_k):
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"{name}: {lbl_k}={val_k!r} (expected int 0)")

        # Require nested hslim_uv / hslim_grid / rust_rep0_hslim and check reference min_det > 1e-12 & positive denominators!
        in_uv = rec.get("input_uv") if isinstance(rec.get("input_uv"), dict) else None
        hs_uv = rec.get("hslim_uv") if isinstance(rec.get("hslim_uv"), dict) else None
        hs_gr = rec.get("hslim_grid") if isinstance(rec.get("hslim_grid"), dict) else None
        r_rep0 = rec.get("rust_rep0_hslim") if isinstance(rec.get("rust_rep0_hslim"), dict) else None
        in_nt = rec.get("num_tris") if _is_positive_int(rec.get("num_tris")) else None

        if require_nested_blind:
            if in_nt is None:
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"{name}: num_tris={rec.get('num_tris')} (expected positive int)")
            if (
                in_uv is None
                or not _is_positive_int(in_uv.get("num_tris"))
                or (in_nt is not None and int(in_uv["num_tris"]) != in_nt)
                or not _is_exact_zero_int(in_uv.get("flipped_tris"))
                or not _is_finite_num(in_uv.get("min_det"))
                or float(in_uv["min_det"]) <= UV_FLIP_DET_TOL
                or ("esd_median" in in_uv and not _is_valid_esd(in_uv.get("esd_median")))
                or ("esd_p95" in in_uv and not _is_valid_esd(in_uv.get("esd_p95")))
                or ("esd_p99" in in_uv and not _is_valid_esd(in_uv.get("esd_p99")))
            ):
                any_uv_flip = True
                inconclusive_reasons.append(
                    f"{name}: input_uv invalid or initial flips present (tris={in_uv.get('num_tris') if in_uv else None}, flips={in_uv.get('flipped_tris') if in_uv else None}, min_det={in_uv.get('min_det') if in_uv else None})"
                )
            if hs_uv is None:
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: hslim_uv missing")
            if hs_gr is None:
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: hslim_grid missing")

        if hs_uv is not None:
            if _is_positive_int(hs_uv.get("flipped_tris")):
                any_uv_flip = True
                fail_reasons.append(f"{name}: nested hslim_uv.flipped_tris={hs_uv.get('flipped_tris')} > 0")
            elif not _is_exact_zero_int(hs_uv.get("flipped_tris")):
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: nested hslim_uv.flipped_tris={hs_uv.get('flipped_tris')} (expected int 0)")
            if not _is_finite_num(hs_uv.get("min_det")) or float(hs_uv["min_det"]) <= UV_FLIP_DET_TOL:
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: nested hslim_uv.min_det={hs_uv.get('min_det')} <= {UV_FLIP_DET_TOL} (counts as flip)")
            if not _is_positive_int(hs_uv.get("num_tris")) or (in_nt is not None and int(hs_uv["num_tris"]) != in_nt):
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"{name}: hslim_uv.num_tris={hs_uv.get('num_tris')} != num_tris={in_nt}")
            for ek in ("esd_median", "esd_p95", "esd_p99"):
                if ek in hs_uv and not _is_valid_esd(hs_uv.get(ek)):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: hslim_uv.{ek}={hs_uv.get(ek)!r} invalid")

        grid_nt: int | None = None
        grid_nv: int | None = None
        if hs_gr is not None:
            if _is_positive_int(hs_gr.get("flipped_tris")):
                any_uv_flip = True
                fail_reasons.append(f"{name}: nested hslim_grid.flipped_tris={hs_gr.get('flipped_tris')} > 0")
            elif not _is_exact_zero_int(hs_gr.get("flipped_tris")):
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: nested hslim_grid.flipped_tris={hs_gr.get('flipped_tris')} (expected int 0)")
            if not _is_finite_num(hs_gr.get("min_det")) or float(hs_gr["min_det"]) <= UV_FLIP_DET_TOL:
                any_uv_flip = True
                inconclusive_reasons.append(f"{name}: nested hslim_grid.min_det={hs_gr.get('min_det')} <= {UV_FLIP_DET_TOL} (counts as flip)")
            for ek in ("esd_median", "esd_p95", "esd_p99"):
                if ek in hs_gr and not _is_valid_esd(hs_gr.get(ek)):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: hslim_grid.{ek}={hs_gr.get(ek)!r} invalid")
            if _is_positive_int(hs_gr.get("num_tris"), 2 * MAX_OUT_CELLS):
                grid_nt = int(hs_gr["num_tris"])
            elif require_nested_blind:
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"{name}: hslim_grid.num_tris={hs_gr.get('num_tris')} (expected positive int)")
            if _is_positive_int(hs_gr.get("num_valid_cells"), MAX_OUT_CELLS):
                grid_nv = int(hs_gr["num_valid_cells"])
            elif require_nested_blind:
                any_f32_strict_exceed = True
                inconclusive_reasons.append(f"{name}: hslim_grid.num_valid_cells={hs_gr.get('num_valid_cells')} (expected positive int <= {MAX_OUT_CELLS})")
            # Planar triangular grid Euler feasibility: >= 3 vertices, F <= 2*V - 5, and 2*quads <= F
            if require_nested_blind and grid_nt is not None and grid_nv is not None:
                if grid_nv < 3 or grid_nt > 2 * grid_nv - 5:
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: geometrically impossible grid counts (num_tris={grid_nt}, num_valid_cells={grid_nv}; require F <= 2V - 5)")
                if "num_complete_quads" in hs_gr:
                    g_q = hs_gr.get("num_complete_quads")
                    if not isinstance(g_q, int) or isinstance(g_q, bool) or g_q < 0 or g_q > grid_nv or 2 * g_q > grid_nt:
                        any_orient_or_cont_fail = True
                        inconclusive_reasons.append(f"{name}: inconsistent hslim_grid.num_complete_quads={g_q} (tris={grid_nt}, verts={grid_nv})")

        # Zero-slack fidelity: measured > 1e-6 is hard FAIL; malformed/missing or ANY positive excess (> 0.0) blocks PASS!
        max_exc = rec.get("max_pointwise_excess_vx")
        n_exc_strict = rec.get("n_exceed_pointwise_ulp")
        if not _is_finite_num(max_exc):
            any_f32_strict_exceed = True
            inconclusive_reasons.append(f"{name}: post-f32 pointwise excess missing/invalid ({max_exc!r})")
        elif float(max_exc) > 1e-6:
            any_f32_hard_fail = True
            fail_reasons.append(f"{name}: post-f32 pointwise excess={max_exc}")
        elif float(max_exc) > 0.0:
            any_f32_strict_exceed = True
            inconclusive_reasons.append(f"{name}: max_pointwise_excess_vx={max_exc} > 0.0 (violates zero-slack fidelity)")
        if not _is_exact_zero_int(n_exc_strict):
            any_f32_strict_exceed = True
            inconclusive_reasons.append(f"{name}: n_exceed_pointwise_ulp={n_exc_strict} (expected int 0)")

        d64 = rec.get("max_3d_drift_vx")
        if not _is_finite_num(d64) or float(d64) < 0.0 or float(d64) >= 1e-9:
            any_f64_drift_fail = True
            inconclusive_reasons.append(f"{name}: max_3d_drift_vx={d64}")

        # Reconcile rust_rep0_hslim duplicate fields (required on blind, checked whenever present)
        rep_out_tris: int | None = None
        rep_out_cells: int | None = None
        if require_nested_blind or ("rust_rep0_hslim" in rec):
            if r_rep0 is None:
                any_f64_drift_fail = True
                inconclusive_reasons.append(f"{name}: nested rust_rep0_hslim missing or not a dict")
            else:
                if "version" in r_rep0 and not (isinstance(r_rep0.get("version"), str) and r_rep0["version"].strip()):
                    any_branch_mismatch = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.version={r_rep0.get('version')!r} invalid")
                if r_rep0.get("method") != "HierarchicalSlim":
                    any_branch_mismatch = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.method={r_rep0.get('method')!r} (expected 'HierarchicalSlim')")
                r_d64 = r_rep0.get("max_3d_drift_vx")
                if not _is_finite_num(r_d64) or float(r_d64) < 0.0 or float(r_d64) >= 1e-9 or (
                    _is_finite_num(d64) and float(r_d64) != float(d64)
                ):
                    any_f64_drift_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.max_3d_drift_vx={r_d64} != {d64} or >= 1e-9")
                r_meand = r_rep0.get("mean_3d_drift_vx")
                if not _is_finite_num(r_meand) or float(r_meand) < 0.0 or (_is_finite_num(r_d64) and float(r_meand) > float(r_d64)):
                    any_f64_drift_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.mean_3d_drift_vx={r_meand} invalid or > max_3d_drift_vx={r_d64}")
                r_uv_det = r_rep0.get("uv_min_det")
                if not _is_finite_num(r_uv_det) or float(r_uv_det) <= UV_FLIP_DET_TOL:
                    any_uv_flip = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.uv_min_det={r_uv_det} <= {UV_FLIP_DET_TOL}")
                elif hs_uv is not None and _is_finite_num(hs_uv.get("min_det")) and not _close_num(float(r_uv_det), float(hs_uv["min_det"]), rtol=1e-6, atol=1e-6):
                    any_uv_flip = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.uv_min_det={r_uv_det} contradicts hslim_uv.min_det={hs_uv['min_det']}")
                r_uvm = r_rep0.get("uv_esd_mean")
                if not _is_valid_esd(r_uvm) or (hs_uv is not None and _is_valid_esd(hs_uv.get("esd_area_mean")) and abs(float(r_uvm) - float(hs_uv["esd_area_mean"])) > 1e-6):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.uv_esd_mean={r_uvm} missing or contradicts hslim_uv.esd_area_mean={hs_uv.get('esd_area_mean') if hs_uv else None}")
                r_grm = r_rep0.get("grid_esd_mean")
                if not _is_valid_esd(r_grm) or (hs_gr is not None and _is_valid_esd(hs_gr.get("esd_area_mean")) and abs(float(r_grm) - float(hs_gr["esd_area_mean"])) > 1e-6):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.grid_esd_mean={r_grm} missing or contradicts hslim_grid.esd_area_mean={hs_gr.get('esd_area_mean') if hs_gr else None}")
                r_ost = r_rep0.get("output_step_vx")
                if not _is_finite_num(r_ost) or float(r_ost) <= 0.0 or (_is_finite_num(rec.get("output_step_vx")) and abs(float(r_ost) - float(rec["output_step_vx"])) > 1e-6):
                    any_vcr_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.output_step_vx={r_ost} missing or contradicts output_step_vx={rec.get('output_step_vx')}")
                if not _is_positive_int(r_rep0.get("num_tris")) or (in_nt is not None and int(r_rep0["num_tris"]) != in_nt):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.num_tris={r_rep0.get('num_tris')} != num_tris={in_nt}")
                for fk in ("uv_flipped_tris", "grid_flipped_tris", "source_chart_flipped_tris"):
                    if not _is_exact_zero_int(r_rep0.get(fk)):
                        any_orient_or_cont_fail = True
                        inconclusive_reasons.append(f"{name}: rust_rep0_hslim.{fk}={r_rep0.get(fk)} (expected int 0)")
                if _is_positive_int(r_rep0.get("out_tris")):
                    rep_out_tris = int(r_rep0["out_tris"])
                else:
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.out_tris={r_rep0.get('out_tris')} (expected positive int)")
                if _is_positive_int(r_rep0.get("out_valid_cells")):
                    rep_out_cells = int(r_rep0["out_valid_cells"])
                else:
                    any_f32_strict_exceed = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.out_valid_cells={r_rep0.get('out_valid_cells')} (expected positive int)")
                if grid_nt is not None and rep_out_tris is not None and rep_out_tris != grid_nt:
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.out_tris={rep_out_tris} != hslim_grid.num_tris={grid_nt}")
                if grid_nv is not None and rep_out_cells is not None and rep_out_cells != grid_nv:
                    any_f32_strict_exceed = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.out_valid_cells={rep_out_cells} != hslim_grid.num_valid_cells={grid_nv}")
                if not _check_out_shape(r_rep0.get("out_shape"), rep_out_tris, rep_out_cells):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.out_shape={r_rep0.get('out_shape')} inconsistent with out_tris={rep_out_tris}, out_valid_cells={rep_out_cells}")
                r_lvls = r_rep0.get("levels_used")
                rec_lvls = rec.get("levels_used")
                if not (_is_valid_int_range(r_lvls, 1, 4) and _is_valid_int_range(rec_lvls, 1, 4) and r_lvls == rec_lvls):
                    any_branch_mismatch = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.levels_used={r_lvls!r} invalid or != {rec_lvls!r} (expected strict int in 1..4)")
                if r_rep0.get("eligible_ml") is not rec.get("eligible_ml"):
                    any_branch_mismatch = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.eligible_ml={r_rep0.get('eligible_ml')} != {rec.get('eligible_ml')}")
                r_pcw = r_rep0.get("peak_compute_workers")
                r_calls = rec.get("telemetry_calls")
                c0_pcw = (
                    r_calls[0].get("peak_compute_workers")
                    if (isinstance(r_calls, list) and len(r_calls) > 0 and isinstance(r_calls[0], dict))
                    else None
                )
                if (
                    not _is_valid_int_range(r_pcw, 1, 4)
                    or (_is_valid_int_range(rec.get("peak_compute_workers"), 1, 4) and int(r_pcw) > int(rec["peak_compute_workers"]))
                    or (c0_pcw is not None and int(r_pcw) != c0_pcw)
                ):
                    any_thread_violation = True
                    inconclusive_reasons.append(f"{name}: rust_rep0_hslim.peak_compute_workers={r_pcw} invalid or contradicts summary/call 0 ({c0_pcw})")

        cov = rec.get("union_coverage_3d_area_frac")
        if require_cov:
            if not _is_finite_num(cov) or float(cov) < 0.0 or float(cov) > 1.0:
                any_cov_below_95 = True
                inconclusive_reasons.append(f"{name}: union_coverage={cov!r} missing or outside [0, 1]")
            elif float(cov) < 0.85:
                any_cov_hard_fail = True
                fail_reasons.append(f"{name}: union_coverage={cov} < 0.85")
            elif float(cov) < 0.95:
                any_cov_below_95 = True
                inconclusive_reasons.append(f"{name}: union_coverage={cov:.4f} < 0.95")

        if rec.get("vc_reader_ok") is not True:
            any_vcr_fail = True
            inconclusive_reasons.append(f"{name}: vc_reader/#2279 conformance failed or missing ({rec.get('vc_reader_ok')})")

        # Reconcile nested corresp_check (min_det_src > 1e-9, ALL THREE output face counts positive & equal!)
        if require_nested_blind or ("corresp_check" in rec):
            cc = rec.get("corresp_check")
            if not isinstance(cc, dict):
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"{name}: nested corresp_check missing or not a dict")
            else:
                for ck in ("source_chart_flipped_tris", "component_mismatch_tris", "normal_mismatch_tris", "continuity_failed_tris"):
                    if not _is_exact_zero_int(cc.get(ck)):
                        any_orient_or_cont_fail = True
                        inconclusive_reasons.append(f"{name}: nested corresp_check.{ck}={cc.get(ck)} (expected int 0)")
                c_det = cc.get("min_det_src")
                if not _is_finite_num(c_det) or float(c_det) <= 1e-9:
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: nested corresp_check.min_det_src={c_det} <= 1e-9 (contradicts 0 reversals)")
                c_nt = cc.get("n_out_tris_checked")
                if not _is_positive_int(c_nt):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: nested corresp_check.n_out_tris_checked={c_nt} (expected positive int)")
                elif require_nested_blind:
                    if grid_nt is None or rep_out_tris is None or not (int(c_nt) == grid_nt == rep_out_tris):
                        any_orient_or_cont_fail = True
                        inconclusive_reasons.append(
                            f"{name}: face count mismatch/missing (checked={c_nt}, grid={grid_nt}, rust={rep_out_tris})"
                        )
                c_cov = cc.get("union_coverage_3d_area_frac")
                if not _is_finite_num(c_cov) or float(c_cov) < 0.95 or float(c_cov) > 1.0 or (
                    _is_finite_num(cov) and abs(float(c_cov) - float(cov)) > 1e-12
                ):
                    any_cov_below_95 = True
                    inconclusive_reasons.append(f"{name}: nested corresp_check.union_coverage={c_cov} inconsistent with summary {cov} or < 0.95")
                c_mis = cc.get("fcr_max_3d_mismatch_vx")
                if c_mis is not None and (not _is_finite_num(c_mis) or float(c_mis) < 0.0 or float(c_mis) >= 1e-6):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"{name}: nested corresp_check.fcr_max_3d_mismatch_vx={c_mis}")

        # Reconcile nested f32_fidelity / f32_fidelity_sampled_25k (distance-bound consistency & required positive denominators!)
        fid_key = "f32_fidelity_sampled_25k" if is_scalability else "f32_fidelity"
        if require_nested_blind or is_scalability or (fid_key in rec):
            ff = rec.get(fid_key)
            if not isinstance(ff, dict):
                any_f32_strict_exceed = True
                inconclusive_reasons.append(f"{name}: nested {fid_key} missing or not a dict")
            else:
                fn_exc = ff.get("n_exceed_pointwise_ulp")
                f_exc = ff.get("max_pointwise_excess_vx")
                fn_chk = ff.get("n_checked")
                fn_tot = ff.get("n_total_valid")
                f_maxd = ff.get("max_dist_vx")
                f_meand = ff.get("mean_dist_vx")
                f_p99d = ff.get("p99_dist_vx")
                f_bnd = ff.get("f32_ulp_euclid_bound_vx")

                if not _is_exact_zero_int(fn_exc):
                    any_f32_strict_exceed = True
                    inconclusive_reasons.append(f"{name}: nested {fid_key}.n_exceed_pointwise_ulp={fn_exc}")
                if not _is_finite_num(f_exc) or float(f_exc) > 0.0 or (
                    _is_finite_num(max_exc) and abs(float(f_exc) - float(max_exc)) > 1e-12
                ):
                    any_f32_strict_exceed = True
                    inconclusive_reasons.append(f"{name}: nested {fid_key}.max_pointwise_excess_vx={f_exc} inconsistent with {max_exc} or > 0")
                if not (
                    _is_finite_num(f_maxd) and float(f_maxd) >= 0.0
                    and _is_finite_num(f_bnd) and float(f_bnd) > 0.0
                ):
                    any_f32_strict_exceed = True
                    inconclusive_reasons.append(f"{name}: nested {fid_key} missing/invalid max_dist_vx={f_maxd} or f32_ulp_euclid_bound_vx={f_bnd}")
                else:
                    lb_exc = float(f_maxd) - float(f_bnd)
                    if lb_exc > 0.0 or (_is_finite_num(f_exc) and lb_exc > float(f_exc) + 1e-12):
                        any_f32_strict_exceed = True
                        inconclusive_reasons.append(
                            f"{name}: nested {fid_key} max_dist_vx - bound = {lb_exc:.6e} contradicts max_pointwise_excess_vx={f_exc}"
                        )
                    if f_meand is not None and (not _is_finite_num(f_meand) or float(f_meand) < 0.0 or float(f_meand) > float(f_maxd) + 1e-12):
                        any_f32_strict_exceed = True
                        inconclusive_reasons.append(f"{name}: nested {fid_key}.mean_dist_vx={f_meand} inconsistent with max_dist_vx={f_maxd}")
                    if f_p99d is not None and (not _is_finite_num(f_p99d) or float(f_p99d) < 0.0 or float(f_p99d) > float(f_maxd) + 1e-12):
                        any_f32_strict_exceed = True
                        inconclusive_reasons.append(f"{name}: nested {fid_key}.p99_dist_vx={f_p99d} inconsistent with max_dist_vx={f_maxd}")

                if not _is_positive_int(fn_chk, MAX_OUT_CELLS) or not _is_positive_int(fn_tot, MAX_OUT_CELLS) or fn_chk > fn_tot:
                    any_f32_strict_exceed = True
                    inconclusive_reasons.append(f"{name}: nested {fid_key} invalid counts n_checked={fn_chk}, n_total_valid={fn_tot} (max {MAX_OUT_CELLS})")
                elif is_scalability:
                    if fn_tot < 25000 or fn_chk != 25000:
                        any_f32_strict_exceed = True
                        inconclusive_reasons.append(f"{name}: scalability {fid_key} requires exact n_checked==25000 and n_total_valid>=25000 (got {fn_chk}/{fn_tot})")
                else:
                    if grid_nv is None or rep_out_cells is None or not (int(fn_chk) == int(fn_tot) == grid_nv == rep_out_cells):
                        any_f32_strict_exceed = True
                        inconclusive_reasons.append(
                            f"{name}: exhaustive vertex count mismatch/missing (checked={fn_chk}, total={fn_tot}, grid={grid_nv}, rust={rep_out_cells})"
                        )

        # Reconcile nested vc_reader (bbox_err_vx < 0.01, isometry_2279.version == 1, step_vx & output_step_vx consistency, recomputed < 2%)
        if require_nested_blind or is_scalability or ("vc_reader" in rec):
            vcr = rec.get("vc_reader")
            if not isinstance(vcr, dict):
                any_vcr_fail = True
                inconclusive_reasons.append(f"{name}: nested vc_reader missing or not a dict")
            else:
                bbox_err = vcr.get("bbox_err_vx")
                bbox_ok = _is_finite_num(bbox_err) and 0.0 <= float(bbox_err) < 0.01
                cs = vcr.get("vc_check_scale")
                iso_d = vcr.get("isometry_2279_max_diff")
                iso_obj = vcr.get("isometry_2279")
                iso_v_ok = (
                    isinstance(iso_obj, dict)
                    and isinstance(iso_obj.get("version"), int)
                    and not isinstance(iso_obj.get("version"), bool)
                    and iso_obj.get("version") == 1
                    and ("edges" not in iso_obj or _is_positive_int(iso_obj.get("edges")))
                    and isinstance(iso_obj.get("step_vx"), list)
                    and len(iso_obj["step_vx"]) == 2
                    and _is_finite_num(iso_obj["step_vx"][0]) and float(iso_obj["step_vx"][0]) > 0.0
                    and _is_finite_num(iso_obj["step_vx"][1]) and float(iso_obj["step_vx"][1]) > 0.0
                )
                scale_ok = False
                if isinstance(cs, dict) and cs.get("passes_project_2pct") is True:
                    su_e = cs.get("step_u_expected")
                    sv_e = cs.get("step_v_expected")
                    su_m = cs.get("step_u_measured_upper_median")
                    sv_m = cs.get("step_v_measured_upper_median")
                    du = cs.get("dev_u")
                    dv = cs.get("dev_v")
                    mad = cs.get("max_abs_dev")
                    if (
                        _is_finite_num(su_e) and float(su_e) > 0.0
                        and _is_finite_num(sv_e) and float(sv_e) > 0.0
                        and _is_finite_num(su_m) and float(su_m) > 0.0
                        and _is_finite_num(sv_m) and float(sv_m) > 0.0
                        and _is_finite_num(du) and _is_finite_num(dv) and _is_finite_num(mad)
                    ):
                        r_du = (float(su_m) - float(su_e)) / float(su_e)
                        r_dv = (float(sv_m) - float(sv_e)) / float(sv_e)
                        r_mad = max(abs(r_du), abs(r_dv))
                        steps_consistent = abs(float(su_e) - float(sv_e)) <= 1e-6
                        if iso_v_ok:
                            steps_consistent = (
                                steps_consistent
                                and abs(float(su_e) - float(iso_obj["step_vx"][0])) <= 1e-6
                                and abs(float(sv_e) - float(iso_obj["step_vx"][1])) <= 1e-6
                            )
                        if require_nested_blind:
                            out_st = rec.get("output_step_vx")
                            gr_st = hs_gr.get("step_vx") if hs_gr is not None else None
                            steps_consistent = (
                                steps_consistent
                                and _is_finite_num(out_st) and float(out_st) > 0.0
                                and abs(float(su_e) - float(out_st)) <= 1e-6
                                and abs(float(sv_e) - float(out_st)) <= 1e-6
                                and _is_finite_num(gr_st) and abs(float(gr_st) - float(out_st)) <= 1e-6
                            )
                        scale_ok = (
                            steps_consistent
                            and abs(float(du) - r_du) <= 1e-9
                            and abs(float(dv) - r_dv) <= 1e-9
                            and abs(float(mad) - r_mad) <= 1e-9
                            and r_mad < 0.02
                            and ("passes_vc_reader_5pct" not in cs or cs.get("passes_vc_reader_5pct") is True)
                        )
                if not (bbox_ok and iso_v_ok and scale_ok and _is_finite_num(iso_d) and 0.0 <= float(iso_d) < 1e-4):
                    any_vcr_fail = True
                    inconclusive_reasons.append(
                        f"{name}: nested vc_reader check failed (bbox_ok={bbox_ok}, iso_v_ok={iso_v_ok}, scale_ok={scale_ok}, diff={iso_d})"
                    )

    def _check_telemetry_block(
        name: str,
        rec: dict[str, Any],
        expected_calls: int,
        prefix: str = "",
        require_pcw: bool = True,
        require_nz: bool = True,
    ) -> bool:
        nonlocal any_thread_violation
        ok = True
        valid_key = f"{prefix}telemetry_valid"
        if rec.get(valid_key) is not True:
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(f"{name}: {valid_key}={rec.get(valid_key)} (expected True)")

        pcw = rec.get(f"{prefix}peak_compute_workers")
        if require_pcw and not _is_valid_int_range(pcw, 1, 4):
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(f"{name}: {prefix}peak_compute_workers={pcw} (expected int in 1..4)")

        aff = rec.get(f"{prefix}verified_cpu_affinity_cores")
        if not _is_valid_int_range(aff, 1, 4):
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(f"{name}: {prefix}verified_cpu_affinity_cores={aff} (expected int in 1..4)")

        avg_cpu = rec.get(f"{prefix}max_avg_concurrent_cpu_cores")
        if not _is_finite_num(avg_cpu) or float(avg_cpu) <= 0.0 or float(avg_cpu) > 4.05:
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(f"{name}: {prefix}max_avg_concurrent_cpu_cores={avg_cpu} (expected finite in (0, 4.05])")

        nz_thr = rec.get(f"{prefix}nonzero_cpu_threads")
        if require_nz and not _is_valid_int_range(nz_thr, 1, 4):
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(f"{name}: {prefix}nonzero_cpu_threads={nz_thr} (expected int in 1..4)")

        max_obs_key = f"{prefix}max_observed_threads"
        if max_obs_key in rec and not _is_positive_int(rec.get(max_obs_key), 65535):
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(f"{name}: {max_obs_key}={rec.get(max_obs_key)!r} invalid")

        calls_key = f"{prefix}telemetry_calls"
        calls = rec.get(calls_key)
        if not isinstance(calls, list) or len(calls) != expected_calls:
            any_thread_violation = True
            ok = False
            inconclusive_reasons.append(
                f"{name}: {calls_key} must have exactly {expected_calls} entries, got {len(calls) if isinstance(calls, list) else type(calls).__name__}"
            )
            return ok

        obs_pcw: list[int] = []
        obs_aff: list[int] = []
        obs_nz: list[int] = []
        obs_avg: list[float] = []
        for ci, call in enumerate(calls):
            if not isinstance(call, dict):
                any_thread_violation = True
                ok = False
                inconclusive_reasons.append(f"{name}: {calls_key}[{ci}] not a dict")
                continue
            c_obs = call.get("observation_valid")
            c_polls = call.get("telemetry_polls")
            c_pcw = call.get("peak_compute_workers")
            c_aff = call.get("verified_cpu_affinity_cores")
            c_nz = call.get("nonzero_cpu_threads")
            c_avg = call.get("avg_concurrent_cpu_cores")
            c_reason = call.get("failure_reason")
            c_cap = call.get("cap_compliant")
            if (
                c_obs is not True
                or c_reason is not None
                or (c_cap is not None and c_cap is not True)
                or not _is_positive_int(c_polls)
                or (require_pcw and not _is_valid_int_range(c_pcw, 1, 4))
                or (not require_pcw and c_pcw is not None)
                or not _is_valid_int_range(c_aff, 1, 4)
                or (require_nz and not _is_valid_int_range(c_nz, 1, 4))
                or not _is_finite_num(c_avg)
                or float(c_avg) <= 0.0
                or float(c_avg) > 4.05
            ):
                any_thread_violation = True
                ok = False
                inconclusive_reasons.append(
                    f"{name}: {calls_key}[{ci}] failed per-call validation/reason check ({call})"
                )
            else:
                if require_pcw:
                    obs_pcw.append(int(c_pcw))
                obs_aff.append(int(c_aff))
                if require_nz:
                    obs_nz.append(int(c_nz))
                obs_avg.append(float(c_avg))

        if ok and len(obs_aff) == expected_calls:
            if require_pcw and max(obs_pcw) != pcw:
                any_thread_violation = True
                ok = False
                inconclusive_reasons.append(f"{name}: {prefix}peak_compute_workers={pcw} != recomputed ledger max {max(obs_pcw)}")
            if max(obs_aff) != aff:
                any_thread_violation = True
                ok = False
                inconclusive_reasons.append(f"{name}: {prefix}verified_cpu_affinity_cores={aff} != recomputed ledger max {max(obs_aff)}")
            if require_nz and max(obs_nz) != nz_thr:
                any_thread_violation = True
                ok = False
                inconclusive_reasons.append(f"{name}: {prefix}nonzero_cpu_threads={nz_thr} != recomputed ledger max {max(obs_nz)}")
            if abs(max(obs_avg) - float(avg_cpu)) > 1e-12:
                any_thread_violation = True
                ok = False
                inconclusive_reasons.append(f"{name}: {prefix}max_avg_concurrent_cpu_cores={avg_cpu} != recomputed ledger max {max(obs_avg)}")
        return ok

    def _check_target_flags(
        name: str,
        agg_flag: Any,
        h_flags: Any,
        s_flags: Any,
        expected_len: int = 3,
    ) -> bool:
        ok = (
            agg_flag is True
            and isinstance(h_flags, list)
            and len(h_flags) == expected_len
            and all(x is True for x in h_flags)
            and isinstance(s_flags, list)
            and len(s_flags) == expected_len
            and all(x is True for x in s_flags)
        )
        if not ok:
            inconclusive_reasons.append(
                f"{name}: matched-energy target flags failed (agg={agg_flag}, h={h_flags}, s={s_flags})"
            )
        return ok

    # Check optional top-level version string and pre-registered solver_defaults
    if "version" in report and not (isinstance(report.get("version"), str) and report["version"].strip()):
        any_branch_mismatch = True
        inconclusive_reasons.append(f"report.version={report.get('version')!r} invalid")
    sdefs = report.get("solver_defaults")
    if not isinstance(sdefs, dict):
        any_branch_mismatch = True
        inconclusive_reasons.append("solver_defaults missing or not a JSON object")
    else:
        for ik in ("iters", "pcg_iters", "threads", "levels"):
            v_sd = sdefs.get(ik)
            if not (type(v_sd) is int and v_sd == EXPECTED_SOLVER_DEFAULTS[ik]):
                any_branch_mismatch = True
                inconclusive_reasons.append(f"solver_defaults.{ik}={v_sd!r} != {EXPECTED_SOLVER_DEFAULTS[ik]}")
        for fk in ("pcg_tol", "rel_tol"):
            v_sd = sdefs.get(fk)
            if not (_is_finite_num(v_sd) and float(v_sd) == EXPECTED_SOLVER_DEFAULTS[fk]):
                any_branch_mismatch = True
                inconclusive_reasons.append(f"solver_defaults.{fk}={v_sd!r} != {EXPECTED_SOLVER_DEFAULTS[fk]}")

    for s in blind:
        nm = f"blind:{s.get('scroll')}/{s.get('seg_id')}"
        _check_geometry_block(nm, s, require_cov=True, require_nested_blind=True, is_scalability=False)
        exp_ml = s.get("eligible_ml")
        lvls = s.get("levels_used")
        if not isinstance(exp_ml, bool) or not _is_valid_int_range(lvls, 1, 4) or (exp_ml != (lvls >= 2)):
            any_branch_mismatch = True
            inconclusive_reasons.append(f"{nm}: eligible_ml={exp_ml} inconsistent with levels_used={lvls} (expected strict int in 1..4)")
        exp_calls = 18 if exp_ml is True else 30
        _check_telemetry_block(nm, s, expected_calls=exp_calls, prefix="", require_pcw=True, require_nz=True)

    for w in warps:
        nm = f"warp:{w.get('scroll')}/{w.get('seg_id')}"
        _check_geometry_block(nm, w, require_cov=True, require_nested_blind=False, is_scalability=False)
        _check_telemetry_block(nm, w, expected_calls=8, prefix="", require_pcw=True, require_nz=True)

    if scale_1m is not None:
        _check_geometry_block("scalability:PHerc1667", scale_1m, require_cov=True, require_nested_blind=False, is_scalability=True)
        _check_telemetry_block("scalability:PHerc1667", scale_1m, expected_calls=10, prefix="", require_pcw=True, require_nz=True)
        # Reconcile PHerc1667 workload identity, mesh size, and slim_rep0 solver evidence
        p_sr = scale_1m.get("slim_rep0")
        p_nq = scale_1m.get("num_complete_quads")
        p_nt = scale_1m.get("num_tris") if _is_positive_int(scale_1m.get("num_tris")) else None
        if not _is_positive_int(p_nq) or int(p_nq) < 1_000_000 or p_nt is None or int(p_nt) < 2 * int(p_nq):
            any_orient_or_cont_fail = True
            inconclusive_reasons.append(
                f"scalability:PHerc1667: invalid num_complete_quads={p_nq} / num_tris={p_nt} (expected >=1,000,000 quads and num_tris >= 2*quads)"
            )
        if not isinstance(p_sr, dict):
            any_orient_or_cont_fail = True
            inconclusive_reasons.append("scalability:PHerc1667: missing required slim_rep0 baseline report")
        else:
            if "version" in p_sr and not (isinstance(p_sr.get("version"), str) and p_sr["version"].strip()):
                any_branch_mismatch = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.version={p_sr.get('version')!r} invalid")
            if p_sr.get("method") != "SingleScaleSlim":
                any_branch_mismatch = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.method={p_sr.get('method')!r} (expected 'SingleScaleSlim')")
            sr_lvl = p_sr.get("levels_used")
            if not (isinstance(sr_lvl, int) and not isinstance(sr_lvl, bool) and sr_lvl == 1):
                any_branch_mismatch = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.levels_used={sr_lvl!r} (expected int 1)")
            sr_fl = p_sr.get("uv_flipped_tris")
            if _is_positive_int(sr_fl):
                any_uv_flip = True
                fail_reasons.append(f"scalability:PHerc1667: slim_rep0.uv_flipped_tris={sr_fl} > 0")
            elif not _is_exact_zero_int(sr_fl):
                any_uv_flip = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.uv_flipped_tris={sr_fl} (expected int 0)")
            for sr_fk in ("grid_flipped_tris", "source_chart_flipped_tris"):
                if not _is_exact_zero_int(p_sr.get(sr_fk)):
                    any_orient_or_cont_fail = True
                    inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.{sr_fk}={p_sr.get(sr_fk)} (expected int 0)")
            sr_det = p_sr.get("uv_min_det")
            if not _is_finite_num(sr_det) or float(sr_det) <= UV_FLIP_DET_TOL:
                any_uv_flip = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.uv_min_det={sr_det} <= {UV_FLIP_DET_TOL}")
            sr_nt = p_sr.get("num_tris")
            if not _is_positive_int(sr_nt) or p_nt is None or int(sr_nt) != p_nt:
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.num_tris={sr_nt} != num_tris={p_nt}")
            sr_ot = p_sr.get("out_tris")
            sr_ov = p_sr.get("out_valid_cells")
            if (
                not (_is_positive_int(sr_ot) and _is_positive_int(sr_ov) and int(sr_ov) >= 3 and int(sr_ot) <= 2 * int(sr_ov) - 5)
                or not _check_out_shape(p_sr.get("out_shape"), int(sr_ot), int(sr_ov))
            ):
                any_orient_or_cont_fail = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0 impossible output counts/shape out_tris={sr_ot}, out_valid_cells={sr_ov}, out_shape={p_sr.get('out_shape')}")
            sr_d64 = p_sr.get("max_3d_drift_vx")
            sr_md64 = p_sr.get("mean_3d_drift_vx")
            if (
                not _is_finite_num(sr_d64) or float(sr_d64) < 0.0 or float(sr_d64) >= 1e-9
                or not _is_finite_num(sr_md64) or float(sr_md64) < 0.0 or float(sr_md64) > float(sr_d64)
            ):
                any_f64_drift_fail = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0 invalid 3D drift max={sr_d64}, mean={sr_md64}")
            sr_pcw = p_sr.get("peak_compute_workers")
            p_calls = scale_1m.get("telemetry_calls")
            c3_pcw = p_calls[3].get("peak_compute_workers") if (isinstance(p_calls, list) and len(p_calls) == 10 and isinstance(p_calls[3], dict)) else None
            if (
                not _is_valid_int_range(sr_pcw, 1, 4)
                or (_is_valid_int_range(scale_1m.get("peak_compute_workers"), 1, 4) and int(sr_pcw) > int(scale_1m["peak_compute_workers"]))
                or (c3_pcw is not None and int(sr_pcw) != c3_pcw)
            ):
                any_thread_violation = True
                inconclusive_reasons.append(f"scalability:PHerc1667: slim_rep0.peak_compute_workers={sr_pcw} invalid or contradicts ledger call 3 ({c3_pcw})")
    else:
        any_thread_violation = True
        inconclusive_reasons.append("Missing PHerc1667 1.16M-quad scalability benchmark")

    checks["zero_flips_and_reversals"] = (not any_uv_flip) and (not any_orient_or_cont_fail)
    checks["union_coverage_ge_95"] = (not any_cov_hard_fail) and (not any_cov_below_95)
    checks["f32_fidelity_pointwise_100pct"] = (not any_f32_hard_fail) and (not any_f32_strict_exceed) and (not any_f64_drift_fail)
    checks["vc_reader_2279_conformance"] = not any_vcr_fail

    # --- 3. Distortion reduction on blind segments: derive ALL 4 decisions from RECOMPUTED underlying energies ---
    if n_blind > 0:
        reds_phys_ok = True
        recomp_uv_mean_reds: list[float] = []
        recomp_grid_mean_reds: list[float] = []
        recomp_uv_p95_reds: list[float] = []
        recomp_grid_p95_reds: list[float] = []

        for s in blind:
            nm = f"blind:{s.get('scroll')}/{s.get('seg_id')}"
            in_uv = s.get("input_uv")
            hs_uv = s.get("hslim_uv")
            hs_gr = s.get("hslim_grid")
            if not (isinstance(in_uv, dict) and isinstance(hs_uv, dict) and isinstance(hs_gr, dict)):
                reds_phys_ok = False
                inconclusive_reasons.append(f"{nm}: missing required input_uv / hslim_uv / hslim_grid metric dicts")
                continue

            in_m, in_p95 = in_uv.get("esd_area_mean"), in_uv.get("esd_p95")
            uv_m, uv_p95 = hs_uv.get("esd_area_mean"), hs_uv.get("esd_p95")
            gr_m, gr_p95 = hs_gr.get("esd_area_mean"), hs_gr.get("esd_p95")

            # Evaluate mean-only grid reduction independently of P95 validity so mean hard-FAIL (< 30%) cannot be masked by null P95!
            means_valid = (
                _is_valid_esd(in_m) and float(in_m) > 2.0 + 1e-12
                and _is_valid_esd(uv_m) and _is_valid_esd(gr_m)
            )
            p95s_valid = (
                _is_valid_esd(in_p95) and float(in_p95) > 2.0 + 1e-12
                and _is_valid_esd(uv_p95) and _is_valid_esd(gr_p95)
            )
            if means_valid:
                r_uv_m = 100.0 * (float(in_m) - float(uv_m)) / (float(in_m) - 2.0)
                r_gr_m = 100.0 * (float(in_m) - float(gr_m)) / (float(in_m) - 2.0)
                recomp_uv_mean_reds.append(r_uv_m)
                recomp_grid_mean_reds.append(r_gr_m)
            if not (means_valid and p95s_valid):
                reds_phys_ok = False
                inconclusive_reasons.append(f"{nm}: invalid input/hslim UV/grid mean or P95 energies")
                continue

            if not _is_valid_esd(s.get("hslim_uv_mean")) or not _close_num(float(s["hslim_uv_mean"]), float(uv_m), rtol=1e-9, atol=1e-12):
                reds_phys_ok = False
                inconclusive_reasons.append(f"{nm}: hslim_uv_mean={s.get('hslim_uv_mean')} != hslim_uv.esd_area_mean={uv_m}")
            if "esd_p99" in hs_uv and (
                not _is_valid_esd(hs_uv.get("esd_p99"))
                or not _is_valid_esd(s.get("hslim_uv_p99"))
                or not _close_num(float(s["hslim_uv_p99"]), float(hs_uv["esd_p99"]), rtol=1e-9, atol=1e-12)
            ):
                reds_phys_ok = False
                inconclusive_reasons.append(f"{nm}: hslim_uv_p99 mismatch or invalid hslim_uv.esd_p99")

            r_uv_p95 = 100.0 * (float(in_p95) - float(uv_p95)) / (float(in_p95) - 2.0)
            r_gr_p95 = 100.0 * (float(in_p95) - float(gr_p95)) / (float(in_p95) - 2.0)

            for rk, rv in (
                ("uv_mean_red_pct", r_uv_m),
                ("grid_mean_red_pct", r_gr_m),
                ("uv_p95_red_pct", r_uv_p95),
                ("grid_p95_red_pct", r_gr_p95),
            ):
                stored = s.get(rk)
                if not _is_valid_red_pct(stored) or not _is_valid_red_pct(rv) or abs(float(stored) - rv) > 1e-3:
                    reds_phys_ok = False
                    inconclusive_reasons.append(f"{nm}: {rk}={stored} invalid or != recomputed {rv:.6f}")

            recomp_uv_p95_reds.append(r_uv_p95)
            recomp_grid_p95_reds.append(r_gr_p95)

        if len(recomp_grid_mean_reds) == n_blind:
            med_grid_red = float(np.median(recomp_grid_mean_reds))
            if n_blind == 12 and med_grid_red < 30.0:
                fail_reasons.append(f"Median recomputed grid excess reduction {med_grid_red:.2f}% < 30.0%")
        else:
            med_grid_red = float("nan")
            inconclusive_reasons.append("Missing/invalid grid energy blocks on one or more blind segments")

        uv_wins_all = sum(1 for v in recomp_uv_mean_reds if v > 0.0)
        grid_wins_all = sum(1 for v in recomp_grid_mean_reds if v > 0.0)
        med_uv_red = float(np.median(recomp_uv_mean_reds)) if len(recomp_uv_mean_reds) == n_blind else float("nan")
        med_uv_p95 = float(np.median(recomp_uv_p95_reds)) if len(recomp_uv_p95_reds) == n_blind else float("nan")
        med_grid_p95 = float(np.median(recomp_grid_p95_reds)) if len(recomp_grid_p95_reds) == n_blind else float("nan")

        checks["all_12_reduce_uv_and_grid"] = (
            reds_phys_ok and len(recomp_uv_mean_reds) == n_blind and len(recomp_grid_mean_reds) == n_blind
            and uv_wins_all == n_blind and grid_wins_all == n_blind and n_blind == 12
        )
        checks["median_red_ge_60pct"] = (
            reds_phys_ok
            and _is_finite_num(med_uv_red) and med_uv_red >= 60.0
            and _is_finite_num(med_grid_red) and med_grid_red >= 60.0
            and _is_finite_num(med_uv_p95) and med_uv_p95 >= 60.0
            and _is_finite_num(med_grid_p95) and med_grid_p95 >= 60.0
        )
        if not checks["all_12_reduce_uv_and_grid"]:
            inconclusive_reasons.append(f"Strict reduction check failed: phys_ok={reds_phys_ok}, UV {uv_wins_all}/{n_blind}, grid {grid_wins_all}/{n_blind}")
        if not checks["median_red_ge_60pct"]:
            inconclusive_reasons.append(
                f"Median recomputed reductions check failed: phys_ok={reds_phys_ok}, uv_mean={med_uv_red}, grid_mean={med_grid_red}, uv_p95={med_uv_p95}, grid_p95={med_grid_p95}"
            )

        # --- 4. Fair ARAP comparison (measured ARAP UV flips -> FAIL; mean-only hard FAIL independent of P99!) ---
        arap_complete = True
        arap_measured_count = 0
        arap_mean_wins = 0
        arap_p99_win_or_tie = 0
        for s in blind:
            nm = f"blind:{s.get('scroll')}/{s.get('seg_id')}"
            hs_uv = s.get("hslim_uv")
            ar_uv = s.get("arap_uv")
            seg_nt = s.get("num_tris") if _is_positive_int(s.get("num_tris")) else None
            if not (isinstance(hs_uv, dict) and isinstance(ar_uv, dict)):
                arap_complete = False
                inconclusive_reasons.append(f"{nm}: missing required hslim_uv / arap_uv metric dicts")
                continue
            ar_fl = ar_uv.get("flipped_tris")
            if _is_positive_int(ar_fl):
                arap_complete = False
                fail_reasons.append(f"{nm}: arap_uv.flipped_tris={ar_fl} > 0 (solver UV flip hard FAIL)")
            elif not _is_exact_zero_int(ar_fl):
                arap_complete = False
                inconclusive_reasons.append(f"{nm}: arap_uv.flipped_tris={ar_fl!r} (expected int 0)")
            hm, hp99 = hs_uv.get("esd_area_mean"), hs_uv.get("esd_p99")
            am, ap99 = ar_uv.get("esd_area_mean"), ar_uv.get("esd_p99")
            if _is_valid_esd(hm) and _is_valid_esd(am):
                arap_measured_count += 1
                if float(hm) < float(am):
                    arap_mean_wins += 1
            if not (_is_valid_esd(hm) and _is_valid_esd(hp99) and _is_valid_esd(am) and _is_valid_esd(ap99)):
                arap_complete = False
                inconclusive_reasons.append(f"{nm}: invalid nested hslim_uv / arap_uv energies")
                continue
            if (
                not _is_positive_int(ar_uv.get("num_tris"))
                or (seg_nt is not None and int(ar_uv["num_tris"]) != seg_nt)
                or not _is_finite_num(ar_uv.get("min_det"))
                or float(ar_uv["min_det"]) <= UV_FLIP_DET_TOL
                or ("esd_median" in ar_uv and not _is_valid_esd(ar_uv.get("esd_median")))
                or ("esd_p95" in ar_uv and not _is_valid_esd(ar_uv.get("esd_p95")))
            ):
                arap_complete = False
                inconclusive_reasons.append(
                    f"{nm}: arap_uv baseline inconsistency (flips={ar_fl}, num_tris={ar_uv.get('num_tris')}/{seg_nt}, min_det={ar_uv.get('min_det')})"
                )
            if (
                not _is_valid_esd(s.get("hslim_uv_mean")) or not _close_num(float(s["hslim_uv_mean"]), float(hm), rtol=1e-9, atol=1e-12)
                or not _is_valid_esd(s.get("hslim_uv_p99")) or not _close_num(float(s["hslim_uv_p99"]), float(hp99), rtol=1e-9, atol=1e-12)
                or not _is_valid_esd(s.get("arap_uv_mean")) or not _close_num(float(s["arap_uv_mean"]), float(am), rtol=1e-9, atol=1e-12)
                or not _is_valid_esd(s.get("arap_uv_p99")) or not _close_num(float(s["arap_uv_p99"]), float(ap99), rtol=1e-9, atol=1e-12)
            ):
                arap_complete = False
                inconclusive_reasons.append(f"{nm}: flattened ARAP/H-SLIM UV energies contradict nested arap_uv / hslim_uv")
            if float(hp99) <= float(ap99):
                arap_p99_win_or_tie += 1
        if arap_measured_count == 12 and n_blind == 12 and arap_mean_wins < 8:
            fail_reasons.append(f"Fair ARAP strict UV mean wins {arap_mean_wins}/{n_blind} < 8")
        checks["beats_fair_arap"] = arap_complete and (arap_mean_wins >= 10 and arap_p99_win_or_tie >= 9)
        if not checks["beats_fair_arap"]:
            inconclusive_reasons.append(
                f"ARAP mark missed: complete={arap_complete}, UV mean wins {arap_mean_wins}/{n_blind} (need >=10), UV P99 win/tie {arap_p99_win_or_tie}/{n_blind} (need >=9)"
            )

        # --- 5. Bootstrap CIs (segment-level AND scroll-cluster; BOTH endpoints finite and 0 < lo <= hi) ---
        ci_ok = True
        for key in ("uv_mean_red_pct", "grid_mean_red_pct", "uv_p95_red_pct", "grid_p95_red_pct", "arap_uv_mean_diff"):
            ci_obj = cis.get(key)
            for scope in ("segment_ci95", "scroll_cluster_ci95"):
                entry = ci_obj.get(scope) if isinstance(ci_obj, dict) else None
                if not (
                    isinstance(entry, (list, tuple))
                    and len(entry) == 2
                    and _is_finite_num(entry[0])
                    and _is_finite_num(entry[1])
                    and 0.0 < float(entry[0]) <= float(entry[1])
                ):
                    ci_ok = False
                    inconclusive_reasons.append(f"Bootstrap CI invalid or <= 0 for {key}.{scope}: {entry}")
        checks["bootstrap_cis_positive"] = ci_ok

        # --- 6. Hierarchical SLIM vs Single-Scale SLIM (baseline flips/tris, target_esd recomputation, full 1L metric parity) ---
        slim_complete = True
        ml_ratios: list[float] = []
        all_blind_reached = True
        slim_all_win_tie = 0
        slim_all_regress = 0
        ml_win_tie = 0

        for s in blind:
            nm = f"blind:{s.get('scroll')}/{s.get('seg_id')}"
            timings = s.get("timings") if isinstance(s.get("timings"), dict) else {}
            in_uv = s.get("input_uv")
            hs_uv = s.get("hslim_uv")
            sl_uv = s.get("slim_uv")
            seg_nt = s.get("num_tris") if _is_positive_int(s.get("num_tris")) else None
            if not (isinstance(in_uv, dict) and isinstance(hs_uv, dict) and isinstance(sl_uv, dict)):
                slim_complete = False
                slim_all_regress += 1
                inconclusive_reasons.append(f"{nm}: missing required input_uv / hslim_uv / slim_uv metric dicts")
            else:
                hm_val = hs_uv.get("esd_area_mean")
                sl_val = sl_uv.get("esd_area_mean")
                in_val = in_uv.get("esd_area_mean")
                if not (_is_valid_esd(hm_val) and _is_valid_esd(sl_val) and _is_valid_esd(in_val)):
                    slim_complete = False
                    slim_all_regress += 1
                    inconclusive_reasons.append(f"{nm}: invalid nested input_uv / hslim_uv / slim_uv esd_area_mean")
                else:
                    sl_fl = sl_uv.get("flipped_tris")
                    if _is_positive_int(sl_fl):
                        slim_complete = False
                        fail_reasons.append(f"{nm}: slim_uv.flipped_tris={sl_fl} > 0 (solver UV flip hard FAIL)")
                    elif not _is_exact_zero_int(sl_fl):
                        slim_complete = False
                        inconclusive_reasons.append(f"{nm}: slim_uv.flipped_tris={sl_fl!r} (expected int 0)")
                    if (
                        not _is_positive_int(sl_uv.get("num_tris"))
                        or (seg_nt is not None and int(sl_uv["num_tris"]) != seg_nt)
                        or not _is_finite_num(sl_uv.get("min_det")) or float(sl_uv["min_det"]) <= UV_FLIP_DET_TOL
                        or ("esd_median" in sl_uv and not _is_valid_esd(sl_uv.get("esd_median")))
                        or ("esd_p95" in sl_uv and not _is_valid_esd(sl_uv.get("esd_p95")))
                        or ("esd_p99" in sl_uv and not _is_valid_esd(sl_uv.get("esd_p99")))
                    ):
                        slim_complete = False
                        inconclusive_reasons.append(
                            f"{nm}: slim_uv baseline inconsistency (flips={sl_fl}, num_tris={sl_uv.get('num_tris')}/{seg_nt}, min_det={sl_uv.get('min_det')})"
                        )
                    if (
                        not _is_valid_esd(s.get("hslim_uv_mean")) or not _close_num(float(s["hslim_uv_mean"]), float(hm_val), rtol=1e-9, atol=1e-12)
                        or not _is_valid_esd(s.get("slim_uv_mean")) or not _close_num(float(s["slim_uv_mean"]), float(sl_val), rtol=1e-9, atol=1e-12)
                    ):
                        slim_complete = False
                        inconclusive_reasons.append(f"{nm}: flattened SLIM/H-SLIM UV means contradict nested slim_uv / hslim_uv")
                    # Verify prescribed matched-energy target_esd = slim_uv_mean + 1e-4 * (input_esd - 2)
                    exp_tgt = float(sl_val) + 1e-4 * (float(in_val) - 2.0)
                    got_tgt = s.get("target_esd")
                    if not _is_valid_esd(got_tgt) or abs(float(got_tgt) - exp_tgt) > 1e-9:
                        slim_complete = False
                        inconclusive_reasons.append(f"{nm}: target_esd={got_tgt} != prescribed {exp_tgt:.12f}")
                    if float(hm_val) <= float(sl_val):
                        slim_all_win_tie += 1
                        if s.get("eligible_ml") is True:
                            ml_win_tie += 1
                    if (float(hm_val) - float(sl_val)) > 0.0005:
                        slim_all_regress += 1

            ht_s = _valid_pos_num_list(timings.get("hslim_tgt_solve_s"), expected_len=3)
            st_s = _valid_pos_num_list(timings.get("slim_tgt_solve_s"), expected_len=3)
            if ht_s is None or st_s is None:
                slim_complete = False
                inconclusive_reasons.append(f"{nm}: timings.hslim_tgt_solve_s / slim_tgt_solve_s must be 3 positive numbers")
            else:
                recomp_spd = _median_f(st_s) / _median_f(ht_s)
                if not _check_positive_ratio(s.get("matched_energy_speedup"), recomp_spd):
                    slim_complete = False
                    inconclusive_reasons.append(
                        f"{nm}: matched_energy_speedup={s.get('matched_energy_speedup')} != recomputed {recomp_spd:.6f}"
                    )
                elif s.get("eligible_ml") is True:
                    ml_ratios.append(recomp_spd)

            # Require matched-energy wall timing lists and verify strictly positive matched_energy_wall_speedup + exact solve <= wall
            ht_w = _valid_pos_num_list(timings.get("hslim_tgt_wall_s"), expected_len=3)
            st_w = _valid_pos_num_list(timings.get("slim_tgt_wall_s"), expected_len=3)
            if ht_w is None or st_w is None:
                slim_complete = False
                inconclusive_reasons.append(f"{nm}: missing/invalid timings.hslim_tgt_wall_s or slim_tgt_wall_s")
            else:
                recomp_wspd = _median_f(st_w) / _median_f(ht_w)
                if not _check_positive_ratio(s.get("matched_energy_wall_speedup"), recomp_wspd):
                    slim_complete = False
                    inconclusive_reasons.append(
                        f"{nm}: matched_energy_wall_speedup={s.get('matched_energy_wall_speedup')} != recomputed {recomp_wspd:.6f}"
                    )
                if ht_s is not None and any(a > b for a, b in zip(ht_s, ht_w)):
                    slim_complete = False
                    inconclusive_reasons.append(f"{nm}: hslim_tgt_solve_s exceeds hslim_tgt_wall_s")
                if st_s is not None and any(a > b for a, b in zip(st_s, st_w)):
                    slim_complete = False
                    inconclusive_reasons.append(f"{nm}: slim_tgt_solve_s exceeds slim_tgt_wall_s")

            # Verify ordinary paired solve <= wall across all blind segments (3 reps ML, 9 reps SL, 3 reps ARAP)
            exp_ord_reps = 3 if s.get("eligible_ml") is True else 9
            for m_k, exp_n in (("hslim", exp_ord_reps), ("slim", exp_ord_reps), ("arap", 3)):
                m_sv = _valid_pos_num_list(timings.get(f"{m_k}_solve_s"), expected_len=exp_n)
                m_wl = _valid_pos_num_list(timings.get(f"{m_k}_wall_s"), expected_len=exp_n)
                if m_sv is None or m_wl is None or any(a > b for a, b in zip(m_sv, m_wl)):
                    slim_complete = False
                    inconclusive_reasons.append(f"{nm}: invalid ordinary {m_k} solve/wall clocks or solve > wall (expected {exp_n} reps)")

            if s.get("eligible_ml") is True:
                if s.get("single_level_fuv1_byte_identical") is not None:
                    slim_complete = False
                    inconclusive_reasons.append(f"{nm}: multi-level single_level_fuv1_byte_identical must be None")
                for rk_ml in ("single_level_solve_ratio", "single_level_wall_ratio"):
                    rv_ml = s.get(rk_ml)
                    if rv_ml is not None and (not _is_finite_num(rv_ml) or float(rv_ml) <= 0.0):
                        slim_complete = False
                        inconclusive_reasons.append(f"{nm}: invalid {rk_ml}={rv_ml!r}")

            if not _check_target_flags(
                nm,
                s.get("matched_energy_all_reached"),
                timings.get("hslim_tgt_reached"),
                timings.get("slim_tgt_reached"),
            ):
                all_blind_reached = False

        ml_med_speedup = float(np.median(ml_ratios)) if (ml_ratios and len(ml_ratios) == len(ml_segs)) else float("nan")

        sl_ok = True
        for s in sl_segs:
            nm = f"blind:{s.get('scroll')}/{s.get('seg_id')}"
            timings = s.get("timings") if isinstance(s.get("timings"), dict) else {}
            ratio_s = s.get("single_level_solve_ratio")
            ratio_w = s.get("single_level_wall_ratio")
            hs_uv = s.get("hslim_uv") if isinstance(s.get("hslim_uv"), dict) else {}
            sl_uv = s.get("slim_uv") if isinstance(s.get("slim_uv"), dict) else {}
            h_m = hs_uv.get("esd_area_mean")
            s_m = sl_uv.get("esd_area_mean")
            de = abs(float(h_m) - float(s_m)) if (_is_valid_esd(h_m) and _is_valid_esd(s_m)) else math.nan
            fuv_eq = s.get("single_level_fuv1_byte_identical")
            # Byte-identical single-level FUV1 exports must yield identical UV metric dicts!
            sl_dict_eq = (
                bool(hs_uv) and bool(sl_uv)
                and _strict_json_equal(hs_uv, sl_uv)
            )
            hs_ord = _valid_pos_num_list(timings.get("hslim_solve_s"), expected_len=9)
            ss_ord = _valid_pos_num_list(timings.get("slim_solve_s"), expected_len=9)
            hw_ord = _valid_pos_num_list(timings.get("hslim_wall_s"), expected_len=9)
            sw_ord = _valid_pos_num_list(timings.get("slim_wall_s"), expected_len=9)
            ratios_match = False
            if (
                hs_ord is not None and ss_ord is not None and hw_ord is not None and sw_ord is not None
                and all(a <= b for a, b in zip(hs_ord, hw_ord))
                and all(a <= b for a, b in zip(ss_ord, sw_ord))
            ):
                recomp_rs = _median_f(hs_ord) / _median_f(ss_ord)
                recomp_rw = _median_f(hw_ord) / _median_f(sw_ord)
                ratios_match = (
                    _check_positive_ratio(ratio_s, recomp_rs)
                    and _check_positive_ratio(ratio_w, recomp_rw)
                    and 0.0 < recomp_rs <= 1.05
                    and 0.0 < recomp_rw <= 1.05
                )
            if (
                fuv_eq is not True
                or not sl_dict_eq
                or not ratios_match
                or not math.isfinite(de) or de > 1e-6
                or s.get("matched_energy_all_reached") is not True
            ):
                sl_ok = False
                inconclusive_reasons.append(
                    f"Single-level check failed on {nm}: fuv1_eq={fuv_eq}, dict_eq={sl_dict_eq}, ratios_match={ratios_match}, solve_ratio={ratio_s}, wall_ratio={ratio_w}, |dE|={de}"
                )

        ml_ok = (
            slim_complete
            and len(ml_segs) > 0
            and len(ml_ratios) == len(ml_segs)
            and all_blind_reached
            and _is_finite_num(ml_med_speedup) and ml_med_speedup >= 1.50
            and (ml_win_tie / len(ml_segs)) >= 0.75
        )
        if not ml_ok:
            inconclusive_reasons.append(
                f"Multi-level H-SLIM vs SLIM mark missed: n={len(ml_segs)}, complete={slim_complete}, all_blind_reached={all_blind_reached}, med_speedup={ml_med_speedup}, win/tie={ml_win_tie}/{len(ml_segs)}"
            )
        if slim_all_win_tie < 9 or slim_all_regress > 0:
            inconclusive_reasons.append(
                f"All-12 H-SLIM vs SLIM energy: win/tie={slim_all_win_tie}/{n_blind}, missing_or_regress>5e-4={slim_all_regress}"
            )
        checks["hslim_vs_slim_two_regime"] = slim_complete and ml_ok and sl_ok and all_blind_reached and (slim_all_win_tie >= 9) and (slim_all_regress == 0)

    # --- 7. Fixed-vertex non-isometric UV warps (prescribed target_esd + RECOMPUTED reductions & speedup!) ---
    warp_order = [
        (w.get("scroll"), w.get("seg_id"))
        for w in warps
        if isinstance(w.get("scroll"), str) and w.get("scroll") and isinstance(w.get("seg_id"), str) and w.get("seg_id")
    ]
    warp_ok = (warp_struct_ok and len(warps) == 3 and len(expected_warp_picks) == 3 and warp_order == expected_warp_picks)
    if not warp_ok:
        inconclusive_reasons.append(
            f"Warps must match deterministic first-3 distinct blind picks {expected_warp_picks}, got {warp_order}"
        )
    for w in warps:
        nm_w = f"warp:{w.get('scroll')}/{w.get('seg_id')}"
        flags_ok = _check_target_flags(
            nm_w, w.get("matched_energy_all_reached"), w.get("hslim_tgt_reached"), w.get("slim_tgt_reached")
        )
        d_bef = w.get("canonical_geom_digest_before")
        d_hs = w.get("canonical_geom_digest_after_hslim")
        d_ss = w.get("canonical_geom_digest_after_slim")
        digests_ok = (
            w.get("canonical_geom_equal") is True
            and _is_sha256_hex(d_bef) and _is_sha256_hex(d_hs) and _is_sha256_hex(d_ss)
            and d_bef.lower() == d_hs.lower() == d_ss.lower()
        )
        if not digests_ok:
            inconclusive_reasons.append(f"{nm_w}: canonical 3D geometry digest check failed")

        fli_diff = w.get("level_init_max_abs_diff")
        fli_ok = (w.get("level_init_verified") is True and _is_finite_num(fli_diff) and 0.0 <= float(fli_diff) < 1e-12)
        if not fli_ok:
            inconclusive_reasons.append(f"{nm_w}: FLI1 multi-level init UV check failed (verified={w.get('level_init_verified')}, max_diff={fli_diff})")

        w_in = w.get("warped_init_esd")
        w_uv = w.get("hslim_uv_esd")
        w_sl = w.get("slim_uv_esd")
        w_gr = w.get("hslim_grid_esd")
        w_tgt_ok = False
        if _is_valid_esd(w_in) and _is_valid_esd(w_sl) and _is_valid_esd(w.get("target_esd")):
            exp_wtgt = float(w_sl) + 1e-4 * (float(w_in) - 2.0)
            w_tgt_ok = abs(float(w["target_esd"]) - exp_wtgt) <= 1e-9
        if not w_tgt_ok:
            inconclusive_reasons.append(f"{nm_w}: target_esd={w.get('target_esd')} does not match prescribed warp target")

        w_red_ok = False
        if (
            _is_valid_esd(w_in) and float(w_in) > 2.0 + 1e-12
            and _is_valid_esd(w_uv) and _is_valid_esd(w_gr)
            and _is_valid_red_pct(w.get("uv_red_pct"))
            and _is_valid_red_pct(w.get("grid_red_pct"))
        ):
            recomp_w_uv_red = 100.0 * (float(w_in) - float(w_uv)) / (float(w_in) - 2.0)
            recomp_w_gr_red = 100.0 * (float(w_in) - float(w_gr)) / (float(w_in) - 2.0)
            w_red_ok = (
                _is_valid_red_pct(recomp_w_uv_red)
                and _is_valid_red_pct(recomp_w_gr_red)
                and recomp_w_uv_red >= 90.0
                and recomp_w_gr_red >= 90.0
                and abs(float(w["uv_red_pct"]) - recomp_w_uv_red) <= 1e-3
                and abs(float(w["grid_red_pct"]) - recomp_w_gr_red) <= 1e-3
            )

        w_ht = _valid_pos_num_list(w.get("hslim_tgt_solve_s"), expected_len=3)
        w_st = _valid_pos_num_list(w.get("slim_tgt_solve_s"), expected_len=3)
        w_spd_ok = False
        if w_ht is not None and w_st is not None:
            recomp_w_spd = _median_f(w_st) / _median_f(w_ht)
            w_spd_ok = _check_positive_ratio(w.get("matched_energy_speedup"), recomp_w_spd) and recomp_w_spd >= 1.50
        # If optional matched wall arrays are supplied on warps, enforce exact paired solve <= wall!
        if "hslim_tgt_wall_s" in w or "slim_tgt_wall_s" in w:
            w_ht_w = _valid_pos_num_list(w.get("hslim_tgt_wall_s"), expected_len=3)
            w_st_w = _valid_pos_num_list(w.get("slim_tgt_wall_s"), expected_len=3)
            if (
                w_ht is None or w_st is None or w_ht_w is None or w_st_w is None
                or any(a > b for a, b in zip(w_ht, w_ht_w))
                or any(a > b for a, b in zip(w_st, w_st_w))
            ):
                w_spd_ok = False
                inconclusive_reasons.append(f"{nm_w}: invalid optional matched-energy wall arrays or solve > wall")
        w_sc = w.get("scroll")
        w_sid = w.get("seg_id")
        w_lvl = w.get("levels_used")
        w_nt = w.get("num_tris")
        w_crop = w.get("cropped_180x180")
        w_bnt = blind_tris_by_id.get((w_sc, w_sid)) if (isinstance(w_sc, str) and isinstance(w_sid, str)) else None
        w_crop_ok = False
        if isinstance(w_crop, bool) and _is_positive_int(w_nt) and w_bnt is not None:
            exp_crop = (w_bnt > 120_000)
            if w_crop is exp_crop:
                if not w_crop:
                    w_crop_ok = (int(w_nt) == w_bnt)
                else:
                    w_crop_ok = (1 <= int(w_nt) <= min(w_bnt, 2 * 179 * 179))
        w_meta_ok = _is_valid_int_range(w_lvl, 2, 4) and w_crop_ok
        if not w_meta_ok:
            inconclusive_reasons.append(f"{nm_w}: invalid warp levels_used={w_lvl} (need 2..4), cropped_180x180={w_crop!r}, or num_tris={w_nt} (blind={w_bnt})")

        if not (w_red_ok and w_tgt_ok and flags_ok and digests_ok and fli_ok and w_spd_ok and w_meta_ok):
            warp_ok = False
            inconclusive_reasons.append(
                f"Warp {nm_w}: red_ok={w_red_ok}, tgt_ok={w_tgt_ok}, flags_ok={flags_ok}, digests_ok={digests_ok}, fli_ok={fli_ok}, spd_ok={w_spd_ok}"
            )
    checks["warps_pass"] = warp_ok

    # --- 8. SciPy direct-solve parity (deterministic picks, exact blind triangle count match, BLAS checks, recomputed speedup & delta) ---
    sp_order = [
        (sp.get("scroll"), sp.get("seg_id"))
        for sp in scipy_p
        if isinstance(sp.get("scroll"), str) and sp.get("scroll") and isinstance(sp.get("seg_id"), str) and sp.get("seg_id")
    ]
    scipy_ok = (scipy_struct_ok and len(scipy_p) == 3 and len(expected_scipy_picks) == 3 and sp_order == expected_scipy_picks)
    if not scipy_ok:
        inconclusive_reasons.append(
            f"SciPy parity must match deterministic <180k picks {expected_scipy_picks}, got {sp_order}"
        )
    for sp in scipy_p:
        sc, sid = sp.get("scroll"), sp.get("seg_id")
        nm_sp = f"scipy:{sc}/{sid}"
        r_tel_ok = _check_telemetry_block(f"{nm_sp}:rust", sp, expected_calls=3, prefix="rust_", require_pcw=True, require_nz=True)
        s_tel_ok = _check_telemetry_block(f"{nm_sp}:scipy", sp, expected_calls=3, prefix="scipy_", require_pcw=False, require_nz=True)
        s_blas = sp.get("scipy_blas_max_threads")
        s_blas_ok = _is_valid_int_range(s_blas, 1, 4)
        if not s_blas_ok:
            any_thread_violation = True
            inconclusive_reasons.append(f"{nm_sp}: scipy_blas_max_threads={s_blas} (expected strict int in 1..4)")

        tp0 = sp.get("scipy_threadpool_info")
        runs_tp = sp.get("scipy_threadpool_info_runs")
        tp0_ok, _ = _validate_pool_list(tp0, f"{nm_sp}:scipy_threadpool_info", inconclusive_reasons)
        if not tp0_ok:
            s_blas_ok = False
            any_thread_violation = True
        if not isinstance(runs_tp, list) or len(runs_tp) != 3:
            s_blas_ok = False
            any_thread_violation = True
            inconclusive_reasons.append(f"{nm_sp}: scipy_threadpool_info_runs must be a 3-element list")
        else:
            recomputed_blas_vals: list[int] = []
            for pl_i, plist in enumerate(runs_tp):
                pl_ok, bvals = _validate_pool_list(plist, f"{nm_sp}:scipy_threadpool_info_runs[{pl_i}]", inconclusive_reasons)
                if not pl_ok:
                    s_blas_ok = False
                    any_thread_violation = True
                recomputed_blas_vals.extend(bvals)
            if tp0_ok and not _strict_json_equal(tp0, runs_tp[0]):
                s_blas_ok = False
                any_thread_violation = True
                inconclusive_reasons.append(f"{nm_sp}: scipy_threadpool_info != scipy_threadpool_info_runs[0] (strict JSON type check)")
            if s_blas_ok and (not recomputed_blas_vals or max(recomputed_blas_vals) != s_blas):
                s_blas_ok = False
                any_thread_violation = True
                inconclusive_reasons.append(
                    f"{nm_sp}: scipy_blas_max_threads={s_blas} != recomputed BLAS max {max(recomputed_blas_vals) if recomputed_blas_vals else None}"
                )

        r_esd = sp.get("rust_uv_esd_mean")
        s_esd = sp.get("scipy_uv_esd_mean")
        de_ok = False
        if _is_valid_esd(r_esd) and _is_valid_esd(s_esd) and _is_finite_num(sp.get("abs_delta_esd")):
            recomp_de = abs(float(r_esd) - float(s_esd))
            de_ok = _close_num(float(sp["abs_delta_esd"]), recomp_de, rtol=1e-5, atol=1e-9) and recomp_de < 0.005

        r_runs = _valid_pos_num_list(sp.get("rust_solve_s_runs"), expected_len=3)
        s_runs = _valid_pos_num_list(sp.get("scipy_solve_s_runs"), expected_len=3)
        spd_ok = False
        if r_runs is not None and s_runs is not None:
            r_med = _median_f(r_runs)
            s_med = _median_f(s_runs)
            recomp_spd = s_med / r_med
            meds_ok = (
                _check_positive_ratio(sp.get("rust_solve_s_median"), r_med)
                and _check_positive_ratio(sp.get("scipy_solve_s_median"), s_med)
            )
            spd_ok = meds_ok and _check_positive_ratio(sp.get("median_speedup"), recomp_spd) and recomp_spd >= 3.0

        rt = sp.get("rust_num_tris")
        st = sp.get("scipy_num_tris")
        expected_nt = blind_tris_by_id.get((sc, sid)) if (isinstance(sc, str) and isinstance(sid, str)) else None
        tris_ok = (
            _is_positive_int(rt)
            and _is_positive_int(st)
            and expected_nt is not None
            and rt == st == expected_nt
            and rt < 180_000
        )
        if not (
            tris_ok
            and _is_exact_zero_int(sp.get("rust_flipped_tris"))
            and _is_exact_zero_int(sp.get("scipy_flipped_tris"))
            and de_ok
            and spd_ok
            and r_tel_ok
            and s_tel_ok
            and s_blas_ok
        ):
            scipy_ok = False
            inconclusive_reasons.append(
                f"SciPy parity {nm_sp}: tris={rt}/{st} (expected {expected_nt} < 180k), de_ok={de_ok}, spd_ok={spd_ok}, r_tel={r_tel_ok}, s_tel={s_tel_ok}, blas_ok={s_blas_ok}"
            )
    checks["scipy_parity_ge_3x"] = scipy_ok
    checks["branch_and_thread_compliance"] = (not any_branch_mismatch) and (not any_thread_violation)

    # --- 9. Scalability PHerc1667 (workload identity, paired solve<=wall clocks, unconditional full-precision target, RECOMPUTED reductions & speedup!) ---
    scale_ok = False
    if scale_1m is not None:
        id_ok = (scale_1m.get("scroll") == "PHerc1667" and scale_1m.get("seg_id") == "20260119120000")
        if not id_ok:
            inconclusive_reasons.append(f"scalability:PHerc1667: unexpected workload identity scroll={scale_1m.get('scroll')!r}, seg_id={scale_1m.get('seg_id')!r}")
        s_flags_ok = _check_target_flags(
            "scalability:PHerc1667",
            scale_1m.get("matched_energy_all_reached"),
            scale_1m.get("hslim_tgt_reached"),
            scale_1m.get("slim_tgt_reached"),
        )
        p_solves = _valid_pos_num_list(scale_1m.get("hslim_solve_s_runs"), expected_len=3)
        p_walls = _valid_pos_num_list(scale_1m.get("hslim_wall_s_runs"), expected_len=3)
        wall_ok = (
            p_solves is not None
            and p_walls is not None
            and all(a <= b for a, b in zip(p_solves, p_walls))
            and _check_positive_ratio(scale_1m.get("median_total_s"), _median_f(p_walls))
            and 0.0 < _median_f(p_walls) < 120.0
        )
        p_ht = _valid_pos_num_list(scale_1m.get("hslim_tgt_solve_s"), expected_len=3)
        p_st = _valid_pos_num_list(scale_1m.get("slim_tgt_solve_s"), expected_len=3)
        p_spd_ok = False
        if p_ht is not None and p_st is not None:
            recomp_p_spd = _median_f(p_st) / _median_f(p_ht)
            p_spd_ok = _check_positive_ratio(scale_1m.get("matched_energy_speedup"), recomp_p_spd) and recomp_p_spd >= 1.50
        # If optional matched wall arrays are supplied on PHerc1667, enforce exact paired solve <= wall!
        if "hslim_tgt_wall_s" in scale_1m or "slim_tgt_wall_s" in scale_1m:
            p_ht_w = _valid_pos_num_list(scale_1m.get("hslim_tgt_wall_s"), expected_len=3)
            p_st_w = _valid_pos_num_list(scale_1m.get("slim_tgt_wall_s"), expected_len=3)
            if (
                p_ht is None or p_st is None or p_ht_w is None or p_st_w is None
                or any(a > b for a, b in zip(p_ht, p_ht_w))
                or any(a > b for a, b in zip(p_st, p_st_w))
            ):
                p_spd_ok = False
                inconclusive_reasons.append("scalability:PHerc1667: invalid optional matched-energy wall arrays or solve > wall")

        p_in = scale_1m.get("input_esd_mean")
        p_uv = scale_1m.get("hslim_uv_esd_mean")
        p_gr = scale_1m.get("hslim_grid_esd_mean")
        p_slim_rep = scale_1m.get("slim_rep0") if isinstance(scale_1m.get("slim_rep0"), dict) else None
        p_slim_full = scale_1m.get("slim_uv_esd_mean")
        p_tgt = scale_1m.get("target_esd")
        # Unconditionally require full-precision slim_uv_esd_mean (<= 1e-9 target tol, <= 1e-6 Rust agreement; no version-label fallback!)
        p_tgt_ok = False
        if (
            _is_valid_esd(p_in)
            and _is_valid_esd(p_tgt)
            and p_slim_rep is not None
            and _is_valid_esd(p_slim_rep.get("uv_esd_mean"))
            and _is_valid_esd(p_slim_full)
        ):
            exp_p_tgt = float(p_slim_full) + 1e-4 * (float(p_in) - 2.0)
            p_tgt_ok = (
                abs(float(p_tgt) - exp_p_tgt) <= 1e-9
                and abs(float(p_slim_rep["uv_esd_mean"]) - float(p_slim_full)) <= 1e-6
            )
        p_red_ok = False
        if (
            _is_valid_esd(p_in) and float(p_in) > 2.0 + 1e-12
            and _is_valid_esd(p_uv) and _is_valid_esd(p_gr)
            and _is_valid_red_pct(scale_1m.get("uv_mean_red_pct"))
            and _is_valid_red_pct(scale_1m.get("grid_mean_red_pct"))
        ):
            recomp_p_uv = 100.0 * (float(p_in) - float(p_uv)) / (float(p_in) - 2.0)
            recomp_p_gr = 100.0 * (float(p_in) - float(p_gr)) / (float(p_in) - 2.0)
            p_red_ok = (
                _is_valid_red_pct(recomp_p_uv) and recomp_p_uv > 0.0
                and _is_valid_red_pct(recomp_p_gr) and recomp_p_gr > 0.0
                and abs(float(scale_1m["uv_mean_red_pct"]) - recomp_p_uv) <= 1e-3
                and abs(float(scale_1m["grid_mean_red_pct"]) - recomp_p_gr) <= 1e-3
            )

        scale_ok = id_ok and wall_ok and p_red_ok and p_tgt_ok and s_flags_ok and p_spd_ok
        if not scale_ok:
            inconclusive_reasons.append(
                f"PHerc1667 scalability: id_ok={id_ok}, wall_ok={wall_ok}, red_ok={p_red_ok}, tgt_ok={p_tgt_ok}, flags_ok={s_flags_ok}, spd_ok={p_spd_ok}"
            )
    checks["scalability_pherc1667_pass"] = scale_ok

    # --- 10. CT visuals (>= 3 distinct BLIND scrolls with explicit non-empty seg_id in blind pool!) ---
    ct_scrolls: set[str] = set()
    for c in ct_vis:
        if not isinstance(c, dict):
            continue
        sc = c.get("scroll")
        sid = c.get("seg_id")
        if (
            isinstance(sc, str) and sc
            and isinstance(sid, str) and sid
            and (sc, sid) in distinct_blind_ids
            and c.get("bbox_registered") is True
            and c.get("axes_explicit_zyx") is True
            and c.get("scale_bar_drawn_in") is True
            and c.get("scale_bar_drawn_out") is True
        ):
            ct_scrolls.add(sc)
    checks["ct_visuals_ge_3_scrolls"] = ct_struct_ok and (len(ct_scrolls) >= 3)
    if not checks["ct_visuals_ge_3_scrolls"]:
        inconclusive_reasons.append(f"Registered blind CT visuals with explicit seg_id and drawn 1 mm bars: {len(ct_scrolls)} distinct blind scrolls (need >= 3)")

    # --- Final verdict ---
    if fail_reasons:
        verdict = "FAIL"
        action = "NO-GO"
    elif inconclusive_reasons or not all(checks.values()):
        verdict = "INCONCLUSIVE"
        action = "NOT YET"
    else:
        verdict = "PASS"
        action = "SUBMIT"

    return {
        "verdict": verdict,
        "action": action,
        "checks": checks,
        "fail_reasons": fail_reasons,
        "inconclusive_reasons": inconclusive_reasons,
    }
