"""Python integration, parity, #2279/vc_reader conformance, FCR1/FLI1 orientation & union coverage,
mask/overwrite, pointwise post-f32 surface fidelity, strict RFC-8259 JSON/UUID/raw-bytes parity,
and strict summary/nested evidence reconciliation gate tests for flatxyz v0.3.13.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import types
import numpy as np
from PIL import Image
import pytest

from flatxyz_py.cli import default_binary_path, flatten_tifxyz_arrays, flatten_tifxyz_dir, load_tifxyz_arrays, main as cli_main
from flatxyz_py.ref_scipy_slim import (
    _exact_union_area_convex_polys,
    compute_grid_isometry_2279_independent,
    extract_trimesh_from_grid,
    measure_mesh_esd_independent,
    measure_post_f32_surface_distance,
    measure_tifxyz_esd_independent,
    read_uv_export_bin,
    scipy_slim_reference,
    verify_corresp_orientation_and_union_coverage,
    verify_multilevel_init_uv,
    verify_vc_reader_tifxyz_conformance,
    write_init_uv_bin,
)
from flatxyz_py.verdict import evaluate_v030_verdict


def _strict_parse_json(raw: str) -> dict:
    def _reject(tok: str):
        raise ValueError(f"Non-RFC-8259 JSON constant: {tok}")
    obj = json.loads(raw, parse_constant=_reject)
    assert isinstance(obj, dict)
    return obj


def _make_warped_cylinder_with_hole(h: int = 48, w: int = 48, hole: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    u = cc / w
    v = rr / h
    rad = 110.0
    arc = 240.0 * (u + 0.14 * np.sin(2.0 * np.pi * u) + 0.28 * v)
    height = 150.0 * (v + 0.08 * np.cos(2.0 * np.pi * u))
    theta = arc / rad
    x = (220.0 + rad * np.cos(theta)).astype(np.float32)
    y = (220.0 + rad * np.sin(theta)).astype(np.float32)
    z = (40.0 + height).astype(np.float32)
    if hole:
        m = (rr >= 18) & (rr <= 26) & (cc >= 20) & (cc <= 28)
        x[m] = -1.0
        y[m] = -1.0
        z[m] = -1.0
    return x, y, z


def test_hslim_matches_scipy_direct_slim_and_f32_fidelity(tmp_path: Path) -> None:
    x, y, z = _make_warped_cylinder_with_hole(44, 44, hole=True)
    ref = scipy_slim_reference(x, y, z, max_iters=25, rasterize_grid=True)
    uv_exp = tmp_path / "hslim.fuv1"
    fcr_exp = tmp_path / "hslim.fcr1"
    tr_exp = tmp_path / "hslim_trace.json"
    out_dir = tmp_path / "out_hslim"
    res = flatten_tifxyz_arrays(
        x, y, z, out_dir,
        mode="hslim", iters=25, pcg_iters=160, threads=2,
        export_uv=uv_exp, export_corresp=fcr_exp, trace_json=tr_exp,
    )

    assert res["uv_flipped_tris"] == 0
    assert res["grid_flipped_tris"] == 0
    assert res["source_chart_flipped_tris"] == 0
    assert res["max_3d_drift_vx"] < 1e-10
    assert res["num_tris"] == ref["num_tris"], "Rust and SciPy must solve identical triangle counts"

    trace = json.loads(tr_exp.read_text(encoding="utf-8"))
    assert isinstance(trace, list) and len(trace) >= 2

    uv_data = read_uv_export_bin(uv_exp)
    ind_uv = measure_mesh_esd_independent(uv_data["pos3d"], uv_data["tris"], uv_data["ux_post"], uv_data["uy_post"])
    assert ind_uv["flipped_tris"] == 0
    assert abs(ind_uv["esd_area_mean"] - ref["final_esd_mean"]) < 0.002
    assert ind_uv["esd_area_mean"] < 2.005
    assert ref["grid_stats"]["esd_area_mean"] < 2.01

    ox, oy, oz, meta = load_tifxyz_arrays(out_dir)
    ind_grid = measure_tifxyz_esd_independent(ox, oy, oz, declared_scale=meta["scale"])
    assert ind_grid["flipped_tris"] == 0
    assert ind_grid["esd_area_mean"] < 2.01
    assert meta["format"] == "tifxyz"
    assert "isometry" in meta and "flatxyz_isometry" in meta

    vcr = verify_vc_reader_tifxyz_conformance(out_dir)
    assert vcr["vc_check_scale"]["passes_project_2pct"]
    assert vcr["isometry_2279_max_diff"] < 1e-4

    cov = verify_corresp_orientation_and_union_coverage(x, y, z, ox, oy, oz, fcr_exp, res["output_step_vx"])
    assert cov["fcr_max_3d_mismatch_vx"] < 1e-6
    assert cov["source_chart_flipped_tris"] == 0
    assert cov["component_mismatch_tris"] == 0
    assert cov["normal_mismatch_tris"] == 0
    assert cov["continuity_failed_tris"] == 0
    assert cov["union_coverage_3d_area_frac"] >= 0.95

    fid = measure_post_f32_surface_distance(ox, oy, oz, uv_data["pos3d"], uv_data["tris"])
    assert fid["n_checked"] > 1000
    assert fid["n_exceed_pointwise_ulp"] == 0
    assert fid["max_pointwise_excess_vx"] <= 0.0


def test_fixed_vertex_uv_warp_multilevel_fli1_and_metadata_preservation(tmp_path: Path) -> None:
    x, y, z = _make_warped_cylinder_with_hole(72, 72, hole=False)
    m = extract_trimesh_from_grid(x, y, z)
    u0, v0 = m["ux_grid"], m["uy_grid"]
    u_span = max(float(u0.max() - u0.min()), 1.0)
    v_span = max(float(v0.max() - v0.min()), 1.0)
    un = (u0 - u0.min()) / u_span
    tan25 = np.tan(np.deg2rad(25.0))
    uw = 1.28 * u0 + 0.80 * tan25 * v0 + 0.03 * u_span * np.sin(2.0 * np.pi * un)
    vw = 0.80 * v0 + 0.03 * v_span * np.cos(2.0 * np.pi * un)
    init_stats = measure_mesh_esd_independent(m["pos3d"], m["tris"], uw, vw)
    assert init_stats["flipped_tris"] == 0
    assert init_stats["esd_area_mean"] > 2.4

    init_uv_p = write_init_uv_bin(tmp_path / "warp.uv64", uw, vw)
    uv_exp = tmp_path / "warp_out.fuv1"
    fli_exp = tmp_path / "warp_init.fli1"
    out_dir = tmp_path / "out_warp"
    res = flatten_tifxyz_arrays(
        x, y, z, out_dir,
        mode="hslim", iters=25, pcg_iters=160, threads=2,
        init_uv=init_uv_p, export_uv=uv_exp, export_level_init=fli_exp,
        source_meta={"custom_origin": "unit_test_v035"},
    )
    assert res["uv_flipped_tris"] == 0
    assert res["levels_used"] >= 2
    assert res["eligible_ml"] is True

    fli_chk = verify_multilevel_init_uv(x, y, z, uw, vw, fli_exp)
    assert fli_chk["num_levels_checked"] >= 2
    assert fli_chk["max_abs_diff"] < 1e-12

    uv_data = read_uv_export_bin(uv_exp)
    assert np.array_equal(uv_data["pos3d"], m["pos3d"])
    assert np.array_equal(uv_data["tris"], m["tris"])
    ind_uv = measure_mesh_esd_independent(uv_data["pos3d"], uv_data["tris"], uv_data["ux_post"], uv_data["uy_post"])
    assert ind_uv["flipped_tris"] == 0
    assert ind_uv["esd_area_mean"] < 2.005
    meta = _strict_parse_json((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["source_meta"]["custom_origin"] == "unit_test_v035"


def test_cli_roundtrip_mask_validation_and_overwrite_guard(tmp_path: Path) -> None:
    x, y, z = _make_warped_cylinder_with_hole(36, 48, hole=False)
    x[:, 22:25] = -1.0
    y[:, 22:25] = -1.0
    z[:, 22:25] = -1.0

    in_dir = tmp_path / "in_two_comp"
    in_dir.mkdir()
    Image.fromarray(x, mode="F").save(in_dir / "x.tif")
    Image.fromarray(y, mode="F").save(in_dir / "y.tif")
    Image.fromarray(z, mode="F").save(in_dir / "z.tif")
    Image.fromarray(np.full((10, 10), 255, dtype=np.uint8)).save(in_dir / "mask.tif")
    with pytest.raises(ValueError, match="mask.tif shape"):
        load_tifxyz_arrays(in_dir)

    mask = np.where(x >= 0, 255, 0).astype(np.uint8)
    mask[:3, :3] = 0
    Image.fromarray(mask).save(in_dir / "mask.tif")

    with pytest.raises(ValueError, match="overwrite"):
        flatten_tifxyz_dir(in_dir, in_dir, threads=2)

    out_dir = tmp_path / "out_two_comp"
    rc = cli_main([str(in_dir), str(out_dir), "--mode", "hslim", "--threads", "2"])
    assert rc == 0
    assert (out_dir / "x.tif").exists() and (out_dir / "meta.json").exists()
    meta = _strict_parse_json((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["flatxyz_isometry"]["uv_flipped_tris"] == 0
    assert meta["flatxyz_isometry"]["uv_esd_mean"] < 2.005
    assert meta["flatxyz_isometry"]["grid_esd_mean"] < 2.01

    with pytest.raises(FileExistsError, match="overwrite"):
        flatten_tifxyz_dir(in_dir, out_dir, threads=2)


def test_top_level_anisotropic_scale_and_strict_json_parity(tmp_path: Path) -> None:
    """Verify exact native CLI vs Python wrapper parity across literal, escaped, coerced,
    non-finite, non-RFC-8259 whitespace, depth-boundary (127 vs 128 arrays), argv-unsafe UUID
    (embedded NUL, lone surrogate, and 33,000-char oversized UUID), and multiline LF raw provenance.
    """
    h, w = 24, 24
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x = 10.0 + 4.0 * cc
    y = 20.0 + 8.0 * rr
    z = np.full((h, w), 10.0, dtype=np.float32)

    exe = default_binary_path()
    d127 = '{"x":' + '[' * 127 + '0' + ']' * 127 + ',"sc\\u0061le":[0.25,0.125]}\n'
    d128 = '{"x":' + '[' * 128 + '0' + ']' * 128 + ',"sc\\u0061le":[0.25,0.125]}\n'
    uuid_248 = ('{"uuid":"' + 'a' * 248 + '","scale":[0.25,0.125]}\n').encode("utf-8")
    uuid_249 = ('{"uuid":"' + 'a' * 249 + '","scale":[0.25,0.125]}\n').encode("utf-8")
    uuid_256 = ('{"uuid":"' + 'a' * 256 + '","scale":[0.25,0.125]}\n').encode("utf-8")
    uuid_e9_248b = ('{"uuid":"' + '\u00e9' * 124 + '","scale":[0.25,0.125]}\n').encode("utf-8")
    uuid_e9_250b = ('{"uuid":"' + '\u00e9' * 125 + '","scale":[0.25,0.125]}\n').encode("utf-8")
    huge_uuid = ('{"uuid":"' + 'a' * 33000 + '","scale":[0.25,0.125]}\n').encode("utf-8")

    cases = [
        ("literal_reordered", b'{"source_meta": {"scale": [0.2, 0.2]}, "scale": [0.25, 0.125], "format": "tifxyz"}\n', [4.0, 8.0], 2.0, [36, 20], True),
        ("escaped_root_key", b'{"source_meta":{"scale":[0.2,0.2]},"sc\\u0061le":[0.25,0.125]}\n', [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_embedded_nul", b'{"uuid":"a\\u0000b","sc\\u0061le":[0.25,0.125]}\n', [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_lone_surrogate", b'{"uuid":"\\ud800","sc\\u0061le":[0.25,0.125]}\n', [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_248_ascii", uuid_248, [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_249_ascii", uuid_249, [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_256_ascii", uuid_256, [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_248b_utf8", uuid_e9_248b, [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_250b_utf8", uuid_e9_250b, [4.0, 8.0], 2.0, [36, 20], True),
        ("uuid_33000_chars", huge_uuid, [4.0, 8.0], 2.0, [36, 20], True),
        ("depth_127_valid", d127.encode("utf-8"), [4.0, 8.0], 2.0, [36, 20], True),
        ("depth_128_rejected", d128.encode("utf-8"), [6.0, 6.0], 2.517361, [26, 26], False),
        ("string_scale_rejected", b'{"scale":["0.25",0.125]}\n', [6.0, 6.0], 2.517361, [26, 26], True),
        ("bool_scale_rejected", b'{"scale":[true,0.125]}\n', [6.0, 6.0], 2.517361, [26, 26], True),
        ("overflow_1e400_valid_json", b'{"scale":[1e400,0.125]}\n', [6.0, 6.0], 2.517361, [26, 26], True),
        ("bare_nan_scale_rejected", b'{"scale":[NaN,0.125]}\n', [6.0, 6.0], 2.517361, [26, 26], False),
        ("bare_inf_scale_rejected", b'{"scale":[Infinity,0.125]}\n', [6.0, 6.0], 2.517361, [26, 26], False),
        ("bare_nan_neighbor_lf", b'{\n  "n": NaN,\n  "sc\\u0061le": [0.25, 0.125]\n}\n', [6.0, 6.0], 2.517361, [26, 26], False),
        ("nbsp_prefix_rejected", '\u00a0{"source_meta":{"scale":[0.2,0.2]},"sc\\u0061le":[0.25,0.125]}\n'.encode("utf-8"), [6.0, 6.0], 2.517361, [26, 26], False),
    ]

    for label, meta_bytes, exp_step, exp_esd, exp_shape, expect_valid_sm in cases:
        in_dir = tmp_path / f"aniso_{label}"
        in_dir.mkdir()
        Image.fromarray(x, mode="F").save(in_dir / "x.tif")
        Image.fromarray(y, mode="F").save(in_dir / "y.tif")
        Image.fromarray(z, mode="F").save(in_dir / "z.tif")
        (in_dir / "meta.json").write_bytes(meta_bytes)

        out_native = tmp_path / f"out_native_{label}"
        proc = subprocess.run(
            [str(exe), str(in_dir), str(out_native), "--mode", "slim", "--iters", "0", "--no-align-z"],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Native CLI failed on {label}: {proc.stderr}"
        rep_native = _strict_parse_json(proc.stdout.strip().splitlines()[-1])

        out_py = tmp_path / f"out_py_{label}"
        rep_py = flatten_tifxyz_dir(in_dir, out_py, mode="slim", iters=0, align_z=False)

        parsed_native = _strict_parse_json((out_native / "meta.json").read_text(encoding="utf-8"))
        parsed_py = _strict_parse_json((out_py / "meta.json").read_text(encoding="utf-8"))
        for route, rep, parsed_out in (("native", rep_native, parsed_native), ("python", rep_py, parsed_py)):
            assert rep["input_step_uv"] == pytest.approx(exp_step, abs=1e-4), f"{label}/{route}: {rep['input_step_uv']}"
            assert rep["input_esd_mean"] == pytest.approx(exp_esd, abs=1e-5), f"{label}/{route}: {rep['input_esd_mean']}"
            assert rep["out_shape"] == exp_shape, f"{label}/{route}: {rep['out_shape']}"
            if expect_valid_sm:
                assert "source_meta" in parsed_out, f"{label}/{route}: expected source_meta"
            else:
                assert "source_meta_invalid_raw" in parsed_out, f"{label}/{route}: expected source_meta_invalid_raw"
        if not expect_valid_sm:
            assert parsed_py["source_meta_invalid_raw"] == parsed_native["source_meta_invalid_raw"]
            assert "\r\n" not in parsed_py["source_meta_invalid_raw"]
        if label == "uuid_248_ascii":
            assert parsed_py["uuid"] == "a" * 248 + "_flatxyz"
        if label in ("uuid_249_ascii", "uuid_256_ascii", "uuid_250b_utf8", "uuid_33000_chars"):
            assert parsed_py["uuid"] == f"{in_dir.name}_flatxyz"
        if label == "uuid_248b_utf8":
            assert parsed_py["uuid"] == "\u00e9" * 124 + "_flatxyz"
        if label == "uuid_33000_chars":
            assert parsed_py["source_meta"]["uuid"] == "a" * 33000

    out_arr = tmp_path / "out_arr_nan"
    flatten_tifxyz_arrays(x, y, z, out_arr, mode="slim", iters=0, align_z=False, source_meta={"bad": float("nan")})
    parsed_arr = _strict_parse_json((out_arr / "meta.json").read_text(encoding="utf-8"))
    assert "source_meta_invalid_raw" in parsed_arr

    # Also test completed-candidate fallback when BOTH metadata UUID and directory name exceed 248 UTF-8 bytes
    from flatxyz_py.cli import _pick_default_uuid
    assert _pick_default_uuid("a" * 300, "d" * 250) == "flatxyz_flatxyz"
    assert _pick_default_uuid("\u00e9" * 125, "\u00e9" * 125) == "flatxyz_flatxyz"


def test_issue_2279_three_fixtures_independent_parity() -> None:
    h, w = 5, 5
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    x1 = 10.0 + cc * 10.0
    y1 = 10.0 + rr * 10.0
    z1 = np.full((h, w), 50.0, dtype=np.float32)
    r1 = compute_grid_isometry_2279_independent(x1, y1, z1, scale=(0.1, 0.1), voxel_um=7.91)
    i1 = r1["isometry"]
    assert r1["valid_complete_quads"] == 16 and r1["area_vx2"] == pytest.approx(1600.0, abs=1e-9)
    assert i1["edges"] == 40
    assert i1["within_10pct"] == pytest.approx(1.0, abs=1e-12)
    assert i1["within_25pct"] == pytest.approx(1.0, abs=1e-12)
    assert i1["median_abs_log_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert i1["area_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert i1["angle_deg"] == pytest.approx([90.0, 90.0, 90.0], abs=1e-6)
    assert i1["stretched_nodes"] == 0
    assert i1["stretched_area_vx2"] == pytest.approx(0.0, abs=1e-12)
    assert i1["stretched_area_mm2"] == pytest.approx(0.0, abs=1e-12)
    assert i1["l2_mean"] == pytest.approx(1.0, abs=1e-12)
    assert i1["l2_median"] == pytest.approx(1.0, abs=1e-12)
    assert i1["linf"] == pytest.approx(1.0, abs=1e-12)
    assert i1["area_error"] == pytest.approx(0.0, abs=1e-12)

    x2 = 10.0 + cc * 13.0
    r2 = compute_grid_isometry_2279_independent(x2, y1, z1, scale=(0.1, 0.1), voxel_um=7.91)
    i2 = r2["isometry"]
    assert r2["valid_complete_quads"] == 16 and r2["area_vx2"] == pytest.approx(2080.0, abs=1e-9)
    assert i2["edges"] == 40
    assert i2["within_10pct"] == pytest.approx(0.5, abs=1e-12)
    assert i2["within_25pct"] == pytest.approx(0.5, abs=1e-12)
    assert i2["median_abs_log_ratio"] == pytest.approx(0.5 * math.log(1.3), abs=1e-6)
    assert i2["area_ratio"] == pytest.approx(1.3, abs=1e-6)
    assert i2["angle_deg"] == pytest.approx([90.0, 90.0, 90.0], abs=1e-6)
    assert i2["stretched_nodes"] == 0
    assert i2["stretched_area_vx2"] == pytest.approx(0.0, abs=1e-12)
    assert i2["stretched_area_mm2"] == pytest.approx(0.0, abs=1e-12)
    assert i2["l2_mean"] == pytest.approx(math.sqrt(0.5 * (1.3 * 1.3 + 1.0)), abs=1e-6)
    assert i2["l2_median"] == pytest.approx(0.5 * (1.3 * 1.3 + 1.0), abs=1e-6)
    assert i2["linf"] == pytest.approx(1.3, abs=1e-6)
    assert i2["area_error"] == pytest.approx(0.0, abs=1e-12)

    x3, y3, z3 = x1.copy(), y1.copy(), z1.copy()
    x3[2, 2] = y3[2, 2] = z3[2, 2] = -1.0
    r3 = compute_grid_isometry_2279_independent(x3, y3, z3, scale=(0.1, 0.1), voxel_um=7.91)
    i3 = r3["isometry"]
    assert i3["edges"] == 36
    assert r3["valid_complete_quads"] == 12 and r3["area_vx2"] == pytest.approx(1200.0, abs=1e-9)
    assert i3["within_10pct"] == pytest.approx(1.0, abs=1e-12)
    assert i3["within_25pct"] == pytest.approx(1.0, abs=1e-12)
    assert i3["median_abs_log_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert i3["area_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert i3["angle_deg"] == pytest.approx([90.0, 90.0, 90.0], abs=1e-6)
    assert i3["stretched_nodes"] == 0
    assert i3["stretched_area_vx2"] == pytest.approx(0.0, abs=1e-12)
    assert i3["stretched_area_mm2"] == pytest.approx(0.0, abs=1e-12)
    assert i3["l2_mean"] == pytest.approx(1.0, abs=1e-12)
    assert i3["l2_median"] == pytest.approx(1.0, abs=1e-12)
    assert i3["linf"] == pytest.approx(1.0, abs=1e-12)
    assert i3["area_error"] == pytest.approx(0.0, abs=1e-12)


def test_exact_union_coverage_no_double_counting() -> None:
    p1 = [(0.0, 0.0), (0.6, 0.0), (0.6, 0.6), (0.0, 0.6)]
    p2 = [(0.4, 0.0), (1.0, 0.0), (1.0, 0.6), (0.4, 0.6)]
    assert _exact_union_area_convex_polys([p1, p2]) == pytest.approx(0.60, abs=1e-12)
    t = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    assert _exact_union_area_convex_polys([t, t]) == pytest.approx(0.50, abs=1e-12)


def _make_ledger(n: int, pcw: int | None, aff: int, nz: int, avg: float) -> list[dict]:
    return [
        {
            "telemetry_polls": 5,
            "observation_valid": True,
            "cap_compliant": True,
            "peak_compute_workers": pcw,
            "verified_cpu_affinity_cores": aff,
            "nonzero_cpu_threads": nz,
            "avg_concurrent_cpu_cores": avg,
            "failure_reason": None,
        }
        for _ in range(n)
    ]


def _synthetic_passing_report() -> dict:
    blind = []
    locked = []
    for i in range(12):
        ml = i < 8
        n_calls = 18 if ml else 30
        in_m = 2.100
        hs_m = 2.015
        sl_m = 2.016 if ml else hs_m
        gr_m = 2.018
        uv_red = 100.0 * (in_m - hs_m) / (in_m - 2.0)   # 85.0%
        gr_red = 100.0 * (in_m - gr_m) / (in_m - 2.0)   # 82.0%
        scroll = f"PHerc9{i:03d}"
        seg_id = f"seg_{i}"
        locked.append({"scroll": scroll, "seg_id": seg_id})
        ord_reps = 3 if ml else 9
        timings = {
            "hslim_solve_s": [1.0] * ord_reps,
            "slim_solve_s": [2.0] * ord_reps if ml else [1.0] * ord_reps,
            "arap_solve_s": [1.0] * 3,
            "hslim_wall_s": [1.2] * ord_reps,
            "slim_wall_s": [2.3] * ord_reps if ml else [1.2] * ord_reps,
            "arap_wall_s": [1.2] * 3,
            "hslim_tgt_solve_s": [1.0, 1.0, 1.0],
            "slim_tgt_solve_s": [2.1, 2.1, 2.1] if ml else [1.0, 1.0, 1.0],
            "hslim_tgt_wall_s": [1.2, 1.2, 1.2],
            "slim_tgt_wall_s": [2.4, 2.4, 2.4] if ml else [1.2, 1.2, 1.2],
            "hslim_tgt_reached": [True, True, True],
            "slim_tgt_reached": [True, True, True],
        }
        hs_uv_dict = {
            "esd_area_mean": hs_m, "esd_median": 2.002, "esd_p95": 2.040, "esd_p99": 2.050,
            "flipped_tris": 0, "min_det": 0.5, "num_tris": 40000,
        }
        sl_uv_dict = (
            {
                "esd_area_mean": sl_m, "esd_median": 2.003, "esd_p95": 2.042, "esd_p99": 2.055,
                "flipped_tris": 0, "min_det": 0.45, "num_tris": 40000,
            }
            if ml
            else copy.deepcopy(hs_uv_dict)
        )
        blind.append({
            "scroll": scroll,
            "seg_id": seg_id,
            "num_tris": 40000,
            "output_step_vx": 2.0,
            "eligible_ml": ml,
            "levels_used": 3 if ml else 1,
            "single_level_fuv1_byte_identical": None if ml else True,
            "telemetry_valid": True,
            "nonzero_cpu_threads": 4,
            "max_observed_threads": 7,
            "peak_compute_workers": 4,
            "verified_cpu_affinity_cores": 4,
            "max_avg_concurrent_cpu_cores": 2.4,
            "telemetry_calls": _make_ledger(n_calls, 4, 4, 4, 2.4),
            "uv_flipped_tris": 0,
            "grid_flipped_tris": 0,
            "source_chart_flipped_tris": 0,
            "component_mismatch_tris": 0,
            "normal_mismatch_tris": 0,
            "continuity_failed_tris": 0,
            "max_pointwise_excess_vx": -1e-5,
            "n_exceed_pointwise_ulp": 0,
            "max_3d_drift_vx": 1e-12,
            "union_coverage_3d_area_frac": 0.985,
            "vc_reader_ok": True,
            "corresp_check": {
                "n_out_tris_checked": 40000,
                "fcr_max_3d_mismatch_vx": 0.0,
                "source_chart_flipped_tris": 0,
                "component_mismatch_tris": 0,
                "normal_mismatch_tris": 0,
                "continuity_failed_tris": 0,
                "min_det_src": 0.5,
                "union_coverage_3d_area_frac": 0.985,
            },
            "f32_fidelity": {
                "n_checked": 20500,
                "n_total_valid": 20500,
                "max_dist_vx": 0.00040,
                "mean_dist_vx": 0.00010,
                "p99_dist_vx": 0.00030,
                "f32_ulp_euclid_bound_vx": 0.00050,
                "n_exceed_pointwise_ulp": 0,
                "max_pointwise_excess_vx": -1e-5,
            },
            "vc_reader": {
                "bbox_err_vx": 1e-5,
                "vc_check_scale": {
                    "step_u_expected": 2.0,
                    "step_v_expected": 2.0,
                    "step_u_measured_upper_median": 2.002,
                    "step_v_measured_upper_median": 2.004,
                    "dev_u": 0.001,
                    "dev_v": 0.002,
                    "max_abs_dev": 0.002,
                    "passes_project_2pct": True,
                    "passes_vc_reader_5pct": True,
                },
                "isometry_2279": {"version": 1, "step_vx": [2.0, 2.0], "edges": 40000},
                "isometry_2279_max_diff": 1e-7,
            },
            "rust_rep0_hslim": {
                "version": "0.3.13",
                "method": "HierarchicalSlim",
                "num_tris": 40000,
                "out_shape": [145, 145],
                "out_valid_cells": 20500,
                "out_tris": 40000,
                "output_step_vx": 2.0,
                "uv_esd_mean": hs_m,
                "grid_esd_mean": gr_m,
                "uv_min_det": 0.5,
                "max_3d_drift_vx": 1e-12,
                "mean_3d_drift_vx": 1e-13,
                "uv_flipped_tris": 0,
                "grid_flipped_tris": 0,
                "source_chart_flipped_tris": 0,
                "levels_used": 3 if ml else 1,
                "eligible_ml": ml,
                "peak_compute_workers": 4,
            },
            "input_uv": {"esd_area_mean": in_m, "esd_median": 2.040, "esd_p95": 2.200, "esd_p99": 2.400, "num_tris": 40000, "flipped_tris": 0, "min_det": 0.4},
            "hslim_uv": hs_uv_dict,
            "slim_uv": sl_uv_dict,
            "arap_uv": {"esd_area_mean": 2.040, "esd_median": 2.004, "esd_p95": 2.080, "esd_p99": 2.120, "flipped_tris": 0, "min_det": 0.4, "num_tris": 40000},
            "hslim_grid": {"esd_area_mean": gr_m, "esd_median": 2.002, "esd_p95": 2.044, "esd_p99": 2.055, "step_vx": 2.0, "flipped_tris": 0, "min_det": 0.5, "num_tris": 40000, "num_valid_cells": 20500},
            "uv_mean_red_pct": uv_red,
            "grid_mean_red_pct": gr_red,
            "uv_p95_red_pct": 80.0,
            "grid_p95_red_pct": 78.0,
            "hslim_uv_mean": hs_m,
            "slim_uv_mean": sl_m,
            "arap_uv_mean": 2.040,
            "hslim_uv_p99": 2.050,
            "arap_uv_p99": 2.120,
            "target_esd": sl_m + 1e-4 * (in_m - 2.0),
            "matched_energy_all_reached": True,
            "matched_energy_speedup": 2.1 if ml else 1.0,
            "matched_energy_wall_speedup": 2.0 if ml else 1.0,
            "single_level_solve_ratio": 1.00,
            "single_level_wall_ratio": 1.00,
            "timings": timings,
        })
    dig = "a" * 64
    return {
        "version": "0.3.13",
        "solver_defaults": {"iters": 20, "pcg_iters": 80, "pcg_tol": 0.05, "rel_tol": 0.001, "threads": 4, "levels": 4},
        "locked_blind_inputs": locked,
        "blind_segments": blind,
        "warps": [
            {
                "scroll": f"PHerc900{k}", "seg_id": f"seg_{k}",
                "cropped_180x180": False,
                "num_tris": 40000, "levels_used": 3,
                "uv_flipped_tris": 0, "source_chart_flipped_tris": 0,
                "component_mismatch_tris": 0, "normal_mismatch_tris": 0, "continuity_failed_tris": 0,
                "max_pointwise_excess_vx": -1e-5, "n_exceed_pointwise_ulp": 0, "max_3d_drift_vx": 1e-12,
                "union_coverage_3d_area_frac": 0.99, "vc_reader_ok": True,
                "canonical_geom_digest_before": dig,
                "canonical_geom_digest_after_hslim": dig,
                "canonical_geom_digest_after_slim": dig,
                "canonical_geom_equal": True, "level_init_verified": True, "level_init_max_abs_diff": 0.0,
                "warped_init_esd": 3.000, "hslim_uv_esd": 2.015, "slim_uv_esd": 2.016, "hslim_grid_esd": 2.025,
                "target_esd": 2.016 + 1e-4 * (3.000 - 2.0),
                "uv_red_pct": 98.5, "grid_red_pct": 97.5,
                "hslim_tgt_solve_s": [1.0, 1.0, 1.0], "slim_tgt_solve_s": [2.4, 2.4, 2.4],
                "hslim_tgt_reached": [True, True, True], "slim_tgt_reached": [True, True, True],
                "matched_energy_all_reached": True, "matched_energy_speedup": 2.4,
                "telemetry_valid": True,
                "peak_compute_workers": 4, "verified_cpu_affinity_cores": 4,
                "nonzero_cpu_threads": 4, "max_avg_concurrent_cpu_cores": 1.4,
                "telemetry_calls": _make_ledger(8, 4, 4, 4, 1.4),
            }
            for k in range(3)
        ],
        "scipy_parity": [
            {
                "scroll": f"PHerc900{k}", "seg_id": f"seg_{k}",
                "rust_num_tris": 40000, "scipy_num_tris": 40000,
                "rust_flipped_tris": 0, "scipy_flipped_tris": 0,
                "rust_uv_esd_mean": 2.0150, "scipy_uv_esd_mean": 2.0154,
                "abs_delta_esd": 0.0004,
                "rust_solve_s_runs": [1.0, 1.0, 1.0], "rust_solve_s_median": 1.0,
                "scipy_solve_s_runs": [12.5, 12.5, 12.5], "scipy_solve_s_median": 12.5,
                "median_speedup": 12.5,
                "rust_telemetry_valid": True,
                "rust_peak_compute_workers": 4, "rust_verified_cpu_affinity_cores": 4,
                "rust_nonzero_cpu_threads": 4, "rust_max_avg_concurrent_cpu_cores": 1.3,
                "rust_telemetry_calls": _make_ledger(3, 4, 4, 4, 1.3),
                "scipy_telemetry_valid": True,
                "scipy_blas_max_threads": 4, "scipy_verified_cpu_affinity_cores": 4,
                "scipy_nonzero_cpu_threads": 2, "scipy_max_avg_concurrent_cpu_cores": 1.2,
                "scipy_telemetry_calls": _make_ledger(3, None, 4, 2, 1.2),
                "scipy_threadpool_info": [{"user_api": "blas", "num_threads": 4}],
                "scipy_threadpool_info_runs": [
                    [{"user_api": "blas", "num_threads": 4}],
                    [{"user_api": "blas", "num_threads": 4}],
                    [{"user_api": "blas", "num_threads": 4}],
                ],
            }
            for k in range(3)
        ],
        "scalability_pherc1667": {
            "scroll": "PHerc1667",
            "seg_id": "20260119120000",
            "num_complete_quads": 1159754,
            "num_tris": 2320250,
            "uv_flipped_tris": 0, "grid_flipped_tris": 0, "source_chart_flipped_tris": 0,
            "component_mismatch_tris": 0, "normal_mismatch_tris": 0, "continuity_failed_tris": 0,
            "max_pointwise_excess_vx": -1e-5, "n_exceed_pointwise_ulp": 0, "max_3d_drift_vx": 1e-12,
            "union_coverage_3d_area_frac": 0.99, "vc_reader_ok": True,
            "f32_fidelity_sampled_25k": {
                "n_checked": 25000, "n_total_valid": 1134345,
                "max_dist_vx": 0.00090, "mean_dist_vx": 0.00011, "p99_dist_vx": 0.00059,
                "f32_ulp_euclid_bound_vx": 0.00103,
                "n_exceed_pointwise_ulp": 0, "max_pointwise_excess_vx": -1e-5,
            },
            "vc_reader": {
                "bbox_err_vx": 4e-5,
                "vc_check_scale": {
                    "step_u_expected": 20.0, "step_v_expected": 20.0,
                    "step_u_measured_upper_median": 19.98, "step_v_measured_upper_median": 19.99,
                    "dev_u": -0.001, "dev_v": -0.0005, "max_abs_dev": 0.001,
                    "passes_project_2pct": True, "passes_vc_reader_5pct": True,
                },
                "isometry_2279": {"version": 1, "step_vx": [20.0, 20.0], "edges": 2200000},
                "isometry_2279_max_diff": 5e-7,
            },
            "input_esd_mean": 2.100, "hslim_uv_esd_mean": 2.005, "slim_uv_esd_mean": 2.006, "hslim_grid_esd_mean": 2.006,
            "target_esd": 2.006 + 1e-4 * (2.100 - 2.0),
            "slim_rep0": {
                "version": "0.3.13", "method": "SingleScaleSlim", "levels_used": 1,
                "uv_esd_mean": 2.006, "uv_flipped_tris": 0, "grid_flipped_tris": 0,
                "source_chart_flipped_tris": 0, "uv_min_det": 0.08,
                "num_tris": 2320250, "out_shape": [1464, 1228], "out_tris": 2285262, "out_valid_cells": 1145962,
                "max_3d_drift_vx": 1e-12, "mean_3d_drift_vx": 1e-13,
                "peak_compute_workers": 4,
            },
            "hslim_solve_s_runs": [10.0, 10.2, 10.5],
            "hslim_wall_s_runs": [14.0, 14.2, 14.5], "median_total_s": 14.2,
            "uv_mean_red_pct": 95.0, "grid_mean_red_pct": 94.0,
            "hslim_tgt_solve_s": [1.0, 1.0, 1.0], "slim_tgt_solve_s": [2.8, 2.8, 2.8],
            "hslim_tgt_reached": [True, True, True], "slim_tgt_reached": [True, True, True],
            "matched_energy_all_reached": True, "matched_energy_speedup": 2.8,
            "telemetry_valid": True,
            "peak_compute_workers": 4, "verified_cpu_affinity_cores": 4,
            "nonzero_cpu_threads": 4, "max_avg_concurrent_cpu_cores": 2.1,
            "telemetry_calls": _make_ledger(10, 4, 4, 4, 2.1),
        },
        "bootstrap_cis": {
            k: {"segment_ci95": [0.01, 0.50], "scroll_cluster_ci95": [0.01, 0.50]}
            for k in ("uv_mean_red_pct", "grid_mean_red_pct", "uv_p95_red_pct", "grid_p95_red_pct", "arap_uv_mean_diff")
        },
        "ct_visuals": [
            {"scroll": f"PHerc900{k}", "seg_id": f"seg_{k}", "bbox_registered": True, "axes_explicit_zyx": True, "scale_bar_drawn_in": True, "scale_bar_drawn_out": True}
            for k in range(3)
        ],
    }


def test_verdict_evaluator_all_branches_and_structural_controls() -> None:
    """Exercise PASS, FAIL, INCONCLUSIVE, strict-type BLAS equality, failure_reason rejection,
    single-level FUV1 byte equality, recomputed timings/deltas/reductions, physical bounds,
    lock-ordered deterministic picks, and warp digest/FLI1 check flags.
    """
    base = _synthetic_passing_report()
    res_pass = evaluate_v030_verdict(base)
    assert res_pass["verdict"] == "PASS" and res_pass["action"] == "SUBMIT"

    for mutate in [
        lambda r: r["blind_segments"][0].__setitem__("source_chart_flipped_tris", 1),
        lambda r: r["blind_segments"][0].__setitem__("normal_mismatch_tris", 1),
        lambda r: r["blind_segments"][3].__setitem__("max_pointwise_excess_vx", 2e-6),
        lambda r: r["blind_segments"][2].__setitem__("union_coverage_3d_area_frac", 0.84),
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("flipped_tris", 1),
        lambda r: r["blind_segments"][0]["slim_uv"].update({"flipped_tris": 1, "min_det": -0.1}),
        lambda r: r["blind_segments"][0]["arap_uv"].update({"flipped_tris": 1, "min_det": -0.1}),
    ]:
        r = copy.deepcopy(base); mutate(r)
        assert evaluate_v030_verdict(r)["verdict"] == "FAIL"

    r_arap = copy.deepcopy(base)
    for i in range(5):
        r_arap["blind_segments"][i]["hslim_uv_mean"] = 2.050
        r_arap["blind_segments"][i]["hslim_uv"]["esd_area_mean"] = 2.050
    assert evaluate_v030_verdict(r_arap)["verdict"] == "FAIL"
    # Mean-only hard FAIL must not be masked by null unrelated P99 / P95!
    r_arap_nullp99 = copy.deepcopy(r_arap)
    r_arap_nullp99["blind_segments"][0]["arap_uv"]["esd_p99"] = None
    assert evaluate_v030_verdict(r_arap_nullp99)["verdict"] == "FAIL"
    r_grid_fail = copy.deepcopy(base)
    for s in r_grid_fail["blind_segments"]:
        s["hslim_grid"]["esd_area_mean"] = s["input_uv"]["esd_area_mean"]
    r_grid_fail["blind_segments"][0]["hslim_grid"]["esd_p95"] = None
    assert evaluate_v030_verdict(r_grid_fail)["verdict"] == "FAIL"

    # Build 600-deep nested list for iterative exact-type comparison regression (no RecursionError!)
    deep600: object = 0
    for _ in range(600):
        deep600 = [deep600]

    # Exhaustive structural INCONCLUSIVE controls (every Codex v3.3 through v3.12 reproducer!)
    inconclusive_mutations = [
        # v3.12 §1A: src/rasterize.rs exact limits (3..65,536 per side, <= 100,000,000 cells, n_total_valid <= 100,000,000)
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("out_shape", [65537, 1000]),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("out_shape", [1000, 65537]),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("out_shape", [10000, 10001]),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("out_shape", [32767, 32769]),
        lambda r: r["scalability_pherc1667"]["f32_fidelity_sampled_25k"].__setitem__("n_total_valid", 100_000_001),
        # v3.12 §1B: 600-deep paired JSON structures must return INCONCLUSIVE without RecursionError!
        lambda r: (
            (lambda s: (s["hslim_uv"].__setitem__("esd_p99", deep600), s["slim_uv"].__setitem__("esd_p99", deep600)))(
                next(x for x in r["blind_segments"] if not x["eligible_ml"])
            )
        ),
        lambda r: (
            r["scipy_parity"][0]["scipy_threadpool_info"][0].__setitem__("version", deep600),
            r["scipy_parity"][0]["scipy_threadpool_info_runs"][0][0].__setitem__("version", deep600),
        ),
        # v3.12 §1C: optional input_uv / hslim_grid esd_median & esd_p99 rejected uniformly
        lambda r: r["blind_segments"][0]["input_uv"].__setitem__("esd_median", 10**400),
        lambda r: r["blind_segments"][0]["input_uv"].__setitem__("esd_p99", None),
        lambda r: r["blind_segments"][0]["hslim_grid"].__setitem__("esd_median", []),
        lambda r: r["blind_segments"][0]["hslim_grid"].__setitem__("esd_p99", 10**400),
        # v3.11 §1A: malformed nested hslim_uv.esd_p99 (must return INCONCLUSIVE without raising!)
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("esd_p99", None),
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("esd_p99", []),
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("esd_p99", {}),
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("esd_p99", "bad"),
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("esd_p99", 10**400),
        # v3.11 §1B: oversized 10**400 dimensions/counters across both axes, both exports, polls, and sample totals
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"]["out_shape"].__setitem__(0, 10**400),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"]["out_shape"].__setitem__(1, 10**400),
        lambda r: r["scalability_pherc1667"]["slim_rep0"]["out_shape"].__setitem__(0, 10**400),
        lambda r: r["scalability_pherc1667"]["slim_rep0"]["out_shape"].__setitem__(1, 10**400),
        lambda r: r["blind_segments"][0]["telemetry_calls"][0].__setitem__("telemetry_polls", 10**400),
        lambda r: r["scalability_pherc1667"]["f32_fidelity_sampled_25k"].__setitem__("n_total_valid", 10**400),
        # v3.11 §1C: exact raw integer clock comparison (2**53 + 1 > 2**53 must withhold!)
        lambda r: r["scalability_pherc1667"].update({"hslim_solve_s_runs": [1, 1, 2**53 + 1], "hslim_wall_s_runs": [2, 2, 2**53], "median_total_s": 2}),
        lambda r: (
            r["blind_segments"][0]["timings"].update({"hslim_tgt_solve_s": [1, 1, 2**53 + 1], "hslim_tgt_wall_s": [2, 2, 2**53]}),
            r["blind_segments"][0].update({"matched_energy_speedup": 2.1, "matched_energy_wall_speedup": 1.2}),
        ),
        # v3.11 §1D: duplicate drift equality, exact float solver_defaults, optional warp/PHerc1667 matched wall contradictions, malformed hard counters -> INCONCLUSIVE, truncated/empty blind -> INCONCLUSIVE with 17 keys
        lambda r: (r["blind_segments"][0].__setitem__("max_3d_drift_vx", 0.0), r["blind_segments"][0]["rust_rep0_hslim"].update({"max_3d_drift_vx": 5e-16, "mean_3d_drift_vx": 5e-16})),
        lambda r: r["solver_defaults"].__setitem__("pcg_tol", 0.05 + 5e-13),
        lambda r: r["warps"][0].update({"hslim_tgt_wall_s": [0.5]*3, "slim_tgt_wall_s": [0.5]*3}),
        lambda r: r["scalability_pherc1667"].update({"hslim_tgt_wall_s": [0.5]*3, "slim_tgt_wall_s": [0.5]*3}),
        lambda r: r["blind_segments"][0].__setitem__("normal_mismatch_tris", None),
        lambda r: r["blind_segments"][0].__setitem__("uv_flipped_tris", []),
        lambda r: r.__setitem__("blind_segments", r["blind_segments"][:7]),
        lambda r: r.__setitem__("blind_segments", []),
        # v3.10 §1A: PHerc1667 solve>wall (130s vs 119s), wrong PHerc1667 identity, single-level ordinary solve>wall (1.0s vs 0.9s)
        lambda r: r["scalability_pherc1667"].update({"hslim_solve_s_runs": [130.0]*3, "hslim_wall_s_runs": [119.0]*3, "median_total_s": 119.0}),
        lambda r: r["scalability_pherc1667"].pop("hslim_solve_s_runs"),
        lambda r: r["scalability_pherc1667"].__setitem__("scroll", "PHerc9999"),
        lambda r: r["scalability_pherc1667"].__setitem__("seg_id", "wrong_seg"),
        lambda r: (
            (lambda sl: (
                sl["timings"].update({"hslim_solve_s": [1.0]*9, "slim_solve_s": [1.0]*9, "hslim_wall_s": [0.9]*9, "slim_wall_s": [1.1]*9}),
                sl.update({"single_level_solve_ratio": 1.0, "single_level_wall_ratio": 0.9/1.1}),
            ))(next(s for s in r["blind_segments"] if not s["eligible_ml"]))
        ),
        # v3.10 §1B: warp num_tris=1 (uncropped), warp num_tris=39999, warp levels=5, blind levels=5, blind rust levels=3.0 or True, 1x1 out_shape
        lambda r: r["warps"][0].__setitem__("num_tris", 1),
        lambda r: r["warps"][0].__setitem__("num_tris", 39999),
        lambda r: r["warps"][0].__setitem__("cropped_180x180", True),
        lambda r: r["warps"][0].__setitem__("levels_used", 5),
        lambda r: (r["blind_segments"][0].__setitem__("levels_used", 5), r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("levels_used", 5)),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("levels_used", 3.0),
        lambda r: next(s for s in r["blind_segments"] if not s["eligible_ml"])["rust_rep0_hslim"].__setitem__("levels_used", True),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("out_shape", [1, 1]),
        lambda r: r["solver_defaults"].__setitem__("threads", 8),
        # v3.10 §1C: downgrading all 14 version labels to 0.3.1 cannot bypass full-precision slim_uv_esd_mean
        lambda r: (
            r.__setitem__("version", "0.3.1"),
            r["scalability_pherc1667"]["slim_rep0"].__setitem__("version", "0.3.1"),
            [b["rust_rep0_hslim"].__setitem__("version", "0.3.1") for b in r["blind_segments"]],
            r["scalability_pherc1667"].pop("slim_uv_esd_mean"),
            r["scalability_pherc1667"].__setitem__("target_esd", r["scalability_pherc1667"]["slim_rep0"]["uv_esd_mean"] + 1e-4*(r["scalability_pherc1667"]["input_esd_mean"] - 2.0) + 5e-7),
        ),
        # v3.10 §1D: zero-slack drift (mean > max, mean == 1e-9), zero-slack matched solve>wall (+5e-10), zero/-1e-10 speedup on 1e12 wall
        lambda r: r["scalability_pherc1667"]["slim_rep0"].update({"max_3d_drift_vx": math.nextafter(1e-9, 0.0), "mean_3d_drift_vx": 1e-9}),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].update({"max_3d_drift_vx": 0.0, "mean_3d_drift_vx": 5e-16}),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].update({"max_3d_drift_vx": 0.0, "mean_3d_drift_vx": 5e-16}),
        lambda r: (
            r["blind_segments"][0]["timings"].__setitem__("hslim_tgt_wall_s", [1.0 - 5e-10]*3),
            r["blind_segments"][0].__setitem__("matched_energy_wall_speedup", 2.4 / (1.0 - 5e-10)),
        ),
        lambda r: (
            r["blind_segments"][0]["timings"].__setitem__("hslim_tgt_wall_s", [1e12]*3),
            r["blind_segments"][0].__setitem__("matched_energy_wall_speedup", -1e-10),
        ),
        # v3.10 §2 crash-free malformed JSON: 10**400 int overflow, list seg_id, null rows, array scalability
        lambda r: r["scalability_pherc1667"].__setitem__("slim_uv_esd_mean", 10**400),
        lambda r: r["blind_segments"][0]["timings"].__setitem__("hslim_tgt_wall_s", [10**400, 1.2, 1.2]),
        lambda r: r["warps"][0].__setitem__("seg_id", ["bad"]),
        lambda r: r["warps"].__setitem__(0, None),
        lambda r: r["blind_segments"].__setitem__(0, None),
        lambda r: r.__setitem__("scalability_pherc1667", []),
        # v3.9 §1A: PHerc1667 slim_rep0 wrong method, wrong levels_used, grid/source flips, drift, output counts
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("method", "Arap"),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].update({"method": "HierarchicalSlim", "levels_used": 3}),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("levels_used", 3),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("levels_used", True),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("grid_flipped_tris", 1),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("source_chart_flipped_tris", 1),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("out_tris", 0),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("max_3d_drift_vx", 0.05),
        # v3.9 §1B: deleting or nulling slim_uv_esd_mean on v0.3.10 report (with +5e-7 target or clean target, or partial version downgrade)
        lambda r: (r["scalability_pherc1667"].__setitem__("target_esd", r["scalability_pherc1667"]["target_esd"] + 5e-7), r["scalability_pherc1667"].pop("slim_uv_esd_mean")),
        lambda r: (r["scalability_pherc1667"].__setitem__("target_esd", r["scalability_pherc1667"]["target_esd"] + 5e-7), r["scalability_pherc1667"].__setitem__("slim_uv_esd_mean", None)),
        lambda r: (r.__setitem__("version", "0.3.1"), r["scalability_pherc1667"].__setitem__("target_esd", r["scalability_pherc1667"]["target_esd"] + 5e-7), r["scalability_pherc1667"].pop("slim_uv_esd_mean")),
        # v3.9 §2 polish: deleting BOTH wall timing arrays, tightened rust_rep0_hslim checks + call-0 workers, Euler F <= 2V-5, PHerc1667 quads/tris
        lambda r: (r["blind_segments"][0]["timings"].pop("hslim_tgt_wall_s"), r["blind_segments"][0]["timings"].pop("slim_tgt_wall_s"), r["blind_segments"][0].__setitem__("matched_energy_wall_speedup", 99.0)),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("method", "SingleScaleSlim"),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].pop("uv_esd_mean"),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("uv_esd_mean", r["blind_segments"][0]["rust_rep0_hslim"]["uv_esd_mean"] + 9e-6),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].pop("output_step_vx"),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("output_step_vx", r["blind_segments"][0]["rust_rep0_hslim"]["output_step_vx"] + 9e-6),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("grid_esd_mean", 3.0),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("peak_compute_workers", 3),
        lambda r: (
            r["blind_segments"][0]["hslim_grid"].__setitem__("num_valid_cells", 20000),
            r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("out_valid_cells", 20000),
            r["blind_segments"][0]["f32_fidelity"].update({"n_checked": 20000, "n_total_valid": 20000}),
        ),
        lambda r: (r["scalability_pherc1667"].__setitem__("num_tris", 1), r["scalability_pherc1667"]["slim_rep0"].__setitem__("num_tris", 1)),
        lambda r: (r["scalability_pherc1667"].__setitem__("num_complete_quads", 1), r["scalability_pherc1667"].__setitem__("num_tris", 2), r["scalability_pherc1667"]["slim_rep0"].__setitem__("num_tris", 2)),
        lambda r: r["warps"][0].__setitem__("levels_used", 1),
        # v3.8 §1A: missing/invalid PHerc1667 slim_rep0 or uv_esd_mean (with or without target_esd=3.0), or +9e-6 target drift
        lambda r: (r["scalability_pherc1667"].__setitem__("target_esd", 3.0), r["scalability_pherc1667"]["slim_rep0"].pop("uv_esd_mean")),
        lambda r: (r["scalability_pherc1667"].__setitem__("target_esd", 3.0), r["scalability_pherc1667"].pop("slim_rep0")),
        lambda r: (r["scalability_pherc1667"].__setitem__("target_esd", 3.0), r["scalability_pherc1667"]["slim_rep0"].__setitem__("uv_esd_mean", None)),
        lambda r: (r["scalability_pherc1667"].__setitem__("target_esd", 3.0), r["scalability_pherc1667"]["slim_rep0"].__setitem__("uv_esd_mean", "2.006")),
        lambda r: r["scalability_pherc1667"].pop("slim_rep0"),
        lambda r: (r["scalability_pherc1667"].pop("slim_uv_esd_mean"), r["scalability_pherc1667"].__setitem__("target_esd", r["scalability_pherc1667"]["target_esd"] + 9e-6)),
        # v3.8 §1B: PHerc1667 slim_rep0 determinant, face count, worker contradiction, and 25,001 sample count
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("uv_min_det", -0.3),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("num_tris", 1),
        lambda r: r["scalability_pherc1667"]["slim_rep0"].__setitem__("peak_compute_workers", 5),
        lambda r: r["scalability_pherc1667"]["f32_fidelity_sampled_25k"].__setitem__("n_checked", 25001),
        # v3.8 §1C: input_uv flips/min_det, deleted arap_uv.min_det, geometrically impossible 1-vertex 40k-tri grid
        lambda r: r["blind_segments"][0]["input_uv"].__setitem__("flipped_tris", 1),
        lambda r: r["blind_segments"][0]["input_uv"].__setitem__("min_det", 1e-12),
        lambda r: r["blind_segments"][0]["arap_uv"].pop("min_det"),
        lambda r: (
            r["blind_segments"][0]["hslim_grid"].__setitem__("num_valid_cells", 1),
            r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("out_valid_cells", 1),
            r["blind_segments"][0]["f32_fidelity"].update({"n_checked": 1, "n_total_valid": 1}),
        ),
        # v3.8 §3 polish: matched_energy_wall_speedup=99, rust uv_min_det/uv_esd_mean/output_step_vx contradictions
        lambda r: r["blind_segments"][0].__setitem__("matched_energy_wall_speedup", 99.0),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("uv_min_det", 0.99),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("uv_esd_mean", 3.0),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("output_step_vx", 999.0),
        # v3.7 §1A: UV/grid min_det <= 1e-12 counts as flip
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("min_det", 1e-13),
        lambda r: r["blind_segments"][0]["hslim_grid"].__setitem__("min_det", 1e-12),
        # v3.7 §1B: invalid or missing output face/vertex denominators
        lambda r: r["blind_segments"][0]["hslim_grid"].__setitem__("num_tris", 0),
        lambda r: (r["blind_segments"][0]["hslim_grid"].pop("num_tris"), r["blind_segments"][0]["rust_rep0_hslim"].pop("out_tris"), r["blind_segments"][0]["corresp_check"].__setitem__("n_out_tris_checked", 1)),
        lambda r: r["blind_segments"][0]["hslim_grid"].__setitem__("num_valid_cells", 0),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("out_valid_cells", 0),
        lambda r: (r["blind_segments"][0]["hslim_grid"].pop("num_valid_cells"), r["blind_segments"][0]["rust_rep0_hslim"].pop("out_valid_cells"), r["blind_segments"][0]["f32_fidelity"].update({"n_checked": 1, "n_total_valid": 1})),
        # v3.7 §1C: baseline num_tris, single-level dict mismatch, bbox_err, version, step doubling, rust fields, target_esd
        lambda r: r["blind_segments"][0]["slim_uv"].__setitem__("flipped_tris", None),
        lambda r: r["blind_segments"][0]["arap_uv"].__setitem__("flipped_tris", None),
        lambda r: r["blind_segments"][0]["slim_uv"].__setitem__("num_tris", 1),
        lambda r: r["blind_segments"][0]["arap_uv"].__setitem__("num_tris", 1),
        lambda r: next(s for s in r["blind_segments"] if not s["eligible_ml"])["slim_uv"].__setitem__("esd_p95", 2.099),
        lambda r: r["blind_segments"][0]["vc_reader"].__setitem__("bbox_err_vx", 0.1),
        lambda r: r["scalability_pherc1667"]["vc_reader"].__setitem__("bbox_err_vx", 0.1),
        lambda r: r["blind_segments"][0]["vc_reader"]["isometry_2279"].__setitem__("version", 2),
        lambda r: r["blind_segments"][0]["vc_reader"]["vc_check_scale"].update({"step_u_expected": 4.0, "step_u_measured_upper_median": 4.004}),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("uv_min_det", -0.3),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("num_tris", 1),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("mean_3d_drift_vx", 0.01),
        lambda r: r["blind_segments"][0].__setitem__("target_esd", 3.0),
        lambda r: r["warps"][0].__setitem__("target_esd", 3.0),
        # v3.6 reproducers: min_det_src, n_out_tris_checked, hslim_uv.flipped_tris, vc_check_scale 3%,
        # max_dist_vx > bound, PHerc1667 n_checked=n_total_valid=1, rust_rep0_hslim drift, nested arap/slim overrides
        lambda r: r["blind_segments"][0]["corresp_check"].__setitem__("min_det_src", -0.3),
        lambda r: r["blind_segments"][0]["corresp_check"].__setitem__("n_out_tris_checked", 1),
        lambda r: r["blind_segments"][0]["hslim_uv"].__setitem__("flipped_tris", None),
        lambda r: r["blind_segments"][0]["vc_reader"]["vc_check_scale"].__setitem__("max_abs_dev", 0.03),
        lambda r: r["blind_segments"][0]["vc_reader"]["vc_check_scale"].update({"step_u_measured_upper_median": 2.06, "dev_u": 0.03, "max_abs_dev": 0.03}),
        lambda r: r["blind_segments"][0]["f32_fidelity"].__setitem__("max_dist_vx", 0.001),
        lambda r: r["scalability_pherc1667"]["f32_fidelity_sampled_25k"].__setitem__("max_dist_vx", 0.002),
        lambda r: r["scalability_pherc1667"]["f32_fidelity_sampled_25k"].update({"n_checked": 1, "n_total_valid": 1}),
        lambda r: r["blind_segments"][0]["rust_rep0_hslim"].__setitem__("max_3d_drift_vx", 0.01),
        lambda r: [s["slim_uv"].__setitem__("esd_area_mean", 2.00001) for s in r["blind_segments"]],
        # v3.5 reproducer 1: positive max_pointwise_excess_vx=5e-7 with count=0 violates zero-slack fidelity
        lambda r: r["warps"][0].__setitem__("max_pointwise_excess_vx", 5e-7),
        lambda r: r["blind_segments"][0].__setitem__("max_pointwise_excess_vx", 5e-7),
        lambda r: r["scalability_pherc1667"].__setitem__("max_pointwise_excess_vx", 5e-7),
        # v3.5 reproducer 2: inconsistent P95 energy block, deleted hslim_grid, and 89.9995% recomputed warp
        lambda r: [s["hslim_grid"].__setitem__("esd_p95", s["input_uv"]["esd_p95"]) for s in r["blind_segments"]],
        lambda r: [s.pop("hslim_grid") for s in r["blind_segments"]],
        lambda r: (r["warps"][0].__setitem__("hslim_uv_esd", 2.100005), r["warps"][0].__setitem__("uv_red_pct", 90.0)),
        # v3.5 reproducer 3: nested corresp_check / f32_fidelity / vc_reader contradictions
        lambda r: r["blind_segments"][0]["corresp_check"].__setitem__("union_coverage_3d_area_frac", 0.935),
        lambda r: r["blind_segments"][0]["corresp_check"].__setitem__("source_chart_flipped_tris", 1),
        lambda r: r["blind_segments"][0]["f32_fidelity"].__setitem__("n_checked", 1),
        lambda r: r["blind_segments"][0]["vc_reader"].__setitem__("isometry_2279_max_diff", 0.2),
        # v3.5 reproducer 4: parity triangle count 200,000 contradicting selected blind row 40,000
        lambda r: (r["scipy_parity"][0].__setitem__("rust_num_tris", 200000), r["scipy_parity"][0].__setitem__("scipy_num_tris", 200000)),
        # v3.4 reproducer 1: contradictory failure_reason on valid telemetry call
        lambda r: r["warps"][0]["telemetry_calls"][0].__setitem__("failure_reason", "access_denied_during_poll"),
        # v3.4 reproducer 2: boolean BLAS count True vs int 1, and float 4.0 vs int 4
        lambda r: (
            r["scipy_parity"][0]["scipy_threadpool_info_runs"][0][0].__setitem__("num_threads", 1),
            r["scipy_parity"][0]["scipy_threadpool_info"][0].__setitem__("num_threads", True),
        ),
        lambda r: r["scipy_parity"][0]["scipy_threadpool_info"][0].__setitem__("num_threads", 4.0),
        # v3.4 reproducer 3: single-level FUV1 byte equality False
        lambda r: next(s for s in r["blind_segments"] if not s["eligible_ml"]).__setitem__("single_level_fuv1_byte_identical", False),
        # v3.4 table 1: empty scipy_solve_s_runs or contradictory 0.1x run times
        lambda r: r["scipy_parity"][0].__setitem__("scipy_solve_s_runs", []),
        lambda r: (
            r["scipy_parity"][0].__setitem__("scipy_solve_s_runs", [0.1, 0.1, 0.1]),
            r["scipy_parity"][0].__setitem__("scipy_solve_s_median", 0.1),
            r["scipy_parity"][0].__setitem__("rust_solve_s_runs", [1.0, 1.0, 1.0]),
            r["scipy_parity"][0].__setitem__("rust_solve_s_median", 1.0),
        ),
        # v3.4 table 2: scipy_uv_esd_mean=50 contradicting stored abs_delta_esd
        lambda r: r["scipy_parity"][0].__setitem__("scipy_uv_esd_mean", 50.0),
        # v3.4 table 3: delete blind timings.slim_tgt_solve_s
        lambda r: r["blind_segments"][0]["timings"].pop("slim_tgt_solve_s"),
        # v3.4 table 4: impossible negative E_SD or >100% reduction
        lambda r: r["blind_segments"][0].__setitem__("hslim_uv_mean", -1.0),
        lambda r: r["blind_segments"][0].__setitem__("arap_uv_mean", -1.0),
        lambda r: r["blind_segments"][0].__setitem__("uv_mean_red_pct", 150.0),
        lambda r: r["warps"][0].__setitem__("uv_red_pct", 150.0),
        # v3.4 table 5: replace first warp or parity pick with 4th blind segment (violates deterministic first-3)
        lambda r: (r["warps"][0].__setitem__("scroll", "PHerc9003"), r["warps"][0].__setitem__("seg_id", "seg_3")),
        lambda r: (r["scipy_parity"][0].__setitem__("scroll", "PHerc9003"), r["scipy_parity"][0].__setitem__("seg_id", "seg_3")),
        # v3.4 table 6: replace blind row 4 while locked_blind_inputs stays intact
        lambda r: (r["blind_segments"][4].__setitem__("scroll", "PHerc9999"), r["blind_segments"][4].__setitem__("seg_id", "seg_x")),
        # v3.4 table 7: remove CT seg_id
        lambda r: r["ct_visuals"][0].pop("seg_id"),
        # v3.4 table 8: warp level_init_max_abs_diff=1.0 or mismatched 64-zero digest (must also flip warps_pass False!)
        lambda r: r["warps"][0].__setitem__("level_init_max_abs_diff", 1.0),
        lambda r: r["warps"][0].__setitem__("canonical_geom_digest_after_hslim", "0" * 64),
        # Prior v3.3 structural controls
        lambda r: r["scipy_parity"][0]["scipy_threadpool_info"][0].__setitem__("num_threads", 99),
        lambda r: (r["scipy_parity"][0].pop("scipy_threadpool_info"), r["scipy_parity"][0].pop("scipy_threadpool_info_runs")),
        lambda r: r["warps"][0].pop("telemetry_calls"),
        lambda r: r["warps"][0].__setitem__("telemetry_calls", r["warps"][0]["telemetry_calls"][:7]),
        lambda r: r["warps"][0].__setitem__("max_avg_concurrent_cpu_cores", 3.5),
        lambda r: r["blind_segments"][0].__setitem__("union_coverage_3d_area_frac", 99.0),
        lambda r: r["blind_segments"][0]["timings"].__setitem__("hslim_tgt_reached", [True, False, True]),
    ]
    for idx, mut in enumerate(inconclusive_mutations):
        r = copy.deepcopy(base)
        mut(r)
        v = evaluate_v030_verdict(r)
        assert v["verdict"] == "INCONCLUSIVE", f"Mutation #{idx} escaped as {v['verdict']}"
        assert len(v["checks"]) == 17, f"Mutation #{idx} emitted {len(v['checks'])} check keys != 17"
        assert not all(v["checks"].values()), f"Mutation #{idx} left all 17 checks True!"

    # Nested arap_uv beating H-SLIM on all 12 segments must trigger FAIL (0 ARAP wins < 8),
    # and PHerc1667 slim_rep0 solver flip must also trigger FAIL!
    r_nest_arap = copy.deepcopy(base)
    for s in r_nest_arap["blind_segments"]:
        s["arap_uv"]["esd_area_mean"] = 2.00001
    assert evaluate_v030_verdict(r_nest_arap)["verdict"] == "FAIL"

    r_p_flip = copy.deepcopy(base)
    r_p_flip["scalability_pherc1667"]["slim_rep0"]["uv_flipped_tris"] = 1
    assert evaluate_v030_verdict(r_p_flip)["verdict"] == "FAIL"

    # Unconditional PHerc1667 full-precision target boundary (<= 1e-9 passes, > 1e-9 withholds; no historical fallback)
    for delta, exp in ((0.99e-9, "PASS"), (-0.99e-9, "PASS"), (1.01e-9, "INCONCLUSIVE"), (-1.01e-9, "INCONCLUSIVE")):
        r_b = copy.deepcopy(base)
        r_b["scalability_pherc1667"]["target_esd"] += delta
        assert evaluate_v030_verdict(r_b)["verdict"] == exp

    # Non-dict top-level report fails closed without raising
    assert evaluate_v030_verdict([])["verdict"] == "INCONCLUSIVE"  # type: ignore[arg-type]


def test_verdict_evaluator_telemetry_fail_closed_all_workloads() -> None:
    """704-mutation sweep across all four workloads."""
    base = _synthetic_passing_report()
    assert evaluate_v030_verdict(base)["verdict"] == "PASS"

    bad_values = [None, 99, 0, -1, True, False, float("nan")]
    workload_specs = [
        ("blind_segments", list(range(12)), ["peak_compute_workers", "verified_cpu_affinity_cores", "nonzero_cpu_threads", "max_avg_concurrent_cpu_cores"]),
        ("warps", [0, 1, 2], ["peak_compute_workers", "verified_cpu_affinity_cores", "nonzero_cpu_threads", "max_avg_concurrent_cpu_cores"]),
        ("scipy_parity", [0, 1, 2], [
            "rust_peak_compute_workers", "rust_verified_cpu_affinity_cores", "rust_nonzero_cpu_threads", "rust_max_avg_concurrent_cpu_cores",
            "scipy_blas_max_threads", "scipy_verified_cpu_affinity_cores", "scipy_nonzero_cpu_threads", "scipy_max_avg_concurrent_cpu_cores",
        ]),
        ("scalability_pherc1667", [None], ["peak_compute_workers", "verified_cpu_affinity_cores", "nonzero_cpu_threads", "max_avg_concurrent_cpu_cores"]),
    ]

    for section, indices, fields in workload_specs:
        for idx in indices:
            for field in fields:
                r_miss = copy.deepcopy(base)
                target = r_miss[section] if idx is None else r_miss[section][idx]
                del target[field]
                v_miss = evaluate_v030_verdict(r_miss)
                assert v_miss["verdict"] == "INCONCLUSIVE" and v_miss["checks"]["branch_and_thread_compliance"] is False

                for bad in bad_values:
                    r_bad = copy.deepcopy(base)
                    target = r_bad[section] if idx is None else r_bad[section][idx]
                    target[field] = bad
                    v_bad = evaluate_v030_verdict(r_bad)
                    assert v_bad["verdict"] == "INCONCLUSIVE" and v_bad["checks"]["branch_and_thread_compliance"] is False


def test_runner_telemetry_collection_and_aggregation_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise first-poll & second-poll failures, contradictory failure_reason preservation in
    _aggregate_telemetry, and mixed bad siblings alongside 7 good peers.
    """
    runner_path = Path(__file__).resolve().parent.parent / "benchmarks" / "run_heldout_v3_13.py"
    spec = importlib.util.spec_from_file_location("run_heldout_v3_13", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeProc:
        def __init__(self, alive_polls: int = 2) -> None:
            self.pid = 999999
            self._rem = alive_polls
        def poll(self):
            if self._rem > 0:
                self._rem -= 1
                return None
            return 0

    class _DeniedPs:
        def __init__(self, pid: int) -> None: pass
        def memory_info(self): raise mod.psutil.AccessDenied(pid=999999)
        def cpu_times(self): raise mod.psutil.AccessDenied(pid=999999)
        def threads(self): raise mod.psutil.AccessDenied(pid=999999)

    monkeypatch.setattr(mod.psutil, "Process", _DeniedPs)
    tel_denied = mod._monitor_process_telemetry(_FakeProc(2), 4)
    assert tel_denied["telemetry_polls"] == 0 and tel_denied["observation_valid"] is False

    for fail_method in ("memory_info", "cpu_times", "threads", "empty_threads"):
        class _FailOnSecondPs:
            def __init__(self, pid: int) -> None:
                self._n = 0
            def memory_info(self):
                self._n += 1
                if fail_method == "memory_info" and self._n >= 2:
                    raise mod.psutil.AccessDenied(pid=999999)
                return types.SimpleNamespace(rss=20, peak_wset=20)
            def cpu_times(self):
                if fail_method == "cpu_times" and self._n >= 2:
                    raise mod.psutil.AccessDenied(pid=999999)
                return types.SimpleNamespace(user=0.001, system=0.0)
            def threads(self):
                if fail_method == "threads" and self._n >= 2:
                    raise mod.psutil.AccessDenied(pid=999999)
                if fail_method == "empty_threads" and self._n >= 2:
                    return []
                return [types.SimpleNamespace(id=1, user_time=0.001, system_time=0.0)]

        monkeypatch.setattr(mod.psutil, "Process", _FailOnSecondPs)
        tel_later = mod._monitor_process_telemetry(_FakeProc(3), 4)
        assert tel_later["observation_valid"] is False and tel_later["failure_reason"] is not None

    good_rep = {"peak_compute_workers": 4}
    good_tel = {
        "telemetry_polls": 5, "observation_valid": True,
        "verified_cpu_affinity_cores": 4, "nonzero_cpu_threads": 4,
        "max_observed_threads": 4, "avg_concurrent_cpu_cores": 1.2,
        "failure_reason": None,
    }
    bad_siblings = [
        ({"peak_compute_workers": 0}, good_tel),
        (good_rep, {**good_tel, "verified_cpu_affinity_cores": 0}),
        (good_rep, {**good_tel, "nonzero_cpu_threads": False}),
        (good_rep, {**good_tel, "avg_concurrent_cpu_cores": -1.0}),
        (good_rep, {**good_tel, "failure_reason": "access_denied_during_poll"}),
        (good_rep, tel_denied),
    ]
    base = _synthetic_passing_report()
    for bad_rep, bad_tel in bad_siblings:
        agg = mod._aggregate_telemetry([(good_rep, good_tel)] * 7 + [(bad_rep, bad_tel)], require_pcw=True)
        assert agg["telemetry_valid"] is False
        assert agg["telemetry_calls"][-1]["observation_valid"] is False
        assert agg["telemetry_calls"][-1]["failure_reason"] is not None
        json.dumps(agg, allow_nan=False)
        r = copy.deepcopy(base)
        r["warps"][0].update(agg)
        v = evaluate_v030_verdict(r)
        assert v["verdict"] == "INCONCLUSIVE" and v["checks"]["branch_and_thread_compliance"] is False
