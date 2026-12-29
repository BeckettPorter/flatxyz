"""End-to-end tests: against an independent SciPy solver, on warped input, on masks, scales, metadata and issue #2279."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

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


def test_orientation_default_opt_in_and_conflict_rejection(tmp_path: Path) -> None:
    """Default orientation preserves solver/input orientation (0 deg rotation) without forced +Z flip;
    --align-z opts in; passing both --align-z and --no-align-z fails non-zero in both Rust and Python CLI.
    """
    h, w = 20, 20
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x = 10.0 + 10.0 * cc
    y = 10.0 + 10.0 * rr
    # +Z decreases along rows -> --align-z rotates by 180 deg, default keeps 0 deg
    z = 300.0 - 10.0 * rr
    in_dir = tmp_path / "in_upward_z"
    in_dir.mkdir()
    Image.fromarray(x, mode="F").save(in_dir / "x.tif")
    Image.fromarray(y, mode="F").save(in_dir / "y.tif")
    Image.fromarray(z, mode="F").save(in_dir / "z.tif")

    exe = default_binary_path()
    # 1. Native CLI default vs --no-align-z byte-identical and 0 deg rotation
    out_def = tmp_path / "out_def"
    out_no = tmp_path / "out_no"
    out_yes = tmp_path / "out_yes"
    r_def = subprocess.run([str(exe), str(in_dir), str(out_def), "--threads", "2"], capture_output=True, text=True, check=True)
    r_no = subprocess.run([str(exe), str(in_dir), str(out_no), "--no-align-z", "--threads", "2"], capture_output=True, text=True, check=True)
    r_yes = subprocess.run([str(exe), str(in_dir), str(out_yes), "--align-z", "--threads", "2"], capture_output=True, text=True, check=True)
    d_def = _strict_parse_json(r_def.stdout.strip().splitlines()[-1])
    d_no = _strict_parse_json(r_no.stdout.strip().splitlines()[-1])
    d_yes = _strict_parse_json(r_yes.stdout.strip().splitlines()[-1])
    assert d_def["align_z"] is False and d_def["rotation_deg"] == 0.0
    assert d_no["align_z"] is False and d_no["rotation_deg"] == 0.0
    assert d_yes["align_z"] is True and abs(abs(d_yes["rotation_deg"]) - 180.0) < 0.5
    for fn in ("x.tif", "y.tif", "z.tif", "mask.tif"):
        assert (out_def / fn).read_bytes() == (out_no / fn).read_bytes()

    # 2. Native CLI rejects conflicting --align-z --no-align-z
    r_bad = subprocess.run([str(exe), str(in_dir), str(tmp_path / "out_bad"), "--align-z", "--no-align-z"], capture_output=True, text=True)
    assert r_bad.returncode != 0

    # 3. Python CLI mirrors default, opt-in, and conflict rejection
    out_py_def = tmp_path / "out_py_def"
    out_py_yes = tmp_path / "out_py_yes"
    assert cli_main([str(in_dir), str(out_py_def), "--threads", "2"]) == 0
    assert cli_main([str(in_dir), str(out_py_yes), "--align-z", "--threads", "2"]) == 0
    m_py_def = _strict_parse_json((out_py_def / "meta.json").read_text(encoding="utf-8"))
    m_py_yes = _strict_parse_json((out_py_yes / "meta.json").read_text(encoding="utf-8"))
    assert m_py_def["flatxyz_isometry"]["align_z"] is False
    assert m_py_yes["flatxyz_isometry"]["align_z"] is True
    assert abs(abs(m_py_yes["flatxyz_isometry"]["rotation_deg"]) - 180.0) < 0.5
    with pytest.raises(SystemExit) as exc:
        cli_main([str(in_dir), str(tmp_path / "out_py_bad"), "--align-z", "--no-align-z"])
    assert exc.value.code != 0
