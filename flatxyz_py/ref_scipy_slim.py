"""Independent NumPy/SciPy evaluators, exact finite-triangle 3D surface fidelity verifier,
#2279 & vc_reader conformance checker, FCR1/FLI1 correspondence & exact 2D union coverage verifier,
and independent sparse-direct (single-factorized + numpy.linalg.svd + proximal) SLIM reference solver.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix, eye as sp_eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree


def write_init_uv_bin(path: Path, ux: np.ndarray, uy: np.ndarray) -> Path:
    """Write binary UV64 file for --init-uv on fixed 3D vertices."""
    ux64 = np.ascontiguousarray(ux, dtype="<f8")
    uy64 = np.ascontiguousarray(uy, dtype="<f8")
    if ux64.shape != uy64.shape or ux64.ndim != 1:
        raise ValueError("ux and uy must be 1D arrays of equal length")
    with open(path, "wb") as f:
        f.write(b"UV64")
        f.write(struct.pack("<I", len(ux64)))
        f.write(ux64.tobytes())
        f.write(uy64.tobytes())
    return path


def read_uv_export_bin(path: Path) -> dict[str, np.ndarray]:
    """Read binary FUV1 export produced by flatxyz --export-uv."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"FUV1":
        raise ValueError(f"Invalid FUV1 file: {path}")
    nv, nt = struct.unpack_from("<II", raw, 4)
    off = 12
    pos3d = np.frombuffer(raw, dtype="<f8", count=nv * 3, offset=off).reshape(nv, 3).copy()
    off += nv * 3 * 8
    tris = np.frombuffer(raw, dtype="<u4", count=nt * 3, offset=off).reshape(nt, 3).astype(np.int64)
    off += nt * 3 * 4
    ux_pre = np.frombuffer(raw, dtype="<f8", count=nv, offset=off).copy()
    off += nv * 8
    uy_pre = np.frombuffer(raw, dtype="<f8", count=nv, offset=off).copy()
    off += nv * 8
    ux_post = np.frombuffer(raw, dtype="<f8", count=nv, offset=off).copy()
    off += nv * 8
    uy_post = np.frombuffer(raw, dtype="<f8", count=nv, offset=off).copy()
    return {
        "pos3d": pos3d,
        "tris": tris,
        "ux_pre": ux_pre,
        "uy_pre": uy_pre,
        "ux_post": ux_post,
        "uy_post": uy_post,
    }


def read_corresp_bin(path: Path) -> dict[str, Any]:
    """Read binary FCR1 per-cell correspondence export produced by flatxyz --export-corresp."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"FCR1":
        raise ValueError(f"Invalid FCR1 file: {path}")
    oh, ow = struct.unpack_from("<II", raw, 4)
    expected = 12 + oh * ow * 36
    if len(raw) != expected:
        raise ValueError(f"Corrupt FCR1 file {path}: size {len(raw)} != expected {expected} for {oh}x{ow}")
    dt = np.dtype([("wtri", "<u4"), ("w0", "<f8"), ("w1", "<f8"), ("sc", "<f8"), ("sr", "<f8")])
    arr = np.frombuffer(raw, dtype=dt, count=oh * ow, offset=12).reshape(oh, ow)
    return {
        "out_height": int(oh),
        "out_width": int(ow),
        "winner_tri": arr["wtri"].copy(),
        "w0": arr["w0"].copy(),
        "w1": arr["w1"].copy(),
        "src_col": arr["sc"].copy(),
        "src_row": arr["sr"].copy(),
    }


def read_level_init_bin(path: Path) -> list[dict[str, Any]]:
    """Read binary FLI1 per-level initial-UV export produced by flatxyz --export-level-init."""
    raw = Path(path).read_bytes()
    if len(raw) < 8 or raw[:4] != b"FLI1":
        raise ValueError(f"Invalid FLI1 file: {path}")
    (n_levels,) = struct.unpack_from("<I", raw, 4)
    off = 8
    out: list[dict[str, Any]] = []
    for _ in range(n_levels):
        lvl, nv = struct.unpack_from("<II", raw, off)
        off += 8
        ux = np.frombuffer(raw, dtype="<f8", count=nv, offset=off).copy()
        off += nv * 8
        uy = np.frombuffer(raw, dtype="<f8", count=nv, offset=off).copy()
        off += nv * 8
        out.append({"level": int(lvl), "ux": ux, "uy": uy})
    if off != len(raw):
        raise ValueError(f"Trailing bytes in FLI1 file {path}: {off} != {len(raw)}")
    return out


def _valid_grid_mask(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    zf = np.asarray(z, dtype=np.float64)
    v = (
        np.isfinite(xf) & np.isfinite(yf) & np.isfinite(zf)
        & ~((xf == -1.0) & (yf == -1.0) & (zf == -1.0))
        & (xf >= 0.0) & (yf >= 0.0) & (zf >= 0.0)
    )
    if mask is not None:
        if mask.shape != xf.shape:
            raise ValueError(f"Mask shape {mask.shape} != grid shape {xf.shape}")
        v &= (mask != 0)
    return v


def extract_trimesh_from_grid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    step_override: float | None = None,
    mask: np.ndarray | None = None,
    step_u_override: float | None = None,
    step_v_override: float | None = None,
) -> dict[str, Any]:
    """Extract exact active triangle mesh (full quads + 3-corner boundary triangles)
    in EXACT row-major (r, c, sub) order matching Rust flatxyz build_trimesh_with_aniso_step 1-to-1!
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    zf = np.asarray(z, dtype=np.float64)
    h, w = xf.shape
    v = _valid_grid_mask(xf, yf, zf, mask=mask)
    xyz = np.stack([xf, yf, zf], axis=-1)

    if (
        step_u_override is not None
        and step_v_override is not None
        and np.isfinite(step_u_override)
        and np.isfinite(step_v_override)
        and step_u_override > 0.0
        and step_v_override > 0.0
    ):
        step_u = float(step_u_override)
        step_v = float(step_v_override)
        step = math.sqrt(step_u * step_v)
    elif step_override is not None and np.isfinite(step_override) and step_override > 0.0:
        step = float(step_override)
        step_u = step
        step_v = step
    else:
        hu = v[:, 1:] & v[:, :-1]
        hv = v[1:, :] & v[:-1, :]
        edges = []
        if np.any(hu):
            d = np.linalg.norm(xyz[:, 1:][hu] - xyz[:, :-1][hu], axis=-1)
            edges.append(d[np.isfinite(d) & (d > 1e-6)])
        if np.any(hv):
            d = np.linalg.norm(xyz[1:, :][hv] - xyz[:-1, :][hv], axis=-1)
            edges.append(d[np.isfinite(d) & (d > 1e-6)])
        all_e = np.concatenate(edges) if edges else np.empty(0, dtype=np.float64)
        step = float(np.median(all_e)) if len(all_e) > 0 else float("nan")
        step_u = step
        step_v = step

    v00 = v[:-1, :-1]
    v01 = v[:-1, 1:]
    v10 = v[1:, :-1]
    v11 = v[1:, 1:]

    rr, cc = np.meshgrid(np.arange(h - 1, dtype=np.int64), np.arange(w - 1, dtype=np.int64), indexing="ij")
    i00 = rr * w + cc
    i01 = rr * w + (cc + 1)
    i10 = (rr + 1) * w + cc
    i11 = (rr + 1) * w + (cc + 1)
    cell_ord = rr * (w - 1) + cc

    m4 = v00 & v01 & v10 & v11
    m_a = (~m4) & v00 & v01 & v10
    m_b = (~m4) & (~m_a) & v01 & v11 & v10
    m_c = (~m4) & (~m_a) & (~m_b) & v00 & v01 & v11
    m_d = (~m4) & (~m_a) & (~m_b) & (~m_c) & v00 & v11 & v10

    blocks = []
    keys = []
    if np.any(m4):
        blocks.append(np.stack([i00[m4], i01[m4], i11[m4]], axis=-1))
        keys.append(cell_ord[m4] * 2)
        blocks.append(np.stack([i00[m4], i11[m4], i10[m4]], axis=-1))
        keys.append(cell_ord[m4] * 2 + 1)
    if np.any(m_a):
        blocks.append(np.stack([i00[m_a], i01[m_a], i10[m_a]], axis=-1))
        keys.append(cell_ord[m_a] * 2)
    if np.any(m_b):
        blocks.append(np.stack([i01[m_b], i11[m_b], i10[m_b]], axis=-1))
        keys.append(cell_ord[m_b] * 2)
    if np.any(m_c):
        blocks.append(np.stack([i00[m_c], i01[m_c], i11[m_c]], axis=-1))
        keys.append(cell_ord[m_c] * 2)
    if np.any(m_d):
        blocks.append(np.stack([i00[m_d], i11[m_d], i10[m_d]], axis=-1))
        keys.append(cell_ord[m_d] * 2)

    empty_ret = {
        "pos3d": np.empty((0, 3), dtype=np.float64),
        "tris": np.empty((0, 3), dtype=np.int64),
        "ux_grid": np.empty(0, dtype=np.float64),
        "uy_grid": np.empty(0, dtype=np.float64),
        "grid_rc": np.empty((0, 2), dtype=np.int64),
        "tri_normals": np.empty((0, 3), dtype=np.float64),
        "comp_id": np.empty(0, dtype=np.int64),
        "step_vx": step,
        "step_u": step_u,
        "step_v": step_v,
        "num_valid_cells": int(v.sum()),
        "num_complete_quads": int(m4.sum()),
        "sliver_dropped_tris": 0,
    }
    if not blocks or not np.isfinite(step):
        return empty_ret

    raw_t = np.concatenate(blocks, axis=0)
    raw_k = np.concatenate(keys, axis=0)
    order = np.argsort(raw_k, kind="mergesort")
    raw_t = raw_t[order]

    flat_xyz = xyz.reshape(-1, 3)
    p0 = flat_xyz[raw_t[:, 0]]
    p1 = flat_xyz[raw_t[:, 1]]
    p2 = flat_xyz[raw_t[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=-1)
    xhat = e1 / np.maximum(l1[:, None], 1e-12)
    x2 = np.einsum("ij,ij->i", e2, xhat)
    perp = e2 - x2[:, None] * xhat
    y2 = np.linalg.norm(perp, axis=-1)
    area = 0.5 * l1 * y2
    e3 = p2 - p1
    max_e = np.maximum(l1, np.maximum(np.linalg.norm(e2, axis=-1), np.linalg.norm(e3, axis=-1)))
    ok = (
        np.isfinite(l1) & np.isfinite(y2) & np.isfinite(area)
        & (l1 > 1e-6) & (y2 > 1e-6) & (area > 1e-6)
        & (max_e * max_e / np.maximum(area, 1e-12) <= 2000.0)
    )
    sliver_dropped = int((~ok).sum())
    kept_t = raw_t[ok]
    if len(kept_t) == 0:
        empty_ret["sliver_dropped_tris"] = sliver_dropped
        return empty_ret

    # Compact active vertices in exact row-major order (identical to Rust build_trimesh!)
    uniq_v, inv = np.unique(kept_t, return_inverse=True)
    tris = inv.reshape(-1, 3).astype(np.int64)
    pos3d = flat_xyz[uniq_v]
    vr = uniq_v // w
    vc = uniq_v % w
    ux_grid = vc.astype(np.float64) * step_u
    uy_grid = vr.astype(np.float64) * step_v

    # Unit 3D triangle normals
    tp0, tp1, tp2 = pos3d[tris[:, 0]], pos3d[tris[:, 1]], pos3d[tris[:, 2]]
    nrm = np.cross(tp1 - tp0, tp2 - tp0)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    tri_normals = np.divide(nrm, np.maximum(nlen, 1e-12))

    # Connected components
    nv = len(pos3d)
    adj_r = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    adj_c = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    _, comp_id = connected_components(
        coo_matrix((np.ones(len(adj_r)), (adj_r, adj_c)), shape=(nv, nv)),
        directed=False,
    )

    return {
        "pos3d": pos3d,
        "tris": tris,
        "ux_grid": ux_grid,
        "uy_grid": uy_grid,
        "grid_rc": np.stack([vr, vc], axis=-1),
        "tri_normals": tri_normals,
        "comp_id": comp_id.astype(np.int64),
        "step_vx": step,
        "step_u": step_u,
        "step_v": step_v,
        "num_valid_cells": int(v.sum()),
        "num_complete_quads": int(m4.sum()),
        "sliver_dropped_tris": sliver_dropped,
    }


def measure_mesh_esd_independent(
    pos3d: np.ndarray,
    tris: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
) -> dict[str, Any]:
    """Unified independent NumPy first-fundamental-form + numpy.linalg.svd evaluator.
    Completely independent of Rust's closed-form SVD and gradient formulas.
    """
    nt = len(tris)
    if nt == 0:
        return {
            "esd_area_mean": float("nan"),
            "esd_median": float("nan"),
            "esd_p95": float("nan"),
            "esd_p99": float("nan"),
            "area_p05": float("nan"),
            "area_p95": float("nan"),
            "min_det": float("nan"),
            "flipped_tris": 0,
            "num_tris": 0,
            "total_area": 0.0,
        }

    p0 = pos3d[tris[:, 0]]
    p1 = pos3d[tris[:, 1]]
    p2 = pos3d[tris[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=-1)
    xhat = e1 / np.maximum(l1[:, None], 1e-12)
    x2 = np.einsum("ij,ij->i", e2, xhat)
    perp = e2 - x2[:, None] * xhat
    y2 = np.linalg.norm(perp, axis=-1)
    area = 0.5 * l1 * y2
    tot_area = float(area.sum())

    du1 = ux[tris[:, 1]] - ux[tris[:, 0]]
    du2 = ux[tris[:, 2]] - ux[tris[:, 0]]
    dv1 = uy[tris[:, 1]] - uy[tris[:, 0]]
    dv2 = uy[tris[:, 2]] - uy[tris[:, 0]]

    j00 = du1 / l1
    j01 = (du2 - x2 * j00) / y2
    j10 = dv1 / l1
    j11 = (dv2 - x2 * j10) / y2

    det = j00 * j11 - j01 * j10
    flipped = int(np.sum((~np.isfinite(det)) | (det <= 1e-12)))
    min_det = float(np.nanmin(det)) if len(det) else float("nan")

    J = np.stack([np.stack([j00, j01], axis=-1), np.stack([j10, j11], axis=-1)], axis=-2)
    sv = np.linalg.svd(J, compute_uv=False)
    s1 = sv[:, 0]
    s2 = sv[:, 1]

    if flipped > 0:
        valid = np.isfinite(det) & (det > 1e-12)
        esd = np.full(nt, np.inf, dtype=np.float64)
        esd[valid] = 0.5 * (
            s1[valid] ** 2 + s2[valid] ** 2 + 1.0 / (s1[valid] ** 2) + 1.0 / (s2[valid] ** 2)
        )
        mean_esd = float("inf")
    else:
        esd = 0.5 * (s1 * s1 + s2 * s2 + 1.0 / (s1 * s1) + 1.0 / (s2 * s2))
        mean_esd = float(np.sum(area * esd) / tot_area)

    return {
        "esd_area_mean": mean_esd,
        "esd_median": float(np.median(esd)),
        "esd_p95": float(np.percentile(esd, 95)),
        "esd_p99": float(np.percentile(esd, 99)),
        "area_p05": float(np.percentile(det, 5)),
        "area_p95": float(np.percentile(det, 95)),
        "min_det": min_det,
        "flipped_tris": flipped,
        "num_tris": int(nt),
        "total_area": tot_area,
    }


def measure_tifxyz_esd_independent(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    declared_step: float | None = None,
    mask: np.ndarray | None = None,
    declared_scale: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Score a serialized tifxyz grid at its declared scale [sx, sy] (or isotropic step / median edge step)."""
    su = sv = None
    if declared_scale is not None and len(declared_scale) == 2:
        sx, sy = float(declared_scale[0]), float(declared_scale[1])
        if np.isfinite(sx) and np.isfinite(sy) and sx > 0.0 and sy > 0.0:
            su, sv = 1.0 / sx, 1.0 / sy
    m = extract_trimesh_from_grid(
        x, y, z, step_override=declared_step, mask=mask, step_u_override=su, step_v_override=sv
    )
    stats = measure_mesh_esd_independent(m["pos3d"], m["tris"], m["ux_grid"], m["uy_grid"])
    stats["step_vx"] = m["step_vx"]
    stats["step_u"] = m["step_u"]
    stats["step_v"] = m["step_v"]
    stats["num_valid_cells"] = m["num_valid_cells"]
    stats["num_complete_quads"] = m["num_complete_quads"]
    stats["sliver_dropped_tris"] = m["sliver_dropped_tris"]
    return stats


def vc_reader_check_scale_independent(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scale: tuple[float, float] | list[float],
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Independent mirror of vc_reader/src/cpp/tifxyz/tifxyz.cpp checkScale:
    upper-median horizontal and vertical adjacent valid edge lengths vs declared [1/sx, 1/sy].
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    zf = np.asarray(z, dtype=np.float64)
    v = _valid_grid_mask(xf, yf, zf, mask=mask)
    xyz = np.stack([xf, yf, zf], axis=-1)

    sx, sy = float(scale[0]), float(scale[1])
    exp_u, exp_v = 1.0 / sx, 1.0 / sy

    hu = v[:, 1:] & v[:, :-1]
    du = np.linalg.norm(xyz[:, 1:][hu] - xyz[:, :-1][hu], axis=-1) if np.any(hu) else np.empty(0)
    du = np.sort(du[np.isfinite(du)])
    hv = v[1:, :] & v[:-1, :]
    dv = np.linalg.norm(xyz[1:, :][hv] - xyz[:-1, :][hv], axis=-1) if np.any(hv) else np.empty(0)
    dv = np.sort(dv[np.isfinite(dv)])

    med_u = float(du[len(du) // 2]) if len(du) > 0 else float("nan")
    med_v = float(dv[len(dv) // 2]) if len(dv) > 0 else float("nan")
    dev_u = (med_u - exp_u) / exp_u if len(du) > 0 else float("nan")
    dev_v = (med_v - exp_v) / exp_v if len(dv) > 0 else float("nan")
    max_dev = max(abs(dev_u), abs(dev_v)) if (np.isfinite(dev_u) and np.isfinite(dev_v)) else float("nan")
    return {
        "step_u_expected": exp_u,
        "step_v_expected": exp_v,
        "step_u_measured_upper_median": med_u,
        "step_v_measured_upper_median": med_v,
        "dev_u": dev_u,
        "dev_v": dev_v,
        "max_abs_dev": max_dev,
        "passes_project_2pct": bool(np.isfinite(max_dev) and max_dev < 0.02),
        "passes_vc_reader_5pct": bool(np.isfinite(max_dev) and max_dev < 0.05),
    }


def compute_grid_isometry_2279_independent(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scale: tuple[float, float] | list[float],
    mask: np.ndarray | None = None,
    voxel_um: float | None = None,
) -> dict[str, Any]:
    """Independent Python computation of ScrollPrize/villa#2279 meta.json['isometry'] v1 schema
    and exact flatboi.cpp L395-469 Sander L2/Linf/area_error stretch metrics.
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    zf = np.asarray(z, dtype=np.float64)
    h, w = xf.shape
    v = _valid_grid_mask(xf, yf, zf, mask=mask)
    xyz = np.stack([xf, yf, zf], axis=-1)

    step_u = 1.0 / float(scale[0])
    step_v = 1.0 / float(scale[1])

    ratios: list[np.ndarray] = []
    stretched = np.zeros((h, w), dtype=bool)

    hu = v[:, 1:] & v[:, :-1]
    if np.any(hu):
        du = np.linalg.norm(xyz[:, 1:][hu] - xyz[:, :-1][hu], axis=-1)
        ru = du / step_u
        pos = np.isfinite(ru) & (ru > 0.0)
        ratios.append(ru[pos])
        bad_h = np.zeros_like(hu)
        bad_h[hu] = (~np.isfinite(ru)) | (ru > 1.5) | (ru < (1.0 / 1.5))
        stretched[:, :-1] |= bad_h
        stretched[:, 1:] |= bad_h

    hv = v[1:, :] & v[:-1, :]
    if np.any(hv):
        dv = np.linalg.norm(xyz[1:, :][hv] - xyz[:-1, :][hv], axis=-1)
        rv = dv / step_v
        pos = np.isfinite(rv) & (rv > 0.0)
        ratios.append(rv[pos])
        bad_v = np.zeros_like(hv)
        bad_v[hv] = (~np.isfinite(rv)) | (rv > 1.5) | (rv < (1.0 / 1.5))
        stretched[:-1, :] |= bad_v
        stretched[1:, :] |= bad_v

    all_r = np.concatenate(ratios) if ratios else np.empty(0, dtype=np.float64)
    edges = int(len(all_r))
    within_10 = float(np.mean((all_r >= 1.0 / 1.1) & (all_r <= 1.1))) if edges else 0.0
    within_25 = float(np.mean((all_r >= 1.0 / 1.25) & (all_r <= 1.25))) if edges else 0.0
    med_abs_log = float(np.median(np.abs(np.log(all_r)))) if edges else 0.0

    # Complete quads: angles, 3D area, Sander L2/Linf/area_error (flatboi.cpp L395-469)
    m4 = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
    valid_complete_quads = int(m4.sum())
    if valid_complete_quads > 0:
        p00 = xyz[:-1, :-1][m4]
        p01 = xyz[:-1, 1:][m4]
        p10 = xyz[1:, :-1][m4]
        p11 = xyz[1:, 1:][m4]

        # 4 corner interior angles
        def _ang_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            na = np.linalg.norm(a, axis=-1)
            nb = np.linalg.norm(b, axis=-1)
            ok = (na > 1e-12) & (nb > 1e-12)
            c = np.clip(np.einsum("ij,ij->i", a[ok], b[ok]) / (na[ok] * nb[ok]), -1.0, 1.0)
            return np.rad2deg(np.arccos(c))

        angs = np.concatenate([
            _ang_deg(p01 - p00, p10 - p00),
            _ang_deg(p00 - p01, p11 - p01),
            _ang_deg(p11 - p10, p00 - p10),
            _ang_deg(p10 - p11, p01 - p11),
        ])
        angle_deg = [float(np.percentile(angs, q)) for q in (5.0, 50.0, 95.0)] if len(angs) else [0.0, 0.0, 0.0]

        # Two triangles per complete quad matching flatboi.cpp Sander stretch formula:
        # Tri 1: (p00, p01, p11) with 2D (0,0), (step_u,0), (step_u,step_v)
        # Tri 2: (p00, p11, p10) with 2D (0,0), (step_u,step_v), (0,step_v)
        def _sander_tris(q1: np.ndarray, q2: np.ndarray, q3: np.ndarray, s1: float, t1: float, s2: float, t2: float, s3: float, t3: float):
            a2 = 0.5 * ((s2 - s1) * (t3 - t1) - (s3 - s1) * (t2 - t1))
            a3 = 0.5 * np.linalg.norm(np.cross(q2 - q1, q3 - q1), axis=-1)
            inv2a = 1.0 / (2.0 * a2)
            ss = (q1 * (t2 - t3) + q2 * (t3 - t1) + q3 * (t1 - t2)) * inv2a
            st = (q1 * (s3 - s2) + q2 * (s1 - s3) + q3 * (s2 - s1)) * inv2a
            a_v = np.einsum("ij,ij->i", ss, ss)
            b_v = np.einsum("ij,ij->i", ss, st)
            c_v = np.einsum("ij,ij->i", st, st)
            disc = np.sqrt(np.maximum((a_v - c_v) ** 2 + 4.0 * b_v * b_v, 0.0))
            g_max = np.sqrt(np.maximum(0.5 * ((a_v + c_v) + disc), 0.0))
            l2_sq = np.maximum(0.5 * (a_v + c_v), 0.0)
            return a3, np.full(len(q1), abs(a2), dtype=np.float64), l2_sq, g_max

        a3_1, a2_1, l2sq_1, g1 = _sander_tris(p00, p01, p11, 0.0, 0.0, step_u, 0.0, step_u, step_v)
        a3_2, a2_2, l2sq_2, g2 = _sander_tris(p00, p11, p10, 0.0, 0.0, step_u, step_v, 0.0, step_v)
        a3_all = np.concatenate([a3_1, a3_2])
        a2_all = np.concatenate([a2_1, a2_2])
        l2sq_all = np.concatenate([l2sq_1, l2sq_2])
        g_all = np.concatenate([g1, g2])

        tri_area_vx2 = float(a3_all.sum())
        tot_a2 = float(a2_all.sum())
        area_ratio = tri_area_vx2 / (valid_complete_quads * step_u * step_v)

        if tri_area_vx2 > 0.0 and tot_a2 > 0.0:
            l2_mean = float(math.sqrt(float(np.sum(a3_all * l2sq_all)) / tri_area_vx2))
            ord_idx = np.argsort(l2sq_all, kind="mergesort")
            cum = np.cumsum(a3_all[ord_idx])
            mid_pos = int(np.searchsorted(cum, 0.5 * tri_area_vx2, side="left"))
            mid_pos = min(mid_pos, len(ord_idx) - 1)
            l2_median = float(l2sq_all[ord_idx[mid_pos]])
            linf = float(np.max(g_all))
            alpha = a3_all / tri_area_vx2
            beta = a2_all / tot_a2
            mx = np.maximum(alpha, beta)
            mn = np.minimum(alpha, beta)
            area_err_arr = np.where(mx > 0.0, 1.0 - mn / np.maximum(mx, 1e-30), 0.0)
            area_error = float(np.mean(area_err_arr))
        else:
            l2_mean = l2_median = linf = area_error = 0.0
    else:
        tri_area_vx2 = 0.0
        area_ratio = 0.0
        angle_deg = [0.0, 0.0, 0.0]
        l2_mean = l2_median = linf = area_error = 0.0

    stretched_nodes = int(stretched.sum())
    stretched_area_vx2 = float(stretched_nodes * step_u * step_v)
    iso: dict[str, Any] = {
        "version": 1,
        "step_vx": [step_u, step_v],
        "edges": edges,
        "within_10pct": within_10,
        "within_25pct": within_25,
        "median_abs_log_ratio": med_abs_log,
        "area_ratio": area_ratio,
        "angle_deg": angle_deg,
        "stretched_nodes": stretched_nodes,
        "stretched_area_vx2": stretched_area_vx2,
        "l2_mean": l2_mean,
        "l2_median": l2_median,
        "linf": linf,
        "area_error": area_error,
    }
    if voxel_um is not None and np.isfinite(voxel_um) and voxel_um > 0.0:
        iso["stretched_area_mm2"] = stretched_area_vx2 * (voxel_um / 1000.0) ** 2
    return {
        "isometry": iso,
        "valid_complete_quads": valid_complete_quads,
        "area_vx2": tri_area_vx2,
    }


def verify_vc_reader_tifxyz_conformance(tifxyz_dir: str | Path) -> dict[str, Any]:
    """Independent vc_reader & #2279 conformance verifier on a saved tifxyz directory."""
    p = Path(tifxyz_dir)
    for fname in ("x.tif", "y.tif", "z.tif", "meta.json"):
        if not (p / fname).exists():
            raise AssertionError(f"Missing required tifxyz file: {p / fname}")

    x = np.array(Image.open(p / "x.tif"))
    y = np.array(Image.open(p / "y.tif"))
    z = np.array(Image.open(p / "z.tif"))
    assert x.dtype == np.float32 and y.dtype == np.float32 and z.dtype == np.float32, "x/y/z must be float32"
    assert x.shape == y.shape == z.shape and x.ndim == 2, f"Mismatched shapes: {x.shape}, {y.shape}, {z.shape}"

    mask = None
    if (p / "mask.tif").exists():
        mask = np.array(Image.open(p / "mask.tif"))
        assert mask.dtype == np.uint8 and mask.shape == x.shape, f"Invalid mask.tif: {mask.dtype} {mask.shape}"
        assert set(np.unique(mask).tolist()).issubset({0, 255}), "mask.tif must contain only 0 and 255"

    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    assert meta.get("format") == "tifxyz", f"Expected format=tifxyz, got {meta.get('format')!r}"
    assert meta.get("type") == "seg", f"Expected type=seg, got {meta.get('type')!r}"
    assert isinstance(meta.get("uuid"), str) and len(meta["uuid"]) > 0
    scale = meta.get("scale")
    assert isinstance(scale, list) and len(scale) == 2 and all(isinstance(s, (int, float)) and s > 0 for s in scale)
    bbox = meta.get("bbox")
    assert isinstance(bbox, list) and len(bbox) == 2 and len(bbox[0]) == 3 and len(bbox[1]) == 3

    v = _valid_grid_mask(x, y, z, mask=mask)
    assert int(v.sum()) >= 3
    real_min = [float(x[v].min()), float(y[v].min()), float(z[v].min())]
    real_max = [float(x[v].max()), float(y[v].max()), float(z[v].max())]
    bbox_err = max(
        max(abs(bbox[0][k] - real_min[k]) for k in range(3)),
        max(abs(bbox[1][k] - real_max[k]) for k in range(3)),
    )
    assert bbox_err < 1e-2, f"meta.json bbox deviates from valid TIFF bounds by {bbox_err}"

    cs = vc_reader_check_scale_independent(x, y, z, scale=scale, mask=mask)
    iso_ind = compute_grid_isometry_2279_independent(x, y, z, scale=scale, mask=mask)
    iso_meta = meta.get("isometry")
    assert isinstance(iso_meta, dict) and iso_meta.get("version") == 1, "Missing #2279 isometry v1 object"
    assert abs(float(meta["area"]) - iso_ind["area_vx2"]) <= max(1e-2, 1e-5 * iso_ind["area_vx2"])
    assert abs(float(meta["area_vx2"]) - iso_ind["area_vx2"]) <= max(1e-2, 1e-5 * iso_ind["area_vx2"])

    req_keys = [
        "version", "step_vx", "edges", "within_10pct", "within_25pct",
        "median_abs_log_ratio", "area_ratio", "angle_deg",
        "stretched_nodes", "stretched_area_vx2",
        "l2_mean", "l2_median", "linf", "area_error",
    ]
    for k in req_keys:
        assert k in iso_meta, f"Missing #2279 isometry key: {k}"

    assert iso_meta["edges"] == iso_ind["isometry"]["edges"]
    assert iso_meta["stretched_nodes"] == iso_ind["isometry"]["stretched_nodes"]
    max_iso_diff = max(
        max(abs(float(iso_meta["step_vx"][k]) - iso_ind["isometry"]["step_vx"][k]) for k in range(2)),
        abs(float(iso_meta["within_10pct"]) - iso_ind["isometry"]["within_10pct"]),
        abs(float(iso_meta["within_25pct"]) - iso_ind["isometry"]["within_25pct"]),
        abs(float(iso_meta["median_abs_log_ratio"]) - iso_ind["isometry"]["median_abs_log_ratio"]),
        abs(float(iso_meta["area_ratio"]) - iso_ind["isometry"]["area_ratio"]),
        abs(float(iso_meta["stretched_area_vx2"]) - iso_ind["isometry"]["stretched_area_vx2"]),
        abs(float(iso_meta["l2_mean"]) - iso_ind["isometry"]["l2_mean"]),
        abs(float(iso_meta["l2_median"]) - iso_ind["isometry"]["l2_median"]),
        abs(float(iso_meta["linf"]) - iso_ind["isometry"]["linf"]),
        abs(float(iso_meta["area_error"]) - iso_ind["isometry"]["area_error"]),
        max(abs(float(iso_meta["angle_deg"][k]) - iso_ind["isometry"]["angle_deg"][k]) for k in range(3)),
    )
    return {
        "bbox_err_vx": bbox_err,
        "vc_check_scale": cs,
        "isometry_2279_max_diff": max_iso_diff,
        "isometry_2279": iso_ind["isometry"],
        "area_vx2": iso_ind["area_vx2"],
    }


def _clip_poly_halfplane(
    poly: list[tuple[float, float]],
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of 2D polygon against left half-plane of directed edge A->B."""
    if not poly:
        return []
    ex, ey = bx - ax, by - ay
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        px, py = poly[i]
        qx, qy = poly[(i + 1) % n]
        dp = ex * (py - ay) - ey * (px - ax)
        dq = ex * (qy - ay) - ey * (qx - ax)
        pin = dp >= -1e-12
        qin = dq >= -1e-12
        if pin and qin:
            out.append((qx, qy))
        elif pin and not qin:
            denom = dp - dq
            if abs(denom) > 1e-18:
                t = dp / denom
                out.append((px + t * (qx - px), py + t * (qy - py)))
        elif not pin and qin:
            denom = dp - dq
            if abs(denom) > 1e-18:
                t = dp / denom
                out.append((px + t * (qx - px), py + t * (qy - py)))
            out.append((qx, qy))
    return out


def _clip_tri_to_tri(
    subject: list[tuple[float, float]],
    clip_tri: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Clip subject polygon against CCW clip triangle."""
    poly = subject
    for i in range(3):
        ax, ay = clip_tri[i]
        bx, by = clip_tri[(i + 1) % 3]
        poly = _clip_poly_halfplane(poly, ax, ay, bx, by)
        if len(poly) < 3:
            return []
    return poly


def _poly_area_2d(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(0.5 * s)


def _exact_union_area_convex_polys(polys: list[list[tuple[float, float]]]) -> float:
    """Exact 2D union area of convex polygons via exact vertical-slab sweep (zero double-counting!)."""
    if not polys:
        return 0.0
    if len(polys) == 1:
        return _poly_area_2d(polys[0])

    # Collect all non-vertical edges
    edges: list[tuple[int, float, float, float, float]] = []
    xs: list[float] = []
    for pi, poly in enumerate(polys):
        n = len(poly)
        for i in range(n):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % n]
            xs.append(x0)
            if abs(x1 - x0) > 1e-14:
                if x0 < x1:
                    edges.append((pi, x0, y0, x1, y1))
                else:
                    edges.append((pi, x1, y1, x0, y0))

    # Add all x-coordinates of pairwise edge intersections between distinct polygons
    ne = len(edges)
    for i in range(ne):
        pi, ax, ay, bx, by = edges[i]
        d1x, d1y = bx - ax, by - ay
        for j in range(i + 1, ne):
            pj, cx, cy, dx, dy = edges[j]
            if pi == pj or bx <= cx or dx <= ax:
                continue
            d2x, d2y = dx - cx, dy - cy
            den = d1x * d2y - d1y * d2x
            if abs(den) <= 1e-15:
                continue
            t = ((cx - ax) * d2y - (cy - ay) * d2x) / den
            u = ((cx - ax) * d1y - (cy - ay) * d1x) / den
            if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                xs.append(ax + t * d1x)

    xs.sort()
    uniq_x = [xs[0]]
    for xv in xs[1:]:
        if xv - uniq_x[-1] > 1e-12:
            uniq_x.append(xv)

    total = 0.0
    n_polys = len(polys)
    for si in range(len(uniq_x) - 1):
        xa, xb = uniq_x[si], uniq_x[si + 1]
        dx = xb - xa
        if dx <= 1e-14:
            continue
        xm = 0.5 * (xa + xb)
        y_lo = [math.inf] * n_polys
        y_hi = [-math.inf] * n_polys
        for pi, x0, y0, x1, y1 in edges:
            if x0 <= xm <= x1:
                ym = y0 + (xm - x0) * (y1 - y0) / (x1 - x0)
                if ym < y_lo[pi]:
                    y_lo[pi] = ym
                if ym > y_hi[pi]:
                    y_hi[pi] = ym
        ivs = [(y_lo[p], y_hi[p]) for p in range(n_polys) if y_hi[p] > y_lo[p] + 1e-14]
        if not ivs:
            continue
        ivs.sort()
        cur_l, cur_r = ivs[0]
        cov_y = 0.0
        for l, r in ivs[1:]:
            if l <= cur_r:
                if r > cur_r:
                    cur_r = r
            else:
                cov_y += cur_r - cur_l
                cur_l, cur_r = l, r
        cov_y += cur_r - cur_l
        total += dx * cov_y
    return total


def _sample_src_grid_xyz_py(
    in_xyz: np.ndarray,
    in_valid: np.ndarray,
    sc: float,
    sr: float,
) -> np.ndarray | None:
    h, w = in_valid.shape
    if not (math.isfinite(sc) and math.isfinite(sr)):
        return None
    if sc < -1e-6 or sr < -1e-6 or sc > (w - 1) + 1e-6 or sr > (h - 1) + 1e-6:
        return None
    sc_c = min(max(sc, 0.0), w - 1.0)
    sr_c = min(max(sr, 0.0), h - 1.0)
    c0 = min(int(math.floor(sc_c)), w - 2)
    r0 = min(int(math.floor(sr_c)), h - 2)
    fc = min(max(sc_c - c0, 0.0), 1.0)
    fr = min(max(sr_c - r0, 0.0), 1.0)
    v00 = bool(in_valid[r0, c0])
    v01 = bool(in_valid[r0, c0 + 1])
    v10 = bool(in_valid[r0 + 1, c0])
    v11 = bool(in_valid[r0 + 1, c0 + 1])
    if (int(v00) + int(v01) + int(v10) + int(v11)) < 3:
        return None
    wts = (
        (r0, c0, v00, (1.0 - fc) * (1.0 - fr)),
        (r0, c0 + 1, v01, fc * (1.0 - fr)),
        (r0 + 1, c0, v10, (1.0 - fc) * fr),
        (r0 + 1, c0 + 1, v11, fc * fr),
    )
    sw = 0.0
    out = np.zeros(3, dtype=np.float64)
    for rr, cc, ok, wt in wts:
        if ok and wt > 0.0:
            sw += wt
            out += wt * in_xyz[rr, cc]
    if sw <= 1e-12:
        return None
    return out / sw


def verify_corresp_orientation_and_union_coverage(
    in_x: np.ndarray,
    in_y: np.ndarray,
    in_z: np.ndarray,
    out_x: np.ndarray,
    out_y: np.ndarray,
    out_z: np.ndarray,
    corresp_path: str | Path,
    out_step_vx: float,
    in_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Independent 100%-face verification of FCR1 correspondence against saved output TIFFs:
    1. Proves FCR1 barycentric coordinates reproduce saved f32 TIFFs (anti-tamper check);
    2. Checks 100% of retained output faces (complete + 3-corner) for:
       - source-chart orientation (det_src > 1e-9),
       - same source connected component,
       - 3D normal agreement (dot(n_out, n_src_sum) > 0),
       - local 3D jump + source-chart continuity (no hole/crease bridging!);
    3. Computes EXACT 2D clipped union area coverage in source (col, row) space weighted by 3D source triangle area.
    """
    src = extract_trimesh_from_grid(in_x, in_y, in_z, mask=in_mask)
    out_m = extract_trimesh_from_grid(out_x, out_y, out_z, step_override=out_step_vx)
    fcr = read_corresp_bin(Path(corresp_path))
    assert (fcr["out_height"], fcr["out_width"]) == out_x.shape, "FCR1 shape mismatch with output TIFFs"

    rc = out_m["grid_rc"]
    ot = out_m["tris"]
    nt_out = len(ot)
    nt_src = len(src["tris"])
    if nt_out == 0 or nt_src == 0:
        return {
            "n_out_tris_checked": nt_out,
            "fcr_max_3d_mismatch_vx": float("nan"),
            "source_chart_flipped_tris": 0,
            "component_mismatch_tris": 0,
            "normal_mismatch_tris": 0,
            "continuity_failed_tris": 0,
            "min_det_src": float("nan"),
            "union_coverage_3d_area_frac": 0.0,
        }

    wt = fcr["winner_tri"][rc[:, 0], rc[:, 1]]
    w0 = fcr["w0"][rc[:, 0], rc[:, 1]]
    w1 = fcr["w1"][rc[:, 0], rc[:, 1]]
    w2 = 1.0 - w0 - w1
    if np.any(wt >= nt_src) or np.any(w0 < -1e-7) or np.any(w1 < -1e-7) or np.any(w2 < -1e-7):
        raise AssertionError("Invalid winner_tri or negative barycentric weight in FCR1!")

    # Reconstruct 3D positions & (col, row) INDEPENDENTLY from src_tris[wt] and (w0, w1, w2)!
    st_v = src["tris"][wt]  # (nv_out, 3)
    p0 = src["pos3d"][st_v[:, 0]]
    p1 = src["pos3d"][st_v[:, 1]]
    p2 = src["pos3d"][st_v[:, 2]]
    p_rec = (w0[:, None] * p0 + w1[:, None] * p1 + w2[:, None] * p2).astype(np.float32).astype(np.float64)
    fcr_max_3d_mismatch = float(np.max(np.linalg.norm(out_m["pos3d"] - p_rec, axis=-1)))

    rc0 = src["grid_rc"][st_v[:, 0]].astype(np.float64)
    rc1 = src["grid_rc"][st_v[:, 1]].astype(np.float64)
    rc2 = src["grid_rc"][st_v[:, 2]].astype(np.float64)
    sr_v = w0 * rc0[:, 0] + w1 * rc1[:, 0] + w2 * rc2[:, 0]
    sc_v = w0 * rc0[:, 1] + w1 * rc1[:, 1] + w2 * rc2[:, 1]
    comp_v = src["comp_id"][st_v[:, 0]]
    nrm_v = src["tri_normals"][wt]

    # 1. Source-chart orientation across 100% of retained output faces
    u0, v0 = sc_v[ot[:, 0]], sr_v[ot[:, 0]]
    u1, v1 = sc_v[ot[:, 1]], sr_v[ot[:, 1]]
    u2, v2 = sc_v[ot[:, 2]], sr_v[ot[:, 2]]
    det_src = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    flipped_cnt = int(np.sum((~np.isfinite(det_src)) | (det_src <= 1e-9)))
    min_det_src = float(np.nanmin(det_src))

    # 2. Connected component check
    comp_bad = int(np.sum((comp_v[ot[:, 0]] != comp_v[ot[:, 1]]) | (comp_v[ot[:, 0]] != comp_v[ot[:, 2]])))

    # 3. 3D normal agreement check
    op0, op1, op2 = out_m["pos3d"][ot[:, 0]], out_m["pos3d"][ot[:, 1]], out_m["pos3d"][ot[:, 2]]
    n_out = np.cross(op1 - op0, op2 - op0)
    n_src_sum = nrm_v[ot[:, 0]] + nrm_v[ot[:, 1]] + nrm_v[ot[:, 2]]
    dot_n = np.einsum("ij,ij->i", n_out, n_src_sum)
    nrm_bad = int(np.sum((~np.isfinite(dot_n)) | (dot_n <= 0.0)))

    # 4. Exact 3D jump + FULL active-source-triangle edge coverage on all 3 edges of EVERY output face!
    orth_lim2 = (2.8 * out_step_vx) ** 2 + 1e-6
    diag_lim2 = (2.8 * math.sqrt(2.0) * out_step_vx) ** 2 + 1e-6
    in_valid = _valid_grid_mask(in_x, in_y, in_z, mask=in_mask)
    in_xyz = np.stack([np.asarray(in_x, dtype=np.float64), np.asarray(in_y, dtype=np.float64), np.asarray(in_z, dtype=np.float64)], axis=-1)
    h_in, w_in = in_x.shape
    ch_in, cw_in = max(h_in - 1, 0), max(w_in - 1, 0)

    # Exact 4-bit active-source-triangle coverage mask per unit cell (mirrors Rust build_source_cell_tri_mask!)
    cell_mask = np.zeros((ch_in, cw_in), dtype=np.uint8)
    s_rc0 = src["grid_rc"][src["tris"][:, 0]]
    s_rc1 = src["grid_rc"][src["tris"][:, 1]]
    s_rc2 = src["grid_rc"][src["tris"][:, 2]]
    sr0_t = np.minimum(np.minimum(s_rc0[:, 0], s_rc1[:, 0]), s_rc2[:, 0])
    sc0_t = np.minimum(np.minimum(s_rc0[:, 1], s_rc1[:, 1]), s_rc2[:, 1])
    c_bits = (
        (1 << ((s_rc0[:, 0] - sr0_t) * 2 + (s_rc0[:, 1] - sc0_t)))
        | (1 << ((s_rc1[:, 0] - sr0_t) * 2 + (s_rc1[:, 1] - sc0_t)))
        | (1 << ((s_rc2[:, 0] - sr0_t) * 2 + (s_rc2[:, 1] - sc0_t)))
    )
    tri_bit = np.zeros(nt_src, dtype=np.uint8)
    tri_bit[c_bits == 0b1011] = 1
    tri_bit[c_bits == 0b1101] = 2
    tri_bit[c_bits == 0b0111] = 4
    tri_bit[c_bits == 0b1110] = 8
    np.bitwise_or.at(cell_mask, (sr0_t, sc0_t), tri_bit)

    def _pt_in_active_src_tri(sc_p: float, sr_p: float) -> bool:
        eps = 1e-6
        if sc_p < -eps or sr_p < -eps or sc_p > cw_in + eps or sr_p > ch_in + eps:
            return False
        cb = min(max(int(math.floor(sc_p)), 0), cw_in - 1)
        rb = min(max(int(math.floor(sr_p)), 0), ch_in - 1)
        for r0i in (rb, rb - 1, rb + 1):
            if r0i < 0 or r0i >= ch_in:
                continue
            fr = sr_p - r0i
            if fr < -eps or fr > 1.0 + eps:
                continue
            for c0i in (cb, cb - 1, cb + 1):
                if c0i < 0 or c0i >= cw_in:
                    continue
                fc = sc_p - c0i
                if fc < -eps or fc > 1.0 + eps:
                    continue
                m_val = int(cell_mask[r0i, c0i])
                if m_val == 0:
                    continue
                if (m_val & 1) and fc >= fr - eps:
                    return True
                if (m_val & 2) and fr >= fc - eps:
                    return True
                if (m_val & 4) and (fc + fr) <= 1.0 + eps:
                    return True
                if (m_val & 8) and (fc + fr) >= 1.0 - eps:
                    return True
        return False

    def _edge_full_valid_coverage(sc0_e: float, sr0_e: float, sc1_e: float, sr1_e: float, pu_e: np.ndarray, pv_e: np.ndarray, d3d_e: float) -> bool:
        dsc_e, dsr_e = sc1_e - sc0_e, sr1_e - sr0_e
        # Fast path: endpoints inside same complete-quad unit cell (cell_mask == 3) -> convex full coverage!
        c0f, r0f = int(math.floor(sc0_e)), int(math.floor(sr0_e))
        c1f, r1f = int(math.floor(sc1_e)), int(math.floor(sr1_e))
        if c0f == c1f and r0f == r1f and 0 <= r0f < ch_in and 0 <= c0f < cw_in and (cell_mask[r0f, c0f] & 3) == 3:
            return True
        ts = [0.0, 1.0]
        for v0_f, v1_f in ((sc0_e, sc1_e), (sr0_e, sr1_e), (sc0_e - sr0_e, sc1_e - sr1_e), (sc0_e + sr0_e, sc1_e + sr1_e)):
            dv_f = v1_f - v0_f
            if abs(dv_f) <= 1e-12:
                continue
            lo = int(math.ceil(min(v0_f, v1_f)))
            hi = int(math.floor(max(v0_f, v1_f)))
            if hi - lo > 1024:
                return False
            for k_i in range(lo, hi + 1):
                t_val = (k_i - v0_f) / dv_f
                if 1e-9 < t_val < 1.0 - 1e-9:
                    ts.append(t_val)
        ts.sort()
        prev_t = 0.0
        prev_pt = pu_e
        plen = 0.0
        chk_path = math.hypot(dsc_e, dsr_e) > 1.5
        for t1 in ts[1:]:
            if t1 - prev_t <= 1e-9:
                continue
            tm = 0.5 * (prev_t + t1)
            mc = sc0_e + tm * dsc_e
            mr = sr0_e + tm * dsr_e
            if not _pt_in_active_src_tri(mc, mr):
                return False
            if chk_path:
                q = _sample_src_grid_xyz_py(in_xyz, in_valid, mc, mr)
                if q is None:
                    return False
                plen += float(np.linalg.norm(q - prev_pt))
                prev_pt = q
            prev_t = t1
        if chk_path:
            plen += float(np.linalg.norm(pv_e - prev_pt))
            if plen > 3.0 * max(d3d_e, out_step_vx):
                return False
        return True

    cont_bad_mask = np.zeros(nt_out, dtype=bool)
    for ea, eb in ((0, 1), (1, 2), (2, 0)):
        va = ot[:, ea]
        vb = ot[:, eb]
        d3d2 = np.sum((out_m["pos3d"][vb] - out_m["pos3d"][va]) ** 2, axis=-1)
        is_diag = (rc[va, 0] != rc[vb, 0]) & (rc[va, 1] != rc[vb, 1])
        lim2 = np.where(is_diag, diag_lim2, orth_lim2)
        cont_bad_mask |= (~np.isfinite(d3d2)) | (d3d2 > lim2)

        # Vectorized fast-path: edges whose 2 endpoints stay inside the SAME complete-quad cell or adjacent complete-quad cells
        sc_a, sr_a = sc_v[va], sr_v[va]
        sc_b, sr_b = sc_v[vb], sr_v[vb]
        rmin_e = np.clip(np.floor(np.minimum(sr_a, sr_b)).astype(np.int64), 0, max(ch_in - 1, 0))
        rmax_e = np.clip(np.floor(np.maximum(sr_a, sr_b)).astype(np.int64), 0, max(ch_in - 1, 0))
        cmin_e = np.clip(np.floor(np.minimum(sc_a, sc_b)).astype(np.int64), 0, max(cw_in - 1, 0))
        cmax_e = np.clip(np.floor(np.maximum(sc_a, sc_b)).astype(np.int64), 0, max(cw_in - 1, 0))
        # Exact convexity shortcut: if the 2x2 cell bounding box of the edge has ALL cells complete (mask&3 == 3)
        # AND d_src <= 1.5 (no crease-path check needed), then EVERY point on the straight segment is 100% covered!
        d_src_arr = np.hypot(sc_b - sc_a, sr_b - sr_a)
        in_1x1 = (rmin_e == rmax_e) & (cmin_e == cmax_e) & ((cell_mask[rmin_e, cmin_e] & 3) == 3)
        in_2x2 = (
            (rmax_e - rmin_e <= 1) & (cmax_e - cmin_e <= 1) & (d_src_arr <= 1.5)
            & ((cell_mask[rmin_e, cmin_e] & 3) == 3)
            & ((cell_mask[rmin_e, cmax_e] & 3) == 3)
            & ((cell_mask[rmax_e, cmin_e] & 3) == 3)
            & ((cell_mask[rmax_e, cmax_e] & 3) == 3)
        )
        need_exact = np.nonzero((~cont_bad_mask) & (~in_1x1) & (~in_2x2))[0]
        for idx_t in need_exact:
            u_i, v_i = int(va[idx_t]), int(vb[idx_t])
            if not _edge_full_valid_coverage(
                float(sc_v[u_i]), float(sr_v[u_i]),
                float(sc_v[v_i]), float(sr_v[v_i]),
                out_m["pos3d"][u_i], out_m["pos3d"][v_i],
                math.sqrt(float(d3d2[idx_t])),
            ):
                cont_bad_mask[idx_t] = True
    cont_bad = int(cont_bad_mask.sum())

    # 5. Exact 2D clipped union area coverage in source (col, row) space weighted by 3D source triangle area!
    # Bucket every valid positive-det output triangle by integer source cell (r0, c0) bbox.
    buckets: dict[int, list[int]] = {}
    out_c_min = np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int64)
    out_c_max = np.floor(np.maximum(np.maximum(u0, u1), u2)).astype(np.int64)
    out_r_min = np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int64)
    out_r_max = np.floor(np.maximum(np.maximum(v0, v1), v2)).astype(np.int64)
    out_c_min = np.clip(out_c_min, 0, max(w_in - 2, 0))
    out_c_max = np.clip(out_c_max, 0, max(w_in - 2, 0))
    out_r_min = np.clip(out_r_min, 0, max(h_in - 2, 0))
    out_r_max = np.clip(out_r_max, 0, max(h_in - 2, 0))

    stride_c = max(w_in - 1, 1)
    for k in range(nt_out):
        if det_src[k] <= 1e-9 or not np.isfinite(det_src[k]):
            continue
        r0k, r1k = int(out_r_min[k]), int(out_r_max[k])
        c0k, c1k = int(out_c_min[k]), int(out_c_max[k])
        # Safety cap against corrupted huge spanning triangles
        if (r1k - r0k + 1) * (c1k - c0k + 1) > 4096:
            continue
        for rr in range(r0k, r1k + 1):
            base = rr * stride_c
            for cc in range(c0k, c1k + 1):
                key = base + cc
                lst = buckets.get(key)
                if lst is None:
                    buckets[key] = [k]
                else:
                    lst.append(k)

    # Precompute 3D area & source-grid triangle vertices for each source triangle
    sp0 = src["pos3d"][src["tris"][:, 0]]
    sp1 = src["pos3d"][src["tris"][:, 1]]
    sp2 = src["pos3d"][src["tris"][:, 2]]
    src_a3 = 0.5 * np.linalg.norm(np.cross(sp1 - sp0, sp2 - sp0), axis=-1)
    tot_a3 = float(src_a3.sum())
    src_rc0 = src["grid_rc"][src["tris"][:, 0]]
    src_rc1 = src["grid_rc"][src["tris"][:, 1]]
    src_rc2 = src["grid_rc"][src["tris"][:, 2]]

    cov_a3 = 0.0
    for t in range(nt_src):
        r0t = int(min(src_rc0[t, 0], src_rc1[t, 0], src_rc2[t, 0]))
        c0t = int(min(src_rc0[t, 1], src_rc1[t, 1], src_rc2[t, 1]))
        cands = buckets.get(r0t * stride_c + c0t)
        if not cands:
            continue
        # Ensure CCW clip triangle in (col, row) space
        ax, ay = float(src_rc0[t, 1]), float(src_rc0[t, 0])
        bx, by = float(src_rc1[t, 1]), float(src_rc1[t, 0])
        cx, cy = float(src_rc2[t, 1]), float(src_rc2[t, 0])
        if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0.0:
            bx, by, cx, cy = cx, cy, bx, by
        clip_t = [(ax, ay), (bx, by), (cx, cy)]
        clipped: list[list[tuple[float, float]]] = []
        for k in cands:
            subj = [(float(u0[k]), float(v0[k])), (float(u1[k]), float(v1[k])), (float(u2[k]), float(v2[k]))]
            poly = _clip_tri_to_tri(subj, clip_t)
            if len(poly) >= 3 and _poly_area_2d(poly) > 1e-12:
                clipped.append(poly)
        if not clipped:
            continue
        if len(clipped) == 1:
            u_area = _poly_area_2d(clipped[0])
        else:
            u_area = _exact_union_area_convex_polys(clipped)
        frac = min(max(u_area / 0.5, 0.0), 1.0)
        cov_a3 += frac * float(src_a3[t])

    union_cov_frac = (cov_a3 / tot_a3) if tot_a3 > 0.0 else 0.0
    return {
        "n_out_tris_checked": int(nt_out),
        "fcr_max_3d_mismatch_vx": fcr_max_3d_mismatch,
        "source_chart_flipped_tris": flipped_cnt,
        "component_mismatch_tris": comp_bad,
        "normal_mismatch_tris": nrm_bad,
        "continuity_failed_tris": cont_bad,
        "min_det_src": min_det_src,
        "union_coverage_3d_area_frac": float(union_cov_frac),
    }


def _downsample_grid_2x_py(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror Rust mesh::downsample_grid_2x_with_src exactly for FLI1 independent verification."""
    h, w = x.shape
    ch = (h + 1) // 2
    cw = (w + 1) // 2
    cx = np.full((ch, cw), -1.0, dtype=np.float32)
    cy = np.full((ch, cw), -1.0, dtype=np.float32)
    cz = np.full((ch, cw), -1.0, dtype=np.float32)
    cv = np.zeros((ch, cw), dtype=bool)
    src_idx = np.full((ch, cw), -1, dtype=np.int64)
    for r in range(ch):
        for c in range(cw):
            fr = min(2 * r, h - 1)
            fc = min(2 * c, w - 1)
            picked = -1
            for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                rr, cc = fr + dr, fc + dc
                if rr < h and cc < w and valid[rr, cc]:
                    picked = rr * w + cc
                    break
            if picked >= 0:
                pr, pc = picked // w, picked % w
                cx[r, c] = x[pr, pc]
                cy[r, c] = y[pr, pc]
                cz[r, c] = z[pr, pc]
                cv[r, c] = True
                src_idx[r, c] = picked
    return cx, cy, cz, cv, src_idx


def verify_multilevel_init_uv(
    in_x: np.ndarray,
    in_y: np.ndarray,
    in_z: np.ndarray,
    init_ux: np.ndarray,
    init_uy: np.ndarray,
    level_init_path: str | Path,
    in_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Independently verify that EVERY pyramid level in FLI1 started from restricted warped
    --init-uv (even-node injection), NEVER from unwarped grid UV!
    """
    records = read_level_init_bin(Path(level_init_path))
    assert len(records) >= 1, "Empty FLI1 file"

    valid = _valid_grid_mask(in_x, in_y, in_z, mask=in_mask)
    cur_x = np.asarray(in_x, dtype=np.float32)
    cur_y = np.asarray(in_y, dtype=np.float32)
    cur_z = np.asarray(in_z, dtype=np.float32)
    cur_v = valid.copy()

    fine_m = extract_trimesh_from_grid(cur_x, cur_y, cur_z, mask=cur_v)
    assert len(init_ux) == len(fine_m["pos3d"])

    # Build expected pyramid restricted UVs independently
    levels_uv: list[tuple[np.ndarray, np.ndarray]] = [(init_ux.copy(), init_uy.copy())]
    cur_m = fine_m
    cur_ux, cur_uy = init_ux.copy(), init_uy.copy()
    max_lvl = max(rec["level"] for rec in records)

    for _lvl in range(1, max_lvl + 1):
        nx, ny, nz, nv, src_idx = _downsample_grid_2x_py(cur_x, cur_y, cur_z, cur_v)
        next_m = extract_trimesh_from_grid(nx, ny, nz, mask=nv)
        # Map fine grid cell -> fine active vertex index
        fh, fw = cur_x.shape
        cell_to_v = np.full(fh * fw, -1, dtype=np.int64)
        f_rc = cur_m["grid_rc"]
        cell_to_v[f_rc[:, 0] * fw + f_rc[:, 1]] = np.arange(len(f_rc), dtype=np.int64)

        n_rc = next_m["grid_rc"]
        c_ux = np.empty(len(n_rc), dtype=np.float64)
        c_uy = np.empty(len(n_rc), dtype=np.float64)
        for ci in range(len(n_rc)):
            cr, cc = int(n_rc[ci, 0]), int(n_rc[ci, 1])
            s_cell = int(src_idx[cr, cc])
            fv = int(cell_to_v[s_cell]) if s_cell >= 0 else -1
            if fv < 0:
                raise AssertionError(f"Coarse vertex {ci} at level {_lvl} missing fine parent")
            c_ux[ci] = cur_ux[fv]
            c_uy[ci] = cur_uy[fv]
        levels_uv.append((c_ux, c_uy))
        cur_x, cur_y, cur_z, cur_v = nx, ny, nz, nv
        cur_m = next_m
        cur_ux, cur_uy = c_ux, c_uy

    max_diff = 0.0
    checked_levels = []
    for rec in records:
        lvl = rec["level"]
        exp_u, exp_v = levels_uv[lvl]
        assert len(rec["ux"]) == len(exp_u), f"Level {lvl} nv mismatch: {len(rec['ux'])} vs {len(exp_u)}"
        du = float(np.max(np.abs(rec["ux"] - exp_u)))
        dv = float(np.max(np.abs(rec["uy"] - exp_v)))
        max_diff = max(max_diff, du, dv)
        checked_levels.append({"level": lvl, "nv": len(exp_u), "max_abs_diff": max(du, dv)})
    return {
        "num_levels_checked": len(records),
        "max_abs_diff": max_diff,
        "levels": checked_levels,
    }


def _point_to_triangles_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance from one 3D point p (3,) to K finite 3D triangles (K, 3).
    Ericson (Real-Time Collision Detection §5.1.5) exact Voronoi-region projection.
    """
    ab = b - a
    ac = c - a
    ap = p[None, :] - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = 1.0 / np.maximum(va + vb + vc, 1e-30)
    v_f = vb * denom
    w_f = vc * denom
    closest = a + ab * v_f[:, None] + ac * w_f[:, None]

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m_a] = a[m_a]

    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    closest[m_b] = b[m_b]

    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        t = d1[m_ab] / np.maximum(d1[m_ab] - d3[m_ab], 1e-30)
        closest[m_ab] = a[m_ab] + t[:, None] * ab[m_ab]

    m_c = (~m_a) & (~m_b) & (~m_ab) & (d6 >= 0.0) & (d5 <= d6)
    closest[m_c] = c[m_c]

    m_ac = (~m_a) & (~m_b) & (~m_ab) & (~m_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        t = d2[m_ac] / np.maximum(d2[m_ac] - d6[m_ac], 1e-30)
        closest[m_ac] = a[m_ac] + t[:, None] * ac[m_ac]

    m_bc = (~m_a) & (~m_b) & (~m_ab) & (~m_c) & (~m_ac) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        num = d4[m_bc] - d3[m_bc]
        den = np.maximum(num + (d5[m_bc] - d6[m_bc]), 1e-30)
        t = num / den
        closest[m_bc] = b[m_bc] + t[:, None] * (c[m_bc] - b[m_bc])

    diff = closest - p[None, :]
    return np.einsum("ij,ij->i", diff, diff)


def measure_post_f32_surface_distance(
    out_x: np.ndarray,
    out_y: np.ndarray,
    out_z: np.ndarray,
    src_pos3d: np.ndarray,
    src_tris: np.ndarray,
    max_exact_check_verts: int | None = None,
) -> dict[str, Any]:
    """Exact independent Euclidean distance from serialized float32 output vertices to the
    nearest finite source 3D triangle, with BOTH pointwise and global IEEE-754 float32 half-ULP checks!
    """
    xf = np.asarray(out_x, dtype=np.float64)
    yf = np.asarray(out_y, dtype=np.float64)
    zf = np.asarray(out_z, dtype=np.float64)
    valid = _valid_grid_mask(xf, yf, zf)
    pts = np.stack([xf[valid], yf[valid], zf[valid]], axis=-1)
    n_tot = len(pts)
    if n_tot == 0 or len(src_tris) == 0:
        return {
            "n_checked": 0,
            "n_total_valid": int(n_tot),
            "max_dist_vx": float("nan"),
            "mean_dist_vx": float("nan"),
            "p99_dist_vx": float("nan"),
            "f32_ulp_euclid_bound_vx": float("nan"),
            "n_exceed_pointwise_ulp": 0,
            "max_pointwise_excess_vx": float("nan"),
        }

    if max_exact_check_verts is not None and n_tot > max_exact_check_verts:
        idx_sub = np.linspace(0, n_tot - 1, max_exact_check_verts, dtype=np.int64)
        pts_chk = pts[idx_sub]
    else:
        pts_chk = pts

    a = src_pos3d[src_tris[:, 0]]
    b = src_pos3d[src_tris[:, 1]]
    c = src_pos3d[src_tris[:, 2]]
    centroids = (a + b + c) / 3.0
    tri_radii = np.maximum(
        np.linalg.norm(a - centroids, axis=-1),
        np.maximum(np.linalg.norm(b - centroids, axis=-1), np.linalg.norm(c - centroids, axis=-1)),
    )
    max_tri_rad = float(tri_radii.max())

    tree = cKDTree(centroids)
    k_init = min(8, len(centroids))
    _, nn_idx = tree.query(pts_chk, k=k_init, workers=1)
    if k_init == 1:
        nn_idx = nn_idx[:, None]

    # Pointwise exact IEEE-754 float32 half-ULP Euclidean bound for EVERY vertex i!
    ulp_vec = np.spacing(pts_chk.astype(np.float32)).astype(np.float64)
    pointwise_bounds = 0.5 * np.linalg.norm(ulp_vec, axis=-1)
    f32_bound = float(np.max(pointwise_bounds))

    dists = np.empty(len(pts_chk), dtype=np.float64)
    for i in range(len(pts_chk)):
        p = pts_chk[i]
        init_t = nn_idx[i]
        d2_init = _point_to_triangles_dist_sq(p, a[init_t], b[init_t], c[init_t])
        best_d = float(np.sqrt(d2_init.min()))
        if best_d > 1e-12:
            cand = tree.query_ball_point(p, r=best_d + max_tri_rad + 1e-9)
            if len(cand) > k_init:
                cand_arr = np.asarray(cand, dtype=np.int64)
                d2_all = _point_to_triangles_dist_sq(p, a[cand_arr], b[cand_arr], c[cand_arr])
                best_d = min(best_d, float(np.sqrt(d2_all.min())))
        dists[i] = best_d

    excess = dists - pointwise_bounds
    n_exceed = int(np.sum(dists > pointwise_bounds))
    return {
        "n_checked": int(len(pts_chk)),
        "n_total_valid": int(n_tot),
        "max_dist_vx": float(dists.max()),
        "mean_dist_vx": float(dists.mean()),
        "p99_dist_vx": float(np.percentile(dists, 99)),
        "f32_ulp_euclid_bound_vx": f32_bound,
        "n_exceed_pointwise_ulp": n_exceed,
        "max_pointwise_excess_vx": float(np.max(excess)),
    }


def rasterize_uv_python(
    pos3d: np.ndarray,
    tris: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    step_vx: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent pure-Python barycentric rasterizer for scoring SciPy SLIM's serialized tifxyz grid."""
    min_u = float(np.min(ux))
    max_u = float(np.max(ux))
    min_v = float(np.min(uy))
    max_v = float(np.max(uy))
    ow = int(math.floor((max_u - min_u) / step_vx)) + 3
    oh = int(math.floor((max_v - min_v) / step_vx)) + 3
    ox = np.full((oh, ow), -1.0, dtype=np.float32)
    oy = np.full((oh, ow), -1.0, dtype=np.float32)
    oz = np.full((oh, ow), -1.0, dtype=np.float32)
    u_orig = min_u - step_vx
    v_orig = min_v - step_vx

    for t in range(len(tris)):
        i0, i1, i2 = int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2])
        x0, y0 = float(ux[i0]), float(uy[i0])
        x1, y1 = float(ux[i1]), float(uy[i1])
        x2, y2 = float(ux[i2]), float(uy[i2])
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        inv_den = 1.0 / den
        c_lo = max(0, int(math.floor((min(x0, x1, x2) - u_orig) / step_vx)))
        c_hi = min(ow - 1, int(math.ceil((max(x0, x1, x2) - u_orig) / step_vx)))
        r_lo = max(0, int(math.floor((min(y0, y1, y2) - v_orig) / step_vx)))
        r_hi = min(oh - 1, int(math.ceil((max(y0, y1, y2) - v_orig) / step_vx)))
        p0, p1, p2 = pos3d[i0], pos3d[i1], pos3d[i2]
        for r in range(r_lo, r_hi + 1):
            py = v_orig + r * step_vx
            for c in range(c_lo, c_hi + 1):
                px = u_orig + c * step_vx
                l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * inv_den
                if l0 < -1e-7:
                    continue
                l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * inv_den
                if l1 < -1e-7:
                    continue
                l2 = 1.0 - l0 - l1
                if l2 < -1e-7:
                    continue
                w0, w1, w2 = max(0.0, l0), max(0.0, l1), max(0.0, l2)
                ws = w0 + w1 + w2
                w0 /= ws; w1 /= ws; w2 /= ws
                ox[r, c] = np.float32(w0 * p0[0] + w1 * p1[0] + w2 * p2[0])
                oy[r, c] = np.float32(w0 * p0[1] + w1 * p1[1] + w2 * p2[1])
                oz[r, c] = np.float32(w0 * p0[2] + w1 * p1[2] + w2 * p2[2])
    return ox, oy, oz


def scipy_slim_reference(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    max_iters: int = 20,
    rel_tol: float = 1e-3,
    mask: np.ndarray | None = None,
    target_esd: float | None = None,
    rasterize_grid: bool = False,
) -> dict[str, Any]:
    """Independent Python/SciPy sparse-direct SLIM reference:
    - Exact same full-quad + 3-corner boundary triangle mesh as flatxyz;
    - Independent library SVD via numpy.linalg.svd (not closed-form);
    - Single LU factorization (`scipy.sparse.linalg.factorized`) reused for both U and V;
    - Matching increment-form proximal regularization (L + eps I, zero origin bias);
    - Optional serialized tifxyz grid rasterization and scoring at declared step_vx.
    """
    t0 = time.perf_counter()
    m = extract_trimesh_from_grid(x, y, z, mask=mask)
    pos3d = m["pos3d"]
    tris = m["tris"]
    ux = m["ux_grid"].copy()
    uy = m["uy_grid"].copy()
    nv = len(pos3d)
    nt = len(tris)
    if nt == 0:
        raise ValueError("Empty triangle mesh for scipy_slim_reference")

    p0 = pos3d[tris[:, 0]]
    p1 = pos3d[tris[:, 1]]
    p2 = pos3d[tris[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=-1)
    xhat = e1 / np.maximum(l1[:, None], 1e-12)
    x2 = np.einsum("ij,ij->i", e2, xhat)
    perp = e2 - x2[:, None] * xhat
    y2 = np.linalg.norm(perp, axis=-1)
    area = 0.5 * l1 * y2
    tot_area = float(area.sum())
    gx = np.stack([-1.0 / l1, 1.0 / l1, np.zeros_like(l1)], axis=-1)
    gy = np.stack([(x2 - l1) / (l1 * y2), -x2 / (l1 * y2), 1.0 / y2], axis=-1)

    labels = m["comp_id"]
    n_comp = int(labels.max()) + 1
    anchors = np.array([int(np.nonzero(labels == c)[0][0]) for c in range(n_comp)], dtype=np.int64)
    free_mask = np.ones(nv, dtype=bool)
    free_mask[anchors] = False
    free_idx = np.nonzero(free_mask)[0]
    n_free = len(free_idx)
    prox_eps = 1e-9 * max(tot_area / max(nv, 1), 1e-12)
    prox_eye = sp_eye(n_free, format="csc", dtype=np.float64) * prox_eps

    def eval_e(ux_v: np.ndarray, uy_v: np.ndarray):
        j00 = np.sum(ux_v[tris] * gx, axis=1)
        j01 = np.sum(ux_v[tris] * gy, axis=1)
        j10 = np.sum(uy_v[tris] * gx, axis=1)
        j11 = np.sum(uy_v[tris] * gy, axis=1)
        det = j00 * j11 - j01 * j10
        fl = int(np.sum((~np.isfinite(det)) | (det <= 1e-12)))
        if fl > 0:
            return np.inf, fl, (j00, j01, j10, j11)
        frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        e = float(np.sum(area * 0.5 * frob2 * (1.0 + 1.0 / (det * det))) / tot_area)
        return e, 0, (j00, j01, j10, j11)

    init_e, fl0, _ = eval_e(ux, uy)
    if fl0 > 0:
        raise ValueError(f"Initial grid UV has {fl0} flipped triangles")
    cur_e = init_e

    tri_rows = np.repeat(tris, 3, axis=1).ravel()
    tri_cols = np.tile(tris, (1, 3)).ravel()

    iters_done = 0
    for it in range(max_iters):
        if target_esd is not None and cur_e <= target_esd:
            break
        iters_done = it + 1
        _, _, (j00, j01, j10, j11) = eval_e(ux, uy)
        J = np.stack([np.stack([j00, j01], axis=-1), np.stack([j10, j11], axis=-1)], axis=-2)
        U, S, Vt = np.linalg.svd(J)
        det_u = U[:, 0, 0] * U[:, 1, 1] - U[:, 0, 1] * U[:, 1, 0]
        flip_u = det_u < 0.0
        if np.any(flip_u):
            U[flip_u, :, 1] *= -1.0
            Vt[flip_u, 1, :] *= -1.0
        R = U @ Vt
        V = np.swapaxes(Vt, -1, -2)

        s1 = np.clip(S[:, 0], 1e-3, 1e3)
        s2 = np.clip(S[:, 1], 1e-3, 1e3)
        w1_sq = ((s1 + 1.0) * (s1 * s1 + 1.0)) / (2.0 * s1 ** 3)
        w2_sq = ((s2 + 1.0) * (s2 * s2 + 1.0)) / (2.0 * s2 ** 3)

        v00, v01, v10, v11 = V[:, 0, 0], V[:, 0, 1], V[:, 1, 0], V[:, 1, 1]
        m00 = area * (w1_sq * v00 * v00 + w2_sq * v01 * v01)
        m01 = area * (w1_sq * v00 * v10 + w2_sq * v01 * v11)
        m11 = area * (w1_sq * v10 * v10 + w2_sq * v11 * v11)

        mg0 = m00[:, None] * gx + m01[:, None] * gy
        mg1 = m01[:, None] * gx + m11[:, None] * gy

        L_blk = gx[:, :, None] * mg0[:, None, :] + gy[:, :, None] * mg1[:, None, :]
        L = coo_matrix((L_blk.ravel(), (tri_rows, tri_cols)), shape=(nv, nv)).tocsc()
        L_ff = L[free_idx][:, free_idx] + prox_eye

        bx = np.zeros(nv, dtype=np.float64)
        by = np.zeros(nv, dtype=np.float64)
        np.add.at(bx, tris, mg0 * R[:, 0, 0:1] + mg1 * R[:, 0, 1:2])
        np.add.at(by, tris, mg0 * R[:, 1, 0:1] + mg1 * R[:, 1, 1:2])

        # Increment-form proximal solve: (L_ff + eps I) du_f = (b - L u)_f (zero origin bias!)
        res_x = (bx - L @ ux)[free_idx]
        res_y = (by - L @ uy)[free_idx]

        solve_lu = factorized(L_ff)
        dx = np.zeros(nv, dtype=np.float64)
        dy = np.zeros(nv, dtype=np.float64)
        dx[free_idx] = solve_lu(res_x)
        dy[free_idx] = solve_lu(res_y)

        d00 = np.sum(dx[tris] * gx, axis=1)
        d01 = np.sum(dx[tris] * gy, axis=1)
        d10 = np.sum(dy[tris] * gx, axis=1)
        d11 = np.sum(dy[tris] * gy, axis=1)
        a_q = d00 * d11 - d01 * d10
        b_q = j00 * d11 + d00 * j11 - j01 * d10 - d01 * j10
        c_q = j00 * j11 - j01 * j10
        alpha = 1.0
        lin = np.abs(a_q) < 1e-14
        lin_neg = lin & (b_q < -1e-14)
        if np.any(lin_neg):
            alpha = min(alpha, float(0.8 * np.min(-c_q[lin_neg] / b_q[lin_neg])))
        quad = ~lin
        disc = b_q[quad] ** 2 - 4.0 * a_q[quad] * c_q[quad]
        has_r = disc >= 0.0
        if np.any(has_r):
            sq = np.sqrt(disc[has_r])
            aq_h, bq_h, cq_h = a_q[quad][has_r], b_q[quad][has_r], c_q[quad][has_r]
            q_s = -0.5 * (bq_h + np.where(bq_h >= 0.0, sq, -sq))
            r1 = np.where(np.abs(q_s) > 1e-18, cq_h / q_s, (-bq_h - sq) / (2.0 * aq_h))
            r2 = np.where(np.abs(aq_h) > 1e-18, q_s / aq_h, (-bq_h + sq) / (2.0 * aq_h))
            pos = np.concatenate([r1[r1 > 0.0], r2[r2 > 0.0]])
            if len(pos):
                alpha = min(alpha, float(0.8 * pos.min()))

        accepted = False
        for _ in range(24):
            nx, ny = ux + alpha * dx, uy + alpha * dy
            ne, fl, _ = eval_e(nx, ny)
            if fl == 0 and np.isfinite(ne) and ne < cur_e:
                rel = (cur_e - ne) / max(cur_e - 2.0, 1e-9)
                ux, uy, cur_e = nx, ny, ne
                accepted = True
                if target_esd is not None and cur_e <= target_esd:
                    break
                if rel < rel_tol and it >= 1 and target_esd is None:
                    break
                break
            alpha *= 0.5
        if not accepted:
            break
        if target_esd is not None and cur_e <= target_esd:
            break
        if target_esd is None and it >= 1 and rel < rel_tol:
            break

    elapsed = time.perf_counter() - t0
    final_stats = measure_mesh_esd_independent(pos3d, tris, ux, uy)
    out: dict[str, Any] = {
        "init_esd_mean": float(init_e),
        "final_stats": final_stats,
        "final_esd_mean": final_stats["esd_area_mean"],
        "flipped_tris": final_stats["flipped_tris"],
        "num_tris": final_stats["num_tris"],
        "step_vx": m["step_vx"],
        "iters": iters_done,
        "elapsed_s": float(elapsed),
        "ux": ux,
        "uy": uy,
    }
    if rasterize_grid:
        ox, oy, oz = rasterize_uv_python(pos3d, tris, ux, uy, m["step_vx"])
        out["grid_stats"] = measure_tifxyz_esd_independent(ox, oy, oz, declared_step=m["step_vx"])
    return out
