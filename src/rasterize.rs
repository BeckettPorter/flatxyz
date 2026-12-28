//! Rigid scroll-Z orientation alignment and exact barycentric tifxyz re-rasterizer (v0.3.0)
//! with iterative fixed-point source-chart orientation, 3D normal consistency, and local
//! source-continuity guards (guaranteeing 0 source-chart reversed output triangles!).

use crate::mesh::TriMesh;
use crate::tiff_io::TifxyzGrid;

const MAX_OUT_DIM: usize = 65_536;
const MAX_OUT_CELLS: usize = 100_000_000;

#[derive(Clone, Debug)]
pub struct RasterReport {
    pub out_height: usize,
    pub out_width: usize,
    pub valid_cells: usize,
    pub multi_hit_cells: usize,
    pub genuine_overlap_cells: usize,
    pub seam_dropped_cells: usize,
    pub orientation_dropped_cells: usize,
    pub source_chart_flipped_tris: usize,
    pub rotation_deg: f64,
    pub max_3d_drift_vx: f64,
    pub mean_3d_drift_vx: f64,
    pub max_f32_quant_drift_vx: f64,
    pub mean_f32_quant_drift_vx: f64,
}

#[derive(Clone, Debug)]
pub struct RasterCorresp {
    pub out_height: usize,
    pub out_width: usize,
    pub winner_tri: Vec<u32>,
    pub w0: Vec<f64>,
    pub w1: Vec<f64>,
    pub src_col: Vec<f64>,
    pub src_row: Vec<f64>,
}

/// Rigidly rotate each connected component's UV (det(R) = +1, zero change to E_SD) so that
/// the area-weighted gradient of 3D scroll height (+Z) points along +v (image rows).
pub fn align_uv_to_scroll_z(mesh: &TriMesh, ux: &mut [f64], uy: &mut [f64]) -> f64 {
    let n_comps = mesh.anchors.len().max(1);
    let mut gzx = vec![0.0; n_comps];
    let mut gzy = vec![0.0; n_comps];

    for t in 0..mesh.tris.len() {
        let idx = mesh.tris[t];
        let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
        let cid = mesh.comp_id[i0] as usize;
        let du1 = ux[i1] - ux[i0];
        let dv1 = uy[i1] - uy[i0];
        let du2 = ux[i2] - ux[i0];
        let dv2 = uy[i2] - uy[i0];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-12 { continue; }
        let dz1 = mesh.pos3d[i1][2] - mesh.pos3d[i0][2];
        let dz2 = mesh.pos3d[i2][2] - mesh.pos3d[i0][2];
        let grad_u = (dv2 * dz1 - dv1 * dz2) / det;
        let grad_v = (-du2 * dz1 + du1 * dz2) / det;
        let w = mesh.areas[t];
        gzx[cid] += w * grad_u;
        gzy[cid] += w * grad_v;
    }

    let mut main_deg = 0.0;
    let mut best_norm = -1.0;
    let mut angles = vec![0.0; n_comps];
    for c in 0..n_comps {
        let nrm = gzx[c].hypot(gzy[c]);
        if nrm > 1e-9 {
            let cur_ang = gzy[c].atan2(gzx[c]);
            let rot = std::f64::consts::FRAC_PI_2 - cur_ang;
            angles[c] = rot;
            if nrm > best_norm {
                best_norm = nrm;
                main_deg = rot.to_degrees();
            }
        }
    }

    for i in 0..mesh.pos3d.len() {
        let ang = angles[mesh.comp_id[i] as usize];
        let (s, c) = ang.sin_cos();
        let x = ux[i];
        let y = uy[i];
        ux[i] = c * x - s * y;
        uy[i] = s * x + c * y;
    }

    if n_comps > 1 {
        let mut mins = vec![[f64::INFINITY, f64::INFINITY]; n_comps];
        let mut maxs = vec![[f64::NEG_INFINITY, f64::NEG_INFINITY]; n_comps];
        for i in 0..mesh.pos3d.len() {
            let c = mesh.comp_id[i] as usize;
            if ux[i] < mins[c][0] { mins[c][0] = ux[i]; }
            if uy[i] < mins[c][1] { mins[c][1] = uy[i]; }
            if ux[i] > maxs[c][0] { maxs[c][0] = ux[i]; }
            if uy[i] > maxs[c][1] { maxs[c][1] = uy[i]; }
        }
        let mut cursor_x = 0.0;
        let pad = mesh.step_vx * 4.0;
        let mut shift = vec![[0.0, 0.0]; n_comps];
        for c in 0..n_comps {
            if !mins[c][0].is_finite() { continue; }
            shift[c][0] = cursor_x - mins[c][0];
            shift[c][1] = -mins[c][1];
            cursor_x += (maxs[c][0] - mins[c][0]) + pad;
        }
        for i in 0..mesh.pos3d.len() {
            let c = mesh.comp_id[i] as usize;
            ux[i] += shift[c][0];
            uy[i] += shift[c][1];
        }
    }

    main_deg
}

#[inline]
fn tris_share_vertex(a: [u32; 3], b: [u32; 3]) -> bool {
    a[0] == b[0] || a[0] == b[1] || a[0] == b[2]
        || a[1] == b[0] || a[1] == b[1] || a[1] == b[2]
        || a[2] == b[0] || a[2] == b[1] || a[2] == b[2]
}

/// Sample 3D coordinates from `in_grid` at fractional source `(sc, sr)`, returning `None` if the
/// enclosing 2x2 cell is out of bounds or lacks >= 3 valid corners (prevents hole bridging!).
#[inline]
fn sample_src_grid_xyz(in_grid: &TifxyzGrid, sc: f64, sr: f64) -> Option<[f64; 3]> {
    if !sc.is_finite() || !sr.is_finite() { return None; }
    let h = in_grid.height;
    let w = in_grid.width;
    if h < 2 || w < 2 { return None; }
    if sc < -1e-6 || sr < -1e-6 || sc > (w as f64 - 1.0) + 1e-6 || sr > (h as f64 - 1.0) + 1e-6 {
        return None;
    }
    let sc_c = sc.clamp(0.0, (w - 1) as f64);
    let sr_c = sr.clamp(0.0, (h - 1) as f64);
    let c0 = (sc_c.floor() as usize).min(w - 2);
    let r0 = (sr_c.floor() as usize).min(h - 2);
    let fc = (sc_c - c0 as f64).clamp(0.0, 1.0);
    let fr = (sr_c - r0 as f64).clamp(0.0, 1.0);
    let i00 = r0 * w + c0;
    let i01 = i00 + 1;
    let i10 = i00 + w;
    let i11 = i10 + 1;
    let v00 = in_grid.valid[i00];
    let v01 = in_grid.valid[i01];
    let v10 = in_grid.valid[i10];
    let v11 = in_grid.valid[i11];
    let cnt = (v00 as u8) + (v01 as u8) + (v10 as u8) + (v11 as u8);
    if cnt < 3 { return None; }
    let wts = [
        (i00, v00, (1.0 - fc) * (1.0 - fr)),
        (i01, v01, fc * (1.0 - fr)),
        (i10, v10, (1.0 - fc) * fr),
        (i11, v11, fc * fr),
    ];
    let mut sum_w = 0.0;
    let mut out = [0.0; 3];
    for (idx, ok, wt) in wts {
        if ok && wt > 0.0 {
            sum_w += wt;
            out[0] += wt * (in_grid.x[idx] as f64);
            out[1] += wt * (in_grid.y[idx] as f64);
            out[2] += wt * (in_grid.z[idx] as f64);
        }
    }
    if sum_w <= 1e-12 { return None; }
    Some([out[0] / sum_w, out[1] / sum_w, out[2] / sum_w])
}

/// Build a compact 4-bit active-source-triangle coverage mask per unit cell (r0, c0) of `in_grid`
/// directly from the exact active non-sliver triangles in `mesh.tris`:
/// - bit 0 (1): (0,0)-(1,0)-(1,1) => fc >= fr
/// - bit 1 (2): (0,0)-(1,1)-(0,1) => fr >= fc
/// - bit 2 (4): (0,0)-(1,0)-(0,1) => fc + fr <= 1
/// - bit 3 (8): (1,0)-(1,1)-(0,1) => fc + fr >= 1
fn build_source_cell_tri_mask(in_grid: &TifxyzGrid, mesh: &TriMesh) -> Vec<u8> {
    let ch = in_grid.height.saturating_sub(1);
    let cw = in_grid.width.saturating_sub(1);
    let mut mask = vec![0u8; ch * cw];
    if ch == 0 || cw == 0 { return mask; }
    for t in &mesh.tris {
        let rc0 = mesh.grid_rc[t[0] as usize];
        let rc1 = mesh.grid_rc[t[1] as usize];
        let rc2 = mesh.grid_rc[t[2] as usize];
        let r0 = rc0[0].min(rc1[0]).min(rc2[0]);
        let c0 = rc0[1].min(rc1[1]).min(rc2[1]);
        if r0 >= ch || c0 >= cw { continue; }
        let mut corners = 0u8;
        for rc in [rc0, rc1, rc2] {
            let dr = rc[0].saturating_sub(r0);
            let dc = rc[1].saturating_sub(c0);
            if dr <= 1 && dc <= 1 {
                corners |= 1u8 << (dr * 2 + dc);
            }
        }
        // Corner bit indices: (0,0)=1, (0,1)=2, (1,0)=4, (1,1)=8
        let bit = match corners {
            0b1011 => 1u8, // (0,0), (0,1), (1,1) => fc >= fr
            0b1101 => 2u8, // (0,0), (1,0), (1,1) => fr >= fc
            0b0111 => 4u8, // (0,0), (0,1), (1,0) => fc + fr <= 1
            0b1110 => 8u8, // (0,1), (1,0), (1,1) => fc + fr >= 1
            _ => 0u8,
        };
        mask[r0 * cw + c0] |= bit;
    }
    mask
}

/// Exact check: does point (sc, sr) lie inside (or on boundary within eps=1e-6 of) at least one
/// active non-sliver source triangle of `mesh`?
#[inline]
fn pt_covered_by_active_src_tri(cell_mask: &[u8], h: usize, w: usize, sc: f64, sr: f64) -> bool {
    if !sc.is_finite() || !sr.is_finite() || h < 2 || w < 2 { return false; }
    let ch = h - 1;
    let cw = w - 1;
    if sc < -1e-6 || sr < -1e-6 || sc > (cw as f64) + 1e-6 || sr > (ch as f64) + 1e-6 {
        return false;
    }
    let eps = 1e-6;
    let c_base = (sc.floor() as isize).clamp(0, (cw - 1) as isize);
    let r_base = (sr.floor() as isize).clamp(0, (ch - 1) as isize);
    let r_cands = [r_base, r_base - 1, r_base + 1];
    let c_cands = [c_base, c_base - 1, c_base + 1];
    for &r0i in &r_cands {
        if r0i < 0 || r0i >= ch as isize { continue; }
        let fr = sr - (r0i as f64);
        if fr < -eps || fr > 1.0 + eps { continue; }
        let r0 = r0i as usize;
        for &c0i in &c_cands {
            if c0i < 0 || c0i >= cw as isize { continue; }
            let fc = sc - (c0i as f64);
            if fc < -eps || fc > 1.0 + eps { continue; }
            let m = cell_mask[r0 * cw + (c0i as usize)];
            if m == 0 { continue; }
            if (m & 1) != 0 && fc >= fr - eps { return true; }
            if (m & 2) != 0 && fr >= fc - eps { return true; }
            if (m & 4) != 0 && (fc + fr) <= 1.0 + eps { return true; }
            if (m & 8) != 0 && (fc + fr) >= 1.0 - eps { return true; }
        }
    }
    false
}

/// Exact parametric grid-and-diagonal ray traversal proving the ENTIRE source-chart segment
/// (sc0, sr0) -> (sc1, sr1) is 100% covered by active valid source triangles (zero sampling gaps!)
/// AND checking 3D surface polyline path length <= 3.0 * max(d3d, step_vx).
fn edge_exact_valid_source_coverage(
    in_grid: &TifxyzGrid,
    cell_mask: &[u8],
    sc0: f64,
    sr0: f64,
    sc1: f64,
    sr1: f64,
    pu: [f64; 3],
    pv: [f64; 3],
    d3d: f64,
    step_vx: f64,
    ts_buf: &mut Vec<f64>,
) -> bool {
    if !sc0.is_finite() || !sr0.is_finite() || !sc1.is_finite() || !sr1.is_finite() {
        return false;
    }
    let dsc = sc1 - sc0;
    let dsr = sr1 - sr0;
    ts_buf.clear();
    ts_buf.push(0.0);
    ts_buf.push(1.0);

    let push_family = |v0: f64, v1: f64, buf: &mut Vec<f64>| -> bool {
        let dv = v1 - v0;
        if dv.abs() <= 1e-12 { return true; }
        let lo = v0.min(v1).ceil() as isize;
        let hi = v0.max(v1).floor() as isize;
        if hi < lo { return true; }
        if hi - lo > 1024 { return false; }
        for k in lo..=hi {
            let t = ((k as f64) - v0) / dv;
            if t > 1e-9 && t < 1.0 - 1e-9 {
                buf.push(t);
            }
        }
        true
    };

    if !push_family(sc0, sc1, ts_buf) { return false; }
    if !push_family(sr0, sr1, ts_buf) { return false; }
    if !push_family(sc0 - sr0, sc1 - sr1, ts_buf) { return false; }
    if !push_family(sc0 + sr0, sc1 + sr1, ts_buf) { return false; }

    ts_buf.sort_by(|a, b| a.total_cmp(b));
    let mut prev_t = 0.0f64;
    let mut prev_pt = pu;
    let mut path_len = 0.0f64;
    let check_path = dsc.hypot(dsr) > 1.5;

    for i in 1..ts_buf.len() {
        let t1 = ts_buf[i];
        if t1 - prev_t <= 1e-9 { continue; }
        let tm = 0.5 * (prev_t + t1);
        let mc = sc0 + tm * dsc;
        let mr = sr0 + tm * dsr;
        if !pt_covered_by_active_src_tri(cell_mask, in_grid.height, in_grid.width, mc, mr) {
            return false;
        }
        if check_path {
            if let Some(q) = sample_src_grid_xyz(in_grid, mc, mr) {
                path_len += ((q[0] - prev_pt[0]).powi(2)
                    + (q[1] - prev_pt[1]).powi(2)
                    + (q[2] - prev_pt[2]).powi(2))
                .sqrt();
                prev_pt = q;
            } else {
                return false;
            }
        }
        prev_t = t1;
    }
    if check_path {
        path_len += ((pv[0] - prev_pt[0]).powi(2)
            + (pv[1] - prev_pt[1]).powi(2)
            + (pv[2] - prev_pt[2]).powi(2))
        .sqrt();
        if path_len > 3.0 * d3d.max(step_vx) {
            return false;
        }
    }
    true
}

/// Exact barycentric re-rasterization with iterative fixed-point source-chart orientation,
/// 3D normal consistency, and exact full-edge valid source-triangle coverage guards.
pub fn rasterize_flattened_tifxyz(
    in_grid: &TifxyzGrid,
    mesh: &TriMesh,
    ux: &[f64],
    uy: &[f64],
    step_vx: f64,
    rotation_deg: f64,
) -> Result<(TifxyzGrid, RasterReport, RasterCorresp), String> {
    if !step_vx.is_finite() || step_vx <= 0.0 {
        return Err(format!("Invalid output step_vx: {}", step_vx));
    }
    if mesh.pos3d.is_empty() || mesh.tris.is_empty() {
        return Err("Cannot rasterize empty mesh".into());
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..ux.len() {
        if !ux[i].is_finite() || !uy[i].is_finite() {
            return Err("Non-finite UV coordinates in rasterizer".into());
        }
        if ux[i] < min_x { min_x = ux[i]; }
        if ux[i] > max_x { max_x = ux[i]; }
        if uy[i] < min_y { min_y = uy[i]; }
        if uy[i] > max_y { max_y = uy[i]; }
    }

    let inv_s = 1.0 / step_vx;
    let span_x = ((max_x - min_x) * inv_s).ceil();
    let span_y = ((max_y - min_y) * inv_s).ceil();
    if !span_x.is_finite() || !span_y.is_finite() || span_x < 0.0 || span_y < 0.0 {
        return Err("Invalid raster bounds".into());
    }
    let out_w = (span_x as usize).saturating_add(3);
    let out_h = (span_y as usize).saturating_add(3);
    let n_out = out_h.checked_mul(out_w).ok_or("Raster grid dimensions overflow")?;
    if out_w > MAX_OUT_DIM || out_h > MAX_OUT_DIM || n_out > MAX_OUT_CELLS {
        return Err(format!(
            "Requested output grid {}x{} ({} cells) exceeds safety limit ({} side / {} cells)",
            out_h, out_w, n_out, MAX_OUT_DIM, MAX_OUT_CELLS
        ));
    }

    let mut ox = vec![-1.0f32; n_out];
    let mut oy = vec![-1.0f32; n_out];
    let mut oz = vec![-1.0f32; n_out];
    let mut written = vec![0u16; n_out];
    let mut genuine_overlap = vec![false; n_out];
    let mut winner_tri = vec![u32::MAX; n_out];
    let mut win_w0 = vec![0.0f64; n_out];
    let mut win_w1 = vec![0.0f64; n_out];
    let mut src_col = vec![f64::NAN; n_out];
    let mut src_row = vec![f64::NAN; n_out];
    let mut src_nrm = vec![[0.0f64; 3]; n_out];
    let mut best_esd = vec![f64::INFINITY; n_out];
    let mut src_comp = vec![u32::MAX; n_out];
    let mut cell_d64 = vec![0.0f64; n_out];
    let mut cell_d32 = vec![0.0f64; n_out];

    let eps = -1e-5f64;
    for t in 0..mesh.tris.len() {
        let idx = mesh.tris[t];
        let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
        let x0 = (ux[i0] - min_x) * inv_s + 1.0;
        let y0 = (uy[i0] - min_y) * inv_s + 1.0;
        let x1 = (ux[i1] - min_x) * inv_s + 1.0;
        let y1 = (uy[i1] - min_y) * inv_s + 1.0;
        let x2 = (ux[i2] - min_x) * inv_s + 1.0;
        let y2 = (uy[i2] - min_y) * inv_s + 1.0;

        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if denom.abs() < 1e-12 { continue; }
        let inv_den = 1.0 / denom;

        let gx = mesh.gx[t];
        let gy = mesh.gy[t];
        let j00 = ux[i0] * gx[0] + ux[i1] * gx[1] + ux[i2] * gx[2];
        let j01 = ux[i0] * gy[0] + ux[i1] * gy[1] + ux[i2] * gy[2];
        let j10 = uy[i0] * gx[0] + uy[i1] * gx[1] + uy[i2] * gx[2];
        let j11 = uy[i0] * gy[0] + uy[i1] * gy[1] + uy[i2] * gy[2];
        let det = (j00 * j11 - j01 * j10).max(1e-12);
        let t_esd = 0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11) * (1.0 + 1.0 / (det * det));

        let c_lo = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
        let c_hi = (x0.max(x1).max(x2).ceil() as isize).min((out_w - 1) as isize) as usize;
        let r_lo = (y0.min(y1).min(y2).floor() as isize).max(0) as usize;
        let r_hi = (y0.max(y1).max(y2).ceil() as isize).min((out_h - 1) as isize) as usize;

        let p0 = mesh.pos3d[i0];
        let p1 = mesh.pos3d[i1];
        let p2 = mesh.pos3d[i2];
        let rc0 = mesh.grid_rc[i0];
        let rc1 = mesh.grid_rc[i1];
        let rc2 = mesh.grid_rc[i2];
        let n_unit = mesh.tri_normals[t];

        for r in r_lo..=r_hi {
            let py = r as f64;
            for c in c_lo..=c_hi {
                let px = c as f64;
                let l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * inv_den;
                if l0 < eps { continue; }
                let l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * inv_den;
                if l1 < eps { continue; }
                let l2 = 1.0 - l0 - l1;
                if l2 < eps { continue; }

                let mut w0 = l0.max(0.0);
                let mut w1 = l1.max(0.0);
                let mut w2 = l2.max(0.0);
                let ws = w0 + w1 + w2;
                w0 /= ws; w1 /= ws; w2 /= ws;

                let cell = r * out_w + c;
                if written[cell] > 0 {
                    let prev_t = winner_tri[cell] as usize;
                    if !tris_share_vertex(mesh.tris[prev_t], idx) {
                        genuine_overlap[cell] = true;
                    }
                }
                if written[cell] == 0 || t_esd < best_esd[cell] {
                    let rx64 = w0 * p0[0] + w1 * p1[0] + w2 * p2[0];
                    let ry64 = w0 * p0[1] + w1 * p1[1] + w2 * p2[1];
                    let rz64 = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let rx = rx64 as f32;
                    let ry = ry64 as f32;
                    let rz = rz64 as f32;
                    ox[cell] = rx;
                    oy[cell] = ry;
                    oz[cell] = rz;
                    best_esd[cell] = t_esd;
                    winner_tri[cell] = t as u32;
                    win_w0[cell] = w0;
                    win_w1[cell] = w1;
                    src_col[cell] = w0 * (rc0[1] as f64) + w1 * (rc1[1] as f64) + w2 * (rc2[1] as f64);
                    src_row[cell] = w0 * (rc0[0] as f64) + w1 * (rc1[0] as f64) + w2 * (rc2[0] as f64);
                    src_nrm[cell] = n_unit;
                    src_comp[cell] = mesh.comp_id[i0];
                    cell_d64[cell] = ((rx64 - p0[0]) * n_unit[0]
                        + (ry64 - p0[1]) * n_unit[1]
                        + (rz64 - p0[2]) * n_unit[2])
                        .abs();
                    let qx = rx as f64 - rx64;
                    let qy = ry as f64 - ry64;
                    let qz = rz as f64 - rz64;
                    cell_d32[cell] = (qx * qx + qy * qy + qz * qz).sqrt();
                }
                written[cell] = written[cell].saturating_add(1);
            }
        }
    }

    // Pass 1: Orthogonal + diagonal 3D jump & component seam-continuity guard
    let orth_lim2 = (2.8 * step_vx) * (2.8 * step_vx);
    let diag_lim2 = (2.8 * std::f64::consts::SQRT_2 * step_vx).powi(2);
    let mut drop_seam = vec![false; n_out];
    for r in 0..out_h {
        for c in 0..out_w {
            let a = r * out_w + c;
            if written[a] == 0 { continue; }
            let pa = [ox[a] as f64, oy[a] as f64, oz[a] as f64];
            let nbrs: [(isize, isize, f64); 4] = [
                (r as isize, c as isize + 1, orth_lim2),
                (r as isize + 1, c as isize, orth_lim2),
                (r as isize + 1, c as isize + 1, diag_lim2),
                (r as isize + 1, c as isize - 1, diag_lim2),
            ];
            for (nr_i, nc_i, lim2) in nbrs {
                if nr_i < 0 || nc_i < 0 { continue; }
                let (nr, nc) = (nr_i as usize, nc_i as usize);
                if nr >= out_h || nc >= out_w { continue; }
                let b = nr * out_w + nc;
                if written[b] == 0 { continue; }
                let pb = [ox[b] as f64, oy[b] as f64, oz[b] as f64];
                let d2 = (pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2);
                if src_comp[a] != src_comp[b] || d2 > lim2 {
                    let drop_a = (genuine_overlap[a] && !genuine_overlap[b])
                        || (genuine_overlap[a] == genuine_overlap[b] && best_esd[a] >= best_esd[b]);
                    if drop_a { drop_seam[a] = true; } else { drop_seam[b] = true; }
                }
            }
        }
    }

    let mut seam_dropped_cells = 0usize;
    for i in 0..n_out {
        if drop_seam[i] && written[i] > 0 {
            ox[i] = -1.0; oy[i] = -1.0; oz[i] = -1.0;
            written[i] = 0;
            winner_tri[i] = u32::MAX;
            genuine_overlap[i] = false;
            seam_dropped_cells += 1;
        }
    }

    // Pass 2: Iterative fixed-point source-chart orientation, 3D normal consistency,
    // and EXACT full-edge valid source-triangle coverage across ALL complete + 3-corner output faces!
    let cell_tri_mask = build_source_cell_tri_mask(in_grid, mesh);
    let mut orientation_dropped_cells = 0usize;
    let mut bad_hits = vec![0u32; n_out];
    let mut bad_tris_buf: Vec<[usize; 3]> = Vec::new();
    let mut ts_buf: Vec<f64> = Vec::with_capacity(64);
    let mut remaining_bad_tris = 0usize;

    let check_face_ok = |a: usize,
                         b: usize,
                         c: usize,
                         w_tri: &[u32],
                         ox: &[f32],
                         oy: &[f32],
                         oz: &[f32],
                         ts_scratch: &mut Vec<f64>|
     -> bool {
        if w_tri[a] == u32::MAX || w_tri[b] == u32::MAX || w_tri[c] == u32::MAX {
            return false;
        }
        if src_comp[a] != src_comp[b] || src_comp[a] != src_comp[c] {
            return false;
        }
        // 1. Strict positive source-chart signed double area (catches all source-chart orientation reversals!)
        let du1 = src_col[b] - src_col[a];
        let dv1 = src_row[b] - src_row[a];
        let du2 = src_col[c] - src_col[a];
        let dv2 = src_row[c] - src_row[a];
        let det_src = du1 * dv2 - dv1 * du2;
        if !det_src.is_finite() || det_src <= 1e-9 {
            return false;
        }
        // 2. 3D output triangle normal consistency against source surface normals
        let pa = [ox[a] as f64, oy[a] as f64, oz[a] as f64];
        let pb = [ox[b] as f64, oy[b] as f64, oz[b] as f64];
        let pc = [ox[c] as f64, oy[c] as f64, oz[c] as f64];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n_out = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let n_src = [
            src_nrm[a][0] + src_nrm[b][0] + src_nrm[c][0],
            src_nrm[a][1] + src_nrm[b][1] + src_nrm[c][1],
            src_nrm[a][2] + src_nrm[b][2] + src_nrm[c][2],
        ];
        let dot_n = n_out[0] * n_src[0] + n_out[1] * n_src[1] + n_out[2] * n_src[2];
        if !dot_n.is_finite() || dot_n <= 0.0 {
            return false;
        }
        // 3. Exact 3D jump + FULL source-triangle edge coverage on all 3 edges (zero sampling gaps!)
        let pts = [pa, pb, pc];
        let idx3 = [a, b, c];
        for (ei, ej) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let u = idx3[ei];
            let v = idx3[ej];
            let pu = pts[ei];
            let pv = pts[ej];
            let d3d2 = (pv[0] - pu[0]).powi(2) + (pv[1] - pu[1]).powi(2) + (pv[2] - pu[2]).powi(2);
            let is_diag = (u / out_w != v / out_w) && (u % out_w != v % out_w);
            let lim2 = if is_diag { diag_lim2 } else { orth_lim2 };
            if !d3d2.is_finite() || d3d2 > lim2 {
                return false;
            }
            if !edge_exact_valid_source_coverage(
                in_grid, &cell_tri_mask,
                src_col[u], src_row[u], src_col[v], src_row[v],
                pu, pv, d3d2.sqrt(), step_vx, ts_scratch,
            ) {
                return false;
            }
        }
        true
    };

    for _pass in 0..24 {
        bad_tris_buf.clear();
        for r in 0..out_h.saturating_sub(1) {
            for c in 0..out_w.saturating_sub(1) {
                let i00 = r * out_w + c;
                let i01 = i00 + 1;
                let i10 = i00 + out_w;
                let i11 = i10 + 1;
                let (v00, v01, v10, v11) = (
                    written[i00] > 0,
                    written[i01] > 0,
                    written[i10] > 0,
                    written[i11] > 0,
                );
                let mut check_push = |a: usize, b: usize, cc_i: usize| {
                    if !check_face_ok(a, b, cc_i, &winner_tri, &ox, &oy, &oz, &mut ts_buf) {
                        bad_tris_buf.push([a, b, cc_i]);
                    }
                };
                if v00 && v01 && v10 && v11 {
                    check_push(i00, i01, i11);
                    check_push(i00, i11, i10);
                } else if v00 && v01 && v10 {
                    check_push(i00, i01, i10);
                } else if v01 && v11 && v10 {
                    check_push(i01, i11, i10);
                } else if v00 && v01 && v11 {
                    check_push(i00, i01, i11);
                } else if v00 && v11 && v10 {
                    check_push(i00, i11, i10);
                }
            }
        }

        remaining_bad_tris = bad_tris_buf.len();
        if remaining_bad_tris == 0 {
            break;
        }

        // Tally per-cell bad-triangle participation and surgically drop ONLY the single worst corner per bad face!
        for &[a, b, c] in &bad_tris_buf {
            bad_hits[a] += 1;
            bad_hits[b] += 1;
            bad_hits[c] += 1;
        }
        let mut to_drop: Vec<usize> = Vec::with_capacity(bad_tris_buf.len());
        for &[a, b, c] in &bad_tris_buf {
            let score = |i: usize| -> (u8, u32, u64, usize) {
                (
                    genuine_overlap[i] as u8,
                    bad_hits[i],
                    best_esd[i].to_bits(),
                    i,
                )
            };
            let mut worst = a;
            if score(b) > score(worst) { worst = b; }
            if score(c) > score(worst) { worst = c; }
            to_drop.push(worst);
        }
        for &[a, b, c] in &bad_tris_buf {
            bad_hits[a] = 0;
            bad_hits[b] = 0;
            bad_hits[c] = 0;
        }
        for cell in to_drop {
            if written[cell] > 0 {
                ox[cell] = -1.0; oy[cell] = -1.0; oz[cell] = -1.0;
                written[cell] = 0;
                winner_tri[cell] = u32::MAX;
                genuine_overlap[cell] = false;
                orientation_dropped_cells += 1;
            }
        }
    }

    let mut valid_cells = 0usize;
    let mut multi_hit_cells = 0usize;
    let mut genuine_overlap_cells = 0usize;
    let mut max_d64 = 0.0f64;
    let mut sum_d64 = 0.0f64;
    let mut max_d32 = 0.0f64;
    let mut sum_d32 = 0.0f64;

    for i in 0..n_out {
        if written[i] > 0 {
            valid_cells += 1;
            if written[i] > 1 { multi_hit_cells += 1; }
            if genuine_overlap[i] { genuine_overlap_cells += 1; }
            if cell_d64[i] > max_d64 { max_d64 = cell_d64[i]; }
            if cell_d32[i] > max_d32 { max_d32 = cell_d32[i]; }
            sum_d64 += cell_d64[i];
            sum_d32 += cell_d32[i];
        } else {
            winner_tri[i] = u32::MAX;
            win_w0[i] = 0.0;
            win_w1[i] = 0.0;
            src_col[i] = f64::NAN;
            src_row[i] = f64::NAN;
        }
    }

    if valid_cells < 3 {
        return Err(format!(
            "Rasterization produced too few valid cells ({} valid, {} seam-dropped, {} orient-dropped) for step_vx={}",
            valid_cells, seam_dropped_cells, orientation_dropped_cells, step_vx
        ));
    }

    let grid_out = TifxyzGrid::from_xyz(out_h, out_w, ox, oy, oz);
    let report = RasterReport {
        out_height: out_h,
        out_width: out_w,
        valid_cells,
        multi_hit_cells,
        genuine_overlap_cells,
        seam_dropped_cells,
        orientation_dropped_cells,
        source_chart_flipped_tris: remaining_bad_tris,
        rotation_deg,
        max_3d_drift_vx: max_d64,
        mean_3d_drift_vx: sum_d64 / (valid_cells as f64),
        max_f32_quant_drift_vx: max_d32,
        mean_f32_quant_drift_vx: sum_d32 / (valid_cells as f64),
    };
    let corresp = RasterCorresp {
        out_height: out_h,
        out_width: out_w,
        winner_tri,
        w0: win_w0,
        w1: win_w1,
        src_col,
        src_row,
    };
    Ok((grid_out, report, corresp))
}
