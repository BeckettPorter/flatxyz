//! Triangle mesh extraction, anisotropic scale support, #2279 grid isometry, vc_reader checkScale,
//! and coarse-to-fine grid + UV pyramid restriction/prolongation.

use crate::tiff_io::TifxyzGrid;

#[derive(Clone, Debug)]
pub struct TriMesh {
    pub height: usize,
    pub width: usize,
    /// Physical column step (1 / scale[0]) and row step (1 / scale[1]) in voxels.
    pub step_u: f64,
    pub step_v: f64,
    /// Isotropic nominal step sqrt(step_u * step_v).
    pub step_vx: f64,
    /// Active vertex 3D positions (x, y, z) in voxels.
    pub pos3d: Vec<[f64; 3]>,
    /// Active vertex original (row, col) grid coordinates.
    pub grid_rc: Vec<[usize; 2]>,
    /// Map from full grid index r*W+c -> active vertex id (or u32::MAX if inactive).
    pub grid_to_vert: Vec<u32>,
    /// Active triangles (indices into pos3d). Every triangle has positive rest area.
    pub tris: Vec<[u32; 3]>,
    /// Count of candidate grid triangles discarded as degenerate/sliver in 3D.
    pub sliver_dropped_tris: usize,
    /// Per-triangle rest area A_t > 0.
    pub areas: Vec<f64>,
    /// Per-triangle unit 3D normal (aligned with (p1-p0) x (p2-p0)).
    pub tri_normals: Vec<[f64; 3]>,
    /// Per-triangle gradient operator rows: [dx0, dx1, dx2] and [dy0, dy1, dy2].
    pub gx: Vec<[f64; 3]>,
    pub gy: Vec<[f64; 3]>,
    /// Total rest surface area.
    pub total_area: f64,
    /// Connected component id per active vertex.
    pub comp_id: Vec<u32>,
    /// One anchor vertex per connected component (fixed to remove translation nullspace).
    pub anchors: Vec<u32>,
}

/// Exact #2279 v1 grid isometry metrics (pinned to ScrollPrize/villa#2279 & flatboi.cpp L395-469).
#[derive(Clone, Debug)]
pub struct GridIsometry2279 {
    pub step_u: f64,
    pub step_v: f64,
    pub edges: usize,
    pub within_10pct: f64,
    pub within_25pct: f64,
    pub median_abs_log_ratio: f64,
    #[allow(dead_code)]
    pub valid_complete_quads: usize,
    pub tri_area_vx2: f64,
    pub area_ratio: f64,
    pub angle_deg: [f64; 3],
    pub stretched_nodes: usize,
    pub stretched_area_vx2: f64,
    pub l2_mean: f64,
    pub l2_median: f64,
    pub linf: f64,
    pub area_error: f64,
}

impl GridIsometry2279 {
    pub fn to_json(&self) -> String {
        format!(
            "{{\
\"version\": 1, \
\"step_vx\": [{:.6}, {:.6}], \
\"edges\": {}, \
\"within_10pct\": {:.6}, \
\"within_25pct\": {:.6}, \
\"median_abs_log_ratio\": {:.6}, \
\"area_ratio\": {:.6}, \
\"angle_deg\": [{:.6}, {:.6}, {:.6}], \
\"stretched_nodes\": {}, \
\"stretched_area_vx2\": {:.6}, \
\"l2_mean\": {:.6}, \
\"l2_median\": {:.6}, \
\"linf\": {:.6}, \
\"area_error\": {:.6}}}",
            self.step_u, self.step_v,
            self.edges,
            self.within_10pct, self.within_25pct,
            self.median_abs_log_ratio,
            self.area_ratio,
            self.angle_deg[0], self.angle_deg[1], self.angle_deg[2],
            self.stretched_nodes, self.stretched_area_vx2,
            self.l2_mean, self.l2_median, self.linf, self.area_error
        )
    }
}

fn pct_interp(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() { return f64::NAN; }
    let pos = (sorted.len() as f64 - 1.0) * p;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let f = pos - (lo as f64);
    sorted[lo] * (1.0 - f) + sorted[hi] * f
}

/// Compute exact #2279 v1 grid isometry block against declared `scale = [scale_x, scale_y]`.
pub fn compute_grid_isometry_2279(grid: &TifxyzGrid, scale_xy: [f64; 2]) -> GridIsometry2279 {
    let step_u = 1.0 / scale_xy[0];
    let step_v = 1.0 / scale_xy[1];
    let h = grid.height;
    let w = grid.width;
    let get_p = |idx: usize| [grid.x[idx] as f64, grid.y[idx] as f64, grid.z[idx] as f64];
    let dist3 = |a: [f64; 3], b: [f64; 3]| -> f64 {
        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
    };

    let mut edges = 0usize;
    let mut in_10 = 0usize;
    let mut in_25 = 0usize;
    let mut abs_logs: Vec<f64> = Vec::new();
    let mut node_stretched = vec![false; h * w];

    let mut push_edge = |ia: usize, ib: usize, axis_step: f64| {
        let d = dist3(get_p(ia), get_p(ib));
        if !d.is_finite() { return; }
        edges += 1;
        let ratio = d / axis_step;
        if ratio >= 1.0 / 1.1 && ratio <= 1.1 { in_10 += 1; }
        if ratio >= 1.0 / 1.25 && ratio <= 1.25 { in_25 += 1; }
        if ratio > 1.5 || ratio < 1.0 / 1.5 {
            node_stretched[ia] = true;
            node_stretched[ib] = true;
        }
        if ratio > 0.0 {
            abs_logs.push(ratio.ln().abs());
        }
    };

    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i0 = row + c;
            if !grid.valid[i0] { continue; }
            if c + 1 < w && grid.valid[i0 + 1] {
                push_edge(i0, i0 + 1, step_u);
            }
            if r + 1 < h && grid.valid[i0 + w] {
                push_edge(i0, i0 + w, step_v);
            }
        }
    }

    abs_logs.sort_by(|a, b| a.total_cmp(b));
    let med_log = if abs_logs.is_empty() { 0.0 } else { pct_interp(&abs_logs, 0.50) };

    // Complete-quad angles, triangle area, and exact flatboi.cpp L395-469 Sander stretch metrics!
    let mut valid_quads = 0usize;
    let mut angles: Vec<f64> = Vec::new();
    let mut l2_sq_list: Vec<f64> = Vec::new();
    let mut a3_list: Vec<f64> = Vec::new();
    let mut a2_list: Vec<f64> = Vec::new();
    let mut max_linf = 0.0f64;
    let mut sum_l2_a3 = 0.0f64;
    let mut sum_a3 = 0.0f64;
    let mut sum_a2 = 0.0f64;

    let corner_deg = |p: [f64; 3], a: [f64; 3], b: [f64; 3]| -> Option<f64> {
        let u = [a[0] - p[0], a[1] - p[1], a[2] - p[2]];
        let v = [b[0] - p[0], b[1] - p[1], b[2] - p[2]];
        let lu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let lv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if lu < 1e-12 || lv < 1e-12 { return None; }
        let cos_a = ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv)).clamp(-1.0, 1.0);
        Some(cos_a.acos().to_degrees())
    };

    // Exact flatboi.cpp L395-420 triangle_stretch
    let mut push_tri_stretch = |q1: [f64; 3], q2: [f64; 3], q3: [f64; 3], t1: [f64; 2], t2: [f64; 2], t3: [f64; 2]| {
        let a2 = ((t2[0] - t1[0]) * (t3[1] - t1[1]) - (t3[0] - t1[0]) * (t2[1] - t1[1])) * 0.5;
        let a2_abs = a2.abs();
        if a2_abs < 1e-30 { return; }
        let inv2a = 1.0 / (2.0 * a2);
        let mut ss = [0.0; 3];
        let mut st = [0.0; 3];
        for k in 0..3 {
            ss[k] = (q1[k] * (t2[1] - t3[1]) + q2[k] * (t3[1] - t1[1]) + q3[k] * (t1[1] - t2[1])) * inv2a;
            st[k] = (q1[k] * (t3[0] - t2[0]) + q2[k] * (t1[0] - t3[0]) + q3[k] * (t2[0] - t1[0])) * inv2a;
        }
        let aa = ss[0] * ss[0] + ss[1] * ss[1] + ss[2] * ss[2];
        let bb = ss[0] * st[0] + ss[1] * st[1] + ss[2] * st[2];
        let cc = st[0] * st[0] + st[1] * st[1] + st[2] * st[2];
        let g = (((aa + cc) + ((aa - cc).hypot(2.0 * bb))) * 0.5).max(0.0).sqrt();
        let l2_sq = (aa + cc) * 0.5;

        let e1 = [q2[0] - q1[0], q2[1] - q1[1], q2[2] - q1[2]];
        let e2 = [q3[0] - q1[0], q3[1] - q1[1], q3[2] - q1[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let a3 = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();

        l2_sq_list.push(l2_sq);
        a3_list.push(a3);
        a2_list.push(a2_abs);
        if g > max_linf { max_linf = g; }
        sum_l2_a3 += l2_sq * a3;
        sum_a3 += a3;
        sum_a2 += a2_abs;
    };

    for r in 0..h.saturating_sub(1) {
        for c in 0..w.saturating_sub(1) {
            let i00 = r * w + c;
            let i01 = i00 + 1;
            let i10 = i00 + w;
            let i11 = i10 + 1;
            if !(grid.valid[i00] && grid.valid[i01] && grid.valid[i10] && grid.valid[i11]) {
                continue;
            }
            valid_quads += 1;
            let p00 = get_p(i00);
            let p01 = get_p(i01);
            let p10 = get_p(i10);
            let p11 = get_p(i11);
            for deg in [
                corner_deg(p00, p01, p10),
                corner_deg(p01, p00, p11),
                corner_deg(p11, p01, p10),
                corner_deg(p10, p00, p11),
            ]
            .into_iter()
            .flatten()
            {
                angles.push(deg);
            }
            push_tri_stretch(p00, p01, p11, [0.0, 0.0], [step_u, 0.0], [step_u, step_v]);
            push_tri_stretch(p00, p11, p10, [0.0, 0.0], [step_u, step_v], [0.0, step_v]);
        }
    }

    angles.sort_by(|a, b| a.total_cmp(b));
    let angle_deg = if angles.is_empty() {
        [f64::NAN; 3]
    } else {
        [pct_interp(&angles, 0.05), pct_interp(&angles, 0.50), pct_interp(&angles, 0.95)]
    };

    let l2_mean = if sum_a3 > 0.0 { (sum_l2_a3 / sum_a3).sqrt() } else { 0.0 };
    // flatboi.cpp L422-433 weighted_median(l2_sq, a3)
    let l2_median = if l2_sq_list.is_empty() {
        0.0
    } else {
        let mut order: Vec<usize> = (0..l2_sq_list.len()).collect();
        order.sort_by(|&i, &j| l2_sq_list[i].total_cmp(&l2_sq_list[j]));
        let mut acc = 0.0;
        let mut res = l2_sq_list[*order.last().unwrap()];
        for &idx in &order {
            acc += a3_list[idx];
            if acc >= 0.5 * sum_a3 {
                res = l2_sq_list[idx];
                break;
            }
        }
        res
    };

    let area_error = if a3_list.is_empty() || sum_a3 <= 0.0 || sum_a2 <= 0.0 {
        0.0
    } else {
        let mut sum_err = 0.0;
        for t in 0..a3_list.len() {
            let alpha = a3_list[t] / sum_a3;
            let beta = a2_list[t] / sum_a2;
            let e = if alpha > beta {
                1.0 - (beta / (alpha + 1e-30))
            } else {
                1.0 - (alpha / (beta + 1e-30))
            };
            sum_err += e;
        }
        sum_err / (a3_list.len() as f64)
    };

    let stretched_nodes = node_stretched.iter().filter(|&&b| b).count();
    let expected_area = (valid_quads as f64) * step_u * step_v;
    let area_ratio = if expected_area > 0.0 { sum_a3 / expected_area } else { f64::NAN };

    GridIsometry2279 {
        step_u,
        step_v,
        edges,
        within_10pct: if edges > 0 { (in_10 as f64) / (edges as f64) } else { 0.0 },
        within_25pct: if edges > 0 { (in_25 as f64) / (edges as f64) } else { 0.0 },
        median_abs_log_ratio: med_log,
        valid_complete_quads: valid_quads,
        tri_area_vx2: sum_a3,
        area_ratio,
        angle_deg,
        stretched_nodes,
        stretched_area_vx2: (stretched_nodes as f64) * step_u * step_v,
        l2_mean,
        l2_median,
        linf: max_linf,
        area_error,
    }
}

/// Exact port of `vc_reader::tifxyz::checkScale` (lattice sampling + upper median at n/2).
/// Note: file order `scale_xy = [scale_x (cols), scale_y (rows)]`; returns `(dev_rows, dev_cols)`.
pub fn vc_reader_check_scale(grid: &TifxyzGrid, scale_xy: [f64; 2]) -> (f64, f64) {
    let h = grid.height;
    let w = grid.width;
    let upper_med = |mut v: Vec<f64>| -> f64 {
        if v.is_empty() { return f64::NAN; }
        let mid = v.len() / 2;
        let (_, m, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        *m
    };
    let mut row_d = Vec::new();
    let mut col_d = Vec::new();
    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i0 = row + c;
            if !grid.valid[i0] { continue; }
            if r + 1 < h && grid.valid[i0 + w] {
                let dx = (grid.x[i0 + w] - grid.x[i0]) as f64;
                let dy = (grid.y[i0 + w] - grid.y[i0]) as f64;
                let dz = (grid.z[i0 + w] - grid.z[i0]) as f64;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d.is_finite() && d > 0.0 { row_d.push(d); }
            }
            if c + 1 < w && grid.valid[i0 + 1] {
                let dx = (grid.x[i0 + 1] - grid.x[i0]) as f64;
                let dy = (grid.y[i0 + 1] - grid.y[i0]) as f64;
                let dz = (grid.z[i0 + 1] - grid.z[i0]) as f64;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d.is_finite() && d > 0.0 { col_d.push(d); }
            }
        }
    }
    let m_rows = upper_med(row_d);
    let m_cols = upper_med(col_d);
    (m_rows * scale_xy[1] - 1.0, m_cols * scale_xy[0] - 1.0)
}

/// Exact median 3D physical grid edge step in voxels over all valid horizontal & vertical grid edges.
pub fn estimate_grid_step(grid: &TifxyzGrid) -> Option<f64> {
    let h = grid.height;
    let w = grid.width;
    let mut lens = Vec::new();
    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i0 = row + c;
            if !grid.valid[i0] { continue; }
            if c + 1 < w && grid.valid[i0 + 1] {
                let dx = (grid.x[i0 + 1] as f64) - (grid.x[i0] as f64);
                let dy = (grid.y[i0 + 1] as f64) - (grid.y[i0] as f64);
                let dz = (grid.z[i0 + 1] as f64) - (grid.z[i0] as f64);
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d.is_finite() && d > 1e-6 { lens.push(d); }
            }
            if r + 1 < h && grid.valid[i0 + w] {
                let dx = (grid.x[i0 + w] as f64) - (grid.x[i0] as f64);
                let dy = (grid.y[i0 + w] as f64) - (grid.y[i0] as f64);
                let dz = (grid.z[i0 + w] as f64) - (grid.z[i0] as f64);
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d.is_finite() && d > 1e-6 { lens.push(d); }
            }
        }
    }
    if lens.is_empty() { return None; }
    let mid = lens.len() / 2;
    let (_, med, _) = lens.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let m_hi = *med;
    if lens.len() % 2 == 1 {
        Some(m_hi)
    } else {
        let m_lo = lens[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(0.5 * (m_lo + m_hi))
    }
}

fn tri_rest_frame(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> Option<(f64, [f64; 3], [f64; 3], [f64; 3])> {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    if !l1.is_finite() || l1 <= 1e-6 { return None; }
    let inv_l1 = 1.0 / l1;
    let xhat = [e1[0] * inv_l1, e1[1] * inv_l1, e1[2] * inv_l1];
    let x2 = e2[0] * xhat[0] + e2[1] * xhat[1] + e2[2] * xhat[2];
    let perp = [e2[0] - x2 * xhat[0], e2[1] - x2 * xhat[1], e2[2] - x2 * xhat[2]];
    let y2 = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
    if !y2.is_finite() || y2 <= 1e-6 { return None; }
    let area = 0.5 * l1 * y2;
    if !area.is_finite() || area <= 1e-6 { return None; }
    let e3 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let l2 = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt();
    let l3 = (e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]).sqrt();
    let max_e = l1.max(l2).max(l3);
    if max_e * max_e / area > 2000.0 { return None; }

    let nx = e1[1] * e2[2] - e1[2] * e2[1];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    let nz = e1[0] * e2[1] - e1[1] * e2[0];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    if !nlen.is_finite() || nlen <= 1e-12 { return None; }
    let unit_nrm = [nx / nlen, ny / nlen, nz / nlen];

    let gx = [-inv_l1, inv_l1, 0.0];
    let gy = [(x2 - l1) / (l1 * y2), -x2 / (l1 * y2), 1.0 / y2];
    Some((area, unit_nrm, gx, gy))
}

/// Build a clean TriMesh supporting explicit anisotropic `[step_u, step_v]` or isotropic median step.
pub fn build_trimesh_with_aniso_step(grid: &TifxyzGrid, step_uv: Option<[f64; 2]>) -> TriMesh {
    let h = grid.height;
    let w = grid.width;
    let (step_u, step_v) = match step_uv {
        Some([su, sv]) if su.is_finite() && sv.is_finite() && su > 0.0 && sv > 0.0 => (su, sv),
        _ => {
            let s = estimate_grid_step(grid).unwrap_or(20.0);
            (s, s)
        }
    };
    let step_vx = (step_u * step_v).sqrt();

    let mut raw_tris: Vec<[usize; 3]> = Vec::new();
    let get_p = |idx: usize| [grid.x[idx] as f64, grid.y[idx] as f64, grid.z[idx] as f64];

    for r in 0..h.saturating_sub(1) {
        for c in 0..w.saturating_sub(1) {
            let i00 = r * w + c;
            let i01 = r * w + (c + 1);
            let i10 = (r + 1) * w + c;
            let i11 = (r + 1) * w + (c + 1);
            let (v00, v01, v10, v11) = (grid.valid[i00], grid.valid[i01], grid.valid[i10], grid.valid[i11]);
            if v00 && v01 && v10 && v11 {
                raw_tris.push([i00, i01, i11]);
                raw_tris.push([i00, i11, i10]);
            } else if v00 && v01 && v10 {
                raw_tris.push([i00, i01, i10]);
            } else if v01 && v11 && v10 {
                raw_tris.push([i01, i11, i10]);
            } else if v00 && v01 && v11 {
                raw_tris.push([i00, i01, i11]);
            } else if v00 && v11 && v10 {
                raw_tris.push([i00, i11, i10]);
            }
        }
    }

    let mut kept_raw: Vec<([usize; 3], f64, [f64; 3], [f64; 3], [f64; 3])> = Vec::with_capacity(raw_tris.len());
    let mut sliver_dropped_tris = 0usize;
    let mut vert_used = vec![false; h * w];
    for t in raw_tris {
        if let Some((area, nrm, gx, gy)) = tri_rest_frame(get_p(t[0]), get_p(t[1]), get_p(t[2])) {
            vert_used[t[0]] = true;
            vert_used[t[1]] = true;
            vert_used[t[2]] = true;
            kept_raw.push((t, area, nrm, gx, gy));
        } else {
            sliver_dropped_tris += 1;
        }
    }

    let mut grid_to_vert = vec![u32::MAX; h * w];
    let mut pos3d = Vec::new();
    let mut grid_rc = Vec::new();
    for r in 0..h {
        for c in 0..w {
            let idx = r * w + c;
            if vert_used[idx] {
                grid_to_vert[idx] = pos3d.len() as u32;
                pos3d.push(get_p(idx));
                grid_rc.push([r, c]);
            }
        }
    }

    let nv = pos3d.len();
    let nt = kept_raw.len();
    let mut tris = Vec::with_capacity(nt);
    let mut areas = Vec::with_capacity(nt);
    let mut tri_normals = Vec::with_capacity(nt);
    let mut gx = Vec::with_capacity(nt);
    let mut gy = Vec::with_capacity(nt);
    let mut total_area = 0.0;
    for (t, a, nrm, gxi, gyi) in kept_raw {
        tris.push([grid_to_vert[t[0]], grid_to_vert[t[1]], grid_to_vert[t[2]]]);
        areas.push(a);
        tri_normals.push(nrm);
        gx.push(gxi);
        gy.push(gyi);
        total_area += a;
    }

    let mut parent: Vec<u32> = (0..nv as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }
    for t in &tris {
        let r0 = find(&mut parent, t[0]);
        let r1 = find(&mut parent, t[1]);
        let r2 = find(&mut parent, t[2]);
        if r0 != r1 { parent[r1 as usize] = r0; }
        let r0 = find(&mut parent, t[0]);
        if r0 != r2 { parent[r2 as usize] = r0; }
    }
    let mut root_to_cid = vec![u32::MAX; nv];
    let mut comp_id = vec![0u32; nv];
    let mut anchors = Vec::new();
    let mut next_cid = 0u32;
    for v in 0..nv {
        let rt = find(&mut parent, v as u32) as usize;
        if root_to_cid[rt] == u32::MAX {
            root_to_cid[rt] = next_cid;
            anchors.push(v as u32);
            next_cid += 1;
        }
        comp_id[v] = root_to_cid[rt];
    }

    TriMesh {
        height: h,
        width: w,
        step_u,
        step_v,
        step_vx,
        pos3d,
        grid_rc,
        grid_to_vert,
        tris,
        sliver_dropped_tris,
        areas,
        tri_normals,
        gx,
        gy,
        total_area,
        comp_id,
        anchors,
    }
}

pub fn build_trimesh_with_step(grid: &TifxyzGrid, step_override: Option<f64>) -> TriMesh {
    build_trimesh_with_aniso_step(grid, step_override.map(|s| [s, s]))
}

#[allow(dead_code)]
pub fn build_trimesh(grid: &TifxyzGrid) -> TriMesh {
    build_trimesh_with_aniso_step(grid, None)
}

/// Guaranteed flip-free initial UV from the tifxyz grid: u = col * step_u, v = row * step_v.
pub fn initial_grid_uv(mesh: &TriMesh) -> (Vec<f64>, Vec<f64>) {
    let nv = mesh.pos3d.len();
    let mut ux = Vec::with_capacity(nv);
    let mut uy = Vec::with_capacity(nv);
    for rc in &mesh.grid_rc {
        ux.push((rc[1] as f64) * mesh.step_u);
        uy.push((rc[0] as f64) * mesh.step_v);
    }
    (ux, uy)
}

/// Downsample a TifxyzGrid by 2x, also recording exact source fine-grid index for every coarse cell
/// so custom initial UV can be restricted consistently onto coarse pyramid levels without peeking at grid UV!
pub fn downsample_grid_2x_with_src(grid: &TifxyzGrid) -> (TifxyzGrid, Vec<usize>) {
    let ch = (grid.height + 1) / 2;
    let cw = (grid.width + 1) / 2;
    let mut x = vec![-1.0f32; ch * cw];
    let mut y = vec![-1.0f32; ch * cw];
    let mut z = vec![-1.0f32; ch * cw];
    let mut src_idx = vec![usize::MAX; ch * cw];
    for cr in 0..ch {
        let r = (cr * 2).min(grid.height - 1);
        for cc in 0..cw {
            let c = (cc * 2).min(grid.width - 1);
            let src = r * grid.width + c;
            let dst = cr * cw + cc;
            if grid.valid[src] {
                x[dst] = grid.x[src];
                y[dst] = grid.y[src];
                z[dst] = grid.z[src];
                src_idx[dst] = src;
            } else {
                'blk: for dr in 0..2 {
                    for dc in 0..2 {
                        let rr = r + dr;
                        let cc2 = c + dc;
                        if rr < grid.height && cc2 < grid.width {
                            let s2 = rr * grid.width + cc2;
                            if grid.valid[s2] {
                                x[dst] = grid.x[s2];
                                y[dst] = grid.y[s2];
                                z[dst] = grid.z[s2];
                                src_idx[dst] = s2;
                                break 'blk;
                            }
                        }
                    }
                }
            }
        }
    }
    (TifxyzGrid::from_xyz(ch, cw, x, y, z), src_idx)
}

/// Restrict fine-level UV coordinates onto a 2x-coarser TriMesh using the exact injected source nodes.
pub fn restrict_uv_2x(
    fine: &TriMesh,
    f_ux: &[f64],
    f_uy: &[f64],
    coarse: &TriMesh,
    coarse_to_fine_grid: &[usize],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let nv = coarse.pos3d.len();
    let mut c_ux = vec![0.0f64; nv];
    let mut c_uy = vec![0.0f64; nv];
    let cw = coarse.width;
    for (cvid, &[cr, cc]) in coarse.grid_rc.iter().enumerate() {
        let fg = coarse_to_fine_grid[cr * cw + cc];
        if fg == usize::MAX { return None; }
        let fvid = fine.grid_to_vert[fg];
        if fvid == u32::MAX { return None; }
        c_ux[cvid] = f_ux[fvid as usize];
        c_uy[cvid] = f_uy[fvid as usize];
    }
    Some((c_ux, c_uy))
}

/// Prolongate solved UV from a 2x-coarser TriMesh to a finer TriMesh via FAS displacement
/// prolongation: `u_fine = base_fine + P(u_coarse - base_coarse)`.
/// In the interior where all 4 coarse corners exist and `base` is affine, this equals standard
/// bilinear prolongation; at irregular mask boundaries/holes, prolongating the smooth displacement
/// field avoids collapsing boundary vertices onto their neighbors (eliminating boundary flips!).
pub fn prolongate_uv_2x(
    coarse: &TriMesh,
    c_ux: &[f64],
    c_uy: &[f64],
    c_base_ux: &[f64],
    c_base_uy: &[f64],
    fine: &TriMesh,
    f_base_ux: &[f64],
    f_base_uy: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let ch = coarse.height;
    let cw = coarse.width;
    let nv = fine.pos3d.len();
    let mut f_ux = vec![0.0f64; nv];
    let mut f_uy = vec![0.0f64; nv];

    let get_c_du = |cr: usize, cc: usize| -> Option<(f64, f64)> {
        if cr >= ch || cc >= cw { return None; }
        let vid = coarse.grid_to_vert[cr * cw + cc];
        if vid == u32::MAX {
            None
        } else {
            let v = vid as usize;
            Some((c_ux[v] - c_base_ux[v], c_uy[v] - c_base_uy[v]))
        }
    };

    for (vid, &[r, c]) in fine.grid_rc.iter().enumerate() {
        let cr0 = (r / 2).min(ch.saturating_sub(1));
        let cc0 = (c / 2).min(cw.saturating_sub(1));
        let cr1 = (cr0 + 1).min(ch.saturating_sub(1));
        let cc1 = (cc0 + 1).min(cw.saturating_sub(1));
        let fr = (r as f64) * 0.5 - (cr0 as f64);
        let fc = (c as f64) * 0.5 - (cc0 as f64);

        let w00 = (1.0 - fr) * (1.0 - fc);
        let w01 = (1.0 - fr) * fc;
        let w10 = fr * (1.0 - fc);
        let w11 = fr * fc;

        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sw = 0.0;
        for (wt, opt) in [
            (w00, get_c_du(cr0, cc0)),
            (w01, get_c_du(cr0, cc1)),
            (w10, get_c_du(cr1, cc0)),
            (w11, get_c_du(cr1, cc1)),
        ] {
            if wt > 0.0 {
                if let Some((dux, duy)) = opt {
                    sx += wt * dux;
                    sy += wt * duy;
                    sw += wt;
                }
            }
        }
        if sw > 1e-6 {
            f_ux[vid] = f_base_ux[vid] + sx / sw;
            f_uy[vid] = f_base_uy[vid] + sy / sw;
        } else {
            let mut found = false;
            let mut bx = 0.0;
            let mut by = 0.0;
            let mut bcnt = 0.0;
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    let rr = cr0 as isize + dr;
                    let cc = cc0 as isize + dc;
                    if rr >= 0 && cc >= 0 {
                        if let Some((dux, duy)) = get_c_du(rr as usize, cc as usize) {
                            bx += dux;
                            by += duy;
                            bcnt += 1.0;
                            found = true;
                        }
                    }
                }
            }
            if !found { return None; }
            f_ux[vid] = f_base_ux[vid] + bx / bcnt;
            f_uy[vid] = f_base_uy[vid] + by / bcnt;
        }
    }
    Some((f_ux, f_uy))
}
