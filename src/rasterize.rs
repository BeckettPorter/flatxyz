//! Rigid scroll-Z orientation alignment (opt-in), collision-only multi-component UV packing,
//! deterministic UV quantization, and exact barycentric tifxyz re-rasterizer (v0.3.20) with:
//! - Pass 0: exact min-energy barycentric rasterization
//! - Pass 0.5: fixed-perimeter strictly-interior on-surface crease-ridge UV refinement
//! - Pass 1: orthogonal + diagonal 3D jump & component seam guard
//! - Pass 2: unbounded iterative source-chart orientation (both diagonals), displaced UV
//!   orientation, quantized f32 normal consistency, exact full-edge valid source-triangle
//!   coverage, and explicit collapsed-chord guard (`s2_3d < 1/2.8` on `d(XYZ)/d(grid)`).

use crate::mesh::TriMesh;
use crate::tiff_io::TifxyzGrid;

const MAX_OUT_DIM: usize = 65_536;
const MAX_OUT_CELLS: usize = 100_000_000;
const UV_SNAP_DIVISOR: f64 = 16384.0; // 2^-14 * out_step
const CHORD_GUARD_MIN_S2: f64 = 1.0 / 2.8;

#[derive(Clone, Copy, Debug)]
pub struct RasterOptions {
    pub crease_opt: bool,
    pub chord_guard: bool,
    pub lattice_anchor: Option<[f64; 2]>,
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            crease_opt: true,
            chord_guard: true,
            lattice_anchor: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PackResult {
    pub lattice_anchor: Option<[f64; 2]>,
    pub shifts_cells: Vec<[i64; 2]>,
    #[allow(dead_code)]
    pub any_moved: bool,
}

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
    pub displaced_uv_inversions: usize,
    pub crease_opt_moved_cells: usize,
    pub pass2_passes: usize,
    pub chord_guard_dropped_faces: usize,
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
/// Does NOT pack components (see `pack_uv_components`).
pub fn align_uv_to_scroll_z(mesh: &TriMesh, ux: &mut [f64], uy: &mut [f64]) -> (f64, Vec<f64>) {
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
        if det.abs() < 1e-12 {
            continue;
        }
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
    let mut comp_rot_deg = vec![0.0; n_comps];
    for c in 0..n_comps {
        let nrm = (gzx[c] * gzx[c] + gzy[c] * gzy[c]).sqrt();
        if nrm > 1e-9 {
            let cur_ang = gzy[c].atan2(gzx[c]);
            let rot = std::f64::consts::FRAC_PI_2 - cur_ang;
            angles[c] = rot;
            comp_rot_deg[c] = rot.to_degrees();
            if nrm > best_norm {
                best_norm = nrm;
                main_deg = comp_rot_deg[c];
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

    (main_deg, comp_rot_deg)
}

/// Pack disconnected UV components ONLY when their rasterized cell footprints collide
/// within a 2-cell Chebyshev halo. Non-colliding islands (including islands inside holes
/// or interlocking L-shapes) are never moved. When a collision occurs, ONLY the smaller
/// colliding component (fewer triangles, tie-break by higher comp_id) is shifted rightward
/// past `current_max_x + 4 * out_step` by an exact positive integer multiple of `out_step`,
/// and the original pre-packing `(min_x, min_y)` lattice anchor is preserved so unmoved
/// components retain their exact sampling phase.
pub fn pack_uv_components(
    mesh: &TriMesh,
    ux: &mut [f64],
    uy: &mut [f64],
    out_step: f64,
) -> Result<PackResult, String> {
    if !out_step.is_finite() || out_step <= 0.0 {
        return Err(format!("Invalid output step_vx for packing: {}", out_step));
    }
    let n_comps = mesh.anchors.len().max(1);
    let mut shifts_cells = vec![[0i64, 0i64]; n_comps];
    if n_comps <= 1 || mesh.tris.is_empty() {
        return Ok(PackResult {
            lattice_anchor: None,
            shifts_cells,
            any_moved: false,
        });
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut comp_min_x = vec![f64::INFINITY; n_comps];
    let mut comp_max_x = vec![f64::NEG_INFINITY; n_comps];
    for i in 0..ux.len() {
        if !ux[i].is_finite() || !uy[i].is_finite() {
            return Err("Non-finite UV coordinates in component packer".into());
        }
        let cid = mesh.comp_id[i] as usize;
        if ux[i] < min_x { min_x = ux[i]; }
        if ux[i] > max_x { max_x = ux[i]; }
        if uy[i] < min_y { min_y = uy[i]; }
        if uy[i] > max_y { max_y = uy[i]; }
        if ux[i] < comp_min_x[cid] { comp_min_x[cid] = ux[i]; }
        if ux[i] > comp_max_x[cid] { comp_max_x[cid] = ux[i]; }
    }

    let inv_s = 1.0 / out_step;
    let span_x = ((max_x - min_x) * inv_s).ceil();
    let span_y = ((max_y - min_y) * inv_s).ceil();
    if !span_x.is_finite() || !span_y.is_finite() || span_x < 0.0 || span_y < 0.0 {
        return Err("Invalid UV bounds in component packer".into());
    }
    let out_w = (span_x as usize).saturating_add(3);
    let out_h = (span_y as usize).saturating_add(3);
    let n_out = out_h.checked_mul(out_w).ok_or("Component packer grid dimensions overflow")?;
    if out_w > MAX_OUT_DIM || out_h > MAX_OUT_DIM || n_out > MAX_OUT_CELLS {
        return Err(format!(
            "Component packer grid {}x{} ({} cells) exceeds safety limit ({} side / {} cells)",
            out_h, out_w, n_out, MAX_OUT_DIM, MAX_OUT_CELLS
        ));
    }

    let mut comp_tris: Vec<Vec<usize>> = vec![Vec::new(); n_comps];
    for (t, idx) in mesh.tris.iter().enumerate() {
        let cid = mesh.comp_id[idx[0] as usize] as usize;
        comp_tris[cid].push(t);
    }

    // Largest components first (more triangles; tie-break by lower comp_id)
    let mut order: Vec<usize> = (0..n_comps).collect();
    order.sort_by(|&a, &b| {
        comp_tris[b]
            .len()
            .cmp(&comp_tris[a].len())
            .then_with(|| a.cmp(&b))
    });

    let orig_anchor = [min_x, min_y];
    let mut owner = vec![u32::MAX; n_out];
    let mut cur_max_x = max_x;
    let mut any_moved = false;
    let mut comp_cells: Vec<usize> = Vec::new();
    let eps = -1e-5f64;

    for &cid in &order {
        if comp_tris[cid].is_empty() {
            continue;
        }
        comp_cells.clear();
        for &t in &comp_tris[cid] {
            let idx = mesh.tris[t];
            let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
            let x0 = (ux[i0] - min_x) * inv_s + 1.0;
            let y0 = (uy[i0] - min_y) * inv_s + 1.0;
            let x1 = (ux[i1] - min_x) * inv_s + 1.0;
            let y1 = (uy[i1] - min_y) * inv_s + 1.0;
            let x2 = (ux[i2] - min_x) * inv_s + 1.0;
            let y2 = (uy[i2] - min_y) * inv_s + 1.0;

            // Use the exact Pass-0 rasterization footprint (no phantom rounded-vertex promotion!).
            let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
            if denom.abs() < 1e-12 {
                continue;
            }
            let inv_den = 1.0 / denom;
            let c_lo = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
            let c_hi = (x0.max(x1).max(x2).ceil() as isize).min((out_w - 1) as isize) as usize;
            let r_lo = (y0.min(y1).min(y2).floor() as isize).max(0) as usize;
            let r_hi = (y0.max(y1).max(y2).ceil() as isize).min((out_h - 1) as isize) as usize;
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
                    comp_cells.push(r * out_w + c);
                }
            }
        }
        comp_cells.sort_unstable();
        comp_cells.dedup();

        let mut collides = false;
        'chk: for &cell in &comp_cells {
            let r = (cell / out_w) as isize;
            let c = (cell % out_w) as isize;
            let r0 = (r - 2).max(0) as usize;
            let r1 = (r + 2).min((out_h - 1) as isize) as usize;
            let c0 = (c - 2).max(0) as usize;
            let c1 = (c + 2).min((out_w - 1) as isize) as usize;
            for rr in r0..=r1 {
                let row_off = rr * out_w;
                for cc in c0..=c1 {
                    if owner[row_off + cc] != u32::MAX {
                        collides = true;
                        break 'chk;
                    }
                }
            }
        }

        if !collides {
            for &cell in &comp_cells {
                owner[cell] = cid as u32;
            }
        } else {
            let min_needed = (cur_max_x + 4.0 * out_step) - comp_min_x[cid];
            let shift_c = ((min_needed * inv_s).ceil() as i64).max(1);
            let dx = (shift_c as f64) * out_step;
            for i in 0..mesh.pos3d.len() {
                if mesh.comp_id[i] as usize == cid {
                    ux[i] += dx;
                }
            }
            cur_max_x = cur_max_x.max(comp_max_x[cid] + dx);
            shifts_cells[cid] = [shift_c, 0];
            any_moved = true;
        }
    }

    Ok(PackResult {
        lattice_anchor: if any_moved { Some(orig_anchor) } else { None },
        shifts_cells,
        any_moved,
    })
}

/// Deterministic UV quantization to `q = out_step / 16384` (`2^-14 * out_step`), absorbing
/// cross-platform `libm` / thread ULP drift before Pass 0 and `--export-uv`.
#[inline]
pub fn snap_scalar_deterministic(val: f64, out_step: f64) -> f64 {
    let q = out_step / UV_SNAP_DIVISOR;
    if !q.is_finite() || q <= 0.0 || !val.is_finite() {
        return val;
    }
    (val / q).round() * q
}

pub fn snap_uv_deterministic(ux: &mut [f64], uy: &mut [f64], out_step: f64) {
    let q = out_step / UV_SNAP_DIVISOR;
    if !q.is_finite() || q <= 0.0 {
        return;
    }
    for u in ux.iter_mut() {
        *u = (*u / q).round() * q;
    }
    for v in uy.iter_mut() {
        *v = (*v / q).round() * q;
    }
}

#[inline]
fn tris_share_vertex(a: [u32; 3], b: [u32; 3]) -> bool {
    a[0] == b[0] || a[0] == b[1] || a[0] == b[2]
        || a[1] == b[0] || a[1] == b[1] || a[1] == b[2]
        || a[2] == b[0] || a[2] == b[1] || a[2] == b[2]
}

#[inline(always)]
fn det2d(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

/// Exact 2D Sutherland-Hodgman intersection twice-area of two CCW triangles `ta` and `tb`.
/// Pure IEEE-754 `+ - * /`, stack-allocated, zero `libm` calls.
#[inline]
fn tri_tri_overlap_2a(ta: [[f64; 2]; 3], tb: [[f64; 2]; 3]) -> f64 {
    let mut a = [[0.0f64; 2]; 12];
    let mut b = [[0.0f64; 2]; 12];
    a[0] = ta[0];
    a[1] = ta[1];
    a[2] = ta[2];
    let mut n = 3usize;
    for edge in 0..3 {
        let p0 = tb[edge];
        let p1 = tb[(edge + 1) % 3];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let mut xp = a[n - 1][0];
        let mut yp = a[n - 1][1];
        let mut dp = dx * (yp - p0[1]) - dy * (xp - p0[0]);
        let mut m = 0usize;
        for j in 0..n {
            let x = a[j][0];
            let y = a[j][1];
            let d = dx * (y - p0[1]) - dy * (x - p0[0]);
            if (dp < 0.0) != (d < 0.0) {
                let f = dp / (dp - d);
                b[m] = [xp + f * (x - xp), yp + f * (y - yp)];
                m += 1;
            }
            if d >= 0.0 {
                b[m] = [x, y];
                m += 1;
            }
            xp = x;
            yp = y;
            dp = d;
        }
        if m < 3 {
            return 0.0;
        }
        a[..m].copy_from_slice(&b[..m]);
        n = m;
    }
    let mut area2 = 0.0;
    for j in 2..n {
        area2 += (a[j - 1][0] - a[0][0]) * (a[j][1] - a[0][1])
            - (a[j - 1][1] - a[0][1]) * (a[j][0] - a[0][0]);
    }
    area2
}

/// Exact interior missing-source-area check for a CCW output face `ta` (source twice-area `det_src`):
/// returns `true` iff `ta` encloses missing/inactive input surface area > `1e-6 + 1e-9 * det_src`.
/// Fast-paths in O(1) when every source cell in `ta`'s AABB is fully covered.
#[inline]
fn face_encloses_missing_source(
    ta: [[f64; 2]; 3],
    det_src: f64,
    cell_mask: &[u8],
    ch: usize,
    cw: usize,
) -> bool {
    if ch == 0 || cw == 0 {
        return true;
    }
    let min_c = ta[0][0].min(ta[1][0]).min(ta[2][0]);
    let max_c = ta[0][0].max(ta[1][0]).max(ta[2][0]);
    let min_r = ta[0][1].min(ta[1][1]).min(ta[2][1]);
    let max_r = ta[0][1].max(ta[1][1]).max(ta[2][1]);
    if min_c < -1e-6 || min_r < -1e-6 || max_c > (cw as f64) + 1e-6 || max_r > (ch as f64) + 1e-6 {
        return true;
    }
    let c_lo = (min_c.floor() as isize).clamp(0, (cw - 1) as isize) as usize;
    let c_hi = ((max_c.ceil() as isize) - 1).clamp(c_lo as isize, (cw - 1) as isize) as usize;
    let r_lo = (min_r.floor() as isize).clamp(0, (ch - 1) as isize) as usize;
    let r_hi = ((max_r.ceil() as isize) - 1).clamp(r_lo as isize, (ch - 1) as isize) as usize;

    let tol = 1e-6 + 1e-9 * det_src;
    let mut missing_2a = 0.0f64;
    for rr in r_lo..=r_hi {
        let row_off = rr * cw;
        let y0 = rr as f64;
        let y1 = (rr + 1) as f64;
        for cc in c_lo..=c_hi {
            let m = cell_mask[row_off + cc];
            if (m & 3) == 3 || (m & 12) == 12 {
                continue;
            }
            let x0 = cc as f64;
            let x1 = (cc + 1) as f64;
            if m == 0 {
                missing_2a += tri_tri_overlap_2a(ta, [[x0, y0], [x1, y0], [x1, y1]]);
                missing_2a += tri_tri_overlap_2a(ta, [[x0, y0], [x1, y1], [x0, y1]]);
            } else if m == 1 {
                // bit 0 active (00-01-11) => missing 00-11-10
                missing_2a += tri_tri_overlap_2a(ta, [[x0, y0], [x1, y1], [x0, y1]]);
            } else if m == 2 {
                // bit 1 active (00-11-10) => missing 00-01-11
                missing_2a += tri_tri_overlap_2a(ta, [[x0, y0], [x1, y0], [x1, y1]]);
            } else if m == 4 {
                // bit 2 active (00-01-10) => missing 01-11-10
                missing_2a += tri_tri_overlap_2a(ta, [[x1, y0], [x1, y1], [x0, y1]]);
            } else if m == 8 {
                // bit 3 active (01-11-10) => missing 00-01-10
                missing_2a += tri_tri_overlap_2a(ta, [[x0, y0], [x1, y0], [x0, y1]]);
            }
            if missing_2a > tol {
                return true;
            }
        }
    }
    false
}

/// Compute `(E_SD, s2_3d, dot_n_f32)` for an output triangle `(pa, pb, pc)` on grid corners
/// `(ga, gb, gc)` where `s2_3d` is the smaller singular value of `d(XYZ)/d(grid)`.
/// Pure IEEE-754 arithmetic (`+ - * / sqrt`, zero `libm` calls).
#[inline(always)]
fn face_metrics_f32(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    ga: [f64; 2],
    gb: [f64; 2],
    gc: [f64; 2],
    na: [f64; 3],
    nb: [f64; 3],
    nc: [f64; 3],
    step_vx: f64,
) -> (f64, f64, f64) {
    let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    let n0 = e1[1] * e2[2] - e1[2] * e2[1];
    let n1 = e1[2] * e2[0] - e1[0] * e2[2];
    let n2 = e1[0] * e2[1] - e1[1] * e2[0];
    let dn = n0 * (na[0] + nb[0] + nc[0])
        + n1 * (na[1] + nb[1] + nc[1])
        + n2 * (na[2] + nb[2] + nc[2]);

    let x1 = (gb[0] - ga[0]) * step_vx;
    let y1 = (gb[1] - ga[1]) * step_vx;
    let x2 = (gc[0] - ga[0]) * step_vx;
    let y2 = (gc[1] - ga[1]) * step_vx;
    let inv_dt = 1.0 / (x1 * y2 - x2 * y1);

    let pu0 = (y2 * e1[0] - y1 * e2[0]) * inv_dt;
    let pu1 = (y2 * e1[1] - y1 * e2[1]) * inv_dt;
    let pu2 = (y2 * e1[2] - y1 * e2[2]) * inv_dt;
    let pv0 = (-x2 * e1[0] + x1 * e2[0]) * inv_dt;
    let pv1 = (-x2 * e1[1] + x1 * e2[1]) * inv_dt;
    let pv2 = (-x2 * e1[2] + x1 * e2[2]) * inv_dt;

    let aa = pu0 * pu0 + pu1 * pu1 + pu2 * pu2;
    let bb = pu0 * pv0 + pu1 * pv1 + pu2 * pv2;
    let dd = pv0 * pv0 + pv1 * pv1 + pv2 * pv2;
    let m = 0.5 * (aa + dd);
    let df = 0.5 * (aa - dd);
    let rad = (df * df + bb * bb).sqrt();
    let l1 = m + rad;
    let ar2 = n0 * n0 + n1 * n1 + n2 * n2;
    let det2 = ar2 * (inv_dt * inv_dt);
    let l2 = if l1 > 0.0 { det2 / l1 } else { 0.0 };
    let esd = 0.5 * (l1 + l2) * (1.0 + 1.0 / det2.max(1e-300));
    (esd, l2.sqrt(), dn)
}

/// Sample 3D coordinates from `in_grid` at fractional source `(sc, sr)`, returning `None` if the
/// enclosing 2x2 cell is out of bounds or lacks >= 3 valid corners (prevents hole bridging!).
#[inline]
fn sample_src_grid_xyz(in_grid: &TifxyzGrid, sc: f64, sr: f64) -> Option<[f64; 3]> {
    if !sc.is_finite() || !sr.is_finite() {
        return None;
    }
    let h = in_grid.height;
    let w = in_grid.width;
    if h < 2 || w < 2 {
        return None;
    }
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
    if cnt < 3 {
        return None;
    }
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
    if sum_w <= 1e-12 {
        return None;
    }
    Some([out[0] / sum_w, out[1] / sum_w, out[2] / sum_w])
}

/// Build a compact 4-bit active-source-triangle coverage mask per unit cell (r0, c0) of `in_grid`
/// directly from the exact active non-sliver triangles in `mesh.tris`:
/// - bit 0 (1): (0,0)-(0,1)-(1,1) => fc >= fr
/// - bit 1 (2): (0,0)-(1,0)-(1,1) => fr >= fc
/// - bit 2 (4): (0,0)-(0,1)-(1,0) => fc + fr <= 1
/// - bit 3 (8): (0,1)-(1,0)-(1,1) => fc + fr >= 1
fn build_source_cell_tri_mask(in_grid: &TifxyzGrid, mesh: &TriMesh) -> Vec<u8> {
    let ch = in_grid.height.saturating_sub(1);
    let cw = in_grid.width.saturating_sub(1);
    let mut mask = vec![0u8; ch * cw];
    if ch == 0 || cw == 0 {
        return mask;
    }
    for t in &mesh.tris {
        let rc0 = mesh.grid_rc[t[0] as usize];
        let rc1 = mesh.grid_rc[t[1] as usize];
        let rc2 = mesh.grid_rc[t[2] as usize];
        let r0 = rc0[0].min(rc1[0]).min(rc2[0]);
        let c0 = rc0[1].min(rc1[1]).min(rc2[1]);
        if r0 >= ch || c0 >= cw {
            continue;
        }
        let mut corners = 0u8;
        for rc in [rc0, rc1, rc2] {
            let dr = rc[0].saturating_sub(r0);
            let dc = rc[1].saturating_sub(c0);
            if dr <= 1 && dc <= 1 {
                corners |= 1u8 << (dr * 2 + dc);
            }
        }
        let bit = match corners {
            0b1011 => 1u8,
            0b1101 => 2u8,
            0b0111 => 4u8,
            0b1110 => 8u8,
            _ => 0u8,
        };
        mask[r0 * cw + c0] |= bit;
    }
    mask
}

#[inline]
fn pt_covered_by_active_src_tri(cell_mask: &[u8], h: usize, w: usize, sc: f64, sr: f64) -> bool {
    if !sc.is_finite() || !sr.is_finite() || h < 2 || w < 2 {
        return false;
    }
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
        if r0i < 0 || r0i >= ch as isize {
            continue;
        }
        let fr = sr - (r0i as f64);
        if fr < -eps || fr > 1.0 + eps {
            continue;
        }
        let r0 = r0i as usize;
        for &c0i in &c_cands {
            if c0i < 0 || c0i >= cw as isize {
                continue;
            }
            let fc = sc - (c0i as f64);
            if fc < -eps || fc > 1.0 + eps {
                continue;
            }
            let m = cell_mask[r0 * cw + (c0i as usize)];
            if m == 0 {
                continue;
            }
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
/// Uses pure IEEE-754 arithmetic (`dsc*dsc + dsr*dsr > 2.25`, zero `libm::hypot`).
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
    let check_path = dsc * dsc + dsr * dsr > 2.25;

    // Exact complete-quad fast-path: if every source cell touched by the segment's AABB is a
    // fully covered unit square and the path-length check is inactive, coverage is guaranteed.
    if !check_path && in_grid.height >= 2 && in_grid.width >= 2 {
        let cw = in_grid.width - 1;
        let ch = in_grid.height - 1;
        let min_c = sc0.min(sc1);
        let max_c = sc0.max(sc1);
        let min_r = sr0.min(sr1);
        let max_r = sr0.max(sr1);
        if min_c >= 0.0 && min_r >= 0.0 && max_c <= cw as f64 && max_r <= ch as f64 {
            let c_lo = (min_c.floor() as usize).min(cw - 1);
            let c_hi = (max_c.ceil() as usize).saturating_sub(1).min(cw - 1).max(c_lo);
            let r_lo = (min_r.floor() as usize).min(ch - 1);
            let r_hi = (max_r.ceil() as usize).saturating_sub(1).min(ch - 1).max(r_lo);
            if (c_hi - c_lo) <= 2 && (r_hi - r_lo) <= 2 {
                let mut all_full = true;
                'blk: for rr in r_lo..=r_hi {
                    let row_off = rr * cw;
                    for cc in c_lo..=c_hi {
                        let m = cell_mask[row_off + cc];
                        if (m & 3) != 3 && (m & 12) != 12 {
                            all_full = false;
                            break 'blk;
                        }
                    }
                }
                if all_full {
                    return true;
                }
            }
        }
    }

    ts_buf.clear();
    ts_buf.push(0.0);
    ts_buf.push(1.0);

    let push_family = |v0: f64, v1: f64, buf: &mut Vec<f64>| -> bool {
        let dv = v1 - v0;
        if dv.abs() <= 1e-12 {
            return true;
        }
        let lo = v0.min(v1).ceil() as isize;
        let hi = v0.max(v1).floor() as isize;
        if hi < lo {
            return true;
        }
        if hi - lo > 1024 {
            return false;
        }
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

    for i in 1..ts_buf.len() {
        let t1 = ts_buf[i];
        if t1 - prev_t <= 1e-9 {
            continue;
        }
        let tm = 0.5 * (prev_t + t1);
        let mc = sc0 + tm * dsc;
        let mr = sr0 + tm * dsr;
        if !pt_covered_by_active_src_tri(cell_mask, in_grid.height, in_grid.width, mc, mr) {
            return false;
        }
        if check_path {
            if let Some(q) = sample_src_grid_xyz(in_grid, mc, mr) {
                let dx = q[0] - prev_pt[0];
                let dy = q[1] - prev_pt[1];
                let dz = q[2] - prev_pt[2];
                path_len += (dx * dx + dy * dy + dz * dz).sqrt();
                prev_pt = q;
            } else {
                return false;
            }
        }
        prev_t = t1;
    }
    if check_path {
        let dx = pv[0] - prev_pt[0];
        let dy = pv[1] - prev_pt[1];
        let dz = pv[2] - prev_pt[2];
        path_len += (dx * dx + dy * dy + dz * dz).sqrt();
        if path_len > 3.0 * d3d.max(step_vx) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct TriUvCache {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    inv_den: f64,
    t_esd: f64,
    comp: u32,
    valid: bool,
}

struct EvalSample {
    tri: usize,
    w0: f64,
    w1: f64,
    rx32: f32,
    ry32: f32,
    rz32: f32,
    sc: f64,
    sr: f64,
    nrm: [f64; 3],
    t_esd: f64,
    d64: f64,
    d32: f64,
    genuine_overlap: bool,
}

#[inline]
fn eval_uv_f32(
    qx: f64,
    qy: f64,
    req_comp: u32,
    out_h: usize,
    out_w: usize,
    mesh: &TriMesh,
    tri_cache: &[TriUvCache],
    t_ptr: &[usize],
    t_dat: &[u32],
) -> Option<EvalSample> {
    if qx < -1e-4 || qy < -1e-4 || qx > (out_w as f64) - 1.0 + 1e-4 || qy > (out_h as f64) - 1.0 + 1e-4 {
        return None;
    }
    let c0 = (qx.floor() as isize).clamp(0, (out_w - 1) as isize) as usize;
    let r0 = (qy.floor() as isize).clamp(0, (out_h - 1) as isize) as usize;
    let cell = r0 * out_w + c0;
    let st = t_ptr[cell];
    let en = t_ptr[cell + 1];
    if st == en {
        return None;
    }

    let eps = -1e-5f64;
    let mut best_t = usize::MAX;
    let mut best_esd = f64::INFINITY;
    let mut best_w = [0.0f64; 3];
    // Track all covering triangles in this cell to recompute genuine_overlap accurately.
    let mut hit_stack = [0u32; 32];
    let mut n_hits = 0usize;
    let mut overflow_hits = false;

    for &tu in &t_dat[st..en] {
        let t = tu as usize;
        let tc = &tri_cache[t];
        let l0 = ((tc.y1 - tc.y2) * (qx - tc.x2) + (tc.x2 - tc.x1) * (qy - tc.y2)) * tc.inv_den;
        if l0 < eps { continue; }
        let l1 = ((tc.y2 - tc.y0) * (qx - tc.x2) + (tc.x0 - tc.x2) * (qy - tc.y2)) * tc.inv_den;
        if l1 < eps { continue; }
        let l2 = 1.0 - l0 - l1;
        if l2 < eps { continue; }

        if n_hits < 32 {
            hit_stack[n_hits] = tu;
            n_hits += 1;
        } else {
            overflow_hits = true;
        }

        if tc.comp == req_comp && (best_t == usize::MAX || tc.t_esd < best_esd) {
            let mut w0 = l0.max(0.0);
            let mut w1 = l1.max(0.0);
            let w2_raw = l2.max(0.0);
            let ws = w0 + w1 + w2_raw;
            w0 /= ws;
            w1 /= ws;
            // Exact match to FCR1 reconstruction (`w2 = 1.0 - w0 - w1`) for bit-exact f32 replay.
            let w2 = 1.0 - w0 - w1;
            best_t = t;
            best_esd = tc.t_esd;
            best_w = [w0, w1, w2];
        }
    }

    if best_t == usize::MAX {
        return None;
    }

    let best_idx = mesh.tris[best_t];
    let mut is_overlap = false;
    if !overflow_hits {
        for &ht in &hit_stack[..n_hits] {
            let ht_u = ht as usize;
            if ht_u != best_t && !tris_share_vertex(best_idx, mesh.tris[ht_u]) {
                is_overlap = true;
                break;
            }
        }
    } else {
        for &tu in &t_dat[st..en] {
            let t = tu as usize;
            if t == best_t { continue; }
            let tc = &tri_cache[t];
            let l0 = ((tc.y1 - tc.y2) * (qx - tc.x2) + (tc.x2 - tc.x1) * (qy - tc.y2)) * tc.inv_den;
            if l0 < eps { continue; }
            let l1 = ((tc.y2 - tc.y0) * (qx - tc.x2) + (tc.x0 - tc.x2) * (qy - tc.y2)) * tc.inv_den;
            if l1 < eps { continue; }
            let l2 = 1.0 - l0 - l1;
            if l2 < eps { continue; }
            if !tris_share_vertex(best_idx, mesh.tris[t]) {
                is_overlap = true;
                break;
            }
        }
    }

    let (i0, i1, i2) = (best_idx[0] as usize, best_idx[1] as usize, best_idx[2] as usize);
    let p0 = mesh.pos3d[i0];
    let p1 = mesh.pos3d[i1];
    let p2 = mesh.pos3d[i2];
    let rc0 = mesh.grid_rc[i0];
    let rc1 = mesh.grid_rc[i1];
    let rc2 = mesh.grid_rc[i2];
    let n_unit = mesh.tri_normals[best_t];
    let (w0, w1, w2) = (best_w[0], best_w[1], best_w[2]);

    let rx64 = w0 * p0[0] + w1 * p1[0] + w2 * p2[0];
    let ry64 = w0 * p0[1] + w1 * p1[1] + w2 * p2[1];
    let rz64 = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
    let rx32 = rx64 as f32;
    let ry32 = ry64 as f32;
    let rz32 = rz64 as f32;
    let sc = w0 * (rc0[1] as f64) + w1 * (rc1[1] as f64) + w2 * (rc2[1] as f64);
    let sr = w0 * (rc0[0] as f64) + w1 * (rc1[0] as f64) + w2 * (rc2[0] as f64);
    let d64 = ((rx64 - p0[0]) * n_unit[0]
        + (ry64 - p0[1]) * n_unit[1]
        + (rz64 - p0[2]) * n_unit[2])
        .abs();
    let qdx = rx32 as f64 - rx64;
    let qdy = ry32 as f64 - ry64;
    let qdz = rz32 as f64 - rz64;
    let d32 = (qdx * qdx + qdy * qdy + qdz * qdz).sqrt();

    Some(EvalSample {
        tri: best_t,
        w0,
        w1,
        rx32,
        ry32,
        rz32,
        sc,
        sr,
        nrm: n_unit,
        t_esd: best_esd,
        d64,
        d32,
        genuine_overlap: is_overlap,
    })
}

#[inline]
fn quad_faces(valid_mask: &[bool], out_w: usize, r: usize, c: usize) -> (usize, [[usize; 3]; 2]) {
    let a = r * out_w + c;
    let b = a + 1;
    let d = a + out_w;
    let e = d + 1;
    let (va, vb, vd, ve) = (valid_mask[a], valid_mask[b], valid_mask[d], valid_mask[e]);
    if va && vb && vd && ve {
        (2, [[a, b, e], [a, e, d]])
    } else if va && vb && vd {
        (1, [[a, b, d], [0, 0, 0]])
    } else if vb && ve && vd {
        (1, [[b, e, d], [0, 0, 0]])
    } else if va && vb && ve {
        (1, [[a, b, e], [0, 0, 0]])
    } else if va && ve && vd {
        (1, [[a, e, d], [0, 0, 0]])
    } else {
        (0, [[0, 0, 0]; 2])
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_ring_v2(
    k: usize,
    ox: &[f32],
    oy: &[f32],
    oz: &[f32],
    src_col: &[f64],
    src_row: &[f64],
    u_cell: &[f64],
    v_cell: &[f64],
    src_nrm: &[[f64; 3]],
    winner_tri: &[u32],
    raw_ok: &[bool],
    out_h: usize,
    out_w: usize,
    in_grid: &TifxyzGrid,
    cell_tri_mask: &[u8],
    step_vx: f64,
    orth_lim2: f64,
    diag_lim2: f64,
    hard: bool,
    tri_dens: &[f64],
    ts_buf: &mut Vec<f64>,
) -> (bool, usize, f64, f64) {
    let r0 = k / out_w;
    let c0 = k % out_w;
    let mut bad = 0usize;
    let mut cost = 0.0f64;
    let mut max_e = 0.0f64;

    let r_lo = r0.saturating_sub(1);
    let r_hi = r0.min(out_h - 2);
    let c_lo = c0.saturating_sub(1);
    let c_hi = c0.min(out_w - 2);

    for r in r_lo..=r_hi {
        for c in c_lo..=c_hi {
            let (nf, faces) = quad_faces(raw_ok, out_w, r, c);
            if hard && nf == 2 {
                let a = r * out_w + c;
                let b = a + 1;
                let d = a + out_w;
                let e = d + 1;
                for [i, j, l] in [[a, b, e], [a, e, d], [a, b, d], [b, e, d]] {
                    if det2d(src_col[i], src_row[i], src_col[j], src_row[j], src_col[l], src_row[l]) < 0.2
                        || det2d(u_cell[i], v_cell[i], u_cell[j], v_cell[j], u_cell[l], v_cell[l]) < 0.2
                    {
                        return (false, 0, 0.0, 0.0);
                    }
                }
            }
            for f in 0..nf {
                let [a, b, d] = faces[f];
                if a != k && b != k && d != k {
                    continue;
                }
                let ds = det2d(src_col[a], src_row[a], src_col[b], src_row[b], src_col[d], src_row[d]);
                let pa = [ox[a] as f64, oy[a] as f64, oz[a] as f64];
                let pb = [ox[b] as f64, oy[b] as f64, oz[b] as f64];
                let pd = [ox[d] as f64, oy[d] as f64, oz[d] as f64];

                if hard {
                    if ds < 0.2 || det2d(u_cell[a], v_cell[a], u_cell[b], v_cell[b], u_cell[d], v_cell[d]) < 0.2 {
                        return (false, 0, 0.0, 0.0);
                    }
                    let sc_max = src_col[a].max(src_col[b]).max(src_col[d]);
                    let sc_min = src_col[a].min(src_col[b]).min(src_col[d]);
                    if sc_max - sc_min > 3.5 {
                        return (false, 0, 0.0, 0.0);
                    }
                    let sr_max = src_row[a].max(src_row[b]).max(src_row[d]);
                    let sr_min = src_row[a].min(src_row[b]).min(src_row[d]);
                    if sr_max - sr_min > 3.5 {
                        return (false, 0, 0.0, 0.0);
                    }
                    let pts = [pa, pb, pd];
                    let ids = [a, b, d];
                    for (ei, ej) in [(0usize, 1usize), (1, 2), (2, 0)] {
                        let u = ids[ei];
                        let v = ids[ej];
                        let pu = pts[ei];
                        let pv = pts[ej];
                        let dx = pv[0] - pu[0];
                        let dy = pv[1] - pu[1];
                        let dz = pv[2] - pu[2];
                        let d3d2 = dx * dx + dy * dy + dz * dz;
                        let is_diag = (u / out_w != v / out_w) && (u % out_w != v % out_w);
                        let lim2 = if is_diag { diag_lim2 } else { orth_lim2 };
                        if !d3d2.is_finite() || d3d2 > lim2 {
                            return (false, 0, 0.0, 0.0);
                        }
                        if !edge_exact_valid_source_coverage(
                            in_grid, cell_tri_mask,
                            src_col[u], src_row[u], src_col[v], src_row[v],
                            pu, pv, d3d2.sqrt(), step_vx, ts_buf,
                        ) {
                            return (false, 0, 0.0, 0.0);
                        }
                    }
                }

                let ga = [(a % out_w) as f64, (a / out_w) as f64];
                let gb = [(b % out_w) as f64, (b / out_w) as f64];
                let gd = [(d % out_w) as f64, (d / out_w) as f64];
                let (esd, _s2, dn) = face_metrics_f32(
                    pa, pb, pd, ga, gb, gd, src_nrm[a], src_nrm[b], src_nrm[d], step_vx,
                );
                if hard && !esd.is_finite() {
                    return (false, 0, 0.0, 0.0);
                }
                if dn <= 0.0 {
                    bad += 1;
                }
                let dens = (tri_dens[winner_tri[a] as usize]
                    + tri_dens[winner_tri[b] as usize]
                    + tri_dens[winner_tri[d] as usize])
                    / 3.0;
                cost += ds * dens * (esd - 2.0);
                if esd > max_e {
                    max_e = esd;
                }
            }
        }
    }
    (true, bad, cost, max_e)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FacePass2Result {
    Ok,
    FailedIntegrity,
    FailedChordGuard,
}

/// Default wrapper calling `rasterize_flattened_tifxyz_with_options(..., RasterOptions::default())`.
#[allow(dead_code)]
pub fn rasterize_flattened_tifxyz(
    in_grid: &TifxyzGrid,
    mesh: &TriMesh,
    ux: &[f64],
    uy: &[f64],
    step_vx: f64,
    rotation_deg: f64,
) -> Result<(TifxyzGrid, RasterReport, RasterCorresp), String> {
    rasterize_flattened_tifxyz_with_options(
        in_grid,
        mesh,
        ux,
        uy,
        step_vx,
        rotation_deg,
        RasterOptions::default(),
    )
}

/// Exact barycentric re-rasterization with Pass 0.5 strictly-interior crease-ridge refinement
/// and unbounded Pass 2 source-chart orientation, quantized f32 normal consistency, exact
/// full-edge source coverage, and explicit collapsed-chord deletion guard.
pub fn rasterize_flattened_tifxyz_with_options(
    in_grid: &TifxyzGrid,
    mesh: &TriMesh,
    ux: &[f64],
    uy: &[f64],
    step_vx: f64,
    rotation_deg: f64,
    opts: RasterOptions,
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

    // Honor preserved pre-packing lattice anchor when supplied (ensuring unmoved components keep exact phase).
    let anchor_x = opts.lattice_anchor.map(|a| a[0].min(min_x)).unwrap_or(min_x);
    let anchor_y = opts.lattice_anchor.map(|a| a[1].min(min_y)).unwrap_or(min_y);

    let inv_s = 1.0 / step_vx;
    let span_x = ((max_x - anchor_x) * inv_s).ceil();
    let span_y = ((max_y - anchor_y) * inv_s).ceil();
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

    let nt = mesh.tris.len();
    let mut tri_cache = Vec::with_capacity(nt);
    for t in 0..nt {
        let idx = mesh.tris[t];
        let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
        let x0 = (ux[i0] - anchor_x) * inv_s + 1.0;
        let y0 = (uy[i0] - anchor_y) * inv_s + 1.0;
        let x1 = (ux[i1] - anchor_x) * inv_s + 1.0;
        let y1 = (uy[i1] - anchor_y) * inv_s + 1.0;
        let x2 = (ux[i2] - anchor_x) * inv_s + 1.0;
        let y2 = (uy[i2] - anchor_y) * inv_s + 1.0;
        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if denom.abs() < 1e-12 {
            tri_cache.push(TriUvCache {
                x0, y0, x1, y1, x2, y2,
                inv_den: 0.0,
                t_esd: f64::INFINITY,
                comp: mesh.comp_id[i0],
                valid: false,
            });
            continue;
        }
        let gx = mesh.gx[t];
        let gy = mesh.gy[t];
        let j00 = ux[i0] * gx[0] + ux[i1] * gx[1] + ux[i2] * gx[2];
        let j01 = ux[i0] * gy[0] + ux[i1] * gy[1] + ux[i2] * gy[2];
        let j10 = uy[i0] * gx[0] + uy[i1] * gx[1] + uy[i2] * gx[2];
        let j11 = uy[i0] * gy[0] + uy[i1] * gy[1] + uy[i2] * gy[2];
        let det = (j00 * j11 - j01 * j10).max(1e-12);
        let t_esd = 0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11) * (1.0 + 1.0 / (det * det));
        tri_cache.push(TriUvCache {
            x0, y0, x1, y1, x2, y2,
            inv_den: 1.0 / denom,
            t_esd,
            comp: mesh.comp_id[i0],
            valid: true,
        });
    }

    // Pass 0: Exact Min-Energy Barycentric Rasterization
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
    for t in 0..nt {
        let tc = &tri_cache[t];
        if !tc.valid {
            continue;
        }
        let idx = mesh.tris[t];
        let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
        let c_lo = (tc.x0.min(tc.x1).min(tc.x2).floor() as isize).max(0) as usize;
        let c_hi = (tc.x0.max(tc.x1).max(tc.x2).ceil() as isize).min((out_w - 1) as isize) as usize;
        let r_lo = (tc.y0.min(tc.y1).min(tc.y2).floor() as isize).max(0) as usize;
        let r_hi = (tc.y0.max(tc.y1).max(tc.y2).ceil() as isize).min((out_h - 1) as isize) as usize;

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
                let l0 = ((tc.y1 - tc.y2) * (px - tc.x2) + (tc.x2 - tc.x1) * (py - tc.y2)) * tc.inv_den;
                if l0 < eps { continue; }
                let l1 = ((tc.y2 - tc.y0) * (px - tc.x2) + (tc.x0 - tc.x2) * (py - tc.y2)) * tc.inv_den;
                if l1 < eps { continue; }
                let l2 = 1.0 - l0 - l1;
                if l2 < eps { continue; }

                let mut w0 = l0.max(0.0);
                let mut w1 = l1.max(0.0);
                let w2_raw = l2.max(0.0);
                let ws = w0 + w1 + w2_raw;
                w0 /= ws;
                w1 /= ws;
                // Exact match to FCR1 reconstruction (`w2 = 1.0 - w0 - w1`) for bit-exact f32 replay.
                let w2 = 1.0 - w0 - w1;

                let cell = r * out_w + c;
                if written[cell] > 0 {
                    let prev_t = winner_tri[cell] as usize;
                    if !tris_share_vertex(mesh.tris[prev_t], idx) {
                        genuine_overlap[cell] = true;
                    }
                }
                if written[cell] == 0 || tc.t_esd < best_esd[cell] {
                    let rx64 = w0 * p0[0] + w1 * p1[0] + w2 * p2[0];
                    let ry64 = w0 * p0[1] + w1 * p1[1] + w2 * p2[1];
                    let rz64 = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let rx = rx64 as f32;
                    let ry = ry64 as f32;
                    let rz = rz64 as f32;
                    ox[cell] = rx;
                    oy[cell] = ry;
                    oz[cell] = rz;
                    best_esd[cell] = tc.t_esd;
                    winner_tri[cell] = t as u32;
                    win_w0[cell] = w0;
                    win_w1[cell] = w1;
                    src_col[cell] = w0 * (rc0[1] as f64) + w1 * (rc1[1] as f64) + w2 * (rc2[1] as f64);
                    src_row[cell] = w0 * (rc0[0] as f64) + w1 * (rc1[0] as f64) + w2 * (rc2[0] as f64);
                    src_nrm[cell] = n_unit;
                    src_comp[cell] = tc.comp;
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

    let cell_tri_mask = build_source_cell_tri_mask(in_grid, mesh);
    let orth_lim2 = (2.8 * step_vx) * (2.8 * step_vx);
    let diag_lim2 = 2.0 * orth_lim2;
    let mut ts_buf: Vec<f64> = Vec::with_capacity(64);

    // Per-cell UV sampling coordinates (initialized to integer grid coordinates (c, r))
    let mut u_cell = vec![0.0f64; n_out];
    let mut v_cell = vec![0.0f64; n_out];
    for r in 0..out_h {
        let rf = r as f64;
        let row_off = r * out_w;
        for c in 0..out_w {
            u_cell[row_off + c] = c as f64;
            v_cell[row_off + c] = rf;
        }
    }

    // Pass 0.5: Fixed-Perimeter Strictly-Interior On-Surface Crease-Ridge Refinement
    let mut crease_opt_moved_cells = 0usize;
    if opts.crease_opt && out_h >= 3 && out_w >= 3 {
        let raw_ok: Vec<bool> = written.iter().map(|&w| w > 0).collect();
        let tri_dens: Vec<f64> = mesh.areas.iter().map(|&a| 2.0 * a).collect();

        // Strictly interior cells (all 8 neighbors valid and same component)
        let mut inter = vec![false; n_out];
        for r in 1..(out_h - 1) {
            for c in 1..(out_w - 1) {
                let k = r * out_w + c;
                if !raw_ok[k] {
                    continue;
                }
                let ck = src_comp[k];
                let mut all8 = true;
                'nb: for dr in -1isize..=1 {
                    let nr = (r as isize + dr) as usize;
                    let nr_off = nr * out_w;
                    for dc in -1isize..=1 {
                        let j = nr_off + ((c as isize + dc) as usize);
                        if !raw_ok[j] || src_comp[j] != ck {
                            all8 = false;
                            break 'nb;
                        }
                    }
                }
                inter[k] = all8;
            }
        }

        // Tight crease-only seed: bad_n > 0 || max_E > 3.5, expanded by 1-ring only
        let mut seed_mask = vec![false; n_out];
        for k in 0..n_out {
            if !inter[k] {
                continue;
            }
            let (_, b, _, mx) = eval_ring_v2(
                k, &ox, &oy, &oz, &src_col, &src_row, &u_cell, &v_cell, &src_nrm, &winner_tri,
                &raw_ok, out_h, out_w, in_grid, &cell_tri_mask, step_vx, orth_lim2, diag_lim2,
                false, &tri_dens, &mut ts_buf,
            );
            if b > 0 || mx > 3.5 {
                seed_mask[k] = true;
            }
        }

        let mut active_mask = seed_mask.clone();
        for r in 1..(out_h - 1) {
            for c in 1..(out_w - 1) {
                let k = r * out_w + c;
                if !seed_mask[k] {
                    continue;
                }
                for dr in -1isize..=1 {
                    let nr = (r as isize + dr) as usize;
                    for dc in -1isize..=1 {
                        let j = nr * out_w + ((c as isize + dc) as usize);
                        if inter[j] {
                            active_mask[j] = true;
                        }
                    }
                }
            }
        }

        let active_cells: Vec<usize> = active_mask
            .iter()
            .enumerate()
            .filter_map(|(k, &a)| if a { Some(k) } else { None })
            .collect();

        if !active_cells.is_empty() {
            // Restrict CSR bucket population strictly to queried halo cells around active_cells
            // (100% bit-identical to global bucketing, with minimal RAM/time on large meshes).
            let mut tri_needed = vec![false; n_out];
            let mut feat_needed = vec![false; n_out];
            let mut min_fr = out_h;
            let mut max_fr = 0usize;
            let mut min_fc = out_w;
            let mut max_fc = 0usize;
            for &k in &active_cells {
                let r = (k / out_w) as isize;
                let c = (k % out_w) as isize;
                let r1_lo = (r - 1).max(0) as usize;
                let r1_hi = (r + 1).min((out_h - 1) as isize) as usize;
                let c1_lo = (c - 1).max(0) as usize;
                let c1_hi = (c + 1).min((out_w - 1) as isize) as usize;
                for rr in r1_lo..=r1_hi {
                    let off = rr * out_w;
                    for cc in c1_lo..=c1_hi {
                        tri_needed[off + cc] = true;
                    }
                }
                let r2_lo = (r - 2).max(0) as usize;
                let r2_hi = (r + 2).min((out_h - 1) as isize) as usize;
                let c2_lo = (c - 2).max(0) as usize;
                let c2_hi = (c + 2).min((out_w - 1) as isize) as usize;
                if r2_lo < min_fr { min_fr = r2_lo; }
                if r2_hi > max_fr { max_fr = r2_hi; }
                if c2_lo < min_fc { min_fc = c2_lo; }
                if c2_hi > max_fc { max_fc = c2_hi; }
                for rr in r2_lo..=r2_hi {
                    let off = rr * out_w;
                    for cc in c2_lo..=c2_hi {
                        feat_needed[off + cc] = true;
                    }
                }
            }

            // Build exact single-bucket CSR triangle spatial index over tri_needed cells.
            let mut t_cnt = vec![0usize; n_out + 1];
            let mut feat_tris: Vec<usize> = Vec::new();
            let mut tri_bboxes: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
            for t in 0..nt {
                let tc = &tri_cache[t];
                if !tc.valid {
                    continue;
                }
                let tmin_x = tc.x0.min(tc.x1).min(tc.x2);
                let tmax_x = tc.x0.max(tc.x1).max(tc.x2);
                let tmin_y = tc.y0.min(tc.y1).min(tc.y2);
                let tmax_y = tc.y0.max(tc.y1).max(tc.y2);
                let pad_x = 1e-4 * (tmax_x - tmin_x).max(1.0);
                let pad_y = 1e-4 * (tmax_y - tmin_y).max(1.0);
                let c_lo = ((tmin_x - pad_x).floor() as isize).clamp(0, (out_w - 1) as isize) as usize;
                let c_hi = ((tmax_x + pad_x).floor() as isize).clamp(0, (out_w - 1) as isize) as usize;
                let r_lo = ((tmin_y - pad_y).floor() as isize).clamp(0, (out_h - 1) as isize) as usize;
                let r_hi = ((tmax_y + pad_y).floor() as isize).clamp(0, (out_h - 1) as isize) as usize;
                if r_hi < min_fr || r_lo > max_fr || c_hi < min_fc || c_lo > max_fc {
                    continue;
                }
                let mut hits_tri = false;
                let mut hits_feat = false;
                for rr in r_lo..=r_hi {
                    let off = rr * out_w;
                    for cc in c_lo..=c_hi {
                        let cell = off + cc;
                        if tri_needed[cell] {
                            t_cnt[cell + 1] += 1;
                            hits_tri = true;
                        }
                        if feat_needed[cell] {
                            hits_feat = true;
                        }
                    }
                }
                if hits_tri {
                    tri_bboxes.push((t, r_lo, r_hi, c_lo, c_hi));
                }
                if hits_feat {
                    feat_tris.push(t);
                }
            }
            for i in 0..n_out {
                t_cnt[i + 1] += t_cnt[i];
            }
            let t_ptr = t_cnt;
            let mut t_cur = t_ptr[..n_out].to_vec();
            let mut t_dat = vec![0u32; t_ptr[n_out]];
            for &(t, r_lo, r_hi, c_lo, c_hi) in &tri_bboxes {
                for rr in r_lo..=r_hi {
                    let off = rr * out_w;
                    for cc in c_lo..=c_hi {
                        let cell = off + cc;
                        if tri_needed[cell] {
                            t_dat[t_cur[cell]] = t as u32;
                            t_cur[cell] += 1;
                        }
                    }
                }
            }

            // Build feature point CSR buckets (mesh vertices + sharp crease-edge midpoints dot < 0.3)
            let mut f_pts: Vec<[f64; 2]> = Vec::new();
            let mut f_cells: Vec<usize> = Vec::new();
            for v in 0..mesh.pos3d.len() {
                let vx = (ux[v] - anchor_x) * inv_s + 1.0;
                let vy = (uy[v] - anchor_y) * inv_s + 1.0;
                let cc = (vx.floor() as isize).clamp(0, (out_w - 1) as isize) as usize;
                let rr = (vy.floor() as isize).clamp(0, (out_h - 1) as isize) as usize;
                let cell = rr * out_w + cc;
                if feat_needed[cell] {
                    f_pts.push([vx, vy]);
                    f_cells.push(cell);
                }
            }
            let mut edge_list: Vec<(u32, u32, usize)> = Vec::with_capacity(feat_tris.len() * 3);
            for &t in &feat_tris {
                let idx = mesh.tris[t];
                for (a, b) in [(idx[0], idx[1]), (idx[1], idx[2]), (idx[2], idx[0])] {
                    let (u, v) = if a < b { (a, b) } else { (b, a) };
                    edge_list.push((u, v, t));
                }
            }
            edge_list.sort_unstable();
            for i in 0..edge_list.len().saturating_sub(1) {
                let (u0, v0, t0) = edge_list[i];
                let (u1, v1, t1) = edge_list[i + 1];
                if u0 == u1 && v0 == v1 {
                    let n0 = mesh.tri_normals[t0];
                    let n1 = mesh.tri_normals[t1];
                    let dot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
                    if dot < 0.3 {
                        let u = u0 as usize;
                        let v = v0 as usize;
                        let mx = 0.5 * ((ux[u] + ux[v]) - 2.0 * anchor_x) * inv_s + 1.0;
                        let my = 0.5 * ((uy[u] + uy[v]) - 2.0 * anchor_y) * inv_s + 1.0;
                        let cc = (mx.floor() as isize).clamp(0, (out_w - 1) as isize) as usize;
                        let rr = (my.floor() as isize).clamp(0, (out_h - 1) as isize) as usize;
                        let cell = rr * out_w + cc;
                        if feat_needed[cell] {
                            f_pts.push([mx, my]);
                            f_cells.push(cell);
                        }
                    }
                }
            }
            let mut f_ptr = vec![0usize; n_out + 1];
            for &cell in &f_cells {
                f_ptr[cell + 1] += 1;
            }
            for i in 0..n_out {
                f_ptr[i + 1] += f_ptr[i];
            }
            let mut f_cur = f_ptr[..n_out].to_vec();
            let mut f_dat = vec![0u32; f_pts.len()];
            for (idx, &cell) in f_cells.iter().enumerate() {
                f_dat[f_cur[cell]] = idx as u32;
                f_cur[cell] += 1;
            }

            // Up to 6 rounds in deterministic lexicographic (r, c) order
            const DIRS: [(f64, f64); 8] = [
                (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
                (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
            ];
            let mut cands: Vec<[f64; 2]> = Vec::with_capacity(256);
            let max_c_bump = 10.0 * step_vx * step_vx;

            for rnd in 0..6usize {
                let mut round_moves = 0usize;
                let step_pair = if rnd < 3 { [0.30, 0.12] } else { [0.06, 0.02] };

                for &k in &active_cells {
                    let r = k / out_w;
                    let c = k % out_w;
                    let rf = r as f64;
                    let cf = c as f64;
                    let (_, b0, c0, m0) = eval_ring_v2(
                        k, &ox, &oy, &oz, &src_col, &src_row, &u_cell, &v_cell, &src_nrm, &winner_tri,
                        &raw_ok, out_h, out_w, in_grid, &cell_tri_mask, step_vx, orth_lim2, diag_lim2,
                        false, &tri_dens, &mut ts_buf,
                    );
                    if b0 == 0 && m0 <= 3.0 {
                        continue;
                    }

                    let cur_u = u_cell[k];
                    let cur_v = v_cell[k];
                    cands.clear();
                    if rnd < 2 {
                        let vf = cur_v.floor() as isize;
                        let uf = cur_u.floor() as isize;
                        for dr in -1isize..=1 {
                            let rr = vf + dr;
                            if rr < 0 || rr >= out_h as isize { continue; }
                            let r_off = (rr as usize) * out_w;
                            for dc in -1isize..=1 {
                                let cc = uf + dc;
                                if cc < 0 || cc >= out_w as isize { continue; }
                                let fcell = r_off + (cc as usize);
                                for &fi in &f_dat[f_ptr[fcell]..f_ptr[fcell + 1]] {
                                    let q = f_pts[fi as usize];
                                    if (q[0] - cf).abs() <= 0.85 && (q[1] - rf).abs() <= 0.85 && cands.len() < 3900 {
                                        cands.push(q);
                                    }
                                }
                            }
                        }
                    }
                    for &hs in &step_pair {
                        for &(du, dv) in &DIRS {
                            let nu = cur_u + du * hs;
                            let nv = cur_v + dv * hs;
                            if (nu - cf).abs() <= 0.85 && (nv - rf).abs() <= 0.85 {
                                cands.push([nu, nv]);
                            }
                        }
                    }

                    // Save original state for atomic restore / commit
                    let orig_ox = ox[k];
                    let orig_oy = oy[k];
                    let orig_oz = oz[k];
                    let orig_sc = src_col[k];
                    let orig_sr = src_row[k];
                    let orig_nrm = src_nrm[k];
                    let orig_u = u_cell[k];
                    let orig_v = v_cell[k];
                    let orig_win = winner_tri[k];

                    // Pre-check static outer corner triangles and outer edges NOT touching k ONCE per cell.
                    // Since k is strictly interior (all 8 neighbors in raw_ok & same component), all 4
                    // incident quads are complete. Any static outer failure disqualifies all candidates.
                    let nw = k - out_w - 1;
                    let n_nb = k - out_w;
                    let ne = k - out_w + 1;
                    let w_nb = k - 1;
                    let e_nb = k + 1;
                    let sw = k + out_w - 1;
                    let s_nb = k + out_w;
                    let se = k + out_w + 1;

                    let mut static_ok = true;
                    for [a, b, d] in [[nw, n_nb, w_nb], [n_nb, ne, e_nb], [w_nb, s_nb, sw], [e_nb, se, s_nb]] {
                        if det2d(src_col[a], src_row[a], src_col[b], src_row[b], src_col[d], src_row[d]) < 0.2
                            || det2d(u_cell[a], v_cell[a], u_cell[b], v_cell[b], u_cell[d], v_cell[d]) < 0.2
                        {
                            static_ok = false;
                            break;
                        }
                    }
                    if static_ok {
                        let outer_edges: [(usize, usize, f64); 6] = [
                            (nw, n_nb, orth_lim2),
                            (w_nb, nw, orth_lim2),
                            (n_nb, e_nb, diag_lim2),
                            (s_nb, w_nb, diag_lim2),
                            (e_nb, se, orth_lim2),
                            (se, s_nb, orth_lim2),
                        ];
                        for (u, v, lim2) in outer_edges {
                            let pu = [ox[u] as f64, oy[u] as f64, oz[u] as f64];
                            let pv = [ox[v] as f64, oy[v] as f64, oz[v] as f64];
                            let dx = pv[0] - pu[0];
                            let dy = pv[1] - pu[1];
                            let dz = pv[2] - pu[2];
                            let d3d2 = dx * dx + dy * dy + dz * dz;
                            if !d3d2.is_finite()
                                || d3d2 > lim2
                                || !edge_exact_valid_source_coverage(
                                    in_grid, &cell_tri_mask,
                                    src_col[u], src_row[u], src_col[v], src_row[v],
                                    pu, pv, d3d2.sqrt(), step_vx, &mut ts_buf,
                                )
                            {
                                static_ok = false;
                                break;
                            }
                        }
                    }
                    if !static_ok {
                        continue;
                    }

                    // Precompute neighbor 3D coords and grid coords for fast candidate evaluation
                    let p_nw = [ox[nw] as f64, oy[nw] as f64, oz[nw] as f64];
                    let p_n  = [ox[n_nb] as f64, oy[n_nb] as f64, oz[n_nb] as f64];
                    let p_w  = [ox[w_nb] as f64, oy[w_nb] as f64, oz[w_nb] as f64];
                    let p_e  = [ox[e_nb] as f64, oy[e_nb] as f64, oz[e_nb] as f64];
                    let p_s  = [ox[s_nb] as f64, oy[s_nb] as f64, oz[s_nb] as f64];
                    let p_se = [ox[se] as f64, oy[se] as f64, oz[se] as f64];
                    let g_nw = [(nw % out_w) as f64, (nw / out_w) as f64];
                    let g_n  = [(n_nb % out_w) as f64, (n_nb / out_w) as f64];
                    let g_w  = [(w_nb % out_w) as f64, (w_nb / out_w) as f64];
                    let g_k  = [cf, rf];
                    let g_e  = [(e_nb % out_w) as f64, (e_nb / out_w) as f64];
                    let g_s  = [(s_nb % out_w) as f64, (s_nb / out_w) as f64];
                    let g_se = [(se % out_w) as f64, (se / out_w) as f64];

                    let mut bb = b0;
                    let mut bc = c0 - 1e-6;
                    let max_e_cap = m0.max(8.0);
                    let max_c_when_fix_n = c0 + max_c_bump;
                    let mut best_cand: Option<(EvalSample, [f64; 2])> = None;

                    let inner_tris: [[usize; 3]; 12] = [
                        [nw, n_nb, k], [nw, k, w_nb], [n_nb, k, w_nb],
                        [n_nb, e_nb, k], [n_nb, ne, k], [ne, e_nb, k],
                        [w_nb, k, s_nb], [w_nb, k, sw], [k, s_nb, sw],
                        [k, e_nb, se], [k, se, s_nb], [k, e_nb, s_nb],
                    ];
                    let ring_faces: [([usize; 3], [[f64; 2]; 3], [[f64; 3]; 3], usize); 6] = [
                        ([nw, n_nb, k],   [g_nw, g_n, g_k], [p_nw, p_n, [0.0; 3]], 2),
                        ([nw, k, w_nb],   [g_nw, g_k, g_w], [p_nw, [0.0; 3], p_w], 1),
                        ([n_nb, e_nb, k], [g_n, g_e, g_k],  [p_n, p_e, [0.0; 3]],  2),
                        ([w_nb, k, s_nb], [g_w, g_k, g_s],  [p_w, [0.0; 3], p_s],  1),
                        ([k, e_nb, se],   [g_k, g_e, g_se], [[0.0; 3], p_e, p_se], 0),
                        ([k, se, s_nb],   [g_k, g_se, g_s], [[0.0; 3], p_se, p_s], 0),
                    ];
                    let spokes: [(usize, [f64; 3], f64); 6] = [
                        (nw, p_nw, diag_lim2),
                        (n_nb, p_n, orth_lim2),
                        (w_nb, p_w, orth_lim2),
                        (e_nb, p_e, orth_lim2),
                        (s_nb, p_s, orth_lim2),
                        (se, p_se, diag_lim2),
                    ];

                    'cand_loop: for &cand in &cands {
                        let sample = match eval_uv_f32(
                            cand[0], cand[1], src_comp[k], out_h, out_w, mesh, &tri_cache, &t_ptr, &t_dat,
                        ) {
                            Some(s) => s,
                            None => continue,
                        };
                        let pk = [sample.rx32 as f64, sample.ry32 as f64, sample.rz32 as f64];
                        src_col[k] = sample.sc;
                        src_row[k] = sample.sr;
                        u_cell[k] = cand[0];
                        v_cell[k] = cand[1];

                        // 1. Both-diagonal quad convexity on all 12 corner triangles touching k
                        for &[a, b, d] in &inner_tris {
                            if det2d(src_col[a], src_row[a], src_col[b], src_row[b], src_col[d], src_row[d]) < 0.2
                                || det2d(u_cell[a], v_cell[a], u_cell[b], v_cell[b], u_cell[d], v_cell[d]) < 0.2
                            {
                                continue 'cand_loop;
                            }
                        }

                        // 2. Spoke 3D jump limits (6 distinct edges touching k)
                        let mut spoke_d3d = [0.0f64; 6];
                        for (si, &(_, pn, lim2)) in spokes.iter().enumerate() {
                            let dx = pn[0] - pk[0];
                            let dy = pn[1] - pk[1];
                            let dz = pn[2] - pk[2];
                            let d3d2 = dx * dx + dy * dy + dz * dz;
                            if !d3d2.is_finite() || d3d2 > lim2 {
                                continue 'cand_loop;
                            }
                            spoke_d3d[si] = d3d2.sqrt();
                        }

                        // 3. Source span <= 3.5 + face energy & normal counts in exact ring order
                        let mut b = 0usize;
                        let mut cs = 0.0f64;
                        let mut mx = 0.0f64;
                        let dens_k = tri_dens[sample.tri];
                        for &(ids, gs, mut pts, k_slot) in &ring_faces {
                            let [a, b_i, d] = ids;
                            let sc_max = src_col[a].max(src_col[b_i]).max(src_col[d]);
                            let sc_min = src_col[a].min(src_col[b_i]).min(src_col[d]);
                            if sc_max - sc_min > 3.5 {
                                continue 'cand_loop;
                            }
                            let sr_max = src_row[a].max(src_row[b_i]).max(src_row[d]);
                            let sr_min = src_row[a].min(src_row[b_i]).min(src_row[d]);
                            if sr_max - sr_min > 3.5 {
                                continue 'cand_loop;
                            }
                            pts[k_slot] = pk;
                            let na = if k_slot == 0 { sample.nrm } else { src_nrm[a] };
                            let nb = if k_slot == 1 { sample.nrm } else { src_nrm[b_i] };
                            let nd = if k_slot == 2 { sample.nrm } else { src_nrm[d] };
                            let (esd, _s2, dn) = face_metrics_f32(
                                pts[0], pts[1], pts[2], gs[0], gs[1], gs[2], na, nb, nd, step_vx,
                            );
                            if !esd.is_finite() {
                                continue 'cand_loop;
                            }
                            if dn <= 0.0 {
                                b += 1;
                            }
                            let da = if k_slot == 0 { dens_k } else { tri_dens[winner_tri[a] as usize] };
                            let db = if k_slot == 1 { dens_k } else { tri_dens[winner_tri[b_i] as usize] };
                            let dd = if k_slot == 2 { dens_k } else { tri_dens[winner_tri[d] as usize] };
                            let ds = det2d(src_col[a], src_row[a], src_col[b_i], src_row[b_i], src_col[d], src_row[d]);
                            cs += ds * ((da + db + dd) / 3.0) * (esd - 2.0);
                            if esd > mx {
                                mx = esd;
                            }
                        }

                        // 4. Reject immediately if candidate cannot beat current best (skips edge traversal on ~98% of candidates!)
                        if mx > max_e_cap {
                            continue;
                        }
                        let improves = if b < bb {
                            cs <= max_c_when_fix_n
                        } else {
                            b == bb && cs < bc
                        };
                        if !improves {
                            continue;
                        }

                        // 5. Verify exact full-edge valid source-triangle coverage on the 6 distinct spoke edges
                        for (si, &(nb, pn, _)) in spokes.iter().enumerate() {
                            if !edge_exact_valid_source_coverage(
                                in_grid, &cell_tri_mask,
                                sample.sc, sample.sr, src_col[nb], src_row[nb],
                                pk, pn, spoke_d3d[si], step_vx, &mut ts_buf,
                            ) {
                                continue 'cand_loop;
                            }
                        }

                        bb = b;
                        bc = cs;
                        best_cand = Some((sample, cand));
                    }

                    if let Some((sample, cand)) = best_cand {
                        ox[k] = sample.rx32;
                        oy[k] = sample.ry32;
                        oz[k] = sample.rz32;
                        winner_tri[k] = sample.tri as u32;
                        win_w0[k] = sample.w0;
                        win_w1[k] = sample.w1;
                        src_col[k] = sample.sc;
                        src_row[k] = sample.sr;
                        src_nrm[k] = sample.nrm;
                        best_esd[k] = sample.t_esd;
                        cell_d64[k] = sample.d64;
                        cell_d32[k] = sample.d32;
                        u_cell[k] = cand[0];
                        v_cell[k] = cand[1];
                        genuine_overlap[k] = sample.genuine_overlap;
                        round_moves += 1;
                    } else {
                        ox[k] = orig_ox;
                        oy[k] = orig_oy;
                        oz[k] = orig_oz;
                        src_col[k] = orig_sc;
                        src_row[k] = orig_sr;
                        src_nrm[k] = orig_nrm;
                        u_cell[k] = orig_u;
                        v_cell[k] = orig_v;
                        winner_tri[k] = orig_win;
                    }
                }
                if round_moves == 0 {
                    break;
                }
            }

            for &k in &active_cells {
                let r = (k / out_w) as f64;
                let c = (k % out_w) as f64;
                if (u_cell[k] - c).abs() > 1e-12 || (v_cell[k] - r).abs() > 1e-12 {
                    crease_opt_moved_cells += 1;
                }
            }
        }
    }

    // Pass 1: Orthogonal + diagonal 3D jump & component seam-continuity guard on quantized f32
    let mut drop_seam = vec![false; n_out];
    for r in 0..out_h {
        for c in 0..out_w {
            let a = r * out_w + c;
            if written[a] == 0 {
                continue;
            }
            let pa = [ox[a] as f64, oy[a] as f64, oz[a] as f64];
            let nbrs: [(isize, isize, f64); 4] = [
                (r as isize, c as isize + 1, orth_lim2),
                (r as isize + 1, c as isize, orth_lim2),
                (r as isize + 1, c as isize + 1, diag_lim2),
                (r as isize + 1, c as isize - 1, diag_lim2),
            ];
            for (nr_i, nc_i, lim2) in nbrs {
                if nr_i < 0 || nc_i < 0 {
                    continue;
                }
                let (nr, nc) = (nr_i as usize, nc_i as usize);
                if nr >= out_h || nc >= out_w {
                    continue;
                }
                let b = nr * out_w + nc;
                if written[b] == 0 {
                    continue;
                }
                let pb = [ox[b] as f64, oy[b] as f64, oz[b] as f64];
                let dx = pa[0] - pb[0];
                let dy = pa[1] - pb[1];
                let dz = pa[2] - pb[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if src_comp[a] != src_comp[b] || d2 > lim2 {
                    let drop_a = (genuine_overlap[a] && !genuine_overlap[b])
                        || (genuine_overlap[a] == genuine_overlap[b] && best_esd[a] >= best_esd[b]);
                    if drop_a {
                        drop_seam[a] = true;
                    } else {
                        drop_seam[b] = true;
                    }
                }
            }
        }
    }

    let mut seam_dropped_cells = 0usize;
    for i in 0..n_out {
        if drop_seam[i] && written[i] > 0 {
            ox[i] = -1.0;
            oy[i] = -1.0;
            oz[i] = -1.0;
            written[i] = 0;
            winner_tri[i] = u32::MAX;
            genuine_overlap[i] = false;
            seam_dropped_cells += 1;
        }
    }

    // Pass 2: Unbounded iterative integrity guard + explicit collapsed-chord rule (s2_3d < 1/2.8).
    let mut orientation_dropped_cells = 0usize;
    let mut pass2_passes = 0usize;
    let mut chord_guard_dropped_faces = 0usize;
    let mut bad_hits = vec![0u32; n_out];
    let mut bad_tris_buf: Vec<[usize; 3]> = Vec::new();

    let check_face_pass2 = |a: usize,
                            b: usize,
                            c: usize,
                            w_tri: &[u32],
                            ox: &[f32],
                            oy: &[f32],
                            oz: &[f32],
                            ts_scratch: &mut Vec<f64>|
     -> FacePass2Result {
        if w_tri[a] == u32::MAX || w_tri[b] == u32::MAX || w_tri[c] == u32::MAX {
            return FacePass2Result::FailedIntegrity;
        }
        if src_comp[a] != src_comp[b] || src_comp[a] != src_comp[c] {
            return FacePass2Result::FailedIntegrity;
        }
        // 1. Positive source-chart and displaced UV signed double areas
        let det_src = det2d(src_col[a], src_row[a], src_col[b], src_row[b], src_col[c], src_row[c]);
        if !det_src.is_finite() || det_src <= 1e-9 {
            return FacePass2Result::FailedIntegrity;
        }
        let det_uv = det2d(u_cell[a], v_cell[a], u_cell[b], v_cell[b], u_cell[c], v_cell[c]);
        if !det_uv.is_finite() || det_uv <= 1e-9 {
            return FacePass2Result::FailedIntegrity;
        }
        // 2. Quantized f32 3D normal consistency and d(XYZ)/d(grid) singular value s2_3d
        let pa = [ox[a] as f64, oy[a] as f64, oz[a] as f64];
        let pb = [ox[b] as f64, oy[b] as f64, oz[b] as f64];
        let pc = [ox[c] as f64, oy[c] as f64, oz[c] as f64];
        let ga = [(a % out_w) as f64, (a / out_w) as f64];
        let gb = [(b % out_w) as f64, (b / out_w) as f64];
        let gc = [(c % out_w) as f64, (c / out_w) as f64];
        let (_esd, s2_3d, dot_n) = face_metrics_f32(
            pa, pb, pc, ga, gb, gc, src_nrm[a], src_nrm[b], src_nrm[c], step_vx,
        );
        if !dot_n.is_finite() || dot_n <= 0.0 {
            return FacePass2Result::FailedIntegrity;
        }
        // 3. Exact 3D jump + full source-triangle edge coverage on all 3 edges
        let pts = [pa, pb, pc];
        let idx3 = [a, b, c];
        for (ei, ej) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let u = idx3[ei];
            let v = idx3[ej];
            let pu = pts[ei];
            let pv = pts[ej];
            let dx = pv[0] - pu[0];
            let dy = pv[1] - pu[1];
            let dz = pv[2] - pu[2];
            let d3d2 = dx * dx + dy * dy + dz * dz;
            let is_diag = (u / out_w != v / out_w) && (u % out_w != v % out_w);
            let lim2 = if is_diag { diag_lim2 } else { orth_lim2 };
            if !d3d2.is_finite() || d3d2 > lim2 {
                return FacePass2Result::FailedIntegrity;
            }
            if !edge_exact_valid_source_coverage(
                in_grid, &cell_tri_mask,
                src_col[u], src_row[u], src_col[v], src_row[v],
                pu, pv, d3d2.sqrt(), step_vx, ts_scratch,
            ) {
                return FacePass2Result::FailedIntegrity;
            }
        }
        // 3b. Exact interior missing-source-area check (catches wholly-enclosed holes even at coarse --step!)
        let ta_src = [[src_col[a], src_row[a]], [src_col[b], src_row[b]], [src_col[c], src_row[c]]];
        if face_encloses_missing_source(
            ta_src,
            det_src,
            &cell_tri_mask,
            in_grid.height.saturating_sub(1),
            in_grid.width.saturating_sub(1),
        ) {
            return FacePass2Result::FailedIntegrity;
        }
        // 4. Explicit unconditional collapsed-chord deletion rule (s2_3d < 1/2.8 on d(XYZ)/d(grid))
        if opts.chord_guard && (!s2_3d.is_finite() || s2_3d < CHORD_GUARD_MIN_S2) {
            return FacePass2Result::FailedChordGuard;
        }
        FacePass2Result::Ok
    };

    loop {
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
                if v00 && v01 && v10 && v11 {
                    // Guard opposite 10-01 diagonal source-chart & displaced-UV orientation
                    if det2d(src_col[i00], src_row[i00], src_col[i01], src_row[i01], src_col[i10], src_row[i10]) <= 1e-9
                        || det2d(u_cell[i00], v_cell[i00], u_cell[i01], v_cell[i01], u_cell[i10], v_cell[i10]) <= 1e-9
                    {
                        bad_tris_buf.push([i00, i01, i10]);
                    }
                    if det2d(src_col[i01], src_row[i01], src_col[i11], src_row[i11], src_col[i10], src_row[i10]) <= 1e-9
                        || det2d(u_cell[i01], v_cell[i01], u_cell[i11], v_cell[i11], u_cell[i10], v_cell[i10]) <= 1e-9
                    {
                        bad_tris_buf.push([i01, i11, i10]);
                    }
                }
                let mut check_push = |a: usize, b: usize, cc_i: usize| {
                    match check_face_pass2(a, b, cc_i, &winner_tri, &ox, &oy, &oz, &mut ts_buf) {
                        FacePass2Result::Ok => {}
                        FacePass2Result::FailedIntegrity => {
                            bad_tris_buf.push([a, b, cc_i]);
                        }
                        FacePass2Result::FailedChordGuard => {
                            chord_guard_dropped_faces += 1;
                            bad_tris_buf.push([a, b, cc_i]);
                        }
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

        if bad_tris_buf.is_empty() {
            // Global source-chart overlap guard: bin all surviving faces into source cells and
            // detect ANY positive-area overlap between distinct faces sharing <= 1 vertex (catches
            // non-convex hole-notch ray inversions AND coincident/contained overlaps globally!).
            let ch = in_grid.height.saturating_sub(1);
            let cw = in_grid.width.saturating_sub(1);
            let n_scells = ch * cw;
            if n_scells == 0 {
                break;
            }
            let mut surv_faces: Vec<[usize; 3]> = Vec::new();
            let mut surv_t: Vec<[[f64; 2]; 3]> = Vec::new();
            let mut surv_aabb: Vec<[f64; 4]> = Vec::new();
            let mut surv_det: Vec<f64> = Vec::new();
            let mut s_cnt = vec![0usize; n_scells + 1];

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
                    let mut push_f = |a: usize, b: usize, cc_i: usize| {
                        let t_tri = [[src_col[a], src_row[a]], [src_col[b], src_row[b]], [src_col[cc_i], src_row[cc_i]]];
                        let min_c = t_tri[0][0].min(t_tri[1][0]).min(t_tri[2][0]);
                        let max_c = t_tri[0][0].max(t_tri[1][0]).max(t_tri[2][0]);
                        let min_r = t_tri[0][1].min(t_tri[1][1]).min(t_tri[2][1]);
                        let max_r = t_tri[0][1].max(t_tri[1][1]).max(t_tri[2][1]);
                        let d_s = det2d(t_tri[0][0], t_tri[0][1], t_tri[1][0], t_tri[1][1], t_tri[2][0], t_tri[2][1]);
                        surv_faces.push([a, b, cc_i]);
                        surv_t.push(t_tri);
                        surv_aabb.push([min_c, max_c, min_r, max_r]);
                        surv_det.push(d_s);
                        let c_lo = (min_c.floor() as isize).clamp(0, (cw - 1) as isize) as usize;
                        let c_hi = ((max_c.ceil() as isize) - 1).clamp(c_lo as isize, (cw - 1) as isize) as usize;
                        let r_lo = (min_r.floor() as isize).clamp(0, (ch - 1) as isize) as usize;
                        let r_hi = ((max_r.ceil() as isize) - 1).clamp(r_lo as isize, (ch - 1) as isize) as usize;
                        for rr in r_lo..=r_hi {
                            let off = rr * cw;
                            for cc in c_lo..=c_hi {
                                s_cnt[off + cc + 1] += 1;
                            }
                        }
                    };
                    if v00 && v01 && v10 && v11 {
                        push_f(i00, i01, i11);
                        push_f(i00, i11, i10);
                    } else if v00 && v01 && v10 {
                        push_f(i00, i01, i10);
                    } else if v01 && v11 && v10 {
                        push_f(i01, i11, i10);
                    } else if v00 && v01 && v11 {
                        push_f(i00, i01, i11);
                    } else if v00 && v11 && v10 {
                        push_f(i00, i11, i10);
                    }
                }
            }

            for i in 0..n_scells {
                s_cnt[i + 1] += s_cnt[i];
            }
            let s_ptr = s_cnt;
            let mut s_cur = s_ptr[..n_scells].to_vec();
            let mut s_dat = vec![0u32; s_ptr[n_scells]];
            for (fi, aabb) in surv_aabb.iter().enumerate() {
                let c_lo = (aabb[0].floor() as isize).clamp(0, (cw - 1) as isize) as usize;
                let c_hi = ((aabb[1].ceil() as isize) - 1).clamp(c_lo as isize, (cw - 1) as isize) as usize;
                let r_lo = (aabb[2].floor() as isize).clamp(0, (ch - 1) as isize) as usize;
                let r_hi = ((aabb[3].ceil() as isize) - 1).clamp(r_lo as isize, (ch - 1) as isize) as usize;
                for rr in r_lo..=r_hi {
                    let off = rr * cw;
                    for cc in c_lo..=c_hi {
                        let cell = off + cc;
                        s_dat[s_cur[cell]] = fi as u32;
                        s_cur[cell] += 1;
                    }
                }
            }

            let mut overlap_pairs: Vec<(usize, usize)> = Vec::new();
            for scell in 0..n_scells {
                let st = s_ptr[scell];
                let en = s_ptr[scell + 1];
                if en <= st + 1 {
                    continue;
                }
                for p in st..en {
                    let fi = s_dat[p] as usize;
                    let ai = surv_aabb[fi];
                    let vi = surv_faces[fi];
                    for q in (p + 1)..en {
                        let fj = s_dat[q] as usize;
                        let aj = surv_aabb[fj];
                        if ai[1] <= aj[0] + 1e-9 || aj[1] <= ai[0] + 1e-9
                            || ai[3] <= aj[2] + 1e-9 || aj[3] <= ai[2] + 1e-9
                        {
                            continue;
                        }
                        let vj = surv_faces[fj];
                        let mut shared = 0u8;
                        for &a in &vi {
                            if a == vj[0] || a == vj[1] || a == vj[2] {
                                shared += 1;
                            }
                        }
                        if shared >= 2 {
                            continue;
                        }
                        if tri_tri_overlap_2a(surv_t[fi], surv_t[fj]) > 1e-9 {
                            let pair = if fi < fj { (fi, fj) } else { (fj, fi) };
                            overlap_pairs.push(pair);
                        }
                    }
                }
            }

            if overlap_pairs.is_empty() {
                break;
            }
            overlap_pairs.sort_unstable();
            overlap_pairs.dedup();
            pass2_passes += 1;

            // Deterministic minimal-unique-area-loss corner removal (pure geometry, no E_SD score):
            // compute each vertex's incident surviving source area and overlap participation count,
            // then drop the corner with smallest incident area per overlapping pair.
            let mut inc_area = vec![0.0f64; n_out];
            for (fi, &[a, b, c]) in surv_faces.iter().enumerate() {
                let d_s = surv_det[fi];
                inc_area[a] += d_s;
                inc_area[b] += d_s;
                inc_area[c] += d_s;
            }
            let mut ov_hits = vec![0u32; n_out];
            for &(fi, fj) in &overlap_pairs {
                let mut vs = [0usize; 6];
                let mut nv = 0usize;
                for &v in surv_faces[fi].iter().chain(surv_faces[fj].iter()) {
                    if !vs[..nv].contains(&v) {
                        vs[nv] = v;
                        nv += 1;
                    }
                }
                for &v in &vs[..nv] {
                    ov_hits[v] += 1;
                }
            }
            let mut ov_drop: Vec<usize> = Vec::with_capacity(overlap_pairs.len());
            for &(fi, fj) in &overlap_pairs {
                let mut best_v = usize::MAX;
                let mut best_area = f64::INFINITY;
                let mut best_hits = 0u32;
                for &v in surv_faces[fi].iter().chain(surv_faces[fj].iter()) {
                    let a_v = inc_area[v];
                    let h_v = ov_hits[v];
                    let better = best_v == usize::MAX
                        || a_v < best_area - 1e-12
                        || ((a_v - best_area).abs() <= 1e-12
                            && (h_v > best_hits || (h_v == best_hits && v > best_v)));
                    if better {
                        best_v = v;
                        best_area = a_v;
                        best_hits = h_v;
                    }
                }
                if best_v != usize::MAX {
                    ov_drop.push(best_v);
                }
            }
            let mut dropped_ov = 0usize;
            for cell in ov_drop {
                if written[cell] > 0 {
                    ox[cell] = -1.0;
                    oy[cell] = -1.0;
                    oz[cell] = -1.0;
                    written[cell] = 0;
                    winner_tri[cell] = u32::MAX;
                    genuine_overlap[cell] = false;
                    orientation_dropped_cells += 1;
                    dropped_ov += 1;
                }
            }
            if dropped_ov == 0 {
                return Err("Internal error: Pass 2 overlap guard failed to make progress".into());
            }
            continue;
        }
        pass2_passes += 1;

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
        let mut dropped_this_pass = 0usize;
        for cell in to_drop {
            if written[cell] > 0 {
                ox[cell] = -1.0;
                oy[cell] = -1.0;
                oz[cell] = -1.0;
                written[cell] = 0;
                winner_tri[cell] = u32::MAX;
                genuine_overlap[cell] = false;
                orientation_dropped_cells += 1;
                dropped_this_pass += 1;
            }
        }
        if dropped_this_pass == 0 {
            return Err("Internal error: Pass 2 failed to make progress".into());
        }
    }

    // Independent final check of BOTH source-chart flips and displaced_uv_inversions on surviving
    // grid faces + opposite diagonals (never hardcoded to 0).
    let mut final_src_flipped = 0usize;
    let mut displaced_uv_inversions = 0usize;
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
            let mut chk_tri = |a: usize, b: usize, cc_i: usize| {
                let ds = det2d(src_col[a], src_row[a], src_col[b], src_row[b], src_col[cc_i], src_row[cc_i]);
                if !ds.is_finite() || ds <= 1e-9 {
                    final_src_flipped += 1;
                }
                let du = det2d(u_cell[a], v_cell[a], u_cell[b], v_cell[b], u_cell[cc_i], v_cell[cc_i]);
                if !du.is_finite() || du <= 1e-9 {
                    displaced_uv_inversions += 1;
                }
            };
            if v00 && v01 && v10 && v11 {
                chk_tri(i00, i01, i11);
                chk_tri(i00, i11, i10);
                chk_tri(i00, i01, i10);
                chk_tri(i01, i11, i10);
            } else if v00 && v01 && v10 {
                chk_tri(i00, i01, i10);
            } else if v01 && v11 && v10 {
                chk_tri(i01, i11, i10);
            } else if v00 && v01 && v11 {
                chk_tri(i00, i01, i11);
            } else if v00 && v11 && v10 {
                chk_tri(i00, i11, i10);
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
        source_chart_flipped_tris: final_src_flipped,
        displaced_uv_inversions,
        crease_opt_moved_cells,
        pass2_passes,
        chord_guard_dropped_faces,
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
