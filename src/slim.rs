//! Exact SLIM (Rabinovich et al. 2017) & fair ARAP (Liu et al. 2008) solvers (v0.3.0):
//! - overflow/cancellation-safe closed-form signed 2x2 SVD,
//! - multithreaded triangle assembly (<= 4 threads),
//! - translation-invariant increment-form proximal regularization,
//! - analytic flip-free max step + monotone backtracking line search,
//! - SSOR-PCG with independent per-axis residual convergence checks,
//! - unified dimension-qualified adaptive pyramid with honest custom-UV restriction.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PEAK_WORKERS: AtomicUsize = AtomicUsize::new(1);

struct WorkerGuard;
impl WorkerGuard {
    #[inline]
    fn enter() -> Self {
        let cur = ACTIVE_WORKERS.fetch_add(1, Ordering::AcqRel) + 1;
        let mut prev = PEAK_WORKERS.load(Ordering::Relaxed);
        while cur > prev {
            match PEAK_WORKERS.compare_exchange_weak(prev, cur, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => break,
                Err(p) => prev = p,
            }
        }
        WorkerGuard
    }
}
impl Drop for WorkerGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Persistent fixed-size worker pool (caller + at most 3 persistent OS threads = strictly <= 4 OS threads
/// for the entire solve lifetime; zero per-iteration thread spawn/teardown churn!).
struct PoolState {
    generation: u64,
    remaining: usize,
    shutdown: bool,
    call_fn: Option<unsafe fn(*const (), usize)>,
    ctx_ptr: usize,
}

pub struct FixedWorkerPool {
    n_threads: usize,
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl FixedWorkerPool {
    pub fn new(n_threads: usize) -> Self {
        let nt = n_threads.clamp(1, 4);
        let n_workers = nt.saturating_sub(1);
        let shared = Arc::new((
            Mutex::new(PoolState {
                generation: 0,
                remaining: 0,
                shutdown: false,
                call_fn: None,
                ctx_ptr: 0,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(n_workers);
        for wid in 1..=n_workers {
            let sh = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let mut my_gen = 0u64;
                loop {
                    let (func, ctx) = {
                        let (lock, cv_start, _) = &*sh;
                        let mut st = lock.lock().unwrap();
                        while !st.shutdown && st.generation == my_gen {
                            st = cv_start.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        my_gen = st.generation;
                        (st.call_fn.unwrap(), st.ctx_ptr as *const ())
                    };
                    {
                        let _g = WorkerGuard::enter();
                        unsafe { func(ctx, wid); }
                    }
                    let (lock, _, cv_done) = &*sh;
                    let mut st = lock.lock().unwrap();
                    st.remaining -= 1;
                    if st.remaining == 0 {
                        cv_done.notify_one();
                    }
                }
            }));
        }
        Self { n_threads: nt, shared, handles }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `f(tid)` for `tid in 0..self.n_threads`: chunk 0 runs on the calling thread,
    /// chunks `1..n_threads` run on persistent workers; blocks until all workers finish before returning.
    pub fn parallel_for<F: Fn(usize) + Sync>(&self, f: F) {
        if self.n_threads <= 1 {
            let _g = WorkerGuard::enter();
            f(0);
            return;
        }
        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), wid: usize) {
            (&*(ctx as *const F))(wid);
        }
        let n_workers = self.n_threads - 1;
        {
            let (lock, cv_start, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.call_fn = Some(trampoline::<F>);
            st.ctx_ptr = (&f as *const F) as usize;
            st.remaining = n_workers;
            st.generation += 1;
            cv_start.notify_all();
        }
        struct JoinGuard<'a> {
            shared: &'a Arc<(Mutex<PoolState>, Condvar, Condvar)>,
        }
        impl<'a> Drop for JoinGuard<'a> {
            fn drop(&mut self) {
                let (lock, _, cv_done) = &**self.shared;
                let mut st = lock.lock().unwrap();
                while st.remaining > 0 {
                    st = cv_done.wait(st).unwrap();
                }
                st.call_fn = None;
                st.ctx_ptr = 0;
            }
        }
        let _jg = JoinGuard { shared: &self.shared };
        {
            let _g = WorkerGuard::enter();
            f(0);
        }
    }
}

impl Drop for FixedWorkerPool {
    fn drop(&mut self) {
        {
            let (lock, cv_start, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cv_start.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

use crate::mesh::{
    build_trimesh_with_aniso_step, downsample_grid_2x_with_src, initial_grid_uv, prolongate_uv_2x,
    restrict_uv_2x, TriMesh,
};
use crate::tiff_io::TifxyzGrid;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverMode {
    HierarchicalSlim,
    SingleScaleSlim,
    Arap,
}

#[derive(Clone, Debug)]
pub struct SlimConfig {
    pub mode: SolverMode,
    pub max_iters: usize,
    pub pcg_max_iters: usize,
    pub pcg_tol: f64,
    pub rel_energy_tol: f64,
    pub num_threads: usize,
    pub max_levels: usize,
    pub target_esd: Option<f64>,
}

impl Default for SlimConfig {
    fn default() -> Self {
        Self {
            mode: SolverMode::HierarchicalSlim,
            max_iters: 20,
            pcg_max_iters: 80,
            pcg_tol: 5e-2,
            rel_energy_tol: 1e-3,
            num_threads: 4,
            max_levels: 4,
            target_esd: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DistortionStats {
    pub esd_area_mean: f64,
    pub esd_median: f64,
    pub esd_p95: f64,
    pub esd_p99: f64,
    pub area_p05: f64,
    pub area_p95: f64,
    pub min_det: f64,
    pub flipped_tris: usize,
    pub num_tris: usize,
}

#[derive(Clone, Debug)]
pub struct SolveDiag {
    pub total_iters: usize,
    pub fine_iters: usize,
    pub total_pcg_iters: usize,
    pub pcg_nonconverged: usize,
    pub levels_used: usize,
    pub eligible_ml: bool,
    pub reached_target: bool,
    pub peak_compute_workers: usize,
}

/// Exact closed-form signed 2x2 SVD: J = U * diag(s1, s2) * V^T with det(U)=det(V)=+1.
#[inline(always)]
pub fn svd2x2_signed(j00: f64, j01: f64, j10: f64, j11: f64) -> (f64, f64, [f64; 4], [f64; 4]) {
    let e = 0.5 * (j00 + j11);
    let f = 0.5 * (j00 - j11);
    let g = 0.5 * (j10 + j01);
    let h = 0.5 * (j10 - j01);
    let q = e.hypot(h);
    let r = f.hypot(g);
    let s1 = q + r;
    let det = j00 * j11 - j01 * j10;
    let s2 = if s1 > 1e-12 { det / s1 } else { q - r };

    let a1 = g.atan2(f);
    let a2 = h.atan2(e);
    let theta = 0.5 * (a2 - a1);
    let (st, ct) = theta.sin_cos();

    let (sa2, ca2) = a2.sin_cos();
    let rot = [ca2, -sa2, sa2, ca2];
    let v = [ct, st, -st, ct];
    (s1, s2, rot, v)
}

#[inline(always)]
fn tri_jacobian(mesh: &TriMesh, t: usize, ux: &[f64], uy: &[f64]) -> (f64, f64, f64, f64) {
    let idx = mesh.tris[t];
    let (i0, i1, i2) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
    let gx = mesh.gx[t];
    let gy = mesh.gy[t];
    let j00 = ux[i0] * gx[0] + ux[i1] * gx[1] + ux[i2] * gx[2];
    let j01 = ux[i0] * gy[0] + ux[i1] * gy[1] + ux[i2] * gy[2];
    let j10 = uy[i0] * gx[0] + uy[i1] * gx[1] + uy[i2] * gx[2];
    let j11 = uy[i0] * gy[0] + uy[i1] * gy[1] + uy[i2] * gy[2];
    (j00, j01, j10, j11)
}

pub fn compute_distortion(mesh: &TriMesh, ux: &[f64], uy: &[f64]) -> DistortionStats {
    let nt = mesh.tris.len();
    if nt == 0 || mesh.total_area <= 0.0 {
        return DistortionStats {
            esd_area_mean: f64::NAN,
            esd_median: f64::NAN,
            esd_p95: f64::NAN,
            esd_p99: f64::NAN,
            area_p05: f64::NAN,
            area_p95: f64::NAN,
            min_det: f64::NAN,
            flipped_tris: 0,
            num_tris: 0,
        };
    }
    let mut esds = Vec::with_capacity(nt);
    let mut areas_r = Vec::with_capacity(nt);
    let mut sum_ae = 0.0;
    let mut flipped = 0usize;
    let mut min_det = f64::INFINITY;

    for t in 0..nt {
        let (j00, j01, j10, j11) = tri_jacobian(mesh, t, ux, uy);
        let det = j00 * j11 - j01 * j10;
        if det < min_det { min_det = det; }
        let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
        if !det.is_finite() || det <= 1e-12 {
            flipped += 1;
            esds.push(f64::INFINITY);
            areas_r.push(det);
            sum_ae = f64::INFINITY;
        } else {
            let esd = 0.5 * frob2 * (1.0 + 1.0 / (det * det));
            esds.push(esd);
            areas_r.push(det);
            sum_ae += mesh.areas[t] * esd;
        }
    }
    esds.sort_by(|a, b| a.total_cmp(b));
    areas_r.sort_by(|a, b| a.total_cmp(b));
    let pct = |v: &[f64], p: f64| -> f64 {
        let pos = (v.len() as f64 - 1.0) * p;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(v.len() - 1);
        let f = pos - (lo as f64);
        v[lo] * (1.0 - f) + v[hi] * f
    };
    DistortionStats {
        esd_area_mean: sum_ae / mesh.total_area,
        esd_median: pct(&esds, 0.50),
        esd_p95: pct(&esds, 0.95),
        esd_p99: pct(&esds, 0.99),
        area_p05: pct(&areas_r, 0.05),
        area_p95: pct(&areas_r, 0.95),
        min_det,
        flipped_tris: flipped,
        num_tris: nt,
    }
}

fn eval_sd_energy_parallel(mesh: &TriMesh, ux: &[f64], uy: &[f64], pool: &FixedWorkerPool) -> (f64, usize) {
    let nt = mesh.tris.len();
    if nt == 0 || mesh.total_area <= 0.0 {
        return (f64::NAN, 0);
    }
    if nt < 4096 {
        let mut sum_ae = 0.0;
        for t in 0..nt {
            let (j00, j01, j10, j11) = tri_jacobian(mesh, t, ux, uy);
            let det = j00 * j11 - j01 * j10;
            if !det.is_finite() || det <= 1e-12 {
                return (f64::INFINITY, 1);
            }
            let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
            sum_ae += mesh.areas[t] * 0.5 * frob2 * (1.0 + 1.0 / (det * det));
        }
        return (sum_ae / mesh.total_area, 0);
    }
    const DET_CHUNKS: usize = 4;
    let n_threads = pool.num_threads();
    let chunk = (nt + DET_CHUNKS - 1) / DET_CHUNKS;
    let slots: Vec<Mutex<(f64, usize)>> = (0..DET_CHUNKS).map(|_| Mutex::new((0.0, 0))).collect();
    pool.parallel_for(|tid| {
        let mut cid = tid;
        while cid < DET_CHUNKS {
            let lo = cid * chunk;
            let hi = (lo + chunk).min(nt);
            if lo < hi {
                let mut sum_ae = 0.0;
                let mut fl = 0usize;
                for t in lo..hi {
                    let (j00, j01, j10, j11) = tri_jacobian(mesh, t, ux, uy);
                    let det = j00 * j11 - j01 * j10;
                    if !det.is_finite() || det <= 1e-12 {
                        sum_ae = f64::INFINITY;
                        fl = 1;
                        break;
                    }
                    let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                    sum_ae += mesh.areas[t] * 0.5 * frob2 * (1.0 + 1.0 / (det * det));
                }
                *slots[cid].lock().unwrap() = (sum_ae, fl);
            }
            cid += n_threads;
        }
    });
    let mut tot = 0.0;
    let mut fl = 0usize;
    for s in slots {
        let (a, f) = s.into_inner().unwrap();
        fl += f;
        tot += a;
    }
    if fl > 0 { (f64::INFINITY, fl) } else { (tot / mesh.total_area, 0) }
}

fn eval_arap_energy_parallel(mesh: &TriMesh, ux: &[f64], uy: &[f64], pool: &FixedWorkerPool) -> (f64, usize) {
    let nt = mesh.tris.len();
    if nt == 0 || mesh.total_area <= 0.0 {
        return (f64::NAN, 0);
    }
    let eval_range = |lo: usize, hi: usize| -> (f64, usize) {
        let mut sum_ae = 0.0;
        for t in lo..hi {
            let (j00, j01, j10, j11) = tri_jacobian(mesh, t, ux, uy);
            let det = j00 * j11 - j01 * j10;
            if !det.is_finite() || det <= 1e-12 {
                return (f64::INFINITY, 1);
            }
            let (s1, s2, _, _) = svd2x2_signed(j00, j01, j10, j11);
            let e_t = (s1 - 1.0) * (s1 - 1.0) + (s2 - 1.0) * (s2 - 1.0);
            sum_ae += mesh.areas[t] * e_t;
        }
        (sum_ae, 0)
    };
    if nt < 4096 {
        let (tot, fl) = eval_range(0, nt);
        return if fl > 0 { (f64::INFINITY, fl) } else { (tot / mesh.total_area, 0) };
    }
    const DET_CHUNKS: usize = 4;
    let n_threads = pool.num_threads();
    let chunk = (nt + DET_CHUNKS - 1) / DET_CHUNKS;
    let slots: Vec<Mutex<(f64, usize)>> = (0..DET_CHUNKS).map(|_| Mutex::new((0.0, 0))).collect();
    pool.parallel_for(|tid| {
        let mut cid = tid;
        while cid < DET_CHUNKS {
            let lo = cid * chunk;
            let hi = (lo + chunk).min(nt);
            if lo < hi {
                *slots[cid].lock().unwrap() = eval_range(lo, hi);
            }
            cid += n_threads;
        }
    });
    let mut tot = 0.0;
    let mut fl = 0usize;
    for s in slots {
        let (a, f) = s.into_inner().unwrap();
        fl += f;
        tot += a;
    }
    if fl > 0 { (f64::INFINITY, fl) } else { (tot / mesh.total_area, 0) }
}

fn max_flip_free_step(mesh: &TriMesh, ux: &[f64], uy: &[f64], dx: &[f64], dy: &[f64]) -> f64 {
    let mut alpha_max = 1.0f64;
    for t in 0..mesh.tris.len() {
        let (j00, j01, j10, j11) = tri_jacobian(mesh, t, ux, uy);
        let (d00, d01, d10, d11) = tri_jacobian(mesh, t, dx, dy);
        let a = d00 * d11 - d01 * d10;
        let b = j00 * d11 + d00 * j11 - j01 * d10 - d01 * j10;
        let c = j00 * j11 - j01 * j10;
        if !c.is_finite() || c <= 0.0 { return 0.0; }
        let mut t_hit = f64::INFINITY;
        if a.abs() < 1e-14 {
            if b < -1e-14 { t_hit = -c / b; }
        } else {
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let q = -0.5 * (b + if b >= 0.0 { sq } else { -sq });
                let r1 = if q.abs() > 1e-18 { c / q } else { (-b - sq) / (2.0 * a) };
                let r2 = if a.abs() > 1e-18 { q / a } else { (-b + sq) / (2.0 * a) };
                if r1 > 0.0 && r1 < t_hit { t_hit = r1; }
                if r2 > 0.0 && r2 < t_hit { t_hit = r2; }
            }
        }
        if t_hit.is_finite() && t_hit > 0.0 {
            let safe = 0.8 * t_hit;
            if safe < alpha_max { alpha_max = safe; }
        }
    }
    alpha_max
}

struct CsrPattern {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    diag_pos: Vec<usize>,
    tri_slot: Vec<[usize; 9]>,
}

impl CsrPattern {
    fn build(mesh: &TriMesh) -> Self {
        let n = mesh.pos3d.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(8); n];
        for i in 0..n { adj[i].push(i as u32); }
        for t in &mesh.tris {
            for &u in t {
                for &v in t { adj[u as usize].push(v); }
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut diag_pos = vec![0usize; n];
        row_ptr.push(0);
        for i in 0..n {
            let row = &mut adj[i];
            row.sort_unstable();
            row.dedup();
            for &col in row.iter() {
                if col as usize == i { diag_pos[i] = col_idx.len(); }
                col_idx.push(col);
            }
            row_ptr.push(col_idx.len());
        }
        let mut tri_slot = Vec::with_capacity(mesh.tris.len());
        for t in &mesh.tris {
            let mut slots = [0usize; 9];
            for a in 0..3 {
                let r = t[a] as usize;
                let cols = &col_idx[row_ptr[r]..row_ptr[r + 1]];
                for b in 0..3 {
                    let c = t[b];
                    let pos = cols.binary_search(&c).unwrap();
                    slots[a * 3 + b] = row_ptr[r] + pos;
                }
            }
            tri_slot.push(slots);
        }
        Self { n, row_ptr, col_idx, diag_pos, tri_slot }
    }
}

#[derive(Clone, Copy)]
struct TriElem {
    l_blk: [f64; 9],
    bx: [f64; 3],
    by: [f64; 3],
    gx: [f64; 3],
    gy: [f64; 3],
}

#[inline(always)]
fn compute_tri_elem(mesh: &TriMesh, t: usize, ux: &[f64], uy: &[f64], is_arap: bool, inv_tot: f64) -> TriElem {
    let (j00, j01, j10, j11) = tri_jacobian(mesh, t, ux, uy);
    let (s1_raw, s2_raw, rot, v) = svd2x2_signed(j00, j01, j10, j11);
    let s1 = s1_raw.max(1e-4);
    let s2 = s2_raw.max(1e-4);

    let (w1_sq, w2_sq) = if is_arap {
        (1.0, 1.0)
    } else {
        let f = |s: f64| -> f64 {
            let s_cl = s.clamp(1e-3, 1e3);
            ((s_cl + 1.0) * (s_cl * s_cl + 1.0)) / (2.0 * s_cl * s_cl * s_cl)
        };
        (f(s1), f(s2))
    };

    let a_t = mesh.areas[t];
    let (v0, v1, v2, v3) = (v[0], v[1], v[2], v[3]);
    let m00 = a_t * (w1_sq * v0 * v0 + w2_sq * v1 * v1);
    let m01 = a_t * (w1_sq * v0 * v2 + w2_sq * v1 * v3);
    let m11 = a_t * (w1_sq * v2 * v2 + w2_sq * v3 * v3);

    let gx = mesh.gx[t];
    let gy = mesh.gy[t];
    let mut mg0 = [0.0; 3];
    let mut mg1 = [0.0; 3];
    for k in 0..3 {
        mg0[k] = m00 * gx[k] + m01 * gy[k];
        mg1[k] = m01 * gx[k] + m11 * gy[k];
    }

    let (eg00, eg01, eg10, eg11) = if is_arap {
        let sc = 2.0 * a_t * inv_tot;
        (sc * (j00 - rot[0]), sc * (j01 - rot[1]), sc * (j10 - rot[2]), sc * (j11 - rot[3]))
    } else {
        let det = (j00 * j11 - j01 * j10).max(1e-12);
        let inv_d2 = 1.0 / (det * det);
        let inv_d3 = inv_d2 / det;
        let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
        let c1 = 1.0 + inv_d2;
        let c2 = frob2 * inv_d3;
        let sc = a_t * inv_tot;
        (sc * (c1 * j00 - c2 * j11), sc * (c1 * j01 + c2 * j10), sc * (c1 * j10 + c2 * j01), sc * (c1 * j11 - c2 * j00))
    };

    let mut l_blk = [0.0; 9];
    let mut bx = [0.0; 3];
    let mut by = [0.0; 3];
    let mut grx = [0.0; 3];
    let mut gry = [0.0; 3];
    let dr00 = rot[0] - j00;
    let dr01 = rot[1] - j01;
    let dr10 = rot[2] - j10;
    let dr11 = rot[3] - j11;
    for a in 0..3 {
        grx[a] = eg00 * gx[a] + eg01 * gy[a];
        gry[a] = eg10 * gx[a] + eg11 * gy[a];
        bx[a] = mg0[a] * dr00 + mg1[a] * dr01;
        by[a] = mg0[a] * dr10 + mg1[a] * dr11;
        for b in 0..3 {
            l_blk[a * 3 + b] = gx[a] * mg0[b] + gy[a] * mg1[b];
        }
    }
    TriElem { l_blk, bx, by, gx: grx, gy: gry }
}

/// Assemble SPD system (L + eps I) * du = b - L*u_cur using parallel per-triangle SVD/element computation.
fn assemble_system(
    mesh: &TriMesh,
    pat: &CsrPattern,
    ux: &[f64],
    uy: &[f64],
    is_arap: bool,
    vals: &mut [f64],
    bx: &mut [f64],
    by: &mut [f64],
    grad_x: &mut [f64],
    grad_y: &mut [f64],
    is_anchor: &[bool],
    pool: &FixedWorkerPool,
) {
    vals.fill(0.0);
    bx.fill(0.0);
    by.fill(0.0);
    grad_x.fill(0.0);
    grad_y.fill(0.0);

    let nt = mesh.tris.len();
    let inv_tot = 1.0 / mesh.total_area;
    let n_threads = pool.num_threads();

    if nt < 24576 || n_threads <= 1 {
        for t in 0..nt {
            let el = compute_tri_elem(mesh, t, ux, uy, is_arap, inv_tot);
            let idx = mesh.tris[t];
            let slots = pat.tri_slot[t];
            for a in 0..3 {
                let va = idx[a] as usize;
                grad_x[va] += el.gx[a];
                grad_y[va] += el.gy[a];
                bx[va] += el.bx[a];
                by[va] += el.by[a];
                for b in 0..3 {
                    vals[slots[a * 3 + b]] += el.l_blk[a * 3 + b];
                }
            }
        }
    } else {
        let chunk = (nt + n_threads - 1) / n_threads;
        let parts: Vec<Mutex<(usize, Vec<TriElem>)>> = (0..n_threads).map(|_| Mutex::new((0, Vec::new()))).collect();
        pool.parallel_for(|tid| {
            let lo = tid * chunk;
            let hi = (lo + chunk).min(nt);
            if lo >= hi { return; }
            let mut buf = Vec::with_capacity(hi - lo);
            for t in lo..hi {
                buf.push(compute_tri_elem(mesh, t, ux, uy, is_arap, inv_tot));
            }
            *parts[tid].lock().unwrap() = (lo, buf);
        });
        for p_m in parts {
            let (lo, buf) = p_m.into_inner().unwrap();
            for (k, el) in buf.into_iter().enumerate() {
                let t = lo + k;
                let idx = mesh.tris[t];
                let slots = pat.tri_slot[t];
                for a in 0..3 {
                    let va = idx[a] as usize;
                    grad_x[va] += el.gx[a];
                    grad_y[va] += el.gy[a];
                    bx[va] += el.bx[a];
                    by[va] += el.by[a];
                    for b in 0..3 {
                        vals[slots[a * 3 + b]] += el.l_blk[a * 3 + b];
                    }
                }
            }
        }
    }

    let mut diag_sum = 0.0;
    for i in 0..pat.n { diag_sum += vals[pat.diag_pos[i]]; }
    let eps = 1e-8 * (diag_sum / (pat.n.max(1) as f64)).max(1e-6);

    for i in 0..pat.n {
        if is_anchor[i] {
            let start = pat.row_ptr[i];
            let end = pat.row_ptr[i + 1];
            for p in start..end {
                vals[p] = if pat.col_idx[p] as usize == i { 1.0 } else { 0.0 };
            }
            bx[i] = 0.0;
            by[i] = 0.0;
            grad_x[i] = 0.0;
            grad_y[i] = 0.0;
        } else {
            vals[pat.diag_pos[i]] += eps;
            let start = pat.row_ptr[i];
            let end = pat.row_ptr[i + 1];
            for p in start..end {
                let c = pat.col_idx[p] as usize;
                if is_anchor[c] { vals[p] = 0.0; }
            }
        }
    }
}

fn spmv2_parallel(
    pat: &CsrPattern,
    vals: &[f64],
    vx: &[f64],
    vy: &[f64],
    ox: &mut [f64],
    oy: &mut [f64],
    pool: &FixedWorkerPool,
    allow_parallel: bool,
) {
    let n = pat.n;
    let n_threads = pool.num_threads();
    if !allow_parallel || n < 16384 || n_threads <= 1 {
        for i in 0..n {
            let mut sx = 0.0;
            let mut sy = 0.0;
            let s = pat.row_ptr[i];
            let e = pat.row_ptr[i + 1];
            for p in s..e {
                let c = pat.col_idx[p] as usize;
                let a = vals[p];
                sx += a * vx[c];
                sy += a * vy[c];
            }
            ox[i] = sx;
            oy[i] = sy;
        }
        return;
    }

    let chunk = (n + n_threads - 1) / n_threads;
    let mut ox_chunks: Vec<Mutex<(usize, &mut [f64], &mut [f64])>> = Vec::with_capacity(n_threads);
    let mut ox_rest = ox;
    let mut oy_rest = oy;
    for tid in 0..n_threads {
        let lo = tid * chunk;
        let len = n.saturating_sub(lo).min(chunk);
        let (xc, xnext) = ox_rest.split_at_mut(len);
        let (yc, ynext) = oy_rest.split_at_mut(len);
        ox_rest = xnext;
        oy_rest = ynext;
        ox_chunks.push(Mutex::new((lo, xc, yc)));
    }
    pool.parallel_for(|tid| {
        let mut g = ox_chunks[tid].lock().unwrap();
        let (lo, ref mut xc, ref mut yc) = *g;
        for local in 0..xc.len() {
            let i = lo + local;
            let mut sx = 0.0;
            let mut sy = 0.0;
            let st = pat.row_ptr[i];
            let en = pat.row_ptr[i + 1];
            for p in st..en {
                let c = pat.col_idx[p] as usize;
                let a = vals[p];
                sx += a * vx[c];
                sy += a * vy[c];
            }
            xc[local] = sx;
            yc[local] = sy;
        }
    });
}

#[inline]
fn apply_ssor2(
    pat: &CsrPattern,
    vals: &[f64],
    inv_d: &[f64],
    rx: &[f64],
    ry: &[f64],
    zx: &mut [f64],
    zy: &mut [f64],
) {
    let n = pat.n;
    for i in 0..n {
        let mut sx = rx[i];
        let mut sy = ry[i];
        let st = pat.row_ptr[i];
        let dp = pat.diag_pos[i];
        for p in st..dp {
            let c = pat.col_idx[p] as usize;
            let a = vals[p];
            sx -= a * zx[c];
            sy -= a * zy[c];
        }
        let id = inv_d[i];
        zx[i] = sx * id;
        zy[i] = sy * id;
    }
    for i in (0..n).rev() {
        let dp = pat.diag_pos[i];
        let d = vals[dp];
        let mut sx = d * zx[i];
        let mut sy = d * zy[i];
        let en = pat.row_ptr[i + 1];
        for p in (dp + 1)..en {
            let c = pat.col_idx[p] as usize;
            let a = vals[p];
            sx -= a * zx[c];
            sy -= a * zy[c];
        }
        let id = inv_d[i];
        zx[i] = sx * id;
        zy[i] = sy * id;
    }
}

/// Compact inline prolongation row (at most 4 coarse parents per fine vertex; 100% cache-local).
struct ProlongOp {
    n_fine: usize,
    cols: Vec<[u32; 4]>,
    wts: Vec<[f64; 4]>,
    lens: Vec<u8>,
}

struct MgLevel {
    prolong: ProlongOp, // maps level+1 (coarse) -> level (fine)
    pat: CsrPattern,    // coarse CSR pattern for level+1
    vals: Vec<f64>,     // Galerkin values L_{l+1} = P_l^T L_l P_l
    inv_d: Vec<f64>,
    // Preallocated V-cycle scratch buffers (zero heap allocation inside PCG!)
    rhs_c_x: Vec<f64>,
    rhs_c_y: Vec<f64>,
    sol_c_x: Vec<f64>,
    sol_c_y: Vec<f64>,
}

struct MgHierarchy {
    levels: Vec<MgLevel>, // levels[0] maps fine (0) <-> coarse (1), etc.
}

impl MgHierarchy {
    fn build(
        fine_mesh: &TriMesh,
        fine_pat: &CsrPattern,
        fine_is_anchor: &[bool],
        max_levels: usize,
    ) -> Option<Self> {
        let max_coarse = max_levels.max(6);
        let mut cur_h = fine_mesh.height;
        let mut cur_w = fine_mesh.width;
        let mut cur_rc = fine_mesh.grid_rc.clone();
        let mut cur_g2v = fine_mesh.grid_to_vert.clone();
        let mut cur_comp = fine_mesh.comp_id.clone();
        let mut cur_anchor = fine_is_anchor.to_vec();
        let mut levels: Vec<MgLevel> = Vec::new();

        for lvl_idx in 0..max_coarse {
            let nf = cur_rc.len();
            if nf < 128 || cur_h.max(cur_w) <= 8 {
                break;
            }
            let ch = (cur_h + 1) / 2;
            let cw = (cur_w + 1) / 2;
            let mut c_g2v = vec![u32::MAX; ch * cw];
            let mut c_rc: Vec<[usize; 2]> = Vec::with_capacity((ch * cw) / 2);
            let mut c_comp: Vec<u32> = Vec::with_capacity((ch * cw) / 2);
            let mut f_injected_to = vec![u32::MAX; nf];

            for cr in 0..ch {
                for cc in 0..cw {
                    let fr0 = (2 * cr).min(cur_h - 1);
                    let fc0 = (2 * cc).min(cur_w - 1);
                    let mut picked = u32::MAX;
                    for (dr, dc) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
                        let rr = fr0 + dr;
                        let c2 = fc0 + dc;
                        if rr < cur_h && c2 < cur_w {
                            let fv = cur_g2v[rr * cur_w + c2];
                            if fv != u32::MAX && !cur_anchor[fv as usize] {
                                picked = fv;
                                break;
                            }
                        }
                    }
                    if picked != u32::MAX {
                        let cid = c_rc.len() as u32;
                        c_g2v[cr * cw + cc] = cid;
                        c_rc.push([cr, cc]);
                        c_comp.push(cur_comp[picked as usize]);
                        f_injected_to[picked as usize] = cid;
                    }
                }
            }

            let nc = c_rc.len();
            if nc < 32 || nc * 4 > nf * 3 {
                break;
            }

            let mut cols = vec![[0u32; 4]; nf];
            let mut wts = vec![[0.0f64; 4]; nf];
            let mut lens = vec![0u8; nf];

            for i in 0..nf {
                if cur_anchor[i] {
                    // Fine anchors always have dx = 0; empty row keeps coarse space strictly in free subspace!
                    continue;
                }
                if f_injected_to[i] != u32::MAX {
                    cols[i][0] = f_injected_to[i];
                    wts[i][0] = 1.0;
                    lens[i] = 1;
                    continue;
                }
                let [r, c] = cur_rc[i];
                let comp = cur_comp[i];
                let cr0 = (r / 2).min(ch - 1);
                let cc0 = (c / 2).min(cw - 1);
                let cr1 = (cr0 + 1).min(ch - 1);
                let cc1 = (cc0 + 1).min(cw - 1);
                let fr = (r as f64) * 0.5 - (cr0 as f64);
                let fc = (c as f64) * 0.5 - (cc0 as f64);

                let cands = [
                    (cr0, cc0, (1.0 - fr) * (1.0 - fc)),
                    (cr0, cc1, (1.0 - fr) * fc),
                    (cr1, cc0, fr * (1.0 - fc)),
                    (cr1, cc1, fr * fc),
                ];
                let mut cnt = 0usize;
                let mut sw = 0.0;
                for (cr, cc, wt) in cands {
                    if wt <= 0.0 { continue; }
                    let cv = c_g2v[cr * cw + cc];
                    if cv != u32::MAX && c_comp[cv as usize] == comp {
                        // Deduplicate if cr0 == cr1 or cc0 == cc1
                        let mut merged = false;
                        for k in 0..cnt {
                            if cols[i][k] == cv {
                                wts[i][k] += wt;
                                sw += wt;
                                merged = true;
                                break;
                            }
                        }
                        if !merged && cnt < 4 {
                            cols[i][cnt] = cv;
                            wts[i][cnt] = wt;
                            sw += wt;
                            cnt += 1;
                        }
                    }
                }
                if sw > 1e-12 {
                    for k in 0..cnt { wts[i][k] /= sw; }
                    lens[i] = cnt as u8;
                } else {
                    // Fallback: nearest coarse node in 3x3 neighborhood of same component
                    'outer: for dr in -1isize..=1 {
                        for dc in -1isize..=1 {
                            let rr = cr0 as isize + dr;
                            let c2 = cc0 as isize + dc;
                            if rr >= 0 && rr < ch as isize && c2 >= 0 && c2 < cw as isize {
                                let cv = c_g2v[(rr as usize) * cw + (c2 as usize)];
                                if cv != u32::MAX && c_comp[cv as usize] == comp {
                                    cols[i][0] = cv;
                                    wts[i][0] = 1.0;
                                    lens[i] = 1;
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }

            let pat_f = if lvl_idx == 0 { fine_pat } else { &levels[lvl_idx - 1].pat };
            let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nc];
            for ci in 0..nc {
                adj[ci].push(ci as u32);
            }
            for i in 0..nf {
                let li = lens[i] as usize;
                if li == 0 { continue; }
                let st = pat_f.row_ptr[i];
                let en = pat_f.row_ptr[i + 1];
                for p in st..en {
                    let k = pat_f.col_idx[p] as usize;
                    let lk = lens[k] as usize;
                    if lk == 0 { continue; }
                    for a in 0..li {
                        let ci = cols[i][a] as usize;
                        for b in 0..lk {
                            adj[ci].push(cols[k][b]);
                        }
                    }
                }
            }
            let mut row_ptr = Vec::with_capacity(nc + 1);
            let mut col_idx = Vec::new();
            let mut diag_pos = vec![0usize; nc];
            row_ptr.push(0);
            for ci in 0..nc {
                adj[ci].sort_unstable();
                adj[ci].dedup();
                for &ck in &adj[ci] {
                    if ck as usize == ci {
                        diag_pos[ci] = col_idx.len();
                    }
                    col_idx.push(ck);
                }
                row_ptr.push(col_idx.len());
            }
            let nnz_c = col_idx.len();
            let pat_c = CsrPattern { n: nc, row_ptr, col_idx, diag_pos, tri_slot: Vec::new() };
            levels.push(MgLevel {
                prolong: ProlongOp { n_fine: nf, cols, wts, lens },
                pat: pat_c,
                vals: vec![0.0; nnz_c],
                inv_d: vec![1.0; nc],
                rhs_c_x: vec![0.0; nc],
                rhs_c_y: vec![0.0; nc],
                sol_c_x: vec![0.0; nc],
                sol_c_y: vec![0.0; nc],
            });

            cur_h = ch;
            cur_w = cw;
            cur_rc = c_rc;
            cur_g2v = c_g2v;
            cur_comp = c_comp;
            cur_anchor = vec![false; nc];
        }

        if levels.is_empty() { None } else { Some(MgHierarchy { levels }) }
    }

    /// Assemble exact Galerkin coarse operators L_{l+1} = P_l^T L_l P_l across all levels.
    fn update_values(&mut self, fine_pat: &CsrPattern, fine_vals: &[f64], pool: &FixedWorkerPool) {
        let n_threads = pool.num_threads();
        for lvl_idx in 0..self.levels.len() {
            let (left, right) = self.levels.split_at_mut(lvl_idx);
            let cur = &mut right[0];
            let (pf, vf) = if lvl_idx == 0 {
                (fine_pat, fine_vals)
            } else {
                let prev = &left[lvl_idx - 1];
                (&prev.pat, prev.vals.as_slice())
            };
            cur.vals.fill(0.0);
            let pr = &cur.prolong;
            let pc = &cur.pat;
            let nnz_c = cur.vals.len();
            let scatter_range = |lo: usize, hi: usize, dst: &mut [f64]| {
                for i in lo..hi {
                    let li = pr.lens[i] as usize;
                    if li == 0 { continue; }
                    let st = pf.row_ptr[i];
                    let en = pf.row_ptr[i + 1];
                    for p in st..en {
                        let v = vf[p];
                        if v == 0.0 { continue; }
                        let k = pf.col_idx[p] as usize;
                        let lk = pr.lens[k] as usize;
                        if lk == 0 { continue; }
                        for a in 0..li {
                            let ci = pr.cols[i][a] as usize;
                            let wi_v = pr.wts[i][a] * v;
                            let r_st = pc.row_ptr[ci];
                            let r_en = pc.row_ptr[ci + 1];
                            let r_cols = &pc.col_idx[r_st..r_en];
                            for b in 0..lk {
                                let ck = pr.cols[k][b];
                                // Linear scan on ~9-element coarse row beats binary search in branch predictor
                                let mut off = 0usize;
                                let rlen = r_cols.len();
                                while off < rlen && r_cols[off] < ck {
                                    off += 1;
                                }
                                if off < rlen && r_cols[off] == ck {
                                    dst[r_st + off] += wi_v * pr.wts[k][b];
                                }
                            }
                        }
                    }
                }
            };
            if pr.n_fine >= 24_576 {
                const DET_CHUNKS: usize = 4;
                let chunk = (pr.n_fine + DET_CHUNKS - 1) / DET_CHUNKS;
                let partials: Vec<Mutex<Vec<f64>>> = (0..DET_CHUNKS).map(|_| Mutex::new(Vec::new())).collect();
                pool.parallel_for(|tid| {
                    let mut cid = tid;
                    while cid < DET_CHUNKS {
                        let lo = cid * chunk;
                        let hi = (lo + chunk).min(pr.n_fine);
                        if lo < hi {
                            let mut loc = vec![0.0f64; nnz_c];
                            scatter_range(lo, hi, &mut loc);
                            *partials[cid].lock().unwrap() = loc;
                        }
                        cid += n_threads;
                    }
                });
                for pm in partials {
                    let loc = pm.into_inner().unwrap();
                    if loc.len() == nnz_c {
                        for p in 0..nnz_c {
                            cur.vals[p] += loc[p];
                        }
                    }
                }
            } else {
                scatter_range(0, pr.n_fine, &mut cur.vals);
            }
            for ci in 0..pc.n {
                let d = cur.vals[pc.diag_pos[ci]];
                if d > 1e-18 && d.is_finite() {
                    cur.inv_d[ci] = 1.0 / d;
                } else {
                    let r_st = pc.row_ptr[ci];
                    let r_en = pc.row_ptr[ci + 1];
                    for p in r_st..r_en {
                        cur.vals[p] = if pc.col_idx[p] as usize == ci { 1.0 } else { 0.0 };
                    }
                    cur.inv_d[ci] = 1.0;
                }
            }
        }
    }

    /// Exact symmetric positive definite Geometric Multigrid V-cycle preconditioner:
    /// Forward GS pre-smooth -> exact Galerkin P^T residual restriction -> recursive coarse solve
    /// -> exact P prolongation -> Backward GS post-smooth.
    fn apply_vcycle(
        &mut self,
        fine_pat: &CsrPattern,
        fine_vals: &[f64],
        fine_inv_d: &[f64],
        bx: &[f64],
        by: &[f64],
        zx: &mut [f64],
        zy: &mut [f64],
    ) {
        Self::vcycle_rec(&mut self.levels, 0, fine_pat, fine_vals, fine_inv_d, bx, by, zx, zy);
    }

    fn vcycle_rec(
        levels: &mut [MgLevel],
        lvl: usize,
        pat: &CsrPattern,
        vals: &[f64],
        inv_d: &[f64],
        bx: &[f64],
        by: &[f64],
        zx: &mut [f64],
        zy: &mut [f64],
    ) {
        let n = pat.n;
        // Coarsest level: 10 symmetric SSOR sweeps (linear SPD operator!)
        if lvl >= levels.len() {
            zx.fill(0.0);
            zy.fill(0.0);
            for _ in 0..10 {
                // Forward GS sweep
                for i in 0..n {
                    let mut sx = bx[i];
                    let mut sy = by[i];
                    let st = pat.row_ptr[i];
                    let dp = pat.diag_pos[i];
                    let en = pat.row_ptr[i + 1];
                    for p in st..dp {
                        let c = pat.col_idx[p] as usize;
                        let a = vals[p];
                        sx -= a * zx[c];
                        sy -= a * zy[c];
                    }
                    for p in (dp + 1)..en {
                        let c = pat.col_idx[p] as usize;
                        let a = vals[p];
                        sx -= a * zx[c];
                        sy -= a * zy[c];
                    }
                    let id = inv_d[i];
                    zx[i] = sx * id;
                    zy[i] = sy * id;
                }
                // Backward GS sweep
                for i in (0..n).rev() {
                    let mut sx = bx[i];
                    let mut sy = by[i];
                    let st = pat.row_ptr[i];
                    let dp = pat.diag_pos[i];
                    let en = pat.row_ptr[i + 1];
                    for p in st..dp {
                        let c = pat.col_idx[p] as usize;
                        let a = vals[p];
                        sx -= a * zx[c];
                        sy -= a * zy[c];
                    }
                    for p in (dp + 1)..en {
                        let c = pat.col_idx[p] as usize;
                        let a = vals[p];
                        sx -= a * zx[c];
                        sy -= a * zy[c];
                    }
                    let id = inv_d[i];
                    zx[i] = sx * id;
                    zy[i] = sy * id;
                }
            }
            return;
        }

        // Pre-smooth from zero initial guess: 1 exact forward Gauss-Seidel sweep (D+L)^{-1} b
        for i in 0..n {
            let mut sx = bx[i];
            let mut sy = by[i];
            let st = pat.row_ptr[i];
            let dp = pat.diag_pos[i];
            for p in st..dp {
                let c = pat.col_idx[p] as usize;
                let a = vals[p];
                sx -= a * zx[c];
                sy -= a * zy[c];
            }
            let id = inv_d[i];
            zx[i] = sx * id;
            zy[i] = sy * id;
        }

        let (cur_slice, rest) = levels[lvl..].split_first_mut().unwrap();
        // Exact algebraic identity after forward GS (D+L)z = b: residual r = b - (L+D+U)z = -U z!
        cur_slice.rhs_c_x.fill(0.0);
        cur_slice.rhs_c_y.fill(0.0);
        let pr = &cur_slice.prolong;
        for i in 0..n {
            let li = pr.lens[i] as usize;
            if li == 0 { continue; }
            let mut ux_sum = 0.0;
            let mut uy_sum = 0.0;
            let dp = pat.diag_pos[i];
            let en = pat.row_ptr[i + 1];
            for p in (dp + 1)..en {
                let c = pat.col_idx[p] as usize;
                let a = vals[p];
                ux_sum += a * zx[c];
                uy_sum += a * zy[c];
            }
            let rxi = -ux_sum;
            let ryi = -uy_sum;
            for k in 0..li {
                let cv = pr.cols[i][k] as usize;
                let w = pr.wts[i][k];
                cur_slice.rhs_c_x[cv] += w * rxi;
                cur_slice.rhs_c_y[cv] += w * ryi;
            }
        }

        // Recursive coarse V-cycle on L_{lvl+1}
        Self::vcycle_rec(
            rest,
            0,
            &cur_slice.pat,
            &cur_slice.vals,
            &cur_slice.inv_d,
            &cur_slice.rhs_c_x,
            &cur_slice.rhs_c_y,
            &mut cur_slice.sol_c_x,
            &mut cur_slice.sol_c_y,
        );

        // Prolongate correction z += P e_c
        let pr = &cur_slice.prolong;
        for i in 0..n {
            let li = pr.lens[i] as usize;
            if li == 0 { continue; }
            let mut cx = 0.0;
            let mut cy = 0.0;
            for k in 0..li {
                let cv = pr.cols[i][k] as usize;
                let w = pr.wts[i][k];
                cx += w * cur_slice.sol_c_x[cv];
                cy += w * cur_slice.sol_c_y[cv];
            }
            zx[i] += cx;
            zy[i] += cy;
        }

        // Post-smooth: 1 exact backward Gauss-Seidel sweep (exact transpose of forward GS -> SPD V-cycle!)
        for i in (0..n).rev() {
            let mut sx = bx[i];
            let mut sy = by[i];
            let st = pat.row_ptr[i];
            let dp = pat.diag_pos[i];
            let en = pat.row_ptr[i + 1];
            for p in st..dp {
                let c = pat.col_idx[p] as usize;
                let a = vals[p];
                sx -= a * zx[c];
                sy -= a * zy[c];
            }
            for p in (dp + 1)..en {
                let c = pat.col_idx[p] as usize;
                let a = vals[p];
                sx -= a * zx[c];
                sy -= a * zy[c];
            }
            let id = inv_d[i];
            zx[i] = sx * id;
            zy[i] = sy * id;
        }
    }
}

fn pcg_solve2(
    pat: &CsrPattern,
    vals: &[f64],
    bx: &[f64],
    by: &[f64],
    x: &mut [f64],
    y: &mut [f64],
    max_iters: usize,
    tol: f64,
    pool: &FixedWorkerPool,
    mut mg: Option<&mut MgHierarchy>,
) -> (usize, bool) {
    if max_iters == 0 {
        return (0, true);
    }
    let n = pat.n;
    let mut inv_d = vec![1.0; n];
    for i in 0..n {
        let d = vals[pat.diag_pos[i]];
        inv_d[i] = if d.abs() > 1e-18 { 1.0 / d } else { 1.0 };
    }
    if let Some(ref mut h) = mg {
        h.update_values(pat, vals, pool);
    }

    let spmv_par = n >= 150_000;
    let mut ax = vec![0.0; n];
    let mut ay = vec![0.0; n];
    spmv2_parallel(pat, vals, x, y, &mut ax, &mut ay, pool, spmv_par);

    let mut rx = vec![0.0; n];
    let mut ry = vec![0.0; n];
    let mut zx = vec![0.0; n];
    let mut zy = vec![0.0; n];

    let mut bx_n2 = 0.0;
    let mut by_n2 = 0.0;
    let mut rx_n2 = 0.0;
    let mut ry_n2 = 0.0;
    for i in 0..n {
        rx[i] = bx[i] - ax[i];
        ry[i] = by[i] - ay[i];
        bx_n2 += bx[i] * bx[i];
        by_n2 += by[i] * by[i];
        rx_n2 += rx[i] * rx[i];
        ry_n2 += ry[i] * ry[i];
    }
    let tol2 = tol * tol;
    let stop_x = tol2 * bx_n2.max(1e-12);
    let stop_y = tol2 * by_n2.max(1e-12);
    if rx_n2 <= stop_x && ry_n2 <= stop_y {
        return (0, true);
    }

    if let Some(ref mut h) = mg {
        h.apply_vcycle(pat, vals, &inv_d, &rx, &ry, &mut zx, &mut zy);
    } else {
        apply_ssor2(pat, vals, &inv_d, &rx, &ry, &mut zx, &mut zy);
    }
    let mut px = zx.clone();
    let mut py = zy.clone();
    let mut rz_x = 0.0;
    let mut rz_y = 0.0;
    for i in 0..n {
        rz_x += rx[i] * zx[i];
        rz_y += ry[i] * zy[i];
    }

    let mut iters = 0usize;
    let mut conv_x = rx_n2 <= stop_x;
    let mut conv_y = ry_n2 <= stop_y;
    for it in 1..=max_iters {
        iters = it;
        spmv2_parallel(pat, vals, &px, &py, &mut ax, &mut ay, pool, spmv_par);

        let mut p_ap_x = 0.0;
        let mut p_ap_y = 0.0;
        for i in 0..n {
            p_ap_x += px[i] * ax[i];
            p_ap_y += py[i] * ay[i];
        }
        let alpha_x = if !conv_x && p_ap_x > 1e-30 && rz_x.is_finite() { rz_x / p_ap_x } else { 0.0 };
        let alpha_y = if !conv_y && p_ap_y > 1e-30 && rz_y.is_finite() { rz_y / p_ap_y } else { 0.0 };
        if alpha_x == 0.0 && alpha_y == 0.0 {
            break;
        }

        let mut r2x = 0.0;
        let mut r2y = 0.0;
        for i in 0..n {
            x[i] += alpha_x * px[i];
            y[i] += alpha_y * py[i];
            rx[i] -= alpha_x * ax[i];
            ry[i] -= alpha_y * ay[i];
            r2x += rx[i] * rx[i];
            r2y += ry[i] * ry[i];
        }
        if !r2x.is_finite() || !r2y.is_finite() {
            return (iters, false);
        }
        conv_x = r2x <= stop_x;
        conv_y = r2y <= stop_y;
        if conv_x && conv_y {
            return (iters, true);
        }

        if let Some(ref mut h) = mg {
            h.apply_vcycle(pat, vals, &inv_d, &rx, &ry, &mut zx, &mut zy);
        } else {
            apply_ssor2(pat, vals, &inv_d, &rx, &ry, &mut zx, &mut zy);
        }
        let mut rz_x_new = 0.0;
        let mut rz_y_new = 0.0;
        for i in 0..n {
            rz_x_new += rx[i] * zx[i];
            rz_y_new += ry[i] * zy[i];
        }
        let beta_x = if !conv_x && rz_x > 1e-30 { rz_x_new / rz_x } else { 0.0 };
        let beta_y = if !conv_y && rz_y > 1e-30 { rz_y_new / rz_y } else { 0.0 };
        for i in 0..n {
            px[i] = if conv_x { 0.0 } else { zx[i] + beta_x * px[i] };
            py[i] = if conv_y { 0.0 } else { zy[i] + beta_y * py[i] };
        }
        rz_x = rz_x_new;
        rz_y = rz_y_new;
    }
    (iters, conv_x && conv_y)
}

pub fn solve_single_level(
    mesh: &TriMesh,
    ux: &mut [f64],
    uy: &mut [f64],
    is_arap: bool,
    max_iters: usize,
    pcg_max_iters: usize,
    pcg_tol: f64,
    rel_energy_tol: f64,
    pool: &FixedWorkerPool,
    target_esd: Option<f64>,
    mut trace_out: Option<(&Instant, &mut Vec<(f64, f64)>)>,
    mg_levels: usize,
) -> Result<(f64, usize, usize, usize, bool), String> {
    let n = mesh.pos3d.len();
    if n < 3 || mesh.tris.is_empty() {
        return Err("Empty or degenerate mesh (< 3 vertices or 0 valid triangles)".into());
    }
    let (mut cur_sd, fl0) = eval_sd_energy_parallel(mesh, ux, uy, pool);
    if fl0 > 0 || !cur_sd.is_finite() {
        return Err(format!("Initial UV is invalid or contains inverted triangles (flips={})", fl0));
    }
    if let Some((t0, tr)) = trace_out.as_mut() {
        tr.push((t0.elapsed().as_secs_f64(), cur_sd));
    }
    if let Some(tgt) = target_esd {
        if cur_sd <= tgt {
            return Ok((cur_sd, 0, 0, 0, true));
        }
    }
    if max_iters == 0 || pcg_max_iters == 0 {
        return Ok((cur_sd, 0, 0, 0, false));
    }

    let mut cur_obj = if is_arap {
        eval_arap_energy_parallel(mesh, ux, uy, pool).0
    } else {
        cur_sd
    };

    let pat = CsrPattern::build(mesh);
    let mut is_anchor = vec![false; n];
    for &a in &mesh.anchors { is_anchor[a as usize] = true; }
    let mut mg = if mg_levels >= 2 {
        MgHierarchy::build(mesh, &pat, &is_anchor, mg_levels)
    } else {
        None
    };

    let mut vals = vec![0.0; pat.col_idx.len()];
    let mut bx = vec![0.0; n];
    let mut by = vec![0.0; n];
    let mut gx = vec![0.0; n];
    let mut gy = vec![0.0; n];
    let mut dx = vec![0.0; n];
    let mut dy = vec![0.0; n];
    let mut cand_x = vec![0.0; n];
    let mut cand_y = vec![0.0; n];

    let mut done_iters = 0usize;
    let mut total_pcg = 0usize;
    let mut pcg_nonconv = 0usize;
    let mut reached_target = false;

    for iter in 0..max_iters {
        done_iters = iter + 1;
        assemble_system(mesh, &pat, ux, uy, is_arap, &mut vals, &mut bx, &mut by, &mut gx, &mut gy, &is_anchor, pool);

        dx.fill(0.0);
        dy.fill(0.0);
        let (pcg_it, conv) = pcg_solve2(
            &pat, &vals, &bx, &by, &mut dx, &mut dy, pcg_max_iters, pcg_tol, pool, mg.as_mut(),
        );
        total_pcg += pcg_it;
        if !conv { pcg_nonconv += 1; }

        let mut dir_deriv = 0.0;
        let mut step_norm2 = 0.0;
        for i in 0..n {
            dir_deriv += gx[i] * dx[i] + gy[i] * dy[i];
            step_norm2 += dx[i] * dx[i] + dy[i] * dy[i];
        }
        if !step_norm2.is_finite() || step_norm2 < 1e-20 { break; }
        let mut alpha = max_flip_free_step(mesh, ux, uy, &dx, &dy);
        if alpha <= 1e-12 { break; }

        let mut accepted = false;
        let mut next_obj = cur_obj;
        let mut next_sd = cur_sd;
        for _ in 0..24 {
            for i in 0..n {
                cand_x[i] = ux[i] + alpha * dx[i];
                cand_y[i] = uy[i] + alpha * dy[i];
            }
            if is_arap {
                let (e_arap, fl) = eval_arap_energy_parallel(mesh, &cand_x, &cand_y, pool);
                if fl == 0 && e_arap.is_finite() && e_arap < cur_obj {
                    let (e_sd, fl_sd) = eval_sd_energy_parallel(mesh, &cand_x, &cand_y, pool);
                    if fl_sd == 0 && e_sd.is_finite() {
                        next_obj = e_arap;
                        next_sd = e_sd;
                        accepted = true;
                        break;
                    }
                }
            } else {
                // Monotone flip-free backtracking on Symmetric Dirichlet Energy (Armijo sufficient decrease when dir_deriv < 0)
                let (e_try, fl) = eval_sd_energy_parallel(mesh, &cand_x, &cand_y, pool);
                if fl == 0 && e_try.is_finite() {
                    let ok = if dir_deriv < 0.0 {
                        e_try <= cur_obj + 1e-4 * alpha * dir_deriv
                    } else {
                        e_try < cur_obj
                    };
                    if ok && e_try < cur_obj {
                        next_obj = e_try;
                        next_sd = e_try;
                        accepted = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }
        if !accepted { break; }

        ux.copy_from_slice(&cand_x);
        uy.copy_from_slice(&cand_y);
        let denom = if is_arap { cur_obj.max(1e-9) } else { (cur_obj - 2.0).max(1e-9) };
        let rel_imp = (cur_obj - next_obj) / denom;
        cur_obj = next_obj;
        cur_sd = next_sd;

        if let Some((t0, tr)) = trace_out.as_mut() {
            tr.push((t0.elapsed().as_secs_f64(), cur_sd));
        }
        if let Some(tgt) = target_esd {
            if cur_sd <= tgt {
                reached_target = true;
                break;
            }
        }
        if target_esd.is_none() && rel_imp >= 0.0 && rel_imp < rel_energy_tol && iter >= 1 {
            break;
        }
    }
    Ok((cur_sd, done_iters, total_pcg, pcg_nonconv, reached_target))
}

pub struct FlattenOutput {
    pub fine_mesh: TriMesh,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub init_stats: DistortionStats,
    pub final_stats: DistortionStats,
    pub diag: SolveDiag,
    pub trace: Vec<(f64, f64)>,
    pub level_inits: Vec<(usize, Vec<f64>, Vec<f64>)>,
}

/// Flatten a TifxyzGrid using adaptive Hierarchical SLIM, Single-Scale SLIM, or fair ARAP.
/// Enforces the single dimension-qualified eligibility predicate (RULES_v030_amendment2 §1)
/// and restricts custom_init_uv honestly across all coarse levels (never peeking at unwarped grid UV).
pub fn flatten_grid_with_options(
    grid: &TifxyzGrid,
    cfg: &SlimConfig,
    input_step_uv: Option<[f64; 2]>,
    custom_init_uv: Option<(Vec<f64>, Vec<f64>)>,
    record_trace: bool,
    record_level_inits: bool,
) -> Result<FlattenOutput, String> {
    let t0 = Instant::now();
    PEAK_WORKERS.store(1, Ordering::SeqCst);
    ACTIVE_WORKERS.store(0, Ordering::SeqCst);
    let n_threads = cfg.num_threads.clamp(1, 4);
    let fine_mesh = build_trimesh_with_aniso_step(grid, input_step_uv);
    if fine_mesh.tris.is_empty() || fine_mesh.pos3d.len() < 3 {
        return Err("Input tifxyz grid has no valid triangles".into());
    }
    let pool = FixedWorkerPool::new(if fine_mesh.tris.len() >= 4096 { n_threads } else { 1 });

    let has_custom = custom_init_uv.is_some();
    let (init_ux, init_uy) = match custom_init_uv {
        Some((ux, uy)) => {
            if ux.len() != fine_mesh.pos3d.len() || uy.len() != fine_mesh.pos3d.len() {
                return Err("Custom init UV length mismatch".into());
            }
            (ux, uy)
        }
        None => initial_grid_uv(&fine_mesh),
    };
    let init_stats = compute_distortion(&fine_mesh, &init_ux, &init_uy);
    if init_stats.flipped_tris > 0 || !init_stats.esd_area_mean.is_finite() {
        return Err(format!("Initial UV has {} flipped/nonfinite triangles", init_stats.flipped_tris));
    }

    // Unified dimension-qualified multi-level eligibility predicate (RULES_v030_amendment2 §1)
    let eligible_ml = (grid.height.max(grid.width) > 64)
        && (grid.height.min(grid.width) > 16)
        && (fine_mesh.tris.len() >= 100_000 || init_stats.esd_area_mean >= 2.04);

    let mut trace = Vec::new();
    let mut level_inits = Vec::new();

    if cfg.max_iters == 0 {
        if record_level_inits { level_inits.push((0, init_ux.clone(), init_uy.clone())); }
        if record_trace { trace.push((t0.elapsed().as_secs_f64(), init_stats.esd_area_mean)); }
        let diag = SolveDiag {
            total_iters: 0,
            fine_iters: 0,
            total_pcg_iters: 0,
            pcg_nonconverged: 0,
            levels_used: 1,
            eligible_ml,
            reached_target: cfg.target_esd.map(|t| init_stats.esd_area_mean <= t).unwrap_or(false),
            peak_compute_workers: PEAK_WORKERS.load(Ordering::SeqCst),
        };
        return Ok(FlattenOutput {
            fine_mesh, ux: init_ux, uy: init_uy,
            init_stats: init_stats.clone(), final_stats: init_stats,
            diag, trace, level_inits,
        });
    }

    // Single-scale SLIM, ARAP, or adaptive 1-level HierarchicalSlim (respects custom_init_uv strictly!)
    if cfg.mode != SolverMode::HierarchicalSlim || cfg.max_levels <= 1 || !eligible_ml {
        let mut ux = init_ux;
        let mut uy = init_uy;
        if record_level_inits { level_inits.push((0, ux.clone(), uy.clone())); }
        let is_arap = cfg.mode == SolverMode::Arap;
        let (_, iters, pcg_its, pcg_nc, reached) = solve_single_level(
            &fine_mesh, &mut ux, &mut uy, is_arap,
            cfg.max_iters, cfg.pcg_max_iters, cfg.pcg_tol, cfg.rel_energy_tol,
            &pool, cfg.target_esd,
            if record_trace { Some((&t0, &mut trace)) } else { None },
            1,
        )?;
        let final_stats = compute_distortion(&fine_mesh, &ux, &uy);
        let diag = SolveDiag {
            total_iters: iters,
            fine_iters: iters,
            total_pcg_iters: pcg_its,
            pcg_nonconverged: pcg_nc,
            levels_used: 1,
            eligible_ml,
            reached_target: reached,
            peak_compute_workers: PEAK_WORKERS.load(Ordering::SeqCst),
        };
        return Ok(FlattenOutput { fine_mesh, ux, uy, init_stats, final_stats, diag, trace, level_inits });
    }

    // Build 2x pyramid (and restrict custom_init_uv honestly down every level when supplied!)
    let mut grids = vec![grid.clone()];
    let mut meshes = vec![fine_mesh];
    let mut level_base_uv: Vec<(Vec<f64>, Vec<f64>)> = vec![(init_ux.clone(), init_uy.clone())];

    while grids.len() < cfg.max_levels {
        let g = grids.last().unwrap();
        if g.height.max(g.width) <= 64 || g.height.min(g.width) <= 16 {
            break;
        }
        let (cg, c2f) = downsample_grid_2x_with_src(g);
        let cm = build_trimesh_with_aniso_step(&cg, None);
        if cm.tris.len() < 100 {
            break;
        }
        let next_uv = if has_custom {
            let prev_m = meshes.last().unwrap();
            let (p_ux, p_uy) = level_base_uv.last().unwrap();
            match restrict_uv_2x(prev_m, p_ux, p_uy, &cm, &c2f) {
                Some((cu, cv)) => {
                    let (ec, flc) = eval_sd_energy_parallel(&cm, &cu, &cv, &pool);
                    if flc == 0 && ec.is_finite() { (cu, cv) } else { break; }
                }
                None => break,
            }
        } else {
            initial_grid_uv(&cm)
        };
        grids.push(cg);
        meshes.push(cm);
        level_base_uv.push(next_uv);
    }

    let levels_used = meshes.len();
    let top = levels_used - 1;
    // Start top level STRICTLY from its restricted base UV (fixes both 1-level & multi-level --init-uv!)
    let (mut cur_ux, mut cur_uy) = level_base_uv[top].clone();
    let mut total_iters = 0usize;
    let mut fine_iters = 0usize;
    let mut total_pcg = 0usize;
    let mut pcg_nc_tot = 0usize;
    let mut reached_target = false;

    for lvl in (0..=top).rev() {
        let m = &meshes[lvl];
        if record_level_inits {
            let (b_ux, b_uy) = &level_base_uv[lvl];
            level_inits.push((lvl, b_ux.clone(), b_uy.clone()));
        }
        if lvl < top {
            let (base_ux, base_uy) = &level_base_uv[lvl];
            let (c_base_ux, c_base_uy) = &level_base_uv[lvl + 1];
            let (e_base, _) = eval_sd_energy_parallel(m, base_ux, base_uy, &pool);
            if let Some((p_ux, p_uy)) = prolongate_uv_2x(
                &meshes[lvl + 1], &cur_ux, &cur_uy, c_base_ux, c_base_uy, m, base_ux, base_uy,
            ) {
                let (e_prol, fl) = eval_sd_energy_parallel(m, &p_ux, &p_uy, &pool);
                if fl == 0 && e_prol < e_base {
                    cur_ux = p_ux;
                    cur_uy = p_uy;
                } else {
                    let dx: Vec<f64> = p_ux.iter().zip(base_ux).map(|(a, b)| a - b).collect();
                    let dy: Vec<f64> = p_uy.iter().zip(base_uy).map(|(a, b)| a - b).collect();
                    let mut alpha = max_flip_free_step(m, base_ux, base_uy, &dx, &dy);
                    let mut adopted = false;
                    for _ in 0..8 {
                        if alpha <= 1e-4 { break; }
                        let bx: Vec<f64> = base_ux.iter().zip(&dx).map(|(u, d)| u + alpha * d).collect();
                        let by: Vec<f64> = base_uy.iter().zip(&dy).map(|(u, d)| u + alpha * d).collect();
                        let (eb, flb) = eval_sd_energy_parallel(m, &bx, &by, &pool);
                        if flb == 0 && eb < e_base {
                            cur_ux = bx;
                            cur_uy = by;
                            adopted = true;
                            break;
                        }
                        alpha *= 0.5;
                    }
                    if !adopted {
                        cur_ux = base_ux.clone();
                        cur_uy = base_uy.clone();
                    }
                }
            } else {
                cur_ux = base_ux.clone();
                cur_uy = base_uy.clone();
            }
        }

        let (lvl_iters, lvl_pcg, lvl_tol, lvl_rel, lvl_tgt, lvl_mg) = if lvl == 0 {
            (cfg.max_iters, cfg.pcg_max_iters, cfg.pcg_tol, cfg.rel_energy_tol, cfg.target_esd, cfg.max_levels.max(6))
        } else if lvl == top {
            (cfg.max_iters.min(6), cfg.pcg_max_iters.min(35), cfg.pcg_tol.max(1e-1), cfg.rel_energy_tol.max(1e-2), None, 1)
        } else {
            (cfg.max_iters.min(2), cfg.pcg_max_iters.min(20), cfg.pcg_tol.max(1.5e-1), cfg.rel_energy_tol.max(1.5e-2), None, 1)
        };

        let (_, its, pcg_its, pcg_nc, reached) = solve_single_level(
            m, &mut cur_ux, &mut cur_uy, false,
            lvl_iters, lvl_pcg, lvl_tol, lvl_rel, &pool, lvl_tgt,
            if lvl == 0 && record_trace { Some((&t0, &mut trace)) } else { None },
            lvl_mg,
        )?;
        total_iters += its;
        total_pcg += pcg_its;
        pcg_nc_tot += pcg_nc;
        if lvl == 0 {
            fine_iters = its;
            reached_target = reached;
        }
    }

    let fine_mesh = meshes.into_iter().next().unwrap();
    let final_stats = compute_distortion(&fine_mesh, &cur_ux, &cur_uy);
    let diag = SolveDiag {
        total_iters,
        fine_iters,
        total_pcg_iters: total_pcg,
        pcg_nonconverged: pcg_nc_tot,
        levels_used,
        eligible_ml,
        reached_target,
        peak_compute_workers: PEAK_WORKERS.load(Ordering::SeqCst),
    };
    Ok(FlattenOutput { fine_mesh, ux: cur_ux, uy: cur_uy, init_stats, final_stats, diag, trace, level_inits })
}
