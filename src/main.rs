//! flatxyz v0.3.13: Pure-Rust, zero-dependency Hierarchical SLIM isometric tifxyz flattener.

mod mesh;
mod rasterize;
mod slim;
mod tiff_io;

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use mesh::{
    build_trimesh_with_aniso_step, build_trimesh_with_step, compute_grid_isometry_2279,
    initial_grid_uv, vc_reader_check_scale,
};
use rasterize::{align_uv_to_scroll_z, rasterize_flattened_tifxyz};
use slim::{compute_distortion, flatten_grid_with_options, SlimConfig, SolverMode};
use tiff_io::{
    extract_meta_scale, json_escape, load_tifxyz_input, read_init_uv_bin, save_tifxyz_dir,
    write_corresp_bin, write_level_init_bin, write_trace_json, write_uv_export_bin,
};

fn print_usage() {
    eprintln!(
        "Usage: flatxyz <input_tifxyz_dir_or_fxyz> <output_tifxyz_dir> [options]\n\
         Options:\n\
           --mode <hslim|slim|arap>   Solver mode (default: hslim)\n\
           --iters <N>                Max outer iterations on finest level (default: 20)\n\
           --pcg-iters <N>            Max SSOR-PCG iterations per linear solve (default: 80)\n\
           --pcg-tol <F>              PCG per-axis relative step-residual tol (default: 5e-2)\n\
           --rel-tol <F>              Relative energy stopping tolerance (default: 1e-3)\n\
           --target-esd <F>           Optional target E_SD for matched-energy timing\n\
           --threads <1..4>           CPU threads (default: 4, capped at 4)\n\
           --levels <N>               Max pyramid levels for hslim (default: 4)\n\
           --step <F>                 Output grid step in voxels (default: input nominal step)\n\
           --input-scale <SX,SY>      Override declared input scale [sx, sy] (1/step_u, 1/step_v)\n\
           --init-uv <PATH>           Optional binary UV64 initial UV on fixed 3D mesh\n\
           --export-uv <PATH>         Optional binary FUV1 export (mesh + pre/post UV)\n\
           --export-corresp <PATH>    Optional binary FCR1 per-cell correspondence export\n\
           --export-level-init <PATH> Optional binary FLI1 per-level starting UV export\n\
           --trace-json <PATH>        Optional JSON fine-level (elapsed_s, esd) trace\n\
           --no-align-z               Disable rigid scroll-Z orientation alignment\n\
           --uuid <NAME>              Output tifxyz uuid (default: derived from input name)\n\
           --overwrite                Allow overwriting an existing output directory/files\n\
           --no-write-tifxyz          Skip writing output TIFFs (benchmark mode)"
    );
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Missing value after {}", flag))
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(if args.is_empty() { 1 } else { 0 });
    }
    if args.len() < 2 {
        print_usage();
        return Err("Expected <input> and <output> arguments".into());
    }

    let input_path = PathBuf::from(&args[0]);
    let output_path = PathBuf::from(&args[1]);
    let mut cfg = SlimConfig::default();
    let mut step_override: Option<f64> = None;
    let mut input_scale_override: Option<[f64; 2]> = None;
    let mut init_uv_path: Option<PathBuf> = None;
    let mut export_uv_path: Option<PathBuf> = None;
    let mut export_corresp_path: Option<PathBuf> = None;
    let mut export_level_init_path: Option<PathBuf> = None;
    let mut trace_json_path: Option<PathBuf> = None;
    let mut align_z = true;
    let mut uuid: Option<String> = None;
    let mut write_tifxyz = true;
    let mut overwrite = false;

    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--mode" => {
                let v = next_arg(&args, &mut i, flag)?;
                cfg.mode = match v {
                    "hslim" => SolverMode::HierarchicalSlim,
                    "slim" => SolverMode::SingleScaleSlim,
                    "arap" => SolverMode::Arap,
                    other => return Err(format!("Invalid --mode {:?}", other)),
                };
            }
            "--iters" => {
                cfg.max_iters = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --iters: {}", e))?;
            }
            "--pcg-iters" => {
                cfg.pcg_max_iters = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --pcg-iters: {}", e))?;
            }
            "--pcg-tol" => {
                cfg.pcg_tol = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --pcg-tol: {}", e))?;
                if !cfg.pcg_tol.is_finite() || cfg.pcg_tol <= 0.0 {
                    return Err("--pcg-tol must be finite and > 0".into());
                }
            }
            "--rel-tol" => {
                cfg.rel_energy_tol = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --rel-tol: {}", e))?;
                if !cfg.rel_energy_tol.is_finite() || cfg.rel_energy_tol < 0.0 {
                    return Err("--rel-tol must be finite and >= 0".into());
                }
            }
            "--target-esd" => {
                let v: f64 = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --target-esd: {}", e))?;
                if !v.is_finite() || v < 2.0 {
                    return Err("--target-esd must be finite and >= 2.0".into());
                }
                cfg.target_esd = Some(v);
            }
            "--threads" => {
                let t: usize = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --threads: {}", e))?;
                cfg.num_threads = t.clamp(1, 4);
            }
            "--levels" => {
                cfg.max_levels = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --levels: {}", e))?;
            }
            "--step" => {
                let s: f64 = next_arg(&args, &mut i, flag)?
                    .parse()
                    .map_err(|e| format!("Invalid --step: {}", e))?;
                if !s.is_finite() || s <= 0.0 {
                    return Err("--step must be finite and > 0".into());
                }
                step_override = Some(s);
            }
            "--input-scale" => {
                let raw = next_arg(&args, &mut i, flag)?;
                let parts: Vec<&str> = raw.split(',').collect();
                if parts.len() != 2 {
                    return Err("--input-scale expects two comma-separated positive numbers sx,sy".into());
                }
                let sx: f64 = parts[0].trim().parse().map_err(|e| format!("Invalid --input-scale sx: {}", e))?;
                let sy: f64 = parts[1].trim().parse().map_err(|e| format!("Invalid --input-scale sy: {}", e))?;
                if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
                    return Err("--input-scale values must be finite and > 0".into());
                }
                input_scale_override = Some([sx, sy]);
            }
            "--init-uv" => { init_uv_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)); }
            "--export-uv" => { export_uv_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)); }
            "--export-corresp" => { export_corresp_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)); }
            "--export-level-init" => { export_level_init_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)); }
            "--trace-json" => { trace_json_path = Some(PathBuf::from(next_arg(&args, &mut i, flag)?)); }
            "--uuid" => { uuid = Some(next_arg(&args, &mut i, flag)?.to_string()); }
            "--no-align-z" => { align_z = false; }
            "--overwrite" => { overwrite = true; }
            "--no-write-tifxyz" => { write_tifxyz = false; }
            other => return Err(format!("Unknown option: {}", other)),
        }
        i += 1;
    }

    // Strict upfront overwrite checks BEFORE doing any work or creating any files!
    if !overwrite {
        if write_tifxyz && output_path.exists() {
            return Err(format!(
                "Refusing to overwrite existing output directory {:?} (pass --overwrite to replace)",
                output_path
            ));
        }
        for (opt, label) in [
            (&export_uv_path, "--export-uv"),
            (&export_corresp_path, "--export-corresp"),
            (&export_level_init_path, "--export-level-init"),
            (&trace_json_path, "--trace-json"),
        ] {
            if let Some(p) = opt {
                if p.exists() {
                    return Err(format!(
                        "Refusing to overwrite existing {} file {:?} (pass --overwrite to replace)",
                        label, p
                    ));
                }
            }
        }
    }

    let t_total = Instant::now();
    let (grid, source_meta_raw) = load_tifxyz_input(&input_path)?;
    let input_step_uv = input_scale_override
        .or_else(|| extract_meta_scale(source_meta_raw.as_deref()))
        .map(|[sx, sy]| [1.0 / sx, 1.0 / sy]);

    let custom_init = if let Some(ref uvp) = init_uv_path {
        let probe = build_trimesh_with_aniso_step(&grid, input_step_uv);
        Some(read_init_uv_bin(uvp, probe.pos3d.len())?)
    } else {
        None
    };

    let t_solve = Instant::now();
    let out = flatten_grid_with_options(
        &grid,
        &cfg,
        input_step_uv,
        custom_init,
        trace_json_path.is_some(),
        export_level_init_path.is_some(),
    )?;
    let solve_s = t_solve.elapsed().as_secs_f64();

    let fine_mesh = out.fine_mesh;
    let ux_pre = out.ux;
    let uy_pre = out.uy;
    let mut ux = ux_pre.clone();
    let mut uy = uy_pre.clone();
    let rot_deg = if align_z {
        align_uv_to_scroll_z(&fine_mesh, &mut ux, &mut uy)
    } else {
        0.0
    };
    let post_align_stats = compute_distortion(&fine_mesh, &ux, &uy);
    if post_align_stats.flipped_tris != 0 {
        return Err(format!(
            "Internal error: scroll-Z alignment produced {} flipped triangles",
            post_align_stats.flipped_tris
        ));
    }

    if let Some(ref exp) = export_uv_path {
        write_uv_export_bin(exp, &fine_mesh.pos3d, &fine_mesh.tris, &ux_pre, &uy_pre, &ux, &uy, overwrite)?;
    }
    if let Some(ref lp) = export_level_init_path {
        write_level_init_bin(lp, &out.level_inits, overwrite)?;
    }
    if let Some(ref tp) = trace_json_path {
        write_trace_json(tp, &out.trace, overwrite)?;
    }

    let out_step = step_override.unwrap_or(fine_mesh.step_vx);
    let t_rast = Instant::now();
    let (out_grid, rast_rep, corresp) =
        rasterize_flattened_tifxyz(&grid, &fine_mesh, &ux, &uy, out_step, rot_deg)?;
    let rast_s = t_rast.elapsed().as_secs_f64();

    if let Some(ref cp) = export_corresp_path {
        write_corresp_bin(
            cp, corresp.out_height, corresp.out_width,
            &corresp.winner_tri, &corresp.w0, &corresp.w1,
            &corresp.src_col, &corresp.src_row, overwrite,
        )?;
    }

    let out_mesh = build_trimesh_with_step(&out_grid, Some(out_step));
    if out_mesh.tris.is_empty() {
        return Err("Output rasterized tifxyz grid contains 0 valid triangles".into());
    }
    let (out_ux, out_uy) = initial_grid_uv(&out_mesh);
    let grid_stats = compute_distortion(&out_mesh, &out_ux, &out_uy);
    if !grid_stats.esd_area_mean.is_finite() {
        return Err("Output grid produced non-finite distortion metrics".into());
    }

    let out_scale = 1.0 / out_step;
    let iso_2279 = compute_grid_isometry_2279(&out_grid, [out_scale, out_scale]);
    let (vc_dev_rows, vc_dev_cols) = vc_reader_check_scale(&out_grid, [out_scale, out_scale]);
    let iso_2279_json = iso_2279.to_json();

    let out_uuid = uuid.unwrap_or_else(|| {
        let stem = input_path.file_stem().and_then(|s| s.to_str()).unwrap_or("flatxyz");
        format!("{}_flatxyz", stem)
    });

    let iso_json_pre = format!(
        "{{\
\"version\": \"0.3.13\", \
\"method\": \"{}\", \
\"input_step_uv\": [{:.6}, {:.6}], \"output_step_vx\": {:.6}, \
\"input_esd_mean\": {:.6}, \"input_esd_med\": {:.6}, \"input_esd_p95\": {:.6}, \"input_esd_p99\": {:.6}, \
\"uv_esd_mean\": {:.6}, \"uv_esd_med\": {:.6}, \"uv_esd_p95\": {:.6}, \"uv_esd_p99\": {:.6}, \
\"uv_area_p05_p95\": [{:.5}, {:.5}], \"uv_min_det\": {:.6e}, \"uv_flipped_tris\": {}, \
\"grid_esd_mean\": {:.6}, \"grid_esd_med\": {:.6}, \"grid_esd_p95\": {:.6}, \"grid_esd_p99\": {:.6}, \
\"grid_area_p05_p95\": [{:.5}, {:.5}], \"grid_flipped_tris\": {}, \"source_chart_flipped_tris\": {}, \
\"vc_check_scale_dev\": [{:.6}, {:.6}], \
\"num_tris\": {}, \"sliver_dropped_tris\": {}, \"out_tris\": {}, \"out_shape\": [{}, {}], \
\"out_valid_cells\": {}, \"multi_hit_cells\": {}, \"genuine_overlap_cells\": {}, \
\"seam_dropped_cells\": {}, \"orientation_dropped_cells\": {}, \
\"max_3d_drift_vx\": {:.15e}, \"mean_3d_drift_vx\": {:.15e}, \
\"max_f32_quant_drift_vx\": {:.8}, \"mean_f32_quant_drift_vx\": {:.8}, \"rotation_deg\": {:.3}, \
\"iters\": {}, \"fine_iters\": {}, \"total_pcg_iters\": {}, \"pcg_nonconverged\": {}, \
\"levels_used\": {}, \"eligible_ml\": {}, \"reached_target\": {}, \"peak_compute_workers\": {}, \
\"solve_s\": {:.4}, \"raster_s\": {:.4}",
        json_escape(&format!("{:?}", cfg.mode)),
        fine_mesh.step_u, fine_mesh.step_v, out_step,
        out.init_stats.esd_area_mean, out.init_stats.esd_median, out.init_stats.esd_p95, out.init_stats.esd_p99,
        out.final_stats.esd_area_mean, out.final_stats.esd_median, out.final_stats.esd_p95, out.final_stats.esd_p99,
        out.final_stats.area_p05, out.final_stats.area_p95, out.final_stats.min_det, out.final_stats.flipped_tris,
        grid_stats.esd_area_mean, grid_stats.esd_median, grid_stats.esd_p95, grid_stats.esd_p99,
        grid_stats.area_p05, grid_stats.area_p95, grid_stats.flipped_tris, rast_rep.source_chart_flipped_tris,
        vc_dev_rows, vc_dev_cols,
        out.final_stats.num_tris, fine_mesh.sliver_dropped_tris, grid_stats.num_tris,
        rast_rep.out_height, rast_rep.out_width, rast_rep.valid_cells,
        rast_rep.multi_hit_cells, rast_rep.genuine_overlap_cells,
        rast_rep.seam_dropped_cells, rast_rep.orientation_dropped_cells,
        rast_rep.max_3d_drift_vx, rast_rep.mean_3d_drift_vx,
        rast_rep.max_f32_quant_drift_vx, rast_rep.mean_f32_quant_drift_vx, rast_rep.rotation_deg,
        out.diag.total_iters, out.diag.fine_iters, out.diag.total_pcg_iters, out.diag.pcg_nonconverged,
        out.diag.levels_used, out.diag.eligible_ml, out.diag.reached_target, out.diag.peak_compute_workers,
        solve_s, rast_s
    );

    let t_write = Instant::now();
    if write_tifxyz {
        let meta_iso = format!("{}, \"write_s\": 0.0000, \"total_s\": {:.4}}}", iso_json_pre, t_total.elapsed().as_secs_f64());
        save_tifxyz_dir(
            &output_path, &out_grid, out_step, &out_uuid,
            iso_2279.tri_area_vx2, &iso_2279_json, &meta_iso,
            source_meta_raw.as_deref(), overwrite,
        )?;
    }
    let write_s = if write_tifxyz { t_write.elapsed().as_secs_f64() } else { 0.0 };
    let total_s = t_total.elapsed().as_secs_f64();
    println!("{}, \"write_s\": {:.4}, \"total_s\": {:.4}}}", iso_json_pre, write_s, total_s);
    Ok(())
}

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("flatxyz error: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::build_trimesh;
    use crate::slim::svd2x2_signed;
    use crate::tiff_io::{decode_json_string, is_valid_json_object, read_uncompressed_f32_tiff, TifxyzGrid};

    #[test]
    fn test_svd2x2_exact_and_near_rank1() {
        let mut seed: u64 = 123456789;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 4.0 - 2.0
        };
        for _ in 0..2000 {
            let (j00, j01, j10, j11) = (next_f(), next_f(), next_f(), next_f());
            let (s1, s2, rot, v) = svd2x2_signed(j00, j01, j10, j11);
            let u00 = rot[0] * v[0] + rot[1] * v[2];
            let u01 = rot[0] * v[1] + rot[1] * v[3];
            let u10 = rot[2] * v[0] + rot[3] * v[2];
            let u11 = rot[2] * v[1] + rot[3] * v[3];
            let r00 = u00 * s1 * v[0] + u01 * s2 * v[1];
            let r01 = u00 * s1 * v[2] + u01 * s2 * v[3];
            let r10 = u10 * s1 * v[0] + u11 * s2 * v[1];
            let r11 = u10 * s1 * v[2] + u11 * s2 * v[3];
            assert!((r00 - j00).abs() < 1e-11);
            assert!((r01 - j01).abs() < 1e-11);
            assert!((r10 - j10).abs() < 1e-11);
            assert!((r11 - j11).abs() < 1e-11);
            assert!((s1 * s2 - (j00 * j11 - j01 * j10)).abs() < 1e-11);
        }
        let (s1, s2, _, _) = svd2x2_signed(1.0, 0.0, 0.0, 1e-17);
        assert!((s1 - 1.0).abs() < 1e-15);
        assert!((s2 - 1e-17).abs() < 1e-30);
    }

    #[test]
    fn test_issue_2279_three_fixtures() {
        // Fixture 1: Exact 5x5 flat grid (step=10, scale=[0.1, 0.1])
        let make_grid = |dx: f32, dy: f32, invalid_center: bool| -> TifxyzGrid {
            let mut x = vec![0.0f32; 25];
            let mut y = vec![0.0f32; 25];
            let mut z = vec![50.0f32; 25];
            for r in 0..5 {
                for c in 0..5 {
                    let i = r * 5 + c;
                    if invalid_center && r == 2 && c == 2 {
                        x[i] = -1.0; y[i] = -1.0; z[i] = -1.0;
                    } else {
                        x[i] = 10.0 + (c as f32) * dx;
                        y[i] = 10.0 + (r as f32) * dy;
                    }
                }
            }
            TifxyzGrid::from_xyz(5, 5, x, y, z)
        };

        let g1 = make_grid(10.0, 10.0, false);
        let iso1 = compute_grid_isometry_2279(&g1, [0.1, 0.1]);
        assert_eq!(iso1.edges, 40);
        assert!((iso1.within_10pct - 1.0).abs() < 1e-12);
        assert!((iso1.within_25pct - 1.0).abs() < 1e-12);
        assert!(iso1.median_abs_log_ratio.abs() < 1e-12);
        assert!((iso1.area_ratio - 1.0).abs() < 1e-12);
        assert!((iso1.angle_deg[0] - 90.0).abs() < 1e-9 && (iso1.angle_deg[2] - 90.0).abs() < 1e-9);
        assert_eq!(iso1.stretched_nodes, 0);
        assert!((iso1.l2_mean - 1.0).abs() < 1e-12);
        assert!((iso1.linf - 1.0).abs() < 1e-12);
        assert!(iso1.area_error.abs() < 1e-12);

        // Fixture 2: 1.3x single-axis stretch (dx=13, dy=10, declared scale=[0.1, 0.1])
        let g2 = make_grid(13.0, 10.0, false);
        let iso2 = compute_grid_isometry_2279(&g2, [0.1, 0.1]);
        assert_eq!(iso2.edges, 40);
        assert!((iso2.within_10pct - 0.5).abs() < 1e-12);
        assert!((iso2.within_25pct - 0.5).abs() < 1e-12);
        assert!((iso2.median_abs_log_ratio - 0.5 * 1.3f64.ln()).abs() < 1e-6);
        assert!((iso2.area_ratio - 1.3).abs() < 1e-12);
        assert_eq!(iso2.stretched_nodes, 0);
        assert!((iso2.l2_mean - ((1.3 * 1.3 + 1.0) * 0.5f64).sqrt()).abs() < 1e-6);
        assert!((iso2.linf - 1.3).abs() < 1e-6);
        assert!(iso2.area_error.abs() < 1e-12);

        // Fixture 3: 1 invalid center cell (skips 4 edges and 4 quads)
        let g3 = make_grid(10.0, 10.0, true);
        let iso3 = compute_grid_isometry_2279(&g3, [0.1, 0.1]);
        assert_eq!(iso3.edges, 36);
        assert_eq!(iso3.valid_complete_quads, 12);
        assert!((iso3.within_10pct - 1.0).abs() < 1e-12);
        assert!((iso3.area_ratio - 1.0).abs() < 1e-12);
        assert!((iso3.l2_mean - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_json_validator_and_scale_extraction() {
        assert!(is_valid_json_object("{\"a\": 1, \"b\": [true, null, \"x\\n\"], \"c\": {\"k\": -2.5e3}}"));
        assert!(!is_valid_json_object("{bad}"));
        assert!(!is_valid_json_object("{\"a\": 1} trailing"));
        assert!(!is_valid_json_object("[1, 2, 3]"));
        assert_eq!(extract_meta_scale(Some("{\"scale\": [0.05, 0.04]}")), Some([0.05, 0.04]));
        // Nested source_meta.scale appearing BEFORE top-level scale MUST NOT shadow top-level scale!
        assert_eq!(
            extract_meta_scale(Some("{\"source_meta\": {\"scale\": [0.2, 0.2]}, \"scale\": [0.25, 0.125]}")),
            Some([0.25, 0.125])
        );
        // Nested scale alone with NO top-level scale must return None!
        assert_eq!(
            extract_meta_scale(Some("{\"source_meta\": {\"scale\": [0.2, 0.2]}, \"format\": \"tifxyz\"}")),
            None
        );
        // Valid RFC-8259 JSON escapes in root key MUST match "scale" identically to literal "scale"!
        assert_eq!(
            extract_meta_scale(Some("{\"source_meta\":{\"scale\":[0.2,0.2]},\"sc\\u0061le\":[0.25,0.125]}")),
            Some([0.25, 0.125])
        );
        assert_eq!(
            extract_meta_scale(Some("{\"\\u0073\\u0063\\u0061\\u006c\\u0065\":[0.1,0.2]}")),
            Some([0.1, 0.2])
        );
        // Escaped nested key must still NOT match!
        assert_eq!(
            extract_meta_scale(Some("{\"source_meta\":{\"sc\\u0061le\":[0.2,0.2]},\"format\":\"tifxyz\"}")),
            None
        );
        // UTF-16 surrogate pair decoding, unescaped quote rejection, and invalid unpaired surrogate rejection
        assert_eq!(decode_json_string("\"\\uD83D\\uDE00\""), Some("\u{1F600}".to_string()));
        assert_eq!(decode_json_string("\"\\uD83D\""), None);
        assert_eq!(decode_json_string("\"\\uDE00\""), None);
        assert_eq!(decode_json_string("\"a\"b\""), None);
        // Non-RFC-8259 Unicode whitespace (U+00A0) MUST be rejected identically to Python
        assert!(!is_valid_json_object("\u{00A0}{\"scale\":[0.25,0.125]}"));
        assert_eq!(extract_meta_scale(Some("\u{00A0}{\"scale\":[0.25,0.125]}")), None);
        // Exact input container depth boundary: depth 128 (root object + 127 arrays) accepted; depth 129 rejected
        let d127 = format!("{{\"x\":{}0{},\"sc\\u0061le\":[0.25,0.125]}}", "[".repeat(127), "]".repeat(127));
        let d128 = format!("{{\"x\":{}0{},\"sc\\u0061le\":[0.25,0.125]}}", "[".repeat(128), "]".repeat(128));
        assert!(is_valid_json_object(&d127));
        assert_eq!(extract_meta_scale(Some(&d127)), Some([0.25, 0.125]));
        assert!(!is_valid_json_object(&d128));
        assert_eq!(extract_meta_scale(Some(&d128)), None);
        assert_eq!(extract_meta_scale(Some("{bad}")), None);
    }

    #[test]
    fn test_multilevel_hierarchy_128x128_and_parallel_equivalence() {
        let (h, w) = (128usize, 128usize);
        let mut x = vec![-1.0f32; h * w];
        let mut y = vec![-1.0f32; h * w];
        let mut z = vec![-1.0f32; h * w];
        let rad = 180.0f64;
        for r in 0..h {
            for c in 0..w {
                if r >= 50 && r <= 68 && c >= 52 && c <= 70 { continue; }
                let u_norm = (c as f64) / (w as f64);
                let v_norm = (r as f64) / (h as f64);
                let arc = 480.0 * (u_norm + 0.14 * (2.0 * std::f64::consts::PI * u_norm).sin() + 0.25 * v_norm);
                let height = 300.0 * (v_norm + 0.08 * (2.0 * std::f64::consts::PI * u_norm).cos());
                let theta = arc / rad;
                let idx = r * w + c;
                x[idx] = (300.0 + rad * theta.cos()) as f32;
                y[idx] = (300.0 + rad * theta.sin()) as f32;
                z[idx] = (50.0 + height) as f32;
            }
        }
        let grid = TifxyzGrid::from_xyz(h, w, x, y, z);
        let cfg1 = SlimConfig { mode: SolverMode::HierarchicalSlim, max_iters: 20, num_threads: 1, ..SlimConfig::default() };
        let cfg4 = SlimConfig { mode: SolverMode::HierarchicalSlim, max_iters: 20, num_threads: 4, ..SlimConfig::default() };
        let out1 = flatten_grid_with_options(&grid, &cfg1, None, None, false, false).unwrap();
        let out4 = flatten_grid_with_options(&grid, &cfg4, None, None, false, false).unwrap();
        assert!(out4.diag.eligible_ml && out4.diag.levels_used >= 2);
        assert_eq!(out4.final_stats.flipped_tris, 0);
        assert!(out4.final_stats.esd_area_mean < 2.004);
        assert!((out1.final_stats.esd_area_mean - out4.final_stats.esd_area_mean).abs() < 1e-10);

        let mut ux = out4.ux;
        let mut uy = out4.uy;
        let deg = align_uv_to_scroll_z(&out4.fine_mesh, &mut ux, &mut uy);
        let (out_g, rrep, _) = rasterize_flattened_tifxyz(&grid, &out4.fine_mesh, &ux, &uy, out4.fine_mesh.step_vx, deg).unwrap();
        assert_eq!(rrep.source_chart_flipped_tris, 0);
        assert!(rrep.max_3d_drift_vx < 1e-10);
        let (dr, dc) = vc_reader_check_scale(&out_g, [1.0 / out4.fine_mesh.step_vx, 1.0 / out4.fine_mesh.step_vx]);
        assert!(dr.abs() < 0.02 && dc.abs() < 0.02, "checkScale dev too high: ({}, {})", dr, dc);
    }

    #[test]
    fn test_proximal_translation_invariance() {
        let (h, w) = (24usize, 24usize);
        let mut x = vec![0.0f32; h * w];
        let mut y = vec![0.0f32; h * w];
        let z = vec![50.0f32; h * w];
        for r in 0..h {
            for c in 0..w {
                x[r * w + c] = 10.0 + c as f32 * 16.0;
                y[r * w + c] = 10.0 + r as f32 * 10.0;
            }
        }
        let g = TifxyzGrid::from_xyz(h, w, x, y, z);
        let m = build_trimesh(&g);
        let (u0, v0) = initial_grid_uv(&m);
        let u_shift: Vec<f64> = u0.iter().map(|&a| a + 1e6).collect();
        let v_shift: Vec<f64> = v0.iter().map(|&a| a - 1e6).collect();
        let cfg = SlimConfig { mode: SolverMode::SingleScaleSlim, max_iters: 10, num_threads: 1, ..SlimConfig::default() };
        let o1 = flatten_grid_with_options(&g, &cfg, None, Some((u0, v0)), false, false).unwrap();
        let o2 = flatten_grid_with_options(&g, &cfg, None, Some((u_shift, v_shift)), false, false).unwrap();
        assert!((o1.final_stats.esd_area_mean - o2.final_stats.esd_area_mean).abs() < 1e-8);
    }

    #[test]
    fn test_empty_output_and_bad_step_rejected() {
        let (h, w) = (12usize, 12usize);
        let mut x = vec![0.0f32; h * w];
        let mut y = vec![0.0f32; h * w];
        let z = vec![50.0f32; h * w];
        for r in 0..h {
            for c in 0..w {
                x[r * w + c] = 10.0 + c as f32 * 5.0;
                y[r * w + c] = 10.0 + r as f32 * 5.0;
            }
        }
        let g = TifxyzGrid::from_xyz(h, w, x, y, z);
        let m = build_trimesh(&g);
        let (ux, uy) = initial_grid_uv(&m);
        assert!(rasterize_flattened_tifxyz(&g, &m, &ux, &uy, 0.0, 0.0).is_err());
        assert!(rasterize_flattened_tifxyz(&g, &m, &ux, &uy, -5.0, 0.0).is_err());
        assert!(rasterize_flattened_tifxyz(&g, &m, &ux, &uy, 100000.0, 0.0).is_err());
    }

    #[test]
    fn test_tiff_roundtrip_overwrite_guard_and_bad_meta() {
        let dir = env::temp_dir().join("flatxyz_test_tiff_rt_v3");
        let _ = std::fs::remove_dir_all(&dir);
        let mut g = TifxyzGrid::from_xyz(
            4, 5,
            (0..20).map(|i| 10.0 + i as f32).collect(),
            (0..20).map(|i| 20.0 + i as f32).collect(),
            (0..20).map(|i| 30.0 + i as f32).collect(),
        );
        g.valid[7] = false;
        let iso2279 = compute_grid_isometry_2279(&g, [0.05, 0.05]);
        save_tifxyz_dir(&dir, &g, 20.0, "unit\"test\\ok", iso2279.tri_area_vx2, &iso2279.to_json(), "{}", Some("{bad}"), false).unwrap();
        // Second save without overwrite MUST fail!
        assert!(save_tifxyz_dir(&dir, &g, 20.0, "u", 0.0, "{}", "{}", None, false).is_err());
        let (g2, raw_meta) = load_tifxyz_input(&dir).unwrap();
        assert_eq!((g2.height, g2.width), (4, 5));
        assert!(!g2.valid[7] && g2.valid[0]);
        let mtxt = raw_meta.unwrap();
        assert!(is_valid_json_object(&mtxt), "Output meta.json must be valid JSON even after malformed source_meta");
        assert!(mtxt.contains("source_meta_invalid_raw"));
        assert!(read_uncompressed_f32_tiff(&dir.join("mask.tif")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tiff_inline_two_short_strips_and_big_endian() {
        let path = env::temp_dir().join("flatxyz_test_be_2short_v3.tif");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"MM");
        buf.extend_from_slice(&42u16.to_be_bytes());
        buf.extend_from_slice(&8u32.to_be_bytes());
        let n_entries: u16 = 9;
        buf.extend_from_slice(&n_entries.to_be_bytes());
        let data_off: u16 = 8 + 2 + n_entries * 12 + 4;
        let mut push_e = |tag: u16, typ: u16, cnt: u32, raw_val: [u8; 4]| {
            buf.extend_from_slice(&tag.to_be_bytes());
            buf.extend_from_slice(&typ.to_be_bytes());
            buf.extend_from_slice(&cnt.to_be_bytes());
            buf.extend_from_slice(&raw_val);
        };
        let short1 = |v: u16| -> [u8; 4] { let b = v.to_be_bytes(); [b[0], b[1], 0, 0] };
        let short2 = |a: u16, b: u16| -> [u8; 4] {
            let ba = a.to_be_bytes(); let bb = b.to_be_bytes();
            [ba[0], ba[1], bb[0], bb[1]]
        };
        push_e(256, 3, 1, short1(2));
        push_e(257, 3, 1, short1(2));
        push_e(258, 3, 1, short1(32));
        push_e(259, 3, 1, short1(1));
        push_e(273, 3, 2, short2(data_off, data_off + 8));
        push_e(277, 3, 1, short1(1));
        push_e(279, 3, 2, short2(8, 8));
        push_e(284, 3, 1, short1(1));
        push_e(339, 3, 1, short1(3));
        buf.extend_from_slice(&0u32.to_be_bytes());
        let vals = [1.5f32, 2.5, 3.5, 4.5];
        for v in vals { buf.extend_from_slice(&v.to_be_bytes()); }
        std::fs::write(&path, &buf).unwrap();
        let (h, w, out) = read_uncompressed_f32_tiff(&path).unwrap();
        assert_eq!((h, w), (2, 2));
        assert_eq!(out, vals);
        let _ = std::fs::remove_file(&path);
    }
}
