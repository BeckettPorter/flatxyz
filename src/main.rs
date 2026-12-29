//! flatxyz: flattens tifxyz surfaces with little distortion (hierarchical SLIM, standard library only).

mod mesh;
mod rasterize;
mod slim;
mod tiff_codec;
mod tiff_io;

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use mesh::{
    build_trimesh_with_aniso_step, build_trimesh_with_step, compute_grid_isometry_2279,
    initial_grid_uv, vc_reader_check_scale,
};
use rasterize::{
    align_uv_to_scroll_z, pack_uv_components, rasterize_flattened_tifxyz_with_options,
    snap_scalar_deterministic, snap_uv_deterministic, RasterOptions,
};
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
           --align-z                  Opt-in rigid scroll-Z orientation alignment (+Z along +v rows)\n\
           --no-align-z               Preserve solver/input orientation without forced +Z rotation (default)\n\
           --no-crease-opt            Disable Pass 0.5 on-surface crease-ridge refinement\n\
           --no-chord-guard           Disable Pass 2 collapsed-chord guard (s2_3d < 1/2.8)\n\
           --uuid <NAME>              Output tifxyz uuid (default: derived from input name)\n\
           --overwrite                Allow overwriting an existing output directory/files\n\
           --no-write-tifxyz          Skip writing output TIFFs (benchmark mode)\n\
         Note: Default orientation preserves solver orientation (and supplied orientation for --init-uv)\n\
         without forced +Z rotation; it does not guarantee upright text if the input itself is inverted."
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
    let mut align_z_flag = false;
    let mut no_align_z_flag = false;
    let mut crease_opt = true;
    let mut chord_guard = true;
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
            "--align-z" => { align_z_flag = true; }
            "--no-align-z" => { no_align_z_flag = true; }
            "--no-crease-opt" => { crease_opt = false; }
            "--no-chord-guard" => { chord_guard = false; }
            "--overwrite" => { overwrite = true; }
            "--no-write-tifxyz" => { write_tifxyz = false; }
            other => return Err(format!("Unknown option: {}", other)),
        }
        i += 1;
    }

    if align_z_flag && no_align_z_flag {
        return Err("Cannot pass both --align-z and --no-align-z".into());
    }
    let align_z = align_z_flag;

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

    let run_pipeline = |run_cfg: &SlimConfig, init_uv_opt: Option<(Vec<f64>, Vec<f64>)>| -> Result<_, String> {
        let t_solve = Instant::now();
        let out = flatten_grid_with_options(
            &grid,
            run_cfg,
            input_step_uv,
            init_uv_opt,
            trace_json_path.is_some(),
            export_level_init_path.is_some(),
        )?;
        let solve_s = t_solve.elapsed().as_secs_f64();

        let fine_mesh = out.fine_mesh;
        let out_step = step_override.unwrap_or(fine_mesh.step_vx);
        let ux_pre = out.ux;
        let uy_pre = out.uy;
        let mut ux = ux_pre.clone();
        let mut uy = uy_pre.clone();
        let (rot_deg, comp_rot_deg) = if align_z {
            align_uv_to_scroll_z(&fine_mesh, &mut ux, &mut uy)
        } else {
            (0.0, vec![0.0; fine_mesh.anchors.len().max(1)])
        };
        // Snap BEFORE packing so pack_uv_components uses the exact Pass-0 snapped lattice footprint,
        // then re-snap after packing to absorb any floating addition rounding on shifted components.
        snap_uv_deterministic(&mut ux, &mut uy, out_step);
        let mut pack_res = pack_uv_components(&fine_mesh, &mut ux, &mut uy, out_step)?;
        snap_uv_deterministic(&mut ux, &mut uy, out_step);
        if let Some(ref mut anc) = pack_res.lattice_anchor {
            anc[0] = snap_scalar_deterministic(anc[0], out_step);
            anc[1] = snap_scalar_deterministic(anc[1], out_step);
        }

        let post_align_stats = compute_distortion(&fine_mesh, &ux, &uy);
        if post_align_stats.flipped_tris != 0 {
            return Err(format!(
                "Internal error: post-align/pack/snap UV produced {} flipped triangles",
                post_align_stats.flipped_tris
            ));
        }

        let t_rast = Instant::now();
        let (out_grid, rast_rep, corresp) = rasterize_flattened_tifxyz_with_options(
            &grid,
            &fine_mesh,
            &ux,
            &uy,
            out_step,
            rot_deg,
            RasterOptions {
                crease_opt,
                chord_guard,
                lattice_anchor: pack_res.lattice_anchor,
            },
        )?;
        let rast_s = t_rast.elapsed().as_secs_f64();

        if rast_rep.source_chart_flipped_tris != 0 || rast_rep.displaced_uv_inversions != 0 {
            return Err(format!(
                "Internal error: rasterizer integrity failure (source_chart_flipped_tris={}, displaced_uv_inversions={})",
                rast_rep.source_chart_flipped_tris, rast_rep.displaced_uv_inversions
            ));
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
        if grid_stats.flipped_tris != 0 {
            return Err(format!(
                "Internal error: output grid produced {} flipped triangles",
                grid_stats.flipped_tris
            ));
        }

        let out_scale = 1.0 / out_step;
        let iso_2279 = compute_grid_isometry_2279(&out_grid, [out_scale, out_scale]);
        if iso_2279.valid_complete_quads == 0 {
            return Err("Output rasterized tifxyz grid contains 0 complete valid quads".into());
        }
        let (vc_dev_rows, vc_dev_cols) = vc_reader_check_scale(&out_grid, [out_scale, out_scale]);
        Ok((
            solve_s,
            rast_s,
            fine_mesh,
            out_step,
            ux_pre,
            uy_pre,
            ux,
            uy,
            comp_rot_deg,
            pack_res,
            out.init_stats,
            out.final_stats,
            out.diag,
            out.trace,
            out.level_inits,
            out_grid,
            rast_rep,
            corresp,
            grid_stats,
            iso_2279,
            vc_dev_rows,
            vc_dev_cols,
        ))
    };

    let mut pipe = run_pipeline(&cfg, custom_init.clone())?;
    let mut scale_retry_used = false;
    let first_max_vcr = pipe.20.abs().max(pipe.21.abs());
    // Generic deterministic tighter-tolerance retry ONLY when measured vc_reader checkScale >= 2%:
    // uses the same max_iters budget with rel_energy_tol = 1e-4 (never rescales metadata!).
    if first_max_vcr >= 0.02
        && cfg.max_iters > 0
        && cfg.rel_energy_tol > 1e-4
        && cfg.target_esd.is_none()
    {
        let mut retry_cfg = cfg.clone();
        retry_cfg.rel_energy_tol = 1e-4;
        if let Ok(mut retry_pipe) = run_pipeline(&retry_cfg, custom_init) {
            let retry_max_vcr = retry_pipe.20.abs().max(retry_pipe.21.abs());
            if retry_max_vcr < first_max_vcr {
                retry_pipe.0 += pipe.0;
                retry_pipe.1 += pipe.1;
                pipe = retry_pipe;
                scale_retry_used = true;
            }
        }
    }

    let (
        solve_s,
        rast_s,
        fine_mesh,
        out_step,
        ux_pre,
        uy_pre,
        ux,
        uy,
        comp_rot_deg,
        pack_res,
        init_stats,
        final_stats,
        diag,
        trace,
        level_inits,
        out_grid,
        rast_rep,
        corresp,
        grid_stats,
        iso_2279,
        vc_dev_rows,
        vc_dev_cols,
    ) = pipe;

    if let Some(ref exp) = export_uv_path {
        write_uv_export_bin(exp, &fine_mesh.pos3d, &fine_mesh.tris, &ux_pre, &uy_pre, &ux, &uy, overwrite)?;
    }
    if let Some(ref lp) = export_level_init_path {
        write_level_init_bin(lp, &level_inits, overwrite)?;
    }
    if let Some(ref tp) = trace_json_path {
        write_trace_json(tp, &trace, overwrite)?;
    }
    if let Some(ref cp) = export_corresp_path {
        write_corresp_bin(
            cp, corresp.out_height, corresp.out_width,
            &corresp.winner_tri, &corresp.w0, &corresp.w1,
            &corresp.src_col, &corresp.src_row, overwrite,
        )?;
    }
    let iso_2279_json = iso_2279.to_json();

    let out_uuid = uuid.unwrap_or_else(|| {
        let stem = input_path.file_stem().and_then(|s| s.to_str()).unwrap_or("flatxyz");
        format!("{}_flatxyz", stem)
    });

    let comp_rot_json = format!(
        "[{}]",
        comp_rot_deg
            .iter()
            .map(|d| format!("{:.3}", d))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let comp_shifts_json = format!(
        "[{}]",
        pack_res
            .shifts_cells
            .iter()
            .map(|s| format!("[{}, {}]", s[0], s[1]))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let iso_json_pre = format!(
        "{{\
\"version\": \"{}\", \
\"method\": \"{}\", \
\"align_z\": {}, \"crease_opt\": {}, \"chord_guard\": {}, \"scale_retry_used\": {}, \
\"input_step_uv\": [{:.6}, {:.6}], \"output_step_vx\": {:.6}, \
\"input_esd_mean\": {:.6}, \"input_esd_med\": {:.6}, \"input_esd_p95\": {:.6}, \"input_esd_p99\": {:.6}, \
\"uv_esd_mean\": {:.6}, \"uv_esd_med\": {:.6}, \"uv_esd_p95\": {:.6}, \"uv_esd_p99\": {:.6}, \
\"uv_area_p05_p95\": [{:.5}, {:.5}], \"uv_min_det\": {:.6e}, \"uv_flipped_tris\": {}, \
\"grid_esd_mean\": {:.6}, \"grid_esd_med\": {:.6}, \"grid_esd_p95\": {:.6}, \"grid_esd_p99\": {:.6}, \
\"grid_area_p05_p95\": [{:.5}, {:.5}], \"grid_flipped_tris\": {}, \"source_chart_flipped_tris\": {}, \
\"displaced_uv_inversions\": {}, \
\"vc_check_scale_dev\": [{:.6}, {:.6}], \
\"num_tris\": {}, \"sliver_dropped_tris\": {}, \"out_tris\": {}, \"out_shape\": [{}, {}], \
\"out_valid_cells\": {}, \"multi_hit_cells\": {}, \"genuine_overlap_cells\": {}, \
\"seam_dropped_cells\": {}, \"orientation_dropped_cells\": {}, \
\"crease_opt_moved_cells\": {}, \"pass2_passes\": {}, \"chord_guard_dropped_faces\": {}, \
\"max_3d_drift_vx\": {:.15e}, \"mean_3d_drift_vx\": {:.15e}, \
\"max_f32_quant_drift_vx\": {:.8}, \"mean_f32_quant_drift_vx\": {:.8}, \"rotation_deg\": {:.3}, \
\"comp_rotations_deg\": {}, \"comp_packed_shifts_cells\": {}, \
\"iters\": {}, \"fine_iters\": {}, \"total_pcg_iters\": {}, \"pcg_nonconverged\": {}, \
\"levels_used\": {}, \"eligible_ml\": {}, \"reached_target\": {}, \"peak_compute_workers\": {}, \
\"solve_s\": {:.4}, \"raster_s\": {:.4}",
        env!("CARGO_PKG_VERSION"), json_escape(&format!("{:?}", cfg.mode)),
        align_z, crease_opt, chord_guard, scale_retry_used,
        fine_mesh.step_u, fine_mesh.step_v, out_step,
        init_stats.esd_area_mean, init_stats.esd_median, init_stats.esd_p95, init_stats.esd_p99,
        final_stats.esd_area_mean, final_stats.esd_median, final_stats.esd_p95, final_stats.esd_p99,
        final_stats.area_p05, final_stats.area_p95, final_stats.min_det, final_stats.flipped_tris,
        grid_stats.esd_area_mean, grid_stats.esd_median, grid_stats.esd_p95, grid_stats.esd_p99,
        grid_stats.area_p05, grid_stats.area_p95, grid_stats.flipped_tris, rast_rep.source_chart_flipped_tris,
        rast_rep.displaced_uv_inversions,
        vc_dev_rows, vc_dev_cols,
        final_stats.num_tris, fine_mesh.sliver_dropped_tris, grid_stats.num_tris,
        rast_rep.out_height, rast_rep.out_width, rast_rep.valid_cells,
        rast_rep.multi_hit_cells, rast_rep.genuine_overlap_cells,
        rast_rep.seam_dropped_cells, rast_rep.orientation_dropped_cells,
        rast_rep.crease_opt_moved_cells, rast_rep.pass2_passes, rast_rep.chord_guard_dropped_faces,
        rast_rep.max_3d_drift_vx, rast_rep.mean_3d_drift_vx,
        rast_rep.max_f32_quant_drift_vx, rast_rep.mean_f32_quant_drift_vx, rast_rep.rotation_deg,
        comp_rot_json, comp_shifts_json,
        diag.total_iters, diag.fine_iters, diag.total_pcg_iters, diag.pcg_nonconverged,
        diag.levels_used, diag.eligible_ml, diag.reached_target, diag.peak_compute_workers,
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
    use crate::tiff_io::{decode_json_string, is_valid_json_object, read_f32_tiff, TifxyzGrid};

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
        let (deg, _) = align_uv_to_scroll_z(&out4.fine_mesh, &mut ux, &mut uy);
        let (out_g, rrep, _) = rasterize_flattened_tifxyz_with_options(
            &grid, &out4.fine_mesh, &ux, &uy, out4.fine_mesh.step_vx, deg, RasterOptions::default(),
        ).unwrap();
        assert_eq!(rrep.source_chart_flipped_tris, 0);
        assert_eq!(rrep.displaced_uv_inversions, 0);
        assert!(rrep.max_3d_drift_vx < 1e-10);
        let (dr, dc) = vc_reader_check_scale(&out_g, [1.0 / out4.fine_mesh.step_vx, 1.0 / out4.fine_mesh.step_vx]);
        assert!(dr.abs() < 0.02 && dc.abs() < 0.02, "checkScale dev too high: ({}, {})", dr, dc);
    }

    #[test]
    fn test_thread_bit_identity_1_2_4() {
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
        let run_t = |nt: usize| {
            let cfg = SlimConfig { mode: SolverMode::HierarchicalSlim, max_iters: 20, num_threads: nt, ..SlimConfig::default() };
            let out = flatten_grid_with_options(&grid, &cfg, None, None, false, false).unwrap();
            let mut ux = out.ux;
            let mut uy = out.uy;
            let step = out.fine_mesh.step_vx;
            let pack = pack_uv_components(&out.fine_mesh, &mut ux, &mut uy, step).unwrap();
            snap_uv_deterministic(&mut ux, &mut uy, step);
            let (g, _, cr) = rasterize_flattened_tifxyz_with_options(
                &grid, &out.fine_mesh, &ux, &uy, step, 0.0,
                RasterOptions { crease_opt: true, chord_guard: true, lattice_anchor: pack.lattice_anchor },
            ).unwrap();
            (ux, uy, g, cr)
        };
        let (u1, v1, g1, c1) = run_t(1);
        let (u2, v2, g2, c2) = run_t(2);
        let (u4, v4, g4, c4) = run_t(4);
        assert_eq!(u1, u2);
        assert_eq!(u1, u4);
        assert_eq!(v1, v2);
        assert_eq!(v1, v4);
        assert_eq!(g1.x, g2.x);
        assert_eq!(g1.x, g4.x);
        assert_eq!(g1.y, g2.y);
        assert_eq!(g1.y, g4.y);
        assert_eq!(g1.z, g2.z);
        assert_eq!(g1.z, g4.z);
        assert_eq!(g1.valid, g2.valid);
        assert_eq!(g1.valid, g4.valid);
        assert_eq!(c1.winner_tri, c2.winner_tri);
        assert_eq!(c1.winner_tri, c4.winner_tri);
        assert_eq!(c1.w0, c2.w0);
        assert_eq!(c1.w0, c4.w0);
        assert_eq!(c1.w1, c2.w1);
        assert_eq!(c1.w1, c4.w1);
    }

    #[test]
    fn test_packing_non_collision_and_min_owner_anchor_preservation() {
        // Case A: Island inside a hole of a large sheet (separated by >= 4 cells) -> MUST NOT MOVE
        let (h, w) = (30usize, 30usize);
        let mut x = vec![-1.0f32; h * w];
        let mut y = vec![-1.0f32; h * w];
        let z = vec![50.0f32; h * w];
        for r in 0..h {
            for c in 0..w {
                let in_hole = r >= 7 && r <= 22 && c >= 7 && c <= 22;
                let in_island = r >= 12 && r <= 17 && c >= 12 && c <= 17;
                if !in_hole || in_island {
                    let i = r * w + c;
                    x[i] = 10.0 + (c as f32) * 10.0;
                    y[i] = 10.0 + (r as f32) * 10.0;
                }
            }
        }
        let g = TifxyzGrid::from_xyz(h, w, x, y, z);
        let m = build_trimesh(&g);
        assert_eq!(m.anchors.len(), 2);
        let (mut ux, mut uy) = initial_grid_uv(&m);
        let ux0 = ux.clone();
        let p = pack_uv_components(&m, &mut ux, &mut uy, 10.0).unwrap();
        assert!(!p.any_moved, "Island inside hole >= 4 cells away must NOT move");
        assert!(p.lattice_anchor.is_none());
        assert_eq!(ux, ux0);

        // Case B: Interlocking L-shapes separated by 4 cells -> MUST NOT MOVE
        let mut x2 = vec![-1.0f32; 24 * 24];
        let mut y2 = vec![-1.0f32; 24 * 24];
        let z2 = vec![50.0f32; 24 * 24];
        for r in 0..24 {
            for c in 0..24 {
                let l1 = r <= 5 || c <= 5;
                let l2 = (r >= 10 && c >= 10) && (r >= 18 || c >= 18);
                if l1 || l2 {
                    let i = r * 24 + c;
                    x2[i] = 10.0 + (c as f32) * 10.0;
                    y2[i] = 10.0 + (r as f32) * 10.0;
                }
            }
        }
        let g2 = TifxyzGrid::from_xyz(24, 24, x2, y2, z2);
        let m2 = build_trimesh(&g2);
        assert_eq!(m2.anchors.len(), 2);
        let (mut u2, mut v2) = initial_grid_uv(&m2);
        let u2_0 = u2.clone();
        let p2 = pack_uv_components(&m2, &mut u2, &mut v2, 10.0).unwrap();
        assert!(!p2.any_moved, "Interlocking L-shapes >= 4 cells apart must NOT move");
        assert_eq!(u2, u2_0);

        // Case B2: Same L-shapes with large --step 40.0 (rasterized l1 hits r<=2, l2 hits r>=4 => gap 2 <= 2) -> MUST PACK!
        let mut u2b = u2_0.clone();
        let mut v2b = v2.clone();
        let p2b = pack_uv_components(&m2, &mut u2b, &mut v2b, 40.0).unwrap();
        assert!(p2b.any_moved, "At large --step where rasterized gap <= 2 cells, smaller piece must pack");

        // Case C: Smaller piece owns global min_x AND collides with larger piece -> larger piece keeps exact anchor/phase!
        let mut x3 = vec![-1.0f32; 16 * 24];
        let mut y3 = vec![-1.0f32; 16 * 24];
        let z3 = vec![50.0f32; 16 * 24];
        for r in 0..16 {
            for c in 0..24 {
                let small_left = r <= 5 && c <= 6;
                let large_right = c >= 8; // 1 empty col gap => 2 cells apart in UV -> collides!
                if small_left || large_right {
                    let i = r * 24 + c;
                    x3[i] = 10.0 + (c as f32) * 10.0;
                    y3[i] = 10.0 + (r as f32) * 10.0;
                }
            }
        }
        let g3 = TifxyzGrid::from_xyz(16, 24, x3, y3, z3);
        let m3 = build_trimesh(&g3);
        assert_eq!(m3.anchors.len(), 2);
        let (mut u3, mut v3) = initial_grid_uv(&m3);
        let orig_min_x = u3.iter().copied().fold(f64::INFINITY, f64::min);
        let large_cid = if m3.comp_id.iter().filter(|&&c| c == 0).count() >= m3.comp_id.iter().filter(|&&c| c == 1).count() { 0u32 } else { 1u32 };
        let large_u_before: Vec<f64> = (0..u3.len()).filter(|&i| m3.comp_id[i] == large_cid).map(|i| u3[i]).collect();
        let p3 = pack_uv_components(&m3, &mut u3, &mut v3, 10.0).unwrap();
        assert!(p3.any_moved);
        assert_eq!(p3.lattice_anchor.unwrap()[0], orig_min_x, "Original min_x anchor must be preserved!");
        let large_u_after: Vec<f64> = (0..u3.len()).filter(|&i| m3.comp_id[i] == large_cid).map(|i| u3[i]).collect();
        assert_eq!(large_u_before, large_u_after, "Unmoved larger component UVs must not shift!");
        assert_eq!(p3.shifts_cells[large_cid as usize], [0, 0]);

        // Case D (fractional-phase non-collision regression): left spans x=0..4, right spans x=6.375..28.375
        // Closest actually rasterized lattice sites are x=4 and x=7 (distance 3 > 2) -> MUST NOT MOVE!
        let mut x4 = vec![-1.0f32; 8 * 29];
        let mut y4 = vec![-1.0f32; 8 * 29];
        let z4 = vec![50.0f32; 8 * 29];
        for r in 0..8 {
            for c in 0..29 {
                let i = r * 29 + c;
                if c <= 4 {
                    x4[i] = c as f32;
                    y4[i] = r as f32;
                } else if c >= 6 {
                    x4[i] = (c as f32) + 0.375;
                    y4[i] = r as f32;
                }
            }
        }
        let g4 = TifxyzGrid::from_xyz(8, 29, x4, y4, z4);
        let m4 = build_trimesh_with_step(&g4, Some(1.0));
        assert_eq!(m4.anchors.len(), 2);
        let mut u4: Vec<f64> = m4.pos3d.iter().map(|p| p[0]).collect();
        let mut v4: Vec<f64> = m4.pos3d.iter().map(|p| p[1]).collect();
        snap_uv_deterministic(&mut u4, &mut v4, 1.0);
        let u4_0 = u4.clone();
        let p4 = pack_uv_components(&m4, &mut u4, &mut v4, 1.0).unwrap();
        assert!(!p4.any_moved, "Fractional phase x=0..4 vs x=6.375..28.375 has raster gap 3 > 2 and MUST NOT move!");
        assert_eq!(u4, u4_0);
    }

    #[test]
    fn test_orientation_and_hairpin_crease_refinement() {
        // 1. Opposite Z slopes: +Z down vs +Z up
        let make_z_slope = |sign: f32| -> TifxyzGrid {
            let (h, w) = (16usize, 16usize);
            let mut x = vec![0.0f32; h * w];
            let mut y = vec![0.0f32; h * w];
            let mut z = vec![0.0f32; h * w];
            for r in 0..h {
                for c in 0..w {
                    let i = r * w + c;
                    x[i] = 10.0 + (c as f32) * 10.0;
                    y[i] = 10.0 + (r as f32) * 10.0;
                    z[i] = 200.0 + sign * (r as f32) * 10.0;
                }
            }
            TifxyzGrid::from_xyz(h, w, x, y, z)
        };
        let g_up = make_z_slope(-1.0);
        let m_up = build_trimesh(&g_up);
        let (mut u_up, mut v_up) = initial_grid_uv(&m_up);
        let (deg_up, _) = align_uv_to_scroll_z(&m_up, &mut u_up, &mut v_up);
        assert!((deg_up.abs() - 180.0).abs() < 1e-6, "Upward +Z slope rotates 180 deg when --align-z enabled, got {}", deg_up);

        let g_dn = make_z_slope(1.0);
        let m_dn = build_trimesh(&g_dn);
        let (mut u_dn, mut v_dn) = initial_grid_uv(&m_dn);
        let (deg_dn, _) = align_uv_to_scroll_z(&m_dn, &mut u_dn, &mut v_dn);
        assert!(deg_dn.abs() < 1e-6, "Downward +Z slope rotates 0 deg, got {}", deg_dn);

        // Constant Z -> 0 deg
        let g_const = make_z_slope(0.0);
        let m_const = build_trimesh(&g_const);
        let (mut u_c, mut v_c) = initial_grid_uv(&m_const);
        let (deg_c, _) = align_uv_to_scroll_z(&m_const, &mut u_c, &mut v_c);
        assert_eq!(deg_c, 0.0);

        // 2. Analytic sharp crease: verify Pass 0.5 + Pass 2 keeps 0 flips, fixes collapsed chord,
        //    retains >= 90% of cells, and reproduces exact bit-identical f32 coords from FCR1 (1-w0-w1)!
        let (h, w) = (24usize, 24usize);
        let mut x = vec![0.0f32; h * w];
        let mut y = vec![0.0f32; h * w];
        let mut z = vec![0.0f32; h * w];
        for r in 0..h {
            for c in 0..w {
                let i = r * w + c;
                let s = (c as f64) * 10.0;
                // 170-degree sharp ridge along c = 11
                let (px, pz) = if c <= 11 {
                    (100.0 + s, 50.0)
                } else {
                    let d = (c - 11) as f64 * 10.0;
                    (100.0 + 110.0 - d * 0.985, 50.0 + d * 0.172)
                };
                x[i] = px as f32;
                y[i] = (10.0 + (r as f64) * 10.0) as f32;
                z[i] = pz as f32;
            }
        }
        let g_cr = TifxyzGrid::from_xyz(h, w, x, y, z);
        let cfg = SlimConfig { mode: SolverMode::SingleScaleSlim, max_iters: 15, num_threads: 1, ..SlimConfig::default() };
        let out = flatten_grid_with_options(&g_cr, &cfg, None, None, false, false).unwrap();
        let mut ux = out.ux;
        let mut uy = out.uy;
        let step = out.fine_mesh.step_vx;
        snap_uv_deterministic(&mut ux, &mut uy, step);
        let orig_min_x = ux.iter().copied().fold(f64::INFINITY, f64::min);
        let orig_min_y = uy.iter().copied().fold(f64::INFINITY, f64::min);
        // Shift phase by 0.5 cells relative to preserved anchor so output sample straddles the hairpin crease
        for u in ux.iter_mut() { *u += 0.5 * step; }
        let anc = Some([orig_min_x, orig_min_y]);
        // First verify unrefined baseline actually suffers severe crease collapse / drops
        let (og_base, rep_base, _) = rasterize_flattened_tifxyz_with_options(
            &g_cr, &out.fine_mesh, &ux, &uy, step, 0.0,
            RasterOptions { crease_opt: false, chord_guard: false, lattice_anchor: anc },
        ).unwrap();
        let om_base = build_trimesh_with_step(&og_base, Some(step));
        let (bux, buy) = initial_grid_uv(&om_base);
        let gs_base = compute_distortion(&om_base, &bux, &buy);
        // Now run full v0.3.20 Pass 0.5 + Pass 2
        let (og, rep, cr) = rasterize_flattened_tifxyz_with_options(
            &g_cr, &out.fine_mesh, &ux, &uy, step, 0.0,
            RasterOptions { crease_opt: true, chord_guard: true, lattice_anchor: anc },
        ).unwrap();
        assert_eq!(rep.source_chart_flipped_tris, 0);
        assert_eq!(rep.displaced_uv_inversions, 0);
        let om = build_trimesh_with_step(&og, Some(step));
        let (oux, ouy) = initial_grid_uv(&om);
        let gs = compute_distortion(&om, &oux, &ouy);
        assert_eq!(gs.flipped_tris, 0);
        assert!(gs_base.esd_area_mean > 2.20 && gs_base.esd_p99 > 5.0, "Baseline without crease opt/guard should suffer hairpin collapse, got mean={} p99={}", gs_base.esd_area_mean, gs_base.esd_p99);
        assert!(gs.esd_area_mean < 2.05 && gs.esd_p99 < 3.0 && gs.esd_area_mean < gs_base.esd_area_mean, "Crease refinement + guard should fix hairpin, got mean={} p99={}", gs.esd_area_mean, gs.esd_p99);
        assert!(rep.chord_guard_dropped_faces > 0, "Pass 2 collapsed-chord guard should catch 170-deg hairpin faces");
        assert!(rep.valid_cells * 100 >= rep_base.valid_cells * 90, "Should retain >= 90% of cells ({} vs {})", rep.valid_cells, rep_base.valid_cells);
        // Also verify Pass 0.5 actively snaps interior ridge cells on a 110-deg sharp crease (with 0 chord-guard drops!)
        let mut x2 = vec![0.0f32; h * w];
        let mut y2 = vec![0.0f32; h * w];
        let mut z2 = vec![0.0f32; h * w];
        for r in 0..h {
            for c in 0..w {
                let i = r * w + c;
                let s = (c as f64) * 10.0;
                let (px, pz) = if c <= 11 {
                    (100.0 + s, 50.0)
                } else {
                    let d = (c - 11) as f64 * 10.0;
                    // 145-deg ridge: E_SD ~ 6.6 > 3.5 seed so Pass 0.5 actively snaps interior ridge cells
                    (100.0 + 110.0 - d * 0.819, 50.0 + d * 0.574)
                };
                x2[i] = px as f32;
                y2[i] = (10.0 + (r as f64) * 10.0) as f32;
                z2[i] = pz as f32;
            }
        }
        let g_cr2 = TifxyzGrid::from_xyz(h, w, x2, y2, z2);
        let out2 = flatten_grid_with_options(&g_cr2, &cfg, None, None, false, false).unwrap();
        let (mut ux2, mut uy2) = (out2.ux, out2.uy);
        let step2 = out2.fine_mesh.step_vx;
        snap_uv_deterministic(&mut ux2, &mut uy2, step2);
        let anc2 = Some([
            ux2.iter().copied().fold(f64::INFINITY, f64::min),
            uy2.iter().copied().fold(f64::INFINITY, f64::min),
        ]);
        for u in ux2.iter_mut() { *u += 0.5 * step2; }
        let (_, rep2, _) = rasterize_flattened_tifxyz_with_options(
            &g_cr2, &out2.fine_mesh, &ux2, &uy2, step2, 0.0,
            RasterOptions { crease_opt: true, chord_guard: true, lattice_anchor: anc2 },
        ).unwrap();
        assert!(rep2.crease_opt_moved_cells > 0, "Pass 0.5 should actively snap interior ridge cells on 145-deg fold");

        // Also verify wholly-enclosed 1-vertex hole on 129x129 plane at coarse --step 64 is rejected by Pass 2!
        let (hh, ww) = (129usize, 129usize);
        let mut xh = vec![0.0f32; hh * ww];
        let mut yh = vec![0.0f32; hh * ww];
        let mut zh = vec![50.0f32; hh * ww];
        for r in 0..hh {
            for c in 0..ww {
                let i = r * ww + c;
                if r == 2 && c == 5 {
                    xh[i] = -1.0; yh[i] = -1.0; zh[i] = -1.0;
                } else {
                    xh[i] = c as f32;
                    yh[i] = r as f32;
                }
            }
        }
        let gh = TifxyzGrid::from_xyz(hh, ww, xh, yh, zh);
        let mh = build_trimesh_with_step(&gh, Some(1.0));
        let (uh, vh) = initial_grid_uv(&mh);
        let (ogh, _, _) = rasterize_flattened_tifxyz_with_options(
            &gh, &mh, &uh, &vh, 64.0, 0.0, RasterOptions::default(),
        ).unwrap();
        assert!(ogh.valid.iter().filter(|&&b| b).count() < 9, "Coarse --step 64 must NOT bridge enclosed missing vertex (2,5)!");
        // Verify bit-exact FCR1 (w0, w1, 1-w0-w1) -> f32 coordinate replay on EVERY valid cell!
        for idx in 0..(og.height * og.width) {
            if !og.valid[idx] { continue; }
            let t = cr.winner_tri[idx] as usize;
            let tri = out.fine_mesh.tris[t];
            let (w0, w1) = (cr.w0[idx], cr.w1[idx]);
            let w2 = 1.0 - w0 - w1;
            let p0 = out.fine_mesh.pos3d[tri[0] as usize];
            let p1 = out.fine_mesh.pos3d[tri[1] as usize];
            let p2 = out.fine_mesh.pos3d[tri[2] as usize];
            let rx = (w0 * p0[0] + w1 * p1[0] + w2 * p2[0]) as f32;
            let ry = (w0 * p0[1] + w1 * p1[1] + w2 * p2[1]) as f32;
            let rz = (w0 * p0[2] + w1 * p1[2] + w2 * p2[2]) as f32;
            assert_eq!(og.x[idx].to_bits(), rx.to_bits());
            assert_eq!(og.y[idx].to_bits(), ry.to_bits());
            assert_eq!(og.z[idx].to_bits(), rz.to_bits());
        }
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
        assert!(rasterize_flattened_tifxyz_with_options(&g, &m, &ux, &uy, 0.0, 0.0, RasterOptions::default()).is_err());
        assert!(rasterize_flattened_tifxyz_with_options(&g, &m, &ux, &uy, -5.0, 0.0, RasterOptions::default()).is_err());
        assert!(rasterize_flattened_tifxyz_with_options(&g, &m, &ux, &uy, 100000.0, 0.0, RasterOptions::default()).is_err());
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
        assert!(read_f32_tiff(&dir.join("mask.tif")).is_err());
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
        let (h, w, out) = read_f32_tiff(&path).unwrap();
        assert_eq!((h, w), (2, 2));
        assert_eq!(out, vals);
        let _ = std::fs::remove_file(&path);
    }
}
