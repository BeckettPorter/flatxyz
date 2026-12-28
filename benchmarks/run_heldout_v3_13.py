"""Reproducible benchmark replay & table-printer suite for flatxyz v0.3.13.

Zero hardcoded private paths, zero non-public dependencies:
- Offline `--print-table` renders the preserved frozen v0.3.1 blind results (or replay JSON) without network calls.
- Full replay runs target the 8 pinned Qualzz20/ATLAS-15k scrolls from `benchmarks/manifests/`
  (note: all 28 ATLAS-15k scrolls were evaluated in prior runs, so full v0.3.13 reruns are
  reproducibility replays and write strictly to versioned `v3_13` paths/figures without modifying
  the archived `docs/figures/*_v3_1.png` or `heldout_flatxyz_v3_1_results.json`).
- Pins every child process (Rust and isolated-subprocess SciPy) to <= 4 logical CPU cores via OS
  kernel cpu_affinity BEFORE resuming execution (Windows CREATE_SUSPENDED; POSIX preexec_fn
  sched_setaffinity when available). Sampled ~4 ms polling accumulates nonzero-CPU thread IDs
  across the process lifetime, invalidates mid-run AccessDenied and live-child empty thread lists
  (while treating an empty read after immediate child exit as normal termination), and requires
  positive final cumulative process CPU time and at least one nonzero-CPU thread across the whole
  observation (individual brief idle polls between active samples are permitted).
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "4"

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import psutil
import pyarrow.parquet as pq
import requests
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flatxyz_py.cli import default_binary_path, load_tifxyz_arrays, write_fxyz_bin
from flatxyz_py.ref_scipy_slim import (
    extract_trimesh_from_grid,
    measure_mesh_esd_independent,
    measure_post_f32_surface_distance,
    measure_tifxyz_esd_independent,
    rasterize_uv_python,
    read_uv_export_bin,
    scipy_slim_reference,
    verify_corresp_orientation_and_union_coverage,
    verify_multilevel_init_uv,
    verify_vc_reader_tifxyz_conformance,
    write_init_uv_bin,
)
from flatxyz_py.verdict import evaluate_v030_verdict

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
PHERC1667_W036_ORIGIN = (
    "PHerc1667/segments/20260119120000-w036_2026011912_flatboi/"
    "mesh/20260119120000-on-20231107190228-3.24um.tifxyz/"
)
V031_UNTOUCHED_SCROLL_ORDER = [
    "PHerc0175B", "PHerc0268", "PHerc0483A", "PHerc0483B",
    "PHerc0490A", "PHerc0490B", "PHerc0846B", "PHerc1451",
]
SOLVER_DEFAULTS = dict(iters=20, pcg_iters=80, pcg_tol=5e-2, rel_tol=1e-3, threads=4, levels=4)


def http_get(url: str, tries: int = 4) -> bytes | None:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "flatxyz-bench/0.3.13"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))
    return None


class HttpRangeFile(io.RawIOBase):
    """Buffered-friendly HTTP Range file with bounded 4-attempt retries."""

    def __init__(self, url: str, session: requests.Session):
        self.url = url
        self.session = session
        last_exc: Exception | None = None
        for k in range(4):
            try:
                r = session.head(url, allow_redirects=True, timeout=(15, 30))
                r.raise_for_status()
                self.final_url = r.url
                self.size = int(r.headers["Content-Length"])
                self.pos = 0
                return
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * (k + 1))
        raise RuntimeError(f"HEAD failed after 4 retries on {url}: {last_exc}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        n = len(b)
        if self.pos >= self.size or n == 0:
            return 0
        end = min(self.pos + n - 1, self.size - 1)
        last_exc: Exception | None = None
        for k in range(4):
            try:
                r = self.session.get(
                    self.final_url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=(15, 45),
                )
                r.raise_for_status()
                data = r.content
                b[: len(data)] = data
                self.pos += len(data)
                return len(data)
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * (k + 1))
        raise RuntimeError(f"Range GET failed after 4 retries on {self.url}: {last_exc}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_geometry_digest(pos3d: np.ndarray, tris: np.ndarray) -> str:
    """SHA-256 of little-endian float64 pos3d + little-endian uint32 lexicographically row-sorted oriented tris."""
    p64 = np.ascontiguousarray(pos3d, dtype="<f8")
    t32 = np.ascontiguousarray(tris, dtype="<u4")
    if len(t32) > 0:
        order = np.lexsort((t32[:, 2], t32[:, 1], t32[:, 0]))
        t32 = np.ascontiguousarray(t32[order], dtype="<u4")
    h = hashlib.sha256()
    h.update(struct.pack("<II", len(p64), len(t32)))
    h.update(p64.tobytes())
    h.update(t32.tobytes())
    return h.hexdigest()


def _launch_with_preexec_4core_affinity(
    cmd: list[str],
    env: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[str], int | None]:
    """Launch child process with <= 4 logical core OS cpu_affinity applied BEFORE execution
    (Windows: CREATE_SUSPENDED + cpu_affinity + ResumeThread; POSIX: preexec_fn sched_setaffinity
    when supported) and return (proc, verified_affinity_cores).
    """
    if os.name == "nt":
        CREATE_SUSPENDED = 0x00000004
        THREAD_SUSPEND_RESUME = 0x0002
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=env, creationflags=CREATE_SUSPENDED,
        )
        ps = psutil.Process(proc.pid)
        cur_aff = ps.cpu_affinity()
        ps.cpu_affinity(cur_aff[:4] if len(cur_aff) > 4 else cur_aff)
        verified_aff = len(ps.cpu_affinity())
        for th in ps.threads():
            h_th = kernel32.OpenThread(THREAD_SUSPEND_RESUME, False, th.id)
            if h_th:
                kernel32.ResumeThread(h_th)
                kernel32.CloseHandle(h_th)
        return proc, verified_aff

    preexec = None
    if hasattr(os, "sched_setaffinity") and hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))[:4]
        def _set_aff() -> None:
            os.sched_setaffinity(0, allowed)
        preexec = _set_aff
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=env, preexec_fn=preexec,
    )
    verified_aff: int | None = None
    try:
        ps = psutil.Process(proc.pid)
        if preexec is None and hasattr(ps, "cpu_affinity"):
            cur_aff = ps.cpu_affinity()
            ps.cpu_affinity(cur_aff[:4] if len(cur_aff) > 4 else cur_aff)
        if hasattr(ps, "cpu_affinity"):
            verified_aff = len(ps.cpu_affinity())
    except (psutil.NoSuchProcess, psutil.AccessDenied, AttributeError):
        verified_aff = None
    return proc, verified_aff


def _monitor_process_telemetry(
    proc: subprocess.Popen[str],
    verified_aff: int | None,
) -> dict[str, Any]:
    """Monitor child subprocess at ~4 ms intervals for peak RSS, sampled OS threads, sampled
    nonzero-CPU threads (user+system > 0.0 s), and sampled process CPU concurrency.
    Fail-closed: only counts complete successful polls (memory_info + cpu_times + non-empty threads)
    and NEVER fabricates counts when polling fails or observes zero CPU activity.
    """
    peak_rss = 0
    max_os_threads = 0
    nonzero_tids: set[int] = set()
    successful_polls = 0
    last_proc_cpu_s = 0.0
    access_denied = False
    empty_thread_poll = False
    process_lost_while_running = False
    t_mon_start = time.perf_counter()
    try:
        ps = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                mi = ps.memory_info()
                ct = ps.cpu_times()
                t_list = ps.threads()
            except psutil.AccessDenied:
                access_denied = True
                break
            except psutil.NoSuchProcess:
                if proc.poll() is None:
                    process_lost_while_running = True
                break
            if not t_list:
                if proc.poll() is None:
                    empty_thread_poll = True
                break
            successful_polls += 1
            rss = getattr(mi, "peak_wset", mi.rss)
            if rss > peak_rss:
                peak_rss = rss
            last_proc_cpu_s = float(ct.user) + float(ct.system)
            if len(t_list) > max_os_threads:
                max_os_threads = len(t_list)
            for th in t_list:
                if float(th.user_time) + float(th.system_time) > 0.0:
                    nonzero_tids.add(int(th.id))
            time.sleep(0.004)
    except psutil.AccessDenied:
        access_denied = True
    except psutil.NoSuchProcess:
        if proc.poll() is None:
            process_lost_while_running = True
    mon_wall_s = max(time.perf_counter() - t_mon_start, 1e-6)

    aff_ok = isinstance(verified_aff, int) and not isinstance(verified_aff, bool) and verified_aff > 0
    aff_out = int(verified_aff) if aff_ok else None
    reasons: list[str] = []
    if access_denied:
        reasons.append("access_denied_during_poll")
    if empty_thread_poll:
        reasons.append("empty_thread_list_during_poll")
    if process_lost_while_running:
        reasons.append("process_handle_lost_while_running")
    if successful_polls == 0:
        reasons.append("no_successful_poll")
    if not aff_ok:
        reasons.append("missing_or_invalid_affinity")
    if successful_polls > 0 and len(nonzero_tids) == 0:
        reasons.append("zero_nonzero_cpu_threads_observed")
    if successful_polls > 0 and (not math.isfinite(last_proc_cpu_s) or last_proc_cpu_s <= 0.0):
        reasons.append("zero_or_invalid_cpu_time_observed")

    obs_valid = (len(reasons) == 0)
    nz_out = int(len(nonzero_tids)) if (obs_valid and len(nonzero_tids) > 0) else None
    cpu_out = float(last_proc_cpu_s) if (obs_valid and math.isfinite(last_proc_cpu_s) and last_proc_cpu_s > 0.0) else None
    avg_out = float(cpu_out / mon_wall_s) if (obs_valid and cpu_out is not None) else None

    return {
        "peak_rss_mib": peak_rss / (1024.0 * 1024.0),
        "max_observed_threads": int(max_os_threads) if successful_polls > 0 else None,
        "nonzero_cpu_threads": nz_out,
        "verified_cpu_affinity_cores": aff_out,
        "process_cpu_time_s": cpu_out,
        "avg_concurrent_cpu_cores": avg_out,
        "telemetry_polls": int(successful_polls),
        "observation_valid": bool(obs_valid),
        "failure_reason": ";".join(reasons) if reasons else None,
    }


def _is_strict_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_strict_pos_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0


def _aggregate_telemetry(
    samples: list[tuple[dict[str, Any] | None, dict[str, Any]]],
    require_pcw: bool = True,
) -> dict[str, Any]:
    """Fail-closed per-sample validation and aggregation across all subprocesses in a workload.
    Validates EVERY individual sample before computing maxima so a compliant peer can NEVER mask
    a missing, zero, boolean, negative, NaN, or failed-poll sibling. Emits only strict JSON values
    (None instead of NaN) plus a compact per-call observation ledger (`telemetry_calls`).
    """
    if not samples:
        return {
            "telemetry_valid": False,
            "peak_compute_workers": None,
            "verified_cpu_affinity_cores": None,
            "nonzero_cpu_threads": None,
            "max_observed_threads": None,
            "max_avg_concurrent_cpu_cores": None,
            "telemetry_calls": [],
        }

    pcw_vals: list[int] = []
    aff_vals: list[int] = []
    nz_vals: list[int] = []
    max_thr_vals: list[int] = []
    avg_cpu_vals: list[float] = []
    pcw_bad = False
    aff_bad = False
    nz_bad = False
    max_thr_bad = False
    avg_bad = False
    any_invalid_sample = False
    calls_ledger: list[dict[str, Any]] = []

    for rep, tel in samples:
        polls = tel.get("telemetry_polls")
        polls_ok = _is_strict_pos_int(polls)
        has_failure_reason = tel.get("failure_reason") is not None
        obs_ok = (tel.get("observation_valid") is True) and polls_ok and (not has_failure_reason)

        raw_pcw = rep.get("peak_compute_workers") if isinstance(rep, dict) else None
        raw_aff = tel.get("verified_cpu_affinity_cores")
        raw_nz = tel.get("nonzero_cpu_threads")
        raw_mt = tel.get("max_observed_threads")
        raw_avg = tel.get("avg_concurrent_cpu_cores")

        c_pcw = int(raw_pcw) if _is_strict_pos_int(raw_pcw) else None
        c_aff = int(raw_aff) if _is_strict_pos_int(raw_aff) else None
        c_nz = int(raw_nz) if _is_strict_pos_int(raw_nz) else None
        c_mt = int(raw_mt) if _is_strict_pos_int(raw_mt) else None
        c_avg = float(raw_avg) if _is_strict_pos_finite(raw_avg) else None

        sample_ok = (
            obs_ok
            and (not require_pcw or c_pcw is not None)
            and c_aff is not None
            and c_nz is not None
            and c_avg is not None
        )
        if not sample_ok:
            any_invalid_sample = True

        if require_pcw:
            if not sample_ok or c_pcw is None:
                pcw_bad = True
            else:
                pcw_vals.append(c_pcw)
        if not sample_ok or c_aff is None:
            aff_bad = True
        else:
            aff_vals.append(c_aff)
        if not sample_ok or c_nz is None:
            nz_bad = True
        else:
            nz_vals.append(c_nz)
        if not sample_ok or c_mt is None:
            max_thr_bad = True
        else:
            max_thr_vals.append(c_mt)
        if not sample_ok or c_avg is None:
            avg_bad = True
        else:
            avg_cpu_vals.append(c_avg)

        call_reasons: list[str] = []
        if has_failure_reason:
            call_reasons.append(str(tel["failure_reason"]))
        if not polls_ok:
            call_reasons.append("invalid_polls")
        if tel.get("observation_valid") is not True and not has_failure_reason:
            call_reasons.append("observation_invalid")
        if require_pcw and c_pcw is None:
            call_reasons.append("invalid_peak_compute_workers")
        if c_aff is None:
            call_reasons.append("invalid_affinity")
        if c_nz is None:
            call_reasons.append("invalid_nonzero_cpu_threads")
        if c_avg is None:
            call_reasons.append("invalid_avg_concurrent_cpu_cores")

        cap_ok = bool(
            sample_ok
            and (not require_pcw or (c_pcw is not None and 1 <= c_pcw <= 4))
            and (c_aff is not None and 1 <= c_aff <= 4)
            and (c_nz is not None and 1 <= c_nz <= 4)
            and (c_avg is not None and 0.0 < c_avg <= 4.05)
        )

        calls_ledger.append({
            "telemetry_polls": int(polls) if isinstance(polls, int) and not isinstance(polls, bool) else 0,
            "observation_valid": bool(sample_ok),
            "cap_compliant": cap_ok,
            "peak_compute_workers": c_pcw if require_pcw else None,
            "verified_cpu_affinity_cores": c_aff,
            "nonzero_cpu_threads": c_nz if obs_ok else None,
            "avg_concurrent_cpu_cores": c_avg if obs_ok else None,
            "failure_reason": (";".join(dict.fromkeys(call_reasons)) or "invalid_sample") if not sample_ok else None,
        })

    agg_pcw = None if (not require_pcw or pcw_bad or not pcw_vals) else max(pcw_vals)
    agg_aff = None if (aff_bad or not aff_vals) else max(aff_vals)
    agg_nz = None if (nz_bad or not nz_vals) else max(nz_vals)
    agg_mt = None if (max_thr_bad or not max_thr_vals) else max(max_thr_vals)
    agg_avg = None if (avg_bad or not avg_cpu_vals) else float(max(avg_cpu_vals))

    within_caps = (
        (not any_invalid_sample)
        and (not require_pcw or (agg_pcw is not None and 1 <= agg_pcw <= 4))
        and (agg_aff is not None and 1 <= agg_aff <= 4)
        and (agg_nz is not None and 1 <= agg_nz <= 4)
        and (agg_avg is not None and 0.0 < agg_avg <= 4.05)
    )
    return {
        "telemetry_valid": bool(within_caps),
        "peak_compute_workers": agg_pcw,
        "verified_cpu_affinity_cores": agg_aff,
        "nonzero_cpu_threads": agg_nz,
        "max_observed_threads": agg_mt,
        "max_avg_concurrent_cpu_cores": agg_avg,
        "telemetry_calls": calls_ledger,
    }


def run_rust_with_telemetry(exe: Path, args: list[str]) -> tuple[dict[str, Any], float, dict[str, Any]]:
    t0 = time.perf_counter()
    proc, aff = _launch_with_preexec_4core_affinity([str(exe)] + args)
    tel = _monitor_process_telemetry(proc, aff)
    out, err = proc.communicate()
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"flatxyz failed (rc={proc.returncode}): {err.strip()}")
    parsed = json.loads(out.strip().splitlines()[-1])
    # Recompute avg_concurrent_cpu_cores over full measured process wall_s ONLY when valid observations exist
    if tel["observation_valid"] and tel["process_cpu_time_s"] is not None:
        tel["avg_concurrent_cpu_cores"] = float(tel["process_cpu_time_s"] / max(wall_s, 1e-6))
    return parsed, wall_s, tel


def run_scipy_isolated(
    fxyz_path: Path,
    max_iters: int = 20,
    rel_tol: float = 1e-3,
    rasterize_grid: bool = False,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Run scipy_slim_reference inside an isolated child Python subprocess with pre-execution
    <= 4 core OS affinity, threadpoolctl runtime pool audit, and solve-bracketed CPU concurrency.
    """
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "4"
    cmd = [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--scipy-worker", str(fxyz_path),
        "--scipy-max-iters", str(max_iters),
        "--scipy-rel-tol", str(rel_tol),
    ]
    if rasterize_grid:
        cmd.append("--scipy-rasterize")
    t0 = time.perf_counter()
    proc, aff = _launch_with_preexec_4core_affinity(cmd, env=env)
    tel = _monitor_process_telemetry(proc, aff)
    out, err = proc.communicate()
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"scipy worker failed (rc={proc.returncode}): {err.strip()}")
    parsed = json.loads(out.strip().splitlines()[-1])
    return parsed, wall_s, tel


def _scipy_worker_main(fxyz_path: Path, max_iters: int, rel_tol: float, rasterize_grid: bool) -> int:
    import threadpoolctl

    ps_self = psutil.Process()
    cur_aff = ps_self.cpu_affinity()
    if len(cur_aff) > 4:
        ps_self.cpu_affinity(cur_aff[:4])
    verified_aff = len(ps_self.cpu_affinity())

    raw = fxyz_path.read_bytes()
    h, w = struct.unpack_from("<II", raw, 4)
    n = h * w
    x = np.frombuffer(raw, dtype="<f4", count=n, offset=12).reshape(h, w).copy()
    y = np.frombuffer(raw, dtype="<f4", count=n, offset=12 + n * 4).reshape(h, w).copy()
    z = np.frombuffer(raw, dtype="<f4", count=n, offset=12 + n * 8).reshape(h, w).copy()

    pools_raw = threadpoolctl.threadpool_info()
    pools = [
        {
            "user_api": p.get("user_api"),
            "internal_api": p.get("internal_api"),
            "num_threads": p.get("num_threads"),
            "prefix": p.get("prefix"),
            "version": p.get("version"),
            "threading_layer": p.get("threading_layer"),
        }
        for p in pools_raw
    ]
    # Fail-closed: require non-empty pools, at least one genuine user_api=='blas' pool,
    # and valid positive int num_threads on EVERY pool (NEVER accept OpenMP-only or fabricate 1!)
    blas_pools = [p for p in pools if p.get("user_api") == "blas"]
    if not pools or not blas_pools or any(not _is_strict_pos_int(p.get("num_threads")) for p in pools):
        blas_max: int | None = None
    else:
        blas_max = max(int(p["num_threads"]) for p in blas_pools)

    # Bracket CPU time STRICTLY around the solve call (rasterization runs AFTER ct1!)
    ct0 = ps_self.cpu_times()
    t_solve_0 = time.perf_counter()
    res = scipy_slim_reference(x, y, z, max_iters=max_iters, rel_tol=rel_tol, rasterize_grid=False)
    t_solve_wall = max(time.perf_counter() - t_solve_0, 1e-9)
    ct1 = ps_self.cpu_times()
    solve_cpu_s = (float(ct1.user) - float(ct0.user)) + (float(ct1.system) - float(ct0.system))
    avg_solve_cores = float(solve_cpu_s / t_solve_wall) if (math.isfinite(solve_cpu_s) and solve_cpu_s > 0.0) else None

    grid_stats = None
    if rasterize_grid:
        m = extract_trimesh_from_grid(x, y, z)
        ox, oy, oz = rasterize_uv_python(m["pos3d"], m["tris"], res["ux"], res["uy"], res["step_vx"])
        grid_stats = measure_tifxyz_esd_independent(ox, oy, oz, declared_step=res["step_vx"])

    out = {
        "init_esd_mean": res["init_esd_mean"],
        "final_stats": res["final_stats"],
        "final_esd_mean": res["final_esd_mean"],
        "flipped_tris": res["flipped_tris"],
        "num_tris": res["num_tris"],
        "step_vx": res["step_vx"],
        "iters": res["iters"],
        "elapsed_s": res["elapsed_s"],
        "grid_stats": grid_stats,
        "threadpool_info": pools,
        "scipy_blas_max_threads": blas_max,
        "verified_cpu_affinity_cores": verified_aff,
        "solve_cpu_time_s": solve_cpu_s if (math.isfinite(solve_cpu_s) and solve_cpu_s > 0.0) else None,
        "avg_concurrent_cpu_cores": avg_solve_cores,
    }
    print(json.dumps(out, allow_nan=False))
    return 0


def download_s3_tifxyz(origin_prefix: str, dst: Path) -> bool:
    base = origin_prefix.strip("/")
    req = ["x.tif", "y.tif", "z.tif", "meta.json"]
    if all((dst / fn).exists() for fn in req):
        return True
    dst.mkdir(parents=True, exist_ok=True)
    for fn in req:
        raw = http_get(f"{S3_BASE}/{base}/{fn}")
        if raw is None:
            return False
        (dst / fn).write_bytes(raw)
    raw_m = http_get(f"{S3_BASE}/{base}/mask.tif")
    if raw_m is not None:
        (dst / "mask.tif").write_bytes(raw_m)
    return True


def write_lossless_atlas_tifxyz(
    dst: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    seg_id: str,
    scroll: str,
    scan: str,
    voxel_um: float,
    area_cm2: float,
    atlas_rev: str,
    step_vx: float,
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    xf = np.asarray(x, dtype=np.float32)
    yf = np.asarray(y, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)
    v = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(zf) & (xf >= 0) & (yf >= 0) & (zf >= 0)
    xo = np.where(v, xf, -1.0).astype(np.float32)
    yo = np.where(v, yf, -1.0).astype(np.float32)
    zo = np.where(v, zf, -1.0).astype(np.float32)
    mask = np.where(v, 255, 0).astype(np.uint8)
    Image.fromarray(xo, mode="F").save(dst / "x.tif")
    Image.fromarray(yo, mode="F").save(dst / "y.tif")
    Image.fromarray(zo, mode="F").save(dst / "z.tif")
    Image.fromarray(mask, mode="L").save(dst / "mask.tif")
    scale = 1.0 / float(step_vx)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": seg_id,
        "scale": [scale, scale],
        "bbox": [
            [float(xo[v].min()), float(yo[v].min()), float(zo[v].min())],
            [float(xo[v].max()), float(yo[v].max()), float(zo[v].max())],
        ],
        "scroll": scroll,
        "scan": scan,
        "voxel_um": float(voxel_um),
        "area_cm2": float(area_cm2),
        "source_dataset": "Qualzz20/ATLAS-15k",
        "atlas15k_revision": atlas_rev,
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def hash_input_dir(in_dir: Path) -> dict[str, str]:
    out = {}
    for fn in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
        p = in_dir / fn
        if p.exists():
            out[fn] = sha256_file(p)
    return out


def select_blind_segments_v031(
    snapshot: dict[str, Any],
    shard_map_doc: dict[str, Any],
    data_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic selection of 12 pinned replay segments across the 8 ATLAS-15k scrolls from the
    frozen v0.3.1 manifest (Pass 1: 1 per scroll across all 8; Pass 2: 1 additional per scroll in
    fixed order until total == 12). Processes one Arrow row group at a time without expanding x/y/z
    via to_pydict() to keep RAM lean (< 300 MiB).
    """
    import gc

    print("=== Step 1: Selecting 12 Pinned Replay Segments Across 8 ATLAS-15k Scrolls ===", flush=True)
    sess = requests.Session()
    sess.headers["User-Agent"] = "flatxyz-bench/0.3.13"
    urls = snapshot["atlas15k_pinned_urls"]
    atlas_rev = snapshot["atlas15k_revision"]
    rg_map = shard_map_doc["shard_row_groups"]

    # Group scrolls by their first mapped (shard, rg) so each row group is streamed once and freed immediately
    by_rg: dict[tuple[int, int], list[str]] = {}
    rg_order: list[tuple[int, int]] = []
    per_scroll_qualifying: dict[str, list[dict[str, Any]]] = {}
    rejections: list[dict[str, Any]] = []

    for scroll in V031_UNTOUCHED_SCROLL_ORDER:
        entries = rg_map.get(scroll) or []
        if not entries:
            rejections.append({"scroll": scroll, "seg_id": None, "reason": "no_mapped_row_group"})
            per_scroll_qualifying[scroll] = []
            continue
        key = (int(entries[0]["shard"]), int(entries[0]["row_group"]))
        if key not in by_rg:
            by_rg[key] = []
            rg_order.append(key)
        by_rg[key].append(scroll)

    for shard_idx, rg_idx in rg_order:
        scrolls_here = by_rg[(shard_idx, rg_idx)]
        url = urls[shard_idx]
        print(f"  Streaming shard {shard_idx} rg {rg_idx} for {', '.join(scrolls_here)}...", flush=True)
        hf = io.BufferedReader(HttpRangeFile(url, sess), buffer_size=4 << 20)
        pf = pq.ParquetFile(hf)
        tbl = pf.read_row_group(rg_idx, columns=["id", "scroll", "scan", "voxel_um", "area_cm2", "x", "y", "z"])

        ids_col = tbl["id"].to_pylist()
        sc_col = tbl["scroll"].to_pylist()
        scan_col = tbl["scan"].to_pylist()
        vox_col = tbl["voxel_um"].to_pylist()
        area_col = tbl["area_cm2"].to_pylist()
        x_col = tbl["x"]
        y_col = tbl["y"]
        z_col = tbl["z"]

        for scroll in scrolls_here:
            rows = [(str(ids_col[i]).encode("utf-8"), i) for i in range(len(ids_col)) if sc_col[i] == scroll]
            rows.sort(key=lambda t: (t[0], t[1]))
            picked_for_scroll: list[dict[str, Any]] = []
            for _, i in rows:
                if len(picked_for_scroll) >= 2:
                    break
                sid = str(ids_col[i])
                area_cm2 = float(area_col[i]) if area_col[i] is not None else 0.0
                if not (math.isfinite(area_cm2) and area_cm2 > 0.0):
                    rejections.append({"scroll": scroll, "seg_id": sid, "reason": f"area_cm2={area_cm2}"})
                    continue
                x = np.asarray(x_col[i].as_py(), dtype=np.float32)
                y = np.asarray(y_col[i].as_py(), dtype=np.float32)
                z = np.asarray(z_col[i].as_py(), dtype=np.float32)
                st = measure_tifxyz_esd_independent(x, y, z)
                ok = (
                    st["num_complete_quads"] >= 10000
                    and st["flipped_tris"] == 0
                    and math.isfinite(st["esd_area_mean"])
                    and st["esd_area_mean"] > 2.01
                )
                if not ok:
                    rejections.append({
                        "scroll": scroll, "seg_id": sid,
                        "reason": f"failed_filter(quads={st['num_complete_quads']},flips={st['flipped_tris']},esd={st['esd_area_mean']:.6f})",
                    })
                    continue
                origin_uri = f"{url}#rg={rg_idx}&row={i}&id={sid}"
                tag = hashlib.sha256(origin_uri.encode("utf-8")).hexdigest()[:12]
                cache_dir = data_dir / "inputs" / f"{scroll}__{sid}__{tag}"
                scan = str(scan_col[i] or "")
                vox_um = float(vox_col[i]) if vox_col[i] is not None else float("nan")
                picked_for_scroll.append({
                    "scroll": scroll,
                    "seg_id": sid,
                    "origin_uri": origin_uri,
                    "cache_dir": cache_dir,
                    "x": x, "y": y, "z": z,
                    "scan": scan,
                    "voxel_um": vox_um,
                    "area_cm2": area_cm2,
                    "step_vx": float(st["step_vx"]),
                    "quads": int(st["num_complete_quads"]),
                    "tris": int(st["num_tris"]),
                    "esd": float(st["esd_area_mean"]),
                })
            per_scroll_qualifying[scroll] = picked_for_scroll
            print(f"    {scroll:10s}: qualified {len(picked_for_scroll)}/2 from {len(rows)} rows", flush=True)

        del x_col, y_col, z_col, tbl, pf, hf
        gc.collect()

    # Pass 1: 1 per scroll across all 8 untouched scrolls; Pass 2: 2nd per scroll in fixed order until 12
    chosen_raw: list[dict[str, Any]] = []
    for pass_idx in (0, 1):
        for scroll in V031_UNTOUCHED_SCROLL_ORDER:
            if len(chosen_raw) >= 12:
                break
            lst = per_scroll_qualifying.get(scroll) or []
            if len(lst) > pass_idx:
                chosen_raw.append(lst[pass_idx])

    selected: list[dict[str, Any]] = []
    for item in chosen_raw:
        cache_dir: Path = item["cache_dir"]
        write_lossless_atlas_tifxyz(
            cache_dir, item["x"], item["y"], item["z"],
            item["seg_id"], item["scroll"], item["scan"],
            item["voxel_um"], item["area_cm2"], atlas_rev, item["step_vx"],
        )
        scale = [1.0 / item["step_vx"], 1.0 / item["step_vx"]]
        rec = {
            "group": "B",
            "scroll": item["scroll"],
            "seg_id": item["seg_id"],
            "origin_uri": item["origin_uri"],
            "local_dir": str(cache_dir),
            "shape": list(item["x"].shape),
            "declared_scale": scale,
            "scan": item["scan"],
            "voxel_um": item["voxel_um"],
            "area_cm2": item["area_cm2"],
            "input_file_sha256": hash_input_dir(cache_dir),
        }
        selected.append(rec)
        print(
            f"  [SELECT {item['scroll']:10s}/{item['seg_id']}]: shape={item['x'].shape} "
            f"quads={item['quads']:,} tris={item['tris']:,} esd={item['esd']:.6f} vox={item['voxel_um']:.3f}um",
            flush=True,
        )

    return selected, rejections


def last_esd_at_budget(trace: list[dict[str, float]], budget_s: float) -> float | None:
    last_val = None
    for row in trace:
        if float(row["elapsed_s"]) <= budget_s:
            last_val = float(row["esd_area_mean"])
        else:
            break
    return last_val


def evaluate_blind_segment(
    exe: Path,
    seg: dict[str, Any],
    out_root: Path,
) -> dict[str, Any]:
    scroll = seg["scroll"]
    sid = seg["seg_id"]
    in_dir = Path(seg["local_dir"])
    x, y, z, meta = load_tifxyz_arrays(in_dir)
    declared_scale = meta.get("scale")

    in_uv_decl = measure_tifxyz_esd_independent(x, y, z, declared_scale=declared_scale)
    in_uv_med = measure_tifxyz_esd_independent(x, y, z)
    src_mesh = extract_trimesh_from_grid(
        x, y, z,
        step_u_override=(1.0 / float(declared_scale[0])) if declared_scale else None,
        step_v_override=(1.0 / float(declared_scale[1])) if declared_scale else None,
    )
    h, w = x.shape
    num_tris = int(in_uv_decl["num_tris"])
    init_esd = float(in_uv_decl["esd_area_mean"])
    eligible_ml = (max(h, w) > 64) and (min(h, w) > 16) and ((num_tris >= 100_000) or (init_esd >= 2.04))

    seg_out = out_root / f"{scroll}__{sid}"
    seg_out.mkdir(parents=True, exist_ok=True)
    stage_in = seg_out / "in_uncomp"
    stage_in.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x.astype(np.float32), mode="F").save(stage_in / "x.tif")
    Image.fromarray(y.astype(np.float32), mode="F").save(stage_in / "y.tif")
    Image.fromarray(z.astype(np.float32), mode="F").save(stage_in / "z.tif")
    if (in_dir / "meta.json").exists():
        (stage_in / "meta.json").write_bytes((in_dir / "meta.json").read_bytes())

    # Track ALL telemetry across EVERY Rust subprocess invoked for this segment (fail-closed!)
    tel_samples: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

    def _rec_tel(rep: dict[str, Any], tel: dict[str, Any]) -> None:
        tel_samples.append((rep, tel))

    # 1. Dedicated export pass (writes hslim tifxyz + FUV1/FCR1/traces for exact independent scoring)
    uv_paths = {m: seg_out / f"{m}.fuv1" for m in ("hslim", "slim", "arap")}
    fcr_h = seg_out / "hslim.fcr1"
    tr_h = seg_out / "hslim_trace.json"
    tr_s = seg_out / "slim_trace.json"
    hslim_dir = seg_out / "hslim"

    exp_rep: dict[str, dict[str, Any]] = {}
    for mode in ("hslim", "slim", "arap"):
        out_d = hslim_dir if mode == "hslim" else (seg_out / f"{mode}_exp")
        args = [
            str(stage_in), str(out_d), "--mode", mode,
            "--iters", str(SOLVER_DEFAULTS["iters"]),
            "--pcg-iters", str(SOLVER_DEFAULTS["pcg_iters"]),
            "--pcg-tol", str(SOLVER_DEFAULTS["pcg_tol"]),
            "--rel-tol", str(SOLVER_DEFAULTS["rel_tol"]),
            "--threads", str(SOLVER_DEFAULTS["threads"]),
            "--levels", str(SOLVER_DEFAULTS["levels"]),
            "--export-uv", str(uv_paths[mode]),
            "--overwrite",
        ]
        if mode != "hslim":
            args.append("--no-write-tifxyz")
        if mode == "hslim":
            args.extend(["--export-corresp", str(fcr_h), "--trace-json", str(tr_h)])
        elif mode == "slim":
            args.extend(["--trace-json", str(tr_s)])
        rep_e, _, tel_e = run_rust_with_telemetry(exe, args)
        _rec_tel(rep_e, tel_e)
        exp_rep[mode] = rep_e

    # Verify byte-identical FUV1 on single-level segments!
    sl_fuv_identical = (uv_paths["hslim"].read_bytes() == uv_paths["slim"].read_bytes()) if not eligible_ml else None

    # 2. Balanced interleaved paired timing passes:
    #    - 9 interleaved paired replicates for single-level (cancels shared-PC drift, tight median!)
    #    - 3 interleaved paired replicates for multi-level
    n_pair_reps = 3 if eligible_ml else 9
    runs: dict[str, dict[str, Any]] = {
        m: {"solve_s": [], "wall_s": [], "peak_rss_mib": [], "rep0": exp_rep[m]}
        for m in ("hslim", "slim", "arap")
    }
    for rep_i in range(n_pair_reps):
        pair_order = ("hslim", "slim") if (rep_i % 2 == 0) else ("slim", "hslim")
        for mode in pair_order:
            args = [
                str(stage_in), str(seg_out / f"{mode}_t"), "--mode", mode,
                "--iters", str(SOLVER_DEFAULTS["iters"]),
                "--pcg-iters", str(SOLVER_DEFAULTS["pcg_iters"]),
                "--pcg-tol", str(SOLVER_DEFAULTS["pcg_tol"]),
                "--rel-tol", str(SOLVER_DEFAULTS["rel_tol"]),
                "--threads", str(SOLVER_DEFAULTS["threads"]),
                "--levels", str(SOLVER_DEFAULTS["levels"]),
                "--no-write-tifxyz", "--overwrite",
            ]
            rep, ws, tel = run_rust_with_telemetry(exe, args)
            _rec_tel(rep, tel)
            runs[mode]["solve_s"].append(float(rep["solve_s"]))
            runs[mode]["wall_s"].append(float(ws))
            runs[mode]["peak_rss_mib"].append(float(tel["peak_rss_mib"]))
        if rep_i < 3:
            args = [
                str(stage_in), str(seg_out / "arap_t"), "--mode", "arap",
                "--iters", str(SOLVER_DEFAULTS["iters"]),
                "--pcg-iters", str(SOLVER_DEFAULTS["pcg_iters"]),
                "--pcg-tol", str(SOLVER_DEFAULTS["pcg_tol"]),
                "--rel-tol", str(SOLVER_DEFAULTS["rel_tol"]),
                "--threads", str(SOLVER_DEFAULTS["threads"]),
                "--levels", str(SOLVER_DEFAULTS["levels"]),
                "--no-write-tifxyz", "--overwrite",
            ]
            rep, ws, tel = run_rust_with_telemetry(exe, args)
            _rec_tel(rep, tel)
            runs["arap"]["solve_s"].append(float(rep["solve_s"]))
            runs["arap"]["wall_s"].append(float(ws))
            runs["arap"]["peak_rss_mib"].append(float(tel["peak_rss_mib"]))

    # Independent UV scores for all 3 methods
    ind_uv: dict[str, dict[str, Any]] = {}
    for mode in ("hslim", "slim", "arap"):
        uvd = read_uv_export_bin(uv_paths[mode])
        ind_uv[mode] = measure_mesh_esd_independent(uvd["pos3d"], uvd["tris"], uvd["ux_post"], uvd["uy_post"])

    # 3. Matched-energy timing (3 interleaved paired replicates with IDENTICAL --target-esd for BOTH!)
    target_esd = float(ind_uv["slim"]["esd_area_mean"]) + 1e-4 * (init_esd - 2.0)
    tgt_runs: dict[str, dict[str, Any]] = {
        m: {"solve_s": [], "wall_s": [], "reached": [], "fine_iters": []}
        for m in ("hslim", "slim")
    }
    for rep_i in range(3):
        t_order = ("hslim", "slim") if (rep_i % 2 == 0) else ("slim", "hslim")
        for mode in t_order:
            args = [
                str(stage_in), str(seg_out / f"{mode}_tgt"), "--mode", mode,
                "--iters", str(SOLVER_DEFAULTS["iters"]),
                "--pcg-iters", str(SOLVER_DEFAULTS["pcg_iters"]),
                "--pcg-tol", str(SOLVER_DEFAULTS["pcg_tol"]),
                "--rel-tol", str(SOLVER_DEFAULTS["rel_tol"]),
                "--target-esd", repr(float(target_esd)),
                "--threads", str(SOLVER_DEFAULTS["threads"]),
                "--levels", str(SOLVER_DEFAULTS["levels"]),
                "--no-write-tifxyz", "--overwrite",
            ]
            rep, ws, tel = run_rust_with_telemetry(exe, args)
            _rec_tel(rep, tel)
            tgt_runs[mode]["solve_s"].append(float(rep["solve_s"]))
            tgt_runs[mode]["wall_s"].append(float(ws))
            raw_rt = rep.get("reached_target")
            tgt_runs[mode]["reached"].append(raw_rt if isinstance(raw_rt, bool) else None)
            tgt_runs[mode]["fine_iters"].append(int(rep["fine_iters"]))

    # Equal-time diagnostic (report-only, internal solve clock) at T = median(hslim_solve_s)
    t_budget = float(np.median(runs["hslim"]["solve_s"]))
    trace_h = json.loads(tr_h.read_text(encoding="utf-8"))
    trace_s = json.loads(tr_s.read_text(encoding="utf-8"))
    eq_time_diag = {
        "clock": "internal_solve_s",
        "budget_T_s": t_budget,
        "hslim_esd_at_T": last_esd_at_budget(trace_h, t_budget),
        "slim_esd_at_T": last_esd_at_budget(trace_s, t_budget),
    }

    # Independent serialized grid scoring, vc_reader/#2279 conformance, 100%-face FCR1 orientation/coverage,
    # and zero-slack 100% exhaustive pointwise post-f32 fidelity!
    ox, oy, oz, om = load_tifxyz_arrays(hslim_dir)
    out_step = 1.0 / float(om["scale"][0])
    ind_grid = measure_tifxyz_esd_independent(ox, oy, oz, declared_scale=om["scale"])
    vcr_ok = True
    try:
        vcr = verify_vc_reader_tifxyz_conformance(hslim_dir)
        vcr_ok = bool(vcr["vc_check_scale"]["passes_project_2pct"] and vcr["isometry_2279_max_diff"] < 1e-4)
    except Exception as exc:
        vcr = {"error": str(exc)}
        vcr_ok = False

    cov = verify_corresp_orientation_and_union_coverage(x, y, z, ox, oy, oz, fcr_h, out_step)
    fid = measure_post_f32_surface_distance(ox, oy, oz, src_mesh["pos3d"], src_mesh["tris"], max_exact_check_verts=None)

    for p in list(uv_paths.values()) + [fcr_h, tr_h, tr_s]:
        if p.exists():
            p.unlink()
    if stage_in.exists():
        shutil.rmtree(stage_in, ignore_errors=True)

    h_ex_in = max(init_esd - 2.0, 1e-12)
    h_p95_in = max(float(in_uv_decl["esd_p95"]) - 2.0, 1e-12)
    uv_mean_red = 100.0 * (init_esd - float(ind_uv["hslim"]["esd_area_mean"])) / h_ex_in
    grid_mean_red = 100.0 * (init_esd - float(ind_grid["esd_area_mean"])) / h_ex_in
    uv_p95_red = 100.0 * (float(in_uv_decl["esd_p95"]) - float(ind_uv["hslim"]["esd_p95"])) / h_p95_in
    grid_p95_red = 100.0 * (float(in_uv_decl["esd_p95"]) - float(ind_grid["esd_p95"])) / h_p95_in

    h_tgt_med = float(np.median(tgt_runs["hslim"]["solve_s"]))
    s_tgt_med = float(np.median(tgt_runs["slim"]["solve_s"]))
    h_tgt_wall = float(np.median(tgt_runs["hslim"]["wall_s"]))
    s_tgt_wall = float(np.median(tgt_runs["slim"]["wall_s"]))
    matched_spd = s_tgt_med / max(h_tgt_med, 1e-9)
    matched_wall_spd = s_tgt_wall / max(h_tgt_wall, 1e-9)
    all_reached = all(x is True for x in tgt_runs["hslim"]["reached"]) and all(x is True for x in tgt_runs["slim"]["reached"])

    sl_solve_ratio = float(np.median(runs["hslim"]["solve_s"])) / max(float(np.median(runs["slim"]["solve_s"])), 1e-9)
    sl_wall_ratio = float(np.median(runs["hslim"]["wall_s"])) / max(float(np.median(runs["slim"]["wall_s"])), 1e-9)

    # Fail-closed aggregation across ALL subprocesses for this segment
    agg_tel = _aggregate_telemetry(tel_samples, require_pcw=True)
    max_aff = agg_tel["verified_cpu_affinity_cores"]
    max_pcw = agg_tel["peak_compute_workers"]
    max_nz_thr = agg_tel["nonzero_cpu_threads"]
    max_os_thr = agg_tel["max_observed_threads"]
    max_avg_cpu = agg_tel["max_avg_concurrent_cpu_cores"]

    rec = {
        "group": seg["group"],
        "scroll": scroll,
        "seg_id": sid,
        "origin_uri": seg["origin_uri"],
        "shape": [h, w],
        "num_tris": num_tris,
        "num_complete_quads": int(in_uv_decl["num_complete_quads"]),
        "eligible_ml": bool(eligible_ml),
        "levels_used": int(runs["hslim"]["rep0"]["levels_used"]),
        "single_level_fuv1_byte_identical": sl_fuv_identical,
        "input_step_vx": float(in_uv_decl["step_vx"]),
        "output_step_vx": float(out_step),
        "input_uv": in_uv_decl,
        "input_uv_median_edge_sensitivity": in_uv_med,
        "hslim_uv": ind_uv["hslim"],
        "slim_uv": ind_uv["slim"],
        "arap_uv": ind_uv["arap"],
        "hslim_grid": ind_grid,
        "hslim_uv_mean": float(ind_uv["hslim"]["esd_area_mean"]),
        "slim_uv_mean": float(ind_uv["slim"]["esd_area_mean"]),
        "arap_uv_mean": float(ind_uv["arap"]["esd_area_mean"]),
        "hslim_uv_p99": float(ind_uv["hslim"]["esd_p99"]),
        "arap_uv_p99": float(ind_uv["arap"]["esd_p99"]),
        "uv_mean_red_pct": float(uv_mean_red),
        "grid_mean_red_pct": float(grid_mean_red),
        "uv_p95_red_pct": float(uv_p95_red),
        "grid_p95_red_pct": float(grid_p95_red),
        "uv_flipped_tris": int(ind_uv["hslim"]["flipped_tris"]),
        "grid_flipped_tris": int(ind_grid["flipped_tris"]),
        "source_chart_flipped_tris": int(cov["source_chart_flipped_tris"]),
        "component_mismatch_tris": int(cov["component_mismatch_tris"]),
        "normal_mismatch_tris": int(cov["normal_mismatch_tris"]),
        "continuity_failed_tris": int(cov["continuity_failed_tris"]),
        "union_coverage_3d_area_frac": float(cov["union_coverage_3d_area_frac"]),
        "out_over_in_area_ratio": float(ind_grid["total_area"] / max(in_uv_decl["total_area"], 1e-12)),
        "max_3d_drift_vx": float(runs["hslim"]["rep0"]["max_3d_drift_vx"]),
        "max_pointwise_excess_vx": float(fid["max_pointwise_excess_vx"]),
        "n_exceed_pointwise_ulp": int(fid["n_exceed_pointwise_ulp"]),
        "vc_reader_ok": bool(vcr_ok),
        "vc_reader": vcr,
        "corresp_check": cov,
        "f32_fidelity": fid,
        "target_esd": float(target_esd),
        "matched_energy_all_reached": bool(all_reached),
        "matched_energy_speedup": float(matched_spd),
        "matched_energy_wall_speedup": float(matched_wall_spd),
        "single_level_solve_ratio": float(sl_solve_ratio),
        "single_level_wall_ratio": float(sl_wall_ratio),
        "equal_time_diagnostic": eq_time_diag,
        "telemetry_valid": agg_tel["telemetry_valid"],
        "peak_compute_workers": max_pcw,
        "nonzero_cpu_threads": max_nz_thr,
        "max_observed_threads": max_os_thr,
        "verified_cpu_affinity_cores": max_aff,
        "max_avg_concurrent_cpu_cores": max_avg_cpu,
        "telemetry_calls": agg_tel["telemetry_calls"],
        "timings": {
            "n_pair_reps": n_pair_reps,
            "hslim_solve_s": runs["hslim"]["solve_s"],
            "hslim_wall_s": runs["hslim"]["wall_s"],
            "hslim_peak_rss_mib": max(runs["hslim"]["peak_rss_mib"]),
            "slim_solve_s": runs["slim"]["solve_s"],
            "slim_wall_s": runs["slim"]["wall_s"],
            "slim_peak_rss_mib": max(runs["slim"]["peak_rss_mib"]),
            "arap_solve_s": runs["arap"]["solve_s"],
            "arap_wall_s": runs["arap"]["wall_s"],
            "hslim_tgt_solve_s": tgt_runs["hslim"]["solve_s"],
            "hslim_tgt_wall_s": tgt_runs["hslim"]["wall_s"],
            "hslim_tgt_reached": tgt_runs["hslim"]["reached"],
            "slim_tgt_solve_s": tgt_runs["slim"]["solve_s"],
            "slim_tgt_wall_s": tgt_runs["slim"]["wall_s"],
            "slim_tgt_reached": tgt_runs["slim"]["reached"],
        },
        "rust_rep0_hslim": runs["hslim"]["rep0"],
    }
    print(
        f"  [{scroll:10s}/{sid}] {num_tris:7,d}t ml={str(eligible_ml):5s}(L={rec['levels_used']}) | "
        f"in={init_esd:.4f} -> uv={rec['hslim_uv_mean']:.4f}(-{uv_mean_red:5.1f}%), gr={ind_grid['esd_area_mean']:.4f}(-{grid_mean_red:5.1f}%) | "
        f"vs ARAP(m={rec['arap_uv_mean']:.4f},p99={rec['arap_uv_p99']:.3f}/{rec['hslim_uv_p99']:.3f}) | "
        f"tgt_spd={matched_spd:.2f}x sl_s/w={sl_solve_ratio:.3f}/{sl_wall_ratio:.3f} | "
        f"rev={rec['source_chart_flipped_tris']} cov={rec['union_coverage_3d_area_frac']*100:.2f}% | "
        f"fid={fid['n_exceed_pointwise_ulp']} pcw/nz/aff={max_pcw}/{max_nz_thr}/{max_aff}",
        flush=True,
    )
    return rec


def run_scipy_parity(
    exe: Path,
    selected: list[dict[str, Any]],
    seg_results: list[dict[str, Any]],
    out_root: Path,
) -> list[dict[str, Any]]:
    print("\n=== Step 3: Independent Isolated-Subprocess SciPy Parity (3 distinct blind scrolls, 3 runs each) ===", flush=True)
    by_scroll: dict[str, list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = {}
    for seg, res in zip(selected, seg_results):
        if res["num_tris"] < 180_000:
            by_scroll.setdefault(seg["scroll"], []).append((res["num_tris"], seg["seg_id"], seg, res))
    picks = []
    seen_scrolls = []
    for seg in selected:
        sc = seg["scroll"]
        if sc in by_scroll and sc not in seen_scrolls:
            seen_scrolls.append(sc)
            best = sorted(by_scroll[sc], key=lambda t: (t[0], t[1]))[0]
            picks.append((best[2], best[3]))
        if len(picks) == 3:
            break

    rows = []
    p_root = out_root / "scipy_parity"
    p_root.mkdir(parents=True, exist_ok=True)
    for seg, _res in picks:
        scroll, sid = seg["scroll"], seg["seg_id"]
        x, y, z, _ = load_tifxyz_arrays(seg["local_dir"])
        fxyz_p = write_fxyz_bin(p_root / f"{scroll}_{sid}.fxyz", x, y, z)
        uv_p = p_root / f"{scroll}_{sid}.fuv1"

        rust_times, rust_wall, rust_rss = [], [], []
        rust_tel_samples: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []
        rust_rep0 = None
        for rep_i in range(3):
            args = [
                str(fxyz_p), str(p_root / f"{scroll}_rust"), "--mode", "hslim",
                "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
                "--threads", "4", "--levels", "4", "--no-write-tifxyz", "--overwrite",
            ]
            if rep_i == 0:
                args.extend(["--export-uv", str(uv_p)])
            rep, ws, tel = run_rust_with_telemetry(exe, args)
            rust_times.append(float(rep["solve_s"]))
            rust_wall.append(float(ws))
            rust_rss.append(float(tel["peak_rss_mib"]))
            rust_tel_samples.append((rep, tel))
            if rep_i == 0:
                rust_rep0 = rep
        r_agg = _aggregate_telemetry(rust_tel_samples, require_pcw=True)

        uvd = read_uv_export_bin(uv_p)
        rust_uv = measure_mesh_esd_independent(uvd["pos3d"], uvd["tris"], uvd["ux_post"], uvd["uy_post"])

        scipy_times, scipy_wall, scipy_rss = [], [], []
        scipy_blas_vals: list[int | None] = []
        scipy_pool_runs: list[Any] = []
        scipy_tel_samples: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []
        scipy_rep0 = None
        for rep_i in range(3):
            sp, ws, tel = run_scipy_isolated(fxyz_p, max_iters=20, rel_tol=1e-3, rasterize_grid=(rep_i == 0))
            scipy_times.append(float(sp["elapsed_s"]))
            scipy_wall.append(float(ws))
            scipy_rss.append(float(tel["peak_rss_mib"]))
            scipy_blas_vals.append(sp.get("scipy_blas_max_threads"))
            scipy_pool_runs.append(sp.get("threadpool_info"))
            # Combine launcher pre-exec affinity readback AND child affinity readback fail-closed
            l_aff = tel.get("verified_cpu_affinity_cores")
            c_aff = sp.get("verified_cpu_affinity_cores")
            both_aff = max(int(l_aff), int(c_aff)) if (_is_strict_pos_int(l_aff) and _is_strict_pos_int(c_aff)) else None
            c_avg = sp.get("avg_concurrent_cpu_cores")
            merged_tel = dict(tel)
            merged_tel["verified_cpu_affinity_cores"] = both_aff
            merged_tel["avg_concurrent_cpu_cores"] = c_avg
            merged_tel["observation_valid"] = bool(
                tel.get("observation_valid") is True
                and both_aff is not None
                and _is_strict_pos_finite(c_avg)
            )
            scipy_tel_samples.append((None, merged_tel))
            if rep_i == 0:
                scipy_rep0 = sp
        s_agg = _aggregate_telemetry(scipy_tel_samples, require_pcw=False)
        scipy_blas_max = (
            None
            if any(not _is_strict_pos_int(v) for v in scipy_blas_vals)
            else max(int(v) for v in scipy_blas_vals if v is not None)
        )

        for fp in (fxyz_p, uv_p):
            if fp.exists():
                fp.unlink()

        r_med = float(np.median(rust_times))
        s_med = float(np.median(scipy_times))
        spd = s_med / max(r_med, 1e-9)
        abs_de = abs(float(rust_uv["esd_area_mean"]) - float(scipy_rep0["final_esd_mean"]))
        s_grid_esd = (scipy_rep0.get("grid_stats") or {}).get("esd_area_mean")
        row = {
            "scroll": scroll,
            "seg_id": sid,
            "rust_num_tris": int(rust_uv["num_tris"]),
            "scipy_num_tris": int(scipy_rep0["num_tris"]),
            "rust_flipped_tris": int(rust_uv["flipped_tris"]),
            "scipy_flipped_tris": int(scipy_rep0["flipped_tris"]),
            "rust_uv_esd_mean": float(rust_uv["esd_area_mean"]),
            "scipy_uv_esd_mean": float(scipy_rep0["final_esd_mean"]),
            "scipy_grid_esd_mean": float(s_grid_esd) if _is_strict_pos_finite(s_grid_esd) else None,
            "abs_delta_esd": float(abs_de),
            "rust_solve_s_runs": rust_times,
            "rust_solve_s_median": r_med,
            "rust_peak_rss_mib": float(max(rust_rss)),
            "rust_telemetry_valid": r_agg["telemetry_valid"],
            "rust_peak_compute_workers": r_agg["peak_compute_workers"],
            "rust_verified_cpu_affinity_cores": r_agg["verified_cpu_affinity_cores"],
            "rust_nonzero_cpu_threads": r_agg["nonzero_cpu_threads"],
            "rust_max_avg_concurrent_cpu_cores": r_agg["max_avg_concurrent_cpu_cores"],
            "rust_telemetry_calls": r_agg["telemetry_calls"],
            "scipy_solve_s_runs": scipy_times,
            "scipy_solve_s_median": s_med,
            "scipy_peak_rss_mib": float(max(scipy_rss)),
            "median_speedup": float(spd),
            "scipy_telemetry_valid": s_agg["telemetry_valid"] and (scipy_blas_max is not None and scipy_blas_max <= 4),
            "scipy_blas_max_threads": scipy_blas_max,
            "scipy_verified_cpu_affinity_cores": s_agg["verified_cpu_affinity_cores"],
            "scipy_nonzero_cpu_threads": s_agg["nonzero_cpu_threads"],
            "scipy_max_avg_concurrent_cpu_cores": s_agg["max_avg_concurrent_cpu_cores"],
            "scipy_telemetry_calls": s_agg["telemetry_calls"],
            "scipy_threadpool_info": scipy_pool_runs[0] if scipy_pool_runs else None,
            "scipy_threadpool_info_runs": scipy_pool_runs,
            "rust_levels_used": int(rust_rep0["levels_used"]),
        }
        rows.append(row)
        print(
            f"  SciPy {scroll:10s} ({row['rust_num_tris']:6,d}=={row['scipy_num_tris']:6,d}t) | "
            f"rust={row['rust_uv_esd_mean']:.6f} vs scipy={row['scipy_uv_esd_mean']:.6f} (|dE|={abs_de:.6f}) | "
            f"rust={r_med:.3f}s vs scipy={s_med:.3f}s -> {spd:.2f}x | r_nz/aff={row['rust_nonzero_cpu_threads']}/{row['rust_verified_cpu_affinity_cores']} s_blas/aff/cpu={scipy_blas_max}/{row['scipy_verified_cpu_affinity_cores']}/{row['scipy_max_avg_concurrent_cpu_cores']}",
            flush=True,
        )
    return rows


def run_fixed_vertex_warps(
    exe: Path,
    selected: list[dict[str, Any]],
    out_root: Path,
) -> list[dict[str, Any]]:
    print("\n=== Step 4: Fixed-Vertex Non-Isometric UV Warps + FLI1 Verification (3 distinct blind scrolls) ===", flush=True)
    picks = []
    seen = set()
    for seg in selected:
        if seg["scroll"] not in seen:
            seen.add(seg["scroll"])
            picks.append(seg)
        if len(picks) == 3:
            break

    w_root = out_root / "warps"
    w_root.mkdir(parents=True, exist_ok=True)
    rows = []

    for seg in picks:
        scroll, sid = seg["scroll"], seg["seg_id"]
        x, y, z, _ = load_tifxyz_arrays(seg["local_dir"])
        m_full = extract_trimesh_from_grid(x, y, z)
        cropped = False
        if len(m_full["tris"]) > 120_000:
            h, w = x.shape
            v = np.isfinite(x) & (x >= 0) & (y >= 0) & (z >= 0)
            rr, cc = np.nonzero(v)
            rm, cm = int(np.median(rr)), int(np.median(cc))
            r0 = max(0, min(h - 180, rm - 90))
            c0 = max(0, min(w - 180, cm - 90))
            x = x[r0 : r0 + 180, c0 : c0 + 180].copy()
            y = y[r0 : r0 + 180, c0 : c0 + 180].copy()
            z = z[r0 : r0 + 180, c0 : c0 + 180].copy()
            cropped = True

        m = extract_trimesh_from_grid(x, y, z)
        geom_before = canonical_geometry_digest(m["pos3d"], m["tris"])
        u0, v0 = m["ux_grid"], m["uy_grid"]
        u_span = max(float(u0.max() - u0.min()), 1.0)
        v_span = max(float(v0.max() - v0.min()), 1.0)
        un = (u0 - u0.min()) / u_span
        tan25 = math.tan(math.radians(25.0))
        uw = 1.28 * u0 + 0.80 * tan25 * v0 + 0.03 * u_span * np.sin(2.0 * np.pi * un)
        vw = 0.80 * v0 + 0.03 * v_span * np.cos(2.0 * np.pi * un)
        init_warp = measure_mesh_esd_independent(m["pos3d"], m["tris"], uw, vw)
        assert init_warp["flipped_tris"] == 0, f"Warped initial UV has flips on {scroll}!"

        sub_dir = w_root / f"{scroll}__{sid}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        fxyz_p = write_fxyz_bin(sub_dir / "input.fxyz", x, y, z)
        iuv_p = write_init_uv_bin(sub_dir / "warp.uv64", uw, vw)
        uv_h = sub_dir / "hslim.fuv1"
        uv_s = sub_dir / "slim.fuv1"
        fcr_h = sub_dir / "hslim.fcr1"
        fli_h = sub_dir / "hslim.fli1"
        h_out_dir = sub_dir / "hslim_out"

        w_tel_samples: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []
        rh, _, tel_rh = run_rust_with_telemetry(exe, [
            str(fxyz_p), str(h_out_dir), "--mode", "hslim",
            "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
            "--threads", "4", "--levels", "4",
            "--init-uv", str(iuv_p), "--export-uv", str(uv_h),
            "--export-corresp", str(fcr_h), "--export-level-init", str(fli_h),
            "--overwrite",
        ])
        w_tel_samples.append((rh, tel_rh))
        rs, _, tel_rs = run_rust_with_telemetry(exe, [
            str(fxyz_p), str(sub_dir / "slim_out"), "--mode", "slim",
            "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
            "--threads", "4", "--levels", "4",
            "--init-uv", str(iuv_p), "--export-uv", str(uv_s),
            "--no-write-tifxyz", "--overwrite",
        ])
        w_tel_samples.append((rs, tel_rs))

        dh = read_uv_export_bin(uv_h)
        ds = read_uv_export_bin(uv_s)
        geom_after_h = canonical_geometry_digest(dh["pos3d"], dh["tris"])
        geom_after_s = canonical_geometry_digest(ds["pos3d"], ds["tris"])
        geom_eq = (geom_before == geom_after_h == geom_after_s)

        fli_chk = verify_multilevel_init_uv(x, y, z, uw, vw, fli_h)
        fli_ok = (fli_chk["num_levels_checked"] >= 2) and (fli_chk["max_abs_diff"] < 1e-12)

        eh = measure_mesh_esd_independent(dh["pos3d"], dh["tris"], dh["ux_post"], dh["uy_post"])
        es = measure_mesh_esd_independent(ds["pos3d"], ds["tris"], ds["ux_post"], ds["uy_post"])
        ox, oy, oz, om = load_tifxyz_arrays(h_out_dir)
        out_step = 1.0 / float(om["scale"][0])
        egr = measure_tifxyz_esd_independent(ox, oy, oz, declared_scale=om["scale"])
        cov = verify_corresp_orientation_and_union_coverage(x, y, z, ox, oy, oz, fcr_h, out_step)
        fid = measure_post_f32_surface_distance(ox, oy, oz, m["pos3d"], m["tris"], max_exact_check_verts=None)
        vcr_ok = True
        try:
            vcr = verify_vc_reader_tifxyz_conformance(h_out_dir)
            vcr_ok = bool(vcr["vc_check_scale"]["passes_project_2pct"] and vcr["isometry_2279_max_diff"] < 1e-4)
        except Exception:
            vcr_ok = False

        wtgt = float(es["esd_area_mean"]) + 1e-4 * (float(init_warp["esd_area_mean"]) - 2.0)
        ht_s, st_s, ht_r, st_r = [], [], [], []
        for rep_i in range(3):
            w_order = ("hslim", "slim") if (rep_i % 2 == 0) else ("slim", "hslim")
            for mode in w_order:
                rw, _, tel_rw = run_rust_with_telemetry(exe, [
                    str(fxyz_p), str(sub_dir / f"{mode}_tgt"), "--mode", mode,
                    "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
                    "--target-esd", repr(float(wtgt)), "--threads", "4", "--levels", "4",
                    "--init-uv", str(iuv_p), "--no-write-tifxyz", "--overwrite",
                ])
                w_tel_samples.append((rw, tel_rw))
                raw_rt = rw.get("reached_target")
                rt_val = raw_rt if isinstance(raw_rt, bool) else None
                if mode == "hslim":
                    ht_s.append(float(rw["solve_s"])); ht_r.append(rt_val)
                else:
                    st_s.append(float(rw["solve_s"])); st_r.append(rt_val)
        w_agg = _aggregate_telemetry(w_tel_samples, require_pcw=True)

        for fp in (fxyz_p, iuv_p, uv_h, uv_s, fcr_h, fli_h):
            if fp.exists():
                fp.unlink()

        w_den = max(float(init_warp["esd_area_mean"]) - 2.0, 1e-12)
        uv_red = 100.0 * (float(init_warp["esd_area_mean"]) - float(eh["esd_area_mean"])) / w_den
        gr_red = 100.0 * (float(init_warp["esd_area_mean"]) - float(egr["esd_area_mean"])) / w_den
        spd = float(np.median(st_s)) / max(float(np.median(ht_s)), 1e-9)
        all_reach = all(x is True for x in ht_r) and all(x is True for x in st_r)

        row = {
            "scroll": scroll,
            "seg_id": sid,
            "cropped_180x180": cropped,
            "num_tris": int(len(m["tris"])),
            "levels_used": int(rh["levels_used"]),
            "canonical_geom_digest_before": geom_before,
            "canonical_geom_digest_after_hslim": geom_after_h,
            "canonical_geom_digest_after_slim": geom_after_s,
            "canonical_geom_equal": bool(geom_eq),
            "level_init_verified": bool(fli_ok),
            "level_init_max_abs_diff": float(fli_chk["max_abs_diff"]),
            "warped_init_esd": float(init_warp["esd_area_mean"]),
            "hslim_uv_esd": float(eh["esd_area_mean"]),
            "slim_uv_esd": float(es["esd_area_mean"]),
            "hslim_grid_esd": float(egr["esd_area_mean"]),
            "uv_red_pct": float(uv_red),
            "grid_red_pct": float(gr_red),
            "uv_flipped_tris": int(eh["flipped_tris"]),
            "source_chart_flipped_tris": int(cov["source_chart_flipped_tris"]),
            "component_mismatch_tris": int(cov["component_mismatch_tris"]),
            "normal_mismatch_tris": int(cov["normal_mismatch_tris"]),
            "continuity_failed_tris": int(cov["continuity_failed_tris"]),
            "union_coverage_3d_area_frac": float(cov["union_coverage_3d_area_frac"]),
            "max_3d_drift_vx": float(rh["max_3d_drift_vx"]),
            "max_pointwise_excess_vx": float(fid["max_pointwise_excess_vx"]),
            "n_exceed_pointwise_ulp": int(fid["n_exceed_pointwise_ulp"]),
            "vc_reader_ok": bool(vcr_ok),
            "target_esd": float(wtgt),
            "hslim_tgt_solve_s": ht_s,
            "slim_tgt_solve_s": st_s,
            "hslim_tgt_reached": ht_r,
            "slim_tgt_reached": st_r,
            "matched_energy_all_reached": bool(all_reach),
            "matched_energy_speedup": float(spd),
            "telemetry_valid": w_agg["telemetry_valid"],
            "peak_compute_workers": w_agg["peak_compute_workers"],
            "verified_cpu_affinity_cores": w_agg["verified_cpu_affinity_cores"],
            "nonzero_cpu_threads": w_agg["nonzero_cpu_threads"],
            "max_observed_threads": w_agg["max_observed_threads"],
            "max_avg_concurrent_cpu_cores": w_agg["max_avg_concurrent_cpu_cores"],
            "telemetry_calls": w_agg["telemetry_calls"],
        }
        rows.append(row)
        print(
            f"  Warp {scroll:10s} ({row['num_tris']:6,d}t, L={row['levels_used']}, geom_eq={geom_eq}, fli_ok={fli_ok}) | "
            f"in={row['warped_init_esd']:.4f} -> uv={row['hslim_uv_esd']:.5f} (-{uv_red:.2f}%), gr={row['hslim_grid_esd']:.5f} (-{gr_red:.2f}%) | "
            f"spd={spd:.2f}x(reach={all_reach}) | rev={row['source_chart_flipped_tris']} cov={row['union_coverage_3d_area_frac']*100:.2f}%",
            flush=True,
        )
    return rows


def run_scalability_pherc1667(
    exe: Path,
    data_dir: Path,
    out_root: Path,
) -> dict[str, Any]:
    print("\n=== Step 5: Published 1.16M-Quad Scalability Benchmark (PHerc1667 w036, 3 runs each) ===", flush=True)
    sid = "20260119120000"
    origin = PHERC1667_W036_ORIGIN
    in_dir = data_dir / "inputs" / "PHerc1667__20260119120000__tifxyz-transformed"
    if not download_s3_tifxyz(origin, in_dir):
        raise RuntimeError("Failed downloading PHerc1667 scalability segment")

    x, y, z, meta = load_tifxyz_arrays(in_dir)
    decl_scale = meta.get("scale")
    scale_cli_args: list[str] = []
    if isinstance(decl_scale, (list, tuple)) and len(decl_scale) == 2:
        sx, sy = float(decl_scale[0]), float(decl_scale[1])
        if math.isfinite(sx) and math.isfinite(sy) and sx > 0.0 and sy > 0.0:
            scale_cli_args = ["--input-scale", f"{sx!r},{sy!r}"]
    in_uv = measure_tifxyz_esd_independent(x, y, z, declared_scale=decl_scale)
    src_m = extract_trimesh_from_grid(x, y, z)

    m_out = out_root / "PHerc1667_1M"
    m_out.mkdir(parents=True, exist_ok=True)
    fxyz_p = write_fxyz_bin(m_out / "input.fxyz", x, y, z)
    uv_h = m_out / "hslim.fuv1"
    uv_s = m_out / "slim.fuv1"
    fcr_h = m_out / "hslim.fcr1"
    h_dir = m_out / "hslim"

    hs_solve, hs_wall, hs_rss = [], [], []
    p_tel_samples: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []
    hs_rep0 = None
    for rep_i in range(3):
        args = [
            str(fxyz_p), str(h_dir), "--mode", "hslim",
            "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
            "--threads", "4", "--levels", "4", "--overwrite",
        ] + scale_cli_args
        if rep_i == 0:
            args.extend(["--export-uv", str(uv_h), "--export-corresp", str(fcr_h)])
        rep, ws, tel = run_rust_with_telemetry(exe, args)
        hs_solve.append(float(rep["solve_s"]))
        hs_wall.append(float(ws))
        hs_rss.append(float(tel["peak_rss_mib"]))
        p_tel_samples.append((rep, tel))
        if rep_i == 0:
            hs_rep0 = rep

    ss_rep0, _, tel_ss = run_rust_with_telemetry(exe, [
        str(fxyz_p), str(m_out / "slim"), "--mode", "slim",
        "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
        "--threads", "4", "--export-uv", str(uv_s), "--no-write-tifxyz", "--overwrite",
    ] + scale_cli_args)
    p_tel_samples.append((ss_rep0, tel_ss))
    dh = read_uv_export_bin(uv_h)
    ds = read_uv_export_bin(uv_s)
    ind_uv_h = measure_mesh_esd_independent(dh["pos3d"], dh["tris"], dh["ux_post"], dh["uy_post"])
    ind_uv_s = measure_mesh_esd_independent(ds["pos3d"], ds["tris"], ds["ux_post"], ds["uy_post"])

    tgt = float(ind_uv_s["esd_area_mean"]) + 1e-4 * (float(in_uv["esd_area_mean"]) - 2.0)
    ht_s, st_s, ht_r, st_r = [], [], [], []
    for rep_i in range(3):
        p_ord = ("hslim", "slim") if (rep_i % 2 == 0) else ("slim", "hslim")
        for mode in p_ord:
            r_t, _, tel_t = run_rust_with_telemetry(exe, [
                str(fxyz_p), str(m_out / f"{mode}_tgt"), "--mode", mode,
                "--iters", "20", "--pcg-iters", "80", "--pcg-tol", "5e-2", "--rel-tol", "1e-3",
                "--target-esd", repr(float(tgt)), "--threads", "4", "--levels", "4",
                "--no-write-tifxyz", "--overwrite",
            ] + scale_cli_args)
            p_tel_samples.append((r_t, tel_t))
            raw_rt = r_t.get("reached_target")
            rt_val = raw_rt if isinstance(raw_rt, bool) else None
            if mode == "hslim":
                ht_s.append(float(r_t["solve_s"])); ht_r.append(rt_val)
            else:
                st_s.append(float(r_t["solve_s"])); st_r.append(rt_val)
    p_agg = _aggregate_telemetry(p_tel_samples, require_pcw=True)

    ox, oy, oz, om = load_tifxyz_arrays(h_dir)
    out_step = 1.0 / float(om["scale"][0])
    ind_grid = measure_tifxyz_esd_independent(ox, oy, oz, declared_scale=om["scale"])
    cov = verify_corresp_orientation_and_union_coverage(x, y, z, ox, oy, oz, fcr_h, out_step)
    fid = measure_post_f32_surface_distance(ox, oy, oz, src_m["pos3d"], src_m["tris"], max_exact_check_verts=25000)
    vcr_ok = True
    try:
        vcr = verify_vc_reader_tifxyz_conformance(h_dir)
        vcr_ok = bool(vcr["vc_check_scale"]["passes_project_2pct"] and vcr["isometry_2279_max_diff"] < 1e-4)
    except Exception as exc:
        vcr = {"error": str(exc)}
        vcr_ok = False

    for fp in (fxyz_p, uv_h, uv_s, fcr_h):
        if fp.exists():
            fp.unlink()

    den = max(float(in_uv["esd_area_mean"]) - 2.0, 1e-12)
    uv_red = 100.0 * (float(in_uv["esd_area_mean"]) - float(ind_uv_h["esd_area_mean"])) / den
    gr_red = 100.0 * (float(in_uv["esd_area_mean"]) - float(ind_grid["esd_area_mean"])) / den
    spd = float(np.median(st_s)) / max(float(np.median(ht_s)), 1e-9)
    all_reach = all(ht_r) and all(st_r)

    res = {
        "note": "Published scalability benchmark (excluded from blind 12-segment statistics); post-f32 check uses deterministic strided 25,000-vertex sample.",
        "scroll": "PHerc1667",
        "seg_id": sid,
        "s3_origin": origin,
        "num_complete_quads": int(in_uv["num_complete_quads"]),
        "num_tris": int(in_uv["num_tris"]),
        "input_esd_mean": float(in_uv["esd_area_mean"]),
        "hslim_uv_esd_mean": float(ind_uv_h["esd_area_mean"]),
        "slim_uv_esd_mean": float(ind_uv_s["esd_area_mean"]),
        "hslim_grid_esd_mean": float(ind_grid["esd_area_mean"]),
        "uv_mean_red_pct": float(uv_red),
        "grid_mean_red_pct": float(gr_red),
        "uv_flipped_tris": int(ind_uv_h["flipped_tris"]),
        "grid_flipped_tris": int(ind_grid["flipped_tris"]),
        "source_chart_flipped_tris": int(cov["source_chart_flipped_tris"]),
        "component_mismatch_tris": int(cov["component_mismatch_tris"]),
        "normal_mismatch_tris": int(cov["normal_mismatch_tris"]),
        "continuity_failed_tris": int(cov["continuity_failed_tris"]),
        "union_coverage_3d_area_frac": float(cov["union_coverage_3d_area_frac"]),
        "max_3d_drift_vx": float(hs_rep0["max_3d_drift_vx"]),
        "max_pointwise_excess_vx": float(fid["max_pointwise_excess_vx"]),
        "n_exceed_pointwise_ulp": int(fid["n_exceed_pointwise_ulp"]),
        "f32_fidelity_sampled_25k": fid,
        "vc_reader_ok": bool(vcr_ok),
        "vc_reader": vcr,
        "hslim_solve_s_runs": hs_solve,
        "hslim_wall_s_runs": hs_wall,
        "median_total_s": float(np.median(hs_wall)),
        "hslim_peak_rss_mib": float(max(hs_rss)),
        "telemetry_valid": p_agg["telemetry_valid"],
        "peak_compute_workers": p_agg["peak_compute_workers"],
        "nonzero_cpu_threads": p_agg["nonzero_cpu_threads"],
        "max_observed_threads": p_agg["max_observed_threads"],
        "verified_cpu_affinity_cores": p_agg["verified_cpu_affinity_cores"],
        "max_avg_concurrent_cpu_cores": p_agg["max_avg_concurrent_cpu_cores"],
        "telemetry_calls": p_agg["telemetry_calls"],
        "target_esd": float(tgt),
        "hslim_tgt_solve_s": ht_s,
        "slim_tgt_solve_s": st_s,
        "hslim_tgt_reached": ht_r,
        "slim_tgt_reached": st_r,
        "matched_energy_all_reached": bool(all_reach),
        "matched_energy_speedup": float(spd),
        "slim_rep0": ss_rep0,
    }
    print(
        f"  PHerc1667 ({res['num_complete_quads']:,}q / {res['num_tris']:,}t) | in={res['input_esd_mean']:.5f} -> "
        f"uv={res['hslim_uv_esd_mean']:.5f} (-{uv_red:.1f}%), gr={res['hslim_grid_esd_mean']:.5f} (-{gr_red:.1f}%) | "
        f"wall_med={res['median_total_s']:.2f}s | solve_spd={spd:.2f}x(reach={all_reach}) | rev={res['source_chart_flipped_tris']} "
        f"cov={res['union_coverage_3d_area_frac']*100:.2f}% | rss={res['hslim_peak_rss_mib']:.0f} MiB | nz={res['nonzero_cpu_threads']}",
        flush=True,
    )
    return res


def _per_quad_esd_map(x: np.ndarray, y: np.ndarray, z: np.ndarray, step: float) -> np.ndarray:
    xf, yf, zf = x.astype(np.float64), y.astype(np.float64), z.astype(np.float64)
    v = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(zf) & (xf >= 0) & (yf >= 0) & (zf >= 0)
    xyz = np.stack([xf, yf, zf], axis=-1)
    v4 = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
    out = np.full(v4.shape, np.nan, dtype=np.float64)
    if not np.any(v4):
        return out

    def t_esd_a(a, b, c, uv_a, uv_b, uv_c):
        e1, e2 = b - a, c - a
        l1 = np.linalg.norm(e1, axis=-1)
        xhat = e1 / np.maximum(l1[:, None], 1e-12)
        x2 = np.einsum("ij,ij->i", e2, xhat)
        y2 = np.linalg.norm(e2 - x2[:, None] * xhat, axis=-1)
        area = 0.5 * l1 * y2
        j00 = (uv_b[0] - uv_a[0]) / np.maximum(l1, 1e-12)
        j01 = ((uv_c[0] - uv_a[0]) - x2 * j00) / np.maximum(y2, 1e-12)
        j10 = (uv_b[1] - uv_a[1]) / np.maximum(l1, 1e-12)
        j11 = ((uv_c[1] - uv_a[1]) - x2 * j10) / np.maximum(y2, 1e-12)
        det = np.maximum(j00 * j11 - j01 * j10, 1e-12)
        esd = 0.5 * (j00**2 + j01**2 + j10**2 + j11**2) * (1.0 + 1.0 / (det * det))
        return esd, area

    p00, p01 = xyz[:-1, :-1][v4], xyz[:-1, 1:][v4]
    p10, p11 = xyz[1:, :-1][v4], xyz[1:, 1:][v4]
    e1, a1 = t_esd_a(p00, p01, p11, (0.0, 0.0), (step, 0.0), (step, step))
    e2, a2 = t_esd_a(p00, p11, p10, (0.0, 0.0), (step, step), (0.0, step))
    out[v4] = (a1 * e1 + a2 * e2) / np.maximum(a1 + a2, 1e-12)
    return out


class VerifiedS3ZarrReader:
    """Strict anonymous S3 OME-Zarr level-0 reader: FAILS CLOSED if .zattrs is missing,
    axes != ['z', 'y', 'x'], or datasets[0].path != '0' (never substitutes default axes!).
    """

    def __init__(self, level0_url: str, cache_dir: Path, expected_voxel_um: float | None = None):
        self.base_url = level0_url.rstrip("/")
        if not self.base_url.endswith("/0"):
            raise RuntimeError(f"Expected level-0 OME-Zarr URL ending in /0, got {self.base_url}")
        parent_url = self.base_url[:-2]

        raw_za = http_get(f"{self.base_url}/.zarray")
        if raw_za is None:
            raise RuntimeError(f"Missing .zarray at {self.base_url}")
        zarr_meta = json.loads(raw_za.decode("utf-8"))
        if zarr_meta.get("compressor") is not None or zarr_meta.get("dtype") != "|u1":
            raise RuntimeError(f"Unsupported Zarr compressor/dtype: {zarr_meta.get('compressor')} / {zarr_meta.get('dtype')}")
        self.shape = tuple(int(v) for v in zarr_meta["shape"])
        self.chunks = tuple(int(v) for v in zarr_meta["chunks"])
        self.sep = zarr_meta.get("dimension_separator", ".")
        self.fill = int(zarr_meta.get("fill_value") or 0)

        raw_attrs = http_get(f"{parent_url}/.zattrs")
        if raw_attrs is None:
            raise RuntimeError(f"Missing .zattrs at {parent_url} (explicit axes verification required)")
        attrs = json.loads(raw_attrs.decode("utf-8"))
        ms_list = attrs.get("multiscales") or []
        if not ms_list:
            raise RuntimeError(f"Missing multiscales block in {parent_url}/.zattrs")
        ms = ms_list[0]
        axes_raw = ms.get("axes") or []
        self.axes = [a["name"].lower() if isinstance(a, dict) else str(a).lower() for a in axes_raw]
        if self.axes != ["z", "y", "x"]:
            raise RuntimeError(f"Explicit OME-Zarr axes check failed: got {self.axes}, expected ['z','y','x']")
        ds_list = ms.get("datasets") or []
        if not ds_list or ds_list[0].get("path") != "0":
            raise RuntimeError(f"Explicit level-0 dataset path check failed: {ds_list[:1]}")

        self.zattrs_level0_scale: list[float] | None = None
        self.pitch_cross_check_note = "dataset_metadata"
        for tr in ds_list[0].get("coordinateTransformations") or []:
            if tr.get("type") == "scale" and isinstance(tr.get("scale"), list) and len(tr["scale"]) == 3:
                sc_v = [float(v) for v in tr["scale"]]
                self.zattrs_level0_scale = sc_v
                if expected_voxel_um is not None and abs(sc_v[0] - 1.0) > 1e-3:
                    rel_err = abs(sc_v[0] - expected_voxel_um) / expected_voxel_um
                    if rel_err > 0.01:
                        raise RuntimeError(f"Voxel pitch mismatch: zattrs={sc_v[0]} vs expected={expected_voxel_um}")
                    self.pitch_cross_check_note = f"zattrs_scale_matched_within_{rel_err*100:.2f}pct"
                elif abs(sc_v[0] - 1.0) <= 1e-3:
                    self.pitch_cross_check_note = "zattrs_unit_voxel_scale_using_dataset_voxel_um"

        self.cache = cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)
        self.bytes_fetched = 0

    def _chunk(self, idx: tuple[int, int, int]) -> np.ndarray | None:
        fp = self.cache / f"{idx[0]}_{idx[1]}_{idx[2]}.bin"
        if fp.exists():
            raw = fp.read_bytes()
        else:
            raw = http_get(f"{self.base_url}/{self.sep.join(map(str, idx))}") or b""
            fp.write_bytes(raw)
            self.bytes_fetched += len(raw)
        if not raw:
            return None
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.chunks)

    def sample_xyz(self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> np.ndarray:
        valid = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs) & (xs >= 0) & (ys >= 0) & (zs >= 0)
        out = np.zeros(xs.shape, dtype=np.float32)
        if not np.any(valid):
            return out
        lo = [
            max(0, int(np.floor(zs[valid].min())) - 1),
            max(0, int(np.floor(ys[valid].min())) - 1),
            max(0, int(np.floor(xs[valid].min())) - 1),
        ]
        hi = [
            min(self.shape[0], int(np.ceil(zs[valid].max())) + 2),
            min(self.shape[1], int(np.ceil(ys[valid].max())) + 2),
            min(self.shape[2], int(np.ceil(xs[valid].max())) + 2),
        ]
        box = np.full([hi[d] - lo[d] for d in range(3)], self.fill, dtype=np.uint8)
        ids = [
            (i, j, k)
            for i in range(lo[0] // self.chunks[0], (hi[0] - 1) // self.chunks[0] + 1)
            for j in range(lo[1] // self.chunks[1], (hi[1] - 1) // self.chunks[1] + 1)
            for k in range(lo[2] // self.chunks[2], (hi[2] - 1) // self.chunks[2] + 1)
        ]
        with ThreadPoolExecutor(4) as ex:
            for idx, c in zip(ids, ex.map(self._chunk, ids)):
                if c is None:
                    continue
                src_s, dst_s = [], []
                for d in range(3):
                    o = idx[d] * self.chunks[d]
                    s, e = max(lo[d], o), min(hi[d], o + self.chunks[d])
                    src_s.append(slice(s - o, e - o))
                    dst_s.append(slice(s - lo[d], e - lo[d]))
                box[tuple(dst_s)] = c[tuple(src_s)]
        coords = np.stack([zs[valid] - lo[0], ys[valid] - lo[1], xs[valid] - lo[2]], axis=0)
        out[valid] = map_coordinates(box.astype(np.float32), coords, order=1, mode="nearest")
        return out


def generate_figures(
    selected: list[dict[str, Any]],
    seg_results: list[dict[str, Any]],
    out_root: Path,
    fig_dir: Path,
    data_dir: Path,
) -> dict[str, Any]:
    """Generate 3 publication figures (v0.3.13 replay):
    - Fig 1: consistent matched-target speedup across ALL 12 bars (blue=ML, gray=1L);
    - Fig 2: side-by-side distortion heatmaps;
    - Fig 3: 128x128 crop upsampled 2x (256x256) with VISIBLE calibrated 1 mm scale bar on ALL 6 panels!
    """
    print("\n=== Step 6: Generating Figures & Matched-Volume Real S3 Micro-CT Visuals ===", flush=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Blind benchmark summary — ALL 12 bars plot true matched_energy_speedup!
    labels = [f"{r['scroll']}\n{r['seg_id'].split('-')[-1]}" for r in seg_results]
    in_ex = [r["input_uv"]["esd_area_mean"] - 2.0 for r in seg_results]
    hs_ex = [r["hslim_grid"]["esd_area_mean"] - 2.0 for r in seg_results]
    reds = [r["grid_mean_red_pct"] for r in seg_results]
    spds = [r["matched_energy_speedup"] for r in seg_results]
    tot_bad = sum(r["uv_flipped_tris"] + r["source_chart_flipped_tris"] for r in seg_results)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    idx = np.arange(len(labels))
    bw = 0.38
    ax1.bar(idx - bw / 2, in_ex, bw, label="Input grid (E_SD - 2)", color="#d95f02", alpha=0.88)
    ax1.bar(idx + bw / 2, hs_ex, bw, label="flatxyz v0.3.13 output grid", color="#1b9e77", alpha=0.92)
    ax1.set_yscale("log")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
    ax1.set_ylabel("Area-weighted Symmetric Dirichlet excess (E_SD - 2, log)")
    ax1.set_title(
        f"Replay Benchmark ({len(seg_results)} segs, {len(set(r['scroll'] for r in seg_results))} scrolls): "
        f"Median -{np.median(reds):.1f}% excess, {tot_bad} flips/reversals",
        fontsize=9.5,
    )
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    colors = ["#2b8cbe" if r["eligible_ml"] else "#999999" for r in seg_results]
    ax2.bar(idx, spds, 0.55, color=colors, alpha=0.9)
    ax2.axhline(1.0, color="black", ls="--", lw=1.0, label="1.0x (single-scale SLIM)")
    ml_spds = [r["matched_energy_speedup"] for r in seg_results if r["eligible_ml"]]
    if ml_spds:
        ax2.axhline(float(np.median(ml_spds)), color="#d95f02", ls=":", lw=1.5, label=f"Multi-level median {np.median(ml_spds):.2f}x")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
    ax2.set_ylabel("Matched-energy solve speedup vs Single-Scale SLIM (x)")
    ax2.set_title("Matched-Energy Solve Speedup (blue = MG-PCG multi-level, gray = 1-level)", fontsize=9.5)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_replay_benchmark_v3_13.png", dpi=160)
    plt.close(fig)

    # Select top 3 distinct blind scrolls with verified matched volume registration sorted by (-input_esd, scroll, seg_id)
    candidates = sorted(
        zip(selected, seg_results),
        key=lambda pr: (-float(pr[1]["input_uv"]["esd_area_mean"]), pr[0]["scroll"], pr[0]["seg_id"]),
    )
    vis_selected: list[tuple[dict[str, Any], dict[str, Any], VerifiedS3ZarrReader, str, float]] = []
    seen_ct_scrolls: set[str] = set()
    for seg, res in candidates:
        if len(vis_selected) >= 3:
            break
        sc = seg["scroll"]
        if sc in seen_ct_scrolls:
            continue
        scan_url = seg.get("scan")
        vox_um = seg.get("voxel_um")
        if not (isinstance(scan_url, str) and scan_url.startswith("http") and isinstance(vox_um, (int, float)) and math.isfinite(float(vox_um)) and float(vox_um) > 0):
            continue
        try:
            rdr = VerifiedS3ZarrReader(scan_url, data_dir / "zarr_vis_tmp" / sc, expected_voxel_um=float(vox_um))
            ix, iy, iz, _ = load_tifxyz_arrays(seg["local_dir"])
            v = np.isfinite(ix) & (ix >= 0) & (iy >= 0) & (iz >= 0)
            bmin_x, bmax_x = float(ix[v].min()), float(ix[v].max())
            bmin_y, bmax_y = float(iy[v].min()), float(iy[v].max())
            bmin_z, bmax_z = float(iz[v].min()), float(iz[v].max())
            if not (0 <= bmin_x < bmax_x < rdr.shape[2] and 0 <= bmin_y < bmax_y < rdr.shape[1] and 0 <= bmin_z < bmax_z < rdr.shape[0]):
                print(f"  [CT skip {sc}]: bbox out of volume shape {rdr.shape}", flush=True)
                continue
            vis_selected.append((seg, res, rdr, scan_url, float(vox_um)))
            seen_ct_scrolls.add(sc)
            print(f"  [CT REGISTERED {sc}/{seg['seg_id']}]: shape={rdr.shape} axes={rdr.axes} vox={vox_um:.3f}um ({rdr.pitch_cross_check_note})", flush=True)
        except Exception as exc:
            print(f"  [CT skip {sc}]: {exc}", flush=True)

    # Figure 2: Side-by-side distortion heatmaps
    if vis_selected:
        fig, axes = plt.subplots(len(vis_selected), 2, figsize=(11.5, 3.8 * len(vis_selected)), dpi=160)
        if len(vis_selected) == 1:
            axes = np.array([axes])
        for row_i, (seg, res, _, _, _) in enumerate(vis_selected):
            ix, iy, iz, _ = load_tifxyz_arrays(seg["local_dir"])
            out_d = out_root / f"{seg['scroll']}__{seg['seg_id']}" / "hslim"
            ox, oy, oz, om = load_tifxyz_arrays(out_d)
            in_map = _per_quad_esd_map(ix, iy, iz, res["input_step_vx"])
            out_map = _per_quad_esd_map(ox, oy, oz, 1.0 / float(om["scale"][0]))
            vmax = max(float(np.nanpercentile(in_map, 98)) if np.any(np.isfinite(in_map)) else 2.2, 2.02)
            im0 = axes[row_i, 0].imshow(in_map, vmin=2.0, vmax=vmax, cmap="magma")
            axes[row_i, 0].set_title(
                f"{seg['scroll']} ({seg['seg_id']}) Input\nmean E_SD={res['input_uv']['esd_area_mean']:.4f}",
                fontsize=8.5,
            )
            plt.colorbar(im0, ax=axes[row_i, 0], fraction=0.046, pad=0.04)
            im1 = axes[row_i, 1].imshow(out_map, vmin=2.0, vmax=vmax, cmap="magma")
            axes[row_i, 1].set_title(
                f"flatxyz v0.3.13 Output — mean E_SD={res['hslim_grid']['esd_area_mean']:.4f}\n"
                f"(-{res['grid_mean_red_pct']:.1f}%, {res['source_chart_flipped_tris']} reversals, {res['union_coverage_3d_area_frac']*100:.1f}% cov)",
                fontsize=8.5,
            )
            plt.colorbar(im1, ax=axes[row_i, 1], fraction=0.046, pad=0.04)
            for ax in axes[row_i]:
                ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout()
        fig.savefig(fig_dir / "fig2_distortion_heatmaps_v3_13.png", dpi=160)
        plt.close(fig)

    # Figure 3: 128x128 crop upsampled 2x (256x256) so true 1 mm bar (~105 px) is drawn on ALL 6 panels!
    ct_panels = []
    for seg, res, rdr, scan_url, vox_um in vis_selected:
        sc = seg["scroll"]
        ix, iy, iz, _ = load_tifxyz_arrays(seg["local_dir"])
        out_d = out_root / f"{sc}__{seg['seg_id']}" / "hslim"
        ox, oy, oz, om = load_tifxyz_arrays(out_d)
        step_in = float(res["input_step_vx"])
        step_out = 1.0 / float(om["scale"][0])

        in_map = _per_quad_esd_map(ix, iy, iz, step_in)
        in_ok = (
            np.isfinite(in_map)
            & (ix[:-1, :-1] >= 16) & (ix[:-1, :-1] < rdr.shape[2] - 16)
            & (iy[:-1, :-1] >= 16) & (iy[:-1, :-1] < rdr.shape[1] - 16)
            & (iz[:-1, :-1] >= 16) & (iz[:-1, :-1] < rdr.shape[0] - 16)
        )
        if not np.any(in_ok):
            continue
        rr, cc = np.nonzero(in_ok)
        quad_items = [(float(in_map[int(r), int(c)]), int(r), int(c)) for r, c in zip(rr, cc)]
        quad_items.sort(key=lambda t: (t[0], t[1], t[2]))
        pick_idx = int(math.floor(0.85 * (len(quad_items) - 1)))
        _, r_star, c_star = quad_items[pick_idx]
        lm = np.array([float(ix[r_star, c_star]), float(iy[r_star, c_star]), float(iz[r_star, c_star])])

        ov = np.isfinite(ox) & (ox >= 0) & (oy >= 0) & (oz >= 0)
        orr, occ = np.nonzero(ov)
        odists = np.sqrt((ox[orr, occ] - lm[0]) ** 2 + (oy[orr, occ] - lm[1]) ** 2 + (oz[orr, occ] - lm[2]) ** 2)
        jmin = int(np.argmin(odists))
        or_star, oc_star = int(orr[jmin]), int(occ[jmin])
        lm_offset_vx = float(odists[jmin])

        def render_crop_128_2x(gx, gy, gz, rc_i, cc_i):
            crop_h = min(128, gx.shape[0])
            crop_w = min(128, gx.shape[1])
            r0 = max(0, min(gx.shape[0] - crop_h, rc_i - crop_h // 2))
            c0 = max(0, min(gx.shape[1] - crop_w, cc_i - crop_w // 2))
            cx, cy, cz = gx[r0 : r0 + crop_h, c0 : c0 + crop_w], gy[r0 : r0 + crop_h, c0 : c0 + crop_w], gz[r0 : r0 + crop_h, c0 : c0 + crop_w]
            hr, hc = cx.shape
            rr_u = np.linspace(0, hr - 1, hr * 2)
            cc_u = np.linspace(0, hc - 1, hc * 2)
            gr, gc = np.meshgrid(rr_u, cc_u, indexing="ij")
            vm = ((cx >= 0) & (cy >= 0) & (cz >= 0) & np.isfinite(cx)).astype(np.float32)
            vm_u = map_coordinates(vm, [gr, gc], order=1, mode="nearest")
            xu = map_coordinates(np.where(vm > 0.5, cx, 0.0), [gr, gc], order=1, mode="nearest")
            yu = map_coordinates(np.where(vm > 0.5, cy, 0.0), [gr, gc], order=1, mode="nearest")
            zu = map_coordinates(np.where(vm > 0.5, cz, 0.0), [gr, gc], order=1, mode="nearest")
            ok = vm_u > 0.99
            return rdr.sample_xyz(np.where(ok, xu, -1.0), np.where(ok, yu, -1.0), np.where(ok, zu, -1.0)), hr, hc

        img_in, hr_in, hc_in = render_crop_128_2x(ix, iy, iz, r_star, c_star)
        img_out, hr_out, hc_out = render_crop_128_2x(ox, oy, oz, or_star, oc_star)

        eff_in = step_in * float(hc_in - 1) / float(2 * hc_in - 1)
        eff_out = step_out * float(hc_out - 1) / float(2 * hc_out - 1)
        bar_px_in = (1000.0 / vox_um) / eff_in
        bar_px_out = (1000.0 / vox_um) / eff_out
        drawn_in = bool(10.0 <= bar_px_in <= img_in.shape[1] * 0.85)
        drawn_out = bool(10.0 <= bar_px_out <= img_out.shape[1] * 0.85)

        ct_panels.append({
            "scroll": sc,
            "seg_id": seg["seg_id"],
            "scan_url": scan_url,
            "volume_shape_zyx": list(rdr.shape),
            "axes_verified": list(rdr.axes),
            "axes_explicit_zyx": (rdr.axes == ["z", "y", "x"]),
            "pitch_cross_check": rdr.pitch_cross_check_note,
            "bbox_registered": True,
            "vox_um": vox_um,
            "step_in_vx": step_in,
            "step_out_vx": step_out,
            "landmark_rc_in": [r_star, c_star],
            "landmark_offset_vx": lm_offset_vx,
            "crop_shape_in": [hr_in, hc_in],
            "crop_shape_out": [hr_out, hc_out],
            "scale_bar_1mm_px_in": float(bar_px_in),
            "scale_bar_1mm_px_out": float(bar_px_out),
            "scale_bar_drawn_in": drawn_in,
            "scale_bar_drawn_out": drawn_out,
            "bytes_fetched": rdr.bytes_fetched,
            "img_in": img_in,
            "img_out": img_out,
            "in_esd": float(res["input_uv"]["esd_area_mean"]),
            "out_esd": float(res["hslim_grid"]["esd_area_mean"]),
        })

    if ct_panels:
        fig, axes = plt.subplots(len(ct_panels), 2, figsize=(11.2, 4.5 * len(ct_panels)), dpi=160)
        if len(ct_panels) == 1:
            axes = np.array([axes])
        for i, cp in enumerate(ct_panels):
            for col_i, (img, label, step_vx, esd_v, bar_px, is_drawn) in enumerate([
                (cp["img_in"], "Before (Input)", cp["step_in_vx"], cp["in_esd"], cp["scale_bar_1mm_px_in"], cp["scale_bar_drawn_in"]),
                (cp["img_out"], f"After flatxyz v0.3.13 (nearest grid Δ={cp['landmark_offset_vx']:.1f} vx)", cp["step_out_vx"], cp["out_esd"], cp["scale_bar_1mm_px_out"], cp["scale_bar_drawn_out"]),
            ]):
                nz = img[img > 0]
                vmin, vmax = (np.percentile(nz, 2), np.percentile(nz, 99)) if len(nz) > 20 else (0, 255)
                axes[i, col_i].imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
                if is_drawn:
                    y0 = img.shape[0] - 16
                    axes[i, col_i].plot([14, 14 + bar_px], [y0, y0], color="#ffdd00", lw=3.2)
                    axes[i, col_i].text(14, y0 - 7, "1 mm", color="#ffdd00", fontsize=8.5, weight="bold")
                axes[i, col_i].set_title(
                    f"{cp['scroll']} ({cp['seg_id']}) — {label}\n"
                    f"E_SD={esd_v:.4f}, {cp['vox_um']:.2f} um/vx, step={step_vx:.2f} vx",
                    fontsize=8.2, pad=6,
                )
                axes[i, col_i].set_xticks([]); axes[i, col_i].set_yticks([])
        plt.tight_layout(pad=1.6)
        fig.savefig(fig_dir / "fig3_real_ct_before_after_v3_13.png", dpi=160)
        plt.close(fig)

    return {
        "ct_visuals": [{k: v for k, v in cp.items() if k not in ("img_in", "img_out")} for cp in ct_panels],
    }


def paired_bootstrap_ci(vals: np.ndarray, stat_fn, n_boot: int = 1000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(stat_fn(vals[idx]))
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def scroll_cluster_bootstrap_ci(scrolls: list[str], vals: np.ndarray, stat_fn, n_boot: int = 1000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(scrolls))
    by_s = {s: np.array([vals[i] for i, sc in enumerate(scrolls) if sc == s], dtype=np.float64) for s in uniq}
    k = len(uniq)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, k, size=k)
        boots[b] = float(stat_fn(np.concatenate([by_s[uniq[j]] for j in draw])))
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def exact_wtl(a: np.ndarray, b: np.ndarray) -> dict[str, int]:
    return {
        "won": int(np.sum(a < b)),
        "tied": int(np.sum(a == b)),
        "lost": int(np.sum(a > b)),
    }


def compute_summary_stats(seg_results: list[dict[str, Any]]) -> dict[str, Any]:
    scrolls = [r["scroll"] for r in seg_results]
    uv_red = np.array([r["uv_mean_red_pct"] for r in seg_results], dtype=np.float64)
    gr_red = np.array([r["grid_mean_red_pct"] for r in seg_results], dtype=np.float64)
    uv_p95_red = np.array([r["uv_p95_red_pct"] for r in seg_results], dtype=np.float64)
    gr_p95_red = np.array([r["grid_p95_red_pct"] for r in seg_results], dtype=np.float64)

    hs_m = np.array([r["hslim_uv_mean"] for r in seg_results], dtype=np.float64)
    ar_m = np.array([r["arap_uv_mean"] for r in seg_results], dtype=np.float64)
    ss_m = np.array([r["slim_uv_mean"] for r in seg_results], dtype=np.float64)
    hs_p99 = np.array([r["hslim_uv_p99"] for r in seg_results], dtype=np.float64)
    ar_p99 = np.array([r["arap_uv_p99"] for r in seg_results], dtype=np.float64)
    arap_diff = ar_m - hs_m

    ml_segs = [r for r in seg_results if r["eligible_ml"]]
    sl_segs = [r for r in seg_results if not r["eligible_ml"]]
    ml_spds = np.array([r["matched_energy_speedup"] for r in ml_segs], dtype=np.float64) if ml_segs else np.empty(0)
    ml_wall_spds = np.array([r["matched_energy_wall_speedup"] for r in ml_segs], dtype=np.float64) if ml_segs else np.empty(0)
    covs = np.array([r["union_coverage_3d_area_frac"] for r in seg_results], dtype=np.float64)

    def _worst(arr: np.ndarray, pick_min: bool = True) -> dict[str, Any]:
        j = int(np.argmin(arr) if pick_min else np.argmax(arr))
        return {"scroll": seg_results[j]["scroll"], "seg_id": seg_results[j]["seg_id"], "value": float(arr[j])}

    cis = {}
    for name, arr in [
        ("uv_mean_red_pct", uv_red),
        ("grid_mean_red_pct", gr_red),
        ("uv_p95_red_pct", uv_p95_red),
        ("grid_p95_red_pct", gr_p95_red),
        ("arap_uv_mean_diff", arap_diff),
    ]:
        cis[name] = {
            "median": float(np.median(arr)),
            "range": [float(np.min(arr)), float(np.max(arr))],
            "segment_ci95": paired_bootstrap_ci(arr, np.median),
            "scroll_cluster_ci95": scroll_cluster_bootstrap_ci(scrolls, arr, np.median),
        }

    return {
        "n_segments": len(seg_results),
        "n_distinct_scrolls": len(set(scrolls)),
        "n_ml_segments": len(ml_segs),
        "n_ml_distinct_scrolls": len(set(r["scroll"] for r in ml_segs)),
        "n_sl_segments": len(sl_segs),
        "bootstrap_cis": cis,
        "wtl_vs_input_uv": exact_wtl(hs_m, np.array([r["input_uv"]["esd_area_mean"] for r in seg_results])),
        "wtl_vs_input_grid": exact_wtl(np.array([r["hslim_grid"]["esd_area_mean"] for r in seg_results]), np.array([r["input_uv"]["esd_area_mean"] for r in seg_results])),
        "wtl_vs_arap_uv_mean": exact_wtl(hs_m, ar_m),
        "wtl_vs_arap_uv_p99": exact_wtl(hs_p99, ar_p99),
        "arap_joint_win_mean_and_le_p99": int(np.sum((hs_m < ar_m) & (hs_p99 <= ar_p99))),
        "wtl_vs_slim_uv_mean": exact_wtl(hs_m, ss_m),
        "ml_matched_energy_speedup_median": float(np.median(ml_spds)) if len(ml_spds) else None,
        "ml_matched_energy_speedup_range": [float(np.min(ml_spds)), float(np.max(ml_spds))] if len(ml_spds) else None,
        "ml_matched_energy_wall_speedup_median": float(np.median(ml_wall_spds)) if len(ml_wall_spds) else None,
        "ml_matched_energy_wall_speedup_range": [float(np.min(ml_wall_spds)), float(np.max(ml_wall_spds))] if len(ml_wall_spds) else None,
        "union_coverage_range": [float(np.min(covs)), float(np.max(covs))],
        "worst_single_segment": {
            "uv_mean_red_pct": _worst(uv_red, pick_min=True),
            "grid_mean_red_pct": _worst(gr_red, pick_min=True),
            "union_coverage_3d_area_frac": _worst(covs, pick_min=True),
            "arap_uv_mean_diff": _worst(arap_diff, pick_min=True),
            "ml_matched_energy_speedup": (
                {
                    "scroll": ml_segs[int(np.argmin(ml_spds))]["scroll"],
                    "seg_id": ml_segs[int(np.argmin(ml_spds))]["seg_id"],
                    "value": float(np.min(ml_spds)),
                }
                if len(ml_spds) else None
            ),
        },
    }


def _fmt_outward_pct_range(pair: list[float]) -> str:
    lo = math.floor(float(pair[0]) * 100.0) / 100.0
    hi = math.ceil(float(pair[1]) * 100.0) / 100.0
    return f"{lo:.2f}%..{hi:.2f}%"


def print_benchmark_table(json_path: Path) -> None:
    """Reproducible Markdown summary table printed directly from heldout_flatxyz_v3_1_results.json."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ver = data.get("version", "0.3.1")
    segs = data["blind_segments"]
    st = data["summary_stats"]
    v = data["verdict_result"]
    title_kind = "Archived Blind Benchmark Summary" if ver == "0.3.1" else "Replay Benchmark Summary"
    print(f"# flatxyz v{ver} {title_kind} — Verdict: {v['verdict']} ({v['action']})\n")
    print("| Scroll | Full Segment ID | Tris | ML | Input E_SD | H-SLIM UV | H-SLIM Grid | Grid Red % | Fair ARAP UV | Matched-E Solve Spd | 1L Solve/Wall Ratio | Rev | Cov % |")
    print("|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in segs:
        sl_col = "-" if r["eligible_ml"] else f"{r['single_level_solve_ratio']:.3f}/{r['single_level_wall_ratio']:.3f}"
        print(
            f"| {r['scroll']} | `{r['seg_id']}` | {r['num_tris']:,} | {'Y' if r['eligible_ml'] else 'N'} | "
            f"{r['input_uv']['esd_area_mean']:.4f} | {r['hslim_uv_mean']:.4f} | {r['hslim_grid']['esd_area_mean']:.4f} | "
            f"{r['grid_mean_red_pct']:.1f}% | {r['arap_uv_mean']:.4f} | {r['matched_energy_speedup']:.2f}x | "
            f"{sl_col} | {r['source_chart_flipped_tris']} | {r['union_coverage_3d_area_frac']*100:.2f}% |"
        )
    print("\n## Pooled Statistics")
    cis = st["bootstrap_cis"]
    print(f"- Segments / Distinct Scrolls: {st['n_segments']} / {st['n_distinct_scrolls']} (Multi-level: {st['n_ml_segments']} across {st['n_ml_distinct_scrolls']} scrolls)")
    print(f"- UV Mean Excess Reduction: median {cis['uv_mean_red_pct']['median']:.2f}% (outward-bounded range {_fmt_outward_pct_range(cis['uv_mean_red_pct']['range'])}, seg 95% CI {cis['uv_mean_red_pct']['segment_ci95']}, scroll 95% CI {cis['uv_mean_red_pct']['scroll_cluster_ci95']})")
    print(f"- Grid Mean Excess Reduction: median {cis['grid_mean_red_pct']['median']:.2f}% (outward-bounded range {_fmt_outward_pct_range(cis['grid_mean_red_pct']['range'])}, seg 95% CI {cis['grid_mean_red_pct']['segment_ci95']}, scroll 95% CI {cis['grid_mean_red_pct']['scroll_cluster_ci95']})")
    print(f"- vs Fair ARAP UV Mean (W/T/L): {st['wtl_vs_arap_uv_mean']} | UV P99 (W/T/L): {st['wtl_vs_arap_uv_p99']}")
    print(f"- vs Single-Scale SLIM UV Mean (W/T/L): {st['wtl_vs_slim_uv_mean']} | ML Matched-Energy Solve Speedup: median {st['ml_matched_energy_speedup_median']:.2f}x (range {st['ml_matched_energy_speedup_range']}) | Wall Speedup: median {st['ml_matched_energy_wall_speedup_median']:.2f}x")
    print(f"- Worst Single Segment: {st['worst_single_segment']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="flatxyz v0.3.13 Reproducible Benchmark Replay & Table Printer")
    ap.add_argument("--print-table", type=Path, default=None, help="Print Markdown table from saved JSON and exit")
    ap.add_argument("--scipy-worker", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--scipy-max-iters", type=int, default=20, help=argparse.SUPPRESS)
    ap.add_argument("--scipy-rel-tol", type=float, default=1e-3, help=argparse.SUPPRESS)
    ap.add_argument("--scipy-rasterize", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--snapshot", type=Path, default=ROOT / "benchmarks" / "manifests" / "v030_blind_sources_snapshot_v2.json")
    ap.add_argument("--shard-map", type=Path, default=ROOT / "benchmarks" / "manifests" / "atlas15k_v031_untouched_shard_map.json")
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "data" / "heldout_flatxyz_v3_13")
    ap.add_argument("--out-json", type=Path, default=ROOT / "benchmarks" / "results" / "heldout_flatxyz_v3_13_results.json")
    ap.add_argument("--fig-dir", type=Path, default=ROOT.parent / "data" / "heldout_flatxyz_v3_13" / "figures")
    ap.add_argument("--binary", type=Path, default=None)
    args = ap.parse_args()

    if args.scipy_worker is not None:
        return _scipy_worker_main(args.scipy_worker, args.scipy_max_iters, args.scipy_rel_tol, args.scipy_rasterize)

    if args.print_table is not None:
        print_benchmark_table(args.print_table)
        return 0

    exe = args.binary or default_binary_path()
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    shard_map_doc = json.loads(args.shard_map.read_text(encoding="utf-8"))

    args.data_dir.mkdir(parents=True, exist_ok=True)
    out_root = args.data_dir / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)

    t_start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    selected, rejections = select_blind_segments_v031(snapshot, shard_map_doc, args.data_dir)
    n_distinct = len({s["scroll"] for s in selected})
    if len(selected) != 12 or n_distinct < 7:
        abort_out = {
            "version": "0.3.13",
            "started_utc": t_start_utc,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "selected_count": len(selected),
            "distinct_scrolls": n_distinct,
            "rejections": rejections,
            "verdict_result": {
                "verdict": "INCONCLUSIVE",
                "action": "NOT YET",
                "inconclusive_reasons": [f"Selection yielded {len(selected)} segments across {n_distinct} scrolls (need 12 across >= 7)"],
            },
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(abort_out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("ABORTED AS INCONCLUSIVE:", abort_out["verdict_result"])
        return 0

    # Write pre-solve locked input manifest to disk BEFORE invoking ANY solver!
    locked_manifest = [{k: v for k, v in s.items() if k != "local_dir"} for s in selected]
    lock_file = args.data_dir / "locked_replay_inputs_v3_13.json"
    lock_file.write_text(
        json.dumps({"locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "inputs": locked_manifest}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nLocked 12 replay segments across {n_distinct} scrolls -> {lock_file}\n", flush=True)

    print("=== Step 2: Evaluating All 12 Pinned Replay Segments ===", flush=True)
    seg_results = [evaluate_blind_segment(exe, seg, out_root) for seg in selected]

    scipy_rows = run_scipy_parity(exe, selected, seg_results, out_root)
    warp_rows = run_fixed_vertex_warps(exe, selected, out_root)
    scale_1m = run_scalability_pherc1667(exe, args.data_dir, out_root)
    fig_meta = generate_figures(selected, seg_results, out_root, args.fig_dir, args.data_dir)
    summary_stats = compute_summary_stats(seg_results)

    report_payload = {
        "version": "0.3.13",
        "started_utc": t_start_utc,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary_sha256": sha256_file(exe),
        "snapshot_sha256": sha256_file(args.snapshot),
        "shard_map_sha256": sha256_file(args.shard_map),
        "locked_manifest_sha256": sha256_file(lock_file),
        "solver_defaults": SOLVER_DEFAULTS,
        "locked_blind_inputs": locked_manifest,
        "selection_rejections": rejections,
        "blind_segments": seg_results,
        "scipy_parity": scipy_rows,
        "warps": warp_rows,
        "scalability_pherc1667": scale_1m,
        "ct_visuals": fig_meta["ct_visuals"],
        "bootstrap_cis": summary_stats["bootstrap_cis"],
        "summary_stats": summary_stats,
    }
    verdict_res = evaluate_v030_verdict(report_payload)
    report_payload["verdict_result"] = verdict_res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\n============================================================")
    print(f"FINAL BENCHMARK VERDICT: {verdict_res['verdict']} ({verdict_res['action']})")
    print("Checks:", json.dumps(verdict_res["checks"], indent=2, allow_nan=False))
    if verdict_res["fail_reasons"]:
        print("FAIL reasons:", verdict_res["fail_reasons"])
    if verdict_res["inconclusive_reasons"]:
        print("INCONCLUSIVE reasons:", verdict_res["inconclusive_reasons"])
    print(f"Saved: {args.out_json}")
    print("============================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
