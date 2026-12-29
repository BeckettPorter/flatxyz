"""Python CLI wrapper for flatxyz handling compressed/uncompressed TIFFs, masks,
strict RFC-8259 metadata parsing/preservation, completed-candidate argv-safe UUID fallback,
raw byte provenance, correspondence/trace exports, and overwrite protection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

MAX_INPUT_JSON_DEPTH = 128


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token}")


def _is_json_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


MAX_ARGV_UUID_BYTES = 256


def _argv_safe_uuid(val: Any) -> str | None:
    """Return val if it can be safely transported as a UTF-8 OS command-line argument (no NUL,
    no unpaired UTF-16 surrogates, and <= MAX_ARGV_UUID_BYTES to avoid Windows WinError 206);
    otherwise return None so callers fall back safely while retaining original metadata in provenance.
    """
    if not isinstance(val, str) or not val or "\x00" in val:
        return None
    try:
        encoded = val.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return None
    if len(encoded) > MAX_ARGV_UUID_BYTES:
        return None
    return val


def _pick_default_uuid(meta_uuid: Any, dir_name: str) -> str:
    """Validate each completed `<base>_flatxyz` candidate against the wrapper's 256-byte
    argv-safe limit (trying metadata uuid, directory name, then constant fallback).
    """
    for base in (meta_uuid, dir_name, "flatxyz"):
        if isinstance(base, str) and base:
            cand = f"{base}_flatxyz"
            if _argv_safe_uuid(cand) is not None:
                return cand
    return "flatxyz_out"


def _json_container_depth(obj: Any) -> int:
    if not isinstance(obj, (dict, list)):
        return 0
    max_d = 0
    stack: list[tuple[Any, int]] = [(obj, 1)]
    while stack:
        cur, d = stack.pop()
        if d > max_d:
            max_d = d
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, d + 1))
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, d + 1))
    return max_d


def _has_nonfinite_float(obj: Any) -> bool:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float) and not math.isfinite(cur):
            return True
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return False


def _parse_strict_meta_json(raw: str) -> tuple[dict[str, Any], bool]:
    """Parse meta.json using strict RFC-8259 rules matching native Rust tiff_io.rs:
    - Only ASCII JSON whitespace (space, tab, CR, LF) may surround the root object.
    - Rejects non-RFC-8259 bare NaN/Infinity/-Infinity constants.
    - Enforces MAX_INPUT_JSON_DEPTH (128) container nesting depth.
    Returns (meta_dict, is_valid). Invalid inputs return ({"_invalid_raw": raw}, False).
    """
    trimmed = raw.strip(" \t\r\n")
    if not (trimmed.startswith("{") and trimmed.endswith("}")):
        return {"_invalid_raw": raw}, False
    try:
        parsed = json.loads(trimmed, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return {"_invalid_raw": raw}, False
    if not isinstance(parsed, dict) or _json_container_depth(parsed) > MAX_INPUT_JSON_DEPTH:
        return {"_invalid_raw": raw}, False
    return parsed, True


def default_binary_path() -> Path:
    env_bin = os.environ.get("FLATXYZ_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists():
            return p
    root = Path(__file__).resolve().parent.parent
    exe = root / "target" / "release" / ("flatxyz.exe" if os.name == "nt" else "flatxyz")
    if exe.exists():
        return exe
    which = shutil.which("flatxyz")
    if which:
        return Path(which)
    raise FileNotFoundError(
        f"flatxyz binary not found at {exe} (or FLATXYZ_BIN / PATH). Build with `cargo build --release`."
    )


def write_fxyz_bin(path: Path, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Path:
    """Write a (H, W) float32 xyz grid in flatxyz's fast binary .fxyz format."""
    xf = np.ascontiguousarray(x, dtype="<f4")
    yf = np.ascontiguousarray(y, dtype="<f4")
    zf = np.ascontiguousarray(z, dtype="<f4")
    if xf.shape != yf.shape or xf.shape != zf.shape or xf.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays, got {xf.shape}, {yf.shape}, {zf.shape}")
    h, w = xf.shape
    with open(path, "wb") as f:
        f.write(b"FXYZ")
        f.write(struct.pack("<II", h, w))
        f.write(xf.tobytes())
        f.write(yf.tobytes())
        f.write(zf.tobytes())
    return path


def load_tifxyz_arrays(tifxyz_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load x.tif, y.tif, z.tif (any Pillow-supported TIFF compression), strict mask, and meta.json.
    Enforces strict RFC-8259 parsing and MAX_INPUT_JSON_DEPTH=128 matching native Rust; malformed or
    over-deep metadata is stored safely under `{"_invalid_raw": ...}` rather than crashing.
    """
    p = Path(tifxyz_dir)
    x = np.array(Image.open(p / "x.tif"), dtype=np.float32)
    y = np.array(Image.open(p / "y.tif"), dtype=np.float32)
    z = np.array(Image.open(p / "z.tif"), dtype=np.float32)
    if x.shape != y.shape or x.shape != z.shape or x.ndim != 2:
        raise ValueError(f"Mismatched x/y/z shapes in {p}: {x.shape}, {y.shape}, {z.shape}")
    mask_p = p / "mask.tif"
    if mask_p.exists():
        m = np.array(Image.open(mask_p))
        if m.shape != x.shape:
            raise ValueError(f"mask.tif shape {m.shape} does not match x/y/z shape {x.shape} in {p}")
        inv = m == 0
        x[inv] = -1.0
        y[inv] = -1.0
        z[inv] = -1.0
    meta_p = p / "meta.json"
    meta: dict[str, Any] = {}
    if meta_p.exists():
        raw = meta_p.read_bytes().decode("utf-8", errors="replace")
        meta, _ = _parse_strict_meta_json(raw)
    return x, y, z, meta


def _run_subprocess_with_thread_telemetry(
    cmd: list[str],
    track_threads: bool = False,
) -> tuple[subprocess.CompletedProcess[str], int | None]:
    if not track_threads:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc, None

    try:
        import psutil
    except ImportError:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc, None

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    max_thr = 1
    try:
        ps = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                t = ps.num_threads()
                if t > max_thr:
                    max_thr = t
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(0.005)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    out, err = p.communicate()
    cp = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    return cp, max_thr


def _stage_meta_bytes(
    source_meta: dict[str, Any] | None,
    source_meta_raw: str | None,
    source_meta_raw_bytes: bytes | None,
) -> bytes | None:
    """Serialize or forward raw metadata bytes without newline translation."""
    if source_meta_raw_bytes is not None:
        return source_meta_raw_bytes
    if source_meta_raw is not None:
        return source_meta_raw.encode("utf-8", errors="replace")
    if source_meta is None:
        return None
    if "_invalid_raw" in source_meta and len(source_meta) == 1:
        return str(source_meta["_invalid_raw"]).encode("utf-8", errors="replace")
    if _has_nonfinite_float(source_meta) or _json_container_depth(source_meta) > MAX_INPUT_JSON_DEPTH:
        return repr(source_meta).encode("utf-8", errors="replace")
    try:
        return (json.dumps(source_meta, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError):
        return repr(source_meta).encode("utf-8", errors="replace")


def flatten_tifxyz_arrays(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    out_dir: str | Path,
    mode: str = "hslim",
    iters: int = 20,
    pcg_iters: int = 80,
    pcg_tol: float = 5e-2,
    rel_tol: float = 1e-3,
    target_esd: float | None = None,
    threads: int = 4,
    levels: int = 4,
    step: float | None = None,
    input_scale: tuple[float, float] | list[float] | None = None,
    init_uv: Path | None = None,
    export_uv: Path | None = None,
    export_corresp: Path | None = None,
    export_level_init: Path | None = None,
    trace_json: Path | None = None,
    align_z: bool = False,
    uuid: str = "flatxyz_out",
    overwrite: bool = False,
    write_tifxyz: bool = True,
    source_meta: dict[str, Any] | None = None,
    source_meta_raw: str | None = None,
    source_meta_raw_bytes: bytes | None = None,
    binary: Path | None = None,
    track_threads: bool = False,
    crease_opt: bool = True,
    chord_guard: bool = True,
) -> dict[str, Any]:
    """Run native Rust flatxyz on float32 (x, y, z) arrays and return parsed metrics JSON."""
    exe = binary or default_binary_path()
    out_p = Path(out_dir)

    if not overwrite:
        if write_tifxyz and out_p.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output path {out_p} (pass overwrite=True)"
            )
        for label, fp in [
            ("export_uv", export_uv),
            ("export_corresp", export_corresp),
            ("export_level_init", export_level_init),
            ("trace_json", trace_json),
        ]:
            if fp is not None and Path(fp).exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing {label} file {fp} (pass overwrite=True)"
                )

    safe_uuid = _argv_safe_uuid(uuid)
    if safe_uuid is None:
        raise ValueError(f"uuid must be a non-empty UTF-8 string <= {MAX_ARGV_UUID_BYTES} bytes without NUL or unpaired surrogates")

    explicit_scale: tuple[float, float] | None = None
    if input_scale is not None:
        if not (
            isinstance(input_scale, (list, tuple))
            and len(input_scale) == 2
            and _is_json_number(input_scale[0])
            and _is_json_number(input_scale[1])
        ):
            raise ValueError(f"input_scale must be two positive finite numbers, got {input_scale!r}")
        sx, sy = float(input_scale[0]), float(input_scale[1])
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError(f"input_scale must be positive, got {input_scale!r}")
        explicit_scale = (sx, sy)

    meta_bytes = _stage_meta_bytes(source_meta, source_meta_raw, source_meta_raw_bytes)

    with tempfile.TemporaryDirectory(prefix="flatxyz_") as td:
        td_p = Path(td)
        if meta_bytes is not None or explicit_scale is not None:
            # Stage uncompressed tifxyz dir preserving exact raw meta.json bytes (no CRLF translation)
            # so native Rust runs the identical RFC-8259 scale extraction & provenance codepath.
            in_stage = td_p / "input_tifxyz"
            in_stage.mkdir()
            Image.fromarray(np.ascontiguousarray(x, dtype=np.float32), mode="F").save(in_stage / "x.tif")
            Image.fromarray(np.ascontiguousarray(y, dtype=np.float32), mode="F").save(in_stage / "y.tif")
            Image.fromarray(np.ascontiguousarray(z, dtype=np.float32), mode="F").save(in_stage / "z.tif")
            if meta_bytes is not None:
                (in_stage / "meta.json").write_bytes(meta_bytes)
            elif explicit_scale is not None:
                (in_stage / "meta.json").write_bytes(
                    (json.dumps({"format": "tifxyz", "scale": [explicit_scale[0], explicit_scale[1]]}, allow_nan=False) + "\n").encode("utf-8")
                )
            in_arg = str(in_stage)
        else:
            fxyz_path = td_p / "input.fxyz"
            write_fxyz_bin(fxyz_path, x, y, z)
            in_arg = str(fxyz_path)

        cmd = [
            str(exe),
            in_arg,
            str(out_p),
            "--mode", mode,
            "--iters", str(iters),
            "--pcg-iters", str(pcg_iters),
            "--pcg-tol", str(pcg_tol),
            "--rel-tol", str(rel_tol),
            "--threads", str(min(4, max(1, threads))),
            "--levels", str(levels),
            "--uuid", safe_uuid,
        ]
        if explicit_scale is not None and meta_bytes is not None:
            cmd.extend(["--input-scale", f"{explicit_scale[0]!r},{explicit_scale[1]!r}"])
        if target_esd is not None:
            cmd.extend(["--target-esd", repr(float(target_esd))])
        if step is not None:
            cmd.extend(["--step", repr(float(step))])
        if init_uv is not None:
            cmd.extend(["--init-uv", str(init_uv)])
        if export_uv is not None:
            cmd.extend(["--export-uv", str(export_uv)])
        if export_corresp is not None:
            cmd.extend(["--export-corresp", str(export_corresp)])
        if export_level_init is not None:
            cmd.extend(["--export-level-init", str(export_level_init)])
        if trace_json is not None:
            cmd.extend(["--trace-json", str(trace_json)])
        cmd.append("--align-z" if align_z else "--no-align-z")
        if not crease_opt:
            cmd.append("--no-crease-opt")
        if not chord_guard:
            cmd.append("--no-chord-guard")
        if overwrite:
            cmd.append("--overwrite")
        if not write_tifxyz:
            cmd.append("--no-write-tifxyz")

        proc, max_thr = _run_subprocess_with_thread_telemetry(cmd, track_threads=track_threads)
        if proc.returncode != 0:
            raise RuntimeError(f"flatxyz failed (rc={proc.returncode}): {proc.stderr.strip()}")
        line = proc.stdout.strip().splitlines()[-1]
        res = json.loads(line, parse_constant=_reject_json_constant)
        if max_thr is not None:
            res["max_observed_threads"] = int(max_thr)

    return res


def flatten_tifxyz_dir(
    in_dir: str | Path,
    out_dir: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Load any VC3D tifxyz directory (uncompressed or compressed TIFFs) and flatten via Rust flatxyz."""
    in_p = Path(in_dir)
    out_p = Path(out_dir)
    if not kwargs.get("overwrite", False) and kwargs.get("write_tifxyz", True):
        if in_p.resolve() == out_p.resolve():
            raise ValueError("Refusing to overwrite input directory in place (pass overwrite=True)")
        if out_p.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output directory {out_p} (pass overwrite=True)"
            )
    x, y, z, meta = load_tifxyz_arrays(in_p)
    meta_p = in_p / "meta.json"
    raw_meta_bytes = meta_p.read_bytes() if meta_p.exists() else None
    kwargs.setdefault("uuid", _pick_default_uuid(meta.get("uuid"), in_p.name))
    if "source_meta" not in kwargs and "source_meta_raw" not in kwargs and "source_meta_raw_bytes" not in kwargs:
        if raw_meta_bytes is not None:
            kwargs["source_meta_raw_bytes"] = raw_meta_bytes
        elif meta:
            kwargs["source_meta"] = meta
    return flatten_tifxyz_arrays(x, y, z, out_p, **kwargs)


def _parse_scale_arg(raw: str) -> tuple[float, float]:
    parts = raw.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--input-scale expects two comma-separated positive numbers sx,sy")
    try:
        sx, sy = float(parts[0].strip()), float(parts[1].strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid --input-scale: {exc}") from exc
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0.0 and sy > 0.0):
        raise argparse.ArgumentTypeError("--input-scale values must be finite and > 0")
    return (sx, sy)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flatxyz-py", description="Python wrapper for native Rust flatxyz SLIM flattener")
    ap.add_argument("input_dir", help="Input VC3D tifxyz directory")
    ap.add_argument("output_dir", help="Output VC3D tifxyz directory")
    ap.add_argument("--mode", choices=["hslim", "slim", "arap"], default="hslim")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pcg-iters", type=int, default=80)
    ap.add_argument("--pcg-tol", type=float, default=5e-2)
    ap.add_argument("--rel-tol", type=float, default=1e-3)
    ap.add_argument("--target-esd", type=float, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--step", type=float, default=None)
    ap.add_argument("--input-scale", type=_parse_scale_arg, default=None, help="Override declared input scale sx,sy")
    ap.add_argument("--init-uv", type=Path, default=None)
    ap.add_argument("--export-uv", type=Path, default=None)
    ap.add_argument("--export-corresp", type=Path, default=None)
    ap.add_argument("--export-level-init", type=Path, default=None)
    ap.add_argument("--trace-json", type=Path, default=None)
    align_grp = ap.add_mutually_exclusive_group()
    align_grp.add_argument(
        "--align-z",
        dest="align_z",
        action="store_true",
        help="Opt-in rigid scroll-Z orientation alignment (+Z along +v rows)",
    )
    align_grp.add_argument(
        "--no-align-z",
        dest="align_z",
        action="store_false",
        help="Preserve solver/input orientation without forced +Z rotation (default)",
    )
    ap.set_defaults(align_z=False)
    ap.add_argument("--no-crease-opt", action="store_true", help="Disable on-surface crease-ridge UV refinement")
    ap.add_argument("--no-chord-guard", action="store_true", help="Disable Pass 2 collapsed-chord guard")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-write-tifxyz", action="store_true")
    args = ap.parse_args(argv)

    res = flatten_tifxyz_dir(
        args.input_dir,
        args.output_dir,
        mode=args.mode,
        iters=args.iters,
        pcg_iters=args.pcg_iters,
        pcg_tol=args.pcg_tol,
        rel_tol=args.rel_tol,
        target_esd=args.target_esd,
        threads=args.threads,
        levels=args.levels,
        step=args.step,
        input_scale=args.input_scale,
        init_uv=args.init_uv,
        export_uv=args.export_uv,
        export_corresp=args.export_corresp,
        export_level_init=args.export_level_init,
        trace_json=args.trace_json,
        align_z=args.align_z,
        crease_opt=not args.no_crease_opt,
        chord_guard=not args.no_chord_guard,
        overwrite=args.overwrite,
        write_tifxyz=not args.no_write_tifxyz,
    )
    print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
