"""The bundled scroll patch must come out the same on every platform (Windows, Linux, macOS)."""
import json
import os
from pathlib import Path
import subprocess

from flatxyz_py.cli import default_binary_path

ROOT = Path(__file__).resolve().parent.parent


def test_bundled_patch(tmp_path: Path) -> None:
    exe = Path(os.environ.get("FLATXYZ_EXE") or default_binary_path())
    out = tmp_path / "flat.tifxyz"
    r = subprocess.run([str(exe), str(ROOT / "examples" / "PHerc0175B.tifxyz"), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    # Reference: v0.3.20 deterministic build (cross-platform byte-identical).
    assert abs(d["input_esd_mean"] - 2.079725) < 1e-6
    assert abs(d["grid_esd_mean"] - 2.013236) < 1e-4
    assert abs(d["out_valid_cells"] - 47446) <= 10
    assert d["align_z"] is False
    assert d["rotation_deg"] == 0.0
    assert d["uv_flipped_tris"] == 0 and d["grid_flipped_tris"] == 0 and d["source_chart_flipped_tris"] == 0
    assert d["displaced_uv_inversions"] == 0
    assert json.loads((out / "meta.json").read_text())["isometry"]["version"] == 1
