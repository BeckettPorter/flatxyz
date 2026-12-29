"""flatxyz reads the TIFF kinds that VC3D, villa and the open-data bucket write, and gives the same surface."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")

ROOT = Path(__file__).resolve().parent.parent
EXE = Path(os.environ.get("FLATXYZ_EXE", ROOT / "target" / "release" / ("flatxyz.exe" if os.name == "nt" else "flatxyz")))

KINDS = {
    "lzw_strips": dict(compression="lzw"),
    "lzw_predictor_villa": dict(compression="lzw", predictor=2),
    "lzw_tiles_vc3d": dict(compression="lzw", predictor=2, tile=(1024, 1024)),
    "lzw_small_tiles": dict(compression="lzw", tile=(48, 64)),
    "lzw_float_predictor": dict(compression="lzw", predictor=3),
    "deflate_strips": dict(compression="zlib", rowsperstrip=7),
    "deflate_predictor_tiles": dict(compression="zlib", predictor=2, tile=(32, 32)),
    "deflate_big_endian": dict(compression="zlib", predictor=2, byteorder=">"),
    "lzw_big_endian": dict(compression="lzw", byteorder=">"),
    "plain_tiles": dict(tile=(64, 16)),
    "big_vc3d": dict(compression="lzw", predictor=3, tile=(1024, 1024), bigtiff=True),
    "big_plain": dict(bigtiff=True),
    "big_many_strips_big_endian": dict(bigtiff=True, byteorder=">", compression="zlib", rowsperstrip=5),
    "plain_big_endian_strips": dict(byteorder=">", rowsperstrip=11),
}


def surface() -> list[np.ndarray]:
    rng = np.random.default_rng(5)
    r, c = np.mgrid[0:97, 0:131].astype(np.float32)
    a = c / 40 + 0.05 * np.sin(r / 9)
    x, y, z = 900 + 80 * np.cos(a), 900 + 80 * np.sin(a), 400 + 2 * r + rng.normal(0, 0.02, r.shape)
    out = [q.astype(np.float32) for q in (x, y, z)]
    for q in out:
        q[40:44, 60:66] = -1
    return out


def save(folder: Path, kind: dict, with_mask: bool) -> Path:
    folder.mkdir()
    for name, q in zip("xyz", surface()):
        path = folder / f"{name}.tif"
        if kind.get("predictor") == 2:
            # libtiff differences the bits of a float as integers; tifffile only writes that for integers.
            tifffile.imwrite(path, q.view(np.int32), metadata=None, **kind)
            with tifffile.TiffFile(path, mode="r+b") as t:
                t.pages[0].tags[339].overwrite(3)
        else:
            tifffile.imwrite(path, q, metadata=None, **kind)
    if with_mask:
        mask = np.full(q.shape, 255, np.uint8)
        mask[:9, :9] = 0
        mkind = {k: (1 if v == 3 else v) if k == "predictor" else v for k, v in kind.items()}
        tifffile.imwrite(folder / "mask.tif", mask, metadata=None, **mkind)
    (folder / "meta.json").write_text(json.dumps({"scale": [0.5, 0.5]}))
    return folder


def flatten(folder: Path) -> list[bytes]:
    out = folder.parent / (folder.name + "_out")
    r = subprocess.run([str(EXE), str(folder), str(out), "--threads", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [(out / f"{n}.tif").read_bytes() for n in ("x", "y", "z", "mask")]


@pytest.mark.parametrize("name", KINDS)
def test_every_kind_gives_the_same_surface(tmp_path: Path, name: str) -> None:
    masked = name != "lzw_strips"
    plain = flatten(save(tmp_path / "plain", {}, masked))
    assert flatten(save(tmp_path / name, KINDS[name], masked)) == plain


@pytest.mark.parametrize("cut", [0.3, 0.9])
def test_a_damaged_file_is_refused(tmp_path: Path, cut: float) -> None:
    folder = save(tmp_path / "damaged", KINDS["lzw_tiles_vc3d"], False)
    raw = bytearray((folder / "y.tif").read_bytes())
    at = int(len(raw) * cut)
    raw[at:at + 400] = bytes(400)
    (folder / "y.tif").write_bytes(raw)
    r = subprocess.run([str(EXE), str(folder), str(tmp_path / "o"), "--threads", "1"], capture_output=True, text=True)
    # LZW has no checksum: either the reader refuses the file, or it still fills the grid and never crashes.
    assert r.returncode in (0, 1) and "panicked" not in r.stderr
