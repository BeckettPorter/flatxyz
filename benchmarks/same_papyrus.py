"""Distortion of two flattened grids on the papyrus that BOTH keep.

Each output grid is mapped back onto the source surface (nearest point on the input mesh). A lattice of
Q x Q points per source quad then asks at every point: which face of tool A covers it, which of tool B,
and how distorted is each face (E_SD, 2.0 = isometric). Every number is an average over the SAME points
with the SAME weights (3D area of the source triangle), so a tool gains nothing by dropping hard area.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

Q = 4                      # lattice points per source quad and axis
OFF = (0.37, 0.61)         # lattice offset, keeps points off the grid lines and diagonals
MAX_SPAN = 4.0             # a face whose image on the source is wider than this many cells is "not assignable"


def valid(x, y, z):
    return np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0) & (y >= 0) & (z >= 0)


def faces_of(x, y, z):
    """Triangles as the repo's own evaluator builds them (full quads split 00-11, 3-corner quads kept)."""
    v = valid(x, y, z); h, w = v.shape
    a, b, c, d = v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]
    idx = np.arange(h * w).reshape(h, w)
    i00, i01, i11, i10 = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    out = []
    m = a & b & c & d
    out += [np.stack([i00[m], i01[m], i11[m]], 1), np.stack([i00[m], i11[m], i10[m]], 1)]
    for need, tri in (((a & b & d & ~c), (i00, i01, i10)), ((b & c & d & ~a), (i01, i11, i10)),
                      ((a & b & c & ~d), (i00, i01, i11)), ((a & c & d & ~b), (i00, i11, i10))):
        out.append(np.stack([t[need] for t in tri], 1))
    f = np.concatenate(out)
    p = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float64)
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    L = np.maximum(np.linalg.norm(e1, axis=1), np.maximum(np.linalg.norm(e2, axis=1), np.linalg.norm(e2 - e1, axis=1)))
    ok = (area > 1e-6) & (L * L / np.maximum(area, 1e-12) <= 2000.0)
    return p, f[ok], area[ok], w


def esd_of(p, f, w, step):
    """Symmetric Dirichlet energy per face, grid position x step against 3D."""
    su, sv = step
    q = np.stack([(f % w) * su, (f // w) * sv], -1).astype(np.float64)
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    l1 = np.linalg.norm(e1, axis=1); xh = e1 / l1[:, None]
    x2 = np.einsum('ij,ij->i', e2, xh); y2 = np.linalg.norm(e2 - x2[:, None] * xh, axis=1)
    d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    jx = d1 / l1[:, None]; jy = (d2 - x2[:, None] * jx) / y2[:, None]
    det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
    fro = (jx ** 2).sum(1) + (jy ** 2).sum(1)
    return 0.5 * fro * (1 + 1 / det ** 2), det


def closest(pts, A, B, C):
    """Barycentric coordinates of the closest point on triangles ABC, row by row."""
    ab, ac, ap = B - A, C - A, pts - A
    dot = lambda u, v: np.einsum('ij,ij->i', u, v)
    d00, d01, d11, d20, d21 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    best = np.stack([1 - v - w, v, w], 1)
    inside = (best >= 0).all(1)
    def d2(b): return ((b[:, :1] * A + b[:, 1:2] * B + b[:, 2:] * C - pts) ** 2).sum(1)
    dist = np.where(inside, d2(best), np.inf)
    z = np.zeros(len(pts))
    t1 = np.clip(d20 / np.maximum(d00, 1e-30), 0, 1); t2 = np.clip(d21 / np.maximum(d11, 1e-30), 0, 1)
    bc = C - B; t3 = np.clip(dot(pts - B, bc) / np.maximum(dot(bc, bc), 1e-30), 0, 1)
    for b in (np.stack([1 - t1, t1, z], 1), np.stack([1 - t2, z, t2], 1), np.stack([z, 1 - t3, t3], 1)):
        d = d2(b); m = d < dist
        best[m] = b[m]; dist[m] = d[m]
    return best, dist


class Source:
    def __init__(self, x, y, z):
        self.p, self.f, self.area, self.w = faces_of(x, y, z)
        self.h = x.shape[0]
        self.rc = np.stack([self.f % self.w, self.f // self.w], -1).astype(np.float64)   # (col, row)
        self.tree = cKDTree(self.p[self.f].mean(1))
        fid, lat = raster(self.rc * Q, self.shape)
        self.tri = np.full(self.shape[0] * self.shape[1], -1, np.int64); self.tri[lat] = fid
        self.weight = np.zeros(len(self.tri)); self.weight[lat] = self.area[fid] / (0.5 * Q * Q)

    @property
    def shape(self): return ((self.h - 1) * Q, (self.w - 1) * Q)

    def locate(self, pts, k=32, chunk=100_000):
        rc = np.empty((len(pts), 2)); dist = np.empty(len(pts))
        for s in range(0, len(pts), chunk):
            P = pts[s:s + chunk]; _, nn = self.tree.query(P, k=min(k, len(self.f)), workers=1)
            bd = np.full(len(P), np.inf); br = np.zeros((len(P), 2))
            for j in range(nn.shape[1]):
                t = self.f[nn[:, j]]
                b, d = closest(P, self.p[t[:, 0]], self.p[t[:, 1]], self.p[t[:, 2]])
                m = d < bd; bd[m] = d[m]
                br[m] = np.einsum('ij,ijk->ik', b[m], self.rc[nn[m, j]])
            rc[s:s + chunk] = br; dist[s:s + chunk] = np.sqrt(bd)
        return rc, dist


    def candidates(self, pts, k=96):
        """The k nearest triangles of each point: distance and position on the source, (n, k) and (n, k, 2)."""
        _, nn = self.tree.query(pts, k=min(k, len(self.f)), workers=1)
        d = np.empty(nn.shape); rc = np.empty(nn.shape + (2,))
        for j in range(nn.shape[1]):
            t = self.f[nn[:, j]]; b, q = closest(pts, self.p[t[:, 0]], self.p[t[:, 1]], self.p[t[:, 2]])
            d[:, j] = np.sqrt(q); rc[:, j] = np.einsum('ij,ijk->ik', b, self.rc[nn[:, j]])
        return d, rc

    def locate_grid(self, x, y, z, used, rounds=6, tol=0.5):
        """Nearest point for every node; where the input is folded on itself several places are equally near, then
        the one that fits the node's neighbours is taken (within tol voxels of the nearest)."""
        h, w = x.shape; P = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float64)
        g = np.full((h * w, 2), np.nan); dist = np.full(h * w, np.nan)
        g[used], dist[used] = self.locate(P[used])
        isused = np.zeros(h * w, bool); isused[used] = True
        for _ in range(rounds):
            q = np.pad(g.reshape(h, w, 2), ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
            pairs = np.stack([(q[1 + a:h + 1 + a, 1 + b:w + 1 + b] + q[1 - a:h + 1 - a, 1 - b:w + 1 - b]) / 2
                              for a, b in ((0, 1), (1, 0), (1, 1), (1, -1))])
            with np.errstate(all='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore'); pred = np.nanmedian(pairs, 0).reshape(-1, 2)
            off = np.hypot(*(g - pred).T); i = np.nonzero(isused & (off > 0.75))[0]
            if not len(i): break
            for s in range(0, len(i), 20_000):
                ii = i[s:s + 20_000]; d, rc = self.candidates(P[ii])
                fit = np.hypot(rc[..., 0] - pred[ii, 0][:, None], rc[..., 1] - pred[ii, 1][:, None])
                fit[d > d.min(1, keepdims=True) + tol] = np.inf
                j = fit.argmin(1); r = np.arange(len(ii)); g[ii] = rc[r, j]; dist[ii] = d[r, j]
        return g[used], dist[used]


def raster(tri, shape, chunk=400_000):
    """(face, lattice point) pairs for triangles given in lattice units (col, row)."""
    H, W = shape; F, Lp = [], []
    for s in range(0, len(tri), chunk):
        T = tri[s:s + chunk]
        lo = np.ceil(T.min(1) - OFF).astype(np.int64); hi = np.floor(T.max(1) - OFF).astype(np.int64)
        lo = np.maximum(lo, 0); hi = np.minimum(hi, [W - 1, H - 1]); n = hi - lo + 1
        (x0, y0), (x1, y1), (x2, y2) = T[:, 0].T, T[:, 1].T, T[:, 2].T
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if len(T) == 0 or n.max() <= 0: continue
        for dx in range(int(n[:, 0].max())):
            for dy in range(int(n[:, 1].max())):
                i = np.nonzero((dx < n[:, 0]) & (dy < n[:, 1]) & (np.abs(den) > 1e-9))[0]
                if not len(i): continue
                cx, cy = lo[i, 0] + dx, lo[i, 1] + dy; px, py = cx + OFF[0], cy + OFF[1]
                a = ((y1[i] - y2[i]) * (px - x2[i]) + (x2[i] - x1[i]) * (py - y2[i])) / den[i]
                b = ((y2[i] - y0[i]) * (px - x2[i]) + (x0[i] - x2[i]) * (py - y2[i])) / den[i]
                m = (a >= 0) & (b >= 0) & (a + b <= 1)
                F.append(i[m] + s); Lp.append(cy[m] * W + cx[m])
    return (np.concatenate(F), np.concatenate(Lp)) if F else (np.zeros(0, np.int64),) * 2


class Tool:
    """One output grid seen from the source."""
    def __init__(self, src, x, y, z, scale, rc=None):
        p, f, area, w = faces_of(x, y, z)
        self.esd, det = esd_of(p, f, w, (1 / scale[0], 1 / scale[1]))
        self.flips = int((det <= 1e-12).sum())
        self.whole_mean = float((area * self.esd).sum() / area.sum())
        self.sites = int(valid(x, y, z).sum())
        used = np.unique(f); self.rc = np.full((len(p), 2), np.nan)
        near, self.dist = src.locate_grid(x, y, z, used)
        self.rc[used] = near if rc is None else rc.reshape(-1, 2)[used]
        self.near, self.used = near, used
        t = self.rc[f]; span = (t.max(1) - t.min(1)).max(1)
        good = np.isfinite(span) & (span <= MAX_SPAN)
        self.unassigned_area = float(area[~good].sum() / area.sum()); self.unassigned = int((~good).sum())
        fid, lat = raster(t[good] * Q, src.shape); e = self.esd[good][fid]
        n = np.bincount(lat, minlength=len(src.tri)); s = np.bincount(lat, e, minlength=len(src.tri))
        self.n = n; self.e = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        self.cover = (n > 0) & (src.tri >= 0)


def wmean(e, w): return float((e * w).sum() / w.sum()) if w.sum() > 0 else float('nan')


def trimmed(e, w, share=0.01):
    """Mean without the worst share of the area, each tool's own worst."""
    o = np.argsort(e); c = np.cumsum(w[o]); k = c <= c[-1] * (1 - share)
    return wmean(e[o][k], w[o][k])


def compare(src, a, b):
    w, tot = src.weight, src.weight.sum()
    both, oa, ob = a.cover & b.cover, a.cover & ~b.cover, b.cover & ~a.cover
    r = dict(whole_a=a.whole_mean, whole_b=b.whole_mean, sites_a=a.sites, sites_b=b.sites, flips_a=a.flips, flips_b=b.flips,
             cover_a=float(w[a.cover].sum() / tot), cover_b=float(w[b.cover].sum() / tot), common=float(w[both].sum() / tot),
             only_a=float(w[oa].sum() / tot), only_b=float(w[ob].sum() / tot),
             common_a=wmean(a.e[both], w[both]), common_b=wmean(b.e[both], w[both]),
             trim_a=trimmed(a.e[both], w[both]), trim_b=trimmed(b.e[both], w[both]),
             only_b_esd=wmean(b.e[ob], w[ob]), only_a_esd=wmean(a.e[oa], w[oa]),
             a_lower_share=float(w[both][a.e[both] < b.e[both]].sum() / w[both].sum()),
             unassigned_a=a.unassigned_area, unassigned_b=b.unassigned_area,
             multi_a=float((a.n[a.cover] > 1).mean()), multi_b=float((b.n[b.cover] > 1).mean()))
    r['label_whole'] = label(r['whole_a'], r['whole_b']); r['label_common'] = label(r['common_a'], r['common_b'])
    r['label_trim'] = label(r['trim_a'], r['trim_b'])
    return r


def label(ea, eb):
    xa, xb = ea - 2, eb - 2
    if not (np.isfinite(xa) and np.isfinite(xb)): return 'unknown'
    return 'A lower' if xa <= 0.95 * xb else 'A higher' if xa >= 1.05 * xb else 'level'
