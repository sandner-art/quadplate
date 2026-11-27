# SPDX-License-Identifier: GPL-3.0-or-later
"""panel_core.py - shared generator core of QuadPlate: quad-clean hard-surface panels built with bmesh.

The add-on ships this file unchanged; development tooling (a command-line generator) can import the same module.
"""
import bpy, bmesh, math, random, sys, os, json
from dataclasses import dataclass, field, asdict, replace
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

# ------------------------------------------------------------------ outline
def _corner_rect_points(hw, hh, r, cs, nx, ny, style):
    """CCW ring for a rect with 4 identical corners (round/chamfer/sharp), starting at the BR arc start."""
    pts = []
    centers = [(hw - r, -hh + r), (hw - r, hh - r), (-hw + r, hh - r), (-hw + r, -hh + r)]
    start_ang = [-90, 0, 90, 180]
    sides = [ny, nx, ny, nx]          # straight side after BR, TR, TL, BL
    for c in range(4):
        cx, cy = centers[c]; a0 = math.radians(start_ang[c])
        p_start = (cx + r * math.cos(a0), cy + r * math.sin(a0))
        a1 = a0 + math.pi / 2
        p_end = (cx + r * math.cos(a1), cy + r * math.sin(a1))
        for j in range(cs + 1):
            t = j / cs if cs else 0.0
            if style == 'round':
                a = a0 + t * math.pi / 2
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
            else:   # chamfer / sharp (sharp: r ~ 0, cs = 0)
                pts.append((p_start[0] + t * (p_end[0] - p_start[0]), p_start[1] + t * (p_end[1] - p_start[1])))
        # straight side interior points
        n = sides[c]
        nc = (c + 1) % 4
        ncx, ncy = centers[nc]; na0 = math.radians(start_ang[nc])
        q = (ncx + r * math.cos(na0), ncy + r * math.sin(na0))
        for k in range(1, n):
            t = k / n
            pts.append((p_end[0] + t * (q[0] - p_end[0]), p_end[1] + t * (q[1] - p_end[1])))
    return pts

@dataclass
class Outline:
    shape: str = 'rect'      # rect | octagon | round
    corner: str = 'round'    # round | chamfer | sharp
    w: float = 1.0
    h: float = 1.0
    r: float = 0.1
    cs: int = 4
    nx: int = 6
    ny: int = 6
    rmin: float = 0.01

    def sides(self):
        """(m, n) segment counts of the 4-sided cap patch."""
        if self.shape == 'round':
            k = self.cs + self.nx
            return k, k
        return self.cs + self.nx, self.cs + self.ny

    def ring(self, d):
        """N points (x, y), CCW, index 0 = bottom-left patch corner."""
        if self.shape == 'round':
            m, _ = self.sides(); N = 4 * m
            rx, ry = self.w / 2 - d, self.h / 2 - d
            return [(rx * math.cos(math.radians(225) + 2 * math.pi * i / N),
                     ry * math.sin(math.radians(225) + 2 * math.pi * i / N)) for i in range(N)]
        hw, hh = self.w / 2 - d, self.h / 2 - d
        if self.corner == 'round':
            r = max(self.r - d, self.rmin)
        elif self.corner == 'chamfer':
            r = max(self.r - d * (2 - math.sqrt(2)), self.rmin)
        else:
            r = 0.0
        r = min(r, hw * 0.999, hh * 0.999)
        cs = self.cs if self.corner != 'sharp' else 0
        pts = _corner_rect_points(hw, hh, r, cs, self.nx, self.ny, 'round' if self.corner == 'round' else 'lin')
        a = cs // 2 if self.corner != 'chamfer' else 0     # chamfer: cap corner on a real corner (v0.2, densified chamfers)
        per = [cs + self.ny, cs + self.nx, cs + self.ny, cs + self.nx]
        starts = [0, per[0], per[0] + per[1], per[0] + per[1] + per[2]]
        s0 = starts[3] + a                     # BL patch corner
        return pts[s0:] + pts[:s0]

def make_outline(shape='rect', corner='round', w=1.0, h=1.0, r=None, cs=4, grid=0.1):
    if shape == 'octagon':
        corner = 'chamfer'
        if r is None: r = 0.293 * min(w, h)
    if r is None: r = 0.1 * min(w, h)
    if corner != 'sharp' and shape != 'round' and min(w, h) - 2 * r <= 1e-6:
        r = 0.45 * min(w, h)        # v0.6: radius larger than half the panel (e.g. a big preset radius on a small panel) asserted in the cap
    if corner == 'sharp': r, cs = 0.0, 0
    if shape == 'round':
        k = max(2, int(round(math.pi * min(w, h) / 4 / grid)))
        return Outline('round', 'round', w, h, 0, 0, k, k)
    nx = max(1, int(round((w - 2 * r) / grid))) if w - 2 * r > 1e-6 else 0
    ny = max(1, int(round((h - 2 * r) / grid))) if h - 2 * r > 1e-6 else 0
    if cs + nx < 1: nx = 1
    if cs + ny < 1: ny = 1
    return Outline(shape, corner, w, h, r, cs, nx, ny, rmin=min(0.01, 0.25 * r) if r > 0 else 0)

def _outline_inset(self, x, y):
    """distance from (x, y) to the outline (positive inside). v0.2: honours round / chamfer corners (v0.1 used the
    bounding rectangle, so parts near an octagon chamfer were judged inside while they overhung the edge)."""
    if self.shape == 'round':
        if abs(self.w - self.h) < 1e-9: return self.w / 2 - math.hypot(x, y)
        a, b = self.w / 2, self.h / 2; k = math.hypot(x / a, y / b)
        if k < 1e-9: return min(a, b)
        g = math.hypot(x / (a * a), y / (b * b)) / k             # |grad k|: first-order distance to the ellipse
        return min(min(a, b), (1 - k) / g)
    hw, hh = self.w / 2, self.h / 2; ax, ay = abs(x), abs(y)
    d = min(hw - ax, hh - ay); r = self.r
    if self.corner == 'round' and r > 0 and ax > hw - r and ay > hh - r:
        d = min(d, r - math.hypot(ax - (hw - r), ay - (hh - r)))
    elif self.corner == 'chamfer' and r > 0:
        d = min(d, (hw + hh - r - ax - ay) / math.sqrt(2))
    return d
def _outline_max_inset(self):
    return min(self.w, self.h) / 2
Outline.inset = _outline_inset
Outline.max_inset = _outline_max_inset

# ------------------------------------------------------------------ arbitrary convex outlines
POLY_PRESETS = {
    'pentagon': [(math.cos(math.radians(90 + 72 * k)), math.sin(math.radians(90 + 72 * k))) for k in range(5)],
    'trapezoid': [(-0.5, -0.5), (0.5, -0.5), (0.3, 0.5), (-0.3, 0.5)],
    'obtuse-hex': [(-0.5, 0.0), (-0.3, -0.5), (0.3, -0.5), (0.5, 0.0), (0.3, 0.5), (-0.3, 0.5)],
    'kite': [(0.05, -0.5), (0.5, -0.12), (0.32, 0.5), (-0.38, 0.36), (-0.5, -0.2)],
}

class OutlineError(ValueError):
    pass

def _cross(a, b): return a[0] * b[1] - a[1] * b[0]
def _sub(a, b): return (a[0] - b[0], a[1] - b[1])
def _add(a, b): return (a[0] + b[0], a[1] + b[1])
def _mul(a, k): return (a[0] * k, a[1] * k)
def _len(a): return math.hypot(a[0], a[1])
def _nrm(a):
    l = _len(a); return (a[0] / l, a[1] / l)
def _line_x(p, u, q, v):
    """intersection of p + s u and q + t v"""
    den = _cross(u, v)
    if abs(den) < 1e-12: return None
    s_ = _cross(_sub(q, p), v) / den
    return _add(p, _mul(u, s_))

def parse_corners(spec, n, default_r, cs):
    """'r0.08' (all) or 'r0.08,c0.05,s,...' per vertex -> list of (style, size, segments)."""
    items = [x.strip() for x in (spec or '').split(',') if x.strip()]
    if not items: items = ['r%g' % default_r]
    if len(items) == 1: items = items * n
    if len(items) != n:
        raise OutlineError(f"--corners has {len(items)} entries for {n} outline vertices")
    out = []
    for it in items:
        st = {'r': 'round', 'c': 'chamfer', 's': 'sharp'}[it[0]]
        if st == 'sharp':      # 's' = visually sharp: 6 mm micro-round with 2 segments (keeps Bevel output all-quad)
            out.append(('round', 0.006, 2)); continue
        body_, _, segspec = it[1:].partition('x')     # optional per-corner segment count, e.g. c0.06x2, r0.1x6
        size = float(body_) if body_ else (0.0 if st == 'sharp' else default_r)
        segs = int(segspec) if segspec else (1 if st == 'chamfer' else max(1, cs))
        out.append((st, size, segs))
    return out

class PolyOutline:
    """Convex polygon outline with per-corner round/chamfer/sharp corners.
    ring(d) offsets every edge inward by d (exact parallel offset of the sharp polygon); round corner radius
    shrinks as r-d, chamfer legs follow the offset chamfer line; both are clamped so each straight edge keeps
    >= 10 % of its length (no overlap of neighbouring corners). Collapse (an offset edge shrinking to zero, the
    first straight-skeleton event) raises OutlineError instead of building folded rings."""
    shape = 'poly'
    def __init__(self, pts, corners, grid=0.1, label='poly'):
        pts = [tuple(map(float, q)) for q in pts]
        area = sum(_cross(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))) / 2
        if area < 0: pts = pts[::-1]; corners = corners[::-1]
        # merge collinear points
        keep = []
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            if abs(_cross(_sub(b, a), _sub(c, b))) > 1e-9 * max(1e-9, _len(_sub(b, a)) * _len(_sub(c, b))): keep.append(i)
        pts = [pts[i] for i in keep]; corners = [corners[i] for i in keep]
        n = len(pts)
        if n < 3: raise OutlineError("outline needs at least 3 non-collinear points")
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            if _cross(_sub(b, a), _sub(c, b)) < 0:
                raise OutlineError(f"concave outline rejected: vertex {i} {b} turns the wrong way (interior angle > 180). "
                                   "only convex outlines are supported; split the shape into convex panels or move that vertex.")
        self.pts, self.corners, self.n, self.label = pts, corners, n, label
        xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
        self.w, self.h = max(xs) - min(xs), max(ys) - min(ys)
        self.r = max(c[1] for c in corners); self.corner = 'mixed'; self.cs = max(c[2] for c in corners)
        self.u = [_nrm(_sub(pts[(i + 1) % n], pts[i])) for i in range(n)]       # edge i: v_i -> v_i+1
        self.nrm = [(-u[1], u[0]) for u in self.u]                               # inward (left) normals
        self.rmin = [min(0.01, 0.25 * c[1]) if c[1] > 0 else 0.0 for c in corners]
        # chamfer lines at d = 0
        V0 = pts
        self.ch0 = {}
        for i, (st, size, _) in enumerate(corners):
            if st == 'chamfer':
                uin, uout = self.u[i - 1], self.u[i]
                A0 = _sub(V0[i], _mul(uin, size)); B0 = _add(V0[i], _mul(uout, size))
                dirc = _nrm(_sub(B0, A0)); self.ch0[i] = (A0, dirc, (-dirc[1], dirc[0]))
        # segment counts per edge from the straight length at d = 0
        _, P1, P2 = self._corner_tangents(0.0)
        self.ne = []
        for e in range(n):
            L = _len(_sub(P1[(e + 1) % n], P2[e]))
            self.ne.append(max(1, int(round(L / grid))))
        self._edge_len0 = [_len(_sub(P1[(e + 1) % n], P2[e])) for e in range(n)]
        if n >= 4:
            self._choose_corner_split()
        else:
            N = sum(self.ne) + sum(c[2] for c in corners)
            if N % 2:   # cap patch needs an even ring
                e = max(range(n), key=lambda k: self._edge_len0[k] / self.ne[k]); self.ne[e] += 1
            self.N = sum(self.ne) + sum(c[2] for c in corners)
            self._choose_split()
        self.collapse_d = self._find_collapse()

    def _offset_vertices(self, d):
        n = self.n; V = []
        for i in range(n):
            p_in = _add(self.pts[i - 1], _mul(self.nrm[i - 1], d)); p_out = _add(self.pts[i], _mul(self.nrm[i], d))
            V.append(_line_x(p_in, self.u[i - 1], p_out, self.u[i]))
        return V

    def _edge_ok(self, V, i):
        e = _sub(V[(i + 1) % self.n], V[i])
        return e[0] * self.u[i][0] + e[1] * self.u[i][1]

    def _corner_tangents(self, d, clamp=True):
        n = self.n; V = self._offset_vertices(d)
        T = []; R = []
        for i, (st, size, segs) in enumerate(self.corners):
            uin, uout = self.u[i - 1], self.u[i]
            turn = math.atan2(_cross(uin, uout), uin[0] * uout[0] + uin[1] * uout[1])
            theta = math.pi - turn
            if st == 'round':
                r = max(size - d, self.rmin[i]); t = r / math.tan(theta / 2)
            elif st == 'chamfer':
                A0, dirc, nc = self.ch0[i]
                q = _add(A0, _mul(nc, d))
                p_in = _add(self.pts[i - 1], _mul(self.nrm[i - 1], d))
                A = _line_x(p_in, uin, q, dirc)
                t = max(_len(_sub(V[i], A)), self.rmin[i] if self.rmin[i] else 0.002) if A else size
                r = t
            else:
                r = t = 0.0
            T.append(t); R.append(r)
        if clamp:
            scale = [1.0] * n
            for e in range(n):
                L = self._edge_ok(V, e)
                need = T[e] + T[(e + 1) % n]
                if need > 0.9 * L and need > 0:
                    s_ = max(0.0, 0.9 * L / need); scale[e] = min(scale[e], s_); scale[(e + 1) % n] = min(scale[(e + 1) % n], s_)
            T = [t * k for t, k in zip(T, scale)]; R = [r * k for r, k in zip(R, scale)]
        self._last_R = R
        P1 = [_sub(V[i], _mul(self.u[i - 1], T[i])) for i in range(n)]
        P2 = [_add(V[i], _mul(self.u[i], T[i])) for i in range(n)]
        return V, P1, P2

    def _find_collapse(self):
        """smallest inset at which an offset edge degenerates (edge event of the straight skeleton)."""
        def bad(d):
            V = self._offset_vertices(d)
            return any(v is None for v in V) or min(self._edge_ok(V, i) for i in range(self.n)) <= 1e-4
        lo, hi = 0.0, max(self.w, self.h)
        if not bad(hi): return hi
        for _ in range(60):
            mid = (lo + hi) / 2
            if bad(mid): hi = mid
            else: lo = mid
        return lo

    def max_inset(self):
        return self.collapse_d

    def _raw_ring(self, d):
        if d > self.collapse_d - 1e-4:
            raise OutlineError(f"outline '{self.label}' collapses at inset {self.collapse_d:.4f} m (an offset edge shrinks "
                               f"to zero, straight-skeleton edge event); the profile asks for inset {d:.4f} m. "
                               "Reduce total inset/step widths or enlarge the outline.")
        V, P1, P2 = self._corner_tangents(d)
        n = self.n; R = self._last_R; out = []; self._mid_idx = []
        for i, (st, size, segs) in enumerate(self.corners):
            if st == 'round' and segs > 0:
                uin = self.u[i - 1]; nin = self.nrm[i - 1]
                C = _add(P1[i], _mul(nin, R[i]))
                a0 = math.atan2(P1[i][1] - C[1], P1[i][0] - C[0])
                a1 = math.atan2(P2[i][1] - C[1], P2[i][0] - C[0])
                da = (a1 - a0) % (2 * math.pi)
                pts = [(C[0] + R[i] * math.cos(a0 + da * j / segs), C[1] + R[i] * math.sin(a0 + da * j / segs)) for j in range(segs + 1)]
            elif st == 'chamfer':
                pts = [_add(P1[i], _mul(_sub(P2[i], P1[i]), j / segs)) for j in range(segs + 1)]
            else:
                pts = [V[i]]
            self._mid_idx.append(len(out) + len(pts) // 2)
            out += pts
            ne = self.ne[i]; a, b = P2[i], P1[(i + 1) % n]
            out += [_add(a, _mul(_sub(b, a), k / ne)) for k in range(1, ne)]
        return out

    def _choose_split(self):
        ring = self._raw_ring(0.0) if hasattr(self, 'collapse_d') else None
        self.collapse_d = 1e9; ring = self._raw_ring(0.0); N = len(ring); assert N == self.N
        turn = []
        for i in range(N):
            a, b, c = ring[i - 1], ring[i], ring[(i + 1) % N]
            u, v = _sub(b, a), _sub(c, b)
            turn.append(abs(math.atan2(_cross(u, v), u[0] * v[0] + u[1] * v[1])))
        w = max(1, self.cs // 2)
        sm = [sum(turn[(i + k) % N] for k in range(-w, w + 1)) for i in range(N)]
        H = N // 2; lo = max(2, H // 5) if H >= 4 else 1
        cands = []
        for i0 in range(N):
            for a in range(lo, H - lo + 1):
                idx = [i0, (i0 + a) % N, (i0 + H) % N, (i0 + H + a) % N]
                cands.append((sum(sm[k] for k in idx), i0, a))
        cands.sort(reverse=True)
        best = None
        for sc, i0, a in cands[:40]:
            rr = ring[i0:] + ring[:i0]; b = H - a
            inner = _coons(rr, a, b)
            pos = {}
            for i in range(a + 1): pos[(i, 0)] = rr[i]; pos[(i, b)] = rr[2 * a + b - i]
            for j in range(b + 1): pos[(a, j)] = rr[a + j]; pos[(0, j)] = rr[(N - j) % N]
            pos.update(inner)
            bad = 0; amin = 180.0
            for i in range(a):
                for j in range(b):
                    q = [pos[(i, j)], pos[(i + 1, j)], pos[(i + 1, j + 1)], pos[(i, j + 1)]]
                    for k in range(4):
                        e1 = _sub(q[(k + 1) % 4], q[k]); e2 = _sub(q[(k + 2) % 4], q[(k + 1) % 4])
                        if _cross(e1, e2) <= 1e-12: bad += 1
                        l1, l2 = _len(e1), _len(e2)
                        if l1 > 1e-12 and l2 > 1e-12:
                            c_ = max(-1, min(1, -(e1[0] * e2[0] + e1[1] * e2[1]) / (l1 * l2)))
                            amin = min(amin, math.degrees(math.acos(c_)))
            key = (bad, -amin, -sc)
            if best is None or key < best[0]: best = (key, i0, a)
        _, self.i0, self.m = best; self.nn = H - self.m; self.split_quality = best[0]

    def _quality(self, ring, i0, a):
        N = len(ring); b = N // 2 - a; rr = ring[i0:] + ring[:i0]
        inner = _coons(rr, a, b); pos = {}
        for i in range(a + 1): pos[(i, 0)] = rr[i]; pos[(i, b)] = rr[2 * a + b - i]
        for j in range(b + 1): pos[(a, j)] = rr[a + j]; pos[(0, j)] = rr[(N - j) % N]
        pos.update(inner); bad = 0; amin = 180.0; amax = 0.0
        for i in range(a):
            for j in range(b):
                q = [pos[(i, j)], pos[(i + 1, j)], pos[(i + 1, j + 1)], pos[(i, j + 1)]]
                for k in range(4):
                    e1 = _sub(q[(k + 1) % 4], q[k]); e2 = _sub(q[(k + 2) % 4], q[(k + 1) % 4])
                    if _cross(e1, e2) <= 1e-12: bad += 1
                    l1, l2 = _len(e1), _len(e2)
                    if l1 > 1e-12 and l2 > 1e-12:
                        ang = math.degrees(math.acos(max(-1, min(1, -(e1[0] * e2[0] + e1[1] * e2[1]) / (l1 * l2)))))
                        amin = min(amin, ang); amax = max(amax, ang)
        return bad, amin, amax

    def _choose_corner_split(self):
        """Put the 4 cap-patch corners on 4 real outline corners and add straight-edge segments so that opposite
        patch sides get equal counts (no 180-degree patch corners)."""
        from itertools import combinations
        n = self.n; base_ne = list(self.ne); best = None
        for combo in combinations(range(n), 4):
            ne = list(base_ne)
            def pidx(ne_):
                st = [0]
                for i in range(n - 1): st.append(st[-1] + self.corners[i][2] + ne_[i])
                return [st[i] + self.corners[i][2] // 2 for i in range(n)], st[-1] + self.corners[-1][2] + ne_[-1]
            for _ in range(3):
                p, N = pidx(ne)
                ch = [(p[combo[(k + 1) % 4]] - p[combo[k]]) % N for k in range(4)]
                chain_edges = []
                for k in range(4):
                    a_, b_ = combo[k], combo[(k + 1) % 4]
                    chain_edges.append([e % n for e in range(a_, a_ + ((b_ - a_) % n))])
                for (u_, v_) in ((0, 2), (1, 3)):
                    d_ = ch[u_] - ch[v_]
                    if d_ == 0: continue
                    short = v_ if d_ > 0 else u_
                    for _k in range(abs(d_)):
                        e = max(chain_edges[short], key=lambda k: self._edge_len0[k] / ne[k]); ne[e] += 1
            p, N = pidx(ne)
            ch = [(p[combo[(k + 1) % 4]] - p[combo[k]]) % N for k in range(4)]
            if ch[0] != ch[2] or ch[1] != ch[3]: continue
            self.ne = ne; self.N = N; self.collapse_d = 1e9
            ring = self._raw_ring(0.0)
            bad, amin, amax = self._quality(ring, p[combo[0]], ch[0])
            stretch = max(ne[k] / max(1e-9, self._edge_len0[k]) for k in range(n)) / max(1e-9, min(ne[k] / max(1e-9, self._edge_len0[k]) for k in range(n)))
            key = (bad, -amin + 2.0 * stretch)
            if best is None or key < best[0]: best = (key, list(ne), p[combo[0]], ch[0], ch[1], N)
        if best is None:
            N = sum(base_ne) + sum(c[2] for c in self.corners)
            if N % 2: base_ne[0] += 1
            self.ne = base_ne; self.N = sum(base_ne) + sum(c[2] for c in self.corners); self._choose_split(); return
        _, self.ne, self.i0, self.m, self.nn, self.N = best; self.split_quality = best[0]

    def sides(self):
        return self.m, self.nn

    def ring(self, d):
        r = self._raw_ring(d)
        return r[self.i0:] + r[:self.i0]

    def corner_mid_points(self, d):
        r = self._raw_ring(d)
        return [r[k] for k in self._mid_idx]

    def inset(self, x, y):
        return min((x - p[0]) * nv[0] + (y - p[1]) * nv[1] for p, nv in zip(self.pts, self.nrm))

def make_poly_outline(spec, w, h, corners_spec, default_r, cs, grid, max_seg=None):
    if spec in POLY_PRESETS:
        pts = POLY_PRESETS[spec]; label = spec
    else:
        pts = [tuple(float(c) for c in q.split(',')) for q in spec.split(';') if q.strip()]; label = 'custom'
    xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    sx = w / (max(xs) - min(xs)); sy = h / (max(ys) - min(ys))
    if label == 'custom': sx = sy = 1.0; cx = cy = 0.0     # custom points are taken in metres as given
    P = [((x - cx) * sx, (y - cy) * sy) for x, y in pts]
    corners = parse_corners(corners_spec, len(P), default_r, cs)
    if max_seg:   # wrap: split long corner arcs / chamfers so no ring segment is a long flat chord
        corners = [(st, size, max(segs, int(math.ceil((size * (math.sqrt(2) if st == 'chamfer' else math.pi / 2)) / max_seg))))
                   for st, size, segs in corners]
    return PolyOutline(P, corners, grid, label)

# ------------------------------------------------------------------ profile
def make_profile(T, steps, sw, sd, pattern='o', sw_list=None, sd_list=None, div_list=None):
    """Return [(d, z, kind, level)]; kind marks the segment that ENDS at this point: 'back','wall','top'.
    v0.6.1 div_list: edge-loop divisions per step ledge (1 = none; one value = all steps); extra rings are evenly spaced."""
    prof = [(0.0, 0.0, 'start', 0), (0.0, T, 'wall', 0)]
    d, z, lvl = 0.0, T, 0
    for i in range(steps):
        w_i = sw_list[i] if sw_list else sw
        dz = sd_list[i] if sd_list else sd
        c = pattern[i % len(pattern)] if pattern else 'o'
        dz = abs(dz) if c == 'o' else -abs(dz)
        k_div = max(1, int(div_list[i] if len(div_list) > i else div_list[-1])) if div_list else 1
        for k in range(1, k_div):
            prof.append((d + w_i * k / k_div, z, 'top', lvl))
        d += w_i
        prof.append((d, z, 'top', lvl))
        lvl += 1
        z = max(z + dz, 0.25 * T)
        prof.append((d, z, 'wall', lvl))
    return prof

def add_support(prof, e):
    """Insert support loops at distance e on both sides of every hard profile corner (> 30 deg) for SubD.
    Fillet arcs (many small turns) get none. Tags of inserted points follow the segment they sit on."""
    hard = set(_hard_ring_indices(prof))
    def at(p, q, dist):
        L = math.hypot(q[0] - p[0], q[1] - p[1]); t = min(dist / L, 0.4) if L > 0 else 0
        return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
    out = []; n = len(prof)
    for i, p in enumerate(prof):
        if i not in hard:
            out.append(p); continue
        if i == 0:
            out.append((e, p[1], 'back', 0) + tuple(p[4:])); out.append((p[0], p[1], 'back', 0) + tuple(p[4:]))
            q = at(p, prof[1], e); out.append((q[0], q[1]) + tuple(prof[1][2:])); continue
        q = at(p, prof[i - 1], e); out.append((q[0], q[1]) + tuple(p[2:]))
        out.append(p)
        if i < n - 1:
            q = at(p, prof[i + 1], e); out.append((q[0], q[1]) + tuple(prof[i + 1][2:]))
        else:
            seg_steep = abs(p[1] - prof[i - 1][1]) > abs(p[0] - prof[i - 1][0])
            if seg_steep: out.append((p[0] + e, p[1], 'top', p[3]) + ((False,) if len(p) > 4 else ()))
    res = [out[0]]
    for q in out[1:]:
        if abs(q[0] - res[-1][0]) + abs(q[1] - res[-1][1]) > 1e-7: res.append(q)
    return res

# ------------------------------------------------------------------ bevel / step profiles
def fillet_points(pts, radii, nmin=3, step_deg=15.0):
    """pts: [(d, z)], radii: {index: r}. Replace each listed corner by a sampled circular arc tangent to both sides."""
    out = []
    for i, p in enumerate(pts):
        r = radii.get(i, 0)
        if r <= 0 or i == 0 or i == len(pts) - 1:
            out.append(p); continue
        A, B, C = Vector(pts[i - 1]), Vector(p), Vector(pts[i + 1])
        u, v = (A - B), (C - B)
        if u.length < 1e-9 or v.length < 1e-9: out.append(p); continue
        th = u.angle(v)
        if th > math.pi - 1e-3: out.append(p); continue
        t = r / math.tan(th / 2); t = min(t, 0.45 * u.length, 0.45 * v.length); r = t * math.tan(th / 2)
        p0 = B + u.normalized() * t; p1 = B + v.normalized() * t
        bis = (u.normalized() + v.normalized()).normalized(); Cn = B + bis * (r / math.sin(th / 2))
        a0 = math.atan2(p0.y - Cn.y, p0.x - Cn.x); a1 = math.atan2(p1.y - Cn.y, p1.x - Cn.x)
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        ns = max(nmin, int(math.ceil(abs(math.degrees(da)) / step_deg)))
        for k in range(ns + 1):
            a = a0 + da * k / ns; out.append((Cn.x + r * math.cos(a), Cn.y + r * math.sin(a)))
    return out

def tag_profile(pts):
    """[(d, z)] starting at the back corner (0, 0) -> [(d, z, kind, level, groove)].
    steep segment (|dz| > |dd|): 'wall' (outer wall if at d = 0 -> plate_side; inner -> groove);
    flat segment: 'top'; a flat band lower than both neighbouring flat bands (a trough) is also groove.
    plate_id level increments at every inner wall that follows a flat band."""
    res = [(pts[0][0], pts[0][1], 'start', 0, False)]
    lvl = 0; prev_flat = True; kinds = []
    for k in range(1, len(pts)):
        dd = pts[k][0] - pts[k - 1][0]; dz = pts[k][1] - pts[k - 1][1]
        steep = abs(dz) > abs(dd)
        outer = steep and max(pts[k][0], pts[k - 1][0]) < 1e-6
        if steep and not outer and prev_flat: lvl += 1
        prev_flat = not steep
        kinds.append(('wall' if steep else 'top', lvl))
        res.append((pts[k][0], pts[k][1], kinds[-1][0], lvl, False))
    # troughs
    flats = [k for k in range(1, len(res)) if res[k][2] == 'top']
    bands = []
    for k in flats:
        if bands and bands[-1][-1] == k - 1: bands[-1].append(k)
        else: bands.append([k])
    for bi, b in enumerate(bands):
        zmin = min(res[k][1] for k in b)
        if 0 < bi < len(bands) - 1 and zmin < res[bands[bi - 1][-1]][1] - 1e-6 and zmin < res[bands[bi + 1][0]][1] - 1e-6 \
                and max(res[k][1] for k in b) - zmin < 1e-6:
            for k in b: res[k] = res[k][:4] + (True,)
    return res

def preset_profile(name, T, sw, sd):
    """Named profiles as [(d, z)] after the back corner plus {index: fillet radius} (indices into the full list)."""
    c, a, h = sd, sw, sd
    if name == 'chamfer45':
        P = [(0, T - c), (c, T), (c + a, T)]; F = {}
    elif name == 'lip':
        P = [(0, T + h), (0.6 * a, T + h), (0.6 * a + h, T), (1.6 * a + h, T)]; F = {}
    elif name == 'groove':
        g, gw = 0.8 * h, 0.4 * a
        P = [(0, T), (a, T), (a, T - g), (a + gw, T - g), (a + gw, T), (2 * a + gw, T)]; F = {}
    elif name == 'fillet':
        P = [(0, T), (1.5 * a, T)]; F = {0: 0.6 * a}
    elif name == 'stepped-slant':
        P = [(0, T), (a, T), (a + h, T + h), (2 * a + h, T + h), (2 * a + 2 * h, T + 2 * h), (3 * a + 2 * h, T + 2 * h)]; F = {}
    elif name == 'compound':
        g, gw = 0.6 * h, 0.35 * a
        x = [0, c, c + a, c + a + h, c + 2 * a + h, c + 2 * a + h + gw, c + 3 * a + h + gw, c + 3 * a + 2.5 * h + gw]
        P = [(0, T - c), (x[1], T), (x[2], T), (x[3], T + h), (x[4], T + h), (x[4], T + h - g), (x[5], T + h - g),
             (x[5], T + h), (x[6], T + h), (x[7], T - 0.2 * h), (x[7] + a, T - 0.2 * h)]
        F = {3: 0.4 * h, 4: 0.3 * h, 9: 0.5 * h}
    else:
        raise ValueError(f"unknown profile preset '{name}' (chamfer45, lip, groove, fillet, stepped-slant, compound)")
    return P, {k + 1: v for k, v in F.items()}

def sample_profile_curve(obj_name, blend=None):
    """Sample a curve object (x = inset, y = height, in metres) into [(d, z)]."""
    ob = bpy.data.objects.get(obj_name)
    if ob is None and blend:
        with bpy.data.libraries.load(blend, link=False) as (src, dst):
            dst.objects = [obj_name]
        ob = dst.objects[0]
    if ob is None: raise ValueError(f"profile curve '{obj_name}' not found")
    dg = bpy.context.evaluated_depsgraph_get(); me = ob.evaluated_get(dg).to_mesh()
    adj = {}
    for e in me.edges:
        a, b = e.vertices; adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    ends = [v for v, l in adj.items() if len(l) == 1]
    start = min(ends, key=lambda v: me.vertices[v].co.x) if ends else 0
    order = [start]; prev = None
    while True:
        nx = [v for v in adj.get(order[-1], []) if v != prev and v not in order]
        if not nx: break
        prev = order[-1]; order.append(nx[0])
    pts = [(me.vertices[v].co.x, me.vertices[v].co.y) for v in order]
    ob.evaluated_get(dg).to_mesh_clear()
    return pts

def build_profile_from_spec(spec, T, sw, sd, blend=None):
    """--profile: preset name | 'd,z;d,z@r;...' (r = fillet radius at that point) | 'curve:NAME'."""
    if spec.startswith('curve:'):
        pts = sample_profile_curve(spec[6:], blend); F = {}
    elif ',' in spec:
        pts = []; F = {}
        for k, tok in enumerate([t for t in spec.split(';') if t.strip()]):
            if '@' in tok: tok, r = tok.split('@'); F[k + 1] = float(r)
            pts.append(tuple(float(c) for c in tok.split(',')))
    else:
        pts, F = preset_profile(spec, T, sw, sd)
    full = [(0.0, 0.0)] + [tuple(map(float, q)) for q in pts]
    full = fillet_points(full, F)
    clean = [full[0]]
    for q in full[1:]:
        if abs(q[0] - clean[-1][0]) + abs(q[1] - clean[-1][1]) > 1e-7: clean.append(q)
    if any(q[1] <= 1e-6 for q in clean[1:]): raise ValueError("profile heights must stay above the back face (z > 0)")
    if any(q[0] < -1e-9 for q in clean): raise ValueError("profile insets must be >= 0")
    if clean[1][0] > 1e-9: clean.insert(1, (0.0, clean[1][1]))  # make sure there is an outer wall ring
    return tag_profile(clean)

# ------------------------------------------------------------------ solid builder
def _coons(ring, m, n):
    """Return dict (i,j)->(x,y) for interior points of a 4-sided patch on ring (len 2m+2n)."""
    N = len(ring); assert N == 2 * m + 2 * n
    B = lambda i: Vector(ring[i])
    R = lambda j: Vector(ring[m + j])
    Tt = lambda i: Vector(ring[2 * m + n - i])
    L = lambda j: Vector(ring[(N - j) % N])
    P00, P10, P11, P01 = B(0), B(m), Tt(m), Tt(0)
    pts = {}
    for i in range(1, m):
        u = i / m
        for j in range(1, n):
            v = j / n
            p = (1 - v) * B(i) + v * Tt(i) + (1 - u) * L(j) + u * R(j) \
                - ((1 - u) * (1 - v) * P00 + u * (1 - v) * P10 + (1 - u) * v * P01 + u * v * P11)
            pts[(i, j)] = (p.x, p.y)
    return pts

CAP_LOG = []
_cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
_sub = lambda a, b: (a[0] - b[0], a[1] - b[1])
def _cap(bm, ring_verts, m, n, z, up):
    N = len(ring_verts)
    co2 = [(v.co.x, v.co.y) for v in ring_verts]
    inner = _coons(co2, m, n)
    grid = {}
    for i in range(m + 1):
        grid[(i, 0)] = ring_verts[i]
        grid[(i, n)] = ring_verts[2 * m + n - i]
    for j in range(n + 1):
        grid[(m, j)] = ring_verts[m + j]
        grid[(0, j)] = ring_verts[(N - j) % N]
    # validity: every quad convex & CCW in the plane; otherwise Tutte (uniform convex-combination) relax,
    # which is guaranteed fold-free on a convex boundary
    pos = {k: (v.co.x, v.co.y) for k, v in grid.items()}; pos.update(inner)
    def bad_quads():
        c = 0
        for i in range(m):
            for j in range(n):
                q = [pos[(i, j)], pos[(i + 1, j)], pos[(i + 1, j + 1)], pos[(i, j + 1)]]
                for k in range(4):
                    if _cross(_sub(q[(k + 1) % 4], q[k]), _sub(q[(k + 2) % 4], q[(k + 1) % 4])) <= 1e-12: c += 1; break
        return c
    CAP_LOG.append(bad_quads())
    if CAP_LOG[-1]:
        for it in range(4000):
            delta = 0.0
            for (i, j) in inner:
                nx_ = [pos[(i + 1, j)], pos[(i - 1, j)], pos[(i, j + 1)], pos[(i, j - 1)]]
                nxp = (sum(q[0] for q in nx_) / 4, sum(q[1] for q in nx_) / 4)
                delta = max(delta, abs(nxp[0] - pos[(i, j)][0]) + abs(nxp[1] - pos[(i, j)][1])); pos[(i, j)] = nxp
            if delta < 1e-9: break
        CAP_LOG.append(-bad_quads() - 1000)   # negative marker: relaxed, remaining bad count = -(x+1000)
    for (i, j) in inner:
        x, y = pos[(i, j)]
        grid[(i, j)] = bm.verts.new((x, y, z))
    faces = []
    for i in range(m):
        for j in range(n):
            q = [grid[(i, j)], grid[(i + 1, j)], grid[(i + 1, j + 1)], grid[(i, j + 1)]]
            if not up: q.reverse()
            faces.append(bm.faces.new(q))
    return faces

def build_solid(outline, prof, plate_base=0, groove_walls=True):
    """bmesh solid: returns (bm, info) with face layers written later."""
    dmax = max(q[0] for q in prof)
    if outline.shape != 'poly' and dmax > outline.max_inset() * 0.98:
        raise OutlineError(f"outline {outline.shape} {outline.w:.3f}x{outline.h:.3f} collapses at inset "
                           f"{outline.max_inset():.4f} m; profile asks for {dmax:.4f} m")
    bm = bmesh.new()
    rings = []
    for q in prof:
        d, z = q[0], q[1]
        rings.append([bm.verts.new((x, y, z)) for (x, y) in outline.ring(d)])
    m, n = outline.sides()
    N = len(rings[0])
    finfo = {}   # face -> (plate_id, groove, side)
    for f in _cap(bm, rings[0], m, n, prof[0][1], up=False):
        finfo[f] = (plate_base, False, True)
    for k in range(len(rings) - 1):
        A, Bv = rings[k], rings[k + 1]
        d0, z0 = prof[k][0], prof[k][1]; d1, z1, kind, lvl = prof[k + 1][:4]
        is_wall = abs(d1 - d0) < 1e-9 or abs(z1 - z0) > abs(d1 - d0)
        outer = d0 < 1e-9 and d1 < 1e-9 or (is_wall and min(d0, d1) <= 1e-6)
        for i in range(N):
            q = [A[i], A[(i + 1) % N], Bv[(i + 1) % N], Bv[i]]
            f = bm.faces.new(q)
            finfo[f] = (plate_base + lvl, bool((is_wall and not outer and groove_walls) or (len(prof[k + 1]) > 4 and prof[k + 1][4])),
                         bool(outer or kind == 'back'))
    for f in _cap(bm, rings[-1], m, n, prof[-1][1], up=True):
        finfo[f] = (plate_base + prof[-1][3], False, False)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm, finfo, rings

def _hard_ring_indices(prof):
    """Indices of profile points that are real corners (direction change > 30 deg)."""
    idx = [0]
    la = Vector((prof[-1][0] - prof[-2][0], prof[-1][1] - prof[-2][1]))
    if la.length > 0 and la.angle(Vector((1, 0))) > math.radians(30): idx.append(len(prof) - 1)   # front cap corner
    for i in range(1, len(prof) - 1):
        a = Vector((prof[i][0] - prof[i - 1][0], prof[i][1] - prof[i - 1][1]))
        b = Vector((prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]))
        if a.length > 0 and b.length > 0 and a.angle(b) > math.radians(30): idx.append(i)
    return sorted(set(idx))

def solid_to_object(name, outline, prof, edge='game', support=0.004, plate_base=0, mats=None, rng=None,
                    coll=None, mesh_only=False):
    base_prof = prof
    if edge == 'subd':
        prof = add_support(prof, support)
    bm, finfo, rings = build_solid(outline, prof, plate_base)
    hard_idx = _hard_ring_indices(prof) if edge != 'subd' else []
    return bm_to_object(name, bm, finfo, [rings[k] for k in hard_idx], edge, mats, rng, coll, mesh_only)

def bm_to_object(name, bm, finfo, hard_rings, edge='game', mats=None, rng=None, coll=None, mesh_only=False):
    """Write a generator bmesh (faces tagged in finfo: face -> (plate_id, groove, side)) to a mesh/object with the
    handoff attributes. hard_rings: lists of ring verts whose loops get bevel weight / sharp (crease in 'crease' mode)."""
    ring_set = [set(r) for r in hard_rings]
    me = bpy.data.meshes.new(name)
    faces = list(bm.faces)
    pid = [finfo[f][0] for f in faces]; grv = [finfo[f][1] for f in faces]; side = [finfo[f][2] for f in faces]
    for f in faces:
        f.material_index = 1 if (finfo[f][1] or finfo[f][2]) else 0
        f.smooth = True
    crease = [0.0] * len(bm.edges); bw = [0.0] * len(bm.edges); sharp = [False] * len(bm.edges)
    border = [False] * len(bm.edges)
    bm.edges.index_update(); bm.faces.index_update()
    fidx = {f: i for i, f in enumerate(faces)}
    for e in bm.edges:
        a, b = e.verts
        on_ring = any(a in s and b in s for s in ring_set)
        lf = e.link_faces
        if len(lf) == 2:
            if pid[fidx[lf[0]]] != pid[fidx[lf[1]]]: border[e.index] = True
            ang = lf[0].normal.angle(lf[1].normal, 0)
        else:
            ang = math.pi; border[e.index] = True
        if on_ring:      # whole loop of a hard profile corner (uniform, so Bevel never stops mid-loop)
            crease[e.index] = 1.0 if edge == 'crease' else 0.0
            bw[e.index] = 1.0; sharp[e.index] = True
        elif ang > math.radians(40):   # chamfer columns / sharp corners: split normals, no bevel (keeps bevel output quads)
            sharp[e.index] = True
            if edge == 'crease': crease[e.index] = 1.0
    # UV planar XY
    uvl = bm.loops.layers.uv.new("UVMap")
    for f in faces:
        for l in f.loops: l[uvl].uv = (l.vert.co.x, l.vert.co.y)
    bm.to_mesh(me); bm.free()
    def wa(nm, typ, dom, vals):
        a = me.attributes.new(nm, typ, dom); a.data.foreach_set("value", vals)
    wa("plate_id", 'INT', 'FACE', pid); wa("groove", 'BOOLEAN', 'FACE', grv); wa("plate_side", 'BOOLEAN', 'FACE', side)
    rnd = rng or random.Random(0)
    lvl_rand = {p: rnd.random() for p in set(pid)}
    wa("plate_rand", 'FLOAT', 'FACE', [lvl_rand[p] for p in pid])
    wa("plate_border", 'BOOLEAN', 'EDGE', border)
    wa("crease_edge", 'FLOAT', 'EDGE', crease); wa("bevel_weight_edge", 'FLOAT', 'EDGE', bw)
    if "sharp_edge" in me.attributes: me.attributes.remove(me.attributes["sharp_edge"])
    wa("sharp_edge", 'BOOLEAN', 'EDGE', sharp)
    if mats:
        for mt in mats: me.materials.append(mt)
    if mesh_only: return me
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob

# ------------------------------------------------------------------ materials / modifiers
def get_mats():
    def mk(n, c):
        m = bpy.data.materials.get(n) or bpy.data.materials.new(n)
        m.diffuse_color = c; return m
    return [mk("steel_top", (0.62, 0.64, 0.67, 1)), mk("steel_groove", (0.30, 0.31, 0.33, 1))]

def get_label_mats():
    m = bpy.data.materials.get("label_paint") or bpy.data.materials.new("label_paint")
    m.diffuse_color = (0.75, 0.62, 0.18, 1)
    return [m, get_mats()[1]]

def finish(ob, edge, subd=0, width=0.004):
    if edge == 'game':
        b = ob.modifiers.new("Bevel", 'BEVEL')
        b.limit_method = 'WEIGHT'; b.width = width; b.segments = 2; b.harden_normals = True
        b.use_clamp_overlap = True; b.miter_outer = 'MITER_ARC'
        w = ob.modifiers.new("WeightedNormal", 'WEIGHTED_NORMAL'); w.keep_sharp = True; w.mode = 'FACE_AREA'
    if subd:
        s = ob.modifiers.new("Subdivision", 'SUBSURF'); s.levels = subd; s.render_levels = subd
        s.use_creases = True

# ------------------------------------------------------------------ v0.6.1 metric (constant-width) offsets
class MetricReparam:
    """Re-parameterise a flat rectangle [-W/2, W/2] x [-H/2, H/2] that a mapping f bends onto a surface so that flat
    distances to the rectangle's sides become TRUE surface distances inside a band of depth D along every side.
    Rows (y = const) and columns are measured by arc length on the mapped lattice; inside the band the arc is
    divided by sin(angle between the row and the side) so the offset is measured perpendicular to the side; the
    middle stretches linearly to absorb the rest. The bands are clamped where a row is too short (warning).
    phi(x, y) -> (x', y') original flat coordinates, phi_many vectorised; tabulated on a band-aligned node grid."""
    def __init__(self, sample_many, W, H, D, n=48, y_only=False):
        import numpy as np
        self.W, self.H = float(W), float(H); self.warnings = []; self.y_only = bool(y_only)
        nx = ny = n; self.nx, self.ny = nx, ny
        xs = np.linspace(-W / 2, W / 2, nx + 1); ys = np.linspace(-H / 2, H / 2, ny + 1); self.xs, self.ys = xs, ys
        X, Y = np.meshgrid(xs, ys)
        S = np.asarray(sample_many(X.ravel(), Y.ravel()), np.float64).reshape(ny + 1, nx + 1, 3)
        # v0.9: a sample the wrap could not place well (ray miss / singular frame, e.g. exactly at +-90 deg on a band)
        # would make one column's arc length jump; replace such outliers by the mean of their x-neighbours
        if nx >= 2:
            mid = 0.5 * (S[:, :-2] + S[:, 2:]); dev = np.linalg.norm(S[:, 1:-1] - mid, axis=2)
            step = np.median(np.linalg.norm(np.diff(S, axis=1), axis=2)) + 1e-12
            pad = np.pad(dev, ((0, 0), (1, 1)), mode='constant')
            bad = (dev > 1.5 * step) & (dev >= pad[:, :-2]) & (dev >= pad[:, 2:])     # the outlier itself, not its neighbours
            if bad.any():
                jj, ii = np.nonzero(bad); S[jj, ii + 1] = mid[jj, ii]
                self.warnings.append(f"constant offsets: {int(bad.sum())} outlier sample(s) smoothed")
        dR = np.linalg.norm(np.diff(S, axis=1), axis=2)
        self.CR = np.concatenate([np.zeros((ny + 1, 1)), np.cumsum(dR, 1)], 1)            # rows: (ny+1, nx+1)
        dC = np.linalg.norm(np.diff(S, axis=0), axis=2)
        self.CC = np.concatenate([np.zeros((1, nx + 1)), np.cumsum(dC, 0)], 0).T           # cols: (nx+1, ny+1)
        def sin_(a, b):
            c = np.cross(a, b)
            r = np.linalg.norm(c, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-15)
            k = np.ones(5) / 5.0; rp = np.pad(r, 2, mode='edge')                     # smooth along the side
            return np.convolve(rp, k, mode='valid')
        self._sraw = (sin_(S[:, 1] - S[:, 0], np.gradient(S[:, 0], axis=0)), sin_(S[:, -1] - S[:, -2], np.gradient(S[:, -1], axis=0)),
                      sin_(S[1, :] - S[0, :], np.gradient(S[0, :], axis=0)), sin_(S[-1, :] - S[-2, :], np.gradient(S[-1, :], axis=0)))
        # the perpendicular (1/sin) correction is ill-defined where a side bends hard (chamfered / bevelled selection
        # corners): raise its floor until the tabulated map has no folds
        for smin in (0.5, 0.7, 0.85, 1.0):
            self._build(D, W, H, smin)
            if self.folds == 0: break
        self.sin_floor = smin
        if self.folds:
            self.warnings.append(f"constant offsets: {self.folds} folded cell(s) remain near a corner")
        if (self.Dx < D - 1e-6 and not self.y_only) or self.Dy < D - 1e-6:
            self.warnings.append(f"constant offsets clamped to {min(self.Dx, self.Dy) * 1000:.0f} mm of {D * 1000:.0f} mm "
                                 "(the panel is too short there on the surface); deeper rings stretch")
    def _build(self, D, W, H, smin):
        import numpy as np
        self.sl, self.sr, self.sb, self.st = (np.clip(v, smin, 1.0) for v in self._sraw)
        LR = self.CR[:, -1]; LC = self.CC[:, -1]
        Dx_lim = float(np.min(0.9 * LR / (1 / self.sl + 1 / self.sr))); Dy_lim = float(np.min(0.9 * LC / (1 / self.sb + 1 / self.st)))
        self.Dx = min(D, 0.45 * W, Dx_lim); self.Dy = min(D, 0.45 * H, Dy_lim); self.D = D
        if self.y_only: self.Dx = 0.0          # v0.9: closed 360 deg bands - only the B / T sides are offset, x stays exact
        # node grid: band edges are nodes (phi has a kink there), + margin nodes outside the rectangle (parts overhang)
        def nodes(L, Dd, k_band=16, k_mid=32):
            if Dd <= 0:
                ext = 0.6 * L; core_ = np.linspace(-L / 2, L / 2, 2 * k_band + k_mid + 1)
                return np.concatenate([[-L / 2 - ext, -L / 2 - ext / 3], core_, [L / 2 + ext / 3, L / 2 + ext]])
            a = np.linspace(-L / 2, -L / 2 + Dd, k_band + 1); b = np.linspace(-L / 2 + Dd, L / 2 - Dd, k_mid + 1); c = np.linspace(L / 2 - Dd, L / 2, k_band + 1)
            core_ = np.concatenate([a, b[1:-1], c]); ext = 0.6 * L
            return np.concatenate([[-L / 2 - ext, -L / 2 - ext / 3], core_, [L / 2 + ext / 3, L / 2 + ext]])
        self.nxs = nodes(W, self.Dx); self.nys = nodes(H, self.Dy)
        NX, NY = np.meshgrid(self.nxs, self.nys)
        PX, PY = self._solve(NX.ravel(), NY.ravel())
        self.TX = PX.reshape(NX.shape); self.TY = PY.reshape(NY.shape)
        self._nx_l = self.nxs.tolist(); self._ny_l = self.nys.tolist(); self._TX_l = self.TX.tolist(); self._TY_l = self.TY.tolist()
        # fold check: every table cell must keep its orientation (both triangles of the bilinear cell)
        TX, TY = self.TX, self.TY
        def cr(ax, ay, bx, by): return ax * by - ay * bx
        e1x = TX[:-1, 1:] - TX[:-1, :-1]; e1y = TY[:-1, 1:] - TY[:-1, :-1]
        e2x = TX[1:, :-1] - TX[:-1, :-1]; e2y = TY[1:, :-1] - TY[:-1, :-1]
        e3x = TX[1:, 1:] - TX[1:, :-1]; e3y = TY[1:, 1:] - TY[1:, :-1]
        e4x = TX[1:, 1:] - TX[:-1, 1:]; e4y = TY[1:, 1:] - TY[:-1, 1:]
        self.folds = int(np.count_nonzero((cr(e1x, e1y, e2x, e2y) <= 0) | (cr(e3x, e3y, e4x, e4y) <= 0) |
                                          (cr(e1x, e1y, e4x, e4y) <= 0) | (cr(e3x, e3y, e2x, e2y) <= 0)))
    # --- 1D solves (vectorised)
    @staticmethod
    def _inv(C, s, grid):
        import numpy as np
        Q = len(s); k = np.clip((C < s[:, None]).sum(1) - 1, 0, C.shape[1] - 2); ar = np.arange(Q)
        c0 = C[ar, k]; c1 = C[ar, k + 1]; t = (s - c0) / np.maximum(c1 - c0, 1e-15)
        return grid[k] + t * (grid[1] - grid[0])
    def _arc(self, a, L, Dd, sA, sB, ext):
        import numpy as np
        b = ext - a; sL = Dd / sA; sR = Dd / sB
        mid = sL + (a - Dd) / max(ext - 2 * Dd, 1e-9) * (L - sR - sL)
        return np.where(a <= Dd, a / sA, np.where(b <= Dd, L - b / sB, mid))
    def _row(self, x, yp):
        import numpy as np
        fj = np.clip((yp + self.H / 2) / self.H * self.ny, 0, self.ny - 1e-9); j = fj.astype(int); b = fj - j
        C = self.CR[j] * (1 - b)[:, None] + self.CR[j + 1] * b[:, None]
        sA = self.sl[j] * (1 - b) + self.sl[j + 1] * b; sB = self.sr[j] * (1 - b) + self.sr[j + 1] * b
        s = self._arc(x + self.W / 2, C[:, -1], self.Dx, sA, sB, self.W)
        return self._inv(C, s, self.xs)
    def _col(self, y, xp):
        import numpy as np
        fi = np.clip((xp + self.W / 2) / self.W * self.nx, 0, self.nx - 1e-9); i = fi.astype(int); a = fi - i
        C = self.CC[i] * (1 - a)[:, None] + self.CC[i + 1] * a[:, None]
        sA = self.sb[i] * (1 - a) + self.sb[i + 1] * a; sB = self.st[i] * (1 - a) + self.st[i + 1] * a
        s = self._arc(y + self.H / 2, C[:, -1], self.Dy, sA, sB, self.H)
        return self._inv(C, s, self.ys)
    def _solve(self, x, y):
        import numpy as np
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        yp = y.copy()
        if self.y_only:
            xp = x.copy(); yp = self._col(y, np.clip(xp, -self.W / 2, self.W / 2))
        else:
            for _ in range(4):
                xp = self._row(x, yp); yp = self._col(y, xp)
            xp = self._row(x, yp)
        # exact on the rectangle's sides (stitched borders weld bit-exact)
        xp = np.where(np.abs(x + self.W / 2) < 1e-12, -self.W / 2, np.where(np.abs(x - self.W / 2) < 1e-12, self.W / 2, xp))
        yp = np.where(np.abs(y + self.H / 2) < 1e-12, -self.H / 2, np.where(np.abs(y - self.H / 2) < 1e-12, self.H / 2, yp))
        return xp, yp
    # --- lookups
    def phi(self, x, y):
        import bisect
        nx_, ny_ = self._nx_l, self._ny_l
        i = min(max(bisect.bisect_right(nx_, x) - 1, 0), len(nx_) - 2); j = min(max(bisect.bisect_right(ny_, y) - 1, 0), len(ny_) - 2)
        a = (x - nx_[i]) / (nx_[i + 1] - nx_[i]); b = (y - ny_[j]) / (ny_[j + 1] - ny_[j])
        TX, TY = self._TX_l, self._TY_l
        w00, w10, w01, w11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
        return (TX[j][i] * w00 + TX[j][i + 1] * w10 + TX[j + 1][i] * w01 + TX[j + 1][i + 1] * w11,
                TY[j][i] * w00 + TY[j][i + 1] * w10 + TY[j + 1][i] * w01 + TY[j + 1][i + 1] * w11)
    def phi_many(self, X, Y):
        import numpy as np
        X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
        i = np.clip(np.searchsorted(self.nxs, X, 'right') - 1, 0, len(self.nxs) - 2); j = np.clip(np.searchsorted(self.nys, Y, 'right') - 1, 0, len(self.nys) - 2)
        a = (X - self.nxs[i]) / (self.nxs[i + 1] - self.nxs[i]); b = (Y - self.nys[j]) / (self.nys[j + 1] - self.nys[j])
        w00, w10, w01, w11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
        TX, TY = self.TX, self.TY
        return (TX[j, i] * w00 + TX[j, i + 1] * w10 + TX[j + 1, i] * w01 + TX[j + 1, i + 1] * w11,
                TY[j, i] * w00 + TY[j, i + 1] * w10 + TY[j + 1, i] * w01 + TY[j + 1, i + 1] * w11)
    def inverse(self, xp, yp, iters=40):
        """flat (x, y) whose phi is (xp, yp) (fixed-point; phi is close to the identity)"""
        x, y = xp, yp
        for _ in range(iters):
            fx, fy = self.phi(x, y); dx, dy = xp - fx, yp - fy
            x += dx; y += dy
            if abs(dx) + abs(dy) < 1e-12: break
        return x, y

class MetricWrap:
    """wrap(phi(x, y), z): constant-width offsets for any wrap (surface / cylinder / sphere / ellipsoid)."""
    metric = True
    def __init__(self, inner, W, H, D, n=48, y_only=False):
        import numpy as np
        self.inner = inner
        if hasattr(inner, 'map_many'):
            samp = lambda X, Y: inner.map_many(np.stack([X, Y, np.zeros_like(X)], 1))
            self.map_many = self._map_many
        else:
            samp = lambda X, Y: [tuple(inner(Vector((x, y, 0.0)))) for x, y in zip(X.tolist(), Y.tolist())]
        self.R = MetricReparam(samp, W, H, D, n, y_only=y_only)
        self.kind = getattr(inner, 'kind', 'wrap') + " +constant offsets"
    def __call__(self, v):
        x, y = self.R.phi(v[0], v[1]); return self.inner(Vector((x, y, v[2])))
    def _map_many(self, P, return_normals=False):
        import numpy as np
        P = np.asarray(P, np.float64); X, Y = self.R.phi_many(P[:, 0], P[:, 1])
        return self.inner.map_many(np.stack([X, Y, P[:, 2]], 1), return_normals=return_normals) if return_normals else \
            self.inner.map_many(np.stack([X, Y, P[:, 2]], 1))
    def surface(self, x, y):
        return self.inner.surface(*self.R.phi(x, y))
    def __getattr__(self, k):
        if k in ('inner', 'R'): raise AttributeError(k)
        return getattr(self.inner, k)


# ------------------------------------------------------------------ parameters
@dataclass
class PanelParams:
    shape: str = 'rect'; corner: str = 'round'
    width: float = 1.0; height: float = 1.0; thickness: float = 0.06
    radius: float = None; corner_segments: int = 4; grid: float = 0.1
    steps: int = 2; step_width: float = 0.07; step_depth: float = 0.025; step_dir: str = 'oi'
    step_widths: list = None; step_depths: list = None
    bolts: int = 0; pipes: int = 0; pipe_dir: str = 'h'; hinge: bool = False; latches: int = 0
    ribs: int = 0; rib_mode: str = 'top'; cables: int = 0; extras: str = ''
    edge: str = 'game'; support: float = 0.004; subd: int = 0; seed: int = 0
    outline: str = None; corners: str = None; profile: str = None; profile_blend: str = None
    # v0.3 top-surface shaping (a height field over the panel in local x, y; topology unchanged)
    slant_mode: str = 'NONE'; slant_angle: float = 5.0; slant_drop: float = 0.02; slant_side: str = 'X+'; slant_dir: float = 0.0
    curve: str = 'NONE'; curve_amount: float = 0.03; curve_axis: str = 'X'; curve_waves: int = 2; shape_grid: float = 0.0
    # v0.4: blend to base (stitched panels on a selection) + fade-out + character line
    blend: str = 'G0'; blend_width: float = 0.06; blend_tension: float = 0.6; blend_rings: int = 0
    fade: str = 'NONE'; fade_length: float = 0.6; fade_to: float = 0.0
    # v0.6.1: constant (metric) offsets on curved targets + per-step edge-loop divisions
    metric_offsets: bool = False; step_divs: list = None
    char_line: bool = False; char_angle: float = 20.0

PRESETS = {
 'A1': dict(shape='rect', corner='round', radius=0.13, corner_segments=4, steps=3, step_widths=[0.06, 0.05, 0.08],
            step_depths=[0.03, 0.02, 0.02], step_dir='oii', bolts=4, latches=2, seed=1),
 'A2': dict(shape='octagon', width=1.0, height=1.1, corner_segments=1, steps=3, step_widths=[0.07, 0.05, 0.06],
            step_depths=[0.03, 0.035, 0.015], step_dir='oio', hinge=True, bolts=8, seed=2),
 'B1': dict(shape='rect', corner='round', width=1.0, height=0.9, radius=0.05, corner_segments=2, steps=1,
            step_widths=[0.05], step_depths=[0.015], step_dir='o', pipes=3, extras='keypad', bolts=4, seed=3),
 'C1': dict(shape='rect', corner='round', radius=0.04, corner_segments=2, steps=3, step_widths=[0.05, 0.09, 0.07],
            step_depths=[0.02, 0.02, 0.02], step_dir='ooo', ribs=5, cables=2, seed=4),
 'C2': dict(shape='rect', corner='round', width=0.9, height=1.1, radius=0.22, corner_segments=6, steps=4,
            step_widths=[0.05, 0.04, 0.06, 0.05], step_depths=[0.03, 0.02, 0.015, 0.02], step_dir='oiio',
            hinge=True, latches=2, seed=5),
 'C3': dict(shape='rect', corner='chamfer', width=1.0, height=0.9, radius=0.06, corner_segments=1, thickness=0.14,
            steps=2, step_widths=[0.05, 0.05], step_depths=[0.02, 0.015], step_dir='oi',
            extras='gauge,vent,label', bolts=4, seed=6),
 'D1': dict(shape='round', width=1.0, height=1.0, steps=4, step_widths=[0.06, 0.05, 0.07, 0.05],
            step_depths=[0.035, 0.02, 0.02, 0.015], step_dir='oioi', extras='hub,clamps', bolts=12, seed=7),
 'D2': dict(shape='rect', corner='round', width=0.8, height=1.0, radius=0.03, corner_segments=2, thickness=0.22,
            steps=1, step_widths=[0.04], step_depths=[0.015], step_dir='o', pipes=3, pipe_dir='v', ribs=6,
            rib_mode='sides', seed=8),
 'D3': dict(shape='octagon', corner_segments=1, steps=2, step_widths=[0.09, 0.05], step_depths=[0.03, 0.045],
            step_dir='oi', extras='braces', bolts=8, seed=9),
}

DEMO_COMPOUND = "0,0.05;0.02,0.07;0.06,0.07;0.085,0.095@0.012;0.13,0.095@0.008;0.13,0.08;0.15,0.08;0.15,0.095;0.19,0.095@0.01;0.23,0.055@0.01;0.3,0.055"
PRESETS_V2 = {
 'V1': dict(outline='pentagon', corners='r0.08', corner_segments=4, profile='chamfer45', step_depth=0.02, bolts=5, seed=11),
 'V2': dict(outline='trapezoid', width=1.0, height=0.85, corners='r0.1,r0.1,c0.06,c0.06', corner_segments=4, profile='lip',
            step_width=0.07, step_depth=0.025, bolts=4, seed=12),
 'V3': dict(outline='obtuse-hex', width=1.05, height=0.9, corners='c0.06', profile='groove', step_width=0.08, step_depth=0.025, bolts=6, seed=13),
 'V4': dict(outline='kite', corners='r0.09', corner_segments=5, profile='fillet', step_width=0.06, bolts=5, seed=14),
 'V5': dict(shape='rect', corner='round', radius=0.12, corner_segments=4, profile='stepped-slant', step_width=0.06,
            step_depth=0.02, bolts=4, seed=15),
 'V6': dict(shape='round', profile='compound', step_width=0.05, step_depth=0.025, extras='hub', bolts=8, seed=16),
 'V7': dict(shape='octagon', corner_segments=1, profile=DEMO_COMPOUND, bolts=8, seed=17),
 'V8': dict(outline='pentagon', corners='r0.1,c0.07,s,r0.06,c0.05', corner_segments=4, profile='compound',
            step_width=0.045, step_depth=0.02, bolts=5, seed=18),
 'V9': dict(outline='obtuse-hex', width=1.05, height=0.9, corners='r0.08', corner_segments=3, profile='curve:SP_DemoProfile', bolts=6, seed=19),
}

def make_demo_profile_curve(name="SP_DemoProfile"):
    """Bezier profile curve (x = inset, y = height) used by preset V9 to test --profile curve:NAME."""
    if name in bpy.data.objects: return bpy.data.objects[name]
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '2D'; cu.resolution_u = 6
    sp = cu.splines.new('BEZIER'); pts = [(0, 0.05), (0.03, 0.085), (0.09, 0.07), (0.13, 0.10), (0.2, 0.06), (0.26, 0.06)]
    sp.bezier_points.add(len(pts) - 1)
    for bp, (x, y) in zip(sp.bezier_points, pts):
        bp.co = (x, y, 0); bp.handle_left_type = bp.handle_right_type = 'AUTO'
    ob = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(ob); ob.hide_render = True
    return ob

# ------------------------------------------------------------------ surface query
class Surface:
    """Height of the panel top as a function of inset; flat bands for part placement."""
    def __init__(self, ol, prof):
        self.ol, self.prof = ol, prof
        pts = [(q[0], q[1]) for q in prof]
        self.pts = pts
        bands = []
        for k in range(1, len(pts)):
            (d0, z0), (d1, z1) = pts[k - 1], pts[k]
            if d1 > d0 + 1e-9 and abs(z1 - z0) < 1e-9:
                if bands and abs(bands[-1][1] - d0) < 1e-9 and abs(bands[-1][2] - z0) < 1e-9: bands[-1][1] = d1
                else: bands.append([d0, d1, z0])
        last = pts[-1]
        if not bands or abs(bands[-1][1] - last[0]) > 1e-9 or abs(bands[-1][2] - last[1]) > 1e-9:
            bands.append([last[0], None, last[1]])
        else:
            bands[-1][1] = None
        self.bands = bands
        self.levels = [(b[0], b[2]) for b in bands]
    def inset(self, x, y):
        return self.ol.inset(x, y)
    def z(self, x, y):
        d = self.inset(x, y); z = self.pts[1][1]
        for k in range(1, len(self.pts)):
            (d0, z0), (d1, z1) = self.pts[k - 1], self.pts[k]
            if d1 > d0 + 1e-12 and d0 - 1e-9 <= d <= d1 + 1e-9:
                z = z0 + (z1 - z0) * (min(max(d, d0), d1) - d0) / (d1 - d0)
        if d >= self.pts[-1][0]: z = self.pts[-1][1]
        return z
    def level_mid(self, i):
        """inset distance at the middle of flat band i."""
        b = self.bands[min(i, len(self.bands) - 1)]
        if i == 0 and b[1] is None and b[0] > 0.06:   # no flat rim (e.g. a sloped curve profile): stay near the rim
            return 0.035
        return b[0] + (b[1] - b[0]) / 2 if b[1] is not None else b[0] + 0.1

# ------------------------------------------------------------------ v0.3 top-surface shaping (slant + curvature)
class ShapeError(ValueError):
    pass

def fade_active(p):
    return getattr(p, 'fade', 'NONE') != 'NONE' and p.fade_to < 1.0 - 1e-6 and p.fade_length > 1e-6

def shape_active(p):
    return (p.slant_mode != 'NONE' and (p.slant_angle if p.slant_mode == 'ANGLE' else p.slant_drop) != 0) or \
           (p.curve != 'NONE' and abs(p.curve_amount) > 1e-9) or fade_active(p)

def smooth5(t):
    """quintic smoothstep: C2 at both ends (0 slope and 0 curvature)"""
    t = min(1.0, max(0.0, t)); return t * t * t * (t * (6 * t - 15) + 10)

def shape_grid_limit(p):
    """grid needed so the shaped top stays smooth: <= 0.12 x the bend/dome radius, <= 1/8 wave length"""
    if fade_active(p) and (p.curve == 'NONE' or abs(p.curve_amount) < 1e-9):
        L = (p.width if p.fade.startswith('X') else p.height) * p.fade_length
        lim = max(L / 8.0, 0.01)
        return min(lim, p.shape_grid) if p.shape_grid else lim
    if p.curve == 'NONE' or abs(p.curve_amount) < 1e-9: return p.shape_grid or None
    s = abs(p.curve_amount)
    if p.curve == 'WAVE':
        L = p.height if p.curve_axis == 'X' else p.width
        lim = L / (8.0 * max(1, p.curve_waves))
    else:
        L = 0.5 * (math.hypot(p.width, p.height) if p.curve == 'DOME' else (p.height if p.curve_axis == 'X' else p.width))
        lim = 0.12 * (L * L + s * s) / (2 * s)
    if p.shape_grid: lim = min(lim, p.shape_grid)
    return lim

class HeightField:
    """v0.3 slant + curvature as a height field h(x, y) in the panel's local (flat) space.
    Slant: the side given by slant_side ('X+' = the +X edge is low ...; CUSTOM = slant_dir degrees) drops by slant_drop
    (DROP) or tan(slant_angle) x extent (ANGLE); the opposite edge keeps its height.
    Curve: BEND = circular arc across curve_axis (axis 'X' = cylinder axis along X, the height varies with y), DOME =
    spherical cap, WAVE = curve_amount x sin(waves * pi * t) across curve_axis (waves 2 = an S). Positive amount = the
    middle rises (convex), negative = it sinks (concave); the edges keep their height (BEND/DOME/WAVE are 0 at the
    outline extremes). The panel body follows with a weight that is 0 on the back face / inset skirt and 1 on every
    level, so walls stretch, nothing is re-meshed: same rings, same poles."""
    def __init__(self, p, ol, prof, inset):
        ring = ol.ring(0.0)
        xs = [q[0] for q in ring]; ys = [q[1] for q in ring]
        self.xlo, self.xhi, self.ylo, self.yhi = min(xs), max(xs), min(ys), max(ys)
        self.cx, self.cy = (self.xlo + self.xhi) / 2, (self.ylo + self.yhi) / 2
        self.p = p; self.ol = ol
        inset = inset and min(q[1] for q in prof) < -1e-9      # v0.4: stitched RAISED blends rise above the surface
        self.inset = inset
        # v0.4 blend rings (kind 'blend'): the shape weight follows the blend's own height fraction, so the slant /
        # curve fades in with the same continuity as the blend profile
        bl = [q for q in prof if len(q) > 2 and q[2] == 'blend']
        self.bw = max(q[0] for q in bl) if bl else 0.0
        self.bH = [q[1] for q in bl if abs(q[0] - self.bw) < 1e-12][0] if bl else 0.0
        # v0.4 fade-out: the whole feature height (levels, blend, shape) is scaled by f(x, y), quintic ramp
        self.fade = p.fade if fade_active(p) else 'NONE'
        if self.fade != 'NONE':
            ax = 0 if self.fade.startswith('X') else 1
            vals = [q[ax] for q in ring]; self.f_lo, self.f_hi = min(vals), max(vals); self.f_ax = ax
            self.f_len = max(1e-6, p.fade_length * (self.f_hi - self.f_lo))
        # slant
        self.drop = 0.0
        if p.slant_mode != 'NONE':
            phi = math.radians({'X+': 0.0, 'X-': 180.0, 'Y+': 90.0, 'Y-': 270.0}.get(p.slant_side, p.slant_dir))
            self.cphi, self.sphi = math.cos(phi), math.sin(phi)
            us = [x * self.cphi + y * self.sphi for x, y in ring]
            self.ulo, self.uhi = min(us), max(us)
            ext = max(self.uhi - self.ulo, 1e-9)
            self.drop = p.slant_drop if p.slant_mode == 'DROP' else math.tan(math.radians(p.slant_angle)) * ext
        # curvature
        self.s = p.curve_amount if p.curve != 'NONE' else 0.0
        self.kind = p.curve
        if self.kind == 'DOME':
            self.L = max(math.hypot(x - self.cx, y - self.cy) for x, y in ring)
        elif self.kind in ('BEND', 'WAVE'):
            self.L = (self.yhi - self.ylo) / 2 if p.curve_axis == 'X' else (self.xhi - self.xlo) / 2
        else:
            self.L = 1.0
        self.R = math.inf
        if abs(self.s) > 1e-9:
            if self.kind in ('BEND', 'DOME'):
                self.R = (self.L ** 2 + self.s ** 2) / (2 * abs(self.s))
                if abs(self.s) > self.L: raise ShapeError(f"curve amount {self.s:.3f} m is more than the half panel extent "
                                                          f"{self.L:.3f} m (beyond a half circle)")
            elif self.kind == 'WAVE':
                k = max(1, p.curve_waves) * math.pi / (2 * self.L)
                self.R = 1.0 / (abs(self.s) * k * k)
        self.concave = abs(self.s) > 1e-9 and (self.s < 0 or self.kind == 'WAVE')
        self.prof = prof
        dz = [q[1] for q in prof if abs(q[0]) < 1e-9]
        self.z_rim = max(dz) if not inset else 0.0
        self.dep = max(1e-6, -min(dz)) if inset else max(1e-6, max(dz))
    def h(self, x, y):
        v = 0.0
        if self.drop:
            u = x * self.cphi + y * self.sphi
            v -= self.drop * (u - self.ulo) / max(self.uhi - self.ulo, 1e-9)
        if self.s:
            if self.kind == 'DOME': t = math.hypot(x - self.cx, y - self.cy)
            elif self.p.curve_axis == 'X': t = y - self.cy
            else: t = x - self.cx
            if self.kind == 'WAVE':
                v += self.s * math.sin(max(1, self.p.curve_waves) * math.pi * (t + self.L) / (2 * self.L))
            else:
                R = self.R; t = min(abs(t), R)
                v += math.copysign(math.sqrt(max(R * R - t * t, 0.0)) - math.sqrt(max(R * R - self.L * self.L, 0.0)), self.s)
        return v
    def fade_f(self, x, y):
        if self.fade == 'NONE': return 1.0
        u = x if self.f_ax == 0 else y
        tails = []
        if self.fade in ('X+', 'Y+', 'X', 'Y'): tails.append((self.f_hi - u) / self.f_len)
        if self.fade in ('X-', 'Y-', 'X', 'Y'): tails.append((u - self.f_lo) / self.f_len)
        t = min(tails)
        return self.p.fade_to + (1.0 - self.p.fade_to) * smooth5(t)
    def weight(self, x, y, z):
        d = self.ol.inset(x, y)
        if d < -1e-6: return 0.0
        if self.bw and abs(self.bH) > 1e-9 and d <= self.bw + 1e-6:
            return max(0.0, min(1.0, z / self.bH))
        if d < 1e-5:
            return max(0.0, min(1.0, (-z / self.dep) if self.inset else (z / self.dep)))
        if self.inset: return 1.0
        return 1.0 if z > 1e-6 else 0.0
    def body_map(self, v):
        z = v[2] + self.weight(v[0], v[1], v[2]) * self.h(v[0], v[1])
        return Vector((v[0], v[1], z * self.fade_f(v[0], v[1])))
    def part_map(self, v):
        return Vector((v[0], v[1], (v[2] + self.h(v[0], v[1])) * self.fade_f(v[0], v[1])))
    def extremes(self, S):
        """h range over the shaped levels (outline ring + every level ring + an interior grid)"""
        pts = list(self.ol.ring(0.0))
        for d, _z in S.levels:
            try: pts += self.ol.ring(d)
            except Exception: pass
        nx = 24
        for i in range(nx + 1):
            for j in range(nx + 1):
                x = self.xlo + (self.xhi - self.xlo) * i / nx; y = self.ylo + (self.yhi - self.ylo) * j / nx
                if self.ol.inset(x, y) >= 0: pts.append((x, y))
        hs = [self.h(x, y) for x, y in pts]
        return min(hs), max(hs)
    def check(self, S, limits=None):
        """raise ShapeError (or return warnings when limits['ignore']) if the shaped top breaks a limit"""
        limits = limits or {}
        hmin, hmax = self.extremes(S)
        lv = [z for _d, z in S.levels]
        msgs = []
        if self.inset:
            z_hi, z_lo = max(lv), min(lv)
            if z_hi + hmax > -0.002 and hmax > 1e-6:
                msgs.append(f"inset level rises to {(z_hi + hmax) * 1000:.1f} mm vs the surface (must stay >= 2 mm below)")
            md = limits.get('max_depth')
            if md is not None and -(z_lo + hmin) > md:
                msgs.append(f"inset bottom reaches {-(z_lo + hmin):.3f} m deep > max depth {md:.3f} m")
        else:
            z_lo = min(lv)
            if z_lo + hmin < 0.003:
                msgs.append(f"slant/curve drives the low side through the base: lowest level {z_lo:.3f} m + "
                            f"{hmin:.3f} m = {(z_lo + hmin) * 1000:.1f} mm (needs >= 3 mm)")
            mh = limits.get('max_height')
            if mh is not None and max(lv) + hmax > mh:
                msgs.append(f"shaped height {max(lv) + hmax:.3f} m > limit {mh:.3f} m")
        if self.concave and self.R < math.inf:
            T = (max(q[1] for q in self.prof) - min(q[1] for q in self.prof))
            if T > 0.5 * self.R + 1e-9:
                msgs.append(f"panel thickness {T:.3f} m > 0.5 x the curve's concave radius {self.R:.3f} m")
        if msgs and not limits.get('ignore'):
            raise ShapeError("; ".join(msgs) + ". Reduce the slant / curve amount, add thickness, or enable 'Ignore Limits'")
        return msgs, (hmin, hmax)

def _remap_object(ob, f, local=True):
    """move every vertex / curve point of ob through f (flat panel space, world = matrix_basis), keeping the object
    transform (mesh made single-user)"""
    M = ob.matrix_basis.copy(); Mi = M.inverted()
    if ob.type == 'MESH':
        me = ob.data.copy() if ob.data.users > 1 else ob.data
        for v in me.vertices: v.co = Mi @ f(M @ v.co)
        me.update(); ob.data = me
    elif ob.type == 'CURVE':
        cu = ob.data.copy() if ob.data.users > 1 else ob.data
        for sp in cu.splines:
            for pt in sp.points:
                q = Mi @ f(M @ Vector(pt.co[:3])); pt.co = (q.x, q.y, q.z, pt.co[3])
            for bp in sp.bezier_points:
                for attr in ('co', 'handle_left', 'handle_right'):
                    setattr(bp, attr, Mi @ f(M @ getattr(bp, attr)))
        ob.data = cu

class _Composed:
    def __init__(self, f, g, kind, grid):
        self.f, self.g, self.kind, self.grid = f, g, kind, grid
    def __call__(self, v):
        return self.f(self.g(v)) if self.f is not None else self.g(v)

# ------------------------------------------------------------------ parts
class Parts:
    def __init__(self, p, coll, mats, rng):
        self.p, self.coll, self.mats, self.rng = p, coll, mats, rng
        self.cache = {}; self.objects = []; self.curves = []; self.part_grid = None; self.max_seg = None; self.bolts = []
    def mesh(self, key, ol, prof, pid, mats=None):
        if key not in self.cache:
            self.cache[key] = solid_to_object(key, ol, prof, edge=self.p.edge, support=min(self.p.support, 0.0015),
                                              plate_base=100 + (pid - 101) * 10, mats=mats or self.mats, rng=self.rng, mesh_only=True)
        return self.cache[key]
    def place(self, me, name, loc, rot=(0, 0, 0), parent=None):
        ob = bpy.data.objects.new(name, me); self.coll.objects.link(ob)
        ob.location = loc; ob.rotation_euler = rot
        if parent: ob.parent = parent
        ob["sp_role"] = "part"
        finish(ob, self.p.edge, self.p.subd, width=0.0015)
        self.objects.append(ob); return ob
    # primitives
    def box(self, key, w, h, t, pid, r=0.004, step=None, mats=None):
        ol = make_outline('rect', 'round' if r > 0 else 'sharp', w, h, r, 2 if r > 0 else 0, grid=min(max(w, h), self.part_grid or 1e9))
        prof = make_profile(t, 0, 0, 0) if not step else make_profile(t, 1, step[0], step[1], step[2])
        return self.mesh(key, ol, prof, pid, mats)
    def cyl(self, key, dia, t, pid, k=2, steps=None):
        ol = Outline('round', 'round', dia, dia, 0, 0, k, k)
        prof = make_profile(t, 0, 0, 0) if not steps else make_profile(t, len(steps), 0, 0, ''.join(s[2] for s in steps),
                                                                        [s[0] for s in steps], [s[1] for s in steps])
        return self.mesh(key, ol, prof, pid)

def pipe_curve(name, pts, radius, coll, fillet=0.05, nseg=6, max_seg=None):
    """Poly curve with filleted bends + round bevel (bevel_resolution 2 -> 8-sided quad tube, open ends)."""
    P = [Vector(p) for p in pts]
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        r = min(fillet, (b - a).length * 0.45, (c - b).length * 0.45)
        p0 = b + (a - b).normalized() * r; p1 = b + (c - b).normalized() * r
        for s in range(nseg + 1):
            t = s / nseg
            out.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t * t * p1)
    out.append(P[-1])
    if max_seg:
        dense = [out[0]]
        for a_, b_ in zip(out[:-1], out[1:]):
            k = max(1, int(math.ceil((b_ - a_).length / max_seg)))
            dense += [a_.lerp(b_, j / k) for j in range(1, k + 1)]
        out = dense
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('POLY'); sp.points.add(len(out) - 1)
    for p, v in zip(sp.points, out): p.co = (v.x, v.y, v.z, 1)
    cu.bevel_mode = 'ROUND'; cu.bevel_depth = radius; cu.bevel_resolution = 2; cu.use_fill_caps = False
    cu.twist_mode = 'MINIMUM'
    ob = bpy.data.objects.new(name, cu); coll.objects.link(ob); ob["sp_role"] = "pipe"
    return ob, out

# ------------------------------------------------------------------ panel
def build_panel(p, name="Panel", offset=(0, 0, 0), coll=None, wrap=None, rigid_bolts=False, body_builder=None,
                outline_hook=None, bolt_check=None, shape_limits=None):
    """Build a panel flat at the origin, optionally wrap it (wrap = a mapping object from make_wrap()), then move to offset.
    v0.2: rigid_bolts  - bolts keep their exact shape: placed on a surface frame (normal + panel tangent) and sunk flush
                         instead of being bent by the wrap.
          body_builder - callable(name, outline, prof, p, mats, rng, coll) -> (body, surface_profile); replaces the
                         closed solid body (used for Inset panels stitched into a base mesh, see panel_patch.py).
          outline_hook - callable(outline) -> outline (e.g. resample the ring to match a selection boundary).
          bolt_check   - dict(edge=, float=, embed=, seams=[(a, b)...], mark=bool) tolerances for the bolt placement
                         check (defaults: BOLT_TOL); the report is stored on body['qp_bolt_report'] (JSON)."""
    rng = random.Random(p.seed)
    final_off = Vector(offset); offset = (0.0, 0.0, 0.0)
    shaped = shape_active(p)
    dens = [g for g in ((wrap.grid if wrap is not None else None), (shape_grid_limit(p) if shaped else None)) if g]
    dens_grid = min(dens) if dens else None
    if dens_grid:
        p = replace(p, grid=min(p.grid, dens_grid))
        # v0.2: also split long corner segments (a 1-segment octagon chamfer is a 0.4 m chord: on a R 0.6 cylinder the
        # flat chord sagged 16 mm under the bent bolts/braces -> they floated). Chamfers stay straight (linear split).
        if not p.outline and p.shape != 'round':
            r_ = p.radius if p.radius is not None else (0.293 * min(p.width, p.height) if p.shape == 'octagon' else 0.1 * min(p.width, p.height))
            corner_ = 'chamfer' if p.shape == 'octagon' else p.corner
            if corner_ != 'sharp':
                L_ = r_ * math.sqrt(2) if corner_ == 'chamfer' else r_ * math.pi / 2
                p = replace(p, corner_segments=max(p.corner_segments, int(math.ceil(L_ / p.grid))))
    if coll is None:
        coll = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(coll)
    mats = get_mats()
    if p.outline:
        ol = make_poly_outline(p.outline, p.width, p.height, p.corners, p.radius if p.radius is not None else 0.08,
                               p.corner_segments, p.grid, max_seg=p.grid if dens_grid else None)
    else:
        ol = make_outline(p.shape, p.corner, p.width, p.height, p.radius, p.corner_segments, p.grid)
    if outline_hook is not None:
        ol = outline_hook(ol)
    if p.profile:
        if p.profile == 'curve:SP_DemoProfile': make_demo_profile_curve()
        prof = build_profile_from_spec(p.profile, p.thickness, p.step_width, p.step_depth, p.profile_blend)
    else:
        prof = make_profile(p.thickness, p.steps, p.step_width, p.step_depth, p.step_dir, p.step_widths, p.step_depths,
                            p.step_divs)
    if getattr(p, 'metric_offsets', False) and wrap is not None and not getattr(wrap, 'metric', False) and not hasattr(wrap, 'flat_of'):
        # v0.6.1: steps / rims keep their true width on the target (selection panels do this in panel_patch)
        D = max(q[0] for q in prof) + (p.support if p.edge == 'subd' else 0.0) + 0.002
        wrap = MetricWrap(wrap, p.width, p.height, D)
    CAP_LOG.clear()
    if body_builder is not None:
        body, prof = body_builder(name + "_body", ol, prof, p, mats, rng, coll)
    else:
        body = solid_to_object(name + "_body", ol, prof, edge=p.edge, support=p.support, mats=mats, rng=rng, coll=coll)
    body["sp_cap_check"] = json.dumps(list(CAP_LOG))
    body["sp_role"] = "body"; body["sp_params"] = json.dumps(asdict(p))
    body["sp_max_inset"] = float(ol.max_inset()); body["sp_profile_inset"] = float(max(q[0] for q in prof))
    # v0.11: the edge bevel stays narrower than the shortest profile segment (step riser / ledge), else the two bevels
    # of a narrow step overlap (self-intersecting faces on curved targets)
    seg_ = [((prof[i + 1][0] - prof[i][0]) ** 2 + (prof[i + 1][1] - prof[i][1]) ** 2) ** 0.5 for i in range(len(prof) - 1)]
    seg_ = [x for x in seg_ if x > 1e-6]
    finish(body, p.edge, p.subd, width=min(0.004, 0.35 * min(seg_)) if seg_ else 0.004)
    S = Surface(ol, prof)
    hf = None
    if shaped:
        try:
            hf = HeightField(p, ol, prof, inset=body_builder is not None)
            shp_msgs, (hmin_, hmax_) = hf.check(S, shape_limits)
        except ShapeError:
            me_ = body.data; bpy.data.objects.remove(body); bpy.data.meshes.remove(me_); raise
        body["qp_shape"] = json.dumps(dict(drop=round(hf.drop, 4), curve=p.curve, amount=p.curve_amount,
                                           R_curve=None if hf.R == math.inf else round(hf.R, 4), concave=hf.concave,
                                           h_min=round(hmin_, 4), h_max=round(hmax_, 4), grid=round(p.grid, 4),
                                           fade=hf.fade, fade_to=p.fade_to if hf.fade != 'NONE' else None,
                                           warnings=shp_msgs))
    P = Parts(p, coll, mats, rng)
    if dens_grid:
        P.part_grid = dens_grid; P.max_seg = dens_grid
    hw, hh = p.width / 2, p.height / 2
    ex = set(x for x in p.extras.split(',') if x)
    jit = lambda s: (rng.random() - 0.5) * s
    # bolts (instanced: all share one mesh)
    if p.bolts:
        bolt = P.cyl("bolt", 0.045, 0.006, 101, k=2, steps=[(0.007, 0.010, 'o')])
        dmid = S.level_mid(0)
        pts = []
        if ol.shape == 'poly':
            cm = ol.corner_mid_points(dmid)
            rg = ol._raw_ring(dmid)
            pts = cm[:p.bolts]
            if p.bolts > len(cm):   # extra bolts at the middle of the straight edges
                mids = []; k = 0
                for i, (st, size, segs) in enumerate(ol.corners):
                    k += segs + 1; ne = ol.ne[i]
                    mids.append(rg[(k - 1 + ne // 2) % len(rg)] if ne > 1 else rg[k % len(rg)]); k += ne - 1
                pts += mids[:p.bolts - len(cm)]
        elif p.shape == 'round':
            Ra, Rb = p.width / 2 - dmid, p.height / 2 - dmid      # v0.2: ellipse when width != height (patch panels)
            pts = [(Ra * math.cos(2 * math.pi * i / p.bolts + 0.2), Rb * math.sin(2 * math.pi * i / p.bolts + 0.2)) for i in range(p.bolts)]
        elif p.shape == 'octagon' or p.bolts == 4 and p.corner != 'chamfer':
            ax, ay = hw - dmid, hh - dmid
            if p.shape == 'octagon':
                c = ol.r * 0.5
                cand = [(ax, ay - c - 0.06), (ax - c - 0.06, ay)]
                pts = []
                for sx in (1, -1):
                    for sy in (1, -1):
                        for (x, y) in cand: pts.append((sx * x, sy * y))
                pts = pts[:p.bolts]
            else:
                rr = max(ol.r - dmid, 0) * (1 - 1 / math.sqrt(2))
                pts = [(sx * (ax - rr), sy * (ay - rr)) for sx in (1, -1) for sy in (1, -1)]
        else:
            ax, ay = hw - dmid, hh - dmid
            pts = [(sx * (ax - 0.04), sy * (ay - 0.04)) for sx in (1, -1) for sy in (1, -1)]
            if p.bolts > 4:
                pts += [(0, ay), (0, -ay), (ax, 0), (-ax, 0)][:p.bolts - 4]
        pts = [fit_to_band(S, x, y, 0, 0.0225 + BOLT_TOL["edge"]) for (x, y) in pts]
        if rigid_bolts and wrap is not None:
            # a rigid bolt keeps its true radius while the band is scaled/sheared by the wrap: refit with the
            # footprint pulled back into flat space by the smallest singular value of the wrap's Jacobian
            for _ in range(2):
                pts = [fit_to_band(S, x, y, 0, 0.0225 / max(0.2, wrap_sigma_min(wrap, x, y, S.z(x, y)))
                                   + BOLT_TOL["edge"]) for (x, y) in pts]
        for i, (x, y) in enumerate(pts):
            bo = P.place(bolt, f"{name}_bolt{i}", (offset[0] + x, offset[1] + y, offset[2] + S.z(x, y)), parent=None)
            bo["qp_flat"] = (float(x), float(y), float(S.z(x, y))); bo["sp_role"] = "part"; bo["qp_part"] = "bolt"
            P.bolts.append(bo)
    # hinges on the left side
    if p.hinge:
        kn_l = 0.07; dia = 0.07 if p.height > 1.0 else 0.06
        knuck = P.cyl("hinge_knuckle", dia, kn_l, 102, k=2, steps=[(0.006, 0.004, 'o')])
        leaf = P.box("hinge_leaf", 0.16, 3 * kn_l + 0.02, 0.012, 103, r=0.008, step=(0.012, 0.004, 'o'))
        for i, yc in enumerate((hh * 0.55, -hh * 0.55)):
            xs = -hw - dia * 0.15
            if p.shape == 'octagon':
                xs = -hw - dia * 0.15
            zc = p.thickness * 0.5 + dia * 0.25
            for kk in range(3):
                y0 = offset[1] + yc + (kk - 1.5) * kn_l + 0.002 * (kk - 1)
                P.place(knuck, f"{name}_hinge{i}_k{kk}", (offset[0] + xs, y0, offset[2] + zc), rot=(-math.pi / 2, 0, 0))
            lx = -hw + 0.07
            P.place(leaf, f"{name}_hinge{i}_leaf", (offset[0] + lx, offset[1] + yc, offset[2] + S.z(lx, yc)))
    # latches on the right side
    if p.latches:
        latch = P.box("latch", 0.11, 0.07, 0.02, 104, r=0.006, step=(0.012, 0.01, 'o'))
        dmid = S.level_mid(0)
        ys = [hh * 0.45, -hh * 0.45] if p.latches == 2 else [hh * (0.8 - 1.6 * i / max(1, p.latches - 1)) for i in range(p.latches)]
        for i, y in enumerate(ys):
            x = hw - 0.045          # clasp sits on the outer frame and overhangs the edge slightly
            P.place(latch, f"{name}_latch{i}", (offset[0] + x, offset[1] + y, offset[2] + S.z(hw - 0.01, y)))
    # ribs
    if p.ribs:
        if p.rib_mode == 'top':
            inner = hw - (S.levels[-1][0] if len(S.levels) > 1 else 0) - 0.06
            rib = P.box("rib", 2 * inner, 0.035, 0.022, 105, r=0.005, step=(0.006, 0.006, 'o'))
            span = 2 * (hh - S.levels[-1][0] - 0.08)
            for i in range(p.ribs):
                y = -span / 2 + span * (i + 0.5) / p.ribs + jit(0.01)
                P.place(rib, f"{name}_rib{i}", (offset[0], offset[1] + y, offset[2] + S.z(0, y)))
        else:
            fin = P.box("fin", 0.06, 0.03, 0.08 * 0 + 0.05, 105, r=0.004)
            for side in (1, -1):
                for i in range(p.ribs):
                    y = -hh * 0.8 + 1.6 * hh * i / max(1, p.ribs - 1)
                    P.place(fin, f"{name}_fin{side}_{i}", (offset[0] + side * (hw + 0.024), offset[1] + y,
                                                        offset[2] + p.thickness * 0.5 - 0.03), rot=(0, 0, 0))
    # pipes / cables (curves) with flange collars
    pr = 0.022
    if p.pipes:
        collar = P.cyl("collar", 2 * pr + 0.022, 0.03, 106, k=2, steps=[(0.006, 0.006, 'o')])
        zt = S.z(0, 0)
        for i in range(p.pipes):
            if p.pipe_dir == 'h':
                y = -hh * 0.5 + hh * 0.5 * i + jit(0.02)
                x0, x1 = -hw + 0.12, hw - 0.12
                jog = 0.08 * (1 if i % 2 else -1)
                pts = [(x0, y, zt + pr + 0.012), (-0.15, y, zt + pr + 0.012), (-0.05, y + jog, zt + pr + 0.012),
                       (0.15, y + jog, zt + pr + 0.012), (0.25, y, zt + pr + 0.012), (x1, y, zt + pr + 0.012)]
                ends = [((x0, y), (0, math.pi / 2, 0)), ((x1, y), (0, math.pi / 2, 0))]
            else:
                x = -hw * 0.45 + hw * 0.45 * i + jit(0.02)
                y0, y1 = -hh + 0.1, hh - 0.1
                pts = [(x, y0, zt + pr + 0.012), (x, y1, zt + pr + 0.012)]
                ends = [((x, y0), (math.pi / 2, 0, 0)), ((x, y1), (math.pi / 2, 0, 0))]
            pts = [(a + offset[0], b + offset[1], c + offset[2]) for a, b, c in pts]
            cob, _ = pipe_curve(f"{name}_pipe{i}", pts, pr, coll, fillet=0.06, max_seg=P.max_seg)
            cob.data.materials.append(mats[0]); P.curves.append(cob)
            for j, ((ex_, ey_), rot) in enumerate(ends):
                ob = P.place(collar, f"{name}_pipe{i}_collar{j}", (offset[0] + ex_, offset[1] + ey_, offset[2] + zt + pr + 0.012), rot=rot)
                ob.location -= ob.matrix_world.to_3x3() @ Vector((0, 0, 0.015))
                # move collar origin so it is centred on the pipe axis
    if p.cables:
        cr = 0.009
        ztop = S.z(0, 0) + 0.022 + 0.006 + 0.008 + cr
        for i in range(p.cables):
            x = -0.18 + 0.36 * i / max(1, p.cables - 1) + jit(0.03)
            pts = []
            for s in range(13):
                t = s / 12; y = -hh + 0.1 + t * (2 * hh - 0.2)
                pts.append((offset[0] + x + 0.03 * math.sin(t * math.pi * 2 + i), offset[1] + y,
                            offset[2] + ztop + 0.01 * math.sin(t * math.pi)))
            cob, _ = pipe_curve(f"{name}_cable{i}", pts, cr, coll, fillet=0.02, nseg=2, max_seg=P.max_seg)
            cob.data.materials.append(mats[1]); P.curves.append(cob)
    # extras
    if 'keypad' in ex:
        kp = P.box("keypad_box", 0.2, 0.15, 0.045, 107, r=0.01, step=(0.015, -0.01, 'i'))
        x, y = hw * 0.5, -hh * 0.62
        z = S.z(x, y)
        P.place(kp, f"{name}_keypad", (offset[0] + x, offset[1] + y, offset[2] + z))
        btn = P.box("key", 0.03, 0.025, 0.012, 108, r=0.003)
        for a in range(3):
            for b in range(3):
                P.place(btn, f"{name}_key{a}{b}", (offset[0] + x - 0.045 + 0.045 * a, offset[1] + y - 0.035 + 0.035 * b,
                                                   offset[2] + z + 0.035))
    if 'gauge' in ex:
        g = P.cyl("gauge", 0.2, 0.03, 109, k=4, steps=[(0.015, 0.01, 'o'), (0.012, -0.022, 'i')])
        x, y = -hw * 0.5, hh * 0.35
        z = S.z(x, y); P.place(g, f"{name}_gauge", (offset[0] + x, offset[1] + y, offset[2] + z))
        nd = P.box("needle", 0.07, 0.008, 0.004, 110, r=0)
        P.place(nd, f"{name}_needle", (offset[0] + x + 0.02, offset[1] + y + 0.015, offset[2] + z + 0.02), rot=(0, 0, 0.6))
    if 'vent' in ex:
        v = P.box("vent_frame", 0.38, 0.24, 0.035, 111, r=0.012, step=(0.025, -0.025, 'i'))
        x, y = hw * 0.4, hh * 0.3
        z = S.z(x, y); P.place(v, f"{name}_vent", (offset[0] + x, offset[1] + y, offset[2] + z))
        sl = P.box("vent_slat", 0.31, 0.022, 0.006, 112, r=0)
        for i in range(6):
            P.place(sl, f"{name}_slat{i}", (offset[0] + x, offset[1] + y - 0.075 + 0.03 * i, offset[2] + z + 0.016),
                    rot=(0.5, 0, 0))
    if 'label' in ex:
        lb = P.box("label_plate", 0.3, 0.08, 0.003, 113, r=0.004, mats=get_label_mats())
        x, y = -hw * 0.25, -hh * 0.45
        P.place(lb, f"{name}_label", (offset[0] + x, offset[1] + y, offset[2] + S.z(x, y)))
    if 'hub' in ex:
        hub = P.cyl("hub", 0.32, 0.03, 114, k=4, steps=[(0.03, 0.02, 'o'), (0.03, 0.015, 'o'), (0.025, -0.01, 'i')])
        P.place(hub, f"{name}_hub", (offset[0], offset[1], offset[2] + S.z(0, 0)))
    if 'clamps' in ex:
        cl = P.box("clamp", 0.14, 0.055, 0.02, 115, r=0.006, step=(0.01, 0.008, 'o'))
        Rr = p.width / 2 - S.levels[2][0] + 0.02 if len(S.levels) > 2 else p.width * 0.3
        for i in range(8):
            a = 2 * math.pi * i / 8
            x, y = Rr * math.cos(a), Rr * math.sin(a)
            P.place(cl, f"{name}_clamp{i}", (offset[0] + x, offset[1] + y, offset[2] + S.z(x * 0.97, y * 0.97)), rot=(0, 0, a))
    if 'braces' in ex:
        # v0.2 fix: v0.1 stacked brace 1 at +0.031 on top of brace 0, so it floated over the plate everywhere except the
        # crossing (visible as floating braces when wrapped on a cylinder) and both ends ran into the step wall.
        # Now both diagonals sit ON the plate: brace 0 is one piece, brace 1 is two halves butting into it; the
        # length is measured so the ends stay on the inner plate (clearance 0.02 m from the step wall).
        lvl_d = S.levels[-1][0]; bw, bt, gap_ = 0.06, 0.03, 0.002
        def reach(ang):
            dx, dy = math.cos(ang), math.sin(ang); lo, hi = 0.0, max(p.width, p.height)
            for _ in range(40):
                mid = (lo + hi) / 2
                if S.inset(mid * dx, mid * dy) >= lvl_d + 0.02 + bw / 2: lo = mid
                else: hi = mid
            return lo
        z = S.z(0, 0)
        for i, a in enumerate((math.pi / 4, -math.pi / 4)):
            Lh = min(reach(a), reach(a + math.pi))
            if i == 0:
                br = P.box("brace_%.4f" % (2 * Lh), 2 * Lh, bw, bt, 116, r=0.006, step=(0.01, 0.006, 'o'))
                P.place(br, f"{name}_brace0", (offset[0], offset[1], offset[2] + z), rot=(0, 0, a))
            else:
                hl = Lh - bw / 2 - gap_
                if hl > 0.03:
                    bh = P.box("brace_half_%.4f" % hl, hl, bw, bt, 116, r=0.006, step=(0.01, 0.006, 'o'))
                    for sg, tag in ((1, 'a'), (-1, 'b')):
                        c = sg * (bw / 2 + gap_ + hl / 2)
                        P.place(bh, f"{name}_brace1{tag}", (offset[0] + c * math.cos(a), offset[1] + c * math.sin(a),
                                                            offset[2] + z), rot=(0, 0, a))
        P.place(P.cyl("brace_hub", 0.12, 0.02, 117, k=2, steps=[(0.015, 0.01, 'o')]), f"{name}_brace_hub",
                (offset[0], offset[1], offset[2] + z + bt + 0.006))
    rigid = set(P.bolts) if rigid_bolts else set()
    flat_mats = {o.name: (o.matrix_basis.copy(), o.data) for o in P.bolts}
    f_rigid = wrap
    if hf is not None:
        # v0.3: shape the top in flat space (body by weight, parts and pipes ride the shaped top); rigid bolts are
        # placed later on the composed map, so they sit on the slanted / curved normal with their exact shape
        _remap_object(body, hf.body_map)
        for o in [o for o in P.objects if o not in rigid] + list(P.curves):
            _remap_object(o, hf.part_map)
        f_rigid = _Composed(wrap, hf.part_map, ("shaped+" + wrap.kind) if wrap is not None else "shaped", dens_grid)
    if wrap is not None:
        st = apply_wrap(body, [o for o in P.objects if o not in rigid], P.curves, wrap)
        if getattr(wrap, 'metric', False) and hasattr(wrap, 'R'):
            st['metric'] = dict(band_mm=round(wrap.R.D * 1000, 1), band_used_mm=round(min(wrap.R.Dx, wrap.R.Dy) * 1000, 1), sin_floor=wrap.R.sin_floor, folds=wrap.R.folds, warnings=wrap.R.warnings)
        body["sp_wrap_stats"] = json.dumps(st)
    if P.bolts:
        tol = dict(BOLT_TOL); tol.update(bolt_check or {})
        rep_ = seat_and_check_bolts(body, P.bolts, S, f_rigid, rigid_bolts, tol, flat_mats)
        body["qp_bolt_report"] = json.dumps(rep_)
    for o in [body] + P.objects + P.curves:
        o.location = o.location + final_off
    return body, P.objects, P.curves

# ------------------------------------------------------------------ rigid parts + bolt placement check (v0.2)
BOLT_TOL = dict(edge=0.004, float=0.0005, embed=0.004, seams=(), mark=True)

def rigid_frame(f, loc, eps=1e-4):
    """World matrix of a rigid part whose flat placement point is loc: origin f(loc), Z = surface normal (direction
    of the wrap's height offset), X = the panel's x tangent projected into the tangent plane. f None = flat."""
    loc = Vector(loc)
    if f is None: return Matrix.Translation(loc)
    ex, ey, ez = Vector((eps, 0, 0)), Vector((0, eps, 0)), Vector((0, 0, eps))
    if hasattr(f, "map_many"):          # v0.6: one batched call instead of 7 (surface wraps)
        Q = f.map_many([tuple(q) for q in (loc, loc + ex, loc - ex, loc + ey, loc - ey, loc + ez, loc - ez)])
        p0 = Vector(Q[0]); tx = Vector(Q[1] - Q[2]); ty = Vector(Q[3] - Q[4]); nz = Vector(Q[5] - Q[6])
    else:
        p0 = f(loc)
        tx = f(loc + ex) - f(loc - ex); ty = f(loc + ey) - f(loc - ey); nz = f(loc + ez) - f(loc - ez)
    # v0.3: the true normal of the (possibly slanted / curved) level surface; oriented like the height offset
    N = tx.cross(ty)
    if N.length < 1e-12: N = nz.copy()
    N.normalize()
    if nz.length > 1e-12 and N.dot(nz) < 0: N = -N
    T = tx - N * tx.dot(N)
    if T.length < 1e-12: T = ty.cross(N)
    T.normalize(); Bv = N.cross(T)
    M = Matrix((T, Bv, N)).transposed().to_4x4(); M.translation = p0
    return M

def _seg_dist(p, a, b):
    ab = b - a; t = 0.0 if ab.length_squared < 1e-18 else max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (a + ab * t - p).length

def wrap_sigma_min(f, x, y, z, e=1e-4):
    """smallest singular value of the wrap's in-plane Jacobian at flat point (x, y, z) (1.0 = no shrink)"""
    P = Vector((x, y, z))
    if hasattr(f, "map_many"):
        Q = f.map_many([(x + e, y, z), (x - e, y, z), (x, y + e, z), (x, y - e, z)])
        tx = Vector(Q[0] - Q[1]) / (2 * e); ty = Vector(Q[2] - Q[3]) / (2 * e)
    else:
        tx = (f(P + Vector((e, 0, 0))) - f(P - Vector((e, 0, 0)))) / (2 * e)
        ty = (f(P + Vector((0, e, 0))) - f(P - Vector((0, e, 0)))) / (2 * e)
    a, b, c = tx.dot(tx), tx.dot(ty), ty.dot(ty)
    lam = (a + c) / 2 - math.sqrt(max(0.0, ((a - c) / 2) ** 2 + b * b))
    return math.sqrt(max(lam, 0.0))

def fit_to_band(S, x, y, band, clear):
    """v0.2: move a part centre (x, y) radially (towards/away from the panel centre) so its footprint of radius
    clear stays inside flat band `band` (no overhang over a step edge or the panel rim). Unchanged if already fine or
    if the band is narrower than 2*clear."""
    b0, b1, _ = S.bands[min(band, len(S.bands) - 1)]
    lo_d = b0 + clear; hi_d = (b1 - clear) if b1 is not None else 1e9
    if lo_d > hi_d: lo_d = hi_d = (b0 + b1) / 2          # band narrower than the part: centre it (still flagged)
    d = S.inset(x, y)
    if lo_d - 1e-9 <= d <= hi_d + 1e-9 or math.hypot(x, y) < 1e-9: return (x, y)
    target = lo_d if d < lo_d else hi_d
    lo, hi = (0.0, 1.0) if d < lo_d else (1.0, 4.0)       # inset grows towards the centre (convex outline)
    for _ in range(50):
        mid = (lo + hi) / 2
        dm = S.inset(x * mid, y * mid)
        if dm >= target: lo = mid          # still at/inside the target inset: may move further out
        else: hi = mid
    t = lo
    return (x * t, y * t)

def _ray_gap(tree, w, N, h, reach=0.08):
    """signed gap of point w above the surface below it (along -N); None if nothing is hit. Jittered retries: a ray
    exactly through a BVH edge/vertex can slip through."""
    t1 = N.orthogonal().normalized(); t2 = N.cross(t1); k = 2e-5
    for jx, jy in ((0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1), (3, 2)):
        o = w + N * h + t1 * (jx * k) + t2 * (jy * k); travelled = 0.0
        for _ in range(4):
            hit = tree.ray_cast(o, -N, h + reach - travelled)
            if hit[0] is None: break
            if abs(hit[1].dot(N)) > 0.5: return travelled + hit[3] - h
            travelled += hit[3] + 1e-5; o = hit[0] - N * 1e-5      # passed a wall face: keep going down
        else:
            continue
        if hit[0] is not None: return travelled - h
    loc, n, idx, dist = tree.find_nearest(w)       # rays can slip through a shared edge of a curved cage
    if loc is not None and dist < 0.002 and n.dot(N) > 0.5: return (w - loc).dot(n)
    return None

def flag_material():
    m = bpy.data.materials.get("QP_flagged") or bpy.data.materials.new("QP_flagged")
    m.diffuse_color = (0.95, 0.12, 0.08, 1); return m

def seat_and_check_bolts(body, bolts, S, f, rigid, tol, flat_mats):
    """Rigid: place each bolt on rigid_frame() and sink it along the normal by the largest gap of its base points
    (so the whole base is flush: no visible gap; on convex surfaces the centre ends up slightly embedded).
    Conforming: bolts were bent by the wrap; only measured (incl. their deviation from the rigid shape).
    Check: flat-space clearance to the band's step edges (bevel/wall), base gap (floating) and embed depth (ray cast
    along -normal onto the panel cage), distance to seam segments. Flags go to ob['qp_flags'] (+ red object colour and
    an object-linked 'QP_flagged' material when tol['mark'])."""
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(body.matrix_basis)
    tris = bm.calc_loop_triangles()   # explicit triangles: FromBMesh rays occasionally slipped through warped quads
    tree = BVHTree.FromPolygons([v.co.copy() for v in bm.verts], [[l.vert.index for l in t] for t in tris])
    bm.free()
    out = []
    for ob in bolts:
        x, y, z = ob["qp_flat"]
        M0, me0 = flat_mats[ob.name]
        vz = [v.co.z for v in me0.vertices]; zmin = min(vz)
        base_idx = [i for i, v in enumerate(me0.vertices) if v.co.z < zmin + 1e-6]
        r_b = max(math.hypot(me0.vertices[i].co.x, me0.vertices[i].co.y) for i in base_idx)
        Mf = rigid_frame(f, Vector((x, y, z)))
        N = (Mf.to_3x3() @ Vector((0, 0, 1))).normalized()
        if rigid:
            R3 = M0.to_3x3()   # the part's own rotation in flat space (bolts: identity)
            def _try(xx, yy):
                zz = S.z(xx, yy); Mq = rigid_frame(f, Vector((xx, yy, zz)))
                Nq = (Mq.to_3x3() @ Vector((0, 0, 1))).normalized(); Mb_ = Mq @ R3.to_4x4()
                Wq = [Mb_ @ me0.vertices[i].co for i in base_idx]
                ok = True
                for w in Wq:
                    hit = tree.ray_cast(w + Nq * 0.02, -Nq, 0.02 + 0.03)
                    if hit[0] is None or abs(hit[1].dot(Nq)) < 0.5: ok = False; break
                return ok, Mq, Nq, Mb_, Wq, zz
            ok, Mf, N, Mb_, W, _ = _try(x, y)
            if not ok and f is not None and math.hypot(x, y) > 1e-6:
                # rigid footprint hits a step wall / misses the cage: nudge it radially (<= 12 mm) to the nearest clean spot
                rr = math.hypot(x, y)
                for k in range(1, 7):
                    found = False
                    for sgn in (-1, 1):
                        t = 1 + sgn * 0.002 * k / rr
                        r_ = _try(x * t, y * t)
                        if r_[0] and S.inset(x * t, y * t) is not None:
                            x, y = x * t, y * t; ok, Mf, N, Mb_, W, z = r_; found = True; break
                    if found:
                        ob["qp_flat"] = (float(x), float(y), float(z)); break
            ob.matrix_basis = Mb_
            dev = 0.0
        else:
            Mb = ob.matrix_basis
            W = [Mb @ ob.data.vertices[i].co for i in base_idx]
            Mr = Mf @ M0.to_3x3().to_4x4()
            dev = max(((Mr @ v0.co) - (Mb @ v1.co)).length for v0, v1 in zip(me0.vertices, ob.data.vertices)) if f else 0.0
        h = 0.02; gaps = [_ray_gap(tree, w, N, h) for w in W]
        valid = [g for g in gaps if g is not None]
        sink = 0.0
        if rigid and valid:
            # flush: sink by the largest base gap; points hanging over a lower step (gap > 3 mm above the centre's)
            # are ignored for the sink (the part is flagged crosses_edge instead of being buried)
            ci = min(range(len(base_idx)), key=lambda k: me0.vertices[base_idx[k]].co.xy.length)
            gc = gaps[ci] if gaps[ci] is not None else min(valid)
            sink = max(0.0, max(g for g in valid if g <= gc + 0.003) if any(g <= gc + 0.003 for g in valid) else gc)
            ob.matrix_basis = Matrix.Translation(-N * sink) @ ob.matrix_basis
            valid = [g - sink for g in valid]
        gmax = max(valid) if valid else None
        embed = max(0.0, -min(valid)) if valid else None
        d = S.inset(x, y); edge = None
        stretch = 1.0
        if rigid and f is not None:   # rigid parts keep their true size; the band is scaled by the wrap's local stretch
            stretch = wrap_sigma_min(f, x, y, z)
        for b0, b1, zb in S.bands:
            if b0 - 1e-9 <= d <= (b1 if b1 is not None else 1e9) + 1e-9:
                edge = min(d - b0, (b1 - d) if b1 is not None else 1e9) * stretch - r_b
        flags = []
        if edge is None:
            flags.append("not_on_flat_band")
            edge = -min(min(abs(d - b0), abs(d - b1) if b1 is not None else 1e9) for b0, b1, zb in S.bands) - r_b
        elif edge < 0: flags.append("crosses_edge")
        elif edge < tol["edge"] - 1e-5: flags.append("near_edge")
        wall = False
        for w in W:   # a wall face between the base point and 'h' above it = the rigid footprint overhangs a step
            hit = tree.ray_cast(w + N * h, -N, h - 1e-4)
            if hit[0] is not None and abs(hit[1].dot(N)) < 0.5: wall = True
        if wall and "crosses_edge" not in flags: flags.append("crosses_edge")
        if len(valid) < len(gaps) and not wall: flags.append("off_panel")
        if gmax is not None and gmax > tol["float"]: flags.append("floating")
        if embed is not None and embed > tol["embed"]: flags.append("embedded")
        c = ob.matrix_basis.translation.copy()
        sd = min((_seg_dist(c, Vector(a), Vector(b)) for a, b in tol.get("seams") or ()), default=1e9)
        if sd < r_b + tol["edge"]: flags.append("on_seam")
        ob["qp_flags"] = ",".join(flags); ob["qp_rigid"] = bool(rigid)
        if flags and tol.get("mark", True):
            ob.color = (1.0, 0.15, 0.1, 1)
            fm = flag_material()
            for sl in ob.material_slots:
                sl.link = 'OBJECT'; sl.material = fm
        out.append(dict(name=ob.name, rigid=bool(rigid), flat=[round(x, 4), round(y, 4)], sink_mm=round(sink * 1000, 3),
                        gap_max_mm=None if gmax is None else round(gmax * 1000, 3),
                        embed_mm=None if embed is None else round(embed * 1000, 3),
                        edge_clear_mm=round(edge * 1000, 2), seam_dist_mm=None if sd > 1e8 else round(sd * 1000, 2),
                        shape_dev_mm=round(dev * 1000, 3), stretch=round(stretch, 3), flags=flags))
    return out

# ------------------------------------------------------------------ curved surfaces (wrap)
class WrapError(RuntimeError):
    pass

class CylinderWrap:
    """Analytic: panel x runs around a cylinder of radius R (axis along Y, at z = -R); arc length kept at the back face,
    heights kept along the surface normal. R < 0 puts the panel on the inside (concave) of the cylinder."""
    def __init__(self, R, grid=None):
        self.R = R; self.grid = grid if grid else 0.12 * abs(R); self.kind = f"cylinder R={R:g}"
    def __call__(self, v):
        R = self.R; a = v.x / R
        return Vector(((R + v.z) * math.sin(a), v.y, (R + v.z) * math.cos(a) - R))

class SphereWrap:
    """Analytic: azimuthal-equidistant map onto a sphere of radius R (centre at z = -R); radial distances kept."""
    def __init__(self, R, grid=None):
        self.R = R; self.grid = grid if grid else 0.12 * abs(R); self.kind = f"sphere R={R:g}"
    def __call__(self, v):
        R = self.R; rho = math.hypot(v.x, v.y)
        if rho < 1e-12: return Vector((0, 0, v.z))
        th = rho / R; c, s_ = v.x / rho, v.y / rho
        n = Vector((math.sin(th) * c, math.sin(th) * s_, math.cos(th)))
        return n * (R + v.z) - Vector((0, 0, R))

class ProjectWrap:
    """Any mesh target (named object, generated ellipsoid or hull): each flat point (x, y) is cast along -N0 from the
    tangent frame at the anchor; the hit point is offset by z along the barycentric-interpolated vertex normal
    (smooth), so step heights follow the surface normal. Orthographic: lengths stretch by 1/cos(slope)."""
    def __init__(self, target, at=None, axis=(1, 0, 0), grid=0.05, _shared=None):
        self.grid = grid; self.target = target; self.kind = f"project onto {target.name}"
        if _shared is None:
            bm = bmesh.new(); bm.from_mesh(target.data); bm.transform(target.matrix_world)
            bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.normal_update()
            bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
            co = [v.co.copy() for v in bm.verts]; vn = [v.normal.copy() for v in bm.verts]
            tris = [tuple(v.index for v in f.verts) for f in bm.faces]
            tree = BVHTree.FromBMesh(bm); bm.free()
            mn = Vector([min(c[i] for c in co) for i in range(3)]); mx = Vector([max(c[i] for c in co) for i in range(3)])
            _shared = (co, vn, tris, tree, (mx - mn).length, (mn + mx) / 2, mx)
        self.sh = _shared
        co, vn, tris, tree, L, cen, mx = _shared
        if at is None: at = Vector((cen.x, cen.y, mx.z + L))
        loc, _, idx, _ = tree.find_nearest(Vector(at))
        self.S0 = loc; self.N0 = self.normal_at(loc, idx)
        ax = Vector(axis); t1 = ax - self.N0 * ax.dot(self.N0)
        if t1.length < 1e-6: raise WrapError("--wrap-axis is parallel to the surface normal at the anchor")
        self.t1 = t1.normalized(); self.t2 = self.N0.cross(self.t1); self.L = L; self.axis = axis
    def normal_at(self, p, idx):
        co, vn, tris = self.sh[0], self.sh[1], self.sh[2]
        a, b, c = tris[idx]
        from mathutils.geometry import barycentric_transform
        w = barycentric_transform(p, co[a], co[b], co[c], Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
        n = vn[a] * w.x + vn[b] * w.y + vn[c] * w.z
        return n.normalized()
    def surface(self, x, y):
        O = self.S0 + self.t1 * x + self.t2 * y + self.N0 * self.L
        H, fn, idx, _ = self.sh[3].ray_cast(O, -self.N0)
        k = 1e-6 * self.L
        # a ray exactly on a target edge/vertex can slip through and hit the far side from inside: retry jittered
        for jx, jy in ((1, 1), (-1, 1), (1, -1), (-1, -1), (3, 2), (-2, 3)):
            if H is not None and fn.dot(self.N0) > 0: break
            H, fn, idx, _ = self.sh[3].ray_cast(O + self.t1 * (jx * k) + self.t2 * (jy * k), -self.N0)
        if H is not None and fn.dot(self.N0) <= 0: H = None
        if H is None:
            raise WrapError(f"ray for flat point ({x:.3f}, {y:.3f}) missed the target: panel is larger than the part of "
                            f"the surface visible from its anchor normal")
        return H, self.normal_at(H, idx)
    def __call__(self, v):
        H, N = self.surface(v.x, v.y)
        return H + N * v.z
    def moved(self, x, y):
        """the same target, re-anchored at flat strip position (x, y) (for laying several panels along a strip)."""
        H, _ = self.surface(x, y)
        return ProjectWrap(self.target, at=H, axis=self.axis, grid=self.grid, _shared=self.sh)

def make_ellipsoid_target(a, b, c, name="WrapTarget", coll=None):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=128, v_segments=64, radius=1.0)
    for v in bm.verts: v.co = Vector((v.co.x * a, v.co.y * b, v.co.z * c))
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    me.shade_smooth()
    ob = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(ob); ob["sp_role"] = "target"
    return ob

def make_hull_target(name="Hull", L=7.0, B=1.5, D=1.0, nx=160, nt=96, coll=None):
    """Ship-hull-like test surface: superellipse sections lofted along X with a fine bow/stern taper (open ends)."""
    bm = bmesh.new(); rows = []
    for i in range(nx + 1):
        x = -L / 2 + L * i / nx; u = 2 * x / L
        b = max(B * (1 - abs(u) ** 2.4) ** 0.45, 0.03); d = D * (1 - 0.25 * abs(u) ** 3)
        row = []
        for j in range(nt):
            t = 2 * math.pi * j / nt; ct, st = math.cos(t), math.sin(t)
            y = b * math.copysign(abs(ct) ** (2 / 3.0), ct); z = d * math.copysign(abs(st) ** (2 / 3.0), st)
            row.append(bm.verts.new((x, y, z)))
        rows.append(row)
    for i in range(nx):
        for j in range(nt):
            bm.faces.new((rows[i][j], rows[i][(j + 1) % nt], rows[i + 1][(j + 1) % nt], rows[i + 1][j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.shade_smooth()
    ob = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(ob); ob["sp_role"] = "target"
    return ob

def make_wrap_visual(w, coll=None, length=1.6):
    """Context geometry for renders of analytic wraps (not a deformation target)."""
    if isinstance(w, CylinderWrap) and w.R > 0:
        bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=False, segments=128, radius1=w.R - 0.002, radius2=w.R - 0.002, depth=length)
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'X'))
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, -w.R))
    elif isinstance(w, SphereWrap) and w.R > 0:
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=96, v_segments=48, radius=w.R - 0.002)
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, -w.R))
    else:
        return None
    me = bpy.data.meshes.new("WrapVisual"); bm.to_mesh(me); bm.free(); me.shade_smooth()
    ob = bpy.data.objects.new("WrapVisual", me); (coll or bpy.context.scene.collection).objects.link(ob); ob["sp_role"] = "target"
    return ob

def _face_metrics(bm):
    out = []
    for f in bm.faces:
        vs = [v.co for v in f.verts]; n = len(vs); angs = []
        for k in range(n):
            a = vs[k - 1] - vs[k]; b = vs[(k + 1) % n] - vs[k]
            angs.append(math.degrees(a.angle(b, 0.0)) if a.length > 1e-12 and b.length > 1e-12 else 0.0)
        out.append((f.calc_area(), angs, f.calc_center_median().copy(), f.normal.copy()))
    return out

def _apply_wrap_fast(body, parts, curves, f):
    """v0.6: batched mapping (f.map_many, numpy) + cheap stats (area ratios from polygon areas, flips from normals)."""
    import numpy as np
    me = body.data; nf = len(me.polygons)
    M = body.matrix_basis.copy()
    a0 = np.empty(nf); me.polygons.foreach_get('area', a0)
    n0 = np.empty(nf * 3); me.polygons.foreach_get('normal', n0); n0 = n0.reshape(-1, 3) @ np.array(M.to_3x3()).T
    c0 = np.empty(nf * 3); me.polygons.foreach_get('center', c0); c0 = c0.reshape(-1, 3)
    for ob in [body] + list(parts):
        Mo = np.array(ob.matrix_basis); m = ob.data.copy() if ob is not body else ob.data
        n = len(m.vertices); co = np.empty(n * 3); m.vertices.foreach_get('co', co); co = co.reshape(-1, 3) @ Mo[:3, :3].T + Mo[:3, 3]
        m.vertices.foreach_set('co', np.ascontiguousarray(f.map_many(co), np.float32).ravel()); m.update()
        ob.data = m; ob.matrix_basis = Matrix.Identity(4)
    for ob in curves:
        Mc = ob.matrix_basis.copy(); cu = ob.data.copy()
        for sp in cu.splines:
            pts = np.array([list(Mc @ Vector(pt.co[:3])) for pt in sp.points])
            if len(pts):
                q = f.map_many(pts)
                for pt, qq in zip(sp.points, q): pt.co = (qq[0], qq[1], qq[2], 1)
        ob.data = cu; ob.matrix_basis = Matrix.Identity(4)
    me = body.data; me.update()
    a1 = np.empty(nf); me.polygons.foreach_get('area', a1)
    n1 = np.empty(nf * 3); me.polygons.foreach_get('normal', n1); n1 = n1.reshape(-1, 3)
    cw = np.array([c0[:, 0], c0[:, 1], np.zeros(nf)]).T
    _, Ns = f.map_many(cw, return_normals=True)
    t1 = np.asarray(f.t1, float); t1s = t1[None] - Ns * (Ns @ t1)[:, None]; t1s /= np.maximum(np.linalg.norm(t1s, axis=1, keepdims=True), 1e-12)
    t2s = np.cross(Ns, t1s)
    exp = t1s * n0[:, 0:1] + t2s * n0[:, 1:2] + Ns * n0[:, 2:3]
    flips = int(((exp * n1).sum(1) < -0.2).sum())
    r = np.where(a0 > 1e-14, a1 / np.maximum(a0, 1e-14), 1.0); r.sort()
    return dict(kind=f.kind, faces=int(nf), area_ratio_min=round(float(r[0]), 4), area_ratio_max=round(float(r[-1]), 4),
                area_ratio_p01=round(float(r[int(0.01 * (nf - 1))]), 4), flipped=flips, misses=int(getattr(f, 'misses', 0)), fast=True)

def apply_wrap(body, parts, curves, f):
    """Bake the mapping into body, parts (made single-user) and pipe curves. Returns body distortion stats."""
    if hasattr(f, 'map_many'):
        return _apply_wrap_fast(body, parts, curves, f)
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(body.matrix_basis); bm.normal_update()
    flat = _face_metrics(bm); bm.free()
    for ob in [body] + list(parts):
        M = ob.matrix_basis.copy(); me = ob.data.copy() if ob is not body else ob.data
        for v in me.vertices: v.co = f(M @ v.co)
        me.update(); ob.data = me; ob.matrix_basis = Matrix.Identity(4)
    for ob in curves:
        M = ob.matrix_basis.copy(); cu = ob.data.copy()
        for sp in cu.splines:
            for pt in sp.points:
                q = f(M @ Vector(pt.co[:3])); pt.co = (q.x, q.y, q.z, 1)
        ob.data = cu; ob.matrix_basis = Matrix.Identity(4)
    bm = bmesh.new(); bm.from_mesh(body.data); bm.normal_update(); wr = _face_metrics(bm); bm.free()
    ratios = []; flips = 0; amin, amax = 180, 0; famin, famax = 180, 0; eps = 1e-4
    for (a0, ang0, c0, n0), (a1, ang1, c1, n1) in zip(flat, wr):
        ratios.append(a1 / a0 if a0 > 1e-14 else 1.0)
        amin = min(amin, min(ang1)); amax = max(amax, max(ang1)); famin = min(famin, min(ang0)); famax = max(famax, max(ang0))
        J = Matrix(((0,) * 3,) * 3)
        cols = []
        for k in range(3):
            e = Vector((0, 0, 0)); e[k] = eps
            cols.append((f(c0 + e) - f(c0 - e)) / (2 * eps))
        J = Matrix((cols[0], cols[1], cols[2])).transposed()
        try:
            exp_n = (J.inverted().transposed() @ n0).normalized()
            if n1.length > 0 and exp_n.dot(n1) < 0: flips += 1
        except ValueError:
            flips += 1
    ratios.sort()
    return dict(kind=f.kind, faces=len(ratios), area_ratio_min=round(ratios[0], 4), area_ratio_max=round(ratios[-1], 4),
                area_ratio_p01=round(ratios[int(0.01 * (len(ratios) - 1))], 4),
                quad_angle_min=round(amin, 2), quad_angle_max=round(amax, 2),
                flat_quad_angle_min=round(famin, 2), flat_quad_angle_max=round(famax, 2), flipped=flips)

# ------------------------------------------------------------------ topology report
def mesh_stats(me, bm_check_intersections=True):
    bm = bmesh.new(); bm.from_mesh(me)
    tri = sum(1 for f in bm.faces if len(f.verts) == 3)
    quad = sum(1 for f in bm.faces if len(f.verts) == 4)
    ngon = sum(1 for f in bm.faces if len(f.verts) > 4)
    nm = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bnd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    v3 = sum(1 for v in bm.verts if len(v.link_edges) == 3)
    v5 = sum(1 for v in bm.verts if len(v.link_edges) >= 5)
    degen = sum(1 for f in bm.faces if f.calc_area() < 1e-9)
    inter = 0
    if bm_check_intersections and len(bm.faces) < 20000:
        tree = BVHTree.FromBMesh(bm)
        bm.faces.ensure_lookup_table()
        for a, b in tree.overlap(tree):
            if a < b and not (set(bm.faces[a].verts) & set(bm.faces[b].verts)): inter += 1
    angs = []
    for f in bm.faces:
        vs = [v.co for v in f.verts]
        for k in range(len(vs)):
            a = vs[k - 1] - vs[k]; b = vs[(k + 1) % len(vs)] - vs[k]
            if a.length > 1e-12 and b.length > 1e-12: angs.append(math.degrees(a.angle(b, 0.0)))
    n = len(bm.faces); bm.free()
    return dict(angle_min=round(min(angs), 2) if angs else 0, angle_max=round(max(angs), 2) if angs else 0, faces=n, tri=tri, quad=quad, ngon=ngon, pct_quad=round(100.0 * quad / max(1, n), 2),
                v3=v3, v5plus=v5, non_manifold=nm, boundary=bnd, degenerate=degen, self_isect=inter)

def topo_report(name, body, parts, curves):
    dg = bpy.context.evaluated_depsgraph_get()
    rep = dict(variant=name, body=mesh_stats(body.data))
    ev = body.evaluated_get(dg).to_mesh()
    rep["body_evaluated"] = mesh_stats(ev, True); body.evaluated_get(dg).to_mesh_clear()
    rep["max_inset"] = round(body.get("sp_max_inset", 0), 4); rep["profile_inset"] = round(body.get("sp_profile_inset", 0), 4)
    cap = json.loads(body.get("sp_cap_check", "[]"))
    rep["cap_bad_quads_before_relax"] = sum(c for c in cap if c > 0); rep["cap_relaxed"] = sum(1 for c in cap if c < 0)
    rep["cap_bad_after_relax"] = sum(-(c + 1000) for c in cap if c < 0)
    if body.get("sp_wrap_stats"): rep["wrap"] = json.loads(body["sp_wrap_stats"])
    wrapped = "wrap" in rep
    agg = dict(objects=len(parts), unique_meshes=len(set(o.data.name for o in parts)), faces=0, tri=0, quad=0, ngon=0,
               non_manifold=0, v5plus=0, self_isect_objects=0)
    for me in set(o.data for o in parts):
        st = mesh_stats(me, False)
        for k in ('faces', 'tri', 'quad', 'ngon', 'non_manifold', 'v5plus'): agg[k] += st[k]
    if wrapped:
        for o in parts:
            m2 = o.evaluated_get(dg).to_mesh()
            if mesh_stats(m2, True)["self_isect"]: agg["self_isect_objects"] += 1
            o.evaluated_get(dg).to_mesh_clear()
    agg["pct_quad"] = round(100.0 * agg["quad"] / max(1, agg["faces"]), 2)
    rep["parts_unique_meshes"] = agg
    pa = dict(objects=len(curves), faces=0, tri=0, quad=0, ngon=0, non_manifold=0, open_end_loops=0, self_isect=0)
    for c in curves:
        me = c.evaluated_get(dg).to_mesh(); st = mesh_stats(me, True)
        for k in ('faces', 'tri', 'quad', 'ngon', 'non_manifold', 'self_isect'): pa[k] += st[k]
        pa["open_end_loops"] += 2
        c.evaluated_get(dg).to_mesh_clear()
    pa["pct_quad"] = round(100.0 * pa["quad"] / max(1, pa["faces"]), 2)
    rep["pipes"] = pa
    return rep
