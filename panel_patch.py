# SPDX-License-Identifier: GPL-3.0-or-later
"""panel_patch.py - v0.2 of the quad panel generator: panels built ON a face selection of an existing mesh.
SPDX-License-Identifier: GPL-3.0-or-later

Shared by the Blender extension 'Quad Panel Generator' (copied in at build time, like panel_core.py) and scripts.

  analyze_patch()  the selection must be ONE connected, hole-free disc of quads that forms a regular M x N grid:
                   exactly 4 convex boundary corners (boundary verts used by 1 selected face), no concave corner,
                   every interior vertex valence 4. Anything else raises PatchError with the reason and a fix.
  PatchWrap        maps flat panel space (x, y, z) onto the patch with the patch's OWN parameterisation: arc-length
                   (u, v) over the grid -> the grid cell -> bilinear point on that face (FACES) or Phong-smoothed
                   (SMOOTH, alpha 0.75, passes exactly through the grid vertices), z along the interpolated vertex
                   normal. No projection, so no 1/cos(slope) stretch.
  Raised           the normal closed solid panel (panel_core.build_panel) mapped onto the patch.
  Inset            an open shell: ring 0 = the selection's boundary loop itself, a skirt to the panel outline, the
                   recess wall (depth), the profile steps, the inner cap. Stitched to the boundary loop, so the
                   surrounding mesh is untouched and stays quad-clean. Point count: the outline ring is resampled to
                   the boundary's (M, N) when that keeps its corners (exact), otherwise a 1-row transition strip with
                   1->3 / 3->1 templates is added (2 valence-3 + 2 valence-5 poles per template, reported).
"""
import bpy, bmesh, math, json, re
from dataclasses import replace
from mathutils import Vector, Matrix
try:
    from . import panel_core as core
except ImportError:
    import panel_core as core

class PatchError(ValueError):
    pass

# ------------------------------------------------------------------ selection analysis
class Patch:
    pass

def _edge_between(a, b):
    for e in a.link_edges:
        if e.other_vert(a) is b: return e
    return None

def analyze_patch(bm, faces, ref_axis=None, rotate=0, anchor=None):
    """bm must already be in world space with normals updated. Returns a Patch with grid G[i][j] (BMVerts),
    i = 0..M along u, j = 0..N along v, u x v along the face normals, boundary list CCW from G[0][0]."""
    F = set(faces)
    if not F: raise PatchError("nothing selected: select the faces the panel should cover (Face select mode)")
    tris = sum(1 for f in F if len(f.verts) == 3); ngons = sum(1 for f in F if len(f.verts) > 4)
    if tris or ngons:
        raise PatchError(f"selection has {tris} triangle(s) and {ngons} n-gon(s); a quad grid is needed. "
                         "Fix: Face > Tris to Quads (Alt+J) or retopologize those faces, then select again")
    # connected components (through shared edges)
    seen = set(); comps = 0
    for f0 in F:
        if f0 in seen: continue
        comps += 1; stack = [f0]; seen.add(f0)
        while stack:
            f = stack.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in F and g not in seen: seen.add(g); stack.append(g)
    if comps > 1:
        raise PatchError(f"selection is {comps} separate regions; select one connected region (run the operator once per region)")
    edges = set(e for f in F for e in f.edges)
    for e in edges:
        if sum(1 for g in e.link_faces if g in F) > 2:
            raise PatchError("selection contains a non-manifold edge (more than 2 faces); clean the mesh first")
    bedges = [e for e in edges if sum(1 for g in e.link_faces if g in F) == 1]
    if not bedges:
        raise PatchError("selection is closed (no boundary), e.g. a whole sphere; select an open 4-sided region")
    badj = {}
    for e in bedges:
        for v in e.verts: badj.setdefault(v, []).append(e)
    pinched = [v for v, l in badj.items() if len(l) != 2]
    if pinched:
        raise PatchError(f"selection boundary touches itself at vertex {pinched[0].index}; select a simple region")
    loops = []; left = set(bedges)
    while left:
        e0 = left.pop(); v0, v = e0.verts; loop = [v0, v]; prev = e0
        while True:
            nxt = [e for e in badj[v] if e is not prev][0]
            if nxt is e0: break
            left.discard(nxt); v = nxt.other_vert(v); prev = nxt
            if v is v0: break
            loop.append(v)
        loops.append(loop)
    if len(loops) > 1:
        V = len(set(v for f in F for v in f.verts)); chi = V - len(edges) + len(F)
        lens = sorted(sum((l[i] .co - l[i - 1].co).length for i in range(len(l))) for l in loops)
        if len(loops) == 2 and chi == 0 and lens[0] > 0.6 * lens[1]:
            raise PatchError("selection is a closed band around the object (2 boundary loops, no corners). "
                             "Fix: deselect one row/column of faces to cut the band open, or use two selections")
        raise PatchError(f"selection has {len(loops) - 1} hole(s). Fix: also select the faces inside the hole(s), "
                         "or split the region around them into 4-sided selections")
    loop = loops[0]
    nf = {v: sum(1 for g in v.link_faces if g in F) for v in loop}
    corners = [v for v in loop if nf[v] == 1]; concave = [v for v in loop if nf[v] >= 3]
    inner = set(v for f in F for v in f.verts) - set(loop)
    poles = [v for v in inner if sum(1 for g in v.link_faces if g in F) != 4 or len(v.link_faces) != 4]
    if poles:
        v = poles[0]
        raise PatchError(f"{len(poles)} irregular interior vertex/vertices (pole), e.g. vertex {v.index} with "
                         f"{len(v.link_faces)} faces; a panel patch must be a regular grid inside. Fix: deselect the "
                         "faces around the pole (choose a region beside it) or retopologize the region")
    if len(corners) != 4 or concave:
        shape = "triangle-like" if len(corners) == 3 and not concave else ("L/T/+-shaped" if concave else "irregular")
        raise PatchError(f"boundary has {len(corners)} convex and {len(concave)} concave corner(s) ({shape} region); "
                         "a panel patch needs exactly 4 corners and 0 concave ones. Fix: select a rectangular "
                         "(4-sided) block of faces; split L/T shapes into rectangles")
    k0 = loop.index(corners[0]); loop = loop[k0:] + loop[:k0]
    cpos = [i for i, v in enumerate(loop) if nf[v] == 1] + [len(loop)]
    sides = [cpos[i + 1] - cpos[i] for i in range(4)]
    if sides[0] != sides[2] or sides[1] != sides[3]:
        raise PatchError(f"opposite sides have different edge counts {sides}: not a regular grid")
    M, N = sides[0], sides[1]
    rows = [loop[0:M + 1]]; used = set()
    for j in range(1, N + 1):
        prev = rows[-1]; new = [None] * (M + 1)
        for i in range(M):
            a, b = prev[i], prev[i + 1]; e = _edge_between(a, b)
            fs = [g for g in e.link_faces if g in F and g not in used] if e else []
            if len(fs) != 1: raise PatchError("grid walk failed (irregular face layout); select a regular 4-sided grid")
            f = fs[0]; used.add(f); vs = list(f.verts); ia = vs.index(a)
            nb = [vs[(ia + 1) % 4], vs[ia - 1]]
            d = nb[0] if nb[1] is b else nb[1]
            ib = vs.index(b); nbb = [vs[(ib + 1) % 4], vs[ib - 1]]
            c = nbb[0] if nbb[1] is a else nbb[1]
            for k, w in ((i, d), (i + 1, c)):
                if new[k] is None: new[k] = w
                elif new[k] is not w: raise PatchError("grid walk inconsistent (irregular face layout)")
        rows.append(new)
    if len(used) != len(F) or len(used) != M * N:
        raise PatchError(f"grid walk covered {len(used)} of {len(F)} faces: not a regular M x N grid")
    G = [[rows[j][i] for j in range(N + 1)] for i in range(M + 1)]
    nsum = Vector((0, 0, 0))
    for f in F: nsum += f.normal * f.calc_area()
    u = G[M][0].co - G[0][0].co + G[M][N].co - G[0][N].co
    v = G[0][N].co - G[0][0].co + G[M][N].co - G[M][0].co
    if u.cross(v).dot(nsum) < 0:                      # make u x v follow the surface normal
        G = [[G[i][j] for i in range(M + 1)] for j in range(N + 1)]; M, N = N, M
    def rot90(G):
        M_, N_ = len(G) - 1, len(G[0]) - 1
        return [[G[M_ - j][i] for j in range(M_ + 1)] for i in range(N_ + 1)]
    if ref_axis is not None:                          # default orientation: panel X along the object's X
        best = None; Gr = G
        for r in range(4):
            uu = (Gr[-1][0].co - Gr[0][0].co + Gr[-1][-1].co - Gr[0][-1].co).normalized()
            sc = uu.dot(ref_axis)
            if best is None or sc > best[0] + 1e-6: best = (sc, Gr)
            Gr = rot90(Gr)
        G = best[1]
    if anchor:                                         # Rebuild: keep the stored orientation (corner 0 and 1)
        Gr = G
        for r in range(4):
            if Gr[0][0].index == anchor[0] and Gr[-1][0].index == anchor[1]: G = Gr; break
            Gr = rot90(Gr)
        else:
            anchor = None
    if not anchor:
        for _ in range(rotate % 4): G = rot90(G)
    M, N = len(G) - 1, len(G[0]) - 1
    bnd = [G[i][0] for i in range(M)] + [G[M][j] for j in range(N)] + [G[i][N] for i in range(M, 0, -1)] + \
          [G[0][j] for j in range(N, 0, -1)]
    pt = Patch(); pt.G = G; pt.M = M; pt.N = N; pt.boundary = bnd; pt.faces = F; pt.edges = edges
    return pt

# ------------------------------------------------------------------ mapping
class PatchWrap:
    """flat (x, y, z) -> point on the selection patch + z along its interpolated normal."""
    def __init__(self, P, Nn, follow='SMOOTH', z_offset=0.0, grid=None, alpha=0.75):
        self.P, self.Nn, self.follow, self.z_offset, self.grid, self.alpha = P, Nn, follow, z_offset, grid, alpha
        M, N = len(P) - 1, len(P[0]) - 1; self.M, self.N = M, N
        rl = []; us = [0.0] * (M + 1)
        for j in range(N + 1):
            c = [0.0]
            for i in range(M): c.append(c[-1] + (P[i + 1][j] - P[i][j]).length)
            rl.append(c[-1])
            for i in range(M + 1): us[i] += c[i] / max(c[-1], 1e-12) / (N + 1)
        cl = []; vs = [0.0] * (N + 1)
        for i in range(M + 1):
            c = [0.0]
            for j in range(N): c.append(c[-1] + (P[i][j + 1] - P[i][j]).length)
            cl.append(c[-1])
            for j in range(N + 1): vs[j] += c[j] / max(c[-1], 1e-12) / (M + 1)
        us[0], us[-1], vs[0], vs[-1] = 0.0, 1.0, 0.0, 1.0
        self.us, self.vs = us, vs
        self.W, self.H = sum(rl) / len(rl), sum(cl) / len(cl)
        self.kind = f"patch {M}x{N} ({follow.lower()})"
    @staticmethod
    def _loc(t, arr):
        K = len(arr) - 1
        if t <= arr[0]: c = 0
        elif t >= arr[-1]: c = K - 1
        else:
            lo, hi = 0, K
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if arr[mid] <= t: lo = mid
                else: hi = mid
            c = lo
        return c, (t - arr[c]) / max(arr[c + 1] - arr[c], 1e-12)
    def flat_of(self, i, j):
        return ((self.us[i] - 0.5) * self.W, (self.vs[j] - 0.5) * self.H)
    def surf(self, x, y):
        i, a = self._loc(x / self.W + 0.5, self.us); j, b = self._loc(y / self.H + 0.5, self.vs)
        P, Nn = self.P, self.Nn
        ps = (P[i][j], P[i + 1][j], P[i][j + 1], P[i + 1][j + 1]); ns = (Nn[i][j], Nn[i + 1][j], Nn[i][j + 1], Nn[i + 1][j + 1])
        w = ((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b)
        q = ps[0] * w[0] + ps[1] * w[1] + ps[2] * w[2] + ps[3] * w[3]
        n = (ns[0] * w[0] + ns[1] * w[1] + ns[2] * w[2] + ns[3] * w[3]).normalized()
        if self.follow == 'SMOOTH':      # Phong tessellation (Boubekeur & Alexa 2008) on the bilinear patch
            pp = Vector((0, 0, 0))
            for pk, nk, wk in zip(ps, ns, w): pp += (q - nk * (q - pk).dot(nk)) * wk
            q = q + (pp - q) * self.alpha
        return q, n
    def __call__(self, v):
        q, n = self.surf(v.x, v.y)
        return q + n * (v.z + self.z_offset)

class MetricPatchWrap(PatchWrap):
    """v0.6.1 'Constant Offsets': PatchWrap whose flat coordinates measure TRUE surface distance from the selection
    border inside a band of depth D (margin + blend + steps), so rims, skirts and step ledges keep one width along
    the whole border even where the selection's rows/columns have different lengths (see core.MetricReparam)."""
    metric = True
    def __init__(self, P, Nn, follow='SMOOTH', z_offset=0.0, grid=None, alpha=0.75, D=0.1):
        super().__init__(P, Nn, follow, z_offset, grid, alpha)
        base = PatchWrap.surf
        def samp(X, Y):
            return [tuple(base(self, x, y)[0]) for x, y in zip(X.tolist(), Y.tolist())]
        self.R = core.MetricReparam(samp, self.W, self.H, D, n=max(32, min(64, 4 * max(self.M, self.N))))
        self.kind += " +constant offsets"
        self._flat_cache = {}
    def surf(self, x, y):
        xp, yp = self.R.phi(x, y)
        return PatchWrap.surf(self, xp, yp)
    def flat_of(self, i, j):
        key = (i, j)
        if key not in self._flat_cache:
            fx, fy = PatchWrap.flat_of(self, i, j)
            x, y = self.R.inverse(fx, fy)
            W2, H2 = self.W / 2, self.H / 2       # border points stay exactly on the rectangle
            if i == 0: x = -W2
            if i == self.M: x = W2
            if j == 0: y = -H2
            if j == self.N: y = H2
            self._flat_cache[key] = (x, y)
        return self._flat_cache[key]
    def side_fracs(self):
        M, N, W, H = self.M, self.N, self.W, self.H
        f0 = [self.flat_of(i, 0)[0] / W + 0.5 for i in range(M + 1)]
        f1 = [self.flat_of(M, j)[1] / H + 0.5 for j in range(N + 1)]
        f2 = [0.5 - self.flat_of(i, N)[0] / W for i in range(M, -1, -1)]
        f3 = [0.5 - self.flat_of(0, j)[1] / H for j in range(N, -1, -1)]
        return [self._monotone(f) for f in (f0, f1, f2, f3)]
    @staticmethod
    def _monotone(f):
        """fractions must run 0 -> 1 strictly: the inverse can stumble right next to a chamfered selection corner;
        such a point is put halfway between its neighbours"""
        f = [min(1.0, max(0.0, v)) for v in f]; f[0], f[-1] = 0.0, 1.0; K = len(f) - 1
        for k in range(1, K):
            if not (f[k - 1] < f[k] < f[k + 1]) and f[k - 1] < f[k + 1]: f[k] = 0.5 * (f[k - 1] + f[k + 1])
        eps = 1e-4 / max(K, 1)
        for k in range(1, K + 1): f[k] = max(f[k], f[k - 1] + eps)
        f = [v / f[-1] for v in f]
        return f

def patch_curvature(P, Nn):
    """max convex / concave normal curvature along grid edges: kappa = (n_a - n_b).(p_a - p_b) / |p_a - p_b|^2
    (> 0 convex: normals diverge). Returns (R_convex, R_concave) in metres (inf = flat in that sense) and the
    largest grid edge length."""
    kmax, kmin, emax = 0.0, 0.0, 0.0
    M, N = len(P) - 1, len(P[0]) - 1
    for i in range(M + 1):
        for j in range(N + 1):
            for di, dj in ((1, 0), (0, 1)):
                if i + di > M or j + dj > N: continue
                d = P[i][j] - P[i + di][j + dj]; L2 = d.length_squared
                if L2 < 1e-16: continue
                k = (Nn[i][j] - Nn[i + di][j + dj]).dot(d) / L2
                kmax = max(kmax, k); kmin = min(kmin, k); emax = max(emax, math.sqrt(L2))
    return (1 / kmax if kmax > 1e-9 else math.inf), (1 / -kmin if kmin < -1e-9 else math.inf), emax

# ------------------------------------------------------------------ outline resampling to a boundary count
def _turn(a, b, c):
    u = (b[0] - a[0], b[1] - a[1]); v = (c[0] - b[0], c[1] - b[1])
    lu, lv = math.hypot(*u), math.hypot(*v)
    if lu < 1e-12 or lv < 1e-12: return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))))

class GridMatchedOutline:
    """Wrap any panel outline and give it (m, n) cap sides. The resample plan is decided once on ring(0) and applied
    to every ring(d) as (vertex a, vertex b, t) lerps, so all rings stay index-consistent (pure quad strips).
      fracs given (exact match to a selection border): the side's points are placed at the border's arc-length
        fractions, real corners (turn > hard_deg, e.g. chamfer ends) are pinned to the nearest free slot; the result is
        'feasible' if every real corner got a slot and the resampled outline deviates < tol from the original.
      fracs None: more points -> split the longest segments (shape exact); fewer -> arc-length with pinned corners."""
    def __init__(self, base, m, n, fracs=None, hard_deg=30.0, tol=0.01, box_corners='corners'):
        self.base = base; self.m, self.n = m, n; self.feasible = True; self.dev = 0.0; self.reason = ""
        m0, n0 = base.sides(); r0 = base.ring(0.0); N0 = len(r0); self.N0 = N0
        cidx = [0, m0, m0 + n0, 2 * m0 + n0, N0]; tgt = [m, n, m, n]
        if box_corners in ('corners', 'nearest'):
            # sides must face the selection's sides: cap corners = ring points nearest the bounding-box corners
            # (BL, BR, TR, TL); for rect/round outlines these are the outline's own corners, for convex polygons
            # (whose Coons split is chosen for cap quality) they can differ.
            xs = [q[0] for q in r0]; ys = [q[1] for q in r0]
            box = [(min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)), (min(xs), max(ys))]
            def _cturn(i):
                a = r0[i - 1]; b = r0[i]; c = r0[(i + 1) % N0]
                u = (b[0] - a[0], b[1] - a[1]); v = (c[0] - b[0], c[1] - b[1])
                lu, lv = math.hypot(*u), math.hypot(*v)
                if lu < 1e-12 or lv < 1e-12: return 0.0
                return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))))
            cand = [i for i in range(N0) if _cturn(i) > 8.0] if box_corners == 'corners' else []  # real corners only
            if len(cand) < 4: cand = list(range(N0))
            near = [min(cand, key=lambda i: (r0[i][0] - bx) ** 2 + (r0[i][1] - by) ** 2) for bx, by in box]
            c0 = near[0]; rel = [(c - c0) % N0 for c in near]
            if rel[0] == 0 and rel[1] > 0 and rel[1] < rel[2] < rel[3]:
                cidx = [c0 + r for r in rel] + [c0 + N0]
        self.plan = []
        dist = lambda p, q: math.hypot(q[0] - p[0], q[1] - p[1])
        for s in range(4):
            idx = list(range(cidx[s], cidx[s + 1] + 1)); P = [r0[i % N0] for i in idx]; k = len(P) - 1; K = tgt[s]
            if K < 1: raise PatchError("outline side would get 0 segments")
            if fracs is None and K >= k:
                L = [dist(P[t], P[t + 1]) for t in range(k)]; pieces = [1] * k
                while sum(pieces) < K:
                    jx = max(range(k), key=lambda q: L[q] / pieces[q]); pieces[jx] += 1
                pts = [(idx[t], idx[t + 1], q / pieces[t]) for t in range(k) for q in range(pieces[t])]
                self.plan += pts; continue
            fr = list(fracs[s]) if fracs else [t / K for t in range(K + 1)]
            cum = [0.0]
            for t in range(k): cum.append(cum[-1] + dist(P[t], P[t + 1]))
            Ltot = max(cum[-1], 1e-12)
            hard = [t for t in range(1, k) if _turn(P[t - 1], P[t], P[t + 1]) > hard_deg]
            pins = {0: 0, K: k}
            if len(hard) > K - 1:
                self.feasible = False; self.reason = f"side {s} has {len(hard)} real corners but only {K - 1} free points"
            else:
                last = 0
                for hi_, h in enumerate(hard):
                    lo_t, hi_t = last + 1, K - (len(hard) - hi_)
                    t = min(range(lo_t, hi_t + 1), key=lambda q: abs(fr[q] - cum[h] / Ltot))
                    pins[t] = h; last = t
            keys = sorted(pins)
            arc = {}
            for t0, t1 in zip(keys[:-1], keys[1:]):
                h0, h1 = pins[t0], pins[t1]
                for t in range(t0, t1):
                    w = (fr[t] - fr[t0]) / max(fr[t1] - fr[t0], 1e-12)
                    arc[t] = (cum[h0] + w * (cum[h1] - cum[h0]), h0 if t == t0 else None)
            pts = []
            for t in range(K):
                sp, pinned = arc[t]
                if pinned is not None: pts.append((idx[pinned], idx[pinned], 0.0)); continue
                q = max(0, min(k - 1, next((q for q in range(k) if cum[q + 1] >= sp - 1e-12), k - 1)))
                seg = max(cum[q + 1] - cum[q], 1e-12)
                pts.append((idx[q], idx[q + 1], (sp - cum[q]) / seg))
            # deviation of the original side polyline from the resampled one
            newp = [(P[0][0] + 0, P[0][1])]
            for a, b, t in pts[1:]:
                pa, pb = r0[a % N0], r0[b % N0]; newp.append((pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t))
            newp.append(P[-1])
            def segd(p, a, b):
                ab = (b[0] - a[0], b[1] - a[1]); l2 = ab[0] ** 2 + ab[1] ** 2
                tt = 0.0 if l2 < 1e-18 else max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2))
                return dist(p, (a[0] + ab[0] * tt, a[1] + ab[1] * tt))
            dev = max(min(segd(p, newp[i], newp[i + 1]) for i in range(len(newp) - 1)) for p in P)
            self.dev = max(self.dev, dev)
            if dev > tol:
                self.feasible = False; self.reason = self.reason or f"resampled outline deviates {dev * 1000:.1f} mm (> {tol * 1000:.1f} mm)"
            self.plan += pts
    def sides(self): return self.m, self.n
    def ring(self, d):
        r = self.base.ring(d); N0 = self.N0
        out = []
        for a, b, t in self.plan:
            pa, pb = r[a % N0], r[b % N0]
            out.append((pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t))
        return out
    def __getattr__(self, k):
        if k == "base": raise AttributeError(k)
        return getattr(self.base, k)

# ------------------------------------------------------------------ inset shell
def _sides(ring, m, n):
    N = len(ring); c = [0, m, m + n, 2 * m + n]; L = [m, n, m, n]
    return [[ring[(c[s] + t) % N] for t in range(L[s] + 1)] for s in range(4)]

def _spread_units(a, k):
    """k template positions among a segments, spread evenly and kept off the side's end segments (the border corners)
    whenever there is room."""
    if k <= 0: return set()
    if k >= a: return set(range(a))
    if k <= a - 2:
        u = sorted(set(1 + int((t + 0.5) * (a - 2) / k) for t in range(k)))
    else:
        u = sorted(set(int((t + 0.5) * a / k) for t in range(k)))
    t = 0
    while len(u) < k:          # integer collisions: fill the nearest free slots
        if t not in u: u.append(t)
        t += 1
    return set(u)

def _ends_units(a, k):
    """k template positions taken alternately from both ends of the side (densifies the corners)"""
    out = []
    for t in range(min(k, a)):
        out.append(t // 2 if t % 2 == 0 else a - 1 - t // 2)
    return set(out)

def units_for(a, k, strategy):
    return _ends_units(a, k) if strategy == 'ends' else _spread_units(a, k)

def inner_fracs(fr, k, strategy):
    """fractions of the panel-outline side points so that every outline point lines up with its border point:
    k > 0: k border segments (chosen by strategy) are split in 3 (1->3 templates), the rest map 1:1;
    k < 0: |k| outline segments each span 3 border segments (3->1 templates)."""
    a = len(fr) - 1
    if k >= 0:
        u = units_for(a, k, strategy); out = [fr[0]]
        for i in range(a):
            if i in u: out += [fr[i] + (fr[i + 1] - fr[i]) / 3, fr[i] + 2 * (fr[i + 1] - fr[i]) / 3]
            out.append(fr[i + 1])
        return out
    b = a + 2 * k; u = units_for(b, -k, strategy); out = [fr[0]]; i = 0
    for j in range(b):
        i += 3 if j in u else 1; out.append(fr[i])
    return out

def _transition(bm, outer, inner, faces, free=None, strategy='spread'):
    """v0.3: quad strip between outer (a segs) and inner (b segs), b - a even. Templates: 1 outer seg -> 3 inner segs
    (or 3 -> 1) with 2 new middle verts, spread evenly along the side and kept off the corner segments; the middle
    verts start near the dense side (better angles in a shallow strip) and are then optimised by _optimise_strip().
    Returns the number of templates used; new middle verts are appended to `free`."""
    a, b = len(outer) - 1, len(inner) - 1; diff = b - a
    if diff % 2: raise PatchError("internal: transition needs an even point difference per side")
    k = abs(diff) // 2
    lerp = lambda p, q, t: p.co.lerp(q.co, t)
    free = free if free is not None else []
    if k == 0:
        for i in range(a): faces.append((outer[i], outer[i + 1], inner[i + 1], inner[i]))
        return 0
    if diff > 0:
        if k > a: raise PatchError(f"boundary side has {a} segments but the panel needs {b}: too dense (max 3x); "
                                   "lower the panel density (Grid) or add edge loops to the base")
        units = units_for(a, k, strategy)
        j = 0
        for i in range(a):
            A, B = outer[i], outer[i + 1]
            if i in units:
                I0, I1, I2, I3 = inner[j:j + 4]
                M1 = bm.verts.new(I1.co.lerp(lerp(A, B, 1 / 3), 0.3)); M2 = bm.verts.new(I2.co.lerp(lerp(A, B, 2 / 3), 0.3))
                faces += [(A, B, M2, M1), (A, M1, I1, I0), (M1, M2, I2, I1), (M2, B, I3, I2)]; j += 3
                free += [M1, M2]
            else:
                faces.append((A, B, inner[j + 1], inner[j])); j += 1
    else:
        if k > b: raise PatchError(f"boundary side has {a} segments but the panel only {b}: too coarse (max 3x); "
                                   "raise the panel density (smaller Grid) or select a smaller region")
        units = units_for(b, k, strategy)
        i = 0
        for j in range(b):
            A, B = inner[j], inner[j + 1]
            if j in units:
                O0, O1, O2, O3 = outer[i:i + 4]
                M1 = bm.verts.new(O1.co.lerp(lerp(A, B, 1 / 3), 0.3)); M2 = bm.verts.new(O2.co.lerp(lerp(A, B, 2 / 3), 0.3))
                faces += [(O0, O1, M1, A), (O1, O2, M2, M1), (O2, O3, B, M2), (M1, M2, B, A)]; i += 3
                free += [M1, M2]
            else:
                faces.append((outer[i], outer[i + 1], B, A)); i += 1
    return k

def _quad_score(P, sgn):
    """min over corners of min(angle, 180 - angle); -1 for a non-convex / flipped quad (sgn = expected winding)"""
    worst = 180.0
    for k in range(4):
        a = P[k - 1]; b = P[k]; c = P[(k + 1) % 4]
        ux, uy = a[0] - b[0], a[1] - b[1]; vx, vy = c[0] - b[0], c[1] - b[1]
        cr = (vx * uy - vy * ux) * sgn
        if cr <= 0: return -1.0
        ang = math.degrees(math.atan2(cr, ux * vx + uy * vy))
        worst = min(worst, ang, 180.0 - ang)
    return worst

_DBG = False
def _pip(pt, poly):
    x, y = pt; inside = False; n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1): inside = not inside
    return inside

def optimise_strip(faces, free, sweeps=8, iters=14, outer=None, inner=None):
    """v0.3 angle-based smoothing of the transition strip in flat panel space: every free (middle) vertex moves to the
    position that maximises the worst corner angle (min(angle, 180-angle)) of its incident quads; boundary loop and
    outline ring stay fixed. Coordinate pattern search, Gauss-Seidel sweeps. Returns (before, after) worst score."""
    if not free: return None, None
    inc = {}
    for f in faces:
        for v in f: inc.setdefault(v, []).append(f)
    def pts(f, v=None, xy=None):
        return [(xy if (q is v) else (q.co.x, q.co.y)) for q in f]
    sg = {}
    for f in faces:   # winding of each quad as built (all strip quads share one orientation)
        P = pts(f); ar = sum(P[k][0] * P[(k + 1) % 4][1] - P[(k + 1) % 4][0] * P[k][1] for k in range(4))
        sg[f] = 1.0 if ar >= 0 else -1.0
    nbs = {v: [q for q in set(q for f in inc[v] for q in f) if q is not v] for v in free}
    lmin0 = {v: min(math.hypot(q.co.x - v.co.x, q.co.y - v.co.y) for q in nbs[v]) for v in free}
    def local(v, xy):
        # no collapsing edges: angles alone would happily slide a middle vertex onto its neighbour
        if min(math.hypot(q.co.x - xy[0], q.co.y - xy[1]) for q in nbs[v]) < 0.5 * lmin0[v]: return -2.0
        if outer is not None and not _pip(xy, outer): return -2.0       # stay inside the selection border ...
        if inner is not None and _pip(xy, inner): return -2.0           # ... and outside the panel outline
        return min(_quad_score(pts(f, v, xy), sg[f]) for f in inc[v])
    before = min(_quad_score(pts(f), sg[f]) for f in faces)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (0.7071, 0.7071), (-0.7071, 0.7071), (0.7071, -0.7071), (-0.7071, -0.7071)]
    for _ in range(sweeps):
        for v in free:
            nb = set(q for f in inc[v] for q in f if q is not v)
            L = min(math.hypot(q.co.x - v.co.x, q.co.y - v.co.y) for q in nb)
            step = 0.4 * L; cur = (v.co.x, v.co.y); best = local(v, cur)
            for _ in range(iters):
                moved = False
                for dx, dy in dirs:
                    cand = (cur[0] + dx * step, cur[1] + dy * step); sc = local(v, cand)
                    if sc > best + 1e-6:
                        if _DBG: print("MOVE", (round(cur[0],4), round(cur[1],4)), "->", (round(cand[0],4), round(cand[1],4)), round(best,2), "->", round(sc,2), len(inc[v]))
                        best, cur, moved = sc, cand, True
                if not moved: step *= 0.5
            v.co.x, v.co.y = cur
    after = min(_quad_score(pts(f), sg[f]) for f in faces)
    return before, after

def strip_quality(bflat, ring, M, N, m, n, strategy, sweeps=3):
    """flat dry run of the transition strip (border -> outline ring 0): returns (worst score after optimisation,
    templates); score = min over corners of min(angle, 180 - angle); -1 = a non-convex quad remains."""
    bm = bmesh.new()
    try:
        B = [bm.verts.new((x, y, 0.0)) for (x, y) in bflat]; Rg = [bm.verts.new((x, y, 0.0)) for (x, y) in ring]
        quads = []; free = []; units = 0
        for so, si in zip(_sides(B, M, N), _sides(Rg, m, n)):
            units += _transition(bm, so, si, quads, free, strategy)
        _, after = optimise_strip(quads, free, sweeps=sweeps, iters=10, outer=[tuple(q) for q in bflat], inner=[tuple(q) for q in ring])
        if after is None:
            sg = lambda q: [(v.co.x, v.co.y) for v in q]
            def sc(q):
                P = sg(q); ar = sum(P[k][0] * P[(k + 1) % 4][1] - P[(k + 1) % 4][0] * P[k][1] for k in range(4))
                return _quad_score(P, 1.0 if ar >= 0 else -1.0)
            after = min(sc(q) for q in quads)
        return after, units
    except PatchError:
        return -9.0, 0
    finally:
        bm.free()

def inset_profile(prof, depth, edge, support, margin):
    """raised (d, z) profile -> inset profile relative to the surface: (0,0) = outline at the surface, the outer
    wall goes DOWN by depth, the remaining steps keep their relative heights."""
    z1 = prof[1][1]
    out = [(0.0, 0.0, 'start', 0)]
    for q in prof[1:]:
        pt = (q[0], q[1] - z1 - depth) + tuple(q[2:])
        if abs(pt[0] - out[-1][0]) + abs(pt[1] - out[-1][1]) > 1e-7: out.append(pt)
    if len(out) < 2: raise PatchError("inset profile is empty (depth 0 and a flat profile)")
    if edge == 'subd':
        out = core.add_support(out, support)
        if out[0][2] == 'back' and out[0][0] > 0:       # support loop on the skirt, outside the recess wall
            e = min(out[0][0], 0.45 * margin)
            out[0] = (-e, out[0][1]) + tuple(out[0][2:])
    return out

# ------------------------------------------------------------------ v0.4 blend to base
def _bezier(P, t):
    """de Casteljau on 2D control points"""
    Q = [tuple(q) for q in P]
    while len(Q) > 1:
        Q = [((1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1]) for a, b in zip(Q[:-1], Q[1:])]
    return Q[0]

def blend_controls(cont, w, H, tension, char_angle=None):
    """Bezier control polygon of the blend profile (d, z) from the outline (0, 0) to the panel top (w, H).
    G1: cubic, P1 on the base tangent, P2 on the top tangent -> tangent-continuous at both ends.
    G2: quintic with P0..P2 collinear on the base tangent and P3..P5 on the top tangent -> zero curvature at both
        ends (curvature-continuous with a locally flat base; on a curved base the offset h(d) has h' = h'' = 0 there).
    tension (0.05..1): how far the inner control points reach along the end tangents (0 ~ straight chamfer with tiny
    fillets, 1 = full S). char_angle: the top end leaves the plateau at this angle instead of tangentially
    (a crisp 'character line' at the top; the base side keeps G1/G2)."""
    tension = min(1.0, max(0.05, tension))
    sg = 1.0 if H >= 0 else -1.0
    ta = math.tan(math.radians(char_angle)) if char_angle else 0.0
    if cont == 'G1':
        a = 0.5 * tension * w
        return [(0.0, 0.0), (a, 0.0), (w - a, H - sg * a * ta), (w, H)]
    a = 0.25 * tension * w
    return [(0.0, 0.0), (a, 0.0), (2 * a, 0.0), (w - 2 * a, H - sg * 2 * a * ta), (w - a, H - sg * a * ta), (w, H)]

SEAM_CHORD_DEG = 0.6       # v0.5: target turn of the first blend segment against the base tangent
SEAM_GROWTH = 1.8          # v0.5: max ratio between neighbouring ring spacings in the graded seam zone

def blend_samples(cont, w, H, tension, rings, char_angle=None, graded=True):
    """rings points (excluding the start (0,0), including the end (w,H)).
    v0.4: curvature-adaptive - equal steps of arc length + lambda x turning angle (lambda = total length / total
    turning), so the strongly curved parts get finer rings.
    v0.5 (graded): the first segment is chosen so that its chord turns only SEAM_CHORD_DEG against the base tangent
    (G1 has a curvature jump at the seam, so the discrete seam kink is ~ kappa0 * s0 / 2 and only falls as 1/n with
    equal steps); the following steps grow by <= SEAM_GROWTH until they reach the equal step of the rest, which is
    then split evenly. G2 starts with zero curvature, so its first chord is already flat enough and stays ~unchanged."""
    P = blend_controls(cont, w, H, tension, char_angle)
    NS = 2000
    dense = [_bezier(P, i / float(NS)) for i in range(NS + 1)]
    ds = [math.dist(a, b) for a, b in zip(dense[:-1], dense[1:])]
    ang = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(dense[:-1], dense[1:])]
    dth = [0.0] + [abs(ang[i] - ang[i - 1]) for i in range(1, len(ang))]
    dth[0] = abs(ang[0])
    tot_s = sum(ds); tot_t = sum(dth)
    lam = tot_s / tot_t if tot_t > 1e-9 else 0.0
    L = [0.0]
    for k in range(len(ds)):
        th = 0.5 * (dth[k] + (dth[k + 1] if k + 1 < len(dth) else 0.0))
        L.append(L[-1] + ds[k] + lam * th)
    targets = []
    if graded and rings >= 4:
        lim = math.radians(SEAM_CHORD_DEG); j0 = 1
        while j0 < NS and abs(math.atan2(dense[j0 + 1][1], dense[j0 + 1][0])) <= lim: j0 += 1
        step = L[j0]; cur = 0.0
        while len(targets) < rings - 1:
            left = rings - len(targets)
            eq = (L[-1] - cur) / left
            if step >= eq: break
            cur += step; targets.append(cur); step *= SEAM_GROWTH
    cur = targets[-1] if targets else 0.0
    left = rings - len(targets)
    targets += [cur + (L[-1] - cur) * k / left for k in range(1, left + 1)]
    out = []; j = 0
    for tgt in targets:
        while j < len(L) - 2 and L[j + 1] < tgt: j += 1
        f = (tgt - L[j]) / max(L[j + 1] - L[j], 1e-12)
        out.append((dense[j][0] + f * (dense[j + 1][0] - dense[j][0]), dense[j][1] + f * (dense[j + 1][1] - dense[j][1])))
    out[-1] = (w, H)
    return out

def blend_profile(prof, H, p, margin):
    """stitched profile with a smooth blend: (0,0) outline on the surface -> blend rings -> the panel's own profile
    (steps) from inset w on, heights relative to the top H (H > 0 raised feature, H < 0 recess)."""
    w = p.blend_width
    if w < 0.004: raise PatchError("Blend Width must be >= 4 mm")
    rings = p.blend_rings or (20 if p.blend == 'G2' else 16) + (2 if p.char_line else 0)
    pts = blend_samples(p.blend, w, H, p.blend_tension, rings, p.char_angle if p.char_line else None,
                        graded=getattr(p, 'blend_graded', True))
    out = [(0.0, 0.0, 'start', 0)] + [(d, z, 'blend', 0) for d, z in pts]
    z1 = prof[1][1]; d1 = prof[1][0]
    for q in prof[2:]:
        pt = (q[0] - d1 + w, q[1] - z1 + H) + tuple(q[2:])
        if abs(pt[0] - out[-1][0]) + abs(pt[1] - out[-1][1]) > 1e-7: out.append(pt)
    nb = len(pts)
    char_idx = nb if p.char_line else None
    return out, nb, char_idx

def _support_rings(pin, hard, e):
    """SubD support loops at distance e on both sides of each hard profile corner (not the outline ring)"""
    out = []; n = len(pin); new_hard = []
    def at(a, b, dist):
        L = math.hypot(b[0] - a[0], b[1] - a[1]); t = min(dist / L, 0.4) if L > 0 else 0
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    for i, q in enumerate(pin):
        if i in hard and 0 < i:
            a = at(q, pin[i - 1], e); out.append((a[0], a[1]) + tuple(q[2:]))
            out.append(q); new_hard.append(len(out) - 1)
            if i < n - 1:
                b = at(q, pin[i + 1], e); out.append((b[0], b[1]) + tuple(pin[i + 1][2:]))
        else:
            out.append(q)
    res = [out[0]]; remap = {}
    for k, q in enumerate(out[1:], 1):
        if abs(q[0] - res[-1][0]) + abs(q[1] - res[-1][1]) > 1e-7: res.append(q)
        remap[k] = len(res) - 1
    return res, sorted(set(remap.get(k, k) for k in new_hard))

def blend_continuity(cont, w, H, tension, char_angle=None):
    """analytic profile numbers: end slopes (deg) and curvatures (1/m) at the base seam and at the top"""
    P = blend_controls(cont, w, H, tension, char_angle)
    def deriv(t, h=1e-4):
        a = _bezier(P, max(0, t - h)); b = _bezier(P, min(1, t + h)); c = _bezier(P, t)
        dx = (b[0] - a[0]) / (2 * h if 0 < t < 1 else h); dz = (b[1] - a[1]) / (2 * h if 0 < t < 1 else h)
        return dx, dz
    def curv(t):
        h = 2e-3
        t0, t1, t2 = max(0, t - h), t, min(1, t + h)
        if t <= 0: t0, t1, t2 = 0, h, 2 * h
        if t >= 1: t0, t1, t2 = 1 - 2 * h, 1 - h, 1
        A, B, C = _bezier(P, t0), _bezier(P, t1), _bezier(P, t2)
        ab = math.dist(A, B); bc = math.dist(B, C); ca = math.dist(C, A)
        cr = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])
        return 0.0 if ab * bc * ca < 1e-15 else 2 * abs(cr) / (ab * bc * ca)
    s0 = math.degrees(math.atan2(abs(deriv(0)[1]), deriv(0)[0])); s1 = math.degrees(math.atan2(abs(deriv(1)[1]), deriv(1)[0]))
    ks = [curv(i / 50) for i in range(51)]
    return dict(seam_slope_deg=round(s0, 3), top_slope_deg=round(s1, 3), seam_curv=round(ks[0], 3), top_curv=round(ks[-1], 3),
                max_curv=round(max(ks), 3))

SEAM_FIT_DECAY = 0.8       # v0.5: the seam-tangent correction fades out over this fraction of the blend width

def seam_tangent_fit(body, wrap, sf, decay=SEAM_FIT_DECAY):
    """v0.5: make the first blend rings continue the ACTUAL face just outside the seam.
    The seam (ring 0 = outline) has the skirt on its outer side: one row of quads from the selection border (exact
    base vertices) to the outline, i.e. a straight chord across Margin. The blend profile, however, starts tangent to
    the smooth patch surface at the outline. On a curved base the chord and that tangent differ by about
    kappa x Margin / 2 (+ the surface drop over the first ring); on a convex hull an inset blend turns the same way
    (the angles add), a raised blend turns against it (they partly cancel) - that was the v0.4 inset kink.
    Fix: per ring-0 vertex, take the plane through it spanned by the ring direction and the skirt direction (from the
    skirt-side neighbours), and offset ring k along the surface normal by the height of that plane above the
    surface footprint x g(d_k / (decay x w)), g = 1 - smoothstep5 (g = 1, g' = g'' = 0 at the seam; 0 with zero
    slope and curvature at the end). The first segment then leaves the seam in the skirt's plane plus the profile's
    own small turn; the correction is gone before the top, so steps / plateau / parts are untouched.
    Returns stats (max |correction| in mm, max seam-plane tilt in deg)."""
    me = body.data; off = sf['off']; flat = sf['flat']; dd = sf['d']; w = sf['w']
    R = len(flat[0]); Lc = max(1e-6, decay * w)
    vs = me.vertices
    ring0 = set(range(off, off + R)); ring1 = set(range(off + R, off + 2 * R))
    # skirt faces = faces touching ring 0 that don't touch ring 1; their area-weighted normal at each ring-0 vertex
    # is the tangent plane of the face(s) just outside the seam
    # (only the faces that hold a ring-0 EDGE: each blend face (i, i+1) then gets the mean tilt of its own skirt face
    # and its two neighbours, residual = a quarter of their second difference)
    acc = {i: Vector((0, 0, 0)) for i in ring0}
    for f in me.polygons:
        fv = list(f.vertices); fs = set(fv)
        if fs & ring1 or len(fs & ring0) < 2: continue
        for i in fs & ring0: acc[i] += f.normal
    ks = [k for k in range(1, len(dd)) if dd[k] < Lc - 1e-9]
    cmax = 0.0; tilt = 0.0; tilts = []
    def g(t):
        t = min(1.0, max(0.0, t)); return 1.0 - t * t * t * (10 - 15 * t + 6 * t * t)
    for i in range(R):
        vi = off + i; p0 = vs[vi].co.copy(); m = acc[vi]
        if m.length < 1e-12: continue
        m = m.normalized()
        S0, N0 = wrap.surf(*flat[0][i])
        tilts.append(math.degrees(m.angle(N0) if m.dot(N0) > 0 else (-m).angle(N0)))   # skirt plane vs the surface tangent plane
        tilt = max(tilt, tilts[-1])
        for k in ks:
            x, y = flat[k][i]; S, Nk = wrap.surf(x, y)
            den = Nk.dot(m)
            if abs(den) < 0.3: continue
            h = (p0 - S).dot(m) / den
            c = h * g(dd[k] / Lc)
            vs[off + k * R + i].co += Nk * c
            cmax = max(cmax, abs(c))
    me.update()
    tilts.sort()
    return dict(max_mm=round(cmax * 1000, 3), skirt_tilt_max_deg=round(tilt, 3),
                skirt_tilt_med_deg=round(tilts[len(tilts) // 2], 3) if tilts else None, decay=decay)

def make_inset_builder(boundary_flat, M, N, depth, margin, info, p_opt=None):
    p_opt = p_opt or {}
    def builder(name, ol, prof, p, mats, rng, coll):
        m, n = ol.sides()
        blend_on = getattr(p, 'blend', 'G0') != 'G0'
        char_k = None; blend_n = 0
        if blend_on:
            H = (prof[1][1] if p_opt.get('mode') == 'RAISED' else -depth)
            if abs(H) < 1e-4: raise PatchError("Blend needs a feature height (Inset Depth / Thickness > 0)")
            pin, blend_n, char_k = blend_profile(prof, H, p, margin)
            mx = ol.max_inset()
            if pin[-1][0] >= 0.92 * mx:
                raise PatchError(f"blend width {p.blend_width:.3f} m + profile ({pin[-1][0]:.3f} m in total) does not fit: the "
                                 f"outline collapses at {mx:.3f} m. Lower Blend Width / steps or select more faces")
            hard_idx = [k for k in core._hard_ring_indices(pin) if k > blend_n]
            if char_k is not None: hard_idx = sorted(set(hard_idx + [char_k]))
            if p.edge == 'subd':
                pin, hard_idx = _support_rings(pin, set(hard_idx), p.support)
                blend_n = max(k for k, q in enumerate(pin) if len(q) > 2 and q[2] == 'blend')
                if char_k is not None: char_k = blend_n
            info['blend'] = dict(continuity=p.blend, width=p.blend_width, tension=p.blend_tension, height=round(H, 4),
                                 rings=blend_n, char_line=bool(p.char_line), char_angle=p.char_angle if p.char_line else None,
                                 analytic=blend_continuity(p.blend, p.blend_width, H, p.blend_tension, p.char_angle if p.char_line else None))
        else:
            pin = inset_profile(prof, depth, p.edge, p.support, margin)
        bm = bmesh.new()
        B = [bm.verts.new((x, y, 0.0)) for (x, y) in boundary_flat]
        rflat = [ol.ring(q[0]) for q in pin]
        rings = [[bm.verts.new((x, y, q[1])) for (x, y) in rf] for q, rf in zip(pin, rflat)]
        if blend_on:     # v0.5: flat ring positions + distances for the seam-tangent fit after the wrap
            info['_seam_fit'] = dict(off=len(B), d=[q[0] for q in pin], flat=[[(float(x), float(y)) for (x, y) in rf] for rf in rflat],
                                     blend_n=blend_n, w=p.blend_width)
        finfo = {}; quads = []
        units = 0; free = []
        strat = info.get('_strategy', 'spread')
        for so, si in zip(_sides(B, M, N), _sides(rings[0], m, n)):
            units += _transition(bm, so, si, quads, free, strat)
        _init = {v: (v.co.x, v.co.y) for v in free}
        if blend_on and '_seam_fit' in info:
            bm.verts.index_update(); info['_seam_fit']['free'] = [v.index for v in free]
        sb, sa = optimise_strip(quads, free, outer=[(v.co.x, v.co.y) for v in B], inner=[(v.co.x, v.co.y) for v in rings[0]]) if p_opt.get('strip_smooth', True) else (None, None)
        if p_opt.get('_debug'):
            fs = set(free)
            for q in quads:
                P = [(v.co.x, v.co.y) for v in q]
                ar = sum(P[k][0] * P[(k + 1) % 4][1] - P[(k + 1) % 4][0] * P[k][1] for k in range(4))
                if _quad_score(P, 1.0 if ar >= 0 else -1.0) <= 0: print("BADQ", [(round(x,4), round(y,4), v in fs, _init.get(v)) for (x, y), v in zip(P, q)])
            allv = [v for q in quads for v in q]
            for v in free:
                for u in allv:
                    if u is not v and (u.co - v.co).length < 1e-6: print("COINC", _init[v], (v.co.x, v.co.y), u in free, _init.get(u)); break
        info["strip_score_before"] = None if sb is None else round(sb, 2)
        info["strip_score_after"] = None if sa is None else round(sa, 2)
        for q in quads:
            finfo[bm.faces.new(q)] = (0, False, False)
        R = len(rings[0])
        for k in range(len(rings) - 1):
            A, Bv = rings[k], rings[k + 1]
            d0, z0 = pin[k][0], pin[k][1]; d1, z1, kind, lvl = pin[k + 1][:4]
            is_wall = abs(d1 - d0) < 1e-9 or abs(z1 - z0) > abs(d1 - d0)
            grv = bool(is_wall or (len(pin[k + 1]) > 4 and pin[k + 1][4]))
            if kind == 'blend': grv = False
            for i in range(R):
                finfo[bm.faces.new((A[i], A[(i + 1) % R], Bv[(i + 1) % R], Bv[i]))] = (1 + lvl, grv, False)
        for f in core._cap(bm, rings[-1], m, n, pin[-1][1], up=True):
            finfo[f] = (1 + pin[-1][3], False, False)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        sk = [f for f, v in finfo.items() if v[0] == 0]
        if sk and sum(f.normal.z for f in sk) < 0:
            for f in bm.faces: f.normal_flip()
        if blend_on:
            hard = [rings[k] for k in hard_idx] if p.edge != 'subd' else []
        else:
            hard = [rings[k] for k in core._hard_ring_indices(pin)] if p.edge != 'subd' else []
            if p.edge != 'subd' and pin[0][0] < 0: hard = [rings[k] for k in core._hard_ring_indices(pin) if k != 0]
        body = core.bm_to_object(name, bm, finfo, hard, p.edge, mats, rng, coll)
        if blend_on:
            # ring vertex index ranges (cross-section measurements) + smooth shading for the blend
            off = len(B); body["qp_rings"] = json.dumps([[off + k * len(rings[0]), len(rings[0])] for k in range(len(rings))])
            body["qp_blend_rings"] = json.dumps(dict(seam=0, last=blend_n, char=char_k))
            for poly in body.data.polygons: poly.use_smooth = True
            if char_k is not None:
                lo = off + char_k * len(rings[0]); ids = set(range(lo, lo + len(rings[0])))
                for e in body.data.edges:
                    if e.vertices[0] in ids and e.vertices[1] in ids: e.use_edge_sharp = True
                if p.edge == 'subd':
                    a = body.data.attributes.get('crease_edge') or body.data.attributes.new('crease_edge', 'FLOAT', 'EDGE')
                    vals = [0.0] * len(body.data.edges)
                    for e in body.data.edges:
                        if e.vertices[0] in ids and e.vertices[1] in ids: vals[e.index] = 1.0
                    a.data.foreach_set('value', vals)
        info["transition_templates"] = units
        info["transition_poles"] = 4 * units          # per template: 2 valence-3 middle verts + 2 valence-5 on the denser side
        info["ring0_count"] = len(B)
        return body, pin
    return builder

# ------------------------------------------------------------------ main entry
PATCH_DEFAULTS = dict(mode='RAISED', margin=0.03, inset_depth=0.03, match='AUTO', follow='SMOOTH', rotate=0,
                      rigid_bolts=True, ignore_limits=False, back_sink=0.001,
                      tol_edge=0.004, tol_float=0.0005, tol_embed=0.004, mark_flagged=True,
                      strip_smooth=True, margin_auto=True)

def _self_isect(ob):
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new(); bm.from_mesh(ob.data); bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm); n = 0
    for a, b in tree.overlap(tree):
        if a < b and not (set(bm.faces[a].verts) & set(bm.faces[b].verts)): n += 1
    bm.free(); return n

def _remove_objs(obs):
    for ob in obs:
        if ob is None or ob.name not in bpy.data.objects: continue
        data = ob.data; bpy.data.objects.remove(ob)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh): bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Curve): bpy.data.curves.remove(data)

def build_from_patch(base, face_indices, p, opts=None, name="QP", coll=None):
    """Build a panel on base's faces face_indices (cage, object mode). Returns (body, parts, curves, info); all in
    WORLD space and unparented (see attach_to_base). Raises PatchError / core.OutlineError with a clear message."""
    o = dict(PATCH_DEFAULTS); o.update(opts or {})
    me = base.data
    bm = bmesh.new(); bm.from_mesh(me); bm.transform(base.matrix_world); bm.normal_update()
    bm.faces.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    try:
        faces = [bm.faces[i] for i in face_indices]
    except IndexError:
        bm.free(); raise PatchError("stored patch faces no longer exist on the base mesh")
    ref = (base.matrix_world.to_3x3() @ Vector((1, 0, 0))).normalized()
    pt = analyze_patch(bm, faces, ref, o['rotate'], o.get('anchor'))
    P = [[v.co.copy() for v in col] for col in pt.G]; Nn = [[v.normal.copy() for v in col] for col in pt.G]
    seams = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in pt.edges if e.seam]
    bidx = [v.index for v in pt.boundary]; bworld = [v.co.copy() for v in pt.boundary]
    M, N = pt.M, pt.N
    anchor_idx = [pt.G[0][0].index, pt.G[M][0].index]
    bm.free()
    Rcvx, Rccv, emax = patch_curvature(P, Nn)
    Rmin = min(Rcvx, Rccv)
    grid_lim = 0.12 * Rmin if Rmin < math.inf else None
    inset = o['mode'] == 'INSET'
    blend = getattr(p, 'blend', 'G0') != 'G0'
    stitched = inset or blend          # v0.4: a blended RAISED panel is stitched into the border like an inset
    if getattr(p, 'metric_offsets', False):
        # band = everything measured from the border: margin + blend + profile (steps) + support loops
        prof_ = core.make_profile(p.thickness, p.steps, p.step_width, p.step_depth, p.step_dir, p.step_widths, p.step_depths,
                                  getattr(p, 'step_divs', None)) if not p.profile else [(0.0, 0.0)]
        D = o['margin'] + (p.blend_width if blend else 0.0) + max(q[0] for q in prof_) + (p.support if p.edge == 'subd' else 0.0) + 0.003
        wrap = MetricPatchWrap(P, Nn, o['follow'], z_offset=0.0 if stitched else -o['back_sink'], grid=grid_lim, D=D)
    else:
        wrap = PatchWrap(P, Nn, o['follow'], z_offset=0.0 if stitched else -o['back_sink'], grid=grid_lim)
    W, H = wrap.W, wrap.H
    hint = o.get('_hint') or {}
    if hint and o.get('_margin_override') is None and hint.get('margin_used') is not None:
        # live rebuild: reuse the last Auto Margin decision while the requested margin is unchanged
        req = hint.get('margin_requested')
        if req is not None and abs(req - o['margin']) < 1e-6:
            o = dict(o); o['_margin_override'] = hint['margin_used']; o['_margin_requested_hint'] = req
    margin = o['margin'] if o.get('_margin_override') is None else o['_margin_override']
    if stitched and margin < 0.005: raise PatchError("Inset / Blend needs Margin >= 5 mm (the skirt between the selection border and the recess wall)")
    if 2 * margin >= min(W, H) * 0.9: raise PatchError(f"margin {margin:.3f} m is too large for a {W:.3f} x {H:.3f} m selection")
    info = dict(mode=o['mode'], grid=[M, N], size=[round(W, 4), round(H, 4)], follow=o['follow'],
                R_convex=None if Rcvx == math.inf else round(Rcvx, 4), R_concave=None if Rccv == math.inf else round(Rccv, 4),
                base_edge_max=round(emax, 4), grid_limit=None if grid_lim is None else round(grid_lim, 4), warnings=[],
                boundary_idx=bidx, anchor=anchor_idx, stitched=stitched)
    if getattr(wrap, 'metric', False):
        info['metric'] = dict(band_mm=round(wrap.R.D * 1000, 1), band_used_mm=round(min(wrap.R.Dx, wrap.R.Dy) * 1000, 1), sin_floor=wrap.R.sin_floor, folds=wrap.R.folds)
        info['warnings'] += wrap.R.warnings
    # height / depth limits (rings converge on the concave side of the offset direction)
    p2 = replace(p, width=W - 2 * margin, height=H - 2 * margin)
    if p.profile:
        prof = core.build_profile_from_spec(p.profile, p.thickness, p.step_width, p.step_depth, p.profile_blend) if not p.profile.startswith('curve:') or bpy.data.objects.get(p.profile[6:]) else None
    else:
        prof = core.make_profile(p.thickness, p.steps, p.step_width, p.step_depth, p.step_dir, p.step_widths, p.step_depths,
                                 getattr(p, 'step_divs', None))
    if core.fade_active(p) and not blend:
        info['warnings'].append("Fade needs Blend G1/G2 (a vertical wall would collapse to zero height); fade ignored")
        p = replace(p, fade='NONE'); p2 = replace(p2, fade='NONE')
    if prof and blend:
        Hb = prof[1][1] if not inset else -o['inset_depth']
        if abs(Hb) < 1e-4: raise PatchError("Blend needs a feature height (Thickness for Raised, Inset Depth for Inset)")
        pin_b = blend_profile(prof, Hb, p, margin)[0]
        if core.fade_active(p):
            walls = [abs(b_[1] - a_[1]) for a_, b_ in zip(pin_b[:-1], pin_b[1:]) if abs(b_[0] - a_[0]) < 1e-9 and abs(b_[1] - a_[1]) > 1e-9]
            if walls and p.fade_to * min(walls) < 0.0005:
                ft = min(1.0, 0.0005 / min(walls))
                info['warnings'].append(f"Fade To raised {p.fade_to:.2f} -> {ft:.3f}: the profile's vertical step walls "
                                        f"({min(walls) * 1000:.1f} mm) must keep >= 0.5 mm (use Steps 0 for a full fade-out)")
                p = replace(p, fade_to=ft); p2 = replace(p2, fade_to=ft)
    if prof:
        if blend:
            up = max(0.0, max(q[1] for q in pin_b)); down = max(0.0, -min(q[1] for q in pin_b))
        elif inset:
            pin = inset_profile(prof, o['inset_depth'], 'none', 0, margin)
            up = max(q[1] for q in pin); down = -min(q[1] for q in pin)
        else:
            up = max(q[1] for q in prof); down = 0.0
        info.update(height_up=round(up, 4), depth_down=round(down, 4))
        msgs = []
        if up > 0.5 * Rccv + 1e-9: msgs.append(f"panel height {up:.3f} m > 0.5 x concave radius {Rccv:.3f} m")
        if down > 0.5 * Rcvx + 1e-9: msgs.append(f"inset depth {down:.3f} m > 0.5 x convex radius {Rcvx:.3f} m")
        if msgs:
            if not o['ignore_limits']:
                raise PatchError("; ".join(msgs) + ": the inner rings would collide. Lower the height/depth, pick a flatter "
                                 "region, or enable 'Ignore Limits'")
            info['warnings'] += msgs
    tol_ol = 0.003 + 0.01 * min(W, H)
    if getattr(wrap, 'metric', False):
        # constant offsets: border fractions near the corners follow true arc length, which samples the outline's
        # corner arcs a little more coarsely; accept up to 2x the deviation before falling back to a transition strip
        # (a transition with a narrow margin is where self-intersections start)
        tol_ol *= 2.0
    tol = dict(edge=o['tol_edge'], float=o['tol_float'], embed=o['tol_embed'], seams=seams, mark=o['mark_flagged'])
    shp_lim = dict(ignore=o['ignore_limits'],
                   max_depth=(0.5 * Rcvx if Rcvx < math.inf else None) if inset else None,
                   max_height=(0.5 * Rccv if Rccv < math.inf else None) if not inset else None)
    if stitched:
        bflat = [wrap.flat_of(i, 0) for i in range(M)] + [wrap.flat_of(M, j) for j in range(N)] + \
                [wrap.flat_of(i, N) for i in range(M, 0, -1)] + [wrap.flat_of(0, j) for j in range(N, 0, -1)]
        cmode = ['corners']
        def hook(ol):
            m0, n0 = ol.sides()
            us, vs = wrap.us, wrap.vs
            fr = wrap.side_fracs() if hasattr(wrap, 'side_fracs') else [us, vs, [1 - u for u in reversed(us)], [1 - v for v in reversed(vs)]]
            if o['match'] in ('AUTO', 'EXACT'):
                g = GridMatchedOutline(ol, M, N, fracs=fr, tol=tol_ol, box_corners=cmode[0])
                coarse = grid_lim is not None and emax > 1.5 * grid_lim
                info['exact_deviation_mm'] = round(g.dev * 1000, 2)
                if g.feasible and (o['match'] == 'EXACT' or not coarse):
                    info['match'] = 'exact'; info['outline_sides'] = [M, N]; info['native_sides'] = [m0, n0]; return g
                if o['match'] == 'EXACT':
                    raise PatchError(f"cannot match the {M}x{N} border exactly: {g.reason}. Use Match = Auto/Transition "
                                     "or add edge loops to the base")
                info['exact_rejected'] = g.reason or "base too coarse for its curvature (edges > 1.5 x 0.12 R)"
            # v0.3: aligned transition search. The outline gets m = M + 2 km, n = N + 2 kn points per side, placed at
            # the border's own fractions (template segments split in 3 / merged by 3), so every strip quad that is not
            # a template is a straight 'rung'. Candidates (km, kn, placement) are scored by a flat dry run of the
            # strip incl. the angle optimiser; the best feasible one (outline deviation < tol) wins.
            if o.get('legacy_transition'):
                def fix(k0, K):
                    k = k0 + ((k0 - K) % 2)
                    lo = int(math.ceil(K / 3)); lo += (lo - K) % 2
                    return max(lo, min(k, 3 * K))
                m, n = fix(m0, M), fix(n0, N)
                g = GridMatchedOutline(ol, m, n, tol=tol_ol, box_corners=cmode[0])
                info['_strategy'] = 'spread'
                info['match'] = 'transition' if (m, n) != (M, N) else 'exact'
                info['outline_sides'] = [m, n]; info['native_sides'] = [m0, n0]
                if not g.feasible: info['warnings'].append(f"outline resampled to {m}x{n}: {g.reason}")
                return g
            def krange(K, k0):
                lo = -((K - int(math.ceil(K / 3))) // 2) if k0 < K else 0
                hi = min(K, max(1, (k0 - K + 1) // 2 + 1))
                return list(range(max(lo, -2), hi + 1))
            hp = hint.get('transition_plan')
            if hp and o['match'] != 'EXACT':
                km, kn, strat = hp['km'], hp['kn'], hp['placement']
                frs = [inner_fracs(fr[0], km, strat), inner_fracs(fr[1], kn, strat), inner_fracs(fr[2], km, strat), inner_fracs(fr[3], kn, strat)]
                try:
                    g = GridMatchedOutline(ol, M + 2 * km, N + 2 * kn, fracs=frs, tol=tol_ol, box_corners=cmode[0])
                except Exception:
                    g = None
                if g is not None and g.feasible:
                    info['_strategy'] = strat; info['match'] = 'transition' if (km, kn) != (0, 0) else 'exact'
                    info['outline_sides'] = [M + 2 * km, N + 2 * kn]; info['native_sides'] = [m0, n0]
                    info['transition_plan'] = dict(hp, reused=True); info['suggest'] = hint.get('suggest')
                    return g
            geo = []
            for km in krange(M, m0):
                for kn in krange(N, n0):
                    for strat in ('spread', 'ends'):
                        if km == 0 and kn == 0 and strat == 'ends': continue
                        frs = [inner_fracs(fr[0], km, strat), inner_fracs(fr[1], kn, strat),
                               inner_fracs(fr[2], km, strat), inner_fracs(fr[3], kn, strat)]
                        try:
                            g = GridMatchedOutline(ol, M + 2 * km, N + 2 * kn, fracs=frs, tol=tol_ol, box_corners=cmode[0])
                        except Exception:
                            continue
                        geo.append((g.feasible, abs(km) + abs(kn), g.dev, km, kn, strat, g))
            feas_geo = sorted([c for c in geo if c[0]], key=lambda c: (c[1], c[2]))
            shortlist = feas_geo[:6] if feas_geo else sorted(geo, key=lambda c: c[2])[:4]
            cands = []
            for ok_, _, dev_, km, kn, strat, g in shortlist:
                sc_, units_ = strip_quality(bflat, g.ring(0.0), M, N, M + 2 * km, N + 2 * kn, strat)
                cands.append((ok_, sc_, -units_, dev_, km, kn, strat, g))
            feas = [c for c in cands if c[0]]
            if not cands: raise PatchError("no transition plan found for this border")
            pool = feas or cands
            best_c = max(pool, key=lambda c: (round(c[1], 1), c[2]))
            ok, sc_, nu_, dev, km, kn, strat, g = best_c
            m, n = M + 2 * km, N + 2 * kn
            info['_strategy'] = strat
            info['match'] = 'transition' if (km, kn) != (0, 0) else 'exact'
            info['outline_sides'] = [m, n]; info['native_sides'] = [m0, n0]
            info['transition_plan'] = dict(km=km, kn=kn, placement=strat, predicted_score=round(sc_, 1),
                                           outline_dev_mm=round(dev * 1000, 2), candidates=len(geo), feasible=len(feas_geo), scored=len(cands))
            if not ok: info['warnings'].append(f"outline resampled to {m}x{n}: {g.reason}")
            # suggestion for an exact match: border segments to add per side
            if (km, kn) != (0, 0):
                parts_ = []
                if km: parts_.append(f"{'add' if km > 0 else 'remove'} {abs(2 * km)} edge loop(s) crossing the {M}-segment sides")
                if kn: parts_.append(f"{'add' if kn > 0 else 'remove'} {abs(2 * kn)} edge loop(s) crossing the {N}-segment sides")
                info['suggest'] = "exact match (no transition poles): " + " and ".join(parts_) + f" of the selection (border {M}x{N} -> {m}x{n})"
            else:
                info['suggest'] = None
            return g
        skipped = [k for k, v in (("hinge", p.hinge), ("latches", p.latches), ("side fins", p.ribs and p.rib_mode == 'sides')) if v]
        if skipped: info['warnings'].append("Inset mode skips " + ", ".join(skipped) + " (they hang on a raised rim)")
        p2 = replace(p2, hinge=False, latches=0, ribs=0 if p.rib_mode == 'sides' else p.ribs)
        # the outline's 4 cap corners are tried as (a) its real corners nearest the box corners, (b) the nearest ring
        # points, (c) the outline's own Coons split; the first variant without self-intersections wins
        best = None
        modes = ['corners', 'nearest', 'own']
        if hint.get('corner_mode') in modes: modes.remove(hint['corner_mode']); modes.insert(0, hint['corner_mode'])
        for mode in modes:
            cmode[0] = mode; info['warnings'] = [w for w in info['warnings'] if not w.startswith("outline resampled")]
            body, parts, curves = core.build_panel(p2, name, coll=coll, wrap=wrap, rigid_bolts=o['rigid_bolts'],
                                                   body_builder=make_inset_builder(bflat, M, N, o['inset_depth'], margin, info, o),
                                                   outline_hook=hook, bolt_check=tol, shape_limits=shp_lim)
            for k, co in enumerate(bworld):           # ring 0 = the selection boundary, bit-exact
                body.data.vertices[k].co = co
            body.data.update()
            sf = info.pop('_seam_fit', None)
            if blend and sf and getattr(p, 'blend_seam_fit', True):
                info['seam_fit'] = seam_tangent_fit(body, wrap, sf)
            nx = _self_isect(body)
            if best is not None:
                if nx < best[0]: _remove_objs([best[1]] + list(best[2]) + list(best[3]))
                else: _remove_objs([body] + list(parts) + list(curves)); continue
            best = (nx, body, parts, curves, mode)
            if nx == 0: break
        nx, body, parts, curves, mode = best
        for ob in [body] + list(parts) + list(curves):     # drop '.001' suffixes left by the rejected variants
            base_nm = re.sub(r"\.\d{3}$", "", ob.name)
            if base_nm != ob.name and base_nm not in bpy.data.objects: ob.name = base_nm
        info['corner_mode'] = mode
        if nx: info['warnings'].append(f"inset cage has {nx} self-intersecting face pair(s) in every corner variant; "
                                       "try another rotation, Match mode or a larger margin")
    else:
        body, parts, curves = core.build_panel(p2, name, coll=coll, wrap=wrap, rigid_bolts=o['rigid_bolts'], bolt_check=tol,
                                               shape_limits=shp_lim)
        info['match'] = 'n/a (raised)'
    if body.get("qp_shape"):
        shp = json.loads(body["qp_shape"]); info['shape'] = shp
        info['warnings'] += [w for w in shp.get('warnings', []) if w not in info['warnings']]
    info['max_inset'] = round(float(body.get("sp_max_inset", 0)), 4)
    info['margin_used'] = round(margin, 4)
    # v0.3 auto margin: a 1->3 template over a border segment of length w needs a strip about 0.32 w deep for
    # ~30 deg corners; if the strip came out worse and a deeper skirt fits, rebuild once with that margin.
    if o.get('_margin_requested_hint') is not None and abs(margin - o['_margin_requested_hint']) > 1e-6:
        info['margin_requested'] = round(o['_margin_requested_hint'], 4)
        info['warnings'].append(f"margin {o['_margin_requested_hint']:.3f} -> {margin:.3f} m (Auto Margin, kept from the last full build)")
    if (stitched and not blend and o.get('margin_auto', True) and o.get('_margin_override') is None and not hint and info.get('match') == 'transition'
            and (info.get('strip_score_after') or 0) < 30.0):
        plan = info.get('transition_plan') or {}
        segs = []
        for s_, k_ in ((0, plan.get('km', 0)), (1, plan.get('kn', 0)), (2, plan.get('km', 0)), (3, plan.get('kn', 0))):
            if k_:
                side = _sides(list(range(len(bflat))), M, N)[s_]
                segs += [math.dist(bflat[side[t]], bflat[side[t + 1]]) for t in range(len(side) - 1)]
        need = 0.32 * max(segs) if segs else margin
        cap = 0.2 * min(W, H)
        new_m = min(max(margin, need), cap)
        if new_m > margin * 1.05 + 1e-4:
            o2 = dict(o); o2['_margin_override'] = new_m
            try:
                b2, p2_, c2, info2 = build_from_patch(base, face_indices, p, o2, name=name + "_m", coll=coll)
            except (PatchError, core.OutlineError, core.ShapeError, ValueError) as ex:
                info['warnings'].append(f"Auto Margin {new_m:.3f} m not possible ({str(ex)[:80]}); kept {margin:.3f} m")
                body["qp_patch_info"] = json.dumps({k: v for k, v in info.items() if k != 'boundary_idx'})
                return body, parts, curves, info
            si1 = core.mesh_stats(body.data, True)["self_isect"]; si2 = core.mesh_stats(b2.data, True)["self_isect"]
            if si2 > si1 or (info2.get('strip_score_after') or 0) <= (info.get('strip_score_after') or 0):
                _remove_objs([b2] + list(p2_) + list(c2))
                info['warnings'].append(f"Auto Margin {new_m:.3f} m gave no better strip"
                                        + (" (more self-intersections)" if si2 > si1 else "") + f"; kept {margin:.3f} m")
                body["qp_patch_info"] = json.dumps({k: v for k, v in info.items() if k != 'boundary_idx'})
                return body, parts, curves, info
            _remove_objs([body] + list(parts) + list(curves))
            body, parts, curves = b2, p2_, c2
            for ob in [body] + list(parts) + list(curves):
                ob.name = ob.name.replace(name + "_m", name, 1)
            info2['warnings'].append(f"margin raised {margin:.3f} -> {new_m:.3f} m for a cleaner transition strip "
                                     f"(Auto Margin; border segments up to {max(segs):.3f} m)")
            info2['margin_requested'] = round(margin, 4)
            body["qp_patch_info"] = json.dumps({k: v for k, v in info2.items() if k != 'boundary_idx'})
            return body, parts, curves, info2
    body["qp_patch_info"] = json.dumps({k: v for k, v in info.items() if k != 'boundary_idx'})
    return body, parts, curves, info

def attach_to_base(base, body, parts, curves):
    """move generated world-space objects under base: body mesh in base-local space, body parented with an
    identity transform (follows the base), parts parented to the body with their world placement kept."""
    inv = base.matrix_world.inverted()
    body.data.transform(inv)
    body.parent = base; body.matrix_parent_inverse = Matrix.Identity(4); body.matrix_basis = Matrix.Identity(4)
    for ob in list(parts) + list(curves):
        mw = ob.matrix_basis.copy()
        ob.parent = body; ob.matrix_parent_inverse = Matrix.Identity(4); ob.matrix_basis = inv @ mw

# ------------------------------------------------------------------ patch storage + non-destructive cut
def store_patch_attr(me, name, face_indices):
    a = me.attributes.get(name)
    if a is None or a.domain != 'FACE' or a.data_type != 'INT':
        if a is not None: me.attributes.remove(a)
        a = me.attributes.new(name, 'INT', 'FACE')
    vals = [0] * len(me.polygons)
    for i in face_indices: vals[i] = 1
    a.data.foreach_set("value", vals)

def faces_from_attr(me, name):
    a = me.attributes.get(name)
    if a is None or a.domain != 'FACE': return []
    vals = [0] * len(me.polygons); a.data.foreach_get("value", vals)
    return [i for i, v in enumerate(vals) if v]

CUT_GROUP = "QP Cut Faces"; CUT_MOD = "QP Inset Cut"; CUT_ATTR = "qp_cut"

def ensure_cut_group():
    ng = bpy.data.node_groups.get(CUT_GROUP)
    if ng: return ng
    ng = bpy.data.node_groups.new(CUT_GROUP, 'GeometryNodeTree')
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = ng.nodes.new('NodeGroupInput'); go = ng.nodes.new('NodeGroupOutput')
    na = ng.nodes.new('GeometryNodeInputNamedAttribute'); na.data_type = 'BOOLEAN'; na.inputs['Name'].default_value = CUT_ATTR
    dl = ng.nodes.new('GeometryNodeDeleteGeometry'); dl.domain = 'FACE'
    try: dl.mode = 'ALL'
    except Exception: pass
    gi.location = (-400, 0); na.location = (-400, -150); dl.location = (-150, 0); go.location = (100, 0)
    ng.links.new(gi.outputs[0], dl.inputs['Geometry']); ng.links.new(na.outputs['Attribute'], dl.inputs['Selection'])
    ng.links.new(dl.outputs[0], go.inputs[0])
    return ng

def refresh_cut(base, patch_attrs):
    """union of the given inset patch attributes -> FACE INT qp_cut; a Geometry Nodes modifier (first in the stack)
    deletes those faces in the evaluated mesh only, so the base cage keeps them (Rebuild reads them again)."""
    me = base.data
    vals = [0] * len(me.polygons)
    for nm in patch_attrs:
        for i in faces_from_attr(me, nm): vals[i] = 1
    mod = base.modifiers.get(CUT_MOD)
    if not any(vals):
        if mod: base.modifiers.remove(mod)
        if CUT_ATTR in me.attributes: me.attributes.remove(me.attributes[CUT_ATTR])
        return 0
    a = me.attributes.get(CUT_ATTR) or me.attributes.new(CUT_ATTR, 'INT', 'FACE')
    a.data.foreach_set("value", vals)
    if mod is None:
        mod = base.modifiers.new(CUT_MOD, 'NODES'); mod.node_group = ensure_cut_group()
        mod.show_on_cage = False
        idx = list(base.modifiers).index(mod)
        if idx: base.modifiers.move(idx, 0)
    return sum(vals)

def join_into_base(context, base, body, parts, curves, inset, ring0_count, boundary_idx, patch_faces):
    """destructive bake: Inset -> delete the patch faces, join the shell and weld ring 0 onto the boundary loop;
    Raised -> join the solid as a separate shell. Parts stay objects, re-parented to the base."""
    for ob in list(parts) + list(curves):
        mw = ob.matrix_world.copy(); ob.parent = base; ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.matrix_basis = base.matrix_world.inverted() @ mw
    me = base.data; nv0 = len(me.vertices)
    if inset:
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in patch_faces], context='FACES')
        bm.to_mesh(me); bm.free(); me.update()
        # vertex indices of the remaining boundary verts may have shifted: map by position
    nv0 = len(me.vertices)
    for o in context.view_layer.objects: o.select_set(False)
    with context.temp_override(active_object=base, object=base, selected_objects=[base, body],
                               selected_editable_objects=[base, body]):
        bpy.ops.object.join()
    if inset:
        bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
        ring0 = [bm.verts[nv0 + k] for k in range(ring0_count)]
        from mathutils.kdtree import KDTree
        kd = KDTree(nv0)
        for i in range(nv0): kd.insert(bm.verts[i].co, i)
        kd.balance()
        targetmap = {}
        for v in ring0:
            co, i, dist = kd.find(v.co)
            if dist < 1e-5: targetmap[v] = bm.verts[i]
        bmesh.ops.weld_verts(bm, targetmap=targetmap)
        bm.to_mesh(me); bm.free(); me.update()
        return len(targetmap)
    return 0
