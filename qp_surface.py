# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.6 surface layer.

SurfaceTarget  - a mesh object's EVALUATED surface (Subdivision Surface and other modifiers kept, never applied to the
                 user's object) at a chosen SubD level, cached per object + geometry signature: BVH, world vertices and
                 smooth normals, triangles, and a cage parameterisation (cage face index + s,t inside that cage face,
                 carried through the SubD by attributes on a temporary copy), plus the UV map.
SurfaceWrap    - maps flat panel points (x, y, z) onto the target with a projection mode
                 (NORMAL / CLOSEST / AXIS / VIEW / DIRECTION / CYLINDER / SPHERE); z is applied along the interpolated
                 surface normal. Batched (numpy + one BVH query per point). Implements the panel_core wrap protocol
                 (grid, kind, S0, __call__, map_many).
Placement      - anchors as (cage face, s, t) so panels follow cage edits; UV / point / cursor input; surface walking
                 for slides and pattern spacing in surface distance; alignment to world/local axes, cage edge flow, UV.
"""
import math, time, hashlib
import numpy as np
import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

_CACHE = {}
STATS = dict(builds=0, hits=0, build_ms=[])
PHONG_ALPHA = 0.75


def subsurf_mod(ob):
    for m in ob.modifiers:
        if m.type == 'SUBSURF': return m
    return None


def _mod_sig(ob):
    out = []
    for m in ob.modifiers:
        vals = [m.type, m.name, m.show_viewport]
        for pr in m.bl_rna.properties:
            if pr.type in ('BOOLEAN', 'INT', 'FLOAT', 'ENUM', 'STRING') and not pr.is_readonly and pr.identifier not in ('name', 'show_expanded'):
                try:
                    v = getattr(m, pr.identifier)
                    vals.append(tuple(v) if hasattr(v, '__len__') and not isinstance(v, str) else v)
                except Exception: pass
            elif pr.type == 'POINTER' and pr.identifier in ('node_group', 'object', 'target'):
                v = getattr(m, pr.identifier, None); vals.append(v.name if v is not None else None)
        out.append(tuple(vals))
    return repr(out)


def geom_signature(ob, level, limit):
    """cheap hash of everything that changes the evaluated surface: cage positions/topology/creases, transform, modifiers"""
    if ob.mode == 'EDIT': ob.update_from_editmode()
    me = ob.data; h = hashlib.blake2b(digest_size=16)
    a = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', a); h.update(a.tobytes())
    cv = me.attributes.get('.corner_vert')
    if cv is not None:
        c = np.empty(len(me.loops), np.int32); cv.data.foreach_get('value', c); h.update(c.tobytes())
    for nm in ('crease_edge', 'crease_vert'):
        at = me.attributes.get(nm)
        if at is not None:
            c = np.empty(len(at.data), np.float32); at.data.foreach_get('value', c); h.update(c.tobytes())
    h.update(np.array([list(r) for r in ob.matrix_world], np.float64).tobytes())
    h.update(repr((len(me.polygons), level, limit, _mod_sig(ob))).encode())
    return h.hexdigest()


def _bary(P, A, B, C):
    v0 = B - A; v1 = C - A; v2 = P - A
    d00 = (v0 * v0).sum(-1); d01 = (v0 * v1).sum(-1); d11 = (v1 * v1).sum(-1); d20 = (v2 * v0).sum(-1); d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01; den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], -1)


def _bary2(p, A, B, C):
    """2D barycentrics of point p (2,) in triangles A, B, C (n, 2)"""
    v0 = B - A; v1 = C - A; v2 = p[None, :] - A
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; w = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    return np.stack([1 - v - w, v, w], -1)


class SurfaceTarget:
    """evaluated, cached surface of a mesh object (world space)"""
    def __init__(self, ob, level=-1, limit=False, smooth=True, uv_name=""):
        t0 = time.perf_counter()
        self.name = ob.name; self.level = level; self.limit = limit; self.smooth = smooth
        sm = subsurf_mod(ob)
        self.has_subd = sm is not None and sm.show_viewport
        self.level_used = (level if level >= 0 else sm.levels) if self.has_subd else 0
        if ob.mode == 'EDIT': ob.update_from_editmode()
        me0 = ob.data.copy()
        nf = len(me0.polygons)
        fa = me0.attributes.new("qp_cage_face", 'INT', 'FACE'); fa.data.foreach_set('value', np.arange(nf, dtype=np.int32))
        ls = np.empty(nf, np.int32); lt = np.empty(nf, np.int32)
        me0.polygons.foreach_get('loop_start', ls); me0.polygons.foreach_get('loop_total', lt)
        st = np.zeros((len(me0.loops), 2), np.float32)
        quad = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        for s, n in zip(ls, lt):
            if n == 4: st[s:s + 4] = quad
            else:
                a = 2 * np.pi * np.arange(n) / n; st[s:s + n] = np.stack([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)], -1)
        sa = me0.attributes.new("qp_cage_st", 'FLOAT2', 'CORNER'); sa.data.foreach_set('vector', st.ravel())
        tmp = ob.copy(); tmp.data = me0; tmp.name = "QP_eval_tmp"
        for c in tmp.constraints: tmp.constraints.remove(c)
        tmp.parent = None; tmp.matrix_world = ob.matrix_world.copy()
        if self.has_subd:
            m = subsurf_mod(tmp)
            if level >= 0: m.levels = level
            if limit: m.use_limit_surface = True
        else:
            for m in list(tmp.modifiers):
                if m.type == 'SUBSURF' and not m.show_viewport: tmp.modifiers.remove(m)
        scn = bpy.context.scene; scn.collection.objects.link(tmp)
        try:
            dg = bpy.context.evaluated_depsgraph_get(); dg.update()
            ev = tmp.evaluated_get(dg)
            me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        finally:
            bpy.data.objects.remove(tmp, do_unlink=True); bpy.data.meshes.remove(me0)
        try:
            self._extract(me, ob.matrix_world, uv_name)
        finally:
            bpy.data.meshes.remove(me)
        self.build_ms = (time.perf_counter() - t0) * 1000
        STATS['builds'] += 1; STATS['build_ms'].append(round(self.build_ms, 1))

    def _extract(self, me, mw, uv_name):
        nv = len(me.vertices)
        co = np.empty(nv * 3, np.float64); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        vn = np.empty(nv * 3, np.float64); me.vertex_normals.foreach_get('vector', vn); vn = vn.reshape(-1, 3)
        M = np.array([list(r) for r in mw], np.float64)
        R = M[:3, :3]; self.co = co @ R.T + M[:3, 3]
        Ni = np.linalg.inv(R).T; n = vn @ Ni.T; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30); self.vn = n
        me.calc_loop_triangles(); nt = len(me.loop_triangles)
        tv = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('vertices', tv); self.tris = tv.reshape(-1, 3)
        tl = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', tl); tl = tl.reshape(-1, 3)
        tp = np.empty(nt, np.int32); me.loop_triangles.foreach_get('polygon_index', tp); self.tri_poly = tp
        self.n_faces = len(me.polygons); self.n_verts = nv
        fa = me.attributes.get("qp_cage_face")
        if fa is not None and fa.domain == 'FACE':
            f = np.empty(len(me.polygons), np.int32); fa.data.foreach_get('value', f); self.tri_face = f[tp]
        else: self.tri_face = tp.copy()
        sa = me.attributes.get("qp_cage_st")
        if sa is not None:
            s = np.empty(len(me.loops) * 2, np.float32); sa.data.foreach_get('vector', s); self.tri_st = s.reshape(-1, 2)[tl].astype(np.float64)
        else: self.tri_st = None
        uvl = None
        for u in me.uv_layers:
            if u.name == "qp_cage_st": continue
            if (uv_name and u.name == uv_name) or (not uv_name and (u.active_render or uvl is None)): uvl = u
        if uvl is not None:
            u = np.empty(len(me.loops) * 2, np.float32); uvl.data.foreach_get('uv', u); self.tri_uv = u.reshape(-1, 2)[tl].astype(np.float64)
            self.uv_name = uvl.name
        else: self.tri_uv = None; self.uv_name = ""
        # v0.9: corner (split) normals respect flat shading and sharp edges; used for the ANCHOR frame only, so an element
        # placed on a flat face next to a hard edge stands square on that face (the mapping itself keeps the
        # interpolated normals, which stay continuous across the edge)
        try:
            cn = np.empty(len(me.loops) * 3, np.float64); me.corner_normals.foreach_get('vector', cn)
            cn = cn.reshape(-1, 3) @ Ni.T; cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-30)
            self.tri_cn = cn[tl]
        except Exception:
            self.tri_cn = None
        self.tree = BVHTree.FromPolygons([tuple(c) for c in self.co], [tuple(t) for t in self.tris], all_triangles=True)
        lo = self.co.min(0); hi = self.co.max(0); self.lo, self.hi = lo, hi
        self.diag = float(np.linalg.norm(hi - lo)); self.center = (lo + hi) / 2
        e = self.co[self.tris[:, 1]] - self.co[self.tris[:, 0]]
        self.edge = float(np.median(np.linalg.norm(e, axis=1))) if len(e) else 0.01
        self._face_tris = None; self._uvtree = None

    # ---------------------------------------------------------------- point queries
    def nearest(self, p):
        loc, nrm, idx, d = self.tree.find_nearest(Vector(p))
        if loc is None: raise ValueError(f"no surface found near {tuple(p)} on {self.name}")
        return np.array(loc), idx

    def normals_at(self, P, T):
        """interpolated smooth normals at points P (n,3) on triangles T (n,)"""
        tri = self.tris[T]; w = _bary(P, self.co[tri[:, 0]], self.co[tri[:, 1]], self.co[tri[:, 2]])
        n = (self.vn[tri] * w[..., None]).sum(1)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30), w

    def normal_at(self, p, t):
        n, _ = self.normals_at(np.asarray(p, np.float64)[None], np.array([t])); return n[0]

    def anchor_normal_at(self, p, t):
        """hard-edge-aware normal (interpolated corner normals) for anchor frames; = normal_at on smooth targets"""
        if self.tri_cn is None: return self.normal_at(p, t)
        p = np.asarray(p, np.float64)[None]; tri = self.tris[[t]]
        w = _bary(p, self.co[tri[:, 0]], self.co[tri[:, 1]], self.co[tri[:, 2]])
        n = (self.tri_cn[t][None] * w[..., None]).sum(1)[0]
        return n / max(np.linalg.norm(n), 1e-30)

    def phong(self, P, T, w=None):
        """Phong tessellation: curved interpolation between the evaluated vertices (moves facet points toward the
        smooth surface through the vertices, using their normals)"""
        tri = self.tris[T]
        if w is None: w = _bary(P, self.co[tri[:, 0]], self.co[tri[:, 1]], self.co[tri[:, 2]])
        Q = np.zeros_like(P)
        for k in range(3):
            V = self.co[tri[:, k]]; Nk = self.vn[tri[:, k]]
            Q += w[:, k:k + 1] * (P - ((P - V) * Nk).sum(1, keepdims=True) * Nk)
        return (1 - PHONG_ALPHA) * P + PHONG_ALPHA * Q

    def st_at(self, p, t):
        if self.tri_st is None: return int(self.tri_face[t]), 0.5, 0.5
        tri = self.tris[t]; w = _bary(np.asarray(p, np.float64)[None], self.co[tri[0]][None], self.co[tri[1]][None], self.co[tri[2]][None])[0]
        st = (self.tri_st[t] * w[:, None]).sum(0)
        return int(self.tri_face[t]), float(st[0]), float(st[1])

    def uv_at(self, p, t):
        if self.tri_uv is None: return None
        tri = self.tris[t]; w = _bary(np.asarray(p, np.float64)[None], self.co[tri[0]][None], self.co[tri[1]][None], self.co[tri[2]][None])[0]
        uv = (self.tri_uv[t] * w[:, None]).sum(0); return float(uv[0]), float(uv[1])

    def _ft(self):
        if self._face_tris is None:
            o = np.argsort(self.tri_face, kind='stable'); f = self.tri_face[o]
            b = np.flatnonzero(np.diff(f)) + 1; starts = np.r_[0, b]; ends = np.r_[b, len(f)]
            self._face_tris = {int(f[s]): o[s:e] for s, e in zip(starts, ends)}
        return self._face_tris

    def point_from_st(self, face, s, t):
        """surface point for cage face + (s, t) in [0, 1]^2 (follows cage edits)"""
        cand = self._ft().get(int(face))
        if cand is None or self.tri_st is None: raise ValueError(f"cage face {face} not on {self.name}")
        p = np.array([min(max(s, 0.0), 1.0), min(max(t, 0.0), 1.0)])
        S = self.tri_st[cand]; w = _bary2(p, S[:, 0], S[:, 1], S[:, 2])
        k = int(np.argmax(w.min(1))); ti = int(cand[k]); wk = np.clip(w[k], 0, None); wk /= wk.sum()
        tri = self.tris[ti]; P = (self.co[tri] * wk[:, None]).sum(0)
        return P, ti

    def point_from_uv(self, u, v):
        if self.tri_uv is None: raise ValueError(f"{self.name} has no UV map")
        if self._uvtree is None:
            n = len(self.tri_uv); verts = [(float(a), float(b), 0.0) for a, b in self.tri_uv.reshape(-1, 2)]
            self._uvtree = BVHTree.FromPolygons(verts, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(n)], all_triangles=True, epsilon=0.0)
        loc, nrm, idx, d = self._uvtree.ray_cast(Vector((u, v, 1.0)), Vector((0, 0, -1.0)))
        if idx is None:
            loc, nrm, idx, d = self._uvtree.find_nearest(Vector((u, v, 0.0)))
        if idx is None: raise ValueError(f"UV ({u:.3f}, {v:.3f}) is outside the UV map of {self.name}")
        w = _bary2(np.array([u, v]), *(self.tri_uv[idx][k][None] for k in range(3)))[0]
        w = np.clip(w, 0, None); w /= w.sum(); tri = self.tris[idx]
        return (self.co[tri] * w[:, None]).sum(0), int(idx)

    def project_point(self, p, t):
        """facet point -> smooth surface (Phong) if enabled"""
        if not self.smooth: return np.asarray(p, np.float64)
        return self.phong(np.asarray(p, np.float64)[None], np.array([t]))[0]

    # ---------------------------------------------------------------- directions / walking
    def tangent(self, d, n):
        d = np.asarray(d, np.float64); d = d - n * d.dot(n); L = np.linalg.norm(d)
        return d / L if L > 1e-9 else None

    def param_dir(self, p, t, which='S'):
        f, s, tt = self.st_at(p, t); e = 0.02
        if which == 'S': a, b = self.point_from_st(f, s - e, tt)[0], self.point_from_st(f, s + e, tt)[0]
        else: a, b = self.point_from_st(f, s, tt - e)[0], self.point_from_st(f, s, tt + e)[0]
        return b - a

    def uv_dir(self, p, t, which='U'):
        uv = self.uv_at(p, t)
        if uv is None: return None
        e = 0.002
        try:
            if which == 'U': a, b = self.point_from_uv(uv[0] - e, uv[1])[0], self.point_from_uv(uv[0] + e, uv[1])[0]
            else: a, b = self.point_from_uv(uv[0], uv[1] - e)[0], self.point_from_uv(uv[0], uv[1] + e)[0]
        except ValueError: return None
        return b - a

    def walk(self, p, t, d, dist, step=None):
        """march dist (m, signed) along the surface from p in tangent direction d; returns (p, tri, d_end)"""
        if abs(dist) < 1e-12:
            n = self.normal_at(p, t); return np.asarray(p, np.float64), t, self.tangent(d, n)
        d = np.asarray(d, np.float64) * (1 if dist > 0 else -1); dist = abs(dist)
        step = step or float(np.clip(self.edge * 1.5, 0.004, 0.04))
        n_ = max(1, int(math.ceil(dist / step))); h = dist / n_
        P = np.asarray(p, np.float64)
        for _ in range(n_):
            N = self.normal_at(P, t); d = self.tangent(d, N)
            if d is None: break
            loc, nrm, t, _ = self.tree.find_nearest(Vector(P + d * h)); P = np.array(loc)
        N = self.normal_at(P, t); d2 = self.tangent(d, N)
        return P, t, (d2 if d2 is not None else d) * (1 if True else -1)


def get_target(ob, level=-1, limit=False, smooth=True, uv_name=""):
    """cached SurfaceTarget (rebuilt only when the object's geometry signature changes)"""
    if ob is None or ob.type != 'MESH': raise ValueError("surface target must be a mesh object")
    sig = geom_signature(ob, level, limit)
    key = (ob.name, level, bool(limit), uv_name)
    T = _CACHE.get(key)
    if T is not None and T.sig == sig:
        STATS['hits'] += 1; T.smooth = smooth; return T
    T = SurfaceTarget(ob, level, limit, smooth, uv_name); T.sig = sig; _CACHE[key] = T
    return T


def invalidate(name=None):
    for k in list(_CACHE):
        if name is None or k[0] == name: del _CACHE[k]


# -------------------------------------------------------------------- projection wrap
PROJ_MODES = ('NORMAL', 'CLOSEST', 'AXIS', 'VIEW', 'DIRECTION', 'CYLINDER', 'SPHERE')


class SurfaceWrap:
    """flat panel (x, y, z) -> target surface; frame t1 (panel +X), t2 (panel +Y), N0 at anchor S0"""
    def __init__(self, T, S0, tri0, t1, mode='NORMAL', pdir=None, axis_pt=None, axis_dir=None, center=None, grid=0.05,
                 extent=1.0, side=1, offset=0.0, band=False, strict=False):
        # v0.7: side = -1 builds on the other side of the surface (normal reversed, rays from behind, the panel mirrored
        # so its faces keep their orientation); offset = signed shift along the (side) normal; band = cylinder frame with
        # panel X running exactly around the axis (bands / tyres); strict = axis rays are not flipped to the visible side
        self.T = T; self.mode = mode; self.grid = grid; self.kind = f"surface/{mode.lower()} on {T.name}"
        self.side = -1 if side < 0 else 1; self.offset = float(offset); self.band = bool(band); self.strict = bool(strict)
        self._kw = dict(mode=mode, pdir=pdir, axis_pt=axis_pt, axis_dir=axis_dir, center=center, grid=grid, extent=extent,
                        side=self.side, offset=self.offset, band=self.band, strict=self.strict)
        S0 = np.asarray(S0, np.float64); self.tri0 = tri0
        N0 = T.anchor_normal_at(S0, tri0) if hasattr(T, 'anchor_normal_at') else T.normal_at(S0, tri0); self.N0v = N0; sd = self.side
        self.misses = 0; self.extent = extent
        h0 = max(0.25, 0.75 * extent)
        if mode in ('AXIS', 'VIEW', 'DIRECTION'):
            d = np.asarray(pdir, np.float64); d = d / np.linalg.norm(d)
            if not self.strict and d.dot(N0) * sd > 0: d = -d
            self.d = d; npl = -d
            a = T.tangent(t1, npl)
            if a is None: a = T.tangent(np.array([1.0, 0, 0]) if abs(npl[0]) < 0.9 else np.array([0, 1.0, 0]), npl)
            self.t1, self.t2, self.n = a, np.cross(npl, a), npl
            self.h0 = T.diag
        elif mode == 'CYLINDER':
            a = np.asarray(axis_dir, np.float64); a = a / np.linalg.norm(a); C = np.asarray(axis_pt, np.float64)
            r = S0 - C; h = r.dot(a); er = r - a * h; r0 = np.linalg.norm(er)
            if r0 < 1e-6: raise ValueError("cylindrical projection: the anchor lies on the axis")
            er /= r0; eth = np.cross(a, er)
            tt = T.tangent(t1, N0); tt = tt if tt is not None else eth
            if self.band: tt = T.tangent(eth, N0); tt = tt if tt is not None else eth
            beta = 0.0 if self.band else math.atan2(tt.dot(a), tt.dot(eth))
            self.C, self.a, self.er0, self.eth0, self.r0, self.h00, self.beta = C, a, er, eth, r0, h, beta
            self.t1, self.t2, self.n = tt, np.cross(N0 * sd, tt), N0 * sd
            self.h0 = T.diag
            self.perimeter = None
            if self.band: self._build_arc()
        elif mode == 'SPHERE':
            C = np.asarray(center, np.float64); e0 = S0 - C; r0 = np.linalg.norm(e0)
            if r0 < 1e-6: raise ValueError("spherical projection: the anchor is the centre")
            e0 /= r0
            a = T.tangent(t1, e0)
            if a is None: a = T.tangent(np.array([0, 0, 1.0]), e0)
            self.C, self.e0, self.r0 = C, e0, r0
            self.t1, self.t2, self.n = a, np.cross(e0 * sd, a), e0 * sd
            self.h0 = T.diag
        else:
            a = T.tangent(t1, N0)
            if a is None: a = T.tangent(np.array([1.0, 0, 0]) if abs(N0[0]) < 0.9 else np.array([0, 1.0, 0]), N0)
            self.t1, self.t2, self.n = a, np.cross(N0 * sd, a), N0 * sd
            self.h0 = h0
        self.S0n = S0
        self.S0 = Vector(S0)

    def frame_matrix(self):
        return Matrix(((*self.t1, 0), (*self.t2, 0), (*self.n, 0), (0, 0, 0, 1))).transposed().to_3x3()

    def _build_arc(self, samples=1440):
        """band: arc length of the surface's cross-section around the axis through the anchor (so band segments and
        widths are measured ON the surface, not on the anchor-radius circle)"""
        th = np.linspace(-math.pi, math.pi, samples + 1)
        er = np.cos(th)[:, None] * self.er0 + np.sin(th)[:, None] * self.eth0
        base = self.C + self.a * self.h00
        if self.side < 0: O, D = base + er * 1e-5, er
        else: O, D = base + er * (self.r0 + self.h0), -er
        H = np.empty((len(th), 3)); ok = True
        for i in range(len(th)):
            o = Vector(O[i]); dv = Vector(D[i]); loc = None
            for _ in range(4):
                loc, nr, idx, dist = self.T.tree.ray_cast(o, dv, 4 * self.h0 + self.T.diag)
                if loc is None or nr.dot(dv) * self.side < 0: break
                o = loc + dv * 1e-5; loc = None
            if loc is None: ok = False; break
            H[i] = loc
        if not ok: return                       # not a closed section around the axis: keep the circle at r0
        seg = np.linalg.norm(np.diff(H, axis=0), axis=1); sacc = np.concatenate([[0.0], np.cumsum(seg)])
        i0 = samples // 2
        self._arc_u = sacc - sacc[i0]; self._arc_th = th; self.perimeter = float(sacc[-1])

    def theta_of(self, u):
        if self.perimeter is None: return u / self.r0
        P = self.perimeter; lo = self._arc_u[0]
        uu = np.mod(u - lo, P) + lo            # periodic: u = -P/2 and +P/2 land on the same section point (seam)
        return np.interp(uu, self._arc_u, self._arc_th)

    def arc_length(self, deg):
        """surface length of deg degrees of the band section, centred on the anchor"""
        if self.perimeter is None: return self.r0 * math.radians(deg)
        if deg >= 359.999: return self.perimeter
        h = math.radians(deg) / 2
        return float(np.interp(h, self._arc_th, self._arc_u) - np.interp(-h, self._arc_th, self._arc_u))

    def rays(self, X, Y):
        n = len(X)
        if self.mode == 'CYLINDER':
            cb, sb = math.cos(self.beta), math.sin(self.beta)
            u = X * cb - Y * sb; v = X * sb + Y * cb
            th = self.theta_of(u) if self.band else u / self.r0
            er = np.cos(th)[:, None] * self.er0 + np.sin(th)[:, None] * self.eth0
            base = self.C + self.a * (self.h00 + v)[:, None]
            if self.side < 0: return base + er * 1e-5, er           # from the axis outwards (inner side of a tube)
            return base + er * (self.r0 + self.h0), -er
        if self.mode == 'SPHERE':
            rho = np.hypot(X, Y); ang = rho / self.r0
            with np.errstate(invalid='ignore', divide='ignore'):
                cx = np.where(rho > 1e-12, X / np.maximum(rho, 1e-12), 0); cy = np.where(rho > 1e-12, Y / np.maximum(rho, 1e-12), 0)
            dirv = np.cos(ang)[:, None] * self.e0 + np.sin(ang)[:, None] * (cx[:, None] * self.t1 + cy[:, None] * self.t2)
            if self.side < 0: return self.C + dirv * 1e-5, dirv
            return self.C + dirv * (self.r0 + self.h0), -dirv
        P = self.S0n + X[:, None] * self.t1 + Y[:, None] * self.t2
        if self.mode in ('AXIS', 'VIEW', 'DIRECTION'):
            return P - self.d * self.h0, np.repeat(self.d[None], n, 0)
        return P + self.n * self.h0, np.repeat(-self.n[None], n, 0)

    def _direct(self, X, Y):
        """per-point projection as defined by the mode: surface points H, triangles, valid (a real front-face hit)"""
        n = len(X); T = self.T; tree = T.tree
        H = np.empty((n, 3)); TI = np.empty(n, np.int64); ok = np.ones(n, bool)
        if self.mode == 'CLOSEST':
            P = self.S0n + X[:, None] * self.t1 + Y[:, None] * self.t2
            for i in range(n):
                loc, nr, idx, d = tree.find_nearest(Vector(P[i])); H[i] = loc; TI[i] = idx
        else:
            O, D = self.rays(X, Y); maxd = 4 * self.h0 + T.diag
            for i in range(n):
                o = Vector(O[i]); dv = Vector(D[i]); loc = None
                for _ in range(4):
                    loc, nr, idx, dist = tree.ray_cast(o, dv, maxd)
                    if loc is None or nr.dot(dv) * self.side < 0: break
                    o = loc + dv * 1e-5; loc = None          # back face (ray started inside): continue through
                if loc is None:
                    self.misses += 1; ok[i] = False
                    loc, nr, idx, dist = tree.find_nearest(o if self.mode != 'NORMAL' else Vector(O[i] - D[i] * self.h0))
                H[i] = loc; TI[i] = idx
        return H, TI, ok

    # ---- v0.7 continuity guard. The projection is checked along radial lines from the anchor (polar lattice):
    # a projected point is accepted only while it continues smoothly from the previous point on its line (no jump
    # to another part of the surface, no fold-back / collapse, no normal flip). From the first failure on (beyond an
    # extremity, grazing rays, closest-point collapse onto a ridge) the line is continued by walking ON the surface
    # along its own direction, so an oversized plate wraps over the extremity instead of tearing into spikes.
    def _build_lattice(self, rmax):
        T = self.T; tree = T.tree
        Mr = 18; dr = max(rmax / Mr, 1e-4)
        K = int(min(256, max(32, math.ceil(2 * math.pi * rmax / dr))))
        th = np.arange(K) * (2 * math.pi / K); rr = np.arange(1, Mr + 1) * dr
        GX = np.cos(th)[:, None] * rr[None]; GY = np.sin(th)[:, None] * rr[None]          # (K, Mr)
        m0 = self.misses
        Hc, Tc, okc = self._direct(GX.ravel(), GY.ravel()); self.misses = m0
        Nc, _ = T.normals_at(Hc, Tc)
        Hc = Hc.reshape(K, Mr, 3); Tc = Tc.reshape(K, Mr); okc = okc.reshape(K, Mr); Nc = Nc.reshape(K, Mr, 3)
        P0 = np.asarray(self.S0n, np.float64); t0 = int(self.tri0); N0 = T.normal_at(P0, t0)
        f1 = T.tangent(self.t1, N0); f1 = f1 if f1 is not None else self.t1; f2 = np.cross(N0, f1)
        hand = 1.0 if float(f2.dot(self.t2)) >= 0 else -1.0     # mirrored frame (other side): flat +Y runs along -f2
        f2 = f2 * hand
        H = np.zeros((K, Mr + 1, 3)); MARCH = np.zeros((K, Mr + 1), bool); H[:, 0] = P0
        step_len = max(T.edge * 1.5, 0.004); rejected = 0
        G0 = [math.cos(th[k]) * f1 + math.sin(th[k]) * f2 for k in range(K)]
        def _tan(G, N):                         # vectorised tangent: project onto the plane of N, normalise
            G = G - N * np.einsum('ki,ki->k', G, N)[:, None]; L = np.linalg.norm(G, axis=1)
            return G / np.maximum(L, 1e-12)[:, None], L > 1e-9
        G0a = np.array(G0)
        # accepted run per line (vectorised over the K lines)
        run = np.full(K, Mr); alive = np.ones(K, bool); P = np.repeat(P0[None], K, 0); N = np.repeat(N0[None], K, 0); g = G0a.copy()
        STR = np.ones((K, Mr + 1))
        for m in range(Mr):
            c = Hc[:, m]; dv = c - P; L = np.linalg.norm(dv, axis=1)
            good = okc[:, m] & (L <= 2.5 * dr) & (np.einsum('ki,ki->k', dv, g) >= 0.5 * dr) & (np.einsum('ki,ki->k', Nc[:, m], N) > 0.5)
            newly = alive & ~good; run[newly] = m; alive &= good
            STR[:, m + 1] = np.clip(L / dr, 0.5, 2.5)
            gg, gv = _tan(dv / np.maximum(L, 1e-12)[:, None], Nc[:, m]); upd = alive & gv
            g[upd] = gg[upd]; P = np.where(alive[:, None], c, P); N = np.where(alive[:, None], Nc[:, m], N)
        w = max(1, K // 48)                    # the accepted region must not end in a jagged front: take the
        run_s = run.copy()                     # earliest failure among the neighbouring lines
        for o in range(-w, w + 1): run_s = np.minimum(run_s, np.roll(run, o))
        def trace(run_s):
            H = np.zeros((K, Mr + 1, 3)); MARCH = np.zeros((K, Mr + 1), bool); H[:, 0] = P0; NL = np.zeros((K, Mr + 1, 3)); NL[:, 0] = N0
            rejected = 0
            for k in range(K):
                rs = int(run_s[k])
                if rs:
                    H[k, 1:rs + 1] = Hc[k, :rs]; NL[k, 1:rs + 1] = Nc[k, :rs]
                if rs >= Mr: continue
                if rs:
                    P = Hc[k, rs - 1]; tri = int(Tc[k, rs - 1]); N = Nc[k, rs - 1]
                    prev = H[k, rs - 1]; dv = P - prev; L = float(np.linalg.norm(dv))
                    gg = T.tangent(dv / max(L, 1e-12), N); g = gg if gg is not None else G0[k]
                    stretch = float(STR[k, rs])
                else:
                    P = P0; tri = t0; N = N0; g = G0[k]; stretch = 1.0
                for m in range(rs, Mr):
                    rejected += 1
                    stretch = 1.0 + (stretch - 1.0) * 0.6          # ease the projection's stretch back to true length
                    dist = dr * stretch; nst = max(1, int(math.ceil(dist / step_len))); hh = dist / nst
                    for _ in range(nst):
                        gg = T.tangent(g, T.normal_at(P, tri))
                        if gg is None: break
                        g = gg; loc, nrm, tri, _ = tree.find_nearest(Vector(P + g * hh)); P = np.array(loc)
                    N = T.normal_at(P, tri); gg = T.tangent(g, N); g = gg if gg is not None else g
                    H[k, m + 1] = P; MARCH[k, m + 1] = True; NL[k, m + 1] = N
            # orientation check of the lattice cells (radial x angular must keep the sign of the surface normal)
            er = H[:, 2:] - H[:, 1:-1]; et = np.roll(H, -1, 0)[:, 1:-1] - H[:, 1:-1]
            folds = int((hand * np.einsum('kmi,kmi->km', np.cross(er, et), NL[:, 1:-1]) <= 0).sum())
            return H, MARCH, rejected, folds
        H, MARCH, rejected, folds = trace(run_s)
        self.guard_mode = 'front' if rejected else 'projection'
        if folds:                              # irregular front: continue every line from one common radius
            run_g = np.full(K, int(run.min())); H2, M2, r2, f2 = trace(run_g)
            if f2 < folds: H, MARCH, rejected, folds = H2, M2, r2, f2; self.guard_mode = 'ring'
            if folds:                          # still folding: pure surface walk (geodesic polar) from the anchor
                H3, M3, r3, f3 = trace(np.zeros(K, int))
                if f3 <= folds: H, MARCH, rejected, folds = H3, M3, r3, f3; self.guard_mode = 'walk'
        self.guard_folds = folds
        # direct hits are used only well inside the accepted region: dilate the continued region by one lattice step
        MD = MARCH.copy()
        MD[:, :-1] |= MARCH[:, 1:]; MD |= np.roll(MD, 1, 0) | np.roll(MD, -1, 0)
        self._lat = dict(rmax=rmax, dr=dr, K=K, Mr=Mr, H=H, M=MD)
        self.lattice_rejected = rejected; self.lattice_nodes = K * Mr

    def _lat_key(self):
        parts = [self.mode, int(self.tri0)] + [round(float(v), 7) for v in (*self.S0n, *self.t1, *self.t2, *self.n)]
        for k in ('pdir', 'axis_pt', 'axis_dir', 'center'):
            v = self._kw.get(k)
            if v is not None: parts += [round(float(x), 7) for x in v]
        return tuple(parts)

    def _ensure_lattice(self, X, Y):
        lat = getattr(self, '_lat', None)
        r = float(np.sqrt(X * X + Y * Y).max()) if len(X) else 0.0
        if lat is not None and r <= lat['rmax']: return lat
        cache = getattr(self.T, '_latcache', None)
        if cache is None: cache = self.T._latcache = {}
        key = self._lat_key(); hit = cache.get(key)
        if hit is not None and r <= hit[0]['rmax'] and hit[0]['rmax'] <= max(r, 1e-3) * 1.6:
            self._lat, self.guard_mode, self.guard_folds, self.lattice_rejected, self.lattice_nodes = hit
            return self._lat
        rmax = max(r, lat['rmax'] if lat is not None else 0.0) * 1.06 + 1e-3
        self._build_lattice(rmax)
        if len(cache) > 96: cache.clear()
        cache[key] = (self._lat, self.guard_mode, self.guard_folds, self.lattice_rejected, self.lattice_nodes)
        return self._lat

    def surface_many(self, X, Y):
        """surface points H (n,3), triangles (n,), normals (n,3) for flat (x, y)"""
        X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64); n = len(X)
        T = self.T; tree = T.tree
        H, TI, ok = self._direct(X, Y)
        if getattr(self, 'guard', True) and n > 0:
            lat = self._ensure_lattice(X, Y)
            K, Mr, dr = lat['K'], lat['Mr'], lat['dr']; LH = lat['H']; LM = lat['M']
            r = np.sqrt(X * X + Y * Y); th = np.mod(np.arctan2(Y, X), 2 * math.pi)
            fk = th / (2 * math.pi) * K; k0 = np.floor(fk).astype(int) % K; k1 = (k0 + 1) % K; a = (fk - np.floor(fk))[:, None]
            fm = np.clip(r / dr, 0, Mr - 1e-9); m0 = fm.astype(int); b = (fm - m0)[:, None]
            Hi = (LH[k0, m0] * (1 - a) * (1 - b) + LH[k1, m0] * a * (1 - b) + LH[k0, m0 + 1] * (1 - a) * b + LH[k1, m0 + 1] * a * b)
            bad = LM[k0, m0] | LM[k1, m0] | LM[k0, m0 + 1] | LM[k1, m0 + 1]
            far = np.linalg.norm(H - Hi, axis=1) > max(0.5 * dr, 0.004)
            fix = (~ok) | bad | far
            nfix = int(fix.sum())
            for k in np.flatnonzero(fix):
                loc, nr, idx, d = tree.find_nearest(Vector(Hi[k])); H[k] = loc; TI[k] = idx
            self.guard_fixed = getattr(self, 'guard_fixed', 0) + nfix
        N, w = T.normals_at(H, TI)
        if T.smooth: H = T.phong(H, TI, w)
        return H, TI, N

    def map_many(self, P, return_normals=False):
        P = np.asarray(P, np.float64)
        H, TI, N = self.surface_many(P[:, 0], P[:, 1])
        if self.side < 0: N = -N
        out = H + N * (P[:, 2:3] + self.offset)
        return (out, N) if return_normals else out

    def __call__(self, v):
        return Vector(self.map_many(np.array([[v[0], v[1], v[2]]]))[0])

    def surface(self, x, y):
        H, TI, N = self.surface_many(np.array([x]), np.array([y]))
        n = N[0] * self.side
        return Vector(H[0] + n * self.offset), Vector(n)

    def moved(self, x, y):
        """the same projection re-anchored (x, y) surface metres away along the frame (strips)"""
        P, tri, d = self.T.walk(self.S0n, self.tri0, self.t1, x)
        if y:
            N = self.T.normal_at(P, tri); P, tri, _ = self.T.walk(P, tri, np.cross(N, d), y)
            N = self.T.normal_at(P, tri); d = self.T.tangent(d, N)
        return SurfaceWrap(self.T, P, tri, d, **self._kw)


# -------------------------------------------------------------------- placement
ALIGN_MODES = ('WORLD_X', 'WORLD_Y', 'WORLD_Z', 'LOCAL_X', 'LOCAL_Y', 'LOCAL_Z', 'CAGE_S', 'CAGE_T', 'UV_U', 'UV_V', 'CUSTOM')


def align_vector(T, mode, P, tri, N, ob=None, custom=(1, 0, 0)):
    cands = []
    if mode.startswith('WORLD_'): cands.append(np.eye(3)['XYZ'.index(mode[-1])])
    elif mode.startswith('LOCAL_') and ob is not None:
        cands.append(np.array(ob.matrix_world.to_3x3().col['XYZ'.index(mode[-1])]))
    elif mode in ('CAGE_S', 'CAGE_T'): cands.append(T.param_dir(P, tri, mode[-1]))
    elif mode in ('UV_U', 'UV_V'):
        d = T.uv_dir(P, tri, mode[-1])
        if d is not None: cands.append(d)
    elif mode == 'CUSTOM': cands.append(np.asarray(custom, np.float64))
    cands += [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    for c in cands:
        a = T.tangent(c, N)
        if a is not None and np.linalg.norm(np.asarray(c) - N * np.dot(c, N)) > 0.05 * np.linalg.norm(c): return a
    return T.tangent(cands[-1], N)


def rotate_about(v, n, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return v * c + np.cross(n, v) * s + n * n.dot(v) * (1 - c)


def resolve_anchor(T, mode, face=-1, s=0.5, t=0.5, uv=(0.5, 0.5), point=None):
    """-> (P, tri). mode PARAM (cage face s,t) / UV / POINT (nearest to a world point)"""
    if mode == 'PARAM' and face >= 0: return T.point_from_st(face, s, t)
    if mode == 'UV': return T.point_from_uv(*uv)
    if point is None: point = T.center
    return T.nearest(point)


def frame_at(T, P, tri, align='WORLD_X', ob=None, custom=(1, 0, 0), rotation=0.0, slide=(0.0, 0.0)):
    """anchor P (+ surface slide in metres along the aligned axes) -> (P, tri, N, t1)"""
    N = T.anchor_normal_at(P, tri)
    t1 = align_vector(T, align, P, tri, N, ob, custom)
    if slide[0]:
        P, tri, _ = T.walk(P, tri, t1, slide[0]); N = T.anchor_normal_at(P, tri); t1 = align_vector(T, align, P, tri, N, ob, custom)
    if slide[1]:
        t2 = np.cross(N, t1); P, tri, _ = T.walk(P, tri, t2, slide[1]); N = T.anchor_normal_at(P, tri)
        t1 = align_vector(T, align, P, tri, N, ob, custom)
    if rotation: t1 = rotate_about(t1, N, rotation)
    return np.asarray(P, np.float64), tri, N, t1


def mirror_matrix(ob, axes):
    """world matrix mirroring across the target object's local planes (axes: subset of 'XYZ')"""
    S = Matrix.Identity(4)
    for a in axes: S[ 'XYZ'.index(a)]['XYZ'.index(a)] *= -1
    mw = ob.matrix_world
    return mw @ S @ mw.inverted()


def symmetry_deviation(T, axis, ob, samples=400):
    """max distance (m) of mirrored evaluated vertices to the surface: 0 = symmetric across the object's local plane"""
    cache = T.__dict__.setdefault("_symdev", {}); key = (axis, ob.name, samples)
    if key in cache: return cache[key]          # per target build (signature) - patterns call this once per instance
    M = np.array([list(r) for r in mirror_matrix(ob, axis)], np.float64)
    idx = np.linspace(0, len(T.co) - 1, min(samples, len(T.co))).astype(int)
    P = T.co[idx] @ M[:3, :3].T + M[:3, 3]
    cache[key] = max(T.tree.find_nearest(Vector(p))[3] for p in P); return cache[key]
